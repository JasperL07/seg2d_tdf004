"""Train one TDF-004 run: U1, T1, T2, T3, T4 or T5 (s4lib.common.RUNS).

  U1 U-Net (scratch)    T1 UNeXt (scratch)        T2 Swin-Unet (ImageNet Swin-T)
  T3 DeepLabV3 (ImageNet ResNet-50)   T4 DeepLabV3 (scratch)   T5 Swin-Unet (scratch)

Data: TDF-002 cache (read-only): 20,346 train / 1,989 val images, 17 sequences, 224 x 224,
training augmentation scale 0.9-1.1 + crop/pad + horizontal flip (s4lib.data).
Recipe (s4lib.engine, identical for every run): SGD 0.01, momentum 0.9, wd 1e-4, 1 warm-up epoch,
poly 0.9 to 0 at epoch 40; batch 16 (drop_last); BCE + Dice; AMP; seed 42; 4 workers.
Every epoch: validation loss and scores (A at 369 = primary, B paper-style at 224), all 17 sequences.
  best.pt  <- highest validation patient-macro Dice (369); ties keep the earlier epoch
  late early stopping <- from epoch 30: stop when no new best for 5 epochs
  safety stop <- validation patient Dice < 0.05 at epoch 10 (exit code 2; the run still counts)
TEST IS NEVER READ.

--resume auto (default): summary.json exists -> nothing to do; last.pt exists -> continue;
otherwise start. So the same command can simply be run again after a power cut.
Exit codes: 0 finished (completed / late_stop), 2 safety stop, 4 pretrained-weight check failed,
anything else = failure (exception).

Usage:
  python train.py --run T2
  python train.py --run T3 --run-dir outputs\\probes\\T3 --max-epochs 2      (probe, STEP 6)
"""
import argparse
import csv
import os
import platform
import sys
import time

import torch

from s4lib.common import (EXPECTED_IMAGES, RUNS, RUNS_DIR, SEED, SPEC, TDF002_CACHE, WEIGHTS_DIR,
                          load_json, save_json, set_seed, sha256_file)
from s4lib.data import CachedSeg
from s4lib.engine import (BATCH_SIZE, LATE_STOP_PATIENCE, LATE_STOP_START, MAX_EPOCHS, RECIPE,
                          SAFETY_DICE, SAFETY_EPOCH, evaluate, late_stop, make_loader, make_optimizer,
                          make_scheduler, train_one_epoch)
from s4lib.losses import BCEDiceLoss
from s4lib.models import EXPECTED_PARAMS, build_model, count_parameters, expected_report
from s4lib.pretrained import RESNET_FILE, SWIN_FILE, check_report

LOG_COLS = ['epoch', 'lr', 'train_loss', 'train_bce', 'train_dice_loss', 'val_loss',
            'A_dice_patient', 'A_dice_image', 'A_iou_patient', 'A_precision_patient',
            'A_recall_patient', 'B_dsc', 'B_miou', 'B_ppv', 'epochs_since_best',
            'train_seconds', 'val_seconds', 'peak_mem_mb', 'best']


def verify_manifest(weights_dir, model_name):  # 校验 ImageNet 权重的文件清单，U1 会跳过这一步
    """'' if fetch_weights.py passed and the weight file still has the recorded SHA-256."""
    man = os.path.join(weights_dir, 'weights_manifest.json')
    if not os.path.isfile(man):
        return f'{man} not found.'
    m = load_json(man)
    if m.get('result') != 'PASS':
        return f'{man} does not say PASS.'
    name = SWIN_FILE if model_name == 'swin_unet' else RESNET_FILE
    rec = {f['file']: f['sha256'] for f in m.get('files', [])}
    path = os.path.join(weights_dir, name)
    if name not in rec or not os.path.isfile(path) or sha256_file(path) != rec[name]:
        return f'{name} is missing or differs from weights_manifest.json.'
    return ''


def safe_save(obj, path):  # 保存检查点，先写完临时文件，再替换正式文件
    tmp = path + '.tmp'
    torch.save(obj, tmp)
    os.replace(tmp, path)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description='Train one TDF-004 run')  # 创建命令行解析器
    p.add_argument('--run', required=True, choices=sorted(RUNS))  # 必填实验编号，U1 是从头训练 U-Net
    p.add_argument('--cache-dir', default=TDF002_CACHE)  # 训练和验证数据的缓存目录
    p.add_argument('--stats', default='', help='norm_stats.json (default: <cache-dir>/norm_stats.json)')  # 训练集均值与标准差
    p.add_argument('--weights-dir', default=WEIGHTS_DIR)  # ImageNet 预训练权重目录，U1 用不到
    p.add_argument('--run-dir', default='')  # 日志和检查点的目录，省略时用 outputs/runs/<run>
    p.add_argument('--resume', default='auto', choices=['auto', 'no'])  # auto：已完成就跳过，否则有检查点就续训。no：重跑
    p.add_argument('--num-workers', type=int, default=4)  # 加载数据的子进程数，0 表示在主进程加载
    p.add_argument('--amp', type=int, default=1)  # CUDA 下默认用混合精度，传 0 关闭。CPU 上始终关闭
    # 以下选项用于短时试跑。0 表示使用该项的默认行为。
    p.add_argument('--max-epochs', type=int, default=0)  # 最大训练轮数，0 用默认的 40，也影响学习率计划
    p.add_argument('--subset-train', type=int, default=0)  # 抽取多少张训练图，0 用全部训练图
    p.add_argument('--subset-val', type=int, default=0)  # 抽取多少张验证图，0 用全部验证图
    p.add_argument('--max-train-batches', type=int, default=0)  # 每轮最多训练多少批，0 表示不限
    p.add_argument('--batch-size', type=int, default=0)  # 训练和验证每批处理多少张图，0 用默认的 16
    p.add_argument('--no-count-check', type=int, default=0, help='1 = fake data only')  # 仅假数据试跑时传 1，跳过正式数据总量和预训练权重清单检查
    return p.parse_args(argv)  # None 读取实际命令行，也可传入 ['--run', 'U1'] 这样的列表，结果可用 args.run 等属性读取


def main(argv=None):  # 串起参数、模型、数据、训练、验证和保存
    args = parse_args(argv) #读取运行参数
    spec = RUNS[args.run]  # 把 U1 这样的实验编号换成模型名和初始化方式
    run_dir = args.run_dir or os.path.join(RUNS_DIR, args.run)
    os.makedirs(run_dir, exist_ok=True)
    summary_path = os.path.join(run_dir, 'summary.json')
    last_path = os.path.join(run_dir, 'last.pt')
    if args.resume == 'auto' and os.path.isfile(summary_path):
        print(f'{args.run}: summary.json exists, run already finished -> nothing to do')
        return 0
    resume = args.resume == 'auto' and os.path.isfile(last_path)  # 有上一轮检查点才续训
 #设置训练参数 batchsize and GPU
    epochs = args.max_epochs or MAX_EPOCHS
    bs = args.batch_size or BATCH_SIZE
    set_seed(SEED)
    torch.backends.cudnn.benchmark = True
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type != 'cuda':
        print('WARNING: CUDA not available, running on CPU (only acceptable for the fake-data test).')
    amp = bool(args.amp) and device.type == 'cuda'
 #创建模型
    # ---- model (ImageNet weights are loaded here for T2 / T3, then checked)
    if spec['init'] == 'imagenet' and not args.no_count_check:
        bad = verify_manifest(args.weights_dir, spec['model'])
        if bad:
            print('STOP: ' + bad + ' Run fetch_weights.py first.')
            return 4
    model, report = build_model(spec['model'], spec['init'], args.weights_dir)  # U1 在这里创建 U-Net
    n_params = count_parameters(model)
    problems = check_report(report, expected_report(spec['model'], spec['init']))
    if n_params != EXPECTED_PARAMS[spec['model']]:
        problems.append(f'parameters {n_params}, expected {EXPECTED_PARAMS[spec["model"]]}')
    save_json(report, os.path.join(run_dir, 'init_report.json'))
    if problems:
        print('STOP: model / pretrained-weight check failed: ' + '; '.join(problems))
        return 4
    model = model.to(device)  # 把网络参数移到选定的 CPU 或 GPU
 #加载训练集和验证集
    # 数据集负责取一张图，DataLoader 负责把多张图组成一批
    stats = args.stats or os.path.join(args.cache_dir, 'norm_stats.json')
    ds_tr = CachedSeg(args.cache_dir, 'train', augment=True, subset=args.subset_train, stats_path=stats)
    ds_va = CachedSeg(args.cache_dir, 'val', augment=False, subset=args.subset_val, stats_path=stats)
    if not args.no_count_check and not args.subset_train and not args.subset_val:
        if len(ds_tr) != EXPECTED_IMAGES['train'] or len(ds_va) != EXPECTED_IMAGES['val']:
            print(f'STOP: {len(ds_tr)} train / {len(ds_va)} val images, expected '
                  f'{EXPECTED_IMAGES["train"]} / {EXPECTED_IMAGES["val"]} (wrong --cache-dir?)')
            return 4
    dl_tr = make_loader(ds_tr, bs, True, args.num_workers, drop_last=True)  # 训练打乱顺序，丢弃不足一批的尾部
    dl_va = make_loader(ds_va, bs, False, args.num_workers)  # 验证保留原顺序和最后的小批
    steps = len(dl_tr) if not args.max_train_batches else min(len(dl_tr), args.max_train_batches)
 #创建损失函数
    loss_fn = BCEDiceLoss(smooth=1.0)  # 根据像素分类与区域重叠计算训练误差
    opt = make_optimizer(model)  # 用梯度更新参数
    sched = make_scheduler(opt, steps, epochs)  # 决定后续每批的学习率
    scaler = torch.amp.GradScaler('cuda', enabled=amp)  # AMP 时缩放损失，减少小梯度下溢 混合精度训练工具
 #恢复训练或保存初始配置
    start, best_dice, best_epoch, train_seconds = 1, -1.0, 0, 0.0
    if resume:
        ck = torch.load(last_path, map_location=device, weights_only=False)
        if ck['run'] != args.run:
            print(f'STOP: {last_path} belongs to run {ck["run"]}, not {args.run}')
            return 4
        model.load_state_dict(ck['model'])  # 恢复网络权重与缓冲区
        opt.load_state_dict(ck['optimizer'])  # 恢复 SGD 的动量等状态
        sched.load_state_dict(ck['scheduler'])  # 恢复学习率计划走到的步数
        scaler.load_state_dict(ck['scaler'])  # 恢复混合精度的缩放状态
        start, best_dice, best_epoch = ck['epoch'] + 1, ck['best_dice'], ck['best_epoch']
        train_seconds = ck.get('train_seconds', 0.0)
        print(f'{args.run}: resumed after epoch {ck["epoch"]} (best {best_dice:.4f} at {best_epoch})')
    else:
        cfg = dict(vars(args), spec=SPEC, run_spec=spec, recipe=RECIPE, max_epochs=epochs, batch_size=bs,
                   late_stop=dict(start=LATE_STOP_START, patience=LATE_STOP_PATIENCE),
                   safety=dict(epoch=SAFETY_EPOCH, dice=SAFETY_DICE), steps_per_epoch=steps,
                   n_train=len(ds_tr), n_val=len(ds_va), n_params=n_params, init_report=report,
                   device=str(device), gpu=torch.cuda.get_device_name(0) if device.type == 'cuda' else '',
                   amp=amp, torch=torch.__version__, python=platform.python_version(),
                   norm_stats=load_json(stats))
        save_json(cfg, os.path.join(run_dir, 'config.json'))
        with open(os.path.join(run_dir, 'log.csv'), 'w', newline='') as f:
            csv.writer(f).writerow(LOG_COLS)
    print(f'{args.run} ({spec["model"]}, {spec["init"]}): train {len(ds_tr)} images, val {len(ds_va)} images, '
          f'{n_params:,} parameters, {steps} steps/epoch, max {epochs} epochs, device {device}, amp {amp}',
          flush=True)
 #开始循环训练
    reason, epoch = 'completed', start - 1
    for epoch in range(start, epochs + 1):  # 外层按轮循环，内层按批循环在 train_one_epoch 里
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        lr = opt.param_groups[0]['lr']
        tr = train_one_epoch(model, dl_tr, loss_fn, opt, scaler, device, amp, sched, #执行一轮训练
                             max_batches=args.max_train_batches)  # 训练集参与权重更新
        va, per = evaluate(model, dl_va, loss_fn, device, amp, ds_va)  # 验证集用来给本轮权重打分 验证一轮
        train_seconds += tr['seconds'] + va['seconds']
        peak = torch.cuda.max_memory_allocated() / 2 ** 20 if device.type == 'cuda' else 0.0
        is_best = va['A_dice_patient'] > best_dice  # 按患者平均 Dice 选最佳，同分保留较早的一轮
        if is_best: #保存模型参数
            best_dice, best_epoch = va['A_dice_patient'], epoch
            safe_save({'model': model.state_dict(), 'epoch': epoch, 'val': va, 'run': args.run,
                       'model_name': spec['model'], 'init': spec['init']},
                      os.path.join(run_dir, 'best.pt'))  # 刷新最高分才保存这份模型
            per.to_csv(os.path.join(run_dir, 'val_per_image_best.csv'), index=False)
        safe_save({'model': model.state_dict(), 'optimizer': opt.state_dict(),
                   'scheduler': sched.state_dict(), 'scaler': scaler.state_dict(), 'epoch': epoch,
                   'best_dice': best_dice, 'best_epoch': best_epoch, 'train_seconds': train_seconds,
                   'run': args.run}, last_path)  # 每轮保存一次完整训练状态，供续跑
        row = [epoch, lr, tr['loss'], tr['bce'], tr['dice_loss'], va['loss'], #记录训练日志
               va['A_dice_patient'], va['A_dice_image'], va['A_iou_patient'], va['A_precision_patient'],
               va['A_recall_patient'], va['B_dsc'], va['B_miou'], va['B_ppv'], epoch - best_epoch,
               round(tr['seconds'], 1), round(va['seconds'], 1), round(peak, 0), int(is_best)]
        with open(os.path.join(run_dir, 'log.csv'), 'a', newline='') as f:
            csv.writer(f).writerow(row)
        print(f'{args.run} epoch {epoch:3d} lr {lr:.2e} train {tr["loss"]:.4f} val {va["loss"]:.4f} '
              f'diceA_pat {va["A_dice_patient"]:.4f} dscB {va["B_dsc"]:.4f} best {best_dice:.4f}@{best_epoch} '
              f'time {tr["seconds"]:.0f}+{va["seconds"]:.0f}s mem {peak:.0f}MB' + (' *best*' if is_best else ''),
              flush=True)
        if epoch == SAFETY_EPOCH and va['A_dice_patient'] < SAFETY_DICE:  # 只在第 10 轮检查低分停止
            reason = 'safety_stop'
            break #判断是否提前终止
        if late_stop(epoch, best_epoch):  # 第 30 轮起，连续 5 轮没有新最佳就停
            reason = 'late_stop'
            break

    save_json({'run': args.run, 'model': spec['model'], 'init': spec['init'], 'n_params': n_params,
               'best_epoch': best_epoch, 'best_dice_patient_369': best_dice, 'last_epoch': epoch,
               'stop_reason': reason, 'max_epochs': epochs, 'train_hours': round(train_seconds / 3600, 3),
               'finished': time.strftime('%Y-%m-%d %H:%M:%S')}, summary_path)
    print(f'{args.run} done ({reason}) at epoch {epoch}. best validation patient Dice (369) '
          f'{best_dice:.4f} at epoch {best_epoch}')
    if reason == 'safety_stop':
        print(f'NOTE: validation patient Dice < {SAFETY_DICE} at epoch {SAFETY_EPOCH}: the run is kept '
              'as a result (the model did not learn). Report it to Claude.')
        return 2
    return 0  #保存训练总结


if __name__ == '__main__':
    sys.exit(main())  # 直接运行 train.py 时，从这里进入 main 并把结果交给终端
"""
随机挑几张 模型预测的mask和真实的mask做减法
mask预测多了（红） 另外一种是没有预测到（蓝）
+255和-255判断
最后的output是什么？几个通道？概率还是两的通道？概率的阈值是多少？
"""
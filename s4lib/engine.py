"""Training recipe, schedule, stopping rules and the train / evaluation loops (TDF-004).

One recipe for every model (frozen, approved by the user on 8 Dec 2026):
  SGD lr 0.01, momentum 0.9, weight decay 1e-4 (all parameters)
  LR = 0.01 x f(step): 1 warm-up epoch (factor 1e-3 -> 1), then poly 0.9 down to 0 at the end of
       epoch 40 (the authors' create_lr_scheduler, as TDF-002 R2), stepped after every batch
  at most 40 epochs, batch 16 (drop_last), BCE + Dice, AMP float16, seed 42
  best.pt = epoch with the highest VALIDATION patient-macro Dice (369, all 17 sequences);
            ties keep the earlier epoch
  late early stopping: never before epoch 30. From epoch 30 on, training stops at the end of the
       first epoch e with  e - best_epoch >= 5  (no new best for 5 consecutive epochs).
  safety stop: at epoch 10, validation patient Dice < 0.05 (the model has not learned at all)
  non-finite training loss -> the run fails (exception)
"""
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .common import ORIG_SIZE, SEED
from .metrics import confusion_counts, full_summary, scores_from_counts

RECIPE = dict(optimizer='sgd', lr=0.01, momentum=0.9, weight_decay=1e-4,
              schedule='warmup_poly', warmup_epochs=1, warmup_factor=1e-3, poly_power=0.9)
MAX_EPOCHS = 40
BATCH_SIZE = 16
LATE_STOP_START = 30
LATE_STOP_PATIENCE = 5
SAFETY_EPOCH, SAFETY_DICE = 10, 0.05


def make_optimizer(model, r=RECIPE):  # 创建 SGD，负责根据梯度更新模型参数
    return torch.optim.SGD(model.parameters(), lr=r['lr'], momentum=r['momentum'],
                           weight_decay=r['weight_decay'])

"""每个epoch里面有多少个batch 先warmup 再poly power是学习率衰减指数 x是当前累计完成的batch步数"""
def warmup_poly_lambda(num_step, epochs, warmup_epochs=1, warmup_factor=1e-3, power=0.9):  # 生成学习率倍率函数
    def f(x):  # x 是已推进的批次步数
        if x <= warmup_epochs * num_step:  # 第一轮逐步提高学习率
            alpha = float(x) / (warmup_epochs * num_step)
            return warmup_factor * (1 - alpha) + alpha
        return max(0.0, 1 - (x - warmup_epochs * num_step)
                   / ((epochs - warmup_epochs) * num_step)) ** power  # 之后按剩余进度的 0.9 次幂衰减
    return f


def make_scheduler(opt, steps_per_epoch, epochs, r=RECIPE):  # 把倍率规则交给 PyTorch 的学习率调度器
    f = warmup_poly_lambda(steps_per_epoch, epochs, r['warmup_epochs'], r['warmup_factor'],
                           r['poly_power'])
    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=f)


def late_stop(epoch, best_epoch, start=LATE_STOP_START, patience=LATE_STOP_PATIENCE):  # 判断是否已到晚期且多轮未改善
    """True if training must stop after `epoch` (late early stopping, see module docstring)."""
    return epoch >= start and epoch - best_epoch >= patience


# ----------------------------------------------------------------- loaders and loops
def seed_worker(worker_id):  # 用 PyTorch 为这个加载进程分配的种子初始化 NumPy 和 Python 的随机数
    import random
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


def make_loader(ds, batch_size, shuffle, num_workers, seed=SEED, drop_last=False):  # 按设置抽取样本并堆成一批
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      pin_memory=torch.cuda.is_available(), drop_last=drop_last,
                      worker_init_fn=seed_worker, generator=g,
                      persistent_workers=num_workers > 0)


def train_one_epoch(model, loader, loss_fn, optimizer, scaler, device, amp, scheduler, max_batches=0):  # 遍历训练批次并返回平均损失
    model.train()  # 切换训练模式，U-Net 的 BatchNorm 会用当前批统计并更新运行统计
    t0 = time.time()
    tot = bce_s = dice_s = 0.0
    n = 0
    for b, (x, y, _) in enumerate(loader):  # x 是图像，y 是标签，训练用不到样本索引
        if max_batches and b >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=amp and device.type == 'cuda'):
            logits = model(x)  # 前向传播，U1 进入 UNet.forward()
        loss, bce, dloss = loss_fn(logits, y)  # 将预测分数与真实掩膜比较，算出要最小化的损失
        if not math.isfinite(loss.item()):
            raise RuntimeError(f'STOP: non-finite training loss {loss.item()} at batch {b}')
        optimizer.zero_grad(set_to_none=True)  # 清空上一批的梯度，避免累加
        scaler.scale(loss).backward()  # 反向传播，计算损失对参数的梯度
        scaler.step(optimizer)  # 让 SGD 根据梯度更新权重，AMP 下梯度非有限时可能跳过
        scaler.update()  # 为下一批更新混合精度缩放因子
        scheduler.step()  # 更新下一批的学习率
        tot += loss.item()
        bce_s += bce.item()
        dice_s += dloss.item()
        n += 1
    return dict(loss=tot / n, bce=bce_s / n, dice_loss=dice_s / n, n_batches=n,
                seconds=time.time() - t0)  # 返回训练批次的平均损失和这一轮耗时


@torch.no_grad() 
def evaluate(model, loader, loss_fn, device, amp, ds):  # 返回验证汇总字典和逐图 DataFrame
    # 1. 准备验证。退出函数时 PyTorch 会恢复之前的梯度记录状态，但模型仍处于评估模式。
    model.eval() 
    t0 = time.time()  # 记下开始时间，最后计算整轮验证耗时。

    # 每个字段各建一个空列表。每处理一批就追加一组逐图结果，最后按批次顺序拼接。
    # idx 是图像在数据集中的索引，gt 和 pred 分别记录真实、预测的前景像素数。数字表示图像尺寸。
    rows = {k: [] for k in ('idx', 'tp224', 'fp224', 'fn224', 'tn224',
                            'tp369', 'fp369', 'fn369', 'gt224', 'pred224', 'gt369', 'pred369')}
    loss_sum = 0.0  # 累加各批平均损失 × 该批图像数。
    n_items = 0  # 累加实际验证过的图像数。

    # 2. 逐批预测。B 代表本批图像数，x 和 y 的形状都是 [B, 1, 224, 224]。
    for x, y, i in loader:  # x 是灰度图，y 是对应的掩膜，i 是这批图在数据集 ds 中的索引。
        x = x.to(device, non_blocking=True)  # 把图像送到模型所在设备，条件允许时异步传输。
        y = y.to(device, non_blocking=True)  # 标签也放到同一设备
        # 仅当开启 amp 且使用 CUDA 时启用自动混合精度，让适合的运算使用 float16。
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=amp and device.type == 'cuda'):
            logits = model(x)  # 前向传播，每个像素得到一个未经 sigmoid 转换的前景分数。
        logits = logits.float()  # 统一为 float32，供后续计算损失和插值使用。
        loss, _, _ = loss_fn(logits, y)  # 只取总损失 BCE + DiceLoss，两个 _ 表示忽略各分项。
        # item() 取出损失数值，size(0) 取本批图像数。按图像数加权，避免最后一个小批次占比过大。
        loss_sum += loss.item() * x.size(0)
        n_items += x.size(0)  # 加上这一批实际包含的图像数。

        # 3. B 口径。在 224×224 上直接比较模型预测和缩放后的标签，True 表示肿瘤前景。
        p224 = logits > 0  # 等价于 sigmoid(logits) > 0.5。分数恰好等于 0 时判为背景。
        g224 = y > 0.5  # 将浮点数 0/1 标签转成布尔掩膜，便于逐像素比较。
        # 每张图分别统计 TP（正确检出）、FP（误报）、FN（漏检）、TN（正确判为背景）的像素数。
        tp, fp, fn, tn = confusion_counts(p224, g224)
        rows['tp224'].append(tp); rows['fp224'].append(fp)  # 保存预测为前景的两类计数。
        rows['fn224'].append(fn); rows['tn224'].append(tn)  # 保存预测为背景的两类计数。
        # 沿通道、高、宽三个维度求和，保留批次维度，得到每张图的前景像素数，再转为 CPU 上的 NumPy 数组。
        rows['gt224'].append(g224.sum((1, 2, 3)).cpu().numpy())  # 真实前景面积（像素数）。
        rows['pred224'].append(p224.sum((1, 2, 3)).cpu().numpy())  # 预测前景面积。

        # 4. A 口径。把连续分数放大到原图尺寸后再划分前景，保留边界附近的分数差异。
        # ORIG_SIZE 为 369。双线性插值用邻近像素的分数加权，align_corners=False 按像素格的外边界对齐。
        up = F.interpolate(logits, size=(ORIG_SIZE, ORIG_SIZE), mode='bilinear', align_corners=False)
        p369 = up > 0  # 对放大后的分数应用同一阈值，得到 369×369 的预测掩膜。
        # 用 i 查出原始标签，转成张量并送到设备。[:, None] 补上通道维，使形状与 p369 一致。
        g369 = torch.from_numpy(ds.mask369(i.numpy())).to(device)[:, None] > 0  # [B, 1, 369, 369]
        tp, fp, fn, _ = confusion_counts(p369, g369)  # A 口径的四项分数只用前三个计数，忽略 TN。
        rows['tp369'].append(tp); rows['fp369'].append(fp); rows['fn369'].append(fn)
        rows['gt369'].append(g369.sum((1, 2, 3)).cpu().numpy())  # 原始标签中每张图的前景面积。
        rows['pred369'].append(p369.sum((1, 2, 3)).cpu().numpy())  # 放大后每张图的预测前景面积。
        rows['idx'].append(i.numpy())  # 保存本批索引，后面据此匹配每张图的患者和序列。

    # 5. 循环结束后合并所有批次。例如两批各有 16 张和 3 张图，拼接后每个字段都有 19 个值。
    cat = {k: np.concatenate(v) for k, v in rows.items()}
    # 按实际预测顺序从数据表取行，重新从 0 编号，复制一份以免修改 ds.df。
    per = ds.df.iloc[cat['idx']].reset_index(drop=True).copy()
    for k, v in cat.items():  # k 是字段名，v 是所有图在该字段下的数值。
        per[k] = v  # 写入逐图结果表，每行对应一张图。

    # 用 TP、FP、FN 计算每张图的 Dice、IoU、Precision 和 Recall，列名加尺寸后缀以区分两套结果。
    for k, v in scores_from_counts(per.tp369, per.fp369, per.fn369).items():
        per[k + '369'] = v  # 例如 dice369，表示原图尺寸下的 Dice。
    for k, v in scores_from_counts(per.tp224, per.fp224, per.fn224).items():
        per[k + '224'] = v  # 例如 dice224，表示模型输入尺寸下的 Dice。

    # 6. 汇总整轮验证。train.py 用 A_dice_patient 选择 best.pt，先在每位患者内平均 Dice，再对患者平均。
    summ = full_summary(per)  # A 统计 369 的逐图和逐患者平均分，B 统计 224 的 DSC、mIoU、PPV 等。
    summ['loss'] = loss_sum / max(n_items, 1)  # 除以总图像数得到平均损失，max 让分母至少为 1。
    summ['seconds'] = time.time() - t0  # 当前时间减去开始时间，得到验证耗时（秒）。
    return summ, per  # summ 是整轮汇总字典，per 是逐图明细表，train.py 用 va, per 接收。

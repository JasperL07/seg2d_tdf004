"""STEP 4 of TDF-004: can each NEW architecture learn at all on our data? (code check, not tuning)

For one model (random initialisation): 32 fixed training images from the TDF-002 cache (no
augmentation), 1000 steps, batch 8, Adam lr 1e-3, BCE + Dice, AMP. Every 200 steps: Dice at 224
on the SAME 32 images (eval mode). PASS if the final image-mean Dice (224) >= 0.20.
A broken model (wrong output size/orientation, no gradient, empty output) stays near Dice 0: tumours
are 0.18 % of the pixels, so even predicting everything as tumour gives Dice < 0.01.
The threshold is deliberately low (amendment A2; was 0.50): DeepLabV3 predicts at 1/8 resolution and
cannot reach the U-Net's 0.98 on 2-10 px tumours, and a randomly initialised Swin-Unet may learn
slowly in 1000 Adam steps. The value reached is recorded for the report. On FAIL: report, do not tune.

Usage:  python sanity_overfit.py --model unext   (also: deeplabv3, swin_unet; unet was checked in TDF-002)
"""
import argparse
import csv
import os
import sys

import numpy as np
import torch

from s4lib.common import SEED, TDF002_CACHE, set_seed
from s4lib.data import CachedSeg
from s4lib.engine import make_loader
from s4lib.losses import BCEDiceLoss
from s4lib.metrics import confusion_counts, scores_from_counts
from s4lib.models import MODELS, build_model


@torch.no_grad()
def dice224(model, loader, device, amp):
    model.eval()
    tps, fps, fns = [], [], []
    for x, y, _ in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=amp and device.type == 'cuda'):
            z = model(x.to(device)).float()
        tp, fp, fn, _ = confusion_counts(z > 0, y.to(device) > 0.5)
        tps.append(tp); fps.append(fp); fns.append(fn)
    return float(scores_from_counts(np.concatenate(tps), np.concatenate(fps),
                                    np.concatenate(fns))['dice'].mean())


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True, choices=MODELS)
    p.add_argument('--cache-dir', default=TDF002_CACHE)
    p.add_argument('--out-dir', default=os.path.join('outputs', 'm_logs'))
    p.add_argument('--n-images', type=int, default=32)
    p.add_argument('--steps', type=int, default=1000)
    p.add_argument('--threshold', type=float, default=0.20)
    args = p.parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
    set_seed(SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    amp = device.type == 'cuda'
    ds = CachedSeg(args.cache_dir, 'train', augment=False, subset=args.n_images)
    dl = make_loader(ds, 8, True, 0)
    dl_eval = make_loader(ds, 8, False, 0)
    model, _ = build_model(args.model, 'scratch')
    model = model.to(device)
    loss_fn = BCEDiceLoss()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    progress, step, d = [], 0, 0.0
    while step < args.steps:
        for x, y, _ in dl:
            model.train()
            x, y = x.to(device), y.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(x)
            loss, _, _ = loss_fn(logits, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            step += 1
            if step % 200 == 0 or step == args.steps:
                d = dice224(model, dl_eval, device, amp)
                progress.append((step, round(loss.item(), 5), round(d, 5)))
                print(f'{args.model} step {step} loss {loss.item():.4f} Dice(224) {d:.4f}', flush=True)
            if step >= args.steps:
                break
    with open(os.path.join(args.out_dir, f'overfit_{args.model}.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['step', 'last_batch_loss', 'dice224'])
        w.writerows(progress)
    ok = d >= args.threshold
    print(f'overfit {args.model}: Dice (224) on {len(ds)} training images {d:.4f} -> ' + ('PASS' if ok else 'FAIL'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())

"""Evaluate best.pt of one run (TDF-004). Validation, or test ONCE at milestone M4.

Runs: E0 (TDF-002 R2 best.pt, read-only, U-Net) and U1, T1-T5 (outputs\\runs\\<run>\\best.pt).
A training run is evaluated only if its training has finished (summary.json exists).

Outputs in outputs\\runs\\<run>\\eval_<split>\\:
  per_image.csv   pid, cls, sequence, slice, gt369, pred369, tp/fp/fn at 369, dice369, iou369,
                  precision369, recall369, gt224, pred224, dice224
  summary.json    'all17': A (369, image/patient-macro) + B (paper-style DSC, mIoU, PPV at 224)
                  'sub2' : the same for the SUB2 images only
TEST ONCE: for --split test, if eval_test\\summary.json already exists the script does nothing
(prints 'already tested') - the test result of a run is never recomputed or overwritten.

Usage:
  python evaluate.py --run T2                    (validation)
  python evaluate.py --run T2 --split test --test-key <key>   (M4 only, inside run_all.bat)
"""
import argparse
import os
import sys

import torch

from s4lib.common import (EXPECTED_IMAGES, REFERENCE_RUNS, RUNS, RUNS_DIR, TDF002_CACHE, TDF002_STATS,
                          TEST_CACHE, load_json, save_json)
from s4lib.data import CachedSeg
from s4lib.engine import BATCH_SIZE, evaluate, make_loader
from s4lib.losses import BCEDiceLoss
from s4lib.metrics import full_summary
from s4lib.models import build_model

PER_COLS = ['pid', 'cls', 'sequence', 'slice', 'gt369', 'pred369', 'tp369', 'fp369', 'fn369',
            'dice369', 'iou369', 'precision369', 'recall369', 'gt224', 'pred224', 'dice224']


def main(argv=None):
    p = argparse.ArgumentParser(description='Evaluate a TDF-004 run')
    p.add_argument('--run', required=True, choices=sorted(list(RUNS) + list(REFERENCE_RUNS)))
    p.add_argument('--split', default='val', choices=['val', 'test'])
    p.add_argument('--test-key', default='')
    p.add_argument('--cache-dir', default='')
    p.add_argument('--stats', default=TDF002_STATS)
    p.add_argument('--runs-dir', default=RUNS_DIR)
    p.add_argument('--ckpt', default='', help='override the checkpoint (fake-data test of E0 only)')
    p.add_argument('--num-workers', type=int, default=4)
    p.add_argument('--amp', type=int, default=1)
    p.add_argument('--no-count-check', type=int, default=0, help='1 = fake data only')
    args = p.parse_args(argv)

    out = os.path.join(args.runs_dir, args.run, f'eval_{args.split}')
    if args.split == 'test' and os.path.isfile(os.path.join(out, 'summary.json')):
        print(f'{args.run}: already tested once ({out}) -> not repeated')
        return 0
    if args.run in REFERENCE_RUNS:
        spec = REFERENCE_RUNS[args.run]
        ckpt_path = args.ckpt or spec['ckpt']
    else:
        spec = RUNS[args.run]
        if not os.path.isfile(os.path.join(args.runs_dir, args.run, 'summary.json')):
            print(f'STOP: {args.run} has not finished training (no summary.json)')
            return 1
        ckpt_path = args.ckpt or os.path.join(args.runs_dir, args.run, 'best.pt')
    cache_dir = args.cache_dir or (TDF002_CACHE if args.split == 'val' else TEST_CACHE)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    amp = bool(args.amp) and device.type == 'cuda'
    ds = CachedSeg(cache_dir, args.split, augment=False, test_key=args.test_key, stats_path=args.stats)
    if not args.no_count_check and len(ds) != EXPECTED_IMAGES[args.split]:
        print(f'STOP: {len(ds)} {args.split} images, expected {EXPECTED_IMAGES[args.split]}')
        return 1
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model, _ = build_model(spec['model'], 'scratch')       # weights come from the checkpoint
    model.load_state_dict(ck['model'], strict=True)
    model = model.to(device)
    dl = make_loader(ds, BATCH_SIZE, False, args.num_workers)
    summ_all, per = evaluate(model, dl, BCEDiceLoss(), device, amp, ds)
    sub2 = per[per.sequence == 'SUB2']
    summary = dict(run=args.run, model=spec['model'], init=spec['init'], split=args.split,
                   checkpoint=ckpt_path, epoch=int(ck['epoch']), all17=summ_all,
                   sub2=full_summary(sub2) if len(sub2) else {})
    os.makedirs(out, exist_ok=True)
    per = per.set_index('idx').sort_index()
    per[PER_COLS].to_csv(os.path.join(out, 'per_image.csv'), index=False)
    save_json(summary, os.path.join(out, 'summary.json'))
    a, s = summary['all17'], summary['sub2']
    print(f'{args.run} {args.split} (epoch {summary["epoch"]}): all 17 sequences: patient Dice '
          f'{a["A_dice_patient"]:.4f} | DSC {a["B_dsc"]:.4f} mIoU {a["B_miou"]:.4f} PPV {a["B_ppv"]:.4f} '
          f'({a["A_n_images"]} images, {a["A_n_patients"]} patients)')
    if s:
        print(f'{args.run} {args.split}: SUB2 only: patient Dice {s["A_dice_patient"]:.4f} | DSC {s["B_dsc"]:.4f} '
              f'mIoU {s["B_miou"]:.4f} PPV {s["B_ppv"]:.4f} ({s["A_n_images"]} images)')
    print('written to', out)
    return 0


if __name__ == '__main__':
    sys.exit(main())

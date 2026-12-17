"""Comparison table of all TDF-004 runs (and E0) on one split. Reads only eval_<split> outputs.

Columns per run: model, init, parameters, epochs trained, best epoch, stop reason, training hours,
  all 17 sequences: patient Dice (369, primary) | paper-style DSC, mIoU, PPV (224)
  SUB2 only:        patient Dice (369)          | paper-style DSC (224)
  vs U1 (same recipe, U-Net): mean per-patient difference in patient Dice (all 17 sequences),
  95 % bootstrap CI over patients (2,000 resamples, seed 42), and patients where the run is better.
With one seed per model and 19 validation / 47 test patients these differences are descriptive.

Outputs: outputs\\compare_<split>.csv and outputs\\compare_<split>.md (also printed).
Usage:  python compare.py --split val     |     python compare.py --split test
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

from s4lib.common import REPORT_ORDER, RUNS_DIR, SEED, load_json
from s4lib.metrics import patient_dice
from s4lib.models import EXPECTED_PARAMS

REFERENCE = 'U1'
N_BOOT = 2000


def bootstrap_diff(a, b, n_boot=N_BOOT, seed=SEED):
    """a, b: per-patient values (same patients, same order). Mean of a - b and 95 % percentile CI."""
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def main(argv=None):
    p = argparse.ArgumentParser(description='Compare TDF-004 runs')
    p.add_argument('--split', default='val', choices=['val', 'test'])
    p.add_argument('--runs-dir', default=RUNS_DIR)
    p.add_argument('--out-dir', default='outputs')
    args = p.parse_args(argv)
    rows, missing, per_pat = [], [], {}
    for run in REPORT_ORDER:
        ev = os.path.join(args.runs_dir, run, f'eval_{args.split}')
        if not os.path.isfile(os.path.join(ev, 'summary.json')):
            missing.append(run)
            continue
        s = load_json(os.path.join(ev, 'summary.json'))
        tr_path = os.path.join(args.runs_dir, run, 'summary.json')
        tr = load_json(tr_path) if os.path.isfile(tr_path) else {}
        per = pd.read_csv(os.path.join(ev, 'per_image.csv'))
        per_pat[run] = patient_dice(per)
        a, b = s['all17'], s.get('sub2', {})
        rows.append(dict(run=run, model=s['model'], init=s['init'],
                         params=tr.get('n_params', EXPECTED_PARAMS[s['model']]),
                         epochs=tr.get('last_epoch', ''), best_epoch=tr.get('best_epoch', s['epoch']),
                         stop=tr.get('stop_reason', 'TDF-002 R2'), hours=tr.get('train_hours', ''),
                         dice_patient=a['A_dice_patient'], dsc=a['B_dsc'], miou=a['B_miou'], ppv=a['B_ppv'],
                         sub2_dice_patient=b.get('A_dice_patient', np.nan), sub2_dsc=b.get('B_dsc', np.nan),
                         n_images=a['A_n_images'], n_patients=a['A_n_patients']))
    if not rows:
        print(f'STOP: no evaluated run for split {args.split}')
        return 1
    df = pd.DataFrame(rows)
    for c in ('diff_vs_U1', 'ci_low', 'ci_high'):
        df[c] = np.nan
    df['patients_better'] = pd.Series([''] * len(df), dtype=object)
    if REFERENCE in per_pat:
        ref = per_pat[REFERENCE]
        for i, r in df.iterrows():
            if r.run == REFERENCE:
                continue
            cur = per_pat[r.run].reindex(ref.index)
            m, lo, hi = bootstrap_diff(cur.values, ref.values)
            df.loc[i, ['diff_vs_U1', 'ci_low', 'ci_high']] = [m, lo, hi]
            df.loc[i, 'patients_better'] = f'{int((cur.values > ref.values).sum())}/{len(ref)}'
    os.makedirs(args.out_dir, exist_ok=True)
    df.to_csv(os.path.join(args.out_dir, f'compare_{args.split}.csv'), index=False)

    def f(v, nd=4):
        return '' if (v is None or (isinstance(v, float) and np.isnan(v))) else (f'{v:.{nd}f}' if isinstance(v, float) else str(v))
    L = [f'# TDF-004 comparison on {args.split.upper()} ({df.n_patients.iloc[0]} patients, '
         f'{df.n_images.iloc[0]} images, 17 sequences)', '',
         '| Run | Model | Init | Params | Epochs (best) | Stop | Hours | Patient Dice | DSC | mIoU | PPV | '
         'SUB2 patient Dice | SUB2 DSC | Diff vs U1 [95% CI] | Patients better |',
         '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in df.itertuples():
        diff = '' if np.isnan(r.diff_vs_U1) else f'{r.diff_vs_U1:+.4f} [{r.ci_low:+.4f}, {r.ci_high:+.4f}]'
        L.append(f'| {r.run} | {r.model} | {r.init} | {r.params:,} | {r.epochs} ({r.best_epoch}) | {r.stop} | '
                 f'{f(r.hours, 2) if r.hours != "" else ""} | {f(r.dice_patient)} | {f(r.dsc)} | {f(r.miou)} | '
                 f'{f(r.ppv)} | {f(r.sub2_dice_patient)} | {f(r.sub2_dsc)} | {diff} | {r.patients_better} |')
    L += ['', 'Patient Dice = mean over patients of the mean per-image Dice at 369 (primary). DSC / mIoU / PPV '
          '= paper-style at 224 (mIoU includes background). One seed per model: differences are descriptive.']
    if missing:
        L += ['', f'Not evaluated on {args.split}: {", ".join(missing)}']
    text = '\n'.join(L) + '\n'
    with open(os.path.join(args.out_dir, f'compare_{args.split}.md'), 'w', encoding='utf-8') as fh:
        fh.write(text)
    print(text)
    return 0


if __name__ == '__main__':
    sys.exit(main())

"""Fake copy of the BreastDM seg release + split + TDF-001-style index.csv, for the TDF-004 smoke test.

Under --out:
  seg/{train,val,test}/{images,labels}/<pid>/<seq>/p-NNN.{jpg,png}   (369 x 369)
  patient_split.csv, index.csv
7 patients x 2 slices x 17 sequences (train 3, val 2, test 2).
One cross-sequence duplicate in train (Ma-9002 slice 21: SUB6 := SUB5) -> 2 rows excluded=True.
The test patient BreaDM-Be-2102 has slices 20 and 29, and its slice 29 VIBRANT+C5 is a byte copy of
VIBRANT+C4 (as in the real test set), so build_cache.py drops 2 test images (68 -> 66).
Each image: dark noise + a bright disc; the mask is that disc (radius changes with the sequence).
"""
import argparse
import os
import shutil

import numpy as np
import pandas as pd
from PIL import Image

from s4lib.common import ORIG_SIZE, SEQUENCES

PATIENTS = [('BreaDM-Be-9001', 'train'), ('BreaDM-Ma-9002', 'train'), ('BreaDM-Ma-9003', 'train'),
            ('BreaDM-Be-9004', 'val'), ('BreaDM-Ma-9005', 'val'),
            ('BreaDM-Ma-9006', 'test'), ('BreaDM-Be-2102', 'test')]


def slices_of(pid):
    return (20, 29) if pid == 'BreaDM-Be-2102' else (20, 21)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    out = p.parse_args(argv).out
    root = os.path.join(out, 'seg')
    if os.path.isdir(root):
        shutil.rmtree(root)
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:ORIG_SIZE, :ORIG_SIZE]
    rows = []
    for pid, split in PATIENTS:
        for sl in slices_of(pid):
            cy, cx = rng.integers(90, 280), rng.integers(90, 280)
            for k, seq in enumerate(SEQUENCES):
                r = 16 + k % 4
                disc = (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
                img = rng.integers(0, 50, size=(ORIG_SIZE, ORIG_SIZE)).astype(np.uint8)
                img[disc] = 200
                ip = os.path.join(root, split, 'images', pid, seq, f'p-{sl:03d}.jpg')
                mp = os.path.join(root, split, 'labels', pid, seq, f'p-{sl:03d}.png')
                os.makedirs(os.path.dirname(ip), exist_ok=True)
                os.makedirs(os.path.dirname(mp), exist_ok=True)
                Image.fromarray(img).save(ip, quality=95)
                Image.fromarray(disc.astype(np.uint8) * 255).save(mp)
                rows.append(dict(pid=pid, cls=pid.split('-')[1], split=split, release=split,
                                 sequence=seq, slice=sl, stem=f'p-{sl:03d}', img_path=ip,
                                 mask_path=mp, excluded=False, reason=''))
    d = os.path.join(root, 'train', 'images', 'BreaDM-Ma-9002')
    shutil.copyfile(os.path.join(d, 'SUB5', 'p-021.jpg'), os.path.join(d, 'SUB6', 'p-021.jpg'))
    d = os.path.join(root, 'test', 'images', 'BreaDM-Be-2102')
    shutil.copyfile(os.path.join(d, 'VIBRANT+C4', 'p-029.jpg'), os.path.join(d, 'VIBRANT+C5', 'p-029.jpg'))
    df = pd.DataFrame(rows)
    sel = (df.pid == 'BreaDM-Ma-9002') & (df.slice == 21) & df.sequence.isin(['SUB5', 'SUB6'])
    df.loc[sel, 'excluded'] = True
    df.loc[sel, 'reason'] = 'identical_to_other_sequence'
    df.to_csv(os.path.join(out, 'index.csv'), index=False)
    pd.DataFrame(PATIENTS, columns=['patient_id', 'split']).to_csv(
        os.path.join(out, 'patient_split.csv'), index=False)
    print('fake data written to', out)


if __name__ == '__main__':
    main()

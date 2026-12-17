"""Build a 224 cache (TDF-002 format). In TDF-004 this is used for the TEST split at milestone M4
(train/val come from the TDF-002 cache, read-only) and for the fake-data smoke test.

Input : the TDF-001 index (D:\\Rice_Sci\\code\\seg2d\\outputs\\01_index\\index.csv), read only.
Rows  : split == --split and excluded == False, sorted by pid, sequence, slice.
        Test: additionally the 2 byte-identical images of s4lib.common.TEST_EXCLUDE are dropped
        (BreaDM-Be-2102 slice 29, VIBRANT+C4 = VIBRANT+C5): 6,851 -> 6,849 images. The script
        checks that both rows exist and that their image files are byte-identical (else STOP).
        Test needs --test-key (only run_all.bat's M4 block passes it).
Per row (s4lib.data, identical to TDF-002):
  image  -> uint8 224 x 224   (PIL bilinear)
  mask   -> {0,1} 224 x 224   (threshold 0.5, bilinear on 0/255, threshold 0.5)
  mask   -> {0,1} 369 x 369   (val/test only: the ORIGINAL mask for the primary metric)
Outputs in --cache-dir (default cache_test):
  <split>_img224.npy, <split>_msk224.npy, [<split>_msk369.npy], <split>_meta.csv,
  norm_stats.json (train only), cache_report_<split>.md
No intensity statistic of the test images is computed.

Usage (M4, inside run_all.bat):  python build_cache.py --split test --test-key <key>
STEP 0 metadata check (no key; reads only index rows and the SHA-256 of the 2 duplicate files, no
image is decoded, as the TDF-002 M0 check):  python build_cache.py --split test --check-exclusions 1
"""
import argparse
import os
import sys
import time

import numpy as np

from s4lib.common import (EXPECTED_IMAGES, NET_SIZE, ORIG_SIZE, TDF001_INDEX, TEST_CACHE,
                          TEST_EXCLUDE, assert_split_open, read_index, save_json, sha256_file)
from s4lib.data import read_image, read_mask, resize_image, resize_mask


def parse_args(argv=None):
    p = argparse.ArgumentParser(description='Build a 224 cache (TDF-004)')
    p.add_argument('--split', required=True, choices=['train', 'val', 'test'])
    p.add_argument('--index-csv', default=TDF001_INDEX)
    p.add_argument('--cache-dir', default=TEST_CACHE)
    p.add_argument('--test-key', default='')
    p.add_argument('--no-count-check', type=int, default=0, help='1 = fake data only')
    p.add_argument('--check-exclusions', type=int, default=0,
                   help='1 = only check that the TEST_EXCLUDE rows exist and are byte-identical, then exit')
    return p.parse_args(argv)


def check_exclusions(index_csv):
    """Metadata only: test row count and the two TEST_EXCLUDE files (names + SHA-256)."""
    idx = read_index(index_csv)
    df = idx[(idx.split == 'test') & (~idx.excluded.astype(bool))].reset_index(drop=True)
    kept, n = drop_test_duplicates(df, strict=True)
    print(f'test rows in index: {len(df)}; TEST_EXCLUDE rows found and byte-identical: {n}; '
          f'test images after exclusion: {len(kept)}')
    if len(kept) != EXPECTED_IMAGES['test']:
        sys.exit(f'STOP: {len(kept)} test images after exclusion, expected {EXPECTED_IMAGES["test"]}')
    print('exclusion check: PASS')
    return 0


def drop_test_duplicates(df, strict):
    """Remove the TEST_EXCLUDE rows. strict: both rows must exist and be byte-identical."""
    key = list(zip(df.pid, df.sequence, df.slice.astype(int)))
    hit = np.array([k in TEST_EXCLUDE for k in key])
    if strict:
        if hit.sum() != len(TEST_EXCLUDE):
            sys.exit(f'STOP: found {int(hit.sum())} of the {len(TEST_EXCLUDE)} test rows to exclude')
        digests = {sha256_file(p) for p in df.loc[hit, 'img_path']}
        if len(digests) != 1:
            sys.exit('STOP: the test images listed in TEST_EXCLUDE are not byte-identical')
    return df.loc[~hit].reset_index(drop=True), int(hit.sum())


def main(argv=None):
    args = parse_args(argv)
    if args.check_exclusions:
        if args.split != 'test':
            sys.exit('STOP: --check-exclusions is only for --split test')
        return check_exclusions(args.index_csv)
    assert_split_open(args.split, args.test_key)
    os.makedirs(args.cache_dir, exist_ok=True)
    t0 = time.time()
    idx = read_index(args.index_csv)
    df = idx[(idx.split == args.split) & (~idx.excluded.astype(bool))]
    df = df.sort_values(['pid', 'sequence', 'slice']).reset_index(drop=True)
    n_dropped = 0
    if args.split == 'test':
        df, n_dropped = drop_test_duplicates(df, strict=not args.no_count_check)
    n = len(df)
    if not args.no_count_check and n != EXPECTED_IMAGES[args.split]:
        sys.exit(f'STOP: {n} {args.split} rows, expected {EXPECTED_IMAGES[args.split]}')

    pre = os.path.join(args.cache_dir, args.split)
    img = np.lib.format.open_memmap(pre + '_img224.npy', 'w+', np.uint8, (n, NET_SIZE, NET_SIZE))
    msk = np.lib.format.open_memmap(pre + '_msk224.npy', 'w+', np.uint8, (n, NET_SIZE, NET_SIZE))
    keep369 = args.split != 'train'
    m369 = (np.lib.format.open_memmap(pre + '_msk369.npy', 'w+', np.uint8, (n, ORIG_SIZE, ORIG_SIZE))
            if keep369 else None)
    gt369 = np.zeros(n, np.int64)
    gt224 = np.zeros(n, np.int64)
    s1 = s2 = 0.0
    for i, r in enumerate(df.itertuples()):
        a = resize_image(read_image(r.img_path), NET_SIZE)
        m = read_mask(r.mask_path)
        m2 = resize_mask(m, NET_SIZE)
        img[i] = a
        msk[i] = m2
        if keep369:
            m369[i] = m
        gt369[i] = int(m.sum())
        gt224[i] = int(m2.sum())
        if args.split == 'train':
            x = a.astype(np.float64) / 255.0
            s1 += x.sum()
            s2 += (x * x).sum()
        if (i + 1) % 2000 == 0:
            print(f'{i + 1}/{n} ({time.time() - t0:.0f} s)', flush=True)
    img.flush(); msk.flush()
    if keep369:
        m369.flush()

    meta = df[['pid', 'cls', 'sequence', 'slice']].copy()
    meta['gt369'] = gt369
    meta['gt224'] = gt224
    meta.to_csv(pre + '_meta.csv', index=False)
    if args.split == 'train':
        npx = n * NET_SIZE * NET_SIZE
        mean = s1 / npx
        std = float(np.sqrt(s2 / npx - mean * mean))
        save_json(dict(mean=float(mean), std=std, n_images=n, size=NET_SIZE),
                  os.path.join(args.cache_dir, 'norm_stats.json'))
    L = [f'# Cache report: {args.split}', '', f'- images: {n}',
         f'- patients: {meta.pid.nunique()}',
         f'- duplicate images dropped (TEST_EXCLUDE): {n_dropped}',
         f'- original masks empty: {int((gt369 == 0).sum())}',
         f'- masks empty after resizing to 224: {int((gt224 == 0).sum())}',
         f'- seconds: {time.time() - t0:.0f}']
    with open(os.path.join(args.cache_dir, f'cache_report_{args.split}.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))
    return 0


if __name__ == '__main__':
    sys.exit(main())

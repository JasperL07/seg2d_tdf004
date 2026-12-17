"""STEP 2 of TDF-004: download and check the TWO allowed ImageNet weight files (nothing else).

  weights\\swin_tiny_patch4_window7_224.pth   (Swin-T, for T2)
      114,342,173 bytes, SHA-256 9f71c168...590ad3
  weights\\resnet50-0676ba61.pth              (torchvision ResNet-50 IMAGENET1K_V1, for T3)
      102,530,333 bytes, SHA-256 0676ba61...e722fb8a (amendment A1: full hash fixed)
Both are then opened with torch.load(weights_only=True) (tensors only, no code executed), their
structure is checked, and each is LOADED into its real model with the TDF-004 loading rule:
  Swin-T    {'model': 190 tensors, head.weight 1000 x 768}; into Swin-Unet: 217 loaded
            (130 encoder, 87 decoder), 0 shape mismatches, 21 decoder-only keys not loaded
  ResNet-50 267 tensors (old format, no BatchNorm counters), fc.weight 1000 x 2048; strict=True into
            the dilated resnet50: 265 backbone tensors, 53 BatchNorm counters not in the file
            (they keep the model's value 0)

A file that already exists is not downloaded again, only checked. If the download fails (no internet,
proxy), the user may download the same URL with a browser and put the file into weights\\ ; then run
this script again (it only checks). Writes weights\\weights_manifest.json.

Usage:
  python fetch_weights.py                  (download if missing, then check)
  python fetch_weights.py --check-only 1   (never download)
"""
import argparse
import os
import sys
import time
import urllib.request

from s4lib.common import WEIGHTS_DIR, save_json, sha256_file
from s4lib.models.deeplab import make_resnet50_dilated
from s4lib.models.swin_unet import SwinUnet
from s4lib.pretrained import (EXPECTED_RESNET, EXPECTED_SWIN, RESNET_BYTES, RESNET_FILE, RESNET_SHA256,
                              RESNET_URL, SWIN_BYTES, SWIN_FILE, SWIN_SHA256, SWIN_URL, check_report,
                              load_checkpoint, load_resnet50_imagenet, load_swin_imagenet)


def download(url, path):
    tmp = path + '.part'
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (TDF-004 fetch_weights)'})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, 'wb') as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, path)
    print(f'downloaded {os.path.basename(path)} in {time.time() - t0:.0f} s', flush=True)


def check_hash(name, path, size_expected, sha_expected):
    size = os.path.getsize(path)
    digest = sha256_file(path)
    problems = []
    if size != size_expected:
        problems.append(f'{name}: size {size}, expected {size_expected}')
    if digest != sha_expected:
        problems.append(f'{name}: SHA-256 {digest}, expected {sha_expected}')
    return size, digest, problems


def check_swin(path):
    size, digest, problems = check_hash(SWIN_FILE, path, SWIN_BYTES, SWIN_SHA256)
    load = {}
    if not problems:
        ck = load_checkpoint(path)
        sd = ck.get('model', {}) if isinstance(ck, dict) else {}
        head = tuple(sd['head.weight'].shape) if 'head.weight' in sd else None
        if len(sd) != 190 or head != (1000, 768):
            problems.append(f'{SWIN_FILE}: unexpected content ({len(sd)} tensors)')
        else:
            load = load_swin_imagenet(SwinUnet().swin_unet, path)
            problems += [f'{SWIN_FILE} loading: {d}' for d in check_report(load, EXPECTED_SWIN)]
            load = {k: v for k, v in load.items() if k in EXPECTED_SWIN}
    return dict(file=SWIN_FILE, url=SWIN_URL, bytes=size, sha256=digest, loading=load), problems


def check_resnet(path):
    size, digest, problems = check_hash(RESNET_FILE, path, RESNET_BYTES, RESNET_SHA256)
    load = {}
    if not problems:
        sd = load_checkpoint(path)
        fc = tuple(sd['fc.weight'].shape) if 'fc.weight' in sd else None
        if len(sd) != EXPECTED_RESNET['n_checkpoint'] or fc != (1000, 2048):
            problems.append(f'{RESNET_FILE}: unexpected content ({len(sd)} tensors)')
        else:
            resnet = make_resnet50_dilated()
            try:
                load = load_resnet50_imagenet(resnet, path)
            except Exception as e:  # noqa: BLE001
                problems.append(f'{RESNET_FILE}: strict loading failed: {type(e).__name__}: {str(e)[:300]}')
            if load:
                problems += [f'{RESNET_FILE} loading: {d}' for d in check_report(load, EXPECTED_RESNET)]
                counters = sorted({int(m.num_batches_tracked) for m in resnet.modules()
                                   if hasattr(m, 'num_batches_tracked') and m.num_batches_tracked is not None})
                if counters != [0]:
                    problems.append(f'{RESNET_FILE}: BatchNorm counters after loading {counters}, expected [0]')
                load = {k: v for k, v in load.items() if k in EXPECTED_RESNET}
    return dict(file=RESNET_FILE, url=RESNET_URL, bytes=size, sha256=digest, loading=load), problems


def main(argv=None):
    p = argparse.ArgumentParser(description='Download and check the two ImageNet weight files (TDF-004)')
    p.add_argument('--weights-dir', default=WEIGHTS_DIR)
    p.add_argument('--check-only', type=int, default=0)
    args = p.parse_args(argv)
    os.makedirs(args.weights_dir, exist_ok=True)
    items, problems = [], []
    for name, url, checker in ((SWIN_FILE, SWIN_URL, check_swin), (RESNET_FILE, RESNET_URL, check_resnet)):
        path = os.path.join(args.weights_dir, name)
        if not os.path.isfile(path):
            if args.check_only:
                problems.append(f'{name}: missing (check-only mode)')
                continue
            try:
                download(url, path)
            except Exception as e:  # noqa: BLE001
                problems.append(f'{name}: download failed: {type(e).__name__}: {e}')
                continue
        info, prob = checker(path)
        items.append(info)
        problems += prob
        print(f'{name}: {info["bytes"]} bytes, SHA-256 {info["sha256"]}', '-> OK' if not prob else '-> PROBLEM')
        if info['loading']:
            print('  loading: ' + ', '.join(f'{k} {v}' for k, v in info['loading'].items()))
    save_json(dict(files=items, problems=problems, result='PASS' if not problems else 'STOP'),
              os.path.join(args.weights_dir, 'weights_manifest.json'))
    if problems:
        for q in problems:
            print('  ' + q)
        print('STOP: weight files not accepted (see above). Do not train T2/T3.')
        return 1
    print('weights: PASS')
    return 0


if __name__ == '__main__':
    sys.exit(main())

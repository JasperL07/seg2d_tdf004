"""Shared constants and helpers for TDF-004 (BreastDM 2D multi-model comparison).

Every script imports its constants from here, so each value is defined once.

Data pipeline = TDF-002 (E0): every (slice, sequence) image of the 17 DCE sequences is one
1-channel 224 x 224 sample with its OWN mask. Train/val images come from the TDF-002 cache
(read-only). The test cache is built by this folder's build_cache.py at milestone M4 only.
"""
import hashlib
import json
import os
import random
import re
import sys

import numpy as np
import pandas as pd

SPEC = 'TDF-004'
SEQUENCES = (['VIBRANT'] + [f'VIBRANT+C{i}' for i in range(1, 9)]
             + [f'SUB{i}' for i in range(1, 9)])           # 17 sequences
ORIG_SIZE = 369            # every released slice is 369 x 369
NET_SIZE = 224             # paper: 1 x 224 x 224 for 2D methods
SEED = 42  # 给实验使用的随机种子

# ------------------------------------------------------------------ paths (relative to seg2d_tdf004)
TDF002_CACHE = os.path.join('..', 'seg2d_tdf002', 'cache')               # train/val cache, READ-ONLY
TDF002_STATS = os.path.join(TDF002_CACHE, 'norm_stats.json')             # mean/std of 224 train images
TDF001_INDEX = os.path.join('..', 'seg2d', 'outputs', '01_index', 'index.csv')  # READ-ONLY
E0_CKPT = os.path.join('..', 'seg2d_tdf002', 'outputs', 'runs', 'R2', 'best.pt')  # READ-ONLY
TEST_CACHE = 'cache_test'
WEIGHTS_DIR = 'weights'
RUNS_DIR = os.path.join('outputs', 'runs')

# ------------------------------------------------------------------ expected counts
# TDF-002 cache (after removing release copies and the 88 cross-sequence duplicates of train)
EXPECTED_IMAGES = {'train': 20346, 'val': 1989, 'test': 6849}
EXPECTED_PATIENTS = {'train': 166, 'val': 19, 'test': 47}
# Test: 6,851 indexed images minus the 2 byte-identical images of one test slice (found in the
# TDF-002 M0 check). Both copies are excluded, exactly as both copies were excluded in train.
TEST_EXCLUDE = (('BreaDM-Be-2102', 'VIBRANT+C4', 29), ('BreaDM-Be-2102', 'VIBRANT+C5', 29))

# ------------------------------------------------------------------ runs of TDF-004
# model: key of s4lib.models.MODELS;  init: 'scratch' or 'imagenet'
RUNS = {
    'U1': dict(model='unet', init='scratch'),  # 普通 U-Net，以网络各层的初始权重开始训练
    'T1': dict(model='unext', init='scratch'),
    'T2': dict(model='swin_unet', init='imagenet'),
    'T3': dict(model='deeplabv3', init='imagenet'),
    'T4': dict(model='deeplabv3', init='scratch'),
    'T5': dict(model='swin_unet', init='scratch'),
}
TRAIN_ORDER = ('T1', 'U1', 'T2', 'T5', 'T3', 'T4')      # fast runs first, DeepLabV3 last
# E0 = TDF-002 run R2 (paper reproduction, old recipe with early stopping); evaluated only.
REFERENCE_RUNS = {'E0': dict(model='unet', init='scratch', ckpt=E0_CKPT)}
REPORT_ORDER = ('E0', 'U1', 'T1', 'T2', 'T5', 'T3', 'T4')

# ------------------------------------------------------------------ test lock
# TEST IS LOCKED until milestone M4. Reading it needs this exact key. In TDF-004 the key is
# used ONLY by the last block of run_all.bat, after every training run has finished.
OPEN_SPLITS = ('train', 'val')
TEST_KEY = 'I-AM-AT-M4'

PID_RE = re.compile(r'BreaDM-(Be|Ma)-(\d+)', re.IGNORECASE)
STEM_RE = re.compile(r'^p-(\d+)$')


def norm_pid(text):  # 从字符串提取统一写法的患者编号
    """Return canonical 'BreaDM-Be-1234' / 'BreaDM-Ma-1234', or None."""
    m = PID_RE.search(str(text))
    if not m:
        return None
    cls = 'Be' if m.group(1).lower() == 'be' else 'Ma'
    return f'BreaDM-{cls}-{m.group(2)}'


def assert_split_open(split, test_key=''):  # 检查当前能否读指定的数据划分，训练流程用 train 和 val
    """Raise unless the split may be read. Test needs test_key == TEST_KEY (milestone M4)."""
    if split in OPEN_SPLITS:
        return
    if split == 'test' and test_key == TEST_KEY:
        return
    raise RuntimeError(f'TEST IS LOCKED: split {split!r} may not be read before milestone M4.')


def set_seed(seed=SEED):  # 设置 Python、NumPy 和 PyTorch 的随机种子
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def sha256_file(path):  # 分块计算文件指纹，用于核对预训练权重
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def save_json(obj, path):  # 把 Python 数据写成便于阅读的 JSON 文件
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2)


def load_json(path):  # 从 JSON 读取数据，例如读取图像标准化的均值和标准差
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def stop(msg):  # 其他脚本用这个函数把 STOP 提示交给系统并退出
    """Print a STOP line (the handoff's signal for Codex to stop and report) and exit."""
    sys.exit(f'STOP: {msg}')


def read_index(index_csv):  # 读取缓存构建使用的原始图像索引表
    """TDF-001 index (read-only): one row per (patient, sequence, slice) image."""
    return pd.read_csv(index_csv)

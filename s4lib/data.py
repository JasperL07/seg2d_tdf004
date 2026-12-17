"""Resizing, augmentation and the cached dataset for TDF-004 (identical to TDF-002).

Pre-processing (identical for every split; done once when a cache is built):
  image : PIL greyscale uint8 369 x 369 -> PIL bilinear resize to 224 x 224 -> uint8
  mask  : PIL greyscale -> value > 127 -> {0, 255} -> PIL bilinear resize to 224 x 224
          -> value > 127 -> {0, 1}            (= threshold 0.5 on the 0..1 scale)
Training-only augmentation (output stays 224 x 224), in this order:
  1. random scale s ~ Uniform(0.9, 1.1); image and mask resized 224 -> S = round(224 s)
     with the same bilinear rule as above (mask thresholded at 0.5 again)
  2. S > 224: random 224 x 224 window;  S < 224: placed at a random position on a
     224 x 224 canvas of zeros (image 0 = black, mask 0 = background)
  3. horizontal flip with probability 0.5 (image and mask together). No vertical flip.
Then x = (v / 255 - mean) / std  with mean, std of the 224 TRAINING images (TDF-002
norm_stats.json, the same file for every split and every model).
Every model receives the same 1-channel tensor; models that need 3 channels repeat it inside
the model (s4lib.models).
Random numbers come from torch, i.e. from the DataLoader worker's seeded generator.
"""
import os  # Python 标准库模块，这里用 os.path 拼接路径、检查文件是否存在

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from .common import NET_SIZE, ORIG_SIZE, assert_split_open, load_json

SCALE_MIN, SCALE_MAX = 0.9, 1.1
HFLIP_P = 0.5


def read_image(path):  # 构建缓存时读取原始灰度图并检查尺寸
    """JPEG -> uint8 (369, 369) greyscale."""
    a = np.asarray(Image.open(path).convert('L'), dtype=np.uint8)
    if a.shape != (ORIG_SIZE, ORIG_SIZE):
        raise ValueError(f'expected {(ORIG_SIZE, ORIG_SIZE)}, got {a.shape} for {path}')
    return a


def read_mask(path):  # 构建缓存时把原始标签图二值化，0 是背景，1 是前景
    """PNG -> uint8 (369, 369) in {0, 1} using threshold 0.5 (value > 127)."""
    a = np.asarray(Image.open(path).convert('L'), dtype=np.uint8)
    if a.shape != (ORIG_SIZE, ORIG_SIZE):
        raise ValueError(f'expected {(ORIG_SIZE, ORIG_SIZE)}, got {a.shape} for {path}')
    return (a > 127).astype(np.uint8)


def resize_image(a, size):  # 用双线性插值调整灰度图尺寸
    """uint8 (H, W) -> uint8 (size, size), PIL bilinear (anti-aliased when shrinking)."""
    return np.asarray(Image.fromarray(a).resize((size, size), Image.BILINEAR), dtype=np.uint8)


def resize_mask(m, size):  # 标签插值后重新二值化，使每个像素仍是 0 或 1
    """{0, 1} uint8 (H, W) -> {0, 1} uint8 (size, size): bilinear on 0/255, then > 127."""
    r = Image.fromarray((m * 255).astype(np.uint8)).resize((size, size), Image.BILINEAR)
    return (np.asarray(r, dtype=np.uint8) > 127).astype(np.uint8)


def augment_pair(img, msk, scale=None, flip=None):  # 对图像和标注做同样的随机变换，保证像素一一对应
    """Training augmentation on uint8 (224, 224) image and {0, 1} mask.
    scale / flip may be given (tests); otherwise drawn with torch's generator."""
    n = NET_SIZE
    if scale is None:
        scale = SCALE_MIN + (SCALE_MAX - SCALE_MIN) * torch.rand(1).item()
    s = int(round(n * scale))
    if s != n:
        img = resize_image(img, s)
        msk = resize_mask(msk, s)
    if s > n:  # 放大后随机裁回 n×n
        oy = int(torch.randint(0, s - n + 1, (1,)).item())
        ox = int(torch.randint(0, s - n + 1, (1,)).item())
        img = img[oy:oy + n, ox:ox + n]
        msk = msk[oy:oy + n, ox:ox + n]
    elif s < n:  # 缩小后随机放到 n×n 的零值画布中
        oy = int(torch.randint(0, n - s + 1, (1,)).item())
        ox = int(torch.randint(0, n - s + 1, (1,)).item())
        ci = np.zeros((n, n), np.uint8)
        cm = np.zeros((n, n), np.uint8)
        ci[oy:oy + s, ox:ox + s] = img
        cm[oy:oy + s, ox:ox + s] = msk
        img, msk = ci, cm
    if flip is None:
        flip = torch.rand(1).item() < HFLIP_P
    if flip:  # 图像与标注一起左右翻转
        img = img[:, ::-1]
        msk = msk[:, ::-1]
    return np.ascontiguousarray(img), np.ascontiguousarray(msk)


class CachedSeg(Dataset):  # 继承 PyTorch 的 Dataset，按索引从缓存中读取图像和分割标签
 
    def __init__(self, cache_dir, split, augment=False, subset=0, seed=42, test_key='',
                 stats_path=None):  # 读取样本索引、缓存路径和归一化统计，图像数组随后按需打开
        assert_split_open(split, test_key)  # 检查是否允许读取指定的数据集
        self.split = split  # 记录当前使用的是训练集 train、验证集 val 还是测试集 test
        # os.path.join 把目录和文件名拼成路径。例如 split 为 'train' 时，图像文件名为 train_img224.npy。
        self.p_img = os.path.join(cache_dir, f'{split}_img224.npy')
        self.p_msk = os.path.join(cache_dir, f'{split}_msk224.npy')
        p369 = os.path.join(cache_dir, f'{split}_msk369.npy')
        self.p_369 = p369 if os.path.isfile(p369) else None  # 有原始尺寸标签文件才保留路径
        meta = pd.read_csv(os.path.join(cache_dir, f'{split}_meta.csv'))  # 每行记录一张图的患者、序列等信息
        # 用只读内存映射查看数组的第 0 维（样本数），无需把所有图像读入内存。
        n_img = np.load(self.p_img, mmap_mode='r').shape[0]
        n_msk = np.load(self.p_msk, mmap_mode='r').shape[0]
        if len(meta) != n_img or len(meta) != n_msk:  # 元数据、图像和标签必须逐条对应
            raise RuntimeError(f'cache size mismatch for {split}')
        self.rows = np.arange(len(meta))  # 默认选中全部样本，行号从 0 开始
        if subset:  # 例如 subset=100 时随机抽取 100 个不重复的样本
            rng = np.random.default_rng(seed)
            self.rows = np.sort(rng.choice(len(meta), size=subset, replace=False))  # 固定种子抽样，之后按索引排序
        self.df = meta.iloc[self.rows].reset_index(drop=True)  # 保留选中的行，重新从 0 编号
        # 训练集和验证集都用训练集的均值和标准差，供 __getitem__ 标准化图像。
        stats = load_json(stats_path or os.path.join(cache_dir, 'norm_stats.json'))
        self.mean = float(stats['mean'])
        self.std = float(stats['std'])
        self.augment = augment  # 是否启用随机缩放、水平翻转等数据增强
        self._img = self._msk = self._m369 = None  # 各进程首次取样时再由 _open() 打开缓存

    def __getstate__(self):  # 把数据集传给 Windows 子进程时只传路径等信息，由子进程打开数组
        d = self.__dict__.copy()
        d['_img'] = d['_msk'] = d['_m369'] = None
        return d

    def _open(self):  # 首次读取时打开只读内存映射，之后直接复用
        if self._img is None:
            self._img = np.load(self.p_img, mmap_mode='r')
            self._msk = np.load(self.p_msk, mmap_mode='r')
            if self.p_369 is not None:
                self._m369 = np.load(self.p_369, mmap_mode='r')

    def __len__(self):  # 数据集里当前选中的样本数，供 len(dataset) 和 DataLoader 使用
        return len(self.rows)

    def mask369(self, items):  # 按验证索引取原始 369×369 标签，供 A 指标使用
        """Original-size {0,1} masks for dataset items (array of item indices)."""
        self._open()
        if self._m369 is None:
            raise RuntimeError(f'no 369 masks cached for split {self.split}')
        return np.asarray(self._m369[self.rows[np.asarray(items)]])

    def __getitem__(self, i):  # dataset[i] 调用这里，返回一张图、它的标注和数据集索引
        self._open()
        r = self.rows[i]  # 从当前子集的索引映射回原缓存的行号
        img = np.array(self._img[r])  # 取第 r 行的 224×224 灰度图
        msk = np.array(self._msk[r])  # 取同一行的分割标签
        if self.augment:
            img, msk = augment_pair(img, msk)  # 图像和标签做相同的变换，确保位置对齐
        x = (img.astype(np.float32) / 255.0 - self.mean) / self.std  # 灰度先缩放到 0～1，再做标准化
        y = msk.astype(np.float32)  # 损失函数接收浮点标签，像素值仍为 0 或 1
        return torch.from_numpy(x)[None], torch.from_numpy(y)[None], i  # [None] 加一个通道维，得到 [1, 224, 224]

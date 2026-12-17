"""ImageNet weights for TDF-004: the two allowed files, their checks, and how they are loaded.

Only these two files may be downloaded (approved by the user on 8 Dec 2026). fetch_weights.py
downloads them into weights\\ and checks them; training refuses to start if a check fails.
Both files are read with torch.load(..., weights_only=True): tensors only, no code is executed.

  Swin-T, ImageNet-1K (Microsoft, official Swin Transformer release v1.0.0)
    weights/swin_tiny_patch4_window7_224.pth, 114,342,173 bytes, full SHA-256 below
    (checked by Claude on 8 Dec 2026). Content: {'model': 190 tensors}.
  ResNet-50, ImageNet-1K, torchvision IMAGENET1K_V1
    weights/resnet50-0676ba61.pth, 102,530,333 bytes, full SHA-256 below (recorded by Codex on the
    user's PC on 8 Dec 2026; it starts with 0676ba61 as torchvision's file-name rule requires).
    Amendment TDF-004-A1: this is an old-format state_dict of 267 tensors: it has NO BatchNorm
    'num_batches_tracked' counters (53 of them; a fresh resnet50().state_dict() has 320 entries).
    PyTorch's BatchNorm loader accepts such files under strict=True and keeps the model's own counter
    (0 for a new model); this is exactly how torchvision itself loads this file. The counters only
    matter when BatchNorm momentum is None; torchvision uses momentum 0.1, so nothing changes.

Loading rules
  ResNet-50 (T3): the checkpoint is loaded into the dilated torchvision resnet50 with strict=True
    (dilation changes no weight shape), then the DeepLabV3 head is attached. The fc layer is
    dropped by IntermediateLayerGetter (not used): 265 of the 267 tensors reach the backbone.
  Swin-T (T2): the official Swin-Unet rule (networks/vision_transformer.py, SwinUnet.load_from):
    every checkpoint key 'layers.<i>.<rest>' is also copied to 'layers_up.<3-i>.<rest>' (decoder
    initialised by mirroring the encoder); then every key that exists in the model with the same
    shape is loaded (strict=False). Keys absent from the model (head, layers.2.blocks.2-5,
    downsample keys mapped to the decoder, layers.3 mapped to layers_up.0) are ignored, exactly as
    in the official code. Expected counts are fixed below; training STOPs if they differ.
"""
import os

import torch

from .common import WEIGHTS_DIR

SWIN_FILE = 'swin_tiny_patch4_window7_224.pth'
SWIN_URL = 'https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_tiny_patch4_window7_224.pth'
SWIN_SHA256 = '9f71c168d837d1b99dd1dc29e14990a7a9e8bdc5f673d46b04fe36fe15590ad3'
SWIN_BYTES = 114342173

RESNET_FILE = 'resnet50-0676ba61.pth'
RESNET_URL = 'https://download.pytorch.org/models/resnet50-0676ba61.pth'
RESNET_SHA256 = '0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a'
RESNET_BYTES = 102530333

# Expected loading counts (computed by Claude with the real Swin-T file and torchvision 0.24.1)
EXPECTED_SWIN = dict(n_checkpoint=190, n_loaded=217, n_loaded_encoder=130, n_loaded_decoder=87,
                     n_shape_mismatch=0, n_model_keys_not_loaded=21)
# The 21 keys left at their random initialisation are decoder-only layers with no encoder
# counterpart: layers_up.0 / layers_up.1-2 .upsample (PatchExpand), concat_back_dim.1-3,
# norm_up, up (FinalPatchExpand_X4) and output (1x1 conv).
# A1: 267 file tensors = 265 backbone tensors + fc.weight + fc.bias; 53 BatchNorm counters are not
# in the file and keep the model's own value (0).
EXPECTED_RESNET = dict(n_checkpoint=267, n_loaded=265, n_bn_counters_not_in_file=53)


def weight_path(name, weights_dir=WEIGHTS_DIR):
    return os.path.join(weights_dir, name)


def load_checkpoint(path):
    """Tensors only (weights_only=True): no code from the file is executed."""
    return torch.load(path, map_location='cpu', weights_only=True)


def load_resnet50_imagenet(resnet, path):
    """Load the torchvision ImageNet ResNet-50 file into `resnet` (strict). Returns a report dict."""
    sd = load_checkpoint(path)
    n_checkpoint = len(sd)                                    # counted before loading
    n_fc = sum(1 for k in sd if k.startswith('fc.'))
    model_keys = resnet.state_dict().keys()
    counters = [k for k in model_keys if k.endswith('num_batches_tracked')]
    n_counters_missing = sum(1 for k in counters if k not in sd)
    resnet.load_state_dict(sd, strict=True)
    other_missing = [k for k in model_keys if k not in sd and not k.endswith('num_batches_tracked')]
    if other_missing:
        raise RuntimeError(f'ResNet-50 file lacks model keys: {other_missing[:5]}')
    return dict(file=os.path.basename(path), n_checkpoint=n_checkpoint, n_loaded=n_checkpoint - n_fc,
                n_bn_counters_not_in_file=n_counters_missing,
                note='strict=True into resnet50; BatchNorm counters absent from the file keep the '
                     "model's value; fc.* dropped afterwards by IntermediateLayerGetter")


def load_swin_imagenet(swin_sys, path):
    """Official Swin-Unet loading rule into SwinTransformerSys `swin_sys`. Returns a report dict."""
    ckpt = load_checkpoint(path)
    if 'model' not in ckpt:
        raise RuntimeError(f'{path}: expected a dict with key "model" (official Swin-T release)')
    pre = ckpt['model']
    model_dict = swin_sys.state_dict()
    full = dict(pre)
    for k, v in pre.items():
        if k.startswith('layers.'):
            full['layers_up.' + str(3 - int(k[7:8])) + k[8:]] = v
    loaded, mismatch = {}, []
    for k, v in full.items():
        if k in model_dict:
            if tuple(v.shape) == tuple(model_dict[k].shape):
                loaded[k] = v
            else:
                mismatch.append(k)
    missing, unexpected = swin_sys.load_state_dict(loaded, strict=False)
    if unexpected:
        raise RuntimeError(f'unexpected keys while loading Swin-T: {unexpected[:5]}')
    return dict(file=os.path.basename(path), n_checkpoint=len(pre), n_loaded=len(loaded),
                n_loaded_encoder=sum(1 for k in loaded if not k.startswith('layers_up.')),
                n_loaded_decoder=sum(1 for k in loaded if k.startswith('layers_up.')),
                n_shape_mismatch=len(mismatch), shape_mismatch=mismatch,
                n_model_keys_not_loaded=len(missing), model_keys_not_loaded=list(missing))


def check_report(report, expected):  # 对比实际和预期的初始化报告，返回差异列表。U1 的预期字段为空
    """List of differences between a loading report and the expected counts (empty = OK)."""
    return [f'{k}: got {report.get(k)}, expected {v}' for k, v in expected.items() if report.get(k) != v]

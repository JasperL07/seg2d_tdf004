"""Unit tests for TDF-004 (no real data, no real weight files needed). Plain asserts, no pytest.

  python -m tests.test_tdf004
Prints PASS/FAIL per test; exit code 1 if any test fails.
"""
import math
import os
import sys
import tempfile
import traceback

import numpy as np
import pandas as pd
import torch

from s4lib.common import NET_SIZE, ORIG_SIZE, TEST_EXCLUDE, TEST_KEY, assert_split_open
from s4lib.data import augment_pair, resize_mask
from s4lib.engine import late_stop, make_optimizer, make_scheduler, warmup_poly_lambda
from s4lib.losses import BCEDiceLoss
from s4lib.metrics import confusion_counts, paper_style, scores_from_counts, summarise
from s4lib.models import EXPECTED_PARAMS, MODELS, build_model, count_parameters
from s4lib.models.deeplab import make_resnet50_dilated
from s4lib.models.swin_unet import SwinTransformerSys, SwinUnet, rearrange_expand
from s4lib import pretrained as P

RESULTS = []


def check(name):
    def deco(fn):
        def run():
            try:
                fn()
                RESULTS.append((name, True, ''))
            except Exception as e:  # noqa: BLE001
                RESULTS.append((name, False, f'{type(e).__name__}: {e}'))
                traceback.print_exc()
        return run
    return deco


def disc(size, cy, cx, r):
    yy, xx = np.mgrid[:size, :size]
    return ((yy - cy) ** 2 + (xx - cx) ** 2 <= r * r).astype(np.uint8)


@check('models: 1x224 -> 1x224 logits, expected parameter counts, finite gradients')
def t_models():
    for name in MODELS:
        torch.manual_seed(0)
        m, rep = build_model(name, 'scratch')
        assert count_parameters(m) == EXPECTED_PARAMS[name], (name, count_parameters(m))
        m.train()
        y = m(torch.randn(2, 1, NET_SIZE, NET_SIZE))
        assert y.shape == (2, 1, NET_SIZE, NET_SIZE), (name, y.shape)
        y.mean().backward()
        g = [p.grad for p in m.parameters() if p.grad is not None]
        assert g and all(torch.isfinite(t).all() for t in g), name
        assert sum(t.abs().sum().item() for t in g) > 0, name


@check('U-Net keeps the TDF-002 parameter names (E0 checkpoint loads)')
def t_unet_names():
    m, _ = build_model('unet')
    keys = set(m.state_dict())
    for k in ('in_conv.0.weight', 'down4.1.3.weight', 'up1.conv.0.weight', 'out_conv.0.weight', 'out_conv.0.bias'):
        assert k in keys, k


@check('Swin-Unet: rearrange = einops b h w (p1 p2 c) -> b (h p1) (w p2) c')
def t_rearrange():
    B, H, W, p, c = 1, 2, 3, 2, 5
    x = torch.arange(B * H * W * p * p * c, dtype=torch.float32).view(B, H, W, p * p * c)
    y = rearrange_expand(x, p)
    assert y.shape == (B, H * p, W * p, c)
    for h in range(H):
        for w in range(W):
            for p1 in range(p):
                for p2 in range(p):
                    want = x[0, h, w, (p1 * p + p2) * c:(p1 * p + p2 + 1) * c]
                    assert torch.equal(y[0, h * p + p1, w * p + p2], want)


@check('Swin-T loading rule: counts on a synthetic Swin-T checkpoint, decoder mirrors encoder')
def t_swin_load():
    torch.manual_seed(0)
    enc = SwinTransformerSys(depths=(2, 2, 6, 2))           # Swin-T encoder shapes
    skip = ('layers_up.', 'concat_back_dim.', 'norm_up.', 'up.', 'output.')
    sd = {k: v for k, v in enc.state_dict().items() if not k.startswith(skip)}
    sd['head.weight'] = torch.randn(1000, 768)
    sd['head.bias'] = torch.randn(1000)
    assert len(sd) == 190, len(sd)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, P.SWIN_FILE)
        torch.save({'model': sd}, path)
        model = SwinUnet()
        rep = P.load_swin_imagenet(model.swin_unet, path)
    assert P.check_report(rep, P.EXPECTED_SWIN) == [], P.check_report(rep, P.EXPECTED_SWIN)
    s = model.swin_unet.state_dict()
    assert torch.equal(s['layers.2.blocks.1.attn.qkv.weight'], sd['layers.2.blocks.1.attn.qkv.weight'])
    assert torch.equal(s['layers_up.1.blocks.0.attn.qkv.weight'], sd['layers.2.blocks.0.attn.qkv.weight'])
    assert torch.equal(s['layers_up.3.blocks.1.mlp.fc2.weight'], sd['layers.0.blocks.1.mlp.fc2.weight'])
    assert torch.equal(s['patch_embed.proj.weight'], sd['patch_embed.proj.weight'])


@check('ResNet-50 loading (A1): old-format file without BN counters, strict into the dilated backbone')
def t_resnet_load():
    import torchvision
    torch.manual_seed(0)
    full = torchvision.models.resnet50(weights=None).state_dict()
    # like the real torchvision file: a plain dict of 267 tensors, no num_batches_tracked, no metadata
    src = {k: v for k, v in full.items() if not k.endswith('num_batches_tracked')}
    assert len(full) == 320 and len(src) == 267
    with tempfile.TemporaryDirectory() as d:
        torch.save(src, os.path.join(d, P.RESNET_FILE))
        r = make_resnet50_dilated()
        rep = P.load_resnet50_imagenet(r, os.path.join(d, P.RESNET_FILE))
        assert P.check_report(rep, P.EXPECTED_RESNET) == [], rep
        counters = {int(m.num_batches_tracked) for m in r.modules() if isinstance(m, torch.nn.BatchNorm2d)}
        assert counters == {0}, counters
        m, rep2 = build_model('deeplabv3', 'imagenet', weights_dir=d)
    w = m.net.backbone.layer4[2].conv3.weight
    assert torch.equal(w, src['layer4.2.conv3.weight'])
    assert torch.equal(m.net.backbone.bn1.running_var, src['bn1.running_var'])
    assert rep2['n_loaded'] == 265 and rep2['n_bn_counters_not_in_file'] == 53


@check('build_model: ImageNet only for deeplabv3 / swin_unet')
def t_registry():
    for name in ('unet', 'unext'):
        try:
            build_model(name, 'imagenet')
        except ValueError:
            continue
        raise AssertionError(f'{name} accepted init=imagenet')


@check('schedule: warm-up 1 epoch, poly to 0 at epoch 40; SGD 0.01 m 0.9 wd 1e-4')
def t_sched():
    steps, epochs = 10, 40
    f = warmup_poly_lambda(steps, epochs)
    assert abs(f(0) - 1e-3) < 1e-12 and abs(f(steps) - 1.0) < 1e-12
    assert f(epochs * steps) == 0.0
    vals = [f(x) for x in range(steps, epochs * steps + 1)]
    assert all(a >= b for a, b in zip(vals, vals[1:]))
    assert 0.31 < f(29 * steps) < 0.33        # start of epoch 30: 32 % of the start LR
    assert 0.28 < f(30 * steps) < 0.30        # end of epoch 30: 29 %
    m = torch.nn.Linear(2, 1)
    o = make_optimizer(m)
    assert isinstance(o, torch.optim.SGD)
    g = o.param_groups[0]
    assert (g['lr'], g['momentum'], g['weight_decay']) == (0.01, 0.9, 1e-4)
    s = make_scheduler(o, steps, epochs)
    assert abs(o.param_groups[0]['lr'] - 1e-5) < 1e-12
    for _ in range(steps):
        o.step(); s.step()
    assert abs(o.param_groups[0]['lr'] - 0.01) < 1e-12


@check('late early stopping: never before 30; then stop when 5 epochs without a new best')
def t_late_stop():
    assert not late_stop(29, 1)
    assert late_stop(30, 22) and late_stop(30, 25)
    assert not late_stop(30, 26) and not late_stop(31, 30)
    assert late_stop(38, 33) and not late_stop(37, 33)
    assert not late_stop(40, 40)


@check('loss: values and limits')
def t_loss():
    f = BCEDiceLoss()
    g = torch.zeros(2, 1, 8, 8)
    g[:, :, 2:5, 2:5] = 1
    good = torch.where(g > 0, torch.tensor(20.0), torch.tensor(-20.0))
    assert f(good, g)[0].item() < 0.01
    assert f(-good, g)[0].item() > 10
    tot, bce, dl = f(torch.zeros(1, 1, 2, 2), torch.tensor([[[[1.0, 0.0], [0.0, 0.0]]]]))
    assert abs(bce.item() - math.log(2)) < 1e-6
    assert abs(dl.item() - 0.5) < 1e-6


@check('mask resize 369 -> 224 and augmentation keep image and mask aligned')
def t_data():
    m = disc(ORIG_SIZE, 180, 150, 30)
    r = resize_mask(m, NET_SIZE)
    ratio = r.sum() / (m.sum() * (NET_SIZE / ORIG_SIZE) ** 2)
    assert 0.9 < ratio < 1.1, ratio
    torch.manual_seed(1)
    m = disc(NET_SIZE, 100, 60, 20)
    img = m * 255
    for s in (0.9, 1.0, 1.1, None):
        for fl in (False, True, None):
            a, b = augment_pair(img.copy(), m.copy(), scale=s, flip=fl)
            assert a.shape == (NET_SIZE, NET_SIZE) and b.shape == (NET_SIZE, NET_SIZE)
            assert np.array_equal(a > 127, b > 0), 'image and mask not aligned'


@check('metrics: hand-made cases, patient-macro, paper-style mIoU/PPV')
def t_metrics():
    s = scores_from_counts([10, 0, 5, 0], [0, 0, 5, 3], [0, 10, 0, 0])
    assert np.allclose(s['dice'], [1.0, 0.0, 2 * 5 / 15, 0.0])
    assert np.allclose(s['iou'], [1.0, 0.0, 0.5, 0.0])
    per = pd.DataFrame({'pid': ['A', 'A', 'A', 'B'], 'dice369': [1, 1, 1, 0.0], 'iou369': [1, 1, 1, 0.0],
                        'precision369': [1, 1, 1, 0.0], 'recall369': [1, 1, 1, 0.0]})
    a = summarise(per, '369')
    assert abs(a['dice_image'] - 0.75) < 1e-9 and abs(a['dice_patient'] - 0.5) < 1e-9
    tn = ORIG_SIZE * ORIG_SIZE - 140 - 40 - 43
    b = paper_style(pd.DataFrame({'tp224': [140], 'fp224': [40], 'fn224': [43], 'tn224': [tn],
                                  'dice224': [280 / 363]}))
    assert abs(b['dsc'] - 0.7713) < 1e-3 and abs(b['miou'] - 0.8136) < 1e-3, b
    assert abs(b['ppv'] - 140 / 180) < 1e-9
    p = torch.zeros(1, 1, 10, 10, dtype=torch.bool)
    g = torch.zeros(1, 1, 10, 10, dtype=torch.bool)
    p[..., 0:4, 0:5] = True
    g[..., 2:6, 0:5] = True
    tp, fp, fn, tn = confusion_counts(p, g)
    assert (tp[0], fp[0], fn[0], tn[0]) == (10, 10, 10, 70)


@check('test duplicates: the two TEST_EXCLUDE rows are dropped')
def t_test_exclude():
    import build_cache
    rows = [dict(pid=p, sequence=s, slice=sl, img_path='x') for p, s, sl in TEST_EXCLUDE]
    rows += [dict(pid='BreaDM-Be-2102', sequence='VIBRANT+C4', slice=28, img_path='x'),
             dict(pid='BreaDM-Ma-9999', sequence='SUB2', slice=29, img_path='x')]
    out, n = build_cache.drop_test_duplicates(pd.DataFrame(rows), strict=False)
    assert n == 2 and len(out) == 2 and set(out.slice) == {28, 29}


@check('compare: paired bootstrap difference')
def t_bootstrap():
    import compare
    m, lo, hi = compare.bootstrap_diff([0.8, 0.7, 0.9, 0.6], [0.7, 0.6, 0.8, 0.5])
    assert abs(m - 0.1) < 1e-9 and abs(lo - 0.1) < 1e-9 and abs(hi - 0.1) < 1e-9
    m, lo, hi = compare.bootstrap_diff([1, 0, 1, 0], [0, 1, 0, 1])
    assert m == 0 and lo < 0 < hi


@check('test split is locked without the M4 key')
def t_lock():
    try:
        assert_split_open('test')
    except RuntimeError:
        assert_split_open('test', TEST_KEY)
        return
    raise AssertionError('test was not locked')


def main():
    for t in (t_models, t_unet_names, t_rearrange, t_swin_load, t_resnet_load, t_registry, t_sched,
              t_late_stop, t_loss, t_data, t_metrics, t_test_exclude, t_bootstrap, t_lock):
        t()
    for name, ok, msg in RESULTS:
        print(('PASS ' if ok else 'FAIL ') + name + (f'  -> {msg}' if msg else ''))
    n_fail = sum(not ok for _, ok, _ in RESULTS)
    print(f'{len(RESULTS) - n_fail}/{len(RESULTS)} tests passed')
    return 1 if n_fail else 0


if __name__ == '__main__':
    sys.exit(main())

"""Model registry for TDF-004.

build_model(name, init, weights_dir) returns (model, report):
  name : 'unet' | 'unext' | 'deeplabv3' | 'swin_unet'
  init : 'scratch'  -> the model's own random initialisation (after set_seed(42) in train.py)
         'imagenet' -> deeplabv3 / swin_unet only: the ImageNet file is loaded (s4lib.pretrained)
Every model takes x[B, 1, 224, 224] (normalised grey image) and returns logits[B, 1, 224, 224].
"""
from .. import pretrained as P
from .deeplab import build_deeplabv3, make_resnet50_dilated
from .swin_unet import build_swin_unet
from .unet import build_unet
from .unext import build_unext

MODELS = ('unet', 'unext', 'deeplabv3', 'swin_unet')
PRETRAINABLE = ('deeplabv3', 'swin_unet')

# Trainable parameters (checked by the unit tests and written to config.json)
EXPECTED_PARAMS = {'unet': 4_317_825, 'unext': 253_417, 'deeplabv3': 39_633_729, 'swin_unet': 27_168_132}


def build_model(name, init='scratch', weights_dir=P.WEIGHTS_DIR):  # 按配置创建模型，返回模型对象和初始化报告
    if name not in MODELS:
        raise ValueError(f'unknown model {name!r}')
    if init not in ('scratch', 'imagenet'):
        raise ValueError(f'unknown init {init!r}')
    if init == 'imagenet' and name not in PRETRAINABLE:
        raise ValueError(f'{name} has no ImageNet initialisation in TDF-004')
    report = dict(model=name, init=init)
    if name == 'unet':
        return build_unet(), report  # U1 在这里进入 unet.py
    if name == 'unext':
        return build_unext(), report
    if name == 'deeplabv3':
        resnet = make_resnet50_dilated()
        if init == 'imagenet':
            report.update(P.load_resnet50_imagenet(resnet, P.weight_path(P.RESNET_FILE, weights_dir)))
        return build_deeplabv3(resnet), report
    model = build_swin_unet()
    if init == 'imagenet':
        report.update(P.load_swin_imagenet(model.swin_unet, P.weight_path(P.SWIN_FILE, weights_dir)))
    return model, report


def expected_report(name, init):  # 返回预训练加载报告要核对的字段，U1 返回空字典
    if init != 'imagenet':
        return {}
    return P.EXPECTED_RESNET if name == 'deeplabv3' else P.EXPECTED_SWIN


def count_parameters(model):  # 把每个可训练张量的元素个数加起来
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

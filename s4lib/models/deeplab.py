"""DeepLabV3 with a dilated ResNet-50 backbone (torchvision), one output logit.

Construction (identical for T3 'imagenet' and T4 'scratch'; only the starting weights differ):
  resnet = torchvision.models.resnet50(weights=None, replace_stride_with_dilation=[False, True, True])
      -> output stride 8 (layer3 dilation 2, layer4 dilation 4), as torchvision's deeplabv3_resnet50
  [T3 only] the ImageNet IMAGENET1K_V1 weights (weights/resnet50-0676ba61.pth) are loaded into
      `resnet` with strict=True BEFORE the head is attached (s4lib.pretrained)
  backbone = IntermediateLayerGetter(resnet, {'layer4': 'out'})      (conv1 ... layer4; no avgpool/fc)
  model    = DeepLabV3(backbone, DeepLabHead(2048, 1), aux_classifier=None)
This is exactly torchvision's deeplabv3_resnet50(num_classes=1, aux_loss=False): 39,633,729 parameters.

Input: our 1-channel normalised image is repeated to 3 channels (x.repeat(1, 3, 1, 1)), so the
ImageNet stem conv (3 input channels) is used unchanged; the scratch model is built the same way.

Shapes for a 224 x 224 input (batch B):
  x.repeat           -> B x    3 x 224 x 224
  conv1 s2 + maxpool -> B x   64 x  56 x  56
  layer1             -> B x  256 x  56 x  56
  layer2 (s2)        -> B x  512 x  28 x  28
  layer3 (dil 2)     -> B x 1024 x  28 x  28
  layer4 (dil 4)     -> B x 2048 x  28 x  28
  ASPP (1x1, 3x3 dil 12/24/36, image pooling) + 1x1 proj + dropout 0.5 -> B x 256 x 28 x 28
  3x3 conv + BN + ReLU + 1x1 conv  -> B x 1 x 28 x 28
  bilinear up-sampling x8 (align_corners=False, inside torchvision) -> B x 1 x 224 x 224 (logits)
"""
import torch.nn as nn
import torchvision
from torchvision.models._utils import IntermediateLayerGetter
from torchvision.models.segmentation.deeplabv3 import DeepLabHead, DeepLabV3


def make_resnet50_dilated():
    return torchvision.models.resnet50(weights=None, replace_stride_with_dilation=[False, True, True])


class DeepLabV3R50(nn.Module):
    def __init__(self, resnet=None):
        super().__init__()
        resnet = resnet if resnet is not None else make_resnet50_dilated()
        backbone = IntermediateLayerGetter(resnet, return_layers={'layer4': 'out'})
        self.net = DeepLabV3(backbone, DeepLabHead(2048, 1), None) #骨干层：encoder 提取图像特征 输出层 

    def forward(self, x):
        if x.size(1) == 1:
            x = x.repeat(1, 3, 1, 1) #如果不是rgb 把图片复制三次
        return self.net(x)['out']


def build_deeplabv3(resnet=None):
    return DeepLabV3R50(resnet)

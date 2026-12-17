"""U-Net exactly as in TDF-002 (the authors' repository, Segmentation task/unet/src/unet.py).

  in_channels = 1, num_classes = 1 (one logit), base_c = 32, bilinear = True
  4,317,825 parameters. Used by U1 (new recipe) and to evaluate E0 (TDF-002 R2 best.pt):
  the module and parameter names are identical to TDF-002, so E0's checkpoint loads directly.

             [  2  ,  1  , 224 , 224 ]
                ↑     ↑     ↑     ↑
                B     C     H     W

B = Batch Size    一批有多少张图片
C = Channels      通道数
H = Height        图片高度
W = Width         图片宽度 

Shapes for a 224 x 224 input (batch B):
  in_conv  -> B x  32 x 224 x 224
  down1    -> B x  64 x 112 x 112
  down2    -> B x 128 x  56 x  56
  down3    -> B x 256 x  28 x  28
  down4    -> B x 256 x  14 x  14   (512 // 2 because bilinear)
  up1      -> B x 128 x  28 x  28   (+ skip from down3)
  up2      -> B x  64 x  56 x  56   (+ skip from down2)
  up3      -> B x  32 x 112 x 112   (+ skip from down1)
  up4      -> B x  32 x 224 x 224   (+ skip from in_conv)
  out_conv -> B x   1 x 224 x 224   (logits)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Sequential):  # 两次卷积、批归一化和 ReLU，提取特征且保持高宽
    def __init__(self, in_channels, out_channels, mid_channels=None):
        if mid_channels is None:  # 默认让第一次卷积的输出通道数等于最终通道数
            mid_channels = out_channels
        super().__init__(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),  # 看周围 3×3，补边保持高宽
            nn.BatchNorm2d(mid_channels),  # 按batch归一化并做可学习的缩放和平移
            nn.ReLU(inplace=True),  # 把负数变成 0，为网络引入非线性
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
"""
csdn网站 为什么relu的负数部分是0？
转置卷积？
"""

class Down(nn.Sequential):  # 编码器的一层，先缩小空间尺寸，再提取特征 下采样
    def __init__(self, in_channels, out_channels):
        super().__init__(nn.MaxPool2d(2, stride=2), DoubleConv(in_channels, out_channels))  # 池化让高宽各减半


class Up(nn.Module):  # 解码器的一层，放大特征并和编码器同尺度的特征合并 上采样
    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()
        if bilinear:  # U1 使用双线性插值，放大操作本身没有可训练权重
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:  # 可选的转置卷积使用可训练权重做上采样
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels) #转置卷积 原理？

    def forward(self, x1, x2):  # x1 来自更深层，x2 是编码器保存下来供跳跃连接的特征
        x1 = self.up(x1)  # 先把 x1 放大到接近 x2 的高宽
        diff_y = x2.size(2) - x1.size(2)
        diff_x = x2.size(3) - x1.size(3)
        x1 = F.pad(x1, [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2])  # 对齐高宽
        return self.conv(torch.cat([x2, x1], dim=1))  # 沿通道拼接，再用卷积融合两份信息 c的位置是1 所以按照c来拼接


class OutConv(nn.Sequential):  # 用 1×1 卷积把局部特征映射为每个像素的分类分数 输出最终预测
    def __init__(self, in_channels, num_classes):
        super().__init__(nn.Conv2d(in_channels, num_classes, kernel_size=1))


class UNet(nn.Module): #创建网络各个层
    def __init__(self, in_channels=1, num_classes=1, bilinear=True, base_c=32):  # 建好所有层，等 forward 再喂数据
        super().__init__()
        self.in_conv = DoubleConv(in_channels, base_c)
        self.down1 = Down(base_c, base_c * 2)
        self.down2 = Down(base_c * 2, base_c * 4)
        self.down3 = Down(base_c * 4, base_c * 8)
        factor = 2 if bilinear else 1  # 双线性分支使用较少的瓶颈和解码通道，和后续拼接匹配
        self.down4 = Down(base_c * 8, base_c * 16 // factor)
        self.up1 = Up(base_c * 16, base_c * 8 // factor, bilinear)
        self.up2 = Up(base_c * 8, base_c * 4 // factor, bilinear)
        self.up3 = Up(base_c * 4, base_c * 2 // factor, bilinear)
        self.up4 = Up(base_c * 2, base_c, bilinear)
        self.out_conv = OutConv(base_c, num_classes)

    def forward(self, x):  # model(x) 会调用这里。张量顺序为 [批大小, 通道数, 高, 宽]
        x1 = self.in_conv(x)  # 32×224×224
        x2 = self.down1(x1)  # 64×112×112
        x3 = self.down2(x2)  # 128×56×56
        x4 = self.down3(x3)  # 256×28×28
        x5 = self.down4(x4)  # 256×14×14，最深层
        x = self.up1(x5, x4)  # 128×28×28，同时取回 x4 的细节
        x = self.up2(x, x3)  # 64×56×56
        x = self.up3(x, x2)  # 32×112×112
        x = self.up4(x, x1)  # 32×224×224
        return self.out_conv(x)  # [B, 1, 224, 224]，每个像素返回一个原始分数 logit


def build_unet():  # 用项目统一的尺寸配置创建 U-Net，U1 从模型注册入口调用它 
    return UNet(in_channels=1, num_classes=1, bilinear=True, base_c=32)

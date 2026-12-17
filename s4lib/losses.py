"""Loss for TDF-004 (unchanged from TDF-002): L = BCE + DiceLoss, weights 1 : 1.

  BCE      = mean over all pixels of the batch of
             -[g log s(z) + (1 - g) log(1 - s(z))]        (s = sigmoid, z = logit)
  DiceLoss = 1 - mean over images i of
             (2 * sum(p_i * g_i) + 1) / (sum(p_i) + sum(g_i) + 1)    (p = s(z), smooth = 1)

Computed in float32 even when the forward pass ran in float16 (AMP).
Returns (total, bce, dice_loss); the last two are detached, for logging.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class BCEDiceLoss(nn.Module):
    def __init__(self, smooth=1.0):  # 记录计算 soft Dice 时加到分子和分母的平滑量
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, target):  # 输入同形状的像素分数与 0/1 标签，输出三个标量
        logits = logits.float()  # 前向可用混合精度，损失计算转回 float32
        target = target.float()
        bce = F.binary_cross_entropy_with_logits(logits, target)  # 用原始分数直接计算像素分类误差
        p = torch.sigmoid(logits)  # 把分数变为 0～1 的前景概率，用于 soft Dice
        dims = tuple(range(1, logits.dim()))  # 保留批维，沿通道、高、宽求和
        inter = (p * target).sum(dims)  # 每张图中，真实前景位置的预测概率之和
        denom = p.sum(dims) + target.sum(dims)  # 预测的前景总量加上标注的前景像素数
        dice = (2.0 * inter + self.smooth) / (denom + self.smooth)
        dice_loss = 1.0 - dice.mean()  # 重叠越好，Dice 越高，这部分损失越小
        return bce + dice_loss, bce.detach(), dice_loss.detach()  # 总损失用于反传，两项分开只供日志

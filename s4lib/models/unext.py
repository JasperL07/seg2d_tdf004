"""UNeXt as the BreastDM authors trained it, re-written in plain PyTorch (no timm, no mmcv).

Source: github.com/smallboy-code/Breast-cancer-dataset, 'Segmentation task/UNeXt-pytorch-main/
archs.py', class UNext. The authors edited the official UNeXt (Valanarasu & Patel, MICCAI 2022)
down to the small configuration (identical to the official UNext_S): conv channels 8/16/32,
token dims 64/128, one shifted-MLP block per stage, drop_path 0 (all DropPath = Identity).
Layer names, operations and initialisation follow that file line by line. The ONLY changes:
  * encoder1 takes in_channels = 1 (the authors hard-coded 3; our input is one grey image)
  * the unused attributes (soft = Softmax, num_heads, qkv_bias, sr_ratios) are left out:
    they have no parameters and are never called.

Shapes for a 224 x 224 input (batch B):
  encoder1+BN, maxpool 2, ReLU  -> t1: B x   8 x 112 x 112
  encoder2+BN, maxpool 2, ReLU  -> t2: B x  16 x  56 x  56
  encoder3+BN, maxpool 2, ReLU  -> t3: B x  32 x  28 x  28
  patch_embed3 (3x3 conv s2) + shifted-MLP block1 + norm3 -> t4: B x 64 x 14 x 14
  patch_embed4 (3x3 conv s2) + shifted-MLP block2 + norm4 -> B x 128 x 7 x 7   (bottleneck)
  decoder1+BN, x2 up, ReLU, + t4 -> B x 64 x 14 x 14 -> dblock1 + dnorm3
  decoder2+BN, x2 up, ReLU, + t3 -> B x 32 x 28 x 28 -> dblock2 + dnorm4
  decoder3+BN, x2 up, ReLU, + t2 -> B x 16 x  56 x  56
  decoder4+BN, x2 up, ReLU, + t1 -> B x  8 x 112 x 112
  decoder5,    x2 up, ReLU       -> B x  8 x 224 x 224
  final 1x1 conv                 -> B x  1 x 224 x 224   (logits)
Up-sampling: F.interpolate(scale 2, bilinear, align_corners=False) as in the authors' file.

Shifted MLP (one block, token dim C, mlp_ratio 1):
  y = x + MLP(LayerNorm(x));  MLP: shift along H (5 channel groups rolled by -2..2 rows)
  -> fc1 (C->C) -> depth-wise 3x3 conv -> GELU -> shift along W -> fc2 (C->C)
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _init_like_authors(m):
    """The authors' _init_weights (applied inside shiftmlp, shiftedBlock, OverlapPatchEmbed)."""
    if isinstance(m, nn.Linear):
        nn.init.trunc_normal_(m.weight, std=.02)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.LayerNorm):
        nn.init.constant_(m.bias, 0)
        nn.init.constant_(m.weight, 1.0)
    elif isinstance(m, nn.Conv2d):
        fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
        fan_out //= m.groups
        m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
        if m.bias is not None:
            m.bias.data.zero_()


class DWConv(nn.Module):
    def __init__(self, dim=768):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, bias=True, groups=dim)

    def forward(self, x, H, W):
        B, N, C = x.shape
        x = x.transpose(1, 2).view(B, C, H, W)
        x = self.dwconv(x)
        x = x.flatten(2).transpose(1, 2)
        return x


class shiftmlp(nn.Module):  # noqa: N801  (authors' class name kept)
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU,
                 drop=0., shift_size=5):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.dim = in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.dwconv = DWConv(hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)
        self.shift_size = shift_size
        self.pad = shift_size // 2
        self.apply(_init_like_authors)

    def _shift(self, x, H, W, dim):
        """Split channels into shift_size groups and roll group g by (g - pad) along `dim`."""
        B, N, C = x.shape
        xn = x.transpose(1, 2).view(B, C, H, W).contiguous()
        xn = F.pad(xn, (self.pad, self.pad, self.pad, self.pad), 'constant', 0)
        xs = torch.chunk(xn, self.shift_size, 1)
        x_shift = [torch.roll(x_c, shift, dim) for x_c, shift in zip(xs, range(-self.pad, self.pad + 1))]
        x_cat = torch.cat(x_shift, 1)
        x_cat = torch.narrow(x_cat, 2, self.pad, H)
        x_s = torch.narrow(x_cat, 3, self.pad, W)
        x_s = x_s.reshape(B, C, H * W).contiguous()
        return x_s.transpose(1, 2)

    def forward(self, x, H, W):
        x = self.fc1(self._shift(x, H, W, 2))      # shift along H (rows)
        x = self.dwconv(x, H, W)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(self._shift(x, H, W, 3))      # shift along W (columns)
        x = self.drop(x)
        return x


class shiftedBlock(nn.Module):  # noqa: N801
    def __init__(self, dim, mlp_ratio=1., drop=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.drop_path = nn.Identity()               # drop_path_rate = 0 in the authors' model
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = shiftmlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer,
                            drop=drop)
        self.apply(_init_like_authors)

    def forward(self, x, H, W):
        return x + self.drop_path(self.mlp(self.norm2(x), H, W))


class OverlapPatchEmbed(nn.Module):
    def __init__(self, patch_size=3, stride=2, in_chans=3, embed_dim=768):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=stride,
                              padding=(patch_size // 2, patch_size // 2))
        self.norm = nn.LayerNorm(embed_dim)
        self.apply(_init_like_authors)

    def forward(self, x):
        x = self.proj(x)
        _, _, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x, H, W


class UNext(nn.Module):
    """The authors' UNext (small configuration). embed_dims = [32, 64, 128]."""

    def __init__(self, num_classes=1, in_channels=1, embed_dims=(32, 64, 128),
                 norm_layer=nn.LayerNorm):
        super().__init__()
        self.encoder1 = nn.Conv2d(in_channels, 8, 3, stride=1, padding=1)
        self.encoder2 = nn.Conv2d(8, 16, 3, stride=1, padding=1)
        self.encoder3 = nn.Conv2d(16, 32, 3, stride=1, padding=1)
        self.ebn1 = nn.BatchNorm2d(8)
        self.ebn2 = nn.BatchNorm2d(16)
        self.ebn3 = nn.BatchNorm2d(32)
        self.norm3 = norm_layer(embed_dims[1])
        self.norm4 = norm_layer(embed_dims[2])
        self.dnorm3 = norm_layer(64)
        self.dnorm4 = norm_layer(32)
        self.block1 = nn.ModuleList([shiftedBlock(dim=embed_dims[1], mlp_ratio=1, norm_layer=norm_layer)])
        self.block2 = nn.ModuleList([shiftedBlock(dim=embed_dims[2], mlp_ratio=1, norm_layer=norm_layer)])
        self.dblock1 = nn.ModuleList([shiftedBlock(dim=embed_dims[1], mlp_ratio=1, norm_layer=norm_layer)])
        self.dblock2 = nn.ModuleList([shiftedBlock(dim=embed_dims[0], mlp_ratio=1, norm_layer=norm_layer)])
        self.patch_embed3 = OverlapPatchEmbed(patch_size=3, stride=2, in_chans=embed_dims[0],
                                              embed_dim=embed_dims[1])
        self.patch_embed4 = OverlapPatchEmbed(patch_size=3, stride=2, in_chans=embed_dims[1],
                                              embed_dim=embed_dims[2])
        self.decoder1 = nn.Conv2d(128, 64, 3, stride=1, padding=1)
        self.decoder2 = nn.Conv2d(64, 32, 3, stride=1, padding=1)
        self.decoder3 = nn.Conv2d(32, 16, 3, stride=1, padding=1)
        self.decoder4 = nn.Conv2d(16, 8, 3, stride=1, padding=1)
        self.decoder5 = nn.Conv2d(8, 8, 3, stride=1, padding=1)
        self.dbn1 = nn.BatchNorm2d(64)
        self.dbn2 = nn.BatchNorm2d(32)
        self.dbn3 = nn.BatchNorm2d(16)
        self.dbn4 = nn.BatchNorm2d(8)
        self.final = nn.Conv2d(8, num_classes, kernel_size=1)

    @staticmethod
    def _up(x):
        return F.interpolate(x, scale_factor=(2, 2), mode='bilinear')

    def forward(self, x):
        B = x.shape[0]
        # ---- encoder: conv stages
        out = F.relu(F.max_pool2d(self.ebn1(self.encoder1(x)), 2, 2))
        t1 = out
        out = F.relu(F.max_pool2d(self.ebn2(self.encoder2(out)), 2, 2))
        t2 = out
        out = F.relu(F.max_pool2d(self.ebn3(self.encoder3(out)), 2, 2))
        t3 = out
        # ---- tokenized MLP stage
        out, H, W = self.patch_embed3(out)
        for blk in self.block1:
            out = blk(out, H, W)
        out = self.norm3(out)
        out = out.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        t4 = out
        # ---- bottleneck
        out, H, W = self.patch_embed4(out)
        for blk in self.block2:
            out = blk(out, H, W)
        out = self.norm4(out)
        out = out.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        # ---- decoder
        out = F.relu(self._up(self.dbn1(self.decoder1(out))))
        out = torch.add(out, t4)
        _, _, H, W = out.shape
        out = out.flatten(2).transpose(1, 2)
        for blk in self.dblock1:
            out = blk(out, H, W)
        out = self.dnorm3(out)
        out = out.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        out = F.relu(self._up(self.dbn2(self.decoder2(out))))
        out = torch.add(out, t3)
        _, _, H, W = out.shape
        out = out.flatten(2).transpose(1, 2)
        for blk in self.dblock2:
            out = blk(out, H, W)
        out = self.dnorm4(out)
        out = out.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        out = F.relu(self._up(self.dbn3(self.decoder3(out))))
        out = torch.add(out, t2)
        out = F.relu(self._up(self.dbn4(self.decoder4(out))))
        out = torch.add(out, t1)
        out = F.relu(self._up(self.decoder5(out)))
        return self.final(out)


def build_unext():
    return UNext(num_classes=1, in_channels=1)

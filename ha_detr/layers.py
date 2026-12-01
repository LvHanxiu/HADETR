# Ultralytics YOLO, AGPL-3.0 license.
# HA-DETR inference extraction, modified 2026-12-01.

from collections import OrderedDict

import torch
import torch.nn as nn


# Source: ultralytics/nn/modules/conv.py

def autopad(k, p=None, d=1):
    if d > 1:
        k = (
            d * (k - 1) + 1
            if isinstance(k, int)
            else [d * (x - 1) + 1 for x in k]
        )
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p


class Conv(nn.Module):
    default_act = nn.SiLU()

    def __init__(
        self, c1, c2, k=1, s=1, p=None,
        g=1, d=1, act=True
    ):
        super().__init__()
        self.conv = nn.Conv2d(
            c1, c2, k, s, autopad(k, p, d),
            groups=g, dilation=d, bias=False
        )
        self.bn = nn.BatchNorm2d(c2)
        self.act = (
            self.default_act if act is True
            else act if isinstance(act, nn.Module)
            else nn.Identity()
        )

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class RepConv(nn.Module):
    """Retain the unfused branches stored in original checkpoints."""

    default_act = nn.SiLU()

    def __init__(
        self, c1, c2, k=3, s=1, p=1,
        g=1, d=1, act=True, bn=False, deploy=False
    ):
        super().__init__()
        assert k == 3 and p == 1

        self.g = g
        self.c1 = c1
        self.c2 = c2
        self.act = (
            self.default_act if act is True
            else act if isinstance(act, nn.Module)
            else nn.Identity()
        )

        self.bn = (
            nn.BatchNorm2d(num_features=c1)
            if bn and c2 == c1 and s == 1
            else None
        )
        self.conv1 = Conv(c1, c2, k, s, p=p, g=g, act=False)
        self.conv2 = Conv(
            c1, c2, 1, s, p=p - k // 2,
            g=g, act=False
        )

    def forward(self, x):
        id_out = 0 if self.bn is None else self.bn(x)
        return self.act(self.conv1(x) + self.conv2(x) + id_out)


class Concat(nn.Module):
    def __init__(self, dimension=1):
        super().__init__()
        self.d = dimension

    def forward(self, x):
        return torch.cat(x, self.d)


# Source: ultralytics/nn/modules/block.py

def get_activation(act: str, inpace: bool = True):
    act = act.lower()

    if act == 'silu':
        m = nn.SiLU()
    elif act == 'relu':
        m = nn.ReLU()
    elif act == 'leaky_relu':
        m = nn.LeakyReLU()
    elif act == 'silu':
        m = nn.SiLU()
    elif act == 'gelu':
        m = nn.GELU()
    elif act is None:
        m = nn.Identity()
    elif isinstance(act, nn.Module):
        m = act
    else:
        raise RuntimeError('')

    if hasattr(m, 'inplace'):
        m.inplace = inpace

    return m


class ConvNormLayer(nn.Module):
    def __init__(
        self, ch_in, ch_out, kernel_size, stride,
        padding=None, bias=False, act=None
    ):
        super().__init__()
        self.conv = nn.Conv2d(
            ch_in,
            ch_out,
            kernel_size,
            stride,
            padding=(
                (kernel_size - 1) // 2
                if padding is None else padding
            ),
            bias=bias
        )
        self.norm = nn.BatchNorm2d(ch_out)
        self.act = (
            nn.Identity() if act is None
            else get_activation(act)
        )

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(
        self, ch_in, ch_out, stride,
        shortcut, act='relu', variant='d'
    ):
        super().__init__()
        self.shortcut = shortcut

        if not shortcut:
            if variant == 'd' and stride == 2:
                self.short = nn.Sequential(OrderedDict([
                    (
                        'pool',
                        nn.AvgPool2d(2, 2, 0, ceil_mode=True)
                    ),
                    (
                        'conv',
                        ConvNormLayer(ch_in, ch_out, 1, 1)
                    )
                ]))
            else:
                self.short = ConvNormLayer(
                    ch_in, ch_out, 1, stride
                )

        self.branch2a = ConvNormLayer(
            ch_in, ch_out, 3, stride, act=act
        )
        self.branch2b = ConvNormLayer(
            ch_out, ch_out, 3, 1, act=None
        )
        self.act = (
            nn.Identity() if act is None
            else get_activation(act)
        )

    def forward(self, x):
        out = self.branch2a(x)
        out = self.branch2b(out)

        if self.shortcut:
            short = x
        else:
            short = self.short(x)

        out = out + short
        return self.act(out)


class RepC3(nn.Module):
    def __init__(self, c1, c2, n=3, e=1.0):
        super().__init__()
        c_ = int(c2 * e)

        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.m = nn.Sequential(
            *[RepConv(c_, c_) for _ in range(n)]
        )
        self.cv3 = (
            Conv(c_, c2, 1, 1)
            if c_ != c2 else nn.Identity()
        )

    def forward(self, x):
        return self.cv3(self.m(self.cv1(x)) + self.cv2(x))


class Blocks(nn.Module):
    def __init__(
        self, ch_in, ch_out, block, count,
        stage_num, act='relu', variant='d'
    ):
        super().__init__()
        self.blocks = nn.ModuleList()

        for i in range(count):
            self.blocks.append(block(
                ch_in,
                ch_out,
                stride=2 if i == 0 and stage_num != 2 else 1,
                shortcut=i != 0,
                act=act,
                variant=variant
            ))
            if i == 0:
                ch_in = ch_out * block.expansion

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


# Source: ultralytics/nn/extra_modules/block.py

class Partial_conv3(nn.Module):
    def __init__(self, dim, n_div=4, forward='split_cat'):
        super().__init__()

        self.dim_conv3 = dim // n_div
        self.dim_untouched = dim - self.dim_conv3
        self.partial_conv3 = nn.Conv2d(
            self.dim_conv3, self.dim_conv3,
            3, 1, 1, bias=False
        )

        if forward == 'slicing':
            self.forward = self.forward_slicing
        elif forward == 'split_cat':
            self.forward = self.forward_split_cat
        else:
            raise NotImplementedError

    def forward_slicing(self, x):
        x = x.clone()
        x[:, :self.dim_conv3, :, :] = self.partial_conv3(
            x[:, :self.dim_conv3, :, :]
        )
        return x

    def forward_split_cat(self, x):
        x1, x2 = torch.split(
            x,
            [self.dim_conv3, self.dim_untouched],
            dim=1
        )
        x1 = self.partial_conv3(x1)
        return torch.cat((x1, x2), 1)


class Faster_Block(nn.Module):
    def __init__(
        self,
        inc,
        dim,
        n_div=4,
        mlp_ratio=2,
        drop_path=0.1,
        layer_scale_init_value=0.0,
        pconv_fw_type='split_cat'
    ):
        super().__init__()

        self.dim = dim
        self.mlp_ratio = mlp_ratio
        self.n_div = n_div

        # DropPath is an identity operation during inference.
        self.drop_path = nn.Identity()

        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            Conv(dim, mlp_hidden_dim, 1),
            nn.Conv2d(mlp_hidden_dim, dim, 1, bias=False)
        )

        self.spatial_mixing = Partial_conv3(
            dim, n_div, pconv_fw_type
        )

        self.adjust_channel = None
        if inc != dim:
            self.adjust_channel = Conv(inc, dim, 1)

        if layer_scale_init_value > 0:
            self.layer_scale = nn.Parameter(
                layer_scale_init_value * torch.ones(dim),
                requires_grad=True
            )
            self.forward = self.forward_layer_scale
        else:
            self.forward = self.forward

    def forward(self, x):
        if self.adjust_channel is not None:
            x = self.adjust_channel(x)

        shortcut = x
        x = self.spatial_mixing(x)
        return shortcut + self.drop_path(self.mlp(x))

    def forward_layer_scale(self, x):
        shortcut = x
        x = self.spatial_mixing(x)
        x = shortcut + self.drop_path(
            self.layer_scale.unsqueeze(-1).unsqueeze(-1)
            * self.mlp(x)
        )
        return x


class Partial_conv3_Rep(Partial_conv3):
    def __init__(self, dim, n_div=4, forward='split_cat'):
        super().__init__(dim, n_div, forward)

        self.partial_conv3 = RepConv(
            self.dim_conv3,
            self.dim_conv3,
            k=3,
            act=False,
            bn=False
        )


class Faster_Block_Rep(Faster_Block):
    def __init__(
        self,
        inc,
        dim,
        n_div=4,
        mlp_ratio=2,
        drop_path=0.1,
        layer_scale_init_value=0,
        pconv_fw_type='split_cat'
    ):
        super().__init__(
            inc,
            dim,
            n_div,
            mlp_ratio,
            drop_path,
            layer_scale_init_value,
            pconv_fw_type
        )

        self.spatial_mixing = Partial_conv3_Rep(
            dim, n_div, pconv_fw_type
        )


class HAREBlock(BasicBlock):
    def __init__(
        self, ch_in, ch_out, stride,
        shortcut, act='relu', variant='d'
    ):
        super().__init__(
            ch_in, ch_out, stride, shortcut, act, variant
        )
        self.branch2b = Faster_Block_Rep(ch_out, ch_out)


# Source: ultralytics/nn/extra_modules/CTrans.py
# Original CTrans.py author: Haonan Wang.

class GetIndexOutput(nn.Module):
    def __init__(self, index):
        super().__init__()
        self.index = index

    def forward(self, x):
        return x[self.index]

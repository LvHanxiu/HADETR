import numbers

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import Conv

def to_3d(x):
    return x.flatten(2).transpose(1, 2)


def to_4d(x, h, w):
    return x.transpose(1, 2).reshape(
        x.shape[0], x.shape[2], h, w
    )


class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()

        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)

        normalized_shape = torch.Size(normalized_shape)
        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight


class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()

        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)

        normalized_shape = torch.Size(normalized_shape)
        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (
            (x - mu) / torch.sqrt(sigma + 1e-5)
            * self.weight + self.bias
        )


class SELayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super().__init__()

        if LayerNorm_type == 'BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)


class SEFN(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super().__init__()

        hidden_features = int(dim * ffn_expansion_factor)

        self.project_in = nn.Conv2d(
            dim, hidden_features * 2,
            kernel_size=1, bias=bias
        )
        self.fusion = nn.Conv2d(
            hidden_features + dim,
            hidden_features,
            kernel_size=1,
            bias=bias
        )
        self.dwconv_afterfusion = nn.Conv2d(
            hidden_features,
            hidden_features,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=hidden_features,
            bias=bias
        )
        self.dwconv = nn.Conv2d(
            hidden_features * 2,
            hidden_features * 2,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=hidden_features * 2,
            bias=bias
        )
        self.project_out = nn.Conv2d(
            hidden_features, dim,
            kernel_size=1, bias=bias
        )

        self.avg_pool = nn.AvgPool2d(kernel_size=2, stride=2)
        self.conv = nn.Sequential(
            nn.Conv2d(
                dim, dim, kernel_size=3,
                stride=1, padding=1, bias=True
            ),
            SELayerNorm(dim, 'WithBias'),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                dim, dim, kernel_size=3,
                stride=1, padding=1, bias=True
            ),
            SELayerNorm(dim, 'WithBias'),
            nn.ReLU(inplace=True)
        )
        self.upsample = nn.Upsample(scale_factor=2)

    def forward(self, x, spatial):
        x = self.project_in(x)

        y = self.avg_pool(spatial)
        y = self.conv(y)
        y = self.upsample(y)

        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x1 = self.fusion(torch.cat((x1, y), dim=1))
        x1 = self.dwconv_afterfusion(x1)

        x = F.gelu(x1) * x2
        return self.project_out(x)


class LayerNorm2d(nn.LayerNorm):
    def forward(self, x):
        x = x.permute(0, 2, 3, 1).contiguous()
        x = F.layer_norm(
            x,
            self.normalized_shape,
            self.weight,
            self.bias,
            self.eps
        )
        return x.permute(0, 3, 1, 2).contiguous()


class MonaOp(nn.Module):
    def __init__(self, in_features):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_features, in_features,
            kernel_size=3, padding=1,
            groups=in_features
        )
        self.conv2 = nn.Conv2d(
            in_features, in_features,
            kernel_size=5, padding=2,
            groups=in_features
        )
        self.conv3 = nn.Conv2d(
            in_features, in_features,
            kernel_size=7, padding=3,
            groups=in_features
        )
        self.projector = nn.Conv2d(
            in_features, in_features, kernel_size=1
        )

    def forward(self, x):
        identity = x

        conv1_x = self.conv1(x)
        conv2_x = self.conv2(x)
        conv3_x = self.conv3(x)

        x = (conv1_x + conv2_x + conv3_x) / 3.0 + identity

        identity = x
        x = self.projector(x)

        return identity + x


class Mona(nn.Module):
    def __init__(self, in_dim):
        super().__init__()

        self.project1 = nn.Conv2d(in_dim, 64, 1)
        self.nonlinear = F.gelu
        self.project2 = nn.Conv2d(64, in_dim, 1)

        self.dropout = nn.Dropout(p=0.1)
        self.adapter_conv = MonaOp(64)

        self.norm = LayerNorm2d(in_dim)
        self.gamma = nn.Parameter(
            torch.ones(in_dim, 1, 1) * 1e-6
        )
        self.gammax = nn.Parameter(
            torch.ones(in_dim, 1, 1)
        )

    def forward(self, x, hw_shapes=None):
        identity = x
        x = self.norm(x) * self.gamma + x * self.gammax

        project1 = self.project1(x)
        project1 = self.adapter_conv(project1)

        nonlinear = self.nonlinear(project1)
        nonlinear = self.dropout(nonlinear)
        project2 = self.project2(nonlinear)

        return identity + project2


class LayerNorm(nn.Module):
    def __init__(
        self,
        normalized_shape,
        eps=1e-6,
        data_format='channels_first'
    ):
        super().__init__()

        self.weight = nn.Parameter(
            torch.ones(normalized_shape)
        )
        self.bias = nn.Parameter(
            torch.zeros(normalized_shape)
        )
        self.eps = eps
        self.data_format = data_format

        if data_format not in ['channels_last', 'channels_first']:
            raise NotImplementedError

        self.normalized_shape = (normalized_shape,)

    def forward(self, x):
        if self.data_format == 'channels_last':
            return F.layer_norm(
                x,
                self.normalized_shape,
                self.weight,
                self.bias,
                self.eps
            )

        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return (
            self.weight[:, None, None] * x
            + self.bias[:, None, None]
        )


class PolaLinearAttention(nn.Module):
    def __init__(
        self,
        dim,
        hw,
        num_heads=8,
        qkv_bias=False,
        qk_scale=None,
        attn_drop=0.,
        proj_drop=0.,
        sr_ratio=1,
        kernel_size=5,
        alpha=4
    ):
        super().__init__()

        assert dim % num_heads == 0

        self.h = hw[0]
        self.w = hw[1]
        self.dim = dim
        self.num_heads = num_heads

        head_dim = dim // num_heads
        self.head_dim = head_dim

        self.qg = nn.Linear(dim, 2 * dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, 2 * dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.sr_ratio = sr_ratio
        if sr_ratio > 1:
            self.sr = nn.Conv2d(
                dim, dim,
                kernel_size=sr_ratio,
                stride=sr_ratio
            )
            self.norm = nn.LayerNorm(dim)

        self.dwc = nn.Conv2d(
            head_dim,
            head_dim,
            kernel_size=kernel_size,
            groups=head_dim,
            padding=kernel_size // 2
        )

        self.power = nn.Parameter(
            torch.zeros(1, num_heads, 1, head_dim)
        )
        self.alpha = alpha
        self.scale = nn.Parameter(torch.zeros(1, 1, dim))

        self.positional_encoding = nn.Parameter(
            torch.zeros(
                1,
                (self.w * self.h) // (sr_ratio * sr_ratio),
                dim
            )
        )

    def forward(self, x):
        B, N, C = x.shape
        q, g = self.qg(x).reshape(B, N, 2, C).unbind(2)

        if self.sr_ratio > 1:
            x_ = x.permute(0, 2, 1).reshape(
                B, C, self.h, self.w
            )
            x_ = self.sr(x_).reshape(
                B, C, -1
            ).permute(0, 2, 1)
            x_ = self.norm(x_)
            kv = self.kv(x_).reshape(
                B, -1, 2, C
            ).permute(2, 0, 1, 3)
        else:
            kv = self.kv(x).reshape(
                B, -1, 2, C
            ).permute(2, 0, 1, 3)

        k, v = kv[0], kv[1]
        n = k.shape[1]

        k = k + self.positional_encoding
        kernel_function = nn.ReLU()

        scale = nn.Softplus()(self.scale)
        power = 1 + self.alpha * torch.sigmoid(self.power)

        q = q / scale
        k = k / scale

        q = q.reshape(
            B, N, self.num_heads, -1
        ).permute(0, 2, 1, 3).contiguous()
        k = k.reshape(
            B, n, self.num_heads, -1
        ).permute(0, 2, 1, 3).contiguous()
        v = v.reshape(
            B, n, self.num_heads, -1
        ).permute(0, 2, 1, 3).contiguous()

        q_pos = kernel_function(q) ** power
        q_neg = kernel_function(-q) ** power
        k_pos = kernel_function(k) ** power
        k_neg = kernel_function(-k) ** power

        q_sim = torch.cat([q_pos, q_neg], dim=-1)
        q_opp = torch.cat([q_neg, q_pos], dim=-1)
        k = torch.cat([k_pos, k_neg], dim=-1)

        v1, v2 = torch.chunk(v, 2, dim=-1)

        z = 1 / (
            q_sim @ k.mean(
                dim=-2, keepdim=True
            ).transpose(-2, -1) + 1e-6
        )
        kv = (
            k.transpose(-2, -1) * (n ** -0.5)
        ) @ (v1 * (n ** -0.5))
        x_sim = q_sim @ kv * z

        z = 1 / (
            q_opp @ k.mean(
                dim=-2, keepdim=True
            ).transpose(-2, -1) + 1e-6
        )
        kv = (
            k.transpose(-2, -1) * (n ** -0.5)
        ) @ (v2 * (n ** -0.5))
        x_opp = q_opp @ kv * z

        x = torch.cat([x_sim, x_opp], dim=-1)
        x = x.transpose(1, 2).reshape(B, N, C)

        if self.sr_ratio > 1:
            v = F.interpolate(
                v.transpose(-2, -1).reshape(
                    B * self.num_heads, -1, n
                ),
                size=N,
                mode='linear'
            ).reshape(
                B, self.num_heads, -1, N
            ).transpose(-2, -1)

        v = v.reshape(
            B * self.num_heads,
            self.h,
            self.w,
            -1
        ).permute(0, 3, 1, 2)
        v = self.dwc(v).reshape(
            B, C, N
        ).permute(0, 2, 1)

        x = x + v
        x = x * g
        x = self.proj(x)
        return self.proj_drop(x)


class TransformerEncoderLayer_Pola_SEFN_Mona(nn.Module):
    def __init__(
        self,
        c1,
        cm=2048,
        num_heads=8,
        dropout=0.0,
        act=nn.GELU(),
        normalize_before=False
    ):
        super().__init__()

        self.pola_attention = PolaLinearAttention(
            c1, (20, 20)
        )
        self.ffn = SEFN(c1, 2.0, False)

        self.norm1 = LayerNorm(c1)
        self.norm2 = LayerNorm(c1)
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.mona1 = Mona(c1)
        self.mona2 = Mona(c1)

        self.act = act
        self.normalize_before = normalize_before

    def forward_post(
        self,
        src,
        src_mask=None,
        src_key_padding_mask=None,
        pos=None
    ):
        BS, C, H, W = src.size()
        src_ = src

        src2 = self.pola_attention(
            src.flatten(2).permute(0, 2, 1)
        ).permute(0, 2, 1).view(
            -1, C, H, W
        ).contiguous()

        src = src + self.dropout1(src2)
        src = self.norm1(src)
        src = self.mona1(src)

        src2 = self.ffn(src, src_)
        src = src + self.dropout2(src2)

        return self.mona2(self.norm2(src))

    def forward(
        self,
        src,
        src_mask=None,
        src_key_padding_mask=None,
        pos=None
    ):
        return self.forward_post(
            src, src_mask, src_key_padding_mask, pos
        )

class PyramidPoolAgg_PCE(nn.Module):
    def __init__(self, stride=2):
        super().__init__()
        self.stride = stride

    def forward(self, inputs):
        B, C, H, W = inputs[-1].shape
        H = (H - 1) // self.stride + 1
        W = (W - 1) // self.stride + 1

        return torch.cat([
            F.adaptive_avg_pool2d(inp, (H, W))
            for inp in inputs
        ], dim=1)


class ConvMlp(nn.Module):


    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_layer=nn.ReLU,
        norm_layer=None,
        bias=True,
        drop=0.
    ):
        super().__init__()

        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        self.fc1 = nn.Conv2d(
            in_features, hidden_features,
            kernel_size=1, bias=bias
        )
        self.norm = (
            norm_layer(hidden_features)
            if norm_layer else nn.Identity()
        )
        self.act = act_layer()
        self.drop = nn.Dropout(drop)
        self.fc2 = nn.Conv2d(
            hidden_features, out_features,
            kernel_size=1, bias=bias
        )

    def forward(self, x):
        x = self.fc1(x)
        x = self.norm(x)
        x = self.act(x)
        x = self.drop(x)
        return self.fc2(x)


class RCA(nn.Module):
    def __init__(
        self,
        inp,
        kernel_size=1,
        ratio=2,
        band_kernel_size=11,
        dw_size=(1, 1),
        padding=(0, 0),
        stride=1,
        square_kernel_size=3,
        relu=True
    ):
        super().__init__()

        self.dwconv_hw = nn.Conv2d(
            inp,
            inp,
            square_kernel_size,
            padding=square_kernel_size // 2,
            groups=inp
        )
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        gc = inp // ratio
        self.excite = nn.Sequential(
            nn.Conv2d(
                inp,
                gc,
                kernel_size=(1, band_kernel_size),
                padding=(0, band_kernel_size // 2),
                groups=gc
            ),
            nn.BatchNorm2d(gc),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                gc,
                inp,
                kernel_size=(band_kernel_size, 1),
                padding=(band_kernel_size // 2, 0),
                groups=gc
            ),
            nn.Sigmoid()
        )

    def sge(self, x):
        x_h = self.pool_h(x)
        x_w = self.pool_w(x)
        x_gather = x_h + x_w
        return self.excite(x_gather)

    def forward(self, x):
        loc = self.dwconv_hw(x)
        att = self.sge(x)
        return att * loc


class AACM(nn.Module):
    def __init__(
        self,
        dim,
        token_mixer=RCA,
        norm_layer=nn.BatchNorm2d,
        mlp_layer=ConvMlp,
        mlp_ratio=2,
        act_layer=nn.GELU,
        ls_init_value=1e-6,
        drop_path=0.,
        dw_size=11,
        square_kernel_size=3,
        ratio=1
    ):
        super().__init__()

        self.token_mixer = token_mixer(
            dim,
            band_kernel_size=dw_size,
            square_kernel_size=square_kernel_size,
            ratio=ratio
        )
        self.norm = norm_layer(dim)
        self.mlp = mlp_layer(
            dim,
            int(mlp_ratio * dim),
            act_layer=act_layer
        )
        self.gamma = (
            nn.Parameter(ls_init_value * torch.ones(dim))
            if ls_init_value else None
        )

        # DropPath is an identity operation during inference.
        self.drop_path = nn.Identity()

    def forward(self, x):
        shortcut = x

        x = self.token_mixer(x)
        x = self.norm(x)
        x = self.mlp(x)

        if self.gamma is not None:
            x = x.mul(self.gamma.reshape(1, -1, 1, 1))

        return self.drop_path(x) + shortcut


class MCA(nn.Module):
    def __init__(self, dim, n=3):
        super().__init__()

        self.dim = dim
        self.ppa = PyramidPoolAgg_PCE()
        self.rcm = nn.Sequential(*[
            RCA(sum(dim), 3, 2, square_kernel_size=1)
            for _ in range(n)
        ])

    def forward(self, x):
        x = self.ppa(x)
        x = self.rcm(x)
        return torch.split(x, self.dim, dim=1)


class h_sigmoid(nn.Module):
    def __init__(self, inplace=True):
        super().__init__()
        self.relu = nn.ReLU6(inplace=inplace)

    def forward(self, x):
        return self.relu(x + 3) / 6


class AFFB(nn.Module):
    def __init__(self, inp):
        super().__init__()

        self.fuse1 = Conv(inp, inp, act=False)
        self.fuse2 = Conv(inp, inp, act=False)
        self.act = h_sigmoid()

    def forward(self, x):
        x_l, x_h = x
        B, C, H, W = x_l.shape

        inp = self.fuse1(x_l)
        sig_act = self.fuse2(x_h)
        sig_act = F.interpolate(
            self.act(sig_act),
            size=(H, W),
            mode='bilinear',
            align_corners=False
        )
        return inp * sig_act


class CDF(nn.Module):
    def __init__(self, chn):
        super().__init__()
        self.conv = nn.Conv2d(
            chn[1], chn[0], kernel_size=1
        )

    def forward(self, x):
        return x[0] + self.conv(
            F.interpolate(
                x[1],
                size=x[0].size()[2:],
                mode='bilinear',
                align_corners=False
            )
        )

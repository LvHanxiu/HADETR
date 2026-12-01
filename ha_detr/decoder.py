import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import constant_, uniform_, xavier_uniform_


def _get_clones(module, n):
    return nn.ModuleList([
        copy.deepcopy(module) for _ in range(n)
    ])


def bias_init_with_prob(prior_prob=0.01):
    return float(
        -math.log((1 - prior_prob) / prior_prob)
    )


def linear_init_(module):
    bound = 1 / math.sqrt(module.weight.shape[0])
    uniform_(module.weight, -bound, bound)

    if hasattr(module, 'bias') and module.bias is not None:
        uniform_(module.bias, -bound, bound)


def inverse_sigmoid(x, eps=1e-5):
    x = x.clamp(min=0, max=1)
    x1 = x.clamp(min=eps)
    x2 = (1 - x).clamp(min=eps)
    return torch.log(x1 / x2)


def multi_scale_deformable_attn_pytorch(
    value,
    value_spatial_shapes,
    sampling_locations,
    attention_weights
):
    bs, _, num_heads, embed_dims = value.shape
    (
        _,
        num_queries,
        num_heads,
        num_levels,
        num_points,
        _
    ) = sampling_locations.shape

    value_list = value.split([
        h * w for h, w in value_spatial_shapes
    ], dim=1)

    sampling_grids = 2 * sampling_locations - 1
    sampling_value_list = []

    for level, (h, w) in enumerate(value_spatial_shapes):
        value_l = value_list[level].flatten(2).transpose(
            1, 2
        ).reshape(
            bs * num_heads, embed_dims, h, w
        )

        sampling_grid_l = sampling_grids[
            :, :, :, level
        ].transpose(1, 2).flatten(0, 1)

        sampling_value_l = F.grid_sample(
            value_l,
            sampling_grid_l,
            mode='bilinear',
            padding_mode='zeros',
            align_corners=False
        )
        sampling_value_list.append(sampling_value_l)

    attention_weights = attention_weights.transpose(
        1, 2
    ).reshape(
        bs * num_heads,
        1,
        num_queries,
        num_levels * num_points
    )

    output = (
        torch.stack(
            sampling_value_list, dim=-2
        ).flatten(-2) * attention_weights
    ).sum(-1).view(
        bs, num_heads * embed_dims, num_queries
    )

    return output.transpose(1, 2).contiguous()


class MLP(nn.Module):
    def __init__(
        self, input_dim, hidden_dim,
        output_dim, num_layers
    ):
        super().__init__()

        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList([
            nn.Linear(n, k)
            for n, k in zip(
                [input_dim] + h,
                h + [output_dim]
            )
        ])

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = (
                F.relu(layer(x))
                if i < self.num_layers - 1
                else layer(x)
            )
        return x


class MSDeformAttn(nn.Module):


    def __init__(
        self,
        d_model=256,
        n_levels=4,
        n_heads=8,
        n_points=4
    ):
        super().__init__()

        if d_model % n_heads != 0:
            raise ValueError(
                f'd_model must be divisible by n_heads: '
                f'{d_model}, {n_heads}'
            )

        d_per_head = d_model // n_heads
        assert d_per_head * n_heads == d_model

        self.im2col_step = 64
        self.d_model = d_model
        self.n_levels = n_levels
        self.n_heads = n_heads
        self.n_points = n_points

        self.sampling_offsets = nn.Linear(
            d_model,
            n_heads * n_levels * n_points * 2
        )
        self.attention_weights = nn.Linear(
            d_model,
            n_heads * n_levels * n_points
        )
        self.value_proj = nn.Linear(d_model, d_model)
        self.output_proj = nn.Linear(d_model, d_model)

        self._reset_parameters()

    def _reset_parameters(self):
        constant_(self.sampling_offsets.weight.data, 0.)

        thetas = torch.arange(
            self.n_heads, dtype=torch.float32
        ) * (2.0 * math.pi / self.n_heads)

        grid_init = torch.stack([
            thetas.cos(), thetas.sin()
        ], -1)

        grid_init = (
            grid_init
            / grid_init.abs().max(
                -1, keepdim=True
            )[0]
        ).view(
            self.n_heads, 1, 1, 2
        ).repeat(
            1, self.n_levels, self.n_points, 1
        )

        for i in range(self.n_points):
            grid_init[:, :, i, :] *= i + 1

        with torch.no_grad():
            self.sampling_offsets.bias = nn.Parameter(
                grid_init.view(-1)
            )

        constant_(self.attention_weights.weight.data, 0.)
        constant_(self.attention_weights.bias.data, 0.)
        xavier_uniform_(self.value_proj.weight.data)
        constant_(self.value_proj.bias.data, 0.)
        xavier_uniform_(self.output_proj.weight.data)
        constant_(self.output_proj.bias.data, 0.)

    def forward(
        self,
        query,
        refer_bbox,
        value,
        value_shapes,
        value_mask=None
    ):
        bs, len_q = query.shape[:2]
        len_v = value.shape[1]

        assert sum(
            s[0] * s[1] for s in value_shapes
        ) == len_v

        value = self.value_proj(value)

        if value_mask is not None:
            value = value.masked_fill(
                value_mask[..., None], float(0)
            )

        value = value.view(
            bs, len_v,
            self.n_heads,
            self.d_model // self.n_heads
        )

        sampling_offsets = self.sampling_offsets(
            query
        ).view(
            bs,
            len_q,
            self.n_heads,
            self.n_levels,
            self.n_points,
            2
        )

        attention_weights = self.attention_weights(
            query
        ).view(
            bs,
            len_q,
            self.n_heads,
            self.n_levels * self.n_points
        )

        attention_weights = F.softmax(
            attention_weights, -1
        ).view(
            bs,
            len_q,
            self.n_heads,
            self.n_levels,
            self.n_points
        )

        num_points = refer_bbox.shape[-1]

        if num_points == 2:
            offset_normalizer = torch.as_tensor(
                value_shapes,
                dtype=query.dtype,
                device=query.device
            ).flip(-1)

            add = sampling_offsets / offset_normalizer[
                None, None, None, :, None, :
            ]

            sampling_locations = (
                refer_bbox[:, :, None, :, None, :] + add
            )

        elif num_points == 4:
            add = (
                sampling_offsets
                / self.n_points
                * refer_bbox[:, :, None, :, None, 2:]
                * 0.5
            )
            sampling_locations = (
                refer_bbox[:, :, None, :, None, :2] + add
            )

        else:
            raise ValueError(
                f'Last dimension must be 2 or 4: {num_points}'
            )

        output = multi_scale_deformable_attn_pytorch(
            value,
            value_shapes,
            sampling_locations,
            attention_weights
        )

        return self.output_proj(output)


class DeformableTransformerDecoderLayer(nn.Module):

    def __init__(
        self,
        d_model=256,
        n_heads=8,
        d_ffn=1024,
        dropout=0.,
        act=nn.ReLU(),
        n_levels=4,
        n_points=4
    ):
        super().__init__()

        self.self_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout
        )
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        self.cross_attn = MSDeformAttn(
            d_model, n_levels, n_heads, n_points
        )
        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)

        self.linear1 = nn.Linear(d_model, d_ffn)
        self.act = act
        self.dropout3 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ffn, d_model)
        self.dropout4 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(d_model)

    @staticmethod
    def with_pos_embed(tensor, pos):
        return tensor if pos is None else tensor + pos

    def forward_ffn(self, tgt):
        tgt2 = self.linear2(
            self.dropout3(
                self.act(self.linear1(tgt))
            )
        )
        tgt = tgt + self.dropout4(tgt2)
        return self.norm3(tgt)

    def forward(
        self,
        embed,
        refer_bbox,
        feats,
        shapes,
        padding_mask=None,
        attn_mask=None,
        query_pos=None
    ):
        q = k = self.with_pos_embed(embed, query_pos)

        tgt = self.self_attn(
            q.transpose(0, 1),
            k.transpose(0, 1),
            embed.transpose(0, 1),
            attn_mask=attn_mask
        )[0].transpose(0, 1)

        embed = embed + self.dropout1(tgt)
        embed = self.norm1(embed)

        tgt = self.cross_attn(
            self.with_pos_embed(embed, query_pos),
            refer_bbox.unsqueeze(2),
            feats,
            shapes,
            padding_mask
        )

        embed = embed + self.dropout2(tgt)
        embed = self.norm2(embed)

        return self.forward_ffn(embed)


class DeformableTransformerDecoder(nn.Module):
    def __init__(
        self,
        hidden_dim,
        decoder_layer,
        num_layers,
        eval_idx=-1
    ):
        super().__init__()

        self.layers = _get_clones(
            decoder_layer, num_layers
        )
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.eval_idx = (
            eval_idx if eval_idx >= 0
            else num_layers + eval_idx
        )

    def forward(
        self,
        embed,
        refer_bbox,
        feats,
        shapes,
        bbox_head,
        score_head,
        pos_mlp,
        attn_mask=None,
        padding_mask=None
    ):
        output = embed
        refer_bbox = refer_bbox.sigmoid()

        for i, layer in enumerate(self.layers):
            output = layer(
                output,
                refer_bbox,
                feats,
                shapes,
                padding_mask,
                attn_mask,
                pos_mlp(refer_bbox)
            )

            bbox = bbox_head[i](output)
            refined_bbox = torch.sigmoid(
                bbox + inverse_sigmoid(refer_bbox)
            )

            if i == self.eval_idx:
                return refined_bbox, score_head[i](output)

            refer_bbox = refined_bbox


class RTDETRDecoder(nn.Module):
    def __init__(
        self,
        nc=80,
        ch=(512, 1024, 2048),
        hd=256,
        nq=300,
        ndp=4,
        nh=8,
        ndl=6,
        d_ffn=1024,
        eval_idx=-1,
        dropout=0.,
        act=nn.ReLU(),
        learnt_init_query=False
    ):
        super().__init__()

        self.hidden_dim = hd
        self.nhead = nh
        self.nl = len(ch)
        self.nc = nc
        self.num_queries = nq
        self.num_decoder_layers = ndl

        self.input_proj = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(x, hd, 1, bias=False),
                nn.BatchNorm2d(hd)
            )
            for x in ch
        ])

        decoder_layer = DeformableTransformerDecoderLayer(
            hd, nh, d_ffn, dropout, act, self.nl, ndp
        )
        self.decoder = DeformableTransformerDecoder(
            hd, decoder_layer, ndl, eval_idx
        )

        self.learnt_init_query = learnt_init_query
        if learnt_init_query:
            self.tgt_embed = nn.Embedding(nq, hd)

        self.query_pos_head = MLP(
            4, 2 * hd, hd, num_layers=2
        )

        self.enc_output = nn.Sequential(
            nn.Linear(hd, hd),
            nn.LayerNorm(hd)
        )
        self.enc_score_head = nn.Linear(hd, nc)
        self.enc_bbox_head = MLP(
            hd, hd, 4, num_layers=3
        )

        self.dec_score_head = nn.ModuleList([
            nn.Linear(hd, nc) for _ in range(ndl)
        ])
        self.dec_bbox_head = nn.ModuleList([
            MLP(hd, hd, 4, num_layers=3)
            for _ in range(ndl)
        ])

        self._reset_parameters()

    def _generate_anchors(
        self,
        shapes,
        grid_size=0.05,
        dtype=torch.float32,
        device='cpu',
        eps=1e-2
    ):
        anchors = []

        for i, (h, w) in enumerate(shapes):
            sy = torch.arange(
                end=h, dtype=dtype, device=device
            )
            sx = torch.arange(
                end=w, dtype=dtype, device=device
            )
            grid_y, grid_x = torch.meshgrid(
                sy, sx, indexing='ij'
            )
            grid_xy = torch.stack([
                grid_x, grid_y
            ], -1)

            valid_WH = torch.tensor(
                [h, w], dtype=dtype, device=device
            )
            grid_xy = (
                grid_xy.unsqueeze(0) + 0.5
            ) / valid_WH

            wh = (
                torch.ones_like(
                    grid_xy, dtype=dtype, device=device
                )
                * grid_size
                * (2.0 ** i)
            )

            anchors.append(
                torch.cat(
                    [grid_xy, wh], -1
                ).view(-1, h * w, 4)
            )

        anchors = torch.cat(anchors, 1)
        valid_mask = (
            (anchors > eps) * (anchors < 1 - eps)
        ).all(-1, keepdim=True)

        anchors = torch.log(
            anchors / (1 - anchors)
        )
        anchors = anchors.masked_fill(
            ~valid_mask, float('inf')
        )

        return anchors, valid_mask

    def _get_encoder_input(self, x):
        x = [
            self.input_proj[i](feat)
            for i, feat in enumerate(x)
        ]

        feats = []
        shapes = []

        for feat in x:
            h, w = feat.shape[2:]
            feats.append(
                feat.flatten(2).permute(0, 2, 1)
            )
            shapes.append([h, w])

        return torch.cat(feats, 1), shapes

    def _reset_parameters(self):
        bias_cls = (
            bias_init_with_prob(0.01) / 80 * self.nc
        )
        constant_(self.enc_score_head.bias, bias_cls)
        constant_(self.enc_bbox_head.layers[-1].weight, 0.)
        constant_(self.enc_bbox_head.layers[-1].bias, 0.)

        for cls_, reg_ in zip(
            self.dec_score_head, self.dec_bbox_head
        ):
            constant_(cls_.bias, bias_cls)
            constant_(reg_.layers[-1].weight, 0.)
            constant_(reg_.layers[-1].bias, 0.)

        linear_init_(self.enc_output[0])
        xavier_uniform_(self.enc_output[0].weight)

        if self.learnt_init_query:
            xavier_uniform_(self.tgt_embed.weight)

        xavier_uniform_(self.query_pos_head.layers[0].weight)
        xavier_uniform_(self.query_pos_head.layers[1].weight)

        for layer in self.input_proj:
            xavier_uniform_(layer[0].weight)

    def _get_decoder_input(self, feats, shapes):
        bs = len(feats)

        anchors, valid_mask = self._generate_anchors(
            shapes,
            dtype=feats.dtype,
            device=feats.device
        )

        features = self.enc_output(valid_mask * feats)
        enc_outputs_scores = self.enc_score_head(features)

        topk_ind = torch.topk(
            enc_outputs_scores.max(-1).values,
            self.num_queries,
            dim=1
        ).indices.view(-1)

        batch_ind = torch.arange(
            end=bs,
            dtype=topk_ind.dtype,
            device=feats.device
        )
        batch_ind = batch_ind.unsqueeze(-1).repeat(
            1, self.num_queries
        ).view(-1)

        top_k_features = features[
            batch_ind, topk_ind
        ].view(bs, self.num_queries, -1)

        top_k_anchors = anchors[
            :, topk_ind
        ].view(bs, self.num_queries, -1)

        refer_bbox = (
            self.enc_bbox_head(top_k_features)
            + top_k_anchors
        )

        embeddings = (
            self.tgt_embed.weight.unsqueeze(0).repeat(
                bs, 1, 1
            )
            if self.learnt_init_query
            else top_k_features
        )

        return embeddings, refer_bbox

    def forward(self, x):
        feats, shapes = self._get_encoder_input(x)
        embed, refer_bbox = self._get_decoder_input(
            feats, shapes
        )

        boxes, scores = self.decoder(
            embed,
            refer_bbox,
            feats,
            shapes,
            self.dec_bbox_head,
            self.dec_score_head,
            self.query_pos_head
        )

        return torch.cat(
            (boxes, scores.sigmoid()), -1
        )

"""MGS temporal/social attention, mask-aware aggregation and reconstruction masks."""
import hashlib
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class DropPath(nn.Module):
    """Stochastic depth. Use a single inverted dropout multiplier per example."""

    def __init__(self, drop_prob):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if not self.training or not self.drop_prob:
            return x
        shape = (x.size(0),) + (1,) * (x.ndim - 1)
        return x * F.dropout(x.new_ones(shape), p=self.drop_prob, training=True)


def _masked_max(x, missing):
    """Pool time steps independently for each vehicle, preserving singleton batches."""
    values = x.masked_fill(missing[..., None], torch.finfo(x.dtype).min).max(dim=1).values
    return values.masked_fill(missing.all(dim=1, keepdim=True), 0)


class AggregationLayer(nn.Module):
    def __init__(self, insize, outsize):
        super(AggregationLayer, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(insize, outsize * 2),
            nn.BatchNorm1d(outsize * 2),
            nn.ReLU(),
            nn.Linear(outsize * 2, outsize),
        )

    def forward(self, x, x_mask):
        valid = ~x_mask
        points = x[valid]
        if points.size(0) == 0:
            return x.new_zeros(*x.shape[:2], self.mlp[-1].out_features * 2)
        if self.training and points.size(0) == 1:
            # BatchNorm cannot estimate a variance for just one point.
            proj, norm, relu, tail = self.mlp
            hidden = F.batch_norm(proj(points), norm.running_mean, norm.running_var,
                                  norm.weight, norm.bias, training=False, eps=norm.eps)
            features = tail(relu(hidden))
        else:
            features = self.mlp(points)
        projected = features.new_zeros(*x.shape[:2], features.size(-1))
        projected[valid] = features
        pooled = _masked_max(projected, x_mask)
        result = torch.cat((projected, pooled[:, None, :].expand_as(projected)), -1)
        return result.masked_fill(x_mask[..., None], 0)


class AggregationBlock(nn.Module):
    def __init__(self, insize, outsize, depth):
        super(AggregationBlock, self).__init__()
        self.agg_net = []
        if depth == 1:
            self.agg_net.append(AggregationLayer(insize, outsize // 2))
        elif depth == 2:
            self.agg_net.append(AggregationLayer(insize, outsize))
            self.agg_net.append(AggregationLayer(2 * outsize, outsize // 2))
        elif depth == 3:
            self.agg_net.append(AggregationLayer(insize, outsize // 2))
            self.agg_net.append(AggregationLayer(outsize, outsize))
            self.agg_net.append(AggregationLayer(2 * outsize, outsize // 2))
        self.agg_net = nn.ModuleList(self.agg_net)

    def forward(self, x, x_mask):
        for layer in self.agg_net:
            x = layer(x, x_mask)
        return _masked_max(x, x_mask)


class MultiheadAttention(nn.Module):
    def __init__(self, embed_dim=256, num_heads=8, drop_prob=0):
        super(MultiheadAttention, self).__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.drop_path = DropPath(drop_prob)
        self.q_linear = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_linear = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_linear = nn.Linear(embed_dim, embed_dim, bias=False)
        self.out_linear = nn.Linear(embed_dim, embed_dim, bias=False)

    def forward(self, query, key, value, att_mask=None, key_mask=None):
        # True means excluded. Clear masked values before any autocast projection.
        batch, nq, nk = query.size(0), query.size(1), key.size(1)
        blocked = torch.zeros(batch, nq, nk, dtype=torch.bool, device=query.device)
        if att_mask is not None:
            blocked |= att_mask[:, :, None]
            query = query.masked_fill(att_mask[..., None], 0)
        if key_mask is not None:
            blocked |= key_mask[:, None, :]
            key = key.masked_fill(key_mask[..., None], 0)
            value = value.masked_fill(key_mask[..., None], 0)

        q = self.q_linear(query).view(batch, nq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_linear(key).view(batch, nk, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_linear(value).view(batch, nk, self.num_heads, self.head_dim).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)).float() / math.sqrt(self.head_dim)
        empty = blocked.all(dim=-1, keepdim=True)
        # An all -inf softmax is undefined. Give empty rows finite logits and
        # explicitly zero their probabilities, including under mixed precision.
        scores = scores.masked_fill(blocked[:, None], -torch.inf).masked_fill(empty[:, None], 0)
        weights = scores.softmax(-1).masked_fill(blocked[:, None], 0)
        output = self.drop_path(weights.to(v.dtype)) @ v
        output = output.transpose(1, 2).reshape(batch, nq, self.embed_dim)
        return self.out_linear(output).masked_fill(empty, 0)


class TransformerEncoderBlock(nn.Module):
    def __init__(self, hidden_size, head_num, drop_prob):
        super(TransformerEncoderBlock, self).__init__()
        self.self_att = MultiheadAttention(hidden_size, head_num, drop_prob)
        self.norm_1 = nn.LayerNorm(hidden_size)
        self.norm_2 = nn.LayerNorm(hidden_size)
        self.drop_path_1 = DropPath(drop_prob)
        self.drop_path_2 = DropPath(drop_prob)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, 2 * hidden_size, bias=False),
            nn.ReLU(),
            nn.Dropout(drop_prob),
            nn.Linear(hidden_size * 2, hidden_size, bias=False),
            nn.Dropout(drop_prob),
        )

    def forward(self, x, mask, query_mask=None):
        if query_mask is None:
            query_mask = mask
        temp_1 = self.norm_1(x)
        temp_1 = self.self_att(temp_1, temp_1, temp_1, att_mask=query_mask, key_mask=mask)
        x = x + self.drop_path_1(temp_1)
        temp_2 = self.norm_2(x)
        temp_2 = self.mlp(temp_2)
        x = x + self.drop_path_2(temp_2)

        return x.masked_fill(query_mask[..., None], 0)


class TransformerDecoderBlock(nn.Module):
    def __init__(self, hidden_size, head_num, drop_prob):
        super(TransformerDecoderBlock, self).__init__()
        self.self_att = MultiheadAttention(hidden_size, head_num, drop_prob)
        self.cross_att = MultiheadAttention(hidden_size, head_num, drop_prob)

        self.drop_path_1 = DropPath(drop_prob)
        self.drop_path_2 = DropPath(drop_prob)
        self.drop_path_3 = DropPath(drop_prob)

        self.norm_1 = nn.LayerNorm(hidden_size)
        self.norm_2 = nn.LayerNorm(hidden_size)
        self.norm_3 = nn.LayerNorm(hidden_size)
        self.norm_4 = nn.LayerNorm(hidden_size)

        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, 2 * hidden_size, bias=False),
            nn.ReLU(),
            nn.Dropout(drop_prob),
            nn.Linear(hidden_size * 2, hidden_size, bias=False),
            nn.Dropout(drop_prob),
        )

    def forward(self, x, y, x_mask=None, y_mask=None):
        temp_1 = self.norm_1(x)
        temp_1 = self.self_att(temp_1, temp_1, temp_1, x_mask, x_mask)
        x = x + self.drop_path_1(temp_1)

        temp_2 = self.norm_2(x)
        y = self.norm_3(y)
        temp_2 = self.cross_att(temp_2, y, y, x_mask, y_mask)
        x = x + self.drop_path_2(temp_2)

        temp_3 = self.norm_4(x)
        temp_3 = self.mlp(temp_3)
        x = x + self.drop_path_3(temp_3)

        return x


class PositionEmbedding(nn.Module):
    """
    位置编码，支持三种模式:
      "learned"      — 可学习 Embedding（默认，当前行为）
      "sinusoidal"   — 经典 sin/cos 位置编码
      "none"         — 不添加位置编码
    """
    def __init__(self, max_embeddings, hidden_size, pe_type="learned"):
        super(PositionEmbedding, self).__init__()
        self.pe_type = pe_type
        if pe_type == "learned":
            self.embeddings = nn.Embedding(max_embeddings, hidden_size)
            self.register_buffer("position_ids", torch.arange(max_embeddings))
        elif pe_type == "sinusoidal":
            pe = torch.zeros(max_embeddings, hidden_size)
            position = torch.arange(0, max_embeddings).unsqueeze(1).float()
            div_term = torch.exp(
                torch.arange(0, hidden_size, 2).float()
                * (-math.log(10000.0) / hidden_size)
            )
            pe[:, 0::2] = torch.sin(position * div_term)
            pe[:, 1::2] = torch.cos(position * div_term)
            self.register_buffer("pe", pe)
        # pe_type == "none" → 无成员

    def forward(self, x):
        """
        x: (B, L, D) 或 (B, H, L, D)
        Returns: x + PE
        """
        L = x.size(-2)

        if self.pe_type == "none":
            return x

        if self.pe_type == "sinusoidal":
            pe = self.pe[:L, :]  # (L, D)
            if x.dim() == 3:
                return x + pe[None, :, :]
            elif x.dim() == 4:
                return x + pe[None, None, :, :]
            return x

        # ── learned (default) ──
        position_ids = self.position_ids[:L]
        if x.dim() == 3:
            return x + self.embeddings(position_ids)[None, :, :]
        elif x.dim() == 4:
            pe = self.embeddings(position_ids).reshape(L, x.size(1), x.size(-1))
            return x + pe.transpose(0, 1)[None]
        return x


class TrajMasking:
    """Select only complete histories for RTR/STR supervision."""

    def __init__(self, traj_mask, alpha, beta):
        if traj_mask.dtype != torch.bool:
            raise TypeError("traj_mask must be boolean")
        self.missing = traj_mask
        self.batch, self.slots, self.steps = traj_mask.shape
        self.rtr_steps = int(self.steps * alpha)
        self.str_steps = int(self.steps * beta)
        self.indices = (~traj_mask.any(dim=-1)).nonzero(as_tuple=False)
        if not len(self.indices):
            raise ValueError("No complete history available for reconstruction")

    def _mask(self, times):
        hidden = torch.zeros_like(self.missing)
        batch, slot = self.indices.unbind(dim=1)
        hidden[batch[:, None], slot[:, None], times] = True
        return hidden, times

    def random_masking(self, sample_keys, seed):
        if sample_keys is None:
            scores = torch.rand(len(self.indices), self.steps, device=self.missing.device)
        else:
            if len(sample_keys) != self.batch:
                raise ValueError("One sample key is required for each validation window")
            # Private CPU generator, independent of shuffle, batch size and training RNG.
            generator = torch.Generator(device="cpu")
            draws = []
            for record, track, frame in sample_keys:
                token = f"{seed}:{record}:{track}:{frame}".encode("ascii")
                digest = hashlib.sha256(token).digest()
                generator.manual_seed(int.from_bytes(digest[:8], "big"))
                draws.append(torch.rand(self.slots, self.steps, generator=generator))
            batch, slot = self.indices.unbind(dim=1)
            scores = torch.stack(draws).to(self.missing.device)[batch, slot]
        selected = scores.argsort(dim=-1)[..., :self.rtr_steps]
        return self._mask(selected.sort(dim=-1).values)

    def social_masking(self):
        times = torch.arange(self.steps - self.str_steps, self.steps, device=self.missing.device)
        return self._mask(times[None].expand(len(self.indices), -1))


def repadding(feature, feature_mask, padding_value):
    return feature.masked_fill(feature_mask[..., None], padding_value)

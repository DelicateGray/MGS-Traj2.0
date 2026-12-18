import torch
import torch.nn as nn

from model.utils.model_utils import (
    AggregationBlock,
    PositionEmbedding,
    TransformerEncoderBlock,
    repadding,
)


class SpatiotemporalNet(nn.Module):
    def __init__(self, insize, out_size, head_num, Lmax, max_drop_prob=0.2, att_depth=2, pe_type="learned"):
        super(SpatiotemporalNet, self).__init__()
        self.proj_layer = nn.Linear(insize, out_size)
        self.pos_embed = PositionEmbedding(Lmax, out_size, pe_type=pe_type)
        drop_prob = [
            prob.item() for prob in torch.linspace(0, max_drop_prob, att_depth)
        ]
        self.att_layer = nn.ModuleList(
            [
                TransformerEncoderBlock(out_size, head_num, drop_prob[i])
                for i in range(att_depth)
            ]
        )

    def forward(self, x, x_mask, hidden=None):
        """Hide measured features while preserving artificial reconstruction queries."""
        batch, slots, steps, _ = x.shape
        blocked = x_mask if hidden is None else (x_mask | hidden)
        x = self.proj_layer(x.masked_fill(blocked[..., None], 0))
        # Remove the linear bias on all hidden positions before adding time embeddings.
        x = x.masked_fill(blocked[..., None], 0).reshape(batch * slots, steps, -1)
        missing = x_mask.reshape(batch * slots, steps)
        keys = blocked.reshape(batch * slots, steps)
        x = self.pos_embed(x).masked_fill(missing[..., None], 0)
        for layer in self.att_layer:
            x = layer(x, keys, query_mask=missing)
        return x.reshape(batch, slots, steps, -1)


class AggregationNet(nn.Module):
    def __init__(self, insize, outsize, depth=1):
        super(AggregationNet, self).__init__()
        self.agg = AggregationBlock(insize, outsize, depth)

    def forward(self, x, x_mask):
        B, N, L, D = x.shape
        output = self.agg(x.reshape(B * N, L, D), x_mask.reshape(B * N, L)).view(B, N, -1)
        output_mask = torch.all(x_mask, dim=-1).view(B, N)
        output = repadding(output, output_mask, 0)

        return output, output_mask


class SocialNet(nn.Module):
    def __init__(self, hidden_size, head_num, max_drop_prob, depth=3):
        super(SocialNet, self).__init__()
        drop_prob = [prob.item() for prob in torch.linspace(0, max_drop_prob, depth)]
        self.mh_selfatt = nn.ModuleList(
            [
                TransformerEncoderBlock(hidden_size, head_num, drop_prob[i])
                for i in range(depth)
            ]
        )

    def forward(self, x, x_mask):
        for att_layer in self.mh_selfatt:
            x = att_layer(x, x_mask)
        output = x
        return output


class SocialNetV2(nn.Module):
    """
    升级版异构图交互网络 (Phase 3)。

    原始 SocialNet 仅建模 agent↔agent 自注意力。
    V2 新增 agent→lane cross-attention，使轨迹编码与地图上下文深度交互。

    架构 (每层):
        agent_feat → self-attn (agent↔agent)   → agent_feat'
        agent_feat' + lane_feats → cross-attn   → lane-aware agent_feat

    Args:
        hidden_size:   特征维度 De。
        head_num:      多头注意力头数。
        max_drop_prob: 最大 dropout 比例。
        depth:         Transformer 层数。
    """

    def __init__(
        self, hidden_size=256, head_num=8, max_drop_prob=0.2, depth=3,
    ):
        super().__init__()
        drop_prob = [prob.item() for prob in torch.linspace(0, max_drop_prob, depth)]

        # Agent self-attention
        self.agent_att = nn.ModuleList([
            TransformerEncoderBlock(hidden_size, head_num, drop_prob[i])
            for i in range(depth)
        ])

        # Agent→Lane cross-attention
        self.lane_cross = nn.ModuleList([
            nn.MultiheadAttention(
                hidden_size, head_num, dropout=drop_prob[i], batch_first=True,
            )
            for i in range(depth)
        ])
        self.lane_norm = nn.ModuleList([
            nn.LayerNorm(hidden_size) for _ in range(depth)
        ])
        self.lane_ffn = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_size, hidden_size * 4), nn.ReLU(),
                nn.Dropout(drop_prob[i]), nn.Linear(hidden_size * 4, hidden_size),
            )
            for i in range(depth)
        ])

    def forward(
        self,
        agent_feat: torch.Tensor,      # (B, N, De)
        agent_mask: torch.Tensor,      # (B, N)  False=有效
        lane_feats: torch.Tensor = None,  # (B, L, De) 可选
        lane_mask: torch.Tensor = None,   # (B, L) 可选
    ) -> torch.Tensor:
        """
        若未传入 lane_feats，退化为 SocialNet 行为。

        Returns: agent_feat (B, N, De)
        """
        has_lanes = lane_feats is not None and lane_mask is not None

        for i in range(len(self.agent_att)):
            agent_feat = self.agent_att[i](agent_feat, agent_mask)

            if has_lanes:
                ca_out, _ = self.lane_cross[i](
                    query=agent_feat, key=lane_feats, value=lane_feats,
                    key_padding_mask=lane_mask,
                )
                agent_feat = self.lane_norm[i](agent_feat + ca_out)
                agent_feat = self.lane_norm[i](
                    agent_feat + self.lane_ffn[i](agent_feat)
                )

        return agent_feat

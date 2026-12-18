"""
===============================================================================
Agent-Lane 特征融合模块。
Agent-Lane Fusion — Cross-Attention + Concat baseline.

Phase 2 (IMPROVEMENT_WORKFLOW.md):
    - AgentLaneFusion: Cross-Attention (agent queries lanes)
    - ConcatFusion:     拼接 + MLP (baseline for ablation)

输入: agent_feat (B, De) + lane_feats (B, L, De) + lane_mask (B, L)
输出: fused agent feat (B, De)
===============================================================================
"""

import torch
import torch.nn as nn


class AgentLaneFusion(nn.Module):
    """
    Agent-Lane Cross-Attention 融合模块。

    Query:  target agent 特征 (B, De)
    Key/Value: lane segment 特征 (B, L_lanes, De)

    Args:
        De:       特征维度。
        head_num: 多头注意力头数。
        dropout:  注意力 dropout。
    """

    def __init__(self, De: int = 256, head_num: int = 8, dropout: float = 0.1):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=De, num_heads=head_num, dropout=dropout, batch_first=True,
        )
        self.norm1 = nn.LayerNorm(De)
        self.ffn = nn.Sequential(
            nn.Linear(De, De * 4), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(De * 4, De),
        )
        self.norm2 = nn.LayerNorm(De)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        agent_feat: torch.Tensor,  # (B, De)
        lane_feats: torch.Tensor,   # (B, L_lanes, De)
        lane_mask: torch.Tensor,    # (B, L_lanes)  True = 无效
    ) -> torch.Tensor:
        """Returns fused agent feature (B, De)."""
        query = agent_feat.unsqueeze(1)                 # (B, 1, De)
        attn_out, _ = self.cross_attn(
            query=query, key=lane_feats, value=lane_feats,
            key_padding_mask=lane_mask,
        )                                                # (B, 1, De)
        attn_out = attn_out.squeeze(1)                   # (B, De)
        fused = self.norm1(agent_feat + self.dropout(attn_out))
        fused = self.norm2(fused + self.dropout(self.ffn(fused)))
        return fused


class ConcatFusion(nn.Module):
    """
    简单拼接 + MLP 融合（消融实验基线）。

    Args:
        De: 特征维度。输出也为 De。
    """

    def __init__(self, De: int = 256):
        super().__init__()
        self.fuse_mlp = nn.Sequential(
            nn.Linear(De * 2, De), nn.ReLU(), nn.Linear(De, De),
        )

    def forward(
        self,
        agent_feat: torch.Tensor,  # (B, De)
        lane_feats: torch.Tensor,   # (B, L, De)
        lane_mask: torch.Tensor,    # (B, L)
    ) -> torch.Tensor:
        """Mean-pool valid lanes, concat with agent, MLP. Returns (B, De)."""
        valid = (~lane_mask).unsqueeze(-1).float()       # (B, L, 1)
        lane_sum = (lane_feats * valid).sum(dim=1)        # (B, De)
        lane_cnt = valid.sum(dim=1).clamp(min=1)           # (B, 1)
        lane_pooled = lane_sum / lane_cnt                  # (B, De)
        return self.fuse_mlp(torch.cat([agent_feat, lane_pooled], dim=-1))

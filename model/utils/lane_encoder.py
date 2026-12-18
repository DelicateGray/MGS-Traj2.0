"""
===============================================================================
车道/地图编码器 — VectorNet-style 子图编码。
Lane Encoder — VectorNet-style polyline subgraph encoding.

Phase 2 (IMPROVEMENT_WORKFLOW.md):
    PointNet-like MLP + max-pool → lane segment 特征 → 可选全局交互。

输入: (B, L_lanes, P, D_lane)  车道 polyline
输出: (B, L_lanes, De)         车道段特征
===============================================================================
"""

import torch
import torch.nn as nn


class LaneEncoder(nn.Module):
    """
    VectorNet-style 车道编码器。

    对每条车道中心线 polyline：
      1. 逐点 MLP（point-level）
      2. Max-pooling 聚合为 lane segment 特征
      3. 可选：全局自注意力交互

    Args:
        D_lane:   车道点输入特征维度 (默认 5: x, y, dx, dy, lane_id)。
        De:       嵌入/隐藏维度。
        head_num: 全局交互的 Transformer 头数。
        depth:    全局交互 Transformer 层数 (0 = 仅子图编码)。
        max_drop_prob: 最大 dropout 概率。
    """

    def __init__(
        self,
        D_lane: int = 5,
        De: int = 256,
        head_num: int = 8,
        depth: int = 1,
        max_drop_prob: float = 0.2,
    ):
        super().__init__()
        self.De = De

        # ── Point-level MLP ──
        self.point_mlp = nn.Sequential(
            nn.Linear(D_lane, De // 2),
            nn.LayerNorm(De // 2),
            nn.ReLU(),
            nn.Linear(De // 2, De),
            nn.LayerNorm(De),
            nn.ReLU(),
        )

        # ── 全局交互（可选）──
        self.depth = depth
        if depth > 0:
            from model.utils.model_utils import TransformerEncoderBlock
            drop_probs = [
                p.item() for p in torch.linspace(0, max_drop_prob, max(depth, 1))
            ]
            self.global_att = nn.ModuleList([
                TransformerEncoderBlock(De, head_num, drop_probs[i])
                for i in range(depth)
            ])
        else:
            self.global_att = None

    def forward(
        self,
        lanes: torch.Tensor,       # (B, L_lanes, P, D_lane)
        lane_mask: torch.Tensor,   # (B, L_lanes)  True = padding
    ) -> torch.Tensor:
        """
        Returns:
            lane_feats: (B, L_lanes, De)  车道段特征
        """
        B, L, P, D_lane = lanes.shape

        # 1. Point-level MLP
        pts = lanes.reshape(B * L * P, D_lane)
        pts_feat = self.point_mlp(pts)           # (B*L*P, De)
        pts_feat = pts_feat.reshape(B, L, P, self.De)  # (B, L, P, De)

        # 2. 掩码无效点
        mask_expanded = lane_mask.unsqueeze(-1).expand(-1, -1, P)  # (B, L, P)
        pts_feat_masked = pts_feat.clone()
        pts_feat_masked[mask_expanded] = -1e9     # 使 max 忽略

        # 3. Max-pooling 聚合 → lane segment 特征
        lane_feats, _ = pts_feat_masked.max(dim=2)  # (B, L, De)

        # 4. 全局交互（可选）
        if self.global_att is not None:
            for att_layer in self.global_att:
                lane_feats = att_layer(lane_feats, lane_mask)

        return lane_feats

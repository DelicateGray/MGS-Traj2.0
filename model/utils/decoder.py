import torch
import torch.nn as nn


class RTR_Decoder(nn.Module):
    def __init__(self, embed_dim, out_dim, Th):
        super(RTR_Decoder, self).__init__()
        self.mlp_layer1 = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.ReLU(),
            nn.Linear(embed_dim * 2, embed_dim),
        )
        self.mlp_layer2 = nn.Linear(embed_dim * Th, out_dim)

    def forward(self, x):
        B, N, L, D = x.shape
        output = self.mlp_layer1(x.reshape(B * N * L, D)).view(B, N, -1)
        output = self.mlp_layer2(output).view(B, N, -1, 2)
        return output


class STR_Decoder(nn.Module):
    def __init__(self, embed_dim, out_dim):
        super(STR_Decoder, self).__init__()
        self.mlp_layer = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.ReLU(),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, out_dim),
        )

    def forward(self, x):
        B, N, D = x.shape
        output = self.mlp_layer(x).view(B, N, -1, 2)
        return output


class PredDecoder(nn.Module):
    def __init__(self, in_dim, out_dim):
        super(PredDecoder, self).__init__()
        self.pred_net = nn.Sequential(
            nn.Linear(in_dim, in_dim * 2),
            nn.ReLU(),
            nn.Linear(in_dim * 2, in_dim),
            nn.ReLU(),
            nn.Linear(in_dim, out_dim),
        )

    def forward(self, x):
        B, D = x.shape
        pred = self.pred_net(x).view(B, -1, 2)
        return pred


# ══════════════════════════════════════════════════════════════════════════════
# 多模态 Goal-Conditioned 解码器（Phase 4 新增）
# ══════════════════════════════════════════════════════════════════════════════

class GoalPredictionHead(nn.Module):
    """
    目标点预测头 — 预测 K 个候选目标点 + 置信度。

    输入: agent 融合特征 (B, De)
    输出: goals (B, K, 2) + goal_scores (B, K)

    Args:
        De: 嵌入维度。
        K:  模态数（候选目标点数），默认 6。
    """

    def __init__(self, De: int = 256, K: int = 6):
        super().__init__()
        self.K = K
        self.goal_regressor = nn.Sequential(
            nn.Linear(De, De * 2), nn.LayerNorm(De * 2), nn.ReLU(),
            nn.Linear(De * 2, De), nn.LayerNorm(De), nn.ReLU(),
            nn.Linear(De, K * 2),
        )
        self.confidence_head = nn.Sequential(
            nn.Linear(De, De), nn.ReLU(), nn.Linear(De, K),
        )

    def forward(self, agent_feat):
        goals = self.goal_regressor(agent_feat).view(-1, self.K, 2)
        goal_scores = self.confidence_head(agent_feat)
        return goals, goal_scores


class TrajectoryCompletionHead(nn.Module):
    """
    轨迹补全头 — 给定目标点，生成完整轨迹。

    输入: agent 特征 (B, De) + 候选目标点 (B, K, 2)
    输出: K 条完整轨迹 (B, K, Tf, 2)

    Args:
        De: 嵌入维度。Tf: 未来时间步数。K: 模态数。
    """

    def __init__(self, De: int = 256, Tf: int = 25, K: int = 6):
        super().__init__()
        self.Tf = Tf
        self.K = K
        self.goal_proj = nn.Linear(2, De)
        self.agent_proj = nn.Linear(De, De)
        self.vel_proj = nn.Linear(2, De)          # 速度先验注入
        self.cross_attn = nn.MultiheadAttention(
            De, num_heads=8, dropout=0.1, batch_first=True,
        )
        self.norm1 = nn.LayerNorm(De)
        self.norm2 = nn.LayerNorm(De)
        self.ffn = nn.Sequential(
            nn.Linear(De, De * 4), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(De * 4, De),
        )
        self.traj_regressor = nn.Sequential(
            nn.Linear(De, De), nn.ReLU(), nn.Linear(De, 2),  # 输出 Δx, Δy
        )
        self.time_pos = nn.Parameter(torch.randn(1, 1, Tf, De) * 0.02)

    def forward(self, agent_feat, goals, last_vel=None):
        """
        agent_feat: (B, De)   — agent 融合特征
        goals:      (B, K, 2) — 候选目标点
        last_vel:   (B, 2)    — 历史最后一帧速度 (vx, vy)，可选

        Returns: (B, K, Tf, 2) — 绝对位置轨迹
        """
        B = agent_feat.shape[0]
        K = goals.shape[1]

        # ── 速度先验注入 ──
        if last_vel is not None and self.vel_proj is not None:
            vel_feat = self.vel_proj(last_vel)   # (B, De)
            agent_feat = agent_feat + vel_feat    # 残差注入

        time_q = self.time_pos.expand(B, K, -1, -1)          # (B, K, Tf, De)
        goal_emb = self.goal_proj(goals)                      # (B, K, De)
        agent_emb = self.agent_proj(agent_feat).unsqueeze(1).expand(-1, K, -1)
        kv = torch.stack([goal_emb, agent_emb], dim=2)        # (B, K, 2, De)

        trajs = []
        for k in range(K):
            q = time_q[:, k, :, :]                             # (B, Tf, De)
            kv_k = kv[:, k, :, :]                              # (B, 2, De)
            attn_out, _ = self.cross_attn(q, kv_k, kv_k)
            out = self.norm1(q + attn_out)
            out = self.norm2(out + self.ffn(out))
            delta = self.traj_regressor(out)                   # (B, Tf, 2)  位移增量
            traj_abs = torch.cumsum(delta, dim=1)              # (B, Tf, 2)  累积 → 绝对位置
            trajs.append(traj_abs.unsqueeze(1))
        return torch.cat(trajs, dim=1)                         # (B, K, Tf, 2)


class GoalPredDecoder(nn.Module):
    """
    完整的 Goal-Conditioned 解码器。

    组合 GoalPredictionHead + TrajectoryCompletionHead。

    Args:
        De: 嵌入维度。Tf: 未来时间步数。K: 模态数。
    """

    def __init__(self, De: int = 256, Tf: int = 25, K: int = 6):
        super().__init__()
        self.goal_head = GoalPredictionHead(De, K)
        self.traj_head = TrajectoryCompletionHead(De, Tf, K)

    def forward(self, agent_feat, last_vel=None):
        """Returns: trajs (B,K,Tf,2), goals (B,K,2), scores (B,K)."""
        goals, scores = self.goal_head(agent_feat)
        trajs = self.traj_head(agent_feat, goals, last_vel=last_vel)
        return trajs, goals, scores

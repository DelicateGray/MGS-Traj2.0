"""
===============================================================================
Miss Rate (MR) 评价指标 — 多模态轨迹预测标准指标。
Miss Rate — Standard multi-modal prediction metric.

定义: minFDE_K > threshold (默认 2.0m) 的样本比例。

Phase 5: 新增指标
===============================================================================
"""

import torch
from torchmetrics import Metric


class MissRate(Metric):
    """
    Miss Rate (MR).

    Args:
        K:         模态数 (默认 6)。
        threshold: 判定 miss 的距离阈值 (米)，默认 2.0m。
    """

    full_state_update = False
    higher_is_better = False

    def __init__(self, K: int = 6, threshold: float = 2.0,
                 dist_sync_on_step: bool = False):
        super().__init__(dist_sync_on_step=dist_sync_on_step)
        self.K = K
        self.threshold = threshold
        self.add_state("miss_count", default=torch.tensor(0), dist_reduce_fx="sum")
        self.add_state("total_count", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, pred: torch.Tensor, target: torch.Tensor) -> None:
        """
        Args:
            pred:   (B, K, Tf, 2) — K 条预测轨迹。
            target: (B, Tf, 2)    — GT 轨迹。
        """
        target_exp = target.unsqueeze(1).expand(-1, self.K, -1, -1)
        fde = torch.norm(
            pred[:, :, -1, :] - target_exp[:, :, -1, :], p=2, dim=-1
        )  # (B, K)
        min_fde, _ = fde.min(dim=1)
        self.miss_count += (min_fde > self.threshold).sum()
        self.total_count += pred.shape[0]

    def compute(self) -> torch.Tensor:
        return self.miss_count.float() / self.total_count

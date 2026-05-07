import torch
from torchmetrics import Metric

class RMSE(Metric):
    full_state_update = False
    higher_is_better = False

    def __init__(self, dist_sync_on_step=False):
        super().__init__(dist_sync_on_step=dist_sync_on_step)
        self.add_state("sum_l2_error", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("count", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, pred: torch.Tensor, target: torch.Tensor):
        """
        pred, target: (..., 2)
        """
        diff = pred - target                      # (..., 2)
        l2_sq = (diff ** 2).sum(dim=-1)           # (...,)

        self.sum_l2_error += l2_sq.sum()
        self.count += l2_sq.numel()

    def compute(self):
        mse = self.sum_l2_error / self.count
        return torch.sqrt(mse)

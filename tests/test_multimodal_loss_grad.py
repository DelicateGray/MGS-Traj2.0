import tempfile
import unittest

import torch

from model.utils.trainer_utils import MultiModalCriterion


class MultiModalLossGradTest(unittest.TestCase):
    def test_total_loss_keeps_autograd_graph(self):
        with tempfile.TemporaryDirectory() as log_dir:
            criterion = MultiModalCriterion(log_dir=log_dir, K=3)

            pred_trajs = torch.randn(4, 3, 5, 2, requires_grad=True)
            pred_goals = torch.randn(4, 3, 2, requires_grad=True)
            pred_scores = torch.randn(4, 3, requires_grad=True)
            target_traj = torch.randn(4, 5, 2)
            target_goal = target_traj[:, -1]

            losses = criterion.compute_loss(
                pred_trajs, pred_goals, pred_scores, target_traj, target_goal
            )

            self.assertIsInstance(losses["Total"], torch.Tensor)
            self.assertTrue(losses["Total"].requires_grad)

            losses["Total"].backward()

            self.assertIsNotNone(pred_trajs.grad)
            self.assertIsNotNone(pred_goals.grad)
            self.assertIsNotNone(pred_scores.grad)
            self.assertGreater(pred_trajs.grad.abs().sum().item(), 0.0)


if __name__ == "__main__":
    unittest.main()

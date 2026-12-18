import unittest

import numpy as np

from dataset.argoverse_dataset import ArgoverseDataset, FEATURE_DIM


class ArgoversePaddingMaskTest(unittest.TestCase):
    def _dataset(self):
        dataset = ArgoverseDataset.__new__(ArgoverseDataset)
        dataset.av_freq = 10
        dataset.av_history_steps = 50
        dataset.Th = 30
        dataset.Tf = 50
        dataset.T = dataset.Th + dataset.Tf
        dataset.N = 2
        dataset.D = FEATURE_DIM
        dataset.max_lanes = 0
        dataset.lanepoint_num = 0
        dataset.lanepoint_interval = 2.0
        return dataset

    def test_invalid_neighbor_padding_stays_masked_in_forecast_window(self):
        dataset = self._dataset()
        native_steps = 110

        focal = np.zeros((native_steps, FEATURE_DIM), dtype=np.float32)
        focal[:, 0] = np.arange(native_steps, dtype=np.float32)
        focal[:, 2] = 1.0

        neighbor_padding = np.zeros_like(focal)
        tracks = np.stack([focal, neighbor_padding], axis=0)

        track_masks = np.ones((2, native_steps), dtype=np.bool_)
        track_masks[0, :] = False
        track_masks[1, :10] = False

        _, traj_mask, _, _ = dataset._process_trajectories(
            {
                "agent_tracks": tracks,
                "agent_track_masks": track_masks,
            }
        )

        self.assertFalse(traj_mask[0].any().item())
        self.assertTrue(traj_mask[1].all().item())


if __name__ == "__main__":
    unittest.main()

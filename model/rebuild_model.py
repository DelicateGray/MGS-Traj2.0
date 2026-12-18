"""Joint highD RTR and STR pretraining, from random initialization."""

import torch.nn as nn

from model.utils.decoder import RTR_Decoder, STR_Decoder
from model.utils.encoder import AggregationNet, SocialNet, SpatiotemporalNet
from model.utils.model_utils import TrajMasking


class RebuildNet(nn.Module):
    """RTR and STR share the temporal encoder. STR also uses social interaction."""

    def __init__(self, config):
        super().__init__()
        common, stage = config["common"], config["rebuild"]
        self.seed = common["seed"]
        self.task = stage["task"]
        self.alpha = stage["alpha"]
        self.beta = stage["beta"]
        self.steps = common["Th"]
        self.Trtr = int(self.alpha * self.steps)
        self.Tstr = int(self.beta * self.steps)
        if not self.task["RTR"] and not self.task["STR"]:
            raise ValueError("At least one reconstruction task is required")
        if not (0 < self.Trtr < self.steps and 0 < self.Tstr < self.steps):
            raise ValueError("Both masks must leave visible history and supervision")
        if stage.get("pretrained_model_path") or stage.get("freeze_tsnet"):
            raise ValueError("highD reconstruction requires a random, trainable encoder")
        if stage.get("kinematic") or stage.get("dwa"):
            raise ValueError("This baseline requires kinematic=0 and dwa=0")

        width, heads, drop = common["De"], common["head_num"], stage["max_drop_prob"]
        self.ts_net = SpatiotemporalNet(
            common["D"], width, heads, common["Lmax"], drop,
            common["stnet_depth"], pe_type=common.get("pe_type", "learned"),
        )
        self.agg_net = AggregationNet(width, width, common["aggnet_depth"])
        self.social_net = SocialNet(width, heads, drop, common["socialnet_depth"])
        self.rtr_decoder = RTR_Decoder(width, 2 * self.Trtr, self.steps)
        self.str_decoder = STR_Decoder(width, 2 * self.Tstr)

    @staticmethod
    def _supervision(decoded, target, indices, times):
        batch, slot = indices.unbind(dim=1)
        # Decoder outputs are already ordered by increasing time. Only the
        # 15-step ground truth needs to be gathered at the selected steps.
        values = target[batch[:, None], slot[:, None], times]
        return decoded[batch, slot], values, indices, times

    def forward(self, traj, traj_mask, traj_target, sample_keys=None):
        """Return (prediction, truth, [batch, slot], time indices) per task."""
        if traj.shape[-2] != self.steps or traj_mask.shape != traj.shape[:-1]:
            raise ValueError("Reconstruction must receive history only")
        if traj_target.shape != traj[..., :2].shape:
            raise ValueError("Expected two position channels for each history point")

        masker = TrajMasking(traj_mask, self.alpha, self.beta)
        outputs = {}
        if self.task["RTR"]:
            if not self.training and sample_keys is None:
                raise ValueError("RTR validation requires (record, track, frame) keys")
            hidden, times = masker.random_masking(None if self.training else sample_keys, self.seed)
            temporal = self.ts_net(traj, traj_mask, hidden)
            outputs["RTR"] = self._supervision(
                self.rtr_decoder(temporal), traj_target, masker.indices, times,
            )
        if self.task["STR"]:
            hidden, times = masker.social_masking()
            temporal = self.ts_net(traj, traj_mask, hidden)
            vehicles, vehicle_mask = self.agg_net(temporal, traj_mask | hidden)
            social = self.social_net(vehicles, vehicle_mask)
            outputs["STR"] = self._supervision(
                self.str_decoder(social), traj_target, masker.indices, times,
            )
        return outputs

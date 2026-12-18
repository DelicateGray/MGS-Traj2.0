"""
轨迹预测网络 — 单模态 & 多模态 Goal-Conditioned。
通过 config["pred"]["multi_modal"] 切换模式。
"""

import torch
import torch.nn as nn
from typing import Optional

from model.utils.decoder import PredDecoder, GoalPredDecoder
from model.utils.encoder import SpatiotemporalNet, AggregationNet, SocialNet, SocialNetV2


class PredNet(nn.Module):
    """
    轨迹预测网络。

    支持两种模式:
      - multi_modal=False: 单模态 MLP 解码器 (legacy, A/B 对比)
      - multi_modal=True:  Goal-Conditioned K 模态解码器

    Args:
        config: 配置字典。
    """

    def __init__(self, config):
        super().__init__()
        self.task = config["pred"]["task"]
        self.pretrained_model_path = config["pred"].get("pretrained_model_path")
        self.multi_modal: bool = config["pred"].get("multi_modal", False)
        self.K: int = config["common"].get("K", 6)
        common = config["common"]
        pred_cfg = config["pred"]
        self.history_shape = (common["Th"], common["D"])

        # ── 共享编码器 ──
        self.ts_net = SpatiotemporalNet(
            common["D"], common["De"], common["head_num"], common["Lmax"],
            pred_cfg["max_drop_prob"], common["stnet_depth"],
            pe_type=common.get("pe_type", "learned"),
        )
        self.agg_net = AggregationNet(
            common["De"], common["De"], common["aggnet_depth"],
        )
        # 多模态时使用 SocialNetV2，单模态使用 SocialNet
        if self.multi_modal:
            self.social_net = SocialNetV2(
                common["De"], common["head_num"],
                pred_cfg["max_drop_prob"], common["socialnet_depth"],
            )
        else:
            self.social_net = SocialNet(
                common["De"], common["head_num"],
                pred_cfg["max_drop_prob"], common["socialnet_depth"],
            )

        # ── 解码器 ──
        if self.multi_modal:
            self.decoder = GoalPredDecoder(
                De=common["De"], Tf=common["Tf"], K=self.K,
            )
        else:
            self.decoder = PredDecoder(common["De"], common["Tf"] * 2)

        self.transfer_report = {}
        if self.pretrained_model_path:
            self._init_weights_from_pretrained()

    def _init_weights_from_pretrained(self):
        """Transfer all shared tensors, including BatchNorm buffers, or fail."""
        if self.multi_modal or not (self.task["RTR"] and self.task["STR"]):
            raise ValueError("highD transfer requires the joint RTR+STR encoder")
        state = torch.load(self.pretrained_model_path, map_location="cpu", weights_only=True)
        if not isinstance(state, dict) or not all(
            isinstance(k, str) and torch.is_tensor(v) for k, v in state.items()
        ):
            raise ValueError("Expected a pure rebuild state_dict")
        if not all(any(k.startswith(prefix) for k in state)
                   for prefix in ("rtr_decoder.", "str_decoder.")):
            raise ValueError("Expected a rebuild checkpoint with both decoders")

        for name in ("ts_net", "agg_net", "social_net"):
            module = getattr(self, name)
            prefix = name + "."
            extracted = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
            expected = module.state_dict()
            if expected.keys() != extracted.keys():
                raise ValueError(f"Incompatible {name} keys: {expected.keys() ^ extracted.keys()}")
            for key, ref in expected.items():
                value = extracted[key]
                if value.shape != ref.shape or value.dtype != ref.dtype:
                    raise ValueError(f"Incompatible shape or dtype for {name}.{key}")
                if not torch.isfinite(value).all():
                    raise ValueError(f"Non-finite value in {name}.{key}")
            module.load_state_dict(extracted, strict=True)
            self.transfer_report[name] = {
                "parameters": sum(p.numel() for p in module.parameters()),
                "state_tensors": len(extracted),
            }

    def forward(
        self, traj, traj_mask,
        lanes: Optional[torch.Tensor] = None,
        lane_mask: Optional[torch.Tensor] = None,
    ):
        """
        单模态返回: pred (B, Tf, 2)
        多模态返回: trajs (B, K, Tf, 2), goals (B, K, 2), scores (B, K)
        """
        if traj.ndim != 4 or traj.shape[-2:] != self.history_shape:
            raise ValueError(f"Expected history only, ending in dimensions {self.history_shape}")
        if traj_mask.shape != traj.shape[:-1] or traj_mask.dtype != torch.bool:
            raise ValueError("Expected a boolean missing mask for each history point")
        if self.multi_modal:
            last_vel = traj[:, 0, -1, 2:4]

        traj = self.ts_net(traj, traj_mask)
        traj, agent_mask = self.agg_net(traj, traj_mask)

        if self.multi_modal and isinstance(self.social_net, SocialNetV2):
            traj = self.social_net(
                traj, agent_mask,
                lane_feats=None, lane_mask=None,
            )
        else:
            traj = self.social_net(traj, agent_mask)

        # 解码目标车辆特征
        target_feat = traj[:, 0, :]  # (B, De)

        if self.multi_modal:
            return self.decoder(target_feat, last_vel=last_vel)
        else:
            return self.decoder(target_feat)

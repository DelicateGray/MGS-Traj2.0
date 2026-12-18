"""Losses, epoch accounting and coordinate conversion for highD."""
from collections import defaultdict
import math

import torch
import torch.nn as nn


class EpochTotals:
    def __init__(self):
        self.sums = defaultdict(float)
        self.counts = defaultdict(int)

    def update(self, terms):
        for name, (mean, count) in terms.items():
            if count <= 0 or not math.isfinite(mean):
                raise FloatingPointError(f"{name}: invalid mean {mean} or count {count}")
            self.sums[name] += mean * count
            self.counts[name] += count

    def means(self):
        if not self.counts:
            raise ValueError("No supervised samples")
        result = {name: total / self.counts[name] for name, total in self.sums.items()}
        result["Total"] = sum(result.values())
        return result


def prediction_loss(pred, target, settings, pos_std):
    if pred.shape != target.shape or pred.shape[1:] != (25, 2):
        raise ValueError("Expected single-mode predictions and labels [B,25,2]")
    error = pred - target
    if settings["loss_mode"] == "z_l1":
        return error.abs().mean()
    if settings["loss_mode"] != "meter_l1":
        raise ValueError("Unknown loss mode")
    meters = error * torch.as_tensor(pos_std, device=pred.device, dtype=pred.dtype)
    axes = pred.new_tensor(settings["axis_weights"])
    loss = (meters.abs() * axes).mean()
    if settings["near_weight"]:
        # Interpolate signed position errors, then take absolute values.
        nearby = torch.stack([meters[:, 0], meters[:, 5].lerp(meters[:, 6], .25),
                              meters[:, 14].lerp(meters[:, 15], .25)], dim=1)
        loss = loss + settings["near_weight"] * (nearby.abs() * axes).mean()
    return loss


def sampling_weights(traj, stats, factor):
    """Predeclared history-only buckets. Labels and neighbor futures are never used."""
    history = traj[:, 0, :15, 2:6]
    mu = torch.as_tensor(list(stats["vel_mean"]) + list(stats["acc_mean"]))
    sd = torch.as_tensor(list(stats["vel_std"]) + list(stats["acc_std"]))
    features = history * sd + mu
    peaks = features[:, :, 1:].abs().amax(1)
    low = features[:, -1, :2].norm(dim=-1) < 10
    vy, ax, ay = peaks[:, 0] >= .5, peaks[:, 1] >= 1.5, peaks[:, 2] >= .5
    dynamic = ax | ay | vy
    weight = torch.ones(len(traj), dtype=torch.float64)
    weight[low | dynamic] = factor
    audit = {key: int(bucket.sum()) for key, bucket in
             dict(low_speed=low, high_dynamic=dynamic, abs_ax_ge_1p5=ax,
                  abs_ay_ge_0p5=ay, abs_vy_ge_0p5=vy, upweight_candidates=low | dynamic).items()}
    audit.update(factor=factor, n=len(traj), effective_n=float(weight.sum() ** 2 / weight.square().sum()),
                 history_peak_vy_ax_ay=peaks.amax(0).tolist())
    return weight, audit


class CoordinateInverse:
    """Invert a batch once, leaving the supplied tensors untouched."""
    def __init__(self, seqs, meta, meta_index):
        self.seqs, self.meta, self.meta_index = seqs, meta, meta_index

    def batch_inverse(self):
        if any(len(seq) != len(self.meta_index) for seq in self.seqs):
            raise ValueError("Metadata and sequence counts differ")
        return [torch.stack([self.scenario_inverse(seq[i], self.meta[int(idx)])
                             for i, idx in enumerate(self.meta_index)]) for seq in self.seqs]

    @staticmethod
    def scenario_inverse(seq, meta):
        if meta.get("norm_method") != "zscore" or not meta.get("norm_stats"):
            raise ValueError("highD requires train-only Z-score statistics")
        stats = meta["norm_stats"]
        out = seq.clone()
        for start, field in ((0, "pos"), (2, "vel"), (4, "acc")):
            if seq.size(-1) >= start + 2:
                sd = seq.new_tensor(stats[field + "_std"])
                mean = seq.new_tensor(stats[field + "_mean"])
                out[..., start:start+2] = seq[..., start:start+2] * sd + mean
        out[..., :2] += seq.new_tensor(meta["centerPoint"])
        return out


# Kept for the original, separate multi-modal unit tests.
class MultiModalCriterion:
    """
    多模态轨迹预测损失函数。

    组合:
      1. Goal Loss: 目标点回归 L1 + 置信度交叉熵
      2. Trajectory Loss: Winner-Takes-All min-of-K L1
      3. (可选) Diversity Loss: 促进模态多样性

    Total = λ_goal × GoalLoss + λ_traj × TrajLoss

    Args:
        log_dir:           TensorBoard 日志目录。
        goal_loss_weight:  目标损失权重 λ_goal。
        traj_loss_weight:  轨迹损失权重 λ_traj。
        K:                 模态数。
    """

    def __init__(
        self, log_dir, goal_loss_weight=1.0, traj_loss_weight=1.0, K=6,
    ):
        from torch.utils.tensorboard import SummaryWriter
        self.loss_writer = SummaryWriter(log_dir)
        self.loss_func = nn.L1Loss()
        self.ce_loss = nn.CrossEntropyLoss()
        self.goal_weight = goal_loss_weight
        self.traj_weight = traj_loss_weight
        self.K = K

    def __call__(self, epoch, TrainLoss, ValLoss):
        for key in TrainLoss:
            if TrainLoss[key]:
                self.loss_writer.add_scalar(f"Train/{key}", TrainLoss[key], epoch)
        for key in ValLoss:
            if ValLoss[key]:
                self.loss_writer.add_scalar(f"Val/{key}", ValLoss[key], epoch)

    def compute_loss(self, pred_trajs, pred_goals, pred_scores,
                     target_traj, target_goal):
        """
        Args:
            pred_trajs:  (B, K, Tf, 2)  — K 条预测轨迹
            pred_goals:  (B, K, 2)     — K 个目标点
            pred_scores: (B, K)        — K 个置信度 logits
            target_traj: (B, Tf, 2)    — GT 轨迹
            target_goal: (B, 2)        — GT 终点
        Returns:
            {"Goal":..., "Traj":..., "Total":...}
        """
        B = pred_trajs.shape[0]
        batch_index = torch.arange(B, device=pred_trajs.device)

        # ── Goal Loss: min-of-K L1 regression + CE on confidence ──
        goal_err = torch.norm(
            pred_goals - target_goal.unsqueeze(1), p=1, dim=-1
        )  # (B, K)
        best_goal_idx = goal_err.argmin(dim=1)
        goal_reg_loss = self.loss_func(
            pred_goals[batch_index, best_goal_idx], target_goal,
        )
        # confidence: pseudo-label = index of min-FDE modality
        fde = torch.norm(
            pred_trajs[:, :, -1, :] - target_traj[:, -1, :].unsqueeze(1),
            p=2, dim=-1,
        )  # (B, K)
        conf_loss = self.ce_loss(pred_scores, fde.argmin(dim=1))
        goal_loss = goal_reg_loss + conf_loss

        # ── Trajectory Loss: Winner-Takes-All ──
        traj_err = torch.norm(
            pred_trajs - target_traj.unsqueeze(1), p=1, dim=(-2, -1)
        )  # (B, K)
        best_idx = traj_err.argmin(dim=1)
        traj_loss = self.loss_func(
            pred_trajs[batch_index, best_idx], target_traj,
        )

        total = self.goal_weight * goal_loss + self.traj_weight * traj_loss

        return {
            "Goal":  goal_loss,
            "Traj":  traj_loss,
            "Total": total,
        }



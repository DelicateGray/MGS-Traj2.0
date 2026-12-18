"""Original normalization for archived AV2 and NGSIM scripts only."""
import numpy as np
import torch


def compute_norm_stats(traj_tensor, mask_tensor):
    """
    从训练集轨迹计算 Z-score 统计量。
    仅使用 mask==0（有效点）的数据，避免填充值污染统计量。

    Args:
        traj_tensor: (N_samples, N, T, D) 或展平后的轨迹张量
        mask_tensor: (N_samples, N, T) bool 掩码 (True=padding)

    Returns:
        dict: {"pos_mean", "pos_std", "vel_mean", "vel_std", "acc_mean", "acc_std"}
              位置(x/y)共享一组均值和标准差，速度/加速度同理
    """
    valid = ~mask_tensor  # False=有效 → True=有效
    # 展平除特征维外的所有维度
    flat_traj = traj_tensor.reshape(-1, traj_tensor.shape[-1])
    flat_valid = valid.reshape(-1)

    sel = flat_traj[flat_valid]  # (N_valid, D)

    pos = sel[:, 0:2]   # x, y
    vel = sel[:, 2:4]   # vx, vy
    acc = sel[:, 4:6]   # ax, ay

    stats = {
        "pos_mean": pos.mean(dim=0).numpy(),   # shape (2,)
        "pos_std":  pos.std(dim=0).numpy(),
        "vel_mean": vel.mean(dim=0).numpy(),
        "vel_std":  vel.std(dim=0).numpy(),
        "acc_mean": acc.mean(dim=0).numpy(),
        "acc_std":  acc.std(dim=0).numpy(),
        "norm_method": "zscore",
    }
    # 防止 std=0 导致除零
    for key in ["pos_std", "vel_std", "acc_std"]:
        stats[key] = np.where(stats[key] < 1e-8, 1.0, stats[key])

    return stats


def apply_zscore_norm(traj, mask, norm_stats):
    """
    对 (B, N, T, D) 轨迹张量原地应用 Z-score 标准化。

    Args:
        traj:       (B, N, T, D) float tensor — 会被原地修改
        mask:       (B, N, T) bool tensor
        norm_stats: compute_norm_stats() 返回的统计量字典
    """
    pos_mean = torch.as_tensor(norm_stats["pos_mean"], dtype=traj.dtype, device=traj.device)
    pos_std  = torch.as_tensor(norm_stats["pos_std"],  dtype=traj.dtype, device=traj.device)
    vel_mean = torch.as_tensor(norm_stats["vel_mean"], dtype=traj.dtype, device=traj.device)
    vel_std  = torch.as_tensor(norm_stats["vel_std"],  dtype=traj.dtype, device=traj.device)
    acc_mean = torch.as_tensor(norm_stats["acc_mean"], dtype=traj.dtype, device=traj.device)
    acc_std  = torch.as_tensor(norm_stats["acc_std"],  dtype=traj.dtype, device=traj.device)

    traj[..., 0:2] = (traj[..., 0:2] - pos_mean) / pos_std
    traj[..., 2:4] = (traj[..., 2:4] - vel_mean) / vel_std
    traj[..., 4:6] = (traj[..., 4:6] - acc_mean) / acc_std

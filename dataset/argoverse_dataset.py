"""
===============================================================================
Argoverse v1/v2 数据集类 — D=6 纯运动学 + Z-score，保持原生 10 Hz。
===============================================================================

频率策略:
    HighD: 25 Hz → 下采样至 5 Hz (my_highd.py 内处理)
    Argoverse: 保持原生 10 Hz (不下采样)，直接输出 10 Hz 序列

时间帧对齐 (10 Hz):
    AV2: his_horizon=3s → Th=30步, fut_horizon=5s → Tf=50步, T=80
    AV1: his_horizon=3s → Th=30步, fut_horizon=5s → Tf=50步 (原生仅2s历史，自动裁剪)

特征维度 D=6: [x, y, vx, vy, ax, ay]
===============================================================================
"""

import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

FEATURE_DIM = 6

ARGOVERSE_V1_CONFIG = {"sampling_frequency": 10, "history_seconds": 2.0, "future_seconds": 3.0}
ARGOVERSE_V2_CONFIG = {"sampling_frequency": 10, "history_seconds": 5.0, "future_seconds": 6.0}


class ArgoverseDataset(Dataset):
    """
    Argoverse v1/v2 数据集，保持原生 10 Hz 输出。

    从 config 读取 his_horizon/fut_horizon（绝对秒数），
    按 10 Hz 计算对应的 Th/Tf 步数，不下采样。
    """

    def __init__(
        self, data_dir: str, version: int = 2, split: str = "train",
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        av_cfg = ARGOVERSE_V2_CONFIG if version == 2 else ARGOVERSE_V1_CONFIG
        self.av_freq: int = av_cfg["sampling_frequency"]       # 10 Hz
        self.av_hist_sec: float = av_cfg["history_seconds"]    # AV2:5s, AV1:2s
        self.av_fut_sec: float = av_cfg["future_seconds"]      # AV2:6s, AV1:3s
        self.av_history_steps: int = int(self.av_hist_sec * self.av_freq)
        self.av_future_steps: int = int(self.av_fut_sec * self.av_freq)

        # ── 保持 10 Hz，不下采样 ──
        self.av_downsample: int = 1

        if config is None:
            config = {}
        common = config.get("common", {})

        # ── 从绝对秒数计算 10 Hz 下的步数 ──
        his_sec = common.get("his_horizon", 3)      # 3s
        fut_sec = common.get("fut_horizon", 5)      # 5s
        self.Th: int = int(his_sec * self.av_freq)  # 3s × 10Hz = 30
        self.Tf: int = int(fut_sec * self.av_freq)  # 5s × 10Hz = 50
        self.T: int = self.Th + self.Tf             # 80

        self.N: int = common.get("N", 11)
        self.D: int = FEATURE_DIM
        self.max_lanes: int = common.get("L_lanes", 50)
        self.lanepoint_num: int = common.get("lanepoint_num", 20)
        self.lanepoint_interval: float = common.get("lanepoint_interval", 2.0)

        self.scenarios: List[Dict[str, Any]] = []
        self._load_scenarios()

    def _load_scenarios(self) -> None:
        """实际数据加载由 build_av_data.py 完成，此处保留接口。"""
        raise NotImplementedError(
            "请使用 build_av_data.py 预处理 Argoverse 数据：\n"
            "  python build_av_data.py --data_dir /path/to/av2 --output /path/to/output\n"
            "预处理后的 pickle 文件可由现有 RebuildTrainer/PredTrainer 直接加载。"
        )

    def __len__(self) -> int:
        return len(self.scenarios)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        scenario = self.scenarios[idx]
        traj, traj_mask, origin_xy, inv_rot = self._process_trajectories(scenario)
        lanes, lane_mask = self._process_lanes(scenario)
        return {
            "traj": traj, "traj_mask": traj_mask,
            "lanes": lanes, "lane_mask": lane_mask,
            "meta": {
                "scene_id": scenario.get("scene_id", str(idx)),
                "origin_xy": origin_xy,          # (2,)  全局坐标原点
                "inv_rot": inv_rot,              # (2,2) 逆旋转矩阵
            },
        }

    # ── 轨迹处理（D=6 + 原生 10 Hz，不下采样）───────────────────────

    def _process_trajectories(self, scenario) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray, np.ndarray]:
        """
        Agent-centric 归一化 + 窗口裁剪（10 Hz 原生帧）。
        
        窗口锚点: av_history_steps（最后一帧历史位置）
        窗口范围: [av_history_steps - Th,  av_history_steps + Tf)

        Returns:
            traj:      (N, T, D)  float32 处理后的轨迹
            traj_mask: (N, T)     bool    掩码
            origin_xy: (2,)       float   全局坐标原点（focal agent 锚点位置）
            inv_rot:   (2, 2)     float   逆旋转矩阵（用于反归一化）
        """
        agent_tracks = scenario["agent_tracks"]
        track_masks = scenario.get("agent_track_masks")
        if track_masks is None:
            track_masks = np.zeros(agent_tracks.shape[:2], dtype=np.bool_)
        else:
            track_masks = np.asarray(track_masks, dtype=np.bool_)
        N_agents = min(agent_tracks.shape[0], track_masks.shape[0], self.N)

        # ── 归一化原点: 目标车辆最后一帧历史位置 ──
        origin_xy = agent_tracks[0, self.av_history_steps - 1, :2].copy()

        # ── 朝向旋转角 ──
        heading_start = max(0, self.av_history_steps - self.Th)
        if self.av_history_steps >= 2:
            hv = agent_tracks[0, self.av_history_steps - 1, :2] - agent_tracks[0, heading_start, :2]
            angle = np.arctan2(hv[1], hv[0])
        else:
            angle = 0.0
        c, s = np.cos(-angle), np.sin(-angle)
        rot = np.array([[c, -s], [s, c]])

        # ── 窗口边界（10 Hz 原生帧）──
        win_start = self.av_history_steps - self.Th
        win_end   = self.av_history_steps + self.Tf

        processed = np.zeros((self.N, self.T, self.D), dtype=np.float32)  # (N, 80, 6)
        mask = np.ones((self.N, self.T), dtype=np.bool_)

        for a in range(N_agents):
            track = agent_tracks[a]
            total_native = min(track.shape[0], track_masks.shape[1])

            # 裁剪窗口（防越界）
            ws = max(0, win_start)
            we = min(total_native, win_end)
            window = track[ws:we]                     # (W_native, D_raw)
            window_mask = track_masks[a, ws:we]

            # ── 坐标旋转 ──
            xy = window[:, :2] - origin_xy
            xy_r = xy @ rot.T                         # (W, 2)

            # ── 速度 ──
            if window.shape[1] >= 4:
                vel = window[:, 2:4] @ rot.T
            else:
                vel = np.zeros_like(xy_r)

            # ── 加速度 ──
            if window.shape[1] >= 6:
                acc_raw = window[:, 4:6]
                acc = acc_raw @ rot.T
            else:
                acc = np.gradient(vel, axis=0) * self.av_freq

            # ── 直接逐帧填充（10 Hz，无下采样）──
            W = window.shape[0]
            for j in range(min(W, self.T)):
                if window_mask[j]:
                    continue
                processed[a, j, 0] = xy_r[j, 0]
                processed[a, j, 1] = xy_r[j, 1]
                processed[a, j, 2] = vel[j, 0]
                processed[a, j, 3] = vel[j, 1]
                processed[a, j, 4] = acc[j, 0]
                processed[a, j, 5] = acc[j, 1]
                mask[a, j] = False

        for a in range(N_agents, self.N):
            mask[a, :] = True

        return (
            torch.as_tensor(processed, dtype=torch.float32),
            torch.as_tensor(mask, dtype=torch.bool),
            origin_xy.astype(np.float32),
            rot.astype(np.float32),          # inv_rot = rot (因为 rot @ rot.T = I)
        )

    # ── 车道处理 ─────────────────────────────────────────────────────

    def _process_lanes(self, scenario) -> Tuple[torch.Tensor, torch.Tensor]:
        centerlines = scenario.get("lane_centerlines", [])
        L = min(len(centerlines), self.max_lanes)
        lanes = np.zeros((self.max_lanes, self.lanepoint_num, 5), dtype=np.float32)
        lane_mask = np.ones((self.max_lanes,), dtype=np.bool_)
        origin = scenario.get("map_origin", np.zeros(2))[:2]
        for i in range(L):
            cl = centerlines[i]
            if cl.shape[0] < 2:
                continue
            lane_mask[i] = False
            sampled = self._resample(cl, self.lanepoint_num, self.lanepoint_interval)
            for j in range(min(sampled.shape[0], self.lanepoint_num)):
                lanes[i, j, 0] = sampled[j, 0] - origin[0]
                lanes[i, j, 1] = sampled[j, 1] - origin[1]
                if j > 0:
                    lanes[i, j, 2] = sampled[j, 0] - sampled[j-1, 0]
                    lanes[i, j, 3] = sampled[j, 1] - sampled[j-1, 1]
            lanes[i, :, 4] = i
        return (
            torch.as_tensor(lanes, dtype=torch.float32),
            torch.as_tensor(lane_mask, dtype=torch.bool),
        )

    @staticmethod
    def _resample(points: np.ndarray, n: int, interval: float) -> np.ndarray:
        d = np.sqrt(np.sum(np.diff(points, axis=0)**2, axis=1))
        cum = np.concatenate(([0], np.cumsum(d)))
        total = cum[-1] if cum[-1] > 0 else 1.0
        nd = np.linspace(0, total, n)
        out = np.zeros((n, 2))
        out[:, 0] = np.interp(nd, cum, points[:, 0])
        out[:, 1] = np.interp(nd, cum, points[:, 1])
        return out

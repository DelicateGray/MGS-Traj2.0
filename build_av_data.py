"""
Argoverse 2 数据预处理 — 输出与 HighD 兼容的 TensorDataset pickle。
===========================================================================

Usage:
    pip install av2                                                   # 先装 API
    python build_av_data.py --data_dir /data/wyf/av2 --output /data/wyf/av2_processed

流程:
    1. 用 av2 API 读取原始 .parquet 文件 → 中间格式 (list of scenarios)
    2. 通过 ArgoverseDataset 处理轨迹/车道 (agent-centric 旋转+中心化, 10Hz 保持)
    3. 全局 Z-score 标准化 (仅从训练集计算统计量)
    4. 保存为 TensorDataset pickle (兼容 RebuildTrainer / PredTrainer)
"""

import os
import sys
import argparse
import numpy as np
import torch
import joblib
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm

# 确保项目路径
sys.path.insert(0, os.path.dirname(__file__))
from config import load_config
from dataset.argoverse_dataset import (
    ARGOVERSE_V2_CONFIG,
    ArgoverseDataset,
    FEATURE_DIM,
)
from utils.legacy_norm import compute_norm_stats, apply_zscore_norm


# ═══════════════════════════════════════════════════════════════════════════
#  Step 1: 从 Argoverse 2 原始数据构建 scenario 列表
# ═══════════════════════════════════════════════════════════════════════════

def load_av2_scenarios(av2_data_dir: str, config: dict, max_total: int = 0) -> list:
    """
    使用 av2 官方 API 读取 Argoverse 2 Motion Forecasting 数据集。

    AV2 标准目录结构（两种兼容）：
        {av2_data_dir}/
          train/
            {uuid}/
              scenario_{uuid}.parquet
              log_map_archive_{uuid}.json
          val/ ...
          test/ ...
        
        或:
          train/
            {uuid}.parquet      ← 直接在 split 目录下

    每个 scenario 输出为：
        agent_tracks:  np.ndarray (N_agents, T_raw, 6)
                        特征: [x, y, vx, vy, ax, ay]  — 原始坐标系，物理单位
        lane_centerlines: list of np.ndarray (N_pts, 2)
        map_origin:       np.ndarray (2,)
        scene_id:         str
    """
    try:
        from av2.datasets.motion_forecasting.scenario_serialization import (
            load_argoverse_scenario_parquet,
        )
        from av2.map.map_api import ArgoverseStaticMap
    except ImportError:
        print("[WARN] av2 未安装，使用示例数据测试。安装: pip install av2")
        return _generate_sample_scenarios(config, num=100)

    scenarios = []
    common = config.get("common", {})
    av_freq = ARGOVERSE_V2_CONFIG["sampling_frequency"]
    av_history_steps = int(ARGOVERSE_V2_CONFIG["history_seconds"] * av_freq)
    th = int(common.get("his_horizon", 3) * av_freq)
    tf = int(common.get("fut_horizon", 5) * av_freq)
    win_start = av_history_steps - th
    win_end = av_history_steps + tf
    N_max = config["common"].get("N", 11)

    # ── 辅助：递归收集所有场景文件 ──
    def _collect_scenario_files(split_dir: str):
        """返回 [(parquet_path, map_json_path), ...] 或 [(parquet_path, None), ...]"""
        result = []
        if not os.path.isdir(split_dir):
            return result
        for entry in sorted(os.listdir(split_dir)):
            entry_path = os.path.join(split_dir, entry)
            if os.path.isdir(entry_path):
                # AV2 典型结构: {uuid}/scenario_{uuid}.parquet + log_map_archive_{uuid}.json
                pq = None
                mj = None
                for f in os.listdir(entry_path):
                    fp = os.path.join(entry_path, f)
                    if f.startswith("scenario_") and f.endswith(".parquet"):
                        pq = fp
                    elif f.startswith("log_map_archive_") and f.endswith(".json"):
                        mj = fp
                if pq:
                    result.append((pq, mj))
            elif entry.endswith(".parquet"):
                # 扁平结构: *.parquet 直接放在 split 目录下
                result.append((entry_path, None))
        return result

    for split in ["train", "val", "test"]:
        if max_total > 0 and len(scenarios) >= max_total:
            break
        split_dir = os.path.join(av2_data_dir, split)
        files = _collect_scenario_files(split_dir)
        if not files:
            print(f"  [SKIP] {split_dir}: 未找到 .parquet 文件")
            continue

        for pq_path, map_path in tqdm(files, desc=f"Loading {split}"):
            if max_total > 0 and len(scenarios) >= max_total:
                break
            try:
                sc = load_argoverse_scenario_parquet(pq_path)
            except Exception as e:
                print(f"  [WARN] 跳过 {os.path.basename(pq_path)}: {e}")
                continue

            # ── Step A: 提取车辆轨迹 ──
            # ObjectState 字段: position(Tuple[float,float]), velocity(Tuple[float,float]),
            #                   heading(float), observed(bool), timestep(int)
            track_dict = {}
            for track in sc.tracks:
                obj_type = track.object_type.name if hasattr(track.object_type, 'name') else str(track.object_type)
                if obj_type not in ("VEHICLE", "AV"):
                    continue
                if not track.object_states:
                    continue

                timesteps = np.array(
                    [int(s.timestep) for s in track.object_states],
                    dtype=np.int64,
                )
                order = np.argsort(timesteps)
                timesteps = timesteps[order]

                states = np.array([
                    [s.position[0], s.position[1],
                     s.velocity[0], s.velocity[1],
                     s.heading]
                    for s in track.object_states
                ], dtype=np.float32)[order]

                # 计算加速度（AV2 原生不提供）
                if states.shape[0] >= 2:
                    vel = states[:, 2:4]
                    acc = np.gradient(vel, axis=0) * 10  # 10 Hz
                else:
                    acc = np.zeros((states.shape[0], 2), dtype=np.float32)

                states_full = np.concatenate([
                    states[:, :4],  # x, y, vx, vy
                    acc,            # ax, ay
                ], axis=-1)         # (T_raw, 6)

                track_dict[track.track_id] = {
                    "states": states_full,
                    "timesteps": timesteps,
                    "type": obj_type,
                }

            if not track_dict:
                continue

            # ── Step B: 确定 focal agent ──
            focal_id = sc.focal_track_id
            if focal_id not in track_dict:
                focal_id = max(track_dict.keys(),
                               key=lambda tid: len(track_dict[tid]["states"]))

            native_len = max(
                win_end,
                max(int(info["timesteps"].max()) + 1 for info in track_dict.values()),
            )

            def _densify_track(info, length):
                dense = np.zeros((length, FEATURE_DIM), dtype=np.float32)
                dense_mask = np.ones((length,), dtype=np.bool_)
                steps = info["timesteps"]
                valid = (steps >= 0) & (steps < length)
                dense[steps[valid]] = info["states"][valid]
                dense_mask[steps[valid]] = False
                return dense, dense_mask

            focal_dense, focal_mask = _densify_track(track_dict[focal_id], native_len)
            if win_start < 0 or focal_mask[win_start:win_end].any():
                continue  # focal agent 的训练/预测窗口必须完整

            # ── Step C: 按 focal 在前，其余在后排列，补齐到等长 ──
            sorted_ids = [focal_id] + [tid for tid in track_dict if tid != focal_id]
            sorted_ids = sorted_ids[:N_max]

            padded_tracks = []
            padded_masks = []
            for tid in sorted_ids:
                trk, trk_mask = _densify_track(track_dict[tid], native_len)
                padded_tracks.append(trk)
                padded_masks.append(trk_mask)
            agent_tracks = np.stack(padded_tracks, axis=0)  # (N, T_focal, 6)
            agent_track_masks = np.stack(padded_masks, axis=0)  # True=padding

            # ── Step D: 提取车道中心线 ──
            lane_centerlines = []
            if map_path and os.path.exists(map_path):
                try:
                    avm = ArgoverseStaticMap.from_json(map_path)
                    query_pt = focal_dense[av_history_steps - 1, :2]
                    for lane_seg in avm.get_nearby_lane_segments(query_pt, search_radius_m=60.0):
                        pts = avm.get_lane_segment_centerline(lane_seg.id)
                        if pts.shape[0] >= 2:
                            lane_centerlines.append(pts)
                except Exception:
                    pass  # 地图解析失败时跳过

            # ── Step E: 组装 scenario ──
            scenarios.append({
                "agent_tracks": agent_tracks,
                "agent_track_masks": agent_track_masks,
                "lane_centerlines": lane_centerlines,
                "map_origin": np.array([0.0, 0.0], dtype=np.float32),
                "scene_id": sc.scenario_id,
                "split": split,
            })

    print(f"  总计加载 {len(scenarios)} 个 scenarios")
    return scenarios


# ═══════════════════════════════════════════════════════════════════════════
#  Step 1b (fallback): 生成示例数据（av2 不可用时）
# ═══════════════════════════════════════════════════════════════════════════

def _generate_sample_scenarios(config: dict, num: int = 100) -> list:
    """生成随机示例数据供测试。"""
    common = config.get("common", {})
    T_total = int((common.get("his_horizon", 3) + common.get("fut_horizon", 5)) * 10)
    N = common.get("N", 11)
    scenarios = []
    for i in range(num):
        T_raw = T_total + np.random.randint(0, 20)
        xy = np.cumsum(np.random.randn(T_raw, 2) * 0.1, axis=0).astype(np.float32)
        vel = np.gradient(xy, axis=0) * 10
        acc = np.gradient(vel, axis=0) * 10
        tracks = np.concatenate([xy, vel, acc], axis=-1)  # (T_raw, 6)
        agents = np.stack([tracks + np.random.randn(*tracks.shape) * 0.5
                           for _ in range(min(N, 5))], axis=0)
        # 划分 train/val/test
        if i < num * 0.7:
            sp = "train"
        elif i < num * 0.85:
            sp = "val"
        else:
            sp = "test"
        scenarios.append({
            "agent_tracks": agents,
            "lane_centerlines": [],
            "map_origin": np.zeros(2, dtype=np.float32),
            "scene_id": f"sample_{i:05d}",
            "split": sp,
        })
    return scenarios


# ═══════════════════════════════════════════════════════════════════════════
#  Step 2: 通过 ArgoverseDataset 处理并 pickle
# ═══════════════════════════════════════════════════════════════════════════

def build_av_dataloaders(config: dict, scenarios_raw: list, output_dir: str):
    """
    将 scenario 列表处理成 TensorDataset pickle，与 HighD 格式完全兼容。
    """
    os.makedirs(output_dir, exist_ok=True)

    # ── 按 split 分组 ──
    train_scenarios = [s for s in scenarios_raw if s.get("split") == "train"]
    val_scenarios   = [s for s in scenarios_raw if s.get("split") == "val"]
    test_scenarios  = [s for s in scenarios_raw if s.get("split") == "test"]

    if not train_scenarios:
        # 如果没有 split 标记，随机划分
        all_scenarios = scenarios_raw
        train_scenarios, rest = train_test_split(all_scenarios, test_size=0.2, random_state=42)
        val_scenarios, test_scenarios = train_test_split(rest, test_size=0.5, random_state=42)

    print(f"  train: {len(train_scenarios)}  val: {len(val_scenarios)}  test: {len(test_scenarios)}")

    # ── 创建 Dataset 实例（处理空 split）──
    def _make_ds(scenarios_list):
        if not scenarios_list:
            return None
        ds = ArgoverseDataset.__new__(ArgoverseDataset)
        _init_dataset(ds, config, scenarios_list)
        return ds

    train_ds = _make_ds(train_scenarios)
    val_ds   = _make_ds(val_scenarios)
    test_ds  = _make_ds(test_scenarios)

    # ── 收集所有轨迹、掩码和逆变换参数 ──
    def collect(ds):
        if ds is None:
            return torch.empty(0), torch.empty(0), [], []
        trajs, masks, origins, inv_rots = [], [], [], []
        for i in tqdm(range(len(ds)), desc="Processing"):
            item = ds[i]
            trajs.append(item["traj"].unsqueeze(0))
            masks.append(item["traj_mask"].unsqueeze(0))
            origins.append(item["meta"]["origin_xy"])
            inv_rots.append(item["meta"]["inv_rot"])
        if not trajs:
            return torch.empty(0), torch.empty(0), [], []
        return (
            torch.cat(trajs, dim=0), torch.cat(masks, dim=0),
            origins, inv_rots,
        )

    train_trajs, train_masks, train_origins, train_inv_rots = collect(train_ds)
    val_trajs,   val_masks,   val_origins,   val_inv_rots   = collect(val_ds)

    # 如果 val 为空，从 train 切一部分
    if val_trajs.numel() == 0 and train_trajs.numel() > 1:
        n_val = max(1, len(train_trajs) // 5)
        val_trajs = train_trajs[:n_val]
        val_masks = train_masks[:n_val]
        val_origins = train_origins[:n_val]
        val_inv_rots = train_inv_rots[:n_val]
        train_trajs = train_trajs[n_val:]
        train_masks = train_masks[n_val:]
        train_origins = train_origins[n_val:]
        train_inv_rots = train_inv_rots[n_val:]

    test_trajs, test_masks, test_origins, test_inv_rots = collect(test_ds)
    # 如果 test 为空，从 val 切一部分
    if test_trajs.numel() == 0:
        if val_trajs.numel() > 1:
            n_test = max(1, len(val_trajs) // 2)
            test_trajs = val_trajs[:n_test]
            test_masks = val_masks[:n_test]
            test_origins = val_origins[:n_test]
            test_inv_rots = val_inv_rots[:n_test]
            val_trajs = val_trajs[n_test:]
            val_masks = val_masks[n_test:]
            val_origins = val_origins[n_test:]
            val_inv_rots = val_inv_rots[n_test:]
        elif train_trajs.numel() > 1:
            n_test = max(1, len(train_trajs) // 5)
            test_trajs = train_trajs[:n_test]
            test_masks = train_masks[:n_test]
            test_origins = train_origins[:n_test]
            test_inv_rots = train_inv_rots[:n_test]
            train_trajs = train_trajs[n_test:]
            train_masks = train_masks[n_test:]
            train_origins = train_origins[n_test:]
            train_inv_rots = train_inv_rots[n_test:]

    # ── Z-score 标准化（只从 train 算统计量）──
    norm_stats = compute_norm_stats(train_trajs, train_masks)
    apply_zscore_norm(train_trajs, train_masks, norm_stats)
    apply_zscore_norm(val_trajs,   val_masks,   norm_stats)
    apply_zscore_norm(test_trajs,  test_masks,  norm_stats)

    def _make_meta(trajs, origins, inv_rots):
        """每个样本的 meta，包含逆变换参数。"""
        return [
            {
                "norm_stats": norm_stats, "norm_method": "zscore",
                "centerPoint": origins[i].tolist(),
                "inv_rot": inv_rots[i],          # (2,2)
            }
            for i in range(len(trajs))
        ]

    train_metas = _make_meta(train_trajs, train_origins, train_inv_rots)
    val_metas   = _make_meta(val_trajs,   val_origins,   val_inv_rots)
    test_metas  = _make_meta(test_trajs,  test_origins,  test_inv_rots)

    # ── 保存 pred 数据集 ──
    pred_dir = f"{output_dir}/pred"
    os.makedirs(pred_dir, exist_ok=True)
    _batch_save(pred_dir, train_trajs, train_masks, val_trajs, val_masks,
                test_trajs, test_masks, train_metas, val_metas, test_metas,
                config)
    joblib.dump(norm_stats, f"{pred_dir}/norm_stats.pkl")
    print(f"  Z-score stats → {pred_dir}/norm_stats.pkl")

    # ── 保存 rebuild 数据集 (train = train+val, val = test) ──
    rebuild_dir = f"{output_dir}/rebuild"
    os.makedirs(rebuild_dir, exist_ok=True)
    rb_train_trajs = torch.cat([train_trajs, val_trajs], dim=0)
    rb_train_masks = torch.cat([train_masks, val_masks], dim=0)
    rb_train_metas = train_metas + val_metas
    rb_val_trajs   = test_trajs
    rb_val_masks   = test_masks
    rb_val_metas   = test_metas

    _batch_save(rebuild_dir, rb_train_trajs, rb_train_masks,
                rb_val_trajs, rb_val_masks,
                test_trajs, test_masks,  # test 同上
                rb_train_metas, rb_val_metas, test_metas,
                config, is_rebuild=True)

    print("Done!")


def _init_dataset(ds: ArgoverseDataset, config: dict, scenarios: list):
    """手动初始化 ArgoverseDataset 成员（绕过 _load_scenarios）。"""
    av_cfg = __import__('dataset.argoverse_dataset', fromlist=['ARGOVERSE_V2_CONFIG']).ARGOVERSE_V2_CONFIG
    ds.av_freq = av_cfg["sampling_frequency"]
    ds.av_hist_sec = av_cfg["history_seconds"]
    ds.av_fut_sec = av_cfg["future_seconds"]
    ds.av_history_steps = int(ds.av_hist_sec * ds.av_freq)
    ds.av_future_steps = int(ds.av_fut_sec * ds.av_freq)
    ds.av_downsample = 1
    common = config.get("common", {})
    ds.Th = int(common.get("his_horizon", 3) * ds.av_freq)
    ds.Tf = int(common.get("fut_horizon", 5) * ds.av_freq)
    ds.T = ds.Th + ds.Tf
    ds.N = common.get("N", 11)
    ds.D = FEATURE_DIM
    ds.max_lanes = common.get("L_lanes", 50)
    ds.lanepoint_num = common.get("lanepoint_num", 20)
    ds.lanepoint_interval = common.get("lanepoint_interval", 2.0)
    ds.scenarios = scenarios


def _batch_save(dir_path, train_trajs, train_masks, val_trajs, val_masks,
                test_trajs, test_masks, train_metas, val_metas, test_metas,
                config, is_rebuild=False):
    """保存为 TensorDataset pickle + meta pickle，兼容现有 Trainer。"""
    B = config["common"]["B"]

    def divide_meta(meta_list, drop_last=True):
        batches = []
        for i in range(0, len(meta_list), B):
            batch = meta_list[i:i + B]
            batches.append(batch)
        # 丢弃不完整的末 batch（仅在数据量充足时）
        if drop_last and len(batches) > 1 and len(batches[-1]) < B:
            batches.pop()
        return batches

    train_set = TensorDataset(train_trajs, train_masks)
    val_set   = TensorDataset(val_trajs,   val_masks)

    joblib.dump(train_set, f"{dir_path}/train_loader.pkl")
    joblib.dump(divide_meta(train_metas), f"{dir_path}/train_meta.pkl")
    joblib.dump(val_set, f"{dir_path}/val_loader.pkl")
    joblib.dump(divide_meta(val_metas), f"{dir_path}/val_meta.pkl")

    if not is_rebuild:
        test_set = TensorDataset(test_trajs, test_masks)
        joblib.dump(test_set, f"{dir_path}/test_loader.pkl")
        joblib.dump(divide_meta(test_metas), f"{dir_path}/test_meta.pkl")


# ═══════════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="/data/wyf/av2",
                        help="Argoverse 2 原始数据目录 (含 train/val/test 子目录)")
    parser.add_argument("--output", default="/data/wyf/av2_processed",
                        help="处理后数据输出目录")
    parser.add_argument("--config", default="config_av.yaml",
                        help="Argoverse 配置文件")
    parser.add_argument("--sample", type=int, default=0,
                        help="生成示例数据条数 (0=使用真实数据)")
    parser.add_argument("--max", type=int, default=0,
                        help="最多加载的场景数 (0=不限制，大数据集建议先用 --max 100 测试)")
    args = parser.parse_args()

    config = load_config(args.config) if os.path.exists(args.config) else load_config("config.yaml")

    # AV2 10Hz 步数覆盖
    av_freq = 10
    his_sec = config["common"].get("his_horizon", 3)
    fut_sec = config["common"].get("fut_horizon", 5)
    config["common"]["Th"] = int(his_sec * av_freq)
    config["common"]["Tf"] = int(fut_sec * av_freq)
    config["common"]["T"]  = config["common"]["Th"] + config["common"]["Tf"]
    config["common"]["downsampling_rate"] = 1  # AV 不下采样

    if args.sample > 0:
        scenarios_raw = _generate_sample_scenarios(config, num=args.sample)
    else:
        scenarios_raw = load_av2_scenarios(args.data_dir, config, max_total=args.max)

    if not scenarios_raw:
        print("[ERROR] 无有效 scenario。请检查数据目录或使用 --sample 100 测试。")
        sys.exit(1)

    build_av_dataloaders(config, scenarios_raw, args.output)

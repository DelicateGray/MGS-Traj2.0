"""
attention_visualizer.py
提取 PredNet 中 SpatiotemporalNet（时空运动）和 SocialNet（社会交互）的注意力权重，生成热力图。

用法:
    cd /home/wyf/MGS-Traj2.0-main
    python visualization/plot_attention.py

输出: ./log/attention_analysis/
"""

import sys
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import seaborn as sns
import joblib
from typing import Dict, List, Optional, Tuple
from collections import defaultdict
from einops import repeat
from torch.utils.data import DataLoader

from config import load_config
from model.pred_model import PredNet
from model.utils.model_utils import MultiheadAttention

# ══════════════════════════════════════════════════════════════════════════════
# 0. 全局设置
# ══════════════════════════════════════════════════════════════════════════════
matplotlib.rcParams["font.family"] = "DejaVu Sans"
matplotlib.rcParams["font.size"] = 11
sns.set_style("whitegrid")

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "log", "attention_analysis")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 选择 checkpoint（最新且 loss 最低的）
CHECKPOINT_PATH = os.path.join(
    PROJECT_ROOT,
    "log/pred/11/2026-06-08-22_17_40/checkpoint/"
    "checkpoint_149_last_0.010955_0.011468_.pth",
)
DATA_DIR = "/data/wyf/highD/pred"
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

print(f"[Device] {DEVICE}")
print(f"[Output] {OUTPUT_DIR}")


# ══════════════════════════════════════════════════════════════════════════════
# 1. Attention 收集 — Monkey-Patch MultiheadAttention
# ══════════════════════════════════════════════════════════════════════════════
def install_attention_hooks(model: PredNet):
    """
    替换所有 MultiheadAttention 实例的 forward 方法，使其在推理时同时返回
    注意力权重，存入 attention_cache 字典。

    Returns:
        attention_cache: dict, key=module_name, value=list of attention tensors
    """
    cache = defaultdict(list)

    for module_name, module in model.named_modules():
        if not isinstance(module, MultiheadAttention):
            continue

        # 闭包绑定当前 module
        def _make_patched(mod, name):
            def patched_forward(
                query, key, value,
                att_mask=None, key_mask=None,
            ):
                B, Lq, Lk = query.shape[0], query.shape[1], key.shape[1]
                device = query.device

                # ── Q/K/V 投影 ──
                q = mod.q_linear(query)
                k = mod.k_linear(key)
                v = mod.v_linear(value)
                q = q.view(B, -1, mod.num_heads, mod.head_dim).transpose(1, 2)
                k = k.view(B, -1, mod.num_heads, mod.head_dim).transpose(1, 2)
                v = v.view(B, -1, mod.num_heads, mod.head_dim).transpose(1, 2)

                # ── 注意力分数 ──
                scores = torch.matmul(q, k.transpose(-2, -1)) / (mod.head_dim ** 0.5)

                # ── Mask 处理（与原版 MultiheadAttention 一致）──
                if att_mask is not None:
                    att_mask_exp = repeat(att_mask, "B Lq -> B 1 Lq Lk", Lk=Lk)
                    if key_mask is not None:
                        key_mask_exp = repeat(key_mask, "B Lk -> B 1 Lq Lk", Lq=Lq)
                        att_mask_exp = att_mask_exp.logical_or(key_mask_exp)
                else:
                    if key_mask is not None:
                        att_mask_exp = repeat(key_mask, "B Lk -> B 1 Lq Lk", Lq=Lq)
                    else:
                        att_mask_exp = torch.full(
                            (B, 1, Lq, Lk), fill_value=False, dtype=torch.bool,
                        ).to(device)

                scores = scores.masked_fill(att_mask_exp.bool(), -1e8)
                weights = mod.drop_path(F.softmax(scores, dim=-1))

                # ★ 保存注意力权重到 cache
                cache[name].append(weights.detach().cpu())

                # ── 输出 ──
                attn_output = torch.matmul(weights, v)
                attn_output = (
                    attn_output.transpose(1, 2)
                    .contiguous()
                    .view(B, -1, mod.embed_dim)
                )
                attn_output = mod.out_linear(attn_output)
                return attn_output

            return patched_forward

        module.forward = _make_patched(module, module_name)

    return cache


# ══════════════════════════════════════════════════════════════════════════════
# 2. 模型加载 & 数据准备
# ══════════════════════════════════════════════════════════════════════════════
def load_model_and_data():
    """加载配置、模型 checkpoint、测试数据。"""
    config = load_config(os.path.join(PROJECT_ROOT, "config.yaml"))

    # ── 模型 ──
    print(f"[Loading] {CHECKPOINT_PATH}")
    model = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    model.eval()

    # ── 数据 ──
    test_set = joblib.load(os.path.join(DATA_DIR, "test_loader.pkl"))
    test_data = DataLoader(
        test_set,
        batch_size=config["common"]["B"],
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        drop_last=True,
    )
    test_meta = joblib.load(os.path.join(DATA_DIR, "test_meta.pkl"))

    return config, model, test_data, test_meta


# ══════════════════════════════════════════════════════════════════════════════
# 3. 前向传播 → 收集 attention
# ══════════════════════════════════════════════════════════════════════════════
def run_inference_and_collect(
    model, test_data, test_meta,
    num_batches: int = 5,
) -> Dict:
    """
    运行 num_batches 批推理，收集每层的注意力权重 + 轨迹数据。
    """
    cache = install_attention_hooks(model)

    all_data = {
        "traj": [],          # 历史轨迹 (B, N, Th, D)
        "traj_mask": [],     # mask (B, N, Th)
        "traj_full": [],     # 完整轨迹 (B, N, T, D) — 用于计算物理距离
        "meta": [],
        "attention": cache,  # 引用，会被 install_attention_hooks 填充
    }

    with torch.no_grad():
        batch_iter = iter(test_data)
        meta_iter = iter(test_meta)
        for batch_idx in range(num_batches):
            traj, traj_mask = next(batch_iter)
            meta = next(meta_iter)

            # 取历史部分
            Th = 15
            traj_his = traj[:, :, :Th, :].to(DEVICE)
            traj_his_mask = traj_mask[:, :, :Th].to(DEVICE)

            # 前向传播（attention 自动累积到 cache 列表中，不清理）
            _ = model(traj_his, traj_his_mask)

            # 保存（deep copy 当前 batch 的 attention）
            all_data["traj"].append(traj_his.cpu())
            all_data["traj_mask"].append(traj_his_mask.cpu())
            all_data["traj_full"].append(traj.cpu())
            all_data["meta"].append(meta)

            print(f"  Batch {batch_idx + 1}/{num_batches}: "
                  f"traj={traj_his.shape}, "
                  f"ts_attn_layers={sum(1 for k in cache if 'ts_net' in k)}, "
                  f"social_attn_layers={sum(1 for k in cache if 'social_net' in k)}")

    return all_data


# ══════════════════════════════════════════════════════════════════════════════
# 4. 工具函数 — 解析 attention
# ══════════════════════════════════════════════════════════════════════════════
def get_ts_attention(cache: Dict, batch_idx: int, ego_idx: int = 0) -> Dict[str, torch.Tensor]:
    """
    从 cache 中提取 SpatiotemporalNet 各层目标车辆的时序注意力。

    SpatiotemporalNet 中 attention shape: (B*N, head_num, 15, 15)
    目标车辆在 flat batch 中的 index = batch_idx * N + ego_idx
    """
    result = {}
    B_times_N = 128 * 11  # batch_size * N_agents
    # 计算目标 agent 在 flat 维度中的索引
    flat_idx = batch_idx * 11 + ego_idx  # N=11

    for key, attn_list in cache.items():
        if "ts_net" not in key:
            continue
        # attn_list: list of tensors from each forward call
        # 每个元素: (B*N, head_num, L, L)
        if batch_idx < len(attn_list):
            attn = attn_list[batch_idx]       # (B*N, head_num, 15, 15)
            if flat_idx < attn.shape[0]:
                attn_ego = attn[flat_idx]     # (head_num, 15, 15)
                result[key] = attn_ego
            else:
                # Fallback: 取第 0 个
                result[key] = attn[0]
    return result


def get_social_attention(cache: Dict, batch_idx: int) -> Dict[str, torch.Tensor]:
    """
    从 cache 中提取 SocialNet 各层的 agent-agent 注意力。

    SocialNet 中 attention shape: (B, head_num, N, N) = (128, 8, 11, 11)
    """
    result = {}
    for key, attn_list in cache.items():
        if "social_net" not in key:
            continue
        if batch_idx < len(attn_list):
            attn = attn_list[batch_idx]   # (B, head_num, N, N)
            result[key] = attn            # 返回整个 batch 的所有 attention
    return result


def compute_agent_distances(traj_full: torch.Tensor):
    """
    计算目标车辆(索引0)与其他车辆的欧氏距离（基于最后观测帧）。

    Args:
        traj_full: (B, N, T, D=6), D 的前两维是 (x, y)

    Returns:
        distances: (B, N) — ego 与各 agent 的距离
    """
    Th = 15
    # 取历史最后一帧的位置
    ego_pos = traj_full[:, 0, Th - 1, :2]    # (B, 2)
    others_pos = traj_full[:, :, Th - 1, :2]  # (B, N, 2)
    distances = torch.norm(others_pos - ego_pos.unsqueeze(1), dim=-1)  # (B, N)
    return distances


# ══════════════════════════════════════════════════════════════════════════════
# 5. 绘图函数
# ══════════════════════════════════════════════════════════════════════════════
def get_layer_label(name: str) -> str:
    """从模块全名提取简洁标签。"""
    if "ts_net" in name:
        if "att_layer.0" in name:
            return "TS Layer 1"
        elif "att_layer.1" in name:
            return "TS Layer 2"
        return name
    if "social_net" in name:
        if "mh_selfatt.0" in name:
            return "Social Layer 1"
        elif "mh_selfatt.1" in name:
            return "Social Layer 2"
        elif "mh_selfatt.2" in name:
            return "Social Layer 3"
        return name
    return name


def plot_ts_attention_heatmap(
    ts_attns: Dict[str, torch.Tensor],
    save_path: str,
    scenario_label: str = "",
):
    """
    图 1: 时空注意力矩阵 (15×15)
    展示目标车辆各时间步之间的注意力模式。
    """
    n_layers = len(ts_attns)
    if n_layers == 0:
        print("  [Skip] No TS attention found")
        return

    fig, axes = plt.subplots(1, n_layers, figsize=(6 * n_layers, 5))
    if n_layers == 1:
        axes = [axes]

    for ax, (name, attn_ego) in zip(axes, ts_attns.items()):
        # attn_ego: (head_num, 15, 15) → 对 head 取平均
        attn_mean = attn_ego.mean(dim=0).numpy()  # (15, 15)

        sns.heatmap(
            attn_mean, ax=ax,
            cmap="YlOrRd",
            xticklabels=[f"t{i}" for i in range(15)],
            yticklabels=[f"t{i}" for i in range(15)],
            cbar_kws={"label": "Attention"},
            vmin=0, vmax=float(attn_mean.max()),
        )
        ax.set_title(f"{get_layer_label(name)}\n{scenario_label}", fontsize=13)
        ax.set_xlabel("Key Time Step", fontsize=11)
        ax.set_ylabel("Query Time Step", fontsize=11)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  [Saved] {save_path}")


def plot_ts_multihead(
    ts_attns: Dict[str, torch.Tensor],
    save_path: str,
    scenario_label: str = "",
):
    """
    图 2: 时空注意力 — 多头对比 (2×4 子图)
    展示同一层 8 个 head 各自的 15×15 注意力模式。
    """
    if len(ts_attns) == 0:
        return

    # 取最后一层
    last_key = list(ts_attns.keys())[-1]
    attn_ego = ts_attns[last_key]  # (head_num=8, 15, 15)

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for head_idx, ax in enumerate(axes.flat):
        if head_idx < attn_ego.shape[0]:
            attn_h = attn_ego[head_idx].numpy()
            sns.heatmap(
                attn_h, ax=ax, cmap="YlOrRd",
                cbar=False, xticklabels=5, yticklabels=5,
                vmin=0, vmax=float(attn_ego.max()),
            )
            ax.set_title(f"Head {head_idx}", fontsize=10)
        else:
            ax.axis("off")
        ax.set_xlabel("") if head_idx < 4 else ax.set_xlabel("Key Time Step")

    fig.suptitle(
        f"TS Multi-Head Attention — {get_layer_label(last_key)}\n{scenario_label}",
        fontsize=14, y=1.01,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  [Saved] {save_path}")


def plot_social_attention_heatmap(
    social_attns: Dict[str, torch.Tensor],
    scenario_idx: int,
    n_valid_agents: int,
    save_path: str,
    scenario_label: str = "",
):
    """
    图 3: 社会注意力矩阵 (N_valid × N_valid)
    SocialNet 每层的 agent-agent 注意力（一个场景）。
    """
    n_layers = len(social_attns)
    if n_layers == 0:
        print("  [Skip] No social attention found")
        return

    fig, axes = plt.subplots(1, n_layers, figsize=(6 * n_layers, 5))
    if n_layers == 1:
        axes = [axes]

    labels = ["Ego"] + [f"A{i}" for i in range(1, n_valid_agents)]

    for ax, (name, attn_batch) in zip(axes, social_attns.items()):
        # attn_batch: (B, head_num, N, N)
        # 取指定场景，对 head 取平均
        attn_scene = attn_batch[scenario_idx].mean(dim=0).numpy()  # (N, N)
        # 只取有效 agent
        attn_scene = attn_scene[:n_valid_agents, :n_valid_agents]

        sns.heatmap(
            attn_scene, ax=ax,
            cmap="YlOrRd",
            xticklabels=labels,
            yticklabels=labels,
            cbar_kws={"label": "Attention"},
            vmin=0, vmax=float(attn_scene.max()) if attn_scene.max() > 0 else 1.0,
            annot=True, fmt=".2f", annot_kws={"fontsize": 7},
        )
        ax.set_title(f"{get_layer_label(name)}\n{scenario_label}", fontsize=13)
        ax.set_xlabel("Key Agent", fontsize=11)
        ax.set_ylabel("Query Agent", fontsize=11)
        # 高亮 Ego 行
        for spine in ["top", "bottom", "left", "right"]:
            ax.spines[spine].set_visible(True)
            ax.spines[spine].set_linewidth(1.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  [Saved] {save_path}")


def plot_social_multihead(
    social_attns: Dict[str, torch.Tensor],
    scenario_idx: int,
    n_valid_agents: int,
    save_path: str,
    scenario_label: str = "",
):
    """
    图 4: 社会注意力 — 多头对比 (2×4 子图)
    展示同一层 8 个 head 各自的 agent-agent 注意力模式。
    """
    if len(social_attns) == 0:
        return

    # 取最后一层
    last_key = list(social_attns.keys())[-1]
    attn_batch = social_attns[last_key]  # (B, head_num, N, N)
    attn_scene = attn_batch[scenario_idx]  # (head_num, N, N)
    attn_scene = attn_scene[:, :n_valid_agents, :n_valid_agents]

    labels = ["Ego"] + [f"A{i}" for i in range(1, n_valid_agents)]

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for head_idx, ax in enumerate(axes.flat):
        if head_idx < attn_scene.shape[0]:
            attn_h = attn_scene[head_idx].numpy()
            sns.heatmap(
                attn_h, ax=ax, cmap="YlOrRd",
                cbar=False,
                xticklabels=labels if head_idx >= 4 else [],
                yticklabels=labels if head_idx % 4 == 0 else [],
                vmin=0, vmax=float(attn_scene.max()),
                annot=(n_valid_agents <= 6), fmt=".2f",
                annot_kws={"fontsize": 7},
            )
            ax.set_title(f"Head {head_idx}", fontsize=10)
        else:
            ax.axis("off")

    fig.suptitle(
        f"Social Multi-Head Attention — {get_layer_label(last_key)}\n{scenario_label}",
        fontsize=14, y=1.01,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  [Saved] {save_path}")


def plot_attention_vs_distance(
    social_attns: Dict[str, torch.Tensor],
    traj_full: torch.Tensor,
    scenario_idx: int,
    save_path: str,
    scenario_label: str = "",
):
    """
    图 5: Ego→其他 agent 的注意力权重 vs 物理距离的散点图。
    如果模型学到了距离门控，应该有明显的负相关。
    """
    if len(social_attns) == 0:
        return

    # 取最后一层
    last_key = list(social_attns.keys())[-1]
    attn_batch = social_attns[last_key]  # (B, head_num, N, N)

    # Ego(索引0) 对各 agent 的注意力
    attn_scene = attn_batch[scenario_idx].mean(dim=0)  # (N, N) — mean over heads
    ego_attn_to_others = attn_scene[0, 1:].numpy()     # (N-1,)

    # 物理距离
    distances = compute_agent_distances(traj_full)     # (B, N)
    ego_distances = distances[scenario_idx, 1:].numpy()  # (N-1,)

    # 计算 Pearson 相关系数
    valid = ego_attn_to_others > 1e-6  # 过滤 padding（注意力接近0的agent）
    if valid.sum() >= 3:
        r = np.corrcoef(ego_distances[valid], ego_attn_to_others[valid])[0, 1]
    else:
        r = np.nan

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # ── 左: 散点图 ──
    ax = axes[0]
    ax.scatter(
        ego_distances, ego_attn_to_others,
        s=120, alpha=0.7, edgecolors="k", linewidth=0.5,
        c=np.arange(len(ego_distances)), cmap="tab10",
    )
    ax.set_xlabel("Physical Distance (m)", fontsize=12)
    ax.set_ylabel("Attention Weight (Ego → Agent)", fontsize=12)
    ax.set_title(f"{scenario_label}\nPearson r = {r:.3f}", fontsize=13)
    ax.grid(alpha=0.3)

    # ── 右: 条形图 (按距离排序) ──
    ax = axes[1]
    sorted_idx = np.argsort(ego_distances)
    sorted_dist = ego_distances[sorted_idx]
    sorted_attn = ego_attn_to_others[sorted_idx]
    colors = plt.cm.YlOrRd(sorted_attn / (sorted_attn.max() + 1e-8))

    x_labels = [f"A{s+1}" for s in sorted_idx]
    ax.bar(range(len(sorted_attn)), sorted_attn, color=colors, edgecolor="k", linewidth=0.5)
    ax.set_xticks(range(len(sorted_attn)))
    ax.set_xticklabels(x_labels)
    ax.set_xlabel("Agent (sorted by distance)", fontsize=12)
    ax.set_ylabel("Attention Weight", fontsize=12)
    ax.set_title("Attention vs Distance (sorted)", fontsize=13)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  [Saved] {save_path}  (Pearson r = {r:.3f})")


def plot_social_layer_evolution(
    social_attns: Dict[str, torch.Tensor],
    scenario_idx: int,
    n_valid_agents: int,
    save_path: str,
    scenario_label: str = "",
):
    """
    图 6: SocialNet 三层注意力演化 — Ego 行横向对比。
    展示浅层→深层 Ego 对其他 agent 注意力的稀疏化过程。
    """
    if len(social_attns) < 2:
        return

    n_layers = len(social_attns)
    fig, axes = plt.subplots(1, n_layers, figsize=(5 * n_layers, 4.5))
    if n_layers == 1:
        axes = [axes]

    labels = ["Ego"] + [f"A{i}" for i in range(1, n_valid_agents)]
    sorted_keys = sorted(social_attns.keys())

    for ax, key in zip(axes, sorted_keys):
        attn_batch = social_attns[key]
        attn_scene = attn_batch[scenario_idx].mean(dim=0).numpy()
        attn_scene = attn_scene[:n_valid_agents, :n_valid_agents]

        # 只画 Ego 行（索引 0）
        ego_row = attn_scene[0, :]

        colors = plt.cm.YlOrRd(ego_row / (ego_row.max() + 1e-8))
        bars = ax.bar(range(n_valid_agents), ego_row, color=colors,
                      edgecolor="k", linewidth=0.5)
        ax.set_xticks(range(n_valid_agents))
        ax.set_xticklabels(labels, rotation=45, fontsize=9)
        ax.set_ylim(0, max(ego_row.max() * 1.2, 0.3))
        ax.set_title(get_layer_label(key), fontsize=12)
        ax.set_ylabel("Attention (Ego→Agent)", fontsize=10)
        ax.grid(axis="y", alpha=0.3)

        # 标注注意力集中度（熵的倒数 / max attention）
        if ego_row.sum() > 0:
            entropy = -np.sum(ego_row * np.log(ego_row + 1e-8))
            max_entropy = np.log(n_valid_agents)
            concentration = 1 - entropy / max_entropy
            ax.text(0.95, 0.95, f"conc={concentration:.2f}",
                    transform=ax.transAxes, ha="right", va="top",
                    fontsize=9, bbox=dict(boxstyle="round", fc="wheat", alpha=0.8))

    fig.suptitle(f"Social Attention Layer Evolution\n{scenario_label}",
                 fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  [Saved] {save_path}")


def plot_summary_figure(
    ts_attns: Dict[str, torch.Tensor],
    social_attns: Dict[str, torch.Tensor],
    scenario_idx: int,
    n_valid_agents: int,
    save_path: str,
    scenario_label: str = "",
):
    """
    图 7: 综合摘要 — 上排时空注意力，下排社会注意力。
    """
    fig = plt.figure(figsize=(18, 10))

    # ── 上排: 时空注意力 ──
    n_ts = len(ts_attns)
    ts_keys = sorted(ts_attns.keys())
    for i, key in enumerate(ts_keys):
        ax = fig.add_subplot(2, max(n_ts, len(social_attns)), i + 1)
        attn_ego = ts_attns[key].mean(dim=0).numpy()
        sns.heatmap(
            attn_ego, ax=ax, cmap="YlOrRd",
            xticklabels=5, yticklabels=5, cbar=(i == n_ts - 1),
            vmin=0,
        )
        ax.set_title(f"{get_layer_label(key)}", fontsize=12)
        ax.set_xlabel("Key Time"); ax.set_ylabel("Query Time")

    # ── 下排: 社会注意力 ──
    n_social = len(social_attns)
    social_keys = sorted(social_attns.keys())
    labels = ["Ego"] + [f"A{i}" for i in range(1, n_valid_agents)]
    for i, key in enumerate(social_keys):
        ax = fig.add_subplot(2, max(n_ts, n_social), max(n_ts, n_social) + i + 1)
        attn_batch = social_attns[key]
        attn_scene = attn_batch[scenario_idx].mean(dim=0).numpy()
        attn_scene = attn_scene[:n_valid_agents, :n_valid_agents]
        sns.heatmap(
            attn_scene, ax=ax, cmap="YlOrRd",
            xticklabels=labels, yticklabels=labels,
            cbar=(i == n_social - 1),
            vmin=0,
        )
        ax.set_title(f"{get_layer_label(key)}", fontsize=12)
        ax.set_xlabel("Key Agent"); ax.set_ylabel("Query Agent")

    fig.suptitle(
        f"Attention Analysis — {scenario_label}",
        fontsize=16, y=1.01,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  [Saved] {save_path}")


def plot_scenario_social_topology(
    social_attns: Dict[str, torch.Tensor],
    scenario_idx: int,
    n_valid_agents: int,
    save_path: str,
    scenario_label: str = "",
):
    """
    图 8: 社会注意力拓扑图 — 每个 head 的 top-2 交互关系。
    以 Ego 为中心画出各 head 关注的主要邻居方向。
    """
    if len(social_attns) == 0:
        return

    # 取最后一层
    last_key = list(social_attns.keys())[-1]
    attn_batch = social_attns[last_key]
    attn_scene = attn_batch[scenario_idx]  # (head_num, N, N)

    n_heads = attn_scene.shape[0]
    # 构建 per-head top-2 交互
    # 对每个 head，Ego(索引0) 对其他 agent 的注意力
    topk_data = []
    for h in range(n_heads):
        ego_attn = attn_scene[h, 0, 1:n_valid_agents]  # Ego → others
        top2_vals, top2_idx = torch.topk(ego_attn, min(2, n_valid_agents - 1))
        topk_data.append({
            "head": h,
            "top_agents": [(top2_idx[j].item() + 1, top2_vals[j].item())
                           for j in range(len(top2_idx))],
        })

    # 可视化
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for head_idx, ax in enumerate(axes.flat):
        if head_idx >= n_heads:
            ax.axis("off")
            continue

        ax.set_xlim(-2, 2)
        ax.set_ylim(-2, 2)
        ax.set_aspect("equal")

        # 画 Ego（中心）
        circle = plt.Circle((0, 0), 0.2, color="green", ec="k", linewidth=1.5, zorder=10)
        ax.add_patch(circle)
        ax.text(0, -0.4, "Ego", ha="center", fontsize=10, fontweight="bold")

        # 画其他 agent（均匀分布在圆周上）
        n_others = n_valid_agents - 1
        angles = np.linspace(0, 2 * np.pi, n_others, endpoint=False)
        agent_pos = {}
        for i, angle in enumerate(angles):
            x, y = np.cos(angle) * 1.5, np.sin(angle) * 1.5
            agent_pos[i + 1] = (x, y)
            ax.scatter(x, y, s=80, c="gray", edgecolors="k", linewidth=0.5, zorder=5)
            ax.text(x, y - 0.25, f"A{i+1}", ha="center", fontsize=8)

        # 画 Ego 对 top-2 的注意力连线
        top_info = topk_data[head_idx]
        for agent_idx, weight in top_info["top_agents"]:
            if agent_idx in agent_pos:
                x, y = agent_pos[agent_idx]
                lw = max(weight * 8, 0.5)
                ax.plot([0, x], [0, y], color="red", linewidth=lw, alpha=0.7, zorder=3)

        ax.set_title(f"Head {head_idx}", fontsize=11)
        ax.axis("off")

    fig.suptitle(
        f"Social Attention Topology — {get_layer_label(last_key)}\n{scenario_label}",
        fontsize=14, y=1.01,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  [Saved] {save_path}")


# ══════════════════════════════════════════════════════════════════════════════
# 6. 场景选择 — 找有代表性的场景
# ══════════════════════════════════════════════════════════════════════════════
def select_representative_scenarios(
    traj_full_list: List[torch.Tensor],
    traj_mask_list: List[torch.Tensor],
    num_scenarios: int = 3,
) -> List[Tuple[int, int, str]]:
    """
    从收集的 batch 中选择有代表性的场景。

    Returns:
        List of (batch_idx, scenario_idx_in_batch, label)
    """
    scenarios = []

    for batch_idx, (traj, mask) in enumerate(
        zip(traj_full_list, traj_mask_list)
    ):
        for s in range(min(traj.shape[0], 5)):  # 每 batch 取前 5 个
            # 统计有效 agent 数
            agent_mask = torch.all(mask[s] == 0, dim=-1)  # (N,), True=valid
            n_valid = agent_mask.sum().item()

            # 计算 Ego 的平均速度（判断运动状态）
            ego_vel = traj[s, 0, :, 2:4].norm(dim=-1).mean().item()

            if n_valid >= 3:
                tag = f"B{batch_idx}S{s} (N={n_valid}, v≈{ego_vel:.1f})"
                scenarios.append((batch_idx, s, tag))

            if len(scenarios) >= num_scenarios * 3:
                break
        if len(scenarios) >= num_scenarios * 3:
            break

    # 按 agent 数量排序，选差异最大的 3 个
    scenarios.sort(key=lambda x: int(x[2].split("N=")[1].split(",")[0]
                    if "N=" in x[2] else 0), reverse=True)
    selected = scenarios[:num_scenarios]
    return selected


# ══════════════════════════════════════════════════════════════════════════════
# 7. 主流程
# ══════════════════════════════════════════════════════════════════════════════
def main():
    print("=" * 60)
    print("  Attention Analysis — PredNet")
    print("=" * 60)

    # ── 加载 ──
    config, model, test_data, test_meta = load_model_and_data()
    print(f"[Model] multi_modal={model.multi_modal}, K={model.K}")

    # ── 推理收集 ──
    print("\n[Inference] Running forward pass to collect attention...")
    all_data = run_inference_and_collect(
        model, test_data, test_meta, num_batches=2,
    )

    cache = all_data["attention"]

    # 打印收集到的模块
    print("\n[Collected Attention Modules]:")
    for k in sorted(cache.keys()):
        print(f"  {k}: {len(cache[k])} batches")

    # ── 选场景 ──
    scenarios = select_representative_scenarios(
        all_data["traj_full"],
        all_data["traj_mask"],
        num_scenarios=3,
    )
    print(f"\n[Scenarios] Selected {len(scenarios)} scenarios:")
    for batch_idx, scene_idx, label in scenarios:
        n_valid = int(torch.all(
            all_data["traj_mask"][batch_idx][scene_idx] == 0, dim=-1
        ).sum().item())
        print(f"  Batch {batch_idx}, Scene {scene_idx}: {label}")

    # ── 为每个场景绘制全套热力图 ──
    for batch_idx, scene_idx, label in scenarios:
        print(f"\n{'─' * 40}")
        print(f"  Plotting: {label}")
        print(f"{'─' * 40}")

        scenario_label = f"Scene {label}"

        # 确定有效 agent 数量
        agent_mask = torch.all(
            all_data["traj_mask"][batch_idx][scene_idx] == 0, dim=-1
        )
        n_valid_agents = agent_mask.sum().item()

        # 提取注意力
        ts_attns = get_ts_attention(cache, batch_idx, ego_idx=scene_idx)
        social_attns = get_social_attention(cache, batch_idx)

        # 取当前场景的完整轨迹（用于距离计算）
        traj_full = all_data["traj_full"][batch_idx]  # (B, N, T, D)

        # 生图
        plot_ts_attention_heatmap(
            ts_attns,
            os.path.join(OUTPUT_DIR,
                         f"ts_attention_{batch_idx}_{scene_idx}.png"),
            scenario_label,
        )

        plot_ts_multihead(
            ts_attns,
            os.path.join(OUTPUT_DIR,
                         f"ts_multihead_{batch_idx}_{scene_idx}.png"),
            scenario_label,
        )

        plot_social_attention_heatmap(
            social_attns, scene_idx, n_valid_agents,
            os.path.join(OUTPUT_DIR,
                         f"social_attention_{batch_idx}_{scene_idx}.png"),
            scenario_label,
        )

        plot_social_multihead(
            social_attns, scene_idx, n_valid_agents,
            os.path.join(OUTPUT_DIR,
                         f"social_multihead_{batch_idx}_{scene_idx}.png"),
            scenario_label,
        )

        plot_attention_vs_distance(
            social_attns, traj_full, scene_idx,
            os.path.join(OUTPUT_DIR,
                         f"attention_vs_distance_{batch_idx}_{scene_idx}.png"),
            scenario_label,
        )

        plot_social_layer_evolution(
            social_attns, scene_idx, n_valid_agents,
            os.path.join(OUTPUT_DIR,
                         f"social_layer_evolution_{batch_idx}_{scene_idx}.png"),
            scenario_label,
        )

        plot_summary_figure(
            ts_attns, social_attns, scene_idx, n_valid_agents,
            os.path.join(OUTPUT_DIR,
                         f"summary_{batch_idx}_{scene_idx}.png"),
            scenario_label,
        )

        plot_scenario_social_topology(
            social_attns, scene_idx, n_valid_agents,
            os.path.join(OUTPUT_DIR,
                         f"social_topology_{batch_idx}_{scene_idx}.png"),
            scenario_label,
        )

    # ── 图 9: 统计图（跨场景聚合）──
    print(f"\n{'─' * 40}")
    print("  Plotting: Statistical Analysis (cross-scene)")
    print(f"{'─' * 40}")

    plot_cross_scene_statistics(
        cache, all_data, os.path.join(OUTPUT_DIR, "statistics_cross_scene.png")
    )

    print(f"\n{'=' * 60}")
    print(f"  ✓ Done! All figures saved to: {OUTPUT_DIR}")
    print(f"{'=' * 60}")


def plot_cross_scene_statistics(cache, all_data, save_path):
    """
    图 9: 跨场景统计：
    - 左: 注意力 vs 距离散点（聚合前 2 个 batch 的所有场景）
    - 右: 各层注意力熵的分布（时空 vs 社会）
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    # ── 左: 注意力 vs 距离 ──
    ax = axes[0]
    all_distances = []
    all_attentions = []

    # 取 SocialNet 最后一层的 Ego→others 注意力
    social_keys = sorted([k for k in cache if "social_net" in k])
    if social_keys:
        last_social_key = social_keys[-1]
        for batch_idx in range(len(all_data["traj_full"])):
            social_attns_batch = get_social_attention(cache, batch_idx)
            if last_social_key not in social_attns_batch:
                continue
            attn_all = social_attns_batch[last_social_key]  # (B, head, N, N)
            attn_mean = attn_all.mean(dim=1)  # (B, N, N) — mean over heads
            traj_full = all_data["traj_full"][batch_idx]
            distances = compute_agent_distances(traj_full)  # (B, N)

            B = attn_mean.shape[0]
            for s in range(B):
                ego_attn = attn_mean[s, 0, 1:]  # Ego → others
                ego_dist = distances[s, 1:]

                # 只保留有效 agent（距离 > 0 且注意力 > 1e-4）
                valid = (ego_dist > 0.1) & (ego_attn > 1e-6)
                all_distances.extend(ego_dist[valid].tolist())
                all_attentions.extend(ego_attn[valid].tolist())

    if len(all_distances) > 0:
        all_distances = np.array(all_distances)
        all_attentions = np.array(all_attentions)
        r = np.corrcoef(all_distances, all_attentions)[0, 1]

        ax.scatter(all_distances, all_attentions, s=15, alpha=0.4,
                   c="steelblue", edgecolors="none")
        ax.set_xlabel("Physical Distance (m)", fontsize=11)
        ax.set_ylabel("Attention (Ego → Agent)", fontsize=11)
        ax.set_title(f"Attention vs Distance\nPearson r = {r:.3f} (N={len(all_distances)})",
                     fontsize=12)
        ax.grid(alpha=0.3)
    else:
        ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("Attention vs Distance")

    # ── 中: 时空注意力熵分布 ──
    ax = axes[1]
    ts_keys = sorted([k for k in cache if "ts_net" in k])
    for layer_key in ts_keys:
        # 收集该层所有 agent 的注意力熵
        entropies = []
        for batch_idx in range(len(all_data["traj_full"])):
            ts_attns = get_ts_attention(cache, batch_idx)
            if layer_key not in ts_attns:
                continue
            attn_ego = ts_attns[layer_key]  # (head_num, 15, 15)
            attn_mean = attn_ego.mean(dim=0).numpy()  # (15, 15)
            # 每行的熵
            for row in range(15):
                row_attn = attn_mean[row]
                if row_attn.sum() > 0:
                    entropy = -np.sum(row_attn * np.log(row_attn + 1e-8))
                    entropies.append(entropy)
        if entropies:
            ax.hist(entropies, bins=30, alpha=0.5,
                    label=get_layer_label(layer_key), density=True)
    ax.set_xlabel("Attention Entropy (per query time step)", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.set_title("TS Attention Entropy Distribution", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # ── 右: 社会注意力熵分布 ──
    ax = axes[2]
    for layer_key in social_keys:
        entropies = []
        for batch_idx in range(len(all_data["traj_full"])):
            social_attns_batch = get_social_attention(cache, batch_idx)
            if layer_key not in social_attns_batch:
                continue
            attn_all = social_attns_batch[layer_key].mean(dim=1)  # (B, N, N)
            B = attn_all.shape[0]
            for s in range(B):
                ego_row = attn_all[s, 0].numpy()
                valid_row = ego_row[ego_row > 1e-6]
                if len(valid_row) > 1:
                    entropy = -np.sum(valid_row * np.log(valid_row + 1e-8))
                    entropies.append(entropy)
        if entropies:
            ax.hist(entropies, bins=30, alpha=0.5,
                    label=get_layer_label(layer_key), density=True)
    ax.set_xlabel("Attention Entropy (Ego row)", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.set_title("Social Attention Entropy Distribution", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  [Saved] {save_path}")


if __name__ == "__main__":
    main()

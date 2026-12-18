"""
feature_analysis.py
绕过注意力矩阵，直接从中间特征张量分析模型是否学到了时空运动特征。

核心思路:
  1. ts_net 输出 (B,N,L,De=256) → 计算时序相似度矩阵（相邻帧应有高相似度）
  2. agg_net 输出 (B,N,De=256) → 线性探针预测运动参数（速度/加速度）
  3. ts_net 特征 PCA → 看运动状态是否能自然聚类
  4. ts_net / agg_net 输出特征的方差分布 → 判断是否有信息压缩

输出: ./log/attention_analysis/ (与上一轮热力图同一目录)
"""
import sys, os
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
from typing import Dict, List, Tuple
from collections import defaultdict
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from config import load_config
from model.pred_model import PredNet

matplotlib.rcParams["font.family"] = "DejaVu Sans"
sns.set_style("whitegrid")

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "log", "attention_analysis")
os.makedirs(OUTPUT_DIR, exist_ok=True)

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
# 1. 注册 Hook 截获中间层特征
# ══════════════════════════════════════════════════════════════════════════════
def install_feature_hooks(model: PredNet):
    """
    注册 forward hook 截获:
      - ts_net 的输出特征  (B, N, L, De)
      - agg_net 的输出特征 (B, N, De)
      - social_net 的输出特征 (B, N, De) [最终融合特征]

    同时保留 attention hook（用于诊断当前 attention pattern）。
    """
    features = defaultdict(list)
    attention_cache = defaultdict(list)

    # ── Hook: 截获 ts_net 输出 ──
    def ts_hook(module, input, output):
        features["ts_net_out"].append(output.detach().cpu())  # (B, N, L, De)

    # ── Hook: 截获 agg_net 输出 ──
    def agg_hook(module, input, output):
        # output 是 (agent_feat, agent_mask) 的 tuple
        feat, mask = output
        features["agg_net_out"].append(feat.detach().cpu())        # (B, N, De)
        features["agg_net_mask"].append(mask.detach().cpu())       # (B, N)

    # ── Hook: 截获 social_net 输出 ──
    def social_hook(module, input, output):
        features["social_net_out"].append(output.detach().cpu())  # (B, N, De)

    # ── 注册 ──
    model.ts_net.register_forward_hook(ts_hook)
    model.agg_net.register_forward_hook(agg_hook)
    model.social_net.register_forward_hook(social_hook)

    # ── Monkey-patch attention（轻量化版本，用于诊断）──
    from model.utils.model_utils import MultiheadAttention
    from einops import repeat

    for module_name, module in model.named_modules():
        if not isinstance(module, MultiheadAttention):
            continue

        def _make_patched(mod, name):
            def patched_forward(query, key, value,
                               att_mask=None, key_mask=None):
                B, Lq, Lk = query.shape[0], query.shape[1], key.shape[1]
                device = query.device
                q = mod.q_linear(query)
                k = mod.k_linear(key)
                v = mod.v_linear(value)
                q = q.view(B, -1, mod.num_heads, mod.head_dim).transpose(1, 2)
                k = k.view(B, -1, mod.num_heads, mod.head_dim).transpose(1, 2)
                v = v.view(B, -1, mod.num_heads, mod.head_dim).transpose(1, 2)
                scores = torch.matmul(q, k.transpose(-2, -1)) / (mod.head_dim ** 0.5)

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
                attention_cache[name].append(weights.detach().cpu())
                attn_output = torch.matmul(weights, v)
                attn_output = (attn_output.transpose(1, 2).contiguous()
                               .view(B, -1, mod.embed_dim))
                return mod.out_linear(attn_output)
            return patched_forward

        module.forward = _make_patched(module, module_name)

    return features, attention_cache


# ══════════════════════════════════════════════════════════════════════════════
# 2. 主流程: 加载 + 推理 + 收集特征
# ══════════════════════════════════════════════════════════════════════════════
def collect_features(num_batches: int = 3):
    config = load_config(os.path.join(PROJECT_ROOT, "config.yaml"))

    print(f"[Loading] {CHECKPOINT_PATH}")
    model = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    model.eval()

    test_set = joblib.load(os.path.join(DATA_DIR, "test_loader.pkl"))
    test_data = DataLoader(test_set, batch_size=config["common"]["B"],
                           shuffle=False, num_workers=0,
                           pin_memory=False, drop_last=True)

    features, attn_cache = install_feature_hooks(model)

    # 同时保存原始轨迹数据用于运动参数标注
    all_traj = []
    all_mask = []

    with torch.no_grad():
        batch_iter = iter(test_data)
        for batch_idx in range(num_batches):
            traj, traj_mask = next(batch_iter)
            Th = config["common"]["Th"]
            traj_his = traj[:, :, :Th, :].to(DEVICE)
            traj_his_mask = traj_mask[:, :, :Th].to(DEVICE)
            traj_fut = traj[:, 0, Th:, :2]  # (B, Tf, 2) — 未来轨迹 GT

            _ = model(traj_his, traj_his_mask)

            all_traj.append(traj.cpu())
            all_mask.append(traj_mask.cpu())

            n_valid = (torch.all(traj_mask == 0, dim=-1).sum(dim=-1) > 0).sum()
            print(f"  Batch {batch_idx + 1}/{num_batches}: "
                  f"traj={traj_his.shape}, valid_agents/scene ≈ {n_valid.item() / 128:.0f}")

    return config, features, attn_cache, all_traj, all_mask


# ══════════════════════════════════════════════════════════════════════════════
# 3. 分析函数
# ══════════════════════════════════════════════════════════════════════════════

# ── 3a. 时序特征相似度矩阵 ──
def analyze_temporal_similarity(features: Dict, all_traj: List, all_mask: List):
    """
    对 ts_net 输出特征 (B,N,L,De)，计算不同时间步之间的 cosine similarity。

    核心假设：如果模型学到了运动连续性（时空特征），则：
      - 相邻时间步的特征应高度相似（对角线带状高亮）
      - 远距离时间步的特征相似度降低
      - 匀速场景比变速场景的相似度衰减更慢
    """
    ts_feat_batches = features.get("ts_net_out", [])
    if not ts_feat_batches:
        print("  [WARN] No ts_net features collected")
        return

    # 拼接前两个 batch
    ts_feat = torch.cat(ts_feat_batches[:2], dim=0)  # (B_total, N, L, De)
    traj_all = torch.cat(all_traj[:2], dim=0)         # (B_total, N, T, D)

    B, N, L, De = ts_feat.shape
    print(f"\n[Temporal Similarity] Feature shape: {ts_feat.shape}")

    # 选择 3 个有代表性的 agent（不同运动状态）
    # 用速度方差作为运动复杂度的代理指标
    ego_vel = traj_all[:, 0, :L, 2:4].norm(dim=-1)  # (B, L)
    vel_std = ego_vel.std(dim=-1)  # (B,) — 速度方差
    vel_mean = ego_vel.mean(dim=-1)  # (B,) — 平均速度

    # 选：低方差(匀速)、中方差、高方差(变速/变道)
    indices_sorted = torch.argsort(vel_std)
    n_total = len(indices_sorted)
    scenarios = [
        (indices_sorted[n_total // 10].item(), "匀速 (低方差)"),
        (indices_sorted[n_total // 2].item(), "中速变化"),
        (indices_sorted[n_total * 9 // 10].item(), "变速/变道 (高方差)"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))

    for col, (scene_idx, label) in enumerate(scenarios):
        # ── 上排: 时序特征相似度矩阵 ──
        ax = axes[0, col]
        ego_feat = ts_feat[scene_idx, 0, :, :]  # (L=15, De=256)
        # Cosine similarity between time steps
        ego_feat_norm = F.normalize(ego_feat, dim=-1)
        sim_matrix = torch.mm(ego_feat_norm, ego_feat_norm.T).numpy()  # (15, 15)

        sns.heatmap(
            sim_matrix, ax=ax, cmap="RdYlBu_r", center=0.5,
            vmin=0, vmax=1,
            xticklabels=[f"t{i}" for i in range(L)],
            yticklabels=[f"t{i}" for i in range(L)],
            cbar_kws={"label": "Cosine Similarity"},
        )
        # 高亮对角线 ±1 offset
        ax.set_title(f"时序特征相似度\n{label}", fontsize=12)
        ax.set_xlabel("Time Step"); ax.set_ylabel("Time Step")

        # ── 下排: 相似度随 time lag 衰减曲线 ──
        ax = axes[1, col]
        lags = range(L)
        diag_means = []
        for lag in lags:
            # 取第 lag 条对角线（偏移 lag 个时间步）
            diag_vals = []
            for i in range(L - lag):
                diag_vals.append(sim_matrix[i, i + lag])
                if lag > 0:
                    diag_vals.append(sim_matrix[i + lag, i])
            diag_means.append(np.mean(diag_vals) if diag_vals else np.nan)

        ax.plot(lags, diag_means, 'o-', color='steelblue', lw=2, markersize=8)
        ax.axhline(y=0, color='gray', ls='--', alpha=0.3)
        ax.set_xlabel("Time Lag (Δ steps)", fontsize=11)
        ax.set_ylabel("Mean Cosine Similarity", fontsize=11)
        ax.set_title(f"相似度衰减曲线\n{label}", fontsize=12)
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.3)

        # 标注 1-step lag 和 max lag
        ax.annotate(f"lag=1: {diag_means[1]:.3f}",
                    xy=(1, diag_means[1]), fontsize=9,
                    xytext=(3, diag_means[1] + 0.05),
                    arrowprops=dict(arrowstyle="->", color="red"))
        ax.annotate(f"lag=14: {diag_means[14]:.3f}",
                    xy=(14, diag_means[14]), fontsize=9,
                    xytext=(10, diag_means[14] + 0.05),
                    arrowprops=dict(arrowstyle="->", color="red"))

    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, "feature_temporal_similarity.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  [Saved] {save_path}")


# ── 3b. AggNet 输出特征 PCA 可视化 ──
def analyze_aggnet_pca(features: Dict, all_traj: List):
    """
    对 agg_net 输出 (B,N,De) 做 PCA 降维到 2D，按运动参数着色。

    预期：不同速度/加速度的 agent 在 PCA 空间自然分离。
    """
    agg_feat_batches = features.get("agg_net_out", [])
    agg_mask_batches = features.get("agg_net_mask", [])
    if not agg_feat_batches:
        print("  [WARN] No agg_net features collected")
        return

    # 取第一个 batch
    agg_feat = agg_feat_batches[0]  # (B, N, De)
    agg_mask = agg_mask_batches[0]  # (B, N) — True=masked(padding)
    traj = all_traj[0]              # (B, N, T, D)

    B, N, De = agg_feat.shape
    L = 15  # history length
    print(f"\n[AggNet PCA] Feature shape: {agg_feat.shape}")

    # 展平 (B*N, De)，只保留有效 agent
    valid_mask = ~agg_mask.view(-1)  # (B*N,)
    feat_flat = agg_feat.view(-1, De)[valid_mask]  # (N_valid, De)
    traj_flat = traj.view(B * N, -1, 6)[valid_mask]  # (N_valid, T, D)

    # 运动参数
    vel_mean = traj_flat[:, :L, 2:4].norm(dim=-1).mean(dim=-1).numpy()  # 平均速率
    vel_std = traj_flat[:, :L, 2:4].norm(dim=-1).std(dim=-1).numpy()    # 速率变化
    acc_mean = traj_flat[:, :L, 4:6].norm(dim=-1).mean(dim=-1).numpy()  # 平均加速度

    # PCA
    scaler = StandardScaler()
    feat_scaled = scaler.fit_transform(feat_flat.numpy())
    pca = PCA(n_components=2)
    feat_pca = pca.fit_transform(feat_scaled)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    # 按平均速率着色
    sc = axes[0].scatter(feat_pca[:, 0], feat_pca[:, 1],
                         c=vel_mean, cmap="YlOrRd", s=8, alpha=0.6)
    axes[0].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
    axes[0].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
    axes[0].set_title("AggNet 特征 PCA — 按速度着色", fontsize=12)
    plt.colorbar(sc, ax=axes[0], label="Mean Speed (m/s)")

    # 按速率变化着色
    sc = axes[1].scatter(feat_pca[:, 0], feat_pca[:, 1],
                         c=vel_std, cmap="YlOrRd", s=8, alpha=0.6)
    axes[1].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
    axes[1].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
    axes[1].set_title("AggNet 特征 PCA — 按速度方差着色", fontsize=12)
    plt.colorbar(sc, ax=axes[1], label="Speed Std Dev")

    # 按加速度着色
    sc = axes[2].scatter(feat_pca[:, 0], feat_pca[:, 1],
                         c=acc_mean, cmap="YlOrRd", s=8, alpha=0.6)
    axes[2].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
    axes[2].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
    axes[2].set_title("AggNet 特征 PCA — 按加速度着色", fontsize=12)
    plt.colorbar(sc, ax=axes[2], label="Mean Acceleration (m/s²)")

    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, "feature_aggnet_pca.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  [Saved] {save_path}  (PCA var: {pca.explained_variance_ratio_.sum():.2%})")


# ── 3c. 线性探针: 从 agg_net 特征预测运动参数 ──
def analyze_linear_probe(features: Dict, all_traj: List):
    """
    训练线性回归器，从 agg_net 输出特征预测 agent 的运动参数。

    如果 R² 显著高于 0，则证明特征中编码了运动学信息。
    """
    agg_feat_batches = features.get("agg_net_out", [])
    agg_mask_batches = features.get("agg_net_mask", [])
    if not agg_feat_batches:
        return

    # 用 batch 0 训练，batch 1 测试
    train_feat = agg_feat_batches[0].view(-1, 256)  # (B*N, De)
    train_mask = agg_mask_batches[0].view(-1)        # (B*N,)
    train_traj = all_traj[0].view(-1, 40, 6)         # (B*N, T, D)

    valid_train = ~train_mask
    X_train = train_feat[valid_train].numpy()
    traj_train = train_traj[valid_train]
    L = 15

    # 目标: 平均速度、平均加速度、速度方差
    y_train = np.stack([
        traj_train[:, :L, 2:4].norm(dim=-1).mean(dim=-1).numpy(),   # mean speed
        traj_train[:, :L, 2:4].norm(dim=-1).std(dim=-1).numpy(),    # speed std
        traj_train[:, :L, 4:6].norm(dim=-1).mean(dim=-1).numpy(),   # mean acc
    ], axis=-1)

    # 如果有第二个 batch 做测试
    if len(agg_feat_batches) > 1:
        test_feat = agg_feat_batches[1].view(-1, 256)
        test_mask = agg_mask_batches[1].view(-1)
        test_traj = all_traj[1].view(-1, 40, 6)
        valid_test = ~test_mask
        X_test = test_feat[valid_test].numpy()
        traj_test = test_traj[valid_test]
        y_test = np.stack([
            traj_test[:, :L, 2:4].norm(dim=-1).mean(dim=-1).numpy(),
            traj_test[:, :L, 2:4].norm(dim=-1).std(dim=-1).numpy(),
            traj_test[:, :L, 4:6].norm(dim=-1).mean(dim=-1).numpy(),
        ], axis=-1)
    else:
        X_test, y_test = X_train, y_train  # fallback

    # 训练 Ridge 回归（线性探针）
    target_names = ["平均速度 (m/s)", "速度方差", "平均加速度 (m/s²)"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    results = {}
    for i, (ax, name) in enumerate(zip(axes, target_names)):
        model = Ridge(alpha=1.0)
        model.fit(X_train, y_train[:, i])
        y_pred = model.predict(X_test)

        r2 = r2_score(y_test[:, i], y_pred)
        results[name] = r2

        ax.scatter(y_test[:, i], y_pred, s=10, alpha=0.3,
                   c="steelblue", edgecolors="none")
        ax.plot([y_test[:, i].min(), y_test[:, i].max()],
                [y_test[:, i].min(), y_test[:, i].max()],
                'r--', lw=1.5, label="y=x")
        ax.set_xlabel(f"True {name}", fontsize=10)
        ax.set_ylabel(f"Predicted {name}", fontsize=10)
        ax.set_title(f"{name}\nR² = {r2:.4f}", fontsize=12)
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, "feature_linear_probe.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  [Saved] {save_path}")
    for name, r2 in results.items():
        print(f"    {name}: R² = {r2:.4f}")


# ── 3d. 层间特征信息量分析 ──
def analyze_feature_statistics(features: Dict):
    """
    对比 ts_net / agg_net / social_net 输出特征的统计特性:
      - 特征方差分布
      - 有效秩 (effective rank)
      - 相邻 agent 间的特征相似度分布
    """
    ts_feat = features.get("ts_net_out", [])
    agg_feat = features.get("agg_net_out", [])
    social_feat = features.get("social_net_out", [])

    if not all([ts_feat, agg_feat, social_feat]):
        print("  [WARN] Missing some features")
        return

    # 取第一个 batch
    ts = ts_feat[0].view(-1, 256)     # (B*N*L, De)
    agg = agg_feat[0].view(-1, 256)   # (B*N, De)
    social = social_feat[0].view(-1, 256)  # (B*N, De)

    def effective_rank(x, threshold=0.95):
        """基于 SVD 的有效秩（解释 threshold 方差所需的主成分数）"""
        u, s, v = np.linalg.svd(x.numpy(), full_matrices=False)
        cum_var = np.cumsum(s ** 2) / np.sum(s ** 2)
        return np.searchsorted(cum_var, threshold) + 1

    def per_dim_variance(x):
        return x.var(dim=0).numpy()

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # ── 左上: 逐维度方差分布 ──
    ax = axes[0, 0]
    for feat, name, color in [
        (ts, "ts_net (per-timestep)", "#2196F3"),
        (agg, "agg_net (compressed)", "#4CAF50"),
        (social, "social_net (final)", "#FF9800"),
    ]:
        var = per_dim_variance(feat)
        var_sorted = np.sort(var)[::-1]
        ax.plot(var_sorted, color=color, lw=1.5, label=f"{name} (eff_rank={effective_rank(feat)})")
    ax.set_xlabel("Dimension Index (sorted by variance)", fontsize=11)
    ax.set_ylabel("Variance", fontsize=11)
    ax.set_title("逐维度方差分布", fontsize=12)
    ax.legend(fontsize=9)
    ax.set_yscale("log")
    ax.grid(alpha=0.3)

    # ── 右上: 特征空间中相邻时间步的距离 ──
    ax = axes[0, 1]
    # 只用 Ego 的时间序列特征
    ts_ego = ts_feat[0][:, 0, :, :]  # (B, L, De)
    B, L, De = ts_ego.shape
    # 相邻时间步的 L2 距离
    adj_dists = []
    for t in range(L - 1):
        d = torch.norm(ts_ego[:, t, :] - ts_ego[:, t + 1, :], dim=-1)
        adj_dists.append(d.numpy())
    adj_dists = np.array(adj_dists)  # (14, B)

    for t in range(L - 1):
        ax.boxplot(adj_dists[t], positions=[t], widths=0.6,
                   patch_artist=True,
                   boxprops=dict(facecolor="steelblue", alpha=0.5))
    ax.set_xlabel("Time Step Transition (t → t+1)", fontsize=11)
    ax.set_ylabel("L2 Distance between Features", fontsize=11)
    ax.set_title("相邻时间步特征距离分布", fontsize=12)
    ax.grid(axis="y", alpha=0.3)

    # ── 左下: 特征相似度 vs 时间距离 ──
    ax = axes[1, 0]
    all_lags = range(L)
    all_sims = [[] for _ in all_lags]
    for b in range(min(B, 50)):  # 取前 50 个场景
        ego_feat = ts_ego[b]  # (L, De)
        ego_norm = F.normalize(ego_feat, dim=-1)
        sim = torch.mm(ego_norm, ego_norm.T).numpy()
        for lag in all_lags:
            vals = []
            for i in range(L - lag):
                vals.append(sim[i, i + lag])
                if lag > 0:
                    vals.append(sim[i + lag, i])
            all_sims[lag].extend(vals)

    lag_means = [np.mean(s) for s in all_sims]
    lag_stds = [np.std(s) for s in all_sims]
    ax.errorbar(all_lags, lag_means, yerr=lag_stds, fmt='o-',
                color='steelblue', lw=2, capsize=3, markersize=6)
    ax.set_xlabel("Time Lag (Δ steps)", fontsize=11)
    ax.set_ylabel("Cosine Similarity", fontsize=11)
    ax.set_title("时序特征相似度 vs 时间距离\n(聚合50个场景，Ego)", fontsize=12)
    ax.set_ylim(0, 1)
    ax.axhline(y=0, color='gray', ls='--', alpha=0.3)
    ax.grid(alpha=0.3)

    # ── 右下: 特征压缩比 ──
    ax = axes[1, 1]
    layers = ["ts_net\n(timestep)", "agg_net\n(compressed)", "social_net\n(final)"]
    eff_ranks = [
        effective_rank(ts),
        effective_rank(agg),
        effective_rank(social),
    ]
    bars = ax.bar(layers, eff_ranks, color=["#2196F3", "#4CAF50", "#FF9800"],
                  edgecolor="k", linewidth=1)
    for bar, rank in zip(bars, eff_ranks):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                str(rank), ha="center", fontsize=13, fontweight="bold")
    ax.set_ylabel("Effective Rank (95% variance)", fontsize=11)
    ax.set_title("特征有效秩对比\n(信息压缩程度)", fontsize=12)
    ax.set_ylim(0, max(eff_ranks) * 1.2)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, "feature_statistics.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  [Saved] {save_path}")
    print(f"    Effective ranks: ts={eff_ranks[0]}, agg={eff_ranks[1]}, social={eff_ranks[2]}")


# ── 3e. 诊断当前 TS attention pattern ──
def diagnose_ts_attention(attn_cache: Dict, all_traj: List):
    """
    诊断为什么 TS attention 不是对角带状：
      1. 打印 attention 的统计特性（熵、max、均匀度）
      2. 画出 attention vs position 的 mode profile
      3. 检查 position embedding 的影响力
    """
    ts_keys = sorted([k for k in attn_cache if "ts_net" in k])
    if not ts_keys:
        return

    print(f"\n[TS Attention Diagnosis]")
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))

    for layer_idx, key in enumerate(ts_keys[:2]):  # 前 2 层
        attn_list = attn_cache[key]  # list of (B*N, head, L, L)
        attn = attn_list[0]          # (B*N, 8, 15, 15)

        # 取一个有效 agent（Ego of scene 0）
        attn_ego_all = attn[0]  # (8, 15, 15) — 取 flat index 0

        for analysis_type in range(3):
            if analysis_type == 0:
                # ── 左: attention 矩阵 (mean over heads) ──
                ax = axes[layer_idx, 0]
                attn_mean = attn_ego_all.mean(dim=0).numpy()
                sns.heatmap(attn_mean, ax=ax, cmap="YlOrRd",
                           xticklabels=3, yticklabels=3,
                           cbar_kws={"label": "Attention"},
                           annot=True, fmt=".2f",
                           annot_kws={"fontsize": 6})
                ax.set_title(f"{key}\nMean over heads", fontsize=10)
                ax.set_xlabel("Key Time"); ax.set_ylabel("Query Time")

                # 打印诊断信息
                entropy = -np.sum(attn_mean * np.log(attn_mean + 1e-8), axis=-1).mean()
                max_uniform = 1.0 / 15
                print(f"  {key}: entropy={entropy:.3f} "
                      f"(uniform={np.log(15):.3f}), "
                      f"max_mean={attn_mean.max():.3f}, "
                      f"min_mean={attn_mean.min():.3f}")

            elif analysis_type == 1:
                # ── 中: 每条对角线的平均 attention (lag profile) ──
                ax = axes[layer_idx, 1]
                attn_hmean = attn_ego_all.mean(dim=0).numpy()
                lags = range(15)
                lag_vals = []
                for lag in lags:
                    vals = []
                    for i in range(15 - lag):
                        vals.append(attn_hmean[i, i + lag])
                        if lag > 0:
                            vals.append(attn_hmean[i + lag, i])
                    lag_vals.append(np.mean(vals))
                ax.bar(lags, lag_vals, color="steelblue", edgecolor="k", linewidth=0.5)
                ax.axhline(y=1.0 / 15, color='red', ls='--', lw=1, label=f"Uniform (1/15)")
                ax.set_xlabel("Time Lag (Δ steps)"); ax.set_ylabel("Mean Attention")
                ax.set_title(f"Attention vs Time Lag", fontsize=10)
                ax.legend(fontsize=8)
                # 计算 lag=0 vs lag=14 的 ratio
                ratio = lag_vals[0] / (lag_vals[14] + 1e-8)
                ax.text(0.95, 0.95, f"diag/off-diag = {ratio:.2f}",
                       transform=ax.transAxes, va="top", ha="right",
                       fontsize=9, bbox=dict(boxstyle="round", fc="wheat", alpha=0.8))

            else:
                # ── 右: 每个 key position 被关注的总量 ──
                ax = axes[layer_idx, 2]
                attn_hmean = attn_ego_all.mean(dim=0).numpy()
                key_importance = attn_hmean.sum(axis=0)  # sum over query dim
                ax.bar(range(15), key_importance, color=["#FF5722" if v > 1.5 else "#607D8B"
                         for v in key_importance], edgecolor="k", linewidth=0.5)
                ax.set_xlabel("Key Time Step"); ax.set_ylabel("Total Attention Received")
                ax.set_title(f"Key Position Importance\n(total attention to each key)", fontsize=10)
                ax.axhline(y=1.0, color='gray', ls='--', alpha=0.5)
                # 标注高 attention key
                top2 = np.argsort(key_importance)[-2:]
                for t in top2:
                    ax.annotate(f"t={t}", (t, key_importance[t]),
                               fontsize=8, ha="center",
                               xytext=(0, 5), textcoords="offset points",
                               color="red")

    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, "ts_attention_diagnosis.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  [Saved] {save_path}")


# ── 3f. ts_net 特征的时间差分分析 ──
def analyze_temporal_derivative(features: Dict, all_traj: List):
    """
    分析 ts_net 特征的一阶差分（相邻时间步特征变化量）与运动学量（速度、加速度）的关系。

    如果模型学到了运动特征，则：
      - 特征变化量应与瞬时速度高度相关
      - 二阶特征差分应与加速度相关
    """
    ts_feat = features.get("ts_net_out", [])
    if not ts_feat:
        return

    ts = ts_feat[0]  # (B, N, L, De)
    traj = all_traj[0]  # (B, N, T, D)

    B, N, L, De = ts.shape

    # 取 Ego 的时间序列
    ts_ego = ts[:, 0, :, :]     # (B, L, De)
    traj_ego = traj[:, 0, :, :]  # (B, T, D)

    # 一阶特征差分
    feat_diff1 = ts_ego[:, 1:, :] - ts_ego[:, :-1, :]  # (B, L-1, De)
    feat_diff1_norm = feat_diff1.norm(dim=-1)            # (B, L-1)

    # 运动学量
    vel_norm = traj_ego[:, :L, 2:4].norm(dim=-1)          # (B, L) — 瞬时速率
    acc_norm = traj_ego[:, :L, 4:6].norm(dim=-1)          # (B, L) — 瞬时加速度
    vel_change = vel_norm[:, 1:] - vel_norm[:, :-1]        # (B, L-1) — 速率变化

    # 展平
    feat_diff_flat = feat_diff1_norm.view(-1).numpy()
    vel_flat = vel_norm[:, :-1].contiguous().view(-1).numpy()
    acc_flat = acc_norm[:, 1:].contiguous().view(-1).numpy()
    vel_change_flat = vel_change.contiguous().view(-1).numpy()

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # ── 左: 特征变化 vs 瞬时速度 ──
    ax = axes[0]
    # 分桶统计
    n_bins = 20
    vel_bins = np.linspace(vel_flat.min(), vel_flat.max(), n_bins + 1)
    bin_centers = (vel_bins[:-1] + vel_bins[1:]) / 2
    bin_means = []
    bin_stds = []
    for i in range(n_bins):
        mask = (vel_flat >= vel_bins[i]) & (vel_flat < vel_bins[i + 1])
        if mask.sum() > 10:
            bin_means.append(feat_diff_flat[mask].mean())
            bin_stds.append(feat_diff_flat[mask].std())
        else:
            bin_means.append(np.nan)
            bin_stds.append(np.nan)
    ax.errorbar(bin_centers, bin_means, yerr=bin_stds, fmt='o-',
                color='steelblue', lw=2, capsize=3, markersize=6)
    ax.set_xlabel("Instantaneous Speed (m/s)", fontsize=11)
    ax.set_ylabel("‖Feature Difference‖ (L2)", fontsize=11)
    ax.set_title("特征时间差分 vs 瞬时速度", fontsize=12)
    r = np.corrcoef(vel_flat[::10], feat_diff_flat[::10])[0, 1]  # 采样避免内存
    ax.text(0.95, 0.95, f"r = {r:.3f}",
            transform=ax.transAxes, va="top", ha="right",
            fontsize=10, bbox=dict(boxstyle="round", fc="wheat", alpha=0.8))
    ax.grid(alpha=0.3)

    # ── 中: 特征变化 vs 加速度 ──
    ax = axes[1]
    acc_bins = np.linspace(acc_flat.min(), acc_flat.max(), n_bins + 1)
    acc_centers = (acc_bins[:-1] + acc_bins[1:]) / 2
    bin_means_a = []
    for i in range(n_bins):
        mask = (acc_flat >= acc_bins[i]) & (acc_flat < acc_bins[i + 1])
        if mask.sum() > 10:
            bin_means_a.append(feat_diff_flat[mask].mean())
        else:
            bin_means_a.append(np.nan)
    ax.plot(acc_centers, bin_means_a, 'o-', color='#FF5722', lw=2, markersize=6)
    ax.set_xlabel("Instantaneous Acceleration (m/s²)", fontsize=11)
    ax.set_ylabel("‖Feature Difference‖ (L2)", fontsize=11)
    ax.set_title("特征时间差分 vs 加速度", fontsize=12)
    r = np.corrcoef(acc_flat[::10], feat_diff_flat[::10])[0, 1]
    ax.text(0.95, 0.95, f"r = {r:.3f}",
            transform=ax.transAxes, va="top", ha="right",
            fontsize=10, bbox=dict(boxstyle="round", fc="wheat", alpha=0.8))
    ax.grid(alpha=0.3)

    # ── 右: 特征变化分布（按运动状态分组） ──
    ax = axes[2]
    # 按速度三分位分组
    vel_median = np.median(vel_flat)
    low_v = feat_diff_flat[vel_flat < vel_median]
    high_v = feat_diff_flat[vel_flat >= vel_median]
    ax.hist(low_v, bins=50, alpha=0.5, density=True,
            label=f"低速 (v<{vel_median:.1f})", color="#2196F3")
    ax.hist(high_v, bins=50, alpha=0.5, density=True,
            label=f"高速 (v≥{vel_median:.1f})", color="#FF5722")
    ax.set_xlabel("‖Feature Difference‖ (L2)", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.set_title(f"特征变化量分布 — 按速度分组\n"
                 f"低速均值={low_v.mean():.3f}, 高速均值={high_v.mean():.3f}",
                 fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, "feature_temporal_derivative.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  [Saved] {save_path}")


# ══════════════════════════════════════════════════════════════════════════════
# 4. 主入口
# ══════════════════════════════════════════════════════════════════════════════
def main():
    print("=" * 60)
    print("  Feature Analysis — 直接分析中间特征张量")
    print("=" * 60)

    # ── 收集特征 ──
    config, features, attn_cache, all_traj, all_mask = collect_features(num_batches=2)

    # 打印收集到的特征
    print("\n[Collected Features]:")
    for k, v in features.items():
        print(f"  {k}: {len(v)} batches, shape={v[0].shape}")

    # ── 分析 ──

    # 1. 诊断 TS attention 为什么不是对角
    print("\n" + "=" * 40)
    print("  1. TS Attention 诊断")
    print("=" * 40)
    diagnose_ts_attention(attn_cache, all_traj)

    # 2. 时序特征相似度矩阵（最直接的时空特征证据）
    print("\n" + "=" * 40)
    print("  2. 时序特征相似度分析")
    print("=" * 40)
    analyze_temporal_similarity(features, all_traj, all_mask)

    # 3. AggNet 特征 PCA
    print("\n" + "=" * 40)
    print("  3. AggNet 特征 PCA")
    print("=" * 40)
    analyze_aggnet_pca(features, all_traj)

    # 4. 线性探针
    print("\n" + "=" * 40)
    print("  4. 线性探针 (AggNet → 运动参数)")
    print("=" * 40)
    analyze_linear_probe(features, all_traj)

    # 5. 特征统计
    print("\n" + "=" * 40)
    print("  5. 特征统计 (方差/有效秩)")
    print("=" * 40)
    analyze_feature_statistics(features)

    # 6. 时间差分分析
    print("\n" + "=" * 40)
    print("  6. 特征时间差分 vs 运动学量")
    print("=" * 40)
    analyze_temporal_derivative(features, all_traj)

    print(f"\n{'=' * 60}")
    print(f"  ✓ All figures saved to: {OUTPUT_DIR}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()

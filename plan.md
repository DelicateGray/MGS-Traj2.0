# MGS-Traj2.0 单模态 → 多模态轨迹预测改造计划

**TL;DR**：将单模态 HighD 轨迹预测系统改造为目标点条件 (Goal-Conditioned) 多模态方案，新增车道/地图编码器和升级交互建模，同时支持 Argoverse 1 & 2 数据集，保留并扩展二阶段预训练策略。

---

## Phase 1: 数据层 — Argoverse 数据集支持

*本阶段独立，不依赖其他阶段。*

**Step 1.1** — 创建 `dataset/` 目录，新建 `dataset/argoverse_dataset.py`
- 实现 `ArgoverseDataset` 基类，统一 Argoverse v1 和 v2 接口
- 关键参数映射：当前 `config.yaml` 中 `Th=15, Tf=25` 需通过 `sampling_frequency` 折算时间
  - Argoverse v1: 10Hz, 2s history (20帧) + 3s future (30帧)
  - Argoverse v2: 10Hz, 5s history (50帧) + 6s future (60帧)
- 实现 agent-centric 坐标归一化（参考 HiVT/LaneGCN 的标准做法）
- 提取车道中心线数据：`lane_centerlines` → 矢量表示 (polyline points)
- 特征维度统一为 `D=10`（兼容现有编码器），或扩展为更大的 `D` 并修改配置
- 验证：打印样本数量、形状、数据分布

**Step 1.2** — 创建 `dataset/data_processor.py`
- 实现 Argoverse 数据预处理管线：
  - 场景切分、目标车辆选择、邻居车辆提取（类比现有 `highd/my_highd.py` 的 `Scenario` 类）
  - 车道点采样（沿中心线等距采样，Polyline 格式）
  - 训练/验证/测试集划分并 pickle 缓存
- 验证：生成预处理后的 `.pkl` 文件供训练器加载

**Step 1.3** — 创建 `dataset/__init__.py`，导出所有 dataset 类

---

## Phase 2: 地图编码器 (Lane/Map Encoder)

*依赖 Phase 1 的车道数据格式。与 Phase 3 可部分并行。*

**Step 2.1** — 新建 `model/utils/lane_encoder.py`
- 实现 `LaneEncoder`（VectorNet-style 子图编码）：
  - 输入：车道中心线 polyline 序列 `(B, L_lanes, P_lanepts, D_lane)`
  - 每个 polyline 用 pointnet-like MLP + max-pool 得到 lane segment 特征
  - 输出：`(B, L_lanes, De)` 车道段特征
- 或参考 LaneGCN：用图卷积聚合车道拓扑信息
- 验证：单元测试，检查输出维度

**Step 2.2** — 新建 `model/utils/fusion.py`
- 实现 `AgentLaneFusion` 模块（agent-lane 特征融合）：
  - 使用 cross-attention：agent 特征 query lane 特征
  - 或简单拼接 + MLP
- 验证：端到端测试，确保 fused 特征维度正确

---

## Phase 3: 升级交互建模 (Improved Interaction)

*可与 Phase 2 并行，但最终需与融合模块对接。*

**Step 3.1** — 修改 `model/utils/encoder.py` 中的 `SocialNet`
- 升级为异构图注意力网络：
  - 不仅建模 agent-agent 交互，也建模 agent-lane 交互
  - 使用 edge-type-conditioned attention（区分 agent→agent, agent→lane）
- 或使用更先进的 GAT (Graph Attention Network) / GATv2
- 保留原有 `SocialNet` 作为 `SocialNetLegacy` 以便回退对比

**Step 3.2** — 在 `SocialNet` 中集成 lane features
- 将 `AgentLaneFusion` 的输出接入交互模块
- Agent features + lane features → fused context → interaction refinement

---

## Phase 4: 多模态目标点条件解码器 (Goal-Conditioned Decoder)

*依赖 Phase 2 的 lane encoder 和 Phase 3 的改进交互特征。核心变更。*

**Step 4.1** — 修改 `model/utils/decoder.py`，新增 `GoalPredDecoder`
- 保留原有 `PredDecoder` 作为 `SingleModalDecoder`（兼容旧版）
- 新增 `GoalPredictionHead`：
  - 输入：target agent 的融合特征 `(B, De)`
  - 输出：`(B, K, 2)` K 个候选目标点 + `(B, K)` 目标点置信度
  - 实现方式：MLP / 分类+回归（将空间离散化为网格或直接回归）
- 新增 `TrajectoryCompletionHead`：
  - 输入：target agent 特征 + 每个候选目标点 `(B, K, De+2)`
  - 输出：`(B, K, Tf, 2)` K 条完整轨迹
  - 实现方式：MLP 或轻量 Transformer Decoder
- 关键超参数：`K`（模态数），默认 6

**Step 4.2** — 在 `model_utils.py` 中新增 goal-conditioned 辅助函数
- 目标点网格生成（如果使用分类方法）
- 目标点 NMS（非极大值抑制，避免重复 modal）

---

## Phase 5: 多模态损失函数与评价指标

*依赖 Phase 4 的输出格式。*

**Step 5.1** — 修改 `model/utils/trainer_utils.py` 中的 `PredCriterion`
- 新增 `MultiModalCriterion`：
  - **Goal Loss**：目标点回归 loss + 置信度分类 loss（交叉熵）
  - **Trajectory Loss**：min-of-K L1/L2 loss（Winner-Takes-All）
    ```python
    # 对每条 GT 轨迹，选择 K 条预测中误差最小的
    best_idx = argmin(||pred_k - target||_2 for k=1..K)
    loss = L1Loss(pred[best_idx], target)
    ```
  - **Total Loss** = λ_goal * GoalLoss + λ_traj * TrajLoss

**Step 5.2** — 修改评价指标
- 修改 `metric/ade.py`：新增 `minADE_K = min(ADE(pred_k, gt) for k=1..K)`
- 修改 `metric/fde.py`：新增 `minFDE_K = min(FDE(pred_k, gt) for k=1..K)`
- 新增 `metric/miss_rate.py`：
  - Miss Rate (MR): `minFDE_K > 2.0m` 的比例
- 新增 `metric/brier_fde.py`（可选）：`minFDE_K + (1-confidence_of_best)`

**Step 5.3** — 修改 `PredTrainer.val_step()` 和 `test()` 方法
- 原方法输出 `(B, 25, 2)`，需适配为 `(B, K, 25, 2)`
- 验证和测试时报告 `minADE_6`、`minFDE_6`、`MR_6`

---

## Phase 6: 模型整合与配置更新

*依赖 Phase 1-5 所有模块。*

**Step 6.1** — 修改 `model/pred_model.py` 中的 `PredNet`
- 集成新模块：
  ```python
  class PredNet(nn.Module):
      def __init__(self, config):
          self.ts_net = SpatiotemporalNet(...)      # 保留
          self.agg_net = AggregationNet(...)          # 保留
          self.social_net = SocialNet(...)            # 升级版
          self.lane_encoder = LaneEncoder(...)        # 新增
          self.fusion = AgentLaneFusion(...)          # 新增
          self.goal_decoder = GoalPredictionHead(...) # 新增
          self.traj_decoder = TrajectoryCompletionHead(...) # 新增
      
      def forward(self, traj, traj_mask, lanes, lane_mask):
          # 1. Agent encoding (保留原有流程)
          traj = self.ts_net(traj, traj_mask)
          traj, traj_mask = self.agg_net(traj, traj_mask)
          traj = self.social_net(traj, traj_mask)
          
          # 2. Lane encoding (新增)
          lanes = self.lane_encoder(lanes, lane_mask)
          
          # 3. Agent-lane fusion (新增)
          fused = self.fusion(traj[:, 0, :], lanes)
          
          # 4. Goal prediction (新增)
          goals, goal_scores = self.goal_decoder(fused)
          
          # 5. Trajectory completion (新增)
          trajs = self.traj_decoder(fused, goals)  # (B, K, Tf, 2)
          
          return trajs, goals, goal_scores
  ```
- 保留 `PredNet` 原始单模态版本为 `PredNetSingle` 以便 A/B 测试

**Step 6.2** — 更新 `config.yaml` 和 `config.py`
- 新增参数：
  ```yaml
  common:
    K: 6                        # 模态数
    D_lane: 8                   # 车道点特征维度
    L_lanes: 50                 # 最大车道段数
    lanepoint_num: 20           # 每条车道采样点数（已有）
  
  pred:
    goal_loss_weight: 1.0       # 目标 loss 权重
    traj_loss_weight: 1.0       # 轨迹 loss 权重
    dataset: "argoverse"        # "highd" / "argoverse"
    argoverse_version: 2        # 1 或 2
  ```

**Step 6.3** — 修改 `model/pred_trainer.py`
- DataLoader 加载时额外传递 `lanes` 和 `lane_mask`
- 更新 `train_step()`：前向传播传递新参数，计算多模态 loss
- 更新 `val_step()`：计算 minADE_K, minFDE_K, MR 指标

**Step 6.4** — 修改 `model/rebuild_model.py` 和 `model/rebuild_trainer.py`
- 扩展预训练以支持 Argoverse 数据格式
- 如果使用 lane 信息，预训练阶段也可加入 lane 重建任务（可选）

---

## Phase 7: 部署与推理更新

*依赖 Phase 6。*

**Step 7.1** — 修改 `deployment/inference.py`
- 支持多模态输出：返回 `(B, K, Tf, 2)` 而非 `(B, Tf, 2)`
- 推理时额外传入 lane 数据

**Step 7.2** — 修改 `deployment/common.py` 和 `deployment/common_runtime.py`
- 适配新的输入输出 tensor 形状

---

## Phase 8: 可视化与调试

**Step 8.1** — 修改 `visualization/vizer.py`
- 支持绘制 K 条预测轨迹（不同颜色/透明度）
- 可视化目标点（用散点标记）
- 绘制 lane centerlines 作为背景

**Step 8.2** — 新增 TensorBoard 日志
- 记录每个 epoch 的 minADE_6, minFDE_6, MR_6
- 可视化预测轨迹分布 vs GT

---

## Relevant Files (需修改)

| 文件 | 操作 | 说明 |
|------|------|------|
| `config.yaml` | 修改 | 新增 K, D_lane, dataset 等参数 |
| `config.py` | 修改 | 新增配置加载辅助函数 |
| `model/pred_model.py` | 重写 | 集成 lane encoder + goal decoder |
| `model/utils/decoder.py` | 修改 | 新增 GoalPredictionHead, TrajectoryCompletionHead |
| `model/utils/encoder.py` | 修改 | 升级 SocialNet 为异构图注意力 |
| `model/utils/trainer_utils.py` | 修改 | 新增 MultiModalCriterion |
| `model/pred_trainer.py` | 修改 | 适配多模态 loss 和 评价指标 |
| `model/rebuild_model.py` | 修改 | 扩展预训练支持 Argoverse |
| `model/rebuild_trainer.py` | 修改 | 同上 |
| `train.py` | 修改 | 支持数据集选择逻辑 |
| `metric/ade.py` | 修改 | 新增 minADE_K |
| `metric/fde.py` | 修改 | 新增 minFDE_K |
| `deployment/inference.py` | 修改 | 多模态推理支持 |

## Relevant Files (需新建)

| 文件 | 说明 |
|------|------|
| `dataset/__init__.py` | 数据集模块入口 |
| `dataset/argoverse_dataset.py` | Argoverse v1/v2 数据集类 |
| `dataset/data_processor.py` | 数据预处理管线 |
| `model/utils/lane_encoder.py` | 车道/地图编码器 |
| `model/utils/fusion.py` | Agent-Lane 特征融合模块 |
| `metric/miss_rate.py` | Miss Rate 评价指标 |
| `metric/brier_fde.py` | Brier-FDE 指标（可选） |

## Files to Keep Unchanged (for A/B comparison)

| 文件 | 说明 |
|------|------|
| `model_backup/` | 保留原始模型作为基线 |
| `highd/` | 保留 HighD 数据处理（向后兼容） |
| `model/pred_model.py` | 重命名为 `pred_model_legacy.py`，新版本单独编写 |

---

## Verification

1. **数据层验证**：运行 `argoverse_dataset.py` 主函数，打印样本形状 `(traj: (B,N,Th+Tf,D), lanes: (B, L_lanes, P_lanepts, D_lane))`，确认与 Argoverse 官方 API 读取值一致
2. **地图编码器验证**：单元测试 `LaneEncoder`，输入随机 polyline → 检查输出维度 `(B, L_lanes, De)`
3. **多模态解码器验证**：固定随机种子，输入相同特征 → 确认每次输出 K 条不同轨迹
4. **损失函数验证**：构造简单 case（已知最优模态索引）→ 验证 min-of-K loss 梯度流向正确分支
5. **端到端训练验证**：在小批量 Argoverse v2 数据上训练 3-5 epoch → 确认 loss 下降、无 NaN
6. **指标验证**：与 Argoverse 官方 evaluation API 对比 minADE_6 / minFDE_6 / MR_6 计算值
7. **回归测试**：用原 HighD 数据 + 原单模态配置训练 → 确保精度与改造前一致

---

## Decisions

- **多模态方案**：目标点条件 (Goal-Conditioned)，理由是可解释性强且业界 SOTA 模型 (TNT, DenseTNT, GoRela) 广泛采用
- **模型改进**：地图编码器 + 异构图交互升级，不改变 Transformer 编码器核心（已充分验证）
- **数据集**：两者都支持，通过 `config.yaml` 中 `dataset` 和 `argoverse_version` 参数切换
- **预训练**：保留二阶段策略，扩展 mask-reconstruction 到 Argoverse 数据格式
- **模态数 K**：默认 6，与 Argoverse 官方 benchmark 对齐
- **向后兼容**：所有原始 HighD 功能保留，通过配置切换

---

## Further Considerations

1. **Argoverse 2 数据量极大**（约 25 万训练场景），建议先用 10% 子集快速迭代验证，全量训练前需确认存储和计算资源（预计需要 200GB+ 磁盘和 A100 级别 GPU）
2. **目标点预测方式**：建议先用 direct regression（简单快速验证），后续可升级为 classification+offset（如 TNT 的高密度目标候选 + NMS）
3. **多模态训练稳定性**：min-of-K loss 容易 mode collapse，建议加入 diversity-promoting 正则项（如 trajectory diversity loss）或使用 DLow-style KL divergence

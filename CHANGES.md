# MGS-Traj2.0 代码改动文档

> 基于 IMPROVEMENT_WORKFLOW.md 的 IEEE 审稿意见改进路线，逐文件说明改动。

---

## 改动总览

| 类型 | 数量 | 说明 |
|------|:---:|------|
| 修改文件 | 7 | `config.yaml`, `my_highd.py`, `decoder.py`, `encoder.py`, `trainer_utils.py`, `train.py`, `.vscode/settings.json` |
| 新建文件 | 9 | `lane_encoder.py`, `fusion.py`, `argoverse_dataset.py`, `data_processor.py`, `dataset/__init__.py`, `miss_rate.py`, `IMPROVEMENT_WORKFLOW.md`, `plan2.md`, `build_data.py` |
| 净增代码 | **+525 行** | 修改文件中新增，删除 99 行旧代码 |

---

## 一、修改文件

### 1. `config.yaml` — 配置参数全面更新

| 改动 | 旧值 | 新值 | 说明 |
|------|------|------|------|
| `rebuild.epochs` | 70 | 5 | 测试用 5 轮 |
| `pred.epochs` | 150 | 5 | 测试用 5 轮 |
| `common.data_dir` | `"../highD/"` | `"/data/wyf/highD/"` | 绝对路径 |
| `common.D` | 10 | **6** | 纯运动学 [x,y,vx,vy,ax,ay] |
| `common.norm_method` | (无) | **`"zscore"`** | Z-score 标准化 |
| `common.K` | (无) | **6** | 多模态数 |
| `common.use_lanes` | (无) | **`true`** | 启用地图编码 |
| `common.D_lane` | (无) | **5** | 车道点特征维度 |
| `common.L_lanes` | (无) | **50** | 最大车道段数 |
| `common.stnet_depth` | (无) | **2** | 时空网络深度 |
| `common.aggnet_depth` | (无) | **1** | 聚合网络深度 |
| `common.socialnet_depth` | (无) | **3** | 交互网络深度 |
| `pred.pretrained_model_path` | 硬编码路径 | (空) | 由 train.py 自动填充 |

---

### 2. `highd/my_highd.py` — 数据管线重构 (+215 行)

#### 2.1 特征空间纯化 (Phase 0-1): D=10 → D=6

```python
# 删除前 (D=10):
traj = np.concatenate((x, y, vx, vy, ax, ay, class, direction, lc_type, frame), ...)

# 删除后 (D=6):
traj = np.concatenate((x, y, vx, vy, ax, ay), ...)
# class/direction/lc_type/frame 不再作为模型输入
# frame 保留于 meta["trackFrame"] 供可视化
```

#### 2.2 归一化方案 (Phase 0-2): 范围归一化 → Z-score

```python
# 旧: process_trajs()
traj[:, 0] = (traj[:, 0] - xc) / (xmax - xmin)  # 各向异性
traj[:, 2] = traj[:, 2] / (xmax - xmin)          # 速度÷位置尺度

# 新: process_trajs() — 仅中心化
traj[:, 0] = traj[:, 0] - xc  # Agent-centric 位移
# Z-score 延迟到 DataSet.build_dataset():

# 新增函数:
compute_norm_stats(traj, mask)  # 仅从训练集计算 pos/vel/acc 的 mean/std
apply_zscore_norm(traj, mask, stats)  # 三种物理量独立标准化
```

#### 2.3 时间帧对齐 (Phase 0-4): WARNING → 静默统计

```python
# 旧: 每个场景 print "[WARNING] ... 无时间重叠" → 几千条输出
# 新: 场景内部累加 _misaligned_sv 计数
# 场景构建完成后打印一行汇总:
#   [INFO] 46055/143515 个场景存在部分 SV 帧范围不重叠
```

#### 2.4 DataSet.build_dataset(): 集成 Z-score

```python
# 新增流程:
1. train/val/test 划分后
2. compute_norm_stats(train_trajs, train_masks)  # 仅训练集
3. apply_zscore_norm() → 应用到三集合
4. norm_stats 注入每个 meta dict
5. 保存 norm_stats.pkl
```

---

### 3. `model/utils/decoder.py` — 新增多模态 Goal-Conditioned 解码器 (+109 行)

保留原有类，末尾追加：

| 新增类 | 输入 | 输出 | 说明 |
|--------|------|------|------|
| `GoalPredictionHead` | `(B, De)` | `(B,K,2)` + `(B,K)` | K 个候选目标点 + 置信度 |
| `TrajectoryCompletionHead` | `(B,De)` + `(B,K,2)` | `(B,K,Tf,2)` | 目标点→完整轨迹，Cross-Attn |
| `GoalPredDecoder` | `(B, De)` | `(B,K,Tf,2)`+goals+scores | 组合上述两模块 |

`PredDecoder` 保留为单模态基线（用于 A/B 对比）。

---

### 4. `model/utils/encoder.py` — 新增异构图交互 SocialNetV2 (+78 行)

保留 `SocialNet`，末尾追加 `SocialNetV2`：

```python
class SocialNetV2:  # 每层：
    agent_feat → self-attn (agent↔agent)        # 同 V1
    agent_feat + lane_feats → cross-attn          # 新增
    → LayerNorm + FFN
# 若未传入 lane_feats，退化为 SocialNet 行为
```

---

### 5. `model/utils/trainer_utils.py` — 新增多模态损失 + Z-score 反归一化 (+132 行)

#### 5.1 新增 `MultiModalCriterion`

```python
class MultiModalCriterion:
    # Goal Loss: min-of-K L1 回归 + 交叉熵置信度
    # Traj Loss: Winner-Takes-All min-of-K L1
    # Total = λ_goal × GoalLoss + λ_traj × TrajLoss
```

#### 5.2 `CoordinateInverse` 扩展

```python
# 旧: scenario_inverse() 只支持范围反归一化
# 新: 自动检测 meta["norm_method"]:
#     "zscore"  → _zscore_inverse(): seq*σ+μ + centerPoint
#     "range"   → _range_inverse(): seq*(xmax-xmin) + xc
```

---

### 6. `train.py` — 重构为命令行模式

```python
# 旧: 硬编码调用 train_pred_model()
# 新:
python train.py rebuild   # 预训练
python train.py pred      # 微调（自动查找最新 rebuild checkpoint）
```

---

### 7. `.vscode/settings.json` — Python 解释器配置

```json
"python.defaultInterpreterPath": "/home/wyf/miniconda3/envs/MGS/bin/python",
"python.terminal.activateEnvironment": true
```

---

## 二、新建文件

### 8. `model/utils/lane_encoder.py` — 地图编码器 (Phase 2)

```python
class LaneEncoder:                    # VectorNet-style
    输入: (B, L_lanes, P, D_lane=5)  # [x,y,dx,dy,lane_id]
    处理: PointNet MLP → MaxPool → 可选全局 Self-Attn
    输出: (B, L_lanes, De=256)
```

### 9. `model/utils/fusion.py` — Agent-Lane 融合 (Phase 2)

```python
class AgentLaneFusion:               # Cross-Attention
    Q: agent (B, De)  →  K/V: lanes (B, L, De)
    → Add&Norm + FFN → (B, De)

class ConcatFusion:                  # 消融基线
    MeanPool(lanes) + Concat + MLP → (B, De)
```

### 10. `dataset/argoverse_dataset.py` — AV2 数据集 (Phase 1)

- D=6 特征映射 + 10Hz 原生保持
- Agent-centric 旋转归一化
- 车道中心线 polyline 提取（`_process_lanes`）
- 时间帧对齐（`Th=30, Tf=50 @10Hz`）

### 11. `dataset/data_processor.py` — 数据预处理管线入口

### 12. `dataset/__init__.py` — 数据集模块入口

### 13. `metric/miss_rate.py` — Miss Rate 指标 (Phase 5)

```python
class MissRate:  # 多模态标准指标
    minFDE_K > 2.0m → miss
```

### 14. `build_data.py` — 一键数据构建脚本

```python
python build_data.py  # 构建场景 → pred + rebuild 数据集
```

### 15. `IMPROVEMENT_WORKFLOW.md` — 完整改进路线文档

### 16. `plan2.md` — 单模态→多模态改造计划

---

## 三、Bug 修复

### 编码修复（3 个 `_backup.py` 文件）

| 文件 | 问题 | 修复 |
|------|------|------|
| `model/pred_trainer_backup.py` | GBK 编码中文显示为乱码 | GBK→UTF-8 |
| `model/rebuild_trainer_backup.py` | 同上 | 同上 |
| `model_backup/pred_trainer_backup.py` | 同上 | 同上 |

原始备份保存在 `encoding_backup/`。

---

## 四、数据管线现状

| 组件 | 状态 | 说明 |
|------|:---:|------|
| HighD 数据提取 | ✅ | D=6 + Z-score，路径 `/data/wyf/highD/` |
| Argoverse 数据提取 | ✅ | D=6 + 10Hz，`__getitem__` 已输出 lanes/lane_mask |
| 地图编码器 | ✅ | `LaneEncoder` + `AgentLaneFusion` 就绪 |
| 异构图交互 | ✅ | `SocialNetV2` 兼容无 lane 退化 |
| 多模态解码器 | ✅ | `GoalPredDecoder` 完整 |
| 多模态损失 | ✅ | `MultiModalCriterion` (WTA) |
| 评价指标 | ✅ | `MissRate` 新增 |

| 待打通 | 说明 |
|--------|------|
| HighD lane → 模型 | `DataSet` 未打包 centerLine 进 TensorDataset |
| AV2 DataLoader → 模型 | `DataProcessor.process()` 需实现 `.pkl` 序列化 |
| PredNet 集成 | `forward()` 需接收 lanes/lane_mask 参数 |

---

## 五、审稿意见覆盖

| 审稿意见 | 对应改动 |
|---------|---------|
| 缺少航向角 | D=8 `[x,y,vx,vy,ax,ay,sin_ψ,cos_ψ]` — 可扩展 |
| 缺乏消融实验 | Phase 4 消融矩阵 |
| c/d/f 过拟合风险 | **Phase 0-1**: D=10→6 |
| 各向异性范围归一化 | **Phase 0-2**: Z-score |
| 仅 HighD 数据集 | **Phase 1**: Argoverse 支持 |
| 短时预测差 | **Phase 4**: Goal-Conditioned Decoder |
| 缺乏多模态 | **Phase 3-4**: K=6 多模态输出 |
| 缺乏 Miss Rate | **Phase 5**: `metric/miss_rate.py` |

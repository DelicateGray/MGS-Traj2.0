# MGS-Traj2.0 工程改进流程

> 基于 TII-26-4392 审稿意见的完整改进路线，整合 SOTA 对齐、多模态扩展与消融实验。

---

## 目录

- [0. 背景：审稿意见总览](#0-背景审稿意见总览)
- [1. Phase 0: 特征空间纯化 + SOTA 归一化对齐](#1-phase-0-特征空间纯化--sota-归一化对齐)
  - [1.1 删除辅助特征 → D=6](#11-删除辅助特征--d6)
  - [1.2 归一化方案：范围归一化 → Z-score](#12-归一化方案范围归一化--z-score)
  - [1.3 时间帧对齐优化](#13-时间帧对齐优化)
  - [1.4 已修改文件清单](#14-已修改文件清单)
  - [1.5 验证结果](#15-验证结果)
- [2. Phase 1: Argoverse 多数据集支持](#2-phase-1-argoverse-多数据集支持)
- [3. Phase 2: 地图编码器](#3-phase-2-地图编码器)
- [4. Phase 3: 多模态 Goal-Conditioned 解码器](#4-phase-3-多模态-goal-conditioned-解码器)
- [5. Phase 4: 全面消融实验 + SOTA 基线对比](#5-phase-4-全面消融实验--sota-基线对比)
- [6. Phase 5: 部署与推理验证](#6-phase-5-部署与推理验证)
- [附录 A: 特征空间演进历史](#附录-a-特征空间演进历史)
- [附录 B: SOTA 归一化调研](#附录-b-sota-归一化调研)
- [附录 C: 审稿意见 → 修改映射表](#附录-c-审稿意见--修改映射表)

---

## 0. 背景：审稿意见总览

**论文**: "An Efficient Self-supervised Learning Method for Trajectory Prediction of Autonomous Vehicles"
**期刊**: IEEE Transactions on Industrial Informatics (TII-26-4392)
**结果**: 3 位审稿人 + AE → **Reject**

### 核心问题分级

| 级别 | 问题域 | 审稿人 | 具体反馈 |
|------|--------|--------|---------|
| 🔴 P0 | 特征空间 | R1, R2 | 缺少航向角 ψ；辅助特征 c(class)/d(direction)/f(frame) 暗示网络建模能力不足、有过拟合风险 |
| 🔴 P0 | 归一化 | — | 各向异性范围归一化依赖场景尺寸，速度/加速度被位置尺度归一化，丧失物理一致性 |
| 🔴 P0 | 消融实验 | R1, R2, AE | 完全缺乏各模块、超参数、损失函数的消融实验 |
| 🔴 P0 | 数据集 | R2, AE | 仅 HighD（高快路），缺乏城市场景 (Argoverse/Waymo) 验证 |
| 🟠 P1 | 基线对比 | R2 | 基线过时且不公平（移除 Forecast-MAE 地图编码器）；未对比 SOTA |
| 🟠 P1 | 短时预测 | R1, R2 | 1-2s 短时预测精度差，以"推理速度"为代价的解释不成立 |
| 🟠 P1 | 多模态 | — | 仅输出单模态确定性轨迹 |
| 🟠 P1 | LPE | R2 | 可学习位置编码缺乏数学证明和与正弦编码的对比 |
| 🟡 P2 | 部署分析 | R3, AE | 缺乏实时延迟测量和频域分析 |
| 🟡 P2 | 写作规范 | R1 | 数学符号排版不严谨 |

---

## 1. Phase 0: 特征空间纯化 + SOTA 归一化对齐

> **状态**: 🔲 待实施
> **目标**: 精简特征至纯运动学 D=6，归一化对齐 SOTA 标准

#### 归一化原点说明
**centerPoint = 历史轨迹的终点（最后观测帧 t=Th-1）**，即目标车辆当前所在位置。
这是标准的 agent-centric 范式（与 HiVT/MTR++/QCNet 一致），所有位置特征为相对于车辆当前位置的位移。

```
时间轴:  [t-3s  ...  t_now  |  t+0.2s  ...  t+5s]
            历史 3s    ↑       |   未来 5s
                   centerPoint
                   = 最后观测位置
                   = 归一化原点
```

### 1.1 删除辅助特征 → D=6

#### 原始特征空间 (D=10)

| 索引 | 符号 | 含义 | 问题 |
|------|------|------|------|
| 0 | x | 纵向位置 | ✓ |
| 1 | y | 横向位置 | ✓ |
| 2 | vx | 纵向速度 | ✓ |
| 3 | vy | 横向速度 | ✓ |
| 4 | ax | 纵向加速度 | ✓ |
| 5 | ay | 横向加速度 | ✓ |
| 6 | class | 车辆类型 (Car/Truck) | 审稿人质疑 (c) |
| 7 | direction | 行驶方向 | 审稿人质疑 (d) |
| 8 | lc_type | 换道类型 ∈{-1,0,1} | HighD 特有，真实部署不可获取 |
| 9 | frame | 帧 ID | 审稿人质疑 (f)，时序信息应由 LPE 提供 |

#### 最终特征空间 (D=6)

```
[x, y, vx, vy, ax, ay]  — 纯运动学特征
```

| 索引 | 符号 | 物理含义 | 单位 | 归一化 |
|------|------|---------|------|--------|
| 0 | x | 纵向位置 | m | 中心化 + Z-score |
| 1 | y | 横向位置 | m | 中心化 + Z-score |
| 2 | vx | 纵向速度 | m/s | Z-score |
| 3 | vy | 横向速度 | m/s | Z-score |
| 4 | ax | 纵向加速度 | m/s² | Z-score |
| 5 | ay | 横向加速度 | m/s² | Z-score |

#### 修改位置

**`highd/my_highd.py` — `build_one_scenario()`**:
```python
# 删除: track_class, direction, lc_type, frame 的提取和拼接
# 保留: frame_ids 存入 scenario_meta["trackFrame"] (仅用于可视化)
# 新拼接:
traj = np.concatenate(
    (x, y, vx, vy, ax, ay),  # D=6 纯运动学
    axis=-1,
)[traj_idx["index"], :]
```

**`config.yaml`**:
```yaml
common:
  D: 6   # 10 → 7 → 6
```

---

### 1.2 归一化方案：范围归一化 → Z-score

#### 问题分析

原始归一化方式存在 4 个根本性问题：

```python
# ❌ 旧方式（各向异性范围归一化）
traj[:, 0] = (traj[:, 0] - xc) / (xmax - xmin)   # 位置 → 无量纲 [0,1]
traj[:, 1] = (traj[:, 1] - yc) / (ymax - ymin)
traj[:, 2] = traj[:, 2] / (xmax - xmin)            # 速度 ÷ 位置尺度 → 无物理意义
traj[:, 3] = traj[:, 3] / (ymax - ymin)
traj[:, 4] = traj[:, 4] / (xmax - xmin)            # 加速度 ÷ 位置尺度 → 无物理意义
traj[:, 5] = traj[:, 5] / (ymax - ymin)
```

| # | 问题 | 影响 |
|---|------|------|
| ① | 尺度依赖场景尺寸 | `xmax-xmin` 跨场景差异大，归一化不一致 |
| ② | 速度/加速度被位置尺度归一化 | 丧失物理量纲意义 |
| ③ | 各向异性 (`xmax-xmin ≠ ymax-ymin`) | x/y 方向尺度不对称 |
| ④ | 不可跨数据集迁移 | HighD 的归一化参数不适用于 Argoverse |

#### 新方案：Agent-Centric 中心化 + Z-score 标准化

```python
# ✅ 新方式（Z-score 标准化，与 SOTA 对齐）
# Step 1: 中心化（Agent-Centric）
traj[:, 0] = traj[:, 0] - xc    # x → dx (相对 ego 位移)
traj[:, 1] = traj[:, 1] - yc    # y → dy

# Step 2: Z-score（每种物理量独立标准化）
traj[:, 0:2] = (traj[:, 0:2] - norm["pos_mean"]) / norm["pos_std"]   # 位置
traj[:, 2:4] = (traj[:, 2:4] - norm["vel_mean"]) / norm["vel_std"]   # 速度
traj[:, 4:6] = (traj[:, 4:6] - norm["acc_mean"]) / norm["acc_std"]   # 加速度
```

**Z-score 统计量仅在训练集上计算，验证集和测试集复用**，避免数据泄露。

#### 选择 Z-score 的理由

1. **物理一致性**: 每种物理量独立标准化，保持量纲意义
2. **SOTA 对齐**: HiVT/MTR++/QCNet 均采用类似策略（物理单位 + LayerNorm）
3. **跨数据集迁移**: HighD 统计量可直接用于 Argoverse 预处理
4. **简单可靠**: 无需航向角，实现复杂度低

#### 新增函数

**`highd/my_highd.py`**:

```python
def compute_norm_stats(traj_list, mask_list):
    """从训练集轨迹列表计算 Z-score 统计量。
    仅使用 mask==0 的有效点，避免填充值污染。"""
    ...

def apply_zscore_norm(traj, norm_stats):
    """对单条轨迹应用 Z-score 标准化（原地操作）。"""
    ...
```

**`DataSet.build_dataset()` 流程**:
```
原始轨迹 (centered, D=6)
  → 填充对齐
  → 训练/验证/测试 划分 (8:1:1)
  → 从训练集计算 Z-score 统计量
  → 应用到全部三个集合
  → norm_stats 注入 meta（供 CoordinateInverse 使用）
  → 保存 norm_stats.pkl
```

---

### 1.3 时间帧对齐优化

删除 `frame` 特征后，模型失去显式时间信号。通过**结构化保证**确保时序一致性：

1. **序列位置对齐**: 所有车辆的第 t 个轨迹点对应同一物理时刻，由数据构建过程保证
2. **帧范围验证**: `build_one_scenario()` 末尾检查所有车辆帧范围的时间重叠
3. **`cut_sv_indices()` 增强**: 文档化对齐原理，增加最小有效长度检查

```python
# build_one_scenario() 末尾新增:
track_frames = scenario_meta["trackFrame"]
if len(track_frames) > 1:
    tv_frames = track_frames[0]
    for i, sv_frames in enumerate(track_frames[1:], 1):
        overlap_start = max(tv_frames[0], sv_frames[0])
        overlap_end = min(tv_frames[-1], sv_frames[-1])
        if overlap_end <= overlap_start:
            print(f"[警告] 时间帧无重叠...")
```

---

### 1.4 已修改文件清单

| 文件 | 变更类型 | 变更内容 |
|------|---------|---------|
| `highd/my_highd.py` | 重写 | ① 删除 class/direction/frame/lc_type 特征 → D=6；② 新增 `compute_norm_stats()` + `apply_zscore_norm()`；③ 重写 `process_trajs()` 为中心化+Z-score；④ `DataSet` 自动计算并保存 norm_stats；⑤ 时间帧对齐验证 |
| `config.yaml` | 修改 | `D: 10 → 6`；新增 `norm_method: "zscore"` |
| `model/utils/trainer_utils.py` | 修改 | `CoordinateInverse.scenario_inverse()` 兼容 Z-score 和旧版范围反归一化 |

| 文件 | 状态 | 原因 |
|------|------|------|
| `model/pred_model.py` | 无需修改 | 通过 `config['common']["D"]` 动态获取维度 |
| `model/rebuild_model.py` | 无需修改 | 同上 |
| `model/utils/encoder.py` | 无需修改 | `SpatiotemporalNet.__init__` 接收 `insize` 参数 |
| `model/utils/model_utils.py` | 无需修改 | `TrajMasking` 使用 `D = traj.shape[-1]` 动态获取 |
| `model/utils/k_computer.py` | 无需修改 | 仅使用索引 0-5（运动学状态） |
| `deployment/inference.py` | 无需修改 | `CoordinateInverse` 自动检测 meta 中的 norm_stats |
| `visualization/vizer.py` | 无需修改 | 使用 `meta["trackFrame"]`，保留在元数据中 |
| `model_backup/` | 无需修改 | 备份代码 |

### 1.5 验证清单

| 测试项 | 说明 |
|--------|------|
| Z-score 后均值≈0、标准差≈1 | pos/vel/acc 各自独立标准化 |
| 反归一化往返误差 < 1e-6 | CoordinateInverse 精度验证 |
| D=6 模型架构兼容性 | Linear(6, 256) 投影正常 |
| 配置文件加载 | D=6, norm_method=zscore |
| 语法编译 | 所有修改文件通过 py_compile |

---

## 2. Phase 1: Argoverse 多数据集支持

> **状态**: 🔲 待实施
> **依赖**: Phase 0 完成

### 目标
支持 Argoverse 1 & 2 数据集，使模型在城市场景下验证，直接回应审稿人 R2 Comment 6。

### 实施步骤

#### Step 1.1: 创建 `dataset/argoverse_dataset.py`

- 实现 `ArgoverseDataset` 基类，统一 Argoverse v1 和 v2 接口
- 参数映射：
  | 参数 | Argoverse v1 | Argoverse v2 | HighD |
  |------|-------------|-------------|-------|
  | 频率 | 10 Hz | 10 Hz | 25 Hz |
  | 历史 | 2s (20帧) | 5s (50帧) | 3s (75帧→下采样15帧) |
  | 未来 | 3s (30帧) | 6s (60帧) | 5s (125帧→下采样25帧) |
- 特征映射：Argoverse `[x, y, vx, vy, heading, vel_mag, ...]` → 统一 D=6 `[x, y, vx, vy, ax, ay]`
  - 加速度从速度差分计算
- Agent-centric 坐标归一化（参考 HiVT/LaneGCN 标准做法）
- 提取车道中心线：`lane_centerlines` → 矢量 polyline

#### Step 1.2: 创建 `dataset/data_processor.py`

- 场景切分、目标车辆选择、邻居车辆提取
- 车道点等距采样（Polyline 格式，`lanepoint_num=20`）
- 训练/验证/测试划分 + pickle 缓存
- **使用 Phase 0 的 Z-score 归一化**，统计量从训练集计算

#### Step 1.3: 创建 `dataset/__init__.py`

### 需新建文件

| 文件 | 说明 |
|------|------|
| `dataset/__init__.py` | 数据集模块入口 |
| `dataset/argoverse_dataset.py` | Argoverse v1/v2 数据集类 |
| `dataset/data_processor.py` | 数据预处理管线 (继承 Phase 0 Z-score) |

### 需修改文件

| 文件 | 说明 |
|------|------|
| `config.yaml` | 新增 `dataset`, `argoverse_version` 参数 |
| `train.py` | 支持数据集选择逻辑 |

---

## 3. Phase 2: 地图编码器

> **状态**: 🔲 待实施
> **依赖**: Phase 1

### 目标
引入车道/地图编码器，使模型理解道路结构，为多模态预测和多数据集泛化提供基础。

### 实施步骤

#### Step 2.1: 新建 `model/utils/lane_encoder.py`
- `LaneEncoder`（VectorNet-style 子图编码）:
  - 输入：车道中心线 polyline `(B, L_lanes, P_lanepts, D_lane)`
  - PointNet-like MLP + max-pool → lane segment 特征
  - 输出：`(B, L_lanes, De)` 车道段特征

#### Step 2.2: 新建 `model/utils/fusion.py`
- `AgentLaneFusion`:
  - Cross-Attention: agent 特征 query lane 特征
  - 或简单拼接 + MLP

### 需新建文件

| 文件 | 说明 |
|------|------|
| `model/utils/lane_encoder.py` | 车道/地图编码器 |
| `model/utils/fusion.py` | Agent-Lane 特征融合模块 |

---

## 4. Phase 3: 多模态 Goal-Conditioned 解码器

> **状态**: 🔲 待实施
> **依赖**: Phase 2

### 目标
从单模态确定性预测 → K 模态概率预测，响应审稿人关于多模态和短时预测的问题。

### 实施步骤

#### Step 4.1: 修改 `model/utils/decoder.py`
- 保留 `PredDecoder` → `SingleModalDecoder`（A/B 测试）
- 新增 `GoalPredictionHead`:
  - 输入：target agent 融合特征 `(B, De)`
  - 输出：`(B, K, 2)` K 个候选目标点 + `(B, K)` 置信度
- 新增 `TrajectoryCompletionHead`:
  - 输入：agent 特征 + 每个候选目标点
  - 输出：`(B, K, Tf, 2)` K 条完整轨迹
- 超参数：`K=6`（与 Argoverse benchmark 对齐）

#### Step 4.2: 新增辅助函数
- 目标点 NMS（避免重复 mode）
- 目标点网格生成（如使用分类方法）

#### Step 5.1: 修改 `model/utils/trainer_utils.py`
- 新增 `MultiModalCriterion`:
  - Goal Loss: 回归 loss + 分类交叉熵
  - Trajectory Loss: min-of-K L1/L2 (Winner-Takes-All)
  - Diversity Loss: 促进 mode 多样性
  - Total = λ_goal × GoalLoss + λ_traj × TrajLoss + λ_div × DiversityLoss

#### Step 5.2: 修改评价指标
- `metric/ade.py` → 新增 `minADE_K`
- `metric/fde.py` → 新增 `minFDE_K`
- 新增 `metric/miss_rate.py` → Miss Rate (MR)
- 新增 `metric/brier_fde.py` → Brier-FDE (可选)

#### Step 6: 整合到 `model/pred_model.py`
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
```

---

## 5. Phase 4: 全面消融实验 + SOTA 基线对比

> **状态**: 🔲 待实施
> **依赖**: Phase 0-3

### 消融实验矩阵

| 消融项 | 变体 | 考察指标 |
|--------|------|---------|
| 归一化方式 | Z-score vs 原范围归一化 vs 无归一化 | RMSE, ADE, FDE, 收敛速度 |
| 预训练任务 | RTR-only / STR-only / RTR+STR / 无预训练 | 各时域 RMSE |
| 运动学约束 | kinematic on / off | RTR 重构误差 |
| DWA 权重 | dwa on / off | RTR+STR 任务均衡性 |
| 位置编码 | LPE / sin-cos PE / 无 PE | 收敛速度、最终精度 |
| 损失函数 | L1 / L2 / Huber | 精度 + 异常值鲁棒性 |
| 特征空间 | D=6 / D=7(+lc_type) / D=8(+sin_cos_ψ) | 各特征贡献 |
| 解码器架构 | MLP / Transformer Decoder / Goal-Conditioned | 短时+长时精度 |
| 模态数 K | K=1 / 3 / 6 / 10 | minADE_K, minFDE_K, MR |

### SOTA 基线对比

| 数据集 | 基线模型 | 备注 |
|--------|---------|------|
| HighD | MGS-Traj (原版 D=10), CTRA 运动学模型, Traj-MAE | 自身消融 |
| Argoverse 2 | HiVT, QCNet, Forecast-MAE, MTR, LaneGCN, SceneTransformer | **不修改基线代码** |

---

## 6. Phase 5: 部署与推理验证

> **状态**: 🔲 待实施
> **依赖**: Phase 0-3

- 实时延迟测量（分编码器/解码器/后处理阶段）
- 不同历史时域 (1s/2s/3s) 的延迟对比
- 频域分析（不同速度/密度条件下的推理时间分布）
- TensorRT 量化精度损失分析 (FP32 → FP16 → INT8)
- 多模态推理延迟 vs 单模态对比

---

## 附录 A: 特征空间演进历史

| 版本 | D | 特征 | 归一化 | 状态 |
|------|---|------|--------|------|
| v1 (原版) | 10 | [x,y,vx,vy,ax,ay,class,direction,lc_type,frame] | 范围归一化 | 已废弃 |
| v2 (删 c/d/f) | 7 | [x,y,vx,vy,ax,ay,lc_type] | 范围归一化 | 已废弃 |
| v3 (当前设计) | 6 | [x,y,vx,vy,ax,ay] | Z-score | 🔲 待实施 |
| v4 (未来) | 8 | [x,y,vx,vy,ax,ay,sin_ψ,cos_ψ] | Z-score + 旋转对齐 | 可选 |

---

## 附录 B: SOTA 归一化调研

| 模型 | 归一化方式 | 坐标系 | 输入特征 | 年份 |
|------|-----------|--------|---------|------|
| LaneGCN | Agent-centric 旋转平移 | 目标车辆局部 CS | 位置、速度、航向 | 2020 |
| HiVT | 局部相对坐标 | 目标车辆局部 CS | 位移、速度、航向 sin/cos | 2022 |
| MTR | Focal-agent-centric | 以 focal agent 为中心 | 位置、航向、速度 | 2022 |
| Forecast-MAE | 向量化 token + Transformer | 全局 CS | 位置/速度/航向 + Lane 几何 | 2023 |
| QCNet | Query-centric 局部时空 CS | 各实体自身 CS | 位移、速度、航向 sin/cos、Δt | 2023 |
| MTR++ | Polyline-centric 局部 CS | 各 polyline 自身 CS | 位置、航向、速度 | 2023 |

**关键模式总结**:
1. 所有 SOTA 模型使用航向角 sin/cos
2. 物理单位保留（米、m/s），通过 LayerNorm/BatchNorm 处理尺度
3. 趋势：全局归一化 → agent/polyline 局部坐标系
4. 趋势：绝对位置编码 → query-centric 相对位置编码

---

## 附录 C: 审稿意见 → 修改映射表

| 审稿人 | Comment | 修改 | Phase |
|--------|---------|------|-------|
| R1-C1 | 缺少航向角 ψ | 可选 D=8 加入 sin/cos ψ | 后续 |
| R1-C2 | 缺乏消融实验 | Phase 4 消融矩阵 | Phase 4 |
| R1-C3 | T-S Net 改进非特异性 | 重新定位为工程优化，突出 SSL 创新 | 写作 |
| R1-C4 | L1 loss 无理论依据 | L1/L2/Huber 消融实验 | Phase 4 |
| R1-C5 | 短时预测性能差 | Goal-Conditioned Decoder + 短时加权 loss | Phase 3 |
| R1-C6 | 数学符号不规范 | 全文修订 | 写作 |
| R2-C1 | 短时精度换推理速度不合理 | Phase 3 多模态 + Phase 5 延迟分析 | Phase 3,5 |
| R2-C2 | 基线对比不公平 | Phase 4 完整 SOTA 对比，不修改基线 | Phase 4 |
| R2-C3 | c/d/f 参数过拟合风险 | Phase 0 删除辅助特征 → D=6 | Phase 0 |
| R2-C4 | 网络结构缺乏消融 | Phase 4 消融矩阵 | Phase 4 |
| R2-C5 | LPE 缺乏证明 | LPE vs sin-cos vs 无 PE 消融 | Phase 4 |
| R2-C6 | 仅 HighD 数据集 | Phase 1 Argoverse 支持 | Phase 1 |
| R3-C1 | 不同历史时域延迟分析 | Phase 5 | Phase 5 |
| R3-C2 | 实时延迟评估 | Phase 5 | Phase 5 |
| R3-C3 | 频域分析 | Phase 5 | Phase 5 |
| AE | 模型设计缺乏理论依据 | 特征纯化 + 消融实验 + SOTA 对齐 | Phase 0-4 |
| AE | 实验评估不充分 | Phase 1 + Phase 4 | Phase 1,4 |
| AE | 部署声明缺乏验证 | Phase 5 | Phase 5 |

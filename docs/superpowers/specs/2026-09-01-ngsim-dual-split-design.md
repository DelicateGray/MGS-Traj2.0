# NGSIM 双划分预训练与微调设计

## 目标

从 `/data/wyf/NGSIM/NGSIM.csv` 构建与 HighD 张量格式兼容、无地图编码的 NGSIM 数据集，并用两种互斥的数据划分运行可比较的“轨迹重构预训练 → 轨迹预测微调”实验：逐场景随机切分与录制片段切分。

## 数据和场景

输入采用 NGSIM 的 10 Hz 原始记录。处理器会以 `Location` 和对齐的 15 分钟 `Global_Time` 时间桶恢复 `recording_id`，在该范围内以 `(recording_id, Vehicle_ID)` 唯一标识车辆；这避免了不同录制片段重用车辆编号而发生串接。

每个中心车辆须具有连续的 80 帧（3 秒历史、5 秒未来）。特征为 `[x, y, vx, vy, ax, ay]`：`Local_Y`、`Local_X` 先从英尺转换为米，连续位置以 7 帧、二阶 Savitzky–Golay 滤波平滑，再以 10 Hz 梯度重新计算速度与加速度。场景以历史末端中心车的位置为原点。中心车总在第 0 位；周车先由历史中的 `Preceding` / `Following` 关系选择，再由历史末端空间近邻补齐至 11 辆，按中心车帧号严格对齐，缺失值使用现有 padding mask。

## 划分与缓存

两种策略都从相同的、已清洗场景列表产生独立缓存：

* `recording`：完整 `recording_id` 只属于一个 split，按样本量贪心接近 80/10/10；用于无时空泄露的主要结论。
* `random`：以固定随机种子在单个场景层面切分 80/10/10；用于与当前 HighD 协议的直接对照，允许相关场景跨 split。

每个缓存包含现有训练器所需的 `pred/` 和 `rebuild/` pickle、只从训练集得出的 Z-score 统计量，以及记录 split 中样本数、录制片段数和每片段归属的 `split_manifest.json`。`rebuild` 沿用 HighD 的 train+val 训练、test 验证协议；`pred` 使用 80/10/10。

## 模型和实验

两个配置均关闭 `use_lanes`，关闭多模态解码器，保持 HighD 的时空、聚合和社会交互网络。为避免在 NGSIM 上过训练，重构阶段最多 15 epoch（warm-up 2、patience 5），预测阶段最多 25 epoch（warm-up 3、patience 7）。

录制片段实验默认使用 `cuda:0`，随机场景实验默认使用 `cuda:1`，日志路径独立。数据构建通过后，两个 `train.py ... all` 进程并行启动；启动前必须检查两张 GPU 可被 PyTorch 使用。若 CUDA 驱动不可用，代码与缓存仍会完成，但训练不启动并报告外部环境阻塞。

## 验证

单元测试以临时小型 NGSIM CSV 验证：英尺到米转换、去重、平滑后运动学特征、中心/周车时间对齐、随机切分可复现，以及录制片段在三集合间互斥。完整构建后检查所有缓存存在、张量维度为 `(samples, 11, 80, 6)`、mask 维度匹配、训练集合独立计算归一化统计量，并审计 recording split 的录制片段无交集。

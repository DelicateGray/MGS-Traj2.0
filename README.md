# MGS-Traj-HighD

第二章 highD 单模态轨迹预测的独立副本。训练从随机初始化开始。原 MGS 工程和原始 highD 数据保持只读，旧模型、旧缓存及训练日志均未复制。设计依据见 [交接清单](HANDOFF_MGS_TRAJ20_HIGHD_RETRAIN_20261216.md)。本机准备结果见 [HANDOFF_RESULT.md](runs/hd_causal_v1_s42/HANDOFF_RESULT.md)。

## 启动训练

已生成正式缓存和隔离的小试缓存。每条训练命令都需要手动执行。脚本优先使用 `$HOME/miniconda3/envs/MGS/bin/python`，可以用 `MGS_PYTHON` 覆盖。已有调度器分配时保留原来的 `CUDA_VISIBLE_DEVICES`。未设置时默认使用物理卡 0，程序内设备为 `cuda:0`。

```bash
cd /home/wyf/MGS-Traj-HighD
# 建议先小试。仅用录制 01 和 02，各 513 窗，每阶段 2 轮
bash run_highd.sh all --smoke

# 正式训练。自动衔接本次验证最优重构权重，不访问测试集
bash run_highd.sh all
```

需要指定卡时，在启动命令前加 `CUDA_VISIBLE_DEVICES=卡号`，例如 `CUDA_VISIBLE_DEVICES=1 bash run_highd.sh all`。运行参数、每轮汇总和控制台输出均会保留。脚本无参数时只显示帮助。

- 默认配置为 [config_hd.yaml](config_hd.yaml)，`config.yaml` 指向同一文件。相对路径以工程根目录为准。
- 正式运行目录为 `runs/hd_causal_v1_s42`。小试单独使用其下的 `smoke/`，不加载正式测试集，不向正式运行迁移权重。
- 各阶段分别在 `logs/rebuild` 和 `logs/pred` 写入 `config_resolved.yaml`、`inputs.json`、`epoch_*.json`、`best_state.pt`、`best.json`、`resume_last.pt`、`val/` 和 `completed.json`。控制台日志存放在 `evidence/`。
- 默认主线的重构上限为 70 轮，预测上限为 150 轮。两阶段使用单卡 FP32、批大小 128、AdamW、学习率 0.00005、权重衰减 0.0002、预热 2 轮和余弦衰减，早停耐心为 20 轮。种子 42。小试批大小 16，不预热。

## 分阶段与恢复

以下分阶段命令与上面的正式 `all` 二选一。预测阶段若省略预训练路径，默认从随机初始化启动无预训练对照。程序不会扫描旧实验。

```bash
RUN=runs/hd_causal_v1_s42
bash run_highd.sh rebuild
bash run_highd.sh pred --pretrained "$RUN/logs/rebuild/best_state.pt"
```

中断时使用已存在的恢复包。恢复从最后一个完整轮次之后开始，未完成的轮次重新跑。第一轮之前也会保存初始状态。用 `all` 启动的作业按中断阶段选择下面一条命令。小试恢复时给命令加上 `--smoke`，并将 RUN 指到小试目录。

```bash
RUN=runs/hd_causal_v1_s42
bash run_highd.sh all --resume "$RUN/logs/rebuild/resume_last.pt"
bash run_highd.sh all --resume "$RUN/logs/pred/resume_last.pt"
```

单独 `pred` 作业用 `bash run_highd.sh pred --config "$RUN/logs/pred/config_resolved.yaml" --resume "$RUN/logs/pred/resume_last.pt"`，这样会带上原来明确指定的预训练路径。恢复时核对阶段、配置、数据、源码和迁移权重指纹。若重构已完成而预测目录尚未创建，直接使用分阶段的第二条训练命令。重复启动不会覆盖非空阶段目录。

## 数据合同与选模

原始数据在 `/data/wyf/highD/data`。按录制分组，验证录制为 02、05、09、23、56、59，测试录制为 03、06、10、24、57、60。其余 48 份用于训练。三组覆盖相同的六个地点，不能据此声称跨地点泛化。

- 每窗 201 个 25 Hz 原生帧，步长 200。最后观测帧为 f。f−75 提供差分前置速度，f−70 至 f 每 5 帧产生 15 个历史点，f+5 至 f+125 对应未来 25 个标签。
- 原点是当前目标车中心。保留两个行车方向。特征依次是世界系相对位置、速度和 0.2 秒后向速度差分加速度，共六维。邻车按历史关系和绝对帧查询，最多保留 10 辆，掩码 True 表示缺失。
- 归一化仅拟合训练集有效历史点，使用双精度累计、总体标准差和 float32 参数。重构缓存只有历史，预测缓存只有槽 0 的未来位置参与损失。验证和测试均保留尾批。
- RTR 随机遮 7 点，STR 遮最后 9 点。仅完整车辆参与监督。验证掩码按种子和样本键固定。重构按两项各自有效点的平均 L1 之和选优。主线关闭运动学外推和 DWA。
- 预测共享编码器的时间、聚合和社交三部分严格迁移，预测头独立初始化。基线损失为 `z_l1`，输出是 25 个相对位置的 Z 分数。模型直接回归位置，无需累加。
- 预测按验证集 3 秒前缀逐坐标 RMSE 最低选优，同分依次比较首点欧氏误差 p99 和 5 秒 FDE。分桶、每录制及同起点匀速对照见预测阶段 `val/summary.json`。

对照实验可复用相同只读缓存。复制配置，并将 `common.log_dir` 设到独立的 `runs/<新实验名>/logs`，用 `bash run_highd.sh pred --config <配置路径>` 启动。B 保持预训练路径为空。C 显式指定 A 的最佳重构权重并改为 `meter_l1`，`axis_weights` 是纵横轴权重，`near_weight` 控制额外的 0.2、1.25、3.05 秒位置 L1。D 只在训练时把 `dynamic_weight` 提高到大于 1，按目标历史峰值 |ax|≥1.5、|ay|≥0.5、|vy|≥0.5 或当前速度低于 10 m/s 加权有放回采样，样本总数不变。各阈值采用 SI 单位，分组可重叠。默认权重 1 时不重采样。运动学、DWA 和单任务消融不在当前版本启用。

## 冻结后终评与导出

在训练和验证结束、选择规则和候选已确定后，将依据记录到 `$RUN/evidence/selection.md`。只有显式 `test` 可以进行留出集终评。程序核对训练完成记录和最佳预测权重，禁用预训练加载与梯度，按顺序评测全部样本。小试的 `test --smoke` 仅用小试验证集模拟。

```bash
RUN=runs/hd_causal_v1_s42
bash run_highd.sh test --checkpoint "$RUN/logs/pred/best_state.pt"
```

- `evaluation/{val,test}` 含逐窗世界坐标、真值、掩码、样本键、时间轴、首点异常清单、分组指标和匀速对照。原生 5 Hz 和 50 ms 网格分开报告。50 ms 真值由 25 Hz 标签线性插值，仅用于离线计分。
- `export/` 含纯参数、统计、特征合同、精确源码、验证参考、汇总和 SHA256SUMS。在独立 CPU 进程中复核后发布。如导出中断，对同一检查点重试会复用已完成且校验通过的计分结果。
- 迁移后在包内运行 `python -I -B evaluate_reference.py`。P2 缓存从当前实测中心插值到 +0.05 至 +3.05 秒，共 61 点。Windows 在线 20 Hz 特征、C++ 适配和 CarSim 闭环仍需单独复验。

## 只读检查和重新构建

```bash
PY="$HOME/miniconda3/envs/MGS/bin/python"
"$PY" -B check_highd.py
"$PY" -B check_highd.py --smoke --device cuda:0
OMP_NUM_THREADS=2 "$PY" -B -m unittest discover -s tests -p 'test_highd*.py' -v
```

`check_highd.py` 只验证训练、验证缓存和随机初始化模型前向。单元测试的参数更新、恢复和导出均使用临时合成数据。环境依赖见 [requirements-highd.txt](requirements-highd.txt)，更完整的本机记录见 `evidence/environment.txt`。

首次在其他位置构建可执行 `"$PY" -u build_data.py --config config_hd.yaml`，小试另加 `--smoke`。该命令核对输入指纹并复用验证通过的已有缓存。更换数据或构建代码时请使用新的缓存、划分和日志目录。只加载自己创建的可信缓存文件。原工程的 [说明](README_original.md) 和非 highD 脚本仅供参照。

# 第二章 MGS-Traj2.0 的 highD 重训与 P2 闭环复验清单

**交接日期**　2026-12-16　　**课题**　《动态交互场景下自动驾驶车辆安全运动规划研究》  
**适用对象**　负责 Linux/GPU 训练的 agent 和负责 Windows/CarSim 复验的 agent。拿到本文件即可了解任务边界、源码入口、配套数据和交付格式。

> **交接状态**　旧版预测已经过离线复现和真实 CarSim 闭环。下文所有新配置、修改、训练、评测和导出步骤均待执行。本文件没有改动模型源码、权重、P2 或任何已归档结果。标为“现有”的文件、函数和参数来自本机源码。标为“新增”“拟改”或“建议”的内容是本轮实施方案。不要将下面的代码片段当成已经合并的补丁。

**快速定位**　[项目与版本](#sec1) · [问题与证据](#sec2) · [服务器与配置](#sec3) · [窗口和坐标](#sec4) · [划分和标准化](#sec5) · [模型和训练器](#sec6) · [单测](#sec7) · [训练指令](#sec8) · [终评与导出](#sec9) · [Windows 复验](#sec10) · [交付模板](#sec11)

<a id="sec0"></a>

## 0　给接手 agent 的任务单

**目标**　只重做第二章 highD 单模态轨迹预测。先解决数据前视、训练测试重叠、预训练选模和在线特征不一致，再验证高动态场景中的首点跳变与长时域误差。保留 3 s 历史、5 s 原始输出、3.05 s 下游缓存。正式主线从随机初始化开始，重新做 RTR/STR 重构预训练，再做有监督轨迹预测。旧六月权重只用于复现和诊断。

| 顺序 | 负责端 | 执行内容 | 进入下一步的证据 |
|---|---|---|---|
| 1 | 服务器 | 盘点源码、原始数据、环境，另建工作副本和输出目录 | 输入指纹、环境、明确的根目录 |
| 2 | 服务器 | 按录制划分、重建因果样本和训练统计，修正两阶段用数方式 | 划分、窗口清单、前视扰动测试、归一化往返测试 |
| 3 | 服务器 | 修正掩码与训练流程，做小样本前后向、存取和断点检查 | 训练梯度、验证稳定性、末批样本数、重载对齐 |
| 4 | 服务器 | 完整预训练和预测训练，先在验证集做必要消融 | 每轮日志、最佳验证权重、同划分匀速与无预训练对照 |
| 5 | 服务器 | 锁定模型和选择规则，再做留出集终评和导出 | 测试全量逐窗结果、模型包、参考样例、哈希 |
| 6 | Windows | 在新批次离线验证同一模型和时间接口，再跑原三种子的联合闭环 | 训练端与部署端同输入输出对齐、30 组逐次证据、失败明细 |

**不可混用的边界**

- [ ] 不修改 P2 规划、控制、CBF、安全监督、MCTS 权重、迭代数、场景触发、CarSim 参数和原种子。不在旧结果目录启动新任务。不以调整规划控制参数来掩盖首点异常。
- [ ] 不覆盖 `MGS-Traj2.0-main/log`、旧的 `pred` / `rebuild` 缓存、`p2_matrix_1216`、`mgs_online_1216` 或旧版模型快照。所有改动在新源码副本或独立分支进行。
- [ ] 先核对本机和服务器版本。服务器只有预测源码和 highD 时，仍可完成阶段 1～5。没有 CarSim、许可或实际对齐记录时，明确写“待 Windows 复验”。
- [ ] 不把已看过的 CarSim 30 组当最终独立测试，不用其标签拟合模型、筛选权重或反推限幅阈值。无额外许可时不要向外部平台上传原始数据、轨迹或模型。
- [ ] 不打开多模态、AV2 或 NGSIM 分支。下一阶段若研究它们，另建数据版本、指标和接口合同。

<a id="sec1"></a>

## 1　当前工程、版本和证据

### 1.1　工程是什么

根目录 `G:\risk` 下有多个历史车辆工程。当前工作目录是 `G:\risk\final\experiments`，训练源码是同级树下独立目录 `G:\risk\MGS-Traj2.0-main`。不要从名字近似的旧驾驶系统副本开始。

- 第二章用 MGS-Traj2.0 对每一辆有效周车预测未来轨迹。RTR 随机遮挡历史点并重构，STR 遮挡时序后段并利用车间交互重构。有监督预测共享编码器，单模态输出一条 25 点二维轨迹。此处预测目标是周车，自车可以作为其邻车。
- 第三章使用周车预测做时序风险评估、MCTS 规划和参考轨迹生成，规划时域 3 s。第四章为带 CBF 约束的控制及监督，控制间隔 25 ms，50 区间共 51 节点，时域 1.25 s。第五章联合方法 `joint_k2` 把它们放入 CarSim 闭环。
- **P2** 是 12 月 16 日冻结的规划控制版本。历史对照共 10 场景 × 每场景 3 枚种子 × 第三章单独、第四章单独、第五章联合 = 90 组。原联合 30/30 成功。该批没有使用第二章网络。常规六场景和 BR-02 有预定脚本预测，CI-7 使用隐藏切入触发的现态递推，S1 和 S5 使用内置 LSTM 和冷启动回退。原 LSTM 名义历史 2 s、未来 3 s。
- **MGS 在线试验** 是另一批 30 组联合闭环，运行器接入同步 Python 推理，原 P2 规划控制库保持不变，关闭脚本预测和未来填充。另有相同接口的 30 组独立匀速闭环。两种新输入均从实测状态开始，前 3 s 用匀速预测。对照历史 P2 时需披露预测信息源的变化。

### 1.2　路径映射

| 本文简称 | Windows 路径或相对路径 | 使用方式 |
|---|---|---|
| `SRC` | `G:\risk\MGS-Traj2.0-main` | 服务器端工作副本的根，含 `train.py`、`build_data.py`、`config.py`、`config_hd.yaml`、`highd/`、`model/`、`metric/`、`tests/` |
| `HD` | `G:\risk\final\highD` | 根目录下的 `data/` 含 01～60 各三类 CSV。建议只读挂载，配置指向 `data` 的父目录 |
| `EXP` | `G:\risk\final\experiments` | Windows 主工程，核心实验、脚本和文档 |
| `P2` | `EXP/results_cpp/p2_matrix_1216` | 冻结程序、90 组、参数与哈希，只读 |
| `OLD` | `EXP/results_cpp/mgs_online_1216` | 已完成的旧模型接入，含 `offline/`、`runner/`、`runs/`、`cv_control/`，只读 |
| `RUN` | 服务器新建，例如 `/work/mgs_runs/hd_causal_v1_s42` | 仅本次缓存、日志、检查点、评估及导出，不落入原数据目录 |
| `NEW` | Windows 新建，例如 `EXP/results_cpp/mgs_hd_causal_v1_s42` | 仅复制必要脚本和已核验的桥接程序，新建全部输出与校验文件 |

**本机证据入口**　[原项目交接](HANDOFF_PROJECT_THESIS_P2_20261216.md)记录的是较早状态。以随后完成的[冻结 90 组报告](../results_cpp/p2_matrix_1216/P2冻结版90组CarSim分析.md)、[MGS 实际接入报告](../results_cpp/mgs_online_1216/MGS接入与闭环验证.md)、[输入与划分核验](../results_cpp/mgs_online_1216/offline/输入与划分核验.md)、[预测误差](../results_cpp/mgs_online_1216/forecast_report.md)、[敏感性试验](../results_cpp/mgs_online_1216/sensitivity.md)和[轨迹查看页](../results_cpp/mgs_online_1216/forecast_view.html)为准。若服务器仅收到此文件，这些相对链接可能不可用，所需关键数据已在下文摘录。

**复现锚点**

- 六月候选 `SRC/log/pred/11/2026-06-08-21_11_58/config.yaml`，同目录 `checkpoint/checkpoint_149_last_0.010920_0.011451_.pth`。SHA-256 为 `ebb023b2a67316a47a2fc52108d7cd9098a409841f8950569000eae7572ae169`。候选能复现对应预测归档，未证明它是论文唯一版本。其配置指定的旧预训练目录是 `log/rebuild/11/2026-06-08-20_14_26`。
- P2 原程序 SHA-256 为 `ffcc049761a993906e96453ab782d50c60fac5da2ece44fc2134ac22253cd652`。独立桥接程序 `OLD/runner/rp_sim_runner.exe` 为 `bbfecdf08c54722c1735de0ae50a189a0cedc68fd34271bf6a1d2060f4573518`。二者入口不同，不能互换。
- 本机源码 SHA-256 前 16 位用于识别漂移。`highd/my_highd.py` 为 `ec987b701eadc8f5`，`train.py` 为 `5bae854132f784db`，`build_data.py` 为 `d74693afb36b6e56`，`model/utils/model_utils.py` 为 `725f35084ef9c403`，`model/utils/trainer_utils.py` 为 `f795cb4471c7f495`，`model/pred_trainer.py` 为 `8e327bfbc16e09af`。换行符也影响哈希。服务器有差异时做函数级对照，保存差异和完整指纹。

<a id="sec2"></a>

## 2　旧 MGS 接入后出现了哪些问题

### 2.1　已验证的预处理和评测问题

1. **此前改动确实存在。** `CHANGES.md` 约 53～67 行写明已由场景范围缩放改为平移加 Z-score。当前 `highd/my_highd.py` 约 535～594、645～674 行按训练集有效点分轴拟合。历史训练统计含训练窗标签，没发现用每个测试窗的未来范围重新缩放。不要把 Z-score 本身写成此次泄露的原因。
2. **平移原点仍然错误。** `build_one_scenario` 约 305～315 行取整车轨迹 `bbox[74,:2]` 的左上角，特征却用车体中心。旧窗在 25 Hz 下每 5 帧取样，历史是相对帧 0、5、…、70，未来是 75、…、195。原点相对末观测的时间差为 `(4 − 窗起点在整轨中的索引)/25` 秒。归档 14,336 窗有 9,889 窗原点晚于末观测，其中 9,877 窗晚 0.16 s。后续分窗还可能引用很早的原点。固定观测，仅把前视框 x 改 1 m，128 个试验窗输出均变化超过 1 mm。此试验证实了依赖关系，无法估计旧指标获益大小。
3. **邻车使用末观测后的信息。** 旧筛选用 0～74 帧，截到 70 后有 277 窗的有效邻车与时刻集合发生变化。`cut_sv_indices` 又混用目标窗内索引和邻车自身起始索引。按绝对帧对齐后，同一截断筛选的 12,320 次空分配减到 0。
4. **训练与评测不独立。** 旧两次随机切分以窗口为单位。训练与归档测试共享 60 个录制，5,291 个测试窗与训练同目标车，83 窗原生帧重叠，9 窗完全重复，19 窗共享 333 个未来标签点。这些类别有交集。另有重构预训练把预测 train 和 val 合并、以预测 test 作验证的代码路径，验证损失能触发早停和权重选择。无法仅凭现存源码证明六月实验执行过所有分支。
5. **旧权重绑定旧代码。** 同一批 128 窗以当前掩码逻辑直接加载旧权重得到 5 s RMSE 27.796 m，恢复旧版注意力和填充语义后为 0.38646 m。旧 `mgs_model.load(legacy=True)` 是历史兼容路径。新训练要锁定实际训练实现，禁用旧掩码覆盖。
6. **旧统计文件未找回。** 依据 114,812 个训练窗和 14,985,919 个有效点重建的均值约为 `[1.420389,1.053463,0.113649,0.009445,0.134913,-0.002278]`，标准差约为 `[98.632568,2.734354,29.269825,0.180895,0.302282,0.077105]`。特征顺序 `x,y,vx,vy,ax,ay`。这些值只用于复现。全量旧版回放最大单轴偏差 0.275 mm，支持该组合的数值一致性。新模型必须重新拟合统计量。

| 固定旧权重，归档 14,336 窗 | 3 s 前缀 RMSE | 5 s 前缀 RMSE | 5 s 横向 RMSE | 5 s ADE | 5 s FDE |
|---|---:|---:|---:|---:|---:|
| 原归档 | 0.22110 | 0.44989 | 0.10943 | 0.33398 | 0.91327 |
| 仅把原点改为当前中心 | 1.58490 | 1.96933 | 0.19727 | 2.13437 | 2.78647 |
| 当前中心并对齐历史邻车 | 1.61912 | 2.01344 | 0.19662 | 2.15144 | 2.79379 |
| 旧权重专用因果近似原点并对齐邻车 | 0.22913 | 0.44650 | 0.14940 | 0.34764 | 0.91727 |

上表单位 m。旧在线试验采用 `中心 + 0.16 × 当前速度 − 0.5 × (车长,车宽)`，只利用当时可观测量近似旧原点。这个适配保住了全体合并 RMSE，却使 5 s 横向 RMSE 增加约 36.5%。**新训练和新部署都应取消这个偏移。** 新录制划分与原归档分母不同，不能用 0.44989 直接作新版本合格线。

### 2.2　真实闭环问题

| 场景 | 冻结联合成功 | 独立匀速成功 | 旧 MGS 成功 | 冻结联合 → 旧 MGS 平均最小净距 m | 容易误读的地方 |
|---|---:|---:|---:|---:|---|
| CI-7 | 3/3 | 0/3 | 0/3 | 0.542 → 0.568 | 三次故障停车，一次碰撞。不能把算术均值当作达成 15% 净距改善 |
| BR-02 | 3/3 | 3/3 | 2/3 | 1.583 → 1.627 | 第一次 3.000 s 刚启用网络即故障。均速 30.93 → 18.35 km/h，三次均未完成超越 |
| S1-dense | 3/3 | 3/3 | 3/3 | 1.600 → 1.419 | 净距下降约 11.30% |
| S5-mixed | 3/3 | 3/3 | 2/3 | 1.297 → 0.588 | 第一组 6.850 s 与 3 号车碰撞，2 号车同时段有大误差 |
| 常规六场景 | 18/18 | 18/18 | 18/18 | 1.562 → 1.441 | 平均净距下降 7.73%，CO-01 下降 35.32%，不能只看成功率 |
| 全部 | 30/30 | 27/30 | 25/30 | 1.439 → 1.285 | MGS 共 2 次碰撞、4 次故障停车，两类有 1 次重叠 |

- 旧 MGS 46,536 个有效网络槽次，5,760 个历史不足回退槽次。46,152 个有完整 +0.2 s 真值的网络首点中，981 个欧氏误差超过 5 m，310 个超过 10 m。CI-7 种子 6401 在 5.50 s 预测目标纵移 −14.98 m，实测 +2.22 m。5.525 s 才触发故障停车。全局峰值 23.146 m 出现在 6.65 s，不能倒推为此前停车的原因。
- 用同次闭环的观测和真实未来做配对，50 ms 网格 3.05 s 前缀逐坐标 RMSE 为 MGS 1.387 m、匀速 0.415 m，CI-7 目标 1 为 6.233 m、0.743 m。很多脚本本身含匀速段。该预测误差比较与另跑一套匀速闭环是两项试验。
- 旧 highD 正向目标参考样本中，历史纵向加速度最低约 −3.10 m/s²，横向绝对峰值约 0.70 m/s²。CarSim 中分别约 −5.00 和 1.64。981 个大误差中 926 个超过相应历史运动特征范围。旧 highD 直接用数据集加速度，在线用后向差分。仅置零目标车加速度仍有 722 个大误差，低误差对照新增 42 个。**优先统一特征、补充高动态训练与单独评估首点，不直接删除加速度。** 此为关联和敏感性证据，尚未证明唯一原因。
- C++ 61 点读回和 Python 插值最大单轴差约 1.14×10⁻¹³ m。异常已出现在网络原始第一个点。两路并发下观测填充至输出控制的 p95 为 21.72 ms，590/31,230 帧超过 25 ms。同步仿真等待网络返回，不能宣传为已满足硬实时。

<a id="sec3"></a>

## 3　服务器准备与配置

### 3.1　先检查环境和数据

以下 Bash 示例假定 Linux、单个可见 GPU，在已授权工作目录中执行。请按部署替换三条路径。`SRC` 必须是本次独立的可修改副本。调度器已设 `CUDA_VISIBLE_DEVICES` 时沿用分配，单张可见卡在进程内一般为 `cuda:0`。首次运行使用新目录，恢复已有实验时另走第 8 节恢复步骤。

```bash
set -euo pipefail
export SRC=/work/MGS-Traj2.0-main
export HD=/data/wyf/highD
export RUN=/work/mgs_runs/hd_causal_v1_s42
export MPLBACKEND=Agg
export PYTHONHASHSEED=42
cd "$SRC"
test -f train.py && test -f highd/my_highd.py && test -d "$HD/data"
mkdir -p "$(dirname "$RUN")"
mkdir "$RUN"
mkdir -p "$RUN"/{evidence,cache,logs,export}
python -V
nvidia-smi | tee "$RUN/evidence/gpu.txt"
python -m pip freeze > "$RUN/evidence/environment.txt"
sha256sum build_data.py train.py config.py config_hd.yaml highd/my_highd.py \
  highd/api/read_csv.py model/*.py model/utils/*.py metric/*.py \
  > "$RUN/evidence/source_before.sha256"
```

- [ ] 原 `requirements.txt` 是混合环境快照，含 PyCUDA、TensorRT、Jupyter。历史记录中有 PyTorch 2.0.0+cu118、torchvision 0.15.1+cu118、NumPy 1.26.4、pandas 2.2.3、LibMTL 1.1.5、einops 0.8.1、timm 1.0.22、torchmetrics 1.8.2。先检查服务器已验证的训练环境。若缺少依赖，用隔离环境安装与服务器驱动和 Python 兼容的版本并锁定。此清单没有验证上述混合快照可一键安装。旧 Windows 回放的 Python 3.8.8 / PyTorch 1.10 CPU 环境仅用于历史复现。
- [ ] 即使只跑 `pred`，训练入口也会导入两个 Trainer 和 LibMTL。旧 `highd.api.main` 还会导入可视化库。下列导入检查需在正确环境通过，跟踪首个报错。若已按第 4 节解除可视化依赖，可跳过相应库。

```bash
python - <<'PY'
import sys, torch, numpy, pandas, scipy, sklearn, yaml, joblib, einops, timm
import torchmetrics, tensorboard, tabulate, tqdm
from LibMTL.weighting import DWA
from model.pred_trainer import PredTrainer
from model.rebuild_trainer import RebuildTrainer
print(sys.executable, torch.__version__, torch.version.cuda)
print("cuda", torch.cuda.is_available(), torch.cuda.device_count())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
PY
```

### 3.2　固定划分与 180 份输入指纹

**本轮建议**　按 `recordID` 划分，48/6/6 份录制。本机 highD 有 6 个 `locationId`，每个地点各取倒数第二份给验证、最后一份给测试，其余给训练。这样能评估同地点不同录制。地点 1 录制数量很大，这种分法的窗口比例并非严格 8∶1∶1。若论文需跨地点泛化，另建全地点留出试验，不能把此分法解释成跨地点。划分在训练和查看新误差之前固定。旧研究已看过全部 60 份录制，真正外部独立验证仍需此前未接触的记录或新场景。

下面是可以单独运行的清点脚本。它只从原始 CSV 读取数据，在 `RUN/evidence` 新建输出。服务器数据版本不同时先解释差异，再冻结清单。拟改的数据构建代码应读取相同的 `split.json`。

```bash
python - <<'PY'
from pathlib import Path
from collections import defaultdict
import csv, hashlib, json, os
hd = Path(os.environ["HD"]) / "data"
out = Path(os.environ["RUN"]) / "evidence"
loc = defaultdict(list)
counts, hashes = {}, {}
for i in range(1, 61):
    files = [hd/f"{i:02d}_{s}.csv" for s in ("tracks", "tracksMeta", "recordingMeta")]
    for path in files:
        assert path.is_file() and path.stat().st_size > 0, path
        h = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(2**20), b""):
                h.update(block)
        hashes[path.name] = h.hexdigest()
    with files[2].open(encoding="utf-8-sig", newline="") as f:
        meta, = csv.DictReader(f)
    assert int(meta["id"]) == i and float(meta["frameRate"]) == 25
    loc[int(meta["locationId"])].append(i)
    with files[1].open(encoding="utf-8-sig", newline="") as f:
        counts[i] = sum(max(0, 1 + (int(r["numFrames"])-201)//200)
                        for r in csv.DictReader(f))
split = {"val": sorted(v[-2] for v in loc.values()),
         "test": sorted(v[-1] for v in loc.values())}
assert split["val"] == [2,5,9,23,56,59] and split["test"] == [3,6,10,24,57,60]
split["train"] = sorted(set(range(1,61)) - set(split["val"]+split["test"]))
assert len(split["train"]) == 48 and len(hashes) == 180
for key, ids in split.items():
    print(key, len(ids), sum(counts[i] for i in ids))
for name, obj in (("split.json",split), ("raw_sha256.json",hashes)):
    with (out/name).open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
PY
```

按本机 `tracksMeta.csv`、每条轨迹从首帧开始、窗口 201 个原生帧、步长 200 估算，train、val、test 分别约 125,566、9,165、9,440 窗。此数字是未检查缺帧、重复帧或无效值之前的排查参考，不可写死为通过条件。步长 200 使同一集合的相邻窗共享一个边界点。跨集合按整份录制隔离。

### 3.3　生成一份独立配置

现存 `train.py` 默认读取的 `config.yaml` 是 AV2、多模态、30→50 点。`config_hd.yaml` 是 highD，却默认 `cuda:2`、两阶段任务全为 0。重构双零时没有可训练任务。旧 YAML 中裸 `None` 还可能成为字符串。下面从当前 highD 模板生成 JSON 兼容的 YAML，沿用模板中其余字段。**新增键须按后文实现，不能生成完就直接开训。**

```bash
python - <<'PY'
from pathlib import Path
import os, yaml
run = Path(os.environ["RUN"]).resolve()
cfg = yaml.safe_load(Path("config_hd.yaml").read_text(encoding="utf-8-sig"))
cfg["common"].update(
    raw_data_dir=str(Path(os.environ["HD"]).resolve()), data_dir=str(run/"cache"),
    log_dir=str(run/"logs"), split_file=str(run/"evidence/split.json"),
    seed=42, window_stride_frames=200, feature_version="hd_center_fd_v1",
    sampling_frequency=25, downsampling_rate=5, his_horizon=3, fut_horizon=5,
    B=128, N=11, Th=15, Tf=25, T=40, D=6, Lmax=15,
    norm_method="zscore", pe_type="learned", stnet_depth=2, aggnet_depth=1,
    socialnet_depth=3, De=256, head_num=8, use_lanes=False)
for stage, epochs in (("rebuild",70), ("pred",150)):
    cfg[stage].update(
        device_str="cuda:0", epochs=epochs, warmup_epochs=2, patience=20,
        default_lr=5e-5, weight_decay=2e-4, max_drop_prob=0.2,
        sample_ratio=1, task={"RTR":1,"STR":1}, pretrained_model_path=None,
        test_model_path=None)
cfg["rebuild"].update(alpha=0.5, beta=0.6, freeze_tsnet=False, kinematic=0, dwa=0)
cfg["pred"].update(multi_modal=False, loss_mode="z_l1", run_test_after_train=False)
with (run/"config.yaml").open("x",encoding="utf-8") as f:
    yaml.safe_dump(cfg,f,sort_keys=False,allow_unicode=True)
PY
```

- 新增 `common.raw_data_dir`、`split_file`、`seed`、`window_stride_frames`、`feature_version`、`pred.loss_mode`、`pred.run_test_after_train` 均是本次拟实现的字段。`common.data_dir` 继续作为两个 Trainer 读缓存的根。生成后重新加载校验实数、整数、布尔值和空值类型。
- 初始 70/150 轮、预热 2 轮、AdamW 学习率 5×10⁻⁵、权重衰减 2×10⁻⁴ 是参考六月候选的起点。**建议第一条干净基线先关闭运动学项和动态加权**，仍训练 RTR 和 STR 两项。六月配置中这两项原为开启。该改动需要在实验记录披露，后续分开验证恢复收益。禁用车道输入按单模态六维实现，仍可保留静态元数据供审计。

<a id="sec4"></a>

## 4　改动一　highD 因果数据构建

以下路径均相对 `SRC`。行号按本机快照，优先按类和函数定位。建议把纯数据函数放进新增 `highd/causal_features.py`，由构建器和离线回放共用。保留模型输入尺寸和训练器读取格式，降低改动范围。

### 4.1　消除启动冲突，分离原始数据和缓存

- [ ] `build_data.py:9–24` 把顶层执行内容移入 `main()` 并加入口保护。配置只解析一次，打印解析后的原始、缓存、日志和划分路径。加载 `split_file` 并要求集合互斥且并集为 1～60。小样本测试另行标记，不能覆盖正式缓存。
- [ ] `highd/my_highd.py:14,25–46` 的 `Scenario.__init__` 读取 `common.raw_data_dir/data`。`DataSet.__init__` 继续读取 `common.data_dir` 写缓存。显式创建 `cache/pred` 和 `cache/rebuild`。遇到已有非空缓存先比较数据版本、清单哈希和状态，无法验证时另建新目录。
- [ ] `Scenario.read_records` 当前调用 `main.create_args()`，它在 `highd/api/main.py:102` 再次执行 `parse_args()`，可能拒绝外层 `--config`。本任务无需可视化，直接移除 `main` 导入和调用。`highd/api/read_csv.py:74,121,157` 只读取以下三个键。

```python
# highd/my_highd.py 内相应位置的替换片段
from pathlib import Path
from highd.api import read_csv

# Scenario.__init__
self.record_dir = Path(config["common"]["raw_data_dir"]) / "data"

# Scenario.read_records 的每个 rid 循环内
rid_str = f"{int(rid):02d}"
args = {key: str(self.record_dir / f"{rid_str}_{suffix}.csv")
        for key, suffix in (("input_path", "tracks"),
                            ("input_static_path", "tracksMeta"),
                            ("input_meta_path", "recordingMeta"))}
tracks = read_csv.read_track_csv(args)
track_metas = read_csv.read_static_info(args)
record_meta = read_csv.read_meta_info(args)
```

- [ ] 不再按 `zip(tracks, track_metas.items())` 假定行序一致。用 `int(np.asarray(track["id"]).item())` 读取车号，并用车号查 `track_metas`。排序每辆车帧号，重复帧报错，检测连续性和米制坐标。每条样本唯一键为 `(recordID, trackID, f)`，车号跨录制会重复。
- [ ] 原来 `Scenario(np.arange(1,61),config)` 一次加载全部记录。内存有限时按录制构建、落盘分片，训练集两遍累计统计，验证和测试只应用统计。不要因单机内存不足擅自丢掉录制或把多个集合拼在一起。

### 4.2　统一当前时刻、坐标、后向差分

**索引只有一个基准**　设 `f` 为预测时已收到的目标车最后一个 highD 绝对帧，25 Hz 原始帧率，网络 5 Hz。原始帧号、数组行号、秒三个量分别保存。

| 内容 | 25 Hz highD 绝对帧 | 20 Hz 在线观测索引，相对当前 k | 对应时刻 |
|---|---|---|---|
| 首次差分的前置速度 | `f−75` | `k−60` | −3.0 s，只作前置值 |
| 15 个输入点 | `f−70, f−65, …, f` | `k−56, k−52, …, k` | −2.8 至 0 s |
| 25 个目标点 | `f+5, f+10, …, f+125` | 仅事后核验可取 `k+4, …, k+100` | +0.2 至 +5.0 s |
| 当前原点 | `center(target,f)` | 当前目标周车中心 | 相对位置归零 |

- [ ] `Scenario.build_scenarios / cut_tv_indices` 约 99～229 行。新主线在每段连续目标轨迹上按固定步长滑窗，移除依据未来换道时刻、整轨换道次数决定常规样本起点的逻辑。对长为 `L` 的连续段，`for start in range(0, L-201+1, stride)`，令 `f = int(frames[start+75])`。201 是含两端的 200 个原生间隔。不要把旧的 200 行数组直接拿来后向差分。
- [ ] 在线只要求历史完整。离线监督还要完整未来真值。保留因缺历史、未来不足、非有限值、重复和越界被排除的计数。先单独构造历史，再按键附上标签。测试输入前视时固定样本键，不能因重新筛窗掩盖特征依赖。
- [ ] `build_one_scenario / process_trajs` 约 267～440 行。对所有车辆取 `bbox[:2] + 0.5*bbox[2:4]`。highD 的 `width` 在这里是沿 x 的框长、`height` 是沿 y 的框宽。取当前**目标周车**中心作为本样本唯一平移原点。同一目标的所有邻车历史和目标未来共享原点，速度和加速度不减目标值。保留 highD 原始 x、y 轴和双行车方向。不要只对位置做符号翻转，也不要把方向、车号、是否换道等元数据加入六维特征。
- [ ] highD 和在线相同，取过去 0.2 s 世界系速度差分，`a(t)=[v(t)−v(t−0.2)]/0.2`。不用数据集自带加速度、中心差分、未来速度、双向平滑或未来填充。原数据位置与速度的上游滤波过程未复原，论文只声明已消除本工程输入构造的前视。
- [ ] 原 `process_trajs` 的 `full_traj[::ds_step]`、截断和补尾需由明确帧表替代。直接从 201 行全窗首帧抽 40 点会错一格。原 `axisRange` 由全窗口计算，不能进入特征、缩放或预测分支。若保留用于画图，移至独立离线元数据。

以下为建议新增的可测试参考函数。输入 `hist` 是目标车连续 76 个原生观测，列顺序固定，邻车对齐在下一节处理。此处没有接受未来数组的输入接口。

```python
import numpy as np

def target_history(hist):
    # columns = frame, x_left, y_top, width_x, height_y, vx, vy
    a = np.asarray(hist, dtype=np.float64)
    assert a.shape == (76, 7) and np.isfinite(a).all()
    assert (np.diff(a[:, 0]) == 1).all()
    z = a[::5]                         # f-75, ..., f  共16个
    p = z[:, 1:3] + 0.5 * z[:, 3:5]
    v = z[:, 5:7]
    origin = p[-1].copy()
    h = np.concatenate((p[1:] - origin, v[1:], np.diff(v, axis=0) / 0.2), axis=1)
    assert h.shape == (15, 6) and np.allclose(h[-1, :2], 0.0)
    return h.astype(np.float32), origin

def target_labels(future, f, origin):
    # future 仅给训练或离线计分，含 f+1 到 f+125
    a = np.asarray(future, dtype=np.float64)
    assert a.shape == (125, 7)
    assert np.array_equal(a[:, 0], f + np.arange(1, 126))
    z = a[4::5]                        # f+5, ..., f+125
    y = z[:, 1:3] + 0.5 * z[:, 3:5] - origin
    assert y.shape == (25, 2) and np.isfinite(y).all()
    return y.astype(np.float32)
```

### 4.3　邻车 ID、顺序和缺测

- [ ] `build_scenarios:115–170` 只在绝对帧 `[f−70,f]` 统计八个关系区，含左右前、侧、后和本车道前后。highD 用 71 个原生时刻，同一区域出现至少 25 帧。在线 `stream.regions / make_input` 按 57 个 20 Hz 观测、同区至少 20 帧。两者约对应 1 s 可见时间，关系来源和采样率不同，需报告剩余差异。不可从验证或测试标签选择有威胁邻车。
- [ ] 替换 `cut_sv_indices:230–265`。以 `(recordID, otherID, absoluteFrame)` 回查邻车自身原始记录。不能用目标窗中的局部下标切邻车整轨。历史允许查询到 `f−75`，最晚 `f`。出现不足时按实际绝对帧标记缺失，禁止复制未来位置。
- [ ] 目标放槽 0，其余最多 10 辆。固定关系区次序，区内按历史出现次数降序、最近共同可见时刻纵向距离、稳定 ID 排序，去重后截取。记录候选、保留和剔除数。新部署端同步相同顺序。P2 当前只有 5 个周车槽位和自车，输入仍补至 11 槽。
- [ ] 身份不连续时不继承旧历史。一个邻车点可用的条件包括本时刻与前一个差分采样均有效、对应同一连续车轨。失踪重现按新轨处理。无效位置 `mask=True`，有效为 `False`。缺失观察不能用数值 0 判断，当前目标的相对坐标就应为 0。
- [ ] 新版缓存统一固定形状。建议保留旧 Trainer 的 `TensorDataset(traj, mask)`，张量 `[B,11,40,6]`、布尔掩码 `[B,11,40]`。前 15 步存输入，后 25 步仅在目标槽 `0` 的前两维存平移后的真值，目标标签完整，未来邻车全部屏蔽，未来未用通道不参加拟合或损失。`DataSet.__init__` 当前接收 `[11*40,7]`，可在边界拼接掩码并展平，或同步修改 `build_dataset` 的 `rearrange`。切勿重复展平或下采样。

<a id="sec5"></a>

## 5　改动二　只建一次划分、统计与缓存

- [ ] `highd/my_highd.py:596–753` 的 `DataSet.build_dataset` 删除 highD 专用路径上的两次 `train_test_split`，按 `split.json` 和 `meta["recordID"]` 分组。检查三集的录制集合、`(record,track)` 和 `(record,track,f)` 无交集。邻车与目标车都必须来自该样本所属录制。
- [ ] `build_data.py` 改为只调用一次 `build_dataset()`。例如 `ds = DataSet(scenarios,cfg)`，`parts = ds.build_dataset()`，再由 `ds.build_pred_dataloader(parts)` 和 `ds.build_rebuild_dataloader(parts)` 消费同一个结果。同步修改函数签名。第二次构建不能重新抽样、二次标准化或覆盖统计文件。
- [ ] `build_rebuild_dataloader` 删掉 `ConcatDataset([train_set,val_set])`、`train_metas += val_metas`、`val_set=test_set`、`val_metas=test_metas`。只保存 train 和 val，重构分支只读前 15 步。最好在重构缓存就截去标签。预测缓存三集分别存储，训练过程不打开 test 文件。
- [ ] `compute_norm_stats / apply_zscore_norm` 改为只对训练集有效历史拟合。明确这是新版本的可复现约定，避免让标签分布影响输入尺度。使用浮点双精度累加、固定标准差自由度，最后锁定 float32 参数。禁止对每条轨迹、每个批次或 CarSim 现场重新估计。
- [ ] 每个样本记录 `recordID, locationID, trackID, f, frame_first, centerPoint, neighbor_ids, history_frames, future_frames, norm_method, norm_stats` 及版本号。`centerPoint` 是绝对米制当前坐标。建议另外保存扁平 `sample_index.csv`。跟踪旧接口 `divide_meta_bacthes` 的拼写，若继续预分批，val/test 的数据和元数据两端都设 `drop_last=False`。更稳妥的方案是按样本 ID 关联元数据并在评估时取回，避免更换 B 后旧元数据失配。

建议的标准化核心如下，假定输入是已经按新合同组装的原始相对米制张量。大数据可将相同计算换成分块 Welford 统计，避免一次复制所有有效点。

```python
import torch

def fit_train_history(train, missing):
    valid_x = train[:, :, :15, :][~missing[:, :, :15]].double()
    assert valid_x.shape[0] > 1 and torch.isfinite(valid_x).all()
    mu = valid_x.mean(dim=0)
    sd = valid_x.std(dim=0, unbiased=False)  # 本版固定 ddof=0
    if not torch.isfinite(sd).all() or (sd < 1e-8).any():
        raise ValueError("Check input units, valid counts, constant channels")
    return mu.float(), sd.float()

def normalize_batch(raw, missing, mu, sd):
    assert raw.shape[1:] == (11, 40, 6) and missing.dtype == torch.bool
    assert not missing[:, 0, :].any()
    y = torch.zeros_like(raw)
    h = (raw[:, :, :15] - mu) / sd
    y[:, :, :15] = h.masked_fill(missing[:, :, :15, None], 0)
    y[:, 0, 15:, :2] = (raw[:, 0, 15:, :2] - mu[:2]) / sd[:2]
    assert torch.isfinite(y).all()
    return y
```

`model/utils/trainer_utils.py:339–406` 的 `CoordinateInverse` 依赖 `pos_mean, pos_std, vel_mean, vel_std, acc_mean, acc_std` 六个二元向量。保留这些键，按序拆分 `mu,sd`，并写 `norm_method="zscore"`。同时存 `cache/pred/norm_stats.pkl` 和可移植 `norm_stats.json`，后者含六维顺序、单位、样本数、有效点数、ddof、特征版本、清单及源码哈希。逆变换只进行一次，`world_xy = z_xy * pos_std + pos_mean + centerPoint`。规范化后目标当前坐标通常不等于零，检查零点应在规范化之前或反变换之后进行。缺少统计量时直接报错，禁止 `_range_inverse` 回退。计分前复制需要保留的张量，旧 `batch_inverse` 会原地写回。

**预期文件**　`cache/pred/{train,val,test}_loader.pkl` 和对应 `*_meta.pkl`，`cache/rebuild/{train,val}_loader.pkl` 和对应 `*_meta.pkl`，两种格式的统计量，划分及样本清单，`cache_manifest.json`。旧 `*_loader.pkl` 存的是数据集对象，实际 DataLoader 在 Trainer 中创建。清单记录缓存格式、版本、哈希、每集窗口数和有效/缺失点统计。写完并复读校验后再生成完成标记。

<a id="sec6"></a>

## 6　改动三　重构、预测网络与训练器

### 6.1　掩码与重构

- [ ] `model/utils/encoder.py:28–51` 已在投影后将缺测位置清零，`model/utils/model_utils.py:190–198` 已传 query 和 key 掩码。以现行逻辑为起点。不要从 `model_backup` 恢复旧兼容补丁。区分“采集缺失”和“人为遮挡待重构”，后者允许保留位置编码，不能保留被遮挡的实测特征。
- [ ] `MultiheadAttention.forward:138–171` 中全遮挡行填 `−1e8` 再 softmax 会出现均匀权重。建议先在 float32 下填充屏蔽分数，对全遮挡行在 softmax 前用有限常量替代，之后将被挡权重显式归零，输出投影后屏蔽全空行偏置。测试全空邻车、部分历史、批大小为 1、混合精度和随机更改填充值。别将全部重构查询的残差/位置编码一并删除。
- [ ] `AggregationLayer / AggregationBlock` 约 11～70 行，BatchNorm 在屏蔽之前执行，填充项可能进入训练统计。先做“同一有效样本增加空槽”的单测。若受污染，按有效时刻计算 MLP/归一化再 scatter 回原位，或以独立消融验证 LayerNorm。池化显式忽略缺测，全空车辆聚合置零。末维池化使用 `squeeze(-1)` 保留 B=1。不能把改过的层与旧权重混用。
- [ ] `TrajMasking.random_masking / social_masking` 约 297～413 行，`model/rebuild_model.py:82–150`。基线保留完整历史车参与重构监督。`alpha=0.5` 时随机遮 7 个历史点，`beta=0.6` 时遮最后 9 点。按时间升序 gather 预测、对应的目标和辅助项。若当前解码器已经按时间顺序输出 7 个点，不要再用 0～14 的索引去 gather 7 点输出。每个批次统计有效车辆、有效重构点数和掩码比例，空集合不得参与均值。
- [ ] 训练期掩码可随机，验证期按固定样本键与种子产生固定掩码。不要使用进程相关的内置 `hash()` 生成跨机器索引。可将键做 SHA-256 后取前 8 字节作种子。验证不得改变下一轮训练使用的随机数状态。确认相同权重两次验证完全使用同一批样本和掩码。
- [ ] `model/utils/model_utils.py:335–367` 旧辅助外推将标准化位置、速度、加速度直接代入物理积分，负时间差的加速度项符号也需修正。`model/utils/trainer_utils.py:205–231` 的 `L1(rtr_kinematic, rtr_target)` 只比较外推和真值，不能直接对网络参数产生梯度，但会影响总分和任务权重。**首轮设置 `kinematic=0,dwa=0`，并让关闭路径跳过外推和 K 损失计算**，避免 `0 × NaN`。同步调整 `RebuildTrainer.test` 对 `rtr_kinematic` 的无条件反归一化和存储。关闭时保持可记录的零标量，辅助指标另标“不启用”。
- [ ] 若主论文需要恢复运动学和动态加权，分别消融。辅助参考只取可见历史点，先反标准化，`dt=(待重构索引−参考索引)×0.2`，`p_ref=p0+v0*dt+0.5*a0*dt**2`。将网络预测与同序、同量纲的参考比较，逐项验证 `autograd.grad` 能回传到重构网络，恒速、恒加速、负 dt 测试都要过。DWA 只用训练损失更新，记录每轮各项权重。各候选统一用固定的验证尺度比较。

### 6.2　优化目标、权重迁移和测试隔离

- [ ] `model/pred_model.py:26–115` 单模态 `PredDecoder` 直接回归 25×2 个相对位置 Z 分数。变量 `last_vel` 只给多模态分支使用。首版保持输出语义，避免部署端把绝对相对位置误当增量做累加。`model/utils/decoder.py` 和 `PredNet.forward` 先不改维度。
- [ ] `PredNet._init_weights_from_pretrained` 目前按 RTR 开关加载 `ts_net`，按 STR 开关加载 `agg_net/social_net`，部分 `strict=False`，会吞掉社交编码器异常。新 highD 主线两个任务均显式为 1，只加载本次重构验证最优的三个共享模块，逐层核对键集合、形状和参数量，严格加载。预测解码头独立初始化。禁止扫描其他实验最新权重。做无预训练对照时 `pred.pretrained_model_path=null`。
- [ ] `model/utils/trainer_utils.py:234–246` 的 `PredCriterion` 当前为标准化后各坐标等权 L1。先保留 `loss_mode=z_l1` 作为基线。原尺度下物理每米横向惩罚约为纵向的 36 倍，新版重算比值。将米制损失作为独立变体。对同一原点，先算 `e_m=(pred_z−target_z)*pos_std`，再做分轴和分时段损失。建议优先验证原始首点、1.25 s 和 3.05 s。1.25 s 和 3.05 s 需插值。按验证集和事前目标选权重，报告各分项、横向误差和 5 s FDE，不能只追求总体 RMSE。
- [ ] 高动态变体先按**训练历史**的峰值 `|ax|,|ay|,|vy|` 和低速状态分桶，保留原始分布及每桶数量。先对真实训练窗做受控重采样，明确采样权重、有效样本数和工况覆盖。稀有工况若超出实测覆盖，另建有来源、物理连续、与验证和测试隔离的补充训练集，速度、加速度、位置及车间运动需一致。不得把旧 30 组逐帧真值当训练样本。高动态覆盖不足时如实记录，不能声称已解决。
- [ ] `model/pred_trainer.py:43–80,201–330` 只在明确终评时加载 `test_loader.pkl / test_meta.pkl`。移除 `zip` 静默截断，同时检查数据批数、元数据长度、样本 ID 顺序和总计数。`model/rebuild_trainer.py:39–67,203–319` 同步修正 val 和重构评估。验证、终评 `shuffle=False,drop_last=False`，不得按 `sample_ratio` 截断。训练可以 `drop_last=True`，但须记录实际使用数。训练小试尽量使用显式批数上限，避免 `int(批数×比例)=0`。
- [ ] 单模态目标要求 `traj_mask[:,0,15:]` 全为 False，训练和验证统一 `target=traj[:,0,15:40,:2]`。损失记录按有效样本或元素数加权，不平均批均值。重构按各任务有效重构点分别聚合。禁止 `pred_trainer.py:302` 一类过滤非有限损失后继续计分的行为。遇 NaN/Inf 保存样本键、阶段和输入统计，明确失败。
- [ ] `metric/rmse_new.py` 是预测端逐元素累计，重构端仍导入 `metric/rmse.py`，报告需区分。保存米制真值、预测、观测锚点、可用掩码、样本键和时间轴，按样本拼接而非假定完整 B。重构评估的有效车辆数不固定，另存样本映射。不要只保留 `test_traj.pkl["Pred"]`。
- [ ] `train.py:30–79` 当前只有 `all/rebuild/pred`，每种都会执行训练并调用相应 `test()`。重构的 `test()` 实际遍历 val。新分支默认 `run_test_after_train=False`，在 `all` 和 `pred` 两个分支都禁用自动预测测试。新增 `test` 独立模式，要求显式给出冻结最佳预测路径、配置、统计和划分指纹，禁止任何训练步或测试集选优。测试加载前清空预测预训练路径。原 `all` 把本次重构 `test_model_path` 注入预测预训练路径，保留这一关系。单独 `pred` 时查找最新预训练的函数调用已被注释，必须显式指定或明确记录从零开始。

### 6.3　检查点与复现

- [ ] `model/utils/trainer_utils.py:55–137` 的旧 `EarlyStopping` 按验证 Total 刷新最低记录，保存整个 Python 模型，正常跑完另存 last，早停时不保证有 last。`rebuild_trainer.py:157–163` 和 `pred_trainer.py:153–159` 将 `top_entries[0]` 写回配置。新实验以验证集选定的 `best` 为准，六月历史文件名 `149_last` 不用作新实验选择规则。
- [ ] 建议分开保存 `best_state.pt`（纯 `state_dict`）和 `resume_last.pt`（可信内部恢复包）。同步改 `EarlyStopping`、`RebuildNet.init_weights_from_model`、`PredNet._init_weights_from_pretrained`、两个 Trainer 的 `test`。若保留现有内部格式，也必须另导出纯张量并测试重载。不要只更换保存格式而遗漏读取点。
- [ ] 恢复包应包括阶段、下一 epoch、模型、优化器、学习率调度器、混合精度缩放器（若用）、最佳值与路径、早停计数、各任务权重及 DWA 缓冲、Python/NumPy/PyTorch/CUDA/采样器随机状态、配置和数据指纹。以临时文件写完校验再替换本次运行的 last。核对恢复前后下一批样本键、学习率、遮挡位置和损失。原 `pretrained_model_path` 只能迁移参数，不能恢复优化器进度。
- [ ] `build_data.py` 和 `train.py` 在构造数据、模型和 Loader 之前设置 Python、NumPy、torch、CUDA 种子，指定 Loader generator 和 worker 初始化，记录可见设备、cuDNN、混合精度和确定性设置。先 FP32 单卡验证。多卡、AMP、导出加速单列实验。完整保留原配置、最终展开配置、改动补丁、环境、控制台日志和各阶段样本计数。

<a id="sec7"></a>

## 7　先写测试再占用完整 GPU 作业

建议新增 `tests/test_highd_causal.py`、`tests/test_highd_split.py`、`tests/test_highd_transfer.py` 和 `tests/test_highd_deploy.py`。仓库现有测试主要覆盖 AV2、NGSIM 与多模态损失，不足以证明 highD 合同正确。以下都是新测试的验收条件。

| 核查 | 具体做法 | 通过条件 |
|---|---|---|
| 时间边界 | 200、201、401 行连续轨迹，步长 200，再构造中间断帧 | 分别有 0、1、2 个完整候选窗。断帧不跨段补齐。15 点历史、25 点标签、首个标签 +0.2 s |
| 未来扰动 | 对固定样本键，篡改 f 之后所有车的位置、速度、加速度、关系 ID 和换道元数据，冻结统计。另用仅到 f 的截短记录构造历史 | ID、掩码、原点、历史输入逐元素一致，eval 模式预测在同设备容差内一致，标签允许变。至少覆盖 f+1～f+4 |
| 坐标与差分 | 正向、反向、平移整个场景、恒速和恒加速度 | 共同平移不变，恢复世界坐标等量平移，当前中心相对值为零，差分方向和单位正确 |
| 邻车 | 晚出现、消失重现、先于目标进入、同车多区、无邻车、超过 10 辆 | 绝对帧一致，身份不串车，固定截取顺序，掩码和计数准确 |
| 数据隔离 | 交叉检查录制、目标与邻车、样本键。修改测试数据或所有未来标签后重算统计 | 三集互斥，历史统计不变，预训练和预测训练不访问测试标签 |
| 掩码和逆变换 | 对填充项注入任意大有限值，做全空槽及多批量测试 | 真实目标结果不依赖填充值，均有限，归一化往返最大绝对误差建议小于 1 mm |
| 梯度和迁移 | RTR、STR、预测各做一次前向、反向、更新，记录共享模块哈希 | 有限非零梯度，更新后参数改变，加载后共享层和重构最佳值逐张量一致 |
| 数据量与尾批 | 构造 `B+1` 个样本及实际验证集，独立用 NumPy 计分 | 最后一个样本保留，每键一次，预测、元数据与计分数量一致 |
| 重载与部署 | 同一组参考输入经训练模型、纯权重重载、Windows CPU 各推一次 | 同权重同输入对齐，若差异超过 1 mm 先排查。这个容差只检查实现一致性 |
| 断点续训 | 固定小数据两轮连续训练，对比第一轮后保存再恢复 | 随机状态、下一批、步数、LR、权重变化和验证口径一致 |

**已在交接端做过的小检查**　从本文件取出清点脚本、配置生成代码和第 4～5 节纯函数单独试跑。highD 01 号录制的 9 号车取原生帧 1～201，当前帧 76，目标中心 (211.345, 11.49) m，首尾标签帧 81、201，数组形状 (15,6) 与 (25,2)。合成张量中修改未来标签不改变历史拟合统计，填充项变换后为零。这些检查仅验证样例，不代表拟改训练器已通过测试。

<a id="sec8"></a>

## 8　修改完毕后的实际训练次序

### 8.1　入口与命令状态

| 命令或参数 | 当前源码 | 本次要求 |
|---|---|---|
| `python build_data.py --config 路径` | 外层声明支持，内层解析器有冲突 | 先完成 4.1，再按新配置构建 |
| `python train.py --config 路径 rebuild` | 支持，结束会评估重构 val | 只使用新 train/val，写最佳重构路径 |
| `python train.py --config 路径 pred` | 支持，默认训练后直接 test | 先显式注入本次最佳重构路径，禁用自动测试 |
| `python train.py --config 路径 all` | 支持，先 rebuild 后 pred | 完成隔离后作为主命令，与分步跑二选一 |
| `test`、`--resume`、`--checkpoint` | 原 CLI 没有 | 按下文实现并测试后才能调用 |
| `--smoke` | 原 CLI 没有 | 建议在构建和训练两入口增加，强制使用独立 smoke 目录 |

**拟新增行为**　`--smoke` 取训练录制 01、验证录制 02，各取最多 513 个有效样本，缓存和日志放 `RUN/smoke`，禁止访问正式 test。两阶段各 2 轮、预热 0、B=16、单进程 Loader，验证保留尾批。重新生成相应元数据。锁定验证遮挡，至少检查一次断点恢复。可用来自验证的小样本模拟测试调用，标成 `smoke_val`。不得拿小试权重初始化正式主线。

### 8.2　先小试，再构建正式缓存

以下是在第 4～7 节修改、补齐 CLI 和新测试以后使用的 **Bash 命令**。沿用第 3 节环境变量，所有输出保存在本次新目录。若脚本选用其他入口名，请在实验记录中更新命令对照，保留完整实际命令行。

```bash
set -euo pipefail
cd "$SRC"
python -m compileall -q build_data.py train.py highd model metric
python -m pytest -q tests/test_highd_causal.py tests/test_highd_split.py \
  tests/test_highd_transfer.py tests/test_highd_deploy.py \
  2>&1 | tee "$RUN/evidence/tests.log"
python -u build_data.py --config "$RUN/config.yaml" --smoke \
  2>&1 | tee "$RUN/evidence/build_smoke.log"
python -u train.py --config "$RUN/config.yaml" --smoke all \
  2>&1 | tee "$RUN/evidence/train_smoke.log"
```

- [ ] 先人工或程序核验 smoke 的数据量、梯度、尾批、权重加载与单个样本可过拟合性。若两轮小试不足以验证拟合，另用 16～64 个固定训练样本做多次更新，检查损失明显下降。更新步数、随机遮挡固定方式写入日志。
- [ ] 正式缓存构建后，先只读检查 `cache_manifest.json`、三集样本数、统计值、加速度分布、方向和标签首末时刻，确认 train/val/test 独立。大文件检查可分块，不要将新缓存与旧 `/data/wyf/highD/pred` 混用。

```bash
python -u build_data.py --config "$RUN/config.yaml" \
  2>&1 | tee "$RUN/evidence/build_full.log"
test -s "$RUN/cache/cache_manifest.json"
test -s "$RUN/cache/pred/norm_stats.json"
sha256sum "$RUN/config.yaml" "$RUN/evidence/split.json" \
  "$RUN/cache/pred/norm_stats.json" "$RUN/cache/cache_manifest.json" \
  > "$RUN/evidence/training_inputs.sha256"
sha256sum build_data.py train.py config.py highd/*.py highd/api/read_csv.py \
  model/*.py model/utils/*.py metric/*.py tests/test_highd*.py \
  > "$RUN/evidence/source_train.sha256"
```

### 8.3　正式主线与必要对照

**主线 A**　从随机初始化重构网络开始，训练 RTR+STR，再以本次验证最优的共享编码器初始化预测模型。`rebuild.pretrained_model_path` 初始为空，`pred.pretrained_model_path` 由本次 `all` 显式注入。所有候选训练阶段只能看到 train 和 val。为避免同目录多次运行混淆，拟在每个阶段完成后写 `RUN/logs/{rebuild,pred}/best.json`，至少含 `path,sha256,epoch,val_metric,metric_name,split_sha256,norm_sha256,source_sha256`，路径使用本机绝对路径。

```bash
sha256sum -c "$RUN/evidence/training_inputs.sha256"
python -u train.py --config "$RUN/config.yaml" all \
  2>&1 | tee "$RUN/evidence/train_all.log"
test -s "$RUN/logs/rebuild/best.json"
test -s "$RUN/logs/pred/best.json"
```

**分步运行方案**　仅在需要拆成两个作业时用下面这组命令替代上面的 `all`。不要对同一目录先跑 `all` 再跑 `rebuild`。如果预训练已完成，只需核验并衔接预测训练。

```bash
python -u train.py --config "$RUN/config.yaml" rebuild \
  2>&1 | tee "$RUN/evidence/train_rebuild.log"
python - <<'PY'
import os, json, hashlib, yaml
from pathlib import Path
r = Path(os.environ["RUN"])
b = json.loads((r/"logs/rebuild/best.json").read_text(encoding="utf-8"))
p = Path(b["path"]).resolve()
assert (r/"logs/rebuild").resolve() in p.parents
assert hashlib.sha256(p.read_bytes()).hexdigest() == b["sha256"]
assert hashlib.sha256((r/"evidence/split.json").read_bytes()).hexdigest()==b["split_sha256"]
assert hashlib.sha256((r/"cache/pred/norm_stats.json").read_bytes()).hexdigest()==b["norm_sha256"]
cfg = yaml.safe_load((r/"config.yaml").read_text(encoding="utf-8"))
cfg["pred"]["pretrained_model_path"] = str(p)
with (r/"pred.yaml").open("x", encoding="utf-8") as f:
    yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
PY
python -u train.py --config "$RUN/pred.yaml" pred \
  2>&1 | tee "$RUN/evidence/train_pred.log"
```

**推荐实验顺序**　所有候选另建运行 ID，使用同一划分、同样本计分口径、相同随机种子及可比较的训练预算。缓存可按指纹只读共享，统计或特征定义变化必须另建缓存。若算力有限，优先完成 A、B、C 的验证与原始匀速对照，明确哪些消融尚未运行。

| 试验 | 相对 A 的变化 | 目的 |
|---|---|---|
| A | 因果特征，RTR+STR，固定任务权重，归一化 L1 | 验证修正后的完整流程 |
| B | 仅 `pred`，从随机初始化开始，无重构权重 | 明确预训练贡献 |
| C | 固定 A 的最佳重构权重，预测损失改为分轴米制，另试近端权重 | 检查首点、短期和横向误差折中 |
| D | 固定其余项，只在训练集增强高动态覆盖 | 验证急刹、切入和低速泛化 |
| E | 修复后逐项恢复运动学约束、DWA，必要时另测 RTR-only、STR-only | 核对原论文模块贡献。STR-only 需明确是否迁移其实际训练过的时间编码器 |
| CV | 同起点世界速度匀速外推，无学习参数 | 每一个验证子集和测试子集都保留此参照 |

**选模**　建议预先约定每个候选按验证集固定规约保存最佳预测权重，例如 3 s 前缀逐坐标 RMSE 最低，同分先取 +0.2 s 欧氏误差 p99 较低，再取 5 s FDE 较低。先在 val 记录总体、正反方向、常规与高动态的首点异常比例和横向指标，再冻结最终选择规则及版本。不能把不同量纲的训练 Total 直接横比。建议复跑多个训练随机种子并完整报告离散度，勿只留表现最好的一次。旧场景三枚种子与网络训练随机种子含义不同。

**中断恢复**　仅在新增 `--resume` 已实现且验证后执行。使用实际中断阶段、该阶段原始配置和同一运行的恢复包，不能拿 `best_state.pt` 假装续训。例如从分步预测阶段恢复使用 `python -u train.py --config "$RUN/pred.yaml" --resume "$RUN/logs/pred/resume_last.pt" pred`。若无完整恢复包，只能明确标记为新实验或权重热启动。不要对正式目录重跑 smoke 或重建统计。

<a id="sec9"></a>

## 9　终评、导出与服务器交付

### 9.1　冻结后终评

- [ ] 在 `RUN/evidence/selection.md` 写清主线、各消融、验证指标、选择理由、所有已查看数据和随机种子。锁定最终候选、对照、统计量和脚本哈希。只对事先冻结的实验矩阵执行一次终评，不根据测试结果回头改权重。若需要继续开发，标记已使用的测试集并准备新的独立验证。
- [ ] 新增 `test` 模式只构造评估所需数据和网络，设置 `model.eval()`、禁用梯度、加载预测纯权重并校验哈希。不得再初始化旧的预训练路径。若使用下列入口，要求在 `train.py` 实现 `--checkpoint` 和 `test`，并在测试结束后执行导出或提供等效独立导出脚本。

```bash
# 仅在已新增 test 与 --checkpoint 后执行。指向最终选中的 RUN 和配置
export EVAL_CFG="$RUN/config.yaml"
BEST="$(python - <<'PY'
import os, json, hashlib
from pathlib import Path
r = Path(os.environ["RUN"])
m = json.loads((r/"logs/pred/best.json").read_text(encoding="utf-8"))
p = Path(m["path"]).resolve()
assert (r/"logs/pred").resolve() in p.parents
assert hashlib.sha256(p.read_bytes()).hexdigest() == m["sha256"]
print(p)
PY
)"
python -u train.py --config "$EVAL_CFG" --checkpoint "$BEST" test \
  2>&1 | tee "$RUN/evidence/test_frozen.log"
```

如果使用分步训练，`EVAL_CFG` 改为实际 `pred.yaml` 或选中阶段的展开配置。终评构造网络时只清除外部预训练和旧测试路径，其他结构参数必须一致。不要让评估覆盖训练期 `best.json`。

### 9.2　同口径指标

- [ ] highD 原生 5 Hz 输出上报告 0.2、1、2、3、4、5 s。每个时域以起点至该时域的全部未来点计分，不含当前锚点。令误差 `e=pred_xy−truth_xy`，形状 `[样本数,H,2]`。合并 RMSE 为 `sqrt(mean(e**2))`，分轴分别计算。ADE 为所有点欧氏距离均值，FDE 为每条轨迹在 H 末点的欧氏距离均值。另报第一点的纵横误差、p50/p95/p99/max、>5 m 和 >10 m 次数及比例。对比同一起点 `p0+v0*t`。
- [ ] 部署口径按 `0.2 / 1 / 1.25 / 3 / 3.05 / 5 s` 另表输出。在线以实测 50 ms 真值为准，highD 若需要 1.25 或 3.05 s 指标，注明 25 Hz 真实轨迹如何插值，并保证只用于计分。不把 5 Hz、50 ms 和末点 RMSE 混成一列。禁止用未来真值挑轨迹。
- [ ] 分层至少含目标运动方向、低速、明显制动、横向运动、接近匀速、邻车数量、历史缺失。分桶阈值在训练或验证阶段确定并记录。提供分母、失败计数、每录制结果、异常样本键和完整输入掩码。高度重叠的窗口不视为独立样本。
- [ ] 验证同样本键下的首点是否出现明显反向跳变。重点输出 `pred[0]−current`、`0.2*velocity`、`truth[0]−current`、最近 15 点的加速度峰值、标准化后量级和 25 点完整轨迹。有限数值也可能物理不合理。保留原始输出，任何滤波、限幅或回退均另列版本和触发率。

### 9.3　给 Windows 的最小模型包

以下为建议的新交付结构。使用新目录，不在包内附原始 highD 全量 CSV、无关训练目录或任意旧模型对象。

```text
export/
  README_zh.md                  环境、推理命令、输入输出示例、已知限制
  pred_state.pt                 验证选中的纯 state_dict，仅张量
  config_resolved.yaml          推理所需的锁定配置，去掉外部旧权重路径
  norm_stats.json               六维统计、顺序、单位、ddof、有效点数、来源
  feature_spec.json             原点、轴向、时域、缺失语义、特征版本、解码约定
  split.json                    录制级划分
  source/                       精确模型定义、预处理、解码和必要依赖清单
  reference_inputs.npz          固定验证样例，原始/标准化输入、掩码、ID、锚点和时刻
  reference_outputs.npz         对应的输出 Z 值、相对米制位置和世界坐标 25 点
  evaluate_reference.py         仅从包加载，逐项对比并返回非零错误码
  metrics/                      验证和终评汇总、分桶、样本数、异常索引
  manifest.json                 数据、源码、版本、运行 ID、选中 epoch、设备与 SHA-256
  SHA256SUMS                    除自身之外全部交付文件的校验值
```

- [ ] 参考样例建议至少 128 窗，覆盖正反方向、无邻车、部分缺测、急变和常规，使用验证集，不用终评标签调试部署。按许可提供最小必要数据。若服务器与 Windows 不能交换原始历史，准备同版本可生成的合成对齐样例与本地复算键，注明尚未覆盖的真实数据对齐。
- [ ] 以推理包独立启动新进程，移开训练工程和原预训练文件的依赖，在 CPU 上从零构造 `PredNet` 并严格载入，`pred.pretrained_model_path=null`。优先在支持的环境使用 `torch.load(...,map_location="cpu",weights_only=True)` 读取经过校验的纯张量。旧 Windows 环境如不支持该参数或所需库，另配隔离推理环境或约定兼容的纯张量格式。不要通过任意整模型反序列化来解决版本差异。
- [ ] 验证批大小 1、2、5、尾批，比较输入和掩码、归一化网络输出、相对米制、世界坐标逐点误差。首版必须跑完整 `PredNet.forward`，优化路径另行验证。原始预测 25 个点均保留。按如下方式生成和复核交付清单，确保 `manifest.json` 本身不递归包含 `SHA256SUMS`。

```bash
cd "$RUN/export"
python -B evaluate_reference.py
find . -type f ! -name SHA256SUMS -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS
sha256sum -c SHA256SUMS
```

保留完整训练记录在服务器 `RUN` 下，原始模型包、恢复包和含敏感路径的日志分别管理。服务器任务结束时返回可定位的导出目录、指纹、实际训练命令、修改文件、最佳轮次、是否真正微调自新预训练、各集合计数、重要误差与未完成项。

<a id="sec10"></a>

## 10　Windows 侧接回冻结 P2

### 10.1　必须在 NEW 副本中改的地方

先在 `EXP/results_cpp` 下建与 `OLD` 同级的新批次。复制所需 Python 源码、`runner/` 必要的二进制和离线测试源码，保留与 `P2` 的相对层级。导入新模型包，创建空 `offline/`。不得复制旧 `manifest.json`、`verified.json`、`runs/`、`cv_control/`、旧模型包、缓存和门禁结果作为新证据。检查并替换硬编码的旧依赖，尤其是以下各处。

| OLD 中的脚本和原位置 | NEW 必须修改与复验的行为 |
|---|---|
| `mgs_model.py:7–60` | 去掉固定六月 `RUN/CHECKPOINT/HASH` 和旧 `candidate_norm_stats`。从模型包解析并校验权重、配置、规范、统计与源码。旧归档读取器按完整模块序列化结构解析，不能直接读取新的纯 state_dict |
| `mgs_model.py:61–132` | 使用训练时准确代码和版本，不再临时注入 `legacy=True` 的旧注意力补丁。先禁用绕过 `PredNet.forward` 的 compact 路径。后续启用优化前验证空槽、部分缺席和批量输出一致 |
| `stream.py:27–75,80–107` | 移除 `shift=.16*v−.5*dimensions`。局部原点用当前目标中心，所有历史位置只减该中心。保留按时间后差分、车系速度转世界系、稳定身份检查。对 highD 正 x 分支将 P2 横向方向取反，位置、速度、加速度一起处理。邻车选择规则与第 4 节同步 |
| `offline/build_inputs.py`、`offline_check.py` | 新验证集参考包替换原 `highd_test.npz`、旧统计和旧归档轨迹。保留旧版复现作为独立对照。禁止要求新模型复现六月权重的预测值或固定的 14,336 个窗口 |
| `offline_pipe.py:7–48` | 删除速度近似原点、旧 `dimensions.npy` 和 `causal_cv_origin.npy` 依赖。替换 `load(True)`。按新参考样例计算训练端与本机输出差，重做真实模型经 C++ 读回的一致性验证 |
| `run_closed.py:10–26,40–61` | 新模型源名、模型版本、`stats_sha`、配置、特征、划分、实现快照、完整门禁文件哈希重新绑定。旧 `load(True)` 和模型预热形状按新合同处理。保留 P2 程序、场景、车模输入和时间轴校验，禁止旧批次被误当作恢复点 |
| `compare_loops.py`、`forecast_errors.py`、`joint_summary.py` | 保留原 P2 联合、同次轨迹匀速误差、独立匀速闭环三种参照，另加旧 MGS 对照。对齐场景、运行、种子、目标 ID、时刻和来源码。原始网络误差不与冷启动或干预输出混算 |
| `audit_delivery.py`、`diagnose_inputs.py`、`sensitivity.py` | 去掉旧批次成功数 25/30、27/30、首点总数 46,152、超限 981、扰动数 1,962 和旧统计文件等结果常量。按实际有效起点动态计算。保留种子一致性、网格、哈希和重复检查。若新批无大误差，输出零计数和适用范围 |
| `control_cv.py` | 仅在需要本批独立 CV 闭环时运行。检查同种子、同初态、同规则和首 3 s 一致性。如闭环反馈导致间距触发时刻改变，记录实际周车差异，不冒充全时段逐点相同，另做同一轨迹回放 |

**坐标示例**　当前 `stream.make_input` 已经将 `f` 中的位置、速度、加速度乘过 `SIGN=[1,−1]`。若沿用该步骤，取 `c=f[-1,i,0]`，每个邻车的 `a[:,0] -= c`，世界原点存 `hist[-1,i,1:3].copy()`。先在 highD 局部系把网络 Z 值反标准化为相对米制，再按 `world = local * SIGN + world_origin` 还原。只能做一次反标准化和一次加原点。手工给定向左、向右、直行、恒加速度样例，检查符号和第一点。

**时间合同**　每次观测保存 61 帧 20 Hz 的实际历史，最早的 1 帧仅为差分服务。满 3 s 后每 50 ms 刷新。零时刻使用当次实测中心，网络给出 +0.2 至 +5.0 s 共 25 个点。P2 缓存为 +0.05 至 +3.05 s 的 61 个未来点，含当前锚点时共 62 个。`p(3.05)=0.75*p(3.0)+0.25*p(3.2)`，`p(1.25)=0.75*p(1.2)+0.25*p(1.4)`。不在 3.0 s 硬截断，不将 5 s 全段压缩成 3.05 s，不把 25 点交给 50 ms 接口直接解释。C++ 时间适配协议不需因本轮重训改变。

### 10.2　先离线放行，再闭环

- [ ] 先运行导出包校验，再测模型。要求同一记录的物理输入、标准化输入、掩码、ID 和锚点一致。FP32 跨端对齐建议世界坐标最大单轴差小于 1 mm。超过时定位到首个不同层次，不能靠放宽容差解决。
- [ ] 重做 `runner/verify.py` 确定性协议测试、错误响应测试和开关两套 90 个场景描述校验。随后用真实模型回放 DN-01、CI-7、S5-mixed，另建议增加 BR-02 和 CO-01。需覆盖完整动态区间，不能只抽前 128 个 25 ms 控制帧。检查每辆车 25 点、P2 的 61 点和 P1 的 51 点，P1 覆盖两种快照年龄 0 / 25 ms。建议独立插值与读回误差小于 `1e-7 m`。
- [ ] 先报告旧失败时刻与整个回放的首点误差及峰值分位数。若出现错轴、整体偏一帧、NaN、用未来实测、哈希不符或测试污染，先修正。若只是模型精度差，保留失败证据并明确风险，在仿真中评估原始版本，不能私加真值、截断或过滤后冒充原始模型。
- [ ] 新门禁记录模型包哈希、P2 与桥接程序哈希、离线对齐报告、测试时间和通过状态。进入 CarSim 时 `RP_MGS_PIPE=1`、`prediction_mode=0`、`scheduled_oracle=false`、`oracle_fill=false`、`input_profile=mgs_pipe_v1`。不启用场景未来填充。冷启动、网络、非有限值回退和其他干预各自计数。
- [ ] Windows 命令在**已适配的 NEW** 内执行。现有 `run_closed.py` 不带参数就会开始或续跑 30 组，只校验用 `--verify`。每条命令检查返回码。以下示例在离线通过后才启动实际 CarSim，需要本机许可和模型文件。

```powershell
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath 'G:\risk\final\experiments\results_cpp\mgs_hd_causal_v1_s42'
function Invoke-MgsCheckedPython {
    python -B @args
    if ($LASTEXITCODE -ne 0) { throw "Python step failed $LASTEXITCODE" }
}
Invoke-MgsCheckedPython runner/verify.py
Invoke-MgsCheckedPython offline_check.py
Invoke-MgsCheckedPython offline_pipe.py
# 先确认以上三步绑定的是本次新模型和新参考，然后才执行下列闭环
Invoke-MgsCheckedPython run_closed.py
Invoke-MgsCheckedPython run_closed.py --verify
Invoke-MgsCheckedPython compare_loops.py
Invoke-MgsCheckedPython forecast_errors.py --complete
```

如需独立 CV 批次，在确认目录和规则后另执行 `python -B control_cv.py --run` 和 `python -B control_cv.py --verify`，然后再做对应三源汇总。只复用旧 CV 结果时须标出来源和配置哈希，不能把复用记录算作新仿真。已改好的 `diagnose_inputs.py`、`joint_summary.py`、`build_view.py`、`audit_delivery.py` 按本次实际交付内容运行。

### 10.3　原种子与验收口径

来源为[冻结主表](../results_cpp/p2_matrix_1216/三章对照主表.csv)。同一场景跨方法按原运行序号配对。使用无符号 32 位或能完整表示种子的整数类型，不能截成有符号 32 位。初始状态、车辆尺寸、速度事件、路面与场景参数以 `P2/runs/<场景>/<序号>/joint_k2/scenario.json` 为准。

| 场景 | 时长 s | run1 / run2 / run3 |
|---|---:|---|
| CI-7 | 15 | 6401 / 6402 / 6403 |
| BR-02 | 20 | 1683151942 / 1666374323 / 1649596704 |
| S1-dense | 25 | 12041 / 12042 / 12043 |
| S5-mixed | 20 | 12161 / 12162 / 12163 |
| CI-01 | 30 | 1787563899 / 1804341518 / 1821119137 |
| CO-01 | 30 | 3270111233 / 3219778376 / 3236555995 |
| LC-01 | 30 | 237006448 / 287339305 / 270561686 |
| DN-01 | 30 | 2953972705 / 2903639848 / 2920417467 |
| BS-01 | 30 | 1979344322 / 1962566703 / 1945789084 |
| CH-01 | 30 | 778101606 / 761323987 / 744546368 |

- [ ] 每个场景报告 3 次结果、平均与最差值，按全部样本和成功子集分列。保留故障停车、提前结束、碰撞、越界、轮胎表外推、求解异常、控制切换及相关时间。额外列最小有向矩形净距及对象、最低 TTC、TET、最小 THW、车速、终速、横向加速度、加加速度、转角、换道和超越完成情况。TTC 沿用原程序的前向筛选和 10 s 上限，TET 沿用低于 2 s 的累计时间。
- [ ] 常规六场景逐种子对照冻结联合、旧 MGS 与匀速，重点核查 CO-01、LC-01、BS-01。完成率正常不能掩盖净距、TTC 或舒适性下降。
- [ ] CI-7 的 15% 目标以第三章单独为分母。冻结原参照约 0.45000 m，原 P2 联合 0.54155 m，原增幅 20.35%。新批先看是否成功、有无碰撞、是否靠故障停车。分开报告全样本描述和可比成功组，不用停车后的大净距宣称达标。若要证明**同一预测输入**下第三章与新联合方法的收益，另开经验证的同源单章试验。当前 `run_closed.py` 仅覆盖联合，不能从这 30 组直接得出同预测源的三章因果结论。
- [ ] BR-02 对照冻结第三章 1.63684 m 与冻结联合 1.58343 m，区分左侧车和原前车最近距离、前向跟车、并排及完成超越。单独给出首次网络接管前后状态。S5 区分误差最大的周车与实际碰撞对象。
- [ ] 计时分别报告推理、服务、通信、规划控制、含重规划的观测到控制时间，列 p50/p95/p99/max、超过 25 ms 和 50 ms 的帧数、并发和硬件。同步等待时间不等于实际车辆上的实时能力。
- [ ] 原 30 组作为开发回归。若需要独立泛化结论，先锁模型和协议，再用未参与开发的新场景或新种子。重复测试旧失败场景不能替代独立证据。

<a id="sec11"></a>

## 11　交付前自查与回报模板

| 症状 | 先查哪里 | 处理 |
|---|---|---|
| `unrecognized arguments: --config` | `Scenario.read_records → main.create_args` | 移除内层命令行解析，按 4.1 显式传 CSV 路径 |
| `invalid device ordinal` 或没有梯度 | 两阶段 device、可见卡、任务位、样本比例 | 核对 GPU 逻辑编号，双任务 1/1，确认有非空批次 |
| 缺 `rebuild/train_loader.pkl` | 缓存路径、目录创建和完成标记 | 只在新缓存根建两阶段目录，检查构建返回码 |
| 预测结果偏移几十米 | 模型实现、掩码、原点、Z-score、输出语义 | 逐层对比参考样例，先停用 compact，检查有无重复加原点或继续用旧偏移 |
| 测试少一批或元数据错位 | Loader 和 `divide_meta_bacthes`、`zip`、B | 两端保留尾批，按样本键核对，按元素累计 |
| 同一权重每次验证不同 | RTR 验证遮挡、eval 状态、随机数 | 固定验证掩码，隔离训练/验证随机数，逐样本找差异 |
| highD 均值好但闭环失败 | 首点、分轴、分桶、前置差分、闭环事件先后 | 先确定是网络原始输出、接口误差还是闭环响应，再单独消融 |
| 旧校验拒绝更好的新结果 | 硬编码旧权重、统计、异常计数、旧 verified | 以本次清单重建一致性校验，保留原始证据和失败样本 |

请将以下模板填写到本次 `RUN/HANDOFF_RESULT.md`。没有执行的项写“未执行”和原因，不要把计划值写为结果。

```text
运行 ID / 日期 / 机器 / GPU / Python / PyTorch
源码版本与补丁路径 / 最终配置 SHA-256 / 环境文件
原数据指纹 / 录制划分 / 三集样本数 / 各类剔除数
原点与时间轴 / 输入特征及单位 / 统计量与哈希 / 掩码版本
无前视、无交集、尾批、往返、梯度、恢复测试结果
重构任务位 / 运动学与 DWA 状态 / 最佳轮次 / 迁移参数核对
预测最佳轮次 / 验证选择规约 / 终评访问记录
各对照的 0.2、1.25、3、3.05、5 s 指标与真值网格
首点 >5 m、>10 m 的分子分母 / 高动态误差与最差样例
模型包路径 / SHA256SUMS / CPU 重载最大偏差
Windows 离线门禁状态 / CarSim 状态 / 失败组和时延
哪些证据可以写入论文 / 尚不能推出什么 / 下一步
```

**完成定义**　服务器端以“从独立代码和原始数据可重建、无测试参与选模、导出包可独立推理并复核”为完成条件。全链路还需 Windows 端同一权重的离线对齐与 CarSim 闭环证据。预测的真实效果由指标决定，即使结果不理想也要交付完整的数据和诊断。

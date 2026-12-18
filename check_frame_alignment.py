"""
诊断脚本：检查 SV 和 TV 的 frame 时间对齐情况
"""
import numpy as np
import sys
sys.path.insert(0, '.')
from config import load_config
from highd.my_highd import Scenario

config = load_config("./config.yaml")

# 读取原始 record（不构建场景，直接从源数据检查）
scenario_builder = Scenario(np.arange(1, 61), config)
records = scenario_builder.read_records()

print("=" * 80)
print("检查原始数据中不同车辆的帧范围")
print("=" * 80)

# 统计每个 record 中所有车辆的帧范围
for rid in [1, 2, 3]:  # 抽样几个 record
    record = records[rid]
    frame_ranges = {}
    for tid, track in record.items():
        frames = track["frame"]
        frame_ranges[tid] = (frames[0], frames[-1], len(frames))

    all_starts = [v[0] for v in frame_ranges.values()]
    all_ends = [v[1] for v in frame_ranges.values()]
    print(f"\nRecord {rid}: {len(record)} vehicles")
    print(f"  Frame range across all vehicles: [{min(all_starts)}, {max(all_ends)}]")
    print(f"  Start frame spread: std={np.std(all_starts):.1f}, min={min(all_starts)}, max={max(all_starts)}")
    print(f"  End frame spread:   std={np.std(all_ends):.1f}, min={min(all_ends)}, max={max(all_ends)}")

    # 检查：不同车辆在同一位置索引的帧号差异
    if len(record) > 1:
        # 取前两个车辆检查
        tids = list(record.keys())[:2]
        f0 = record[tids[0]]["frame"]
        f1 = record[tids[1]]["frame"]
        print(f"  Example: Vehicle {tids[0]} starts at frame {f0[0]}, Vehicle {tids[1]} starts at frame {f1[0]}")
        print(f"           Offset between their frame-0: {abs(f0[0] - f1[0])} frames")

        # 检查是否有车辆同时开始
        same_start = sum(1 for v in frame_ranges.values() if v[0] == min(all_starts))
        same_end = sum(1 for v in frame_ranges.values() if v[1] == max(all_ends))
        print(f"  Vehicles with same start frame: {same_start}/{len(record)}")
        print(f"  Vehicles with same end frame:   {same_end}/{len(record)}")

print("\n" + "=" * 80)
print("检查构建后场景中 SV 和 TV 的实际帧对齐情况")
print("=" * 80)

scenarios = scenario_builder.build_scenarios()

misaligned_scenarios = []
partial_misaligned = []
fully_aligned = 0

for i, s in enumerate(scenarios):
    frames = s["Meta"].get("trackFrame", [])
    if len(frames) <= 1:
        continue  # 只有 TV，没有 SV

    tv_frames = frames[0]
    total_misaligned_steps = 0
    total_sv_steps = 0

    for sv_idx, sv_frames in enumerate(frames[1:], 1):
        min_len = min(len(tv_frames), len(sv_frames))
        # 检查每个时间步的帧号是否一致
        for t in range(min_len):
            if tv_frames[t] != sv_frames[t]:
                total_misaligned_steps += 1
            total_sv_steps += 1

    if total_misaligned_steps > 0:
        if total_misaligned_steps == total_sv_steps:
            misaligned_scenarios.append((i, total_misaligned_steps, total_sv_steps))
        else:
            partial_misaligned.append((i, total_misaligned_steps, total_sv_steps))
    else:
        fully_aligned += 1

print(f"\n总场景数: {len(scenarios)}")
print(f"完全对齐 (所有SV所有时间步帧号与TV一致): {fully_aligned}")
print(f"完全不对齐 (所有SV所有时间步帧号都不匹配): {len(misaligned_scenarios)}")
print(f"部分不对齐 (部分时间步帧号不匹配): {len(partial_misaligned)}")

if misaligned_scenarios:
    print(f"\n❌ 完全不对齐场景示例 (前5个):")
    for idx, mis_steps, tot_steps in misaligned_scenarios[:5]:
        s = scenarios[idx]
        tv_frames = s["Meta"]["trackFrame"][0]
        sv_frames = s["Meta"]["trackFrame"][1] if len(s["Meta"]["trackFrame"]) > 1 else []
        print(f"  Scenario {idx}: TV frames [{tv_frames[0]}..{tv_frames[-1]}], "
              f"SV frames [{sv_frames[0]}..{sv_frames[-1]}], "
              f"mismatch={mis_steps}/{tot_steps}")
        # 显示具体差异
        if len(tv_frames) > 0 and len(sv_frames) > 0:
            print(f"    TV[0]={tv_frames[0]}, SV[0]={sv_frames[0]}, diff={int(tv_frames[0]) - int(sv_frames[0])}")
            print(f"    TV[10]={tv_frames[min(10, len(tv_frames)-1)]}, SV[10]={sv_frames[min(10, len(sv_frames)-1)]}")

if partial_misaligned:
    print(f"\n⚠️ 部分不对齐场景示例 (前5个):")
    for idx, mis_steps, tot_steps in partial_misaligned[:5]:
        s = scenarios[idx]
        tv_frames = s["Meta"]["trackFrame"][0]
        sv_frames = s["Meta"]["trackFrame"][1] if len(s["Meta"]["trackFrame"]) > 1 else []
        print(f"  Scenario {idx}: TV frames [{tv_frames[0]}..{tv_frames[-1]}], "
              f"SV frames [{sv_frames[0]}..{sv_frames[-1]}], "
              f"mismatch={mis_steps}/{tot_steps}")

# 深入分析：对比位置索引 vs 帧号索引的差异
print("\n" + "=" * 80)
print("根因分析：SV 帧选择逻辑")
print("=" * 80)

# 手动模拟 cut_sv_indices 的逻辑对第一个不对齐场景进行分析
if misaligned_scenarios:
    example_idx = misaligned_scenarios[0][0]
    s = scenarios[example_idx]
    tv_frames = s["Meta"]["trackFrame"][0]
    sv_frames_list = s["Meta"]["trackFrame"][1:]

    print(f"\n场景 {example_idx}:")
    print(f"  TV trackID: {s['Meta']['trackID'][0]}")
    print(f"  TV frames: [{tv_frames[0]:.0f}, {tv_frames[1]:.0f}, ..., {tv_frames[-1]:.0f}] (len={len(tv_frames)})")
    for j, sv_fr in enumerate(sv_frames_list):
        print(f"  SV{j+1} trackID: {s['Meta']['trackID'][j+1]}")
        print(f"  SV{j+1} frames: [{sv_fr[0]:.0f}, {sv_fr[1]:.0f}, ..., {sv_fr[-1]:.0f}] (len={len(sv_fr)})")

    print(f"\n  帧偏移量: TV[0]={tv_frames[0]:.0f}, SV[0]={sv_frames_list[0][0]:.0f}")
    print(f"  偏移 = {tv_frames[0] - sv_frames_list[0][0]:.0f} frames = {(tv_frames[0] - sv_frames_list[0][0]) / 25:.2f}s")
    print(f"\n  结论: SV 和 TV 的帧号完全不同，说明它们的时间基准不一致。")
    print(f"  根因: cut_sv_indices 使用 SV 自身轨迹的位置索引(np.arange(Tsv))来选帧，")
    print(f"        而不是根据 TV 的绝对帧号在 SV 轨迹中查找对应帧。")

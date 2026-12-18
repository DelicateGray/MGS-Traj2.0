"""Create and independently verify a portable, validation-referenced highD package."""
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys

import numpy as np
import torch
import yaml

from deployment.highd_io import normalize, relative_xy, resample_50ms
from highd.causal_features import FEATURE_VERSION, REGIONS
from metric.highd import history_groups, sample_keys


SOURCE = Path(__file__).resolve().parent
FILES = (
    'model/__init__.py', 'model/pred_model.py', 'model/utils/__init__.py',
    'model/utils/model_utils.py', 'model/utils/encoder.py', 'model/utils/decoder.py',
    'deployment/__init__.py', 'deployment/highd_io.py',
    'highd/__init__.py', 'highd/causal_features.py',
)
SPEC = {
    'feature_version': FEATURE_VERSION,
    'axes': 'highD world axes, both travel directions, no reflection',
    'origin': 'current center of the target at f, shared by all agents',
    'channels': ['x_m', 'y_m', 'vx_mps', 'vy_mps', 'ax_mps2', 'ay_mps2'],
    'history_ms': list(range(-2800, 1, 200)),
    'acceleration': '(world_velocity(t) - world_velocity(t-200ms)) / 0.2',
    'shape': ['B', 11, 15, 6], 'target_slot': 0,
    'mask': 'True is missing. Zero masked features after Z-score scaling.',
    'neighbors': dict(regions=REGIONS, window_ms=[-2800, 0],
                      min_frames_at_25hz=25, min_frames_at_20hz=20,
                      order='region, -frequency, latest common absolute dx, ID. Keep first 10 unique'),
    'output': 'direct relative positions, world_xy = z_xy*pos_std + pos_mean + origin',
    'future_ms': list(range(200, 5001, 200)),
    'p2': 'linear interpolation anchored at current center, 61 points at +50...3050ms',
}
README = """# highD 单模态推理包

使用具备 PyTorch、NumPy 和 PyYAML 的 Python 环境。导出环境版本见 manifest.json。
在本目录运行 `python -I -B evaluate_reference.py`。程序先核对 SHA256SUMS，
再用 CPU 严格加载纯参数，对比批大小 1、2、5 及尾批。输出各项最大绝对差，
米制坐标要求小于 0.001 m。cpu_replay.json 是导出主机的自检结果。

1. 输入与输出规格见 feature_spec.json。验证样例中的 keys 依次为录制、车号和当前帧，
   slot_ids 的空槽为 0。raw 已平移到当前目标中心，含 15 个时刻的六维物理量。
   mask 为 True 的位置缺测。每次加速度差分需要更早的 0.2 s 速度。
2. source/highd/causal_features.py 提供 25 Hz highD 历史构建。
   调用 source/deployment/highd_io.py 的 normalize 后将输入和掩码传给 PredNet。
   示例代码见 evaluate_reference.py。relative_xy 解码为 25 个相对米制位置。
   调用 resample_50ms(local, 200)[:, :61] 后加当前中心得到 P2 缓存。
3. metrics 中 summary.json 分开报告 5 Hz 和 50 ms 前缀。RMSE 按坐标合并，
   FDE 只取末点。50 ms 真值由 25 Hz 实测轨迹线性插值获得。anomalies.csv
   包含首点误差超过 5 m 或纵向反向的样本，包含匀速对照超过 5 m 的样本。

仅用于获准的本地复验。验证样例不含未来真值。Windows 仍需验证在线 20 Hz 历史、
坐标转换（对 P2 正向分支同时转换横向位置、速度和加速度）、C++ 读回及闭环。
本包 CPU 自检只检验推理实现一致性。
"""


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')


def _checksums(out):
    sums = out/'SHA256SUMS'
    files = sorted(file for file in out.rglob('*') if file.is_file() and file != sums)
    sums.write_text(''.join(f'{_sha(f)}  {f.relative_to(out).as_posix()}\n' for f in files),
                    encoding='utf-8')


def _references(cache, out, stats, traj, mask, metas, pred_z):
    """Choose by observed validation conditions only. No performance-based selection."""
    keys = sample_keys(metas)
    raw = np.load(cache/'pred/val_history.npy', mmap_mode='r', allow_pickle=False)
    if raw.shape != (len(keys), 11, 15, 6):
        raise ValueError('Validation history shape does not match metadata')
    missing = np.asarray(mask)[:, :, :15]
    groups = history_groups(raw[:, 0], missing, keys)
    priority = ('positive_x', 'negative_x', 'no_neighbors', 'partial_history', 'high_dynamic',
                'braking', 'low_speed', 'near_cv', 'regular')
    picks = [int(np.argmax(groups[k])) for k in priority if groups[k].any()]
    picks.extend(np.linspace(0, len(keys)-1, min(len(keys), 128), dtype=int).tolist())
    picks.extend(range(len(keys)))
    rows = list(dict.fromkeys(picks))[:128]
    slots = np.zeros((len(rows), 11), dtype=np.int64)
    for i, row in enumerate(rows):
        neighbors = metas[row]['neighbor_ids']
        slots[i, 0] = keys[row, 1]
        slots[i, 1:len(neighbors)+1] = neighbors
    centers = np.asarray([metas[r]['centerPoint'] for r in rows], dtype=np.float64)
    normalized = np.asarray(traj)[rows, :, :15]
    np.testing.assert_allclose(normalize(raw[rows], missing[rows], stats), normalized,
                               atol=1e-6, rtol=1e-6)
    np.savez(out/'reference_inputs.npz', keys=keys[rows], center=centers, slot_ids=slots,
             raw=raw[rows], normalized=normalized, mask=missing[rows],
             history_frames=keys[rows, 2, None]+np.arange(-70, 1, 5))
    z = np.asarray(pred_z)[rows]
    local = relative_xy(z, stats)
    np.savez(out/'reference_outputs.npz', keys=keys[rows], z=z, relative=local,
             world=local+centers[:, None], p2_world=resample_50ms(local, 200)[:, :61]+centers[:, None],
             future_frames=keys[rows, 2, None]+np.arange(5, 126, 5))
    return {name: int(groups[name][rows].sum()) for name in priority}


def export_package(cfg, checkpoint, best, stats, traj, mask, metas, pred_z, metrics_dirs, out_dir):
    """Export selected weights and validation inputs only, then run an isolated CPU check."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    common = cfg['common']
    cache = Path(common['data_dir'])
    if common['feature_version'] != FEATURE_VERSION:
        raise ValueError("Incompatible highD feature version")
    for source, target, field in (
        (Path(checkpoint), 'pred_state.pt', 'sha256'),
        (Path(common['split_file']), 'split.json', 'split_sha256'),
        (cache/'pred/norm_stats.json', 'norm_stats.json', 'norm_sha256'),
    ):
        shutil.copyfile(source, out/target)
        if _sha(out/target) != best[field]:
            raise ValueError(f"SHA256 mismatch for {target}")
    split = json.loads((out/'split.json').read_text(encoding='utf-8'))
    if any(int(m['recordID']) not in split['val'] for m in metas):
        raise ValueError("Only validation samples can be exported as references")
    if stats != json.loads((out/'norm_stats.json').read_text(encoding='utf-8')):
        raise ValueError("Statistics differ from frozen norm_stats.json")

    for name in FILES:
        target = out/'source'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(SOURCE/name, target)
    shutil.copyfile(SOURCE/'deployment/evaluate_reference.py', out/'evaluate_reference.py')
    paths = {'raw_data_dir', 'data_dir', 'log_dir', 'split_file'}
    infer = dict(common={k: v for k, v in common.items() if k not in paths},
                 pred=dict(cfg['pred'], pretrained_model_path=None, test_model_path=None, device_str='cpu'))
    (out/'config_resolved.yaml').write_text(yaml.safe_dump(infer, sort_keys=False), encoding='utf-8')
    _json(out/'feature_spec.json', SPEC)
    (out/'README_zh.md').write_text(README, encoding='utf-8')
    (out/'source/requirements.txt').write_text('torch>=2.0\nnumpy>=1.24\nPyYAML>=6\n', encoding='utf-8')
    for split_name, folder in metrics_dirs.items():
        destination = out/'metrics'/split_name
        destination.mkdir(parents=True)
        for name in ('summary.json', 'anomalies.csv'):
            shutil.copyfile(Path(folder)/name, destination/name)

    coverage = _references(cache, out, stats, traj, mask, metas, pred_z)
    fields = ('epoch', 'val_metric', 'metric_name', 'sha256', 'source_sha256',
              'split_sha256', 'norm_sha256', 'config_sha256', 'cache_sha256')
    manifest = dict(run_id=Path(common['log_dir']).parent.name, seed=common['seed'],
                    feature_version=FEATURE_VERSION, python=platform.python_version(),
                    torch=torch.__version__, numpy=np.__version__, yaml=yaml.__version__,
                    device=cfg['pred']['device_str'], validation_reference_counts=coverage,
                    selected={k: best[k] for k in fields if k in best})
    _json(out/'manifest.json', manifest)
    _checksums(out)
    proc = subprocess.run([sys.executable, '-I', '-B', 'evaluate_reference.py'],
                          cwd=out, text=True, capture_output=True)
    if proc.returncode:
        raise RuntimeError(f'Independent CPU replay failed in {out}\n{proc.stderr}')
    report = json.loads(proc.stdout)
    _json(out/'cpu_replay.json', report)
    _checksums(out)
    print(f'CPU replay: {proc.stdout.strip()}')
    return report

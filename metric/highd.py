"""Single-mode highD metrics in metres. No filtering or trajectory selection."""
import csv
import json
from pathlib import Path

import numpy as np

from deployment.highd_io import parameters, relative_xy, resample_50ms

NATIVE = (0.2, 1, 2, 3, 4, 5)
GRID = (0.2, 1, 1.25, 3, 3.05, 5)
THRESHOLDS = dict(low_speed=10., longitudinal=1.5, lateral=0.5,
                  lateral_speed=0.5, near_cv=0.25)


def history_groups(history, mask, keys):
    """Predefined, overlapping diagnostic groups, based only on measured history."""
    t = THRESHOLDS
    vx = history[:, -1, 2]
    ax, ay = history[:, :, 4], history[:, :, 5]
    lateral = ((np.abs(history[:, :, 3]).max(axis=1) >= t['lateral_speed']) |
               (np.abs(ay).max(axis=1) >= t['lateral']))
    dynamic = lateral | (np.abs(ax).max(axis=1) >= t['longitudinal'])
    observed = (~mask[:, 1:, :15]).sum(axis=2)
    n = (observed > 0).sum(axis=1)
    partial = ((observed > 0) & (observed < 15)).any(axis=1)
    groups = {
        'positive_x': vx > 0, 'negative_x': vx < 0, 'stationary_x': vx == 0,
        'low_speed': np.linalg.norm(history[:, -1, 2:4], axis=1) < t['low_speed'],
        'braking': (np.sign(vx[:, None]) * ax).min(axis=1) <= -t['longitudinal'],
        'lateral': lateral, 'high_dynamic': dynamic, 'regular': ~dynamic,
        'near_cv': np.hypot(ax, ay).max(axis=1) <= t['near_cv'],
        'no_neighbors': n == 0, 'neighbors_1_3': (n > 0) & (n <= 3),
        'neighbors_4_10': n >= 4, 'partial_history': partial, 'no_partial_history': ~partial,
    }
    for record in np.unique(keys[:, 0]):
        groups[f'record_{record:02d}'] = keys[:, 0] == record
    return groups


def sample_keys(metas):
    keys = np.asarray([(m['recordID'], m['trackID'], m['f']) for m in metas], dtype=np.int64)
    if not len(keys) or len(np.unique(keys, axis=0)) != len(keys):
        raise ValueError("Empty or duplicate sample keys")
    return keys


def _prefix(err, seconds, hz):
    # Keep per-window sufficient statistics for all overlapping groups.
    horizon = np.rint(np.asarray(seconds)*hz).astype(int)
    distance = np.hypot(err[..., 0], err[..., 1])
    mse = np.cumsum(err**2, axis=1)[:, horizon-1] / horizon[:, None]
    ade = np.cumsum(distance, axis=1)[:, horizon-1] / horizon
    return np.dstack((mse, ade, distance[:, horizon-1]))


def _table(samples, seconds):
    return {str(t): dict(rmse=float(np.sqrt((x+y)*0.5)), rmse_x=float(np.sqrt(x)),
                         rmse_y=float(np.sqrt(y)), ade=float(ade), fde=float(fde))
            for t, (x, y, ade, fde) in zip(seconds, samples.mean(axis=0))}


def _summaries(pred, truth, grid_pred, grid_truth, velocity, groups):
    err = pred - truth
    native = _prefix(err, NATIVE, 5)
    grid = _prefix(grid_pred - grid_truth, GRID, 20)
    dist = np.linalg.norm(err[:, 0], axis=1)
    reverse = (pred[:, 0, 0]*velocity[:, 0]) < 0

    def summary(idx):
        d = dist[idx]
        first = {f'p{q}': float(value) for q, value in zip((50, 95, 99), np.percentile(d, (50, 95, 99)))}
        first['max'] = float(d.max())
        first['bias_xy'] = err[idx, 0].mean(axis=0).tolist()
        first['mae_xy'] = np.abs(err[idx, 0]).mean(axis=0).tolist()
        for name, flags in [('gt5', d > 5.), ('gt10', d > 10.), ('reverse', reverse[idx])]:
            first[name+'_count'] = int(flags.sum())
            first[name+'_rate'] = float(flags.mean())
        return {'native_5hz': _table(native[idx], NATIVE),
                'grid_50ms': _table(grid[idx], GRID), 'first': first}

    return summary(slice(None)), {k: summary(v) for k, v in groups.items() if v.any()}, dist, reverse


def _save(out, result, keys, anchors, mask, pred_z, pred, truth, cv, grid_pred,
          grid_truth, history, target_z, dist, reverse, cv_dist):
    out.mkdir(parents=True, exist_ok=True)
    peak_acc = np.abs(history[:, :, 4:6]).max(axis=1)
    peak_z = np.abs(target_z).max(axis=1)
    np.savez(out/'windows.npz', keys=keys, center=anchors, mask=mask,
             native_ms=np.arange(200, 5001, 200), grid_ms=np.arange(50, 5001, 50),
             pred_z=pred_z, pred_world=pred+anchors[:, None], truth_world=truth+anchors[:, None],
             cv_world=cv+anchors[:, None], p2_world=grid_pred[:, :61]+anchors[:, None],
             truth_50ms_world=grid_truth+anchors[:, None], history=history,
             peak_abs_acc=peak_acc, peak_abs_z=peak_z, reverse=reverse, first_error=dist,
             cv_first_error=cv_dist)
    with (out/'anomalies.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['recordID', 'trackID', 'f', 'error_m', 'cv_error_m', 'reverse_x',
                         'pred_dx', 'pred_dy', 'cv_dx', 'cv_dy', 'truth_dx', 'truth_dy',
                         'peak_abs_ax', 'peak_abs_ay', 'peak_abs_z'])
        for i in np.flatnonzero((dist > 5.) | reverse | (cv_dist > 5.)):
            writer.writerow([*keys[i], dist[i], cv_dist[i], int(reverse[i]), *pred[i, 0],
                             *cv[i, 0], *truth[i, 0], *peak_acc[i], peak_z[i].max()])
    (out/'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')


def evaluate(pred_z, traj, mask, metas, stats, future, out_dir=None):
    """Score every sample in cache order. 25 Hz future centers are for scoring only."""
    pred_z, traj, mask, future = map(np.asarray, (pred_z, traj, mask, future))
    keys = sample_keys(metas)
    n = len(keys)
    anchors = np.asarray([m['centerPoint'] for m in metas], dtype=np.float64)
    if (pred_z.shape != (n, 25, 2) or traj.shape != (n, 11, 40, 6)
            or mask.shape != traj.shape[:-1] or mask.dtype != bool or mask[:, 0].any()
            or future.shape != (n, 125, 2) or anchors.shape != (n, 2)):
        raise ValueError("highD evaluation counts, shapes or target masks do not match")
    for name, values in [('prediction', pred_z), ('trajectory', traj), ('truth', future), ('center', anchors)]:
        bad = ~np.isfinite(values).reshape(n, -1).all(axis=1)
        if bad.any():
            raise ValueError(f"Non-finite {name} for {keys[bad][0].tolist()}")
    mean, std = parameters(stats)
    target_z = traj[:, 0, :15]
    # Match the FP32 training sampler exactly at inclusive bucket thresholds.
    history = target_z.astype(np.float32, copy=False)*std + mean
    velocity = history[:, -1, 2:4].astype(np.float64)
    pred = relative_xy(pred_z, stats)
    truth = future[:, 4::5].astype(np.float64)
    if not np.allclose(relative_xy(traj[:, 0, 15:, :2], stats), truth, rtol=0, atol=.001):
        raise ValueError("25 Hz ground truth does not agree with cached 5 Hz targets")
    cv = velocity[:, None] * (np.arange(1, 26)/5.)[:, None]
    grid_truth = resample_50ms(future, 40)
    grid_pred = resample_50ms(pred, 200)
    groups = history_groups(history, mask, keys)
    model, sub_m, dist, reverse = _summaries(pred, truth, grid_pred, grid_truth, velocity, groups)
    baseline, sub_cv, cv_dist, _ = _summaries(cv, truth, resample_50ms(cv, 200), grid_truth, velocity, groups)
    result = {
        'count': n, 'failures': 0, 'model': model, 'cv': baseline,
        'rmse_3s': model['native_5hz']['3']['rmse'], 'p99_02s': model['first']['p99'],
        'fde_5s': model['native_5hz']['5']['fde'], 'thresholds_si': THRESHOLDS,
        'protocol': ('Metres, prefix excluding t=0, RMSE per coordinate. 50 ms interpolation '
                     'starts at measured t=0 and uses 25 Hz truth and 5 Hz model positions. '
                     'Reverse means predicted dx * current vx < 0. Groups overlap. '
                     'Any non-finite result aborts evaluation.'),
        'groups': {name: dict(count=int(g.sum()), model=sub_m.get(name), cv=sub_cv.get(name))
                   for name, g in groups.items()},
    }
    if out_dir is not None:
        _save(Path(out_dir), result, keys, anchors, mask, pred_z, pred, truth, cv, grid_pred,
              grid_truth, history, target_z, dist, reverse, cv_dist)
    return result

"""Synthetic highD metric and isolated CPU delivery checks. No data or training needed."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch
import yaml


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def synthetic(n=3):
    stats = dict(pos_mean=[1., 2.], pos_std=[2., 1.], vel_mean=[1., 2.],
                 vel_std=[2., 1.], acc_mean=[1., 1.], acc_std=[1., 1.])
    metas = [
        dict(recordID=2 if i % 2 else 5, trackID=i+1, f=76, centerPoint=[100., 30.],
             neighbor_ids=[99] if i == 1 else []) for i in range(n)
    ]
    mask = torch.ones(n, 11, 40, dtype=torch.bool)
    mask[:, 0, :] = False
    mask[1, 1, 5:15] = False
    raw = np.zeros((n, 11, 15, 6), dtype=np.float32)
    speed = np.resize([5, -10, 15], n)
    raw[:, 0, :, 2] = speed[:, None]
    raw[:, 0, :, 0] = speed[:, None] * np.arange(-14, 1) / 5
    raw[1, 0, 3, 4] = 2.  # negative travel direction, so braking
    traj = torch.zeros(n, 11, 40, 6)
    traj[:, :, :15] = torch.from_numpy((raw - [1, 2, 1, 2, 1, 1]) / [2, 1, 2, 1, 1, 1])
    future = np.zeros((n, 125, 2), np.float64)
    future[..., 0] = speed[:, None] * np.arange(1, 126) / 25
    traj[:, 0, 15:, :2] = torch.from_numpy((future[:, 4::5] - [1, 2]) / [2, 1])
    traj[mask] = 0
    return traj, mask, metas, stats, future, raw


class TestHighDDeploy(unittest.TestCase):
    def test_tail_statistics_meter_inverse_and_bucket_counts(self):
        from metric.highd import evaluate
        traj, mask, metas, stats, future, _ = synthetic()
        pred = traj[:, 0, 15:, :2].clone()
        pred[-1, 0, 0] -= 6.  # -12 m, last sample is the tail of B=2
        pred[-1, -1, 1] += 3.
        prior = traj.clone()
        with tempfile.TemporaryDirectory() as d:
            result = evaluate(pred, traj, mask, metas, stats, future, Path(d))
            self.assertEqual(result, json.loads((Path(d) / 'summary.json').read_text()))
            with np.load(Path(d) / 'windows.npz', allow_pickle=False) as w:
                np.testing.assert_array_equal(w['keys'][-1], [5, 3, 76])
                np.testing.assert_allclose(w['pred_world'][-1, 0], [91., 30.])
                np.testing.assert_array_equal(w['mask'], mask.numpy())
                self.assertEqual(w['p2_world'].shape, (3, 61, 2))
            self.assertIn('5,3,76', (Path(d) / 'anomalies.csv').read_text())
        self.assertTrue(torch.equal(traj, prior))
        self.assertAlmostEqual(result['rmse_3s'], (144/(3*15*2))**0.5)
        self.assertAlmostEqual(result['p99_02s'], np.percentile([0, 0, 12], 99))
        self.assertAlmostEqual(result['fde_5s'], 1.)
        self.assertAlmostEqual(result['model']['native_5hz']['5']['ade'], 15/75)
        self.assertAlmostEqual(result['cv']['native_5hz']['5']['rmse'], 0.)
        self.assertEqual(result['model']['first']['gt10_count'], 1)
        self.assertEqual(result['model']['first']['reverse_count'], 1)
        for key, count in [('braking', 1), ('partial_history', 1), ('negative_x', 1),
                           ('low_speed', 1), ('no_neighbors', 2), ('record_05', 2)]:
            self.assertEqual(result['groups'][key]['count'], count)

    def test_buckets_match_float32_training_at_threshold(self):
        from metric.highd import evaluate
        from model.utils.trainer_utils import sampling_weights
        traj, mask, metas, stats, future, _ = synthetic()
        stats["vel_mean"][1], stats["vel_std"][1] = .007, .1
        traj[0, 0, 0, 3] = 4.93  # FP32 de-normalization yields exactly 0.5 m/s
        _, counts = sampling_weights(traj, stats, 2)
        result = evaluate(traj[:, 0, 15:, :2], traj, mask, metas, stats, future)
        self.assertEqual(result["groups"]["high_dynamic"]["count"], counts["high_dynamic"])

    def test_anchor_interpolation_and_25hz_truth(self):
        from deployment.highd_io import resample_50ms
        from metric.highd import evaluate
        native = np.arange(1, 26, dtype=float)[None, :, None].repeat(2, axis=2)**2
        interpolated = resample_50ms(native, 200)
        self.assertEqual(interpolated.shape, (1, 100, 2))
        for i, value in [(0, .25), (3, 1), (24, .75*36+.25*49), (60, .75*225+.25*256), (99, 625)]:
            self.assertEqual(interpolated[0, i, 0], value)
        traj, mask, metas, stats, future, _ = synthetic()
        future[:, 0, 0] += 4.  # x at 40 ms contributes 3 m to 50 ms only
        result = evaluate(traj[:, 0, 15:, :2], traj, mask, metas, stats, future)
        self.assertAlmostEqual(result['rmse_3s'], 0.)
        self.assertAlmostEqual(result['model']['grid_50ms']['1.25']['rmse'], (9/(25*2))**0.5)
        self.assertAlmostEqual(result['cv']['grid_50ms']['3.05']['rmse'], (9/(61*2))**0.5)

    def test_reject_misalignment_missing_labels_and_nonfinite(self):
        from metric.highd import evaluate
        traj, mask, metas, stats, future, _ = synthetic()
        pred = traj[:, 0, 15:, :2].clone()
        for metadata in (metas[:-1], [metas[0]]*3):
            with self.assertRaises(ValueError):
                evaluate(pred, traj, mask, metadata, stats, future)
        with self.assertRaises(ValueError):
            evaluate(pred, traj, mask, metas, stats, future[::-1])
        mask[0, 0, -1] = True
        with self.assertRaises(ValueError):
            evaluate(pred, traj, mask, metas, stats, future)
        mask[0, 0, -1] = False
        pred[0, 0, 0] = torch.nan
        with self.assertRaises(ValueError):
            evaluate(pred, traj, mask, metas, stats, future)

    def test_export_strict_cpu_replay_no_training_tree(self):
        from highd_export import export_package
        from model.pred_model import PredNet
        from metric.highd import evaluate
        traj, mask, metas, stats, future, raw = synthetic(129)
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            data = folder / 'cache' / 'pred'
            data.mkdir(parents=True)
            np.save(data / 'val_history.npy', raw)
            norm = data / 'norm_stats.json'
            norm.write_text(json.dumps(stats))
            split = folder / 'split.json'
            split.write_text(json.dumps({'val': [2, 5], 'test': [3], 'train': [1]}))
            cfg = yaml.safe_load((Path(__file__).parents[1] / 'config_hd.yaml').read_text())
            cfg['common'].update(De=16, head_num=4, socialnet_depth=1, stnet_depth=1,
                                 feature_version='hd_center_fd_v1', seed=42,
                                 raw_data_dir=str(folder), data_dir=str(data.parent),
                                 split_file=str(split), log_dir=str(folder/'logs'))
            cfg['pred'].update(pretrained_model_path=None, multi_modal=False, device_str='cpu')
            model = PredNet(cfg).eval()
            with torch.inference_mode():
                pred = model(traj[:, :, :15], mask[:, :, :15])
            checkpoint = folder / 'best_state.pt'
            torch.save(model.state_dict(), checkpoint)
            best = dict(sha256=sha(checkpoint), norm_sha256=sha(norm), split_sha256=sha(split), epoch=3)
            out = folder / 'package'
            evaluate(pred, traj, mask, metas, stats, future, folder/'val')
            cfg['pred']['pretrained_model_path'] = str(folder/'not_used.pt')
            export_package(cfg, checkpoint, best, stats, traj, mask, metas, pred, {'val': folder/'val'}, out)
            self.assertNotIn(str(folder), (out / 'config_resolved.yaml').read_text())
            self.assertFalse(list(out.rglob('windows.npz')))
            with np.load(out / 'reference_inputs.npz') as ref:
                self.assertEqual(len(ref['keys']), 128)
                self.assertEqual(ref['raw'].shape, (128, 11, 15, 6))
            with self.assertRaises(FileExistsError):
                export_package(cfg, checkpoint, best, stats, traj, mask, metas, pred, {}, out)
            (out/'pred_state.pt').write_bytes(b'altered')
            completed = subprocess.run([sys.executable, '-I', '-B', 'evaluate_reference.py'],
                                       cwd=out, capture_output=True, text=True)
            self.assertNotEqual(completed.returncode, 0)
            self.assertIn('SHA256', completed.stderr)


if __name__ == '__main__':
    unittest.main()

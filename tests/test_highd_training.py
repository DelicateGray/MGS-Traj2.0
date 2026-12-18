"""CPU-only checks for the highD entry points. Never read the real training set."""
import copy
import tempfile
import unittest
from pathlib import Path

import torch
import yaml

from config import load_config


class ConfigTest(unittest.TestCase):
    def test_safe_default_and_smoke(self):
        c = load_config()
        self.assertEqual(c["common"]["Th"], 15)
        self.assertEqual(c["common"]["feature_version"], "hd_center_fd_v1")
        self.assertFalse(c["pred"]["run_test_after_train"])
        self.assertIsNone(c["pred"]["pretrained_model_path"])
        self.assertEqual(c["rebuild"]["task"], {"RTR": 1, "STR": 1})
        smoke = load_config(smoke=True)
        for key in ("log_dir", "data_dir", "split_file"):
            self.assertIn("smoke", Path(smoke["common"][key]).parts)
            self.assertNotEqual(smoke["common"][key], c["common"][key])
        self.assertEqual(smoke["common"]["B"], 16)
        self.assertEqual(smoke["rebuild"]["epochs"], 2)
        self.assertEqual(smoke["pred"]["warmup_epochs"], 0)

    def test_reject_unsupported_options(self):
        c = load_config()
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "bad.yaml"
            for group, field, bad in [
                ("pred", "multi_modal", True), ("common", "Th", 14),
                ("rebuild", "pretrained_model_path", "old.pth"),
                ("rebuild", "dwa", 1), ("pred", "sample_ratio", 0.25),
                ("pred", "run_test_after_train", True), ("pred", "loss_mode", "undefined"),
                ("common", "data_dir", "/data/wyf/highD/pred"),
            ]:
                with self.subTest(field=field):
                    changed = copy.deepcopy(c)
                    changed[group][field] = bad
                    p.write_text(yaml.safe_dump(changed))
                    with self.assertRaises(ValueError):
                        load_config(p)


class TrainingContractTest(unittest.TestCase):
    def test_inverse_requires_stats_and_is_non_mutating(self):
        from model.utils.trainer_utils import CoordinateInverse
        z = torch.tensor([[[1., 2.]]])
        meta = {"norm_method": "zscore", "centerPoint": [4., 5.], "axisRange": [0, 1, 0, 1]}
        inverse = CoordinateInverse([z], [meta], torch.tensor([0]))
        with self.assertRaises(ValueError):
            inverse.batch_inverse()
        meta["norm_stats"] = {"pos_std": [2., 3.], "pos_mean": [0., 1.]}
        out, = inverse.batch_inverse()
        self.assertEqual(out.tolist(), [[[6., 12.]]])
        self.assertEqual(z.tolist(), [[[1., 2.]]])

    def test_counts_and_physical_loss(self):
        from model.utils.trainer_utils import prediction_loss, EpochTotals
        pred = torch.zeros(1, 25, 2)
        target = pred.clone()
        pred[:, 5, 0] = 1.
        settings = load_config()["pred"]
        z = prediction_loss(pred, target, settings, [2., 3.])
        self.assertAlmostEqual(z.item(), 1/50)
        settings.update(loss_mode="meter_l1", near_weight=1.)
        # Near-term loss uses (0.2, 1.25, 3.05) s. At 1.25 s, 0.75*2 m.
        meters = prediction_loss(pred, target, settings, [2., 3.])
        self.assertAlmostEqual(meters.item(), 2/50 + 1.5/6)
        totals = EpochTotals()
        totals.update({"RTR": (1., 2), "STR": (2., 3)})
        totals.update({"RTR": (7., 1), "STR": (6., 1)})
        self.assertEqual(totals.means(), {"RTR": 3., "STR": 3., "Total": 6.})

    def test_resume_rng(self):
        import numpy as np
        import random
        from model.highd_runtime import snapshot_rng, restore_rng, save_pt, read_pt
        g = torch.Generator().manual_seed(7)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "state.pt"
            save_pt(path, snapshot_rng(g))
            def draw():
                return (torch.randperm(9, generator=g).tolist(), torch.rand(3).tolist(),
                        random.random(), np.random.random())
            expected = draw()
            restore_rng(read_pt(path), g)
            self.assertEqual(draw(), expected)

    def test_strict_entry(self):
        import train
        from contextlib import redirect_stderr
        import io
        for args in (["test"], ["all", "--checkpoint", "old.pt"],
                     ["test", "--checkpoint", "x", "--resume", "y"],
                     ["rebuild", "--pretrained", "old.pt"]):
            with self.subTest(args=args), self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                train.parse_args(args)

    def test_dynamics_depend_on_train_history_only(self):
        from model.utils.trainer_utils import sampling_weights
        stats = dict(vel_mean=[0., 0.], vel_std=[1., 1.], acc_mean=[0., 0.], acc_std=[1., 1.])
        traj = torch.zeros(4, 11, 40, 6)
        traj[:, 0, :15, 2] = 25.
        traj[1, 0, 0, 4] = 2.
        traj[2, 0, 9, 3] = 1.
        traj[3, 0, :15, 2] = 2.
        traj[0, 0, 15:, :] = 100.
        weight, audit = sampling_weights(traj, stats, 3.)
        self.assertEqual(weight.tolist(), [1., 3., 3., 3.])
        self.assertEqual(audit["low_speed"], 1)
        self.assertEqual(audit["high_dynamic"], 2)


class SyntheticPipelineTest(unittest.TestCase):
    """Tiny deterministic tensors in a temporary folder, with no test data files."""
    def setUp(self):
        import json
        import pickle
        import numpy as np
        from highd.my_highd import _source_hash, sha256
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        folder = Path(self.tmp.name)
        c = self.cfg = load_config()
        for stage in ("rebuild", "pred"):
            c[stage].update(device_str="cpu", epochs=2, warmup_epochs=0)
        root = folder/"cache"
        split = folder/"split.json"
        split.write_text(json.dumps(dict(val=[2,5,9,23,56,59], test=[3,6,10,24,57,60],
                                          train=sorted(set(range(1,61))-{2,5,9,23,56,59,3,6,10,24,57,60}))))
        raw = folder/"raw_sha256.json"
        raw.write_text("{}")
        c["common"].update(data_dir=str(root), log_dir=str(folder/"logs"), B=2, De=8, head_num=2,
                           split_file=str(split), stnet_depth=2, socialnet_depth=2)
        (root/"pred").mkdir(parents=True)
        (root/"rebuild").mkdir()
        version = dict(split_sha256=sha256(split), raw_sha256=sha256(raw), source_sha256=_source_hash(),
                       feature_version=c["common"]["feature_version"], smoke=False, window_stride_frames=200)
        stats = dict(version, norm_method="zscore", ddof=0, feature_order=["x","y","vx","vy","ax","ay"],
                     sample_count=3, valid_points=45, fit="valid train history only", pos_mean=[0., 0.],
                     vel_mean=[0., 0.], acc_mean=[0., 0.], pos_std=[2., 1.], vel_std=[1., 1.], acc_std=[1., 1.])
        norm = root/"pred/norm_stats.json"
        norm.write_text(json.dumps(stats))
        for rid, part in enumerate(("train", "val"), 1):
            x = torch.zeros(3, 11, 40, 6)
            x[:, 0] = torch.randn(3, 40, 6, generator=torch.Generator().manual_seed(rid))
            x[:, 0, 14, :2] = 0
            x[:, 0, 15:, 2:] = 0
            mask = torch.ones(3, 11, 40, dtype=torch.bool)
            mask[:, 0] = False
            meta = [dict(recordID=rid, trackID=i+1, f=76, centerPoint=[2., 4.], neighbor_ids=[],
                         norm_stats=stats, feature_version=version["feature_version"]) for i in range(3)]
            if part == "val":
                future = x[:, 0, 15:, :2].numpy().repeat(5, axis=1) * [2., 1.]
                np.save(root/"pred/val_future.npy", future)
                np.save(root/"pred/val_history.npy", x[:, :, :15].numpy() * [2,1,1,1,1,1])
            for stage, steps in (("pred", 40), ("rebuild", 15)):
                dataset = torch.utils.data.TensorDataset(x[:,:,:steps].contiguous(),mask[:,:,:steps].contiguous())
                (root/stage/f"{part}_loader.pkl").write_bytes(pickle.dumps(dataset))
                (root/stage/f"{part}_meta.pkl").write_bytes(pickle.dumps(meta))
        files = {str(p.relative_to(root)):sha256(p) for p in root.rglob("*") if p.is_file()}
        files["pred/test_loader.pkl"] = "never-read"
        self.manifest = root/"cache_manifest.json"
        self.manifest.write_text(json.dumps(dict(version, format="highd_tensor_dataset_v1", files=files,
                                                 norm_sha256=sha256(norm), counts=dict(train=3,val=3,test=1))))

    def test_synthetic_updates_validation_tail_and_resume(self):
        from model.rebuild_trainer import RebuildTrainer
        from model.pred_trainer import PredTrainer
        from model.highd_runtime import read_pt
        for trainer in (RebuildTrainer, PredTrainer):
            with self.subTest(stage=trainer.stage):
                run = trainer(self.cfg)
                run.prepare()
                first = run.step_epoch(0)
                self.assertEqual(first["val"]["samples"], 3)
                self.assertEqual(first["train"]["samples"], 3)
                path = run.folder / "resume_last.pt"
                self.assertTrue(path.exists())
                other = trainer(self.cfg)
                other.prepare(path)
                self.assertEqual(other.start_epoch, 1)
                next_result = other.step_epoch(1)
                if trainer.stage == "rebuild":
                    import numpy as np
                    other.validate(other.folder / "val")
                    with np.load(other.folder / "val/reconstruction.npz", allow_pickle=False) as a:
                        self.assertEqual(a["STR_world"].shape, (3, 9, 2))
                        self.assertEqual(a["RTR_sample_slot"].tolist(), [[0, 0], [1, 0], [2, 0]])
                expected = read_pt(path)
                # Repeat both synthetic steps from scratch in a separate fresh log directory.
                duplicate = copy.deepcopy(self.cfg)
                duplicate["common"]["log_dir"] += "_repeat"
                uninterrupted = trainer(duplicate)
                uninterrupted.prepare()
                uninterrupted.step_epoch(0)
                result = uninterrupted.step_epoch(1)
                self.assertEqual(next_result, result)
                for k, v in uninterrupted.model.state_dict().items():
                    self.assertTrue(torch.equal(v.cpu(), expected["model"][k]), k)
                with self.assertRaises(FileExistsError):
                    trainer(self.cfg).prepare()
                self.cfg["pred"]["pretrained_model_path"] = str(run.folder / "best_state.pt")

    def test_wrong_cache_rejected(self):
        from model.highd_runtime import Cache
        stats = self.manifest.parent / "pred/norm_stats.json"
        stats.write_text("{}")
        with self.assertRaises(ValueError):
            Cache(self.cfg)

    def test_resume_before_first_epoch_and_during_best_publication(self):
        from model.rebuild_trainer import RebuildTrainer
        from unittest.mock import patch
        run = RebuildTrainer(self.cfg)
        run.prepare()
        last = run.folder / "resume_last.pt"
        self.assertTrue(last.exists())
        resumed = RebuildTrainer(self.cfg)
        resumed.prepare(last)
        self.assertEqual(resumed.start_epoch, 0)
        with patch.object(resumed, "_publish_best", side_effect=OSError("simulated interruption")):
            with self.assertRaises(OSError):
                resumed.step_epoch(0)
        recovered = RebuildTrainer(self.cfg)
        recovered.prepare(last)
        self.assertEqual(recovered.start_epoch, 1)
        self.assertEqual(recovered.best["epoch"], 1)
        self.assertTrue((run.folder / "best_state.pt").is_file())

    def test_frozen_terminal_and_export_retry_on_synthetic_holdout(self):
        import json
        import pickle
        from unittest.mock import patch
        from model.pred_trainer import PredTrainer
        from model.highd_runtime import load_json, save_json, sha256
        cache = self.manifest.parent
        manifest = load_json(self.manifest)
        folder = cache / "pred"
        for kind in ("loader.pkl", "meta.pkl", "future.npy"):
            data = (folder / f"val_{kind}").read_bytes()
            if kind == "meta.pkl":
                data = pickle.dumps([dict(m, recordID=3) for m in pickle.loads(data)])
            file = folder / f"test_{kind}"
            file.write_bytes(data)
            manifest["files"]["pred/"+file.name] = sha256(file)
        manifest["counts"]["test"] = 3
        save_json(self.manifest, manifest)
        synthetic = PredTrainer(self.cfg)
        synthetic.prepare()
        synthetic.step_epoch(0)
        checkpoint = synthetic.folder / "best_state.pt"
        with self.assertRaisesRegex(ValueError, "完成"):
            PredTrainer(self.cfg).test(checkpoint)
        # Finish the synthetic fixture from its last state. No real highD files are used.
        checkpoint = PredTrainer(self.cfg).train(synthetic.folder / "resume_last.pt")
        output = cache.parent / "export"
        output.mkdir()
        with patch.object(PredTrainer, "validate", side_effect=RuntimeError("interrupted scoring")):
            with self.assertRaisesRegex(RuntimeError, "interrupted scoring"):
                PredTrainer(self.cfg).test(checkpoint)
        with patch("highd_export.export_package", side_effect=RuntimeError("simulated export error")):
            with self.assertRaisesRegex(RuntimeError, "simulated"):
                PredTrainer(self.cfg).test(checkpoint)
        (folder / "test_loader.pkl").write_bytes(b"must not be reopened")
        report = PredTrainer(self.cfg).test(checkpoint)
        self.assertEqual(report["count"], 3)
        self.assertTrue((output / "SHA256SUMS").is_file())
        self.assertEqual(json.loads((output / "metrics/test/summary.json").read_text())["count"], 3)

    def test_preflight_has_no_checkpoints_or_optimizer(self):
        from check_highd import check
        from unittest.mock import patch
        with patch("torch.optim.AdamW", side_effect=AssertionError("optimizer created")):
            result = check(self.cfg, torch.device("cpu"))
        self.assertEqual(result["pred_shape"], [2, 25, 2])
        self.assertEqual(result["val_tail"], 1)
        self.assertEqual(result["train"], 3)
        self.assertFalse(Path(self.cfg["common"]["log_dir"]).exists())

    def test_all_routes_only_current_best_and_does_not_auto_test(self):
        import train
        from unittest.mock import patch
        with patch("train.load_config", return_value=self.cfg), patch("train.RebuildTrainer") as rebuild, \
                patch("train.PredTrainer") as predictor:
            checkpoint = Path(self.cfg["common"]["log_dir"]) / "rebuild/best_state.pt"
            rebuild.return_value.train.return_value = checkpoint
            train.main(["all"])
            rebuild.return_value.train.assert_called_once_with(None)
            predictor.return_value.train.assert_called_once_with(None)
            self.assertEqual(predictor.call_args.args[0]["pred"]["pretrained_model_path"], str(checkpoint))
            predictor.return_value.test.assert_not_called()

"""Unit checks on synthetic tensors only. No cache, old checkpoint or training job."""
import copy
import hashlib
from pathlib import Path
import tempfile
import unittest

import torch
from torch.nn import functional as F

from model.pred_model import PredNet
from model.rebuild_model import RebuildNet
from model.utils.model_utils import AggregationBlock, MultiheadAttention


def _config():
    shared = dict(task={"RTR": 1, "STR": 1}, max_drop_prob=0.1, pretrained_model_path=None)
    return {
        "common": dict(seed=42, N=11, D=6, De=16, Th=15, Tf=25, Lmax=15, head_num=4,
                       stnet_depth=2, aggnet_depth=1, socialnet_depth=2),
        "rebuild": dict(shared, alpha=0.5, beta=0.6, kinematic=0, dwa=0),
        "pred": dict(shared, multi_modal=False),
    }


def _parameters_hash(module):
    h = hashlib.sha256()
    for param in module.parameters():
        h.update(param.detach().cpu().numpy().tobytes())
    return h.hexdigest()


class HighDTransferTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        cls.addClassCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(123)
        self.cfg = _config()
        self.x = torch.randn(2, 11, 15, 6)
        self.mask = torch.ones_like(self.x[..., 0], dtype=torch.bool)
        self.mask[:, 0] = False
        self.mask[0, 1] = False
        self.mask[1, 2, 3:] = False
        self.keys = [(1, 9, 76), (1, 10, 99)]

    def test_attention_empty_rows_are_zero(self):
        net = MultiheadAttention(16, 4).eval()
        x = torch.randn(2, 3, 16, requires_grad=True)
        qm = torch.tensor([[True, False, False], [False, False, False]])
        km = torch.tensor([[False, True, False], [True, True, True]])
        for enabled in (False, True):
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=enabled):
                out = net(x, x, x, qm, km)
            self.assertTrue(torch.isfinite(out).all())
            self.assertEqual(out[0, 0].count_nonzero(), 0)
            self.assertEqual(out[1].count_nonzero(), 0)
            out.float().sum().backward()
            self.assertTrue(torch.isfinite(x.grad).all())

    def test_aggregation_excludes_missing_from_batch_norm_and_pooling(self):
        net = AggregationBlock(16, 16, depth=2).train()
        extended = copy.deepcopy(net)
        x = torch.randn(1, 15, 16)
        mask = torch.zeros(1, 15, dtype=torch.bool)
        mask[0, 1:3] = True
        x2 = torch.cat((x, torch.randn_like(x)))
        mask2 = torch.cat((mask, torch.ones_like(mask)))
        x2[mask2] = 1e12
        y = net(x, mask)
        y2 = extended(x2, mask2)
        self.assertEqual(y.shape, (1, 16))
        torch.testing.assert_close(y, y2[:1])
        self.assertEqual(y2[1].count_nonzero(), 0)
        for name, buf in net.named_buffers():
            torch.testing.assert_close(buf, extended.get_buffer(name))
        empty = torch.ones_like(mask)
        self.assertEqual(net(x, empty).count_nonzero(), 0)
        empty[0, 0] = False
        self.assertTrue(torch.isfinite(net(x, empty)).all())

    @torch.no_grad()
    def test_prediction_independent_of_missing_fill_and_batch_size(self):
        pred = PredNet(self.cfg).eval()
        original = pred(self.x, self.mask)
        self.assertEqual(original.shape, (2, 25, 2))
        self.assertTrue(torch.isfinite(original).all())
        changed = self.x.masked_fill(self.mask[..., None], 1e12)
        for i in range(len(changed)):
            out = pred(changed[i:i+1], self.mask[i:i+1])
            torch.testing.assert_close(out, original[i:i+1])
        torch.testing.assert_close(pred(self.x[:1, :2], self.mask[:1, :2]), original[:1])

    @torch.no_grad()
    def test_history_slice_and_autocast(self):
        x = torch.randn(2, 11, 40, 6)
        mask = torch.zeros_like(x[..., 0], dtype=torch.bool)
        x[:, :, :15] = self.x.masked_fill(self.mask[..., None], 1e12)
        mask[:, :, :15] = self.mask
        pred, rebuild = PredNet(self.cfg).eval(), RebuildNet(self.cfg).eval()
        history, missing = x[:, :, :15], mask[:, :, :15]
        self.assertFalse(history.is_contiguous())
        with torch.autocast("cpu", dtype=torch.bfloat16):
            prediction = pred(history, missing)
            torch.testing.assert_close(pred(self.x, self.mask), prediction, atol=0, rtol=0)
            self.assertTrue(torch.isfinite(prediction).all())
            outputs = rebuild(history, missing, history[..., :2], self.keys)
            self.assertTrue(all(torch.isfinite(values[0]).all() for values in outputs.values()))
        with self.assertRaises(ValueError):
            pred(x, mask)
        with self.assertRaises(ValueError):
            rebuild(x, mask, x[..., :2], self.keys)

    @torch.no_grad()
    def test_mask_order_partial_vehicles_no_leak_and_stable_validation(self):
        net = RebuildNet(self.cfg).eval()
        before = torch.get_rng_state()
        outputs = net(self.x, self.mask, self.x[..., :2], sample_keys=self.keys)
        reversed_outputs = net(self.x.flip(0), self.mask.flip(0), self.x.flip(0)[..., :2],
                               sample_keys=self.keys[::-1])
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        for task, steps in (("RTR", 7), ("STR", 9)):
            pred, target, index, time = outputs[task]
            self.assertEqual(pred.shape, (3, steps, 2))
            self.assertEqual(target.shape, pred.shape)
            self.assertTrue(torch.isfinite(pred).all())
            self.assertEqual(index.tolist(), [[0, 0], [0, 1], [1, 0]])
            self.assertTrue((time.diff(dim=-1) > 0).all())
            if task == "STR":
                self.assertEqual(time.tolist(), [list(range(6, 15))] * 3)
            b, n = index.unbind(1)
            loc = b[:, None], n[:, None], time
            torch.testing.assert_close(target, self.x[loc][..., :2])
            torch.testing.assert_close(time, reversed_outputs[task][3][[1, 2, 0]])
            torch.testing.assert_close(pred, reversed_outputs[task][0][[1, 2, 0]])
            perturbed = self.x.clone()
            perturbed[loc] += 100
            new = net(perturbed, self.mask, perturbed[..., :2], sample_keys=self.keys)
            torch.testing.assert_close(new[task][0], pred, atol=0, rtol=0)
            self.assertFalse(torch.allclose(new[task][1], target))

    def test_bad_rebuild_config_or_empty_supervision(self):
        with self.assertRaises(ValueError):
            RebuildNet(self.cfg)(self.x, torch.ones_like(self.mask), self.x[..., :2])
        with self.assertRaises(ValueError):
            RebuildNet(self.cfg).eval()(self.x, self.mask, self.x[..., :2])
        for key in ("kinematic", "dwa", "pretrained_model_path"):
            cfg = _config()
            cfg["rebuild"][key] = "old.pt" if key == "pretrained_model_path" else 1
            with self.assertRaises(ValueError):
                RebuildNet(cfg)

    def _assert_update(self, net, loss, modules):
        before = {name: _parameters_hash(getattr(net, name)) for name in modules}
        net.zero_grad(set_to_none=True)
        loss.backward()
        for name in modules:
            grads = [p.grad for p in getattr(net, name).parameters() if p.grad is not None]
            self.assertGreater(sum(g.abs().sum().item() for g in grads), 0)
            self.assertTrue(all(torch.isfinite(g).all() for g in grads))
        torch.optim.SGD(net.parameters(), lr=0.01).step()
        for name in modules:
            self.assertNotEqual(before[name], _parameters_hash(getattr(net, name)))

    def test_no_implicit_forecast_to_forecast_transfer(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "pred.pt"
            torch.save(PredNet(self.cfg).state_dict(), path)
            self.cfg["pred"]["pretrained_model_path"] = str(path)
            with self.assertRaises(ValueError):
                PredNet(self.cfg)

    def test_gradients_transfer_reload_and_strict_rejection(self):
        net = RebuildNet(self.cfg).train()
        shared = ("ts_net", "agg_net", "social_net")
        for task, modules in (("RTR", ("ts_net", "rtr_decoder")), ("STR", shared + ("str_decoder",))):
            pred, target, _, _ = net(self.x, self.mask, self.x[..., :2])[task]
            self._assert_update(net, F.l1_loss(pred, target), modules)

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "best_state.pt"
            state = net.state_dict()
            torch.save(state, path)
            self.cfg["pred"]["pretrained_model_path"] = str(path)
            forecast = PredNet(self.cfg)
            for name in shared:
                expected = getattr(net, name).state_dict()
                actual = getattr(forecast, name).state_dict()
                self.assertEqual(actual.keys(), expected.keys())
                for key in expected:
                    self.assertTrue(torch.equal(expected[key], actual[key]))
                self.assertEqual(forecast.transfer_report[name]["parameters"],
                                 sum(p.numel() for p in getattr(net, name).parameters()))
            out = forecast(self.x, self.mask)
            self._assert_update(forecast, F.l1_loss(out, torch.randn_like(out)), shared + ("decoder",))
            forecast.eval()
            torch.save(forecast.state_dict(), path)
            restored = PredNet(_config()).eval()
            restored.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
            with torch.no_grad():
                torch.testing.assert_close(forecast(self.x, self.mask), restored(self.x, self.mask),
                                           rtol=0, atol=0)
            for mutation in ("missing", "wrong_shape", "wrong_dtype", "nonfinite", "extra"):
                damaged = dict(state)
                key = "social_net.mh_selfatt.0.self_att.q_linear.weight"
                if mutation == "missing":
                    del damaged[key]
                elif mutation == "wrong_shape":
                    damaged[key] = damaged[key][:1]
                elif mutation == "wrong_dtype":
                    damaged[key] = damaged[key].double()
                elif mutation == "nonfinite":
                    damaged[key] = torch.full_like(damaged[key], torch.nan)
                else:
                    damaged["agg_net.invalid.weight"] = torch.ones(1)
                torch.save(damaged, path)
                with self.assertRaises((ValueError, RuntimeError)):
                    PredNet(self.cfg)


if __name__ == "__main__":
    unittest.main()

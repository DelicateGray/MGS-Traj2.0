"""Single-mode prediction and explicit frozen evaluation."""
from pathlib import Path
import tempfile

import numpy as np
import yaml

import torch

from config import seed_everything
from metric.highd import evaluate
from model.highd_runtime import (Cache, digest, load_json, make_loader, read_pt, save_json, sha256,
                                 verify_best)
from model.highd_trainer import HighDTrainer
from model.pred_model import PredNet
from model.utils.trainer_utils import prediction_loss


class PredTrainer(HighDTrainer):
    stage = "pred"
    metric_name = "rmse_3s"
    network = PredNet

    def batch(self, x, mask, keys, idx, out_dir):
        if mask[:, 0, 15:].any():
            raise ValueError(f"Missing highD target for {keys}")
        pred = self.model(x[:, :, :15], mask[:, :, :15])
        loss = prediction_loss(pred, x[:, 0, 15:40, :2], self.settings, self.stats["pos_std"])
        return {"pred": (loss, len(x))}, None if self.model.training else pred.cpu()

    def validate(self, out_dir=None):
        report, batches = self._run(self.val_loader, self.val_keys, out_dir=out_dir)
        self.predictions = torch.cat(batches)
        metrics = evaluate(self.predictions, *self.validation.tensors[:2], self.metas,
                           self.stats, self.future, out_dir)
        report["metrics"] = metrics
        return report, [metrics[k] for k in ("rmse_3s", "p99_02s", "fde_5s")]

    @torch.inference_mode()
    def test(self, checkpoint):
        """No optimizer or training loader. Smoke can evaluate only its validation subset."""
        from highd_export import export_package

        seed_everything(self.seed)
        self.cache = Cache(self.config)
        self.stats = self.cache.stats
        checkpoint = Path(checkpoint).resolve()
        if checkpoint.parent != self.folder:
            raise ValueError("终评路径必须对应本次预测实验")
        best = verify_best(checkpoint, self.stage, self.cache)
        complete = self.folder / "completed.json"
        if not complete.is_file() or load_json(complete)["best"] != best:
            raise ValueError("预测训练未完成或最佳权重不匹配，不能访问终评集")
        locked = yaml.safe_load((self.folder / "config_resolved.yaml").read_text(encoding="utf-8"))
        if best["config_sha256"] != digest(locked):
            raise ValueError("预测阶段展开配置校验失败")
        self.settings["pretrained_model_path"] = None
        locked["pred"]["pretrained_model_path"] = None
        if locked != self.config:
            raise ValueError("终评配置与预测阶段不一致")
        self.model = PredNet(self.config)
        self.model.load_state_dict(read_pt(checkpoint), strict=True)
        self.model.to(self.device).eval()
        run = self.folder.parents[1]
        smoke = self.common["smoke"]
        result = "smoke_val" if smoke else "test"
        # Reserve the output before touching held-out data. A repeated invocation
        # can retry package verification from the saved results without rescoring.
        root = run / "evaluation"
        package = run / "export"
        if package.exists() and any(package.iterdir()):
            raise FileExistsError(f"{package} 已存在")
        metrics = {"val": root / "val"}
        if not smoke:
            metrics[result] = root / result
        self.cache.checked("pred/val_history.npy")
        val = self.cache.partition("pred", "val")
        root.mkdir(exist_ok=True)
        if not any(root.iterdir()):
            save_json(root / "frozen.json", best)
        if load_json(root / "frozen.json") != best:
            raise ValueError("已有终评目录使用了其他权重")
        for part, directory in metrics.items():
            if directory.exists():
                hashes = load_json(directory / "checksums.json")
                if any(sha256(directory / name) != hashes[name]
                       for name in ("summary.json", "anomalies.csv", "windows.npz")):
                    raise ValueError(f"{part} 终评结果校验失败")
                continue
            data = val if part == "val" else self.cache.partition("pred", part, terminal=True)
            self.validation, self.val_keys, self.metas, self.future = data
            self.val_loader = make_loader(self.validation, self.config,
                                          torch.Generator().manual_seed(self.seed + 1))
            with tempfile.TemporaryDirectory(dir=root, prefix=f".{part}-") as temp:
                staged = Path(temp) / "metrics"
                report, score = self.validate(staged)
                save_json(staged / "checksums.json", {f.name: sha256(f) for f in staged.iterdir()})
                staged.rename(directory)
            print(f"{result if smoke else part}: n={report['samples']} {score=}")
        save_json(root / "completed.json", dict(sha256=best["sha256"], partition=result))
        with np.load(metrics["val"] / "windows.npz", allow_pickle=False) as windows:
            if not np.array_equal(windows["keys"], np.asarray(val[1])):
                raise ValueError("验证参考样本顺序不一致")
            pred_z = torch.from_numpy(windows["pred_z"])
        with tempfile.TemporaryDirectory(dir=run, prefix=".export-") as temp:
            staged = Path(temp) / "package"
            report = export_package(self.config, checkpoint, best, self.stats, *val[0].tensors[:2],
                                    val[2], pred_z, metrics, staged)
            staged.rename(package)
        return report

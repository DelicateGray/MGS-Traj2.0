"""Common FP32 loop. Each stage selects solely on its own validation partition."""
import copy
import math
from pathlib import Path

import torch
import yaml

from config import seed_everything
from model.highd_runtime import (
    Cache, digest, make_loader, read_pt, restore_rng, runtime_info, save_json,
    save_pt, sha256, snapshot_rng, source_files, verify_best,
)
from model.utils.trainer_utils import EpochTotals, sampling_weights


def schedule(step, warmup, total):
    if step < warmup:
        return (step + 1) / warmup
    return .5 * (1 + math.cos(math.pi * (step - warmup) / (total - warmup)))


class HighDTrainer:
    def __init__(self, config):
        self.config = copy.deepcopy(config)
        self.common = self.config["common"]
        self.settings = self.config[self.stage]
        self.device = torch.device(self.settings["device_str"])
        self.folder = Path(self.common["log_dir"]) / self.stage
        self.seed = self.common["seed"]
        self.start_epoch = self.steps = self.wait = 0
        self.best = None
        self.pretrained_sha = None

    def prepare(self, resume=None):
        s = self.settings
        if not resume and self.folder.exists() and any(self.folder.iterdir()):
            raise FileExistsError(f"{self.folder} 非空，请用 --resume 或为新实验更改 log_dir")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA 不可用，请检查所选设备和 MGS 环境")
        seed_everything(self.seed)
        self.cache = Cache(self.config)
        self.stats = self.cache.stats
        self.generator = torch.Generator().manual_seed(self.seed)
        weight = None
        training, self.train_keys, _, _ = self.cache.partition(self.stage, "train")
        val, self.val_keys, self.metas, self.future = self.cache.partition(self.stage, "val")
        self.validation = val
        audit = {}
        if self.stage == "pred":
            if s["pretrained_model_path"]:
                self.pretrained_sha = verify_best(s["pretrained_model_path"], "rebuild", self.cache)["sha256"]
            factor = s["dynamic_weight"]
            weights, audit = sampling_weights(training.tensors[0], self.stats, factor)
            if factor != 1:
                weight = weights
        self.train_loader = make_loader(training, self.config, self.generator, shuffle=True, weights=weight)
        self.val_loader = make_loader(val, self.config, torch.Generator().manual_seed(self.seed + 1))
        self.model = self.network(self.config).to(self.device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=s["default_lr"], weight_decay=s["weight_decay"])
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda step: schedule(step, s["warmup_epochs"], s["epochs"]))
        self.identifiers = dict(self.cache.fingerprints, config_sha256=digest(self.config),
                                stage=self.stage, pretrained_sha256=self.pretrained_sha)
        if resume:
            self._restore(Path(resume).resolve())
        else:
            self.folder.mkdir(parents=True, exist_ok=True)
            with (self.folder / "config_resolved.yaml").open("x", encoding="utf-8") as f:
                yaml.safe_dump(self.config, f, allow_unicode=True, sort_keys=False)
            save_json(self.folder / "inputs.json", dict(self.identifiers, environment=runtime_info(self.device),
                      files=source_files(), training_samples=len(training), validation_samples=len(val),
                      sampling=audit, transfer=getattr(self.model, "transfer_report", {}),
                      lateral_to_longitudinal_z_l1=self.stats["pos_std"][0]/self.stats["pos_std"][1]))
            self._save_recovery(0)
        print(f"{self.stage} | {self.device} | train={len(training)} val={len(val)} | "
              f"init={s['pretrained_model_path'] or 'random'} | start_epoch={self.start_epoch+1}", flush=True)

    def _restore(self, path):
        if path != self.folder / "resume_last.pt":
            raise ValueError("必须使用同一运行、同一阶段的 resume_last.pt")
        saved = read_pt(path)
        if saved["identifiers"] != self.identifiers:
            raise ValueError("恢复包与数据、配置、预训练或源码不一致")
        self.model.load_state_dict(saved["model"], strict=True)
        self.optimizer.load_state_dict(saved["optimizer"])
        self.scheduler.load_state_dict(saved["scheduler"])
        self.start_epoch, self.steps, self.wait = saved["next_epoch"], saved["steps"], saved["patience_count"]
        self.best = saved["best"]
        if self.best:
            self._publish_best()
        restore_rng(saved["rng"], self.generator, self.device)

    def _publish_best(self):
        # The recovery file is committed first. If interrupted, the next launch
        # can finish publishing the exact state named by the recovery record.
        path = self.folder / "best_state.pt"
        pending = self.folder / "best_pending.pt"
        if pending.is_file() and sha256(pending) == self.best["sha256"]:
            pending.replace(path)
        if not path.exists() or sha256(path) != self.best["sha256"] or path != Path(self.best["path"]):
            raise ValueError("最佳权重与本次恢复包不匹配")
        save_json(self.folder / "best.json", self.best)

    def _checkpoint(self, epoch, score):
        if not all(math.isfinite(value) for value in score):
            raise FloatingPointError("Non-finite validation score")
        improved = self.best is None or score < self.best["selection"]
        if improved:
            pending = self.folder / "best_pending.pt"
            save_pt(pending, self.model.state_dict())
            self.wait = 0
            self.best = dict(self.identifiers, path=str(self.folder / "best_state.pt"),
                             sha256=sha256(pending), epoch=epoch + 1,
                             val_metric=score[0], metric_name=self.metric_name, selection=score)
        elif epoch >= self.settings["warmup_epochs"]:
            self.wait += 1
        self._save_recovery(epoch+1)
        if improved:
            self._publish_best()

    def _save_recovery(self, next_epoch):
        save_pt(self.folder / "resume_last.pt", dict(
            identifiers=self.identifiers, stage=self.stage, next_epoch=next_epoch, steps=self.steps,
            model=self.model.state_dict(), optimizer=self.optimizer.state_dict(),
            scheduler=self.scheduler.state_dict(), scaler=None, best=self.best, patience_count=self.wait,
            task_weights=self.settings["task"] if self.stage == "rebuild" else {"pred": 1},
            dwa_buffer=None, rng=snapshot_rng(self.generator, self.device), config=self.config))

    def _fail(self, keys, batch, reason):
        finite = batch[torch.isfinite(batch)]
        save_json(self.folder / "failure.json", dict(stage=self.stage, training=self.model.training,
                  step=self.steps, reason=reason, keys=keys, finite=finite.numel(), elements=batch.numel(),
                  max_abs=float(finite.abs().max()) if finite.numel() else None))
        raise FloatingPointError(f"{reason}，详见 {self.folder}/failure.json")

    def _run(self, loader, keys, training=False, out_dir=None):
        self.model.train(training)
        totals = EpochTotals()
        seen = []
        outputs = []
        grad_norm = 0.
        with torch.set_grad_enabled(training):
            for x, mask, idx in loader:
                ids = idx.tolist()
                batch_keys = [keys[i] for i in ids]
                if not training and ids != list(range(len(seen), len(seen) + len(ids))):
                    raise ValueError("评估样本顺序错误")
                seen.extend(ids)
                if not torch.isfinite(x).all():
                    self._fail(batch_keys, x, "Non-finite input")
                x, mask = x.to(self.device, non_blocking=True), mask.to(self.device, non_blocking=True)
                if training:
                    self.optimizer.zero_grad(set_to_none=True)
                terms, result = self.batch(x, mask, batch_keys, idx, out_dir)
                loss = sum(value for value, _ in terms.values())
                if not torch.isfinite(loss):
                    self._fail(batch_keys, x, "Non-finite output or loss")
                if training:
                    loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), float("inf"))
                    if not torch.isfinite(norm):
                        self._fail(batch_keys, x, "Non-finite gradient")
                    grad_norm += norm.item()
                    self.optimizer.step()
                    self.steps += 1
                elif result is not None:
                    outputs.append(result)
                totals.update({name: (value.item(), n) for name, (value, n) in terms.items()})
        if len(seen) != len(keys):
            raise ValueError("Incomplete epoch")
        report = dict(loss=totals.means(), counts=dict(totals.counts), samples=len(seen),
                      unique_samples=len(set(seen)), batches=len(loader), first_key=list(keys[seen[0]]))
        if training:
            report["mean_grad_norm"] = grad_norm / len(loader)
        return report, outputs

    def step_epoch(self, epoch):
        lr = self.optimizer.param_groups[0]["lr"]
        training, _ = self._run(self.train_loader, self.train_keys, training=True)
        validation, score = self.validate()
        self.scheduler.step()
        self._checkpoint(epoch, score)
        summary = dict(epoch=epoch+1, lr=lr, steps=self.steps, train=training, val=validation,
                       patience_count=self.wait, best_epoch=self.best["epoch"])
        save_json(self.folder / f"epoch_{epoch+1:03d}.json", summary)
        print(f"{self.stage} {epoch+1}/{self.settings['epochs']}  lr={lr:.3g}  "
              f"train={training['loss']['Total']:.6f}  val={validation['loss']['Total']:.6f}  "
              f"{self.metric_name}={score[0]:.6f}  best_epoch={self.best['epoch']}", flush=True)
        return summary

    def train(self, resume=None):
        self.prepare(resume)
        for epoch in range(self.start_epoch, self.settings["epochs"]):
            if self.wait >= self.settings["patience"]:
                break
            self.step_epoch(epoch)
        path = Path(self.best["path"])
        verify_best(path, self.stage, self.cache)
        self.model.load_state_dict(read_pt(path), strict=True)
        validation, score = self.validate(self.folder / "val")
        save_json(self.folder / "completed.json", dict(best=self.best, val=validation, reloaded_score=score))
        return path

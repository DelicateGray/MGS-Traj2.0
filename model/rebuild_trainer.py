"""RTR+STR with equal fixed weights and no kinematic extrapolation."""
import numpy as np
import torch
from torch.nn.functional import l1_loss

from model.highd_trainer import HighDTrainer
from model.rebuild_model import RebuildNet


class RebuildTrainer(HighDTrainer):
    stage = "rebuild"
    metric_name = "val_RTR_plus_STR"
    network = RebuildNet

    def batch(self, x, mask, keys, idx, out_dir):
        outputs = self.model(x, mask, x[..., :2], sample_keys=keys)
        terms = {}
        record = {} if out_dir is not None else None
        for task, (pred, target, vehicles, times) in outputs.items():
            if pred.numel() == 0 or pred.shape != target.shape:
                raise ValueError(f"{task}: no matching reconstruction targets")
            terms[task] = (l1_loss(pred, target), pred.numel() // 2)
            if record is not None:
                rows, slots = vehicles.cpu().unbind(1)
                sample = idx[rows]
                positions = torch.tensor([self.metas[i]["centerPoint"] for i in sample.tolist()],
                                         dtype=torch.float64)[:, None, :]
                centers = positions + torch.tensor(self.stats["pos_mean"])
                std = torch.tensor(self.stats["pos_std"])
                record[task+"_sample_slot"] = torch.stack((sample, slots), dim=1)
                record[task+"_times"] = times.cpu()
                record[task+"_world"] = pred.cpu().double() * std + centers
                record[task+"_truth"] = target.cpu().double() * std + centers
        return terms, record

    def _run(self, *args, **kwargs):
        report, outputs = super()._run(*args, **kwargs)
        vehicles = report["counts"]["RTR"] // self.model.Trtr
        report.update(vehicles=vehicles, kinematic_enabled=False, kinematic_loss=0.,
                      mask_ratio={name: count / (vehicles * 15) for name, count in report["counts"].items()})
        return report, outputs

    def validate(self, out_dir=None):
        report, batches = self._run(self.val_loader, self.val_keys, out_dir=out_dir)
        if out_dir is not None:
            out_dir.mkdir(exist_ok=True, parents=True)
            arrays = {k: torch.cat([batch[k] for batch in batches]).numpy() for k in batches[0]}
            np.savez(out_dir/"reconstruction.npz", keys=np.asarray(self.val_keys),
                     missing=self.validation.tensors[1].numpy(), **arrays)
        return report, [report["loss"]["Total"]]

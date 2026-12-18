"""Read-only cache and forward checks. No optimizer, checkpoints or held-out reads."""
import argparse
import copy
import json

import torch

from config import load_config, seed_everything
from model.highd_runtime import Cache, make_loader, runtime_info
from model.pred_model import PredNet
from model.rebuild_model import RebuildNet
from model.utils.trainer_utils import sampling_weights


@torch.inference_mode()
def check(config, device):
    cfg = copy.deepcopy(config)
    c = cfg["common"]
    seed_everything(c["seed"])
    cfg["pred"]["pretrained_model_path"] = None
    cache = Cache(cfg)
    report = dict(cache.fingerprints, environment=runtime_info(device), initialized="random, eval only")
    for part in ("train", "val"):
        rebuild, rebuild_keys, _, _ = cache.partition("rebuild", part)
        pred, pred_keys, _, _ = cache.partition("pred", part)
        if rebuild_keys != pred_keys:
            raise ValueError(f"{part} sample order differs across stages")
        x, mask = pred.tensors[:2]
        if (not torch.equal(x[:, :, :15], rebuild.tensors[0])
                or not torch.equal(mask[:, :, :15], rebuild.tensors[1])):
            raise ValueError(f"{part} history mismatch")
        report[part] = len(pred)
        if part == "train":
            _, report["historical_dynamics"] = sampling_weights(x, cache.stats, cfg["pred"]["dynamic_weight"])
        else:
            loader = make_loader(pred, cfg, torch.Generator().manual_seed(c["seed"]))
            ids = torch.cat([ids for _, _, ids in loader])
            if not torch.equal(ids, torch.arange(len(pred))):
                raise ValueError("Incomplete validation partition")
            report.update(val_batches=len(loader), val_tail=len(pred)-(len(loader)-1)*c["B"])
            n = min(c["B"], len(pred))
            history, missing = x[:n, :, :15].to(device), mask[:n, :, :15].to(device)
            model = RebuildNet(cfg).to(device).eval()
            result = model(history, missing, history[..., :2], sample_keys=pred_keys[:n])
            repeat = model(history, missing, history[..., :2], sample_keys=pred_keys[:n])
            for task, (output, target, _, times) in result.items():
                if not torch.equal(times, repeat[task][3]) or not torch.isfinite(output).all():
                    raise ValueError(f"{task} validation masks or outputs invalid")
                torch.testing.assert_close(output, repeat[task][0])
                report[task+"_shape"] = list(output.shape)
            prediction = PredNet(cfg).to(device).eval()
            z = prediction(history, missing)
            if z.shape != (n,25,2) or not torch.isfinite(z).all():
                raise ValueError("Invalid prediction")
            altered = prediction(history.masked_fill(missing[...,None], 1e8), missing)
            torch.testing.assert_close(z, altered, rtol=0, atol=0)
            report["pred_shape"] = list(z.shape)
        del rebuild, pred, x, mask
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    print(json.dumps(check(load_config(args.config, args.smoke), torch.device(args.device)), indent=2))

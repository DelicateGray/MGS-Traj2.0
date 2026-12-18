"""Verified, split-specific data reads and restartable highD experiment state."""
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from config import ROOT
from highd.my_highd import FORMAT, _source_hash, check_split, sha256


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def source_files():
    paths = ["highd_export.py", "deployment/evaluate_reference.py", "config.py", "build_data.py", "train.py", "metric/highd.py", "deployment/highd_io.py",
             "highd/my_highd.py", "highd/causal_features.py", "model/highd_runtime.py",
             "model/highd_trainer.py", "model/utils/trainer_utils.py", "model/utils/model_utils.py",
             "model/utils/decoder.py", "model/utils/encoder.py"]
    paths += [f"model/{s}_{kind}.py" for s in ("pred", "rebuild") for kind in ("model", "trainer")]
    return {p: sha256(ROOT / p) for p in paths}


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, obj):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def read_pt(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def save_pt(path, obj):
    temp = path.with_suffix(".pt.tmp")
    torch.save(obj, temp)
    loaded = read_pt(temp)
    if loaded.keys() != obj.keys():
        raise IOError(f"Checkpoint readback failed: {temp}")
    temp.replace(path)


def snapshot_rng(generator, device=None):
    # Keep the recovery file compatible with torch.load(weights_only=True).
    algorithm, keys, *rest = np.random.get_state()
    return dict(python=random.getstate(), numpy=(algorithm, keys.tolist(), *rest),
                torch=torch.get_rng_state(), sampler=generator.get_state(),
                cuda=torch.cuda.get_rng_state(device) if device and device.type == "cuda" else None)


def restore_rng(rng, generator, device=None):
    random.setstate(rng["python"])
    algo, keys, *rest = rng["numpy"]
    np.random.set_state((algo, np.array(keys, dtype=np.uint32), *rest))
    torch.set_rng_state(rng["torch"])
    generator.set_state(rng["sampler"])
    if rng["cuda"] is not None:
        torch.cuda.set_rng_state(rng["cuda"], device)


def runtime_info(device):
    return dict(python=sys.version, torch=str(torch.__version__), cuda=torch.version.cuda,
                device=str(device), gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"), cudnn=torch.backends.cudnn.version(),
                deterministic_cudnn=torch.backends.cudnn.deterministic, benchmark=torch.backends.cudnn.benchmark,
                deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                tf32=torch.backends.cuda.matmul.allow_tf32, amp=False, argv=sys.argv)


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def make_loader(part, cfg, generator, shuffle=False, weights=None):
    c = cfg["common"]
    sampler = None
    if weights is not None:
        sampler = WeightedRandomSampler(weights, len(part), replacement=True, generator=generator)
    return DataLoader(part, batch_size=c["B"], num_workers=c["num_workers"], drop_last=False,
                      shuffle=shuffle and sampler is None, sampler=sampler,
                      generator=generator, worker_init_fn=seed_worker, pin_memory=torch.cuda.is_available())


class Cache:
    """Validate the contract, then hash and open only the requested partition files."""
    def __init__(self, cfg):
        c = cfg["common"]
        self.root = Path(c["data_dir"])
        split = Path(c["split_file"])
        manifest_path = self.root / "cache_manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"缺少完整缓存 {manifest_path}，请先执行 build_data.py")
        manifest = self.manifest = load_json(manifest_path)
        self.split = load_json(split)
        check_split(self.split, c["smoke"])
        inputs = dict(split_sha256=sha256(split), raw_sha256=sha256(split.with_name("raw_sha256.json")),
                      source_sha256=_source_hash(), feature_version=c["feature_version"],
                      window_stride_frames=c["window_stride_frames"], smoke=c["smoke"])
        if (manifest["format"] != FORMAT or any(manifest[k] != v for k, v in inputs.items())
                or set(self.split) != set(manifest["counts"])):
            raise ValueError("缓存与划分、特征、原始数据清单或构建源码不一致")
        norm = self.checked("pred/norm_stats.json")
        self.stats = stats = load_json(norm)
        if (manifest["norm_sha256"] != sha256(norm) or any(stats[k] != v for k, v in inputs.items())
                or stats["norm_method"] != "zscore" or stats["ddof"] != 0
                or stats["sample_count"] != manifest["counts"]["train"]
                or stats["feature_order"] != ["x","y","vx","vy","ax","ay"]
                or stats["fit"] != "valid train history only" or stats["valid_points"] < 2):
            raise ValueError("统计量与训练集不一致")
        for name in ("pos", "vel", "acc"):
            mu, sd = np.asarray(stats[name + "_mean"]), np.asarray(stats[name + "_std"])
            if (mu.shape != (2,) or sd.shape != (2,) or not np.isfinite(mu).all()
                    or not np.isfinite(sd).all() or (sd < 1e-8).any()):
                raise ValueError(f"Invalid {name} statistics")
        self.fingerprints = dict(split_sha256=inputs["split_sha256"], norm_sha256=manifest["norm_sha256"],
                                 cache_sha256=sha256(manifest_path), source_sha256=digest(source_files()),
                                 smoke=c["smoke"], feature_version=c["feature_version"])

    def checked(self, rel):
        path = self.root / rel
        if sha256(path) != self.manifest["files"][rel]:
            raise ValueError(f"缓存 SHA256 不匹配 {path}")
        return path

    def partition(self, stage, part, *, terminal=False):
        if part not in self.split or (part == "test" and (not terminal or stage != "pred")):
            raise ValueError("测试数据仅用于显式预测终评")
        def read(kind):
            # These are local cache artifacts, never load untrusted external pickles.
            with self.checked(f"{stage}/{part}_{kind}.pkl").open("rb") as stream:
                return pickle.load(stream)
        dataset, metas = read("loader"), read("meta")
        n = self.manifest["counts"][part]
        steps = 15 if stage == "rebuild" else 40
        x, missing = dataset.tensors
        if (not n or x.shape != (n,11,steps,6) or x.dtype != torch.float32 or len(metas) != n
                or missing.shape != x.shape[:-1] or missing.dtype != torch.bool or missing[:,0].any()
                or (steps == 40 and not missing[:,1:,15:].all())):
            raise ValueError(f"{stage}/{part}: invalid shapes, counts or masks")
        keys = [(int(m["recordID"]), int(m["trackID"]), int(m["f"])) for m in metas]
        if (len(set(keys)) != n or not {k[0] for k in keys}.issubset(self.split[part])
                or any(m["feature_version"] != self.stats["feature_version"] or
                       m["norm_stats"] != self.stats for m in metas)):
            raise ValueError(f"{stage}/{part}: inconsistent sample keys or metadata")
        indexed = TensorDataset(x, missing, torch.arange(n))
        future = None
        if stage == "pred" and part != "train":
            future = np.load(self.checked(f"pred/{part}_future.npy"), allow_pickle=False)
        return indexed, keys, metas, future


def verify_best(path, stage, cache):
    path = Path(path).resolve()
    if path.name != "best_state.pt" or path.parent.name != stage:
        raise ValueError(f"需要 {stage}/best_state.pt 和对应 best.json")
    best = load_json(path.with_name("best.json"))
    if (best["stage"] != stage or Path(best["path"]) != path or sha256(path) != best["sha256"]
            or any(best[k] != v for k, v in cache.fingerprints.items())):
        raise ValueError("权重、源码、统计、划分或缓存与 best.json 不一致")
    return best

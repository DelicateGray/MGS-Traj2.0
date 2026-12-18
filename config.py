"""Configuration and reproducibility for the highD causal pipeline."""
import math
import os
from pathlib import Path
import random

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "config_hd.yaml"


def seed_everything(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def _require_fields(settings, expected):
    for key, value in expected.items():
        actual = settings.get(key)
        if actual != value or type(actual) is not type(value):
            raise ValueError(f"highD 要求 {key}={value!r}，当前为 {actual!r}")


def load_config(path=None, smoke=False):
    p = Path(path or DEFAULT_CONFIG)
    cfg = yaml.safe_load(p.read_text(encoding="utf-8-sig"))
    # Keep archived NGSIM utilities readable. Neither highD entry point accepts them.
    if "raw_data_path" in cfg["common"] and "raw_data_dir" not in cfg["common"]:
        return cfg
    c, r, pred = cfg["common"], cfg["rebuild"], cfg["pred"]
    _require_fields(c, dict(feature_version="hd_center_fd_v1", window_stride_frames=200,
                            sampling_frequency=25, downsampling_rate=5, his_horizon=3,
                            fut_horizon=5, Th=15, Tf=25, T=40, D=6, N=11, Lmax=15,
                            norm_method="zscore", use_lanes=False))
    _require_fields(r, dict(kinematic=0, dwa=0, freeze_tsnet=False, pretrained_model_path=None,
                            alpha=0.5, beta=0.6))
    _require_fields(pred, dict(multi_modal=False, run_test_after_train=False))
    if pred["loss_mode"] not in ("z_l1", "meter_l1"):
        raise ValueError("loss_mode must be z_l1 or meter_l1")
    if len(pred["axis_weights"]) != 2 or not all(math.isfinite(x) and x > 0 for x in pred["axis_weights"]):
        raise ValueError("axis_weights must contain two positive finite values")
    if not 1 <= pred["dynamic_weight"] < math.inf or not 0 <= pred["near_weight"] < math.inf:
        raise ValueError("Invalid dynamic_weight or near_weight")
    if pred["loss_mode"] == "z_l1" and (pred["near_weight"] or pred["axis_weights"] != [1, 1]):
        raise ValueError("near_weight and axis_weights require meter_l1")
    for s in (r, pred):
        _require_fields(s, dict(task={"RTR": 1, "STR": 1}, sample_ratio=1, test_model_path=None))
        if not (0 <= s["warmup_epochs"] < s["epochs"] and s["patience"] > 0 and
                s["default_lr"] > 0 and s["weight_decay"] >= 0 and 0 <= s["max_drop_prob"] < 1):
            raise ValueError("Invalid stage hyperparameters")
    if not (c["B"] > 0 and c["num_workers"] >= 0 and 0 <= c["seed"] < 2**32 and
            c["De"] > 0 and c["head_num"] > 0 and c["De"] % c["head_num"] == 0):
        raise ValueError("Invalid loader, seed or transformer dimensions")
    for key in ("raw_data_dir", "log_dir", "data_dir", "split_file"):
        c[key] = str((ROOT / Path(c[key]).expanduser()).resolve())
    if c.get("smoke", False) and not smoke:
        raise ValueError("小试配置必须显式传入 --smoke")
    if smoke and not c.get("smoke"):
        for key in ("data_dir", "log_dir"):
            dest = Path(c[key])
            c[key] = str(dest.parent / "smoke" / dest.name)
        split = Path(c["split_file"])
        c["split_file"] = str(split.parents[1] / "smoke" / split.parent.name / split.name)
    c["smoke"] = smoke
    if smoke:
        c.update(B=16, num_workers=0)
        for s in (r, pred):
            s.update(epochs=2, warmup_epochs=0)
    raw = Path(c["raw_data_dir"])
    for key in ("data_dir", "log_dir", "split_file"):
        dest = Path(c[key])
        if dest.is_relative_to(raw) or (("smoke" in dest.parts) != smoke):
            raise ValueError(f"不安全的原始数据或小试输出路径 {dest}")
    if pred["pretrained_model_path"] is not None:
        pred["pretrained_model_path"] = str((ROOT / pred["pretrained_model_path"]).resolve())
    return cfg

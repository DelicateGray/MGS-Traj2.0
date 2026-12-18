"""数据预处理管线 — 场景切分 → Z-score → pickle 缓存。"""
import os, pickle
from typing import Any, Dict, List
import numpy as np
import torch
from tqdm.auto import tqdm

class DataProcessor:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        common = config.get("common", {})
        self.data_dir: str = common.get("data_dir", "./data")
        self.output_dir: str = os.path.join(self.data_dir, "pred")
        self.batch_size: int = common.get("B", 128)
        self.train_ratio: float = config.get("pred", {}).get("train_ratio", 0.7)
        self.val_ratio: float = config.get("pred", {}).get("val_ratio", 0.15)
        os.makedirs(self.output_dir, exist_ok=True)

    def process(self) -> None:
        print("=" * 60)
        print("  Argoverse 数据预处理 (D=6 Z-score)")
        print("=" * 60)
        print("\n[INFO] 请先实现 Argoverse API 数据加载逻辑。")
        print("       占位完成 — 不做任何实际操作。")

    def _split_and_save(self, samples: List, split: str) -> None: ...

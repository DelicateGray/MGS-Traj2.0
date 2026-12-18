"""Build no-map NGSIM interaction scenes compatible with the HighD trainers."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import copy
import gc
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
import torch
from torch.utils.data import ConcatDataset, TensorDataset

from utils.legacy_norm import apply_zscore_norm, compute_norm_stats


FT_TO_M = 0.3048
REQUIRED_COLUMNS = [
    "Vehicle_ID", "Frame_ID", "Global_Time", "Local_X",
    "Local_Y", "Preceding", "Following", "Location",
]
CSV_DTYPE = "string"

SceneSample = Tuple[np.ndarray, np.ndarray, Dict[str, Any]]


@dataclass(frozen=True)
class Track:
    """A single vehicle trajectory in one recovered NGSIM recording."""

    vehicle_id: int
    frames: np.ndarray
    timestamps_ms: np.ndarray
    features: np.ndarray
    preceding: np.ndarray
    following: np.ndarray
    frame_to_index: Mapping[int, int]


class NGSIMBuilder:
    """Parse NGSIM CSV rows and construct aligned centre-vehicle scenes."""

    def __init__(self, config: Mapping[str, Any]):
        self.config = config
        self.common = config["common"]
        self.raw_path = Path(self.common["raw_data_path"])
        self.frequency = int(self.common.get("sampling_frequency", 10))
        self.Th = int(self.common["Th"])
        self.Tf = int(self.common["Tf"])
        self.T = self.Th + self.Tf
        self.N = int(self.common["N"])
        self.recording_duration_ms = int(self.common.get("recording_duration_ms", 900_000))
        self.read_chunk_rows = int(self.common.get("read_chunk_rows", 200_000))
        self.smooth_window = int(self.common.get("smooth_window", 7))
        self.smooth_polyorder = int(self.common.get("smooth_polyorder", 2))
        self.min_neighbor_history_steps = int(self.common.get("min_neighbor_history_steps", self.frequency))

        if self.T <= 1 or self.Th <= 0 or self.Tf <= 0:
            raise ValueError("Th and Tf must describe a positive multi-frame window")
        if self.N < 1:
            raise ValueError("N must include the centre vehicle")
        if self.recording_duration_ms <= 0:
            raise ValueError("recording_duration_ms must be positive")
        if self.read_chunk_rows < 1:
            raise ValueError("read_chunk_rows must be positive")

    def build_samples(self) -> List[SceneSample]:
        """Create all valid centre-vehicle scenarios from the configured CSV."""
        records = self._read_records()
        samples: List[SceneSample] = []
        for recording_id, recording in records.groupby("recording_id", sort=True, observed=True):
            samples.extend(self._build_recording_samples(str(recording_id), recording))
        return samples

    def _read_records(self) -> pd.DataFrame:
        """Load, clean, deduplicate, and assign recoverable recording identifiers."""
        if not self.raw_path.is_file():
            raise FileNotFoundError(f"NGSIM CSV does not exist: {self.raw_path}")

        chunks = pd.read_csv(
            self.raw_path,
            usecols=lambda name: str(name).lstrip("\ufeff").strip() in REQUIRED_COLUMNS,
            dtype=CSV_DTYPE,
            chunksize=self.read_chunk_rows,
        )
        cleaned_chunks = [self._clean_chunk(chunk) for chunk in chunks]
        cleaned_chunks = [chunk for chunk in cleaned_chunks if not chunk.empty]
        if not cleaned_chunks:
            raise ValueError("NGSIM CSV contains no valid vehicle rows")
        frame = pd.concat(cleaned_chunks, ignore_index=True, copy=False)
        if frame.empty:
            raise ValueError("NGSIM CSV contains no valid vehicle rows")
        frame["Location"] = frame["Location"].astype("category")
        starts = frame.groupby("Location", observed=True)["Global_Time"].transform("min")
        slots = ((frame["Global_Time"] - starts) // self.recording_duration_ms).astype(np.int64)
        frame["recording_id"] = (
            frame["Location"].astype(str) + ":" + slots.astype(str)
        ).astype("category")
        frame = frame.drop_duplicates(
            subset=["recording_id", "Vehicle_ID", "Frame_ID"], keep="first"
        )
        return frame.sort_values(
            ["recording_id", "Vehicle_ID", "Frame_ID", "Global_Time"], kind="stable"
        ).reset_index(drop=True)

    @staticmethod
    def _clean_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
        chunk = chunk.rename(columns=lambda name: str(name).lstrip("\ufeff").strip())
        missing = set(REQUIRED_COLUMNS).difference(chunk.columns)
        if missing:
            raise ValueError(f"NGSIM CSV is missing required columns: {sorted(missing)}")
        numeric_columns = [
            "Vehicle_ID", "Frame_ID", "Global_Time", "Local_X", "Local_Y",
            "Preceding", "Following",
        ]
        for column in numeric_columns:
            chunk[column] = pd.to_numeric(
                chunk[column].astype("string").str.replace(",", "", regex=False), errors="coerce"
            )
        chunk = chunk.dropna(subset=["Vehicle_ID", "Frame_ID", "Global_Time", "Local_X", "Local_Y"])
        chunk["Location"] = chunk["Location"].astype(str).str.strip().str.lower()
        chunk = chunk.loc[chunk["Location"].ne("") & chunk["Location"].ne("nan")].copy()
        if chunk.empty:
            return chunk
        chunk[["Vehicle_ID", "Frame_ID", "Global_Time"]] = chunk[
            ["Vehicle_ID", "Frame_ID", "Global_Time"]
        ].astype(np.int64)
        chunk[["Local_X", "Local_Y"]] = chunk[["Local_X", "Local_Y"]].astype(np.float32)
        return chunk

    def _build_recording_samples(
        self, recording_id: str, recording: pd.DataFrame
    ) -> List[SceneSample]:
        tracks: Dict[int, Track] = {}
        for vehicle_id, track_frame in recording.groupby("Vehicle_ID", sort=True, observed=True):
            track = self._prepare_track(int(vehicle_id), track_frame)
            if track is not None:
                tracks[track.vehicle_id] = track
        if not tracks:
            return []

        frame_positions: Dict[int, List[Tuple[int, np.ndarray]]] = defaultdict(list)
        for track in tracks.values():
            for frame_id, feature in zip(track.frames, track.features):
                frame_positions[int(frame_id)].append((track.vehicle_id, feature[:2]))

        samples: List[SceneSample] = []
        for target in tracks.values():
            for start_index in self._window_starts(target):
                target_frames = target.frames[start_index:start_index + self.T]
                centre = target.features[start_index + self.Th - 1, :2].copy()
                neighbor_ids = self._select_neighbors(
                    target, start_index, target_frames, tracks, frame_positions
                )
                ordered_ids = [target.vehicle_id] + neighbor_ids[: self.N - 1]
                traj, mask = self._assemble_scene(ordered_ids, target_frames, tracks, centre)
                meta = {
                    "centerPoint": centre.astype(np.float32),
                    "recording_id": recording_id,
                    "location": recording_id.rsplit(":", 1)[0],
                    "trackID": np.asarray(ordered_ids, dtype=np.int64),
                    "norm_method": self.common.get("norm_method", "zscore"),
                }
                samples.append((traj, mask, meta))
        return samples

    def _prepare_track(self, vehicle_id: int, frame: pd.DataFrame) -> Track | None:
        frame = frame.sort_values(["Frame_ID", "Global_Time"], kind="stable")
        frames = frame["Frame_ID"].to_numpy(dtype=np.int64)
        timestamps = frame["Global_Time"].to_numpy(dtype=np.int64)
        if len(frames) < 2:
            return None

        xy = frame[["Local_Y", "Local_X"]].to_numpy(dtype=np.float32) * FT_TO_M
        xy = self._smooth_positions(xy)
        timestamps_s = (timestamps - timestamps[0]).astype(np.float32) / 1_000.0
        velocity = np.gradient(xy, timestamps_s, axis=0).astype(np.float32)
        acceleration = np.gradient(velocity, timestamps_s, axis=0).astype(np.float32)
        features = np.concatenate((xy, velocity, acceleration), axis=1).astype(np.float32)
        preceding = frame["Preceding"].fillna(0).to_numpy(dtype=np.int64)
        following = frame["Following"].fillna(0).to_numpy(dtype=np.int64)
        return Track(
            vehicle_id=vehicle_id,
            frames=frames,
            timestamps_ms=timestamps,
            features=features,
            preceding=preceding,
            following=following,
            frame_to_index={int(frame_id): index for index, frame_id in enumerate(frames)},
        )

    def _smooth_positions(self, xy: np.ndarray) -> np.ndarray:
        window = min(self.smooth_window, len(xy) if len(xy) % 2 else len(xy) - 1)
        if window <= self.smooth_polyorder:
            return xy.astype(np.float32, copy=True)
        return savgol_filter(
            xy, window_length=window, polyorder=self.smooth_polyorder, axis=0, mode="interp"
        ).astype(np.float32)

    def _window_starts(self, track: Track) -> Iterable[int]:
        for start in range(0, len(track.frames) - self.T + 1, self.T):
            end = start + self.T
            frames = track.frames[start:end]
            timestamps = track.timestamps_ms[start:end]
            if np.all(np.diff(frames) == 1) and np.all(np.diff(timestamps) == 100):
                yield start

    def _select_neighbors(
        self,
        target: Track,
        start_index: int,
        target_frames: np.ndarray,
        tracks: Mapping[int, Track],
        frame_positions: Mapping[int, Sequence[Tuple[int, np.ndarray]]],
    ) -> List[int]:
        history_stop = start_index + self.Th
        related = np.concatenate((
            target.preceding[start_index:history_stop],
            target.following[start_index:history_stop],
        ))
        relation_counts = Counter(
            int(vehicle_id) for vehicle_id in related
            if int(vehicle_id) > 0 and int(vehicle_id) in tracks and int(vehicle_id) != target.vehicle_id
        )

        end_frame = int(target_frames[self.Th - 1])
        target_pos = target.features[start_index + self.Th - 1, :2]
        distances = {
            vehicle_id: float(np.linalg.norm(position - target_pos))
            for vehicle_id, position in frame_positions.get(end_frame, [])
            if vehicle_id != target.vehicle_id
        }
        candidates = sorted(
            set(relation_counts).union(distances),
            key=lambda vehicle_id: (-relation_counts.get(vehicle_id, 0), distances.get(vehicle_id, np.inf), vehicle_id),
        )

        selected: List[int] = []
        history_frames = target_frames[:self.Th]
        for vehicle_id in candidates:
            track = tracks.get(vehicle_id)
            if track is None:
                continue
            valid_history = sum(int(frame_id) in track.frame_to_index for frame_id in history_frames)
            if valid_history >= self.min_neighbor_history_steps:
                selected.append(vehicle_id)
        return selected

    def _assemble_scene(
        self,
        ordered_ids: Sequence[int],
        target_frames: np.ndarray,
        tracks: Mapping[int, Track],
        centre: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        traj = np.zeros((self.N, self.T, 6), dtype=np.float32)
        mask = np.ones((self.N, self.T), dtype=np.bool_)
        for agent_index, vehicle_id in enumerate(ordered_ids):
            track = tracks[vehicle_id]
            for time_index, frame_id in enumerate(target_frames):
                source_index = track.frame_to_index.get(int(frame_id))
                if source_index is None:
                    continue
                feature = track.features[source_index].copy()
                feature[:2] -= centre
                traj[agent_index, time_index] = feature
                mask[agent_index, time_index] = False
        return traj, mask


def assign_splits(
    samples: Sequence[SceneSample], strategy: str, seed: int = 42
) -> Dict[str, List[int]]:
    """Return reproducible 80/10/10 index lists for random or recording splits."""
    if len(samples) < 3:
        raise ValueError("At least three scenarios are required to create train/val/test splits")
    rng = np.random.default_rng(seed)
    names = ("train", "val", "test")

    if strategy == "random":
        order = rng.permutation(len(samples)).tolist()
        n_val = max(1, int(round(len(samples) * 0.1)))
        n_test = max(1, int(round(len(samples) * 0.1)))
        n_train = len(samples) - n_val - n_test
        if n_train < 1:
            raise ValueError("Not enough scenarios for non-empty train/val/test splits")
        return {
            "train": sorted(order[:n_train]),
            "val": sorted(order[n_train:n_train + n_val]),
            "test": sorted(order[n_train + n_val:]),
        }

    if strategy != "recording":
        raise ValueError(f"Unsupported split strategy: {strategy}")

    groups: Dict[str, List[int]] = defaultdict(list)
    for index, (_, _, meta) in enumerate(samples):
        groups[str(meta["recording_id"])].append(index)
    if len(groups) < 3:
        raise ValueError("Recording split needs at least three recovered recording segments")

    recording_ids = sorted(groups)
    rng.shuffle(recording_ids)
    result: Dict[str, List[int]] = {name: [] for name in names}
    # Reserve one complete recording for each hold-out split before filling train.
    result["test"].extend(groups[recording_ids.pop()])
    result["val"].extend(groups[recording_ids.pop()])
    targets = {"train": 0.8 * len(samples), "val": 0.1 * len(samples), "test": 0.1 * len(samples)}
    for recording_id in recording_ids:
        split = max(names, key=lambda name: targets[name] - len(result[name]))
        result[split].extend(groups[recording_id])
    return {name: sorted(indices) for name, indices in result.items()}


def build_and_save(config: Mapping[str, Any]) -> Dict[str, Any]:
    """Build the configured NGSIM scenes, split them, and emit trainer caches."""
    common = config["common"]
    samples = NGSIMBuilder(config).build_samples()
    splits = assign_splits(
        samples, str(common.get("split_strategy", "recording")), int(common.get("split_seed", 42))
    )
    return save_datasets(samples, splits, config)


def build_random_cache_from_existing(
    source_dir: str | Path, config: Mapping[str, Any]
) -> Dict[str, Any]:
    """Re-split a canonical NGSIM cache without parsing the raw CSV again.

    The existing prediction tensors contain every valid scene, standardized with
    one shared affine transform.  Repartitioning that tensor and standardizing
    again is algebraically equivalent to reconstructing every raw scene and
    recomputing Z-score statistics, while avoiding a second high-memory CSV
    parse on a busy shared server.
    """
    source_dir = Path(source_dir)
    common = config["common"]
    output_dir = Path(common["data_dir"])
    if output_dir.resolve() == source_dir.resolve():
        raise ValueError("The random cache output directory must differ from the source cache")

    source_stats = joblib.load(source_dir / "pred" / "norm_stats.pkl")
    source_splits = ("train", "val", "test")
    source_lengths: List[int] = []
    source_shape: Tuple[int, int, int] | None = None
    for split in source_splits:
        dataset = joblib.load(source_dir / "pred" / f"{split}_loader.pkl")
        source_lengths.append(len(dataset))
        if source_shape is None:
            source_shape = tuple(dataset[0][0].shape)
        del dataset
        gc.collect()

    total = sum(source_lengths)
    if source_shape is None:
        raise ValueError("The source cache is empty")
    N, T, D = source_shape
    if (N, T, D) != (int(common["N"]), int(common["T"]), int(common["D"])):
        raise ValueError("Source cache shape does not match the requested random-split configuration")

    output_dir.mkdir(parents=True, exist_ok=True)
    work_trajs = output_dir / ".random_source_trajs.dat"
    work_masks = output_dir / ".random_source_masks.dat"
    source_trajs = np.memmap(work_trajs, dtype=np.float32, mode="w+", shape=(total, N, T, D))
    source_masks = np.memmap(work_masks, dtype=np.bool_, mode="w+", shape=(total, N, T))
    source_metas: List[Dict[str, Any] | None] = []
    offset = 0
    for split, count in zip(source_splits, source_lengths):
        dataset = joblib.load(source_dir / "pred" / f"{split}_loader.pkl")
        if len(dataset) != count:
            raise RuntimeError("NGSIM source cache changed while it was being re-split")
        count = len(dataset)
        source_trajs[offset:offset + count] = dataset.tensors[0].cpu().numpy()
        source_masks[offset:offset + count] = dataset.tensors[1].cpu().numpy()
        batches = joblib.load(source_dir / "pred" / f"{split}_meta.pkl")
        flattened = [meta for batch in batches for meta in batch]
        source_metas.extend(flattened + [None] * (count - len(flattened)))
        offset += count
        del dataset
        gc.collect()
    if total != len(source_metas):
        raise RuntimeError("NGSIM source cache tensors and metadata have inconsistent lengths")
    source_trajs.flush()
    source_masks.flush()

    splits = _random_split_indices(total, int(common.get("split_seed", 42)))
    norm_mean, norm_std = _masked_mean_std(source_trajs, source_masks, splits["train"])
    norm_stats = _compose_physical_norm_stats(source_stats, norm_mean, norm_std)
    pred_dir = output_dir / "pred"
    rebuild_dir = output_dir / "rebuild"
    pred_dir.mkdir(parents=True, exist_ok=True)
    rebuild_dir.mkdir(parents=True, exist_ok=True)

    batch_size = int(common["B"])
    train_set, train_metas = _materialize_random_split(
        source_trajs, source_masks, source_metas, splits["train"], norm_mean, norm_std, norm_stats
    )
    val_set, val_metas = _materialize_random_split(
        source_trajs, source_masks, source_metas, splits["val"], norm_mean, norm_std, norm_stats
    )
    test_set, test_metas = _materialize_random_split(
        source_trajs, source_masks, source_metas, splits["test"], norm_mean, norm_std, norm_stats
    )
    _dump_prediction_cache(pred_dir, train_set, train_metas, val_set, val_metas, test_set, test_metas, batch_size)
    _dump_rebuild_cache(
        rebuild_dir,
        ConcatDataset([train_set, val_set]),
        train_metas + val_metas,
        test_set,
        test_metas,
        batch_size,
    )
    joblib.dump(norm_stats, pred_dir / "norm_stats.pkl")

    manifest = _build_manifest_from_metas(source_metas, splits, common)
    (output_dir / "split_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    del train_set, val_set, test_set, source_trajs, source_masks
    gc.collect()
    work_trajs.unlink(missing_ok=True)
    work_masks.unlink(missing_ok=True)
    return manifest


def _random_split_indices(total: int, seed: int) -> Dict[str, List[int]]:
    if total < 3:
        raise ValueError("At least three scenarios are required to create train/val/test splits")
    order = np.random.default_rng(seed).permutation(total).tolist()
    n_val = max(1, int(round(total * 0.1)))
    n_test = max(1, int(round(total * 0.1)))
    n_train = total - n_val - n_test
    return {
        "train": order[:n_train],
        "val": order[n_train:n_train + n_val],
        "test": order[n_train + n_val:],
    }


def _masked_mean_std(
    trajs: np.memmap, masks: np.memmap, indices: Sequence[int], block_size: int = 256
) -> Tuple[np.ndarray, np.ndarray]:
    count = 0
    total = np.zeros(6, dtype=np.float64)
    total_sq = np.zeros(6, dtype=np.float64)
    for offset in range(0, len(indices), block_size):
        selected = indices[offset:offset + block_size]
        values = np.asarray(trajs[selected])[~np.asarray(masks[selected])]
        if values.size == 0:
            continue
        count += len(values)
        total += values.sum(axis=0, dtype=np.float64)
        total_sq += np.square(values, dtype=np.float64).sum(axis=0, dtype=np.float64)
    if count < 2:
        raise ValueError("The random training split has insufficient valid trajectory points")
    mean = total / count
    variance = np.maximum((total_sq - count * np.square(mean)) / (count - 1), 1e-12)
    return mean.astype(np.float32), np.sqrt(variance).astype(np.float32)


def _compose_physical_norm_stats(
    source_stats: Mapping[str, Any], normalized_mean: np.ndarray, normalized_std: np.ndarray
) -> Dict[str, Any]:
    physical_mean = np.concatenate((
        np.asarray(source_stats["pos_mean"]), np.asarray(source_stats["vel_mean"]),
        np.asarray(source_stats["acc_mean"]),
    ))
    physical_std = np.concatenate((
        np.asarray(source_stats["pos_std"]), np.asarray(source_stats["vel_std"]),
        np.asarray(source_stats["acc_std"]),
    ))
    mean = normalized_mean * physical_std + physical_mean
    std = np.maximum(normalized_std * physical_std, 1e-8)
    return {
        "pos_mean": mean[:2], "pos_std": std[:2],
        "vel_mean": mean[2:4], "vel_std": std[2:4],
        "acc_mean": mean[4:6], "acc_std": std[4:6],
        "norm_method": "zscore",
    }


def _materialize_random_split(
    source_trajs: np.memmap,
    source_masks: np.memmap,
    source_metas: Sequence[Dict[str, Any] | None],
    indices: Sequence[int],
    normalized_mean: np.ndarray,
    normalized_std: np.ndarray,
    norm_stats: Mapping[str, Any],
    block_size: int = 256,
) -> Tuple[TensorDataset, List[Dict[str, Any]]]:
    N, T, D = source_trajs.shape[1:]
    trajs = np.empty((len(indices), N, T, D), dtype=np.float32)
    masks = np.empty((len(indices), N, T), dtype=np.bool_)
    for offset in range(0, len(indices), block_size):
        selected = indices[offset:offset + block_size]
        stop = offset + len(selected)
        trajs[offset:stop] = source_trajs[selected]
        masks[offset:stop] = source_masks[selected]
    trajs -= normalized_mean.reshape(1, 1, 1, D)
    trajs /= normalized_std.reshape(1, 1, 1, D)
    metas = [_with_random_norm(meta, norm_stats) for meta in (source_metas[index] for index in indices)]
    return TensorDataset(torch.from_numpy(trajs), torch.from_numpy(masks)), metas


def _with_random_norm(meta: Dict[str, Any] | None, norm_stats: Mapping[str, Any]) -> Dict[str, Any]:
    if meta is None:
        meta = {"centerPoint": np.zeros(2, dtype=np.float32), "recording_id": "metadata-dropped"}
    else:
        meta = copy.deepcopy(meta)
    meta["norm_stats"] = norm_stats
    meta["norm_method"] = "zscore"
    return meta


def _build_manifest_from_metas(
    metas: Sequence[Dict[str, Any] | None], splits: Mapping[str, Sequence[int]], common: Mapping[str, Any]
) -> Dict[str, Any]:
    return {
        "strategy": "random",
        "seed": int(common.get("split_seed", 42)),
        "samples": {name: len(indices) for name, indices in splits.items()},
        "recordings": {
            name: sorted({
                str(metas[index].get("recording_id", "metadata-dropped"))
                for index in indices if metas[index] is not None
            })
            for name, indices in splits.items()
        },
    }


def save_datasets(
    samples: Sequence[SceneSample], splits: Mapping[str, Sequence[int]], config: Mapping[str, Any]
) -> Dict[str, Any]:
    """Write exactly the pickle layout consumed by RebuildTrainer and PredTrainer."""
    common = config["common"]
    output_dir = Path(common["data_dir"])
    pred_dir = output_dir / "pred"
    rebuild_dir = output_dir / "rebuild"
    pred_dir.mkdir(parents=True, exist_ok=True)
    rebuild_dir.mkdir(parents=True, exist_ok=True)

    def materialize(indices: Sequence[int]) -> Tuple[torch.Tensor, torch.Tensor, List[Dict[str, Any]]]:
        if not indices:
            raise ValueError("Every split must contain at least one scenario")
        trajs = torch.from_numpy(np.stack([samples[index][0] for index in indices]).astype(np.float32))
        masks = torch.from_numpy(np.stack([samples[index][1] for index in indices]).astype(np.bool_))
        metas = [copy.deepcopy(samples[index][2]) for index in indices]
        return trajs, masks, metas

    train_trajs, train_masks, train_metas = materialize(splits["train"])
    val_trajs, val_masks, val_metas = materialize(splits["val"])
    test_trajs, test_masks, test_metas = materialize(splits["test"])
    norm_stats = compute_norm_stats(train_trajs, train_masks)
    for trajs, masks in ((train_trajs, train_masks), (val_trajs, val_masks), (test_trajs, test_masks)):
        apply_zscore_norm(trajs, masks, norm_stats)
    for metas in (train_metas, val_metas, test_metas):
        for meta in metas:
            meta["norm_stats"] = norm_stats
            meta["norm_method"] = "zscore"

    batch_size = int(common["B"])
    train_set = TensorDataset(train_trajs, train_masks)
    val_set = TensorDataset(val_trajs, val_masks)
    test_set = TensorDataset(test_trajs, test_masks)
    _dump_prediction_cache(pred_dir, train_set, train_metas, val_set, val_metas, test_set, test_metas, batch_size)
    _dump_rebuild_cache(
        rebuild_dir,
        ConcatDataset([train_set, val_set]),
        train_metas + val_metas,
        test_set,
        test_metas,
        batch_size,
    )
    joblib.dump(norm_stats, pred_dir / "norm_stats.pkl")

    manifest = _build_manifest(samples, splits, common)
    (output_dir / "split_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def _dump_prediction_cache(
    pred_dir: Path,
    train_set: ConcatDataset,
    train_metas: List[Dict[str, Any]],
    val_set: TensorDataset,
    val_metas: List[Dict[str, Any]],
    test_set: TensorDataset,
    test_metas: List[Dict[str, Any]],
    batch_size: int,
) -> None:
    joblib.dump(train_set, pred_dir / "train_loader.pkl")
    joblib.dump(_batch_metas(train_metas, batch_size), pred_dir / "train_meta.pkl")
    joblib.dump(val_set, pred_dir / "val_loader.pkl")
    joblib.dump(_batch_metas(val_metas, batch_size), pred_dir / "val_meta.pkl")
    joblib.dump(test_set, pred_dir / "test_loader.pkl")
    joblib.dump(_batch_metas(test_metas, batch_size), pred_dir / "test_meta.pkl")


def _dump_rebuild_cache(
    rebuild_dir: Path,
    train_set: TensorDataset,
    train_metas: List[Dict[str, Any]],
    test_set: TensorDataset,
    test_metas: List[Dict[str, Any]],
    batch_size: int,
) -> None:
    joblib.dump(train_set, rebuild_dir / "train_loader.pkl")
    joblib.dump(_batch_metas(train_metas, batch_size), rebuild_dir / "train_meta.pkl")
    joblib.dump(test_set, rebuild_dir / "val_loader.pkl")
    joblib.dump(_batch_metas(test_metas, batch_size), rebuild_dir / "val_meta.pkl")


def _batch_metas(metas: Sequence[Dict[str, Any]], batch_size: int) -> List[List[Dict[str, Any]]]:
    batches = [list(metas[offset:offset + batch_size]) for offset in range(0, len(metas), batch_size)]
    return [batch for batch in batches if len(batch) == batch_size]


def _build_manifest(
    samples: Sequence[SceneSample], splits: Mapping[str, Sequence[int]], common: Mapping[str, Any]
) -> Dict[str, Any]:
    return {
        "strategy": common.get("split_strategy", "recording"),
        "seed": int(common.get("split_seed", 42)),
        "samples": {name: len(indices) for name, indices in splits.items()},
        "recordings": {
            name: sorted({str(samples[index][2]["recording_id"]) for index in indices})
            for name, indices in splits.items()
        },
    }

"""Recording-isolated highD cache writer for both MGS training stages."""
import csv
import hashlib
import json
import pickle
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset

from highd.causal_features import (
    COLUMNS, FEATURE_VERSION, REGIONS, Track, build_history, future_centers, window_starts,
)

SMOKE_LIMIT = 513
FORMAT = "highd_tensor_dataset_v1"
SPLITS = ("train", "val", "test")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def _write_json(path, obj):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, indent=2, sort_keys=True, allow_nan=False)


def _freeze(path, expected):
    if not path.exists():
        _write_json(path, expected)
    actual = json.loads(path.read_text(encoding="utf-8"))
    if actual != expected:
        raise ValueError(f"Data differs from frozen {path}. Use a fresh run directory.")
    return actual


def check_split(split, smoke):
    if smoke:
        if split != {"train":[1], "val":[2]}:
            raise ValueError("Smoke requires only train 01, val 02")
        return
    if set(split) != set(SPLITS):
        raise ValueError("Expected train, val and test")
    ids = [i for name in SPLITS for i in split[name]]
    if (sorted(ids) != list(range(1, 61)) or split["val"] != [2,5,9,23,56,59]
            or split["test"] != [3,6,10,24,57,60]):
        raise ValueError("Expected fixed, disjoint highD recording split 48/6/6")


def inventory(raw, split_file, smoke, stride):
    """Recheck inputs on every build. Smoke never opens held-out CSVs."""
    locations = defaultdict(list)
    hashes, capacity = {}, {}
    for rid in range(1, 3 if smoke else 61):
        paths = [raw / f"{rid:02d}_{s}.csv" for s in ("tracks","tracksMeta","recordingMeta")]
        for path in paths:
            if not path.stat().st_size:
                raise ValueError(f"Empty raw file: {path}")
            hashes[path.name] = sha256(path)
        with paths[2].open(encoding="utf-8-sig", newline="") as f:
            info, = csv.DictReader(f)
        if int(info["id"]) != rid or float(info["frameRate"]) != 25:
            raise ValueError(f"Unexpected recording ID or frame rate: {paths[2]}")
        locations[int(info["locationId"])].append(rid)
        with paths[1].open(encoding="utf-8-sig", newline="") as f:
            capacity[rid] = sum(max(0,1+(int(row["numFrames"])-201)//stride)
                                for row in csv.DictReader(f))
    if smoke:
        split = {"train":[1], "val":[2]}
    else:
        val = sorted(ids[-2] for ids in locations.values())
        test = sorted(ids[-1] for ids in locations.values())
        split = {"train":sorted(set(range(1,61))-set(val+test)), "val":val, "test":test}
    check_split(split, smoke)
    split_file.parent.mkdir(parents=True, exist_ok=True)
    split = _freeze(split_file, split)
    raw_file = split_file.with_name("raw_sha256.json")
    _freeze(raw_file, hashes)
    loc = {rid:location for location, ids in locations.items() for rid in ids}
    return split, capacity, loc, sha256(raw_file)


def fit_train_history(raw, missing):
    """Two-pass population moments in float64, using only valid train histories."""
    def chunks():
        for i in range(0,len(raw),2048):
            h = raw[i:i+2048,:,:15]
            yield h[~missing[i:i+2048,:,:15]].double()

    total = torch.zeros(6, dtype=torch.float64)
    n = 0
    for part in chunks():
        total += part.sum(0)
        n += len(part)
    if n < 2:
        raise ValueError("Insufficient valid train history")
    mu = total/n
    variance = sum((x-mu).square().sum(0) for x in chunks()) / n
    sd = variance.sqrt()
    if not torch.isfinite(sd).all() or (sd < 1e-8).any():
        raise ValueError("Invalid highD train statistics, check channels and units")
    return mu.float(), sd.float(), n


def normalize_batch(raw, missing, mu, sd):
    if (raw.shape[1:] != (11,40,6) or missing.dtype != torch.bool
            or missing.shape != raw.shape[:-1] or missing[:,0].any()
            or not missing[:,1:,15:].all()):
        raise ValueError("Invalid highD tensor shape or mask")
    out = torch.zeros_like(raw)
    h = (raw[:,:,:15] - mu)/sd
    out[:,:,:15] = h.masked_fill(missing[:,:,:15,None], 0)
    out[:,0,15:,:2] = (raw[:,0,15:,:2] - mu[:2])/sd[:2]
    if not torch.isfinite(out).all():
        raise ValueError("Nonfinite normalized highD features")
    return out


def _statistics(x, mask, fingerprints):
    mu, sd, valid = fit_train_history(x,mask)
    stats = dict(fingerprints, norm_method="zscore", ddof=0,
                 feature_order=["x","y","vx","vy","ax","ay"],
                 units=["m","m","m/s","m/s","m/s^2","m/s^2"],
                 sample_count=len(x), valid_points=valid, fit="valid train history only")
    for j, name in enumerate(("pos","vel","acc")):
        stats[name+"_mean"] = mu[2*j:2*j+2].tolist()
        stats[name+"_std"] = sd[2*j:2*j+2].tolist()
    return mu, sd, stats


class Scenario:
    """Read one recording at a time. Each neighbor lookup stays within this record."""
    def __init__(self, common):
        self.record_dir = Path(common["raw_data_dir"])/"data"
        self.stride = common["window_stride_frames"]

    def read_records(self, rid):
        # Read just the columns used by the causal pipeline, no CLI or GUI imports.
        base = self.record_dir
        static = pd.read_csv(base/f"{rid:02d}_tracksMeta.csv",
                             usecols=["id","numFrames","initialFrame","finalFrame"])
        if static["id"].duplicated().any():
            raise ValueError(f"Duplicate metadata ID in recording {rid}")
        by_id = {int(row.id):row for row in static.itertuples()}
        df = pd.read_csv(base/f"{rid:02d}_tracks.csv", usecols=["id",*COLUMNS,*REGIONS],
                         dtype={key:"int64" for key in ("id","frame",*REGIONS)})
        if not pd.MultiIndex.from_frame(df[["id","frame"]]).is_monotonic_increasing:
            df.sort_values(["id","frame"], inplace=True)
        data = df[list(COLUMNS)].to_numpy(dtype=np.float64)
        relations = df[list(REGIONS)].to_numpy(dtype=np.int64)
        ids = df["id"].to_numpy()
        edges = np.r_[0, np.flatnonzero(np.diff(ids)) + 1, len(ids)]
        record = {}
        for a, b in zip(edges,edges[1:]):
            tid = int(ids[a])
            meta = by_id[tid]
            if (meta.numFrames != b-a or meta.initialFrame != data[a,0]
                    or meta.finalFrame != data[b-1,0]):
                raise ValueError(f"tracksMeta mismatch at {rid}/{tid}")
            record[tid] = Track(data[a:b],relations[a:b])
        if record.keys() != by_id.keys():
            raise ValueError(f"Track ID mismatch in recording {rid}")
        return record

    def build_scenarios(self, rid, location, audit):
        record = self.read_records(rid)
        for tid, target in record.items():
            audit["tracks_read"] += 1
            audit["gaps"] += len(target.starts)-1
            found = False
            for start in window_starts(target.frames,self.stride):
                found = True
                f = int(target.frames[start+75])
                h, mask, origin, ids, counts = build_history(record, tid, f)
                future = future_centers(target.data[start+76:start+201], f, origin)
                audit.update(counts)
                meta = dict(recordID=rid, locationID=location, trackID=tid, f=f,
                            frame_first=f-75, row_first=start, centerPoint=origin.tolist(),
                            neighbor_ids=ids, neighbor_counts=counts,
                            history_frames=list(range(f-70,f+1,5)),
                            future_frames=list(range(f+5,f+126,5)),
                            feature_version=FEATURE_VERSION, norm_method="zscore")
                yield h, mask, future, meta
            if not found:
                audit["tracks_without_window"] += 1


def _save(path, value):
    """Round-trip the newly written local file before publishing a manifest."""
    with path.open("xb") as stream:
        pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL)
    with path.open("rb") as stream:
        loaded = pickle.load(stream)
    if isinstance(value, TensorDataset):
        equal = len(loaded.tensors) == 2 and all(
            torch.equal(a,b) for a,b in zip(value.tensors, loaded.tensors))
    else:
        equal = loaded == value
    if not equal:
        raise IOError(f"Cache readback failed: {path}")


def _source_hash():
    root = Path(__file__).resolve().parents[1]
    return hashlib.sha256("".join(sha256(root/path) for path in (
        "build_data.py", "highd/my_highd.py", "highd/causal_features.py"
    )).encode()).hexdigest()


def _verify_existing(dest, fingerprints, names):
    manifest = json.loads((dest/"cache_manifest.json").read_text(encoding="utf-8"))
    if (any(manifest[k] != value for k,value in fingerprints.items())
            or manifest["format"] != FORMAT or set(manifest["files"]) != names):
        raise ValueError(f"Cache version mismatch at {dest}. Choose another data_dir.")
    for name, expected in manifest["files"].items():
        if sha256(dest/name) != expected:
            raise ValueError(f"Corrupted cache file: {dest/name}")
    return manifest


class DataSet:
    """Build each partition once. Rebuild receives only a contiguous history copy."""
    def __init__(self, config):
        common = config["common"]
        self.scenarios = Scenario(common)
        self.dest = Path(common["data_dir"])
        self.smoke = common["smoke"]
        split_file = Path(common["split_file"])
        self.split, self.capacity, self.locations, raw_hash = inventory(
            self.scenarios.record_dir, split_file, self.smoke, self.scenarios.stride)
        self.fingerprints = dict(split_sha256=sha256(split_file), raw_sha256=raw_hash,
                                 source_sha256=_source_hash(), feature_version=FEATURE_VERSION,
                                 window_stride_frames=self.scenarios.stride, smoke=self.smoke)

    def _collect(self, part):
        ids = self.split[part]
        n = sum(self.capacity[rid] for rid in ids)
        if self.smoke:
            n = min(SMOKE_LIMIT,n)
        x = np.zeros((n,11,40,6), dtype=np.float32)
        mask = np.ones((n,11,40), dtype=bool)
        dense = np.empty((n,125,2), dtype=np.float32) if part != "train" else None
        metas, audit = [], Counter()
        keys = set()
        for rid in ids:
            before = len(metas)
            for h, missing, future, meta in self.scenarios.build_scenarios(
                    rid, self.locations[rid], audit):
                key = (meta["recordID"],meta["trackID"],meta["f"])
                if key in keys or key[0] != rid:
                    raise ValueError(f"Invalid sample key: {key}")
                keys.add(key)
                i = len(metas)
                x[i,:,:15], mask[i,:,:15] = h, missing
                x[i,0,15:,:2], mask[i,0,15:] = future[4::5], False
                if dense is not None:
                    dense[i] = future
                metas.append(meta)
                if self.smoke and len(metas) >= SMOKE_LIMIT:
                    break
            print(f"  {part} {rid:02d}  {len(metas)-before} windows", flush=True)
        m = len(metas)
        if not m:
            raise ValueError(f"Empty partition: {part}")
        audit["skipped_by_gaps"] = n-m
        audit["missing_history"] = int(mask[:m,:,:15].sum())
        audit["valid_history"] = m*11*15-audit["missing_history"]
        audit["positive_vx"] = int((x[:m,0,14,2] > 0).sum())
        audit["negative_vx"] = int((x[:m,0,14,2] < 0).sum())
        audit["peak_abs_ax_ay"] = np.abs(x[:m,0,:15,4:6]).max(axis=(0,1)).tolist()
        if dense is not None:
            np.save(self.root/"pred"/f"{part}_future.npy",dense[:m], allow_pickle=False)
        if part == "val":
            np.save(self.root/"pred"/"val_history.npy",x[:m,:,:15], allow_pickle=False)
        return torch.from_numpy(x[:m]), torch.from_numpy(mask[:m]), metas, dict(audit)

    def _write(self, part, index):
        x, mask, metas, audit = self._collect(part)
        pred = self.root/"pred"
        if part == "train":
            self.mu, self.sd, self.stats = _statistics(x, mask, self.fingerprints)
            _write_json(pred/"norm_stats.json",self.stats)
            _save(pred/"norm_stats.pkl",self.stats)
            print("Train history statistics:", self.stats, flush=True)
        for i in range(0,len(x),2048):
            x[i:i+2048] = normalize_batch(x[i:i+2048],mask[i:i+2048],self.mu,self.sd)
        for m in metas:
            m["norm_stats"] = self.stats
            index.writerow([part,m["recordID"],m["trackID"],m["f"],m["frame_first"],
                            m["locationID"],*m["centerPoint"]," ".join(map(str,m["neighbor_ids"]))])
        _save(pred/f"{part}_loader.pkl",TensorDataset(x,mask))
        _save(pred/f"{part}_meta.pkl",metas)
        if part != "test":
            rebuild = self.root/"rebuild"
            history = TensorDataset(x[:,:,:15].contiguous(),mask[:,:,:15].contiguous())
            _save(rebuild/f"{part}_loader.pkl",history)
            _save(rebuild/f"{part}_meta.pkl",metas)
        return len(metas), audit

    def build_dataset(self):
        """Validate existing cache, or atomically publish a new one after readback."""
        names = {"pred/norm_stats.json","pred/norm_stats.pkl","sample_index.csv",
                 "pred/val_history.npy","pred/val_future.npy"}
        for part in self.split:
            if part == "test":
                names.add("pred/test_future.npy")
            for stage in (["pred"] if part=="test" else ["pred","rebuild"]):
                names.update(f"{stage}/{part}_{item}.pkl" for item in ("loader","meta"))
        if self.dest.exists() and any(self.dest.iterdir()):
            return _verify_existing(self.dest,self.fingerprints,names)
        self.dest.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.dest.parent,prefix=".build-") as temp:
            self.root = Path(temp)/"cache"
            (self.root/"pred").mkdir(parents=True)
            (self.root/"rebuild").mkdir()
            counts, audit = {}, {}
            with (self.root/"sample_index.csv").open("x",encoding="utf-8",newline="") as f:
                index = csv.writer(f)
                index.writerow(["split","recordID","trackID","f","frame_first","locationID",
                                "center_x","center_y","neighbor_ids"])
                # JSON keys may be sorted alphabetically; always fit train before any other split.
                for part in SPLITS:
                    if part in self.split:
                        counts[part], audit[part] = self._write(part,index)
            files = {name:sha256(self.root/name) for name in sorted(names)}
            manifest = dict(self.fingerprints, format=FORMAT, counts=counts, files=files,
                            audit=audit, norm_sha256=files["pred/norm_stats.json"])
            _write_json(self.root/"cache_manifest.json",manifest)
            self.root.rename(self.dest)
            return manifest

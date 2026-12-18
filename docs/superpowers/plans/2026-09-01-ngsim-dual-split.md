# NGSIM Dual-Split Training Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build reproducible NGSIM scene caches for recording-level and random splits, then train the no-map HighD-compatible model on separate CUDA devices.

**Architecture:** `ngsim/dataset.py` owns parsing, canonicalization, smoothing, scene creation, splitting, normalization, and cache emission. `build_ng_data.py` is the CLI boundary. Two YAML configurations point the existing trainers to disjoint caches, logs, and devices; no model or trainer interface changes are required.

**Tech Stack:** Python 3.10, pandas, NumPy, SciPy, PyTorch, scikit-learn/joblib, unittest, PyYAML.

---

### Task 1: Establish regression tests for the NGSIM contract

**Files:**
- Create: `tests/test_ngsim_dataset.py`
- Create: `ngsim/__init__.py`
- Create: `ngsim/dataset.py`

- [ ] **Step 1: Write the failing test**

```python
def test_builder_deduplicates_smooths_and_aligns_center_and_neighbor(tmp_path):
    raw_path = tmp_path / "mini_ngsim.csv"
    _write_rows(raw_path, duplicate_first_row=True)
    builder = NGSIMBuilder(_config(raw_path, tmp_path / "out"))
    samples = builder.build_samples()
    traj, mask, meta = samples[0]
    assert traj.shape == (3, 8, 6)
    assert not mask[0].any()
    assert mask[1, 6:].all()
    np.testing.assert_allclose(meta["centerPoint"], [2.1336, 0.3048])
```

Also assert that `assign_splits(..., "recording")` has disjoint recording identifiers, while repeated calls to `assign_splits(..., "random")` with seed 42 yield equal index lists.

- [ ] **Step 2: Run test to verify it fails**

Run: `conda run -n MGS python -m unittest tests.test_ngsim_dataset -v`

Expected: FAIL because `ngsim.dataset` does not exist.

- [ ] **Step 3: Implement the minimal NGSIM builder**

```python
FT_TO_M = 0.3048

class NGSIMBuilder:
    def build_samples(self):
        records = self._read_records()
        return [sample for _, frame in records.groupby("recording_id", sort=True)
                for sample in self._build_recording_samples(frame)]
```

`_read_records` shall load only the required NGSIM columns, coerce numeric fields, reject invalid rows, deduplicate `(recording_id, Vehicle_ID, Frame_ID)`, convert `Local_Y/Local_X` to metric `x/y`, and set `recording_id` from location and 15-minute time buckets. `_build_recording_samples` shall require 80 consecutive 10-Hz target frames, use Savitzky–Golay positions and derived derivatives, select relationship then geometric neighbors, and produce fixed `(N,T,6)` / `(N,T)` arrays.

- [ ] **Step 4: Run test to verify it passes**

Run: `conda run -n MGS python -m unittest tests.test_ngsim_dataset -v`

Expected: PASS with all NGSIM test cases green.

- [ ] **Step 5: Commit**

```bash
git add ngsim/__init__.py ngsim/dataset.py tests/test_ngsim_dataset.py
git commit -m "feat: build aligned NGSIM interaction scenes"
```

### Task 2: Emit trainer-compatible dual-split caches

**Files:**
- Modify: `ngsim/dataset.py`
- Create: `build_ng_data.py`
- Modify: `tests/test_ngsim_dataset.py`

- [ ] **Step 1: Write the failing test**

```python
def test_save_datasets_writes_compatible_pickles_and_auditable_manifest(tmp_path):
    config = _config(tmp_path / "mini_ngsim.csv", tmp_path / "recording")
    build_and_save(config)
    assert (tmp_path / "recording/pred/train_loader.pkl").exists()
    assert (tmp_path / "recording/rebuild/train_loader.pkl").exists()
    manifest = json.loads((tmp_path / "recording/split_manifest.json").read_text())
    assert manifest["strategy"] == "recording"
    assert set(manifest["recordings"]["train"]).isdisjoint(manifest["recordings"]["test"])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `conda run -n MGS python -m unittest tests.test_ngsim_dataset.NGSIMCacheTest -v`

Expected: FAIL because `build_and_save` is not defined.

- [ ] **Step 3: Implement cache emission and CLI**

```python
def build_and_save(config):
    samples = NGSIMBuilder(config).build_samples()
    split_indices = assign_splits(samples, config["common"]["split_strategy"],
                                  config["common"]["split_seed"])
    return save_datasets(samples, split_indices, config)
```

`save_datasets` shall calculate Z-score statistics solely from the prediction-train tensor, normalize all three prediction splits, add the shared stats to metadata, write the six `pred/` pickles and four `rebuild/` pickles expected by existing trainers, and write a JSON manifest. `build_ng_data.py` shall load the selected YAML configuration, call `build_and_save`, and print sample and split diagnostics.

- [ ] **Step 4: Run test to verify it passes**

Run: `conda run -n MGS python -m unittest tests.test_ngsim_dataset -v`

Expected: PASS; emitted tensor and mask shapes are `(samples, 3, 8, 6)` and `(samples, 3, 8)` in the fixture.

- [ ] **Step 5: Commit**

```bash
git add ngsim/dataset.py build_ng_data.py tests/test_ngsim_dataset.py
git commit -m "feat: add NGSIM split caches and build CLI"
```

### Task 3: Add no-map training configurations

**Files:**
- Create: `config_ng.yaml`
- Create: `config_ng_random.yaml`
- Modify: `tests/test_ngsim_dataset.py`

- [ ] **Step 1: Write the failing test**

```python
def test_ngsim_configs_use_disjoint_outputs_no_map_and_distinct_devices():
    recording = load_config("config_ng.yaml")
    random = load_config("config_ng_random.yaml")
    assert recording["common"]["use_lanes"] is False
    assert recording["pred"]["multi_modal"] is False
    assert recording["common"]["data_dir"] != random["common"]["data_dir"]
    assert recording["rebuild"]["device_str"] != random["rebuild"]["device_str"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `conda run -n MGS python -m unittest tests.test_ngsim_dataset.NGSIMConfigTest -v`

Expected: FAIL because both configuration files are absent.

- [ ] **Step 3: Create the configurations**

```yaml
common:
  raw_data_path: "/data/wyf/NGSIM/NGSIM.csv"
  sampling_frequency: 10
  downsampling_rate: 1
  his_horizon: 3
  fut_horizon: 5
  Th: 30
  Tf: 50
  T: 80
  D: 6
  N: 11
  use_lanes: false
  split_strategy: recording
  smooth_window: 7
  smooth_polyorder: 2
```

Use `cuda:0` with `/data/wyf/NGSIM/processed_recording` and `./log/ngsim_recording` in `config_ng.yaml`; use `cuda:1` with `/data/wyf/NGSIM/processed_random` and `./log/ngsim_random` in `config_ng_random.yaml`. Set rebuild/pred maximum epochs to 15/25 with early stopping.

- [ ] **Step 4: Run test to verify it passes**

Run: `conda run -n MGS python -m unittest tests.test_ngsim_dataset.NGSIMConfigTest -v`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add config_ng.yaml config_ng_random.yaml tests/test_ngsim_dataset.py
git commit -m "config: add no-map NGSIM comparison experiments"
```

### Task 4: Build, audit, and launch both experiments

**Files:**
- Create at runtime: `/data/wyf/NGSIM/processed_recording/**`
- Create at runtime: `/data/wyf/NGSIM/processed_random/**`
- Create at runtime: `log/ngsim_recording/**`, `log/ngsim_random/**`

- [ ] **Step 1: Build both caches**

Run:

```bash
conda run -n MGS python build_ng_data.py --config config_ng.yaml
conda run -n MGS python build_ng_data.py --config config_ng_random.yaml
```

Expected: each command writes `pred/`, `rebuild/`, `norm_stats.pkl`, and `split_manifest.json` under its configured data directory.

- [ ] **Step 2: Audit cache tensors and segment isolation**

Run:

```bash
conda run -n MGS python -m unittest tests.test_ngsim_dataset -v
```

Expected: PASS; recording manifest has no recording identifier in more than one split.

- [ ] **Step 3: Verify CUDA device availability**

Run:

```bash
conda run -n MGS python -c "import torch; assert torch.cuda.device_count() >= 2"
```

Expected: exit 0. If it fails, do not launch training; report the CUDA runtime condition.

- [ ] **Step 4: Launch both full experiments concurrently**

```bash
nohup conda run -n MGS python train.py --config config_ng.yaml all > log/ngsim_recording/launch.log 2>&1 &
nohup conda run -n MGS python train.py --config config_ng_random.yaml all > log/ngsim_random/launch.log 2>&1 &
```

Expected: the recording experiment uses `cuda:0`, the random experiment uses `cuda:1`; each log shows rebuild pretraining before prediction fine-tuning.

- [ ] **Step 5: Commit**

```bash
git add docs/superpowers/specs/2026-09-01-ngsim-dual-split-design.md docs/superpowers/plans/2026-09-01-ngsim-dual-split.md
git commit -m "docs: specify NGSIM dual-split training"
```

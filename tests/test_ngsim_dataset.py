import csv
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from config import load_config
from ngsim.dataset import NGSIMBuilder, assign_splits, build_and_save


FIELDS = [
    "Vehicle_ID", "Frame_ID", "Total_Frames", "Global_Time", "Local_X",
    "Local_Y", "v_Vel", "v_Acc", "Lane_ID", "Preceding", "Following", "Location",
]


def make_config(raw_path, output_dir, *, n=3, th=5, tf=3):
    return {
        "common": {
            "raw_data_path": str(raw_path),
            "data_dir": str(output_dir),
            "sampling_frequency": 10,
            "his_horizon": th / 10,
            "fut_horizon": tf / 10,
            "Th": th,
            "Tf": tf,
            "T": th + tf,
            "N": n,
            "D": 6,
            "B": 1,
            "norm_method": "zscore",
            "split_strategy": "recording",
            "split_seed": 42,
            "recording_duration_ms": 900_000,
            "smooth_window": 5,
            "smooth_polyorder": 2,
            "min_neighbor_history_steps": 2,
        }
    }


def write_rows(
    path, *, duplicate_first_row=True, recording_starts=(0,), local_y_offset=0,
    thousands_format=False,
):
    rows = []
    for start_time in recording_starts:
        for frame in range(8):
            local_y = local_y_offset + frame
            if thousands_format:
                local_y = f"{local_y:,.1f}"
            rows.append({
                "Vehicle_ID": 1, "Frame_ID": frame, "Total_Frames": 8,
                "Global_Time": start_time + frame * 100, "Local_X": 1, "Local_Y": local_y,
                "v_Vel": 10, "v_Acc": 0, "Lane_ID": 2,
                "Preceding": 2, "Following": "", "Location": "us-101",
            })
        for frame in range(6):
            rows.append({
                "Vehicle_ID": 2, "Frame_ID": frame, "Total_Frames": 6,
                "Global_Time": start_time + frame * 100, "Local_X": 2, "Local_Y": 10 + frame,
                "v_Vel": 10, "v_Acc": 0, "Lane_ID": 2,
                "Preceding": "", "Following": 1, "Location": "us-101",
            })
    if duplicate_first_row:
        rows.insert(1, rows[0].copy())
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


class NGSIMBuilderTest(unittest.TestCase):
    def test_builder_accepts_thousands_separated_numeric_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_path = tmp_path / "thousands_ngsim.csv"
            write_rows(raw_path, local_y_offset=1_000, thousands_format=True)

            samples = NGSIMBuilder(make_config(raw_path, tmp_path / "out")).build_samples()

            self.assertEqual(len(samples), 1)
            np.testing.assert_allclose(samples[0][2]["centerPoint"], [1_004 * 0.3048, 1 * 0.3048])

    def test_builder_reads_raw_csv_in_configured_chunks(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_path = tmp_path / "mini_ngsim.csv"
            write_rows(raw_path)
            config = make_config(raw_path, tmp_path / "out")
            config["common"]["read_chunk_rows"] = 2
            with patch("ngsim.dataset.pd.read_csv", wraps=pd.read_csv) as read_csv:
                NGSIMBuilder(config)._read_records()

            self.assertEqual(read_csv.call_args.kwargs.get("chunksize"), 2)
            selector = read_csv.call_args.kwargs["usecols"]
            self.assertFalse(selector("v_Vel"))
            self.assertFalse(selector("v_Acc"))

    def test_builder_deduplicates_smooths_and_aligns_center_and_neighbor(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_path = tmp_path / "mini_ngsim.csv"
            write_rows(raw_path)
            samples = NGSIMBuilder(make_config(raw_path, tmp_path / "out")).build_samples()

            self.assertEqual(len(samples), 1)
            traj, mask, meta = samples[0]
            self.assertEqual(traj.shape, (3, 8, 6))
            self.assertEqual(mask.shape, (3, 8))
            self.assertFalse(mask[0].any())
            self.assertFalse(mask[1, :6].any())
            self.assertTrue(mask[1, 6:].all())
            self.assertTrue(mask[2].all())
            np.testing.assert_allclose(meta["centerPoint"], [4 * 0.3048, 1 * 0.3048])
            np.testing.assert_allclose(traj[0, 4, :2], [0.0, 0.0], atol=1e-6)
            np.testing.assert_allclose(traj[0, :, 2], np.full(8, 3.048), atol=1e-5)

    def test_split_strategies_are_reproducible_and_keep_recordings_disjoint(self):
        samples = [
            (np.zeros((1, 1, 6), dtype=np.float32), np.zeros((1, 1), dtype=bool),
             {"recording_id": f"recording-{index // 2}"})
            for index in range(12)
        ]

        recording = assign_splits(samples, "recording", seed=42)
        random_one = assign_splits(samples, "random", seed=42)
        random_two = assign_splits(samples, "random", seed=42)

        self.assertEqual(random_one, random_two)
        recording_sets = {
            name: {samples[index][2]["recording_id"] for index in indices}
            for name, indices in recording.items()
        }
        self.assertTrue(recording_sets["train"].isdisjoint(recording_sets["val"]))
        self.assertTrue(recording_sets["train"].isdisjoint(recording_sets["test"]))
        self.assertTrue(recording_sets["val"].isdisjoint(recording_sets["test"]))


class NGSIMCacheTest(unittest.TestCase):
    def test_random_cache_can_be_rebuilt_from_an_existing_canonical_cache(self):
        from ngsim.dataset import build_random_cache_from_existing

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_path = tmp_path / "mini_ngsim.csv"
            write_rows(raw_path, recording_starts=(0, 900_000, 1_800_000))
            source_config = make_config(raw_path, tmp_path / "recording", n=3, th=5, tf=3)
            build_and_save(source_config)
            random_config = make_config(raw_path, tmp_path / "random", n=3, th=5, tf=3)
            random_config["common"]["split_strategy"] = "random"

            manifest = build_random_cache_from_existing(tmp_path / "recording", random_config)

            self.assertEqual(manifest["strategy"], "random")
            self.assertEqual(manifest["samples"], {"train": 1, "val": 1, "test": 1})
            random_train = joblib.load(tmp_path / "random/pred/train_loader.pkl")
            self.assertEqual(tuple(random_train[0][0].shape), (3, 8, 6))

    def test_build_and_save_writes_compatible_pickles_and_auditable_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_path = tmp_path / "mini_ngsim.csv"
            write_rows(raw_path, recording_starts=(0, 900_000, 1_800_000))
            config = make_config(raw_path, tmp_path / "recording", n=3, th=5, tf=3)
            manifest = build_and_save(config)

            output_dir = tmp_path / "recording"
            self.assertTrue((output_dir / "pred/train_loader.pkl").exists())
            self.assertTrue((output_dir / "rebuild/train_loader.pkl").exists())
            pred_train = joblib.load(output_dir / "pred/train_loader.pkl")
            pred_val = joblib.load(output_dir / "pred/val_loader.pkl")
            rebuild_train = joblib.load(output_dir / "rebuild/train_loader.pkl")
            self.assertEqual(len(rebuild_train), len(pred_train) + len(pred_val))
            self.assertEqual(manifest["strategy"], "recording")
            self.assertTrue(
                set(manifest["recordings"]["train"]).isdisjoint(manifest["recordings"]["test"])
            )

    def test_build_cli_loads_yaml_and_returns_manifest(self):
        from build_ng_data import build_from_config

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_path = tmp_path / "mini_ngsim.csv"
            write_rows(raw_path, recording_starts=(0, 900_000, 1_800_000))
            config_path = tmp_path / "config_ng.yaml"
            with config_path.open("w", encoding="utf-8") as handle:
                yaml.safe_dump(make_config(raw_path, tmp_path / "output"), handle)

            manifest = build_from_config(config_path)

            self.assertEqual(manifest["samples"], {"train": 1, "val": 1, "test": 1})

    def test_build_cli_uses_configured_canonical_cache_for_random_split(self):
        from build_ng_data import build_from_config

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            config = make_config(tmp_path / "unused.csv", tmp_path / "random")
            config["common"].update({
                "split_strategy": "random",
                "source_cache_dir": str(tmp_path / "recording"),
            })
            config_path = tmp_path / "config_ng_random.yaml"
            config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
            expected = {"strategy": "random", "samples": {"train": 1, "val": 1, "test": 1}}

            with patch("build_ng_data.build_random_cache_from_existing", return_value=expected) as build_random:
                manifest = build_from_config(config_path)

            self.assertEqual(manifest, expected)
            build_random.assert_called_once_with(tmp_path / "recording", config)


class NGSIMConfigTest(unittest.TestCase):
    def test_ngsim_configs_use_no_map_isolated_outputs_and_distinct_devices(self):
        root = Path(__file__).resolve().parents[1]
        recording = load_config(root / "config_ng.yaml")
        random = load_config(root / "config_ng_random.yaml")

        self.assertFalse(recording["common"]["use_lanes"])
        self.assertFalse(recording["pred"]["multi_modal"])
        self.assertEqual(recording["common"]["sampling_frequency"], 10)
        self.assertEqual(recording["common"]["Th"], 30)
        self.assertEqual(recording["common"]["Tf"], 50)
        self.assertEqual(recording["rebuild"]["epochs"], 15)
        self.assertEqual(recording["pred"]["epochs"], 25)
        self.assertEqual(recording["common"]["split_strategy"], "recording")
        self.assertEqual(random["common"]["split_strategy"], "random")
        self.assertNotEqual(recording["common"]["data_dir"], random["common"]["data_dir"])
        self.assertNotEqual(recording["common"]["log_dir"], random["common"]["log_dir"])
        self.assertNotEqual(recording["rebuild"]["device_str"], random["rebuild"]["device_str"])


if __name__ == "__main__":
    unittest.main()

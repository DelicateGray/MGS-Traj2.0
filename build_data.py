"""Prepare the isolated highD datasets. No model is created by this command."""
import argparse

import torch

from config import load_config, seed_everything
from highd.my_highd import DataSet


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="highD YAML (default: config_hd.yaml)")
    parser.add_argument("--smoke", action="store_true", help="Only train 01 and val 02, at most 513 samples each")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, smoke=args.smoke)
    common = cfg["common"]
    seed_everything(common["seed"])
    torch.set_num_threads(min(4, torch.get_num_threads()))
    for key in ("raw_data_dir","data_dir","log_dir","split_file"):
        print(f"{key} = {common[key]}")
    manifest = DataSet(cfg).build_dataset()
    print("Verified highD cache",manifest["counts"],"smoke =",manifest["smoke"])


if __name__ == "__main__":
    main()

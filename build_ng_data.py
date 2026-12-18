"""Build a no-map NGSIM cache for the existing rebuild and prediction trainers."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

from config import load_config
from ngsim.dataset import build_and_save, build_random_cache_from_existing


def build_from_config(config_path: str | Path) -> Dict[str, Any]:
    """Load a YAML configuration, build its selected split, and print diagnostics."""
    config = load_config(str(config_path))
    common = config["common"]
    print(f"[Config] {config_path}")
    print(f"[Raw]    {common['raw_data_path']}")
    print(f"[Output] {common['data_dir']}")
    print(f"[Split]  {common.get('split_strategy', 'recording')}")
    source_cache_dir = common.get("source_cache_dir")
    if source_cache_dir:
        print(f"[Source] {source_cache_dir}")
        manifest = build_random_cache_from_existing(Path(source_cache_dir), config)
    else:
        manifest = build_and_save(config)
    print(f"[Samples] {manifest['samples']}")
    print(f"[Manifest] {Path(common['data_dir']) / 'split_manifest.json'}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config_ng.yaml", help="NGSIM YAML configuration path")
    args = parser.parse_args()
    build_from_config(args.config)


if __name__ == "__main__":
    main()

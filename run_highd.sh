#!/usr/bin/env bash
# Forward arguments to train.py, preserving the scheduler's GPU selection.
set -euo pipefail
cd -- "$(dirname -- "$0")"
python_bin="${MGS_PYTHON:-$HOME/miniconda3/envs/MGS/bin/python}"
if [[ ! -x "$python_bin" ]]; then
    python_bin="$(command -v python)"
fi
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export PYTHONHASHSEED="${PYTHONHASHSEED:-42}"
if [[ $# == 0 || " $* " == *" --help "* || " $* " == *" -h "* ]]; then
    exec "$python_bin" train.py --help
fi
# Use the same CLI and config as the trainer to locate its console log.
log="$("$python_bin" -B - "$@" <<'PY'
from pathlib import Path
import os
import sys
import time
from train import parse_args
from config import load_config
args = parse_args(sys.argv[1:])
cfg = load_config(args.config, smoke=args.smoke)
if cfg["common"].get("feature_version") != "hd_center_fd_v1":
    raise SystemExit("仅支持 highD")
folder = Path(cfg["common"]["log_dir"]).parent / "evidence"
folder.mkdir(parents=True, exist_ok=True)
print(folder / f"{args.mode}_{time.strftime('%Y%m%d_%H%M%S')}_{os.getppid()}.log")
PY
)"
{
    printf 'CUDA_VISIBLE_DEVICES=%q %q -u train.py' "$CUDA_VISIBLE_DEVICES" "$python_bin"
    printf ' %q' "$@"
    printf '\n'
    "$python_bin" -u train.py "$@"
} 2>&1 | tee "$log"

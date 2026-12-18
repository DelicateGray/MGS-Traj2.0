"""第二章 highD 入口。all / rebuild / pred 只训练和验证，test 独立终评。"""
import argparse
from pathlib import Path

import torch

from config import load_config
from model.pred_trainer import PredTrainer
from model.rebuild_trainer import RebuildTrainer


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("all", "rebuild", "pred", "test"))
    parser.add_argument("--config", help="默认读取本工程 config_hd.yaml")
    parser.add_argument("--smoke", action="store_true", help="仅使用隔离的 01/02 小试目录")
    parser.add_argument("--resume", type=Path, help="本次同一阶段的 resume_last.pt")
    parser.add_argument("--pretrained", type=Path, help="仅 pred 使用的重构 best_state.pt，缺省按配置")
    parser.add_argument("--checkpoint", type=Path, help="仅 test 使用的冻结预测 best_state.pt")
    args = parser.parse_args(argv)
    if (args.mode == "test") != bool(args.checkpoint) or (args.mode == "test" and args.resume):
        parser.error("test 必须带 --checkpoint 且不能带 --resume，训练不能带 --checkpoint")
    if args.pretrained and args.mode != "pred":
        parser.error("--pretrained 仅用于单独的 pred 阶段")
    return args


def main(argv=None):
    args = parse_args(argv)
    cfg = load_config(args.config, smoke=args.smoke)
    if cfg["common"].get("feature_version") != "hd_center_fd_v1":
        raise ValueError("本工程训练入口仅支持 highD")
    logs = Path(cfg["common"]["log_dir"])
    print(f"mode={args.mode}, smoke={args.smoke}, cache={cfg['common']['data_dir']}, logs={logs}")
    if args.mode == "test":
        return PredTrainer(cfg).test(args.checkpoint)
    resume = args.resume.resolve() if args.resume else None
    if args.mode == "all":
        if resume and resume.parent == logs / "pred":
            cfg["pred"]["pretrained_model_path"] = str(logs / "rebuild/best_state.pt")
        else:
            if (logs / "pred").exists() and any((logs / "pred").iterdir()):
                raise FileExistsError("预测目录已有结果，请显式恢复对应阶段")
            best = RebuildTrainer(cfg).train(resume)
            cfg["pred"]["pretrained_model_path"] = str(best)
            resume = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    elif args.mode == "rebuild":
        return RebuildTrainer(cfg).train(resume)
    elif args.pretrained:
        cfg["pred"]["pretrained_model_path"] = str(args.pretrained.resolve())
    return PredTrainer(cfg).train(resume)


if __name__ == "__main__":
    main()

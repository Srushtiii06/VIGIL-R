import argparse
import subprocess
import sys
from pathlib import Path

from src.config import PipelineConfig
from src.pipeline import run_pipeline


def main():
    parser = argparse.ArgumentParser(description="VIGIL-R unified runner (test / dev / full)")
    parser.add_argument("command", choices=["test", "dev", "full"], help="Action to run")
    parser.add_argument("--config", type=str, default=None, help="Optional JSON config override")
    parser.add_argument("--datasets", nargs="+", choices=["ieee", "paysim", "ulb"], default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    if args.command == "test":
        raise SystemExit(subprocess.call([sys.executable, "-m", "pytest", "tests", "-q"], cwd=root))

    overrides = {"datasets": args.datasets, "output_dir": args.output_dir}
    if args.config:
        cfg = PipelineConfig.from_json(args.config, **overrides)
    elif args.command == "dev" and (root / "configs" / "dev.json").exists():
        cfg = PipelineConfig.from_json(root / "configs" / "dev.json", **overrides)
    elif args.command == "full" and Path("/kaggle/input").exists() and (root / "configs" / "kaggle_full.json").exists():
        cfg = PipelineConfig.from_json(root / "configs" / "kaggle_full.json", **overrides)
    else:
        cfg = PipelineConfig.from_mode(args.command, **overrides)

    run_pipeline(cfg, project_root=root)


if __name__ == "__main__":
    main()

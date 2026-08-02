from __future__ import annotations

import argparse
from pathlib import Path
import sys

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from sucep_pipeline import main as sucep_main  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone SUCEP runner")
    parser.add_argument("--profile", default="sucep", choices=["sucep"])
    parser.add_argument("--db", default=None)
    parser.add_argument("--output-root", default=str(CODE_DIR.parent))
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()

    forwarded = ["sucep_pipeline.py", "--epochs", str(args.epochs), "--output-root", args.output_root, "--seed", str(args.seed)]
    if args.db:
        forwarded.extend(["--db", args.db])
    if args.fast:
        forwarded.append("--fast")
    sys.argv = forwarded
    sucep_main()


if __name__ == "__main__":
    main()


"""Run training, create plots, and check the saved results."""

import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(root / "configs/quick_check.json"))
    parser.add_argument("--out", help="Use a separate output directory for this run")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    config = Path(args.config).resolve()
    if not config.is_file():
        parser.error(f"Configuration does not exist: {config}")
    if args.threads < 1:
        parser.error("--threads must be positive")

    import json

    cfg = json.loads(config.read_text(encoding="utf-8"))
    output = args.out or cfg["out"]
    steps = [
        ("run.py", ["--config", str(config), "--out", output, "--threads", str(args.threads)]),
        ("plot.py", ["--results", output]),
        ("verify_results.py", ["--results", output]),
        ("analyze.py", ["--results", output]),
    ]
    for script, arguments in steps:
        print(f"Running {script}", flush=True)
        subprocess.run(
            [sys.executable, str(root / script), *arguments],
            cwd=root,
            env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"},
            check=True,
        )
    print(f"Report: {(root / output / 'analysis.html').resolve()}", flush=True)


if __name__ == "__main__":
    main()

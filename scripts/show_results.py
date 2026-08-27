#!/usr/bin/env python
"""Print a trained run's metrics and list its figures.

    python scripts/show_results.py --run-dir models/lstm

Replaces the "## Results" cell that used to be copy-pasted, identically
except for RUN_NAME, into all 10 notebooks/机器学习/*.ipynb -- those notebooks
held no model or training code of their own, they just shelled out to
scripts/train.py and scripts/evaluate.py (see those two scripts for the
actual pipeline) and then displayed metrics.json / outputs/figures/<run>/.
That's the full training+evaluation+results workflow now:

    python scripts/train.py --config configs/models/<name>.yaml
    python scripts/evaluate.py --run-dir models/<name>
    python scripts/show_results.py --run-dir models/<name>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gba_lst.config import PROJECT_ROOT


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path, help="e.g. models/lstm")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir if args.run_dir.is_absolute() else PROJECT_ROOT / args.run_dir
    run_name = run_dir.name

    metrics_path = run_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    print(f"=== {run_name} ===")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))

    fig_dir = PROJECT_ROOT / "outputs" / "figures" / run_name
    figures = sorted(fig_dir.glob("*.png")) if fig_dir.exists() else []
    print(f"\nfigures ({len(figures)}):")
    for p in figures:
        print(f"  {p.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()

"""Train the shared low-level PPO policy on random goals.

Usage: python scripts/train_low.py [--config configs/default.yaml] [--out-root .]
Writes TensorBoard logs to runs/, the learning curve and tracking CSVs to results/,
and the model to checkpoints/.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import pandas as pd  # noqa: E402

from gridmas.training.low_level import train_low_level  # noqa: E402
from gridmas.utils.config import load_config  # noqa: E402


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=None, help="YAML config (default configs/default.yaml)")
    parser.add_argument("--out-root", default=str(REPO), help="folder holding runs/, results/, checkpoints/")
    args = parser.parse_args(argv)

    result = train_low_level(load_config(args.config), args.out_root)
    print(f"{result['name']}: {result['total_timesteps']} agent-steps "
          f"({result['env_steps']} env steps) in {result['train_time_s']} s")
    print(f"steps to convergence (env steps): {result['steps_to_convergence_env']}")
    with pd.option_context("display.width", 200, "display.max_columns", None, "display.precision", 3):
        print(result["tracking_table"].set_index("policy").T)
    print(f"model: {result['model']}\ncurve: {result['curve']}\ntracking: {result['tracking']}")
    return result


if __name__ == "__main__":
    main()

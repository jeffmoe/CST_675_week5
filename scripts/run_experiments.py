"""Run the full strategy comparison from trained checkpoints and write results/summary.csv and plots.

Usage: python scripts/run_experiments.py [--config configs/default.yaml] [--root .]
Needs the checkpoints from scripts/train_low.py and scripts/train_high.py --levels high flat.
Writes results/summary.csv, results/experiments_episodes.csv and results/plots/*.png.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import pandas as pd  # noqa: E402

from gridmas.env import EnvConfig  # noqa: E402
from gridmas.evaluation import plots  # noqa: E402
from gridmas.evaluation.experiments import collect, summarize_strategies  # noqa: E402
from gridmas.utils.config import load_config  # noqa: E402


def main(argv: list[str] | None = None) -> pd.DataFrame:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default=None)
    p.add_argument("--root", default=str(REPO), help="folder holding checkpoints/ and results/")
    a = p.parse_args(argv)
    cfg = load_config(a.config)
    root = Path(a.root)
    results, plot_dir = root / "results", root / "results" / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    env_cfg = EnvConfig.from_dict(cfg)
    house_labels = [f"House {i} ({kwp:g} kWp, load x{s:g})"
                    for i, (kwp, s) in enumerate(zip(env_cfg.pv_kwp, env_cfg.load_scale))]

    t0 = time.perf_counter()
    episodes, hourly = collect(cfg, root)
    summary = summarize_strategies(episodes)
    episodes.to_csv(results / "experiments_episodes.csv", index=False)
    summary.to_csv(results / "summary.csv", index=False)

    # Sample day: the day on which flat competitive (training seed 0) overloads the feeder most.
    seed0 = episodes[(episodes["strategy"] == "flat_competitive") & (episodes["train_seed"] == 0)]
    day = int(seed0.sort_values(["overload_kwh", "day"], ascending=[False, True])["day"].iloc[0])
    tol = float(cfg["evaluation"].get("convergence_tol", 0.05))
    plots.learning_curves(root, list(cfg["training"]["seeds"]), tol, plot_dir / "learning_curves.png")
    plots.per_house_cost(summary, house_labels, plot_dir / "per_house_cost.png")
    plots.peak_feeder_load(episodes, hourly, env_cfg.transformer_limit_kw, plot_dir / "peak_feeder_load.png")
    for level in ("high", "flat"):
        plots.sample_day(hourly, level, day, 0, env_cfg.transformer_limit_kw, house_labels,
                         plot_dir / f"sample_day_{'hrl' if level == 'high' else 'flat'}.png")
    print(f"evaluated {episodes['strategy'].nunique()} strategies, {len(episodes)} episodes "
          f"in {time.perf_counter() - t0:.0f} s; sample day = {day}")

    cols = ["community_cost", "overload_hours", "overload_kwh", "peak_load_ratio", "fairness_jain",
            "houses_worse_off", "self_consumption", "curtailed_kwh", "steps_to_convergence", "train_time_s"]
    view = summary.set_index("strategy")[[f"{c}_{s}" for c in cols for s in ("mean", "std")]]
    with pd.option_context("display.width", 250, "display.max_columns", None, "display.precision", 3):
        print(view.T)
    return summary


if __name__ == "__main__":
    main()

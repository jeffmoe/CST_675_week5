"""Train the shared high-level PPO policy (and optionally the flat PPO baseline).

Usage: python scripts/train_high.py [--config configs/default.yaml] [--levels high flat]
       [--modes cooperative competitive] [--seeds 0 1 2] [--jobs 6] [--out-root .]
Each (level, reward mode, seed) run writes TensorBoard logs to runs/, curve/eval/summary files to
results/ and the model to checkpoints/. A cross-seed comparison is written to results/.
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import pandas as pd  # noqa: E402

from gridmas.agents import NoBatteryPolicy, SelfConsumptionPolicy  # noqa: E402
from gridmas.env import EnvConfig, MicrogridParallelEnv  # noqa: E402
from gridmas.evaluation import evaluate  # noqa: E402
from gridmas.training.high_level import train_run  # noqa: E402
from gridmas.training.low_level import eval_seeds  # noqa: E402
from gridmas.utils.config import load_config  # noqa: E402

METRICS = [
    "community_cost", "community_bill", "fairness_jain", "houses_worse_off", "overload_hours",
    "overload_kwh", "peak_load_ratio", "self_consumption", "curtailed_kwh", "episode_reward",
    "steps_to_convergence", "train_time_s",
]


def _run(args):
    cfg, level, mode, seed, out_root = args
    return train_run(cfg, level, mode, seed, out_root)


def compare(cfg, runs: list[dict], out_root: Path) -> pd.DataFrame:
    """Per-run means over evaluation days, then mean and std across training seeds."""
    prefix = cfg.get("experiment", {}).get("prefix", "")
    per_run = []
    for r in runs:
        df = pd.read_csv(out_root / "results" / f"{r['name']}_eval.csv")
        per_run.append({"setup": f"{r['level']}_ppo", "reward_mode": r["reward_mode"], "seed": r["seed"],
                        **df[METRICS].mean().to_dict()})
    for mode in sorted({r["reward_mode"] for r in runs}):
        env_cfg = EnvConfig.from_dict({**cfg, "training": {**cfg["training"], "reward": mode}})
        env = MicrogridParallelEnv(env_cfg)
        for pol in (NoBatteryPolicy(), SelfConsumptionPolicy(env_cfg)):
            df = evaluate(env, pol, eval_seeds(cfg))
            per_run.append({"setup": pol.name, "reward_mode": mode, "seed": -1, **df[METRICS].mean().to_dict()})
    per_run = pd.DataFrame(per_run)
    per_run.to_csv(out_root / "results" / f"{prefix}high_level_runs.csv", index=False)
    table = per_run.groupby(["setup", "reward_mode"])[METRICS].agg(["mean", "std"])
    table.columns = [f"{m}_{s}" for m, s in table.columns]
    table.to_csv(out_root / "results" / f"{prefix}high_level_comparison.csv")
    return table


def main(argv: list[str] | None = None) -> pd.DataFrame:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default=None)
    p.add_argument("--levels", nargs="+", default=["high"], choices=["high", "flat"])
    p.add_argument("--modes", nargs="+", default=["cooperative", "competitive"])
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--out-root", default=str(REPO))
    a = p.parse_args(argv)

    cfg = load_config(a.config)
    seeds = a.seeds if a.seeds is not None else cfg["training"]["seeds"]
    out_root = Path(a.out_root)
    jobs = [(cfg, lvl, m, s, out_root) for lvl in a.levels for m in a.modes for s in seeds]
    t0 = time.perf_counter()
    if a.jobs > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(a.jobs, len(jobs))) as ex:
            runs = list(ex.map(_run, jobs))
    else:
        runs = [_run(j) for j in jobs]
    wall = time.perf_counter() - t0

    for r in runs:
        print(f"{r['name']:<32} {r['env_steps']:>7} env h  {r['train_time_s']:>6.1f} s  "
              f"cost {r['community_cost']:.3f}  reward {r['episode_reward']:.3f}  "
              f"converged@{r['steps_to_convergence_env']}")
    print(f"{len(runs)} runs, {a.jobs} parallel jobs, wall clock {wall:.0f} s")
    table = compare(cfg, runs, out_root)
    cols = [c for c in table.columns if c.endswith("_mean")] + ["community_cost_std", "episode_reward_std"]
    with pd.option_context("display.width", 250, "display.max_columns", None, "display.precision", 3):
        print(table[cols].T)
    return table


if __name__ == "__main__":
    main()

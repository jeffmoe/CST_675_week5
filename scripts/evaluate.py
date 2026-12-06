"""Evaluate the non-learned baselines on the held-out seeds and write results/baselines.csv.

Usage: python scripts/evaluate.py [--config configs/default.yaml] [--out results/baselines.csv]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import pandas as pd  # noqa: E402

from gridmas.agents import (  # noqa: E402
    CommunityHeuristicPolicy,
    NoBatteryPolicy,
    RandomPolicy,
    SelfConsumptionPolicy,
)
from gridmas.env import EnvConfig, MicrogridParallelEnv  # noqa: E402
from gridmas.evaluation import evaluate, summarize  # noqa: E402
from gridmas.utils.config import load_config  # noqa: E402

SUMMARY_COLS = [
    "community_cost", "community_bill", "fairness_jain", "houses_worse_off", "overload_hours",
    "overload_kwh", "peak_load_ratio", "self_consumption", "curtailed_kwh",
    "episode_reward_cooperative", "episode_reward_competitive",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=None, help="YAML config (default configs/default.yaml)")
    parser.add_argument("--out", default=str(REPO / "results" / "baselines.csv"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    env_cfg = EnvConfig.from_dict(cfg)
    s = cfg["evaluation"]["seeds"]
    seeds = range(s["start"], s["start"] + s["count"])
    env = MicrogridParallelEnv(env_cfg)

    policies = [
        NoBatteryPolicy(),
        RandomPolicy(),
        SelfConsumptionPolicy(env_cfg),
        CommunityHeuristicPolicy(env_cfg),
    ]
    start = time.perf_counter()
    df = pd.concat([evaluate(env, p, seeds) for p in policies], ignore_index=True)
    elapsed = time.perf_counter() - start

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    summary = summarize(df)[SUMMARY_COLS].xs("mean", axis=1, level=1)
    with pd.option_context("display.width", 200, "display.max_columns", None, "display.precision", 3):
        print(f"{len(seeds)} seeds x {len(policies)} policies in {elapsed:.1f}s -> {out}")
        print(f"reward mode in env: {env.reward_mode} (both reward variants reported)\n")
        print(summary.T.loc[SUMMARY_COLS, [p.name for p in policies]])


if __name__ == "__main__":
    main()

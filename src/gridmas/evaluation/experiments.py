"""Full strategy comparison: per-day metrics, hourly traces and the cross-seed summary."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from gridmas.agents import CommunityHeuristicPolicy, NoBatteryPolicy, RandomPolicy, SelfConsumptionPolicy
from gridmas.agents.learned import SB3Policy, play_hierarchical
from gridmas.env.config import EnvConfig
from gridmas.env.microgrid import MicrogridParallelEnv
from gridmas.evaluation.metrics import StepInfos, episode_metrics, house_costs, steps_to_convergence
from gridmas.evaluation.runner import play_episode
from gridmas.training.high_level import Setup
from gridmas.training.low_level import eval_seeds

Player = Callable[[int], tuple[list[StepInfos], list[dict[str, float]]]]

METRICS = [
    "community_cost", "community_bill", "cost_house_0", "cost_house_1", "cost_house_2", "cost_house_3",
    "fairness_jain", "houses_worse_off", "overload_hours", "overload_kwh", "peak_load_ratio",
    "self_consumption", "curtailed_kwh", "episode_reward", "episode_reward_cooperative",
    "episode_reward_competitive", "steps_to_convergence", "train_time_s",
]
HOURLY_FIELDS = ["soc_before", "soc", "battery", "pool_buy", "pool_sell", "grid_import", "grid_export", "curtailed", "cost"]


@dataclass(frozen=True)
class Strategy:
    key: str                  # file-safe id
    label: str                # plain-language name for tables and plots
    learned: bool
    reward_mode: str | None   # scheme the policy was trained on (None for rules)
    level: str | None = None  # "high" or "flat" for learned strategies


STRATEGIES = [
    Strategy("no_battery", "No battery (reference)", False, None),
    Strategy("random", "Random", False, None),
    Strategy("self_consumption", "Self-consumption rule", False, None),
    Strategy("community_heuristic", "Community-sharing rule", False, None),
    Strategy("flat_cooperative", "Flat PPO, cooperative", True, "cooperative", "flat"),
    Strategy("flat_competitive", "Flat PPO, competitive", True, "competitive", "flat"),
    Strategy("high_cooperative", "HRL, cooperative", True, "cooperative", "high"),
    Strategy("high_competitive", "HRL, competitive", True, "competitive", "high"),
]


def _env(cfg: dict[str, Any], mode: str) -> MicrogridParallelEnv:
    return MicrogridParallelEnv(dataclasses.replace(EnvConfig.from_dict(cfg), reward_mode=mode))


def _rule_player(cfg: dict[str, Any], key: str) -> Player:
    env = _env(cfg, "cooperative")
    policy = {
        "no_battery": NoBatteryPolicy(),
        "random": RandomPolicy(),
        "self_consumption": SelfConsumptionPolicy(env.cfg),
        "community_heuristic": CommunityHeuristicPolicy(env.cfg),
    }[key]
    return lambda seed: play_episode(env, policy, seed)


def _learned_player(cfg: dict[str, Any], s: Strategy, train_seed: int, root: Path) -> Player:
    setup = Setup(cfg, s.level, s.reward_mode)
    model = PPO.load(root / "checkpoints" / f"{s.level}_{s.reward_mode}_seed{train_seed}.zip", device="cpu")
    if s.level == "flat":
        env, policy = setup.make_env(), SB3Policy(model)
        return lambda seed: play_episode(env, policy, seed)
    hl_env = setup.make_env()
    return lambda seed: play_hierarchical(hl_env, model, seed)


def _run_info(cfg: dict[str, Any], s: Strategy, train_seed: int, root: Path) -> dict[str, float]:
    """Convergence (recomputed from the saved curve with the current definition) and training time."""
    name = f"{s.level}_{s.reward_mode}_seed{train_seed}"
    curve = pd.read_csv(root / "results" / f"{name}_curve.csv").dropna(subset=["eval_episode_reward"])
    summary = json.loads((root / "results" / f"{name}_summary.json").read_text())
    tol = float(cfg["evaluation"].get("convergence_tol", 0.05))
    return {
        "steps_to_convergence": steps_to_convergence(
            curve["env_steps"].tolist(), curve["eval_episode_reward"].tolist(), tol=tol
        ),
        "train_time_s": float(summary["train_time_s"]),
    }


def collect(cfg: dict[str, Any], root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Play every strategy (and training seed) on the evaluation days.

    Returns (episodes, hourly): one row per (strategy, train_seed, day) with every metric, and one
    row per (strategy, train_seed, day, hour, house) with the raw flows.
    """
    seeds = list(eval_seeds(cfg))
    agents = [f"house_{i}" for i in range(EnvConfig.from_dict(cfg).n_houses)]
    ref = _rule_player(cfg, "no_battery")
    baseline = {d: house_costs(ref(d)[0], agents) for d in seeds}
    train_seeds = list(cfg["training"]["seeds"])

    episodes, hourly = [], []
    for s in STRATEGIES:
        runs = [(ts, _learned_player(cfg, s, ts, root), _run_info(cfg, s, ts, root)) for ts in train_seeds] \
            if s.learned else [(-1, _rule_player(cfg, s.key), {"steps_to_convergence": np.nan, "train_time_s": np.nan})]
        for train_seed, play, info in runs:
            for day in seeds:
                infos, rewards = play(day)
                m = episode_metrics(infos, rewards, agents, baseline[day])
                if not s.learned:   # rules have no training scheme: report the cooperative reward
                    m["episode_reward"] = m["episode_reward_cooperative"]
                episodes.append({"strategy": s.key, "label": s.label, "train_seed": train_seed, "day": day,
                                 **m, **info})
                for t, step in enumerate(infos):
                    c = step[agents[0]]
                    for a in agents:
                        hourly.append({
                            "strategy": s.key, "train_seed": train_seed, "day": day, "hour": t, "house": a,
                            "feeder_flow": c["feeder_flow"], "pool_cleared": c["pool_cleared"],
                            "overload": c["overload"], **{f: step[a][f] for f in HOURLY_FIELDS},
                        })
    return pd.DataFrame(episodes), pd.DataFrame(hourly)


def summarize_strategies(episodes: pd.DataFrame) -> pd.DataFrame:
    """Mean and std of every metric per strategy.

    Learned strategies: mean over days per training seed, then mean and std across the 3 seeds
    (design.md §7.1). Rules have no training seed: mean and std across evaluation days.
    """
    rows = []
    for s in STRATEGIES:
        df = episodes[episodes["strategy"] == s.key]
        if s.learned:
            per_seed = df.groupby("train_seed")[METRICS].mean()
            mean, std, n, basis = per_seed.mean(), per_seed.std(ddof=1), len(per_seed), "training seeds"
        else:
            mean, std, n, basis = df[METRICS].mean(), df[METRICS].std(ddof=1), len(df), "evaluation days"
        row = {"strategy": s.label, "key": s.key, "trained_on": s.reward_mode or "-", "std_over": basis, "n": n}
        for m in METRICS:
            row[f"{m}_mean"], row[f"{m}_std"] = mean[m], std[m]
        rows.append(row)
    return pd.DataFrame(rows)

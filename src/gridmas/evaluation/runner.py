"""Play policies over a list of seeds and collect metrics into DataFrames."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd

from gridmas.agents.baselines import NoBatteryPolicy, Policy
from gridmas.env.microgrid import MicrogridParallelEnv
from gridmas.evaluation.metrics import StepInfos, episode_metrics, house_costs


def play_episode(
    env: MicrogridParallelEnv, policy: Policy, seed: int | None, options: dict | None = None
) -> tuple[list[StepInfos], list[dict[str, float]]]:
    """Run one episode; returns per-step infos and rewards."""
    obs, _ = env.reset(seed=seed, options=options)
    policy.reset(seed)
    infos, rewards = [], []
    while env.agents:
        obs, rew, _, _, info = env.step(policy.act(obs))
        infos.append(info)
        rewards.append(rew)
    return infos, rewards


def evaluate(
    env: MicrogridParallelEnv,
    policy: Policy,
    seeds: Iterable[int],
    run_info: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """One row per seed with every design.md §7.2 metric.

    Fairness is measured against the no-battery baseline on the same seed. ``run_info`` holds
    per-training-run values (``steps_to_convergence``, ``train_time_s``) broadcast to every row;
    they are NaN for non-learned policies.
    """
    agents = list(env.possible_agents)
    reference = NoBatteryPolicy()
    run_info = {"steps_to_convergence": np.nan, "train_time_s": np.nan, **(run_info or {})}
    rows = []
    for seed in seeds:
        base_infos, _ = play_episode(env, reference, seed)
        infos, rewards = play_episode(env, policy, seed)
        row = {"policy": policy.name, "reward_mode": env.reward_mode, "seed": seed}
        row.update(episode_metrics(infos, rewards, agents, house_costs(base_infos, agents)))
        row.update(run_info)
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, by: Iterable[str] = ("policy",)) -> pd.DataFrame:
    """Mean and std of every numeric metric per group."""
    numeric = df.drop(columns=["seed"]).select_dtypes("number").columns
    return df.groupby(list(by))[list(numeric)].agg(["mean", "std"])

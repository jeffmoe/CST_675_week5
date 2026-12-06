"""Goal-tracking accuracy of low-level policies on the goal-conditioned env."""

from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np
import pandas as pd

from gridmas.hrl.low_level import SOC_REF_NEXT, LowLevelParallelEnv

LowPolicy = Callable[[dict[str, np.ndarray]], dict[str, np.ndarray]]

WITHIN = 0.05   # a segment "hits" its target if it ends within this SoC distance


def proportional_tracker(delta_max: float) -> LowPolicy:
    """Rule-based low level from design.md §7.3: v = clip((soc_ref - soc) / delta_max, -1, 1)."""

    def act(obs):
        return {
            a: np.array([np.clip((o[SOC_REF_NEXT] - o[2]) / delta_max, -1.0, 1.0)], dtype=np.float32)
            for a, o in obs.items()
        }

    return act


def idle_policy(obs):
    return {a: np.zeros(1, dtype=np.float32) for a in obs}


def sb3_policy(model) -> LowPolicy:
    """Deterministic SB3 policy shared by all agents (one batched forward pass per step)."""

    def act(obs):
        agents = sorted(obs)
        actions, _ = model.predict(np.stack([obs[a] for a in agents]), deterministic=True)
        return {a: np.asarray(actions[j], dtype=np.float32).reshape(1) for j, a in enumerate(agents)}

    return act


def tracking_segments(env: LowLevelParallelEnv, policy: LowPolicy, seeds: Iterable[int]) -> pd.DataFrame:
    """One row per (seed, agent, segment) with the goal and how well it was met."""
    K = env.hrl.interval
    rows = []
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        seg_err = {a: [] for a in env.possible_agents}
        seg_rew = {a: 0.0 for a in env.possible_agents}
        seg_ext = {a: 0.0 for a in env.possible_agents}
        start_soc = dict(zip(env.possible_agents, env.env.soc))
        while env.agents:
            t = env.env.t
            obs, rew, _, _, info = env.step(policy(obs))
            for a, i in info.items():
                seg_err[a].append(i["tracking_error"])
                seg_rew[a] += rew[a]
                seg_ext[a] += i["reward_extrinsic"]
                if i["segment_end"]:
                    rows.append({
                        "seed": seed, "agent": a, "segment": t // K,
                        "mode": "SELF" if i["goal_mode"] == 0 else "SHARE",
                        "target": i["goal_target"], "soc_start": start_soc[a], "soc_end": i["soc"],
                        "end_error": abs(i["soc"] - i["goal_target"]),
                        "mean_step_error": float(np.mean(seg_err[a])),
                        "intrinsic_reward": seg_rew[a], "extrinsic_reward": seg_ext[a],
                    })
                    seg_err[a], seg_rew[a], seg_ext[a] = [], 0.0, 0.0
                    start_soc[a] = i["soc"]
    return pd.DataFrame(rows)


def tracking_summary(segments: pd.DataFrame) -> dict[str, float]:
    episodes = segments.groupby(["seed", "agent"])
    return {
        "end_error_mean": float(segments["end_error"].mean()),
        "end_error_median": float(segments["end_error"].median()),
        "hit_rate": float((segments["end_error"] <= WITHIN).mean()),
        "step_error_mean": float(segments["mean_step_error"].mean()),
        "episode_intrinsic_reward": float(episodes["intrinsic_reward"].sum().mean()),
        "episode_extrinsic_reward": float(episodes["extrinsic_reward"].sum().mean()),
        "end_error_self": float(segments.loc[segments["mode"] == "SELF", "end_error"].mean()),
        "end_error_share": float(segments.loc[segments["mode"] == "SHARE", "end_error"].mean()),
    }

"""Evaluation metrics (design.md §7.2), computed from the env's per-step info dicts."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

StepInfos = dict[str, dict[str, Any]]   # agent -> info for one step


def jain_index(x: Sequence[float]) -> float:
    """Jain's fairness index on max(x, 0); 1.0 when all values are zero."""
    x = np.maximum(np.asarray(x, dtype=float), 0.0)
    denom = len(x) * float(np.sum(x**2))
    return 1.0 if denom == 0.0 else float(np.sum(x) ** 2 / denom)


def house_costs(steps: list[StepInfos], agents: Sequence[str]) -> np.ndarray:
    """Per-house net cost: sum of step costs minus the terminal SoC credit."""
    return np.array(
        [sum(s[a]["cost"] - s[a]["terminal_credit"] for s in steps) for a in agents]
    )


def episode_metrics(
    steps: list[StepInfos],
    rewards: list[dict[str, float]],
    agents: Sequence[str],
    baseline_costs: np.ndarray | None = None,
) -> dict[str, float]:
    """All per-episode metrics. ``baseline_costs`` are the no-battery per-house net costs."""
    community = [s[agents[0]] for s in steps]   # community-level fields are identical across agents
    limit = community[0]["transformer_limit"]
    costs = house_costs(steps, agents)
    bills = np.array([sum(s[a]["cost"] for s in steps) for a in agents])
    pv = sum(s[a]["pv"] for s in steps for a in agents)
    lost = sum(s[a]["grid_export"] + s[a]["curtailed"] for s in steps for a in agents)
    ep_reward = np.array([sum(r[a] for r in rewards) for a in agents])

    m: dict[str, float] = {
        "community_cost": float(costs.sum()),
        "community_bill": float(bills.sum()),
        "overload_hours": float(sum(c["feeder_flow"] > limit for c in community)),
        "overload_kwh": float(sum(c["overload"] for c in community)),
        "peak_load_ratio": float(max(c["feeder_flow"] for c in community) / limit),
        "self_consumption": float(1.0 - lost / pv) if pv > 0 else float("nan"),
        "curtailed_kwh": float(sum(c["community_curtailed"] for c in community)),
        "episode_reward": float(ep_reward.mean()),
        "episode_reward_cooperative": float(sum(c["reward_cooperative"] for c in community)),
        "episode_reward_competitive": float(
            np.mean([sum(s[a]["reward_competitive"] for s in steps) for a in agents])
        ),
    }
    for a, c in zip(agents, costs):
        m[f"cost_{a}"] = float(c)
    if baseline_costs is not None:
        savings = np.asarray(baseline_costs, dtype=float) - costs
        m["fairness_jain"] = jain_index(savings)
        m["houses_worse_off"] = float(np.sum(savings < -1e-9))
        for a, s in zip(agents, savings):
            m[f"savings_{a}"] = float(s)
    return m


def steps_to_convergence(
    steps: Sequence[int], rewards: Sequence[float], tol: float = 0.05, window: int = 3
) -> float:
    """First eval step from which the rolling mean stays within ``tol`` of the final plateau.

    Rolling mean: trailing, ``window`` evaluations. Plateau R_f: mean of the last ``window`` raw
    evaluations. Converged at the earliest step i such that |smooth_j - R_f| <= tol * |R_f| for
    every j >= i (design.md §7.2). Because the last smoothed point equals R_f, a step always exists.
    """
    r = np.asarray(rewards, dtype=float)
    if len(r) == 0:
        return float("nan")
    rf = r[-window:].mean()
    smooth = pd.Series(r).rolling(window, min_periods=1).mean().to_numpy()
    inside = np.abs(smooth - rf) <= tol * max(abs(rf), 1e-12)
    idx = len(inside)
    while idx > 0 and inside[idx - 1]:
        idx -= 1
    return float(steps[idx]) if idx < len(inside) else float("nan")

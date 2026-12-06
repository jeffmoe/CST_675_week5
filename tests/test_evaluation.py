"""Tests for baseline policies and evaluation metrics (design.md §7)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from gridmas.agents import CommunityHeuristicPolicy, NoBatteryPolicy, RandomPolicy, SelfConsumptionPolicy
from gridmas.env import EnvConfig, make_env
from gridmas.evaluation import (
    episode_metrics,
    evaluate,
    house_costs,
    jain_index,
    play_episode,
    steps_to_convergence,
)
from tests.test_env import hand_profile, two_house_env

AGENTS = ["house_0", "house_1"]


class ScriptedPolicy:
    """u = script.get((t, agent), 0.0)."""

    name = "scripted"

    def __init__(self, script: dict[tuple[int, str], float]):
        self.script = script

    def reset(self, seed=None):
        self.t = 0

    def act(self, obs):
        acts = {a: np.array([self.script.get((self.t, a), 0.0)], dtype=np.float32) for a in obs}
        self.t += 1
        return acts


def hand_metrics(policy, baseline_costs=None):
    """Metrics on the 2-house, L = 1 kW hand-built day from tests/test_env.py.

    The day: t=0 house 0 loads 3 kW; t=1 house 1 makes 4 kW of PV; t=16 (peak) house 0 loads 2 kW
    while house 1 makes 3 kW. Everything else is zero.
    """
    env = two_house_env("cooperative")
    infos, rewards = play_episode(env, policy, seed=None, options={"profile": hand_profile()})
    return episode_metrics(infos, rewards, AGENTS, baseline_costs), house_costs(infos, AGENTS)


# ---------------------------------------------------------------- hand-checked episode
def test_metrics_no_battery_hand_episode():
    m, costs = hand_metrics(NoBatteryPolicy())
    m, _ = hand_metrics(NoBatteryPolicy(), baseline_costs=costs)
    # House 0: 3 kWh at 0.10 + 2 kWh from the pool at 0.225 = 0.75.
    # House 1: exports 1 kWh at t=1 (0.05) + sells 2 kWh to the pool (0.45) + exports 1 kWh (0.05).
    assert m["cost_house_0"] == pytest.approx(0.75)
    assert m["cost_house_1"] == pytest.approx(-0.55)
    assert m["community_cost"] == pytest.approx(0.20)
    assert m["community_bill"] == pytest.approx(0.20)          # SoC unchanged: no credit
    # t=0: F = 3 kW against L = 1 -> one overload hour, 2 kWh, peak ratio 3.
    assert m["overload_hours"] == 1
    assert m["overload_kwh"] == pytest.approx(2.0)
    assert m["peak_load_ratio"] == pytest.approx(3.0)
    # t=1: 4 kW back-feed against L = 1 -> 3 kWh curtailed, 1 exported. t=16: 1 kWh exported.
    assert m["curtailed_kwh"] == pytest.approx(3.0)
    assert m["self_consumption"] == pytest.approx(1 - (1 + 3 + 1) / 7)   # 7 kWh PV in total
    # Rewards: coop -(0.30+2)/2 - (-0.05+0.30)/2 + 0.05/2 = -1.25; competitive mean -(0.75-0.55)/2.
    assert m["episode_reward_cooperative"] == pytest.approx(-1.25)
    assert m["episode_reward_competitive"] == pytest.approx(-0.10)
    assert m["episode_reward"] == pytest.approx(-1.25)         # env is in cooperative mode
    # Against itself: no savings, perfectly fair, nobody worse off.
    assert m["fairness_jain"] == 1.0
    assert m["houses_worse_off"] == 0


def test_metrics_with_battery_and_baseline():
    _, base = hand_metrics(NoBatteryPolicy())
    m, _ = hand_metrics(ScriptedPolicy({(0, "house_0"): 1.0}), baseline_costs=base)
    # House 0 charges 4 kWh at 0.10 at t=0 (SoC 0.5 -> 0.88) and keeps it: credit 0.10*10*0.38.
    assert m["community_bill"] == pytest.approx(0.20 + 0.40)
    assert m["cost_house_0"] == pytest.approx(0.75 + 0.40 - 0.38)
    assert m["community_cost"] == pytest.approx(0.20 + 0.40 - 0.38)
    assert m["savings_house_0"] == pytest.approx(-0.02)
    assert m["savings_house_1"] == pytest.approx(0.0)
    assert m["houses_worse_off"] == 1
    # The charge adds to the t=0 import: F = 7 kW.
    assert m["overload_kwh"] == pytest.approx(6.0)
    assert m["peak_load_ratio"] == pytest.approx(7.0)
    assert m["episode_reward_cooperative"] == pytest.approx(-3.35 - 0.125 + 0.025 + 0.19)


# ---------------------------------------------------------------- metric helpers
@pytest.mark.parametrize(
    "x, expected",
    [([1, 1], 1.0), ([1, 0], 0.5), ([0, 0], 1.0), ([2, 1, 1, 0], 16 / 24), ([3, -5], 0.5)],
)
def test_jain_index(x, expected):
    assert jain_index(x) == pytest.approx(expected)


def test_steps_to_convergence():
    steps = [0, 5000, 10000, 15000, 20000, 25000]
    # Plateau R_f = -2, band +-0.1. Rolling means: -10, -6, -4.67, -2, -2, -2 -> inside from index 3.
    assert steps_to_convergence(steps, [-10, -2, -2, -2, -2, -2]) == 15000
    # Slower approach: rolling means -10, -8, -6.33, -3.67, -2.33, -2 -> only the last is inside.
    assert steps_to_convergence(steps, [-10, -6, -3, -2, -2, -2]) == 25000
    # A wider tolerance (20% -> band +-0.4) accepts -2.33 as well.
    assert steps_to_convergence(steps, [-10, -6, -3, -2, -2, -2], tol=0.2) == 20000
    # A later collapse resets convergence. Rolling means: -10, -5.5, -4, -1, -4, -7, -10, -7, -4, -1.
    long_steps = list(range(0, 50000, 5000))
    collapse = [-10, -1, -1, -1, -10, -10, -10, -1, -1, -1]
    assert steps_to_convergence(long_steps, collapse) == 45000
    # Already flat from the start: converged at the first evaluation.
    assert steps_to_convergence(steps, [-2.0] * 6) == 0


# ---------------------------------------------------------------- baseline policies
def obs_with(pv_kw=0.0, load_kw=0.0, supply=0.0, demand=0.0, soc=0.5):
    o = np.zeros(13, dtype=np.float32)
    o[2], o[3], o[4], o[10], o[11] = soc, pv_kw / 5.0, load_kw / 5.0, supply, demand
    return {"house_0": o}


def test_self_consumption_policy():
    p = SelfConsumptionPolicy(EnvConfig())
    assert p.act(obs_with(pv_kw=3, load_kw=1))["house_0"][0] == pytest.approx(0.5)    # store 2 of 4 kW
    assert p.act(obs_with(pv_kw=0, load_kw=2))["house_0"][0] == pytest.approx(-0.5)   # cover 2 kW
    assert p.act(obs_with(pv_kw=0, load_kw=9))["house_0"][0] == pytest.approx(-1.0)   # clipped


def test_community_heuristic_shares_only_when_community_is_short():
    p = CommunityHeuristicPolicy(EnvConfig(), threshold=0.1)
    short = dict(supply=0.0, demand=0.5)
    flush = dict(supply=0.5, demand=0.0)
    assert p.act(obs_with(pv_kw=3, load_kw=1, **short))["house_0"][0] == 0.0          # share
    assert p.act(obs_with(pv_kw=3, load_kw=1, **flush))["house_0"][0] == pytest.approx(0.5)  # store
    assert p.act(obs_with(pv_kw=0, load_kw=2, **short))["house_0"][0] == pytest.approx(-0.5)  # own deficit


# ---------------------------------------------------------------- runner
def test_evaluate_runner_columns_and_determinism():
    env = make_env()
    seeds = [10000, 10001, 10002]
    df = evaluate(env, RandomPolicy(), seeds)
    assert isinstance(df, pd.DataFrame) and len(df) == 3
    expected = {
        "policy", "reward_mode", "seed", "community_cost", "community_bill", "fairness_jain",
        "houses_worse_off", "overload_hours", "overload_kwh", "peak_load_ratio", "self_consumption",
        "curtailed_kwh", "episode_reward", "episode_reward_cooperative", "episode_reward_competitive",
        "steps_to_convergence", "train_time_s",
    } | {f"cost_house_{i}" for i in range(4)} | {f"savings_house_{i}" for i in range(4)}
    assert expected <= set(df.columns)
    pd.testing.assert_frame_equal(df, evaluate(env, RandomPolicy(), seeds))
    assert df["steps_to_convergence"].isna().all()


def test_no_battery_is_its_own_fairness_reference():
    df = evaluate(make_env(), NoBatteryPolicy(), [10000, 10001])
    assert (df["fairness_jain"] == 1.0).all()
    assert (df["houses_worse_off"] == 0).all()
    assert np.allclose(df[[f"savings_house_{i}" for i in range(4)]], 0.0)


# ---------------------------------------------------------------- strategy summary
def test_summarize_strategies_std_basis():
    from gridmas.evaluation.experiments import METRICS, STRATEGIES, summarize_strategies

    rows = []
    for s in STRATEGIES:
        for train_seed in ((0, 1, 2) if s.learned else (-1,)):
            for day, value in zip((10000, 10001), (1.0, 3.0)):
                v = value + (10.0 * train_seed if s.learned else 0.0)
                rows.append({"strategy": s.key, "train_seed": train_seed, "day": day, **dict.fromkeys(METRICS, v)})
    out = summarize_strategies(pd.DataFrame(rows)).set_index("key")
    # Rules: mean and std across days (values 1 and 3).
    assert out.loc["random", "community_cost_mean"] == pytest.approx(2.0)
    assert out.loc["random", "community_cost_std"] == pytest.approx(np.std([1, 3], ddof=1))
    assert out.loc["random", "std_over"] == "evaluation days"
    # Learned: day-means per seed are 2, 12, 22 -> mean 12, std 10 across training seeds.
    assert out.loc["high_cooperative", "community_cost_mean"] == pytest.approx(12.0)
    assert out.loc["high_cooperative", "community_cost_std"] == pytest.approx(10.0)
    assert out.loc["high_cooperative", "std_over"] == "training seeds"
    assert out.loc["high_cooperative", "n"] == 3

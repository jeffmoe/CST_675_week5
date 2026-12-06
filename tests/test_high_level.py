"""Tests for the high-level wrapper, hierarchical evaluation and the smoke training run."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pettingzoo.test import parallel_api_test

from gridmas.agents.learned import load_low_policy, play_hierarchical
from gridmas.env import EnvConfig, MicrogridParallelEnv
from gridmas.evaluation.tracking import proportional_tracker
from gridmas.hrl.goals import SHARE, encode_goal, Goal
from gridmas.hrl.high_level import HighLevelParallelEnv
from gridmas.hrl.low_level import HRLConfig, LowLevelParallelEnv

REPO = Path(__file__).resolve().parents[1]


def high_env(gamma=0.99, mode="cooperative") -> HighLevelParallelEnv:
    low = LowLevelParallelEnv(MicrogridParallelEnv(EnvConfig(reward_mode=mode)), HRLConfig())
    return HighLevelParallelEnv(low, proportional_tracker(low.delta_max), gamma)


class ConstantModel:
    """Stands in for an SB3 model: the same high-level action for every agent."""

    def __init__(self, action: int):
        self.action = action

    def predict(self, obs, deterministic=True):
        return np.full(len(obs), self.action), None


def test_high_level_parallel_api():
    parallel_api_test(high_env(), num_cycles=50)


def test_spaces_and_episode_length():
    env = high_env()
    obs, _ = env.reset(seed=0)
    assert env.action_space("house_0").n == 10
    assert obs["house_0"].shape == (13,)
    base = MicrogridParallelEnv(EnvConfig())
    base_obs, _ = base.reset(seed=0)
    np.testing.assert_array_equal(obs["house_0"], base_obs["house_0"])   # env observation at segment start
    steps = 0
    while env.agents:
        env.step({a: 0 for a in env.agents})
        steps += 1
    assert steps == 6                                                    # 24 h / K = 4


@pytest.mark.parametrize("gamma", [1.0, 0.9])
def test_one_action_runs_interval_and_returns_discounted_extrinsic(gamma):
    env = high_env(gamma=gamma)
    env.reset(seed=3)
    action = encode_goal(Goal(SHARE, 0.9))
    _, rew, _, _, info = env.step({a: action for a in env.agents})
    for a, i in info.items():
        steps = i["step_infos"]
        assert len(steps) == 4
        assert [s["t"] for s in steps] == [0, 1, 2, 3]
        assert all(s["goal_mode"] == SHARE and s["goal_target"] == 0.9 for s in steps)
        expected = sum(gamma**k * s["reward_extrinsic"] for k, s in enumerate(steps))
        assert rew[a] == pytest.approx(expected)
        assert i["segment_extrinsic_undiscounted"] == pytest.approx(sum(s["reward_extrinsic"] for s in steps))
    # The rule-based low level actually drives SoC toward the chosen target.
    assert all(i["step_infos"][-1]["soc"] > 0.8 for i in info.values())


def test_competitive_mode_returns_own_bill_reward():
    env = high_env(mode="competitive", gamma=1.0)
    env.reset(seed=3)
    _, rew, _, _, info = env.step({a: 2 for a in env.agents})
    for a, i in info.items():
        assert rew[a] == pytest.approx(sum(s["reward_competitive"] for s in i["step_infos"]))


def test_play_hierarchical_flattens_to_hourly_infos():
    env = high_env()
    infos, rewards = play_hierarchical(env, ConstantModel(encode_goal(Goal(SHARE, 0.5))), seed=10000)
    assert len(infos) == len(rewards) == 24
    assert [s["house_0"]["t"] for s in infos] == list(range(24))
    for step, r in zip(infos, rewards):
        for a in step:
            assert r[a] == step[a]["reward_extrinsic"] == pytest.approx(step[a]["reward_cooperative"])


def test_low_policy_loading():
    low = LowLevelParallelEnv(MicrogridParallelEnv(EnvConfig()), HRLConfig())
    assert callable(load_low_policy("proportional", low))
    with pytest.raises(FileNotFoundError):
        load_low_policy("checkpoints/does_not_exist.zip", low)


def test_smoke_training_high_and_flat(tmp_path):
    sys.path.insert(0, str(REPO / "scripts"))
    try:
        import train_high
    finally:
        sys.path.pop(0)
    table = train_high.main([
        "--config", str(REPO / "configs" / "smoke_high.yaml"), "--levels", "high", "flat",
        "--jobs", "1", "--out-root", str(tmp_path),
    ])
    results = tmp_path / "results"
    for level in ("high", "flat"):
        for mode in ("cooperative", "competitive"):
            name = f"smoke_{level}_{mode}_seed0"
            assert (tmp_path / "checkpoints" / f"{name}.zip").exists()
            ev = pd.read_csv(results / f"{name}_eval.csv")
            assert len(ev) == 2 and ev["train_time_s"].notna().all()
            assert pd.read_csv(results / f"{name}_curve.csv")["eval_episode_reward"].notna().any()
    assert any((tmp_path / "runs").rglob("events.out.tfevents.*"))
    assert (results / "smoke_high_level_comparison.csv").exists()
    setups = set(table.index.get_level_values("setup"))
    assert {"high_ppo", "flat_ppo", "no_battery", "self_consumption"} <= setups

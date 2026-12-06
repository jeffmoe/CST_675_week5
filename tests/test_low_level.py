"""Tests for the low-level wrapper, the shared-policy VecEnv and the smoke training run."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pettingzoo.test import parallel_api_test

from gridmas.env import DayProfile, EnvConfig, MicrogridParallelEnv
from gridmas.hrl.goals import SELF, SHARE, Goal, decode_goal, encode_goal
from gridmas.hrl.low_level import (
    IS_SELF,
    IS_SHARE,
    SEGMENT_PROGRESS,
    SOC_REF_NEXT,
    TARGET,
    HRLConfig,
    LowLevelParallelEnv,
)
from gridmas.training.vec_env import ParallelEnvVec

REPO = Path(__file__).resolve().parents[1]


def low_env(beta=0.0, goal=None, **cfg) -> LowLevelParallelEnv:
    goal_fn = (lambda a, o: goal) if goal is not None else None
    return LowLevelParallelEnv(MicrogridParallelEnv(EnvConfig(**cfg)), HRLConfig(beta=beta), goal_fn)


def flat_profile(n=4, pv=0.0, load=0.0) -> DayProfile:
    pv_a, load_a = np.full((n, 24), pv), np.full((n, 24), load)
    return DayProfile(pv=pv_a, load=load_a, pv_forecast=pv_a.copy(), load_forecast=load_a.copy())


def act(env, v):
    return {a: np.array([v], dtype=np.float32) for a in env.agents}


# ---------------------------------------------------------------- goals
def test_goal_encoding_roundtrip():
    for i in range(10):
        assert encode_goal(decode_goal(i)) == i
    assert decode_goal(0) == Goal(SELF, 0.1)
    assert decode_goal(9) == Goal(SHARE, 0.9)


# ---------------------------------------------------------------- wrapper
def test_low_level_parallel_api():
    parallel_api_test(low_env(beta=0.1), num_cycles=100)


def test_observation_carries_goal():
    env = low_env(goal=Goal(SHARE, 0.9))
    obs, _ = env.reset(seed=1)
    o = obs["house_0"]
    assert o.shape == (18,)
    assert (o[IS_SELF], o[IS_SHARE], o[TARGET]) == (0.0, 1.0, pytest.approx(0.9))
    assert o[SOC_REF_NEXT] == pytest.approx(0.5 + 0.4 / 4)    # ramp from 0.5 to 0.9 over K = 4
    assert o[SEGMENT_PROGRESS] == 0.0
    obs, *_ = env.step(act(env, 0.0))
    assert obs["house_0"][SEGMENT_PROGRESS] == pytest.approx(0.25)
    assert obs["house_0"][SOC_REF_NEXT] == pytest.approx(0.5 + 0.4 * 2 / 4)


def test_intrinsic_reward_matches_spec():
    # Idle battery, target 0.9 from SoC 0.5: soc_ref after step 1 is 0.6, error 0.1.
    env = low_env(beta=0.0, goal=Goal(SHARE, 0.9))
    env.reset(seed=1)
    _, rew, _, _, info = env.step(act(env, 0.0))
    assert info["house_0"]["tracking_error"] == pytest.approx(0.1)
    assert rew["house_0"] == pytest.approx(-0.1 / env.delta_max)     # delta_max = 4*0.95/10
    assert env.delta_max == pytest.approx(0.38)

    # With beta > 0 the extrinsic reward is added with weight beta.
    env = low_env(beta=0.1, goal=Goal(SHARE, 0.5))
    env.reset(seed=1)
    _, rew, _, _, info = env.step(act(env, 0.0))
    i = info["house_0"]
    assert i["tracking_error"] == pytest.approx(0.0)
    assert rew["house_0"] == pytest.approx(0.1 * i["reward_extrinsic"])
    assert i["reward_extrinsic"] == pytest.approx(i["reward_cooperative"])


def test_perfect_tracking_gets_zero_tracking_penalty():
    # When charging, v = (soc_ref - soc) / delta_max moves SoC exactly onto the ramp to 0.9.
    env = low_env(beta=0.0, goal=Goal(SHARE, 0.9))
    env.reset(seed=1)
    errors = []
    for _ in range(4):
        ref = env.soc_ref_next()[0]
        soc = env.env.soc[0]
        v = (ref - soc) / env.delta_max                              # exact for charging
        _, rew, _, _, info = env.step(act(env, v))
        errors.append(info["house_0"]["tracking_error"])
    assert max(errors) < 1e-6
    assert env.env.soc[0] == pytest.approx(0.9)


def test_self_mode_blocks_discharge_beyond_own_deficit():
    profile = flat_profile(pv=1.0, load=2.0)                          # 1 kW own deficit
    env = low_env(goal=Goal(SELF, 0.1))
    env.reset(seed=0, options={"profile": profile})
    _, _, _, _, info = env.step(act(env, -1.0))
    assert info["house_0"]["primitive_action"] == pytest.approx(-1.0 / 4.0)
    assert info["house_0"]["battery"] == pytest.approx(-1.0)
    assert info["house_0"]["pool_sell"] == info["house_0"]["grid_export"] == 0.0

    env = low_env(goal=Goal(SHARE, 0.1))
    env.reset(seed=0, options={"profile": profile})
    _, _, _, _, info = env.step(act(env, -1.0))
    assert info["house_0"]["primitive_action"] == pytest.approx(-1.0)


def test_goals_change_only_at_segment_starts_and_are_seeded():
    def goal_trace(seed):
        env = low_env()
        env.reset(seed=seed)
        trace = []
        while env.agents:
            trace.append(dict(env.goals))
            env.step(act(env, 0.0))
        return trace

    trace = goal_trace(5)
    for t in range(24):
        if t % 4:
            assert trace[t] == trace[t - 1]
    assert len({tuple(sorted(g.items())) for g in trace}) > 1
    assert trace == goal_trace(5)


def test_set_goals_overrides_sampling():
    env = low_env()
    env.reset(seed=0)
    for _ in range(4):
        env.set_goals({a: Goal(SELF, 0.7) for a in env.possible_agents})
        env.step(act(env, 0.0))
    assert all(g == Goal(SELF, 0.7) for g in env.goals.values())


# ---------------------------------------------------------------- VecEnv
def test_vec_env_slots_and_episode_end():
    vec = ParallelEnvVec([low_env] * 2, seeds=[1, 2])
    assert vec.num_envs == 8
    obs = vec.reset()
    assert obs.shape == (8, 18)
    for t in range(24):
        obs, rew, done, infos = vec.step(np.zeros((8, 1), dtype=np.float32))
        assert rew.shape == (8,) and done.shape == (8,)
        if t < 23:
            assert not done.any()
    assert done.all()
    for info in infos:
        assert info["terminal_observation"].shape == (18,)
        assert info["episode"]["l"] == 24
    assert obs[:, SEGMENT_PROGRESS].max() == 0.0                    # auto-reset to t = 0


def test_vec_env_reproducible_from_seeds():
    def rollout():
        vec = ParallelEnvVec([low_env] * 2, seeds=[3, 4])
        vec.reset()
        out = [vec.step(np.full((8, 1), 0.3, dtype=np.float32))[1] for _ in range(50)]
        return np.array(out)

    np.testing.assert_array_equal(rollout(), rollout())


# ---------------------------------------------------------------- smoke training run
def test_smoke_training_config(tmp_path):
    sys.path.insert(0, str(REPO / "scripts"))
    try:
        import train_low
    finally:
        sys.path.pop(0)
    result = train_low.main(["--config", str(REPO / "configs" / "smoke_low.yaml"), "--out-root", str(tmp_path)])

    assert Path(result["model"]).exists()
    assert any((tmp_path / "runs").rglob("events.out.tfevents.*"))
    curve = pd.read_csv(result["curve"])
    assert len(curve) >= 2 and curve["eval_end_error_mean"].notna().any()
    tracking = pd.read_csv(result["tracking"]).set_index("policy")
    assert set(tracking.index) == {"learned_ppo", "proportional_tracker", "idle"}
    assert tracking.loc["proportional_tracker", "end_error_mean"] < tracking.loc["idle", "end_error_mean"]
    summary = json.loads((tmp_path / "results" / "smoke_low_level_seed0_summary.json").read_text())
    assert summary["total_timesteps"] >= 4096

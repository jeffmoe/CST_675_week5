"""Tests for the microgrid environment (design.md §2-7)."""

from __future__ import annotations

import numpy as np
import pytest
from pettingzoo.test import parallel_api_test

from gridmas.env import DayProfile, EnvConfig, MicrogridParallelEnv, make_env, settle
from gridmas.env.config import BatteryConfig
from gridmas.utils.config import load_config

TOL = 1e-9
EVAL_SEEDS = range(10000, 10030)


def run_episode(env, seed=None, policy=None, options=None):
    """Run one episode; policy(t, agent, rng) -> action. Returns list of (rewards, infos) per step."""
    rng = np.random.default_rng(0)
    obs, _ = env.reset(seed=seed, options=options)
    trace = []
    while env.agents:
        t = env.t
        acts = {
            a: np.array([policy(t, a, rng) if policy else 0.0], dtype=np.float32)
            for a in env.agents
        }
        obs, rew, term, trunc, info = env.step(acts)
        trace.append((obs, rew, info))
    return trace


# ---------------------------------------------------------------- API and config
def test_parallel_api():
    parallel_api_test(make_env(), num_cycles=100)


def test_default_yaml_matches_design_defaults():
    assert EnvConfig.from_yaml() == EnvConfig()


def test_reward_mode_from_config():
    cfg = load_config()
    cfg["training"]["reward"] = "competitive"
    assert MicrogridParallelEnv(EnvConfig.from_dict(cfg)).reward_mode == "competitive"
    cfg["training"]["reward"] = "selfish"
    with pytest.raises(ValueError):
        EnvConfig.from_dict(cfg)


def test_episode_length_and_observation_bounds():
    env = make_env()
    trace = run_episode(env, seed=3, policy=lambda t, a, rng: rng.uniform(-1, 1))
    assert len(trace) == 24
    for obs, _, _ in trace:
        for a, o in obs.items():
            assert o.shape == (13,)
            assert env.observation_space(a).contains(o)


# ---------------------------------------------------------------- invariants
POLICIES = {
    "random": lambda t, a, rng: rng.uniform(-1, 1),
    "charge": lambda t, a, rng: 1.0,
    "discharge": lambda t, a, rng: -1.0,
    "flip": lambda t, a, rng: 1.0 if t % 2 else -1.0,
}


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("seed", range(10))
def test_battery_limits_and_energy_balance(policy, seed):
    env = make_env()
    b = env.cfg.battery
    L = env.cfg.transformer_limit_kw
    for _, _, info in run_episode(env, seed=seed, policy=POLICIES[policy]):
        for i in info.values():
            # §4.1 battery
            assert b.soc_min - TOL <= i["soc"] <= b.soc_max + TOL
            assert abs(i["battery"]) <= b.p_max_kw + TOL
            charge, discharge = max(i["battery"], 0.0), max(-i["battery"], 0.0)
            expected = i["soc_before"] + (b.eta_c * charge - discharge / b.eta_d) / b.capacity_kwh
            assert i["soc"] == pytest.approx(expected, abs=1e-9)
            # §7.4 energy balance
            supply = i["pv"] - i["curtailed"] + i["grid_import"] + i["pool_buy"]
            demand = i["load"] + i["battery"] + i["grid_export"] + i["pool_sell"]
            assert supply == pytest.approx(demand, abs=1e-9)
            assert i["pool_buy"] * i["pool_sell"] == 0.0
            assert i["grid_import"] * i["grid_export"] == 0.0
            assert min(i["curtailed"], i["grid_import"], i["grid_export"], i["pool_buy"], i["pool_sell"]) >= 0
        one = next(iter(info.values()))
        assert one["feeder_flow"] >= -L - TOL
        if one["community_curtailed"] > 0:
            assert one["feeder_flow_raw"] < -L
        buys = sum(i["pool_buy"] for i in info.values())
        sells = sum(i["pool_sell"] for i in info.values())
        assert buys == pytest.approx(sells, abs=1e-9) == pytest.approx(one["pool_cleared"], abs=1e-9)
        flow = sum(i["grid_import"] - i["grid_export"] for i in info.values())
        assert flow == pytest.approx(one["feeder_flow"], abs=1e-9)


def test_reverse_limit_cuts_battery_discharge_before_pv():
    # House 0 exports 2 kW of PV; house 1 discharges 2 kW with no load. L = 2 -> 2 kW must be cut.
    res = settle(
        pv=np.array([2.0, 0.0]), load=np.zeros(2), soc=np.array([0.5, 0.5]), u=np.array([0.0, -0.5]),
        battery=BatteryConfig(), limit_kw=2.0, p_imp=0.1, p_pool=0.075, p_fit=0.05,
    )
    assert res.feeder_flow_raw == pytest.approx(-4.0)
    assert res.feeder_flow == pytest.approx(-2.0)
    np.testing.assert_allclose(res.grid_export, [1.0, 1.0])
    np.testing.assert_allclose(res.curtailed, [1.0, 0.0])   # house 0 has no battery discharge to cut
    np.testing.assert_allclose(res.battery, [0.0, -1.0])    # house 1 keeps the energy instead


# ---------------------------------------------------------------- seeding
def test_same_seed_identical_episode():
    pol = POLICIES["random"]
    a = run_episode(make_env(), seed=42, policy=pol)
    b = run_episode(make_env(), seed=42, policy=pol)
    for (oa, ra, ia), (ob, rb, ib) in zip(a, b, strict=True):
        for agent in oa:
            np.testing.assert_array_equal(oa[agent], ob[agent])
        assert ra == rb
        assert ia == ib


def test_seed_none_resets_are_reproducible_after_seeding():
    def pv_days(env):
        env.reset(seed=7)
        days = [env.profile.pv.copy()]
        for _ in range(3):
            env.reset()
            days.append(env.profile.pv.copy())
        return days

    for x, y in zip(pv_days(make_env()), pv_days(make_env()), strict=True):
        np.testing.assert_array_equal(x, y)


def test_different_seeds_differ():
    env = make_env()
    env.reset(seed=1)
    pv1 = env.profile.pv.copy()
    env.reset(seed=2)
    assert not np.array_equal(pv1, env.profile.pv)


# ---------------------------------------------------------------- rewards on a hand-built case
def two_house_env(mode: str, limit: float = 1.0) -> MicrogridParallelEnv:
    cfg = EnvConfig(pv_kwp=(5.0, 5.0), load_scale=(1.0, 1.0), transformer_limit_kw=limit, reward_mode=mode)
    return MicrogridParallelEnv(cfg)


def hand_profile() -> DayProfile:
    pv, load = np.zeros((2, 24)), np.zeros((2, 24))
    load[0, 0] = 3.0                 # t=0  off-peak: house 0 imports 3 kW > L=1 -> 2 kWh overload
    pv[1, 1] = 4.0                   # t=1  off-peak: house 1 back-feeds 4 kW -> 3 kWh curtailed
    load[0, 16], pv[1, 16] = 2.0, 3.0  # t=16 peak: 2 kWh traded in the pool, 1 kWh exported
    return DayProfile(pv=pv, load=load, pv_forecast=pv.copy(), load_forecast=load.copy())


def rewards_by_step(mode: str, policy=None, limit: float = 1.0):
    env = two_house_env(mode, limit)
    trace = run_episode(env, options={"profile": hand_profile()}, policy=policy)
    return [np.array([r["house_0"], r["house_1"]]) for _, r, _ in trace]


def test_hand_built_cooperative_vs_competitive():
    coop = rewards_by_step("cooperative")
    comp = rewards_by_step("competitive")

    # t=0: cost [0.30, 0]; overload 2 kWh * 1.0 $/kWh only hits the cooperative reward.
    np.testing.assert_allclose(comp[0], [-0.30, 0.0])
    np.testing.assert_allclose(coop[0], [-1.15, -1.15])        # -(0.30 + 2.0) / 2
    # t=1: house 1 exports 1 kWh at 0.05 after 3 kWh curtailment (0.10 $/kWh coop penalty).
    np.testing.assert_allclose(comp[1], [0.0, 0.05])
    np.testing.assert_allclose(coop[1], [-0.125, -0.125])      # -(-0.05 + 0.30) / 2
    # t=16: pool trade at 0.225, house 1 exports the remaining 1 kWh. No penalties.
    np.testing.assert_allclose(comp[16], [-0.45, 0.50])
    np.testing.assert_allclose(coop[16], [0.025, 0.025])

    for t in range(24):
        assert coop[t][0] == coop[t][1]                          # shared reward
        if t not in (0, 1, 16):
            np.testing.assert_allclose(coop[t], 0.0)
            np.testing.assert_allclose(comp[t], 0.0)
    # Without penalties, the cooperative reward is the mean of the competitive rewards.
    assert coop[16][0] == pytest.approx(comp[16].mean())
    # With penalties, it is lower by penalty / N.
    assert coop[0][0] == pytest.approx(comp[0].mean() - 2.0 / 2)


def test_terminal_soc_credit():
    charge_first = lambda t, a, rng: 1.0 if (t == 0 and a == "house_0") else 0.0
    coop = rewards_by_step("cooperative", charge_first, limit=100.0)
    comp = rewards_by_step("competitive", charge_first, limit=100.0)
    # 4 kW for one hour: SoC +0.38, credit 0.10 * 10 * 0.38 = 0.38 at the final step.
    np.testing.assert_allclose(comp[-1], [0.38, 0.0])
    np.testing.assert_allclose(coop[-1], [0.19, 0.19])
    # Charging costs 4 kWh * 0.10 (plus house 0's own 3 kWh load): buying only to bank credit loses money.
    assert comp[0][0] == pytest.approx(-0.70)
    assert comp[0][0] + comp[-1][0] < -0.30


def test_info_carries_both_rewards():
    env = make_env()
    for _, rew, info in run_episode(env, seed=5, policy=POLICIES["random"]):
        for a, i in info.items():
            assert rew[a] == pytest.approx(i["reward_cooperative"])
    env = MicrogridParallelEnv(EnvConfig(reward_mode="competitive"))
    for _, rew, info in run_episode(env, seed=5, policy=POLICIES["random"]):
        for a, i in info.items():
            assert rew[a] == pytest.approx(i["reward_competitive"])


# ---------------------------------------------------------------- calibration (design.md §4.6)
def test_calibration_idle_batteries_stress_the_feeder():
    env = make_env()
    overload_days = curtail_days = 0
    for seed in EVAL_SEEDS:
        infos = [next(iter(i.values())) for _, _, i in run_episode(env, seed=seed)]
        overload_days += any(i["is_overload"] for i in infos)
        curtail_days += sum(i["community_curtailed"] for i in infos) > 0
    assert overload_days / len(EVAL_SEEDS) >= 0.5
    assert curtail_days / len(EVAL_SEEDS) >= 0.2

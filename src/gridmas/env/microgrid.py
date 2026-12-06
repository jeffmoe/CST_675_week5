"""Community microgrid PettingZoo ParallelEnv (design.md §2-6)."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from gridmas.env.config import EnvConfig
from gridmas.env.physics import StepResult, settle
from gridmas.env.profiles import DayProfile, generate_day, pool_prices, tou_prices

OBS_DIM = 13
OBS_FEATURES = (
    "hour_sin", "hour_cos", "soc", "pv", "load", "price_now", "price_next",
    "pv_forecast_4h", "load_forecast_4h", "feeder_flow_prev", "pool_supply_prev",
    "pool_demand_prev", "steps_remaining",
)
_INF = np.inf
_OBS_LOW = np.array([-1, -1, 0, 0, 0, 0, 0, 0, 0, -_INF, 0, 0, 0], dtype=np.float32)
_OBS_HIGH = np.array([1, 1, 1, _INF, _INF, _INF, _INF, _INF, _INF, _INF, _INF, _INF, 1], dtype=np.float32)


class MicrogridParallelEnv(ParallelEnv):
    """N households with PV and batteries behind one transformer.

    Action per agent: Box([-1], [1]) battery power as a fraction of P_max (+charge).
    reset(options={"profile": DayProfile}) replaces the generated day with a given one.
    """

    metadata = {"name": "gridmas_microgrid_v0", "render_modes": [], "is_parallelizable": True}
    render_mode = None

    def __init__(self, config: EnvConfig | None = None, reward_mode: str | None = None):
        cfg = config if config is not None else EnvConfig()
        if reward_mode is not None:
            cfg = dataclasses.replace(cfg, reward_mode=reward_mode)
        self.cfg = cfg
        self.reward_mode = cfg.reward_mode
        self.n = cfg.n_houses
        self.T = cfg.episode_hours
        self.possible_agents = [f"house_{i}" for i in range(self.n)]
        self.agents: list[str] = []

        self.price_import = tou_prices(cfg.tariff, self.T)
        self.price_pool = pool_prices(cfg.tariff, self.T)
        self._price_norm = max(cfg.tariff.peak, cfg.tariff.offpeak, cfg.tariff.shoulder)

        self._obs_space = spaces.Box(_OBS_LOW, _OBS_HIGH, dtype=np.float32)
        self._act_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self._obs_spaces = {a: self._obs_space for a in self.possible_agents}
        self._act_spaces = {a: self._act_space for a in self.possible_agents}
        self.state_space = spaces.Box(
            np.tile(_OBS_LOW, self.n), np.tile(_OBS_HIGH, self.n), dtype=np.float32
        )

        self._seed_rng: np.random.Generator | None = None
        self.profile: DayProfile | None = None
        self.t = 0
        self.soc = np.zeros(self.n)
        self.soc0 = np.zeros(self.n)
        self._prev_flow = self._prev_supply = self._prev_demand = 0.0

    # ------------------------------------------------------------------ spaces
    def observation_space(self, agent: str) -> spaces.Box:
        return self._obs_spaces[agent]

    def action_space(self, agent: str) -> spaces.Box:
        return self._act_spaces[agent]

    # ------------------------------------------------------------------ API
    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None):
        if seed is not None:
            day_seed: Any = seed
            self._seed_rng = np.random.default_rng([seed, 1])  # stream for later seed=None resets
        else:
            if self._seed_rng is None:
                self._seed_rng = np.random.default_rng()
            day_seed = int(self._seed_rng.integers(2**63 - 1))

        profile = (options or {}).get("profile")
        if profile is None:
            profile = generate_day(self.cfg, day_seed)
        elif np.shape(profile.pv) != (self.n, self.T):
            raise ValueError(f"profile must be shaped ({self.n}, {self.T})")
        self.profile = profile
        self.episode_seed = seed

        self.agents = list(self.possible_agents)
        self.t = 0
        self.soc = np.full(self.n, self.cfg.battery.soc_init, dtype=float)
        self.soc0 = self.soc.copy()
        self._prev_flow = self._prev_supply = self._prev_demand = 0.0

        obs = self._observations()
        infos = {a: {"t": 0, "soc": float(self.soc[i])} for i, a in enumerate(self.agents)}
        return obs, infos

    def step(self, actions: dict[str, Any]):
        if not self.agents:
            raise RuntimeError("step() called on a finished episode; call reset()")
        t, cfg = self.t, self.cfg
        u = np.array(
            [float(np.asarray(actions.get(a, 0.0), dtype=float).reshape(-1)[0]) for a in self.possible_agents]
        )
        soc_before = self.soc.copy()
        res = settle(
            pv=self.profile.pv[:, t], load=self.profile.load[:, t], soc=self.soc, u=u,
            battery=cfg.battery, limit_kw=cfg.transformer_limit_kw,
            p_imp=self.price_import[t], p_pool=self.price_pool[t], p_fit=cfg.tariff.feed_in,
        )
        self.soc = res.soc_next
        self._prev_flow, self._prev_supply, self._prev_demand = (
            res.feeder_flow, res.pool_supply, res.pool_demand,
        )
        self.t = t + 1
        done = self.t >= self.T

        credit = np.zeros(self.n)
        if done:
            credit = cfg.reward.p_term * cfg.battery.capacity_kwh * (self.soc - self.soc0)
        r_coop, r_comp = self._rewards(res, credit)
        rewards_arr = r_comp if self.reward_mode == "competitive" else np.full(self.n, r_coop)

        agents = list(self.agents)
        rewards = {a: float(rewards_arr[i]) for i, a in enumerate(agents)}
        terminations = {a: done for a in agents}
        truncations = {a: False for a in agents}
        infos = self._infos(t, res, soc_before, credit, r_coop, r_comp)
        obs = self._observations()
        if done:
            self.agents = []
        return obs, rewards, terminations, truncations, infos

    def observe(self) -> dict[str, np.ndarray]:
        """Current observations of the live agents (same as the last reset/step returned)."""
        return self._observations()

    def state(self) -> np.ndarray:
        """Global state for centralised training only (design.md §2.2 privacy rule)."""
        return np.concatenate([self._obs_for(i) for i in range(self.n)])

    def render(self) -> None:
        return None

    def close(self) -> None:
        return None

    # ------------------------------------------------------------------ internals
    def _rewards(self, res: StepResult, credit: np.ndarray) -> tuple[float, np.ndarray]:
        rc = self.cfg.reward
        penalty = rc.lambda_overload * res.overload + rc.lambda_curtail * float(res.curtailed.sum())
        r_coop = -(float(res.cost.sum()) + penalty - float(credit.sum())) / self.n
        r_comp = -res.cost + credit
        return r_coop, r_comp

    def _observations(self) -> dict[str, np.ndarray]:
        return {a: self._obs_for(i) for i, a in enumerate(self.possible_agents) if a in self.agents}

    def _obs_for(self, i: int) -> np.ndarray:
        cfg, t, T = self.cfg, self.t, self.T
        P, L, H = cfg.p_ref_kw, cfg.transformer_limit_kw, cfg.forecast_hours
        in_ep = t < T
        angle = 2.0 * np.pi * t / 24.0
        o = np.array([
            np.sin(angle),
            np.cos(angle),
            self.soc[i],
            self.profile.pv[i, t] / P if in_ep else 0.0,
            self.profile.load[i, t] / P if in_ep else 0.0,
            self.price_import[t % T] / self._price_norm,
            self.price_import[(t + 1) % T] / self._price_norm,
            self.profile.pv_forecast[i, t:t + H].sum() / (H * P),
            self.profile.load_forecast[i, t:t + H].sum() / (H * P),
            self._prev_flow / L,
            self._prev_supply / L,
            self._prev_demand / L,
            (T - t) / T,
        ], dtype=np.float32)
        return np.clip(o, _OBS_LOW, _OBS_HIGH)

    def _infos(self, t, res: StepResult, soc_before, credit, r_coop, r_comp) -> dict[str, dict]:
        community = {
            "t": t,
            "feeder_flow": res.feeder_flow,
            "feeder_flow_raw": res.feeder_flow_raw,
            "transformer_limit": self.cfg.transformer_limit_kw,
            "overload": res.overload,
            "is_overload": res.overload > 0.0,
            "community_curtailed": float(res.curtailed.sum()),
            "community_cost": float(res.cost.sum()),
            "pool_supply": res.pool_supply,
            "pool_demand": res.pool_demand,
            "pool_cleared": res.pool_cleared,
            "price_import": float(self.price_import[t]),
            "price_pool": float(self.price_pool[t]),
            "price_feed_in": self.cfg.tariff.feed_in,
            "reward_cooperative": r_coop,
        }
        infos = {}
        for i, a in enumerate(self.possible_agents):
            infos[a] = {
                **community,
                "pv": float(self.profile.pv[i, t]),
                "load": float(self.profile.load[i, t]),
                "soc_before": float(soc_before[i]),
                "soc": float(self.soc[i]),
                "battery_cmd": float(res.battery_cmd[i]),
                "battery": float(res.battery[i]),
                "grid_import": float(res.grid_import[i]),
                "grid_export": float(res.grid_export[i]),
                "pool_buy": float(res.buy[i]),
                "pool_sell": float(res.sell[i]),
                "curtailed": float(res.curtailed[i]),
                "cost": float(res.cost[i]),
                "terminal_credit": float(credit[i]),
                "reward_competitive": float(r_comp[i]),
            }
        return infos


def make_env(config_path: str | None = None, **overrides: Any) -> MicrogridParallelEnv:
    """Build the env from a YAML config (default configs/default.yaml)."""
    return MicrogridParallelEnv(EnvConfig.from_yaml(config_path), **overrides)

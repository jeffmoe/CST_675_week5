"""Low-level problem of the hierarchy (design.md §2.3, §3.3, §5.3).

Wraps the microgrid env. Each agent receives a goal (mode, target SoC) at every segment start
(t = 0, K, 2K, ...). By default goals are sampled uniformly at random, which is how the low level is
trained; the high level (a later branch) supplies them through ``goal_fn`` or ``set_goals``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from gridmas.env.microgrid import _OBS_HIGH, _OBS_LOW, MicrogridParallelEnv
from gridmas.hrl.goals import DEFAULT_TARGETS, SELF, SHARE, Goal, sample_goal

LOW_OBS_DIM = 18
# Extra features appended to the 13 env features (design.md §2.3)
IS_SELF, IS_SHARE, TARGET, SOC_REF_NEXT, SEGMENT_PROGRESS = 13, 14, 15, 16, 17
_LOW = np.concatenate([_OBS_LOW, np.zeros(5, dtype=np.float32)])
_HIGH = np.concatenate([_OBS_HIGH, np.ones(5, dtype=np.float32)])

GoalFn = Callable[[str, np.ndarray], Goal]


@dataclass(frozen=True)
class HRLConfig:
    interval: int = 4                         # K
    targets: tuple[float, ...] = DEFAULT_TARGETS
    beta: float = 0.1                         # weight of the extrinsic term in r_low

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> "HRLConfig":
        h = dict(cfg.get("hrl") or {})
        if "targets" in h:
            h["targets"] = tuple(float(x) for x in h["targets"])
        return cls(**h)


def self_mode_floor(load_kw: np.ndarray, pv_kw: np.ndarray, p_max_kw: float) -> np.ndarray:
    """SELF mode lower bound on u: the battery may discharge only up to the own net deficit."""
    return -np.maximum(load_kw - pv_kw, 0.0) / p_max_kw


class LowLevelParallelEnv(ParallelEnv):
    """Goal-conditioned low-level env. Action: v in [-1, 1]; reward: intrinsic r_low."""

    metadata = {"name": "gridmas_low_level_v0", "render_modes": [], "is_parallelizable": True}
    render_mode = None

    def __init__(
        self,
        env: MicrogridParallelEnv,
        hrl: HRLConfig | None = None,
        goal_fn: GoalFn | None = None,
    ):
        self.env = env
        self.hrl = hrl or HRLConfig()
        if env.T % self.hrl.interval:
            raise ValueError("episode length must be a multiple of the high-level interval")
        self.goal_fn = goal_fn
        self.possible_agents = list(env.possible_agents)
        self.agents: list[str] = []
        b = env.cfg.battery
        self.delta_max = b.p_max_kw * b.eta_c / b.capacity_kwh
        self._obs_space = spaces.Box(_LOW, _HIGH, dtype=np.float32)
        self._act_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self._goal_rng = np.random.default_rng()
        self.goals: dict[str, Goal] = {}
        self.segment_start_soc = np.zeros(env.n)
        self._pending_goals: dict[str, Goal] = {}

    def observation_space(self, agent: str) -> spaces.Box:
        return self._obs_space

    def action_space(self, agent: str) -> spaces.Box:
        return self._act_space

    # ------------------------------------------------------------------ goals
    def set_goals(self, goals: dict[str, Goal]) -> None:
        """Goals to use at the next segment start (overrides goal_fn and random sampling)."""
        self._pending_goals = dict(goals)

    def assign_goals(self, goals: dict[str, Goal]) -> dict[str, np.ndarray]:
        """Replace the goals of the segment that starts now; returns the updated observations.

        Used by the high level, which chooses goals after seeing the segment-start observation.
        """
        if self.env.t % self.hrl.interval:
            raise RuntimeError("goals can only be assigned at a segment start")
        self.segment_start_soc = self.env.soc.copy()
        self.goals = {a: goals[a] for a in self.possible_agents}
        self._pending_goals = {}
        return self._augment(self.env.observe())

    def _start_segment(self, env_obs: dict[str, np.ndarray]) -> None:
        self.segment_start_soc = self.env.soc.copy()
        new = {}
        for a in self.possible_agents:
            if a in self._pending_goals:
                new[a] = self._pending_goals[a]
            elif self.goal_fn is not None:
                new[a] = self.goal_fn(a, env_obs[a])
            else:
                new[a] = sample_goal(self._goal_rng, self.hrl.targets)
        self.goals = new
        self._pending_goals = {}

    def soc_ref_next(self) -> np.ndarray:
        """soc_ref_{t+1} for the step about to be taken (design.md §5.3)."""
        tau = self.env.t % self.hrl.interval
        g = np.array([self.goals[a].target for a in self.possible_agents])
        s0 = self.segment_start_soc
        return s0 + (g - s0) * (tau + 1) / self.hrl.interval

    def _augment(self, env_obs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        tau = self.env.t % self.hrl.interval
        ref = self.soc_ref_next() if self.env.t < self.env.T else self.segment_start_soc
        out = {}
        for i, a in enumerate(self.possible_agents):
            if a not in env_obs:
                continue
            goal = self.goals[a]
            extra = np.array(
                [goal.mode == SELF, goal.mode == SHARE, goal.target, ref[i], tau / self.hrl.interval],
                dtype=np.float32,
            )
            out[a] = np.clip(np.concatenate([env_obs[a], extra]), _LOW, _HIGH)
        return out

    # ------------------------------------------------------------------ API
    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None):
        env_obs, infos = self.env.reset(seed=seed, options=options)
        if seed is not None:
            self._goal_rng = np.random.default_rng([seed, 2])
        elif self.env._seed_rng is not None:
            self._goal_rng = np.random.default_rng(int(self.env._seed_rng.integers(2**63 - 1)))
        self.agents = list(self.env.agents)
        self._start_segment(env_obs)
        return self._augment(env_obs), infos

    def primitive_actions(self, actions: dict[str, Any]) -> dict[str, np.ndarray]:
        """Map low-level v to the env's primitive u (design.md §3.3)."""
        env, t = self.env, self.env.t
        floor = self_mode_floor(env.profile.load[:, t], env.profile.pv[:, t], env.cfg.battery.p_max_kw)
        out = {}
        for i, a in enumerate(self.possible_agents):
            v = float(np.clip(np.asarray(actions.get(a, 0.0), dtype=float).reshape(-1)[0], -1.0, 1.0))
            if self.goals[a].mode == SELF:
                v = max(v, float(floor[i]))
            out[a] = np.array([v], dtype=np.float32)
        return out

    def step(self, actions: dict[str, Any]):
        ref = self.soc_ref_next()
        u = self.primitive_actions(actions)
        goals = self.goals
        env_obs, r_ext, term, trunc, infos = self.env.step(u)
        soc = self.env.soc
        rewards = {}
        for i, a in enumerate(self.possible_agents):
            err = abs(soc[i] - ref[i])
            r = -err / self.delta_max + self.hrl.beta * r_ext[a]
            rewards[a] = float(r)
            infos[a].update(
                goal_mode=goals[a].mode, goal_target=goals[a].target, soc_ref=float(ref[i]),
                tracking_error=float(err), reward_extrinsic=float(r_ext[a]), reward_intrinsic=float(r),
                primitive_action=float(u[a][0]),
                segment_end=self.env.t % self.hrl.interval == 0,
            )
        self.agents = list(self.env.agents)
        if self.env.t < self.env.T and self.env.t % self.hrl.interval == 0:
            self._start_segment(env_obs)
        return self._augment(env_obs), rewards, term, trunc, infos

    def state(self) -> np.ndarray:
        return self.env.state()

    def close(self) -> None:
        self.env.close()

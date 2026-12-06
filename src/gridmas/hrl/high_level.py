"""High-level problem of the hierarchy (design.md §3.2, §5.5).

One high-level action per agent (Discrete(10): mode x target SoC) sets that agent's goal; the
frozen low-level policy then acts for K = interval steps. The high-level reward is the
extrinsic reward over the segment, discounted within it: R = sum_tau gamma^tau r_ext.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from gridmas.env.microgrid import OBS_DIM
from gridmas.hrl.goals import decode_goal
from gridmas.hrl.low_level import LowLevelParallelEnv

LowPolicy = Callable[[dict[str, np.ndarray]], dict[str, np.ndarray]]


class HighLevelParallelEnv(ParallelEnv):
    metadata = {"name": "gridmas_high_level_v0", "render_modes": [], "is_parallelizable": True}
    render_mode = None

    def __init__(self, low_env: LowLevelParallelEnv, low_policy: LowPolicy, gamma: float = 0.99):
        self.low = low_env
        self.low_policy = low_policy
        self.gamma = gamma
        self.K = low_env.hrl.interval
        self.targets = low_env.hrl.targets
        self.possible_agents = list(low_env.possible_agents)
        self.agents: list[str] = []
        self._obs_space = low_env.env.observation_space(self.possible_agents[0])
        self._act_space = spaces.Discrete(2 * len(self.targets))
        self._low_obs: dict[str, np.ndarray] = {}

    def observation_space(self, agent: str) -> spaces.Box:
        return self._obs_space

    def action_space(self, agent: str) -> spaces.Discrete:
        return self._act_space

    @staticmethod
    def _high_obs(low_obs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """High-level observation = env observation at the segment start (design.md §2.3)."""
        return {a: o[:OBS_DIM].copy() for a, o in low_obs.items()}

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None):
        self._low_obs, infos = self.low.reset(seed=seed, options=options)
        self.agents = list(self.low.agents)
        return self._high_obs(self._low_obs), infos

    def step(self, actions: dict[str, Any]):
        goals = {a: decode_goal(int(np.asarray(actions[a]).reshape(-1)[0]), self.targets)
                 for a in self.possible_agents}
        obs = self.low.assign_goals(goals)
        returns = dict.fromkeys(self.possible_agents, 0.0)
        step_infos: dict[str, list[dict]] = {a: [] for a in self.possible_agents}
        for tau in range(self.K):
            obs, _, term, trunc, infos = self.low.step(self.low_policy(obs))
            for a in self.possible_agents:
                returns[a] += self.gamma**tau * infos[a]["reward_extrinsic"]
                step_infos[a].append(infos[a])
            if not self.low.agents:
                break
        self._low_obs = obs
        agents = list(self.agents)
        self.agents = list(self.low.agents)
        out_infos = {
            a: {"goal": goals[a], "step_infos": step_infos[a],
                "segment_extrinsic_undiscounted": float(sum(i["reward_extrinsic"] for i in step_infos[a]))}
            for a in agents
        }
        return (
            self._high_obs(obs),
            {a: float(returns[a]) for a in agents},
            {a: term[a] for a in agents},
            {a: trunc[a] for a in agents},
            out_infos,
        )

    def state(self) -> np.ndarray:
        return self.low.state()

    def close(self) -> None:
        self.low.close()

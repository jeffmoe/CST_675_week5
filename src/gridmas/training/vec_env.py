"""Expose copies of a PettingZoo ParallelEnv as one SB3 VecEnv with parameter sharing.

Slot ``k * n_agents + j`` is agent ``j`` of copy ``k``. All agents in a copy act together and
the episode ends for all of them at once (true for the microgrid), so a finished copy is reset
as a whole and every slot gets SB3's ``terminal_observation`` and ``episode`` info.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from pettingzoo import ParallelEnv
from stable_baselines3.common.vec_env.base_vec_env import VecEnv, VecEnvIndices


class ParallelEnvVec(VecEnv):
    def __init__(self, env_fns: Sequence[Callable[[], ParallelEnv]], seeds: Sequence[int] | None = None):
        self.envs = [fn() for fn in env_fns]
        self.agents = list(self.envs[0].possible_agents)
        self.n_agents = len(self.agents)
        a0 = self.agents[0]
        super().__init__(
            num_envs=len(self.envs) * self.n_agents,
            observation_space=self.envs[0].observation_space(a0),
            action_space=self.envs[0].action_space(a0),
        )
        self._first_seeds = list(seeds) if seeds is not None else [None] * len(self.envs)
        self._actions: np.ndarray | None = None
        self._ep_return = np.zeros(self.num_envs)
        self._ep_len = np.zeros(self.num_envs, dtype=int)
        self._t0 = time.time()

    # ------------------------------------------------------------------ helpers
    def _stack(self, obs_per_env: list[dict[str, np.ndarray]]) -> np.ndarray:
        return np.stack([o[a] for o in obs_per_env for a in self.agents]).astype(np.float32)

    def _reset_env(self, k: int) -> dict[str, np.ndarray]:
        seed = self._first_seeds[k]
        self._first_seeds[k] = None          # later resets continue the env's own seeded stream
        obs, _ = self.envs[k].reset(seed=seed)
        return obs

    # ------------------------------------------------------------------ VecEnv API
    def reset(self) -> np.ndarray:
        obs = [self._reset_env(k) for k in range(len(self.envs))]
        self._ep_return[:] = 0.0
        self._ep_len[:] = 0
        self.reset_infos = [{} for _ in range(self.num_envs)]
        return self._stack(obs)

    def step_async(self, actions: np.ndarray) -> None:
        self._actions = np.asarray(actions)

    def step_wait(self):
        obs_out, rew_out, done_out, info_out = [], [], [], []
        for k, env in enumerate(self.envs):
            acts = {a: self._actions[k * self.n_agents + j] for j, a in enumerate(self.agents)}
            obs, rew, term, trunc, infos = env.step(acts)
            done = all(term[a] or trunc[a] for a in self.agents)
            slots = range(k * self.n_agents, (k + 1) * self.n_agents)
            for j, (a, s) in enumerate(zip(self.agents, slots)):
                self._ep_return[s] += rew[a]
                self._ep_len[s] += 1
            if done:
                terminal = obs
                for a, s in zip(self.agents, slots):
                    infos[a] = dict(infos[a])
                    infos[a]["terminal_observation"] = terminal[a].astype(np.float32)
                    infos[a]["TimeLimit.truncated"] = bool(trunc[a] and not term[a])
                    infos[a]["episode"] = {
                        "r": float(self._ep_return[s]), "l": int(self._ep_len[s]),
                        "t": round(time.time() - self._t0, 6),
                    }
                    self._ep_return[s] = 0.0
                    self._ep_len[s] = 0
                obs = self._reset_env(k)
            obs_out.append(obs)
            rew_out.extend(rew[a] for a in self.agents)
            done_out.extend([done] * self.n_agents)
            info_out.extend(infos[a] for a in self.agents)
        return (
            self._stack(obs_out),
            np.asarray(rew_out, dtype=np.float32),
            np.asarray(done_out, dtype=bool),
            info_out,
        )

    def close(self) -> None:
        for env in self.envs:
            env.close()

    def _env_indices(self, indices: VecEnvIndices) -> list[int]:
        slots = self._get_indices(indices)
        return sorted({s // self.n_agents for s in slots})

    def get_attr(self, attr_name: str, indices: VecEnvIndices = None) -> list[Any]:
        return [getattr(self.envs[s // self.n_agents], attr_name) for s in self._get_indices(indices)]

    def set_attr(self, attr_name: str, value: Any, indices: VecEnvIndices = None) -> None:
        for k in self._env_indices(indices):
            setattr(self.envs[k], attr_name, value)

    def env_method(self, method_name: str, *args, indices: VecEnvIndices = None, **kwargs) -> list[Any]:
        return [
            getattr(self.envs[s // self.n_agents], method_name)(*args, **kwargs)
            for s in self._get_indices(indices)
        ]

    def env_is_wrapped(self, wrapper_class, indices: VecEnvIndices = None) -> list[bool]:
        return [False] * len(self._get_indices(indices))

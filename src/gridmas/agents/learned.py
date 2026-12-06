"""Learned policies: SB3 models wrapped for evaluation, and the hierarchical player."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from gridmas.evaluation.metrics import StepInfos
from gridmas.evaluation.tracking import LowPolicy, proportional_tracker, sb3_policy
from gridmas.hrl.high_level import HighLevelParallelEnv
from gridmas.hrl.low_level import LowLevelParallelEnv
from gridmas.utils.config import REPO_ROOT


class SB3Policy:
    """A shared SB3 policy acting on the env's primitive action (flat baseline)."""

    def __init__(self, model, name: str = "flat_ppo"):
        self.model = model
        self.name = name

    def reset(self, seed: int | None = None) -> None:
        pass

    def act(self, obs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        agents = sorted(obs)
        actions, _ = self.model.predict(np.stack([obs[a] for a in agents]), deterministic=True)
        return {a: np.asarray(actions[j], dtype=np.float32).reshape(1) for j, a in enumerate(agents)}


def load_low_policy(spec: str, low_env: LowLevelParallelEnv) -> LowPolicy:
    """``proportional`` for the rule-based tracker, otherwise a path to a saved low-level PPO model."""
    if spec == "proportional":
        return proportional_tracker(low_env.delta_max)
    path = Path(spec)
    if not path.is_absolute():
        path = REPO_ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"low-level model not found: {path} (run scripts/train_low.py first)")
    return sb3_policy(PPO.load(path, device="cpu"))


def play_hierarchical(
    hl_env: HighLevelParallelEnv, model, seed: int | None
) -> tuple[list[StepInfos], list[dict[str, float]]]:
    """One episode with a deterministic high-level model; returns per-hour infos and extrinsic rewards."""
    obs, _ = hl_env.reset(seed=seed)
    agents = list(hl_env.possible_agents)
    infos_out, rewards_out = [], []
    while hl_env.agents:
        acts, _ = model.predict(np.stack([obs[a] for a in agents]), deterministic=True)
        obs, _, _, _, infos = hl_env.step({a: int(acts[j]) for j, a in enumerate(agents)})
        for k in range(len(infos[agents[0]]["step_infos"])):
            step = {a: infos[a]["step_infos"][k] for a in agents}
            infos_out.append(step)
            rewards_out.append({a: step[a]["reward_extrinsic"] for a in agents})
    return infos_out, rewards_out

"""Train the shared high-level PPO policy (frozen low level), or the flat PPO baseline.

``level="high"``: action = goal index every K hours, reward = discounted extrinsic return of the
segment (design.md §5.5), PPO discount gamma^K.
``level="flat"``: action = primitive battery power every hour, reward = extrinsic, discount gamma.
Both share one policy across households and evaluate with the full design.md §7.2 metrics.
"""

from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from gridmas.agents.learned import SB3Policy, load_low_policy, play_hierarchical
from gridmas.env.config import EnvConfig
from gridmas.env.microgrid import MicrogridParallelEnv
from gridmas.evaluation.metrics import steps_to_convergence
from gridmas.evaluation.runner import evaluate, evaluate_with
from gridmas.hrl.high_level import HighLevelParallelEnv
from gridmas.hrl.low_level import HRLConfig, LowLevelParallelEnv
from gridmas.training.low_level import copy_seeds, eval_seeds
from gridmas.training.vec_env import ParallelEnvVec

LEVELS = ("high", "flat")
CURVE_METRICS = ("episode_reward", "community_cost", "overload_hours", "fairness_jain")


def _env_cfg(cfg: dict[str, Any], reward_mode: str) -> EnvConfig:
    return dataclasses.replace(EnvConfig.from_dict(cfg), reward_mode=reward_mode)


class Setup:
    """Builds envs and evaluators for one (level, reward mode)."""

    def __init__(self, cfg: dict[str, Any], level: str, reward_mode: str):
        if level not in LEVELS:
            raise ValueError(f"level must be one of {LEVELS}")
        self.cfg, self.level, self.reward_mode = cfg, level, reward_mode
        self.env_cfg = _env_cfg(cfg, reward_mode)
        self.hrl = HRLConfig.from_dict(cfg)
        self.gamma = float(cfg["training"].get("gamma", 0.99))
        self.lcfg = cfg["training"]["high_level" if level == "high" else "flat"]
        self._low_policy = None
        self.n_agents = self.env_cfg.n_houses
        # env hours consumed per SB3 timestep (one timestep = one agent decision)
        self.hours_per_timestep = (self.hrl.interval if level == "high" else 1) / self.n_agents

    def low_policy(self):
        if self._low_policy is None:
            spec = self.cfg["training"]["high_level"]["low_level_policy"]
            self._low_policy = load_low_policy(spec, self._low_env())
        return self._low_policy

    def _low_env(self) -> LowLevelParallelEnv:
        return LowLevelParallelEnv(MicrogridParallelEnv(self.env_cfg), self.hrl)

    def make_env(self):
        if self.level == "flat":
            return MicrogridParallelEnv(self.env_cfg)
        return HighLevelParallelEnv(self._low_env(), self.low_policy(), self.gamma)

    @property
    def ppo_gamma(self) -> float:
        return self.gamma ** self.hrl.interval if self.level == "high" else self.gamma

    def evaluate(self, model, seeds, name: str, run_info: dict | None = None) -> pd.DataFrame:
        base = MicrogridParallelEnv(self.env_cfg)
        if self.level == "flat":
            return evaluate(base, SB3Policy(model, name), seeds, run_info)
        hl_env = self.make_env()
        return evaluate_with(base, name, lambda s: play_hierarchical(hl_env, model, s), seeds, run_info)


class CurveCallback(BaseCallback):
    """Training reward every rollout; full-metric evaluation every ``eval_every`` env hours."""

    def __init__(self, setup: Setup, eval_every: int, seeds):
        super().__init__()
        self.setup, self.eval_every, self.seeds = setup, eval_every, seeds
        self.next_eval = 0
        self.rows: list[dict[str, float]] = []
        self.t0 = time.perf_counter()

    def _on_step(self) -> bool:
        return True

    def _eval_row(self) -> dict[str, float]:
        df = self.setup.evaluate(self.model, self.seeds, "curve")
        out = {f"eval_{k}": float(df[k].mean()) for k in CURVE_METRICS}
        for k, v in out.items():
            self.logger.record(k.replace("eval_", "eval/"), v)
        return out

    def _on_rollout_end(self) -> None:
        env_steps = int(self.num_timesteps * self.setup.hours_per_timestep)
        buf = self.model.ep_info_buffer
        row = {
            "timesteps": self.num_timesteps, "env_steps": env_steps,
            "wall_s": time.perf_counter() - self.t0,
            "train_ep_reward_mean": float(np.mean([e["r"] for e in buf])) if buf else np.nan,
        }
        if env_steps >= self.next_eval:
            row.update(self._eval_row())
            self.next_eval += self.eval_every
        self.rows.append(row)

    def _on_training_end(self) -> None:
        if self.rows and "eval_episode_reward" not in self.rows[-1]:
            self.rows[-1].update(self._eval_row())


def train_run(
    cfg: dict[str, Any], level: str, reward_mode: str, seed: int, out_root: str | Path = "."
) -> dict[str, Any]:
    """Train one (level, reward mode, seed); write curve, eval and summary to results/, model to checkpoints/."""
    torch.set_num_threads(1)   # runs are parallelised across processes instead
    setup = Setup(cfg, level, reward_mode)
    out_root = Path(out_root)
    prefix = cfg.get("experiment", {}).get("prefix", "")
    name = f"{prefix}{level}_{reward_mode}_seed{seed}"
    dirs = {d: out_root / d for d in ("runs", "results", "checkpoints")}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    lcfg = setup.lcfg
    n_copies = int(lcfg["n_envs"])
    vec = ParallelEnvVec([setup.make_env] * n_copies, seeds=copy_seeds(seed, n_copies))
    ppo_kwargs = dict(lcfg.get("ppo") or {})
    net_arch = ppo_kwargs.pop("net_arch", [64, 64])
    model = PPO(
        "MlpPolicy", vec, seed=seed, device="cpu", verbose=0, gamma=setup.ppo_gamma,
        tensorboard_log=str(dirs["runs"]), policy_kwargs={"net_arch": list(net_arch)}, **ppo_kwargs,
    )
    ev = cfg["evaluation"]
    cb = CurveCallback(setup, int(ev["interval_steps"]), eval_seeds(cfg, int(lcfg.get("curve_eval_seeds", 10))))

    t0 = time.perf_counter()
    model.learn(total_timesteps=int(lcfg["total_timesteps"]), callback=cb, tb_log_name=name)
    train_time = time.perf_counter() - t0
    model_path = dirs["checkpoints"] / f"{name}.zip"
    model.save(model_path)
    vec.close()

    curve = pd.DataFrame(cb.rows)
    curve.to_csv(dirs["results"] / f"{name}_curve.csv", index=False)
    pts = curve.dropna(subset=["eval_episode_reward"])
    convergence = steps_to_convergence(
        pts["env_steps"].tolist(), pts["eval_episode_reward"].tolist(), tol=float(ev.get("convergence_tol", 0.05))
    )
    run_info = {"steps_to_convergence": convergence, "train_time_s": round(train_time, 1)}
    eval_df = setup.evaluate(model, eval_seeds(cfg), f"{level}_ppo", run_info)
    eval_df.insert(1, "train_seed", seed)
    eval_df.to_csv(dirs["results"] / f"{name}_eval.csv", index=False)

    summary = {
        "name": name, "level": level, "reward_mode": reward_mode, "seed": seed,
        "total_timesteps": int(model.num_timesteps),
        "env_steps": int(model.num_timesteps * setup.hours_per_timestep),
        "train_time_s": round(train_time, 1),
        "steps_to_convergence_env": convergence,
        "low_level_policy": cfg["training"]["high_level"]["low_level_policy"] if level == "high" else None,
        "community_cost": float(eval_df["community_cost"].mean()),
        "episode_reward": float(eval_df["episode_reward"].mean()),
        "model": str(model_path),
    }
    (dirs["results"] / f"{name}_summary.json").write_text(json.dumps(summary, indent=2))
    return summary

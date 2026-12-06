"""Train the shared low-level PPO policy on random goals (design.md §5.3)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from gridmas.env.config import EnvConfig
from gridmas.env.microgrid import MicrogridParallelEnv
from gridmas.evaluation.metrics import steps_to_convergence
from gridmas.evaluation.tracking import (
    idle_policy,
    proportional_tracker,
    sb3_policy,
    tracking_segments,
    tracking_summary,
)
from gridmas.hrl.low_level import HRLConfig, LowLevelParallelEnv
from gridmas.training.vec_env import ParallelEnvVec


def make_low_env(cfg: dict[str, Any]) -> LowLevelParallelEnv:
    return LowLevelParallelEnv(MicrogridParallelEnv(EnvConfig.from_dict(cfg)), HRLConfig.from_dict(cfg))


def eval_seeds(cfg: dict[str, Any], count: int | None = None) -> range:
    s = cfg["evaluation"]["seeds"]
    return range(s["start"], s["start"] + (count if count is not None else s["count"]))


def copy_seeds(seed: int, n: int) -> list[int]:
    """Per-copy first-episode seeds from SeedSequence(seed) (design.md §6)."""
    return [int(c.generate_state(1)[0]) for c in np.random.SeedSequence(seed).spawn(n)]


class CurveCallback(BaseCallback):
    """Records the training reward each rollout and a tracking evaluation every ``eval_every`` env steps."""

    def __init__(self, cfg: dict[str, Any], n_agents: int, eval_every: int, n_eval_seeds: int):
        super().__init__()
        self.eval_env = make_low_env(cfg)
        self.seeds = eval_seeds(cfg, n_eval_seeds)
        self.n_agents = n_agents
        self.eval_every = eval_every
        self.next_eval = 0
        self.rows: list[dict[str, float]] = []
        self.t0 = time.perf_counter()

    def _on_step(self) -> bool:
        return True

    def _evaluate(self) -> dict[str, float]:
        summary = tracking_summary(tracking_segments(self.eval_env, sb3_policy(self.model), self.seeds))
        for k in ("episode_intrinsic_reward", "end_error_mean", "hit_rate", "step_error_mean"):
            self.logger.record(f"eval/{k}", summary[k])
        return summary

    def _on_rollout_end(self) -> None:
        env_steps = self.num_timesteps // self.n_agents
        buf = self.model.ep_info_buffer
        row = {
            "timesteps": self.num_timesteps,
            "env_steps": env_steps,
            "wall_s": time.perf_counter() - self.t0,
            "train_ep_reward_mean": float(np.mean([e["r"] for e in buf])) if buf else np.nan,
        }
        if env_steps >= self.next_eval:
            row.update({f"eval_{k}": v for k, v in self._evaluate().items()})
            self.next_eval += self.eval_every
        self.rows.append(row)

    def _on_training_end(self) -> None:
        last = self.rows[-1] if self.rows else None
        if last is not None and "eval_end_error_mean" not in last:
            last.update({f"eval_{k}": v for k, v in self._evaluate().items()})


def train_low_level(cfg: dict[str, Any], out_root: str | Path = ".") -> dict[str, Any]:
    """Train, evaluate and save. Writes runs/, results/ and checkpoints/ under ``out_root``."""
    out_root = Path(out_root)
    tcfg = cfg["training"]
    lcfg = tcfg["low_level"]
    seed = int(tcfg.get("seed", 0))
    name = f"{cfg.get('experiment', {}).get('name', 'low_level')}_seed{seed}"
    runs_dir, results_dir, ckpt_dir = (out_root / d for d in ("runs", "results", "checkpoints"))
    for d in (runs_dir, results_dir, ckpt_dir):
        d.mkdir(parents=True, exist_ok=True)

    n_copies = int(lcfg["n_envs"])
    vec = ParallelEnvVec([lambda: make_low_env(cfg)] * n_copies, seeds=copy_seeds(seed, n_copies))
    n_agents = vec.n_agents
    ppo_kwargs = dict(lcfg.get("ppo") or {})
    net_arch = ppo_kwargs.pop("net_arch", [64, 64])
    model = PPO(
        "MlpPolicy", vec, seed=seed, device="cpu", verbose=0, gamma=float(tcfg.get("gamma", 0.99)),
        tensorboard_log=str(runs_dir), policy_kwargs={"net_arch": list(net_arch)}, **ppo_kwargs,
    )
    curve_cb = CurveCallback(
        cfg, n_agents, eval_every=int(cfg["evaluation"]["interval_steps"]),
        n_eval_seeds=int(lcfg.get("curve_eval_seeds", 10)),
    )

    t0 = time.perf_counter()
    model.learn(total_timesteps=int(lcfg["total_timesteps"]), callback=curve_cb, tb_log_name=name)
    train_time = time.perf_counter() - t0
    model_path = ckpt_dir / f"{name}.zip"
    model.save(model_path)

    curve = pd.DataFrame(curve_cb.rows)
    curve_path = results_dir / f"{name}_curve.csv"
    curve.to_csv(curve_path, index=False)
    ev = curve.dropna(subset=["eval_episode_intrinsic_reward"])
    convergence = steps_to_convergence(
        ev["env_steps"].tolist(), ev["eval_episode_intrinsic_reward"].tolist(),
        frac=float(cfg["evaluation"].get("convergence_frac", 0.9)),
    )

    # Final goal-tracking accuracy on the held-out days, against reference low levels.
    env = make_low_env(cfg)
    seeds = eval_seeds(cfg)
    policies = {
        "learned_ppo": sb3_policy(model),
        "proportional_tracker": proportional_tracker(env.delta_max),
        "idle": idle_policy,
    }
    tracking = pd.DataFrame(
        [{"policy": k, **tracking_summary(tracking_segments(env, p, seeds))} for k, p in policies.items()]
    )
    tracking_path = results_dir / f"{name}_tracking.csv"
    tracking.to_csv(tracking_path, index=False)

    summary = {
        "name": name,
        "total_timesteps": int(model.num_timesteps),
        "env_steps": int(model.num_timesteps // n_agents),
        "train_time_s": round(train_time, 1),
        "steps_to_convergence_env": convergence,
        "model": str(model_path),
        "curve": str(curve_path),
        "tracking": str(tracking_path),
    }
    (results_dir / f"{name}_summary.json").write_text(json.dumps(summary, indent=2))
    vec.close()
    return {**summary, "tracking_table": tracking, "curve_table": curve}

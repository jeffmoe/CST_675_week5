"""Typed environment configuration (design.md §9)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from gridmas.utils.config import load_config

REWARD_MODES = ("cooperative", "competitive")


@dataclass(frozen=True)
class BatteryConfig:
    capacity_kwh: float = 10.0
    p_max_kw: float = 4.0
    eta_c: float = 0.95
    eta_d: float = 0.95
    soc_min: float = 0.1
    soc_max: float = 0.9
    soc_init: float = 0.5


@dataclass(frozen=True)
class TariffConfig:
    offpeak: float = 0.10
    shoulder: float = 0.20
    peak: float = 0.40
    feed_in: float = 0.05
    offpeak_hours: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 22, 23)
    peak_hours: tuple[int, ...] = (16, 17, 18, 19)


@dataclass(frozen=True)
class PVConfig:
    sunrise_hour: float = 6.0
    daylight_hours: float = 13.0
    system_derate: float = 0.8
    clearness_beta: tuple[float, float] = (5.0, 2.0)
    hourly_noise_std: float = 0.10
    hourly_noise_clip: tuple[float, float] = (0.5, 1.2)


@dataclass(frozen=True)
class LoadConfig:
    template_kw: tuple[float, ...] = (
        0.40, 0.35, 0.30, 0.30, 0.30, 0.40, 0.70, 1.00, 0.80, 0.50, 0.40, 0.40,
        0.50, 0.40, 0.40, 0.50, 0.80, 1.40, 1.80, 1.70, 1.30, 1.00, 0.70, 0.50,
    )
    noise_sigma: float = 0.15


@dataclass(frozen=True)
class RewardConfig:
    lambda_overload: float = 1.0
    lambda_curtail: float = 0.10
    p_term: float = 0.10


@dataclass(frozen=True)
class EnvConfig:
    episode_hours: int = 24
    transformer_limit_kw: float = 7.0
    p_ref_kw: float = 5.0
    forecast_hours: int = 4
    pv_kwp: tuple[float, ...] = (3.0, 4.0, 2.5, 5.0)
    load_scale: tuple[float, ...] = (1.0, 1.2, 0.8, 1.4)
    battery: BatteryConfig = field(default_factory=BatteryConfig)
    tariff: TariffConfig = field(default_factory=TariffConfig)
    pv: PVConfig = field(default_factory=PVConfig)
    load: LoadConfig = field(default_factory=LoadConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    reward_mode: str = "cooperative"

    def __post_init__(self) -> None:
        if len(self.pv_kwp) != len(self.load_scale):
            raise ValueError("pv_kwp and load_scale must have one entry per house")
        if self.reward_mode not in REWARD_MODES:
            raise ValueError(f"reward_mode must be one of {REWARD_MODES}, got {self.reward_mode!r}")
        if len(self.load.template_kw) != self.episode_hours:
            raise ValueError("load.template_kw must have one entry per episode hour")
        b = self.battery
        if not 0.0 <= b.soc_min <= b.soc_init <= b.soc_max <= 1.0:
            raise ValueError("battery SoC limits must satisfy 0 <= min <= init <= max <= 1")

    @property
    def n_houses(self) -> int:
        return len(self.pv_kwp)

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> "EnvConfig":
        """Build from a full experiment config (sections env, reward, training)."""
        env = dict(cfg.get("env") or {})
        houses = env.pop("houses", None)
        kwargs: dict[str, Any] = {}
        for key in ("episode_hours", "transformer_limit_kw", "p_ref_kw", "forecast_hours"):
            if key in env:
                kwargs[key] = env.pop(key)
        if houses is not None:
            kwargs["pv_kwp"] = tuple(float(h["pv_kwp"]) for h in houses)
            kwargs["load_scale"] = tuple(float(h["load_scale"]) for h in houses)
        sub = {"battery": BatteryConfig, "tariff": TariffConfig, "pv": PVConfig, "load": LoadConfig}
        for key, typ in sub.items():
            if key in env:
                kwargs[key] = typ(**_tuplify(env.pop(key)))
        env.pop("n_houses", None)  # derived from houses; accepted for readability
        if env:
            raise ValueError(f"Unknown env config keys: {sorted(env)}")
        if cfg.get("reward"):
            kwargs["reward"] = RewardConfig(**cfg["reward"])
        mode = (cfg.get("training") or {}).get("reward")
        if mode is not None:
            kwargs["reward_mode"] = mode
        return cls(**kwargs)

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "EnvConfig":
        return cls.from_dict(load_config(path))


def _tuplify(d: dict[str, Any]) -> dict[str, Any]:
    return {k: tuple(v) if isinstance(v, list) else v for k, v in d.items()}

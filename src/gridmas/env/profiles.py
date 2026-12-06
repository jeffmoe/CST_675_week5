"""Seeded synthetic exogenous data: PV, household load and time-of-use prices (design.md §4.6-4.7)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gridmas.env.config import EnvConfig, TariffConfig


@dataclass(frozen=True)
class DayProfile:
    """One day of exogenous data. Arrays are shaped (n_houses, episode_hours), in kW."""

    pv: np.ndarray
    load: np.ndarray
    pv_forecast: np.ndarray
    load_forecast: np.ndarray
    clearness: float = float("nan")

    def __post_init__(self) -> None:
        shape = np.shape(self.pv)
        for name in ("load", "pv_forecast", "load_forecast"):
            if np.shape(getattr(self, name)) != shape:
                raise ValueError(f"{name} shape {np.shape(getattr(self, name))} != pv shape {shape}")
        if np.any(np.asarray(self.pv) < 0) or np.any(np.asarray(self.load) < 0):
            raise ValueError("pv and load must be non-negative")


def tou_prices(tariff: TariffConfig, hours: int = 24) -> np.ndarray:
    """Import price p_imp(t) for t = 0..hours-1."""
    prices = np.full(hours, tariff.shoulder, dtype=float)
    for h in range(hours):
        if h % 24 in tariff.offpeak_hours:
            prices[h] = tariff.offpeak
        elif h % 24 in tariff.peak_hours:
            prices[h] = tariff.peak
    return prices


def pool_prices(tariff: TariffConfig, hours: int = 24) -> np.ndarray:
    """Community pool price p_pool(t) = (p_imp(t) + p_fit) / 2."""
    return (tou_prices(tariff, hours) + tariff.feed_in) / 2.0


def pv_shape(cfg: EnvConfig) -> np.ndarray:
    """Clear-sky shape in [0, 1], evaluated at each hour's midpoint."""
    t = np.arange(cfg.episode_hours) + 0.5
    x = np.pi * (t - cfg.pv.sunrise_hour) / cfg.pv.daylight_hours
    return np.clip(np.sin(x), 0.0, None) * ((x >= 0) & (x <= np.pi))


def generate_day(cfg: EnvConfig, seed: int | np.random.Generator) -> DayProfile:
    """Draw one day. RNG draw order is fixed: clearness, hourly PV noise, then load noise (house-major)."""
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    n, T = cfg.n_houses, cfg.episode_hours
    kwp = np.asarray(cfg.pv_kwp, dtype=float)[:, None]
    scale = np.asarray(cfg.load_scale, dtype=float)[:, None]
    template = np.asarray(cfg.load.template_kw, dtype=float)[None, :]

    clearness = float(rng.beta(*cfg.pv.clearness_beta))
    eps = np.clip(rng.normal(1.0, cfg.pv.hourly_noise_std, size=T), *cfg.pv.hourly_noise_clip)
    xi = rng.lognormal(0.0, cfg.load.noise_sigma, size=(n, T))

    pv_expected = kwp * cfg.pv.system_derate * pv_shape(cfg)[None, :] * clearness
    pv = np.minimum(kwp, pv_expected * eps[None, :])
    load_expected = scale * template
    return DayProfile(
        pv=pv,
        load=load_expected * xi,
        pv_forecast=np.minimum(kwp, pv_expected),
        load_forecast=np.broadcast_to(load_expected, (n, T)).copy(),
        clearness=clearness,
    )

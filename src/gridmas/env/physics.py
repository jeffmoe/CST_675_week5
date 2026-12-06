"""One-step microgrid settlement (design.md §4.1-4.5). Pure function, vectorised over houses."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gridmas.env.config import BatteryConfig

_EPS = 1e-12


@dataclass(frozen=True)
class StepResult:
    """Per-house arrays are shaped (n_houses,), in kW == kWh for the 1-hour step."""

    battery_cmd: np.ndarray      # commanded AC battery power b* (+charge / -discharge)
    battery: np.ndarray          # realised AC battery power b after all limits
    soc_next: np.ndarray
    surplus: np.ndarray          # before pool clearing
    deficit: np.ndarray
    buy: np.ndarray              # from pool
    sell: np.ndarray             # to pool
    grid_import: np.ndarray
    grid_export: np.ndarray      # after reverse-limit enforcement
    curtailed: np.ndarray        # PV curtailed by the reverse limit
    cost: np.ndarray             # $ for this step
    pool_supply: float           # S
    pool_demand: float           # D
    pool_cleared: float          # Q
    feeder_flow_raw: float       # F before reverse-limit enforcement
    feeder_flow: float           # F after enforcement (>= -L)
    overload: float              # max(F - L, 0)


def settle(
    pv: np.ndarray,
    load: np.ndarray,
    soc: np.ndarray,
    u: np.ndarray,
    battery: BatteryConfig,
    limit_kw: float,
    p_imp: float,
    p_pool: float,
    p_fit: float,
) -> StepResult:
    pv, load, soc = (np.asarray(x, dtype=float) for x in (pv, load, soc))
    u = np.clip(np.asarray(u, dtype=float).reshape(-1), -1.0, 1.0)
    E, P = battery.capacity_kwh, battery.p_max_kw

    # §4.1 battery feasibility
    b_cmd = u * P
    max_charge = np.minimum(P, np.maximum(battery.soc_max - soc, 0.0) * E / battery.eta_c)
    max_discharge = np.minimum(P, np.maximum(soc - battery.soc_min, 0.0) * E * battery.eta_d)
    b = np.clip(b_cmd, -max_discharge, max_charge)

    # §4.2 household balance
    net = load + b - pv
    deficit = np.maximum(net, 0.0)
    surplus = np.maximum(-net, 0.0)

    # §4.3 pool clearing, pro rata
    S, D = float(surplus.sum()), float(deficit.sum())
    Q = min(S, D)
    # The short side clears exactly, so its residual is exactly zero (no float round-off).
    if S <= D:
        sell = surplus.copy()
        buy = deficit * (S / D) if D > _EPS else np.zeros_like(deficit)
    else:
        buy = deficit.copy()
        sell = surplus * (D / S)
    export = surplus - sell
    imp = deficit - buy

    # §4.4 transformer
    F_raw = float(imp.sum() - export.sum())
    curt = np.zeros_like(pv)
    if F_raw < -limit_kw:
        X = -limit_kw - F_raw
        cut = X * export / export.sum()
        discharge = np.maximum(-b, 0.0)
        battery_cut = np.minimum(cut, discharge)   # battery keeps this energy
        b = b + battery_cut
        curt = cut - battery_cut
        export = np.maximum(export - cut, 0.0)
    F = float(imp.sum() - export.sum())
    overload = max(F - limit_kw, 0.0)

    b_plus, b_minus = np.maximum(b, 0.0), np.maximum(-b, 0.0)
    soc_next = soc + (battery.eta_c * b_plus - b_minus / battery.eta_d) / E
    soc_next = np.clip(soc_next, battery.soc_min, battery.soc_max)  # removes float round-off only

    # §4.5 cost
    cost = p_imp * imp - p_fit * export + p_pool * (buy - sell)

    return StepResult(
        battery_cmd=b_cmd, battery=b, soc_next=soc_next, surplus=surplus, deficit=deficit,
        buy=buy, sell=sell, grid_import=imp, grid_export=export, curtailed=curt, cost=cost,
        pool_supply=S, pool_demand=D, pool_cleared=Q, feeder_flow_raw=F_raw, feeder_flow=F,
        overload=overload,
    )

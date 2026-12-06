"""Non-learned baseline policies (design.md §7.3).

All policies act only on each agent's local observation (design.md §2.2 privacy rule).
Interface: ``reset(seed)`` at the start of each episode, then ``act(obs) -> actions`` every step.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from gridmas.env.config import EnvConfig

# Observation indices (design.md §2.2)
SOC, PV, LOAD, POOL_SUPPLY_PREV, POOL_DEMAND_PREV = 2, 3, 4, 10, 11


class Policy(Protocol):
    name: str

    def reset(self, seed: int | None = None) -> None: ...

    def act(self, obs: dict[str, np.ndarray]) -> dict[str, np.ndarray]: ...


def _action(u: float) -> np.ndarray:
    return np.array([np.clip(u, -1.0, 1.0)], dtype=np.float32)


class NoBatteryPolicy:
    """u = 0 every step. The fairness reference."""

    name = "no_battery"

    def reset(self, seed: int | None = None) -> None:
        pass

    def act(self, obs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {a: _action(0.0) for a in obs}


class RandomPolicy:
    """Uniform u in [-1, 1]; reproducible per episode seed."""

    name = "random"

    def __init__(self) -> None:
        self._rng = np.random.default_rng()

    def reset(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(seed)

    def act(self, obs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {a: _action(self._rng.uniform(-1.0, 1.0)) for a in sorted(obs)}


class SelfConsumptionPolicy:
    """Charge from own PV surplus, discharge to cover own deficit, never charge from the grid."""

    name = "self_consumption"

    def __init__(self, cfg: EnvConfig) -> None:
        self.p_ref = cfg.p_ref_kw
        self.p_max = cfg.battery.p_max_kw
        self.limit = cfg.transformer_limit_kw

    def reset(self, seed: int | None = None) -> None:
        pass

    def _net_kw(self, o: np.ndarray) -> float:
        """Own load minus own PV this hour (positive = deficit)."""
        return float(o[LOAD] - o[PV]) * self.p_ref

    def _u(self, o: np.ndarray) -> float:
        # Positive net -> discharge to cover it; negative net -> charge with the surplus.
        return -self._net_kw(o) / self.p_max

    def act(self, obs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {a: _action(self._u(o)) for a, o in obs.items()}


class CommunityHeuristicPolicy(SelfConsumptionPolicy):
    """Self-consumption, but share own PV surplus when the community was short last hour.

    Community shortage = (pool demand - pool supply) at t-1, divided by L (obs features 11 and 10).
    - Own surplus and shortage > threshold: share (do not charge), so the surplus goes to the pool.
    - Own surplus otherwise: store it; if the battery is full the env exports it (sell).
    - Own deficit: discharge to cover it.
    Sharing triggers on *low* community supply: when supply is high the pool is saturated and
    shared energy would only spill to the utility at the feed-in price.
    """

    name = "community_heuristic"

    def __init__(self, cfg: EnvConfig, threshold: float = 0.0) -> None:
        super().__init__(cfg)
        self.threshold = threshold

    def _u(self, o: np.ndarray) -> float:
        shortage = float(o[POOL_DEMAND_PREV] - o[POOL_SUPPLY_PREV])
        if self._net_kw(o) < 0 and shortage > self.threshold:
            return 0.0
        return super()._u(o)

"""High-level goals: a mode and a target SoC (design.md §3.2)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SELF, SHARE = 0, 1
MODE_NAMES = ("SELF", "SHARE")
DEFAULT_TARGETS = (0.1, 0.3, 0.5, 0.7, 0.9)


@dataclass(frozen=True)
class Goal:
    mode: int        # SELF or SHARE
    target: float    # target SoC g at the end of the segment

    def __post_init__(self) -> None:
        if self.mode not in (SELF, SHARE):
            raise ValueError(f"mode must be SELF (0) or SHARE (1), got {self.mode}")


def decode_goal(index: int, targets: tuple[float, ...] = DEFAULT_TARGETS) -> Goal:
    """High-level Discrete(2 * len(targets)) action -> Goal; index = mode * len(targets) + target_idx."""
    mode, target_idx = divmod(int(index), len(targets))
    return Goal(mode, float(targets[target_idx]))


def encode_goal(goal: Goal, targets: tuple[float, ...] = DEFAULT_TARGETS) -> int:
    return goal.mode * len(targets) + targets.index(goal.target)


def sample_goal(rng: np.random.Generator, targets: tuple[float, ...] = DEFAULT_TARGETS) -> Goal:
    """Uniform over all 2 * len(targets) goals."""
    return decode_goal(int(rng.integers(2 * len(targets))), targets)

"""Smoke test: the package skeleton and core dependencies import."""

import importlib

import pytest

SUBPACKAGES = ["env", "agents", "hrl", "training", "evaluation", "utils"]
DEPENDENCIES = [
    "numpy", "pandas", "gymnasium", "pettingzoo", "torch",
    "stable_baselines3", "matplotlib", "yaml",
]


@pytest.mark.parametrize("name", ["gridmas"] + [f"gridmas.{s}" for s in SUBPACKAGES])
def test_package_imports(name):
    importlib.import_module(name)


@pytest.mark.parametrize("name", DEPENDENCIES)
def test_dependency_imports(name):
    importlib.import_module(name)


def test_torch_is_cpu_build():
    import torch

    assert torch.version.cuda is None

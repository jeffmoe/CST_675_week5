# GridMAS: Hierarchical Multi-Agent RL for a Community Microgrid

GridMAS models a community microgrid in which each household is an autonomous agent that owns rooftop solar and a home battery. Every agent decides when to charge, discharge, consume, or share energy with its neighbours, with the shared goals of lowering electricity costs, making the most of local solar, and easing peak load on the main grid. Agents are trained with hierarchical reinforcement learning: a high-level policy sets longer-horizon goals (for example, a target battery state of charge for the coming hours) and a low-level policy carries out step-by-step control to reach them. The environment follows the PettingZoo multi-agent API, and the agents are built with PyTorch and Stable-Baselines3.

## Setup

Requires Python 3.12. Everything runs on CPU; `requirements.txt` pulls the CPU-only PyTorch build.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

# 2. Install pinned dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3. Run the test suite
pytest
```

## Project Layout

```
configs/            experiment configuration (default.yaml)
docs/               design notes
results/            committed CSV results and plots
scripts/            entry-point scripts
src/gridmas/
    env/            microgrid environment
    agents/         household agents
    hrl/            hierarchical RL components
    training/       training loops
    evaluation/     evaluation and metrics
    utils/          shared helpers
tests/              pytest suite
```

## Problem

## Why a Multi-Agent System

## Approach

## Results

## Reproducing

## References

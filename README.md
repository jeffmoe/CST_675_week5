# GridMAS: Hierarchical Multi-Agent RL for a Community Microgrid

GridMAS models a community microgrid in which each household is an autonomous agent that owns rooftop solar and a home battery. Every agent decides how to charge and discharge its own battery, and whether to share stored energy with its neighbours, with the shared goals of lowering electricity costs, making the most of local solar, and keeping the shared transformer within its limit. Agents are trained with hierarchical reinforcement learning: a high-level policy sets a goal every four hours (whether to share, and a target battery level), and a low-level policy controls the battery hour by hour to reach it. The environment follows the PettingZoo multi-agent API, and the agents are built with PyTorch and Stable-Baselines3.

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
configs/            experiment configuration (default.yaml, smoke-test configs)
docs/               design specification (design.md) and presentation (slides.md)
results/            committed CSV results, plots and the results write-up (summary.md)
scripts/            entry-point scripts (evaluate, train_low, train_high, run_experiments)
src/gridmas/
    env/            microgrid environment (PettingZoo ParallelEnv)
    agents/         baseline and learned household policies
    hrl/            goals, low-level and high-level wrappers
    training/       PPO training loops and the shared-policy vector env
    evaluation/     metrics, evaluation runner, experiment collection and plots
    utils/          configuration loading
tests/              pytest suite
```

## Problem

Households with rooftop solar and home batteries can cut their electricity bills by storing cheap
or self-generated energy and using it when grid power is expensive. When many such households sit behind the same distribution transformer, their
individually sensible decisions can add up to a problem for everyone. Examples:

- every battery charging from the grid at the cheapest hour;
- every home exporting solar at midday;
- every home drawing power during the evening peak.

Each of these can push the transformer past its rated capacity. Coordinating many devices that
all want to charge at the same cheap times is a known application of multi-agent reinforcement
learning (VideoLecturesChannel, 2021).

GridMAS studies a small version of this problem: four households that share one transformer with a
7 kW limit. Each household has:

- rooftop solar (2.5–5 kWp);
- a 10 kWh battery;
- its own electricity use.

Electricity follows a time-of-use tariff:

| Period | Hours | Price ($/kWh) |
|---|---|---|
| Off-peak | 22:00–07:00 | 0.10 |
| Shoulder | 07:00–16:00, 20:00–22:00 | 0.20 |
| Peak | 16:00–20:00 | 0.40 |

Exports to the utility earn 0.05 $/kWh. Households can also trade with each other through a
community pool at a price halfway between the two.

The question is how each household should run its battery so that the community pays less while
the transformer stays within its limit. A second question is whether this changes when each
household cares only about its own bill.

Without batteries the community pays about $9.42 a day, and overloads the transformer on 90% of
days, mostly during the evening peak.

## Why a Multi-Agent System

A single central controller could, in principle, run all four batteries. A multi-agent system
instead uses autonomous agents that each sense and act on a shared environment and pursue their
own goals, without one agent controlling the rest (Marriott, 2023; Relevance AI, n.d.; Talib,
2024). Several properties of this setting make the multi-agent design the more natural fit:

| Property | What it means for the design |
|---|---|
| **Distributed ownership** | Each battery belongs to a different household, which controls it and keeps the savings. So each household is its own agent, and a competitive variant models self-interested owners. |
| **Privacy** | Load profiles reveal when people are home and what they do. Agents never see a neighbour's usage, solar output or battery level. They see only aggregates a transformer meter or pool operator would publish: last hour's net transformer flow and the pool's total supply and demand. |
| **Local decisions** | Control runs on each home's own inverter or energy-management system. Each policy acts on its own local observation, with no central coordinator at run time. |
| **A shared constraint** | The transformer limit couples everyone's actions, and no household can respect it alone. This is where coordination is needed, and where self-interest can hurt the group (Systems Innovation, 2015; TJ Machine Learning, 2020). |
| **Scalability** | Every agent has the same observation and action interface, independent of the number of households. One shared policy can serve any number of homes. |

With four households, a central optimiser would be computationally feasible. The case for a
multi-agent system here rests on ownership, privacy and locality, not on computational necessity.

## Approach

The full specification is in [docs/design.md](docs/design.md). It also records where the original
framing changed during design, and why.

**Environment.** The simulation is written in Python (Margarido, 2019; Restackio, n.d.-a) as a
PettingZoo `ParallelEnv`, in which all agents act at the same time. It simulates one day in 24
hourly steps. Solar and household load are generated synthetically from a fixed random seed. Each hour,
for each household, the environment:

1. applies the requested battery power within the battery's limits: 10–90% charge, 4 kW, 95%
   efficiency each way;
2. clears the community pool pro rata, with surplus solar going to the pool first;
3. sends what is left over to or from the utility;
4. enforces the transformer limit in both directions. Midday back-feed above 7 kW is curtailed.
   Evening import above 7 kW cannot be shed, so it is recorded as an overload.

At midnight, energy left in each battery is credited at the off-peak price, so draining batteries
at the end of the day doesn't look profitable.

**Two reward schemes.**
- **Cooperative:** every household receives the same reward. It is the community's total cost plus
  penalties for transformer overload ($1 per kWh) and for curtailed solar ($0.10 per kWh), divided
  by the number of households.
- **Competitive:** each household is rewarded only by its own bill, with no penalties.

Cooperative and competitive reward structures are the two standard settings in multi-agent
reinforcement learning (Haou, 2022; MATLAB, 2022).

**How agents interact.** Multi-agent systems can coordinate through explicit communication or
implicitly, through a shared environment (Parreno Piqueras, 2021; Restackio, n.d.-b; SISL, 2022).
GridMAS uses only the implicit route. Households never exchange messages. They affect each other
only through the pool, where one home's surplus becomes another's cheap energy, and through the
transformer, where everyone's flows add up.

**Hierarchical control.** Hierarchical reinforcement learning splits a long decision problem
into a higher level that sets goals over longer periods and a lower level that carries them out
step by step (Behaviour Priors in RL [ICRA 2022 Workshop], 2022; Soulpage IT Solutions, 2023;
*Hierarchical RL for Complex Decisions*, n.d.). Combining hierarchy with multi-agent deep
reinforcement learning has also been explored by Geng et al. (2024). Here, decisions are split
between two levels.

- **High level, every 4 hours.** It chooses a goal from 10 options:
  - a mode: **SELF**, where the battery only covers the household's own use, or **SHARE**, where it
    may also discharge into the pool for neighbours;
  - a target battery level: 10%, 30%, 50%, 70% or 90%.

  Its reward is the cost reward summed over the 4-hour segment.
- **Low level, every hour.** It chooses the battery's charge or discharge power. Its observation
  includes the current goal and a straight-line path from the current battery level to the target.
  Its reward is mostly how closely it follows that path, plus 0.1 times the cost reward.

**Training.** Both levels use the PPO algorithm from the Stable-Baselines3 library, with two
hidden layers of 64 units. One policy is shared by all households at each level.

1. The low level is trained first, on randomly drawn goals.
2. It is then frozen and reused, unchanged, while the high level is trained, once with each
   reward scheme and 3 random seeds each. Reusing a pre-trained component this way is a form of
   transfer learning (CodeEmporium, 2024).
3. A **flat PPO** baseline acts directly on hourly battery power. It gets the same 100,000 simulated
   hours of experience as the high level, so the two can be compared fairly.

**Baselines and evaluation.** Learned policies are compared with four non-learned strategies:

| Baseline | Rule |
|---|---|
| No battery | Batteries are never used. This is the reference for fairness. |
| Random | Random battery power every hour. |
| Self-consumption | Charge from your own spare solar; discharge to cover your own use. |
| Community-sharing | Self-consumption, but share spare solar with the pool when neighbours were short the previous hour. |

Every strategy is evaluated on the same 30 held-out days, measuring:

- community and per-house cost;
- fairness: Jain's index of each house's savings over the no-battery case, which is 1 when every
  house saves the same amount;
- overload hours and energy, and peak load against the limit;
- solar self-consumption and curtailed solar;
- episode reward;
- training time and steps to convergence. A run has converged at the first point after which its
  rolling-mean learning curve stays within 5% of its final plateau.

## Results

Full numbers are in [results/summary.csv](results/summary.csv), and a plain-language write-up is in
[results/summary.md](results/summary.md).

The table shows means over the 30 test days. For learned strategies, ± is the standard deviation
across 3 training seeds.

| Strategy | Community cost ($/day) | Overload hours/day | Peak load / limit | Solar used locally | Fairness (Jain) |
|---|---|---|---|---|---|
| No battery | 9.42 | 1.37 | 1.09 | 44% | – |
| Random | 11.27 | 3.23 | 1.69 | 33% | 0.56 |
| Self-consumption rule | **2.34** | 0 | 0.38 | **85%** | **0.97** |
| Community-sharing rule | 2.89 | 0.03 | 0.48 | 79% | 0.97 |
| Flat PPO, cooperative | 4.22 ± 0.45 | 0 | 0.65 | 56% | 0.95 |
| Flat PPO, competitive | 3.50 ± 0.48 | **0.70** | **1.70** | 45% | 0.96 |
| HRL, cooperative | 2.53 ± 0.15 | 0 | 0.45 | 78% | 0.96 |
| HRL, competitive | 2.45 ± 0.01 | 0 | 0.35 | 83% | 0.96 |

**Main findings**

1. **Batteries matter.** The self-consumption rule and both HRL variants cut the community's cost
   by 73–75% compared with no batteries, and they eliminate overloads.
2. **Hierarchy helps learning.** HRL costs 30–40% less than flat PPO trained on the same
   experience (comparing within each reward scheme), and varies far less between seeds. Competitive HRL converged after about 36,000
   simulated hours. Flat PPO was still improving after 100,000.
3. **A simple rule is still best on cost.** The self-consumption rule ($2.34) narrowly beats HRL
   ($2.45–$2.53). The low level was under-trained: it hit its target within 5 percentage points on
   72% of segments, against 81% for a simple proportional controller.
4. **Competition hurt the community with flat PPO.** Competitive flat agents learned to charge
   every battery from the grid at midnight, all at once. In two of three seeds this overloaded the
   transformer every test day, reaching up to 2.6 times its limit. Their bills were lower than the
   cooperative agents', but only because the bill excludes the overload. Priced at the cooperative
   penalty, the true community cost rises to about $9.36 a day, roughly the cost of having no
   batteries.
5. **Competition did not hurt with HRL.** Cooperative and competitive HRL learned almost the same
   daily plan: discharge overnight, refill from midday solar, discharge through the evening peak.
   Neither overloaded the transformer, and fairness was identical. These results can't tell whether
   the hierarchy prevents selfish overloads or simply didn't discover them.

| Learning curves | Peak feeder load vs. limit |
|---|---|
| ![Learning curves](results/plots/learning_curves.png) | ![Peak feeder load](results/plots/peak_feeder_load.png) |
| **One day, flat PPO, cooperative vs. competitive** | **One day, HRL, cooperative vs. competitive** |
| ![Sample day, flat PPO](results/plots/sample_day_flat.png) | ![Sample day, HRL](results/plots/sample_day_hrl.png) |

Per-house costs are in [results/plots/per_house_cost.png](results/plots/per_house_cost.png).

**Limitations.**
- The data is synthetic: one neighbourhood, 30 days, perfect one-hour forecasts.
- The low level and flat PPO were not trained to convergence.
- All results come from a single simulated setting, so they compare strategies rather than predict
  real bills.

## Reproducing

All commands run from the repository root, on a laptop CPU. Times are as measured on the
development machine.

```bash
pytest                                             # 100 tests, about 10 s
python scripts/evaluate.py                         # non-learned baselines -> results/baselines.csv (<1 s)
python scripts/train_low.py                        # low level, 200k agent-steps (about 50 s)
python scripts/train_high.py --levels high flat    # HRL + flat PPO, 2 rewards x 3 seeds, 12 runs in parallel (about 1.5 min)
python scripts/run_experiments.py                  # comparison -> results/summary.csv and results/plots/ (about 10 s)
```

- **Configuration.** All settings are in [configs/default.yaml](configs/default.yaml).
  `configs/smoke_low.yaml` and `configs/smoke_high.yaml` run the same pipelines in a few seconds.
- **Seeds.**
  - Training seeds: 0, 1 and 2.
  - Evaluation days: seeds 10000–10029, which are never used for training.
  - Same seed, same simulated day: every simulated day is fully determined by its seed.
- **Outputs.** TensorBoard logs go to `runs/` and models to `checkpoints/`; both are excluded from
  git. `scripts/train_high.py` needs the low-level checkpoint, so run `scripts/train_low.py` first.

## References

Behaviour Priors in RL [ICRA 2022 Workshop]. (2022, May 30). *What can hierarchical reinforcement learning do for you? [Doina Precup, McGill University | MILA]* [Video]. YouTube. https://www.youtube.com/watch?v=IDJh5e-NEAo

CodeEmporium. (2024, February 19). *Transfer learning - EXPLAINED!* [Video]. YouTube. https://www.youtube.com/watch?v=QHS9ZZBdK-g

Geng, M., Pateria, S., Subagdja, B., & Tan, A. H. (2024). HiSOMA: A hierarchical multi-agent model integrating self-organizing neural networks with multi-agent deep reinforcement learning. *Expert Systems With Applications*, Article 124117. https://www.sciencedirect.com/science/article/abs/pii/S0957417424009837

Haou, P. (2022, June 8). *Multi-agent RL (MARL) and cooperative AI*. Medium. https://towardsdatascience.com/ive-been-thinking-about-multi-agent-reinforcement-learning-marl-and-you-probably-should-be-too-8f1e241606ac

*Hierarchical RL for complex decisions*. (n.d.). AI/ML Development Solutions. https://aimlprogramming.com/services/hierarchical-reinforcement-learning-for-complex-decisions/

Margarido, J. [Joaquim Margarido]. (2019, April 18). *Multi-agent simulation with Python* [Video]. YouTube. https://www.youtube.com/watch?v=oovLgT2oId4

Marriott, C. [Chris Marriott - Computer Science]. (2023, March 31). *Multi-agent systems - Complex systems simulation and artificial life* [Video]. YouTube. https://www.youtube.com/watch?v=Kc96jdYEwfs

MATLAB. (2022, August 3). *Introduction to multi-agent reinforcement learning* [Video]. YouTube. https://www.youtube.com/watch?v=qgb0gyrpiGk

Parreno Piqueras, G. (2021, December 10). *About communication in multi-agent RL*. Medium. https://gema-parreno-piqueras.medium.com/marl-icml-2019-a3cda00d8fff

Relevance AI. (n.d.). *What is a multi-agent system*. https://relevanceai.com/learn/what-is-a-multi-agent-system

Restackio. (n.d.-a). *Multi-agent systems Python overview*. https://www.restack.io/p/multi-agent-systems-answer-python-cat-ai

Restackio. (n.d.-b). *Multi-agents interaction overview*. https://www.restack.io/p/multi-agents-answer-interaction-cat-ai

SISL. (2022, May 4). *Structured cooperative multi-agent coordination* [Video]. YouTube. https://www.youtube.com/watch?v=8QDhIYay3Uk

Soulpage IT Solutions. (2023, June 30). *Hierarchical RL*. https://soulpageit.com/ai-glossary/hierarchical-reinforcement-learning-explained/

Systems Innovation. (2015, May 22). *Cooperation & competition* [Video]. YouTube. https://www.youtube.com/watch?v=bhUUTJpfAJU

Talib, M. (2024, August 26). *Multi-agent system's architecture*. DZone. https://dzone.com/articles/multi-agent-systems-architecture

TJ Machine Learning. (2020, October 6). *Multi-agent systems and game theory* [Video]. YouTube. https://www.youtube.com/watch?v=S8N8t2cw6Ac

VideoLecturesChannel. (2021, April 11). *Intelligent electric vehicle charging recommendation based on multi-agent RL* [Video]. YouTube. https://www.youtube.com/watch?v=C6avR5bo_is

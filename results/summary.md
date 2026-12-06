# Results: who should control the batteries, and does competition hurt?

Four households share one transformer. Each has rooftop solar and a home battery. We compared eight
ways of running the batteries over the same 30 simulated test days. The learned strategies were
each trained 3 times with different random seeds. Full numbers are in `summary.csv`, one row per
day in `experiments_episodes.csv`, and figures in `plots/`.

## The short version

- **The best strategies cut the community's electricity cost by about 73–75%** compared with
  having no batteries ($9.42 a day): the self-consumption rule and both HRL versions. Flat PPO cuts
  it by 55–63%. Every strategy except Random and competitive flat PPO also removes almost all
  transformer overloads.
- **The simple self-consumption rule is still the cheapest** at $2.34 a day: charge from your own
  spare solar, use it when you need it. The hierarchical learner (HRL) gets close, at $2.45–$2.53,
  but has not beaten it yet.
- **The hierarchy is clearly better than learning without one.** Flat PPO learns hour-by-hour
  battery power directly. It costs $3.50–$4.22 a day, varies much more between training runs, and
  had not finished learning when training stopped.
- **Competition hurt the community in one clear case.** Flat PPO trained on each household's own
  bill learned to charge every battery from the grid at midnight, all at once. In two of its three
  training runs this overloaded the transformer every single test day, reaching up to 2.6 times
  its limit. The same method trained on the shared community reward never overloaded it.
- **With the hierarchy, competition did no harm.** Selfish and cooperative HRL households learned
  almost the same daily plan. Neither ever overloaded the transformer, and both split the savings
  equally fairly.

## The numbers

Mean per day over the 30 test days. For learned strategies, the ± is the spread across the 3
training runs; for rules, it is the spread across days.

| Strategy | Community cost ($/day) | Overload hours/day | Peak load vs limit | Solar used locally | Fairness (1 = equal savings) |
|---|---|---|---|---|---|
| No battery (reference) | 9.42 | 1.37 | 1.09× | 44% | – |
| Random battery use | 11.27 | 3.23 | 1.69× | 33% | 0.56 |
| Self-consumption rule | **2.34** | 0 | 0.38× | **85%** | **0.97** |
| Community-sharing rule | 2.89 | 0.03 | 0.48× | 79% | 0.97 |
| Flat PPO, cooperative | 4.22 ± 0.45 | 0 | 0.65× | 56% | 0.95 |
| Flat PPO, competitive | 3.50 ± 0.48 | **0.70** | **1.70×** | 45% | 0.96 |
| HRL, cooperative | 2.53 ± 0.15 | 0 | 0.45× | 78% | 0.96 |
| HRL, competitive | 2.45 ± 0.01 | 0 | 0.35× | 83% | 0.96 |

"Community cost" is what the four households pay for electricity in a day. It is net of what they
earn selling energy, and the energy left in their batteries at midnight is credited at the
night-time price, so a strategy can't look cheap just by emptying the batteries. "Fairness"
compares how evenly the savings over the no-battery case are shared between houses. In every
strategy except Random, no household ended up worse off than with no battery.

## Where competition hurt

The clearest result is in `plots/peak_feeder_load.png` and `plots/sample_day_flat.png`.

- **What happened.** The competitive flat PPO households each discovered the same trick:
  electricity is cheapest at night, so they filled their batteries from the grid as soon as the
  day began at midnight. Each house's trick is sensible on its own. Done by all four at once, it
  pulls 14–18 kW through a transformer rated for 7 kW.
- **How often.** Two of the three training runs did this on every test day, for about 1 hour a
  day, and 6.8 and 10.8 kWh a day above the limit. The third run never did it, so it isn't guaranteed, but
  it is the common outcome.
- **Why the households didn't care.** In the competitive setting each household is scored only on
  its own bill, and the bill doesn't include the cost of straining the shared transformer. The
  cooperative version is scored on the community total, which includes a penalty for overloading,
  so it learned to avoid this.
- **The bill can hide the damage.** The competitive flat households actually paid *less* than the
  cooperative ones ($3.50 against $4.22 a day). Pricing the overload at the penalty the
  cooperative agents feel ($1 per kWh above the limit) adds about $5.86 a day, bringing the true
  community cost to about $9.36, roughly the same as having no batteries at all.

This is the "shared resource" problem the project set out to show: decisions that are each
reasonable for one household add up to a problem for the community.

## Where competition didn't hurt

With the hierarchy, cooperative and competitive households behave almost identically:

| | Cooperative HRL | Competitive HRL |
|---|---|---|
| Community cost | $2.53 | $2.45 |
| Overloads | none | none |
| Fairness | 0.96 | 0.96 |

`plots/sample_day_hrl.png` shows why. Both learned the same daily routine:
- run the battery down overnight to cover the house's own use;
- refill it from midday solar, reaching about 90% by 16:00;
- empty it during the 16:00–20:00 peak, when power is most expensive.

That routine never charges from the grid at night, so the midnight pile-up never happens. The
selfish incentive exists, but the high level's coarse choices (five battery targets, revised every
four hours) steered both versions to the same safe plan. We can't tell from these results whether
the hierarchy *prevents* the problem or just happened not to find it.

Competition also didn't make the split of savings less fair in any learned strategy. Bigger
households save more in dollars because they use more, but the pattern is the same under both
rewards (`plots/per_house_cost.png`).

## How fast things learned

Training budgets and times, per run (12 runs in parallel on a laptop CPU):

| | Training budget (simulated hours) | Time per run |
|---|---|---|
| HRL high level | 100,000 | about 75 s |
| Flat PPO | 100,000 | about 73 s |
| HRL low level (trained once beforehand) | 50,000 | 48 s |

The hierarchy also benefits from the low level's training, which flat PPO doesn't get.

"Converged" means the first point after which the learning curve stays within 5% of where it ends
up (`plots/learning_curves.png`):

- **Competitive HRL** settled after about 36,000 simulated hours.
- **Cooperative HRL** reached nearly the same level just as fast, but drifted slightly for longer.
  By the 5% rule it settled at about 66,000 hours on average, or 31,000 in its best run.
- **Flat PPO** was still improving when training stopped. Its "convergence" points sit at the very
  end of training, which really means it hadn't converged.
- **The low level** was still improving when it stopped, too.

## Caveats

- **The low level is under-trained.** The rule-based tracker followed targets more accurately than
  it did. A better low level may let HRL beat the self-consumption rule.
- **Flat PPO had not converged.** With more training it might close part of the gap to HRL. It
  might also learn the midnight trick in all three runs.
- **The data is synthetic.** One neighbourhood, 30 days, synthetic weather and usage, perfect
  one-hour forecasts. Treat the numbers as a comparison between strategies, not a prediction of
  real bills.

## Reproducing

```bash
python scripts/evaluate.py                         # rule-based baselines
python scripts/train_low.py                        # low level (about 1 min)
python scripts/train_high.py --levels high flat    # HRL + flat PPO, 2 rewards x 3 seeds (about 1.5 min)
python scripts/run_experiments.py                  # this comparison, summary.csv and plots (about 10 s)
```

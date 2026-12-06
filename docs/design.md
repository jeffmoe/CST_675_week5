# GridMAS Design Specification

Status: v1.0. This document is the source of truth for the environment, agents, rewards and
evaluation. Any implementation that deviates from it must update this document in the same branch.

Conventions: one step = one hour, so power (kW) and energy per step (kWh) are numerically equal.
Prices are in $/kWh. Agents are `house_0` … `house_3`. Hours are `t = 0 … 23`, where `t` is the
hour starting at t:00.

---

## 0. Changes from the initial framing

The starting framing was tested against the energy accounting. These points did not hold up and the
spec changes them:

| # | Initial framing | Problem | Decision |
|---|---|---|---|
| C1 | High-level mode chooses where spare energy goes: pool, sell to utility, or store | Pool sales pay more than utility feed-in, and any unsold pool supply spills to the utility anyway, so offering to the pool is never worse. "Sell to utility" is a dominated choice. | Spare solar always goes **pool first, then utility**. This is an env rule, not a choice. |
| C2 | "Store" as a mode | Duplicates the target battery level. It also leaves undefined what happens to surplus once the battery is full. | Storing is expressed only through the **target state of charge (SoC)**. |
| C3 | — | With C1 and C2 removed, the mode needs a decision that actually matters. | Mode = **SELF** (battery serves only own load) or **SHARE** (battery may discharge into the pool for neighbours). This is a real trade-off: sell now at the pool price, or keep the energy for your own peak hours. |
| C4 | Transformer has a capacity limit | The limit binds both ways: evening import peaks *and* midday solar back-feed. Load cannot be curtailed; solar can. | Reverse overload is **enforced** by curtailing exports. Forward overload is **allowed but penalised and measured**. |
| C5 | Penalty for wasted solar | Because pool spill goes to the utility, the only way solar is wasted is transformer curtailment. | The curtailment penalty is kept, but it only acts during reverse-flow limits. This is documented so it is not mistaken for a general waste signal. |
| C6 | 24-hour episodes | Without a terminal value, the optimal policy dumps the battery before the episode ends. | **Terminal SoC credit** (§5.4). |
| C7 | High level every 4 hours | A 17:00–21:00 peak window would straddle two high-level segments. | The tariff peak is set to **16:00–20:00**, aligned with the segment boundaries 0, 4, 8, 12, 16, 20. |
| C8 | Low level follows the high-level target | Pure target tracking can be solved by a proportional controller, which would leave the learned low level with no job. | The low-level reward adds a small extrinsic term (β). A rule-based tracker is included as a baseline (§7.3) so the learned low level must justify itself. |
| C9 | — | If grid charging is allowed, all four batteries charging at the same off-peak hour overloads the transformer (about 17 kW against a 7 kW limit). | **Grid charging is allowed on purpose.** It creates a night-time coordination problem in addition to the evening and midday ones. |

---

## 1. Problem statement

Four households share one distribution transformer (the feeder). Each household has rooftop PV, a
home battery and its own electricity use. Each one wants a low electricity bill. Their combined
behaviour also has to stay within the transformer's capacity `L`, in both directions:
- **evening import peaks**: everyone cooks at once while the tariff is at its peak;
- **midday solar back-feed**: everyone exports at once on sunny days;
- **night-time grid charging**: every battery chases the cheap off-peak tariff at the same time.

Households can trade surplus energy through a community pool at a price between the feed-in tariff
and the retail import price. The task is to learn battery control policies that minimise cost while
respecting the shared feeder limit.

### 1.1 Why a multi-agent system

| Property | Consequence for the design |
|---|---|
| **Distributed ownership.** Each battery belongs to a different household that controls it and keeps the savings. | One policy per household. Its actuator is only its own battery. A competitive reward variant models self-interested owners. |
| **Privacy.** Load profiles reveal occupancy and habits. | Agents never observe a neighbour's load, PV or SoC. Shared information is limited to aggregates a transformer meter or pool operator would publish (§2.2). |
| **Local decisions.** Control runs on each home's inverter or energy-management system. | Decentralised execution: each policy acts on its local observation alone. |
| **Shared feeder constraint.** The transformer limit couples everyone's actions. | The limit is the scarce shared resource. No single household can respect it alone, which is what makes coordination necessary. |
| **Scalability.** Households join and leave. | Observation and action spaces are identical for every agent and do not depend on `N`, so policies can be shared and `N` can change without redesign. |

Honest limitation: at `N = 4` a central optimiser would be computationally tractable. The case for a
MAS here rests on ownership, privacy and locality, not on computational necessity.

---

## 2. Agents and observations

There are `N = 4` household agents, all with the same interface. House parameters are fixed across
episodes (§4.6). Only weather and usage noise vary per episode.

### 2.1 Information available at decision time

At the start of hour `t`, agent `i` knows the current hour's PV `pv_i,t` and load `load_i,t`
(a perfect one-hour forecast; see §8). It also knows the tariff schedule and a noise-free forecast
for the next 4 hours (§4.6).

### 2.2 Environment observation (per agent, 13-dim `Box`)

| Idx | Feature | Normalisation | Scope |
|---|---|---|---|
| 0 | `sin(2π t/24)` | — | own |
| 1 | `cos(2π t/24)` | — | own |
| 2 | `soc_i,t` | already in [0, 1] | own |
| 3 | `pv_i,t` | ÷ `P_ref` (5 kW) | own |
| 4 | `load_i,t` | ÷ `P_ref` | own |
| 5 | `p_imp(t)` | ÷ `p_peak` | public tariff |
| 6 | `p_imp(t+1)` (`t+1` wraps to 0 at t = 23) | ÷ `p_peak` | public tariff |
| 7 | PV forecast, sum over `t … t+3` | ÷ `4·P_ref` | own |
| 8 | Load forecast, sum over `t … t+3` | ÷ `4·P_ref` | own |
| 9 | Feeder net flow `F_{t-1}` | ÷ `L` | **shared aggregate** (transformer meter) |
| 10 | Pool supply offered at `t-1` | ÷ `L` | **shared aggregate** (pool operator) |
| 11 | Pool demand at `t-1` | ÷ `L` | **shared aggregate** (pool operator) |
| 12 | Steps remaining `(T − t)/T` | — | own |

At `t = 0`, features 9–11 are 0. Forecast windows that extend past the end of the episode are
truncated: the missing hours count as 0.

**Privacy rule:** no other per-household quantity of a neighbour may appear in any observation used
at execution time. A centralised critic used during training (for example MAPPO) may use the global
state accessor `env.state()`. This is a training-only exception and must be labelled as such in
results.

### 2.3 Hierarchical observations (built by the HRL wrapper, not the env)

- **High-level observation** = the env observation at the segment start (13-dim).
- **Low-level observation** = the env observation plus 5 extra features, 18 dims in total:
  `[is_SELF, is_SHARE, g, soc_ref_{t+1}, τ/K]`. Here `g` is the target SoC, `τ ∈ {0..3}` is the
  step within the segment, and `soc_ref` is defined in §5.3.

---

## 3. Action spaces

### 3.1 Primitive action (what the env accepts)

Per agent: `Box(low=-1, high=1, shape=(1,))`, written `u_i`.

The commanded battery power at the AC side is `b*_i = u_i · P_max`, where positive means charge and
negative means discharge. The env makes it feasible as described in §4.1. The env has no notion of
modes or targets, so flat (non-hierarchical) baselines use exactly this interface.

### 3.2 High-level action

`Discrete(10)`, decoded as `index = mode · 5 + target_idx`:
- `mode ∈ {0: SELF, 1: SHARE}`
- `g = TARGETS[target_idx]`, with `TARGETS = (0.1, 0.3, 0.5, 0.7, 0.9)`

The high level chooses at `t ∈ {0, 4, 8, 12, 16, 20}`, and its choice stays fixed for `K = 4` steps.

### 3.3 Low-level action and mapping to the primitive

The low level outputs `v_i ∈ [-1, 1]`. The HRL wrapper maps it to the primitive action as follows:

```
SHARE:  u_i = v_i
SELF:   u_i = max(v_i, −max(0, load_i,t − pv_i,t) / P_max)
```

So in SELF mode the battery cannot discharge more than the household's own net deficit, and none of
its energy can reach the pool or the utility. Charging is never restricted by the mode. The target
`g` acts only through the low-level reward (§5.3). It is not a hard constraint.

---

## 4. State transitions

### 4.1 Battery

Parameters per house: capacity `E`, power limit `P_max`, charge efficiency `η_c`, discharge
efficiency `η_d`, and SoC limits `[soc_min, soc_max]`.

The env clips `b*_i` in this order:

```
b⁺ ≤ min(P_max, (soc_max − soc)·E / η_c)        # charging
b⁻ ≤ min(P_max, (soc − soc_min)·E · η_d)        # discharging   (b = b⁺ − b⁻, only one is non-zero)
soc' = soc + (η_c·b⁺ − b⁻/η_d) / E
```

### 4.2 Household energy balance (step `t`, before pool and feeder)

```
net_i = load_i + b_i − pv_i
deficit_i = max(net_i, 0)      surplus_i = max(−net_i, 0)
```

The surplus may contain battery energy (SHARE mode only). Charging draws on own PV first, then the
pool, then the grid. These sources are implied by `net_i`; the env never routes them explicitly.

### 4.3 Community pool clearing

The pool clears once per step with pro-rata allocation:

```
S = Σ surplus_i     D = Σ deficit_i     Q = min(S, D)
sell_i = Q · surplus_i / S   (0 if S = 0)
buy_i  = Q · deficit_i / D   (0 if D = 0)
export_i = surplus_i − sell_i            # goes to the utility at p_fit
import_i = deficit_i − buy_i             # comes from the utility at p_imp(t)
```

The pool price is `p_pool(t) = (p_imp(t) + p_fit) / 2`. Deficits are always served from the pool
first. Buyers never opt out, because the pool price is below the import price.

### 4.4 Transformer limit

Pool trades stay on the low-voltage side and never cross the transformer. The flow through the
transformer is:

```
F = Σ import_i − Σ export_i        # > 0: import from upstream, < 0: back-feed
```

- **Reverse limit (enforced).** If `F < −L`, exports must fall by `X = −L − F`. This reduction is
  shared pro-rata: house `i` cuts `x_i = X · export_i / Σ export`. Within each house, the cut first
  reduces battery discharge, because the battery keeps that energy (recompute `b_i` and `soc'`).
  Any remainder is **PV curtailment** `curt_i`. Afterwards `F = −L` exactly.
- **Forward limit (soft).** If `F > L`, load cannot be shed. The step is recorded as an overload,
  with energy `OV_t = F − L`, and penalised in the cooperative reward. The physical rationale is that
  a short transformer overload costs ageing, not an outage.

### 4.5 Household cost (step `t`)

```
cost_i = p_imp(t)·import_i − p_fit·export_i + p_pool(t)·(buy_i − sell_i)
```

Money in the pool balances: `Σ p_pool·buy_i = Σ p_pool·sell_i`.

### 4.6 Exogenous data (seeded generator)

**House parameters** (fixed, in config):

| House | PV `kWp` | Load scale | `E` (kWh) | `P_max` (kW) |
|---|---|---|---|---|
| 0 | 3.0 | 1.0 | 10 | 4 |
| 1 | 4.0 | 1.2 | 10 | 4 |
| 2 | 2.5 | 0.8 | 10 | 4 |
| 3 | 5.0 | 1.4 | 10 | 4 |

The PV size and load differences are deliberate, so that fairness metrics mean something.

**PV:** daylight runs from 06:00 to 19:00, and all houses share the same weather:

```
shape(t) = max(0, sin(π·(t + 0.5 − 6) / 13))
c_d   ~ Beta(5, 2)                          # daily clearness, one draw per episode
ε_t   ~ clip(Normal(1, 0.10), 0.5, 1.2)      # hourly cloud noise, shared by all houses
pv_i,t = min(kWp_i, kWp_i · 0.8 · shape(t) · c_d · ε_t)
```

**Load:** a 24-hour template in kW per house at scale 1.0:

```
[0.40, 0.35, 0.30, 0.30, 0.30, 0.40, 0.70, 1.00, 0.80, 0.50, 0.40, 0.40,
 0.50, 0.40, 0.40, 0.50, 0.80, 1.40, 1.80, 1.70, 1.30, 1.00, 0.70, 0.50]
load_i,t = scale_i · template[t] · ξ_i,t,   ξ_i,t ~ LogNormal(0, 0.15)   # independent per house
```

**Forecasts** (observation features 7–8) are the same formulas without hourly noise: `ε_t = 1`,
`ξ = 1`, with the episode's `c_d` kept.

**Calibration requirement** (an acceptance test for the env branch): with batteries idle (`u = 0`)
over the 30 evaluation seeds, there is at least one forward-overload hour in ≥ 50 % of episodes, and
curtailment is > 0 in ≥ 20 % of episodes. If the defaults fail this, change `L` or the PV sizes here
first. As designed, the evening community peak is about 7.9 kW and clear-day midday back-feed is
about 8 kW, both against `L = 7` kW.

### 4.7 Tariff (aligned to high-level segments, see C7)

| Hours | Band | `p_imp` |
|---|---|---|
| 0–6, 22–23 | off-peak | 0.10 |
| 7–15, 20–21 | shoulder | 0.20 |
| 16–19 | peak | 0.40 |

`p_fit = 0.05`, so `p_pool` is 0.075, 0.125 or 0.225 in the three bands.

---

## 5. Rewards

### 5.1 Cooperative (shared) extrinsic reward

All agents receive the same value:

```
r_coop,t = −(1/N) · [ Σ_i cost_i,t + λ_ov · OV_t + λ_curt · CURT_t ]      CURT_t = Σ_i curt_i,t
```

- `λ_ov = 1.0` $/kWh. This is set above the best arbitrage gain (about 0.26 $/kWh, buying off-peak
  to avoid peak), so causing an overload never pays.
- `λ_curt = 0.10` $/kWh, on top of the feed-in revenue already lost.
- Dividing by `N` keeps the reward on the same scale as the competitive reward.

### 5.2 Competitive (individual) extrinsic reward

```
r_comp,i,t = −cost_i,t
```

There is no overload or curtailment penalty. Curtailment is still felt indirectly through lost
export revenue. Comparing the two reward variants measures the cost of self-interest on the shared
feeder.

### 5.3 Low-level intrinsic reward

For a segment that starts at step `t0`, with SoC `s0` and target `g`, the reference SoC ramps
linearly to the target:

```
soc_ref_{t0+τ+1} = s0 + (g − s0) · (τ + 1) / K          τ = 0..K−1
r_low,i,t = −|soc_i,t+1 − soc_ref_t+1| / Δ_max  +  β · r_ext,i,t
Δ_max = P_max · η_c / E                                  # max SoC change per step (0.38)
```

`r_ext` is whichever extrinsic reward the run uses (cooperative or competitive). The default is
`β = 0.1`; the ablation `β = 0` gives pure goal tracking. The linear ramp spreads charging across the
segment instead of front-loading it, which also helps the feeder.

**Training the low level.** The low level is trained before the high level, on goals drawn
uniformly from all 10 (mode, target) pairs, independently for every agent at every segment start.
One PPO policy is shared by all households (parameter sharing over the goal-conditioned 18-dim
observation). Goal-tracking accuracy is reported against the proportional tracker of §7.3 on the
evaluation days, with goals drawn from each day's seed so every policy faces the same goals.

### 5.4 Terminal SoC credit

This is added to the extrinsic reward at the final step `t = 23`:

```
credit_i = p_term · E · (soc_i,T − soc_i,0)      p_term = 0.10 (off-peak price)
```

In the cooperative reward, the credit enters as `+(1/N) Σ_i credit_i`. In the competitive reward,
each agent gets its own `credit_i`. Because `p_term · η_c < p_offpeak`, buying energy only to bank
the credit loses money.

### 5.5 High-level reward

The high level receives a semi-Markov reward over each segment:

```
R_high,k = Σ_{τ=0}^{K−1} γ^τ · r_ext,i,t0+τ
```

It is discounted by `γ^K` between decisions. The default is `γ = 0.99`.

---

## 6. Episode, timing, seeding

| Item | Value |
|---|---|
| Step length | 1 h |
| Episode length `T` | 24 steps (00:00 to 24:00) |
| High-level interval `K` | 4 steps, giving 6 high-level decisions per episode |
| Initial SoC | 0.5 for all houses |
| End of episode | `terminations = True` at `t = T`. The horizon is finite by design, and time is part of the observation. |
| API | PettingZoo `ParallelEnv`. All agents act every step. |

**Seeding:**
- `reset(seed=s)` creates `numpy.random.default_rng(s)`, which draws the whole day in a fixed order:
  `c_d`, then `ε_0..23`, then `ξ` (house-major). The same seed always gives the same day.
- Training-episode seeds come from `SeedSequence(train_seed)`.
- **Evaluation seeds are fixed and disjoint from training:** `10000 … 10029` (30 days).
- Every result is reported over **3 training seeds** (0, 1, 2) as mean ± std.

---

## 7. Evaluation

### 7.1 Protocol

Run deterministic policies on the 30 evaluation seeds. Report each metric per method as the mean
over the evaluation days, then mean ± std across the 3 training seeds. Also report each run's
wall-clock training time. Default runs must finish in minutes on a laptop CPU.

### 7.2 Metrics

Sums run over `t` within an episode and, where stated, over houses.

| Metric | Definition |
|---|---|
| Community cost | `Σ_t Σ_i cost_i,t − Σ_i credit_i` ($/day). This is the primary metric. Raw bills without the credit are reported alongside. |
| Per-house cost | `Σ_t cost_i,t − credit_i` for each house |
| Fairness | Savings versus the no-battery baseline: `x_i = C_i^nobatt − C_i`. Report (a) **Jain's index** on `max(x_i, 0)`, defined as `(Σx)² / (N Σx²)` and as 1 if all are zero; and (b) **number of houses worse off** (`x_i < 0`). |
| Overload hours | `#{t : F_t > L}` per day |
| Overload energy | `Σ_t OV_t` (kWh/day) |
| Peak load vs limit | `max_t F_t / L` |
| Solar self-consumption | `1 − Σ(export + curt) / Σ pv`, at community level. Exports may include battery energy, so this is a lower bound. |
| Curtailed energy | `Σ_t CURT_t` (kWh/day) |
| Mean episode reward | Mean over evaluation days of the summed extrinsic reward under the scheme the policy was trained on, averaged over agents. Comparable only within one reward scheme; compare across schemes using costs. Non-learned baselines report both schemes. |
| Steps to convergence | Evaluate every 5,000 env steps on evaluation seeds 10000–10009. Smooth with a trailing moving average of 3. The final plateau `R_f` is the mean of the last 3 evaluations. Convergence is the first env step from which the smoothed reward stays within 5 % of the plateau (`|smooth − R_f| ≤ 0.05·|R_f|`) for all later evaluations. A curve still rising at the end therefore converges only at its last point, which should be read as "not converged". One env step is one hour for all agents. |
| Training time | Wall-clock seconds per run |

### 7.3 Baselines

1. **No battery**: `u = 0`. This is the fairness reference.
2. **Random**: `u ~ Uniform(−1, 1)`, seeded per evaluation day. A floor for the reward scale.
3. **Rule-based self-consumption**: charge from own surplus PV, discharge to cover own deficit, no
   grid charging.
4. **Community heuristic**: self-consumption, except that a house with own PV surplus **shares** it
   (does not charge, so the surplus flows to the pool) when the community was short in the previous
   hour: `(pool demand − pool supply)_{t−1} / L > threshold` (observation features 11 and 10, default
   threshold 0). Otherwise it stores the surplus, and once the battery is full the env exports it
   (sells). It triggers on *low* community supply: when supply is high, the pool is saturated and
   shared energy would only spill to the utility at the feed-in price.
5. **Flat MARL**: same algorithm, acting on the primitive action, without hierarchy. It is trained
   for the same number of env hours as the high level. The low level's pre-training is extra
   experience that only the hierarchy gets, and results must say so.
6. **HRL with a rule-based low level**: the learned high level drives a proportional tracker
   `v = clip((soc_ref − soc) / Δ_max, −1, 1)`. This tests whether the learned low level adds value
   (C8).

Every reinforcement-learning method runs under both the cooperative and the competitive reward.

### 7.4 Testable invariants (for the env branch)

- Energy balance per house each step:
  `pv − curt + import + buy = load + b + export + sell`, with `b` signed (charge positive).
- Money in the pool balances (§4.3). `soc_min ≤ soc ≤ soc_max` always holds.
- After enforcement `F_t ≥ −L`, and `curt_i > 0` only when the reverse limit was active.
- At most one of `buy_i` and `sell_i` is non-zero, and at most one of `import_i` and `export_i` is
  non-zero.
- Same seed gives an identical trajectory under identical actions.
- The calibration requirement in §4.6 is met.

---

## 8. Assumptions and simplifications

1. **The hour is the unit of time.** Power is constant within an hour, with no sub-hour dynamics or
   ramp limits.
2. **Perfect current-hour knowledge** of own PV and load. The 4-hour forecasts are noise-free in
   expectation (they know the day's clearness but not the hourly noise).
3. **Lossless, unconstrained low-voltage network** behind the transformer. Voltage limits, phases and
   line losses are ignored, and the transformer limit is the only network constraint.
4. **The transformer limit is symmetric** (`±L`). Forward overload is penalised, never physically
   prevented. Reverse overload is resolved by pro-rata export curtailment.
5. **Pool**: single-price, pro-rata, cleared once per step, with no strategic bidding. The price is
   fixed by formula, and households cannot set offer prices.
6. **Battery**: constant efficiencies, no degradation cost, no self-discharge, and power limits that
   do not depend on SoC.
7. **Tariff**: deterministic time-of-use, the same for all houses and known in advance. There are no
   demand charges.
8. **Weather is shared** by all houses (one clearness value and hourly noise). Load noise is
   independent per house. There is no seasonality: each episode is an independent day.
9. **Fixed population** of 4 houses with fixed hardware. Scalability is argued from the interface
   (§1.1), not tested in v1.
10. **Synthetic data only.** Profiles are shaped to look plausible but are not calibrated to a real
    region.
11. **Centralised training information** (`env.state()`) is a simulation convenience. It is not part
    of the deployed system's privacy model.

---

## 9. Default parameters (to be mirrored in `configs/default.yaml`)

| Key | Value | Key | Value |
|---|---|---|---|
| `env.n_houses` | 4 | `env.episode_hours` | 24 |
| `env.transformer_limit_kw` (`L`) | 7.0 | `env.p_ref_kw` | 5.0 |
| `env.battery.capacity_kwh` | 10 | `env.battery.p_max_kw` | 4 |
| `env.battery.eta_c`, `eta_d` | 0.95, 0.95 | `env.battery.soc_min`, `soc_max`, `soc_init` | 0.1, 0.9, 0.5 |
| `env.tariff.offpeak`, `shoulder`, `peak` | 0.10, 0.20, 0.40 | `env.tariff.feed_in` | 0.05 |
| `env.pv.system_derate` | 0.8 | `env.pv.clearness_beta` | (5, 2) |
| `env.pv.hourly_noise_std` | 0.10 | `env.load.noise_sigma` | 0.15 |
| `hrl.interval` (`K`) | 4 | `hrl.targets` | (0.1, 0.3, 0.5, 0.7, 0.9) |
| `hrl.beta` | 0.1 | `training.gamma` | 0.99 |
| `training.reward` | `cooperative` \| `competitive` | `training.seeds` | (0, 1, 2) |
| `reward.lambda_overload` | 1.0 | `reward.lambda_curtail` | 0.10 |
| `reward.p_term` | 0.10 | `evaluation.seeds` | 10000–10029 |
| `evaluation.interval_steps` | 5000 | `evaluation.convergence_tol` | 0.05 |

Network size, set by the project rules: MLP with 2 hidden layers of 64 units for every policy and
critic.

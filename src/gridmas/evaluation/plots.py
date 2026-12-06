"""Static result figures (matplotlib, light mode).

Colour follows identity, from the reference data-viz palette (categorical slots in fixed order):
houses use slots 1-4; cooperative = blue (slot 1), competitive = orange (slot 2) wherever reward
schemes are compared; rule-based strategies are neutral gray. The transformer limit is a labelled
threshold in the "critical" status red. Text stays in text inks, never series colours.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from gridmas.evaluation.experiments import STRATEGIES  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]       # categorical slots 1-4
COOP, COMP = SERIES[0], SERIES[1]
NEUTRAL = "#8c8c8c"
LIMIT = "#dc3c3d"                                            # status: critical
TEXT, TEXT_2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "axes.titlecolor": TEXT,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "text.color": TEXT,
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False,
    "lines.linewidth": 2, "lines.solid_capstyle": "round",
})


def _wrap(label: str, width: int = 14) -> str:
    return textwrap.fill(label.replace(",", ""), width)


def strategy_color(key: str) -> str:
    if key.endswith("cooperative"):
        return COOP
    if key.endswith("competitive"):
        return COMP
    return NEUTRAL


def _limit_line(ax, y: float, label: str = "Transformer limit") -> None:
    ax.axhline(y, color=LIMIT, linestyle="--", linewidth=1.5, zorder=1)
    ax.annotate(label, xy=(1.0, y), xycoords=("axes fraction", "data"), xytext=(-4, 4),
                textcoords="offset points", ha="right", va="bottom", color=TEXT_2, fontsize=9)


# ---------------------------------------------------------------- learning curves
def learning_curves(root: Path, seeds: list[int], tol: float, out: Path) -> None:
    from gridmas.evaluation.metrics import steps_to_convergence

    panels = [
        ("high", "HRL high level (frozen low level)", "Eval episode reward ($/day per house)"),
        ("flat", "Flat PPO", "Eval episode reward ($/day per house)"),
        ("low", "HRL low level (random goals)", "Eval intrinsic reward"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), constrained_layout=True)
    for ax, (level, title, ylabel) in zip(axes, panels):
        modes = [("cooperative", COOP), ("competitive", COMP)] if level != "low" else [(None, NEUTRAL)]
        for mode, color in modes:
            names = [f"{level}_{mode}_seed{s}" for s in seeds] if mode else ["low_level_seed0"]
            col = "eval_episode_reward" if mode else "eval_episode_intrinsic_reward"
            curves = []
            for name in names:
                path = root / "results" / f"{name}_curve.csv"
                if not path.exists():
                    continue
                c = pd.read_csv(path).dropna(subset=[col])
                x, y = c["env_steps"].to_numpy() / 1000, c[col].to_numpy()
                smooth = pd.Series(y).rolling(3, min_periods=1).mean().to_numpy()
                ax.plot(x, smooth, color=color, linewidth=1.2, alpha=0.45)
                conv = steps_to_convergence(c["env_steps"].tolist(), y.tolist(), tol=tol) / 1000
                k = int(np.searchsorted(x, conv))
                ax.plot(conv, smooth[k], marker="o", markersize=8, color=color,
                        markeredgecolor=SURFACE, markeredgewidth=2, zorder=4)
                curves.append(pd.Series(smooth, index=x))
            if curves:
                mean = pd.concat(curves, axis=1).mean(axis=1)
                label = f"{mode} (mean of {len(curves)})" if mode else "single run"
                ax.plot(mean.index, mean.values, color=color, linewidth=2.2, label=label)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Training experience (thousand env hours)")
        ax.set_ylabel(ylabel)
        ax.legend(loc="lower right")
    fig.suptitle(
        f"Learning curves, rolling mean of 3 evaluations (thin = one seed). "
        f"Dots: convergence, first point after which the curve stays within {tol:.0%} of its final plateau. "
        "Each run is scored in its own reward scheme",
        x=0.01, ha="left", fontsize=10, color=TEXT_2,
    )
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- per-house cost
def per_house_cost(summary: pd.DataFrame, house_labels: list[str], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(13, 5), constrained_layout=True)
    n = len(house_labels)
    width = 0.8 / n
    x = np.arange(len(summary))
    for h in range(n):
        mean = summary[f"cost_house_{h}_mean"].to_numpy()
        std = summary[f"cost_house_{h}_std"].to_numpy()
        ax.bar(x + (h - (n - 1) / 2) * width, mean, width * 0.92, yerr=std, color=SERIES[h],
               label=house_labels[h], error_kw={"ecolor": TEXT_2, "elinewidth": 1, "capsize": 2})
    ax.axhline(0, color=TEXT_2, linewidth=0.8)
    ax.set_xticks(x, [_wrap(s) for s in summary["strategy"]])
    ax.set_ylabel("Net cost per day ($), after end-of-day battery credit")
    ax.set_title("Per-house daily cost by strategy (error bars: std across training seeds, "
                 "or across days for rules)", loc="left")
    fig.legend(loc="outside lower center", ncols=n)
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- peak feeder load
def peak_feeder_load(episodes: pd.DataFrame, hourly: pd.DataFrame, limit_kw: float, out: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5), constrained_layout=True,
                                   gridspec_kw={"width_ratios": [1.15, 1]})
    keys = [s.key for s in STRATEGIES]
    labels = [_wrap(s.label) for s in STRATEGIES]
    data = [episodes.loc[episodes["strategy"] == k, "peak_load_ratio"].to_numpy() for k in keys]
    bp = ax1.boxplot(data, widths=0.55, patch_artist=True, showfliers=False,
                     medianprops={"color": TEXT, "linewidth": 1.5})
    for patch, k in zip(bp["boxes"], keys):
        patch.set(facecolor=strategy_color(k), alpha=0.35, edgecolor=strategy_color(k))
    rng = np.random.default_rng(0)
    for i, (d, k) in enumerate(zip(data, keys), start=1):
        ax1.scatter(i + rng.uniform(-0.18, 0.18, len(d)), d, s=10, color=strategy_color(k), alpha=0.7, zorder=3)
    _limit_line(ax1, 1.0)
    ax1.set_xticks(range(1, len(keys) + 1), labels, fontsize=8.5)
    ax1.set_ylim(bottom=0)
    ax1.set_ylabel("Daily peak import / transformer limit")
    ax1.set_title("Daily peak feeder load (one dot per day and training seed)", loc="left")

    community = hourly.drop_duplicates(["strategy", "train_seed", "day", "hour"])
    profile = community.groupby(["strategy", "hour"])["feeder_flow"].mean().unstack(0)
    for key, style in [("no_battery", ":"), ("high_cooperative", "-"), ("high_competitive", "-"),
                       ("flat_cooperative", "--"), ("flat_competitive", "--")]:
        label = next(s.label for s in STRATEGIES if s.key == key)
        ax2.plot(profile.index, profile[key], linestyle=style, color=strategy_color(key), label=label)
    _limit_line(ax2, limit_kw, "Limit (import)")
    _limit_line(ax2, -limit_kw, "Limit (back-feed)")
    ax2.axhline(0, color=TEXT_2, linewidth=0.8)
    ax2.set_xticks(range(0, 24, 2))
    ax2.set_xlabel("Hour of day")
    ax2.set_ylabel("Mean feeder flow (kW, + = import)")
    ax2.set_title("Average feeder flow by hour (30 days; learned = 3 seeds)", loc="left")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncols=3, fontsize=8.5)
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- sample day
def sample_day(hourly: pd.DataFrame, level: str, day: int, train_seed: int, limit_kw: float,
               house_labels: list[str], out: Path) -> None:
    title = {"high": "HRL", "flat": "Flat PPO"}[level]
    fig, axes = plt.subplots(3, 2, figsize=(14, 10.5), sharex=True, sharey="row", constrained_layout=True)
    for col, mode in enumerate(("cooperative", "competitive")):
        d = hourly[(hourly["strategy"] == f"{level}_{mode}") & (hourly["train_seed"] == train_seed)
                   & (hourly["day"] == day)]
        ax_soc, ax_bat, ax_feed = axes[:, col]
        for h, house in enumerate(sorted(d["house"].unique())):
            dh = d[d["house"] == house]
            # SoC at the start of each hour, plus the end-of-day value at hour 24.
            hours = np.append(dh["hour"].to_numpy(), dh["hour"].iloc[-1] + 1)
            socs = np.append(dh["soc_before"].to_numpy(), dh["soc"].iloc[-1])
            ax_soc.plot(hours, socs, color=SERIES[h], label=house_labels[h])
            ax_bat.step(dh["hour"], dh["battery"], where="post", color=SERIES[h], label=house_labels[h])
        c = d.drop_duplicates("hour")
        ax_feed.bar(c["hour"] + 0.5, c["pool_cleared"], width=0.9, color=NEUTRAL, alpha=0.6,
                    label="Energy traded in the community pool")
        ax_feed.step(c["hour"], c["feeder_flow"], where="post", color=TEXT, label="Feeder flow (+ = import)")
        over = c[c["overload"] > 0]
        if len(over):
            ax_feed.bar(over["hour"] + 0.5, over["overload"], bottom=limit_kw, width=0.9, color=LIMIT,
                        alpha=0.8, label="Overload above the limit")
        _limit_line(ax_feed, limit_kw)
        _limit_line(ax_feed, -limit_kw, "Back-feed limit")
        ax_feed.axhline(0, color=TEXT_2, linewidth=0.8)
        ax_soc.set_title(f"{title}, {mode}", loc="left")
        ax_bat.axhline(0, color=TEXT_2, linewidth=0.8)
        ax_feed.set_xlabel("Hour of day")
        ax_feed.set_xticks(range(0, 25, 4))
        for a in (ax_soc, ax_bat, ax_feed):
            for x0, x1 in ((16, 20),):
                a.axvspan(x0, x1, color="#f5f5f5", zorder=0)
    axes[0, 0].set_ylabel("Battery state of charge")
    axes[1, 0].set_ylabel("Battery power (kW, + = charge)")
    axes[2, 0].set_ylabel("kW / kWh")
    house_handles, house_labels_ = axes[0, 1].get_legend_handles_labels()
    flow_handles, flow_labels = axes[2, 1].get_legend_handles_labels()
    fig.legend(house_handles + flow_handles, house_labels_ + flow_labels, loc="outside lower center",
               ncols=4, fontsize=8.5)
    fig.suptitle(f"One evaluation day (seed {day}, training seed {train_seed}). "
                 f"Shaded: 16:00-20:00 peak tariff", x=0.01, ha="left", fontsize=10, color=TEXT_2)
    fig.savefig(out, dpi=150)
    plt.close(fig)

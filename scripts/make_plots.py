#!/usr/bin/env python3
"""Publication-Grade Figure & Summary Table Generator for CARL.

Generates:
  - figures/fig1_learning_curves.{pdf,png}
  - figures/fig2_open_market_paradigms.{pdf,png}
  - figures/fig3_staircase_phase_transition.{pdf,png}
  - figures/fig4_multiagent_dynamics.{pdf,png}
  - figures/fig5_unrestricted_bargaining.{pdf,png}
  - figures/figS1_supplement_diagnostics.{pdf,png}
  - results/aggregated_tables.json & results/supplement_tables.md
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-carl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Colorblind-safe Okabe-Ito palette
ALGO_COLORS = {
    "ppo_factored": "#CC79A7",  # Reddish-Purple
    "ppo": "#0072B2",           # Deep Blue
    "reinforce": "#E69F00",     # Amber/Orange
    "dqn": "#009E73",           # Bluish-Green
}
ALGO_LABELS = {
    "ppo_factored": "Factored PPO",
    "ppo": "PPO",
    "reinforce": "REINFORCE",
    "dqn": "Double DQN",
}
CONTRACT_COLORS = {
    "fixed_3_2": "#D55E00", # Vermilion (cutoff 0.25)
    "fixed_5_4": "#CC79A7", # Purple-Pink (cutoff 0.50)
    "fixed_1_1": "#0072B2", # Blue (cutoff 1.00)
}
CONTRACT_LABELS = {
    "fixed_3_2": r"Fixed 3:2 ($p \in \{2/3, 3/2\}$, $\lambda^* = 0.25$)",
    "fixed_5_4": r"Fixed 5:4 ($p \in \{4/5, 5/4\}$, $\lambda^* = 0.50$)",
    "fixed_1_1": r"Fixed 1:1 ($p = 1.0$, $\lambda^* = 1.00$)",
}
POMDP_ARCH_ORDER = ("ppo_fullobs", "ppo_gru", "ppo_stack3", "ppo_mlp")
POMDP_COLORS = {
    "ppo_fullobs": "#009E73",  # Bluish-Green (Full-Obs Upper Bound)
    "ppo_gru": "#CC79A7",      # Reddish-Purple (Recurrent GRU-PPO)
    "ppo_stack3": "#0072B2",   # Deep Blue (Frame-Stacked K=3)
    "ppo_mlp": "#D55E00",      # Vermilion (Memoryless MLP K=1)
}
POMDP_LABELS = {
    "ppo_fullobs": "Full-Obs MLP (Upper Bound)",
    "ppo_gru": "Recurrent GRU-PPO",
    "ppo_stack3": "Frame-Stacked MLP (K=3)",
    "ppo_mlp": "Memoryless MLP (K=1)",
}
POMDP_MARKERS = {
    "ppo_fullobs": "s",
    "ppo_gru": "o",
    "ppo_stack3": "^",
    "ppo_mlp": "D",
}


def set_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_all_runs(results_dir: Path) -> list[dict]:
    runs_dir = results_dir / "runs"
    summaries = []
    if not runs_dir.exists():
        return summaries
    for p in sorted(runs_dir.glob("*/summary.json")):
        with open(p) as f:
            summaries.append(json.load(f))
    return summaries


def seed_stats(vals: list[float] | np.ndarray) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) == 0:
        return {"mean": np.nan, "std": np.nan, "median": np.nan, "q25": np.nan, "q75": np.nan, "iqr": np.nan}
    q25, q50, q75 = np.percentile(arr, [25, 50, 75])
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "median": float(q50),
        "q25": float(q25),
        "q75": float(q75),
        "iqr": float(q75 - q25),
    }


def save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf")
    fig.savefig(out_dir / f"{stem}.png", dpi=300)
    plt.close(fig)
    print(f"Saved {out_dir / (stem + '.pdf')} and .png")


# ---------------------------------------------------------------------- #
# Figure 1: Sample-Efficiency Learning Curves at lambda = 0
# ---------------------------------------------------------------------- #
def plot_fig1_learning_curves(runs: list[dict], baselines: dict, fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True)
    rng_jitter = np.random.default_rng(0)

    aut_eff = baselines["2p_open_k1"]["0.00"]["Autarky"]["efficiency"]
    orc_eff = baselines["2p_open_k1"]["0.00"]["Oracle_1_1"]["efficiency"]
    rand_eff = baselines["2p_open_k1"]["0.00"]["Random"]["efficiency"]

    ax = axes[0]
    for algo in ("ppo", "reinforce", "dqn"):
        sub = [
            r for r in runs
            if r["spec"]["exp"] == "exp1"
            and r["spec"]["algo"] == algo
            and abs(r["spec"]["lam"]) < 1e-9
        ]
        if not sub:
            continue
        steps = np.array([pt["step"] for pt in sub[0]["learning_curve"]], dtype=np.float64) / 1e3
        curves = np.array(
            [[pt["eval_efficiency"] for pt in r["learning_curve"]] for r in sub],
            dtype=np.float64,
        )
        mean = curves.mean(axis=0)
        med = np.median(curves, axis=0)
        q25 = np.percentile(curves, 25, axis=0)
        q75 = np.percentile(curves, 75, axis=0)

        color = ALGO_COLORS[algo]
        ax.plot(steps, med, color=color, lw=2.1, label=f"{ALGO_LABELS[algo]} (median, IQR)")
        ax.plot(steps, mean, color=color, lw=1.0, ls=":", alpha=0.85)
        ax.fill_between(steps, q25, q75, color=color, alpha=0.18)
        final_vals = [r["eval_metrics"]["efficiency"] for r in sub]
        jit = rng_jitter.uniform(-6.0, 6.0, size=len(final_vals))
        ax.scatter(
            np.full(len(final_vals), 500.0) + jit,
            final_vals,
            color=color,
            s=22,
            edgecolor="white",
            linewidth=0.5,
            zorder=5,
        )

    ax.axhline(orc_eff, color="#222222", ls="--", lw=1.2, label="Oracle 1:1 (1.00)")
    ax.axhline(aut_eff, color="#666666", ls="-.", lw=1.2, label=f"Autarky ({aut_eff:.2f})")
    ax.axhline(rand_eff, color="#999999", ls=":", lw=1.1, label=f"Masked Random ({rand_eff:.2f})")
    ax.set_title("(a) Independent Learners at $\\lambda = 0$ ($\\kappa = 1$)")
    ax.set_xlabel("Environment Steps ($\\times 10^3$)")
    ax.set_ylabel("Market Efficiency (Total Houses / Oracle)")
    ax.set_ylim(0.45, 1.05)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)

    ax2 = axes[1]
    for algo in ("ppo", "reinforce", "dqn"):
        color = ALGO_COLORS[algo]
        for shared, ls, tag in [(False, "-", "Ind"), (True, "--", "Shared")]:
            exp_name = "exp3b" if shared else "exp1"
            sub = [
                r for r in runs
                if r["spec"]["exp"] == exp_name
                and r["spec"]["algo"] == algo
                and abs(r["spec"]["lam"]) < 1e-9
            ]
            if not sub:
                continue
            steps = np.array([pt["step"] for pt in sub[0]["learning_curve"]], dtype=np.float64) / 1e3
            curves = np.array(
                [[pt["eval_efficiency"] for pt in r["learning_curve"]] for r in sub],
                dtype=np.float64,
            )
            med = np.median(curves, axis=0)
            q25 = np.percentile(curves, 25, axis=0)
            q75 = np.percentile(curves, 75, axis=0)
            ax2.plot(
                steps,
                med,
                color=color,
                ls=ls,
                lw=2.0 if shared else 1.7,
                alpha=0.95 if shared else 0.75,
                label=f"{ALGO_LABELS[algo]} ({tag})",
            )
            if shared:
                ax2.fill_between(steps, q25, q75, color=color, alpha=0.12)

    ax2.axhline(orc_eff, color="#222222", ls="--", lw=1.1)
    ax2.axhline(aut_eff, color="#666666", ls="-.", lw=1.1)
    ax2.set_title("(b) Independent vs. Shared-Network Self-Play ($\\lambda = 0$)")
    ax2.set_xlabel("Environment Steps ($\\times 10^3$)")
    ax2.legend(loc="lower right", ncol=2, frameon=True, framealpha=0.92)

    fig.tight_layout()
    save_fig(fig, fig_dir, "fig1_learning_curves")


# ---------------------------------------------------------------------- #
# Figure 2: Open-Market Efficiency, Specialization & Trade Freq vs lambda
# ---------------------------------------------------------------------- #
def plot_fig2_open_market(runs: list[dict], baselines: dict, fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 3.9))
    rng_jitter = np.random.default_rng(1)

    exp1 = [r for r in runs if r["spec"]["exp"] == "exp1"]
    lambdas = sorted(set(r["spec"]["lam"] for r in exp1))

    b0 = baselines["2p_open_k1"]["0.00"]
    panels = [
        ("efficiency", "(a) Market Efficiency vs. $\\lambda$", "Efficiency (Houses / Oracle)", (0.50, 1.05)),
        ("specialization_idx", "(b) Specialization Index vs. $\\lambda$", "Fraction Advantaged Gather", (0.25, 1.05)),
        ("trade_freq", "(c) Completed Trades / Episode vs. $\\lambda$", "Completed Trades / Episode", (-1.0, 43.0)),
    ]

    for ax, (metric_key, title, ylabel, ylim) in zip(axes, panels):
        for algo, offset in [("ppo", -0.012), ("reinforce", 0.0), ("dqn", 0.012)]:
            color = ALGO_COLORS[algo]
            xs, meds, q25s, q75s, means = [], [], [], [], []
            for lam in lambdas:
                sub = [
                    r["eval_metrics"][metric_key]
                    for r in exp1
                    if r["spec"]["algo"] == algo and abs(r["spec"]["lam"] - lam) < 1e-9
                ]
                if not sub:
                    continue
                st = seed_stats(sub)
                xs.append(lam)
                meds.append(st["median"])
                q25s.append(st["q25"])
                q75s.append(st["q75"])
                means.append(st["mean"])
                jit = rng_jitter.uniform(-0.008, 0.008, size=len(sub))
                ax.scatter(
                    np.full(len(sub), lam + offset) + jit,
                    sub,
                    color=color,
                    s=15,
                    alpha=0.68,
                    edgecolor="white",
                    linewidth=0.35,
                    zorder=4,
                )
            ax.plot(xs, meds, color=color, lw=2.1, marker="o", ms=3.8, label=f"{ALGO_LABELS[algo]} (median)")
            ax.plot(xs, means, color=color, lw=1.0, ls=":", alpha=0.8)
            ax.fill_between(xs, q25s, q75s, color=color, alpha=0.16)

        if metric_key == "efficiency":
            ax.axhline(1.0, color="#222222", ls="--", lw=1.1, label="Oracle 1:1")
            ax.axhline(b0["Autarky"]["efficiency"], color="#666666", ls="-.", lw=1.1, label="Autarky")
        elif metric_key == "specialization_idx":
            ax.axhline(1.0, color="#222222", ls="--", lw=1.1)
            ax.axhline(b0["Autarky"]["specialization_idx"], color="#666666", ls="-.", lw=1.1)
        elif metric_key == "trade_freq":
            ax.axhline(b0["Random"]["trade_freq"], color="#999999", ls=":", lw=1.1, label="Masked Random")

        ax.axvline(0.25, color="#D55E00", ls="--", lw=0.9, alpha=0.55)
        ax.axvline(1.00, color="#0072B2", ls="--", lw=0.9, alpha=0.55)
        ax.set_title(title)
        ax.set_xlabel("Competitive Incentive $\\lambda$")
        ax.set_ylabel(ylabel)
        ax.set_ylim(*ylim)

    handles0, labels0 = axes[0].get_legend_handles_labels()
    handles2, labels2 = axes[2].get_legend_handles_labels()
    seen = {}
    for h, l in list(zip(handles0, labels0)) + list(zip(handles2, labels2)):
        if l not in seen:
            seen[l] = h
    fig.legend(
        list(seen.values()),
        list(seen.keys()),
        loc="upper center",
        bbox_to_anchor=(0.5, 1.07),
        ncol=6,
        frameon=True,
        framealpha=0.95,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save_fig(fig, fig_dir, "fig2_open_market_paradigms")


# ---------------------------------------------------------------------- #
# Figure 3: Fixed-Contract Staircase Phase Transition (Exp 2)
# ---------------------------------------------------------------------- #
def plot_fig3_staircase(runs: list[dict], baselines: dict, fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.9))
    rng_jitter = np.random.default_rng(2)

    exp2 = [r for r in runs if r["spec"]["exp"] == "exp2"]
    lambdas = sorted(set(r["spec"]["lam"] for r in exp2))
    cutoffs = {"fixed_3_2": 0.25, "fixed_5_4": 0.50, "fixed_1_1": 1.00}

    for mode, offset in [("fixed_3_2", -0.008), ("fixed_5_4", 0.0), ("fixed_1_1", 0.008)]:
        color = CONTRACT_COLORS[mode]
        label = CONTRACT_LABELS[mode]
        c_star = cutoffs[mode]

        for ax_idx, metric_key in enumerate(["trade_freq", "efficiency"]):
            ax = axes[ax_idx]
            xs, meds, q25s, q75s, means = [], [], [], [], []
            for lam in lambdas:
                sub = [
                    r["eval_metrics"][metric_key]
                    for r in exp2
                    if r["spec"]["contract_mode"] == mode and abs(r["spec"]["lam"] - lam) < 1e-9
                ]
                if not sub:
                    continue
                st = seed_stats(sub)
                xs.append(lam)
                meds.append(st["median"])
                q25s.append(st["q25"])
                q75s.append(st["q75"])
                means.append(st["mean"])
                jit = rng_jitter.uniform(-0.005, 0.005, size=len(sub))
                ax.scatter(
                    np.full(len(sub), lam + offset) + jit,
                    sub,
                    color=color,
                    s=18,
                    alpha=0.76,
                    edgecolor="white",
                    linewidth=0.4,
                    zorder=5,
                )

            ax.plot(xs, meds, color=color, lw=2.2, marker="s", ms=4.0, label=label)
            ax.plot(xs, means, color=color, lw=1.0, ls=":", alpha=0.85)
            ax.fill_between(xs, q25s, q75s, color=color, alpha=0.17)
            ax.axvline(c_star, color=color, ls="--", lw=1.35, alpha=0.8)

    ax0 = axes[0]
    ax0.text(0.262, 24.5, "$\\lambda^*_{3:2}=0.25$", color=CONTRACT_COLORS["fixed_3_2"], fontsize=8.4, fontweight="bold")
    ax0.text(0.512, 24.5, "$\\lambda^*_{5:4}=0.50$", color=CONTRACT_COLORS["fixed_5_4"], fontsize=8.4, fontweight="bold")
    ax0.text(0.800, 19.0, "$\\lambda^*_{1:1}=1.00$", color=CONTRACT_COLORS["fixed_1_1"], fontsize=8.4, fontweight="bold")
    ax0.set_title("(a) Fixed-Contract Trade Volume vs. $\\lambda$ (PPO)")
    ax0.set_xlabel("Competitive Incentive $\\lambda$")
    ax0.set_ylabel("Completed Trades / Episode")
    ax0.set_ylim(-1.5, 43.0)

    ax1 = axes[1]
    aut_eff = baselines["2p_open_k1"]["0.00"]["Autarky"]["efficiency"]
    ax1.axhline(1.0, color="#222222", ls="--", lw=1.1, label="Oracle 1:1 (1.00)")
    ax1.axhline(aut_eff, color="#666666", ls="-.", lw=1.2, label=f"Autarky ({aut_eff:.2f})")
    ax1.set_title("(b) Fixed-Contract Efficiency Collapse onto Autarky")
    ax1.set_xlabel("Competitive Incentive $\\lambda$")
    ax1.set_ylabel("Market Efficiency (Houses / Oracle)")
    ax1.set_ylim(0.58, 1.04)

    handles1, labels1 = ax1.get_legend_handles_labels()
    fig.legend(
        handles1,
        labels1,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.11),
        ncol=3,
        frameon=True,
        framealpha=0.95,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save_fig(fig, fig_dir, "fig3_staircase_phase_transition")


# ---------------------------------------------------------------------- #
# Figure 4: Multi-Agent Dynamics (Cross-Play, N=3 Monopolist, kappa=0 Control)
# ---------------------------------------------------------------------- #
def plot_fig4_multiagent_dynamics(
    runs: list[dict], crossplay: dict | None, baselines: dict, fig_dir: Path
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.0))
    rng_jitter = np.random.default_rng(3)

    # Panel (a): Cross-Play Compatibility Heatmap at lambda = 0 (show Median and Mean)
    ax0 = axes[0]
    algos = ["ppo", "reinforce", "dqn"]
    labels_short = ["PPO", "REINF", "DQN"]
    mat_mean = np.zeros((3, 3), dtype=np.float64)
    mat_med = np.zeros((3, 3), dtype=np.float64)
    if crossplay is not None:
        src = crossplay["matrix_stranger_pairs"]
        for i, aw in enumerate(algos):
            for j, as_ in enumerate(algos):
                mat_mean[i, j] = src[aw][as_]["efficiency"]["mean"]
                mat_med[i, j] = src[aw][as_]["efficiency"]["median"]

    im = ax0.imshow(mat_mean, cmap="YlGnBu", vmin=0.55, vmax=1.02, aspect="auto")
    ax0.grid(False)
    ax0.set_xticks(range(3), labels_short)
    ax0.set_yticks(range(3), labels_short)
    ax0.set_xlabel("Stone Specialist Policy")
    ax0.set_ylabel("Wood Specialist Policy")
    ax0.set_title("(a) Stranger Cross-Play Efficiency ($\\lambda=0$)")
    for i in range(3):
        for j in range(3):
            val = mat_mean[i, j]
            med = mat_med[i, j]
            txt_color = "white" if val > 0.83 else "#111111"
            ax0.text(
                j,
                i,
                f"{val:.2f}\n(med {med:.2f})",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=7.9,
                fontweight="bold",
            )
    fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.04)

    # Panel (b): N=3 Monopolist Market (Favored Wood Partner vs Excluded Wood Rival vs Monopolist)
    ax1 = axes[1]
    exp3c = [r for r in runs if r["spec"]["exp"] == "exp3c"]
    lams_3c = sorted(set(r["spec"]["lam"] for r in exp3c))
    x_pos = np.arange(len(lams_3c))
    width = 0.25

    fav_means, exc_means, mono_means, share_2_1_means = [], [], [], []
    for idx_l, lam in enumerate(lams_3c):
        sub = [r for r in exp3c if abs(r["spec"]["lam"] - lam) < 1e-9]
        h_fav = [max(r["eval_metrics"]["houses_per_agent"][0], r["eval_metrics"]["houses_per_agent"][1]) for r in sub]
        h_exc = [min(r["eval_metrics"]["houses_per_agent"][0], r["eval_metrics"]["houses_per_agent"][1]) for r in sub]
        h_m = [r["eval_metrics"]["houses_per_agent"][2] for r in sub]
        s_21 = [r["eval_metrics"]["price_dist"]["2:1"] for r in sub]
        fav_means.append(np.mean(h_fav))
        exc_means.append(np.mean(h_exc))
        mono_means.append(np.mean(h_m))
        share_2_1_means.append(np.mean(s_21))

        for k_off, arr, col in [
            (-width, h_exc, "#88CCEE"),
            (0.0, h_fav, "#0072B2"),
            (width, h_m, "#D55E00"),
        ]:
            jit = rng_jitter.uniform(-0.03, 0.03, size=len(arr))
            ax1.scatter(
                np.full(len(arr), idx_l + k_off) + jit,
                arr,
                color=col,
                s=18,
                edgecolor="black",
                linewidth=0.4,
                zorder=5,
            )

    ax1.bar(x_pos - width, exc_means, width=width, color="#88CCEE", alpha=0.85, label="Excluded Wood Rival")
    ax1.bar(x_pos, fav_means, width=width, color="#0072B2", alpha=0.85, label="Favored Wood Partner")
    ax1.bar(x_pos + width, mono_means, width=width, color="#D55E00", alpha=0.88, label="Stone Monopolist")
    ax1.axhline(26.0, color="#666666", ls="-.", lw=1.1, label="Autarky (26)")

    for idx_l, s21 in enumerate(share_2_1_means):
        top_y = max(fav_means[idx_l], exc_means[idx_l], mono_means[idx_l]) + 2.6
        ax1.text(
            idx_l,
            min(top_y, 53.0),
            f"2:1 share\n{100.0 * s21:.0f}%",
            ha="center",
            va="bottom",
            fontsize=7.8,
            color="#333333",
            fontweight="bold",
        )

    ax1.set_xticks(x_pos, [f"$\\lambda={l:.1f}$" for l in lams_3c])
    ax1.set_ylabel("Houses Built per Agent")
    ax1.set_ylim(0, 58)
    ax1.set_title("(b) $N=3$ Monopolist Extraction & Partner Exclusion")
    ax1.legend(loc="upper right", fontsize=7.4, frameon=True, framealpha=0.92)

    # Panel (c): Zero-Gain Comparative Advantage Control (kappa=0 vs kappa=1 at lambda=0)
    ax2 = axes[2]
    x_alg = np.arange(3)
    w_bar = 0.34
    k1_trades, k0_trades = [], []
    for idx_a, algo in enumerate(algos):
        sub_k1 = [
            r["eval_metrics"]["trade_freq"]
            for r in runs
            if r["spec"]["exp"] == "exp1"
            and r["spec"]["algo"] == algo
            and abs(r["spec"]["lam"]) < 1e-9
        ]
        sub_k0 = [
            r["eval_metrics"]["trade_freq"]
            for r in runs
            if r["spec"]["exp"] == "exp3a" and r["spec"]["algo"] == algo
        ]
        k1_trades.append(np.mean(sub_k1) if sub_k1 else 0.0)
        k0_trades.append(np.mean(sub_k0) if sub_k0 else 0.0)

        for off, arr, col in [(-w_bar / 2, sub_k1, "#0072B2"), (w_bar / 2, sub_k0, "#999999")]:
            jit = rng_jitter.uniform(-0.04, 0.04, size=len(arr))
            ax2.scatter(
                np.full(len(arr), idx_a + off) + jit,
                arr,
                color=col,
                s=20,
                edgecolor="black",
                linewidth=0.4,
                zorder=5,
            )

    ax2.bar(x_alg - w_bar / 2, k1_trades, width=w_bar, color="#0072B2", alpha=0.82, label="$\\kappa = 1$ (Comp. Adv.)")
    ax2.bar(x_alg + w_bar / 2, k0_trades, width=w_bar, color="#999999", alpha=0.85, label="$\\kappa = 0$ (Zero-Gain Ctrl)")
    rand_k0_tr = baselines["2p_open_k0"]["0.00"]["Random"]["trade_freq"]
    ax2.axhline(rand_k0_tr, color="#666666", ls=":", lw=1.1, label=f"Random $\\kappa=0$ ({rand_k0_tr:.1f})")
    ax2.set_xticks(x_alg, [ALGO_LABELS[a] for a in algos])
    ax2.set_ylabel("Completed Trades / Episode")
    ax2.set_ylim(-1.0, 44.0)
    ax2.set_title("(c) Comparative Advantage Control ($\\lambda = 0$)")
    ax2.legend(loc="upper right", fontsize=7.8, frameon=True, framealpha=0.92)

    fig.tight_layout()
    save_fig(fig, fig_dir, "fig4_multiagent_dynamics")


# ---------------------------------------------------------------------- #
# Figure 5: Unrestricted Free-Form Quantity Bargaining (204 Actions, Exp 4)
# ---------------------------------------------------------------------- #
def plot_fig5_unrestricted_bargaining(runs: list[dict], baselines: dict, fig_dir: Path) -> None:
    exp4 = [r for r in runs if r["spec"]["exp"] == "exp4"]
    if not exp4:
        return

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.1))
    rng_jitter = np.random.default_rng(5)
    lambdas = sorted(set(r["spec"]["lam"] for r in exp4))

    b_unr = baselines.get("2p_unrestricted_5_k1", {}).get("0.00", baselines["2p_open_k1"]["0.00"])
    aut_eff = b_unr["Autarky"]["efficiency"]
    rand_eff = b_unr["Random"]["efficiency"]

    # Panel (a): Efficiency vs lambda in 204-action free-form bargaining across 4 learners
    ax0 = axes[0]
    for algo, offset in [
        ("ppo_factored", -0.018),
        ("ppo", -0.006),
        ("reinforce", 0.006),
        ("dqn", 0.018),
    ]:
        color = ALGO_COLORS[algo]
        xs, meds, q25s, q75s, means = [], [], [], [], []
        for lam in lambdas:
            sub = [
                r["eval_metrics"]["efficiency"]
                for r in exp4
                if r["spec"]["algo"] == algo and abs(r["spec"]["lam"] - lam) < 1e-9
            ]
            if not sub:
                continue
            st = seed_stats(sub)
            xs.append(lam)
            meds.append(st["median"])
            q25s.append(st["q25"])
            q75s.append(st["q75"])
            means.append(st["mean"])
            jit = rng_jitter.uniform(-0.006, 0.006, size=len(sub))
            ax0.scatter(
                np.full(len(sub), lam + offset) + jit,
                sub,
                color=color,
                s=15,
                alpha=0.68,
                edgecolor="white",
                linewidth=0.35,
                zorder=4,
            )
        if xs:
            lbl = "Flat PPO" if algo == "ppo" else ALGO_LABELS[algo]
            ax0.plot(xs, meds, color=color, lw=2.1, marker="o", ms=3.8, label=lbl)
            ax0.plot(xs, means, color=color, lw=1.0, ls=":", alpha=0.8)
            ax0.fill_between(xs, q25s, q75s, color=color, alpha=0.14)

    ax0.axhline(1.0, color="#222222", ls="--", lw=1.1, label="Oracle 1:1 (1.00)")
    ax0.axhline(aut_eff, color="#666666", ls="-.", lw=1.1, label=f"Autarky ({aut_eff:.2f})")
    ax0.axhline(rand_eff, color="#999999", ls=":", lw=1.1, label=f"Masked Random ({rand_eff:.2f})")
    ax0.set_title("(a) Unrestricted Bargaining Efficiency vs. $\\lambda$")
    ax0.set_xlabel("Competitive Incentive $\\lambda$")
    ax0.set_ylabel("Market Efficiency (Houses / Oracle)")
    ax0.set_ylim(0.48, 1.05)
    ax0.legend(loc="lower left", fontsize=7.5, frameon=True, framealpha=0.92)

    # Panel (b): The Emergent Ricardian Price Funnel (log2(p) vs lambda)
    ax1 = axes[1]
    lam_grid = np.linspace(0.0, 1.0, 200)
    p_min_curve = (1.0 + 2.0 * lam_grid) / (2.0 + lam_grid)
    p_max_curve = (2.0 + lam_grid) / (1.0 + 2.0 * lam_grid)
    ax1.fill_between(
        lam_grid,
        np.log2(p_min_curve),
        np.log2(p_max_curve),
        color="#0072B2",
        alpha=0.12,
        label="Theoretical IR Cone",
    )
    ax1.plot(lam_grid, np.log2(p_max_curve), color="#D55E00", ls="--", lw=1.5, label="$p_{\\max}(\\lambda), p_{\\min}(\\lambda)$")
    ax1.plot(lam_grid, np.log2(p_min_curve), color="#D55E00", ls="--", lw=1.5)
    # For lam < 0, shade wider feasible region
    lam_neg = np.linspace(-1.0, 0.0, 50)
    ax1.fill_between(lam_neg, -2.5, 2.5, color="#0072B2", alpha=0.06)
    ax1.axhline(0.0, color="#222222", ls=":", lw=1.0, alpha=0.7)

    # Faint horizontal ticks for all 19 constructible discrete prices in {1..5}x{1..5}
    all_19_prices = sorted({r / g for g in range(1, 6) for r in range(1, 6)})
    for pv in all_19_prices:
        ax1.axhline(np.log2(pv), color="#BBBBBB", lw=0.4, ls="-", alpha=0.35, zorder=1)

    # Overlay emergent trade price bubbles across all 4 learners in their respective colors
    for algo_p, l_off in [("ppo_factored", -0.015), ("ppo", -0.005), ("reinforce", 0.005), ("dqn", 0.015)]:
        for lam in lambdas:
            sub = [
                r["eval_metrics"]
                for r in exp4
                if r["spec"]["algo"] == algo_p and abs(r["spec"]["lam"] - lam) < 1e-9
            ]
            if not sub:
                continue
            agg_vol: dict[float, float] = {}
            for m in sub:
                tf = float(m["trade_freq"])
                for p_str, share in m.get("exact_price_dist", {}).items():
                    pv = float(p_str)
                    agg_vol[pv] = agg_vol.get(pv, 0.0) + tf * float(share) / len(sub)

            for pv, vol_per_ep in agg_vol.items():
                if vol_per_ep < 0.15:
                    continue
                size = np.clip(vol_per_ep * 9.0, 14.0, 220.0)
                ax1.scatter(
                    [lam + l_off],
                    [np.log2(pv)],
                    s=size,
                    color=ALGO_COLORS[algo_p],
                    alpha=0.72,
                    edgecolor="#222222",
                    linewidth=0.5,
                    zorder=5,
                )

    ytick_prices = [0.25, 0.5, 2.0 / 3.0, 1.0, 1.5, 2.0, 4.0]
    ytick_labels = ["1:4 (0.25)", "1:2 (0.50)", "2:3 (0.67)", "1:1 (1.00)", "3:2 (1.50)", "2:1 (2.00)", "4:1 (4.00)"]
    ax1.set_yticks([np.log2(p) for p in ytick_prices], ytick_labels)
    ax1.set_ylim(-2.4, 2.4)
    ax1.set_xlim(-1.08, 1.08)
    ax1.set_title("(b) Emergent Price Funnel ($p = \\text{Stone}/\\text{Wood}$)")
    ax1.set_xlabel("Competitive Incentive $\\lambda$")
    ax1.set_ylabel("Emergent Price $p$ ($\\log_2$ scale)")
    ax1.legend(loc="upper right", fontsize=7.5, frameon=True, framealpha=0.92)

    # Panel (c): Sample-Efficiency Learning Curves at lambda = 0 in 204-Action Unrestricted Mode
    ax2 = axes[2]
    for algo in ("ppo_factored", "ppo", "reinforce", "dqn"):
        sub = [
            r for r in exp4
            if r["spec"]["algo"] == algo and abs(r["spec"]["lam"]) < 1e-9
        ]
        if not sub:
            continue
        steps = np.array([pt["step"] for pt in sub[0]["learning_curve"]], dtype=np.float64) / 1e3
        curves = np.array(
            [[pt["eval_efficiency"] for pt in r["learning_curve"]] for r in sub],
            dtype=np.float64,
        )
        med = np.median(curves, axis=0)
        q25 = np.percentile(curves, 25, axis=0)
        q75 = np.percentile(curves, 75, axis=0)
        lbl = "Flat PPO" if algo == "ppo" else ALGO_LABELS[algo]
        ax2.plot(steps, med, color=ALGO_COLORS[algo], lw=2.1, label=lbl)
        ax2.fill_between(steps, q25, q75, color=ALGO_COLORS[algo], alpha=0.15)

    ax2.axhline(1.0, color="#222222", ls="--", lw=1.1)
    ax2.axhline(aut_eff, color="#666666", ls="-.", lw=1.1)
    ax2.set_title("(c) Unrestricted Learning Curves ($\\lambda = 0$)")
    ax2.set_xlabel("Environment Steps ($\\times 10^3$)")
    ax2.set_ylabel("Market Efficiency")
    ax2.set_ylim(0.48, 1.05)
    ax2.legend(loc="lower right", fontsize=7.6, frameon=True, framealpha=0.92)

    fig.tight_layout()
    save_fig(fig, fig_dir, "fig5_unrestricted_bargaining")


# ---------------------------------------------------------------------- #
# Fig 6: Epistemic POMDP Bargaining, Supply Droughts & GRU Belief Probe
# ---------------------------------------------------------------------- #
def plot_fig6_pomdp_recurrent(
    runs: list[dict], baselines: dict, probe: dict | None, fig_dir: Path
) -> None:
    exp5 = [r for r in runs if str(r["spec"]["exp"]).startswith("exp5")]
    if not exp5:
        return

    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.35))
    rng_jit = np.random.default_rng(2026)

    # ---- Panel (a): Efficiency vs. Supply-Drought Rate p_shock (lambda = 0) ---- #
    ax0 = axes[0]
    exp5a = [r for r in exp5 if abs(r["spec"]["lam"]) < 1e-9]
    shocks = sorted(set(float(r["spec"].get("shock_prob", 0.0)) for r in exp5a))

    for arch in POMDP_ARCH_ORDER:
        col = POMDP_COLORS[arch]
        mk = POMDP_MARKERS[arch]
        xs, meds, q25s, q75s, means = [], [], [], [], []
        for ps in shocks:
            sub = [
                r["eval_metrics"]["efficiency"]
                for r in exp5a
                if r["spec"]["algo"] == arch
                and abs(float(r["spec"].get("shock_prob", 0.0)) - ps) < 1e-9
            ]
            if not sub:
                continue
            st = seed_stats(sub)
            xs.append(ps)
            meds.append(st["median"])
            q25s.append(st["q25"])
            q75s.append(st["q75"])
            means.append(st["mean"])
            jit = rng_jit.uniform(-0.008, 0.008, size=len(sub))
            ax0.scatter(
                np.full(len(sub), ps) + jit,
                sub,
                color=col,
                s=13,
                alpha=0.42,
                zorder=3,
                edgecolors="none",
            )
        if xs:
            ls = "--" if arch == "ppo_fullobs" else "-"
            ax0.plot(xs, meds, color=col, lw=2.1, ls=ls, marker=mk, ms=4.2, label=POMDP_LABELS[arch])
            ax0.fill_between(xs, q25s, q75s, color=col, alpha=0.14)

    pomdp_base = baselines.get("2p_pomdp_shocks", {})
    if pomdp_base and shocks:
        aut_xs, aut_ys = [], []
        for ps in shocks:
            k = f"{ps:.2f}"
            if k in pomdp_base:
                aut_xs.append(ps)
                aut_ys.append(float(pomdp_base[k]["Autarky"]["efficiency"]))
        if aut_xs:
            ax0.plot(aut_xs, aut_ys, color="#666666", ls="-.", lw=1.3, label="Autarky (No Trade)")
    ax0.axhline(1.0, color="#222222", ls=":", lw=1.2, label="Rigid 1:1 Specialization (1.00)")
    ax0.set_title("(a) POMDP Output vs. Supply-Drought Rate ($\\lambda = 0$)")
    ax0.set_xlabel("Supply-Drought Probability $p_{\\mathrm{shock}}$ ($L = 4$)")
    ax0.set_ylabel("Normalized Output (Houses / Rigid 1:1)")
    ax0.set_ylim(0.60, 1.11)

    # ---- Panel (b): Efficiency vs. Competitive Rivalry lambda (p_shock = 0.35) ---- #
    ax1 = axes[1]
    exp5_p35 = [r for r in exp5 if abs(float(r["spec"].get("shock_prob", 0.0)) - 0.35) < 1e-9]
    lams5 = sorted(set(float(r["spec"]["lam"]) for r in exp5_p35))

    for arch in POMDP_ARCH_ORDER:
        col = POMDP_COLORS[arch]
        mk = POMDP_MARKERS[arch]
        xs, meds, q25s, q75s = [], [], [], []
        for lam in lams5:
            sub = [
                r["eval_metrics"]["efficiency"]
                for r in exp5_p35
                if r["spec"]["algo"] == arch and abs(float(r["spec"]["lam"]) - lam) < 1e-9
            ]
            if not sub:
                continue
            st = seed_stats(sub)
            xs.append(lam)
            meds.append(st["median"])
            q25s.append(st["q25"])
            q75s.append(st["q75"])
            jit = rng_jit.uniform(-0.012, 0.012, size=len(sub))
            ax1.scatter(
                np.full(len(sub), lam) + jit,
                sub,
                color=col,
                s=13,
                alpha=0.42,
                zorder=3,
                edgecolors="none",
            )
        if xs:
            ls = "--" if arch == "ppo_fullobs" else "-"
            ax1.plot(xs, meds, color=col, lw=2.1, ls=ls, marker=mk, ms=4.2)
            ax1.fill_between(xs, q25s, q75s, color=col, alpha=0.14)

    aut_p35 = float(pomdp_base.get("0.35", {}).get("Autarky", {}).get("efficiency", 0.767))
    ax1.axhline(aut_p35, color="#666666", ls="-.", lw=1.3)
    ax1.axhline(1.0, color="#222222", ls=":", lw=1.2)
    ax1.set_title("(b) POMDP Output vs. Competition $\\lambda$ ($p_{\\mathrm{shock}} = 0.35$)")
    ax1.set_xlabel("Competitive Incentive $\\lambda$")
    ax1.set_ylabel("Normalized Output (Houses / Rigid 1:1)")
    ax1.set_ylim(0.70, 1.11)

    # ---- Panel (c): Mechanistic Hidden-State Linear Probe (t = 0..39) ---- #
    ax2 = axes[2]
    if probe and "architectures" in probe:
        t_axis = np.arange(40)
        for arch in ("ppo_gru", "ppo_stack3", "ppo_mlp"):
            if arch not in probe["architectures"]:
                continue
            pdata = probe["architectures"][arch]
            col = POMDP_COLORS[arch]
            # Silent zero-cue drought states (solid bold) + all states (faint dashed)
            sil_med = np.array(pdata["acc_silent_median_by_t"], dtype=np.float64)
            sil_q25 = np.array(pdata["acc_silent_q25_by_t"], dtype=np.float64)
            sil_q75 = np.array(pdata["acc_silent_q75_by_t"], dtype=np.float64)
            all_med = np.array(pdata["acc_all_median_by_t"], dtype=np.float64)

            ax2.plot(t_axis, sil_med, color=col, lw=2.2, label=f"{POMDP_LABELS[arch]} (silent)")
            ax2.fill_between(t_axis, sil_q25, sil_q75, color=col, alpha=0.14)
            ax2.plot(t_axis, all_med, color=col, lw=1.1, ls="--", alpha=0.75)

        ax2.axhline(0.50, color="#666666", ls=":", lw=1.2)
        # Compact linestyle legend inside Panel (c)
        from matplotlib.lines import Line2D
        style_handles = [
            Line2D([0], [0], color="#444444", lw=2.1, ls="-", label="Zero-cue states ($I=0$, no quote)"),
            Line2D([0], [0], color="#444444", lw=1.2, ls="--", label="All states"),
            Line2D([0], [0], color="#666666", lw=1.2, ls=":", label="Chance (0.50)"),
        ]
        ax2.legend(handles=style_handles, loc="lower right", fontsize=7.3, frameon=True, framealpha=0.92)
        ax2.set_title("(c) Hidden-State Latent Role Linear Probe")
        ax2.set_xlabel("Episode Step $t$")
        ax2.set_ylabel("Held-Out Latent Role Accuracy")
        ax2.set_ylim(0.38, 1.03)
    else:
        ax2.text(0.5, 0.5, "Run scripts/eval_pomdp_probe.py", ha="center", va="center")

    handles, labels = ax0.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=6,
        fontsize=8.0,
        frameon=True,
        framealpha=0.95,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.91))
    save_fig(fig, fig_dir, "fig6_pomdp_recurrent")


# ---------------------------------------------------------------------- #
# Supplement Figure S1: Open-Market Price Mix, Inequality, Endgame & Shared Ablation
# ---------------------------------------------------------------------- #
def plot_figS1_supplement(runs: list[dict], fig_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.4))
    exp1 = [r for r in runs if r["spec"]["exp"] == "exp1"]
    lambdas = sorted(set(r["spec"]["lam"] for r in exp1))

    ax = axes[0, 0]
    for algo in ("ppo", "reinforce", "dqn"):
        xs, means = [], []
        for lam in lambdas:
            sub = [
                r["eval_metrics"]["price_dist"]["1:1"]
                for r in exp1
                if r["spec"]["algo"] == algo
                and abs(r["spec"]["lam"] - lam) < 1e-9
                and r["eval_metrics"]["trade_freq"] > 0.5
            ]
            if sub:
                xs.append(lam)
                means.append(float(np.mean(sub)))
        if xs:
            ax.plot(xs, means, color=ALGO_COLORS[algo], lw=2.0, marker="o", ms=3.8, label=ALGO_LABELS[algo])
    ax.axvline(0.25, color="#D55E00", ls="--", lw=1.1, label="3:2 IR cutoff ($\\lambda^*=0.25$)")
    ax.set_title("(a) Open-Market 1:1 Share of Active Trades vs. $\\lambda$")
    ax.set_xlabel("Competitive Incentive $\\lambda$")
    ax.set_ylabel("Share of Completed Trades at 1:1")
    ax.set_ylim(-0.05, 1.08)
    ax.legend(loc="lower right")

    ax = axes[0, 1]
    for algo in ("ppo", "reinforce", "dqn"):
        xs, meds, q25s, q75s = [], [], [], []
        for lam in lambdas:
            sub = [
                r["eval_metrics"]["inequality"]
                for r in exp1
                if r["spec"]["algo"] == algo and abs(r["spec"]["lam"] - lam) < 1e-9
            ]
            if sub:
                st = seed_stats(sub)
                xs.append(lam)
                meds.append(st["median"])
                q25s.append(st["q25"])
                q75s.append(st["q75"])
        ax.plot(xs, meds, color=ALGO_COLORS[algo], lw=2.0, marker="o", ms=3.8, label=ALGO_LABELS[algo])
        ax.fill_between(xs, q25s, q75s, color=ALGO_COLORS[algo], alpha=0.15)
    ax.axvline(0.25, color="#D55E00", ls="--", lw=1.1)
    ax.set_title("(b) Outcome Inequality $|h_0 - h_1| / (h_0 + h_1)$ vs. $\\lambda$")
    ax.set_xlabel("Competitive Incentive $\\lambda$")
    ax.set_ylabel("Inequality Index")
    ax.set_ylim(-0.01, 0.26)
    ax.legend(loc="upper right")

    ax = axes[1, 0]
    ab_lams = [0.0, 0.40, 0.85]
    x_ab = np.arange(len(ab_lams))
    bar_w = 0.18
    configs = [
        ("ppo", False, "#0072B2", 1.0, "PPO (Ind)"),
        ("ppo", True, "#56B4E9", 0.9, "PPO (Shared)"),
        ("dqn", False, "#009E73", 1.0, "DQN (Ind)"),
        ("dqn", True, "#88CCAA", 0.9, "DQN (Shared)"),
    ]
    for k, (algo, shared, col, alpha, lbl) in enumerate(configs):
        exp_tag = "exp3b" if shared else "exp1"
        means = []
        errs = []
        for lam in ab_lams:
            sub = [
                r["eval_metrics"]["efficiency"]
                for r in runs
                if r["spec"]["exp"] == exp_tag
                and r["spec"]["algo"] == algo
                and abs(r["spec"]["lam"] - lam) < 1e-9
            ]
            means.append(float(np.mean(sub)) if sub else 0.0)
            errs.append(float(np.std(sub)) if sub else 0.0)
        offset = (k - 1.5) * bar_w
        ax.bar(x_ab + offset, means, width=bar_w, yerr=errs, capsize=2.5, color=col, alpha=alpha, label=lbl)
    ax.axhline(0.65, color="#666666", ls="-.", lw=1.1, label="Autarky (0.65)")
    ax.set_xticks(x_ab, [f"$\\lambda={l:.2f}$" for l in ab_lams])
    ax.set_ylabel("Market Efficiency")
    ax.set_ylim(0.45, 1.06)
    ax.set_title("(c) Exp 3b: Independent vs. Shared-Network Ablation")
    ax.legend(loc="lower left", ncol=2, fontsize=7.6)

    ax = axes[1, 1]
    mid_rates, end_rates = [], []
    for lam in lambdas:
        sub = [
            r["eval_metrics"]["endgame_trade_rate"]
            for r in exp1
            if r["spec"]["algo"] == "ppo" and abs(r["spec"]["lam"] - lam) < 1e-9
        ]
        mid_rates.append(float(np.mean([x["midgame_trades_per_step"] for x in sub])) if sub else 0.0)
        end_rates.append(float(np.mean([x["endgame_trades_per_step"] for x in sub])) if sub else 0.0)
    ax.plot(lambdas, mid_rates, color="#0072B2", lw=2.1, marker="o", ms=3.8, label="Midgame ($t \\in [1, 35]$)")
    ax.plot(lambdas, end_rates, color="#D55E00", lw=2.1, ls="--", marker="s", ms=3.8, label="Endgame ($t \\in [36, 39]$)")
    ax.set_title("(d) Horizon Effect: Midgame vs. Endgame Trade Rate (PPO)")
    ax.set_xlabel("Competitive Incentive $\\lambda$")
    ax.set_ylabel("Completed Trades per Step")
    ax.set_ylim(-0.05, 1.12)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92)

    fig.tight_layout()
    save_fig(fig, fig_dir, "figS1_supplement_diagnostics")


# ---------------------------------------------------------------------- #
# Quantitative Summary Tables (JSON + Supplement Markdown)
# ---------------------------------------------------------------------- #
def export_summary_tables(
    runs: list[dict],
    baselines: dict,
    crossplay: dict | None,
    probe: dict | None,
    results_dir: Path,
) -> None:
    lines = ["# CARL Supplement — Complete Audited Experimental Tables\n"]

    lines.append("## Table S1: Exp 1 — Open-Market Paradigm Sweep (17 $\\lambda$ Points, 5 Seeds/Cell, 1,000 Eval Eps/Seed)\n")
    lines.append(
        "| Algo | $\\lambda$ | Efficiency (Mean $\\pm$ SD) | Efficiency (Med [IQR]) | "
        "Spec. Idx | Trades/Ep | Accept Rate | 1:1 Share | Inequality |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")

    exp1 = [r for r in runs if r["spec"]["exp"] == "exp1"]
    lams1 = sorted(set(r["spec"]["lam"] for r in exp1))
    agg_json: dict = {
        "exp1": {},
        "exp2": {},
        "exp3a": {},
        "exp3b": {},
        "exp3c": {},
        "exp4": {},
        "exp5a": {},
        "exp5b": {},
        "exp5c": probe or {},
    }

    for algo in ("ppo", "reinforce", "dqn"):
        agg_json["exp1"][algo] = {}
        for lam in lams1:
            sub = [
                r["eval_metrics"]
                for r in exp1
                if r["spec"]["algo"] == algo and abs(r["spec"]["lam"] - lam) < 1e-9
            ]
            if not sub:
                continue
            eff_s = seed_stats([m["efficiency"] for m in sub])
            sp_s = seed_stats([m["specialization_idx"] for m in sub])
            tr_s = seed_stats([m["trade_freq"] for m in sub])
            ac_s = seed_stats([m["accept_rate"] for m in sub])
            p11_s = seed_stats([m["price_dist"]["1:1"] for m in sub])
            inq_s = seed_stats([m["inequality"] for m in sub])
            agg_json["exp1"][algo][f"{lam:.2f}"] = {
                "efficiency": eff_s,
                "specialization_idx": sp_s,
                "trade_freq": tr_s,
                "accept_rate": ac_s,
                "price_1_1_share": p11_s,
                "inequality": inq_s,
            }
            lines.append(
                f"| {ALGO_LABELS[algo]} | {lam:+.2f} | "
                f"{eff_s['mean']:.3f} $\\pm$ {eff_s['std']:.3f} | "
                f"{eff_s['median']:.3f} [{eff_s['iqr']:.3f}] | "
                f"{sp_s['mean']:.3f} | {tr_s['mean']:.2f} | {ac_s['mean']:.3f} | "
                f"{p11_s['mean']:.3f} | {inq_s['mean']:.3f} |"
            )

    lines.append("\n## Table S2: Exp 2 — Fixed-Contract Staircase Validation (15 $\\lambda$ Points, Independent PPO, 5 Seeds/Cell)\n")
    lines.append(
        "| Contract Mode | Theoretical $\\lambda^*$ | $\\lambda$ | Trades/Ep (Mean $\\pm$ SD) | "
        "Trades/Ep (Med [IQR]) | Efficiency (Mean $\\pm$ SD) | Spec. Idx | Accept Rate |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    exp2 = [r for r in runs if r["spec"]["exp"] == "exp2"]
    lams2 = sorted(set(r["spec"]["lam"] for r in exp2))
    cut_map = {"fixed_3_2": 0.25, "fixed_5_4": 0.50, "fixed_1_1": 1.00}
    for mode in ("fixed_3_2", "fixed_5_4", "fixed_1_1"):
        agg_json["exp2"][mode] = {}
        for lam in lams2:
            sub = [
                r["eval_metrics"]
                for r in exp2
                if r["spec"]["contract_mode"] == mode and abs(r["spec"]["lam"] - lam) < 1e-9
            ]
            if not sub:
                continue
            tr_s = seed_stats([m["trade_freq"] for m in sub])
            eff_s = seed_stats([m["efficiency"] for m in sub])
            sp_s = seed_stats([m["specialization_idx"] for m in sub])
            ac_s = seed_stats([m["accept_rate"] for m in sub])
            agg_json["exp2"][mode][f"{lam:.2f}"] = {
                "trade_freq": tr_s,
                "efficiency": eff_s,
                "specialization_idx": sp_s,
                "accept_rate": ac_s,
            }
            lines.append(
                f"| `{mode}` | {cut_map[mode]:.2f} | {lam:.2f} | "
                f"{tr_s['mean']:.2f} $\\pm$ {tr_s['std']:.2f} | "
                f"{tr_s['median']:.2f} [{tr_s['iqr']:.2f}] | "
                f"{eff_s['mean']:.3f} $\\pm$ {eff_s['std']:.3f} | "
                f"{sp_s['mean']:.3f} | {ac_s['mean']:.3f} |"
            )

    # Table S3-S5: Exp 3a, 3b, 3c
    lines.append("\n## Table S3: Exp 3a — Zero-Gain Comparative Advantage Control ($\\kappa=0, \\lambda=0$)\n")
    lines.append("| Algo | Efficiency (Mean $\\pm$ SD) | Houses/Agent | Trades/Ep (Mean $\\pm$ SD) | Accept Rate |")
    lines.append("|---|---:|---:|---:|---:|")
    for algo in ("ppo", "reinforce", "dqn"):
        sub = [
            r["eval_metrics"]
            for r in runs
            if r["spec"]["exp"] == "exp3a" and r["spec"]["algo"] == algo
        ]
        if not sub:
            continue
        eff_s = seed_stats([m["efficiency"] for m in sub])
        tr_s = seed_stats([m["trade_freq"] for m in sub])
        ac_s = seed_stats([m["accept_rate"] for m in sub])
        h_mean = np.mean([m["houses_per_agent"] for m in sub], axis=0)
        agg_json["exp3a"][algo] = {"efficiency": eff_s, "trade_freq": tr_s, "accept_rate": ac_s}
        lines.append(
            f"| {ALGO_LABELS[algo]} | {eff_s['mean']:.3f} $\\pm$ {eff_s['std']:.3f} | "
            f"[{h_mean[0]:.1f}, {h_mean[1]:.1f}] | {tr_s['mean']:.2f} $\\pm$ {tr_s['std']:.2f} | "
            f"{ac_s['mean']:.3f} |"
        )

    lines.append("\n## Table S4: Exp 3b — Shared-Network vs. Independent Learners Ablation\n")
    lines.append("| Algo | Architecture | $\\lambda$ | Efficiency (Mean $\\pm$ SD) | Efficiency (Med [IQR]) | Trades/Ep |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for algo in ("ppo", "dqn", "reinforce"):
        for lam in [0.0, 0.40, 0.85]:
            for shared in (False, True):
                exp_tag = "exp3b" if shared else "exp1"
                sub = [
                    r["eval_metrics"]
                    for r in runs
                    if r["spec"]["exp"] == exp_tag
                    and r["spec"]["algo"] == algo
                    and abs(r["spec"]["lam"] - lam) < 1e-9
                ]
                if not sub:
                    continue
                eff_s = seed_stats([m["efficiency"] for m in sub])
                tr_s = seed_stats([m["trade_freq"] for m in sub])
                arch = "Shared" if shared else "Independent"
                agg_json["exp3b"][f"{algo}_{arch}_{lam:.2f}"] = {"efficiency": eff_s, "trade_freq": tr_s}
                lines.append(
                    f"| {ALGO_LABELS[algo]} | {arch} | {lam:.2f} | "
                    f"{eff_s['mean']:.3f} $\\pm$ {eff_s['std']:.3f} | "
                    f"{eff_s['median']:.3f} [{eff_s['iqr']:.3f}] | {tr_s['mean']:.2f} |"
                )

    lines.append("\n## Table S5: Exp 3c — 3-Agent Monopolist Market ($N=3$: 2 Wood + 1 Stone Monopolist)\n")
    lines.append(
        "| $\\lambda$ | Efficiency | Excluded Wood Houses | Favored Wood Houses | Stone Monopolist Houses | "
        "Trades/Ep | 2:1 Share | Gini | Monopolist Win Prob |"
    )
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    exp3c = [r for r in runs if r["spec"]["exp"] == "exp3c"]
    for lam in sorted(set(r["spec"]["lam"] for r in exp3c)):
        sub = [r["eval_metrics"] for r in exp3c if abs(r["spec"]["lam"] - lam) < 1e-9]
        if not sub:
            continue
        eff_s = seed_stats([m["efficiency"] for m in sub])
        hexc = seed_stats([min(m["houses_per_agent"][0], m["houses_per_agent"][1]) for m in sub])
        hfav = seed_stats([max(m["houses_per_agent"][0], m["houses_per_agent"][1]) for m in sub])
        h2 = seed_stats([m["houses_per_agent"][2] for m in sub])
        tr_s = seed_stats([m["trade_freq"] for m in sub])
        s21 = seed_stats([m["price_dist"]["2:1"] for m in sub])
        gini = seed_stats([m["gini"] for m in sub])
        mwin = float(np.mean([m["win_prob"]["stone_spec"] for m in sub]))
        agg_json["exp3c"][f"{lam:.2f}"] = {
            "efficiency": eff_s,
            "excluded_wood_houses": hexc,
            "favored_wood_houses": hfav,
            "monopolist_houses": h2,
            "trade_freq": tr_s,
            "share_2_1": s21,
            "gini": gini,
            "monopolist_win_prob": mwin,
        }
        lines.append(
            f"| {lam:.2f} | {eff_s['mean']:.3f} $\\pm$ {eff_s['std']:.3f} | "
            f"{hexc['mean']:.1f} $\\pm$ {hexc['std']:.1f} | "
            f"{hfav['mean']:.1f} $\\pm$ {hfav['std']:.1f} | "
            f"{h2['mean']:.1f} $\\pm$ {h2['std']:.1f} | "
            f"{tr_s['mean']:.1f} | {s21['mean']:.3f} | {gini['mean']:.3f} | {mwin:.3f} |"
        )

    # Table S6: Exp 4 Unrestricted Free-Form Quantity Bargaining
    exp4 = [r for r in runs if r["spec"]["exp"] == "exp4"]
    if exp4:
        lines.append("\n## Table S6: Exp 4 — Unrestricted Free-Form Quantity Bargaining (`1..5 x 1..5`, 204 Actions)\n")
        lines.append(
            "| Algo | $\\lambda$ | Efficiency (Mean $\\pm$ SD) | Efficiency (Med [IQR]) | "
            "Spec. Idx | Trades/Ep | IR-Compliant % | Mean Price $p$ |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        lams4 = sorted(set(r["spec"]["lam"] for r in exp4))
        for algo in ("ppo_factored", "ppo", "reinforce", "dqn"):
            agg_json["exp4"][algo] = {}
            for lam in lams4:
                sub = [
                    r["eval_metrics"]
                    for r in exp4
                    if r["spec"]["algo"] == algo and abs(r["spec"]["lam"] - lam) < 1e-9
                ]
                if not sub:
                    continue
                eff_s = seed_stats([m["efficiency"] for m in sub])
                sp_s = seed_stats([m["specialization_idx"] for m in sub])
                tr_s = seed_stats([m["trade_freq"] for m in sub])
                ir_s = seed_stats([m.get("ir_compliant_share", 0.0) for m in sub])
                mp_s = seed_stats([m.get("mean_trade_price", 0.0) for m in sub])
                agg_json["exp4"][algo][f"{lam:.2f}"] = {
                    "efficiency": eff_s,
                    "specialization_idx": sp_s,
                    "trade_freq": tr_s,
                    "ir_compliant_share": ir_s,
                    "mean_trade_price": mp_s,
                }
                lbl = "Flat PPO (204)" if algo == "ppo" else ALGO_LABELS[algo]
                lines.append(
                    f"| {lbl} | {lam:+.2f} | "
                    f"{eff_s['mean']:.3f} $\\pm$ {eff_s['std']:.3f} | "
                    f"{eff_s['median']:.3f} [{eff_s['iqr']:.3f}] | "
                    f"{sp_s['mean']:.3f} | {tr_s['mean']:.2f} | "
                    f"{100.0 * ir_s['mean']:.1f}% | {mp_s['mean']:.3f} |"
                )

    # Table S7: Exp 5a/5b Epistemic POMDP & Supply-Drought Bargaining
    exp5 = [r for r in runs if str(r["spec"]["exp"]).startswith("exp5")]
    if exp5:
        lines.append("\n## Table S7: Exp 5a — Epistemic POMDP Supply-Drought Sweep ($\\lambda = 0.00, L = 4.0$)\n")
        lines.append(
            "| Architecture | $p_{\\mathrm{shock}}$ | Output / Rigid 1:1 (Mean $\\pm$ SD) | "
            "Output / Rigid 1:1 (Med [IQR]) | Spec. Idx | Trades/Ep |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|")
        exp5a = [r for r in exp5 if abs(float(r["spec"]["lam"])) < 1e-9]
        shocks5 = sorted(set(float(r["spec"].get("shock_prob", 0.0)) for r in exp5a))
        for arch in POMDP_ARCH_ORDER:
            agg_json["exp5a"][arch] = {}
            for ps in shocks5:
                sub = [
                    r["eval_metrics"]
                    for r in exp5a
                    if r["spec"]["algo"] == arch
                    and abs(float(r["spec"].get("shock_prob", 0.0)) - ps) < 1e-9
                ]
                if not sub:
                    continue
                eff_s = seed_stats([m["efficiency"] for m in sub])
                sp_s = seed_stats([m["specialization_idx"] for m in sub])
                tr_s = seed_stats([m["trade_freq"] for m in sub])
                agg_json["exp5a"][arch][f"{ps:.2f}"] = {
                    "efficiency": eff_s,
                    "specialization_idx": sp_s,
                    "trade_freq": tr_s,
                }
                lines.append(
                    f"| {POMDP_LABELS[arch]} | {ps:.2f} | "
                    f"{eff_s['mean']:.3f} $\\pm$ {eff_s['std']:.3f} | "
                    f"{eff_s['median']:.3f} [{eff_s['iqr']:.3f}] | "
                    f"{sp_s['mean']:.3f} | {tr_s['mean']:.2f} |"
                )

        lines.append("\n## Table S8: Exp 5b — Epistemic POMDP Competitive Rivalry Sweep ($p_{\\mathrm{shock}} = 0.35, L = 4.0$)\n")
        lines.append(
            "| Architecture | $\\lambda$ | Output / Rigid 1:1 (Mean $\\pm$ SD) | "
            "Output / Rigid 1:1 (Med [IQR]) | Spec. Idx | Trades/Ep |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|")
        exp5_p35 = [r for r in exp5 if abs(float(r["spec"].get("shock_prob", 0.0)) - 0.35) < 1e-9]
        lams5 = sorted(set(float(r["spec"]["lam"]) for r in exp5_p35))
        for arch in POMDP_ARCH_ORDER:
            agg_json["exp5b"][arch] = {}
            for lam in lams5:
                sub = [
                    r["eval_metrics"]
                    for r in exp5_p35
                    if r["spec"]["algo"] == arch and abs(float(r["spec"]["lam"]) - lam) < 1e-9
                ]
                if not sub:
                    continue
                eff_s = seed_stats([m["efficiency"] for m in sub])
                sp_s = seed_stats([m["specialization_idx"] for m in sub])
                tr_s = seed_stats([m["trade_freq"] for m in sub])
                agg_json["exp5b"][arch][f"{lam:.2f}"] = {
                    "efficiency": eff_s,
                    "specialization_idx": sp_s,
                    "trade_freq": tr_s,
                }
                lines.append(
                    f"| {POMDP_LABELS[arch]} | {lam:+.2f} | "
                    f"{eff_s['mean']:.3f} $\\pm$ {eff_s['std']:.3f} | "
                    f"{eff_s['median']:.3f} [{eff_s['iqr']:.3f}] | "
                    f"{sp_s['mean']:.3f} | {tr_s['mean']:.2f} |"
                )

    if probe and "architectures" in probe:
        lines.append("\n## Table S9: Exp 5c — Mechanistic Hidden-State Role Decoding Probe ($p_{\\mathrm{shock}} = 0.35, \\lambda = 0.00$)\n")
        lines.append(
            "| Architecture | $t = 0$ Accuracy | Post-Discovery All States ($t \\ge 2$) | "
            "Post-Discovery Silent Zero-Cue States ($t \\ge 2$) |"
        )
        lines.append("|---|---:|---:|---:|")
        for arch in ("ppo_gru", "ppo_stack3", "ppo_mlp"):
            if arch not in probe["architectures"]:
                continue
            pd = probe["architectures"][arch]
            lines.append(
                f"| {POMDP_LABELS[arch]} | {pd['t0_acc_mean']:.3f} | "
                f"{pd['post_all_mean']:.3f} $\\pm$ {pd['post_all_std']:.3f} | "
                f"{pd['post_silent_mean']:.3f} $\\pm$ {pd['post_silent_std']:.3f} |"
            )

    with open(results_dir / "aggregated_tables.json", "w") as f:
        json.dump(agg_json, f, indent=2)
    with open(results_dir / "supplement_tables.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Saved aggregated tables -> {results_dir / 'supplement_tables.md'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate CARL publication figures & tables.")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--fig-dir", type=Path, default=ROOT / "figures")
    args = parser.parse_args()

    set_pub_style()
    with open(args.results_dir / "exp0_baselines.json") as f:
        baselines = json.load(f)
    crossplay_path = args.results_dir / "exp3d_crossplay.json"
    crossplay = json.load(open(crossplay_path)) if crossplay_path.exists() else None
    probe_path = args.results_dir / "exp5c_pomdp_probe.json"
    probe = json.load(open(probe_path)) if probe_path.exists() else None
    runs = load_all_runs(args.results_dir)
    print(f"Loaded {len(runs)} completed RL run summaries.")

    plot_fig1_learning_curves(runs, baselines, args.fig_dir)
    plot_fig2_open_market(runs, baselines, args.fig_dir)
    plot_fig3_staircase(runs, baselines, args.fig_dir)
    plot_fig4_multiagent_dynamics(runs, crossplay, baselines, args.fig_dir)
    plot_fig5_unrestricted_bargaining(runs, baselines, args.fig_dir)
    plot_fig6_pomdp_recurrent(runs, baselines, probe, args.fig_dir)
    plot_figS1_supplement(runs, args.fig_dir)
    export_summary_tables(runs, baselines, crossplay, probe, args.results_dir)


if __name__ == "__main__":
    main()

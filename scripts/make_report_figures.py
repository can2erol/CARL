#!/usr/bin/env python3
"""Report figures for the v2 write-up (IML_Final_Project_v2/figs/).

Plain style: serif text to match the Times body font, no grid, no titles,
no dashed reference lines. Reference levels (autarky, oracle, lambda*) are
marked at the axis edge instead of with lines across the plot.

Data sources
  results/aggregated_tables.json   official seed-level stats (all lambda sweeps, exp5 POMDP + probe)
  results/exp3d_crossplay.json     official cross-play pairs
  results/exp0_baselines.json      scripted autarky levels under droughts
  --raw-dir (optional)             raw per-run logs for learning curves / clearing prices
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
import matplotlib.transforms as mtransforms
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carl.baselines import autarky_policy, make_random_policy, theoretical_ir_window  # noqa: E402
from carl.evaluate import evaluate_policies  # noqa: E402

TEXT_W = 5.5  # inches, \textwidth of cpsc_7770.sty

COLORS = {
    "ppo": "#2b5c8a",
    "reinforce": "#c8742c",
    "dqn": "#4f8a4b",
    "ppo_factored": "#7b4f9d",
}
LABELS = {
    "ppo": "PPO",
    "reinforce": "REINFORCE",
    "dqn": "Double DQN",
    "ppo_factored": "Factored PPO",
}
CONTRACT_COLORS = {"fixed_3_2": "#b03a2e", "fixed_5_4": "#7b4f9d", "fixed_1_1": "#2b5c8a"}
CONTRACT_LABELS = {"fixed_3_2": "3:2 only", "fixed_5_4": "5:4 only", "fixed_1_1": "1:1 only"}
CUTOFFS = {"fixed_3_2": 0.25, "fixed_5_4": 0.50, "fixed_1_1": 1.00}
EDGE_GRAY = "#555555"
POMDP_ARCHS = [
    ("ppo_fullobs", "Full-state MLP", "#333333"),
    ("ppo_gru", "GRU", "#2b5c8a"),
    ("ppo_stack3", r"MLP, $K=3$", "#c8742c"),
    ("ppo_mlp", r"MLP, $K=1$", "#4f8a4b"),
]


def set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8.5,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.5,
            "legend.frameon": False,
            "legend.handlelength": 1.6,
            "axes.grid": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "lines.linewidth": 1.3,
            "lines.markersize": 3.0,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def panel_label(ax: plt.Axes, letter: str) -> None:
    ax.set_title(f"({letter})", loc="left", fontsize=8.5, pad=3)


def edge_label(ax: plt.Axes, y: float, text: str) -> None:
    """Small tick + label just outside the right spine at data height y (no line across the plot)."""
    trans = mtransforms.blended_transform_factory(ax.transAxes, ax.transData)
    ax.plot([1.0, 1.025], [y, y], transform=trans, color=EDGE_GRAY, lw=0.7, clip_on=False)
    ax.text(1.035, y, text, transform=trans, fontsize=6.8, color=EDGE_GRAY, va="center", ha="left")


def x_marker(ax: plt.Axes, x: float, color: str) -> None:
    """Small triangle sitting on the x-axis at x (used for theoretical cutoffs)."""
    trans = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
    ax.plot([x], [0.0], marker="^", ms=4.5, color=color, transform=trans, clip_on=False, zorder=6)


def save(fig: plt.Figure, out_dir: Path, stem: str, preview_dir: Path | None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf")
    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview_dir / f"{stem}.png", dpi=220)
    plt.close(fig)
    print(f"saved {out_dir / (stem + '.pdf')}")


def sweep(cell_dict: dict, metric: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    lams = sorted(cell_dict, key=float)
    x = np.array([float(l) for l in lams])
    med = np.array([cell_dict[l][metric]["median"] for l in lams])
    lo = np.array([cell_dict[l][metric]["q25"] for l in lams])
    hi = np.array([cell_dict[l][metric]["q75"] for l in lams])
    return x, med, lo, hi


def line_band(ax: plt.Axes, x, med, lo, hi, color: str, label: str, marker: str = "o") -> None:
    ax.fill_between(x, lo, hi, color=color, alpha=0.11, lw=0)
    ax.plot(x, med, color=color, marker=marker, label=label)


def load_runs(runs_dir: Path) -> list[dict]:
    if not runs_dir.exists():
        return []
    out = []
    for p in sorted(runs_dir.glob("*/summary.json")):
        with open(p) as f:
            out.append(json.load(f))
    return out


def baseline_levels() -> dict[str, float]:
    aut = evaluate_policies(autarky_policy, n_episodes=200, kappa=1.0, lam=0.0, contract_mode="open")
    rnd = evaluate_policies(make_random_policy(seed=0), n_episodes=1000, kappa=1.0, lam=0.0, contract_mode="open")
    rnd_k0 = evaluate_policies(make_random_policy(seed=0), n_episodes=1000, kappa=0.0, lam=0.0, contract_mode="open")
    return {
        "autarky_eff": float(aut["efficiency"]),
        "autarky_spec": float(aut["specialization_idx"]),
        "random_eff": float(rnd["efficiency"]),
        "random_k0_trades": float(rnd_k0["trade_freq"]),
    }


# --------------------------------------------------------------------------- #
# Main-text figures
# --------------------------------------------------------------------------- #
def fig_open_market(agg: dict, base: dict, out: Path, prev: Path | None) -> None:
    """Efficiency and trades per episode vs lambda in the open 2-agent market (Exp 1)."""
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_W, 1.95))
    for algo in ("ppo", "reinforce", "dqn"):
        x, m, lo, hi = sweep(agg["exp1"][algo], "efficiency")
        line_band(axes[0], x, m, lo, hi, COLORS[algo], LABELS[algo])
        x, m, lo, hi = sweep(agg["exp1"][algo], "trade_freq")
        line_band(axes[1], x, m, lo, hi, COLORS[algo], LABELS[algo])

    ax = axes[0]
    ax.set_ylim(0.6, 1.03)
    ax.set_ylabel("Efficiency")
    edge_label(ax, 1.0, "max")
    edge_label(ax, base["autarky_eff"], "autarky")
    ax.legend(loc="lower left")

    ax = axes[1]
    ax.set_ylim(-1, 42)
    ax.set_yticks([0, 10, 20, 30, 40])
    ax.set_ylabel("Trades per episode")

    for a, letter in zip(axes, "ab"):
        a.set_xlabel(r"Competition $\lambda$")
        a.set_xlim(-1.05, 1.05)
        a.set_xticks([-1, -0.5, 0, 0.5, 1])
        panel_label(a, letter)
    fig.tight_layout(w_pad=2.2)
    save(fig, out, "fig_open_market", prev)


def fig_staircase(agg: dict, base: dict, out: Path, prev: Path | None) -> None:
    """Fixed single-price menus (Exp 2): trade collapses at each predicted lambda*."""
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_W, 1.95))
    for mode in ("fixed_3_2", "fixed_5_4", "fixed_1_1"):
        c = CONTRACT_COLORS[mode]
        x, m, lo, hi = sweep(agg["exp2"][mode], "trade_freq")
        line_band(axes[0], x, m, lo, hi, c, CONTRACT_LABELS[mode], marker="s")
        x, m, lo, hi = sweep(agg["exp2"][mode], "efficiency")
        line_band(axes[1], x, m, lo, hi, c, CONTRACT_LABELS[mode], marker="s")
        for a in axes:
            x_marker(a, CUTOFFS[mode], c)

    ax = axes[0]
    ax.set_ylim(-4, 42)
    ax.set_yticks([0, 10, 20, 30, 40])
    ax.set_ylabel("Trades per episode")
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.62))

    ax = axes[1]
    ax.set_ylim(0.6, 1.03)
    ax.set_ylabel("Efficiency")
    edge_label(ax, 1.0, "max")
    edge_label(ax, base["autarky_eff"], "autarky")

    for a, letter in zip(axes, "ab"):
        a.set_xlabel(r"Competition $\lambda$")
        a.set_xlim(-0.03, 1.03)
        a.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        panel_label(a, letter)
    fig.tight_layout(w_pad=2.2)
    save(fig, out, "fig_staircase", prev)


# --------------------------------------------------------------------------- #
# Appendix figures
# --------------------------------------------------------------------------- #
def _curves(runs: list[dict], exp: str, algo: str):
    sub = [r for r in runs if r["spec"]["exp"] == exp and r["spec"]["algo"] == algo and abs(r["spec"]["lam"]) < 1e-9]
    if not sub:
        return None
    steps = np.array([pt["step"] for pt in sub[0]["learning_curve"]]) / 1e3
    ys = np.array([[pt["eval_efficiency"] for pt in r["learning_curve"]] for r in sub])
    return steps, np.median(ys, 0), np.percentile(ys, 25, 0), np.percentile(ys, 75, 0), len(sub)


def fig_learning_curves(runs: list[dict], base: dict, out: Path, prev: Path | None) -> None:
    if not runs:
        print("skip fig_learning_curves (no re-run data)")
        return
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_W, 1.85), sharey=True)
    specs = [
        (axes[0], "exp1", ("ppo", "reinforce", "dqn")),
        (axes[1], "exp3b", ("ppo", "reinforce", "dqn")),
        (axes[2], "exp4", ("ppo_factored", "ppo", "reinforce", "dqn")),
    ]
    lowest = 1.0
    for ax, exp, algos in specs:
        for algo in algos:
            c = _curves(runs, exp, algo)
            if c is None:
                continue
            s, m, lo, hi, _ = c
            lowest = min(lowest, float(m.min()))
            lab = "Flat PPO" if (exp == "exp4" and algo == "ppo") else LABELS[algo]
            ax.fill_between(s, lo, hi, color=COLORS[algo], alpha=0.15, lw=0)
            ax.plot(s, m, color=COLORS[algo], label=lab, lw=1.2)
        ax.set_xlim(0, 500)
        ax.set_xticks([0, 250, 500])
        ax.set_xlabel(r"Env. steps ($\times 10^3$)")
    axes[0].set_ylabel("Efficiency")
    axes[0].set_ylim(min(0.45, np.floor((lowest - 0.02) * 20) / 20), 1.03)
    axes[0].legend(loc="lower right", handlelength=1.2)
    axes[2].legend(loc="lower right", handlelength=1.2)
    edge_label(axes[2], base["autarky_eff"], "autarky")
    for a, letter in zip(axes, "abc"):
        panel_label(a, letter)
    fig.tight_layout(w_pad=1.0)
    save(fig, out, "fig_learning_curves", prev)


def _price_volume(runs: list[dict], algo: str) -> dict[float, dict[float, float]]:
    """lambda -> {price: trades per episode at that price}, averaged over seeds (raw exp4 runs)."""
    out: dict[float, dict[float, float]] = {}
    sub = [r for r in runs if r["spec"]["exp"] == "exp4" and r["spec"]["algo"] == algo]
    for lam in sorted({r["spec"]["lam"] for r in sub}):
        cell = [r["eval_metrics"] for r in sub if abs(r["spec"]["lam"] - lam) < 1e-9]
        vol: dict[float, float] = {}
        for m in cell:
            for p_str, share in m.get("exact_price_dist", {}).items():
                vol[float(p_str)] = vol.get(float(p_str), 0.0) + m["trade_freq"] * share / len(cell)
        out[lam] = vol
    return out


def fig_unrestricted(agg: dict, runs: list[dict], base: dict, out: Path, prev: Path | None) -> None:
    """Exp 4: efficiency vs lambda (official); clearing prices vs IR window if raw runs cover the sweep."""
    algos = ("ppo_factored", "ppo", "reinforce", "dqn")
    n_lams_raw = len({r["spec"]["lam"] for r in runs if r["spec"]["exp"] == "exp4"})
    with_prices = n_lams_raw >= 5
    if with_prices:
        fig, axes = plt.subplots(1, 2, figsize=(TEXT_W, 2.0))
    else:
        fig, ax0 = plt.subplots(1, 1, figsize=(0.55 * TEXT_W, 2.0))
        axes = [ax0]

    ax = axes[0]
    for algo in algos:
        x, m, _, _ = sweep(agg["exp4"][algo], "efficiency")
        lab = "Flat PPO" if algo == "ppo" else LABELS[algo]
        ax.plot(x, m, color=COLORS[algo], marker="o", label=lab)
    ax.set_ylim(0.6, 1.03)
    ax.set_ylabel("Efficiency")
    ax.set_xlabel(r"Competition $\lambda$")
    ax.set_xlim(-1.05, 1.05)
    ax.set_xticks([-1, -0.5, 0, 0.5, 1])
    edge_label(ax, 1.0, "max")
    edge_label(ax, base["autarky_eff"], "autarky")
    ax.legend(loc="lower left")

    if with_prices:
        ax = axes[1]
        lg = np.linspace(0.0, 1.0, 200)
        pmin, pmax = np.array([theoretical_ir_window(1.0, l) for l in lg]).T
        ax.fill_between(lg, np.log2(pmin), np.log2(pmax), color="#999999", alpha=0.22, lw=0)
        ax.text(0.03, 0.80, "mutually profitable", fontsize=6.8, color=EDGE_GRAY)
        offsets = {"ppo_factored": -0.015, "ppo": -0.005, "reinforce": 0.005, "dqn": 0.015}
        for algo in algos:
            for lam, vol in _price_volume(runs, algo).items():
                if lam < 0:
                    continue
                for pv, v in vol.items():
                    if v < 0.25:
                        continue
                    ax.scatter([lam + offsets[algo]], [np.log2(pv)], s=np.clip(4.0 * v, 6, 120),
                               color=COLORS[algo], alpha=0.75, lw=0)
        ticks = [0.25, 0.5, 2 / 3, 1.0, 1.5, 2.0, 4.0]
        ax.set_yticks(np.log2(ticks), ["1/4", "1/2", "2/3", "1", "3/2", "2", "4"])
        ax.set_ylim(-2.2, 2.2)
        ax.set_xlim(-0.04, 1.04)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xlabel(r"Competition $\lambda$")
        ax.set_ylabel("Price (stone per wood)")
        for a, letter in zip(axes, "ab"):
            panel_label(a, letter)
        fig.tight_layout(w_pad=2.4)
    else:
        fig.tight_layout()
    save(fig, out, "fig_unrestricted", prev)


def fig_market_structure(agg: dict, crossplay: dict, base: dict, out: Path, prev: Path | None) -> None:
    """(a) N=3 monopoly houses per role, (b) kappa=0 control, (c) cross-play matrix."""
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_W, 1.95), gridspec_kw={"width_ratios": [1.15, 1.0, 1.05]})

    ax = axes[0]
    lams = sorted(agg["exp3c"], key=float)
    xpos = np.arange(len(lams))
    w = 0.26
    roles = [
        ("excluded_wood_houses", "Excluded wood", "#b9cde0"),
        ("favored_wood_houses", "Partner wood", "#2b5c8a"),
        ("monopolist_houses", "Stone monopolist", "#b03a2e"),
    ]
    for k, (key, lab, col) in enumerate(roles):
        means = [agg["exp3c"][l][key]["mean"] for l in lams]
        sds = [agg["exp3c"][l][key]["std"] for l in lams]
        ax.bar(xpos + (k - 1) * w, means, width=w, color=col, yerr=sds, capsize=1.5,
               error_kw={"elinewidth": 0.6, "capthick": 0.6}, label=lab)
    ax.set_xticks(xpos, [f"{float(l):.1f}" for l in lams])
    ax.set_xlabel(r"Competition $\lambda$")
    ax.set_ylabel("Houses per agent")
    ax.set_ylim(0, 66)
    ax.set_yticks([0, 20, 40, 60])
    edge_label(ax, 26.0, "autarky")
    ax.legend(loc="upper left", ncol=1, fontsize=6.6, handlelength=1.0, borderaxespad=0.1)

    ax = axes[1]
    algos = ("ppo", "reinforce", "dqn")
    xa = np.arange(3)
    k1 = [agg["exp1"][a]["0.00"]["trade_freq"]["mean"] for a in algos]
    k1s = [agg["exp1"][a]["0.00"]["trade_freq"]["std"] for a in algos]
    k0 = [agg["exp3a"][a]["trade_freq"]["mean"] for a in algos]
    k0s = [agg["exp3a"][a]["trade_freq"]["std"] for a in algos]
    ekw = {"elinewidth": 0.6, "capthick": 0.6}
    ax.bar(xa - 0.18, k1, 0.34, yerr=k1s, capsize=1.5, color="#2b5c8a", error_kw=ekw, label=r"$\kappa=1$")
    ax.bar(xa + 0.18, k0, 0.34, yerr=k0s, capsize=1.5, color="#b5b5b5", error_kw=ekw, label=r"$\kappa=0$")
    ax.set_xticks(xa, ["PPO", "REINF.", "DQN"])
    ax.set_ylabel("Trades per episode")
    ax.set_ylim(0, 44)
    ax.legend(loc="upper right", handlelength=1.0)

    ax = axes[2]
    src = crossplay["matrix_stranger_pairs"]  # pairs from the same training run excluded
    mat = np.array([[src[aw][as_]["efficiency"]["mean"] for as_ in algos] for aw in algos])
    ax.imshow(mat, cmap="Blues", vmin=0.5, vmax=1.05)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=7.2,
                    color="white" if mat[i, j] > 0.80 else "black")
    ax.set_xticks(range(3), ["PPO", "REINF.", "DQN"])
    ax.set_yticks(range(3), ["PPO", "REINF.", "DQN"])
    ax.set_xlabel("Stone agent")
    ax.set_ylabel("Wood agent")
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)

    for a, letter in zip(axes, "abc"):
        panel_label(a, letter)
    fig.tight_layout(w_pad=1.6)
    save(fig, out, "fig_market_structure", prev)


def fig_price_mix(agg: dict, out: Path, prev: Path | None) -> None:
    """Exp 1 diagnostics: share of 1:1 trades and house inequality vs lambda."""
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_W, 1.9))
    for algo in ("ppo", "reinforce", "dqn"):
        x, m, _, _ = sweep(agg["exp1"][algo], "price_1_1_share")
        axes[0].plot(x, m, color=COLORS[algo], marker="o", label=LABELS[algo])
        x, m, _, _ = sweep(agg["exp1"][algo], "inequality")
        axes[1].plot(x, m, color=COLORS[algo], marker="o", label=LABELS[algo])
    axes[0].set_ylabel("Share of trades at 1:1")
    axes[0].set_ylim(-0.03, 1.05)
    axes[1].set_ylabel(r"Inequality $|h_0-h_1|/(h_0+h_1)$")
    axes[1].set_ylim(-0.005, 0.22)
    axes[1].legend(loc="upper right", bbox_to_anchor=(1.0, 0.9), handlelength=1.1)
    for a, letter in zip(axes, "ab"):
        a.set_xlabel(r"Competition $\lambda$")
        a.set_xlim(-1.05, 1.05)
        a.set_xticks([-1, -0.5, 0, 0.5, 1])
        x_marker(a, 0.25, CONTRACT_COLORS["fixed_3_2"])
        panel_label(a, letter)
    fig.tight_layout(w_pad=2.2)
    save(fig, out, "fig_price_mix", prev)


def fig_pomdp(agg: dict, base0: dict, out: Path, prev: Path | None) -> None:
    """Exp 5: (a) output vs drought rate, (b) output vs lambda, (c, d) role-probe accuracy over the episode."""
    fig, axes = plt.subplots(2, 2, figsize=(TEXT_W, 3.1))
    (ax_a, ax_b), (ax_c, ax_d) = axes

    for key, lab, col in POMDP_ARCHS:
        x, m, lo, hi = sweep(agg["exp5a"][key], "efficiency")
        line_band(ax_a, x, m, lo, hi, col, lab)
        x, m, lo, hi = sweep(agg["exp5b"][key], "efficiency")
        line_band(ax_b, x, m, lo, hi, col, lab)

    shocks = sorted(base0["2p_pomdp_shocks"], key=float)
    aut = [base0["2p_pomdp_shocks"][s]["Autarky"]["efficiency"] for s in shocks]
    ax_a.plot([float(s) for s in shocks], aut, color="#9a9a9a", lw=1.0)
    ax_a.text(0.32, 0.745, "autarky", color=EDGE_GRAY, fontsize=6.8, ha="center", va="top")
    ax_a.set_xlabel(r"Drought probability $p_{\mathrm{shock}}$")
    ax_a.set_ylabel("Output vs. rigid 1:1")
    ax_a.set_ylim(0.6, 1.08)

    ax_b.set_xlabel(r"Competition $\lambda$ ($p_{\mathrm{shock}}=0.35$)")
    ax_b.set_ylabel("Output vs. rigid 1:1")
    ax_b.set_ylim(0.6, 1.08)
    ax_b.set_xticks([-0.5, 0, 0.5, 1])
    edge_label(ax_b, base0["2p_pomdp_shocks"]["0.35"]["Autarky"]["efficiency"], "autarky")
    handles, labels = ax_b.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), handlelength=1.4)

    probe = agg["exp5c"]["architectures"]
    for ax, kind, ylab in [(ax_c, "silent", "Probe accuracy, zero-cue"), (ax_d, "all", "Probe accuracy, all states")]:
        for key, lab, col in POMDP_ARCHS[1:]:
            p = probe[key]
            t = np.arange(len(p[f"acc_{kind}_median_by_t"]))
            line_band(ax, t, p[f"acc_{kind}_median_by_t"], p[f"acc_{kind}_q25_by_t"], p[f"acc_{kind}_q75_by_t"],
                      col, lab, marker="")
        ax.set_xlabel("Step $t$")
        ax.set_ylabel(ylab)
        ax.set_xlim(0, 39)
        ax.set_ylim(0.4, 1.0)
        edge_label(ax, 0.5, "chance")

    for a, letter in zip([ax_a, ax_b, ax_c, ax_d], "abcd"):
        panel_label(a, letter)
    fig.tight_layout(w_pad=2.6, h_pad=1.0, rect=(0, 0, 1, 0.95))
    save(fig, out, "fig_pomdp", prev)


# --------------------------------------------------------------------------- #
# LaTeX tables (numbers copied programmatically from aggregated_tables.json)
# --------------------------------------------------------------------------- #
def _f(x: float, nd: int = 2) -> str:
    return f"{x:.{nd}f}"


def _write(out_dir: Path, name: str, body: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / name).write_text("% generated by scripts/make_report_figures.py -- do not edit by hand\n" + body)
    print(f"saved {out_dir / name}")


def write_tables(agg: dict, out_dir: Path) -> None:
    algos3 = ("ppo", "reinforce", "dqn")

    # Open market (Exp 1): medians over 5 seeds at selected lambdas
    lams = ["-0.50", "0.00", "0.25", "0.60", "0.85", "0.95", "1.00"]
    head = " & ".join(f"${float(l):g}$" for l in lams)
    rows = []
    for block, metric, nd in [("Efficiency", "efficiency", 2), ("Trades / episode", "trade_freq", 1), ("Inequality", "inequality", 2)]:
        rows.append(rf"\multicolumn{{{len(lams) + 1}}}{{@{{}}l}}{{\emph{{{block}}}}} \\")
        for a in algos3:
            vals = " & ".join(_f(agg["exp1"][a][l][metric]["median"], nd) for l in lams)
            rows.append(f"{LABELS[a]} & {vals} \\\\")
        rows.append(r"\addlinespace")
    rows.pop()
    _write(out_dir, "tab_open_market.tex",
           rf"""\begin{{tabular}}{{@{{}}l{'c' * len(lams)}@{{}}}}
\toprule
$\lambda$ & {head} \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
""")

    # Fixed contracts (Exp 2): predicted cutoff vs observed collapse interval
    rows = []
    for mode, prices in [("fixed_3_2", r"$2/3,\ 3/2$"), ("fixed_5_4", r"$4/5,\ 5/4$"), ("fixed_1_1", r"$1$")]:
        cells = agg["exp2"][mode]
        ls = sorted(cells, key=float)
        t0 = cells["0.00"]["trade_freq"]["median"]
        last_half = max(float(l) for l in ls if cells[l]["trade_freq"]["median"] >= 0.5 * t0)
        first_tenth = min(float(l) for l in ls if cells[l]["trade_freq"]["median"] <= 0.1 * t0 and float(l) > last_half)
        rows.append(
            f"{CONTRACT_LABELS[mode]} & {prices} & {_f(t0, 1)} & {_f(CUTOFFS[mode])} & "
            f"$({_f(last_half)},\\ {_f(first_tenth)}]$ \\\\"
        )
    _write(out_dir, "tab_staircase.tex",
           rf"""\begin{{tabular}}{{@{{}}llccc@{{}}}}
\toprule
Menu & Price $p$ & Trades at $\lambda{{=}}0$ & Predicted $\lambda^*$ & Observed collapse \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
""")

    # Shared vs independent (Exp 3b): mean +- sd efficiency
    lams_b = ["0.00", "0.40", "0.85"]
    rows = []
    for a in algos3:
        for arch in ("Independent", "Shared"):
            cells = []
            for l in lams_b:
                if arch == "Independent":
                    st = agg["exp1"][a][l]["efficiency"]
                else:
                    e = agg["exp3b"].get(f"{a}_Shared_{l}")
                    st = e["efficiency"] if e else None
                cells.append(f"{_f(st['mean'])} $\\pm$ {_f(st['std'])}" if st else "--")
            rows.append(f"{LABELS[a]} & {arch.lower()} & {' & '.join(cells)} \\\\")
    _write(out_dir, "tab_shared.tex",
           rf"""\begin{{tabular}}{{@{{}}llccc@{{}}}}
\toprule
Algorithm & Network & $\lambda=0$ & $\lambda=0.4$ & $\lambda=0.85$ \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
""")

    # Three-agent market (Exp 3c)
    rows = []
    for l in sorted(agg["exp3c"], key=float):
        c = agg["exp3c"][l]
        hs = " & ".join(f"{_f(c[k]['mean'], 1)} $\\pm$ {_f(c[k]['std'], 1)}"
                        for k in ("excluded_wood_houses", "favored_wood_houses", "monopolist_houses"))
        rows.append(f"${float(l):g}$ & {hs} & {_f(c['efficiency']['mean'])} & {100 * c['share_2_1']['mean']:.0f}\\% \\\\")
    _write(out_dir, "tab_three_agent.tex",
           rf"""\begin{{tabular}}{{@{{}}lccccc@{{}}}}
\toprule
$\lambda$ & Excluded wood & Partner wood & Stone monopolist & Efficiency & 2:1 trades \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
""")

    # Zero-gain control (Exp 3a, kappa = 0)
    rows = []
    for a in algos3:
        c = agg["exp3a"][a]
        rows.append(f"{LABELS[a]} & {_f(c['efficiency']['mean'], 3)} & {_f(c['trade_freq']['mean'], 1)} $\\pm$ {_f(c['trade_freq']['std'], 1)} \\\\")
    _write(out_dir, "tab_kappa0.tex",
           rf"""\begin{{tabular}}{{@{{}}lcc@{{}}}}
\toprule
Algorithm & Efficiency & Trades / episode \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
""")

    # Unrestricted bargaining (Exp 4)
    lams_u = ["-1.00", "0.00", "0.25", "0.50", "0.65", "0.80", "0.90", "1.00"]
    head = " & ".join(f"${float(l):g}$" for l in lams_u)
    algos4 = ("ppo_factored", "ppo", "reinforce", "dqn")
    rows = [rf"\multicolumn{{{len(lams_u) + 1}}}{{@{{}}l}}{{\emph{{Efficiency (median)}}}} \\"]
    for a in algos4:
        lab = "Flat PPO" if a == "ppo" else LABELS[a]
        rows.append(f"{lab} & " + " & ".join(_f(agg["exp4"][a][l]["efficiency"]["median"]) for l in lams_u) + " \\\\")
    rows.append(r"\addlinespace")
    rows.append(rf"\multicolumn{{{len(lams_u) + 1}}}{{@{{}}l}}{{\emph{{Trades inside the profitable price window (\%, mean)}}}} \\")
    for a in algos4:
        lab = "Flat PPO" if a == "ppo" else LABELS[a]
        cells = []
        for l in lams_u:
            c = agg["exp4"][a][l]
            cells.append("--" if c["trade_freq"]["mean"] < 1.0 else f"{100 * c['ir_compliant_share']['mean']:.0f}")
        rows.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    _write(out_dir, "tab_unrestricted.tex",
           rf"""\begin{{tabular}}{{@{{}}l{'c' * len(lams_u)}@{{}}}}
\toprule
$\lambda$ & {head} \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
""")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agg", type=Path, default=ROOT / "results" / "aggregated_tables.json")
    ap.add_argument("--raw-dir", type=Path, default=None,
                    help="optional dir with runs/*/summary.json (e.g. the original cluster results/). "
                         "Enables the learning-curve and price figures.")
    ap.add_argument("--out", type=Path, default=ROOT / "IML_Final_Project_v2" / "figs")
    ap.add_argument("--preview", type=Path, default=None, help="optional dir for PNG previews")
    args = ap.parse_args()

    set_style()
    with open(args.agg) as f:
        agg = json.load(f)
    base = baseline_levels()
    print("baselines:", {k: round(v, 3) for k, v in base.items()})

    with open(args.agg.parent / "exp3d_crossplay.json") as f:
        crossplay = json.load(f)
    with open(args.agg.parent / "exp0_baselines.json") as f:
        base0 = json.load(f)
    runs = load_runs(args.raw_dir / "runs") if args.raw_dir is not None else []

    fig_open_market(agg, base, args.out, args.preview)
    fig_staircase(agg, base, args.out, args.preview)
    if runs:
        fig_learning_curves(runs, base, args.out, args.preview)
        fig_unrestricted(agg, runs, base, args.out, args.preview)
    fig_market_structure(agg, crossplay, base, args.out, args.preview)
    fig_price_mix(agg, args.out, args.preview)
    fig_pomdp(agg, base0, args.out, args.preview)
    write_tables(agg, args.out.parent / "tables")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Exp 3d: Cross-Play Compatibility Matrix Evaluator at lambda = 0.0.

Evaluates all ordered pairs (Wood Specialist = Algo A, Stone Specialist = Algo B) across
frozen Independent checkpoints trained at lambda = 0.0 (kappa = 1.0, open market).
Reports both co-adapted self-play (s_A == s_B) and stranger cross-seed / cross-algo play.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carl.algos.dqn import load_dqn_agent_policy
from carl.algos.networks import configure_cpu_threads
from carl.algos.ppo import load_ppo_agent_policy
from carl.algos.reinforce import load_reinforce_agent_policy
from carl.evaluate import evaluate_policies

ALGOS = ("ppo", "reinforce", "dqn")


def _load_policy(ckpt: dict, agent_idx: int, rng: np.random.Generator):
    algo = ckpt["algo"]
    if algo == "ppo":
        return load_ppo_agent_policy(ckpt, agent_idx, rng)
    if algo == "reinforce":
        return load_reinforce_agent_policy(ckpt, agent_idx, rng)
    if algo == "dqn":
        return load_dqn_agent_policy(ckpt, agent_idx, rng)
    raise ValueError(f"Unknown algo: {algo}")


def _eval_pair_worker(args: tuple[str, int, str, str, int, str, int]) -> dict:
    configure_cpu_threads()
    algo_w, seed_w, path_w, algo_s, seed_s, path_s, n_episodes = args
    ckpt_w = torch.load(path_w, map_location="cpu", weights_only=False)
    ckpt_s = torch.load(path_s, map_location="cpu", weights_only=False)
    rng = np.random.default_rng(200_000 + seed_w * 100 + seed_s * 10)
    pol_w = _load_policy(ckpt_w, 0, rng)
    pol_s = _load_policy(ckpt_s, 1, rng)

    metrics = evaluate_policies(
        policies=[pol_w, pol_s],
        n_episodes=n_episodes,
        eval_seed_base=300_000,
        n_agents=2,
        T=40,
        kappa=1.0,
        lam=0.0,
        contract_mode="open",
        randomize_roles=False,
    )
    return {
        "wood_algo": algo_w,
        "wood_seed": seed_w,
        "stone_algo": algo_s,
        "stone_seed": seed_s,
        "same_seed": (algo_w == algo_s and seed_w == seed_s),
        "efficiency": metrics["efficiency"],
        "total_houses": metrics["total_houses"],
        "houses_per_agent": metrics["houses_per_agent"],
        "specialization_idx": metrics["specialization_idx"],
        "trade_freq": metrics["trade_freq"],
        "accept_rate": metrics["accept_rate"],
        "inequality": metrics["inequality"],
        "price_dist": metrics["price_dist"],
    }


def run_crossplay(
    results_dir: Path,
    seeds: list[int] | None = None,
    n_episodes: int = 500,
    workers: int = 8,
) -> dict:
    if seeds is None:
        seeds = [0, 1, 2, 3, 4]

    ckpt_paths: dict[tuple[str, int], Path] = {}
    for algo in ALGOS:
        for s in seeds:
            run_id = f"exp1_{algo}_n2_open_k1.0_l0.00_ind_s{s}"
            p = results_dir / "runs" / run_id / "checkpoint.pt"
            if not p.exists():
                raise FileNotFoundError(f"Missing Exp 1 checkpoint for cross-play: {p}")
            ckpt_paths[(algo, s)] = p

    jobs = []
    for algo_w in ALGOS:
        for seed_w in seeds:
            for algo_s in ALGOS:
                for seed_s in seeds:
                    jobs.append(
                        (
                            algo_w,
                            seed_w,
                            str(ckpt_paths[(algo_w, seed_w)]),
                            algo_s,
                            seed_s,
                            str(ckpt_paths[(algo_s, seed_s)]),
                            n_episodes,
                        )
                    )

    t0 = time.perf_counter()
    if workers > 1:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=workers) as pool:
            pair_results = list(pool.map(_eval_pair_worker, jobs))
    else:
        pair_results = [_eval_pair_worker(j) for j in jobs]

    # Aggregate 3x3 cross-play matrix (cross-seed / cross-algo stranger pairs + co-adapted diagonal)
    matrix_all: dict[str, dict[str, dict]] = {a: {} for a in ALGOS}
    matrix_stranger: dict[str, dict[str, dict]] = {a: {} for a in ALGOS}
    coadapted_diag: dict[str, dict] = {}

    def _agg(items: list[dict], key: str) -> dict[str, float]:
        vals = np.array([x[key] for x in items], dtype=np.float64)
        q25, q50, q75 = np.percentile(vals, [25, 50, 75])
        return {
            "mean": float(vals.mean()),
            "std": float(vals.std()),
            "median": float(q50),
            "iqr": float(q75 - q25),
            "n_pairs": int(len(vals)),
        }

    for aw in ALGOS:
        same_items = [
            r for r in pair_results if r["wood_algo"] == aw and r["stone_algo"] == aw and r["same_seed"]
        ]
        coadapted_diag[aw] = {
            "efficiency": _agg(same_items, "efficiency"),
            "trade_freq": _agg(same_items, "trade_freq"),
            "accept_rate": _agg(same_items, "accept_rate"),
            "specialization_idx": _agg(same_items, "specialization_idx"),
        }
        for as_ in ALGOS:
            all_items = [
                r for r in pair_results if r["wood_algo"] == aw and r["stone_algo"] == as_
            ]
            stranger_items = [r for r in all_items if not r["same_seed"]]
            matrix_all[aw][as_] = {
                "efficiency": _agg(all_items, "efficiency"),
                "trade_freq": _agg(all_items, "trade_freq"),
                "accept_rate": _agg(all_items, "accept_rate"),
            }
            use_items = stranger_items if stranger_items else all_items
            matrix_stranger[aw][as_] = {
                "efficiency": _agg(use_items, "efficiency"),
                "trade_freq": _agg(use_items, "trade_freq"),
                "accept_rate": _agg(use_items, "accept_rate"),
            }

    out = {
        "n_episodes_per_pair": n_episodes,
        "seeds": seeds,
        "elapsed_sec": time.perf_counter() - t0,
        "coadapted_self_play": coadapted_diag,
        "matrix_all_pairs": matrix_all,
        "matrix_stranger_pairs": matrix_stranger,
        "pairs": pair_results,
    }
    out_path = results_dir / "exp3d_crossplay.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[Exp 3d] Saved cross-play matrix ({len(pair_results)} pairs) -> {out_path}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Exp 3d cross-play compatibility matrix.")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run_crossplay(args.results_dir, n_episodes=args.episodes, workers=args.workers)


if __name__ == "__main__":
    main()

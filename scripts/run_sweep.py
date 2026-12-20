#!/usr/bin/env python3
"""Audited Experimental Matrix Runner (Multiprocessing & SLURM --task-id Array Compatible).

Covers the full CARL experimental suite (with high-resolution lambda sweeps & Exp 4 free bargaining):
  - Exp 0:  Scripted baselines (Random, Autarky, Oracle_1_1) across all modes & settings
  - Exp 1:  Open-Market Paradigm Sweep (PPO, REINFORCE, DQN x 17 lambdas x 5 seeds = 255 runs)
  - Exp 2:  Fixed-Contract Staircase (fixed_3_2, fixed_5_4, fixed_1_1 x 15 lambdas x 5 seeds = 225 runs)
  - Exp 3a: Zero-Gain Control (kappa=0, lambda=0 x 3 algos x 5 seeds = 15 runs)
  - Exp 3b: Shared vs Independent Ablation (35 runs)
  - Exp 3c: 3-Agent Monopolist Market (N=3, Independent PPO x 3 lambdas x 5 seeds = 15 runs)
  - Exp 4:  Unrestricted Free-Form Quantity Bargaining (give_amt, req_amt in 1..5 -> 204 actions,
            raw numerical offer obs; Factored-PPO, Flat-PPO, REINFORCE, DQN x 11 lambdas x 5 seeds = 220 runs)
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carl.algos.dqn import evaluate_dqn_checkpoint, train_dqn
from carl.algos.networks import configure_cpu_threads
from carl.algos.ppo import evaluate_ppo_checkpoint, train_ppo
from carl.algos.reinforce import evaluate_reinforce_checkpoint, train_reinforce
from carl.baselines import autarky_policy, make_random_policy, oracle_1_1_policy
from carl.evaluate import evaluate_policies

EXP1_LAMBDAS = [
    -1.00, -0.75, -0.50, -0.25, 0.00,
    0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.75, 0.85, 0.95, 1.00,
]
EXP2_LAMBDAS = [
    0.00, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.45, 0.50, 0.60, 0.75, 0.85, 0.90, 0.95, 1.00,
]
EXP3B_LAMBDAS = [0.0, 0.40, 0.85]
EXP3C_LAMBDAS = [0.0, 0.5, 1.0]
EXP4_LAMBDAS = [-1.00, -0.50, 0.00, 0.15, 0.25, 0.35, 0.50, 0.65, 0.80, 0.90, 1.00]
EXP5A_SHOCKS = [0.00, 0.15, 0.25, 0.35, 0.45, 0.60]
EXP5B_LAMBDAS_NONZERO = [-0.50, 0.25, 0.50, 0.75, 0.90, 1.00]  # (0.00 at p=0.35 is in exp5a)
EXP5_ARCHS: list[tuple[str, bool, bool, int]] = [
    # (algo_name, partial_obs, recurrent, history_k)
    ("ppo_fullobs", False, False, 1),
    ("ppo_gru", True, True, 1),
    ("ppo_stack3", True, False, 3),
    ("ppo_mlp", True, False, 1),
]
DEFAULT_SEEDS = [0, 1, 2, 3, 4]


@dataclass(frozen=True)
class RunSpec:
    task_id: int
    exp: str
    algo: str  # "ppo", "ppo_factored", "ppo_fullobs", "ppo_gru", "ppo_stack3", "ppo_mlp", "reinforce", "dqn"
    n_agents: int
    contract_mode: str
    kappa: float
    lam: float
    shared_network: bool
    seed: int
    total_steps: int = 500_000
    eval_episodes: int = 1_000
    shock_prob: float = 0.0
    partial_obs: bool = False
    recurrent: bool = False
    history_k: int = 1
    randomize_roles: bool = False

    @property
    def run_id(self) -> str:
        mode_tag = "sh" if self.shared_network else "ind"
        if self.exp.startswith("exp5"):
            return (
                f"{self.exp}_{self.algo}_n{self.n_agents}_{self.contract_mode}"
                f"_k{self.kappa:.1f}_p{self.shock_prob:.2f}_l{self.lam:.2f}_{mode_tag}_s{self.seed}"
            )
        return (
            f"{self.exp}_{self.algo}_n{self.n_agents}_{self.contract_mode}"
            f"_k{self.kappa:.1f}_l{self.lam:.2f}_{mode_tag}_s{self.seed}"
        )


def build_experiment_matrix(
    seeds: list[int] | None = None,
    total_steps: int = 500_000,
    eval_episodes: int = 1_000,
) -> list[RunSpec]:
    if seeds is None:
        seeds = list(DEFAULT_SEEDS)

    specs: list[RunSpec] = []
    tid = 0

    # Exp 1: Open-Market Paradigm Sweep (17 lambdas x 3 algos x 5 seeds = 255 runs)
    for algo in ("ppo", "reinforce", "dqn"):
        for lam in EXP1_LAMBDAS:
            for s in seeds:
                specs.append(
                    RunSpec(
                        task_id=tid,
                        exp="exp1",
                        algo=algo,
                        n_agents=2,
                        contract_mode="open",
                        kappa=1.0,
                        lam=lam,
                        shared_network=False,
                        seed=s,
                        total_steps=total_steps,
                        eval_episodes=eval_episodes,
                    )
                )
                tid += 1

    # Exp 2: Fixed-Contract Staircase Validation (15 lambdas x 3 modes x 5 seeds = 225 runs)
    for mode in ("fixed_3_2", "fixed_5_4", "fixed_1_1"):
        for lam in EXP2_LAMBDAS:
            for s in seeds:
                specs.append(
                    RunSpec(
                        task_id=tid,
                        exp="exp2",
                        algo="ppo",
                        n_agents=2,
                        contract_mode=mode,
                        kappa=1.0,
                        lam=lam,
                        shared_network=False,
                        seed=s,
                        total_steps=total_steps,
                        eval_episodes=eval_episodes,
                    )
                )
                tid += 1

    # Exp 3a: Zero-Gain Control (kappa=0, lambda=0) - 15 runs
    for algo in ("ppo", "reinforce", "dqn"):
        for s in seeds:
            specs.append(
                RunSpec(
                    task_id=tid,
                    exp="exp3a",
                    algo=algo,
                    n_agents=2,
                    contract_mode="open",
                    kappa=0.0,
                    lam=0.0,
                    shared_network=False,
                    seed=s,
                    total_steps=total_steps,
                    eval_episodes=eval_episodes,
                )
            )
            tid += 1

    # Exp 3b: Shared vs Independent Ablation - 35 runs
    for algo in ("ppo", "dqn"):
        for lam in EXP3B_LAMBDAS:
            for s in seeds:
                specs.append(
                    RunSpec(
                        task_id=tid,
                        exp="exp3b",
                        algo=algo,
                        n_agents=2,
                        contract_mode="open",
                        kappa=1.0,
                        lam=lam,
                        shared_network=True,
                        seed=s,
                        total_steps=total_steps,
                        eval_episodes=eval_episodes,
                    )
                )
                tid += 1
    for s in seeds:
        specs.append(
            RunSpec(
                task_id=tid,
                exp="exp3b",
                algo="reinforce",
                n_agents=2,
                contract_mode="open",
                kappa=1.0,
                lam=0.0,
                shared_network=True,
                seed=s,
                total_steps=total_steps,
                eval_episodes=eval_episodes,
            )
        )
        tid += 1

    # Exp 3c: 3-Agent Monopolist Market - 15 runs
    for lam in EXP3C_LAMBDAS:
        for s in seeds:
            specs.append(
                RunSpec(
                    task_id=tid,
                    exp="exp3c",
                    algo="ppo",
                    n_agents=3,
                    contract_mode="open_3p",
                    kappa=1.0,
                    lam=lam,
                    shared_network=False,
                    seed=s,
                    total_steps=total_steps,
                    eval_episodes=eval_episodes,
                )
            )
            tid += 1

    # Exp 4: Unrestricted Free-Form Quantity Bargaining (204 actions, 11 lambdas x 4 algos x 5 seeds = 220 runs)
    for algo in ("ppo_factored", "ppo", "reinforce", "dqn"):
        for lam in EXP4_LAMBDAS:
            for s in seeds:
                specs.append(
                    RunSpec(
                        task_id=tid,
                        exp="exp4",
                        algo=algo,
                        n_agents=2,
                        contract_mode="unrestricted_5",
                        kappa=1.0,
                        lam=lam,
                        shared_network=False,
                        seed=s,
                        total_steps=total_steps,
                        eval_episodes=eval_episodes,
                    )
                )
                tid += 1

    # Exp 5a: Epistemic POMDP Supply-Drought Stress Sweep (6 shocks x 4 archs x 5 seeds = 120 runs)
    for algo_name, p_obs, rec, hk in EXP5_ARCHS:
        for ps in EXP5A_SHOCKS:
            for s in seeds:
                specs.append(
                    RunSpec(
                        task_id=tid,
                        exp="exp5a",
                        algo=algo_name,
                        n_agents=2,
                        contract_mode="open",
                        kappa=1.0,
                        lam=0.0,
                        shared_network=False,
                        seed=s,
                        total_steps=total_steps,
                        eval_episodes=eval_episodes,
                        shock_prob=ps,
                        partial_obs=p_obs,
                        recurrent=rec,
                        history_k=hk,
                        randomize_roles=True,
                    )
                )
                tid += 1

    # Exp 5b: Epistemic POMDP Competitive Rivalry Sweep at p_shock=0.35 (6 non-zero lambdas x 4 archs x 5 seeds = 120 runs)
    for algo_name, p_obs, rec, hk in EXP5_ARCHS:
        for lam in EXP5B_LAMBDAS_NONZERO:
            for s in seeds:
                specs.append(
                    RunSpec(
                        task_id=tid,
                        exp="exp5b",
                        algo=algo_name,
                        n_agents=2,
                        contract_mode="open",
                        kappa=1.0,
                        lam=lam,
                        shared_network=False,
                        seed=s,
                        total_steps=total_steps,
                        eval_episodes=eval_episodes,
                        shock_prob=0.35,
                        partial_obs=p_obs,
                        recurrent=rec,
                        history_k=hk,
                        randomize_roles=True,
                    )
                )
                tid += 1

    return specs


def run_exp0_baselines(results_dir: Path, n_episodes: int = 1_000, overwrite: bool = False) -> dict:
    """Evaluate scripted baselines (Random, Autarky, Oracle_1_1) across all modes including POMDP shocks."""
    out_path = results_dir / "exp0_baselines.json"
    if out_path.exists() and not overwrite:
        with open(out_path) as f:
            existing = json.load(f)
        if "2p_unrestricted_5_k1" in existing and "2p_pomdp_shocks" in existing:
            return existing

    t0 = time.perf_counter()
    all_lams = sorted(set(EXP1_LAMBDAS + EXP2_LAMBDAS + EXP4_LAMBDAS))
    data: dict[str, dict] = {
        "2p_open_k1": {},
        "2p_fixed_k1": {},
        "2p_open_k0": {},
        "3p_open_k1": {},
        "2p_unrestricted_5_k1": {},
    }

    for lam in all_lams:
        lam_key = f"{lam:.2f}"
        data["2p_open_k1"][lam_key] = {
            "Random": evaluate_policies(
                make_random_policy(seed=0),
                n_episodes=n_episodes,
                n_agents=2,
                T=40,
                kappa=1.0,
                lam=lam,
                contract_mode="open",
            ),
            "Autarky": evaluate_policies(
                autarky_policy,
                n_episodes=n_episodes,
                n_agents=2,
                T=40,
                kappa=1.0,
                lam=lam,
                contract_mode="open",
            ),
            "Oracle_1_1": evaluate_policies(
                oracle_1_1_policy,
                n_episodes=n_episodes,
                n_agents=2,
                T=40,
                kappa=1.0,
                lam=lam,
                contract_mode="open",
            ),
        }

    for mode in ("fixed_3_2", "fixed_5_4", "fixed_1_1"):
        data["2p_fixed_k1"][mode] = {
            "Random": evaluate_policies(
                make_random_policy(seed=0),
                n_episodes=n_episodes,
                n_agents=2,
                T=40,
                kappa=1.0,
                lam=0.0,
                contract_mode=mode,
            ),
            "Autarky": evaluate_policies(
                autarky_policy,
                n_episodes=n_episodes,
                n_agents=2,
                T=40,
                kappa=1.0,
                lam=0.0,
                contract_mode=mode,
            ),
        }

    data["2p_open_k0"]["0.00"] = {
        "Random": evaluate_policies(
            make_random_policy(seed=0),
            n_episodes=n_episodes,
            n_agents=2,
            T=40,
            kappa=0.0,
            lam=0.0,
            contract_mode="open",
        ),
        "Autarky": evaluate_policies(
            autarky_policy,
            n_episodes=n_episodes,
            n_agents=2,
            T=40,
            kappa=0.0,
            lam=0.0,
            contract_mode="open",
        ),
        "Oracle_1_1": evaluate_policies(
            oracle_1_1_policy,
            n_episodes=n_episodes,
            n_agents=2,
            T=40,
            kappa=0.0,
            lam=0.0,
            contract_mode="open",
        ),
    }

    data["3p_open_k1"]["0.00"] = {
        "Random": evaluate_policies(
            make_random_policy(seed=0),
            n_episodes=n_episodes,
            n_agents=3,
            T=40,
            kappa=1.0,
            lam=0.0,
            contract_mode="open_3p",
        ),
        "Autarky": evaluate_policies(
            autarky_policy,
            n_episodes=n_episodes,
            n_agents=3,
            T=40,
            kappa=1.0,
            lam=0.0,
            contract_mode="open_3p",
        ),
        "Oracle_1_1": evaluate_policies(
            oracle_1_1_policy,
            n_episodes=n_episodes,
            n_agents=3,
            T=40,
            kappa=1.0,
            lam=0.0,
            contract_mode="open_3p",
        ),
    }

    data["2p_unrestricted_5_k1"]["0.00"] = {
        "Random": evaluate_policies(
            make_random_policy(seed=0),
            n_episodes=n_episodes,
            n_agents=2,
            T=40,
            kappa=1.0,
            lam=0.0,
            contract_mode="unrestricted_5",
        ),
        "Autarky": evaluate_policies(
            autarky_policy,
            n_episodes=n_episodes,
            n_agents=2,
            T=40,
            kappa=1.0,
            lam=0.0,
            contract_mode="unrestricted_5",
        ),
        "Oracle_1_1": evaluate_policies(
            oracle_1_1_policy,
            n_episodes=n_episodes,
            n_agents=2,
            T=40,
            kappa=1.0,
            lam=0.0,
            contract_mode="unrestricted_5",
        ),
    }

    data["2p_pomdp_shocks"] = {}
    for ps in EXP5A_SHOCKS:
        ps_key = f"{ps:.2f}"
        data["2p_pomdp_shocks"][ps_key] = {
            "Random": evaluate_policies(
                make_random_policy(seed=0),
                n_episodes=n_episodes,
                n_agents=2,
                T=40,
                kappa=1.0,
                lam=0.0,
                contract_mode="open",
                randomize_roles=True,
                partial_obs=True,
                shock_prob=ps,
                shock_mean_len=4.0,
            ),
            "Autarky": evaluate_policies(
                autarky_policy,
                n_episodes=n_episodes,
                n_agents=2,
                T=40,
                kappa=1.0,
                lam=0.0,
                contract_mode="open",
                randomize_roles=True,
                partial_obs=False,
                shock_prob=ps,
                shock_mean_len=4.0,
            ),
            "Oracle_1_1": evaluate_policies(
                oracle_1_1_policy,
                n_episodes=n_episodes,
                n_agents=2,
                T=40,
                kappa=1.0,
                lam=0.0,
                contract_mode="open",
                randomize_roles=True,
                partial_obs=False,
                shock_prob=ps,
                shock_mean_len=4.0,
            ),
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"[Exp 0] Saved scripted baselines ({time.perf_counter() - t0:.1f}s) -> {out_path}")
    return data


def execute_single_run(args: tuple[RunSpec, str, bool]) -> dict:
    """Worker entrypoint for one RunSpec. Saves checkpoint.pt and summary.json."""
    configure_cpu_threads()
    spec, results_dir_str, overwrite = args
    run_dir = Path(results_dir_str) / "runs" / spec.run_id
    summary_path = run_dir / "summary.json"
    ckpt_path = run_dir / "checkpoint.pt"

    if not overwrite and summary_path.exists() and ckpt_path.exists():
        with open(summary_path) as f:
            cached = json.load(f)
        cached["_cached"] = True
        return cached

    t0 = time.perf_counter()
    is_dense_curve_run = (
        spec.n_agents == 2
        and spec.contract_mode in ("open", "unrestricted_5")
        and spec.kappa == 1.0
        and abs(spec.lam) < 1e-9
        and (not spec.exp.startswith("exp5") or abs(spec.shock_prob - 0.35) < 1e-9)
    )
    eval_interval = 20_000 if is_dense_curve_run else 100_000
    eval_curve_eps = 100 if is_dense_curve_run else 50

    common_kwargs = dict(
        n_agents=spec.n_agents,
        T=40,
        kappa=spec.kappa,
        lam=spec.lam,
        contract_mode=spec.contract_mode,
        shared_network=spec.shared_network,
        seed=spec.seed,
        total_steps=spec.total_steps,
        eval_interval=eval_interval,
        eval_episodes_curve=eval_curve_eps,
    )

    if spec.algo in ("ppo", "ppo_factored", "ppo_fullobs", "ppo_gru", "ppo_stack3", "ppo_mlp"):
        ppo_extra = {}
        if spec.exp.startswith("exp5"):
            ppo_extra = dict(
                recurrent=spec.recurrent,
                history_k=spec.history_k,
                partial_obs=spec.partial_obs,
                randomize_roles=spec.randomize_roles,
                shock_prob=spec.shock_prob,
                shock_mean_len=4.0,
            )
        ckpt, curve = train_ppo(
            factored_policy=(spec.algo == "ppo_factored"),
            **ppo_extra,
            **common_kwargs,
        )
        train_sec = time.perf_counter() - t0
        eval_metrics = evaluate_ppo_checkpoint(ckpt, n_episodes=spec.eval_episodes)
    elif spec.algo == "reinforce":
        ckpt, curve = train_reinforce(**common_kwargs)
        train_sec = time.perf_counter() - t0
        eval_metrics = evaluate_reinforce_checkpoint(ckpt, n_episodes=spec.eval_episodes)
    elif spec.algo == "dqn":
        ckpt, curve = train_dqn(**common_kwargs)
        train_sec = time.perf_counter() - t0
        eval_metrics = evaluate_dqn_checkpoint(ckpt, n_episodes=spec.eval_episodes)
    else:
        raise ValueError(f"Unknown algorithm: {spec.algo}")

    total_sec = time.perf_counter() - t0
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, ckpt_path)

    summary = {
        "run_id": spec.run_id,
        "spec": asdict(spec),
        "config": ckpt["config"],
        "train_sec": round(train_sec, 3),
        "total_sec": round(total_sec, 3),
        "eval_metrics": eval_metrics,
        "learning_curve": curve,
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CARL audited experimental sweep.")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument(
        "--exp",
        type=str,
        default="all",
        choices=["all", "exp0", "exp1", "exp2", "exp3a", "exp3b", "exp3c", "exp4", "exp5", "exp5a", "exp5b"],
    )
    parser.add_argument("--task-id", type=int, default=None, help="Run a single SLURM array task ID (0-indexed).")
    parser.add_argument("--workers", type=int, default=max(1, min(10, (mp.cpu_count() or 4) - 2)))
    parser.add_argument("--total-steps", type=int, default=500_000)
    parser.add_argument("--eval-episodes", type=int, default=1_000)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--list", action="store_true", help="List all task IDs and exit.")
    args = parser.parse_args()

    all_specs = build_experiment_matrix(
        seeds=args.seeds,
        total_steps=args.total_steps,
        eval_episodes=args.eval_episodes,
    )

    if args.list:
        for sp in all_specs:
            print(f"{sp.task_id:3d}: {sp.run_id}")
        print(f"Total RL tasks: {len(all_specs)}")
        return

    if args.task_id is not None:
        if not (0 <= args.task_id < len(all_specs)):
            raise ValueError(f"--task-id {args.task_id} out of range [0, {len(all_specs) - 1}]")
        sp = all_specs[args.task_id]
        res = execute_single_run((sp, str(args.results_dir), args.overwrite))
        em = res["eval_metrics"]
        print(
            f"[Task {sp.task_id:3d}] {sp.run_id} | {res['total_sec']:.1f}s | "
            f"eff={em['efficiency']:.3f} | spec={em['specialization_idx']:.3f} | "
            f"trades={em['trade_freq']:.2f}"
        )
        return

    if args.exp in ("all", "exp0"):
        run_exp0_baselines(args.results_dir, n_episodes=args.eval_episodes, overwrite=args.overwrite)
        if args.exp == "exp0":
            return

    selected = [
        sp
        for sp in all_specs
        if args.exp == "all"
        or sp.exp == args.exp
        or (args.exp == "exp5" and sp.exp.startswith("exp5"))
    ]
    # Filter uncached first in LPT order (DQN / GRU -> PPO -> REINFORCE) so heavy uncached tasks start immediately
    runs_root = args.results_dir / "runs"

    def _is_cached(sp: RunSpec) -> bool:
        if args.overwrite:
            return False
        rd = runs_root / sp.run_id
        return (rd / "summary.json").exists() and (rd / "checkpoint.pt").exists()

    algo_priority = {
        "dqn": 0,
        "ppo_gru": 0,
        "ppo": 1,
        "ppo_factored": 1,
        "ppo_stack3": 1,
        "ppo_mlp": 1,
        "ppo_fullobs": 1,
        "reinforce": 2,
    }
    ordered_specs = sorted(
        selected,
        key=lambda s: (1 if _is_cached(s) else 0, algo_priority.get(s.algo, 3), s.task_id),
    )
    n_uncached = sum(1 for s in ordered_specs if not _is_cached(s))
    print(
        f"Launching {len(selected)} total specs ({n_uncached} new runs, {len(selected) - n_uncached} cached) "
        f"across {args.workers} CPU workers...",
        flush=True,
    )

    t_start = time.perf_counter()
    worker_args = [(sp, str(args.results_dir), args.overwrite) for sp in ordered_specs]

    done_count = 0
    if args.workers > 1 and len(worker_args) > 1:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=args.workers) as pool:
            for res in pool.imap_unordered(execute_single_run, worker_args):
                done_count += 1
                if res.get("_cached"):
                    continue
                em = res["eval_metrics"]
                elapsed = time.perf_counter() - t_start
                print(
                    f"[{done_count:3d}/{len(selected):3d} | {elapsed:6.1f}s] "
                    f"{res['run_id']:48s} | {res['total_sec']:5.1f}s | eff={em['efficiency']:.3f} | "
                    f"spec={em['specialization_idx']:.3f} | trades={em['trade_freq']:5.2f}",
                    flush=True,
                )
    else:
        for wa in worker_args:
            res = execute_single_run(wa)
            done_count += 1
            em = res["eval_metrics"]
            print(
                f"[{done_count:3d}/{len(selected):3d}] {res['run_id']:48s} | "
                f"{res['total_sec']:5.1f}s | eff={em['efficiency']:.3f} | "
                f"trades={em['trade_freq']:5.2f}",
                flush=True,
            )

    print(f"Completed all {len(selected)} runs in {time.perf_counter() - t_start:.1f}s.", flush=True)


if __name__ == "__main__":
    main()

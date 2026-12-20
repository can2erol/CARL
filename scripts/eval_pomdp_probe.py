#!/usr/bin/env python3
"""Exp 5c: Mechanistic Hidden-State Linear Probe for Epistemic POMDP Bargaining.

Evaluates whether frozen RL hidden representations h_{i,t} in R^64 encode the latent
comparative-advantage regime z_i = 1[role_i == STONE] across episode time t = 0..39,
comparing:
  - Recurrent GRU-PPO (ppo_gru)
  - Frame-Stacked MLP-PPO K=3 (ppo_stack3)
  - Memoryless MLP-PPO K=1 (ppo_mlp)

Fits an exact L2-regularized logistic linear probe (Newton-IRLS) on 500 probe-train
episodes per checkpoint/agent and evaluates held-out decoding accuracy on 500 disjoint
test episodes — both across all states and conditioned on silent drought states
(own_inv == [0, 0] and opp_pending_offer == None, where o_t carries 0 bits of role info).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carl.algos.networks import configure_cpu_threads
from carl.algos.ppo import _make_policy_net
from carl.env import STONE, WOOD, TradeEnv

PROBE_ARCHS = ("ppo_gru", "ppo_stack3", "ppo_mlp")


def fit_eval_logistic_probe(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    l2_reg: float = 1e-2,
    n_iter: int = 12,
) -> tuple[float, np.ndarray]:
    """Fit exact L2-regularized binary logistic regression via Newton-IRLS and evaluate on x_test."""
    n_tr, d = x_train.shape
    n_te = x_test.shape[0]
    if n_tr < 4 or n_te < 1:
        return 0.5, np.full(n_te, False, dtype=bool)
    if np.all(y_train == y_train[0]):
        preds = np.full(n_te, int(y_train[0]), dtype=np.int64)
        correct = preds == y_test
        return float(correct.mean()), correct

    Xb_tr = np.hstack([x_train.astype(np.float64), np.ones((n_tr, 1), dtype=np.float64)])
    Xb_te = np.hstack([x_test.astype(np.float64), np.ones((n_te, 1), dtype=np.float64)])
    y_tr_f = y_train.astype(np.float64)

    reg_diag = np.full(d + 1, float(l2_reg), dtype=np.float64)
    reg_diag[-1] = 1e-8  # unpenalized intercept (tiny jitter for numerical stability)
    reg_mat = np.diag(reg_diag)

    w = np.zeros(d + 1, dtype=np.float64)
    for _ in range(n_iter):
        z = np.clip(Xb_tr @ w, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        w_pen = w.copy()
        w_pen[-1] = 0.0
        grad = Xb_tr.T @ (p - y_tr_f) + l2_reg * w_pen
        s = np.maximum(p * (1.0 - p), 1e-6)
        hess = (Xb_tr.T * s[None, :]) @ Xb_tr + reg_mat
        step = np.linalg.solve(hess, grad)
        w -= step
        if float(np.max(np.abs(step))) < 1e-7:
            break

    preds = (Xb_te @ w > 0.0).astype(np.int64)
    correct = preds == y_test.astype(np.int64)
    return float(correct.mean()), correct


def collect_checkpoint_hidden_states(
    checkpoint: dict,
    n_episodes: int = 1000,
    eval_seed_base: int = 400_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Roll out frozen checkpoint and return:
      - h_arr: (n_episodes, T, n_agents, hidden_dim) float32
      - roles_arr: (n_episodes, n_agents) int64 in {0=WOOD, 1=STONE}
      - silent_arr: (n_episodes, T, n_agents) bool (True iff own_inv==[0,0] and partner pending==0)
    """
    cfg = checkpoint["config"]
    n_agents = int(checkpoint["n_agents"])
    T = int(cfg["T"])
    recurrent = bool(checkpoint.get("recurrent", False))
    history_k = int(checkpoint.get("history_k", 1))
    shared = bool(checkpoint.get("shared_network", False))
    factored = bool(checkpoint.get("factored_policy", False))
    hidden_dim = int(checkpoint.get("hidden_dim", 64))
    input_dim = int(checkpoint.get("input_dim", checkpoint["obs_dim"]))
    n_actions = int(checkpoint["n_actions"])

    env = TradeEnv(
        n_agents=n_agents,
        T=T,
        kappa=float(cfg["kappa"]),
        lam=float(cfg["lam"]),
        contract_mode=str(cfg["contract_mode"]),
        randomize_roles=bool(cfg.get("randomize_roles", True)),
        partial_obs=bool(cfg.get("partial_obs", True)),
        latent_partner=bool(cfg.get("latent_partner", False)),
        shock_prob=float(cfg.get("shock_prob", 0.35)),
        shock_mean_len=float(cfg.get("shock_mean_len", 4.0)),
        seed=eval_seed_base,
    )

    n_nets = 1 if shared else n_agents
    nets = []
    for k in range(n_nets):
        net = _make_policy_net(
            input_dim=input_dim,
            n_actions=n_actions,
            hidden_dim=hidden_dim,
            factored=factored,
            recurrent=recurrent,
        )
        net.load_state_dict(checkpoint["policy_state_dicts"][k])
        net.eval()
        net.refresh_numpy_views()
        nets.append(net)

    rng = np.random.default_rng(eval_seed_base + 777_777)
    h_arr = np.zeros((n_episodes, T, n_agents, hidden_dim), dtype=np.float32)
    roles_arr = np.zeros((n_episodes, n_agents), dtype=np.int64)
    silent_arr = np.zeros((n_episodes, T, n_agents), dtype=bool)

    step_feat_dim = env.obs_dim + env.action_feat_dim

    for ep in range(n_episodes):
        obs = env.reset(seed=eval_seed_base + ep)
        roles_arr[ep] = env.roles.copy()
        h_state = np.zeros((n_agents, hidden_dim), dtype=np.float32)
        hist_buf = np.zeros((n_agents, max(history_k, 1), step_feat_dim), dtype=np.float32)
        prev_acts = np.full(n_agents, -1, dtype=np.int64)

        for t_idx in range(T):
            masks = env.get_action_masks()
            acts = []
            for i in range(n_agents):
                partner = 1 - i
                is_zero_inv = (env.inv[i, WOOD] <= 1e-9) and (env.inv[i, STONE] <= 1e-9)
                silent_arr[ep, t_idx, i] = bool(is_zero_inv and int(env.pending[partner]) == 0)

                net = nets[0 if shared else i]
                if recurrent:
                    act_feat = env.encode_action_features(int(prev_acts[i]))
                    x_i = np.concatenate([obs[i], act_feat])
                    a_i, h_next = net.step_sample_numpy(x_i, h_state[i], masks[i], rng)
                    h_state[i] = h_next
                    h_arr[ep, t_idx, i] = h_next
                elif history_k > 1:
                    act_feat = env.encode_action_features(int(prev_acts[i]))
                    step_x = np.concatenate([obs[i], act_feat])
                    hist_buf[i, :-1] = hist_buf[i, 1:]
                    hist_buf[i, -1] = step_x
                    flat_x = hist_buf[i].reshape(-1)
                    h_arr[ep, t_idx, i] = net.hidden_numpy(flat_x)
                    a_i = net.sample_numpy(flat_x, masks[i], rng)
                else:
                    h_arr[ep, t_idx, i] = net.hidden_numpy(obs[i])
                    a_i = net.sample_numpy(obs[i], masks[i], rng)

                prev_acts[i] = a_i
                acts.append(a_i)

            obs, _, _, _ = env.step(acts)

    return h_arr, roles_arr, silent_arr


def evaluate_checkpoint_probe(
    checkpoint: dict,
    n_episodes: int = 1000,
    eval_seed_base: int = 400_000,
) -> dict:
    """Compute per-step linear-probe accuracy (all states & silent zero-cue states) for 1 checkpoint."""
    h_arr, roles_arr, silent_arr = collect_checkpoint_hidden_states(
        checkpoint=checkpoint,
        n_episodes=n_episodes,
        eval_seed_base=eval_seed_base,
    )
    n_tr = n_episodes // 2
    T = h_arr.shape[1]
    n_agents = h_arr.shape[2]

    acc_all_t = np.zeros(T, dtype=np.float64)
    acc_silent_t = np.zeros(T, dtype=np.float64)
    silent_counts_t = np.zeros(T, dtype=np.int64)

    for t_idx in range(T):
        correct_all_list = []
        correct_silent_list = []
        for i in range(n_agents):
            x_tr = h_arr[:n_tr, t_idx, i, :]
            y_tr = (roles_arr[:n_tr, i] == STONE).astype(np.int64)
            x_te = h_arr[n_tr:, t_idx, i, :]
            y_te = (roles_arr[n_tr:, i] == STONE).astype(np.int64)

            _, corr_i = fit_eval_logistic_probe(x_tr, y_tr, x_te, y_te, l2_reg=1e-2)
            correct_all_list.append(corr_i)

            sil_mask = silent_arr[n_tr:, t_idx, i]
            if np.any(sil_mask):
                correct_silent_list.append(corr_i[sil_mask])

        all_concat = np.concatenate(correct_all_list)
        acc_all_t[t_idx] = float(all_concat.mean())
        if correct_silent_list:
            sil_concat = np.concatenate(correct_silent_list)
            silent_counts_t[t_idx] = int(len(sil_concat))
            acc_silent_t[t_idx] = float(sil_concat.mean())
        else:
            acc_silent_t[t_idx] = np.nan

    # Post-discovery summary (t in [2, 39])
    post_all = float(np.nanmean(acc_all_t[2:]))
    valid_sil = acc_silent_t[2:][~np.isnan(acc_silent_t[2:])]
    post_silent = float(valid_sil.mean()) if len(valid_sil) > 0 else 0.5

    return {
        "t0_acc": float(acc_all_t[0]),
        "post_discovery_acc_all": post_all,
        "post_discovery_acc_silent": post_silent,
        "acc_all_by_t": [float(x) for x in acc_all_t],
        "acc_silent_by_t": [None if np.isnan(x) else float(x) for x in acc_silent_t],
        "silent_test_counts_by_t": [int(c) for c in silent_counts_t],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Exp 5c hidden-state linear probe.")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--shock-prob", type=float, default=0.35)
    parser.add_argument("--lam", type=float, default=0.00)
    parser.add_argument("--n-episodes", type=int, default=1000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = parser.parse_args()

    configure_cpu_threads()
    t0 = time.perf_counter()
    runs_dir = args.results_dir / "runs"
    exp_tag = "exp5a" if abs(args.lam) < 1e-9 else "exp5b"

    out: dict[str, dict] = {
        "shock_prob": float(args.shock_prob),
        "lam": float(args.lam),
        "n_episodes": int(args.n_episodes),
        "architectures": {},
    }

    for arch in PROBE_ARCHS:
        seed_results = []
        for s in args.seeds:
            run_id = (
                f"{exp_tag}_{arch}_n2_open_k1.0"
                f"_p{args.shock_prob:.2f}_l{args.lam:.2f}_ind_s{s}"
            )
            ckpt_path = runs_dir / run_id / "checkpoint.pt"
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            res_s = evaluate_checkpoint_probe(ckpt, n_episodes=args.n_episodes)
            res_s["seed"] = int(s)
            seed_results.append(res_s)

        all_mat = np.array([r["acc_all_by_t"] for r in seed_results], dtype=np.float64)
        sil_mat = np.array(
            [[np.nan if v is None else v for v in r["acc_silent_by_t"]] for r in seed_results],
            dtype=np.float64,
        )
        post_all_vals = np.array([r["post_discovery_acc_all"] for r in seed_results])
        post_sil_vals = np.array([r["post_discovery_acc_silent"] for r in seed_results])

        out["architectures"][arch] = {
            "t0_acc_mean": float(np.mean([r["t0_acc"] for r in seed_results])),
            "post_all_mean": float(post_all_vals.mean()),
            "post_all_std": float(post_all_vals.std()),
            "post_all_median": float(np.median(post_all_vals)),
            "post_silent_mean": float(post_sil_vals.mean()),
            "post_silent_std": float(post_sil_vals.std()),
            "post_silent_median": float(np.median(post_sil_vals)),
            "acc_all_median_by_t": np.median(all_mat, axis=0).tolist(),
            "acc_all_q25_by_t": np.percentile(all_mat, 25, axis=0).tolist(),
            "acc_all_q75_by_t": np.percentile(all_mat, 75, axis=0).tolist(),
            "acc_all_mean_by_t": np.mean(all_mat, axis=0).tolist(),
            "acc_silent_median_by_t": np.nanmedian(sil_mat, axis=0).tolist(),
            "acc_silent_q25_by_t": np.nanpercentile(sil_mat, 25, axis=0).tolist(),
            "acc_silent_q75_by_t": np.nanpercentile(sil_mat, 75, axis=0).tolist(),
            "acc_silent_mean_by_t": np.nanmean(sil_mat, axis=0).tolist(),
            "per_seed": seed_results,
        }
        print(
            f"[Probe] {arch:12s} | t0={out['architectures'][arch]['t0_acc_mean']:.3f} "
            f"| post_all={out['architectures'][arch]['post_all_mean']:.3f} "
            f"| post_silent={out['architectures'][arch]['post_silent_mean']:.3f}"
        )

    out_path = args.results_dir / "exp5c_pomdp_probe.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved linear probe results ({time.perf_counter() - t0:.1f}s) -> {out_path}")


if __name__ == "__main__":
    main()

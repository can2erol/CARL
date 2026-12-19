"""Batched Monte-Carlo REINFORCE with Learned Value Baseline and strict action masking."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from carl.algos.networks import PolicyNet, ValueNet, configure_cpu_threads
from carl.baselines import PolicyFn
from carl.env import TradeEnv
from carl.evaluate import evaluate_policies, get_oracle_total_houses


def load_reinforce_agent_policy(
    checkpoint: dict, agent_idx: int, rng: np.random.Generator
) -> PolicyFn:
    """Instantiate a frozen masked stochastic REINFORCE PolicyFn for `agent_idx`."""
    net = PolicyNet(
        obs_dim=int(checkpoint["obs_dim"]),
        n_actions=int(checkpoint["n_actions"]),
        hidden_dim=int(checkpoint.get("hidden_dim", 64)),
    )
    state_dicts = checkpoint["policy_state_dicts"]
    sd = state_dicts[0] if checkpoint.get("shared_network", False) else state_dicts[agent_idx]
    net.load_state_dict(sd)
    net.eval()
    net.refresh_numpy_views()

    def _pol(env: TradeEnv, i: int, obs_i: np.ndarray, mask_i: np.ndarray) -> int:
        return net.sample_numpy(obs_i, mask_i, rng)

    return _pol


def evaluate_reinforce_checkpoint(
    checkpoint: dict,
    n_episodes: int = 1000,
    eval_seed_base: int = 100_000,
) -> dict:
    cfg = checkpoint["config"]
    n_agents = int(checkpoint["n_agents"])
    rng = np.random.default_rng(eval_seed_base + 888_888)
    policies = [load_reinforce_agent_policy(checkpoint, i, rng) for i in range(n_agents)]
    return evaluate_policies(
        policies=policies,
        n_episodes=n_episodes,
        eval_seed_base=eval_seed_base,
        n_agents=n_agents,
        T=int(cfg["T"]),
        kappa=float(cfg["kappa"]),
        lam=float(cfg["lam"]),
        contract_mode=str(cfg["contract_mode"]),
        randomize_roles=bool(checkpoint.get("shared_network", False)),
    )


def train_reinforce(
    n_agents: int = 2,
    T: int = 40,
    kappa: float = 1.0,
    lam: float = 0.0,
    contract_mode: str = "open",
    shared_network: bool = False,
    seed: int = 0,
    total_steps: int = 500_000,
    episodes_per_batch: int = 32,
    policy_lr: float = 1e-3,
    value_lr: float = 1e-3,
    value_updates_per_batch: int = 4,
    gamma: float = 0.99,
    entropy_coef: float = 0.01,
    max_grad_norm: float = 0.5,
    hidden_dim: int = 64,
    eval_interval: int = 20_000,
    eval_episodes_curve: int = 100,
) -> tuple[dict, list[dict]]:
    """Train Independent or Shared REINFORCE + Learned Value Baseline for `total_steps` env steps."""
    configure_cpu_threads()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    env = TradeEnv(
        n_agents=n_agents,
        T=T,
        kappa=kappa,
        lam=lam,
        contract_mode=contract_mode,
        randomize_roles=shared_network,
        seed=seed,
    )
    obs_dim = env.obs_dim
    n_actions = env.n_actions
    oracle_total = get_oracle_total_houses(n_agents=n_agents, kappa=kappa, T=T)

    n_nets = 1 if shared_network else n_agents
    policies = [PolicyNet(obs_dim, n_actions, hidden_dim) for _ in range(n_nets)]
    values = [ValueNet(obs_dim, hidden_dim) for _ in range(n_nets)]
    policy_opts = [torch.optim.Adam(p.parameters(), lr=policy_lr, eps=1e-5) for p in policies]
    value_opts = [torch.optim.Adam(v.parameters(), lr=value_lr, eps=1e-5) for v in values]

    def _quick_eval(step_num: int) -> dict:
        eval_rng = np.random.default_rng(60_000 + seed * 1000 + step_num // 1000)
        for p in policies:
            p.refresh_numpy_views()

        def _make_pol(idx: int) -> PolicyFn:
            net = policies[0] if shared_network else policies[idx]
            return lambda e, i, o, m: net.sample_numpy(o, m, eval_rng)

        res = evaluate_policies(
            policies=[_make_pol(i) for i in range(n_agents)],
            n_episodes=eval_episodes_curve,
            eval_seed_base=70_000,
            n_agents=n_agents,
            T=T,
            kappa=kappa,
            lam=lam,
            contract_mode=contract_mode,
            randomize_roles=shared_network,
        )
        return {
            "step": int(step_num),
            "eval_efficiency": float(res["efficiency"]),
            "eval_total_houses": float(res["total_houses"]),
            "eval_specialization_idx": float(res["specialization_idx"]),
            "eval_trade_freq": float(res["trade_freq"]),
            "eval_accept_rate": float(res["accept_rate"]),
        }

    learning_curve: list[dict] = []
    if eval_interval > 0:
        learning_curve.append(_quick_eval(0))
    next_eval_step = eval_interval if eval_interval > 0 else total_steps + 1

    env_steps = 0
    win_houses: list[float] = []
    win_trades: list[int] = []

    while env_steps < total_steps:
        rem_eps = max((total_steps - env_steps) // T, 1)
        n_eps = min(episodes_per_batch, rem_eps)
        b_steps = n_eps * T

        buf_obs = np.empty((n_eps, T, n_agents, obs_dim), dtype=np.float32)
        buf_masks = np.empty((n_eps, T, n_agents, n_actions), dtype=bool)
        buf_actions = np.empty((n_eps, T, n_agents), dtype=np.int64)
        buf_rewards = np.empty((n_eps, T, n_agents), dtype=np.float32)

        for p in policies:
            p.refresh_numpy_views()

        for ep in range(n_eps):
            obs = env.reset()
            ep_tr = 0
            for t_step in range(T):
                masks = env.get_action_masks()
                buf_obs[ep, t_step] = obs
                buf_masks[ep, t_step] = masks
                if shared_network:
                    acts = [policies[0].sample_numpy(obs[i], masks[i], rng) for i in range(n_agents)]
                else:
                    acts = [policies[i].sample_numpy(obs[i], masks[i], rng) for i in range(n_agents)]
                buf_actions[ep, t_step] = acts
                obs, rewards, done, info = env.step(acts)
                buf_rewards[ep, t_step] = rewards
                ep_tr += len(info["trades"])
                if done:
                    win_houses.append(float(info["houses"].sum()))
                    win_trades.append(ep_tr)

        env_steps += b_steps

        # Exact Monte Carlo discounted return G_t = sum_{k=0}^{T-1-t} gamma^k r_{t+k}
        buf_returns = np.empty_like(buf_rewards)
        running_g = np.zeros((n_eps, n_agents), dtype=np.float32)
        for t_step in range(T - 1, -1, -1):
            running_g = buf_rewards[:, t_step, :] + gamma * running_g
            buf_returns[:, t_step, :] = running_g

        flat_obs = torch.from_numpy(buf_obs.reshape(b_steps, n_agents, obs_dim))
        flat_masks = torch.from_numpy(buf_masks.reshape(b_steps, n_agents, n_actions))
        flat_acts = torch.from_numpy(buf_actions.reshape(b_steps, n_agents))
        flat_rets = torch.from_numpy(buf_returns.reshape(b_steps, n_agents))

        if shared_network:
            all_obs = flat_obs.reshape(b_steps * n_agents, obs_dim)
            all_masks = flat_masks.reshape(b_steps * n_agents, n_actions)
            all_acts = flat_acts.reshape(b_steps * n_agents)
            all_rets = flat_rets.reshape(b_steps * n_agents)
            _reinforce_update_single_net(
                p_net=policies[0],
                v_net=values[0],
                p_opt=policy_opts[0],
                v_opt=value_opts[0],
                obs_b=all_obs,
                masks_b=all_masks,
                acts_b=all_acts,
                rets_b=all_rets,
                entropy_coef=entropy_coef,
                max_grad_norm=max_grad_norm,
                value_updates=value_updates_per_batch,
            )
        else:
            for i in range(n_agents):
                _reinforce_update_single_net(
                    p_net=policies[i],
                    v_net=values[i],
                    p_opt=policy_opts[i],
                    v_opt=value_opts[i],
                    obs_b=flat_obs[:, i],
                    masks_b=flat_masks[:, i],
                    acts_b=flat_acts[:, i],
                    rets_b=flat_rets[:, i],
                    entropy_coef=entropy_coef,
                    max_grad_norm=max_grad_norm,
                    value_updates=value_updates_per_batch,
                )

        if env_steps >= next_eval_step or env_steps >= total_steps:
            snap = _quick_eval(env_steps)
            if win_houses:
                snap["train_efficiency"] = float(np.mean(win_houses[-250:]) / max(oracle_total, 1.0))
                snap["train_trade_freq"] = float(np.mean(win_trades[-250:]))
            learning_curve.append(snap)
            while next_eval_step <= env_steps:
                next_eval_step += eval_interval

    config = {
        "algo": "reinforce",
        "n_agents": n_agents,
        "T": T,
        "kappa": kappa,
        "lam": lam,
        "contract_mode": contract_mode,
        "shared_network": shared_network,
        "seed": seed,
        "total_steps": total_steps,
        "episodes_per_batch": episodes_per_batch,
        "policy_lr": policy_lr,
        "value_lr": value_lr,
        "value_updates_per_batch": value_updates_per_batch,
        "gamma": gamma,
        "entropy_coef": entropy_coef,
        "max_grad_norm": max_grad_norm,
        "hidden_dim": hidden_dim,
    }
    checkpoint = {
        "algo": "reinforce",
        "shared_network": shared_network,
        "n_agents": n_agents,
        "obs_dim": obs_dim,
        "n_actions": n_actions,
        "hidden_dim": hidden_dim,
        "policy_state_dicts": [p.state_dict() for p in policies],
        "value_state_dicts": [v.state_dict() for v in values],
        "config": config,
    }
    return checkpoint, learning_curve


def _reinforce_update_single_net(
    p_net: PolicyNet,
    v_net: ValueNet,
    p_opt: torch.optim.Optimizer,
    v_opt: torch.optim.Optimizer,
    obs_b: torch.Tensor,
    masks_b: torch.Tensor,
    acts_b: torch.Tensor,
    rets_b: torch.Tensor,
    entropy_coef: float,
    max_grad_norm: float,
    value_updates: int,
) -> None:
    with torch.no_grad():
        baseline = v_net(obs_b)
        adv = rets_b - baseline
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)

    dist = p_net.masked_dist(obs_b, masks_b)
    log_probs = dist.log_prob(acts_b)
    entropy = dist.entropy().mean()
    policy_loss = -(log_probs * adv).mean() - entropy_coef * entropy

    p_opt.zero_grad()
    policy_loss.backward()
    nn.utils.clip_grad_norm_(p_net.parameters(), max_grad_norm)
    p_opt.step()

    for _ in range(value_updates):
        v_pred = v_net(obs_b)
        v_loss = F.mse_loss(v_pred, rets_b)
        v_opt.zero_grad()
        v_loss.backward()
        nn.utils.clip_grad_norm_(v_net.parameters(), max_grad_norm)
        v_opt.step()

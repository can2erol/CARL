"""Independent and Shared-Network Proximal Policy Optimization (PPO) with strict action masking."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from carl.algos.networks import FactoredPolicyNet, PolicyNet, ValueNet, configure_cpu_threads
from carl.baselines import PolicyFn
from carl.env import TradeEnv
from carl.evaluate import evaluate_policies, get_oracle_total_houses


def _make_policy_net(obs_dim: int, n_actions: int, hidden_dim: int, factored: bool):
    if factored:
        return FactoredPolicyNet(obs_dim=obs_dim, n_actions=n_actions, hidden_dim=hidden_dim)
    return PolicyNet(obs_dim=obs_dim, n_actions=n_actions, hidden_dim=hidden_dim)


def load_ppo_agent_policy(
    checkpoint: dict, agent_idx: int, rng: np.random.Generator
) -> PolicyFn:
    """Instantiate a frozen masked stochastic PPO PolicyFn for `agent_idx`."""
    net = _make_policy_net(
        obs_dim=int(checkpoint["obs_dim"]),
        n_actions=int(checkpoint["n_actions"]),
        hidden_dim=int(checkpoint.get("hidden_dim", 64)),
        factored=bool(checkpoint.get("factored_policy", False)),
    )
    state_dicts = checkpoint["policy_state_dicts"]
    sd = state_dicts[0] if checkpoint.get("shared_network", False) else state_dicts[agent_idx]
    net.load_state_dict(sd)
    net.eval()
    net.refresh_numpy_views()

    def _pol(env: TradeEnv, i: int, obs_i: np.ndarray, mask_i: np.ndarray) -> int:
        return net.sample_numpy(obs_i, mask_i, rng)

    return _pol


def evaluate_ppo_checkpoint(
    checkpoint: dict,
    n_episodes: int = 1000,
    eval_seed_base: int = 100_000,
) -> dict:
    cfg = checkpoint["config"]
    n_agents = int(checkpoint["n_agents"])
    rng = np.random.default_rng(eval_seed_base + 999_999)
    policies = [load_ppo_agent_policy(checkpoint, i, rng) for i in range(n_agents)]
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


def train_ppo(
    n_agents: int = 2,
    T: int = 40,
    kappa: float = 1.0,
    lam: float = 0.0,
    contract_mode: str = "open",
    shared_network: bool = False,
    factored_policy: bool = False,
    seed: int = 0,
    total_steps: int = 500_000,
    rollout_steps: int = 1280,
    lr: float = 5e-4,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    update_epochs: int = 4,
    minibatch_size: int = 256,
    clip_eps: float = 0.2,
    entropy_coef: float = 0.01,
    vf_coef: float = 0.5,
    max_grad_norm: float = 0.5,
    hidden_dim: int = 64,
    eval_interval: int = 20_000,
    eval_episodes_curve: int = 100,
) -> tuple[dict, list[dict]]:
    """Train Independent or Shared PPO for `total_steps` env steps on CPU."""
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
    policies = [
        _make_policy_net(obs_dim, n_actions, hidden_dim, factored_policy) for _ in range(n_nets)
    ]
    values = [ValueNet(obs_dim, hidden_dim) for _ in range(n_nets)]
    optimizers = [
        torch.optim.Adam(
            list(policies[k].parameters()) + list(values[k].parameters()),
            lr=lr,
            eps=1e-5,
        )
        for k in range(n_nets)
    ]

    def _quick_eval(step_num: int) -> dict:
        eval_rng = np.random.default_rng(50_000 + seed * 1000 + step_num // 1000)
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

    obs = env.reset()
    env_steps = 0

    # Rolling training stats
    win_houses: list[float] = []
    win_trades: list[int] = []
    ep_trades_cur = 0

    while env_steps < total_steps:
        b_steps = min(rollout_steps, total_steps - env_steps)
        buf_obs = np.empty((b_steps, n_agents, obs_dim), dtype=np.float32)
        buf_masks = np.empty((b_steps, n_agents, n_actions), dtype=bool)
        buf_actions = np.empty((b_steps, n_agents), dtype=np.int64)
        buf_rewards = np.empty((b_steps, n_agents), dtype=np.float32)
        buf_dones = np.empty(b_steps, dtype=bool)

        for p in policies:
            p.refresh_numpy_views()

        for s in range(b_steps):
            masks = env.get_action_masks()
            buf_obs[s] = obs
            buf_masks[s] = masks
            if shared_network:
                acts = [policies[0].sample_numpy(obs[i], masks[i], rng) for i in range(n_agents)]
            else:
                acts = [policies[i].sample_numpy(obs[i], masks[i], rng) for i in range(n_agents)]
            buf_actions[s] = acts

            obs, rewards, done, info = env.step(acts)
            buf_rewards[s] = rewards
            buf_dones[s] = done
            ep_trades_cur += len(info["trades"])

            if done:
                win_houses.append(float(info["houses"].sum()))
                win_trades.append(ep_trades_cur)
                ep_trades_cur = 0
                obs = env.reset()

        env_steps += b_steps

        # Compute GAE & old log-probs per agent stream, then optimize
        obs_t = torch.from_numpy(buf_obs)
        masks_t = torch.from_numpy(buf_masks)
        acts_t = torch.from_numpy(buf_actions)

        stream_obs_list = []
        stream_mask_list = []
        stream_act_list = []
        stream_old_logp_list = []
        stream_adv_list = []
        stream_ret_list = []

        for i in range(n_agents):
            net_idx = 0 if shared_network else i
            p_net = policies[net_idx]
            v_net = values[net_idx]

            with torch.no_grad():
                dist_old = p_net.masked_dist(obs_t[:, i], masks_t[:, i])
                old_logp_i = dist_old.log_prob(acts_t[:, i])
                vals_i = v_net(obs_t[:, i]).numpy()
                if buf_dones[-1]:
                    next_val_last = 0.0
                else:
                    next_val_last = float(v_net(torch.from_numpy(obs[i : i + 1])).item())

            adv_i = np.empty(b_steps, dtype=np.float32)
            last_gae = 0.0
            for s in range(b_steps - 1, -1, -1):
                nonterm = 0.0 if buf_dones[s] else 1.0
                next_v = next_val_last if s == b_steps - 1 else float(vals_i[s + 1])
                delta = float(buf_rewards[s, i]) + gamma * next_v * nonterm - float(vals_i[s])
                last_gae = delta + gamma * gae_lambda * nonterm * last_gae
                adv_i[s] = last_gae
            ret_i = adv_i + vals_i

            if shared_network:
                stream_obs_list.append(obs_t[:, i])
                stream_mask_list.append(masks_t[:, i])
                stream_act_list.append(acts_t[:, i])
                stream_old_logp_list.append(old_logp_i)
                stream_adv_list.append(torch.from_numpy(adv_i))
                stream_ret_list.append(torch.from_numpy(ret_i))
            else:
                _ppo_update_single_net(
                    p_net=p_net,
                    v_net=v_net,
                    opt=optimizers[i],
                    b_obs=obs_t[:, i],
                    b_masks=masks_t[:, i],
                    b_acts=acts_t[:, i],
                    b_old_logp=old_logp_i,
                    b_adv=torch.from_numpy(adv_i),
                    b_ret=torch.from_numpy(ret_i),
                    update_epochs=update_epochs,
                    minibatch_size=minibatch_size,
                    clip_eps=clip_eps,
                    entropy_coef=entropy_coef,
                    vf_coef=vf_coef,
                    max_grad_norm=max_grad_norm,
                    rng=rng,
                )

        if shared_network:
            _ppo_update_single_net(
                p_net=policies[0],
                v_net=values[0],
                opt=optimizers[0],
                b_obs=torch.cat(stream_obs_list, dim=0),
                b_masks=torch.cat(stream_mask_list, dim=0),
                b_acts=torch.cat(stream_act_list, dim=0),
                b_old_logp=torch.cat(stream_old_logp_list, dim=0),
                b_adv=torch.cat(stream_adv_list, dim=0),
                b_ret=torch.cat(stream_ret_list, dim=0),
                update_epochs=update_epochs,
                minibatch_size=minibatch_size,
                clip_eps=clip_eps,
                entropy_coef=entropy_coef,
                vf_coef=vf_coef,
                max_grad_norm=max_grad_norm,
                rng=rng,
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
        "algo": "ppo",
        "n_agents": n_agents,
        "T": T,
        "kappa": kappa,
        "lam": lam,
        "contract_mode": contract_mode,
        "shared_network": shared_network,
        "factored_policy": factored_policy,
        "seed": seed,
        "total_steps": total_steps,
        "rollout_steps": rollout_steps,
        "lr": lr,
        "gamma": gamma,
        "gae_lambda": gae_lambda,
        "update_epochs": update_epochs,
        "minibatch_size": minibatch_size,
        "clip_eps": clip_eps,
        "entropy_coef": entropy_coef,
        "vf_coef": vf_coef,
        "max_grad_norm": max_grad_norm,
        "hidden_dim": hidden_dim,
    }
    checkpoint = {
        "algo": "ppo_factored" if factored_policy else "ppo",
        "shared_network": shared_network,
        "factored_policy": factored_policy,
        "n_agents": n_agents,
        "obs_dim": obs_dim,
        "n_actions": n_actions,
        "hidden_dim": hidden_dim,
        "policy_state_dicts": [p.state_dict() for p in policies],
        "value_state_dicts": [v.state_dict() for v in values],
        "config": config,
    }
    return checkpoint, learning_curve


def _ppo_update_single_net(
    p_net: PolicyNet,
    v_net: ValueNet,
    opt: torch.optim.Optimizer,
    b_obs: torch.Tensor,
    b_masks: torch.Tensor,
    b_acts: torch.Tensor,
    b_old_logp: torch.Tensor,
    b_adv: torch.Tensor,
    b_ret: torch.Tensor,
    update_epochs: int,
    minibatch_size: int,
    clip_eps: float,
    entropy_coef: float,
    vf_coef: float,
    max_grad_norm: float,
    rng: np.random.Generator,
) -> None:
    n_total = b_obs.shape[0]
    params = list(p_net.parameters()) + list(v_net.parameters())
    for _ in range(update_epochs):
        perm = rng.permutation(n_total)
        for start in range(0, n_total, minibatch_size):
            mb_idx = perm[start : start + minibatch_size]
            if len(mb_idx) < 2:
                continue
            idx_t = torch.from_numpy(mb_idx)
            mb_obs = b_obs[idx_t]
            mb_masks = b_masks[idx_t]
            mb_acts = b_acts[idx_t]
            mb_old_logp = b_old_logp[idx_t]
            mb_adv = b_adv[idx_t]
            mb_ret = b_ret[idx_t]

            # Per-minibatch advantage standardization
            mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std(unbiased=False) + 1e-8)

            dist = p_net.masked_dist(mb_obs, mb_masks)
            new_logp = dist.log_prob(mb_acts)
            entropy = dist.entropy().mean()

            log_ratio = new_logp - mb_old_logp
            ratio = torch.exp(log_ratio)
            surr1 = ratio * mb_adv
            surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * mb_adv
            policy_loss = -torch.min(surr1, surr2).mean()

            v_pred = v_net(mb_obs)
            vf_loss = F.mse_loss(v_pred, mb_ret)

            loss = policy_loss + vf_coef * vf_loss - entropy_coef * entropy
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, max_grad_norm)
            opt.step()

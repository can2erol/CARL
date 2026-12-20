"""Independent, Shared-Network, Frame-Stacked, and Recurrent (GRU) PPO with strict action masking."""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from carl.algos.networks import (
    FactoredPolicyNet,
    GRUPolicyNet,
    GRUValueNet,
    PolicyNet,
    ValueNet,
    configure_cpu_threads,
)
from carl.baselines import PolicyFn
from carl.env import TradeEnv
from carl.evaluate import evaluate_policies, get_oracle_total_houses


def _make_policy_net(
    input_dim: int,
    n_actions: int,
    hidden_dim: int,
    factored: bool,
    recurrent: bool = False,
):
    if recurrent:
        return GRUPolicyNet(input_dim=input_dim, n_actions=n_actions, hidden_dim=hidden_dim)
    if factored:
        return FactoredPolicyNet(obs_dim=input_dim, n_actions=n_actions, hidden_dim=hidden_dim)
    return PolicyNet(obs_dim=input_dim, n_actions=n_actions, hidden_dim=hidden_dim)


def _make_value_net(input_dim: int, hidden_dim: int, recurrent: bool = False):
    if recurrent:
        return GRUValueNet(input_dim=input_dim, hidden_dim=hidden_dim)
    return ValueNet(obs_dim=input_dim, hidden_dim=hidden_dim)


def load_ppo_agent_policy(
    checkpoint: dict, agent_idx: int, rng: np.random.Generator
) -> PolicyFn:
    """Instantiate a frozen masked stochastic feedforward PPO PolicyFn for `agent_idx`."""
    input_dim = int(checkpoint.get("input_dim", checkpoint["obs_dim"]))
    net = _make_policy_net(
        input_dim=input_dim,
        n_actions=int(checkpoint["n_actions"]),
        hidden_dim=int(checkpoint.get("hidden_dim", 64)),
        factored=bool(checkpoint.get("factored_policy", False)),
        recurrent=False,
    )
    state_dicts = checkpoint["policy_state_dicts"]
    sd = state_dicts[0] if checkpoint.get("shared_network", False) else state_dicts[agent_idx]
    net.load_state_dict(sd)
    net.eval()
    net.refresh_numpy_views()

    def _pol(env: TradeEnv, i: int, obs_i: np.ndarray, mask_i: np.ndarray) -> int:
        return net.sample_numpy(obs_i, mask_i, rng)

    return _pol


def make_ppo_eval_runner(
    checkpoint: dict, rng: np.random.Generator
) -> tuple[Callable[[TradeEnv, np.ndarray, np.ndarray], list[int]], Callable[[], None]]:
    """Build stateful (joint_action_fn, reset_episode_fn) supporting MLP, Stacked-MLP, and GRU-PPO."""
    n_agents = int(checkpoint["n_agents"])
    shared = bool(checkpoint.get("shared_network", False))
    factored = bool(checkpoint.get("factored_policy", False))
    recurrent = bool(checkpoint.get("recurrent", False))
    history_k = int(checkpoint.get("history_k", 1))
    hidden_dim = int(checkpoint.get("hidden_dim", 64))
    input_dim = int(checkpoint.get("input_dim", checkpoint["obs_dim"]))
    n_actions = int(checkpoint["n_actions"])
    state_dicts = checkpoint["policy_state_dicts"]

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
        net.load_state_dict(state_dicts[k])
        net.eval()
        net.refresh_numpy_views()
        nets.append(net)

    if not recurrent and history_k == 1:
        def _reset_noop() -> None:
            pass

        def _joint_mlp(env: TradeEnv, obs: np.ndarray, masks: np.ndarray) -> list[int]:
            return [
                nets[0 if shared else i].sample_numpy(obs[i], masks[i], rng)
                for i in range(n_agents)
            ]

        return _joint_mlp, _reset_noop

    if recurrent:
        h_state = np.zeros((n_agents, hidden_dim), dtype=np.float32)
        prev_acts = np.full(n_agents, -1, dtype=np.int64)

        def _reset_gru() -> None:
            h_state.fill(0.0)
            prev_acts.fill(-1)

        def _joint_gru(env: TradeEnv, obs: np.ndarray, masks: np.ndarray) -> list[int]:
            acts: list[int] = []
            for i in range(n_agents):
                act_feat = env.encode_action_features(int(prev_acts[i]))
                x_i = np.concatenate([obs[i], act_feat])
                net = nets[0 if shared else i]
                a_i, h_next = net.step_sample_numpy(x_i, h_state[i], masks[i], rng)
                h_state[i] = h_next
                prev_acts[i] = a_i
                acts.append(a_i)
            return acts

        return _joint_gru, _reset_gru

    # Frame-Stacked MLP (history_k > 1)
    step_feat_dim = input_dim // history_k
    hist_buf = np.zeros((n_agents, history_k, step_feat_dim), dtype=np.float32)
    prev_acts = np.full(n_agents, -1, dtype=np.int64)

    def _reset_stack() -> None:
        hist_buf.fill(0.0)
        prev_acts.fill(-1)

    def _joint_stack(env: TradeEnv, obs: np.ndarray, masks: np.ndarray) -> list[int]:
        acts: list[int] = []
        for i in range(n_agents):
            act_feat = env.encode_action_features(int(prev_acts[i]))
            step_x = np.concatenate([obs[i], act_feat])
            hist_buf[i, :-1] = hist_buf[i, 1:]
            hist_buf[i, -1] = step_x
            flat_x = hist_buf[i].reshape(-1)
            net = nets[0 if shared else i]
            a_i = net.sample_numpy(flat_x, masks[i], rng)
            prev_acts[i] = a_i
            acts.append(a_i)
        return acts

    return _joint_stack, _reset_stack


def evaluate_ppo_checkpoint(
    checkpoint: dict,
    n_episodes: int = 1000,
    eval_seed_base: int = 100_000,
) -> dict:
    cfg = checkpoint["config"]
    n_agents = int(checkpoint["n_agents"])
    rng = np.random.default_rng(eval_seed_base + 999_999)
    joint_fn, reset_fn = make_ppo_eval_runner(checkpoint, rng)
    rand_roles = bool(
        cfg.get(
            "randomize_roles",
            checkpoint.get("shared_network", False) or cfg.get("partial_obs", False),
        )
    )
    return evaluate_policies(
        policies=[],
        n_episodes=n_episodes,
        eval_seed_base=eval_seed_base,
        n_agents=n_agents,
        T=int(cfg["T"]),
        kappa=float(cfg["kappa"]),
        lam=float(cfg["lam"]),
        contract_mode=str(cfg["contract_mode"]),
        randomize_roles=rand_roles,
        partial_obs=bool(cfg.get("partial_obs", False)),
        latent_partner=bool(cfg.get("latent_partner", False)),
        shock_prob=float(cfg.get("shock_prob", 0.0)),
        shock_mean_len=float(cfg.get("shock_mean_len", 4.0)),
        joint_action_fn=joint_fn,
        reset_episode_fn=reset_fn,
    )


def train_ppo(
    n_agents: int = 2,
    T: int = 40,
    kappa: float = 1.0,
    lam: float = 0.0,
    contract_mode: str = "open",
    shared_network: bool = False,
    factored_policy: bool = False,
    recurrent: bool = False,
    history_k: int = 1,
    partial_obs: bool = False,
    randomize_roles: bool | None = None,
    latent_partner: bool = False,
    shock_prob: float = 0.0,
    shock_mean_len: float = 4.0,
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
    """Train Independent or Shared PPO (Feedforward MLP, Stacked-MLP, or Recurrent GRU) on CPU."""
    configure_cpu_threads()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    if randomize_roles is None:
        randomize_roles = bool(shared_network or partial_obs)

    env = TradeEnv(
        n_agents=n_agents,
        T=T,
        kappa=kappa,
        lam=lam,
        contract_mode=contract_mode,
        randomize_roles=randomize_roles,
        partial_obs=partial_obs,
        latent_partner=latent_partner,
        shock_prob=shock_prob,
        shock_mean_len=shock_mean_len,
        seed=seed,
    )
    obs_dim = env.obs_dim
    n_actions = env.n_actions
    step_feat_dim = obs_dim + env.action_feat_dim
    if recurrent:
        input_dim = step_feat_dim
    elif history_k > 1:
        input_dim = history_k * step_feat_dim
    else:
        input_dim = obs_dim

    oracle_total = get_oracle_total_houses(
        n_agents=n_agents,
        kappa=kappa,
        T=T,
        latent_partner=latent_partner,
        shock_prob=shock_prob,
        shock_mean_len=shock_mean_len,
        n_episodes=max(eval_episodes_curve, 200),
        eval_seed_base=70_000,
    )

    n_nets = 1 if shared_network else n_agents
    policies = [
        _make_policy_net(input_dim, n_actions, hidden_dim, factored_policy, recurrent=recurrent)
        for _ in range(n_nets)
    ]
    values = [_make_value_net(input_dim, hidden_dim, recurrent=recurrent) for _ in range(n_nets)]
    optimizers = [
        torch.optim.Adam(
            list(policies[k].parameters()) + list(values[k].parameters()),
            lr=lr,
            eps=1e-5,
        )
        for k in range(n_nets)
    ]

    if recurrent:
        algo_tag = "ppo_gru"
    elif history_k > 1:
        algo_tag = f"ppo_stack{history_k}"
    elif factored_policy:
        algo_tag = "ppo_factored"
    elif not partial_obs and latent_partner:
        algo_tag = "ppo_fullobs"
    else:
        algo_tag = "ppo"

    def _quick_eval(step_num: int) -> dict:
        eval_rng = np.random.default_rng(50_000 + seed * 1000 + step_num // 1000)
        for p in policies:
            p.refresh_numpy_views()
        tmp_ckpt = {
            "n_agents": n_agents,
            "shared_network": shared_network,
            "factored_policy": factored_policy,
            "recurrent": recurrent,
            "history_k": history_k,
            "hidden_dim": hidden_dim,
            "obs_dim": obs_dim,
            "input_dim": input_dim,
            "n_actions": n_actions,
            "policy_state_dicts": [p.state_dict() for p in policies],
        }
        joint_fn, reset_fn = make_ppo_eval_runner(tmp_ckpt, eval_rng)
        res = evaluate_policies(
            policies=[],
            n_episodes=eval_episodes_curve,
            eval_seed_base=70_000,
            n_agents=n_agents,
            T=T,
            kappa=kappa,
            lam=lam,
            contract_mode=contract_mode,
            randomize_roles=bool(randomize_roles),
            partial_obs=partial_obs,
            latent_partner=latent_partner,
            shock_prob=shock_prob,
            shock_mean_len=shock_mean_len,
            joint_action_fn=joint_fn,
            reset_episode_fn=reset_fn,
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

    win_houses: list[float] = []
    win_trades: list[int] = []
    ep_trades_cur = 0

    # Stateful rollout buffers for recurrent / frame-stacked policies
    h_cur = np.zeros((n_agents, hidden_dim), dtype=np.float32)
    hist_buf = np.zeros((n_agents, max(history_k, 1), step_feat_dim), dtype=np.float32)
    prev_acts = np.full(n_agents, -1, dtype=np.int64)

    while env_steps < total_steps:
        rem = total_steps - env_steps
        if recurrent:
            n_ep_collect = max(1, int(np.ceil(min(rollout_steps, rem) / float(T))))
            b_steps = n_ep_collect * T
        else:
            b_steps = min(rollout_steps, rem)

        buf_x = np.empty((b_steps, n_agents, input_dim), dtype=np.float32)
        buf_masks = np.empty((b_steps, n_agents, n_actions), dtype=bool)
        buf_actions = np.empty((b_steps, n_agents), dtype=np.int64)
        buf_rewards = np.empty((b_steps, n_agents), dtype=np.float32)
        buf_dones = np.empty(b_steps, dtype=bool)

        for p in policies:
            p.refresh_numpy_views()

        for s in range(b_steps):
            masks = env.get_action_masks()
            buf_masks[s] = masks

            if recurrent:
                acts = []
                for i in range(n_agents):
                    act_feat = env.encode_action_features(int(prev_acts[i]))
                    x_i = np.concatenate([obs[i], act_feat])
                    buf_x[s, i] = x_i
                    net = policies[0 if shared_network else i]
                    a_i, h_next = net.step_sample_numpy(x_i, h_cur[i], masks[i], rng)
                    h_cur[i] = h_next
                    prev_acts[i] = a_i
                    acts.append(a_i)
            elif history_k > 1:
                acts = []
                for i in range(n_agents):
                    act_feat = env.encode_action_features(int(prev_acts[i]))
                    step_x = np.concatenate([obs[i], act_feat])
                    hist_buf[i, :-1] = hist_buf[i, 1:]
                    hist_buf[i, -1] = step_x
                    flat_x = hist_buf[i].reshape(-1)
                    buf_x[s, i] = flat_x
                    net = policies[0 if shared_network else i]
                    a_i = net.sample_numpy(flat_x, masks[i], rng)
                    prev_acts[i] = a_i
                    acts.append(a_i)
            else:
                buf_x[s] = obs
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
                h_cur.fill(0.0)
                hist_buf.fill(0.0)
                prev_acts.fill(-1)
                obs = env.reset()

        env_steps += b_steps

        if recurrent:
            n_eps = b_steps // T
            x_seq_all = torch.from_numpy(buf_x.reshape(n_eps, T, n_agents, input_dim))
            masks_seq_all = torch.from_numpy(buf_masks.reshape(n_eps, T, n_agents, n_actions))
            acts_seq_all = torch.from_numpy(buf_actions.reshape(n_eps, T, n_agents))
            rew_seq_all = buf_rewards.reshape(n_eps, T, n_agents)

            stream_x_list = []
            stream_m_list = []
            stream_a_list = []
            stream_lp_list = []
            stream_adv_list = []
            stream_ret_list = []

            for i in range(n_agents):
                net_idx = 0 if shared_network else i
                p_net = policies[net_idx]
                v_net = values[net_idx]
                xi = x_seq_all[:, :, i, :]
                mi = masks_seq_all[:, :, i, :]
                ai = acts_seq_all[:, :, i]

                with torch.no_grad():
                    dist_old = p_net.masked_dist_seq(xi, mi)
                    old_logp_i = dist_old.log_prob(ai)
                    vals_i = v_net.forward_seq(xi).numpy()

                adv_i = np.zeros((n_eps, T), dtype=np.float32)
                last_gae = np.zeros(n_eps, dtype=np.float32)
                for t_idx in range(T - 1, -1, -1):
                    next_v = 0.0 if t_idx == T - 1 else vals_i[:, t_idx + 1]
                    delta = rew_seq_all[:, t_idx, i] + gamma * next_v - vals_i[:, t_idx]
                    last_gae = delta + gamma * gae_lambda * last_gae
                    adv_i[:, t_idx] = last_gae
                ret_i = adv_i + vals_i

                if shared_network:
                    stream_x_list.append(xi)
                    stream_m_list.append(mi)
                    stream_a_list.append(ai)
                    stream_lp_list.append(old_logp_i)
                    stream_adv_list.append(torch.from_numpy(adv_i))
                    stream_ret_list.append(torch.from_numpy(ret_i))
                else:
                    _ppo_update_recurrent_net(
                        p_net=p_net,
                        v_net=v_net,
                        opt=optimizers[i],
                        b_x=xi,
                        b_masks=mi,
                        b_acts=ai,
                        b_old_logp=old_logp_i,
                        b_adv=torch.from_numpy(adv_i),
                        b_ret=torch.from_numpy(ret_i),
                        update_epochs=update_epochs,
                        ep_minibatch_size=max(minibatch_size // T, 2),
                        clip_eps=clip_eps,
                        entropy_coef=entropy_coef,
                        vf_coef=vf_coef,
                        max_grad_norm=max_grad_norm,
                        rng=rng,
                    )

            if shared_network:
                _ppo_update_recurrent_net(
                    p_net=policies[0],
                    v_net=values[0],
                    opt=optimizers[0],
                    b_x=torch.cat(stream_x_list, dim=0),
                    b_masks=torch.cat(stream_m_list, dim=0),
                    b_acts=torch.cat(stream_a_list, dim=0),
                    b_old_logp=torch.cat(stream_lp_list, dim=0),
                    b_adv=torch.cat(stream_adv_list, dim=0),
                    b_ret=torch.cat(stream_ret_list, dim=0),
                    update_epochs=update_epochs,
                    ep_minibatch_size=max(minibatch_size // T, 2),
                    clip_eps=clip_eps,
                    entropy_coef=entropy_coef,
                    vf_coef=vf_coef,
                    max_grad_norm=max_grad_norm,
                    rng=rng,
                )
        else:
            obs_t = torch.from_numpy(buf_x)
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
                        if history_k > 1:
                            act_feat = env.encode_action_features(int(prev_acts[i]))
                            step_x = np.concatenate([obs[i], act_feat])
                            tmp_h = hist_buf[i].copy()
                            tmp_h[:-1] = tmp_h[1:]
                            tmp_h[-1] = step_x
                            nxt_x = torch.from_numpy(tmp_h.reshape(1, -1))
                        else:
                            nxt_x = torch.from_numpy(obs[i : i + 1])
                        next_val_last = float(v_net(nxt_x).item())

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
        "algo": algo_tag,
        "n_agents": n_agents,
        "T": T,
        "kappa": kappa,
        "lam": lam,
        "contract_mode": contract_mode,
        "shared_network": shared_network,
        "factored_policy": factored_policy,
        "recurrent": recurrent,
        "history_k": history_k,
        "partial_obs": partial_obs,
        "randomize_roles": bool(randomize_roles),
        "latent_partner": latent_partner,
        "shock_prob": shock_prob,
        "shock_mean_len": shock_mean_len,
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
        "algo": algo_tag,
        "shared_network": shared_network,
        "factored_policy": factored_policy,
        "recurrent": recurrent,
        "history_k": history_k,
        "n_agents": n_agents,
        "obs_dim": obs_dim,
        "input_dim": input_dim,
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


def _ppo_update_recurrent_net(
    p_net: GRUPolicyNet,
    v_net: GRUValueNet,
    opt: torch.optim.Optimizer,
    b_x: torch.Tensor,
    b_masks: torch.Tensor,
    b_acts: torch.Tensor,
    b_old_logp: torch.Tensor,
    b_adv: torch.Tensor,
    b_ret: torch.Tensor,
    update_epochs: int,
    ep_minibatch_size: int,
    clip_eps: float,
    entropy_coef: float,
    vf_coef: float,
    max_grad_norm: float,
    rng: np.random.Generator,
) -> None:
    """Episode-sequence BPTT PPO update over (n_eps, T, ...) trajectories."""
    n_eps = b_x.shape[0]
    params = list(p_net.parameters()) + list(v_net.parameters())
    for _ in range(update_epochs):
        perm = rng.permutation(n_eps)
        for start in range(0, n_eps, ep_minibatch_size):
            mb_idx = perm[start : start + ep_minibatch_size]
            if len(mb_idx) < 1:
                continue
            idx_t = torch.from_numpy(mb_idx)
            mb_x = b_x[idx_t]
            mb_masks = b_masks[idx_t]
            mb_acts = b_acts[idx_t]
            mb_old_logp = b_old_logp[idx_t]
            mb_adv = b_adv[idx_t]
            mb_ret = b_ret[idx_t]

            mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std(unbiased=False) + 1e-8)

            dist = p_net.masked_dist_seq(mb_x, mb_masks)
            new_logp = dist.log_prob(mb_acts)
            entropy = dist.entropy().mean()

            log_ratio = new_logp - mb_old_logp
            ratio = torch.exp(log_ratio)
            surr1 = ratio * mb_adv
            surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * mb_adv
            policy_loss = -torch.min(surr1, surr2).mean()

            v_pred = v_net.forward_seq(mb_x)
            vf_loss = F.mse_loss(v_pred, mb_ret)

            loss = policy_loss + vf_coef * vf_loss - entropy_coef * entropy
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, max_grad_norm)
            opt.step()

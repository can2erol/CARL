"""Independent and Shared-Network Double DQN with strict masked targets & exploration."""

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from carl.algos.networks import NEG_INF, QNet, configure_cpu_threads
from carl.baselines import PolicyFn
from carl.env import TradeEnv
from carl.evaluate import evaluate_policies, get_oracle_total_houses


class ReplayBuffer:
    """Pre-allocated contiguous NumPy replay buffer storing masked next-state transitions."""

    def __init__(self, capacity: int, obs_dim: int, n_actions: int) -> None:
        self.capacity = int(capacity)
        self.obs = np.empty((capacity, obs_dim), dtype=np.float32)
        self.actions = np.empty(capacity, dtype=np.int64)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.next_obs = np.empty((capacity, obs_dim), dtype=np.float32)
        self.next_masks = np.empty((capacity, n_actions), dtype=bool)
        self.dones = np.empty(capacity, dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        next_mask: np.ndarray,
        done: bool,
    ) -> None:
        idx = self.ptr
        self.obs[idx] = obs
        self.actions[idx] = action
        self.rewards[idx] = reward
        self.next_obs[idx] = next_obs
        self.next_masks[idx] = next_mask
        self.dones[idx] = 1.0 if done else 0.0
        self.ptr = (idx + 1) % self.capacity
        if self.size < self.capacity:
            self.size += 1

    def sample(
        self, batch_size: int, rng: np.random.Generator
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        idxs = rng.integers(0, self.size, size=batch_size)
        return (
            torch.from_numpy(self.obs[idxs]),
            torch.from_numpy(self.actions[idxs]),
            torch.from_numpy(self.rewards[idxs]),
            torch.from_numpy(self.next_obs[idxs]),
            torch.from_numpy(self.next_masks[idxs]),
            torch.from_numpy(self.dones[idxs]),
        )


def load_dqn_agent_policy(
    checkpoint: dict, agent_idx: int, rng: np.random.Generator
) -> PolicyFn:
    """Instantiate a frozen deterministic masked greedy DQN PolicyFn for `agent_idx`."""
    net = QNet(
        obs_dim=int(checkpoint["obs_dim"]),
        n_actions=int(checkpoint["n_actions"]),
        hidden_dim=int(checkpoint.get("hidden_dim", 64)),
    )
    state_dicts = checkpoint["q_state_dicts"]
    sd = state_dicts[0] if checkpoint.get("shared_network", False) else state_dicts[agent_idx]
    net.load_state_dict(sd)
    net.eval()
    net.refresh_numpy_views()

    def _pol(env: TradeEnv, i: int, obs_i: np.ndarray, mask_i: np.ndarray) -> int:
        return net.greedy_numpy(obs_i, mask_i, rng)

    return _pol


def evaluate_dqn_checkpoint(
    checkpoint: dict,
    n_episodes: int = 1000,
    eval_seed_base: int = 100_000,
) -> dict:
    cfg = checkpoint["config"]
    n_agents = int(checkpoint["n_agents"])
    rng = np.random.default_rng(eval_seed_base + 777_777)
    policies = [load_dqn_agent_policy(checkpoint, i, rng) for i in range(n_agents)]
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


def train_dqn(
    n_agents: int = 2,
    T: int = 40,
    kappa: float = 1.0,
    lam: float = 0.0,
    contract_mode: str = "open",
    shared_network: bool = False,
    seed: int = 0,
    total_steps: int = 500_000,
    buffer_size: int = 50_000,
    batch_size: int = 128,
    warmup_steps: int = 2_000,
    update_every: int = 4,
    lr: float = 5e-4,
    gamma: float = 0.99,
    tau: float = 0.005,
    eps_start: float = 1.0,
    eps_end: float = 0.05,
    eps_decay_frac: float = 0.60,
    max_grad_norm: float = 10.0,
    hidden_dim: int = 64,
    eval_interval: int = 20_000,
    eval_episodes_curve: int = 100,
) -> tuple[dict, list[dict]]:
    """Train Independent or Shared Double DQN for `total_steps` env steps on CPU."""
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
    q_nets = [QNet(obs_dim, n_actions, hidden_dim) for _ in range(n_nets)]
    target_nets = [copy.deepcopy(q) for q in q_nets]
    for tn in target_nets:
        tn.eval()
    optimizers = [torch.optim.Adam(q.parameters(), lr=lr) for q in q_nets]
    q_params_list = [list(q.parameters()) for q in q_nets]
    t_params_list = [list(tn.parameters()) for tn in target_nets]
    buffers = [
        ReplayBuffer(buffer_size * (n_agents if shared_network else 1), obs_dim, n_actions)
        for _ in range(n_nets)
    ]

    eps_decay_steps = max(int(total_steps * eps_decay_frac), 1)

    def _quick_eval(step_num: int) -> dict:
        eval_rng = np.random.default_rng(40_000 + seed * 1000 + step_num // 1000)
        for q in q_nets:
            q.refresh_numpy_views()

        def _make_pol(idx: int) -> PolicyFn:
            net = q_nets[0] if shared_network else q_nets[idx]
            return lambda e, i, o, m: net.greedy_numpy(o, m, eval_rng)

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
    masks = env.get_action_masks()
    win_houses: list[float] = []
    win_trades: list[int] = []
    ep_tr = 0
    dummy_terminal_mask = np.ones(n_actions, dtype=bool)

    for step in range(1, total_steps + 1):
        frac = min(1.0, float(step - 1) / float(eps_decay_steps))
        eps = eps_start + frac * (eps_end - eps_start)

        actions = [0] * n_agents
        for i in range(n_agents):
            if rng.random() < eps:
                valid = np.flatnonzero(masks[i])
                actions[i] = int(rng.choice(valid))
            else:
                q_net = q_nets[0] if shared_network else q_nets[i]
                actions[i] = q_net.greedy_numpy(obs[i], masks[i], rng)

        next_obs, rewards, done, info = env.step(actions)
        ep_tr += len(info["trades"])

        if done:
            next_masks = np.broadcast_to(dummy_terminal_mask, (n_agents, n_actions))
        else:
            next_masks = env.get_action_masks()

        for i in range(n_agents):
            b_idx = 0 if shared_network else i
            buffers[b_idx].add(
                obs=obs[i],
                action=actions[i],
                reward=float(rewards[i]),
                next_obs=next_obs[i],
                next_mask=next_masks[i],
                done=done,
            )

        if done:
            win_houses.append(float(info["houses"].sum()))
            win_trades.append(ep_tr)
            ep_tr = 0
            obs = env.reset()
            masks = env.get_action_masks()
        else:
            obs = next_obs
            masks = next_masks

        if step >= warmup_steps and step % update_every == 0:
            for k in range(n_nets):
                if buffers[k].size < batch_size:
                    continue
                b_obs, b_acts, b_rews, b_nobs, b_nmasks, b_dones = buffers[k].sample(
                    batch_size, rng
                )
                q_net = q_nets[k]
                t_net = target_nets[k]
                opt = optimizers[k]

                with torch.no_grad():
                    q_online_next = q_net(b_nobs).masked_fill(~b_nmasks, NEG_INF)
                    a_star = q_online_next.argmax(dim=1, keepdim=True)
                    q_target_next = t_net(b_nobs).gather(1, a_star).squeeze(1)
                    targets = b_rews + gamma * (1.0 - b_dones) * q_target_next

                q_pred = q_net(b_obs).gather(1, b_acts.unsqueeze(1)).squeeze(1)
                loss = F.smooth_l1_loss(q_pred, targets)

                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(q_params_list[k], max_grad_norm)
                opt.step()

                # Polyak soft update in single fused C++ foreach call
                with torch.no_grad():
                    torch._foreach_lerp_(t_params_list[k], q_params_list[k], tau)

        if step >= next_eval_step or step == total_steps:
            snap = _quick_eval(step)
            if win_houses:
                snap["train_efficiency"] = float(np.mean(win_houses[-250:]) / max(oracle_total, 1.0))
                snap["train_trade_freq"] = float(np.mean(win_trades[-250:]))
            learning_curve.append(snap)
            while next_eval_step <= step:
                next_eval_step += eval_interval

    config = {
        "algo": "dqn",
        "n_agents": n_agents,
        "T": T,
        "kappa": kappa,
        "lam": lam,
        "contract_mode": contract_mode,
        "shared_network": shared_network,
        "seed": seed,
        "total_steps": total_steps,
        "buffer_size": buffer_size,
        "batch_size": batch_size,
        "warmup_steps": warmup_steps,
        "update_every": update_every,
        "lr": lr,
        "gamma": gamma,
        "tau": tau,
        "eps_start": eps_start,
        "eps_end": eps_end,
        "eps_decay_frac": eps_decay_frac,
        "max_grad_norm": max_grad_norm,
        "hidden_dim": hidden_dim,
    }
    checkpoint = {
        "algo": "dqn",
        "shared_network": shared_network,
        "n_agents": n_agents,
        "obs_dim": obs_dim,
        "n_actions": n_actions,
        "hidden_dim": hidden_dim,
        "q_state_dicts": [q.state_dict() for q in q_nets],
        "config": config,
    }
    return checkpoint, learning_curve

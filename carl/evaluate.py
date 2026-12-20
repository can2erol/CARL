"""Frozen-checkpoint & baseline evaluation suite (1,000 fixed-seed episodes)."""

from __future__ import annotations

from typing import Callable

import numpy as np

from carl.baselines import PolicyFn, oracle_1_1_policy
from carl.env import STONE, WOOD, TradeEnv

PRICE_CLASSES: tuple[str, ...] = ("1:1", "5:4", "3:2", "2:1")

# Cache exact Oracle total houses per deterministic setting
_ORACLE_TOTAL_CACHE: dict[tuple, float] = {}
_ORACLE_EP_ARRAY_CACHE: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}


def get_oracle_episode_houses(
    n_agents: int = 2,
    kappa: float = 1.0,
    T: int = 40,
    randomize_roles: bool = False,
    latent_partner: bool = False,
    shock_prob: float = 0.0,
    shock_mean_len: float = 4.0,
    n_episodes: int = 1000,
    eval_seed_base: int = 100_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (oracle_ep_houses, is_comp_mask) under exact Common Random Numbers."""
    if not latent_partner and shock_prob <= 0.0:
        tot = get_oracle_total_houses(n_agents=n_agents, kappa=kappa, T=T)
        return np.full(n_episodes, tot, dtype=np.float64), np.ones(n_episodes, dtype=bool)

    key = (
        int(n_agents),
        round(float(kappa), 6),
        int(T),
        bool(randomize_roles),
        bool(latent_partner),
        round(float(shock_prob), 6),
        round(float(shock_mean_len), 6),
        int(n_episodes),
        int(eval_seed_base),
    )
    if key not in _ORACLE_EP_ARRAY_CACHE:
        mode = "open" if n_agents == 2 else "open_3p"
        env = TradeEnv(
            n_agents=n_agents,
            T=T,
            kappa=kappa,
            lam=0.0,
            contract_mode=mode,
            randomize_roles=randomize_roles,
            partial_obs=False,
            latent_partner=latent_partner,
            shock_prob=shock_prob,
            shock_mean_len=shock_mean_len,
            seed=eval_seed_base,
        )
        ep_h = np.zeros(n_episodes, dtype=np.float64)
        ep_comp = np.ones(n_episodes, dtype=bool)
        for ep in range(n_episodes):
            obs = env.reset(seed=eval_seed_base + ep)
            ep_comp[ep] = bool(env.is_complementary)
            done = False
            while not done:
                masks = env.get_action_masks()
                acts = [oracle_1_1_policy(env, i, obs[i], masks[i]) for i in range(n_agents)]
                obs, _, done, _ = env.step(acts)
            ep_h[ep] = float(env.houses.sum())
        _ORACLE_EP_ARRAY_CACHE[key] = (ep_h, ep_comp)
    return _ORACLE_EP_ARRAY_CACHE[key]


def get_oracle_total_houses(
    n_agents: int = 2,
    kappa: float = 1.0,
    T: int = 40,
    randomize_roles: bool = False,
    latent_partner: bool = False,
    shock_prob: float = 0.0,
    shock_mean_len: float = 4.0,
    n_episodes: int = 1000,
    eval_seed_base: int = 100_000,
) -> float:
    if latent_partner or shock_prob > 0.0:
        arr, _ = get_oracle_episode_houses(
            n_agents=n_agents,
            kappa=kappa,
            T=T,
            randomize_roles=randomize_roles,
            latent_partner=latent_partner,
            shock_prob=shock_prob,
            shock_mean_len=shock_mean_len,
            n_episodes=n_episodes,
            eval_seed_base=eval_seed_base,
        )
        return float(arr.mean())
    key = (int(n_agents), round(float(kappa), 6), int(T))
    if key not in _ORACLE_TOTAL_CACHE:
        mode = "open" if n_agents == 2 else "open_3p"
        env = TradeEnv(
            n_agents=n_agents,
            T=T,
            kappa=kappa,
            lam=0.0,
            contract_mode=mode,
            randomize_roles=False,
            seed=0,
        )
        obs = env.reset(seed=0)
        done = False
        while not done:
            masks = env.get_action_masks()
            acts = [oracle_1_1_policy(env, i, obs[i], masks[i]) for i in range(n_agents)]
            obs, _, done, _ = env.step(acts)
        _ORACLE_TOTAL_CACHE[key] = float(env.houses.sum())
    return _ORACLE_TOTAL_CACHE[key]


def _gini(values: np.ndarray) -> float:
    total = float(values.sum())
    if total <= 0.0:
        return 0.0
    n = len(values)
    diffs = np.abs(values[:, None] - values[None, :]).sum()
    return float(diffs / (2.0 * n * total))


def evaluate_policies(
    policies: list[PolicyFn] | PolicyFn,
    n_episodes: int = 1000,
    eval_seed_base: int = 100_000,
    n_agents: int = 2,
    T: int = 40,
    kappa: float = 1.0,
    lam: float = 0.0,
    contract_mode: str = "open",
    randomize_roles: bool = False,
    partial_obs: bool = False,
    latent_partner: bool = False,
    shock_prob: float = 0.0,
    shock_mean_len: float = 4.0,
    joint_action_fn: Callable[[TradeEnv, np.ndarray, np.ndarray], list[int] | np.ndarray] | None = None,
    reset_episode_fn: Callable[[], None] | None = None,
) -> dict:
    """Evaluate frozen policies over `n_episodes` episodes with deterministic per-episode seeds."""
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
        seed=eval_seed_base,
    )
    oracle_ep_houses, _ = get_oracle_episode_houses(
        n_agents=n_agents,
        kappa=kappa,
        T=T,
        randomize_roles=randomize_roles,
        latent_partner=latent_partner,
        shock_prob=shock_prob,
        shock_mean_len=shock_mean_len,
        n_episodes=n_episodes,
        eval_seed_base=eval_seed_base,
    )
    oracle_total = float(oracle_ep_houses.mean())

    if joint_action_fn is None:
        if callable(policies):
            pol_list = [policies] * n_agents
        else:
            pol_list = list(policies)
            if len(pol_list) != n_agents:
                raise ValueError(f"Expected {n_agents} policies, got {len(pol_list)}")

        def _joint_fn(e: TradeEnv, obs_arr: np.ndarray, mask_arr: np.ndarray) -> list[int]:
            return [pol_list[i](e, i, obs_arr[i], mask_arr[i]) for i in range(n_agents)]

        joint_action_fn = _joint_fn

    ep_total_houses = np.zeros(n_episodes, dtype=np.float64)
    ep_agent_houses = np.zeros((n_episodes, n_agents), dtype=np.float64)
    ep_agent_returns = np.zeros((n_episodes, n_agents), dtype=np.float64)
    ep_wood_role_houses = np.zeros(n_episodes, dtype=np.float64)
    ep_stone_role_houses = np.zeros(n_episodes, dtype=np.float64)

    ep_inequality = np.zeros(n_episodes, dtype=np.float64)
    ep_gini = np.zeros(n_episodes, dtype=np.float64)
    ep_spec_idx = np.zeros(n_episodes, dtype=np.float64)
    ep_spec_by_agent = np.zeros((n_episodes, n_agents), dtype=np.float64)
    ep_trades = np.zeros(n_episodes, dtype=np.float64)
    ep_offers = np.zeros(n_episodes, dtype=np.float64)

    wood_wins = 0
    stone_wins = 0
    ties = 0
    agent_wins = np.zeros(n_agents, dtype=np.float64)

    price_counts = {cls: 0 for cls in PRICE_CLASSES}
    all_class_counts: dict[str, int] = {}
    exact_price_counts: dict[str, int] = {}
    trade_prices_list: list[float] = []
    ir_compliant_trades = 0
    total_wood_vol = 0.0
    total_stone_vol = 0.0
    c_adv = 1.0 + float(kappa)

    direction_counts = {"with_advantage": 0, "against_advantage": 0, "neutral": 0}
    partner_counts = np.zeros((n_agents, n_agents), dtype=np.float64)

    midgame_trades = 0  # t in [1, 35] (35 steps)
    endgame_trades = 0  # t in [36, 39] (4 steps)
    ep_is_comp = np.ones(n_episodes, dtype=bool)

    for ep in range(n_episodes):
        obs = env.reset(seed=eval_seed_base + ep)
        if reset_episode_fn is not None:
            reset_episode_fn()
        ep_is_comp[ep] = bool(env.is_complementary)
        done = False
        adv_gathers = np.zeros(n_agents, dtype=np.float64)
        ep_ret = np.zeros(n_agents, dtype=np.float64)
        n_tr_ep = 0
        n_off_ep = 0

        while not done:
            masks = env.get_action_masks()
            actions = joint_action_fn(env, obs, masks)
            # Enforce mask safety check during evaluation
            for i in range(n_agents):
                if not masks[i, int(actions[i])]:
                    raise AssertionError(
                        f"Policy selected masked-out invalid action {actions[i]} for agent {i} at t={env.t}"
                    )
            obs, rewards, done, info = env.step(actions)
            ep_ret += rewards

            gather = info["gather"]
            roles = info["roles"]
            for i in range(n_agents):
                if int(gather[i]) == int(roles[i]):
                    adv_gathers[i] += 1.0

            reg_off = info["registered_offers"]
            n_off_ep += int(np.count_nonzero(reg_off))

            for tr in info["trades"]:
                n_tr_ep += 1
                cls = tr["price_class"]
                if cls in price_counts:
                    price_counts[cls] += 1
                all_class_counts[cls] = all_class_counts.get(cls, 0) + 1
                p_val = float(tr["price"])
                p_key = f"{p_val:.4f}"
                exact_price_counts[p_key] = exact_price_counts.get(p_key, 0) + 1
                trade_prices_list.append(p_val)
                total_wood_vol += float(tr.get("wood_amt", 0.0))
                total_stone_vol += float(tr.get("stone_amt", 0.0))

                g_a = p_val - (1.0 / c_adv)
                g_b = 1.0 - (p_val / c_adv)
                if (g_a - lam * g_b) > -1e-9 and (g_b - lam * g_a) > -1e-9 and abs(lam - 1.0) > 1e-9:
                    ir_compliant_trades += 1

                d = tr["direction"]
                direction_counts[d] = direction_counts.get(d, 0) + 1
                partner_counts[tr["proposer"], tr["responder"]] += 1.0
                step_t = int(tr["t"])
                if 1 <= step_t <= 35:
                    midgame_trades += 1
                elif 36 <= step_t < T:
                    endgame_trades += 1

        h = env.houses.copy()
        ep_agent_houses[ep] = h
        ep_total_houses[ep] = float(h.sum())
        ep_agent_returns[ep] = ep_ret

        roles = env.roles
        wood_mask = roles == WOOD
        stone_mask = roles == STONE
        ep_wood_role_houses[ep] = float(h[wood_mask].mean()) if np.any(wood_mask) else np.nan
        ep_stone_role_houses[ep] = float(h[stone_mask].mean()) if np.any(stone_mask) else np.nan

        max_h = float(h.max())
        winners = np.flatnonzero(np.isclose(h, max_h))
        if len(winners) == 1:
            w_idx = int(winners[0])
            agent_wins[w_idx] += 1.0
            if int(roles[w_idx]) == WOOD:
                wood_wins += 1
            else:
                stone_wins += 1
        else:
            ties += 1

        if n_agents == 2:
            ep_inequality[ep] = float(abs(h[0] - h[1]) / max(float(h[0] + h[1]), 1.0))
        else:
            ep_inequality[ep] = _gini(h)
        ep_gini[ep] = _gini(h)

        spec_per_agent = adv_gathers / float(T)
        ep_spec_by_agent[ep] = spec_per_agent
        ep_spec_idx[ep] = float(spec_per_agent.mean())
        ep_trades[ep] = float(n_tr_ep)
        ep_offers[ep] = float(n_off_ep)

    total_trades = int(ep_trades.sum())
    total_offers = int(ep_offers.sum())
    accept_rate = float(total_trades / total_offers) if total_offers > 0 else 0.0

    price_dist = {
        cls: (float(price_counts[cls]) / float(total_trades) if total_trades > 0 else 0.0)
        for cls in PRICE_CLASSES
    }
    price_freq_per_ep = {
        cls: float(price_counts[cls]) / float(n_episodes) for cls in PRICE_CLASSES
    }
    direction_dist = {
        k: (float(v) / float(total_trades) if total_trades > 0 else 0.0)
        for k, v in direction_counts.items()
    }

    midgame_steps = max(min(T - 1, 35), 1)
    endgame_steps = max(T - 36, 1)
    midgame_rate = float(midgame_trades) / float(n_episodes * midgame_steps)
    endgame_rate = float(endgame_trades) / float(n_episodes * endgame_steps)

    partner_matrix_per_ep = (partner_counts / float(n_episodes)).tolist()
    partner_matrix_share = (
        (partner_counts / float(total_trades)).tolist()
        if total_trades > 0
        else np.zeros((n_agents, n_agents)).tolist()
    )

    ep_efficiency = ep_total_houses / np.maximum(oracle_ep_houses, 1.0)
    overall_efficiency = float(ep_total_houses.sum() / max(float(oracle_ep_houses.sum()), 1.0))

    comp_mask = ep_is_comp
    same_mask = ~ep_is_comp
    comp_eff = (
        float(ep_total_houses[comp_mask].sum() / max(float(oracle_ep_houses[comp_mask].sum()), 1.0))
        if np.any(comp_mask)
        else 0.0
    )
    same_eff = (
        float(ep_total_houses[same_mask].sum() / max(float(oracle_ep_houses[same_mask].sum()), 1.0))
        if np.any(same_mask)
        else 0.0
    )

    def _stats(arr: np.ndarray) -> dict[str, float]:
        q25, q50, q75 = np.percentile(arr, [25, 50, 75])
        return {
            "mean": float(arr.mean()),
            "std": float(arr.std()),
            "median": float(q50),
            "iqr": float(q75 - q25),
            "q25": float(q25),
            "q75": float(q75),
        }

    exact_price_dist = {
        k: float(v) / float(total_trades)
        for k, v in sorted(exact_price_counts.items(), key=lambda kv: float(kv[0]))
    } if total_trades > 0 else {}
    all_class_dist = {
        k: float(v) / float(total_trades)
        for k, v in sorted(all_class_counts.items(), key=lambda kv: -kv[1])
    } if total_trades > 0 else {}
    ir_compliant_share = (
        float(ir_compliant_trades) / float(total_trades) if total_trades > 0 else 0.0
    )
    prices_arr = np.array(trade_prices_list, dtype=np.float64) if trade_prices_list else np.array([])
    wood_role_mean = (
        float(np.nanmean(ep_wood_role_houses)) if not np.all(np.isnan(ep_wood_role_houses)) else 0.0
    )
    stone_role_mean = (
        float(np.nanmean(ep_stone_role_houses)) if not np.all(np.isnan(ep_stone_role_houses)) else 0.0
    )

    return {
        "n_episodes": int(n_episodes),
        "n_agents": int(n_agents),
        "T": int(T),
        "kappa": float(kappa),
        "lam": float(lam),
        "contract_mode": contract_mode,
        "partial_obs": bool(partial_obs),
        "latent_partner": bool(latent_partner),
        "shock_prob": float(shock_prob),
        "shock_mean_len": float(shock_mean_len),
        "oracle_total_houses": float(oracle_total),
        "efficiency": overall_efficiency,
        "efficiency_stats": _stats(ep_efficiency),
        "complementary_efficiency": comp_eff,
        "same_role_efficiency": same_eff,
        "complementary_spec_idx": float(ep_spec_idx[comp_mask].mean()) if np.any(comp_mask) else 0.0,
        "same_role_spec_idx": float(ep_spec_idx[same_mask].mean()) if np.any(same_mask) else 0.0,
        "complementary_trade_freq": float(ep_trades[comp_mask].mean()) if np.any(comp_mask) else 0.0,
        "same_role_trade_freq": float(ep_trades[same_mask].mean()) if np.any(same_mask) else 0.0,
        "total_houses": float(ep_total_houses.mean()),
        "total_houses_stats": _stats(ep_total_houses),
        "houses_per_agent": [float(x) for x in ep_agent_houses.mean(axis=0)],
        "houses_wood_spec": wood_role_mean,
        "houses_stone_spec": stone_role_mean,
        "returns_per_agent": [float(x) for x in ep_agent_returns.mean(axis=0)],
        "win_prob": {
            "wood_spec": float(wood_wins) / float(n_episodes),
            "stone_spec": float(stone_wins) / float(n_episodes),
            "tie_rate": float(ties) / float(n_episodes),
            "by_agent": [float(x) / float(n_episodes) for x in agent_wins],
        },
        "inequality": float(ep_inequality.mean()),
        "inequality_stats": _stats(ep_inequality),
        "gini": float(ep_gini.mean()),
        "specialization_idx": float(ep_spec_idx.mean()),
        "specialization_stats": _stats(ep_spec_idx),
        "specialization_by_agent": [float(x) for x in ep_spec_by_agent.mean(axis=0)],
        "trade_freq": float(ep_trades.mean()),
        "trade_freq_stats": _stats(ep_trades),
        "wood_vol_per_ep": float(total_wood_vol) / float(n_episodes),
        "stone_vol_per_ep": float(total_stone_vol) / float(n_episodes),
        "offers_per_ep": float(ep_offers.mean()),
        "accept_rate": accept_rate,
        "price_dist": price_dist,
        "all_class_dist": all_class_dist,
        "exact_price_dist": exact_price_dist,
        "ir_compliant_share": ir_compliant_share,
        "mean_trade_price": float(prices_arr.mean()) if len(prices_arr) > 0 else 0.0,
        "std_trade_price": float(prices_arr.std()) if len(prices_arr) > 0 else 0.0,
        "price_freq_per_ep": price_freq_per_ep,
        "direction_dist": direction_dist,
        "partner_matrix_per_ep": partner_matrix_per_ep,
        "partner_matrix_share": partner_matrix_share,
        "endgame_trade_rate": {
            "midgame_trades_per_step": midgame_rate,
            "endgame_trades_per_step": endgame_rate,
            "endgame_to_midgame_ratio": (
                float(endgame_rate / midgame_rate) if midgame_rate > 1e-12 else 0.0
            ),
        },
    }

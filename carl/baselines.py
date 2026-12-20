"""Scripted analytical baselines for CARL (Random, Autarky, Cooperative Oracle)."""

from __future__ import annotations

from typing import Callable

import numpy as np

from carl.env import ACCEPT, DENY, STONE, WOOD, TradeEnv

PolicyFn = Callable[[TradeEnv, int, np.ndarray, np.ndarray], int]


def make_random_policy(seed: int = 0) -> PolicyFn:
    """Uniform random policy strictly over valid masked actions."""
    rng = np.random.default_rng(seed)

    def policy(env: TradeEnv, agent_i: int, obs_i: np.ndarray, mask_i: np.ndarray) -> int:
        valid = np.flatnonzero(mask_i)
        return int(rng.choice(valid))

    return policy


def autarky_policy(env: TradeEnv, agent_i: int, obs_i: np.ndarray, mask_i: np.ndarray) -> int:
    """Never propose or accept (NONE, DENY). Gather scarcer resource; ties -> advantaged resource."""
    w = float(env.inv[agent_i, WOOD])
    s = float(env.inv[agent_i, STONE])
    if w < s - 1e-9:
        g = WOOD
    elif s < w - 1e-9:
        g = STONE
    else:
        g = WOOD if env.kappa == 0.0 else int(env.roles[agent_i])
    return env.encode_action(g, 0, DENY)


def _find_1_1_offer_idx(env: TradeEnv, agent_i: int, give_res: int, target_partner: int | None = None) -> int:
    """Return offer_idx for 1:1 giving `give_res` (to `target_partner` in 3p), or 0 if unavailable."""
    for off_idx in range(1, env.n_offers):
        if env._offer_price_class[off_idx] != "1:1":
            continue
        if int(env._offer_give_res[off_idx]) != give_res:
            continue
        if env.n_agents == 3 and target_partner is not None:
            if env.target_partner_of_offer(agent_i, off_idx) != target_partner:
                continue
        return off_idx
    return 0


def oracle_1_1_policy(env: TradeEnv, agent_i: int, obs_i: np.ndarray, mask_i: np.ndarray) -> int:
    """Cooperative 1:1 Oracle.

    - For N=2: 100% specialization on advantaged resource; both agents symmetrically propose
      and accept valid 1:1 trades (achieves exact 40.0 houses/agent at T=40, kappa=1).
    - For N=3: Exact LP social-planner ceiling (106.0 total houses at T=40, kappa=1):
      Stone Monopolist and primary Wood Specialist execute bilateral 1:1 specialization & trade
      (40 + 40 = 80 houses), while secondary Wood Specialist runs Autarky (26 houses).
    """
    if env.n_agents == 3:
        mono = env.stone_spec
        primary_ws = env.wood_spec
        if agent_i != mono and agent_i != primary_ws:
            return autarky_policy(env, agent_i, obs_i, mask_i)
        partner = mono if agent_i == primary_ws else primary_ws
        adv_res = int(env.roles[agent_i])
        slot = env.partners[agent_i].index(partner)
        resp_accept = slot + 1
        p_off = int(env.pending[partner])
        can_accept_1_1 = (
            p_off != 0
            and env.target_partner_of_offer(partner, p_off) == agent_i
            and env._offer_price_class[p_off] == "1:1"
            and bool(mask_i[env.encode_action(adv_res, 0, resp_accept)])
        )
        resp = resp_accept if can_accept_1_1 else DENY
        off_1_1 = _find_1_1_offer_idx(env, agent_i, adv_res, target_partner=partner)
        if off_1_1 != 0 and bool(mask_i[env.encode_action(adv_res, off_1_1, resp)]):
            return env.encode_action(adv_res, off_1_1, resp)
        return env.encode_action(adv_res, 0, resp)

    # N = 2 symmetric bilateral Oracle (falls back to exact LP-optimal Autarky if roles are non-complementary)
    partner = 1 - agent_i
    if int(env.roles[agent_i]) == int(env.roles[partner]):
        return autarky_policy(env, agent_i, obs_i, mask_i)
    adv_res = int(env.roles[agent_i])
    p_off = int(env.pending[partner])
    can_accept_1_1 = (
        p_off != 0
        and env._offer_price_class[p_off] == "1:1"
        and bool(mask_i[env.encode_action(adv_res, 0, ACCEPT)])
    )
    resp = ACCEPT if can_accept_1_1 else DENY
    off_1_1 = _find_1_1_offer_idx(env, agent_i, adv_res)
    if off_1_1 != 0 and bool(mask_i[env.encode_action(adv_res, off_1_1, resp)]):
        return env.encode_action(adv_res, off_1_1, resp)
    return env.encode_action(adv_res, 0, resp)


def unilateral_oracle_1_1_policy(
    env: TradeEnv, agent_i: int, obs_i: np.ndarray, mask_i: np.ndarray
) -> int:
    """Unilateral 1:1 Oracle (only Wood Specialist proposes 1W:1S; Stone Specialist accepts).

    Achieves 39.0 houses/agent over T=40, kappa=1 due to 1-step initial offer latency with
    at most 1 unit traded per step. Useful as an analytical reference in unit tests.
    """
    adv_res = int(env.roles[agent_i])
    if agent_i == env.wood_spec:
        off_1_1 = _find_1_1_offer_idx(env, agent_i, WOOD)
        if off_1_1 != 0 and bool(mask_i[env.encode_action(adv_res, off_1_1, DENY)]):
            return env.encode_action(adv_res, off_1_1, DENY)
        return env.encode_action(adv_res, 0, DENY)
    else:
        partner = env.wood_spec
        p_off = int(env.pending[partner])
        can_accept = (
            p_off != 0
            and env._offer_price_class[p_off] == "1:1"
            and bool(mask_i[env.encode_action(adv_res, 0, ACCEPT)])
        )
        return env.encode_action(adv_res, 0, ACCEPT if can_accept else DENY)


def theoretical_ir_window(kappa: float, lam: float) -> tuple[float, float]:
    """Return myopic/continuation individual-rationality price interval (p_min, p_max)
    for Stone-per-Wood price p under comparative advantage kappa and competition lam.
    """
    c = 1.0 + float(kappa)
    lam = float(lam)
    p_min = (1.0 + lam * c) / (c + lam)
    p_max = (c + lam) / (1.0 + lam * c)
    return p_min, p_max


def theoretical_lambda_cutoff(kappa: float, price_p: float) -> float:
    """Return exact critical lambda* above which price_p violates individual rationality."""
    c = 1.0 + float(kappa)
    p = float(price_p)
    if p >= 1.0:
        # p <= (c + lam) / (1 + lam * c)  =>  lam * (p * c - 1) <= c - p
        denom = p * c - 1.0
        if denom <= 0:
            return 1.0
        return (c - p) / denom
    else:
        # p >= (1 + lam * c) / (c + lam)  =>  lam * (c - p) <= p * c - 1
        denom = c - p
        if denom <= 0:
            return 1.0
        return (p * c - 1.0) / denom

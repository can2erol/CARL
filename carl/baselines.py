"""Scripted baselines (see CLAUDE.md, "Baselines").

Scripted policies read the env's true state (including env.wood_spec), not the obs.
Each policy is a function (env, i) -> action int.
"""

import numpy as np

from carl.env import OFFERS, STONE, WOOD, TradeEnv, encode_action


def _advantaged(env, i):
    """Agent i's advantaged resource. At kappa=0 roles are nominal."""
    return WOOD if i == env.wood_spec else STONE


def make_random_policy(seed=0):
    rng = np.random.default_rng(seed)

    def policy(env, i):
        return int(rng.integers(44))

    return policy


def autarky_policy(env, i):
    """Never trade; gather what you hold less of (start-of-step inventory).
    Ties: advantaged resource, or wood when kappa=0."""
    wood, stone = env.inv[i]
    if wood < stone:
        g = WOOD
    elif stone < wood:
        g = STONE
    else:
        g = WOOD if env.kappa == 0 else _advantaged(env, i)
    return encode_action(g, 0, 0)


def specialize_trade_policy(env, i):
    """Gather advantaged resource. Wood specialist posts offer 1 iff projected
    end-of-step wood - stone >= 2; stone specialist always accepts."""
    g = _advantaged(env, i)
    if i != env.wood_spec:
        return encode_action(g, 0, 1)

    # Project to end of this step: gather, own pending trade executes, build.
    inv = env.inv[i].copy()
    inv[g] += int(round(env.prod[i, g]))
    k = env.pending[i]
    if k != 0:
        give_r, give_q, get_r, get_q, _ = OFFERS[k]
        partner_inv = env.inv[1 - i].copy()
        partner_inv[_advantaged(env, 1 - i)] += int(round(env.prod[1 - i, _advantaged(env, 1 - i)]))
        if inv[give_r] >= give_q and partner_inv[get_r] >= get_q:
            inv[give_r] -= give_q
            inv[get_r] += get_q
    inv -= inv.min()
    offer = 1 if inv[WOOD] - inv[STONE] >= 2 else 0
    return encode_action(g, offer, 0)


def run_episode(env, policy):
    """Play one episode with `policy` for both agents. Returns (houses, step infos)."""
    env.reset()
    infos = []
    done = False
    while not done:
        actions = [policy(env, 0), policy(env, 1)]
        _, _, done, info = env.step(actions)
        infos.append(info)
    return env.houses.copy(), infos


if __name__ == "__main__":
    T = 40
    for kappa in (1.0, 0.0):
        env = TradeEnv(kappa=kappa, T=T, seed=0)
        rand = make_random_policy(0)
        rand_h = np.mean([run_episode(env, rand)[0] for _ in range(1000)], axis=0)
        print(f"kappa={kappa:g}, T={T}")
        for name, pol in [("autarky", autarky_policy),
                          ("specialize+trade", specialize_trade_policy)]:
            h, infos = run_episode(env, pol)
            n_trades = sum(len(x["trades"]) for x in infos)
            print(f"  {name:18s} houses/agent = {h.tolist()}  trades = {n_trades}")
        print(f"  {'random (1000 eps)':18s} houses/agent = {rand_h.round(2).tolist()}")

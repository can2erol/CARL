"""Step 0 tests (CLAUDE.md, "Step 0 tests"), T = 40."""

import numpy as np
import pytest

from carl.baselines import (autarky_policy, make_random_policy, run_episode,
                            specialize_trade_policy)
from carl.env import (N_ACTIONS, OBS_DIM, STONE, WOOD, TradeEnv, decode_action,
                      encode_action)

T = 40


def houses(kappa, policy, seed=0):
    return run_episode(TradeEnv(kappa=kappa, T=T, seed=seed), policy)[0]


# --------------------------------------------------------------- baselines
@pytest.mark.parametrize("seed", range(4))  # covers both role assignments
def test_autarky_kappa1(seed):
    assert houses(1.0, autarky_policy, seed).tolist() == [26, 26]


@pytest.mark.parametrize("seed", range(4))
def test_specialize_trade_kappa1(seed):
    assert houses(1.0, specialize_trade_policy, seed).tolist() == [39, 39]


@pytest.mark.parametrize("seed", range(4))
def test_kappa0_no_gains_from_trade(seed):
    aut = houses(0.0, autarky_policy, seed)
    st = houses(0.0, specialize_trade_policy, seed)
    assert aut.tolist() == [20, 20]
    assert st.tolist() == [19, 19]


def test_random_well_below_specialize_trade():
    # Random roughly ties autarky (~27): accidental trades (~7/episode) help a lot.
    env = TradeEnv(kappa=1.0, T=T, seed=0)
    pol = make_random_policy(0)
    mean = np.mean([run_episode(env, pol)[0].mean() for _ in range(200)])
    assert mean < 0.8 * 39


def test_random_no_trade_below_autarky():
    env = TradeEnv(kappa=1.0, T=T, seed=0)
    rng = np.random.default_rng(0)
    pol = lambda e, i: encode_action(int(rng.integers(2)), 0, 0)
    mean = np.mean([run_episode(env, pol)[0].mean() for _ in range(200)])
    assert mean < 0.85 * 26


# --------------------------------------------------------------- mechanics
def test_trades_conserve_resources():
    """Over random play: total resources change only by gathering and building."""
    env = TradeEnv(kappa=1.0, T=T, seed=1)
    rng = np.random.default_rng(1)
    n_trades = 0
    for _ in range(200):
        env.reset()
        done = False
        while not done:
            actions = rng.integers(N_ACTIONS, size=2)
            inv0, h0 = env.inv.copy(), env.houses.copy()
            gathered = np.zeros(2, dtype=np.int64)
            for i, a in enumerate(actions):
                g = decode_action(a)[0]
                gathered[g] += int(round(env.prod[i, g]))
            _, _, done, info = env.step(actions)
            built = (env.houses - h0).sum()
            assert np.array_equal(env.inv.sum(axis=0), inv0.sum(axis=0) + gathered - built)
            assert (env.inv >= 0).all()
            n_trades += len(info["trades"])
    assert n_trades > 0  # the check actually exercised trades


def _set_state(env, inv, pending=(0, 0)):
    env.inv[:] = np.array(inv)
    env.pending[:] = np.array(pending)


def test_unaffordable_offer_is_noop():
    env = TradeEnv(kappa=1.0, T=T, seed=0)
    env.reset()
    ws, ss = env.wood_spec, 1 - env.wood_spec
    # Wood specialist offers 5W -> 4S but only has 1 wood (+2 gathered = 3 < 5).
    inv = np.zeros((2, 2), dtype=np.int64)
    inv[ws] = [1, 0]
    inv[ss] = [0, 10]
    pending = [0, 0]
    pending[ws] = 7
    _set_state(env, inv, pending)
    acts = [0, 0]
    acts[ws] = encode_action(WOOD, 0, 0)
    acts[ss] = encode_action(STONE, 0, 1)  # partner accepts
    _, _, _, info = env.step(acts)
    assert info["trades"] == []
    assert env.inv[ws].tolist() == [3, 0]
    assert env.inv[ss].tolist() == [0, 12]


def test_partner_cannot_afford_is_noop():
    env = TradeEnv(kappa=1.0, T=T, seed=0)
    env.reset()
    # Agent 0 offers 1W -> 1S; agent 1 has no stone and gathers wood.
    _set_state(env, [[5, 0], [0, 0]], pending=[1, 0])
    _, _, _, info = env.step([encode_action(WOOD, 0, 0), encode_action(WOOD, 0, 1)])
    assert info["trades"] == []


def test_offer_requires_accept_and_expires():
    env = TradeEnv(kappa=1.0, T=T, seed=0)
    env.reset()
    _set_state(env, [[5, 0], [0, 5]], pending=[1, 0])
    _, _, _, info = env.step([encode_action(WOOD, 0, 0), encode_action(STONE, 0, 0)])
    assert info["trades"] == []
    assert env.pending.tolist() == [0, 0]  # expired, nothing new posted


def test_trade_executes_and_builds():
    env = TradeEnv(kappa=1.0, T=T, seed=0)
    env.reset()
    ws, ss = env.wood_spec, 1 - env.wood_spec
    inv = np.zeros((2, 2), dtype=np.int64)
    inv[ws] = [2, 0]
    inv[ss] = [0, 2]
    pending = [0, 0]
    pending[ws] = 1
    _set_state(env, inv, pending)
    acts = [0, 0]
    acts[ws] = encode_action(WOOD, 0, 0)
    acts[ss] = encode_action(STONE, 0, 1)
    _, rewards, _, info = env.step(acts)
    assert len(info["trades"]) == 1
    tr = info["trades"][0]
    assert tr["proposer"] == ws and tr["price_class"] == "1:1"
    assert tr["direction"] == "with_advantage"
    assert env.houses.tolist() == [1, 1]
    assert env.inv[ws].tolist() == [2, 0] and env.inv[ss].tolist() == [0, 2]
    assert rewards.tolist() == [1.0, 1.0]  # lam = 0


def test_offers_resolve_sequentially():
    """Agent 0's trade resolves first and can make agent 1's unaffordable."""
    env = TradeEnv(kappa=0.0, T=T, seed=0)
    env.reset()
    # Both offer 1W->1S... agent 0 offers 1S->1W (offer 2), agent 1 offers 1S->1W too.
    # Agent 0 has 1 stone pre-gather; gathers stone -> 2. Agent 1 has 1 wood, gathers stone.
    _set_state(env, [[0, 1], [1, 0]], pending=[2, 2])
    _, _, _, info = env.step([encode_action(STONE, 0, 1), encode_action(STONE, 0, 1)])
    # Agent 0's trade: 0 gives 1S, gets 1W from agent 1 (who has 1W) -> executes.
    # Agent 1's trade: 1 gives 1S, gets 1W from agent 0 -> agent 0 now has 1W -> executes.
    assert [t["proposer"] for t in info["trades"]] == [0, 1]
    # Now a case where the first trade drains the second: agent 1 has 1W only.
    env.reset()
    _set_state(env, [[0, 0], [1, 0]], pending=[2, 1])
    # Agent 0 gathers stone (1S). Offer 0: 0 gives 1S gets 1W -> executes; agent 1 has 0W.
    # Offer 1: agent 1 gives 1W -> cannot afford anymore.
    _, _, _, info = env.step([encode_action(STONE, 0, 1), encode_action(STONE, 0, 1)])
    assert [t["proposer"] for t in info["trades"]] == [0]


def test_rewards_lambda():
    for lam in (-1.0, 0.5, 1.0):
        env = TradeEnv(kappa=1.0, lam=lam, T=T, seed=0)
        env.reset()
        _set_state(env, [[0, 1], [0, 0]])
        # Agent 0 gathers wood -> builds 1 house; agent 1 builds nothing.
        _, r, _, _ = env.step([encode_action(WOOD, 0, 0), encode_action(WOOD, 0, 0)])
        assert r.tolist() == [1.0, -lam]
    # lam = -1: both agents always receive the same reward
    env = TradeEnv(kappa=1.0, lam=-1.0, T=T, seed=0)
    env.reset()
    rng = np.random.default_rng(0)
    done = False
    while not done:
        _, r, done, _ = env.step(rng.integers(N_ACTIONS, size=2))
        assert r[0] == r[1]


# --------------------------------------------------------------- roles & obs
def test_roles_randomized_and_obs_reflects_role():
    env = TradeEnv(kappa=1.0, T=T, seed=0)
    seen = set()
    for _ in range(50):
        obs = env.reset()
        assert obs.shape == (2, OBS_DIM)
        ws = env.wood_spec
        seen.add(ws)
        # own prod (wood, stone) at [4:6], partner prod at [6:8], scaled by 1/(1+kappa)
        assert obs[ws, 4:6].tolist() == [1.0, 0.5]
        assert obs[1 - ws, 4:6].tolist() == [0.5, 1.0]
        assert obs[ws, 6:8].tolist() == [0.5, 1.0]
    assert seen == {0, 1}


def test_obs_layout_and_episode_end():
    env = TradeEnv(kappa=1.0, T=T, seed=0)
    env.reset()
    obs, _, done, _ = env.step([encode_action(WOOD, 3, 0), encode_action(STONE, 0, 0)])
    assert not done
    assert obs[0, 10] == pytest.approx(1 / T)
    assert obs[0, 22 + 3] == 1.0 and obs[0, 11:22].sum() == 1.0 and obs[0, 11] == 1.0
    assert obs[1, 11 + 3] == 1.0 and obs[1, 22] == 1.0
    for _ in range(T - 1):
        _, _, done, _ = env.step([0, 0])
    assert done
    with pytest.raises(RuntimeError):
        env.step([0, 0])


def test_action_roundtrip():
    for a in range(N_ACTIONS):
        assert encode_action(*decode_action(a)) == a
    assert decode_action(43) == (1, 10, 1)

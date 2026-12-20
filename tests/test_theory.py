"""Step 0 Analytical Baselines, Environment Mechanics & Theoretical Cutoff Unit Tests."""

from __future__ import annotations

import numpy as np
import pytest

from carl.baselines import (
    autarky_policy,
    make_random_policy,
    oracle_1_1_policy,
    theoretical_ir_window,
    theoretical_lambda_cutoff,
    unilateral_oracle_1_1_policy,
)
from carl.env import ACCEPT, DENY, OBS_DIM_2P, OBS_DIM_3P, STONE, WOOD, TradeEnv
from carl.evaluate import evaluate_policies


def test_step0_1000_episodes_baselines_kappa1():
    """Run 1,000 episodes (T=40, kappa=1) of Random, Autarky, and Cooperative Oracle (1:1)
    and assert theoretical targets.
    """
    res_rand = evaluate_policies(
        make_random_policy(seed=42),
        n_episodes=1000,
        T=40,
        kappa=1.0,
        lam=0.0,
        contract_mode="open",
    )
    res_aut = evaluate_policies(
        autarky_policy,
        n_episodes=1000,
        T=40,
        kappa=1.0,
        lam=0.0,
        contract_mode="open",
    )
    res_orc = evaluate_policies(
        oracle_1_1_policy,
        n_episodes=1000,
        T=40,
        kappa=1.0,
        lam=0.0,
        contract_mode="open",
    )
    res_uni = evaluate_policies(
        unilateral_oracle_1_1_policy,
        n_episodes=100,
        T=40,
        kappa=1.0,
        lam=0.0,
        contract_mode="open",
    )

    # 1. Autarky: asymptotic (1+kappa)/(2+kappa) = 2/3 -> 26.67, integer discretization = 26.0/agent
    assert res_aut["houses_per_agent"] == [26.0, 26.0]
    assert res_aut["trade_freq"] == 0.0
    assert 0.30 <= res_aut["specialization_idx"] <= 0.36

    # 2. Cooperative Oracle (1:1): bilateral achieves exact 40.0/agent; unilateral achieves 39.0/agent
    assert res_orc["houses_per_agent"] == [40.0, 40.0]
    assert res_orc["efficiency"] == pytest.approx(1.0)
    assert res_orc["specialization_idx"] == pytest.approx(1.0)
    assert res_orc["accept_rate"] == pytest.approx(1.0)
    assert res_orc["price_dist"]["1:1"] == pytest.approx(1.0)
    assert res_uni["houses_per_agent"] == [39.0, 39.0]

    # 3. Masked Random: strictly empirical floor well below Oracle (and below Autarky!)
    rand_mean_per_agent = np.mean(res_rand["houses_per_agent"])
    assert rand_mean_per_agent < 26.0
    assert res_rand["efficiency"] < res_aut["efficiency"] < res_orc["efficiency"]


def test_zero_gain_control_kappa0():
    """At kappa=0 (no comparative advantage), Oracle_1_1 cannot beat Autarky (20.0 houses/agent)."""
    res_aut = evaluate_policies(autarky_policy, n_episodes=100, T=40, kappa=0.0, lam=0.0)
    res_orc = evaluate_policies(oracle_1_1_policy, n_episodes=100, T=40, kappa=0.0, lam=0.0)
    assert res_aut["houses_per_agent"] == [20.0, 20.0]
    assert res_orc["houses_per_agent"] == [20.0, 20.0]
    assert res_aut["efficiency"] == pytest.approx(1.0)


def test_theoretical_myopic_cutoffs():
    """Verify closed-form IR price window and exact critical lambda* cutoffs at kappa=1."""
    # Cutoffs: 3:2 (p=1.5 or 2/3) -> 0.25; 5:4 (p=1.25 or 0.8) -> 0.50; 1:1 (p=1.0) -> 1.00
    assert theoretical_lambda_cutoff(1.0, 1.5) == pytest.approx(0.25)
    assert theoretical_lambda_cutoff(1.0, 2.0 / 3.0) == pytest.approx(0.25)
    assert theoretical_lambda_cutoff(1.0, 1.25) == pytest.approx(0.50)
    assert theoretical_lambda_cutoff(1.0, 0.80) == pytest.approx(0.50)
    assert theoretical_lambda_cutoff(1.0, 1.00) == pytest.approx(1.00)

    # Check window boundaries directly
    p_min_025, p_max_025 = theoretical_ir_window(1.0, 0.25)
    assert p_min_025 == pytest.approx(2.0 / 3.0)
    assert p_max_025 == pytest.approx(1.5)

    p_min_050, p_max_050 = theoretical_ir_window(1.0, 0.50)
    assert p_min_050 == pytest.approx(0.8)
    assert p_max_050 == pytest.approx(1.25)

    p_min_100, p_max_100 = theoretical_ir_window(1.0, 1.00)
    assert p_min_100 == pytest.approx(1.0)
    assert p_max_100 == pytest.approx(1.0)


def test_within_step_ordering_prevents_overswap_bug():
    """Regression test for the Resolve -> Gather -> Auto-Build ordering.

    When two agents hold (2W, 0S) and (0W, 2S) with bilateral 1:1 pending offers,
    resolving BEFORE gathering swaps (2W <-> 2S) -> (0W, 2S) & (2W, 0S), then gathering
    (+2W / +2S) produces (2W, 2S) each -> both auto-build 2 houses (not 0!).
    """
    env = TradeEnv(n_agents=2, T=40, kappa=1.0, lam=0.0, contract_mode="open", seed=0)
    env.reset(seed=0)

    # Step 0: both gather advantaged resource and propose 1:1
    a0 = env.encode_action(WOOD, 1, DENY)   # 1W:1S
    a1 = env.encode_action(STONE, 2, DENY)  # 1S:1W
    _, r0, _, info0 = env.step([a0, a1])
    assert r0.tolist() == [0.0, 0.0]
    assert env.pending.tolist() == [1, 2]
    assert env.inv[0].tolist() == [2.0, 0.0]
    assert env.inv[1].tolist() == [0.0, 2.0]

    # Step 1: both accept and gather advantaged resource -> must build 2 houses each!
    b0 = env.encode_action(WOOD, 0, ACCEPT)
    b1 = env.encode_action(STONE, 0, ACCEPT)
    _, r1, _, info1 = env.step([b0, b1])
    assert len(info1["trades"]) == 2
    assert env.houses.tolist() == [2.0, 2.0]
    assert r1.tolist() == [2.0, 2.0]
    assert env.inv.tolist() == [[0.0, 0.0], [0.0, 0.0]]


def test_strict_action_masking_invariants():
    """Verify ACCEPT masking, terminal t=T-1 offer masking, and post-build affordability masking."""
    for mode, expected_n_actions in [
        ("open", 28),
        ("fixed_1_1", 12),
        ("fixed_5_4", 20),
        ("fixed_3_2", 20),
    ]:
        env = TradeEnv(n_agents=2, T=40, kappa=1.0, contract_mode=mode, seed=0)
        obs = env.reset(seed=0)
        assert obs.shape == (2, OBS_DIM_2P)
        assert env.n_actions == expected_n_actions

        # At t=0 with no pending offers, NO action with resp_idx == ACCEPT may be valid
        for i in range(2):
            m = env.get_action_mask(i)
            assert m.any()
            for a in np.flatnonzero(m):
                g, off, resp = env.decode_action(a)
                assert resp == DENY
                # In fixed_5_4 at t=0 (inv=0, max gather=2), 4- or 5-unit offers cannot be afforded!
                if mode == "fixed_5_4":
                    assert off == 0

    # At t = T - 1, ALL non-NONE offers must be masked False
    env = TradeEnv(n_agents=2, T=40, kappa=1.0, contract_mode="open", seed=0)
    env.reset(seed=0)
    for _ in range(39):
        masks = env.get_action_masks()
        acts = [autarky_policy(env, i, np.zeros(OBS_DIM_2P), masks[i]) for i in range(2)]
        env.step(acts)
    assert env.t == 39
    for i in range(2):
        m = env.get_action_mask(i)
        for a in np.flatnonzero(m):
            _, off, _ = env.decode_action(a)
            assert off == 0


def test_obs_markov_distinguishes_own_pending_offer():
    """Ensure o_{t+1} distinguishes proposing an offer vs proposing NONE (1-step DQN Markov test)."""
    env_none = TradeEnv(n_agents=2, T=40, kappa=1.0, contract_mode="open", seed=0)
    env_prop = TradeEnv(n_agents=2, T=40, kappa=1.0, contract_mode="open", seed=0)
    env_none.reset(seed=0)
    env_prop.reset(seed=0)

    obs_none, _, _, _ = env_none.step(
        [env_none.encode_action(WOOD, 0, DENY), env_none.encode_action(STONE, 0, DENY)]
    )
    obs_prop, _, _, _ = env_prop.step(
        [env_prop.encode_action(WOOD, 1, DENY), env_prop.encode_action(STONE, 0, DENY)]
    )
    # Agent 0's own observation MUST differ between pending=NONE and pending=1W:1S
    assert not np.allclose(obs_none[0], obs_prop[0])
    assert obs_none[0, 18] == 1.0 and obs_prop[0, 19] == 1.0


def test_resource_conservation_2p_and_3p():
    """Over 200 episodes of masked random play in both 2p and 3p, resources are strictly conserved."""
    for n_agents, mode in [(2, "open"), (2, "fixed_5_4"), (3, "open_3p")]:
        env = TradeEnv(n_agents=n_agents, T=40, kappa=1.0, lam=0.3, contract_mode=mode, seed=7)
        pol = make_random_policy(seed=7)
        total_trades = 0
        for ep in range(200):
            obs = env.reset(seed=ep)
            if n_agents == 3:
                assert obs.shape == (3, OBS_DIM_3P)
                assert env.n_actions == 54
            done = False
            while not done:
                inv_before = env.inv.copy()
                h_before = env.houses.copy()
                masks = env.get_action_masks()
                acts = [pol(env, i, obs[i], masks[i]) for i in range(n_agents)]
                gathered = np.zeros(2, dtype=np.float64)
                for i, a in enumerate(acts):
                    g, _, _ = env.decode_action(a)
                    gathered[g] += env.prod[i, g]
                obs, _, done, info = env.step(acts)
                built_total = float((env.houses - h_before).sum())
                expected_inv_sum = inv_before.sum(axis=0) + gathered - built_total
                assert np.allclose(env.inv.sum(axis=0), expected_inv_sum)
                assert (env.inv >= -1e-9).all()
                total_trades += len(info["trades"])
        assert total_trades > 0


def test_3p_monopolist_rewards_and_oracle():
    """Verify 3-agent reward formula r_i = dh_i - (lam / 2) * sum_{j != i} dh_j and 3p Oracle."""
    env = TradeEnv(n_agents=3, T=40, kappa=1.0, lam=0.5, contract_mode="open_3p", seed=0)
    env.reset(seed=0)
    assert env.roles.tolist() == [WOOD, WOOD, STONE]
    # Give Agent 2 (1W, 0S) so gathering STONE builds 1 house while Agents 0, 1 build 0
    env.inv[2] = [1.0, 0.0]
    acts = [
        env.encode_action(WOOD, 0, DENY),
        env.encode_action(WOOD, 0, DENY),
        env.encode_action(STONE, 0, DENY),
    ]
    _, rewards, _, _ = env.step(acts)
    # Agent 2 built 1; others built 0 -> r_2 = 1.0, r_0 = r_1 = -0.5 * (1 / 2) = -0.25
    assert np.allclose(rewards, [-0.25, -0.25, 1.0])

    res_orc_3p = evaluate_policies(
        oracle_1_1_policy, n_episodes=20, n_agents=3, T=40, kappa=1.0, lam=0.0, contract_mode="open_3p"
    )
    assert res_orc_3p["total_houses"] == pytest.approx(106.0)
    assert res_orc_3p["efficiency"] == pytest.approx(1.0)


def test_unrestricted_5_env_and_factored_policy():
    """Verify unrestricted_5 (51 offers, 204 actions, obs_dim=21 numerical quantities) & FactoredPolicyNet."""
    import torch
    from carl.algos.networks import FactoredPolicyNet
    from carl.env import OBS_DIM_UNRESTRICTED_2P

    env = TradeEnv(n_agents=2, T=40, kappa=1.0, lam=0.0, contract_mode="unrestricted_5", seed=0)
    obs = env.reset(seed=0)
    assert env.n_offers == 51
    assert env.n_actions == 204
    assert obs.shape == (2, OBS_DIM_UNRESTRICTED_2P)

    # Check Oracle_1_1 still achieves exact 40.0 houses/agent in unrestricted_5
    res_orc = evaluate_policies(
        oracle_1_1_policy, n_episodes=20, n_agents=2, T=40, kappa=1.0, lam=0.0, contract_mode="unrestricted_5"
    )
    assert res_orc["houses_per_agent"] == [40.0, 40.0]
    assert res_orc["ir_compliant_share"] == pytest.approx(1.0)

    # Check numerical quantity encoding when Agent 0 posts 2W:3S (g=2, r=3 -> idx = 1 + (2-1)*5 + (3-1) = 8)
    env.reset(seed=0)
    env.inv[0] = [3.0, 0.0]
    off_2w_3s = env.offer_names.index("2W:3S")
    obs_next, _, _, _ = env.step([env.encode_action(WOOD, off_2w_3s, DENY), env.encode_action(STONE, 0, DENY)])
    # Agent 1 sees incoming offer from partner 0 at obs_next[1, 11:16] = [1.0, 2/5, 0, 0, 3/5]
    assert np.allclose(obs_next[1, 11:16], [1.0, 0.4, 0.0, 0.0, 0.6])
    # Agent 0 sees own pending offer at obs_next[0, 16:21] = [1.0, 2/5, 0, 0, 3/5]
    assert np.allclose(obs_next[0, 16:21], [1.0, 0.4, 0.0, 0.0, 0.6])

    # Check FactoredPolicyNet logit composition matches exact 204-action broadcasting
    net = FactoredPolicyNet(obs_dim=OBS_DIM_UNRESTRICTED_2P, n_actions=204)
    obs_t = torch.from_numpy(obs_next)
    logits = net(obs_t)
    assert logits.shape == (2, 204)
    rng = np.random.default_rng(0)
    mask = env.get_action_mask(0)
    sampled = net.sample_numpy(obs_next[0], mask, rng)
    assert bool(mask[sampled])


def test_pomdp_no_leakage_and_markov_droughts():
    """Verify POMDP obs/mask leak zero hidden partner state or own history, and Markov shocks match stationarity."""
    from carl.env import OBS_DIM_POMDP_2P

    env_a = TradeEnv(
        n_agents=2,
        T=40,
        kappa=1.0,
        lam=0.0,
        contract_mode="open",
        partial_obs=True,
        latent_partner=True,
        shock_prob=0.30,
        shock_mean_len=4.0,
        seed=0,
    )
    env_b = TradeEnv(
        n_agents=2,
        T=40,
        kappa=1.0,
        lam=0.0,
        contract_mode="open",
        partial_obs=True,
        latent_partner=True,
        shock_prob=0.30,
        shock_mean_len=4.0,
        seed=1,
    )
    env_a.reset(seed=0)
    env_b.reset(seed=1)

    # Force identical ego inventory for Agent 0, while flipping BOTH own role and hidden partner state
    for e in (env_a, env_b):
        e.t = 12
        e.inv[0] = [2.0, 0.0]
        e.pending[1] = 0

    env_a.roles[0] = WOOD
    env_a.prod[0] = [2.0, 1.0]
    env_a.roles[1] = STONE
    env_a.prod[1] = [1.0, 2.0]
    env_a.inv[1] = [0.0, 7.0]
    env_a.houses[:] = [11.0, 12.0]
    env_a.pending[0] = 1  # pending 1W:1S

    env_b.roles[0] = STONE
    env_b.prod[0] = [1.0, 2.0]
    env_b.roles[1] = WOOD
    env_b.prod[1] = [2.0, 1.0]
    env_b.inv[1] = [5.0, 0.0]
    env_b.houses[:] = [3.0, 4.0]
    env_b.pending[0] = 0  # no pending offer

    obs_a = env_a._get_obs()
    obs_b = env_b._get_obs()
    assert obs_a.shape == (2, OBS_DIM_POMDP_2P)
    assert np.allclose(obs_a[0], obs_b[0])
    assert np.array_equal(env_a.get_action_mask(0), env_b.get_action_mask(0))

    # Check stationary Markov drought rate (~0.30) and persistence across 400 episodes
    shocks = []
    run_lengths = []
    for ep in range(400):
        env_a.reset(seed=10_000 + ep)
        s_mat = env_a._ep_shocks
        shocks.append(s_mat.mean())
        for col in range(2):
            cur = 0
            for val in s_mat[:, col]:
                if val:
                    cur += 1
                elif cur > 0:
                    run_lengths.append(cur)
                    cur = 0
            if cur > 0:
                run_lengths.append(cur)
    assert 0.27 <= float(np.mean(shocks)) <= 0.33
    assert float(np.mean(run_lengths)) > 2.8

    # Check regime-aware Full-Info Oracle achieves efficiency=1.0 (80 complementary, 52 same-role) at shock=0
    res_orc = evaluate_policies(
        oracle_1_1_policy,
        n_episodes=200,
        n_agents=2,
        T=40,
        kappa=1.0,
        lam=0.0,
        contract_mode="open",
        partial_obs=False,
        latent_partner=True,
        shock_prob=0.0,
    )
    assert res_orc["efficiency"] == pytest.approx(1.0)
    assert res_orc["complementary_efficiency"] == pytest.approx(1.0)
    assert res_orc["same_role_efficiency"] == pytest.approx(1.0)


def test_gru_numpy_matches_torch_and_train_ppo_variants():
    """Verify NumPy single-step GRU matches torch.nn.GRU to 1e-5 across 40 steps and PPO variants run cleanly."""
    import torch
    from carl.algos.networks import GRUPolicyNet
    from carl.algos.ppo import evaluate_ppo_checkpoint, train_ppo

    torch.manual_seed(42)
    net = GRUPolicyNet(input_dim=23, n_actions=28, hidden_dim=64)
    with torch.no_grad():
        net.gru.bias_ih_l0.normal_(0.0, 0.25)
        net.gru.bias_hh_l0.normal_(0.0, 0.25)
    net.refresh_numpy_views()

    rng = np.random.default_rng(7)
    x_np = rng.standard_normal((40, 23)).astype(np.float32)
    logits_t, h_seq_t = net.forward_seq(torch.from_numpy(x_np[None, :, :]))
    logits_t_np = logits_t[0].detach().numpy()
    h_t_np = h_seq_t[0].detach().numpy()

    h_cur = np.zeros(64, dtype=np.float32)
    for t_idx in range(40):
        l_step, h_cur = net.step_numpy(x_np[t_idx], h_cur)
        assert np.allclose(l_step, logits_t_np[t_idx], atol=1e-5)
        assert np.allclose(h_cur, h_t_np[t_idx], atol=1e-5)

    for rec, hk in ((True, 1), (False, 3)):
        ckpt, curve = train_ppo(
            n_agents=2,
            T=40,
            kappa=1.0,
            lam=0.0,
            contract_mode="open",
            recurrent=rec,
            history_k=hk,
            partial_obs=True,
            latent_partner=True,
            shock_prob=0.25,
            seed=0,
            total_steps=320,
            rollout_steps=160,
            eval_interval=160,
            eval_episodes_curve=20,
        )
        assert len(curve) >= 2
        ev = evaluate_ppo_checkpoint(ckpt, n_episodes=20)
        assert 0.3 <= ev["efficiency"] <= 1.05

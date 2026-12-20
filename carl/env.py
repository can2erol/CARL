"""Multi-Agent Ricardian Trade RL Environment (2-player & 3-player, restricted & unrestricted).

Implements exact within-step execution ordering:
  1. Resolve pending offers from t-1 (before gathering, preventing auto-build overswap bugs)
  2. Execute gather actions
  3. Auto-build houses: built_i = floor(min(inv_W[i], inv_S[i]))
  4. Register new offers for t+1 (if t < T - 1 and post-build inventory >= give_amt)
  5. Compute step rewards: r_i = built_i - (lam / (N - 1)) * sum_{j != i} built_j
"""

from __future__ import annotations

import math

import numpy as np

WOOD: int = 0
STONE: int = 1
DENY: int = 0
ACCEPT: int = 1

# Base offer specs: name -> (give_res, give_amt, req_res, req_amt, price_stone_per_wood, price_class)
BASE_OFFER_SPECS: dict[str, tuple[int, int, int, int, float, str]] = {
    "1W:1S": (WOOD, 1, STONE, 1, 1.0, "1:1"),
    "1S:1W": (STONE, 1, WOOD, 1, 1.0, "1:1"),
    "3W:2S": (WOOD, 3, STONE, 2, 2.0 / 3.0, "3:2"),
    "2S:3W": (STONE, 2, WOOD, 3, 2.0 / 3.0, "3:2"),
    "2W:3S": (WOOD, 2, STONE, 3, 1.5, "3:2"),
    "3S:2W": (STONE, 3, WOOD, 2, 1.5, "3:2"),
    "5W:4S": (WOOD, 5, STONE, 4, 0.8, "5:4"),
    "4S:5W": (STONE, 4, WOOD, 5, 0.8, "5:4"),
    "4W:5S": (WOOD, 4, STONE, 5, 1.25, "5:4"),
    "5S:4W": (STONE, 5, WOOD, 4, 1.25, "5:4"),
    "2W:1S": (WOOD, 2, STONE, 1, 0.5, "2:1"),
    "1S:2W": (STONE, 1, WOOD, 2, 0.5, "2:1"),
}


def _build_unrestricted_offers(
    max_qty: int = 5,
) -> tuple[list[str | None], dict[str, tuple[int, int, int, int, float, str]]]:
    """Construct all unrestricted integer contracts (give_res, give_amt in 1..max_qty, req_amt in 1..max_qty)."""
    names: list[str | None] = [None]
    specs: dict[str, tuple[int, int, int, int, float, str]] = {}
    # 1..25: Give WOOD (1..5), Request STONE (1..5)
    for g_amt in range(1, max_qty + 1):
        for r_amt in range(1, max_qty + 1):
            name = f"{g_amt}W:{r_amt}S"
            g = math.gcd(g_amt, r_amt)
            hi, lo = max(g_amt // g, r_amt // g), min(g_amt // g, r_amt // g)
            price = float(r_amt) / float(g_amt)  # Stone per Wood
            names.append(name)
            specs[name] = (WOOD, g_amt, STONE, r_amt, price, f"{hi}:{lo}")
    # 26..50: Give STONE (1..5), Request WOOD (1..5)
    for g_amt in range(1, max_qty + 1):
        for r_amt in range(1, max_qty + 1):
            name = f"{g_amt}S:{r_amt}W"
            g = math.gcd(g_amt, r_amt)
            hi, lo = max(g_amt // g, r_amt // g), min(g_amt // g, r_amt // g)
            price = float(g_amt) / float(r_amt)  # Stone per Wood
            names.append(name)
            specs[name] = (STONE, g_amt, WOOD, r_amt, price, f"{hi}:{lo}")
    return names, specs


UNRESTRICTED_5_NAMES, UNRESTRICTED_5_SPECS = _build_unrestricted_offers(5)
ALL_OFFER_SPECS: dict[str, tuple[int, int, int, int, float, str]] = {
    **UNRESTRICTED_5_SPECS,
    **BASE_OFFER_SPECS,
}

CONTRACT_MODES_2P: dict[str, list[str | None]] = {
    "open": [None, "1W:1S", "1S:1W", "3W:2S", "2S:3W", "2W:3S", "3S:2W"],
    "fixed_1_1": [None, "1W:1S", "1S:1W"],
    "fixed_5_4": [None, "5W:4S", "4S:5W", "4W:5S", "5S:4W"],
    "fixed_3_2": [None, "3W:2S", "2S:3W", "2W:3S", "3S:2W"],
    "unrestricted_5": UNRESTRICTED_5_NAMES,
}

BASE_OFFERS_3P: list[str] = ["1W:1S", "1S:1W", "2W:1S", "1S:2W"]

OBS_DIM_2P: int = 25  # 4 inv + 4 prod + 2 houses + 1 rem_t + 7 opp_pending + 7 own_pending
OBS_DIM_UNRESTRICTED_2P: int = 21  # 4 inv + 4 prod + 2 houses + 1 rem_t + 5 opp_qty + 5 own_qty
OBS_DIM_POMDP_2P: int = 10  # 2 own_inv + 1 rem_t + 7 opp_pending (latent own & partner technology!)
OBS_DIM_POMDP_UNRESTRICTED_2P: int = 8  # 2 own_inv + 1 rem_t + 5 opp_qty
OBS_DIM_3P: int = 35  # 6 inv + 6 prod + 3 houses + 1 rem_t + 5 pA_in + 5 pB_in + 9 own_pending


class TradeEnv:
    """Ricardian gather-trade-build Markov game for N=2 or N=3 agents (MDP & POMDP modes)."""

    def __init__(
        self,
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
        seed: int = 0,
        N_agents: int | None = None,
    ) -> None:
        if N_agents is not None:
            n_agents = N_agents
        if n_agents not in (2, 3):
            raise ValueError(f"n_agents must be 2 or 3, got {n_agents}")
        if not (0.0 <= float(shock_prob) < 1.0):
            raise ValueError(f"shock_prob must be in [0.0, 1.0), got {shock_prob}")

        self.n_agents: int = int(n_agents)
        self.T: int = int(T)
        self.kappa: float = float(kappa)
        self.lam: float = float(lam)
        self.randomize_roles: bool = bool(randomize_roles)
        self.partial_obs: bool = bool(partial_obs)
        self.latent_partner: bool = bool(latent_partner)
        self.shock_prob: float = float(shock_prob)
        self.shock_mean_len: float = max(float(shock_mean_len), 1.0)
        self.rng = np.random.default_rng(seed)

        if self.n_agents == 2:
            if contract_mode not in CONTRACT_MODES_2P:
                raise ValueError(
                    f"Unknown 2p contract_mode '{contract_mode}'. "
                    f"Valid: {list(CONTRACT_MODES_2P)}"
                )
            self.contract_mode: str = contract_mode
            self.offer_names: list[str | None] = CONTRACT_MODES_2P[contract_mode]
            self.n_offers: int = len(self.offer_names)
            self.n_resp: int = 2
            if self.partial_obs:
                self.obs_dim = (
                    OBS_DIM_POMDP_UNRESTRICTED_2P
                    if contract_mode == "unrestricted_5"
                    else OBS_DIM_POMDP_2P
                )
            else:
                self.obs_dim = (
                    OBS_DIM_UNRESTRICTED_2P if contract_mode == "unrestricted_5" else OBS_DIM_2P
                )
            self.partners: list[tuple[int, ...]] = [(1,), (0,)]
        else:
            if contract_mode in ("open", "open_3p"):
                self.contract_mode = "open_3p"
            else:
                raise ValueError(
                    f"Unknown 3p contract_mode '{contract_mode}'. Valid: ['open_3p']"
                )
            # offer_idx 0 = None; 1..4 = PartnerA x BASE_OFFERS_3P; 5..8 = PartnerB x BASE_OFFERS_3P
            self.offer_names = [None]
            for slot_label in ("A", "B"):
                for base_name in BASE_OFFERS_3P:
                    self.offer_names.append(f"{slot_label}:{base_name}")
            self.n_offers = 9
            self.n_resp = 3
            self.obs_dim = OBS_DIM_3P
            self.partners = [(1, 2), (0, 2), (0, 1)]

        self.n_gather: int = 2
        self.n_actions: int = self.n_gather * self.n_offers * self.n_resp

        # Precompute offer tables for fast inner-loop lookup
        self._offer_give_res = np.zeros(self.n_offers, dtype=np.int64)
        self._offer_give_amt = np.zeros(self.n_offers, dtype=np.float64)
        self._offer_req_res = np.zeros(self.n_offers, dtype=np.int64)
        self._offer_req_amt = np.zeros(self.n_offers, dtype=np.float64)
        self._offer_price = np.zeros(self.n_offers, dtype=np.float64)
        self._offer_price_class: list[str] = [""] * self.n_offers
        self._offer_partner_slot = np.full(self.n_offers, -1, dtype=np.int64)
        self._offer_base_idx = np.zeros(self.n_offers, dtype=np.int64)

        if self.n_agents == 2:
            for idx, name in enumerate(self.offer_names):
                if name is None:
                    continue
                gr, ga, rr, ra, p, cls = ALL_OFFER_SPECS[name]
                self._offer_give_res[idx] = gr
                self._offer_give_amt[idx] = ga
                self._offer_req_res[idx] = rr
                self._offer_req_amt[idx] = ra
                self._offer_price[idx] = p
                self._offer_price_class[idx] = cls
                self._offer_partner_slot[idx] = 0
                self._offer_base_idx[idx] = idx
        else:
            for slot in range(2):
                for b_i, base_name in enumerate(BASE_OFFERS_3P):
                    idx = 1 + slot * 4 + b_i
                    gr, ga, rr, ra, p, cls = BASE_OFFER_SPECS[base_name]
                    self._offer_give_res[idx] = gr
                    self._offer_give_amt[idx] = ga
                    self._offer_req_res[idx] = rr
                    self._offer_req_amt[idx] = ra
                    self._offer_price[idx] = p
                    self._offer_price_class[idx] = cls
                    self._offer_partner_slot[idx] = slot
                    self._offer_base_idx[idx] = b_i + 1  # 1..4 for incoming one-hot

        # Precompute action decoding lookup arrays
        acts = np.arange(self.n_actions, dtype=np.int64)
        stride_g = self.n_offers * self.n_resp
        self._act_gather = acts // stride_g
        self._act_offer = (acts % stride_g) // self.n_resp
        self._act_resp = acts % self.n_resp
        self._offer_give_res_nz = self._offer_give_res[1:]
        self._offer_give_amt_nz = self._offer_give_amt[1:] - 1e-9

        # Episode state placeholders
        self.roles = np.zeros(self.n_agents, dtype=np.int64)
        self.wood_spec: int = 0
        self.stone_spec: int = 1
        self.is_complementary: bool = True
        self.prod = np.ones((self.n_agents, 2), dtype=np.float64)
        self.inv = np.zeros((self.n_agents, 2), dtype=np.float64)
        self.houses = np.zeros(self.n_agents, dtype=np.float64)
        self.pending = np.zeros(self.n_agents, dtype=np.int64)
        self._ep_shocks = np.zeros((self.T, self.n_agents), dtype=bool)
        self.action_feat_dim: int = self.n_gather + self.n_offers + self.n_resp
        self.t: int = 0
        self.done: bool = True

    # ------------------------------------------------------------------ #
    # Action encoding / decoding helpers
    # ------------------------------------------------------------------ #
    def encode_action(self, gather_idx: int, offer_idx: int, resp_idx: int) -> int:
        return (
            int(gather_idx) * (self.n_offers * self.n_resp)
            + int(offer_idx) * self.n_resp
            + int(resp_idx)
        )

    def decode_action(self, action: int) -> tuple[int, int, int]:
        a = int(action)
        if not (0 <= a < self.n_actions):
            raise ValueError(f"Action {a} out of range [0, {self.n_actions - 1}]")
        return (
            int(self._act_gather[a]),
            int(self._act_offer[a]),
            int(self._act_resp[a]),
        )

    def encode_action_features(self, action: int) -> np.ndarray:
        """Encode previous ego action into semantic one-hot sub-components (all zeros if action < 0)."""
        feat = np.zeros(self.action_feat_dim, dtype=np.float32)
        if action >= 0:
            a = int(action)
            g = int(self._act_gather[a])
            off = int(self._act_offer[a])
            rsp = int(self._act_resp[a])
            feat[g] = 1.0
            feat[self.n_gather + off] = 1.0
            feat[self.n_gather + self.n_offers + rsp] = 1.0
        return feat

    def target_partner_of_offer(self, proposer: int, offer_idx: int) -> int:
        """Return target agent index for `offer_idx > 0` proposed by `proposer`."""
        slot = int(self._offer_partner_slot[offer_idx])
        return self.partners[proposer][slot]

    def _sample_episode_shocks(self) -> None:
        """Pre-sample stationary 2-state Markov supply droughts per agent for Common Random Numbers."""
        if self.shock_prob <= 0.0:
            self._ep_shocks.fill(False)
            return
        p = self.shock_prob
        q_10 = min(1.0 / self.shock_mean_len, 1.0)
        q_01 = (p / max(1.0 - p, 1e-9)) * q_10
        if q_01 > 1.0:
            q_01 = 1.0
            q_10 = (1.0 - p) / max(p, 1e-9)

        for i in range(self.n_agents):
            in_shock = bool(self.rng.random() < p)
            self._ep_shocks[0, i] = in_shock
            for step_t in range(1, self.T):
                u = float(self.rng.random())
                if in_shock:
                    if u < q_10:
                        in_shock = False
                else:
                    if u < q_01:
                        in_shock = True
                self._ep_shocks[step_t, i] = in_shock

    # ------------------------------------------------------------------ #
    # Reset & Step
    # ------------------------------------------------------------------ #
    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        hi = 1.0 + self.kappa
        self.prod.fill(1.0)

        if self.n_agents == 2:
            if self.latent_partner:
                r0 = int(self.rng.integers(2))
                r1 = int(self.rng.integers(2))
                self.roles[0] = r0
                self.roles[1] = r1
                self.prod[0, r0] = hi
                self.prod[1, r1] = hi
                self.is_complementary = bool(r0 != r1)
                if r0 != r1:
                    self.wood_spec = 0 if r0 == WOOD else 1
                    self.stone_spec = 1 - self.wood_spec
                else:
                    self.wood_spec = 0
                    self.stone_spec = 1
            else:
                if self.randomize_roles:
                    ws = int(self.rng.integers(2))
                else:
                    ws = 0
                ss = 1 - ws
                self.wood_spec = ws
                self.stone_spec = ss
                self.roles[ws] = WOOD
                self.roles[ss] = STONE
                self.prod[ws, WOOD] = hi
                self.prod[ss, STONE] = hi
                self.is_complementary = True
        else:
            if self.randomize_roles:
                mono = int(self.rng.integers(3))
            else:
                mono = 2
            self.stone_spec = mono
            self.wood_spec = 0 if mono != 0 else 1
            for i in range(3):
                if i == mono:
                    self.roles[i] = STONE
                    self.prod[i, STONE] = hi
                else:
                    self.roles[i] = WOOD
                    self.prod[i, WOOD] = hi
            self.is_complementary = True

        self._sample_episode_shocks()
        self.inv.fill(0.0)
        self.houses.fill(0.0)
        self.pending.fill(0)
        self.t = 0
        self.done = False
        return self._get_obs()

    def step(self, actions: list[int] | np.ndarray) -> tuple[np.ndarray, np.ndarray, bool, dict]:
        if self.done:
            raise RuntimeError("step() called on finished episode; call reset() first.")
        if len(actions) != self.n_agents:
            raise ValueError(f"Expected {self.n_agents} actions, got {len(actions)}")

        gather = np.empty(self.n_agents, dtype=np.int64)
        propose = np.empty(self.n_agents, dtype=np.int64)
        respond = np.empty(self.n_agents, dtype=np.int64)
        for i in range(self.n_agents):
            a = int(actions[i])
            if not (0 <= a < self.n_actions):
                raise ValueError(f"Action {a} out of range [0, {self.n_actions - 1}]")
            gather[i] = self._act_gather[a]
            propose[i] = self._act_offer[a]
            respond[i] = self._act_resp[a]

        step_t = self.t

        # 1. Resolve Pending Offers from t-1 (BEFORE gather & auto-build)
        candidates: list[tuple[int, int, int]] = []
        if self.n_agents == 2:
            for prop in range(2):
                off_idx = int(self.pending[prop])
                resp_agent = 1 - prop
                if off_idx != 0 and respond[resp_agent] == ACCEPT:
                    candidates.append((prop, resp_agent, off_idx))
            if len(candidates) == 2 and int(self.rng.integers(2)) == 1:
                candidates.reverse()
        else:
            for resp_agent in range(3):
                r_choice = int(respond[resp_agent])
                if r_choice == 0:
                    continue
                prop = self.partners[resp_agent][r_choice - 1]
                off_idx = int(self.pending[prop])
                if off_idx != 0 and self.target_partner_of_offer(prop, off_idx) == resp_agent:
                    candidates.append((prop, resp_agent, off_idx))
            if len(candidates) > 1:
                order = self.rng.permutation(len(candidates))
                candidates = [candidates[k] for k in order]

        trades: list[dict] = []
        eps = 1e-9
        for prop, resp_agent, off_idx in candidates:
            gr = int(self._offer_give_res[off_idx])
            ga = float(self._offer_give_amt[off_idx])
            rr = int(self._offer_req_res[off_idx])
            ra = float(self._offer_req_amt[off_idx])
            if self.inv[prop, gr] >= ga - eps and self.inv[resp_agent, rr] >= ra - eps:
                self.inv[prop, gr] -= ga
                self.inv[resp_agent, gr] += ga
                self.inv[resp_agent, rr] -= ra
                self.inv[prop, rr] += ra

                wood_giver = prop if gr == WOOD else resp_agent
                stone_giver = resp_agent if gr == WOOD else prop
                wood_amt = ga if gr == WOOD else ra
                stone_amt = ra if gr == WOOD else ga
                if (
                    self.kappa > 0.0
                    and self.roles[wood_giver] == WOOD
                    and self.roles[stone_giver] == STONE
                ):
                    direction = "with_advantage"
                elif (
                    self.kappa > 0.0
                    and self.roles[wood_giver] == STONE
                    and self.roles[stone_giver] == WOOD
                ):
                    direction = "against_advantage"
                else:
                    direction = "neutral"

                trades.append(
                    {
                        "t": step_t,
                        "proposer": int(prop),
                        "responder": int(resp_agent),
                        "offer_idx": int(off_idx),
                        "wood_amt": float(wood_amt),
                        "stone_amt": float(stone_amt),
                        "price": float(self._offer_price[off_idx]),
                        "price_class": self._offer_price_class[off_idx],
                        "direction": direction,
                    }
                )

        self.pending.fill(0)

        # 2. Execute Gather Actions (subject to stochastic supply droughts if shock_prob > 0)
        shocks_t = self._ep_shocks[step_t]
        for i in range(self.n_agents):
            g = int(gather[i])
            if not shocks_t[i]:
                self.inv[i, g] += self.prod[i, g]

        # 3. Auto-Build Houses
        built = np.floor(np.minimum(self.inv[:, WOOD], self.inv[:, STONE]) + eps)
        self.inv[:, WOOD] -= built
        self.inv[:, STONE] -= built
        self.inv = np.maximum(self.inv, 0.0)
        self.houses += built

        # 4. Register New Offers for t+1
        registered_offers = np.zeros(self.n_agents, dtype=np.int64)
        if step_t < self.T - 1:
            for i in range(self.n_agents):
                off_idx = int(propose[i])
                if off_idx != 0:
                    gr = int(self._offer_give_res[off_idx])
                    ga = float(self._offer_give_amt[off_idx])
                    if self.inv[i, gr] >= ga - eps:
                        self.pending[i] = off_idx
                        registered_offers[i] = off_idx

        # 5. Compute Step Rewards
        if self.n_agents == 2:
            rewards = np.array(
                [
                    built[0] - self.lam * built[1],
                    built[1] - self.lam * built[0],
                ],
                dtype=np.float64,
            )
        else:
            total_built = float(built.sum())
            other_mean = (total_built - built) / float(self.n_agents - 1)
            rewards = (built - self.lam * other_mean).astype(np.float64)

        # 6. Advance Time
        self.t += 1
        self.done = self.t >= self.T

        info = {
            "t": step_t,
            "roles": self.roles.copy(),
            "wood_spec": self.wood_spec,
            "is_complementary": self.is_complementary,
            "shocks": shocks_t.copy(),
            "gather": gather,
            "propose": propose,
            "registered_offers": registered_offers,
            "respond": respond,
            "built": built.copy(),
            "houses": self.houses.copy(),
            "trades": trades,
        }
        return self._get_obs(), rewards, self.done, info

    # ------------------------------------------------------------------ #
    # Strict Invalid-Action Masking
    # ------------------------------------------------------------------ #
    def get_action_mask(self, agent_i: int) -> np.ndarray:
        """Return boolean mask of shape (n_actions,) on current state s_t BEFORE step t executes.

        In `partial_obs=True` mode, `get_action_mask(i)` is strictly measurable w.r.t. `obs[i]`
        alone (never reading `self.inv[partner]` or `self.pending[i]`), guaranteeing zero leakage.
        """
        eps = 1e-9
        i = int(agent_i)
        inv_i = self.inv[i]

        resp_valid = np.zeros(self.n_resp, dtype=bool)
        resp_valid[0] = True
        incoming_specs: list[tuple[int, float, int, float] | None] = [None] * self.n_resp

        for slot, partner in enumerate(self.partners[i]):
            r_idx = slot + 1
            p_off = int(self.pending[partner])
            if p_off == 0:
                continue
            if self.n_agents == 3 and self.target_partner_of_offer(partner, p_off) != i:
                continue
            gr = int(self._offer_give_res[p_off])
            ga = float(self._offer_give_amt[p_off])
            rr = int(self._offer_req_res[p_off])
            ra = float(self._offer_req_amt[p_off])
            partner_ok = True if self.partial_obs else (self.inv[partner, gr] >= ga - eps)
            if partner_ok and inv_i[rr] >= ra - eps:
                resp_valid[r_idx] = True
                incoming_specs[r_idx] = (gr, ga, rr, ra)

        if self.t >= self.T - 1:
            mask_3d = np.zeros((self.n_gather, self.n_offers, self.n_resp), dtype=bool)
            mask_3d[:, 0, :] = resp_valid[None, :]
            return mask_3d.reshape(-1)

        cand_own_specs: list[tuple[int, float, int, float]] = []
        if self.partial_obs:
            if self.t > 0:
                for cand_idx in range(1, self.n_offers):
                    c_gr = int(self._offer_give_res[cand_idx])
                    c_ga = float(self._offer_give_amt[cand_idx])
                    if inv_i[c_gr] >= c_ga - eps:
                        c_rr = int(self._offer_req_res[cand_idx])
                        c_ra = float(self._offer_req_amt[cand_idx])
                        cand_own_specs.append((c_gr, c_ga, c_rr, c_ra))
        else:
            own_off = int(self.pending[i])
            if own_off != 0:
                target = self.target_partner_of_offer(i, own_off)
                own_gr = int(self._offer_give_res[own_off])
                own_ga = float(self._offer_give_amt[own_off])
                own_rr = int(self._offer_req_res[own_off])
                own_ra = float(self._offer_req_amt[own_off])
                if inv_i[own_gr] >= own_ga - eps and self.inv[target, own_rr] >= own_ra - eps:
                    cand_own_specs.append((own_gr, own_ga, own_rr, own_ra))

        mask_3d = np.zeros((self.n_gather, self.n_offers, self.n_resp), dtype=bool)
        for r_idx in range(self.n_resp):
            if not resp_valid[r_idx]:
                continue

            inv_after_in = inv_i.copy()
            inc = incoming_specs[r_idx]
            if inc is not None:
                gr, ga, rr, ra = inc
                inv_after_in[rr] -= ra
                inv_after_in[gr] += ga

            step1_outcomes = [inv_after_in]
            for own_gr, own_ga, own_rr, own_ra in cand_own_specs:
                if inv_after_in[own_gr] >= own_ga - eps:
                    both = inv_after_in.copy()
                    both[own_gr] -= own_ga
                    both[own_rr] += own_ra
                    step1_outcomes.append(both)
                elif inc is not None:
                    only_own = inv_i.copy()
                    only_own[own_gr] -= own_ga
                    only_own[own_rr] += own_ra
                    step1_outcomes.append(only_own)

            for g_idx in range(self.n_gather):
                mask_3d[g_idx, 0, r_idx] = True
                max_post_build_w = 0.0
                max_post_build_s = 0.0
                prod_add = (1.0 + self.kappa) if self.partial_obs else self.prod[i, g_idx]
                for base_inv in step1_outcomes:
                    w = base_inv[WOOD] + (prod_add if g_idx == WOOD else 0.0)
                    s = base_inv[STONE] + (prod_add if g_idx == STONE else 0.0)
                    b = np.floor(min(w, s) + eps)
                    w -= b
                    s -= b
                    if w > max_post_build_w:
                        max_post_build_w = w
                    if s > max_post_build_s:
                        max_post_build_s = s

                max_post = np.array([max_post_build_w, max_post_build_s], dtype=np.float64)
                mask_3d[g_idx, 1:, r_idx] = max_post[self._offer_give_res_nz] >= self._offer_give_amt_nz

        return mask_3d.reshape(-1)

    def get_action_masks(self) -> np.ndarray:
        """Return boolean masks for all agents, shape (n_agents, n_actions)."""
        masks = np.empty((self.n_agents, self.n_actions), dtype=bool)
        for i in range(self.n_agents):
            masks[i] = self.get_action_mask(i)
        return masks

    # ------------------------------------------------------------------ #
    # Ego-Centric Observation Vector (Full-State MDP & Ego-Only POMDP)
    # ------------------------------------------------------------------ #
    def _get_obs(self) -> np.ndarray:
        obs = np.zeros((self.n_agents, self.obs_dim), dtype=np.float32)
        rem_horizon = float(self.T - self.t) / float(self.T)

        if self.n_agents == 2 and self.partial_obs:
            if self.contract_mode == "unrestricted_5":
                for i in range(2):
                    j = 1 - i
                    o = obs[i]
                    o[0] = self.inv[i, WOOD] / 10.0
                    o[1] = self.inv[i, STONE] / 10.0
                    o[2] = rem_horizon
                    pj = int(self.pending[j])
                    if pj != 0:
                        o[3] = 1.0
                        gr_j = int(self._offer_give_res[pj])
                        ga_j = float(self._offer_give_amt[pj]) / 5.0
                        rr_j = int(self._offer_req_res[pj])
                        ra_j = float(self._offer_req_amt[pj]) / 5.0
                        o[4 + gr_j] = ga_j
                        o[6 + rr_j] = ra_j
            else:
                for i in range(2):
                    j = 1 - i
                    o = obs[i]
                    o[0] = self.inv[i, WOOD] / 10.0
                    o[1] = self.inv[i, STONE] / 10.0
                    o[2] = rem_horizon
                    o[3 + int(self.pending[j])] = 1.0
            return obs

        if self.n_agents == 2 and self.contract_mode == "unrestricted_5":
            for i in range(2):
                j = 1 - i
                o = obs[i]
                o[0] = self.inv[i, WOOD] / 10.0
                o[1] = self.inv[i, STONE] / 10.0
                o[2] = self.inv[j, WOOD] / 10.0
                o[3] = self.inv[j, STONE] / 10.0
                o[4] = self.prod[i, WOOD] / 2.0
                o[5] = self.prod[i, STONE] / 2.0
                o[6] = self.prod[j, WOOD] / 2.0
                o[7] = self.prod[j, STONE] / 2.0
                o[8] = self.houses[i] / 40.0
                o[9] = self.houses[j] / 40.0
                o[10] = rem_horizon
                # Partner pending offer as raw continuous quantities [has, give_W, give_S, req_W, req_S]
                pj = int(self.pending[j])
                if pj != 0:
                    o[11] = 1.0
                    gr_j = int(self._offer_give_res[pj])
                    ga_j = float(self._offer_give_amt[pj]) / 5.0
                    rr_j = int(self._offer_req_res[pj])
                    ra_j = float(self._offer_req_amt[pj]) / 5.0
                    o[12 + gr_j] = ga_j
                    o[14 + rr_j] = ra_j
                # Own pending offer as raw continuous quantities [has, give_W, give_S, req_W, req_S]
                pi = int(self.pending[i])
                if pi != 0:
                    o[16] = 1.0
                    gr_i = int(self._offer_give_res[pi])
                    ga_i = float(self._offer_give_amt[pi]) / 5.0
                    rr_i = int(self._offer_req_res[pi])
                    ra_i = float(self._offer_req_amt[pi]) / 5.0
                    o[17 + gr_i] = ga_i
                    o[19 + rr_i] = ra_i
        elif self.n_agents == 2:
            for i in range(2):
                j = 1 - i
                o = obs[i]
                o[0] = self.inv[i, WOOD] / 10.0
                o[1] = self.inv[i, STONE] / 10.0
                o[2] = self.inv[j, WOOD] / 10.0
                o[3] = self.inv[j, STONE] / 10.0
                o[4] = self.prod[i, WOOD] / 2.0
                o[5] = self.prod[i, STONE] / 2.0
                o[6] = self.prod[j, WOOD] / 2.0
                o[7] = self.prod[j, STONE] / 2.0
                o[8] = self.houses[i] / 40.0
                o[9] = self.houses[j] / 40.0
                o[10] = rem_horizon
                o[11 + int(self.pending[j])] = 1.0
                o[18 + int(self.pending[i])] = 1.0
        else:
            for i in range(3):
                pA, pB = self.partners[i]
                o = obs[i]
                o[0] = self.inv[i, WOOD] / 10.0
                o[1] = self.inv[i, STONE] / 10.0
                o[2] = self.inv[pA, WOOD] / 10.0
                o[3] = self.inv[pA, STONE] / 10.0
                o[4] = self.inv[pB, WOOD] / 10.0
                o[5] = self.inv[pB, STONE] / 10.0
                o[6] = self.prod[i, WOOD] / 2.0
                o[7] = self.prod[i, STONE] / 2.0
                o[8] = self.prod[pA, WOOD] / 2.0
                o[9] = self.prod[pA, STONE] / 2.0
                o[10] = self.prod[pB, WOOD] / 2.0
                o[11] = self.prod[pB, STONE] / 2.0
                o[12] = self.houses[i] / 40.0
                o[13] = self.houses[pA] / 40.0
                o[14] = self.houses[pB] / 40.0
                o[15] = rem_horizon

                off_A = int(self.pending[pA])
                if off_A != 0 and self.target_partner_of_offer(pA, off_A) == i:
                    o[16 + int(self._offer_base_idx[off_A])] = 1.0
                else:
                    o[16] = 1.0

                off_B = int(self.pending[pB])
                if off_B != 0 and self.target_partner_of_offer(pB, off_B) == i:
                    o[21 + int(self._offer_base_idx[off_B])] = 1.0
                else:
                    o[21] = 1.0

                o[26 + int(self.pending[i])] = 1.0

        return obs

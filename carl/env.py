"""Two-agent gather / trade / auto-build environment (see CLAUDE.md, "Environment spec")."""

import numpy as np

WOOD, STONE = 0, 1
N_ACTIONS = 44
N_OFFERS = 11
OBS_DIM = 33

# offer index -> (gives_resource, gives_qty, gets_resource, gets_qty, price_class)
# p = stone per wood is implied by the quantities; index 0 = no offer.
OFFERS = [
    None,
    (WOOD, 1, STONE, 1, "1:1"),
    (STONE, 1, WOOD, 1, "1:1"),
    (WOOD, 3, STONE, 2, "3:2"),
    (STONE, 2, WOOD, 3, "3:2"),
    (WOOD, 2, STONE, 3, "3:2"),
    (STONE, 3, WOOD, 2, "3:2"),
    (WOOD, 5, STONE, 4, "5:4"),
    (STONE, 4, WOOD, 5, "5:4"),
    (WOOD, 4, STONE, 5, "5:4"),
    (STONE, 5, WOOD, 4, "5:4"),
]


def decode_action(a):
    """Flattened action -> (gather, offer, accept)."""
    a = int(a)
    if not 0 <= a < N_ACTIONS:
        raise ValueError(f"action {a} out of range [0, {N_ACTIONS - 1}]")
    return a // 22, (a % 22) // 2, a % 2


def encode_action(gather, offer, accept):
    """(gather, offer, accept) -> flattened action."""
    return 22 * gather + 2 * offer + accept


class TradeEnv:
    def __init__(self, kappa=1.0, lam=0.0, T=40, seed=0):
        self.kappa = float(kappa)
        self.lam = float(lam)
        self.T = int(T)
        self.rng = np.random.default_rng(seed)
        self.done = True  # must call reset() first

    # ------------------------------------------------------------------ #
    def reset(self):
        self.wood_spec = int(self.rng.integers(2))  # which agent is the wood specialist
        hi = 1.0 + self.kappa
        self.prod = np.ones((2, 2))
        self.prod[self.wood_spec, WOOD] = hi
        self.prod[1 - self.wood_spec, STONE] = hi

        self.inv = np.zeros((2, 2), dtype=np.int64)    # [agent, (wood, stone)]
        self.houses = np.zeros(2, dtype=np.int64)
        self.pending = np.zeros(2, dtype=np.int64)     # offer index posted last step
        self.t = 0
        self.done = False
        return self._obs()

    # ------------------------------------------------------------------ #
    def step(self, actions):
        if self.done:
            raise RuntimeError("step() called on a finished episode; call reset()")
        decoded = [decode_action(a) for a in actions]
        gather = np.array([d[0] for d in decoded])
        offer = np.array([d[1] for d in decoded])
        accept = np.array([d[2] for d in decoded])
        houses_before = self.houses.copy()

        # 1. Gather (productivities are integers for integer kappa)
        for i in range(2):
            self.inv[i, gather[i]] += int(round(self.prod[i, gather[i]]))

        # 2. Resolve pending offers: agent 0's first, then agent 1's
        trades = []
        for i in range(2):
            j = 1 - i
            k = self.pending[i]
            if k == 0 or accept[j] != 1:
                continue
            give_r, give_q, get_r, get_q, cls = OFFERS[k]
            if self.inv[i, give_r] >= give_q and self.inv[j, get_r] >= get_q:
                self.inv[i, give_r] -= give_q
                self.inv[j, give_r] += give_q
                self.inv[j, get_r] -= get_q
                self.inv[i, get_r] += get_q
                wood_giver = i if give_r == WOOD else j
                trades.append({
                    "proposer": i,
                    "offer": int(k),
                    "price_class": cls,
                    "direction": "with_advantage" if wood_giver == self.wood_spec else "against",
                })
        self.pending[:] = 0

        # 3. Auto-build: each house consumes 1 wood + 1 stone
        built = self.inv.min(axis=1)
        self.inv -= built[:, None]
        self.houses += built

        # 4. Post new offers (affordability checked only at resolution)
        self.pending[:] = offer

        # 5. Rewards
        dh = (self.houses - houses_before).astype(np.float64)
        rewards = dh - self.lam * dh[::-1]

        # 6. Advance time
        self.t += 1
        self.done = self.t == self.T

        info = {
            "t": self.t - 1,
            "wood_spec": self.wood_spec,
            "gather": gather,
            "offer": offer,
            "accept": accept,
            "houses": self.houses.copy(),
            "trades": trades,
        }
        return self._obs(), rewards, self.done, info

    # ------------------------------------------------------------------ #
    def _obs(self):
        obs = np.zeros((2, OBS_DIM), dtype=np.float32)
        inv_scale = self.T * (1.0 + self.kappa)
        prod_scale = 1.0 + self.kappa
        for i in range(2):
            j = 1 - i
            o = obs[i]
            o[0:2] = self.inv[i] / inv_scale
            o[2:4] = self.inv[j] / inv_scale
            o[4:6] = self.prod[i] / prod_scale
            o[6:8] = self.prod[j] / prod_scale
            o[8] = self.houses[i] / self.T
            o[9] = self.houses[j] / self.T
            o[10] = self.t / self.T
            o[11 + self.pending[j]] = 1.0          # partner's pending offer
            o[22 + self.pending[i]] = 1.0          # own pending offer
        return obs

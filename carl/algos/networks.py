"""Shared 64x64 MLP backbones and masked discrete/factorized action helpers (CPU PyTorch + NumPy)."""

from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

NEG_INF: float = -1e9


def configure_cpu_threads() -> None:
    """Enforce single-threaded CPU execution inside worker processes."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    try:
        torch.set_num_threads(1)
    except RuntimeError:
        pass


def _ortho_linear(in_features: int, out_features: int, gain: float = np.sqrt(2.0)) -> nn.Linear:
    layer = nn.Linear(in_features, out_features)
    nn.init.orthogonal_(layer.weight, gain=float(gain))
    nn.init.constant_(layer.bias, 0.0)
    return layer


class PolicyNet(nn.Module):
    """2-layer 64x64 Tanh MLP outputting flat masked categorical logits."""

    def __init__(self, obs_dim: int, n_actions: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.n_actions = int(n_actions)
        self.hidden_dim = int(hidden_dim)
        self.factored = False
        self.fc1 = _ortho_linear(obs_dim, hidden_dim, gain=np.sqrt(2.0))
        self.fc2 = _ortho_linear(hidden_dim, hidden_dim, gain=np.sqrt(2.0))
        self.head = _ortho_linear(hidden_dim, n_actions, gain=0.01)
        self.refresh_numpy_views()

    def refresh_numpy_views(self) -> None:
        self._w1 = self.fc1.weight.detach().numpy()
        self._b1 = self.fc1.bias.detach().numpy()
        self._w2 = self.fc2.weight.detach().numpy()
        self._b2 = self.fc2.bias.detach().numpy()
        self._wh = self.head.weight.detach().numpy()
        self._bh = self.head.bias.detach().numpy()

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.fc1(obs))
        h = torch.tanh(self.fc2(h))
        return self.head(h)

    def masked_dist(self, obs: torch.Tensor, mask: torch.Tensor) -> Categorical:
        logits = self.forward(obs)
        masked_logits = logits.masked_fill(~mask, NEG_INF)
        return Categorical(logits=masked_logits)

    def hidden_numpy(self, obs_1d: np.ndarray) -> np.ndarray:
        """Return 64-dim final hidden representation h2 in pure NumPy."""
        h1 = np.tanh(self._w1 @ obs_1d + self._b1)
        return np.tanh(self._w2 @ h1 + self._b2).astype(np.float32)

    def sample_numpy(self, obs_1d: np.ndarray, mask_1d: np.ndarray, rng: np.random.Generator) -> int:
        """Sample a ~ pi_theta(. | obs_1d) strictly over valid masked actions in pure NumPy."""
        h2 = self.hidden_numpy(obs_1d)
        logits = self._wh @ h2 + self._bh
        valid = np.flatnonzero(mask_1d)
        if len(valid) == 1:
            return int(valid[0])
        v_logits = logits[valid].astype(np.float64)
        v_logits -= v_logits.max()
        probs = np.exp(v_logits)
        probs /= probs.sum()
        idx = int(rng.choice(len(valid), p=probs))
        return int(valid[idx])


class FactoredPolicyNet(nn.Module):
    """2-layer 64x64 Tanh MLP with factorized semantic proposal heads for unrestricted_5 (204 actions).

    Outputs 17 semantic logits:
      [gather(2), offer_type(3: None/GiveW/GiveS), give_amt(5: 1..5), req_amt(5: 1..5), respond(2)]
    and composes exact 204 joint action logits prior to applying the exact valid-action mask.
    """

    def __init__(self, obs_dim: int, n_actions: int = 204, hidden_dim: int = 64, max_qty: int = 5) -> None:
        super().__init__()
        expected_actions = 2 * (1 + 2 * max_qty * max_qty) * 2
        if n_actions != expected_actions:
            raise ValueError(f"FactoredPolicyNet expects n_actions={expected_actions}, got {n_actions}")
        self.obs_dim = int(obs_dim)
        self.n_actions = int(n_actions)
        self.hidden_dim = int(hidden_dim)
        self.max_qty = int(max_qty)
        self.factored = True
        self.total_sub_logits = 2 + 3 + max_qty + max_qty + 2  # 17 for max_qty=5

        self.fc1 = _ortho_linear(obs_dim, hidden_dim, gain=np.sqrt(2.0))
        self.fc2 = _ortho_linear(hidden_dim, hidden_dim, gain=np.sqrt(2.0))
        self.head = _ortho_linear(hidden_dim, self.total_sub_logits, gain=0.01)
        self.refresh_numpy_views()

    def refresh_numpy_views(self) -> None:
        self._w1 = self.fc1.weight.detach().numpy()
        self._b1 = self.fc1.bias.detach().numpy()
        self._w2 = self.fc2.weight.detach().numpy()
        self._b2 = self.fc2.bias.detach().numpy()
        self._wh = self.head.weight.detach().numpy()
        self._bh = self.head.bias.detach().numpy()

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        q = self.max_qty
        h = torch.tanh(self.fc1(obs))
        h = torch.tanh(self.fc2(h))
        sub = self.head(h)  # (..., 17)

        l_gather = sub[..., 0:2]                      # (..., 2)
        l_type = sub[..., 2:5]                        # (..., 3)
        l_give = sub[..., 5 : 5 + q]                  # (..., 5)
        l_req = sub[..., 5 + q : 5 + 2 * q]           # (..., 5)
        l_resp = sub[..., 5 + 2 * q : 7 + 2 * q]      # (..., 2)

        pair_grid = (l_give.unsqueeze(-1) + l_req.unsqueeze(-2)).reshape(*sub.shape[:-1], q * q)
        off_none = l_type[..., 0:1]
        off_w = l_type[..., 1:2] + pair_grid
        off_s = l_type[..., 2:3] + pair_grid
        l_offer = torch.cat([off_none, off_w, off_s], dim=-1)  # (..., 51)

        joint = (
            l_gather[..., :, None, None]
            + l_offer[..., None, :, None]
            + l_resp[..., None, None, :]
        )  # (..., 2, 51, 2)
        return joint.reshape(*sub.shape[:-1], self.n_actions)

    def masked_dist(self, obs: torch.Tensor, mask: torch.Tensor) -> Categorical:
        logits = self.forward(obs)
        masked_logits = logits.masked_fill(~mask, NEG_INF)
        return Categorical(logits=masked_logits)

    def sample_numpy(self, obs_1d: np.ndarray, mask_1d: np.ndarray, rng: np.random.Generator) -> int:
        q = self.max_qty
        h1 = np.tanh(self._w1 @ obs_1d + self._b1)
        h2 = np.tanh(self._w2 @ h1 + self._b2)
        sub = self._wh @ h2 + self._bh

        l_gather = sub[0:2]
        l_type = sub[2:5]
        l_give = sub[5 : 5 + q]
        l_req = sub[5 + q : 5 + 2 * q]
        l_resp = sub[5 + 2 * q : 7 + 2 * q]

        pair_grid = (l_give[:, None] + l_req[None, :]).reshape(q * q)
        l_offer = np.empty(1 + 2 * q * q, dtype=np.float32)
        l_offer[0] = l_type[0]
        l_offer[1 : 1 + q * q] = l_type[1] + pair_grid
        l_offer[1 + q * q :] = l_type[2] + pair_grid

        logits = (l_gather[:, None, None] + l_offer[None, :, None] + l_resp[None, None, :]).reshape(-1)
        valid = np.flatnonzero(mask_1d)
        if len(valid) == 1:
            return int(valid[0])
        v_logits = logits[valid].astype(np.float64)
        v_logits -= v_logits.max()
        probs = np.exp(v_logits)
        probs /= probs.sum()
        idx = int(rng.choice(len(valid), p=probs))
        return int(valid[idx])


class ValueNet(nn.Module):
    """2-layer 64x64 Tanh MLP outputting state value V(s)."""

    def __init__(self, obs_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.fc1 = _ortho_linear(obs_dim, hidden_dim, gain=np.sqrt(2.0))
        self.fc2 = _ortho_linear(hidden_dim, hidden_dim, gain=np.sqrt(2.0))
        self.head = _ortho_linear(hidden_dim, 1, gain=1.0)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.fc1(obs))
        h = torch.tanh(self.fc2(h))
        return self.head(h).squeeze(-1)


class GRUPolicyNet(nn.Module):
    """Recurrent Linear->Tanh->GRU(64) actor outputting masked categorical logits for POMDP bargaining."""

    def __init__(self, input_dim: int, n_actions: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.n_actions = int(n_actions)
        self.hidden_dim = int(hidden_dim)
        self.factored = False
        self.recurrent = True

        self.fc1 = _ortho_linear(input_dim, hidden_dim, gain=np.sqrt(2.0))
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        nn.init.orthogonal_(self.gru.weight_ih_l0, gain=1.0)
        nn.init.orthogonal_(self.gru.weight_hh_l0, gain=1.0)
        nn.init.constant_(self.gru.bias_ih_l0, 0.0)
        nn.init.constant_(self.gru.bias_hh_l0, 0.0)
        self.head = _ortho_linear(hidden_dim, n_actions, gain=0.01)
        self.refresh_numpy_views()

    def refresh_numpy_views(self) -> None:
        self._w1 = self.fc1.weight.detach().numpy()
        self._b1 = self.fc1.bias.detach().numpy()
        self._w_ih = self.gru.weight_ih_l0.detach().numpy()
        self._w_hh = self.gru.weight_hh_l0.detach().numpy()
        self._b_ih = self.gru.bias_ih_l0.detach().numpy()
        self._b_hh = self.gru.bias_hh_l0.detach().numpy()
        self._wh = self.head.weight.detach().numpy()
        self._bh = self.head.bias.detach().numpy()

    def forward_seq(
        self, x_seq: torch.Tensor, h0: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward sequence x_seq of shape (B, L, input_dim) -> (logits (B, L, A), h_seq (B, L, H))."""
        e = torch.tanh(self.fc1(x_seq))
        h_seq, _ = self.gru(e, h0)
        logits = self.head(h_seq)
        return logits, h_seq

    def masked_dist_seq(
        self, x_seq: torch.Tensor, mask_seq: torch.Tensor, h0: torch.Tensor | None = None
    ) -> Categorical:
        logits, _ = self.forward_seq(x_seq, h0=h0)
        masked_logits = logits.masked_fill(~mask_seq, NEG_INF)
        return Categorical(logits=masked_logits)

    def step_numpy(self, x_1d: np.ndarray, h_1d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Exact single-step NumPy GRU transition matching torch.nn.GRU to float32 precision."""
        H = self.hidden_dim
        e = np.tanh(self._w1 @ x_1d + self._b1)
        gi = (self._w_ih @ e + self._b_ih).astype(np.float64)
        gh = (self._w_hh @ h_1d + self._b_hh).astype(np.float64)
        r = 1.0 / (1.0 + np.exp(-np.clip(gi[0:H] + gh[0:H], -40.0, 40.0)))
        z = 1.0 / (1.0 + np.exp(-np.clip(gi[H : 2 * H] + gh[H : 2 * H], -40.0, 40.0)))
        n = np.tanh(gi[2 * H : 3 * H] + r * gh[2 * H : 3 * H])
        h_next = ((1.0 - z) * n + z * h_1d.astype(np.float64)).astype(np.float32)
        logits = self._wh @ h_next + self._bh
        return logits, h_next

    def step_sample_numpy(
        self,
        x_1d: np.ndarray,
        h_1d: np.ndarray,
        mask_1d: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[int, np.ndarray]:
        """Advance recurrent hidden state by 1 step and sample valid masked action."""
        logits, h_next = self.step_numpy(x_1d, h_1d)
        valid = np.flatnonzero(mask_1d)
        if len(valid) == 1:
            return int(valid[0]), h_next
        v_logits = logits[valid].astype(np.float64)
        v_logits -= v_logits.max()
        probs = np.exp(v_logits)
        probs /= probs.sum()
        idx = int(rng.choice(len(valid), p=probs))
        return int(valid[idx]), h_next


class GRUValueNet(nn.Module):
    """Recurrent Linear->Tanh->GRU(64) critic outputting state values V(h_t) for POMDP GAE."""

    def __init__(self, input_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.fc1 = _ortho_linear(input_dim, hidden_dim, gain=np.sqrt(2.0))
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        nn.init.orthogonal_(self.gru.weight_ih_l0, gain=1.0)
        nn.init.orthogonal_(self.gru.weight_hh_l0, gain=1.0)
        nn.init.constant_(self.gru.bias_ih_l0, 0.0)
        nn.init.constant_(self.gru.bias_hh_l0, 0.0)
        self.head = _ortho_linear(hidden_dim, 1, gain=1.0)

    def forward_seq(self, x_seq: torch.Tensor, h0: torch.Tensor | None = None) -> torch.Tensor:
        """Forward sequence x_seq of shape (B, L, input_dim) -> values (B, L)."""
        e = torch.tanh(self.fc1(x_seq))
        h_seq, _ = self.gru(e, h0)
        return self.head(h_seq).squeeze(-1)


class QNet(nn.Module):
    """2-layer 64x64 Tanh MLP outputting action-values Q(s, a)."""

    def __init__(self, obs_dim: int, n_actions: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.n_actions = int(n_actions)
        self.hidden_dim = int(hidden_dim)
        self.fc1 = _ortho_linear(obs_dim, hidden_dim, gain=np.sqrt(2.0))
        self.fc2 = _ortho_linear(hidden_dim, hidden_dim, gain=np.sqrt(2.0))
        self.head = _ortho_linear(hidden_dim, n_actions, gain=1.0)
        self.refresh_numpy_views()

    def refresh_numpy_views(self) -> None:
        self._w1 = self.fc1.weight.detach().numpy()
        self._b1 = self.fc1.bias.detach().numpy()
        self._w2 = self.fc2.weight.detach().numpy()
        self._b2 = self.fc2.bias.detach().numpy()
        self._wh = self.head.weight.detach().numpy()
        self._bh = self.head.bias.detach().numpy()

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.fc1(obs))
        h = torch.tanh(self.fc2(h))
        return self.head(h)

    def greedy_numpy(self, obs_1d: np.ndarray, mask_1d: np.ndarray, rng: np.random.Generator) -> int:
        """Deterministic masked argmax Q(s, a) with uniform random tie-break on exact ties."""
        h1 = np.tanh(self._w1 @ obs_1d + self._b1)
        h2 = np.tanh(self._w2 @ h1 + self._b2)
        q = self._wh @ h2 + self._bh
        valid = np.flatnonzero(mask_1d)
        if len(valid) == 1:
            return int(valid[0])
        vq = q[valid]
        max_q = float(vq.max())
        ties = valid[np.abs(vq - max_q) <= 1e-7]
        if len(ties) == 1:
            return int(ties[0])
        return int(rng.choice(ties))

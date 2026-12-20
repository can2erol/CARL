# CARL — Audited Implementation & Experiment Specification

## Hard Constraints
- **Course:** S&DS 3650/6650 (Intermediate Machine Learning).
- **STRICTLY NO AI-GENERATED PROSE IN THE FIRST 3 PAGES** of the PDF deliverable (main report text must be 100% student-written).
- Supplement / Appendix (Page 4+): AI tools permitted for code, figures, tables, and mathematical derivations (`docs/supplement_derivations.md`).
- **Compute Rule:** Pure NumPy + single-thread CPU PyTorch (`device="cpu"`, `torch.set_num_threads(1)`, `OMP_NUM_THREADS=1`). No Gym / PettingZoo / RLlib dependencies.

## Audited Environment & Methodological Architecture (`1,005` Runs + `225` Cross-Play Pairs)
1. **Within-Step Execution Order (`carl/env.py`):** `1. Resolve (t-1) -> 2. Gather (with optional Markov droughts) -> 3. Auto-Build -> 4. Register affordable offers (t < T-1) -> 5. Step Rewards`. Resolving before gathering prevents simultaneous-accept overswap bugs and ensures offers represent genuine post-build surplus.
2. **Strict Invalid-Action Masking (`get_action_mask`):** `ACCEPT` is valid iff an affordable incoming offer is pending; `offer != NONE` is valid iff `t < T - 1` and achievable post-Step-3 inventory can afford `give_amt` (`Random = 0.632 < Autarky = 0.650 < Oracle = 1.000`). In `partial_obs=True` mode, `get_action_mask` is strictly measurable w.r.t. instantaneous `obs_i` alone (zero hidden-state leakage).
3. **Observation Modes:**
   - Full-information discrete 2p (`dim = 25`) and 3p (`dim = 35`): includes both `one_hot(opp_pending_offer)` and `one_hot(own_pending_offer)` so 1-step TD/DQN targets distinguish contract proposals from `NONE`.
   - Unrestricted free-form 2p (`"unrestricted_5"`, `dim = 21`, `204` actions): raw normalized offer quantities `[has, give_W, give_S, req_W, req_S]` paired with `FactoredPolicyNet` (`17` additive semantic sub-logits).
   - Epistemic POMDP 2p (`partial_obs=True`, `dim = 10`): instantaneous ego inventory, remaining horizon, and incoming quote only (hiding own/partner productivities, partner inventory, cumulative scores, and own pending offers) under stationary 2-state Markov supply droughts ($L = 4$), comparing `Full-Obs MLP`, `Recurrent GRU-PPO`, `Frame-Stacked MLP (K=3)`, and `Memoryless MLP (K=1)` + Newton-IRLS $L_2$-logistic hidden-state linear probing.

See `README.md` for CLI commands, `docs/supplement_derivations.md` for closed-form derivations, and `docs/CUTTER_WRITING_GUIDE.md` for the zero-AI-prose writer's fact sheet.

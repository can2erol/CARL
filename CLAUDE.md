# CARL — Audited Implementation & Experiment Specification

## Hard Constraints
- **Course:** S&DS 3650/6650 (Intermediate Machine Learning).
- **STRICTLY NO AI-GENERATED PROSE IN THE FIRST 3 PAGES** of the PDF deliverable (Title, Group Members, Problem Statement, Data Used, Methods & Approach, Results & Conclusions, Statement on AI Use).
- Supplement / Appendix (Page 4+): AI tools permitted for code, figures, tables, and mathematical derivations (`docs/supplement_derivations.md`).
- **Compute Rule:** Pure NumPy + single-thread CPU PyTorch (`device="cpu"`, `torch.set_num_threads(1)`, `OMP_NUM_THREADS=1`). No Gym / PettingZoo / RLlib dependencies.

## Audited Environment & Methodological Fixes (vs. Legacy Skeleton)
1. **Within-Step Execution Order (`carl/env.py`):** `1. Resolve (t-1) -> 2. Gather -> 3. Auto-Build -> 4. Register affordable offers (t < T-1) -> 5. Step Rewards`. Resolving before gathering prevents simultaneous-accept overswap bugs and ensures offers represent genuine post-build surplus.
2. **Strict Invalid-Action Masking (`get_action_mask`):** `ACCEPT` is valid iff an affordable incoming offer is pending; `offer != NONE` is valid iff `t < T - 1` and achievable post-Step-3 inventory can afford `give_amt`. Eliminates duplicate no-op actions and accidental random-trade confounds (`Random = 0.632 < Autarky = 0.650 < Oracle = 1.000`).
3. **Markovian Ego-Observations (`dim = 25` for $N=2$, `dim = 35` for $N=3$):** Includes both `one_hot(opp_pending_offer)` and `one_hot(own_pending_offer)` so 1-step TD/DQN targets distinguish contract proposals from `NONE`.
4. **Contract Modes:**
   - `"open"` ($N=2$): `{None, 1W:1S, 1S:1W, 3W:2S, 2S:3W, 2W:3S, 3S:2W}` (`28` actions)
   - `"fixed_1_1"`, `"fixed_5_4"`, `"fixed_3_2"` ($N=2$): isolate exact IR staircase cutoffs $\lambda^* \in \{1.00, 0.50, 0.25\}$ without `1:1` menu dominance (`12`, `20`, `20` actions)
   - `"open_3p"` ($N=3$, 2 Wood Specialists + 1 Stone Monopolist): `{None, 1W:1S, 1S:1W, 2W:1S, 1S:2W} x 2 partners` (`54` actions)

See `README.md` for CLI commands and `docs/supplement_derivations.md` for closed-form derivations and frozen hyperparameters.

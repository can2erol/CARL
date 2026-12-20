# CARL: Collaborative Agent Reinforcement Learning (Ricardian Trade RL)

Pure NumPy + single-thread CPU PyTorch implementation of multi-agent Ricardian comparative-advantage gather-trade-build Markov and partially observable (POMDP) games across **PPO** (`Flat`, `Factored`, `Frame-Stacked`, and `Recurrent GRU`), **REINFORCE with Learned Value Baseline**, and **Double DQN**.

> **Deliverable Note (S&DS 3650/6650):** Main report text (Pages 1–3) must contain **strictly zero AI-generated prose** (100% student-written). Code, figures, quantitative tables, and supplement derivations (`docs/supplement_derivations.md`, Page 4+) are provided for the appendix and full reproducibility.

---

## Experimental Suite (`1,005` Trained 500k-Step RL Checkpoints + `225` Cross-Play Pairs)

- **Exp 0 (`results/exp0_baselines.json`):** Analytical & scripted baselines (`Masked Random`, `Autarky`, `Oracle 1:1`) across all contract menus and supply-drought rates.
- **Exp 1 (`255` runs, `Fig 1–2`):** Open-market paradigm sweep (`PPO`, `REINFORCE`, `Double DQN` $\times$ `17` $\lambda \in [-1, 1]$ $\times$ `5` seeds).
- **Exp 2 (`225` runs, `Fig 3`):** Fixed-contract phase-transition ("staircase") validation (`fixed_3_2`, `fixed_5_4`, `fixed_1_1` $\times$ `15` $\lambda \in [0, 1]$ $\times$ `5` seeds) testing closed-form IR cutoffs $\lambda^* \in \{0.25, 0.50, 1.00\}$.
- **Exp 3a–3d (`65` runs + `225` cross-play pairs, `Fig 4` & `Fig S1`):** Zero-gain comparative-advantage control ($\kappa = 0$), Shared vs. Independent parameter-sharing ablation, $N = 3$ Stone Monopolist market (`open_3p`, `54` actions), and zero-shot stranger cross-play matrix.
- **Exp 4 (`220` runs, `Fig 5`):** Unrestricted free-form integer-bundle bargaining (`unrestricted_5`, $(q_{\text{give}}, q_{\text{req}}) \in \{1..5\}^2$, `204` actions, raw numerical offer inputs) comparing `Factored PPO` (`17` additive semantic sub-logits) against `Flat PPO`, `REINFORCE`, and `Double DQN`.
- **Exp 5a–5c (`240` runs + `15`-checkpoint probe, `Fig 6`):** Epistemic POMDP bargaining under hidden production technologies and persistent 4-step Markov supply droughts (`Full-Obs MLP`, `Recurrent GRU-PPO`, `Frame-Stacked MLP K=3`, `Memoryless MLP K=1`) plus $L_2$-logistic linear probing of frozen 64-unit hidden states.

---

## Repository Structure

```text
carl/
  env.py                # TradeEnv (N=2 & N=3, MDP & zero-leakage POMDP, Markov supply droughts)
  baselines.py          # Masked Random, Autarky, Cooperative Oracle (1:1), analytical IR cutoffs
  evaluate.py           # 1,000-episode CRN frozen checkpoint evaluator (all 7 metric families)
  algos/
    networks.py         # PolicyNet, FactoredPolicyNet (17 sub-logits), GRUPolicyNet, ValueNet, QNet
    ppo.py              # Independent, Shared, Frame-Stacked (K=3), Factored, & Recurrent GRU-PPO
    dqn.py              # Independent & Shared Double DQN (masked targets & eps-greedy, Polyak)
    reinforce.py        # Independent & Shared Batched MC REINFORCE + learned Value MLP baseline
scripts/
  test_theory.py        # Step 0 unit tests & 1,000-episode baseline verification (run first!)
  run_sweep.py          # Audited 1,005-run matrix runner (multiprocessing & SLURM --task-id)
  eval_crossplay.py     # Exp 3d frozen 225-pair cross-play matrix evaluator at lambda = 0.0
  eval_pomdp_probe.py   # Exp 5c Newton-IRLS L2-logistic hidden-state latent-role linear probe
  make_plots.py         # Publication PDF/PNG figures (Figs 1-6, Fig S1) & Tables S1-S9
  sweep.slurm           # Bouchet SLURM job-array script (--array=0-1004)
tests/
  test_theory.py        # 11-test pytest suite (theory cutoffs, ordering, masking, POMDP, GRU)
docs/
  supplement_derivations.md  # Closed-form derivations & hyperparameter specs for Appendix (Page 4+)
  CUTTER_WRITING_GUIDE.md    # Zero-AI-prose fact sheet, page blueprint, & citation map for main text
```

---

## Quickstart

```bash
# 1. Create virtual environment and install dependencies
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. Run all 11 analytical, mechanical, POMDP zero-leakage, & GRU equivalence unit tests
.venv/bin/pytest -v

# 3. Run full 1,005-task audited experimental matrix locally across CPU cores (resumable)
.venv/bin/python scripts/run_sweep.py --workers 10

#    Or run a single SLURM job-array index on Bouchet (0..1004):
.venv/bin/python scripts/run_sweep.py --task-id 0

# 4. Evaluate zero-cost post-hoc diagnostics (cross-play matrix & POMDP hidden-state probe)
.venv/bin/python scripts/eval_crossplay.py --workers 8
.venv/bin/python scripts/eval_pomdp_probe.py

# 5. Generate all publication PDF/PNG figures (Figs 1-6, Fig S1) & supplement tables
.venv/bin/python scripts/make_plots.py
```

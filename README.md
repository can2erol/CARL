# CARL: Collaborative Agent Reinforcement Learning

**Can Erol, Sohan Bendre, Cutter Renowden**  
Yale University · S&DS 3650 / 6650

CARL studies when decentralized reinforcement learning agents discover Ricardian specialization and trade, and when competitive rivalry, large contract spaces, or partial observability cause cooperation to collapse. All environments and learners are implemented in NumPy and single-thread CPU PyTorch with closed-form game-theoretic benchmarks for every experimental regime.

---

## Problem Setup

Agents gather Wood ($W$) and Stone ($S$) over horizon $T = 40$ to construct houses that automatically consume $\min(W_i, S_i)$ in 1:1 pairs. Under comparative advantage $\kappa \ge 0$, a Wood specialist gathers $1 + \kappa$ Wood or 1 Stone per step, while a Stone specialist gathers 1 Wood or $1 + \kappa$ Stone per step. Each step runs in four stages: **resolve** accepted offers from $t - 1$, **gather**, **auto-build** houses, and **register** affordable proposals for $t + 1$. Resolving trades before gathering and construction ensures that auto-build never erases trade receipts prematurely.

Step rewards couple own house construction against rival progress via $\lambda \in [-1, 1]$:

$$r_{i,t} = \Delta h_{i,t} - \frac{\lambda}{N - 1} \sum_{j \neq i} \Delta h_{j,t}.$$

At $\kappa = 1$ and $N = 2$, solo self-sufficiency (autarky) builds 26 houses per agent (52 total, 0.65 efficiency), whereas full specialization with bilateral 1:1 exchange builds 40 houses per agent (80 total, 1.00 efficiency). Trading Wood for Stone at price $p$ (Stone per Wood) improves both agents' step rewards over autarky if and only if $\lambda < 1$ and

$$\frac{1 + 2\lambda}{2 + \lambda} < p < \frac{2 + \lambda}{1 + 2\lambda}$$

(for $\lambda > -0.5$, and all $p > 0$ when $\lambda \le -0.5$), giving exact collapse thresholds of $\lambda^* = 0.25$ for 3:2 contracts, $\lambda^* = 0.50$ for 5:4 contracts, and $\lambda^* = 1.00$ for 1:1 contracts.

---

## Experimental Suite

Every configuration trains for 500,000 environment steps (12,500 episodes) across 5 random seeds under hyperparameters calibrated at $\lambda = 0, \kappa = 1$ and held fixed across all regimes (1,005 training runs total). Checkpoints are evaluated over 1,000 fixed-seed episodes.

| Suite | Regime & Question | Learners | Runs | `--exp` Flag |
|---|---|---|---:|---|
| **1. Open Market** | 28 actions (`1:1` and `3:2` offers) across 17 values of $\lambda \in [-1, 1]$ | PPO, REINFORCE, Double DQN | 255 | `exp1` |
| **2. Single-Price Staircase** | Restricted `3:2`, `5:4`, or `1:1` menus across 15 values of $\lambda \in [0, 1]$ | PPO | 225 | `exp2` |
| **3. Controls & Market Structure** | $\kappa = 0$ zero-gain control, shared vs. independent weights, $N = 3$ Stone monopolist (54 actions), and 225-pair zero-shot cross-play | PPO, REINFORCE, Double DQN | 65 | `exp3a`, `exp3b`, `exp3c` |
| **4. Unrestricted Bargaining** | All integer bundles $(q_{\text{give}}, q_{\text{req}}) \in \{1..5\}^2$ (204 actions, raw numerical offer inputs) | Factored PPO (17 sub-logits), Flat PPO, REINFORCE, Double DQN | 220 | `exp4` |
| **5. Hidden Roles & Droughts** | 10-dim POMDP hiding productivities and partner inventories under 4-step Markov supply droughts ($p_{\text{shock}} \in [0, 0.60]$), plus hidden-state linear role probes | Full-Obs MLP, Recurrent GRU-PPO, Frame-Stacked MLP ($K=3$), Memoryless MLP ($K=1$) | 240 | `exp5` |

---

## Repository Layout

```text
carl/
  env.py                # TradeEnv (N=2 and N=3, full-state MDP and 10-dim POMDP, Markov droughts)
  baselines.py          # Scripted baselines (Masked Random, Autarky, 1:1 Oracle) and IR cutoffs
  evaluate.py           # 1,000-episode common-random-numbers checkpoint evaluator
  algos/
    networks.py         # 64x64 Tanh MLPs, 17-logit FactoredPolicyNet, and 64-unit GRUPolicyNet
    ppo.py              # Independent, shared, factored, frame-stacked (K=3), and recurrent GRU-PPO
    reinforce.py        # Batched Monte Carlo REINFORCE with learned value baseline
    dqn.py              # Double DQN with masked targets, masked epsilon-greedy, and Polyak updates
scripts/
  run_sweep.py          # Multiprocessing and SLURM job-array runner (--exp, --task-id, --workers)
  eval_crossplay.py     # Zero-shot cross-algorithm and cross-seed evaluator at lambda = 0
  eval_pomdp_probe.py   # L2-regularized logistic linear probe on frozen 64-unit hidden states
  make_plots.py         # Figure and summary-table generator (figures/ and results/)
  test_theory.py        # Standalone 1,000-episode analytical baseline verification
  sweep.slurm           # SLURM array batch script (--array=0-1004)
tests/
  test_theory.py        # Pytest suite (analytical cutoffs, step ordering, masking, POMDP, GRU)
results/
  aggregated_tables.json   # Aggregated mean/SD and median/IQR metrics across all 1,005 runs
  supplement_tables.md     # Formatted quantitative summary tables (Tables S1-S9)
  exp0_baselines.json      # Scripted baseline evaluations across menus and drought rates
  exp3d_crossplay.json     # 225-pair cross-play compatibility matrix
  exp5c_pomdp_probe.json   # Per-step held-out hidden-state role-probe accuracies
docs/
  supplement_derivations.md  # Full mathematical derivations and hyperparameter reference
```

---

## Usage

### Setup and Unit Tests

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Verify analytical cutoffs, step ordering, zero-leakage POMDP masks, and NumPy/PyTorch GRU parity
.venv/bin/pytest -v
```

### Training Sweeps

```bash
# Run the full matrix across local CPU workers (skips existing checkpoints automatically)
.venv/bin/python scripts/run_sweep.py --workers 10

# Or run a single experiment suite or single SLURM array task (0..1004)
.venv/bin/python scripts/run_sweep.py --exp exp2 --workers 8
.venv/bin/python scripts/run_sweep.py --task-id 0
```

### Post-Hoc Diagnostics and Figures

```bash
# Evaluate zero-shot cross-play matrix and POMDP hidden-state linear probes
.venv/bin/python scripts/eval_crossplay.py --workers 8
.venv/bin/python scripts/eval_pomdp_probe.py

# Regenerate all PDF/PNG plots in figures/ and summary tables in results/
.venv/bin/python scripts/make_plots.py
```

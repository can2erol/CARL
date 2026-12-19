# CARL: Collaborative Agent Reinforcement Learning (Ricardian Trade RL)

Pure NumPy + single-thread CPU PyTorch implementation of multi-agent Ricardian comparative-advantage gather-trade-build Markov games across **PPO**, **REINFORCE with Learned Value Baseline**, and **Double DQN**.

> **Deliverable Note (S&DS 3650/6650):** Main report text (Pages 1–3) must contain **strictly zero AI-generated prose** (student-written only). Code, figures, quantitative tables, and supplement derivations (`docs/supplement_derivations.md`, Page 4+) are provided for the appendix and reproducibility.

---

## Repository Structure

```text
carl/
  env.py              # TradeEnv (N=2 & N=3), Resolve->Gather->Build->Register, strict action masking
  baselines.py        # Masked Random, Autarky, Cooperative Oracle (1:1), analytical IR window functions
  evaluate.py         # 1,000-episode frozen checkpoint evaluator (all 7 metric families)
  algos/
    networks.py       # 64x64 Tanh MLP backbones (PolicyNet, ValueNet, QNet) + CPU thread pinning
    ppo.py            # Independent & Shared-Network PPO (GAE, masked categorical, minibatch norm)
    dqn.py            # Independent & Shared-Network Double DQN (masked targets & eps-greedy, Polyak)
    reinforce.py      # Independent & Shared-Network Batched MC REINFORCE + learned Value MLP baseline
scripts/
  test_theory.py      # Step 0 unit tests & 1,000-episode baseline verification (run first!)
  run_sweep.py        # Audited experimental matrix runner (local multiprocessing & SLURM --task-id)
  eval_crossplay.py   # Exp 3d frozen cross-play matrix evaluator at lambda = 0.0
  make_plots.py       # Publication-grade PDF/PNG figures (Figs 1-4, Fig S1) & summary tables
  sweep.slurm         # Bouchet SLURM job-array script (--array=0-304)
tests/
  test_theory.py      # Pytest suite for Step 0 analytical & mechanical invariants
docs/
  supplement_derivations.md  # Mathematical derivations & hyperparameter tables for Appendix (Page 4+)
```

---

## Quickstart

```bash
# 1. Create virtual environment and install dependencies
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. Step 0: Run analytical baseline & environment mechanics unit tests
.venv/bin/python scripts/test_theory.py

# 3. Run full audited experimental matrix locally across CPU cores (resumable)
.venv/bin/python scripts/run_sweep.py --workers 10

#    Or run a single SLURM job-array index on Bouchet:
.venv/bin/python scripts/run_sweep.py --task-id 0

# 4. Evaluate Exp 3d cross-play compatibility matrix (zero training cost)
.venv/bin/python scripts/eval_crossplay.py --workers 8

# 5. Generate publication PDF/PNG figures & supplement summary tables
.venv/bin/python scripts/make_plots.py
```

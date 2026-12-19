#!/usr/bin/env python3
"""Step 0 Runner: Executes all analytical baseline & theoretical unit tests and prints diagnostics."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carl.baselines import (
    autarky_policy,
    make_random_policy,
    oracle_1_1_policy,
    theoretical_ir_window,
    theoretical_lambda_cutoff,
    unilateral_oracle_1_1_policy,
)
from carl.evaluate import evaluate_policies


def main() -> int:
    print("=" * 76)
    print("CARL Step 0: Running Unit Tests & Analytical Baseline Verification (T=40)")
    print("=" * 76)
    code = pytest.main(["-v", str(ROOT / "tests" / "test_theory.py")])
    if code != 0:
        print("\n[FAIL] Step 0 unit tests failed!")
        return int(code)

    print("\n" + "=" * 76)
    print("Step 0 Summary Table (1,000 Episodes, N=2, T=40, kappa=1.0, open mode)")
    print("=" * 76)
    rows = [
        ("Random (masked)", make_random_policy(seed=0)),
        ("Autarky", autarky_policy),
        ("Oracle 1:1 (unilateral)", unilateral_oracle_1_1_policy),
        ("Oracle 1:1 (bilateral)", oracle_1_1_policy),
    ]
    print(
        f"{'Policy':25s} | {'Houses/Ag':13s} | {'Eff':6s} | {'SpecIdx':7s} | "
        f"{'Trades/Ep':9s} | {'AccRate':7s}"
    )
    print("-" * 76)
    for label, pol in rows:
        res = evaluate_policies(pol, n_episodes=1000, T=40, kappa=1.0, lam=0.0, contract_mode="open")
        h_str = f"[{res['houses_per_agent'][0]:4.1f}, {res['houses_per_agent'][1]:4.1f}]"
        print(
            f"{label:25s} | {h_str:13s} | {res['efficiency']:6.3f} | "
            f"{res['specialization_idx']:7.3f} | {res['trade_freq']:9.2f} | "
            f"{res['accept_rate']:7.3f}"
        )

    print("\nTheoretical Individual-Rationality Cutoffs (kappa=1.0):")
    for ratio_label, p in [("3:2 (p=1.50)", 1.5), ("5:4 (p=1.25)", 1.25), ("1:1 (p=1.00)", 1.0)]:
        lam_star = theoretical_lambda_cutoff(1.0, p)
        p_lo, p_hi = theoretical_ir_window(1.0, lam_star)
        print(f"  {ratio_label:15s} -> lambda* = {lam_star:.2f}  (window at lambda*: [{p_lo:.3f}, {p_hi:.3f}])")
    print("=" * 76)
    print("[PASS] All Step 0 theoretical & mechanical invariants verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# CARL — Collaborative Agent Reinforcement Learning

## Project in one sentence
Two agents with comparative advantage gather wood/stone, trade, and auto-build houses. A single parameter $\lambda$ dials incentives from cooperative to zero-sum. We derive a closed-form prediction for which trades survive at each $\lambda$, then test which RL paradigm (DQN, REINFORCE, PPO) actually finds that behavior.

## Rules for the coding agent
- **Follow this spec exactly.** If something is ambiguous or seems wrong, ask instead of improvising. Do not silently change env rules, rewards, or the action/observation layout.
- **Simple, readable code over clever code.** Plain numpy for the env, PyTorch for networks. No gym/PettingZoo/RLlib dependency.
- **Step 0 tests must pass before any training code is trusted.**
- Everything seeded (`np.random.default_rng(seed)`, `torch.manual_seed(seed)`).
- **Do not write report prose for the first 3 pages of the writeup.** That section must be written by the students without AI. Code, plots, and supplement material are fine.

---

## Theory

### Incentive parameter
Reward for agent $i$ at step $t$ (with partner $j$, $h_k$ = houses built by agent $k$):
$$r_{i,t} = \Delta h_{i,t} - \lambda\,\Delta h_{j,t}$$
- $\lambda = -1$: fully cooperative; both agents get the same reward (total houses).
- $\lambda < 0$: partner's houses *add* to your reward (pro-social).
- $\lambda = 0$: each agent cares only about its own houses.
- $0 < \lambda < 1$: only sufficiently fair trades remain acceptable.
- $\lambda = 1$ (2 agents): zero-sum. A trade helps you only if it helps you more than your rival, and vice versa, so no trade should occur.

### A. Gains from trade (efficiency ceiling)
Agent A makes $1+\kappa$ wood or $1$ stone per step; B makes $1$ wood or $1+\kappa$ stone. House = 1 wood + 1 stone.
- Autarky: A spends fraction $f$ on wood with $(1+\kappa)f = 1-f \Rightarrow f = \frac{1}{2+\kappa}$, giving $\frac{1+\kappa}{2+\kappa}$ houses/step.
- Full specialization + 1:1 trade: $\frac{1+\kappa}{2}$ houses/step each.
- Ratio $= 1 + \kappa/2$. For $\kappa=1$: +50%. For $\kappa=0$: no gain (control).

### B. Price window
Let $p$ = stone received per wood given (wood specialist A selling wood). Gains in time saved:
$$g_A = p - \frac{1}{1+\kappa}, \qquad g_B = 1 - \frac{p}{1+\kappa}$$
Both benefit iff $p \in \left(\frac{1}{1+\kappa},\, 1+\kappa\right)$; for $\kappa=1$, $p \in (\tfrac12, 2)$. All menu prices lie strictly inside this window at $\lambda = 0$.

### C. Competition narrows the window
Both accept iff $g_A > \lambda g_B$ and $g_B > \lambda g_A$. With $c = 1+\kappa$:
$$\frac{1+\lambda c}{c+\lambda} < p < \frac{c+\lambda}{1+\lambda c}$$
For $\kappa=1$: $\frac{1+2\lambda}{2+\lambda} < p < \frac{2+\lambda}{1+2\lambda}$. **Staircase prediction:**

| Price class | $p$ values | Predicted to vanish at |
|---|---|---|
| 3:2 | $2/3,\ 3/2$ | $\lambda = 0.25$ |
| 5:4 | $0.8,\ 1.25$ | $\lambda = 0.5$ |
| 1:1 | $1$ | $\lambda = 1$ |

For $\lambda < 0$ the window widens, so the theory predicts no change in which menu trades are acceptable. Differences between $\lambda=-1$ and $\lambda=0$ therefore reflect learning difficulty, not incentives.

Caveat: this model is myopic and linear; it ignores integer inventories, inventory-dependent value (wood is worthless without stone), and end-of-episode effects. Gaps between theory and trained agents are analysis material.

### D. Algorithms (for the supplement)
- **REINFORCE:** policy gradient theorem; baseline keeps the gradient unbiased while reducing variance. On-policy, Monte Carlo returns.
- **DQN:** TD target $r + \gamma \max_{a'} Q_{\bar\theta}(s',a')$ with a target network $\bar\theta$; replay buffer; $\epsilon$-greedy.
- **PPO:** clipped surrogate objective + GAE; policy and value heads.
- **Multi-agent twist / hypothesis:** each agent's environment is non-stationary because the partner keeps learning. DQN's replay buffer holds transitions from older partners, so DQN should find coordinated trade hardest; PPO should find it most easily.

---

## Environment spec (`carl/env.py`)

### Interface
```python
env = TradeEnv(kappa=1.0, lam=0.0, T=40, seed=0)
obs = env.reset()                                # obs: np.ndarray, shape (2, OBS_DIM)
obs, rewards, done, info = env.step([a0, a1])    # actions: ints in [0, 43]; rewards shape (2,)
```

### State
Integer inventories (wood, stone) per agent, houses per agent, step `t`, roles, pending offer per agent (index 0–10, 0 = none). **Roles are randomized at the start of each episode** (which agent is the wood specialist). With $\kappa = 0$ both agents have productivity $(1, 1)$.

### Actions (44, flattened)
```python
gather = a // 22          # 0 = wood, 1 = stone
offer  = (a % 22) // 2    # 0..10, see table
accept = a % 2            # 1 = accept partner's pending offer
```

| offer | proposer gives → gets | $p$ (stone per wood) | class |
|---|---|---|---|
| 0 | none | – | – |
| 1 | 1W → 1S | 1 | 1:1 |
| 2 | 1S → 1W | 1 | 1:1 |
| 3 | 3W → 2S | 2/3 | 3:2 |
| 4 | 2S → 3W | 2/3 | 3:2 |
| 5 | 2W → 3S | 3/2 | 3:2 |
| 6 | 3S → 2W | 3/2 | 3:2 |
| 7 | 5W → 4S | 0.8 | 5:4 |
| 8 | 4S → 5W | 0.8 | 5:4 |
| 9 | 4W → 5S | 1.25 | 5:4 |
| 10 | 5S → 4W | 1.25 | 5:4 |

Also log trade **direction**: whether wood moved from the wood specialist to the stone specialist (with comparative advantage) or the reverse.

### Order of events in `step()`
1. **Gather:** each agent adds its productivity for the chosen resource.
2. **Resolve pending offers:** for each agent's offer posted last step (process agent 0's, then agent 1's), execute iff the partner's `accept == 1` **and both sides can afford it at this moment**. All pending offers then expire.
3. **Auto-build:** each agent builds $\min(\text{wood}, \text{stone})$ houses.
4. **Post new offers:** each agent's `offer` becomes its pending offer (visible to the partner in the next observation). Affordability is checked only at resolution.
5. **Rewards:** $r_i = \Delta h_i - \lambda \Delta h_j$ for this step.
6. `t += 1`; `done = (t == T)`.

### Observation (per agent, from its own point of view)
| features | scaling |
|---|---|
| own wood, own stone, partner wood, partner stone | $/\,(T(1+\kappa))$ |
| own prod (wood, stone), partner prod (wood, stone) | $/\,(1+\kappa)$ |
| own houses, partner houses | $/\,T$ |
| $t/T$ | – |
| partner's pending offer (one-hot, 11) | – |
| own pending offer (one-hot, 11) | – |

`OBS_DIM = 33`.

### `info` (logged every step; evaluation is computed from these)
Per agent: gather choice, offer posted, accept bit, houses. Per executed trade: proposer, offer index, price class, direction.

---

## Baselines (`carl/baselines.py`)
- **Random:** uniform integer in [0, 43].
- **Autarky:** never trades; gather the resource you hold less of; on ties gather your advantaged resource (wood on ties when $\kappa=0$). Wood specialist settles into a W, S, S cycle.
- **Specialize + trade:** gather your advantaged resource. Wood specialist posts offer 1 (1W→1S) whenever wood − stone ≥ 2 after building; stone specialist always accepts. (The surplus condition matters: at $\kappa=0$ an always-offer rule gives away wood the proposer needs.)

Implementation decisions (agreed; build against these):
- **Scripted baselines read true env state**, including `env.wood_spec`, not the observation. At $\kappa=0$ the obs cannot reveal roles (both prods are (1, 1)), so roles are nominal there; trade **direction at $\kappa=0$ is meaningless and is not reported**.
- **Autarky** decides using **start-of-step inventory** (what the agent holds after the previous step's build).
- **Specialize + trade, projection rule:** "after building" means the **projected end of the current step**. Take start-of-step inventory, add this step's gather, apply the agent's own pending offer (assuming the partner accepts and it is affordable), then build. Offer 1 is posted iff projected wood − stone ≥ 2. This is what gives 39 houses (start-of-step checking gives 38). The baseline is the efficiency ceiling, so it should be the best achievable.
- **Stone specialist** sends `accept = 1` on **every** step (even when nothing is pending) and never posts offers. Wood specialist sends `accept = 0` and only ever posts offer 1 or 0.
- Building a house consumes 1 wood + 1 stone. `info["houses"]` is cumulative.

## Step 0 tests (`tests/test_env.py`), $T = 40$
| check | expected |
|---|---|
| $\kappa=1$ autarky houses/agent | 26 (theory 26.7) |
| $\kappa=1$ specialize + trade houses/agent | 39 (theory 40; one step lost to offer delay) |
| $\kappa=0$ autarky vs specialize + trade | ≈ equal (20 vs 19): no gains from trade |
| random (uniform over 44 actions) | well below specialize + trade (≈27 vs 39) |
| random gather, no trading | below autarky (20 vs 26) |
| every executed trade | conserves total wood and total stone |
| unaffordable offer | no-op |
| roles | randomized across episodes; obs reflects own role |

Baselines will match theory within a step or two, not exactly (integer gathering, offer delay).

**Finding (Step 0):** at $\kappa=1$ fully random play scores ≈27 houses/agent, about the same as autarky (26), *not* well below it. Random agents complete ~7 accidental trades per episode (a random offer is accepted half the time), and because each agent accumulates its own advantaged resource, random swaps often deliver the input the partner lacks. Random gathering with trading disabled scores 20. So beating random is a weak bar; see Step 2 and the random reference lines in Evaluation/Figures.

---

## Experiments

### Training
- **Self-play, shared network per algorithm:** both agents use one network; each feeds its own observation; both agents' transitions train it.
- Network: small MLP (2 × 64, tanh). Same **environment-step budget** for all algorithms (start at 500k).
- **Step 1:** PPO at $\kappa=1,\ \lambda=0$ must learn to specialize and trade before anything else. Fallbacks if not: $\kappa=2$, fewer offers (1:1 only), larger entropy bonus. **No reward shaping for trading.**
- **Step 2:** REINFORCE and DQN at $\lambda=0$; each must **clearly beat autarky (26 houses/agent)**, not just random (random already ≈ autarky).

### Sweep (`scripts/train.py`, `scripts/sweep.slurm`)
- `train.py --algo {ppo,reinforce,dqn} --kappa K --lam L --seed S`
- Main grid: 3 algos × $\lambda \in \{-1, -0.5, 0, 0.15, 0.35, 0.6, 0.9, 1.0\}$ × seeds (3 locally, 5 on cluster), $\kappa=1$.
- Control: 3 algos × $\kappa=0,\ \lambda=0$ × seeds. Expect little or no trading.
- SLURM job array: each array index maps to one (algo, $\lambda$, $\kappa$, seed). CPU jobs; no GPU needed.
- Output dir: `results/{algo}_k{kappa}_l{lam}_s{seed}/` containing `model.pt`, `learning_curve.csv`, `config.json`.

### Evaluation (`carl/evaluate.py`)
Freeze the network and play 1,000 episodes. Save raw per-step logs, then compute:
- **Efficiency:** total houses ÷ specialize + trade baseline total
- **Specialization index:** fraction of gathers on own advantaged resource (~33% autarky, 100% full)
- **Trade frequency:** executed trades per episode
- **Acceptance rate:** accepted ÷ posted offers
- **Price distribution:** frequency of each price class (1:1, 3:2, 5:4) and direction
- **Inequality:** $|h_1 - h_2| / (h_1 + h_2)$
- **Win probability:** wood specialist vs stone specialist finishes first

Report mean ± std across seeds.

Also evaluate the **random baseline** (1,000 episodes per $\lambda$/$\kappa$) for trade frequency, price-class mix, and direction share. Random agents already trade ~7 times per episode, so these are the reference levels that learned trading must be compared against.

### Figures (`scripts/plot.py`)
1. Learning curves at $\lambda=0$, one line per algorithm.
2. Trade frequency vs $\lambda$, one line per algorithm, plus a reference line for random.
3. **Staircase plot (headline):** frequency of each price class vs $\lambda$, vertical lines at 0.25, 0.5, 1; random's price-class mix shown as reference lines. Report random's direction share (with vs against comparative advantage) alongside the learned agents'.
4. Efficiency vs $\lambda$, horizontal reference lines for autarky and specialize + trade.

### Extras (only if time)
- **Cross-play:** PPO vs DQN networks at the same $\lambda$; no training needed.
- **Independent learners:** separate network per agent.
- **3 agents.**

---

## Repo layout
```
carl/        env.py, baselines.py, networks.py, ppo.py, reinforce.py, dqn.py, evaluate.py
scripts/     train.py, sweep.slurm, plot.py
tests/       test_env.py
results/     (gitignored)
```

## Ownership
1. Environment + baselines + tests (`env.py`, `baselines.py`, `tests/`)
2. PPO + REINFORCE (`ppo.py`, `reinforce.py`, `networks.py`)
3. DQN + cluster (`dqn.py`, `sweep.slurm`)
4. Theory + evaluation + plots (`evaluate.py`, `plot.py`, supplement derivations)

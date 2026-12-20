# CARL Appendix / Supplement Reference (Page 4+ Material Only)

> **Usage Rule:** Do **not** paste or paraphrase prose from this file into Pages 1–3 of the main report. All equations, tables, and algorithm specifications below are exclusively for the **Supplement / Appendix (Page 4+)**.

---

## S1. Environment Formalism & Design Invariants

### S1.1 Within-Step Execution Order (`Resolve -> Gather -> Auto-Build -> Register`)
At step $t \in \{0, \dots, T-1\}$ ($T = 40$), each agent $i \in \{0, \dots, N-1\}$ selects a compound action $a_{i,t} = (g_{i,t}, u_{i,t}, v_{i,t})$ where $g_{i,t} \in \{\text{W}, \text{S}\}$ is the gather choice, $u_{i,t}$ is a contract proposal for step $t+1$, and $v_{i,t}$ is an acceptance/rejection response to pending offers from step $t-1$:

1. **Resolve $t-1$ Pending Offers:** Valid accepted offers from $t-1$ execute in randomized tie-break priority order up to pre-gather inventory affordability. All $t-1$ pending offers then expire.
2. **Gather:** $I_{i,\text{W}} \leftarrow I_{i,\text{W}} + \pi_{i,\text{W}}\mathbb{I}[g_{i,t}=\text{W}]$, $I_{i,\text{S}} \leftarrow I_{i,\text{S}} + \pi_{i,\text{S}}\mathbb{I}[g_{i,t}=\text{S}]$.
3. **Auto-Build:** $\Delta h_{i,t} = \lfloor \min(I_{i,\text{W}}, I_{i,\text{S}}) \rfloor$, $I_{i,\text{W}} \leftarrow I_{i,\text{W}} - \Delta h_{i,t}$, $I_{i,\text{S}} \leftarrow I_{i,\text{S}} - \Delta h_{i,t}$, $h_{i,t+1} = h_{i,t} + \Delta h_{i,t}$.
4. **Register $t+1$ Offers:** If $t < T - 1$, $u_{i,t} \neq \text{NONE}$, and post-build $I_{i, r_{\text{give}}(u_{i,t})} \ge q_{\text{give}}(u_{i,t})$, register $m_{i,t+1} = u_{i,t}$; else $m_{i,t+1} = \text{NONE}$.
5. **Step Reward:**
   $$r_{i,t} = \Delta h_{i,t} - \frac{\lambda}{N - 1} \sum_{j \neq i} \Delta h_{j,t}, \qquad \lambda \in [-1, 1].$$

**Why `Resolve` precedes `Gather`:** After Step 3 of step $t-1$, every agent holds $\min(I_{i,\text{W}}, I_{i,\text{S}}) = 0$ (pure post-build surplus). Resolving trades before Step 2 ensures agents trade strictly out of accumulated surplus and combine received resources with step-$t$ gathering prior to Step 3 auto-build. If `Gather` preceded `Resolve`, two specialists starting at $(0,0)$ with bilateral `1:1` pending offers would gather $(2\text{W},0\text{S})$ and $(0\text{W},2\text{S})$ and swap both units to $(0\text{W},2\text{S})$ and $(2\text{W},0\text{S})$, building $0$ houses instead of $2$.

### S1.2 Markovian Ego-Observation Requirement for 1-Step TD Learning
Because $u_{i,t}$ is registered in Step 4 *after* rewards and inventories at step $t$ are finalized, $u_{i,t}$ has zero immediate effect on $(r_{i,t}, I_{t+1}, h_{t+1}, m_{-i,t+1})$; its sole effect on $s_{t+1}$ is the agent's own pending offer $m_{i,t+1}$. Including both $\text{one\_hot}(m_{-i,t})$ and $\text{one\_hot}(m_{i,t})$ in $o_{i,t}$ ($\text{dim} = 25$ for $N=2$; $\text{dim} = 35$ for $N=3$) guarantees:
$$p(r_{i,t}, o_{i,t+1} \mid o_{i,t}, (g, u, v)) \neq p(r_{i,t}, o_{i,t+1} \mid o_{i,t}, (g, \text{NONE}, v)),$$
which is a necessary condition for 1-step Double-DQN Bellman targets $y_t = r_t + \gamma Q_{\bar\theta}(o_{t+1}, a^*)$ to assign non-zero advantage to contract proposals.

---

## S2. Closed-Form Game-Theoretic Derivations

### S2.1 Autarky vs. Cooperative Ricardian Ceiling ($N = 2$)
Let $c = 1 + \kappa$ ($\kappa \ge 0$). Wood Specialist $A$ has productivities $(c, 1)$; Stone Specialist $B$ has $(1, c)$.
- **Autarky:** Spending fraction $f \in [0,1]$ of steps gathering Wood and $1-f$ gathering Stone yields $\min(c f, 1 - f)$ houses/step, maximized at $c f^* = 1 - f^* \implies f^* = \frac{1}{1 + c} = \frac{1}{2 + \kappa}$, achieving:
  $$h_{\text{aut}}(\kappa) = \frac{1 + \kappa}{2 + \kappa} \text{ houses/step} \quad \left(\kappa = 1 \implies f^* = \frac{1}{3},\ h_{\text{aut}} = \frac{2}{3} \text{ houses/step};\; 26 \text{ houses over } T = 40\right).$$
- **Full Specialization + `1:1` Trade:** Both gather their advantaged resource ($f_{\text{spec}} = 1$) and swap $\frac{1+\kappa}{2}$ units/step, achieving:
  $$h_{\text{spec}}(\kappa) = \frac{1 + \kappa}{2} \text{ houses/step}, \qquad \frac{h_{\text{spec}}(\kappa)}{h_{\text{aut}}(\kappa)} = 1 + \frac{\kappa}{2} \quad (+50\% \text{ at } \kappa = 1,\; 0\% \text{ at } \kappa = 0).$$
  Under bilateral `1:1` proposals on even steps and simultaneous resolution on odd steps, integer inventories clear every 2 steps with zero boundary waste, yielding exactly $40.0$ houses/agent ($80.0$ total) over $T = 40$ at $\kappa = 1$.

### S2.2 Individual-Rationality (IR) Price Window & Exact Continuation-Value Cutoffs
Let $p > 0$ denote the contract price in **Stone per Wood** (Wood Specialist $A$ transfers $\Delta W$ Wood for $\Delta S = p\,\Delta W$ Stone).

1. **Marginal Time-Saved Derivation:**
   Per unit of Wood traded at price $p$, $A$ receives $p$ units of Stone (worth $p$ steps of $A$'s Stone labor) at an opportunity cost of $\frac{1}{c}$ steps of $A$'s Wood labor, saving $g_A(p) = p - \frac{1}{c}$ labor-equivalents. Symmetrically, $B$ receives $1$ Wood (worth $1$ step of $B$'s Wood labor) at a cost of $\frac{p}{c}$ steps of $B$'s Stone labor, saving $g_B(p) = 1 - \frac{p}{c}$. Under competitive reward $r_i = \Delta h_i - \lambda \Delta h_{-i}$, strict mutual gain requires $g_A(p) - \lambda g_B(p) > 0$ and $g_B(p) - \lambda g_A(p) > 0$:
   $$\frac{1 + \lambda(1 + \kappa)}{(1 + \kappa) + \lambda} < p < \frac{(1 + \kappa) + \lambda}{1 + \lambda(1 + \kappa)}.$$
   Setting $\kappa = 1$ ($c = 2$):
   $$\frac{1 + 2\lambda}{2 + \lambda} < p < \frac{2 + \lambda}{1 + 2\lambda}.$$

2. **Exact Discrete-Cycle & Sunk-Inventory Continuation Equivalence ($\kappa = 1$):**
   - **`3:2` Contract ($p = 2/3$ or $3/2$):** Every $5$-step cycle ($2$ trades of `3W:2S`), full specialization builds $(H_A, H_B) = (4, 6)$ houses with zero leftover inventory, versus $(10/3, 10/3)$ in Autarky: $\Delta H_A = +2/3$, $\Delta H_B = +8/3$. Disadvantaged agent IR holds iff $\frac{2}{3} - \lambda \frac{8}{3} > 0 \iff \lambda < \lambda^*_{3:2} = \mathbf{0.25}$. Crucially, even *ex post* when sitting on sunk inventory $(2\text{W}, 0\text{S})$ vs $(0\text{W}, 3\text{S})$, accepting `2W:3S` yields $+1/3$ continuation houses for $B$ and $+4/3$ for $A$ relative to reverting to Autarky, preserving the exact $\frac{1/3}{4/3} = \mathbf{0.25}$ subgame-perfect cutoff.
   - **`5:4` Contract ($p = 4/5$ or $5/4$):** Every $9$-step cycle ($2$ trades of `5W:4S`), full specialization builds $(H_A, H_B) = (8, 10)$ houses with zero leftover inventory, versus $(6, 6)$ in Autarky: $\Delta H_A = +2$, $\Delta H_B = +4 \implies \lambda < \lambda^*_{5:4} = \frac{2}{4} = \mathbf{0.50}$.
   - **`1:1` Contract ($p = 1$):** Every $3$ steps, $(H_A, H_B) = (3, 3)$ vs $(2, 2)$ in Autarky: $\Delta H_A = \Delta H_B = +1 \implies \lambda < \lambda^*_{1:1} = \mathbf{1.00}$.

### S2.3 $N = 3$ Monopolist Market LP Social Ceiling & `2:1` Price Extraction ($\kappa = 1$)
With two Wood Specialists ($i \in \{0, 1\}$, productivities $(2, 1)$) and one Stone Monopolist ($i = 2$, productivities $(1, 2)$):
- **Social-Planner Linear Program:** Let $x_0, x_1 \in [0, 1]$ be Wood-gather fractions for Agents $0, 1$ ($S_x = x_0 + x_1 \in [0, 2]$) and $y_2 \in [0, 1]$ be Stone-gather fraction for Agent $2$. Aggregate per-step output is $W = 2 S_x + (1 - y_2)$ and $S = (2 - S_x) + 2 y_2$. Maximizing $\min(W, S)$ sets $W = S \implies S_x = \frac{1 + 3y_2}{3}$ and $\max_{y_2 \in [0,1]} (\frac{5}{3} + y_2) = \mathbf{\frac{8}{3}} \approx 2.667$ total houses/step at $y_2 = 1, x_0 + x_1 = \frac{4}{3}$ ($\lfloor \frac{8}{3} \times 40 \rfloor = \mathbf{106}$ houses over $T = 40$).
- **Monopolist `2:1` Extraction ($p = 0.5$, `1S:2W`):** At $p = 0.5$, Wood Specialists sit on their Autarky indifference boundary ($g_W(0.5) = 0.5 - 0.5 = 0$, slightly positive under $\gamma = 0.99$ due to 1-step earlier house completion at $\lambda = 0$, strictly negative for $\lambda > 0$). Meanwhile, the Stone Monopolist gathers $6\text{S}$ every $3$ steps, sells $2\text{S}$ for $4\text{W}$, retains $4\text{S}$, and builds $\mathbf{4\text{ houses every }3\text{ steps}} = \mathbf{1.333}$ houses/step ($\approx 52$ houses over $T = 40$, $+100\%$ over Autarky).
- **Why Bilateral `1:1` Trade Persists at $\lambda = 1.0$ in $N = 3$ (Coalitional Externality):** Under $r_i = \Delta h_i - \frac{\lambda}{N-1}\sum_{j \neq i}\Delta h_j$ with $N = 3$, the per-rival penalty weight is $\frac{\lambda}{2}$. When one Wood Specialist and the Stone Monopolist execute a `1:1` trade ($\Delta H_{\text{trader 1}} = +1$, $\Delta H_{\text{trader 2}} = +1$, while the excluded third player receives $\Delta H_{\text{excluded}} = 0$), each trading partner earns net relative gain $\Delta r = 1 - \frac{\lambda}{2}(1 + 0) = 1 - \frac{\lambda}{2} > 0$ for all $\lambda \le 1$ ($\Delta r = +0.5$ at $\lambda = 1.0$), turning bilateral trade into a mutually profitable coalition against the non-trading rival even when $\sum_{i=0}^2 r_i = 0$.

---

## S3. Frozen Algorithm Hyperparameters

All algorithms share a 2-layer orthogonal-initialized `64 x 64` `Tanh` MLP backbone, $\gamma = 0.99$, `500,000` environment steps (`12,500` episodes of $T = 40$), strict logit masking (`-1e9` on invalid actions), and `1,000` fixed-seed frozen evaluation episodes.

| Hyperparameter | PPO | REINFORCE + Value Baseline | Double DQN |
|---|---|---|---|
| Policy / Q Backbone | `64 x 64` Tanh MLP | `64 x 64` Tanh MLP | `64 x 64` Tanh MLP |
| Critic / Target Net | Separate `64 x 64` Tanh $V_\phi$ | Separate `64 x 64` Tanh $V_\phi$ | Target $Q_{\bar\theta}$ (Polyak $\tau = 0.005$) |
| Learning Rate (Adam) | `5e-4` | `1e-3` (policy & value) | `5e-4` |
| Rollout / Buffer Size | `1,280` steps (`32` eps) | `1,280` steps (`32` eps) | Replay `50,000` (warmup `2,000`) |
| Update Schedule | `4` epochs, minibatch `256` | `1` policy step + `4` value steps | Batch `128` every `4` env steps |
| Variance / Target Control | GAE ($\lambda_{\text{GAE}} = 0.95$), clip `0.2` | Exact MC $G_t$, batch norm $\hat{A}_t$ | Masked Double-DQN Smooth L1 |
| Exploration | Entropy bonus `0.01` | Entropy bonus `0.01` | Masked $\epsilon$: `1.0 -> 0.05` over `300k` |
| Grad Norm Clip | `0.5` | `0.5` | `10.0` |
| Frozen Eval Policy | Sample $a \sim \pi_\theta(\cdot \mid s, m)$ | Sample $a \sim \pi_\theta(\cdot \mid s, m)$ | Masked $\arg\max_a Q_\theta(s, a)$ ($\epsilon=0$) |


---

## S4. Unrestricted Free-Form Quantity Bargaining (`Exp 4`: `"unrestricted_5"`, 204 Actions)

### S4.1 Combinatorial Proposal Grammar & Numerical Offer Perception
To test emergent price discovery without pre-selected exchange ratios, `"unrestricted_5"` unlocks all integer quantity pairs $(q_{\text{give}}, q_{\text{req}}) \in \{1, 2, 3, 4, 5\}^2$ across both give-resources $r_{\text{give}} \in \{\text{W}, \text{S}\}$, yielding $1 + 2(5^2) = 51$ contract choices and $2 \times 51 \times 2 = \mathbf{204}$ joint actions spanning **19 distinct price ratios** $p \in [0.20, 5.00]$ (the majority of which lie outside the Ricardian mutual-gain window $(0.5, 2.0)$).

Rather than passing categorical contract IDs, pending offers are presented to the policy/value networks as **raw normalized numerical quantities** ($\text{dim} = 21$):
$$\phi_{\text{offer}}(m) = \left[\mathbb{I}[m \neq \text{NONE}],\; \frac{q_{\text{give,W}}}{5},\; \frac{q_{\text{give,S}}}{5},\; \frac{q_{\text{req,W}}}{5},\; \frac{q_{\text{req,S}}}{5}\right] \in [0, 1]^5.$$

### S4.2 Additive Semantic Action Factorization (`FactoredPolicyNet`)
A flat categorical head over $|\mathcal{A}| = 204$ actions treats `(WOOD, 4W:3S, DENY)` and `(STONE, 4W:3S, DENY)` as unrelated classes (`64 x 204 = 13,260` output parameters). `FactoredPolicyNet` shares the identical `64 x 64` `Tanh` trunk but outputs **17 semantic sub-logits** (`1,105` output parameters):
$$\ell_{\text{sub}}(s) = \big(\ell_{\text{gather}} \in \mathbb{R}^2,\; \ell_{\text{type}} \in \mathbb{R}^3,\; \ell_{\text{give}} \in \mathbb{R}^5,\; \ell_{\text{req}} \in \mathbb{R}^5,\; \ell_{\text{resp}} \in \mathbb{R}^2\big),$$
composing exact masked joint action logits via:
$$\mathcal{L}(g, \text{NONE}, v) = \ell_{\text{gather}}[g] + \ell_{\text{type}}[0] + \ell_{\text{resp}}[v],$$
$$\mathcal{L}(g, (\tau, q_g, q_r), v) = \ell_{\text{gather}}[g] + \ell_{\text{type}}[\tau] + \ell_{\text{give}}[q_g] + \ell_{\text{req}}[q_r] + \ell_{\text{resp}}[v], \qquad \tau \in \{1, 2\},$$
followed by exact valid-action masking $\pi_\theta(a \mid s) = \text{Softmax}_{\mathcal{A}_{\text{valid}}(s)}(\mathcal{L}(a))$.


---

## S5. Epistemic POMDP, Markov Supply Droughts, & Hidden-State Linear Probe (`Exp 5`)

### S5.1 Zero-Leakage Epistemic Observation & Stationary Two-State Markov Droughts
In `partial_obs=True` mode ($N = 2$, `"open"` menu, $|\mathcal{A}| = 28$), specialist roles randomize uniformly at `reset()`, and agent $i$ observes only the 10-dimensional instantaneous ego sensor vector:
$$o_{i,t} = \left[\frac{I_{i,\text{W},t}}{10},\; \frac{I_{i,\text{S},t}}{10},\; \frac{T - t}{T},\; \text{one\_hot}(m_{-i,t}) \in \{0,1\}^7\right] \in \mathbb{R}^{10},$$
omitting $(\pi_i, \pi_{-i}, I_{-i,t}, h_{i,t}, h_{-i,t}, m_{i,t})$. The POMDP action mask $M_{\text{POMDP}}(o_{i,t})$ replaces $\pi_{i,g}$ with the role-agnostic upper bound $1 + \kappa$ and checks all ego-affordable candidate prior offers, ensuring $o_{i,t}^{(A)} = o_{i,t}^{(B)} \implies M_{\text{POMDP}}(o_{i,t}^{(A)}) = M_{\text{POMDP}}(o_{i,t}^{(B)})$ (zero bits of hidden role or counterparty inventory leaked through action masking).

Independently per agent, gathering is modulated by a stationary two-state Markov drought chain $d_{i,t} \in \{0, 1\}$ ($+0$ yield when $d_{i,t} = 1$) initialized at $P(d_{i,0} = 1) = p_{\text{shock}}$ with transition rates:
$$q_{1 \to 0} = \frac{1}{L}, \qquad q_{0 \to 1} = \frac{p_{\text{shock}}}{1 - p_{\text{shock}}}\, q_{1 \to 0} \qquad (L = 4.0 \text{ steps}),$$
preserving exact marginal shock rate $P(d_{i,t} = 1) = p_{\text{shock}}$ at every step $t$ while creating multi-step drought spells that drain $I_{i,t} \to (0, 0)$ and clear incoming quotes $m_{-i,t} \to \text{NONE}$. By Jensen's inequality on concave Leontief construction $\min(\cdot, \cdot)$, rigid $100\%$ specialization ($f = 1$) suffers stochastic supply bottlenecking $\mathbb{E}[\min(W_{\text{tot}}, S_{\text{tot}})] < (1 - p_{\text{shock}})(1 + \kappa)T$ for $p_{\text{shock}} \in (0, 1)$, allowing state-conditioned drought hedging (`Full-Obs MLP`, $f \approx 0.81\text{--}0.90$) to exceed $1.00$ normalized rigid-specialization output ($1.01\text{--}1.03$).

### S5.2 Sequence Architectures & Newton-IRLS Hidden-State Linear Probe
- **`Memoryless MLP (K=1)`:** $2 \times 64$ `Tanh` MLP acting strictly on $o_{i,t} \in \mathbb{R}^{10}$.
- **`Frame-Stacked MLP (K=3)`:** $2 \times 64$ `Tanh` MLP acting on the last 3 tuples $(o_{i,\tau}, \phi_{\text{act}}(a_{i,\tau-1}))_{\tau=t-2}^t \in \mathbb{R}^{63}$.
- **`Recurrent GRU-PPO`:** `Linear(21 -> 64) -> Tanh -> GRU(64 -> 64) -> Linear(64 -> 28)` actor and critic updated via full-episode BPTT over shuffled 6-episode sequence minibatches ($240$ steps).
- **Mechanistic Linear Probe (`scripts/eval_pomdp_probe.py`):** Freezes trained checkpoints at $p_{\text{shock}} = 0.35, \lambda = 0$, extracts $h_{i,t} \in \mathbb{R}^{64}$ across $500$ train and $500$ disjoint test episodes, and solves $L_2$-regularized ($\alpha = 10^{-2}$) logistic regression predicting $z_i = \mathbb{I}[\text{role}_i = \text{Stone}]$ at each step $t \in \{0, \dots, 39\}$ both overall and conditioned on zero-cue states ($I_{i,t} = (0,0), m_{-i,t} = \text{NONE}$).

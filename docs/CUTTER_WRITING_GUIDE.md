# CARL Main-Report Fact Sheet & Strict No-AI Writing Guide (For Cutter)

> ## STRICT ACADEMIC INTEGRITY POLICY — READ FIRST
> 1. **100% Human-Written Main Text (Pages 1–3/4):** Every single sentence in the main report (`Title` through `Conclusion`, before `\clearpage`) MUST be written **from scratch in your own natural words**.
> 2. **Do NOT use ChatGPT, Claude, Gemini, Grammarly-rewrite, or any LLM** to draft, paraphrase, polish, or rewrite main-report sentences, and **do NOT copy or paraphrase prose from the Appendix (`main.tex` lines 99+)** into Pages 1–3.
> 3. **Why this document contains ZERO sample prose:** Every entry below is formatted strictly as **raw verified numbers, variable symbols, figure/table coordinates, BibTeX keys, and layout checklists** so you can write 100% authentic human prose without hunting through 1,005 JSON files.

---

## 1. Page Budget & Required Document Order (`IML-Final-Project/main.tex`)

- **Due Date:** Monday, Dec 21 at 5:30 PM (single compiled PDF from Overleaf).
- **Main Text Cap:** Target **3.0 pages** (strictly $\le 3$ pages satisfies both our original spec's 3-page rule and the `cpsc_7770.sty` template's 3–4 page rule).
  - *Space-saving tip:* Skip `\begin{abstract}...\end{abstract}` and start directly with `\section{Introduction}` right under `\maketitle`.
- **Sections After `\clearpage` (Explicitly DO NOT count toward the main-text page cap per `main.tex` lines 44–46):**
  1. `\section*{Group Contributions}` — 3–5 bullet lines stating what Can, Sohan, and Cutter each owned (required by template line 46!).
  2. `\section*{AI Tool Usage}` — Transparently disclose that AI coding assistants (Claude Code / Gemini Antigravity) were used for environment/RL implementation, unit tests, multiprocessing sweep scripts, Matplotlib plotting, and Technical Supplement/Appendix tables & derivations, while **100% of the main report prose (Pages 1–3) was written manually by the authors without AI text generation**.
  3. `\bibliography{main}` + `\bibliographystyle{unsrtnat}` (unlimited length).
  4. `\appendix` — Technical Supplement (**up to 4 additional pages**, template line 44).
- **CRITICAL OVERLEAF FLOAT STEP:**
  - Right now, all 7 figures (`fig1`..`fig6`, `figS1`) sit inside `\appendix` so nothing is missing.
  - Whichever **3 (or 4) headline figures** you place in the main text (using `\begin{figure}[t]`), **comment out their duplicate `\begin{figure}[!htb]...\end{figure}` blocks in `\appendix`** and change `\ref{...}` pointers accordingly! That simultaneously illustrates Pages 1–3 AND shrinks the Appendix to ~3.5 pages (safely inside the 4-page appendix limit).

---

## 2. Recommended Main-Text Structure & Figure Allocation (~1,150–1,350 Words + 3–4 Figures)

### Recommended Main-Text Figures (pick 3 for a tight 3.0-page target, or 4 if using 3.5–4.0 pages):
1. **Main Fig 1 $\to$ `fig3_staircase_phase_transition.png`** (*Theory validation: Fixed `3:2`, `5:4`, `1:1` staircase collapsing at exact analytical $\lambda^* = 0.25, 0.50, 1.00$*).
2. **Main Fig 2 $\to$ `fig2_open_market_paradigms.png`** (*Core 3-paradigm sweep: `PPO` vs. `REINFORCE` vs. `Double DQN` across 17 $\lambda$ points*).
3. **Main Fig 3 $\to$ `fig5_unrestricted_bargaining.png`** (*204-action free-form bundle bargaining: `Factored PPO` vs. `Flat PPO` + emergent Ricardian price funnel*).
4. **Main Fig 4 (or highlight in Results + reference Appendix `Figure S4/S6`) $\to$ `fig6_pomdp_recurrent.png`** (*Epistemic POMDP + 4-step Markov supply droughts: `Full-Obs MLP` vs. `Recurrent GRU-PPO` vs. `Frame-Stacked MLP (K=3)` vs. `Memoryless MLP (K=1)` + hidden-state linear probe*).

### Section-by-Section Content Checklist (Write in Your Own Words):
1. **`\section{Introduction}` (~0.45 page):**
   - Core question: When self-interested RL agents have Ricardian comparative advantage ($\kappa$), how do competitive rivalry ($\lambda$), contract-space complexity (`28` vs. `204` actions), and partial observability + supply shocks affect whether decentralized trade emerges or collapses?
   - Gap addressed: Purely analytical game theory predicts static equilibria without testing whether gradient/TD learners can discover them; standard MARL benchmarks often lack closed-form incentive cutoffs to separate optimization failure from rational autarky.
   - Scope summary: `1,005` trained `500k`-step RL runs (`502.5M` env steps, `1,005,000` frozen eval episodes across `5` seeds/condition) + `225` cross-play pairings + `15`-checkpoint hidden-state linear probe.
2. **`\section{Environment, Data Generation, and Theoretical Benchmarks}` (~0.60 page):**
   - *Data note:* Purely online RL interaction trajectories generated in our custom NumPy Markov/POMDP game `TradeEnv` (no external static dataset; `500,000` training steps = `12,500` episodes of $T = 40$ steps per run; `1,000` fixed-seed frozen test episodes per checkpoint).
   - *Game physics:* $N = 2$ (and $N = 3$ monopolist extension), horizon $T = 40$, resources Wood ($W$) & Stone ($S$). At comparative advantage $\kappa = 1$, Wood specialist gathers $(2W, 1S)$; Stone specialist gathers $(1W, 2S)$. House auto-builds from $\lfloor \min(W_i, S_i) \rfloor$ (`1W + 1S -> 1 house`).
   - *4-stage step order:* `1. Resolve (t-1) accepted offers -> 2. Gather -> 3. Auto-Build -> 4. Register affordable offers for (t+1)` (prevents auto-build from destroying trade receipts or causing simultaneous overswaps).
   - *Competitive step reward:*
     - $N = 2$: $r_{i,t} = \Delta h_{i,t} - \lambda \Delta h_{-i,t}$ for $\lambda \in [-1, 1]$ (`-1` = cooperative team, `0` = pure self-interest, `+1` = zero-sum rivalry).
     - $N = 3$: $r_{i,t} = \Delta h_{i,t} - \frac{\lambda}{2}\sum_{j \neq i} \Delta h_{j,t}$.
   - *Key closed-form benchmarks (proofs in Appendix `\ref{sec:theory}`):*
     - **Autarky (no trade):** $f^* = \frac{1}{2+\kappa} = 1/3$ (`33.3%` asymptotic, `35.0%` discrete), building `26` houses/agent = `52` total (`0.65` efficiency).
     - **Cooperative `1:1` Oracle:** `100%` specialization (`f = 1`), `40` houses/agent = `80` total (`1.00` efficiency; $1 + \kappa/2 = 1.5\times$ Autarky; `0%` gain when $\kappa = 0 \to 20$ houses each).
     - **Competitive IR Price Cone ($p$ = Stone per Wood, $\kappa = 1$):**
       $$\frac{1 + 2\lambda}{2 + \lambda} < p < \frac{2 + \lambda}{1 + 2\lambda}$$
       giving exact phase-transition cutoffs: `3:2` ($p \in \{2/3, 3/2\}$) dies at $\lambda^*_{3:2} = 0.25$; `5:4` ($p \in \{4/5, 5/4\}$) dies at $\lambda^*_{5:4} = 0.50$; `1:1` ($p = 1$) dies at $\lambda^*_{1:1} = 1.00$.
3. **`\section{Methods}` (~0.65 page):**
   - *3 RL paradigms (shared `2 x 64` Tanh MLP capacity, $\gamma = 0.99$, `500k` steps, hyperparameters calibrated solely at $\lambda = 0, \kappa = 1$ and frozen everywhere — Appendix Table `\ref{tab:hyperparams}`):*
     - **Double DQN:** Off-policy `50k` replay buffer, batch `128` every `4` steps, Polyak $\tau = 0.005$, Huber loss, masked $\epsilon: 1.0 \to 0.05$ over `300k` steps, `lr = 5e-4`, deterministic masked $\arg\max$ eval.
     - **REINFORCE + Learned Value Baseline:** On-policy batches of `32` episodes (`1,280` steps), exact MC return $G_t$, separate $V_\phi(s)$ critic (`4` MSE steps/batch), standardized advantages, entropy coef `0.01`, `lr = 1e-3`.
     - **PPO:** `32`-episode (`1,280`-step) rollouts, GAE ($\lambda_{\mathrm{GAE}} = 0.95$), `4` epochs, minibatch `256`, clip `0.2`, entropy `0.01`, `lr = 5e-4`.
   - *3 Methodological / Architectural Controls:*
     1. **Strict Invalid-Action Logit Masking (`-10^9`):** Masks `Accept` when no affordable offer is pending and masks impossible/final-step ($t = T-1$) proposals (keeps `Masked Random = 0.632 < Autarky = 0.650`). Ego-observations (`25`-dim in 2p discrete) include `own_pending_offer` to preserve 1-step Markovianity for Double DQN.
     2. **Action Factorization for Unrestricted Bargaining (`Exp 4`, `204` actions):** All $(q_{\mathrm{give}}, q_{\mathrm{req}}) \in \{1..5\}^2$ bundles (`51` contracts, `21`-dim raw numerical offer inputs). Compares `Flat PPO` (`204` logits) vs. **`Factored PPO`** (`17` semantic sub-logits: `2` gather + `3` offer-type + `5` give-qty + `5` req-qty + `2` response, broadcast-summed into `204` joint logits).
     3. **Epistemic POMDP & Recurrent `GRU-PPO` (`Exp 5`):** Hides both own and partner productivities + partner inventories/scores (`10`-dim instantaneous sensor $\vo_{i,t}$, zero-leakage mask) under stationary 2-state Markov supply droughts ($+0$ yield at rate $p_{\mathrm{shock}}$, mean duration $L = 4$ steps), comparing `Memoryless MLP (K=1)`, `Frame-Stacked MLP (K=3)`, `Recurrent GRU-PPO` (`64`-unit GRU, episode BPTT), and `Full-Obs MLP`, plus $L_2$-logistic linear probing of frozen `64`-dim hidden states.
4. **`\section{Experimental Results}` (~1.10 pages):**
   - Walk through the 4 empirical pillars using the exact verified data table below (report **5-seed medians** and note IQRs / seed spread).
5. **`\section{Conclusion}` (~0.20 page):**
   - Core takeaways + 2–3 honest limitations (`5` seeds per cell has bimodal spread right on knife-edge cutoffs; hyperparameters frozen from 28-action $\lambda=0$ rather than tuned separately for 204-action `Flat PPO`; 1-step expiring offers disallow multi-round counter-offers).

---

## 3. Verified Numbers Cheat-Sheet (Raw Facts Only — Zero Prose)

| Experiment / Regime | Exact Verified Metrics (`5` seeds $\times$ `1,000` frozen eval eps/seed) |
|---|---|
| **Exp 0: Baselines (`open`, $\kappa=1$)** | `Oracle 1:1`: `1.000` eff (`80.0` total houses = `40.0` each) <br> `Autarky`: `0.650` eff (`52.0` total houses = `26.0` each, `0.350` discrete spec) <br> `Masked Random`: `0.632` eff (`open`, 28 actions); `0.580` eff (`unrestricted_5`, 204 actions) |
| **Exp 1: Learning Speed ($\lambda=0$, `Fig 1`)** | `PPO` hits `1.000` median eff by `~120k` steps (`IQR = 0.000`) <br> `REINFORCE` hits `0.999` (`~1.00`) median eff by `~380k` steps <br> `Double DQN (Ind)` oscillates (`60k–220k`) -> `0.963` median (`[0.037]` IQR); `Shared DQN` -> `1.000` median (`0.985` mean) |
| **Exp 1: Open Market vs. $\lambda$ (`17` pts, `Fig 2` & `Fig S1`)** | - Pro-social $\lambda = -0.50$: `1.000` median eff across all 3 algos, `16.0` trades/ep (`PPO`/`REINFORCE`), inequality `0.20` (`48` vs `32` houses from bulk `3:2` swaps) <br> - Crossing $\lambda^*_{3:2} = 0.25$: `1:1` share jumps to `1.000`, inequality drops `0.20 -> 0.000`, trades jump `16 -> 40.0`/ep <br> - High rivalry $\lambda = 0.85$: `PPO = 1.000` med (`0.995` mean), `REINFORCE = 0.973` med, `Double DQN (Ind) = 0.875` (`0.88`) med (`Shared DQN` recovers to `0.950` med) <br> - Zero-sum $\lambda = 1.00$: `PPO = 0.650` med (`0.313` spec, `1.48` trades/ep = Autarky collapse) |
| **Exp 2: Fixed-Contract Staircase (`15` pts, `PPO`, `Fig 3`)** | - `Fixed 3:2` ($\lambda^* = 0.25$): `16.00` med trades (`1.000` eff) at $\lambda=0.00 \to 1.08$ med trades (`0.687` eff) at $\lambda=0.25 \to 0.00$ med trades (`0.650` eff) for $\lambda \ge 0.50$ <br> - `Fixed 5:4` ($\lambda^* = 0.50$): `9.00` med trades (`0.987` eff) through $\lambda=0.25$, `7.99` med trades at $\lambda=0.35 \to 0.00$ trades (`0.650` eff) at $\lambda = 0.45\text{–}0.50$ (slight early shift from $\gamma = 0.99$ + multi-step hoarding) <br> - `Fixed 1:1` ($\lambda^* = 1.00$): `39.99–40.00` med trades (`1.000` eff) for $\lambda \in [0, 0.85]$, `37.99` med trades (`0.975` eff) at $\lambda=0.95 \to 0.01$ med trades (`0.653` eff) at $\lambda = 1.00$ |
| **Exp 3a: Zero-Gain Control ($\kappa=0, \lambda=0$, `Fig 4c`)** | `20.0` vs. `20.0` houses (`PPO` & `DQN`), `19.7` vs. `19.8` (`REINFORCE`); trades drop from `20–30+` to `~8.0–8.6` payoff-neutral entropy swaps (`0` house gain over Autarky) |
| **Exp 3c: $N=3$ Stone Monopolist (`54` acts, `Fig 4b`)** | LP social ceiling = `106.0` total houses (`8/3` houses/step). `0.0` trades between the two Wood specialists across all 15 seeds: <br> - $\lambda = 0.00$: `0.988` eff; Monopolist `41.8` houses (`98.7%` win prob, `15.3%` `2:1` markup share), Favored Wood `35.3`, Excluded Wood `27.6` <br> - $\lambda = 1.00$: `0.981` (`98%`) eff survives! Monopolist `40.4` + Favored Wood `35.6` form `1:1` coalition (`+0.5` relative step gain vs. excluded rival at `28.0` houses) |
| **Exp 3d: Cross-Play ($\lambda=0$, `225` pairs, `Fig 4a`)** | Off-diagonal stranger cross-algo pairings: `0.84–0.90` mean (`0.92–0.98` median) eff; `REINFORCE x REINFORCE` stranger seeds lowest (`0.74` mean, `0.91` median) due to ~10% `3:2` hawk-hawk convention deadlocks |
| **Exp 4: Unrestricted Bargaining (`204` acts, `11` $\lambda$ pts, `Fig 5`)** | - At $\lambda = 0.00$: **`Factored PPO` (`17` sub-logits) = `0.987` (`0.99`) med (`0.990` mean) within `~150k` steps** vs. `Flat PPO` (`204` logits) = `0.872` (`0.87`) med (`0.900` mean), `REINFORCE` = `0.889` med (`0.856` mean), `Double DQN` = `0.975` med (`0.971` mean) <br> - Emergent Price Funnel: at $\lambda < 0$, trades span `[0.20, 5.00]`; for $\lambda \in [0.00, 0.90]$, **`98.9%–100.0%`** of `Factored PPO` completed trades fall strictly inside $(p_{\min}(\lambda), p_{\max}(\lambda))$, inventing intermediate `4:3` & `5:4` deals at low $\lambda$ and pinching onto `p = 1.000` (`1:1`) by $\lambda \ge 0.50$ |
| **Exp 5a/5b: Epistemic POMDP & Droughts (`240` runs, `L=4`, `Fig 6a–b`)** | - Drought hedging: `Full-Obs MLP` achieves **`1.014–1.028` med (`1.010–1.035` mean)** normalized output across $p_{\mathrm{shock}} \in [0.15, 0.60]$ (`spec = 0.81–0.90 < 1.00`, beating rigid `100%` specialization via Jensen's inequality) <br> - POMDP drought sweep ($\lambda=0$): at $p_{\mathrm{shock}}=0.00$, all 3 POMDP models hit `0.962–0.983` med (vs `0.650` Autarky); at $p_{\mathrm{shock}}=0.15$, `Recurrent GRU-PPO` leads (`0.968` med vs `0.939` `Frame-Stacked MLP K=3` & `0.938` `Memoryless MLP K=1`, Autarky `0.726`); at $p_{\mathrm{shock}}=0.35$, `GRU-PPO` = `0.915` med vs `Full-Obs` `1.028` (`~11`-pt observability gap, Autarky `0.767`); at $\lambda = -0.50, p_{\mathrm{shock}}=0.35$: `GRU-PPO = 0.955`, `Stack K=3 = 0.960` vs `Memoryless = 0.931` <br> - Imperfect-monitoring rivalry ($p_{\mathrm{shock}}=0.35$): rising $\lambda = 0.00 \to 0.25 \to 0.50$ drops `GRU-PPO` early (`0.915 -> 0.833 -> 0.821`) vs `Full-Obs` (`1.028 -> 1.007 -> 0.952`) because unseen partner droughts mimic competitive withholding |
| **Exp 5c: Hidden-State Linear Probe (`15` ckpts, `Fig 6c`)** | Held-out $L_2$-logistic probe (`500` train / `500` test eps at $p_{\mathrm{shock}}=0.35, \lambda=0$) decoding latent own role from `64`-dim hidden state: <br> - `t = 0`: `0.506` across all 3 models (exact coin-flip chance = zero leakage) <br> - Post-discovery ($t \ge 2$) **Zero-Cue States** ($I=(0,0)$, no incoming quote): **`Recurrent GRU-PPO` = `0.817 ± 0.025` (climbing to `~0.90` for $t \ge 30$)** vs. `Frame-Stacked MLP (K=3)` = `0.698 ± 0.016` vs. `Memoryless MLP (K=1)` = `0.564 ± 0.050` <br> - Post-discovery **All States**: `GRU-PPO = 0.854 ± 0.020`, `Stack K=3 = 0.813 ± 0.032`, `Memoryless = 0.792 ± 0.030` (leftover surplus inventory acts as embodied/stigmergic memory on ~75% of turns) |

---

## 4. Pre-Loaded BibTeX Keys in `IML-Final-Project/main.bib`

Use `\citet{key}` when the author is the grammatical subject and `\citep{key}` for parenthetical citations:

- **Economic Theory & Social Dilemmas:** `ricardo1817principles` (comparative advantage), `fehr1999theory` (relative-payoff competition $\lambda$), `green1984noncooperative` (imperfect monitoring / drought vs. withholding), `littman1994markov` (Markov games), `leibo2017multi` (sequential social dilemmas), `zheng2022ai` (AI Economist resource gather-trade MARL).
- **RL Paradigms:** `williams1992simple` (REINFORCE), `sutton2018reinforcement` (RL textbook / baseline), `mnih2015human` (DQN), `hasselt2016deep` (Double DQN), `schulman2015high` (GAE), `schulman2017proximal` (PPO).
- **MARL, Masking, Factorization & Stats:** `tan1993multi` (Independent RL), `gupta2017cooperative` (Shared-network MARL), `foerster2017stabilising` (DQN experience-replay non-stationarity), `hu2020other` (zero-shot cross-play convention deadlock), `huang2022closer` (invalid-action logit masking), `tavakoli2018action` (factored/branching action heads), `agarwal2021deep` (median & IQR across RL seeds).
- **POMDP, GRU & Linear Probing:** `cho2014learning` (GRU), `hausknecht2015deep` (recurrent RL for POMDPs / DRQN), `ni2022recurrent` (recurrent PPO as strong POMDP baseline), `alain2017understanding` (linear classifier probes on hidden layers).

---

## 5. Quick Formatting & Style Checklist (`writing-guidelines.md`)

1. **Numbers Typography (Critical in LaTeX):**
   - Write plain numbers, scores, percentages, and counts in **plain text mode** (`0.65`, `1.00`, `40 houses`, `500k steps`, `99\%`, `1.5$\times$`, `$\sim$8`) so they render in Times Roman—do **not** wrap plain numbers in `$0.65$` or `$1.5\times$`.
   - Use `$...$` **only** for algebraic expressions/assignments (`$\lambda = 0.25$`, `$\kappa = 1$`, `$T = 40$`, `$K = 3$`, `$p_{\mathrm{shock}} = 0.35$`, `$5 \times 10^{-4}$`).
   - Use `math_commands.tex` bold vector macros where needed (`$\vo_{i,t}$`, `$\va_t$`, `$\vtheta_i$`), and write `Equation~(\ref{...})` (not `\eqref`, which prints `"equation"` in `math_commands.tex`).
2. **Two-Sentence Captions:** Every figure/table caption should be **2 sentences**: Sentence 1 = what is plotted/measured (regime, metric, seeds); Sentence 2 = main empirical takeaway. Place table captions **above** tables and figure captions **below** figures; use `[t]` floats in main text.
3. **Canonical Model Names (Keep Consistent With Figures & Appendix):**
   `PPO`, `REINFORCE`, `Double DQN`, `Factored PPO`, `Flat PPO`, `Full-Obs MLP`, `Recurrent GRU-PPO`, `Frame-Stacked MLP ($K=3$)`, `Memoryless MLP ($K=1$)`.
4. **Words & Habits to Avoid:** Skip LLM-sounding filler transitions (*Moreover, Furthermore, Additionally, Notably, Importantly, Crucially*), hype adjectives (*novel, groundbreaking, seamless, crucial, pivotal, comprehensive, dramatic, remarkable*), vague verbs (*exhibits, demonstrates, leverages, utilizes, facilitates, enables*), and mid-sentence em-dash interruptions. Use plain, direct English and concrete verbs (*collapses, isolates, funnels, stalls, retains*).

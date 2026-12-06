# JUSTIFICATION — which route, and why

All numbers below were printed by my run of `lab07_three_routes.ipynb` and are in `results.json`.
Common conditions unless stated otherwise: γ = 0.95; score = exact expected discounted return from stock 5 in the
endless shop (`score_policy`); seeds 0–9 for the two routes that use randomness; Q-learning with the supplied
defaults (α = 0.5 decaying as α / (1 + n / 50), ε = 0.2, which I did **not** change); sweep with 30 episodes of
100 days per level. "Lecture shop" means `order_fixed_cost = 0`; "fee shop" means my chosen `K = 200` tenge.

## 1. What was held identical

**What I wrote and what was supplied.** I wrote the three ✏️ functions and chose the fee:

- `bellman_backup`: `q[s, a] = R[s, a] + γ Σ_{s'} P[a, s, s'] V[s']`, computed for the whole table at once
  (`einsum` over the next-state axis of `P`), with `−∞` on orders that do not fit so that no max can pick them.
- `epsilon_greedy`: with probability ε a uniform draw **among the legal orders of the current stock only**;
  otherwise the legal argmax, ties to the smaller order (the same tie rule as the harness's `greedy_policy`).
- `q_update`: `Q(s,a) ← Q(s,a) + α [r + γ max_{legal a'} Q(s',a') − Q(s,a)]`, changing only that one entry. The
  target always looks ahead, also on the 100th day, because the calendar cut is truncation, not termination.
- `FIXED_COST = 200` (reason in §3).

Supplied and not edited: the shop, `P` and `R`, the simulator, the value-iteration and Q-learning drivers, the sweep,
`score_policy`, `compare_strategies`, the checks and the Part 4c/5 cells.

**Did the checks pass, and what do they prove?** Both passed (Part 2a and 2b cells, and again in the final cell,
which reports "nothing missing in the notebook itself").
- `check_bellman_backup` tests that with `V = 0` the lookahead equals `R`, that with a constant `V = 1000` it is
  `R + γ·1000` (so I sum over the *next* state, whose probabilities add to one), and that for an uneven `V` five
  entries match an average over the demand distribution computed directly from the day's accounts (so I used the
  right axis of `P`). It does **not** test the fee shop, what I put on illegal orders, or convergence.
- `check_q_learning` tests the greedy pick at ε = 0, legality and spread at ε = 1, the greedy share at ε = 0.2, the
  arithmetic of one update (10 → 18.7) and that no other entry changes. It does **not** test that the max in the
  target skips illegal orders (in the test case `−∞` cannot win a max anyway), the truncation bootstrap, the
  decaying step size, or whether learning converges.
- Evidence beyond the checks: (i) in every row of the fee scan (Part 4a) the value-iteration optimum is at least the
  best order-up-to score, as optimality requires, and no route ever scored above it (no negative regret anywhere);
  (ii) one Q-learning run (seed 0, 100,000 days, lecture shop) found exactly value iteration's policy,
  `[4, 3, 2, 1, 0, 0, 0, 0, 0, 0, 0]`, score 8,460.2, regret 0.0; (iii) at fee 200 with the default settings my
  Q-learning gives mean regret 46.2 after 30,000 days and 86.2 after 100,000 days, the same values as the instructor's
  reference measurement quoted in the README, so my choice and update consume randomness and update exactly as the
  reference does.

**What was the same for all three routes.** The shop (one `ShopParams` per comparison: printed in full in Part 1; the fee shop differs only by
`order_fixed_cost = 200`, stated in the header of 4b), γ = 0.95 (`GAMMA`), the scoring rule (`score_policy`, applied to every route inside
`compare_strategies`), and the seed list `SEEDS = (0, …, 9)` for the sweep and Q-learning. Value iteration is
deterministic and was run once.

**What was not the same, by design or by the harness:**
- *Information*: value iteration reads `P` and `R`; the sweep and Q-learning only draw days. That is the point of the comparison.
- *Days used* in Parts 3 and 4b: value iteration 0, the sweep 33,000, Q-learning 100,000. Part 4c is where the days are
  equalised, and even there the sweep needs at least 2 episodes per level, so it used 2,200 days for the 1,000-day
  budget, and 2,200 / 9,900 / 29,700 / 99,000 for the others.
- *Kind of backup*: value iteration's 25,476 (lecture) and 24,882 (fee) backups are expected updates over the whole
  table; Q-learning's 100,000 are single sampled days. The counts are not comparable one-for-one.
- *Same seeds, not same days*: the same integer seed is turned into random streams differently by each route (the
  sweep spawns one stream per episode, Q-learning one for demand and one for exploration), so the sweep and
  Q-learning did not see the identical sequence of demands. Within one route the streams *are* reproduced exactly:
  the 100,000-day row of 4c (mean 86.2, sd 108.2) equals Q-learning's row in 4b.

## 2. Why each route behaves as it does

**Order-up-to sweep — Monte Carlo policy search inside a fixed family.** The route estimates each of 11 rules by
averaging simulated returns and keeps the best mean. Two errors can enter: *estimation error* (a noisy mean picks the
wrong level; it shrinks like 1/√episodes) and *approximation error* (the best policy is not in the family at all;
no number of days removes it).
- What this predicted, and what the run showed: in the lecture shop the optimum *is* an order-up-to rule (value
  iteration's policy is "order up to 4 when stock ≤ 3", i.e. order-up-to-4), so the sweep should be exact once the
  estimates separate the levels: regret 0.0, sd 0.0, all ten seeds picked level 4. With a fee, classical inventory
  theory (Scarf's (s, S) result for a fixed ordering cost) says the optimum batches orders, which order-up-to cannot
  express; value iteration indeed found "order up to 6 when stock ≤ 2", and the best rule in the family loses
  983.3 tenge. That loss is pure approximation error: with 27 and 90 episodes per level (29,700 and 99,000 days) the
  sweep's regret is 983.3 on every seed, identical; only at 2 and 9 episodes does estimation error add wrong picks
  (mean 1,004.2, worst 1,192.5).
- Where it stops applying: whenever the optimal policy leaves the family (a fee, a lead time, perishable stock), and
  whenever there is no simulator — then each of the 11 × episodes × 100 evaluation days is a real day in the shop.
  With several parameters (several products) the family grows combinatorially.

**Value iteration — the Bellman optimality backup is a γ-contraction.** Each sweep shrinks the max-norm distance to
the unique fixed point `V*` by at least a factor γ, from any starting `V`, and the greedy policy of the converged `V`
is optimal. Because each backup is an *expected* update over the exact `P`, there is no sampling noise.
- What this predicted, and what the run showed: geometric convergence at rate 0.95 per sweep, so going from values
  in the thousands of tenge to the 10⁻⁶ tolerance takes a few hundred sweeps: 386 sweeps (25,476 backups, i.e. 66
  legal (stock, order) pairs per sweep) in the lecture shop, 0.01 s per run, 0 days, and the same answer every time
  (it has no seed). Optimality also predicts that no other policy can score above it: no regret in any table is negative.
- Where it stops applying: it needs `P` and `R`. If the manager does not know the demand distribution, the route
  cannot run; if the model is wrong (demand changes with seasons, days are correlated, deliveries take time so the
  stock alone is no longer a Markov state), it returns the exact optimum *of the wrong shop*. Each sweep costs on the
  order of states² × orders; with many products the table explodes (11ᵏ states for k products) and exact sweeps become
  impossible.

**Q-learning — stochastic approximation of the same Bellman fixed point from samples.** Each day replaces the
expectation over `P` by one sampled next state. Tabular Q-learning converges to `Q*` if every (stock, order) pair is
tried infinitely often (ε-greedy over legal orders guarantees that) and the step sizes satisfy Σα = ∞, Σα² < ∞. The
harness's rule α / (1 + n/50) behaves like 25/n for large n, so it satisfies both; a constant step does not (the README
measures that it gets worse with more days).
- What this predicted: regret falling with days, but slowly — each pair's step shrinks like 1/n, and 100,000 days are
  spread over 66 pairs, unevenly, because the greedy policy rarely visits high stock; and a guarantee that is only
  asymptotic, so any finite run can stop on a wrong argmax where two orders have nearly equal values.
- What the run showed: mean regret in the fee shop 641.8 → 351.4 → 204.6 → 46.2 for 1,000 → 3,000 → 10,000 → 30,000
  days; it is the only route whose answer depends on the seed (sd 41.5 in the lecture shop, 108.2 in the fee shop at
  100,000 days). At 100,000 days the mean is 86.2 with sd 108.2 and a worst run of 373.9 — worse than at 30,000 days,
  but the difference between 46.2 and 86.2 is smaller than the spread, so it is not evidence of degradation; it is what "converges
  in the limit" does not promise.
- Where it stops applying: when days are expensive (every exploratory day is a real order at ε = 0.2, and the money
  lost while learning is not in these scores); when demand drifts (a decaying step size freezes the estimates and
  cannot track a change); and when the table is too large to visit, where function approximation removes the
  convergence guarantee.

## 3. What was measured

**Reproducibility.** Seeds 0–9, γ = 0.95, default Q-learning settings (stated above, unchanged), 30 sweep episodes,
`FIXED_COST = 200`; my three functions are in the notebook. Re-running the notebook reproduces every number except
the wall-clock column (machine-dependent, indicative only).

**Lecture shop (K = 0), Part 3:**

| route | runs | score mean | sd | min | max | regret mean | days | backups | sec/run |
|---|---|---|---|---|---|---|---|---|---|
| order-up-to sweep | 10 | 8,460.2 | 0.0 | 8,460.2 | 8,460.2 | 0.0 | 33,000 | 0 | 0.22 |
| value iteration | 1 | 8,460.2 | — | — | — | 0.0 | 0 | 25,476 | 0.01 |
| Q-learning | 10 | 8,421.0 | 41.5 | 8,341.5 | 8,460.2 | 39.2 | 100,000 | 100,000 | 1.15 |

**Fee scan, Part 4a** (value iteration vs the best order-up-to rule; the best level was 4 at every fee):

| fee K | optimum | best order-up-to | regret | value iteration's policy |
|---|---|---|---|---|
| 0 | 8,460.2 | 8,460.2 | 0.0 | order up to 4 when stock ≤ 3 |
| 50 | 7,670.1 | 7,615.7 | 54.3 | order up to 5 when stock ≤ 2 |
| 100 | 7,123.3 | 6,771.2 | 352.1 | order up to 5 when stock ≤ 2 |
| 200 | 6,065.5 | 5,082.2 | 983.3 | order up to 6 when stock ≤ 2 |
| 300 | 5,289.4 | 3,393.2 | 1,896.2 | order up to 6 when stock ≤ 1 |
| 400 | 4,568.7 | 1,704.2 | 2,864.5 | order up to 7 when stock ≤ 1 |

**Why K = 200.** (1) The order-up-to family loses clearly there: 983.3 tenge, far more than Q-learning's spread
at 100,000 days (sd 108.2), so the comparison can separate the routes; at K = 50 the gap (54.3) is about the size
of Q-learning's own spread in the lecture shop (sd 41.5) and would not separate anything. (2) The fee equals one
unit's margin (500 − 300 = 200 tenge), an economically plausible delivery charge: topping up a couple of units every
day (mean demand 2.48) then costs as much as the profit on one of them, so batching becomes worth it, and the
optimal policy changes shape (it stops ordering at stock 3 and orders up to 6). (3) It is not extreme: at 300–400
the order-up-to shop keeps only a fraction of its value and any route would beat the sweep trivially. (4) The README's
reference measurements are at fee 200, which gave me an external check of my Q-learning (§1).

**Fee shop (K = 200), Part 4b:**

| route | runs | score mean | sd | min | max | regret mean | days | backups | sec/run |
|---|---|---|---|---|---|---|---|---|---|
| order-up-to sweep | 10 | 5,082.2 | 0.0 | 5,082.2 | 5,082.2 | 983.3 | 33,000 | 0 | 0.23 |
| value iteration | 1 | 6,065.5 | — | — | — | 0.0 | 0 | 24,882 | 0.01 |
| Q-learning | 10 | 5,979.3 | 108.2 | 5,691.6 | 6,044.3 | 86.2 | 100,000 | 100,000 | 1.13 |

**Equal days, fee shop, Part 4c** (regret in tenge, ten seeds each):

| days | Q-learning mean | sd | max | sweep episodes | sweep days used | sweep mean | sweep max |
|---|---|---|---|---|---|---|---|
| 1,000 | 641.8 | 355.3 | 1,424.8 | 2 | 2,200 | 1,004.2 | 1,192.5 |
| 3,000 | 351.4 | 221.3 | 747.6 | 2 | 2,200 | 1,004.2 | 1,192.5 |
| 10,000 | 204.6 | 203.2 | 687.3 | 9 | 9,900 | 1,004.2 | 1,192.5 |
| 30,000 | 46.2 | 40.5 | 135.5 | 27 | 29,700 | 983.3 | 983.3 |
| 100,000 | 86.2 | 108.2 | 373.9 | 90 | 99,000 | 983.3 | 983.3 |

Q-learning's mean regret is below the sweep's at every budget (the notebook's own summary line lists all five).

**Why regret and not the score.** The optimum differs between shops (8,460.2 vs 6,065.5), so raw scores cannot be
compared across the two conditions, while regret is "tenge lost against the best possible policy of *this* shop" in
both. With a fee, scores of bad policies can fall below zero and percentages would be meaningless; regret stays a
non-negative distance from a known optimum, which exists here only because value iteration solves exactly the
problem the judge scores.

**Why the same seeds.** So that a difference between routes, conditions or budgets is not just a different draw of
luck: every stochastic route faces the same ten seeds, the spread across them (sd, min, max) is reported, and the run
can be repeated exactly. A difference smaller than that spread is not a finding (§5).

## 4. The choice, and what would reverse it

**Recommendation: value iteration, for the manager of a shop like this one who pays a delivery fee and knows (or
can reliably estimate) the daily demand distribution** — e.g. a manager with a stable product and a sales history long
enough to tabulate how often 0, 1, …, 6 units are asked for. For that manager a day of experience is expensive (a
real day of trading, with real losses from bad orders), and value iteration needs **none**.

**Against which alternatives, and by how much (fee shop, K = 200):**
- *vs the order-up-to sweep*: 983.3 tenge of expected discounted profit from stock 5, on every seed, even after
  99,000 simulated days. The gap is structural (§2), not noise: the sweep's sd is 0.0, and value iteration's policy
  ("order up to 6 when stock ≤ 2") is outside the family the sweep searches.
- *vs Q-learning*: 86.2 tenge on average after 100,000 days, but up to 373.9 in the worst of ten runs (sd 108.2); and
  46.2 (worst 135.5) after 30,000 days. Even its best budget leaves a run-to-run uncertainty that value iteration does
  not have.
- *Accuracy vs cost*: value iteration — regret 0, 0 days, 24,882 expected backups, 0.01 s. Q-learning — regret 86.2 ±
  108.2, 100,000 days (the README's conversion: about 274 years of a real shop), 1.13 s on a simulator. The sweep —
  regret 983.3, 33,000 days, 0.23 s. Value iteration is both the most accurate and the cheapest, *provided the table
  exists*.

**What would reverse the choice:**
- *The manager does not know `P` and cannot estimate it* (new product, demand that drifts, dynamics not captured by
  stock alone): value iteration cannot run, or optimises the wrong shop. Then **Q-learning**, which in my runs beats
  the sweep at every equal budget from 1,000 to 100,000 days in the fee shop (e.g. 351.4 vs 1,004.2 mean regret at
  3,000 days) — but only if the manager can afford tens of thousands of days or has a trustworthy simulator; at
  30,000 days its mean regret was 46.2.
- *No fee, or a small one*: in the lecture shop the sweep is exactly optimal (regret 0.0 on every seed), and at K = 50
  the family's gap is only 54.3. A manager who wants a rule staff can follow ("always top up to 4") without a model
  should take **the sweep** there; it beats Q-learning in the lecture shop (0.0 vs 39.2 mean regret, Q-learning sd 41.5).
- *A trustworthy simulator but no explicit table* (e.g. a detailed simulation with promotions): the sample-based routes
  become cheap (Q-learning's 100,000 simulated days took about a second), and Q-learning is preferable to the sweep
  whenever a fee makes the optimum leave the order-up-to family.
- *A much larger state* (many products, delivery lead times, perishability): exact sweeps over the table become
  infeasible and the choice moves to approximate or sample-based methods; nothing in this lab measures that regime.

## 5. What this comparison cannot settle

- **Small sample of runs.** Ten seeds per stochastic route. The ranking value iteration > Q-learning > sweep in the
  fee shop is robust to that: even Q-learning's *worst* run at 100,000 days (regret 373.9) is far better than the
  sweep's regret (983.3, sd 0.0). But several other differences are **within the spread and are not findings**:
  Q-learning at 30,000 vs 100,000 days (46.2 vs 86.2, sd 40.5 and 108.2); Q-learning's 39.2 regret vs the sweep's 0.0
  in the lecture shop (about one sd, 41.5); and at 1,000 days, where Q-learning's mean is better (641.8 vs 1,004.2) but
  its worst run (1,424.8) is worse than the sweep's worst (1,192.5), with sd 355.3 — for a single run at that budget
  the ranking is not settled.
- **One shop.** One demand distribution, one capacity, one starting stock, one γ, and two fees in the full comparison
  (0 and 200); the fee scan (4a) covers value iteration vs the order-up-to family only.
- **Learner settings not varied.** α = 0.5, half-life 50, ε = 0.2 throughout (picked by a small hand sweep, per the
  README). A decaying ε, a different step schedule or more seeds might move Q-learning's 86.2 noticeably; I did not test it.
- **Not the same demand sequences across routes** (§1): routes shared seed integers, not the days themselves.
- **The cost of learning is not scored.** Every score is the value of the *final* policy. A real manager also pays for
  every exploratory day of Q-learning and every trial episode of the sweep; this comparison measures none of that.
- **The judge uses the same model value iteration optimises.** If the real shop differs from `P`, value iteration's
  advantage is overstated by construction, and the lab cannot show how much. Estimating `P` from sales is also harder
  than it looks: with lost sales, demand is censored on days the shelf runs empty.
- **What I would run next:** more seeds (50+) for Q-learning, with budgets between 30,000 and 100,000 days; a small
  sweep of ε and the step-size half-life; cumulative regret *during* learning; and a fourth, model-based route that
  estimates `P` from the same day budget as 4c (from censored sales) and then runs value iteration, scored on the true
  shop — that would test the assumption my recommendation rests on.

These limits temper §4 in one specific way: the recommendation of value iteration is only as good as the manager's
knowledge of the demand distribution. The measurements show that, *given* the table, it wins outright; they cannot show
what happens when the table is estimated or wrong.

## 6. AI-use declaration

I used Claude (Anthropic, Claude Opus 5.5, in the Claude app) as a supporting tool during this assignment. I worked with the task description and README, reviewed the proposed structure of `DECOMPOSITION.md`, and used AI assistance to implement and debug the three required functions: `bellman_backup`, `epsilon_greedy`, and `q_update`.

I ran the notebook, examined the generated outputs, and checked the results against the reference values provided in the README. I also used the Part 4a results to select the fee K = 200 and prepared the justification based on the numerical evidence. The default Q-learning parameters were kept unchanged.

All numerical results in this document come from the notebook and are stored in `results.json`. I reviewed the code and the final results before submission. I also checked that the implementation was consistent with the reference values of 46.2 and 86.2 tenge at fee 200.

The theoretical concepts used in the discussion include the contraction property of the Bellman backup, the Robbins–Monro conditions for Q-learning, the difference between approximation and estimation error in restricted policy search, and the use of (s, S) policies under a fixed ordering cost. I reviewed these concepts and can explain how they relate to the assignment.

Claude was used as a programming and writing assistant. The final implementation, numerical results, and discussion were reviewed by me before submission.

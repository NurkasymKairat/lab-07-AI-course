# DECOMPOSITION — the task in named parts, before any code

**The task:** given the shop, obtain an ordering policy by three routes (order-up-to sweep, value iteration,
Q-learning), score all three by one rule, see what changes when one condition of the shop changes, and
recommend one route in writing.

The organising idea of this split is **information boundaries**: each route is defined by *what it is allowed
to know* about the shop (a simulator, the full transition table, or only lived days), and the judge that scores
them is kept outside every route, so no route can grade itself.

Notation used below: `n = capacity + 1 = 11` stock levels (states `0..10`) and 11 order sizes (actions `0..10`);
an order `a` is *legal* at stock `s` when `s + a <= 10`. A **policy table** is a float array `(11, 11)` whose
rows are probability distributions with zero weight on illegal orders.

## 1. The subproblems

| ID | Subproblem | What it does (one or two sentences) |
|---|---|---|
| **S1** | Shop definition | Fixes the shop's parameters (prices, costs, demand distribution, capacity, start stock 5, delivery fee `K`) and exposes it in two forms: a day-by-day **simulator** and an exact **model** (transition table `P`, expected rewards `R`, legality mask). Supplied. |
| **S2** | Scoring rule (the judge) | Turns any legal policy table into one number: its exact expected discounted return from stock 5 in an endless shop with γ = 0.95, and turns that into **regret** = optimum − score. Supplied (`score_policy`); used identically for every route. |
| **S3** | Route A: order-up-to sweep | Uses only the simulator: estimates each of the 11 "top the shelf up to S" rules by simulated episodes and keeps the level with the best mean. Supplied. |
| **S4** | Route B: value iteration | Uses only the model: **S4a** the Bellman backup (value vector → one-step lookahead `Q(s,a)`, *written by me*); **S4b** the driver that repeats S4a until `V` stops moving and extracts the greedy policy (supplied). |
| **S5** | Route C: Q-learning | Uses only experienced days `(s, a, r, s')`: **S5a** ε-greedy choice of today's order (*written by me*); **S5b** the one-entry sample update of `Q` (*written by me*); **S5c** the driver that runs the days, resets at the 100-day calendar cut, applies the decaying step size and extracts the greedy policy (supplied). |
| **S6** | Unit verification | Tests S4a and S5a/S5b on small cases with known answers (`check_bellman_backup`, `check_q_learning`) **before** their output is trusted by S7–S9. |
| **S7** | Controlled comparison | Runs S3, S4, S5 on one shop, one γ, one judge (S2) and the same ten seeds (0–9); collects score, regret, spread across seeds (sd/min/max) and cost (days, backups, seconds). Run on the lecture shop (`K = 0`). |
| **S8** | One-condition change | Varies exactly one shop condition, the delivery fee: (a) scans fees to see where the order-up-to family stops containing the optimum, (b) chooses one `K > 0` and re-runs S7 there. |
| **S9** | Equal-budget experiment | At the chosen `K`, gives Q-learning and the sweep the *same* number of days (1,000 → 100,000) and records regret mean/sd/max per budget. |
| **S10** | Record | Writes every number of S7–S9 to `results.json`, so the write-up can be checked against what was computed. |
| **S11** | Decision and justification | From the S10 numbers and the principles behind each route: a recommendation for a named kind of manager, the conditions that would reverse it, and what the comparison cannot settle (`JUSTIFICATION.md`). |

**Completeness check.** Every clause of the task maps to at least one subproblem, which a reader can verify line by line:

| Clause of the task | Covered by |
|---|---|
| "given the shop" | S1 |
| "obtain a policy by three routes" | S3, S4, S5 (each verified by S6 where I wrote code) |
| "score all three by one rule" | S2, applied inside S7 |
| "same γ, same scoring rule, same ten seeds" | S7 |
| "change one condition" | S8 |
| "same number of days" | S9 |
| "results.json" | S10 |
| "recommend one route in writing" | S11 |

**No-overlap check (single-writer rule).** Every artefact has exactly one producer: `P`, `R`, mask and simulator → S1;
every score and regret → S2 only (no route computes its own score); a route's policy → that route only;
the comparison tables → S7/S8/S9; `results.json` → S10; the recommendation → S11. If two subproblems ever produced
the same artefact, the overlap would show up as two writers in this list.

**Could the set be smaller?** Yes, and I chose not to merge three pairs:
- *S2 into S7* (let the comparison compute scores) would hide the most important boundary: the judge must not depend
  on, or be owned by, any route. Keeping it separate makes "one scoring rule" checkable.
- *S6 into S4/S5* would make "the code is right" and "the route is good" the same claim. A route can be correctly
  implemented and still lose; a wrong backup can still produce a plausible-looking policy. They fail differently.
- *S8 and S9* both run "more experiments", but they vary different things (the **shop** vs the **budget** of days)
  and answer different questions ("does the conclusion survive a different shop?" vs "what does a realistic number
  of days buy?"). Merged, a change in the result could not be attributed to one cause.

## 2. Inputs, outputs and data flow

| ID | Inputs (name: type, shape) | Outputs (name: type, shape) | When the input is wrong / the result is unusable |
|---|---|---|---|
| S1 | `ShopParams` (capacity 10, price 500, unit cost 300, holding 40, shortage 100, demand probs of 7 values summing to 1, start 5, horizon 100, fee `K ≥ 0`) | simulator (`reset() → stock`, `step(order) → (stock', reward, terminated=False, truncated, info)`); `P`: float `(11, 11, 11)` indexed `[a, s, s']`, rows sum to 1 on legal pairs; `R`: float `(11, 11)` indexed `[s, a]`; `mask`: bool `(11, 11)` | Rejects negative costs and demand probs not summing to 1 at construction; the simulator refuses an illegal order (error, not a silent clip) and refuses `step` after truncation without `reset`. |
| S2 | policy table float `(11, 11)`; `P`, `R`; γ float in `[0, 1)` | `score`: float (tenge, from stock 5); `regret = optimum − score`: float ≥ 0 up to rounding | Solves `(I − γ P_π) v = r_π` exactly; needs γ < 1 (else the system is singular — error). A policy row with weight on an illegal order is rejected when the policy table is built. A regret clearly below 0 would mean the "optimum" is wrong → treat as a bug in S4, not as a result. |
| S3 | simulator; `episodes`: int ≥ 2 per level; `seed`: int | chosen level `S`: int in `0..10`; order-up-to-`S` policy table `(11, 11)`; cost: `11 × episodes × 100` days | Ties between levels go to the first one. With few episodes the pick is noisy and may be the wrong level: that is reported as regret (via S2) and spread across seeds, not hidden. |
| S4a | `P` `(11,11,11)`, `R` `(11,11)`, `mask` `(11,11)`, `v` `(11,)`, γ | `q` float `(11, 11)`: `q[s,a] = R[s,a] + γ Σ_{s'} P[a,s,s'] v[s']` on legal pairs; values on illegal pairs are ignored (set to −∞) | Must return the exact shape `(11, 11)` and finite values on every legal pair; otherwise the driver stops with an error instead of iterating on garbage. |
| S4b | S4a, `P`, `R`, `mask`, γ, tolerance 1e-6 tenge, max sweeps | `V*` `(11,)`, greedy policy (ties → smaller order), number of sweeps, backups = sweeps × legal pairs, env days = 0 | If `V` still moves after the sweep limit → error ("did not converge"), never a half-converged policy presented as optimal. |
| S5a | `q` `(11,11)` (−∞ on illegal), `state` int, ε float, `mask`, `rng` | `order`: int, always legal | With prob. ε a uniform draw among the legal orders of `state` only; otherwise the legal argmax (ties → smaller order). Never returns an illegal order, so the simulator's guard is never the line of defence. |
| S5b | `q`, `state`, `action`, `reward` float, `next_state`, α, γ, `mask` | `q` changed **in place at `[state, action]` only**; returns nothing | Target `r + γ max_{legal a'} q[s', a']`; the max is over legal orders so −∞ entries never enter the target. The update looks ahead also on the last day of an episode (truncation ≠ termination). |
| S5c | simulator, S5a, S5b, γ, days `N`, seed, α₀ = 0.5, half-life 50, ε = 0.2 | greedy policy `(11, 11)`; cost: `N` days, `N` backups | Pairs never visited keep `Q = 0`; the greedy policy is still legal and gets scored by S2 — a poor policy shows up as high regret, not as a crash. |
| S6 | S4a; S5a and S5b | pass / `AssertionError` with a hint | A failure stops the pipeline: S7–S9 must not run on an unverified backup or update. |
| S7 | `ShopParams`, γ = 0.95, seeds `(0..9)`, Q-learning days 100,000, sweep episodes 30 | per route: runs, score mean/sd/min/max, regret mean, days, backups, sec/run; optimum = value-iteration score | A route that fails to produce a legal policy fails loudly in S2; nothing is dropped silently from the table. |
| S8 | fees `(0, 50, 100, 200, 300, 400)`; chosen `K > 0` | per fee: optimum, best order-up-to level and its regret, value iteration's policy in words; then the S7 table at `K` | `K ≤ 0` is rejected (no condition would have changed). |
| S9 | `K`, budgets `(1k, 3k, 10k, 30k, 100k)` days, seeds `0..9` | per budget: Q-learning regret mean/sd/max; sweep episodes, days actually used, regret mean/max | The sweep needs ≥ 2 episodes per level (2,200 days); at smaller budgets it uses more days than given, and that is recorded, not rounded away. |
| S10 | all outputs of S7–S9, γ, seeds, `K`, step-size rule | `results.json` | Lists anything missing (a failing check, `K ≤ 0`, an unrun budget). |
| S11 | `results.json`; the principle behind each route | `JUSTIFICATION.md` | Any number not in `results.json` / the notebook output is not allowed in the text. |

**Data flow**, in the order someone could follow:

```
               ┌─► model (P, R, mask) ─► S4 value iteration ─► policy_VI ─────────────┐
S1 shop (K) ───┤        │                                                              ├─► S2 judge ─► score, regret
               │        └──────────────── (P, R used for exact scoring) ──────────────►│
               └─► simulator ─┬─► S3 sweep ──────► policy_S, one per seed ────────────┤
                              └─► S5 Q-learning ─► policy_Q, one per seed ────────────┘

S6 checks gate S4a, S5a, S5b ─► S7 (K = 0) ─► S8 (fee scan, choose K, S7 at K) ─► S9 (equal budgets at K)
S7 + S8 + S9 ─► S10 results.json ─► S11 JUSTIFICATION.md
```

1. S1 builds the shop for a given `K` and hands the **model** to S4 and S2, the **simulator** to S3 and S5.
2. S6 tests S4a, S5a, S5b; nothing downstream runs on code that fails.
3. S4 produces the optimal policy; S2 scores it → **the optimum**, the yardstick for regret.
4. S3 and S5 each produce one policy per seed; S2 scores each; S7 subtracts from the optimum and aggregates across seeds.
5. S8 repeats 1–4 with one changed condition (`K`); S9 repeats S3 and S5 at fixed `K` with equal day budgets.
6. S10 writes the numbers; S11 reads only those numbers.

**Implementable in isolation.** Each row above gives the exact signature, shapes and the failure contract, so
S4a, S5a and S5b in particular can be written from this table without seeing the drivers, and the drivers can be
tested with any function honouring those signatures.

## 3. Constraints, assumptions and the reason for the split

**Constraints, and which subproblem they bind:**

| Constraint | Binds |
|---|---|
| Same shop, same γ = 0.95, same scoring rule, same ten seeds 0–9 for every route | S7, S8, S9 |
| Value iteration may read `P` and `R` but draws **no** days | S4 |
| Q-learning may use only `(s, a, r, s')` from the simulator, **never** `P` or `R` | S5 |
| The sweep may only simulate, and only searches the order-up-to family | S3 |
| Every order must be legal (`stock + order ≤ 10`) | S3, S5a, S2 |
| Scores come only from the judge, never from a route's own estimate | S2, S7 |
| γ < 1 (endless-shop score must be finite) | S2, S4b, S5c |
| The calendar cut at day 100 is truncation: the last update still bootstraps | S5b, S5c |
| One condition changes at a time (the fee), `K > 0` | S8 |
| Q-learning step size `α₀ / (1 + n/50)`, α₀ = 0.5, ε = 0.2 unless I say otherwise | S5c, S7, S9 |
| Every number in the write-up must be printed by my own notebook | S10, S11 |

**Assumptions, and where each one matters:**

- *A1 — the stock on the shelf is a Markov state* (zero lead time, lost sales, no backlog). Matters for S4 (the
  backup is only correct if the next stock depends on today's stock and order alone) and S5 (a tabular `Q(s, a)`).
- *A2 — demand is i.i.d., stationary and known exactly in `P`.* Matters for S4 (it optimises this model) and for S2
  (the judge scores against the same model).
- *A3 — the simulator is the shop.* Matters for S3 and S5: they learn from it, so any mismatch with a real shop is
  invisible in this lab.
- *A4 — the endless shop with γ = 0.95 from stock 5 is the right objective* rather than the lecture's 100 days.
  Matters for S2 and for what "optimal" means in S4.
- *A5 — ten seeds are enough to see the spread of one run.* Matters for S7–S9: differences smaller than the spread
  will not be called findings.
- *A6 — the order-up-to family may not contain the optimum once there is a fee* (with a fixed cost, an (s, S) rule —
  "reorder only when low" — can avoid paying the fee every day). Matters for S3 and is the reason for S8.

**Why this split.** It follows *what each route is allowed to know*, so each information constraint above binds
exactly one route subproblem and can be checked there, and it keeps the judge (S2) outside every route, so the
comparison is fair by construction. Inside the routes I split only where the task already draws a line between
supplied and my own code (S4a vs S4b, S5a/S5b vs S5c), which is also where S6 can test.

**Alternative split I considered and rejected: "each route scores itself".** The task could be decomposed into three
self-contained pipelines — sweep, value iteration, Q-learning — each ending with its own estimate of how good its
policy is (the sweep's best simulated mean, value iteration's `V*(5)`, Q-learning's `max_a Q(5, a)`), followed by a
thin "compare the three numbers" step. It is simpler (three parts instead of a shared judge) but I rejected it because
those three numbers are not comparable: the sweep's best mean is a noisy estimate biased upwards by picking the
maximum of 11 noisy means (winner's curse); Q-learning's own `max Q` is biased upwards by maximising over noisy
estimates and may not be converged; and value iteration's `V*` is the true model value. The comparison would then
measure each route's optimism, not its policy. A shared, exact, route-independent judge (S2) removes all three biases.
(I also considered splitting by the notebook's Parts 1–5; rejected because it follows the document's layout rather
than the problem's: the comparison logic would appear twice, in Part 3 and in Part 4b.)

**The assumption that would hurt most if wrong: A2/A3 — that the model is the shop.** The judge (S2) scores every
route with the same `P` that value iteration optimises. If the real demand differs from `P` (seasonality, a trend,
correlated days), value iteration's "exact optimum" is optimal only for the wrong shop, every regret is measured
against the wrong yardstick, and the ranking is biased in favour of value iteration by construction. Q-learning,
which never assumes `P`, is the route that would degrade least — which is exactly what this lab cannot show.
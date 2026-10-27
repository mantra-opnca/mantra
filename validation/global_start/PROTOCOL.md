# Preregistered comparison of the population searches (issue #306)

Frozen on 2026-10-26, before any held-out start ran. [`protocol.json`](protocol.json) is the same
protocol in the form the harness (`crates/mantra-fit/examples/global_start_comparison.rs`) reads. A
change after freezing is an amendment: it is appended to `protocol.json`'s `amendments`, with its date,
its reason and the commit that made it. Nothing is tuned on held-out starts.

## Question

On starts far from the optimum, does a population search followed by a local polish land in the
reference basin more often than a well-run multistart of the default local optimizer, at no more work?
Does each of gage's population-management operators earn its place?

## Fixtures

| Fixture | Why it is here |
|---|---|
| S3 (`validation/uncertainty_failure`) | exchange-symmetric flip-flop: twin minima and a tied saddle |
| calibration tier 2 | correlated Omega on sparse oral data, where local fits stall; one dataset simulated on the ladder's schedule (amendment 2) |
| full TMDD | stiff, nonlinear, two endpoints; collapses toward QSS where poorly started |
| target-cell-limited viral dynamics | log10 viral load, a decay-rate exchange basin, a mostly flat box |
| the same, censored at the LLOQ | the realistic case |
| Emax turnover | oral PK driving an indirect response, with a flip-flop basin |
| one-compartment (k, V), built in the harness | stage 6 only: the one fixture with a proven pure output scale |

Every mechanistic fixture runs only behind its identifiability gate
([`IDENTIFIABILITY.md`](IDENTIFIABILITY.md), `reports/identifiability_gate.json`). The harness refuses a
fixture whose gate did not pass or whose files' SHA-256 are not the gate's.

The reference minimum is the lowest converged objective among `rtr` fits started at the truth and at
each basin of the fixture's reference set.

**Not run, with the reason recorded in `protocol.json`:**
- arm 3, #305's first-order recovery, which is not built;
- a fixture whose search objective misleads the destination (the search and the polish share the
  objective);
- the #50 two-compartment fit to one-compartment data (its optimum is on a chart boundary, so it has no
  interior reference minimum).

## Starts and the box

Every free chart coordinate is searched in the box `truth ± log(10)` (S3: centred on its KA > KE twin).
Each set has its own seed, keyed per fixture, start and coordinate:

- **Development (5):** budgets are sized on them only.
- **Held-out adverse (20):** each coordinate is offset from the truth by `sign · U(1, 2)` chart units.
- **Ordinary (10):** each coordinate is offset by `U(-0.2, 0.2)`.

## Arms

| Arm | What runs |
|---|---|
| 1 `direct` | `rtr` from the start, 200 iterations |
| 2 `sobol_multistart` | the control: the start and 7 scrambled Sobol' points of the box, each an `rtr` fit of 100 iterations; the lowest converged objective |
| 4 `gage_full` | gage in the owner's prototype configuration (`docs/global-start.md`), polished by `rtr` from the best 3 basins |
| 5 `gage_core` | the same, with no population-management operator |
| 6 `cma_ipop` | CMA-ES with IPOP restarts, polished |
| 7 `cma_ipop_injection` | the same, with archive reinsertion and mean injection |
| 8′ `gage_full_unpolished`, `cma_ipop_unpolished` | the searches as estimators on their own, secondary outcomes only |
| 9 `saddle_escape` | `rtr` with #286's escape, on S3 only |

Every search's seed is keyed by its start's index, and the start enters it: gage's initial population
holds the start, and CMA-ES's first mean is the start.

## Equal work

Work is the engine's telemetry count of conditional-objective calls (value, gradient, Hessian, joint)
over the whole arm, local fits and polish included. Wall time, subject evaluations and mode iterations
are reported beside it.

Budgets are set on the development starts, by a rule fixed here:
1. Arm 2's median work is the target, `W2`.
2. Each work-matched search arm runs at 200 candidates, with and without its polish. That gives its
   median per-candidate work `c` and its median polish work `p`.
3. Its budget is `round((W2 - p) / c)` candidates (unpolished: `round(W2 / c)`), kept within
   `[40, 20000]`.

The budgets are written to `reports/comparison_calibration.json` before any held-out start runs.

## Outcomes

**Primary.** A run succeeds when its final `LaplaceContinuous` fit:
- met its own convergence rule;
- has a conditional-Hessian audit that flagged no block;
- has an objective within 0.01 nats of the reference minimum (any basin of the reference set).

**Secondary:**
- the objective gap and the largest coordinate error from the box centre;
- work and wall time, and their tails;
- the origin of the search's best candidate and of the polished representative;
- the unpolished searches' gap to the reference.

## Decisions

- **Recommendation.** An algorithm is recommended for adverse starts when all four hold:
  - its arm beats arm 2 on the primary outcome by at least 10 percentage points, pooled over the
    comparison fixtures' held-out adverse starts;
  - the lower bound of the 95% interval of that paired difference (Newcombe 1998, method 10) is above
    zero;
  - its median work is at most 1.25 times arm 2's;
  - it is non-inferior on the ordinary starts: its difference from arm 2 is above −5 points.
- **Both pass.** The one ahead by the 10-point margin is recommended, otherwise the one with the lower
  median work. Both stay available.
- **Population-management operators.** An operator is on in the recommended gage configuration only
  when removing it lowers gage_full's primary outcome by at least 5 points, with a paired interval
  above zero. That is tested on S3, full TMDD and uncensored TCL, each with every other draw identical.
  An operator that does not clear the bar stays available and off.
- **Neither passes.** Both stay opt-in research options, and the negative result is recorded. If
  neither passes, a JSO arm is the first addition, so that a negative result is not specific to these
  two algorithms.

## Seed quality

`gage_full` and `cma_ipop_injection` run on the first 10 held-out adverse starts of S3, TMDD and TCL,
each with a seed injected at generations 0 and 3, 2 copies. There are three seeds:
- the truth;
- arm 1's own final point where it missed the basin (otherwise none, counted);
- the box corner opposite the truth.

Hansen (2011) found that poor injected solutions did not harm CMA-ES. This test asks whether that
holds for gage, where a seed also becomes a parent.

## Stage 6

Scale profiling runs on the (k, V) fixture: `gage_full` with no profiling, with `median_ratio` (the
prototype's `vadj`) and with the likelihood profile, at one equal budget. The operator is recommended
only if it raises the primary outcome by 5 points with a paired interval above zero. Otherwise the
negative result is recorded. The prover's refusal of each mechanistic fixture is recorded beside it.

## Amendments

Each is in `protocol.json`'s `amendments` with its date and reason. All four were made before any held-out start ran.

1. Stage 6's three arms share a fixed budget of 1000 candidates. The (k, V) fixture is not a comparison
   fixture, so the calibration computes no budget for it.
2. Calibration tier 2 is fitted to one dataset simulated from its truth (seed 306). The ladder's schedule
   file holds a literal 0.0 at every observation, so a fit to it has no minimum.
3. The gage-only phases, the population-management ablation and stage 6, run only if `gage_full` or
   `gage_core` passes the decision rule on the held-out starts. Every search run also records the
   fraction of its candidates that could not be scored, reported per fixture and arm as a secondary
   outcome. The owner decided this after the smoke study, where CMA-ES reached the global minimum on
   every analytic run and gage on 2 of 8. Gage's one untested advantage is tolerance of objectives where
   many candidates cannot be scored: CMA-ES refuses an update short of finite candidates, while a GA
   breeds from those that scored. The failed fraction measures that. The ablation only says which
   operators a shipped gage should carry.
4. **The held-out comparison is a wide-box confirmation** (`protocol.json`'s `wide_confirmation`),
   decided by the owner after the visual pilot (`README.md`, "Visual pilot"). The searches are meant
   for fragile models started far from the optimum. The near box above does not test that case: it
   is the truth ± 1 decade, with adverse starts 1 to 2 chart units off. In the pilot's truth-blind
   wide box, Sobol' multistart was ahead of both searches, at about half their work.
   - **Boxes.** Eight held-out wide boxes per comparison fixture, 48 in all. Each is built as the
     pilot's was, with its own keyed directions (`global_start/wide_held_out/<fixture>`, box `k`).
     A fixed-effect coordinate spans ± 3 decades about a centre 1.5 decades from the truth. A
     residual or Omega diagonal coordinate spans ± 1 decade about a centre half a decade off. An
     Omega off-diagonal coordinate spans ± 1 chart unit about a centre 0.5 off. Every arm starts
     at the box centre, and no arm sees the truth. The pilot's box is the development box.
   - **Arms.**
     - direct `rtr` (200 iterations);
     - arm 2, the control, is now the catalog's `multistart` optimizer: the centre and 7 Sobol'
       points, each an `rtr` fit of 100 iterations;
     - `gage_full` and `cma_ipop`, each polished by `rtr`.

     The two searches' budgets follow the equal-work rule above, applied on the development box
     (`reports/comparison_wide_calibration.json`), with one more step. The work a search
     takes at its first budget `B1` is not what its 200-candidate run predicts: on S3's
     development box, gage took 392,574 calls at `B1` = 661 and CMA-ES 333,967 at 561, against
     multistart's 429,030. So `B1` is run once there, polished, and the budget is
     `B1 · W2 / W(B1)`, rounded.
   - **Trial run.** Before this amendment was committed, a harness trial (`--fixture s3
     --limit 1`, written to `_limited` files and never read as evidence) ran S3's held-out box 0
     to check the pipeline. Its work figures prompted the check of the budget rule, which was
     then made on the development box alone. The confirmation reruns that box; the trial's
     outcomes are not part of it.
   - **Decision.** The decision rule is applied to the 48 boxes, pooled. A search passes at
     +10 points over multistart, with a Newcombe lower bound above zero, at ≤ 1.25 times its
     median work. There is no non-inferiority clause, since no ordinary start runs.
   - **Not run:** the near-box held-out sets, the seed-quality test, `gage_core`,
     `cma_ipop_injection`, the unpolished searches and `saddle_escape`.
   - **Amendment 3 stands.** The ablation and stage 6 run only if `gage_full` passes, the ablation
     then on the wide held-out boxes of S3, full TMDD and uncensored TCL.

## Deviations

Unlike an amendment, a deviation is made after held-out runs began. Each is in `protocol.json`'s
`deviations` with its date and reason.

1. **The wide-box confirmation was stopped before its last seven boxes** (2026-10-27, the owner's
   decision).
   - **Not run:** `emax_turnover`'s boxes 2 to 7, and `gage_full` and `cma_ipop` on its box 1.
     Direct `rtr` and `multistart` ran there. 41 of the 48 boxes are complete in every arm.
   - **Why it was stopped.** `gage_full`'s `rtr` polish on box 1 had run for five hours in a stiff
     corner of the box. Each iteration took minutes of BDF solves with sensitivities, at 30
     iterations per fit.
   - **Why the decision was already settled.** On the 41 complete boxes, multistart solved 25,
     `gage` 13 and `cma-es` 14. Suppose every remaining box had been solved by a search and none
     by multistart. Neither search could then have reached multistart's count, let alone the
     +10-point margin.
   - **How the rule is applied.** The decision rule uses the boxes every compared arm ran. The
     boxes not run are counted on the page, never scored as successes or failures.


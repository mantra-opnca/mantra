# The conventional trust region, a declared step for rtr (issue #413)

`FitConfig::trust_region_step = conventional` replaces `rtr`'s Riemannian step, for one fit, with
Coleman and Li's interior trust region over a declared box of chart coordinates, with fides
0.8.2's acceptance and radius rules (`docs/conventional-trust-region.md`). `rtr`'s own step is the
default and is unchanged bit for bit: every other study under `just validation` holds it.

This study checks the step two ways:

- **Against an independent implementation.** `oracle.py` is NumPy written from Coleman and Li
  (1996) and fides's documented rules. It shares no code with MANTRA: LAPACK's eigensolver and QR
  stand in for MANTRA's Jacobi eigensolver and Gram-Schmidt.
  - It replays every iteration of `crates/mantra-fit/examples/conventional_trust_region_trace.rs`:
    Rosenbrock in a box whose upper side on `x` cuts off the optimum, and a nonnegative least
    squares with unequal units and an upper side.
  - At each iteration it recomputes the step from the problem's own derivatives, which it writes
    again and never reads from the trace.
  - It compares the trial point, the step's length, the proposal taken, the agreement ratio, the
    decision, the next radius and the stop measure, and checks that each fit ends at the known
    constrained optimum.
- **On the population fitters.** `crates/mantra-fit/examples/conventional_trust_region_population.rs`
  fits `rtr` with and without the step on the single-level fixture (`validation/basic`) and on
  each latent structure's acceptance cohort (`tests/support/structured_cohorts.rs`), from one
  start. The box is ten chart units either side of the start on every coordinate.

`just conventional-trust-region` runs it in seconds; `just validation` runs it every commit.

## The independent replay

The columns from Step to Stop measure are the worst relative differences over the trace. The
oracle's tolerances are `1e-8` for the step, its length and the radius, and `1e-6` for the ratio
and the stop measure. A ratio is compared only where its predicted decrease is resolvable against
the objective's rounding. The distance to the optimum must be below `1e-7`.

<!-- oracle:start -->
| Problem | Iterations | Accepted | Proposals taken | Step | Ratio | Radius | Stop measure | Distance to the optimum | Passed |
|---|---:|---:|---|---:|---:|---:|---:|---:|---|
| `rosenbrock_box` | 24 | 22 | subspace 21, truncated 3 | 1.166e-15 | 2.109e-15 | 1.665e-16 | 2.056e-16 | 1.110e-16 | yes |
| `nonnegative_least_squares` | 8 | 8 | subspace 5, truncated 3 | 1.388e-14 | 2.012e-12 | 0 | 1.125e-16 | 5.551e-17 | yes |
<!-- oracle:end -->

## The population fitters

Under the wide box the conventional step reaches `rtr`'s own optimum on every structure `rtr`
fits, to within `1e-4` nats (the agreement the structured optimizers' study holds every optimizer
to). It names no coordinate at a side.

<!-- population:start -->
| Plan | Coordinates | rtr objective | rtr iterations | Conventional iterations | Objective, conventional less rtr | Largest chart difference | Named at a side |
|---|---:|---:|---:|---:|---:|---|---:|
| `single_level` | 11 | -32.98432452 | 7 (converged) | 8 (converged) | 6.850e-12 | 1.459e-08 (`IIV[0]`) | 0 |
| `occasion` | 5 | 60.10966282 | 15 (converged) | 10 (converged) | 3.048e-12 | 2.902e-07 (`IOV_CL[0]`) | 0 |
| `group` | 5 | 44.95999767 | 9 (converged) | 9 (converged) | -6.800e-12 | 3.485e-07 (`IOG_STUDY[0]`) | 0 |
| `group_occasion` | 6 | 47.35466291 | 9 (converged) | 11 (converged) | -3.880e-12 | 1.572e-07 (`IOV_CL[0]`) | 0 |
| `group_chain` | 6 | 74.51442447 | 12 (converged) | 11 (converged) | -2.416e-13 | 1.442e-07 (`IOG_SITE[0]`) | 0 |
<!-- population:end -->

## A side that cuts the optimum off

On the single-level fixture, one side is put halfway from the start to the logged parameter
(structural or residual) `rtr` moves furthest; every other coordinate keeps the wide box.

- The step holds that coordinate strictly inside the side, within `1e-3` of it
  (`AT_DECLARED_BOUND_WITHIN`, in the coordinate's unit).
- The fit is converged on the scaled metric gradient norm, which vanishes at an optimum on a
  side, at an objective above `rtr`'s.
- The fit names that coordinate, and no other, `estimate_at_declared_bound`. This line is a
  boundary diagnostic, so the fit's uncertainty report is not qualified: the box, not the data,
  holds the estimate there.

<!-- binding:start -->
| Coordinate | Start | rtr's optimum | Declared side | Held at | Inside the side by | Objective above rtr's | Converged | Lines `estimate_at_declared_bound` |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `log_SIGMA_ADD` | -3.21888 | -3.65898 | -3.43893 | -3.43893 | 3.477e-13 | 0.3617 | yes | 1 |
<!-- binding:end -->

## Thread invariance

The wide box's fit is the same bytes at 1, 2 and 8 threads.

<!-- threads:start -->
| Threads | SHA-256 of the fit result (first 16) |
|---:|---|
| 1 | `26783d95e1c5b36b` |
| 2 | `26783d95e1c5b36b` |
| 8 | `26783d95e1c5b36b` |
<!-- threads:end -->

## Not covered here

- **The QSP cost and likelihood.** Their tests are `crates/mantra-qsp/tests/wrc.rs` and `fit.rs`.
- **The Fujita benchmark.** A start-29 check reached fides's `380.41` only with the first-order
  solve's sensitivities outside its step control (`--generic-ode-sensitivity-error-control
  excluded`, issue #414). The table is in `docs/conventional-trust-region.md`. It is a scratch
  check, not a recorded study.
- **The scaling benchmarks** (`validation/optimizer_scaling/`, `parallel/`, `large_scale/`). The
  step adds the model Hessian formed whole and a dense eigendecomposition per iteration. It does
  not change how the objective's evaluation is spread over threads.

<!-- evidence-tier: full -->

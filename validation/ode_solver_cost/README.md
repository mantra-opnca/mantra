# The cost of an integrated generic_ode fit (issue #437)

Issue #437 followed issue #434 ([`validation/laplace_fit_cost`](../laplace_fit_cost)) onto the cases
whose ODE the integrator steps: the Michaelis-Menten `mm_oral_ode` and the affine
`warfarin_ode_laplace` forced onto `--generic-ode-backend integrator`. There the time is in
stepping. MANTRA's default ODE tolerances are 1e-8/1e-10; the FeRx case files of the
cross-validation (`validation/ferx/cases/*/ferx/model.ferx`) declare 1e-11/1e-13, and FeRx's own
default is 1e-4/1e-6 (`DEFAULT_RELTOL`, ferx-core f636379). FeRx is timed here, in the same sitting,
at the first two; its harness writes the tolerances it is given into the model, whatever the file
declared (`validation/ferx/harness/src/bin/ferx_fit.rs`). This layer times a fit stage by
stage, single-threaded, from each case's first point, under `lbfgs`, `bfgs`, `rtr` and `rtr`'s
conventional step.

Each stage's commit is checked out under `target/`, its `mantra` built there, and every stage runs
the same command lines in one sitting. Two realizations form the same-bytes gate at every stage: the
default, and the factored joint pass under `tsit45_jet` at every derivative order, which the flat
drive now steps. A stage that holds bits must write every gated fit with the baseline's bytes; the
renderer fails otherwise.

At the last stage the declared realizations run beside the default, at the default tolerances and at
FeRx's: the factored pass under `vern7_jet`, under either explicit pair with the affine split, and
under `tsit45_jet` with the declared eta predictor. They are not the default's bits and are compared
with it by objective. A tolerance ladder measures what tighter steps cost and buy (lever 5: measured,
not built), and a three-node adaptive Gauss-Hermite fit runs with no lanes and with four, whose
second-order node passes the lane loop takes.

FeRx does not integrate `warfarin_ode_laplace`. Its `ode_method = auto` resolves to its exact
linear route for an `[odes]` program structurally affine in the states that reads no model time and
has no absorption forcing (ferx-core f636379, `OdeSpec::effective_solver_opts` in
`crates/ferx-model/src/ode/predictions.rs`): a degree-13 Pade matrix exponential with an error at
roundoff, not at `ode_reltol` (`crates/ferx-model/src/ode/linear.rs`). MANTRA's compiler makes the
same structural choice for this model. So the case is compared with FeRx on MANTRA's own backend,
and never on the integrated rows; the verify script holds FeRx's objective there the same to the bit
at both tolerances. `mm_oral_ode`'s Michaelis-Menten term is not affine, and FeRx integrates it.

On demand: `just on-demand ode-solver-cost` (it builds each stage; about two hours).

<!-- provenance:start -->
Run at `48ef3c8f`, every stage on 1 thread in one sitting on arm64 Darwin (load average 2.12 at the start). FeRx is `validation/ferx/harness/target/release/ferx_fit` on the case's FeRx model with a dense block_omega, one thread, timed in the same sitting at 1e-8/1e-10 (default) and at 1e-11/1e-13 (ferx).
<!-- provenance:end -->

## Stages

<!-- stages:start -->
| stage | commit | change |
|---|---|---|
| baseline | `55c66d83` | before issue #437 (main after #434: tsit45_jet on its carrier drive, the factored pass and its adjoint gradient) |
| flat drive | `81028a47` | the explicit pairs step the state's entries as flat f64 arrays where the recorded program runs, the carrier drive's bits; vern7_jet declared |
| affine split | `bbec373c` | a feed-forward affine block solved in closed form under the declared --generic-ode-backend affine_split |
| lane loop | `91f2e1ca` | a subject's quadrature nodes stepped as lanes of the explicit pairs under --lanes, each lane on its own steps and its own scalar bits |
| startup | `e8694951` | the credited parser built only to answer help: 12 ms less startup on every invocation, the same Cli |
<!-- stages:end -->

## The gated arms

<!-- cost:start -->
| realization | case | optimizer | baseline: ms | flat drive: ms | affine split: ms | lane loop: ms | startup: ms | iterations |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `default` | `mm_oral_ode` | `lbfgs` | 3145.1 | 3145.4 | 3139.1 | 3113.7 | 3121.4 | 47 |
| `default` | `mm_oral_ode` | `bfgs` | 3054.7 | 3060.4 | 3030.2 | 3063.1 | 3084.1 | 49 |
| `default` | `mm_oral_ode` | `rtr` | 4015.6 | 4030.4 | 4026.7 | 4066.7 | 4046.9 | 21 |
| `default` | `mm_oral_ode` | `rtr conventional` | 1790.0 | 1791.8 | 1804.1 | 1812.2 | 1791.8 | 8 |
| `default` | `warfarin_ode_laplace` (integrator) | `lbfgs` | 1319.0 | 1312.8 | 1313.9 | 1320.9 | 1316.7 | 33 |
| `default` | `warfarin_ode_laplace` (integrator) | `bfgs` | 1476.6 | 1471.6 | 1467.4 | 1471.0 | 1480.4 | 41 |
| `default` | `warfarin_ode_laplace` (integrator) | `rtr` | 3407.0 | 3422.4 | 3436.8 | 3440.4 | 3479.3 | 28 |
| `default` | `warfarin_ode_laplace` (integrator) | `rtr conventional` | 1637.0 | 1637.1 | 1640.6 | 1643.3 | 1648.7 | 12 |
| `factored tsit45_jet` | `mm_oral_ode` | `lbfgs` | 2747.4 | 1635.8 | 1650.2 | 1665.4 | 1655.1 | 53 |
| `factored tsit45_jet` | `mm_oral_ode` | `bfgs` | 2603.3 | 1522.9 | 1537.4 | 1554.3 | 1546.1 | 51 |
| `factored tsit45_jet` | `mm_oral_ode` | `rtr` | 1697.4 | 1079.5 | 1090.7 | 1090.2 | 1083.3 | 21 |
| `factored tsit45_jet` | `mm_oral_ode` | `rtr conventional` | 899.2 | 632.7 | 635.1 | 650.0 | 633.5 | 8 |
| `factored tsit45_jet` | `warfarin_ode_laplace` (integrator) | `lbfgs` | 884.3 | 572.9 | 578.0 | 583.7 | 576.0 | 36 |
| `factored tsit45_jet` | `warfarin_ode_laplace` (integrator) | `bfgs` | 931.2 | 590.5 | 589.7 | 593.9 | 591.3 | 41 |
| `factored tsit45_jet` | `warfarin_ode_laplace` (integrator) | `rtr` | 883.5 | 583.0 | 588.8 | 593.4 | 581.4 | 28 |
| `factored tsit45_jet` | `warfarin_ode_laplace` (integrator) | `rtr conventional` | 511.7 | 371.2 | 375.3 | 377.1 | 366.4 | 12 |
<!-- cost:end -->

<!-- bits:start -->
Every stage gives each of the 16 gated arms the baseline's output bytes (the fit's whole JSON result, hashed), which this page's renderer checks, and every repeat of an arm gave the same bytes as its first run. The lane loop's fits are the fits with no lanes apart from their lane counts, also checked here.
<!-- bits:end -->

## The declared realizations, at the last stage

<!-- declared:start -->
| tolerance | case | optimizer | `default`: ms (iterations, objective - default's) | `factored tsit45_jet`: ms (iterations, objective - default's) | `factored vern7_jet`: ms (iterations, objective - default's) | `factored tsit45_jet affine_split`: ms (iterations, objective - default's) | `factored vern7_jet affine_split`: ms (iterations, objective - default's) | `factored tsit45_jet predictor`: ms (iterations, objective - default's) | FeRx ms |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| default | `mm_oral_ode` | `lbfgs` | 3121.4 (47 it, +0.0e+00) | 1651.9 (53 it, -9.9e-05) | 1130.3 (50 it, -9.4e-05) | 1823.4 (55 it, -8.1e-05) | 1376.8 (52 it, -9.5e-05) |  | 1586.7 |
| default | `mm_oral_ode` | `bfgs` | 3084.1 (49 it, +0.0e+00) | 1546.8 (51 it, -6.3e-05) | 1088.3 (51 it, -5.8e-05) | 1631.7 (50 it, -5.6e-05) | 1338.7 (51 it, -5.8e-05) |  | 1574.7 |
| default | `mm_oral_ode` | `rtr` | 4046.9 (21 it, +0.0e+00) | 1079.4 (21 it, -3.5e-06) | 784.3 (21 it, +8.7e-07) | 1277.7 (21 it, +3.5e-06) | 1060.7 (21 it, +1.1e-06) |  |  |
| default | `mm_oral_ode` | `rtr conventional` | 1791.8 (8 it, +0.0e+00) | 637.3 (8 it, -3.5e-06) | 456.7 (8 it, +8.7e-07) | 690.5 (8 it, +3.5e-06) | 570.9 (8 it, +1.1e-06) | 546.9 (8 it, -3.5e-06) |  |
| default | `warfarin_ode_laplace` (integrator) | `lbfgs` | 1316.7 (33 it, +0.0e+00) | 569.9 (36 it, -1.1e-07) | 472.6 (36 it, -2.0e-07) | refused | refused |  |  |
| default | `warfarin_ode_laplace` (integrator) | `bfgs` | 1480.4 (41 it, +0.0e+00) | 586.4 (41 it, +1.0e-07) | 485.8 (41 it, +8.7e-09) | refused | refused |  |  |
| default | `warfarin_ode_laplace` (integrator) | `rtr` | 3479.3 (28 it, +0.0e+00) | 582.6 (28 it, +1.2e-07) | 492.8 (28 it, +2.7e-08) | refused | refused |  |  |
| default | `warfarin_ode_laplace` (integrator) | `rtr conventional` | 1648.7 (12 it, +0.0e+00) | 366.5 (12 it, +1.2e-07) | 307.0 (12 it, +2.7e-08) | refused | refused | 281.3 (12 it, +1.2e-07) |  |
| ferx | `mm_oral_ode` | `lbfgs` | 11501.4 (62 it, -9.5e-05) | 5743.9 (52 it, -9.5e-05) | 2896.9 (55 it, -9.5e-05) | 6183.4 (55 it, -9.5e-05) | 3010.2 (55 it, -9.5e-05) |  | 4645.8 |
| ferx | `mm_oral_ode` | `bfgs` | 9088.9 (50 it, -5.9e-05) | 5435.6 (50 it, -5.9e-05) | 2483.2 (51 it, -5.9e-05) | 5634.6 (51 it, -5.9e-05) | 2739.8 (51 it, -5.9e-05) |  | 4694.7 |
| ferx | `mm_oral_ode` | `rtr` | 10896.5 (21 it, +8.2e-07) | 3953.5 (22 it, +8.2e-07) | 1707.0 (21 it, +8.3e-07) | 4228.5 (21 it, +8.3e-07) | 2106.7 (21 it, +8.3e-07) |  |  |
| ferx | `mm_oral_ode` | `rtr conventional` | 5013.7 (8 it, +8.2e-07) | 2121.1 (8 it, +8.2e-07) | 980.5 (8 it, +8.3e-07) | 2237.8 (8 it, +8.3e-07) | 1114.3 (8 it, +8.3e-07) | 1821.7 (8 it, +8.2e-07) |  |
| ferx | `warfarin_ode_laplace` (integrator) | `lbfgs` | 4382.7 (39 it, -2.1e-07) | 2202.4 (39 it, -2.1e-07) | 1095.5 (39 it, -2.1e-07) | refused | refused |  |  |
| ferx | `warfarin_ode_laplace` (integrator) | `bfgs` | 3904.1 (41 it, +1.3e-08) | 1868.3 (41 it, +1.3e-08) | 937.2 (41 it, +1.3e-08) | refused | refused |  |  |
| ferx | `warfarin_ode_laplace` (integrator) | `rtr` | 8515.9 (28 it, +3.1e-08) | 1710.1 (28 it, +3.1e-08) | 888.2 (28 it, +3.1e-08) | refused | refused |  |  |
| ferx | `warfarin_ode_laplace` (integrator) | `rtr conventional` | 4081.8 (12 it, +3.2e-08) | 1097.8 (12 it, +3.2e-08) | 563.9 (12 it, +3.2e-08) | refused | refused | 813.1 (12 it, +3.1e-08) |  |

Refused by name, before any evaluation: `factored tsit45_jet affine_split` (Error: numerical failure: subject 1 failed during ConditionalModeSearch: unsupported feature: the affine_split backend (--generic-ode-backend affine_split) is refused: the component is affine in its whole state, so the matrix exponential ); `factored vern7_jet affine_split` (Error: numerical failure: subject 1 failed during ConditionalModeSearch: unsupported feature: the affine_split backend (--generic-ode-backend affine_split) is refused: the component is affine in its whole state, so the matrix exponential ).
<!-- declared:end -->

## The tolerance ladder (`mm_oral_ode`, factored `vern7_jet`)

<!-- ladder:start -->
| relative tolerance | optimizer | ms | iterations | objective - tightest's (nats) |
|---:|---|---:|---:|---:|
| 1e-06 | `lbfgs` | 679.7 | 45 | +1.6e-04 |
| 1e-06 | `rtr` | 517.7 | 21 | +8.9e-06 |
| 1e-08 | `lbfgs` | 1126.6 | 50 | +9.3e-07 |
| 1e-08 | `rtr` | 783.0 | 21 | +4.1e-08 |
| 1e-10 | `lbfgs` | 1995.6 | 55 | -7.0e-09 |
| 1e-10 | `rtr` | 1344.5 | 22 | +5.4e-10 |
| 1e-11 | `lbfgs` | 2622.0 | 52 | +0.0e+00 |
| 1e-11 | `rtr` | 1703.4 | 21 | +0.0e+00 |
<!-- ladder:end -->

## The lane loop

<!-- lanes:start -->
| case | lanes | ms | iterations | node passes in lanes |
|---|---:|---:|---:|---:|
| `mm_oral_ode` | 1 | 2708.2 | 21 | 0 |
| `mm_oral_ode` | 4 | 2736.6 | 21 | 6160 |
| `warfarin_ode_laplace` (integrator) | 1 | 5071.4 | 29 | 0 |
| `warfarin_ode_laplace` (integrator) | 4 | 5117.1 | 29 | 15080 |
<!-- lanes:end -->

## `warfarin_ode_laplace` on its own backend, against FeRx

<!-- own_backend:start -->
| realization | optimizer | ms | iterations | FeRx ms | MANTRA / FeRx |
|---|---|---:|---:|---:|---:|
| `default` | `lbfgs` | 144.1 | 39 | 64.1 (47 it) | 2.25 |
| `default` | `bfgs` | 139.7 | 41 | 63.8 (47 it) | 2.19 |
| `default` | `rtr` | 261.6 | 28 |  |  |
| `default` | `rtr conventional` | 126.6 | 12 |  |  |
| `factored` | `lbfgs` | 74.0 | 39 | 64.1 (47 it) | 1.15 |
| `factored` | `bfgs` | 62.7 | 41 | 63.8 (47 it) | 0.98 |
| `factored` | `rtr` | 116.5 | 28 |  |  |
| `factored` | `rtr conventional` | 64.7 | 12 |  |  |
| `factored predictor` | `rtr conventional` | 58.7 | 12 |  |  |

FeRx's `nlopt_lbfgs` on `warfarin_ode_laplace` takes 64.1 ms at 1e-8/1e-10 and 64.2 ms at 1e-11/1e-13, with the same objective to the bit at both (-288.91195123819506). FeRx does not integrate this case: its `ode_method = auto` resolves to its exact linear route for an affine `[odes]` program (ferx-core f636379, `OdeSpec::effective_solver_opts`), a degree-13 Pade matrix exponential with an error at roundoff (`crates/ferx-model/src/ode/linear.rs`), which is MANTRA's own backend for it.
<!-- own_backend:end -->

![Wall time of the factored `tsit45_jet` arm by stage and of the declared `vern7_jet` arm at the last stage, against FeRx](assets/ode_solver_cost.png)

## Reading

- **The flat drive holds bits and pays 1.38-1.71x.** Every factored `tsit45_jet` arm ran faster
  at the flat-drive stage than at the baseline: from 1.38x (`warfarin_ode_laplace`, `rtr`'s
  conventional step) to 1.71x (`mm_oral_ode`, `bfgs`). It gave the baseline's bytes. The default
  arms do not step the explicit pairs, and no stage moved them by more than 3%.
- **`mm_oral_ode` under the declared `vern7_jet` is faster than FeRx at both tolerances.** At
  1e-8/1e-10, `lbfgs` took 1130 ms against FeRx's 1587 (0.71x) and `bfgs` 1088 against 1575 (0.69x).
  At the FeRx cases' 1e-11/1e-13 the gap is wider: 2897 against 4646 (0.62x) and 2483 against 4695
  (0.53x). Under `tsit45_jet` the factored pass is level with FeRx at 1e-8 (1.04x and 0.98x) and
  slower at 1e-11 (1.24x and 1.16x). The default realization takes about twice FeRx's time at
  both tolerances (1.94-2.48x). The fastest MANTRA arm is `rtr`'s conventional step under
  `vern7_jet`: 457 ms at 1e-8 and 981 ms at 1e-11, in 8 iterations.
- **`warfarin_ode_laplace` on its own backend is at FeRx's time under the factored pass.**
  - Factored `bfgs` took 62.7 ms against FeRx's 63.8 (0.98x).
  - Factored `lbfgs` took 74.0 against 64.1 (1.15x).
  - `rtr`'s conventional step with the declared eta predictor took 58.7 ms, under FeRx's 64.
  - The default, unfactored pass is 2.2x FeRx.
  - MANTRA's quasi-Newton fits take 39-41 iterations to FeRx's 47, so the gap that remains is per
    iteration.
  - A profile outside this report put about 12.6 ms of each fit in fixed work. That is 1.5 ms for
    the starting evaluation, 1.9 for the first gradient, 3.0 for the closing two-start (issue
    #400) and 2.3 for the closing metrics and diagnostics.
- **The startup stage's 12 ms are not visible on these second-long fits.** No gated arm moved by
  more than 3% from the lane-loop stage. Its saving is in the own-backend rows above, where 12 ms is
  a fifth of a fit: `mantra --version` went from 17 ms to 5.
- **The affine split is slower here, and is kept declared.** On `mm_oral_ode`, every arm under it
  took longer than the same stepper without it, at both tolerances. For example, `vern7_jet`
  `lbfgs` took 1377 ms against 1130 at 1e-8, because the jet matrix exponential and its product at
  every stage cost more than stepping the one-state depot. It is refused by name where the whole
  system is affine, as on `warfarin_ode_laplace`.
- **The declared eta predictor cuts `rtr`'s conventional step by 14-26%:**

  | case | tolerance | without predictor | with predictor |
  | --- | --- | ---: | ---: |
  | `mm_oral_ode` | 1e-8 | 637 ms | 547 ms |
  | `mm_oral_ode` | 1e-11 | 2121 ms | 1822 ms |
  | `warfarin_ode_laplace` (integrated) | 1e-8 | 367 ms | 281 ms |
  | `warfarin_ode_laplace` (integrated) | 1e-11 | 1098 ms | 813 ms |
- **Tightening costs time and buys little past 1e-8 (lever 5: measured, not built).** From
  1e-6 to 1e-11, `vern7_jet` `lbfgs` takes 3.9x as long (680 ms to 2622). The objective moves
  1.6e-4 nats at 1e-6, 9.3e-7 at 1e-8 and 7e-9 at 1e-10 against the tightest.
- **The lane loop holds bits and gives no CPU gain.** With four lanes the three-node adaptive
  Gauss-Hermite fits took 1.01x the time with none, on the same bytes apart from the lane counts.
  It is groundwork for a device back end, not a CPU lever.
- **The discrete adjoint was prototyped and not built.** Its reverse sweep over the recorded
  second-order step program, with the forward pass, cost 0.94x the third-order forward pass it
  would replace, on one `mm_oral_ode` subject. That pass is about a quarter of a factored
  `vern7_jet` fit at 1e-11, so the ceiling was under 2% of a fit. FeRx's first-order BFGS mode
  search was not built either: it is a measured difference, not a lever this study pulled.

## One solver chosen per fit (issue #476)

The stages above measure a solver someone named. Here the fit chooses for itself
(`--ode-solver per_fit`, [`docs/execution-contract.md`](../../docs/execution-contract.md), "One ODE
solver per fit") and is compared with today's defaults. [`per_fit_go_rule.json`](per_fit_go_rule.json)
was committed before any measurement and decides whether the choice becomes the default. The two
models marked `(dev)` set its constants; the rest were not looked at before the full run.

<!-- per-fit-provenance:start -->
<!-- per-fit-provenance:end -->

<!-- per-fit-verdict:start -->
<!-- per-fit-verdict:end -->

<!-- per-fit-figure:start -->
<!-- per-fit-figure:end -->

Times are medians on one thread, the two arms alternating.

<!-- per-fit-cost:start -->
<!-- per-fit-cost:end -->

What each fit chose and why:

<!-- per-fit-choice:start -->
<!-- per-fit-choice:end -->

Each objective against a tight solve at the same estimates:

<!-- per-fit-objective:start -->
<!-- per-fit-objective:end -->

<!-- per-fit-failures:start -->
<!-- per-fit-failures:end -->

## The implicit side (issue #476)

A stiff fit keeps `bdf`, so what is left to gain there is a cheaper implicit solve. These are declared
options that already exist, measured; no default changes on them.

<!-- implicit-provenance:start -->
<!-- implicit-provenance:end -->

`rodas4_jet` at every derivative order, with the factored joint pass, on the stiff models above:

<!-- implicit-stiff:start -->
<!-- implicit-stiff:end -->

Two iterations of `mantra qsp fit` on published reaction networks:

<!-- implicit-networks:start -->
<!-- implicit-networks:end -->

<!-- evidence-tier: full -->

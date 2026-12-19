# The cost of an integrated generic_ode fit (issue #437)

Issue #437 followed issue #434 ([`validation/laplace_fit_cost`](../laplace_fit_cost)) onto the cases
whose ODE the integrator steps: the Michaelis-Menten `mm_oral_ode` and `warfarin_ode_laplace` under
`--generic-ode-backend integrator`, as the FeRx benchmarks run them. There the time is in stepping,
and FeRx runs its integrator at 1e-11/1e-13 where MANTRA's default is 1e-8/1e-10. This layer times a
fit stage by stage, single-threaded, from each case's first point, under `lbfgs`, `bfgs`, `rtr` and
`rtr`'s conventional step.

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

On demand: `just on-demand ode-solver-cost` (it builds each stage; about an hour and a half).

<!-- provenance:start -->
Run at `89b7b402`, every stage on 1 thread in one sitting on arm64 Darwin (load average 7.33 at the start). FeRx's rows are `validation/ferx/reports/optimizer_benchmark.json`, at its tolerances 1e-11/1e-13.
<!-- provenance:end -->

## Stages

<!-- stages:start -->
| stage | commit | change |
|---|---|---|
| baseline | `55c66d83` | before issue #437 (main after #434: tsit45_jet on its carrier drive, the factored pass and its adjoint gradient) |
| flat drive | `81028a47` | the explicit pairs step the state's entries as flat f64 arrays where the recorded program runs, the carrier drive's bits; vern7_jet declared |
| affine split | `bbec373c` | a feed-forward affine block solved in closed form under the declared --generic-ode-backend affine_split |
| lane loop | `91f2e1ca` | a subject's quadrature nodes stepped as lanes of the explicit pairs under --lanes, each lane on its own steps and its own scalar bits |
<!-- stages:end -->

## The gated arms

<!-- cost:start -->
| realization | case | optimizer | baseline: ms | flat drive: ms | affine split: ms | lane loop: ms | iterations |
|---|---|---|---:|---:|---:|---:|---:|
| `default` | `mm_oral_ode` | `lbfgs` | 3183.7 | 3223.7 | 3153.4 | 3133.2 | 47 |
| `default` | `mm_oral_ode` | `bfgs` | 3142.7 | 3116.0 | 3054.2 | 3078.8 | 49 |
| `default` | `mm_oral_ode` | `rtr` | 4152.0 | 4143.0 | 4062.2 | 4065.4 | 21 |
| `default` | `mm_oral_ode` | `rtr conventional` | 1864.6 | 1838.7 | 1801.4 | 1822.8 | 8 |
| `default` | `warfarin_ode_laplace` (integrator) | `lbfgs` | 1362.5 | 1349.7 | 1307.3 | 1320.1 | 33 |
| `default` | `warfarin_ode_laplace` (integrator) | `bfgs` | 1515.5 | 1518.8 | 1467.3 | 1474.2 | 41 |
| `default` | `warfarin_ode_laplace` (integrator) | `rtr` | 3541.1 | 3517.1 | 3394.6 | 3439.8 | 28 |
| `default` | `warfarin_ode_laplace` (integrator) | `rtr conventional` | 1689.3 | 1682.7 | 1627.9 | 1642.9 | 12 |
| `factored tsit45_jet` | `mm_oral_ode` | `lbfgs` | 2839.9 | 1680.3 | 1630.4 | 1656.2 | 53 |
| `factored tsit45_jet` | `mm_oral_ode` | `bfgs` | 2633.3 | 1564.9 | 1526.4 | 1548.9 | 51 |
| `factored tsit45_jet` | `mm_oral_ode` | `rtr` | 1758.2 | 1101.7 | 1073.4 | 1087.2 | 21 |
| `factored tsit45_jet` | `mm_oral_ode` | `rtr conventional` | 931.3 | 649.6 | 635.4 | 644.9 | 8 |
| `factored tsit45_jet` | `warfarin_ode_laplace` (integrator) | `lbfgs` | 912.4 | 586.0 | 568.0 | 579.2 | 36 |
| `factored tsit45_jet` | `warfarin_ode_laplace` (integrator) | `bfgs` | 947.3 | 601.0 | 586.9 | 594.1 | 41 |
| `factored tsit45_jet` | `warfarin_ode_laplace` (integrator) | `rtr` | 917.1 | 596.6 | 582.0 | 589.4 | 28 |
| `factored tsit45_jet` | `warfarin_ode_laplace` (integrator) | `rtr conventional` | 525.8 | 383.1 | 369.0 | 377.2 | 12 |
<!-- cost:end -->

<!-- bits:start -->
Every stage gives each of the 16 gated arms the baseline's output bytes (the fit's whole JSON result, hashed), which this page's renderer checks, and every repeat of an arm gave the same bytes as its first run. The lane loop's fits are the fits with no lanes apart from their lane counts, also checked here.
<!-- bits:end -->

## The declared realizations, at the last stage

<!-- declared:start -->
| tolerance | case | optimizer | `default`: ms (iterations, objective - default's) | `factored tsit45_jet`: ms (iterations, objective - default's) | `factored vern7_jet`: ms (iterations, objective - default's) | `factored tsit45_jet affine_split`: ms (iterations, objective - default's) | `factored vern7_jet affine_split`: ms (iterations, objective - default's) | `factored tsit45_jet predictor`: ms (iterations, objective - default's) | FeRx ms |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| default | `mm_oral_ode` | `lbfgs` | 3133.2 (47 it, +0.0e+00) | 1649.7 (53 it, -9.9e-05) | 1145.7 (50 it, -9.4e-05) | 1830.3 (55 it, -8.1e-05) | 1398.4 (52 it, -9.5e-05) |  | 1630.1 |
| default | `mm_oral_ode` | `bfgs` | 3078.8 (49 it, +0.0e+00) | 1545.1 (51 it, -6.3e-05) | 1096.3 (51 it, -5.8e-05) | 1645.7 (50 it, -5.6e-05) | 1358.2 (51 it, -5.8e-05) |  | 1615.2 |
| default | `mm_oral_ode` | `rtr` | 4065.4 (21 it, +0.0e+00) | 1091.1 (21 it, -3.5e-06) | 799.7 (21 it, +8.7e-07) | 1290.6 (21 it, +3.5e-06) | 1072.9 (21 it, +1.1e-06) |  |  |
| default | `mm_oral_ode` | `rtr conventional` | 1822.8 (8 it, +0.0e+00) | 641.1 (8 it, -3.5e-06) | 468.6 (8 it, +8.7e-07) | 702.1 (8 it, +3.5e-06) | 580.1 (8 it, +1.1e-06) | 559.1 (8 it, -3.5e-06) |  |
| default | `warfarin_ode_laplace` (integrator) | `lbfgs` | 1320.1 (33 it, +0.0e+00) | 578.3 (36 it, -1.1e-07) | 483.5 (36 it, -2.0e-07) | refused | refused |  | 76.2 |
| default | `warfarin_ode_laplace` (integrator) | `bfgs` | 1474.2 (41 it, +0.0e+00) | 597.7 (41 it, +1.0e-07) | 496.9 (41 it, +8.7e-09) | refused | refused |  | 68.6 |
| default | `warfarin_ode_laplace` (integrator) | `rtr` | 3439.8 (28 it, +0.0e+00) | 589.8 (28 it, +1.2e-07) | 502.8 (28 it, +2.7e-08) | refused | refused |  |  |
| default | `warfarin_ode_laplace` (integrator) | `rtr conventional` | 1642.9 (12 it, +0.0e+00) | 374.3 (12 it, +1.2e-07) | 319.9 (12 it, +2.7e-08) | refused | refused | 292.3 (12 it, +1.2e-07) |  |
| ferx | `mm_oral_ode` | `lbfgs` | 11569.8 (62 it, -9.5e-05) | 5752.2 (52 it, -9.5e-05) | 2896.9 (55 it, -9.5e-05) | 6214.0 (55 it, -9.5e-05) | 3035.6 (55 it, -9.5e-05) |  | 1630.1 |
| ferx | `mm_oral_ode` | `bfgs` | 9117.7 (50 it, -5.9e-05) | 5419.6 (50 it, -5.9e-05) | 2510.3 (51 it, -5.9e-05) | 5566.6 (51 it, -5.9e-05) | 2771.0 (51 it, -5.9e-05) |  | 1615.2 |
| ferx | `mm_oral_ode` | `rtr` | 11152.9 (21 it, +8.2e-07) | 3926.9 (22 it, +8.2e-07) | 1710.1 (21 it, +8.3e-07) | 4189.1 (21 it, +8.3e-07) | 2111.5 (21 it, +8.3e-07) |  |  |
| ferx | `mm_oral_ode` | `rtr conventional` | 5092.5 (8 it, +8.2e-07) | 2116.0 (8 it, +8.2e-07) | 997.1 (8 it, +8.3e-07) | 2231.2 (8 it, +8.3e-07) | 1128.4 (8 it, +8.3e-07) | 1833.0 (8 it, +8.2e-07) |  |
| ferx | `warfarin_ode_laplace` (integrator) | `lbfgs` | 4431.1 (39 it, -2.1e-07) | 2198.7 (39 it, -2.1e-07) | 1112.4 (39 it, -2.1e-07) | refused | refused |  | 76.2 |
| ferx | `warfarin_ode_laplace` (integrator) | `bfgs` | 3934.7 (41 it, +1.3e-08) | 1866.3 (41 it, +1.3e-08) | 946.2 (41 it, +1.3e-08) | refused | refused |  | 68.6 |
| ferx | `warfarin_ode_laplace` (integrator) | `rtr` | 8614.3 (28 it, +3.1e-08) | 1724.1 (28 it, +3.1e-08) | 904.8 (28 it, +3.1e-08) | refused | refused |  |  |
| ferx | `warfarin_ode_laplace` (integrator) | `rtr conventional` | 4118.3 (12 it, +3.2e-08) | 1103.5 (12 it, +3.2e-08) | 577.5 (12 it, +3.2e-08) | refused | refused | 828.9 (12 it, +3.1e-08) |  |

Refused by name, before any evaluation: `factored tsit45_jet affine_split` (Error: numerical failure: subject 1 failed during ConditionalModeSearch: unsupported feature: the affine_split backend (--generic-ode-backend affine_split) is refused: the component is affine in its whole state, so the matrix exponential ); `factored vern7_jet affine_split` (Error: numerical failure: subject 1 failed during ConditionalModeSearch: unsupported feature: the affine_split backend (--generic-ode-backend affine_split) is refused: the component is affine in its whole state, so the matrix exponential ).
<!-- declared:end -->

## The tolerance ladder (`mm_oral_ode`, factored `vern7_jet`)

<!-- ladder:start -->
| relative tolerance | optimizer | ms | iterations | objective - tightest's (nats) |
|---:|---|---:|---:|---:|
| 1e-06 | `lbfgs` | 693.3 | 45 | +1.6e-04 |
| 1e-06 | `rtr` | 537.7 | 21 | +8.9e-06 |
| 1e-08 | `lbfgs` | 1151.4 | 50 | +9.3e-07 |
| 1e-08 | `rtr` | 799.8 | 21 | +4.1e-08 |
| 1e-10 | `lbfgs` | 2040.3 | 55 | -7.0e-09 |
| 1e-10 | `rtr` | 1372.6 | 22 | +5.4e-10 |
| 1e-11 | `lbfgs` | 2670.2 | 52 | +0.0e+00 |
| 1e-11 | `rtr` | 1726.7 | 21 | +0.0e+00 |
<!-- ladder:end -->

## The lane loop

<!-- lanes:start -->
| case | lanes | ms | iterations | node passes in lanes |
|---|---:|---:|---:|---:|
| `mm_oral_ode` | 1 | 2757.4 | 21 | 0 |
| `mm_oral_ode` | 4 | 2782.1 | 21 | 6160 |
| `warfarin_ode_laplace` (integrator) | 1 | 5125.1 | 29 | 0 |
| `warfarin_ode_laplace` (integrator) | 4 | 5201.9 | 29 | 15080 |
<!-- lanes:end -->

![Wall time of the factored `tsit45_jet` arm by stage and of the declared `vern7_jet` arm at the last stage, against FeRx](assets/ode_solver_cost.png)

## Reading

The run is one sitting on a machine that was not quiet (load average 7.3 at the start), so the
numbers compare stages with each other, not with another day's run. Every claim below is asserted by
`verify_ode_solver_cost.py`.

- **The flat drive is the bit-holding gain.** Every factored `tsit45_jet` arm is 1.37x to 1.69x
  faster at the flat drive than at the baseline with the same output bytes: `mm_oral_ode` under
  `lbfgs` from 2840 to 1680 ms, `warfarin_ode_laplace` (integrator) from 912 to 586 ms. The later
  stages hold it there. No stage touches the default's BDF path, whose arms stay within 5% of the
  baseline at every stage.
- **`vern7_jet` (declared) is where `mm_oral_ode` passes FeRx at MANTRA's tolerance.** At the
  default 1e-8/1e-10 the factored `vern7_jet` fit takes 1146 ms under `lbfgs` and 1096 ms under
  `bfgs`, against FeRx's 1630 and 1615 ms at its own 1e-11/1e-13, and about 2.5x faster than the
  baseline's factored `tsit45_jet` (2840 ms); its objective is within 1e-4 nats of the default's. At FeRx's
  tolerance it takes 2897 ms under `lbfgs`, 1.8x FeRx's time: the gap at equal tolerance is
  narrowed (the default takes 11570 ms there), not closed.
- **`warfarin_ode_laplace` integrated is not closed.** FeRx's 76 ms (`nlopt_lbfgs`) stays well under
  the best integrated MANTRA fit, factored `vern7_jet` at 484 ms; this layer does not measure why.
  The plan's own backend for this affine system is the matrix exponential, which steps nothing
  (`validation/laplace_fit_cost`), and the affine split refuses it by name for the same reason.
- **The affine split does not pay on `mm_oral_ode`.** With the depot solved in closed form the
  factored fits are slower: `vern7_jet` under `lbfgs` from 1146 to 1398 ms, `tsit45_jet` from 1650 to
  1830 ms; the jet matrix exponential and its multiply at every stage cost more than the steps they
  save. It stays declared for stiff linear upstream blocks, where the integrator would step what the
  closed form does not.
- **The eta predictor (declared)** shortens the conventional trust region's factored `tsit45_jet`
  fit from 641 to 559 ms on `mm_oral_ode` and from 374 to 292 ms on `warfarin_ode_laplace`.
- **Tolerance (lever 5, measured, not built).** From 1e-6 to 1e-11 a factored `vern7_jet` fit of
  `mm_oral_ode` costs 3.9x under `lbfgs` and 3.2x under `rtr`. At the default 1e-8 the objective is
  within 1e-6 nats of the tightest; at 1e-6 it is 1.6e-4 nats off under `lbfgs`. FeRx's tolerance
  buys no objective a fit can resolve here.
- **The lane loop holds bits and saves no time on the CPU.** Four lanes take 6160 of the
  `mm_oral_ode` fit's node passes and 15080 of `warfarin_ode_laplace`'s, with the fits' bytes equal
  apart from the lane counts, and the wall time within 2% of one lane. It is groundwork for a device
  back end (issue #88), not a CPU saving.
- **The discrete adjoint (lever 3) was not built.** A session prototype (not in this report)
  differentiated the recorded order-2 step program in reverse on one `mm_oral_ode` subject: the
  forward pass at order 2 and the reverse sweep took 4604 us against 4907 us for the order-3 forward
  pass it would replace (0.94x), and the order-3 pass is about a quarter of a factored `vern7_jet` fit
  at FeRx's tolerance, so at most about 1.6% of a fit was to be had.

<!-- evidence-tier: full -->

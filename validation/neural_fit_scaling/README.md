# Network-gradient scaling (issue #103)

**Question.** Does the `network_reverse` realization of the implicit-adjoint `LaplaceContinuous`
gradient (`docs/neural-networks.md`, "Fitting and its envelope") give the same gradient as the
forward-jet adjoint and the full closure, at a cost that grows linearly in a network's weights, and
do L-BFGS fits on it reach what fits on the full closure reach?

**Protocol.** [`predeclared.json`](predeclared.json) fixes the scenario matrix, seeds, budgets and
gates; it was committed before the study ran, and its `fits.revision_note` records the two changes
made before then (a declared L2 weight penalty and a 3000-iteration budget, each after a dry run of
the smallest tier showed the fit comparison as first written to be ill-posed). In short: an oral
one-compartment model whose clearance is multiplied by a positive network of four baseline
covariates, at 31, 63, 261 and 977 weights (one or two tanh hidden layers), with one or three
random effects and 50 or 200 subjects, data simulated from each model at its seeded Glorot
initialization. Every gradient arm runs in its own process
(`crates/mantra-fit/examples/neural_gradient_scaling.rs`): one warm evaluation, then the median of
three, and the process's peak resident set. The full closure runs at 31 and 63 weights only (its
fourth-order jet is the reason this study exists); the forward-jet adjoint at 977 weights runs on
one thread, under the same 1200 s budget. Every arm also runs under a memory budget (8 GiB; 16 GiB
per fit) that the driver enforces by polling the process's resident set: an arm past either budget
is stopped and reported as over it, never dropped, and G2 reads either as the forward-jet adjoint
being infeasible. The memory budget and the driver's checkpoint were added after the first run, which
the forward-jet arm at 977 weights ended by exhausting the machine's memory (`gradient_budget.
revision_note`). Fits are `lbfgs` with `--population-prior` (normal(0, 1) on every weight,
`map(LaplaceContinuous)`), against the same fit with `--laplace-gradient-backend
full-implicit-closure`; with networks present a fit takes `network_reverse` wherever the reduction
exists, so the fit comparison is against the full closure, the other exact realization.

Run with `just on-demand neural-fit-scaling` (about 2.5 hours, on a clean tree; a run that dies
resumes from its checkpoint at the same revision). The tables below are
rendered from [`reports/neural_fit_scaling.json`](reports/neural_fit_scaling.json) by
`validation/scripts/render_neural_fit_scaling.py`.

## Gates

<!-- gates:start -->
| gate | measured | verdict |
|:---|:---|:---|
| G1 agreement | worst vs forward_jet: 1.63e-15, worst vs closure: 3.81e-15 | pass |
| G2 cost at 261 weights | q1 n50: forward-jet memory_budget; q1 n200: forward-jet memory_budget; q3 n50: forward-jet memory_budget; q3 n200: forward-jet memory_budget | pass |
| G3 slope 63 to 977 weights | q1 n50: 0.72; q1 n200: 0.71; q3 n50: 0.70; q3 n200: 0.67 | pass |
| G4 fits | t32: pass; t64: fail; t256: pass | FAIL |
| failures | 8 arms or fits failed or stopped by a time or memory budget; 0 failed subjects | counted |
<!-- gates:end -->

### Reading the verdicts

- **G1** holds to rounding: the three realizations agree to about `4e-15` of the gradient's largest
  entry, against a gate of `1e-9`.
- **G2 passes on memory alone.** Every forward-jet arm at 261 weights went past the 8 GiB memory
  budget within a second, so no time or memory ratio was measured there. The budget was added after
  the first run ([`reports/first_run_fdb66499.log`](reports/first_run_fdb66499.log), its driver's own
  log; it died before writing a report), in which the one-effect, 50-subject forward-jet arm finished
  in 194 s against `network_reverse`'s 0.013 s. The forward-jet adjoint at that size is infeasible
  under the declared budget, not in principle; the time ratio it had there is about `7e-5`.
- **G3**: the slope from 63 to 977 weights is 0.67 to 0.72. At these sizes each subject's fixed costs
  (its mode search and the reduced plan's kernel) are most of the time, so a slope below one says the
  cost grows at most linearly over this envelope; that the weight-dependent part is linear for larger
  networks is the operation count in `docs/neural-networks.md`, not something this slope shows.
- **G4 fails at 63 weights.** Neither fit there converged: both ran out the 3000-iteration budget and
  ended `9.6e-6` apart in relative objective, against a gate of `1e-6`, the `network_reverse` fit the
  lower. With the gradients equal to rounding (G1), the difference is two unconverged paths across
  the over-parameterized network's flat directions, not a different gradient; but the gate as declared
  is failed, and a fit comparison of this kind needs fits that converge, which the conditional-mode
  noise floor does not give at this size. At 31 weights both fits stopped on their own and agree to
  `8e-10`. The 261-weight fit ran out its budget too (2070 s).

## Gradient cost

![Population gradient time against network weights, by realization](assets/neural_gradient_scaling.svg)

<!-- gradients:start -->
| tier | weights | q | subjects | closure s | forward-jet s | network_reverse s | time ratio nr/fj | closure MiB | forward-jet MiB | network_reverse MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| t32 | 31 | 1 | 50 | 0.05448 | 0.02284 | 0.004139 | 0.181 | 90 | 84 | 12 |
| t32 | 31 | 1 | 200 | 0.2163 | 0.07624 | 0.01096 | 0.144 | 139 | 87 | 16 |
| t32 | 31 | 3 | 50 | 0.1898 | 0.02829 | 0.005509 | 0.195 | 132 | 84 | 13 |
| t32 | 31 | 3 | 200 | 0.7242 | 0.1046 | 0.01719 | 0.164 | 186 | 89 | 16 |
| t64 | 63 | 1 | 50 | 0.3274 | 0.1681 | 0.005558 | 0.033 | 774 | 478 | 13 |
| t64 | 63 | 1 | 200 | 1.253 | 0.6735 | 0.01387 | 0.021 | 1010 | 478 | 17 |
| t64 | 63 | 3 | 50 | 0.8734 | 0.2203 | 0.008029 | 0.036 | 1020 | 512 | 13 |
| t64 | 63 | 3 | 200 | 3.384 | 0.8364 | 0.02278 | 0.027 | 1160 | 523 | 18 |
| t256 | 261 | 1 | 50 | not run | memory_budget (0.8 s) | 0.01249 | - | - | - | 16 |
| t256 | 261 | 1 | 200 | not run | memory_budget (0.6 s) | 0.03313 | - | - | - | 22 |
| t256 | 261 | 3 | 50 | not run | memory_budget (0.6 s) | 0.01797 | - | - | - | 17 |
| t256 | 261 | 3 | 200 | not run | memory_budget (0.6 s) | 0.04913 | - | - | - | 23 |
| t1024 | 977 | 1 | 50 | not run | memory_budget (0.9 s) | 0.04042 | - | - | - | 27 |
| t1024 | 977 | 1 | 200 | not run | memory_budget (0.9 s) | 0.09704 | - | - | - | 36 |
| t1024 | 977 | 3 | 50 | not run | memory_budget (1.0 s) | 0.05546 | - | - | - | 28 |
| t1024 | 977 | 3 | 200 | not run | memory_budget (0.9 s) | 0.1456 | - | - | - | 37 |
<!-- gradients:end -->

## Fits

<!-- fits:start -->
| tier | gradient | converged | objective (MAP) | iterations | seconds |
|:---|:---|:---|---:|---:|---:|
| t32 | network_reverse | no (own stop) | 167.7140446 | 1436 | 40.14 |
| t32 | full_closure | no (own stop) | 167.7140447 | 690 | 60.1 |
| t64 | network_reverse | no (iteration budget) | 92.26023666 | 3000 | 47.59 |
| t64 | full_closure | no (iteration budget) | 92.26111847 | 3000 | 1265.48 |
| t256 | network_reverse | no (iteration budget) | 275.6817228 | 3000 | 2070.23 |
<!-- fits:end -->

## Thread and build invariance

A network fit gives the same bytes at every thread count.
`crates/mantra-fit/tests/network_parallel_invariance.rs` fits each example at 1, 2 and 8 threads:
the covariate network (`network_reverse`) and the network in a `generic_ode` right-hand side
(`network_forward`, four of the example's subjects). The fits must be byte-identical, and so must
their default uncertainty reports, conditional on the weights. Only timing and the recorded thread
count are left out of the comparison. The test runs in `just check`.

The test can fail. Summing the subjects' gradients in reverse whenever more than one thread is
asked for, in `assemble_population_laplace_adjoint_gradient`, made both tests fail at 2 threads
(checked at `fff766a6`, then reverted).

The network work also changed nothing else. `just execution-invariance f9c9fdb8` compares the
release build before the network grammar with this one, at 1 and 4 threads. It covers every fit,
uncertainty and command case of `validation/execution`. Its report is
[`reports/execution_invariance_f9c9fdb8.json`](reports/execution_invariance_f9c9fdb8.json). The
baseline cannot load a network, so no network case is among them; the test above holds those.

<!-- invariance:start -->
| measure | value |
|:---|:---|
| baseline | `f9c9fdb8` (the roadmap move just before the network grammar) |
| new build | `fff766a6` (clean tree) |
| cases | 371 |
| byte-identical | 371 |
| unexpected differences | 0 |
| recorded expected patterns that matched nothing | 16 |

The gate's exit status was a failure only through the last row: its 16 recorded expected patterns describe changes against its own older baseline (`9a46f194`), which lie before this one.
<!-- invariance:end -->

## Networks inside the right-hand side

**Question.** A network that reads the ODE state inside a `generic_ode` right-hand side has no
bottleneck to reduce, so `network_reverse` does not exist for it; its gradient is the
`network_forward` realization (`docs/neural-networks.md`): the forward-jet adjoint with every
subject's jet theta-linear, its higher-order pass on the jet stepper (`Rodas4Jet`) whatever the
policy names. Does it give the forward-jet adjoint's gradient on the same stepper and the full
closure's within the ODE tolerance, at a cost that grows linearly in the weights, and does an
L-BFGS fit on it reach a stop of its own?

**Protocol.** [`predeclared_in_rhs.json`](predeclared_in_rhs.json), committed before the study ran,
fixes the matrix, budgets and gates (H1 to H4). In short: `validation/neural_prediction`'s dynamics
model (a two-compartment `generic_ode` with IV and oral doses and a falling `RENAL` series) with a
network of `Central` and `RENAL` added to the central balance, at 33, 67, 265 and 981 weights,
with one or two random effects and 50 or 200 subjects, data simulated at each model's seeded
initialization. The arms are `network_forward` at every tier; the forward-jet adjoint on the default
stepper (the realization a fit of this plan took before `network_forward`, the cost comparator) at
33, 67 and 265 weights; the forward-jet adjoint on `Rodas4Jet` (the agreement comparator, on
`network_forward`'s own stepper) and the full closure at 33 weights. Budgets are those of the study
above: 1200 s and 8 GiB per arm, each arm in its own process. There is no full-closure fit: at 33
weights its gradient alone is about 36 s for 50 subjects, so a fit of the 1600 to 2350 iterations
the dynamics fits of `validation/neural_prediction` took would run about 20 hours; agreement with
the closure is held at the gradient instead. The fits are a 33-weight `lbfgs` fit to its own stop
and 25 timed iterations at 265 weights.

Run with `just on-demand neural-fit-scaling-in-rhs` (about 3.5 to 4.5 hours, on a clean tree;
`python3 validation/scripts/neural_fit_scaling_evidence.py --in-rhs --preview` is a 16-subject look
into `target/`). The tables are rendered from
[`reports/neural_fit_scaling_in_rhs.json`](reports/neural_fit_scaling_in_rhs.json).

<!-- in_rhs_gates:start -->
| gate | measured | verdict |
|:---|:---|:---|
| H1 agreement | worst vs forward-jet on Rodas4Jet: 1.36e-12, worst vs closure: 1.28e-06 | FAIL |
| H2 cost at 265 weights | q1 n50: forward-jet memory_budget; q1 n200: forward-jet memory_budget; q2 n50: forward-jet memory_budget; q2 n200: forward-jet memory_budget | pass |
| H3 slope 67 to 981 weights | q1 n50: 1.01; q1 n200: 1.02; q2 n50: 1.03; q2 n200: - | FAIL |
| H4 fits | i33: pass; i265: pass | pass |
| failures | 7 arms or fits failed or stopped by a time or memory budget; 0 failed subjects | counted |
<!-- in_rhs_gates:end -->

![Population gradient time against network weights for a network inside the right-hand side](assets/neural_gradient_scaling_in_rhs.svg)

<!-- in_rhs_gradients:start -->
| tier | weights | q | subjects | closure s | forward-jet s | forward-jet on Rodas4Jet s | network_forward s | time ratio nf/fj | closure MiB | forward-jet MiB | network_forward MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| i33 | 33 | 1 | 50 | 13.18 | 16.66 | 123.1 | 2.161 | 0.130 | 102 | 264 | 19 |
| i33 | 33 | 1 | 200 | 51.65 | 65.53 | not run | 8.789 | 0.134 | 137 | 254 | 22 |
| i33 | 33 | 2 | 50 | 36.23 | 20.09 | 130.9 | 3.876 | 0.193 | 165 | 275 | 21 |
| i33 | 33 | 2 | 200 | 142.5 | 79.69 | not run | 15.52 | 0.195 | 206 | 280 | 26 |
| i67 | 67 | 1 | 50 | not run | timeout (1200.0 s) | not run | 4.275 | - | - | - | 26 |
| i67 | 67 | 1 | 200 | not run | not run | not run | 16.64 | - | - | - | 32 |
| i67 | 67 | 2 | 50 | not run | timeout (1200.1 s) | not run | 6.457 | - | - | - | 29 |
| i67 | 67 | 2 | 200 | not run | not run | not run | 25.41 | - | - | - | 36 |
| i265 | 265 | 1 | 50 | not run | memory_budget (0.9 s) | not run | 12.51 | - | - | - | 111 |
| i265 | 265 | 1 | 200 | not run | memory_budget (0.6 s) | not run | 48.74 | - | - | - | 117 |
| i265 | 265 | 2 | 50 | not run | memory_budget (0.6 s) | not run | 22.46 | - | - | - | 161 |
| i265 | 265 | 2 | 200 | not run | memory_budget (0.6 s) | not run | 87.02 | - | - | - | 161 |
| i981 | 981 | 1 | 50 | not run | not run | not run | 64.48 | - | - | - | 1334 |
| i981 | 981 | 1 | 200 | not run | not run | not run | 260 | - | - | - | 1493 |
| i981 | 981 | 2 | 50 | not run | not run | not run | 103.2 | - | - | - | 1787 |
| i981 | 981 | 2 | 200 | not run | not run | not run | timeout (1200.2 s) | - | - | - | - |
<!-- in_rhs_gradients:end -->

<!-- in_rhs_fits:start -->
| tier | iteration budget | stop | objective (MAP) | iterations | seconds | seconds per iteration |
|:---|---:|:---|---:|---:|---:|---:|
| i33 | 3000 | converged | 1355.745212 | 354 | 534.31 | 1.51 |
| i265 | 25 | budget | 1550.946103 | 25 | 255.84 | 10.2 |
<!-- in_rhs_fits:end -->

### The budget rerun and the steppers

[`predeclared_in_rhs_rerun.json`](predeclared_in_rhs_rerun.json), committed after the run and
before anything below was measured, names two things the run left open and changes no verdict above.

- **A budget per evaluation.** The 1200 s budget bounds an arm's whole process, which evaluates
  the gradient four times (one warm evaluation and three repeats), so an arm whose one gradient
  takes over 300 s was stopped before it could report. That was not the budget meant. It stopped
  `network_forward` at 981 weights, two random effects and 200 subjects (about 400 s a gradient),
  which left H3 without its fourth case, and the forward-jet adjoint at 67 weights and 50 subjects.
  Those three arms are run again with 1200 s per evaluation, beside one arm the run recorded,
  whose gradient must come back bit for bit so the models and data are known to be the run's.
- **The steppers behind H1.** H1's closure comparison failed at 200 subjects by `1.28e-6` against
  `1e-6`. The run's 33-weight gradients, read back from its checkpoint (`just on-demand
  neural-fit-scaling-in-rhs-rerun` runs on the machine that ran the study), are compared pairwise.

<!-- in_rhs_rerun:start -->
| arm or reading | measured | status |
|:---|:---|:---|
| identity check (i67, q2, 50 subjects, network_forward) | gradient norm 215.20775606811074 against the declared run's 215.20775606811074 | pass |
| i981, q2, 200 subjects, network-forward | median 402.8 s, 1994 MiB | ok |
| i67, q1, 50 subjects, forward-jet | median 293.7 s, 2050 MiB | ok |
| i67, q2, 50 subjects, forward-jet | median 333.8 s, 2174 MiB | ok |
| i67 q1 n50: network-forward / forward-jet | time 0.015, RSS 0.013 | reported |
| i67 q2 n50: network-forward / forward-jet | time 0.019, RSS 0.014 | reported |
| H3 at q2, 200 subjects, with the rerun's 981-weight point | slope 1.03 | pass (declared verdict: FAIL) |
<!-- in_rhs_rerun:end -->

<!-- in_rhs_stepper_gaps:start -->
| case | arm | against | steppers | worst difference |
|:---|:---|:---|:---|---:|
| i33 q1 n50 | network-forward | forward-jet on Rodas4Jet | rodas4_jet / rodas4_jet | 1.36e-12 |
| i33 q1 n50 | network-forward | closure | rodas4_jet / bdf | 8.56e-07 |
| i33 q1 n50 | network-forward | forward-jet | rodas4_jet / bdf | 1.35e-05 |
| i33 q1 n50 | forward-jet on Rodas4Jet | closure | rodas4_jet / bdf | 8.56e-07 |
| i33 q1 n50 | forward-jet | closure | bdf / bdf | 1.42e-05 |
| i33 q1 n50 | forward-jet on Rodas4Jet | forward-jet | rodas4_jet / bdf | 1.35e-05 |
| i33 q1 n200 | network-forward | closure | rodas4_jet / bdf | 4.12e-07 |
| i33 q1 n200 | network-forward | forward-jet | rodas4_jet / bdf | 5.98e-06 |
| i33 q1 n200 | forward-jet | closure | bdf / bdf | 6.34e-06 |
| i33 q2 n50 | network-forward | forward-jet on Rodas4Jet | rodas4_jet / rodas4_jet | 4.62e-13 |
| i33 q2 n50 | network-forward | closure | rodas4_jet / bdf | 3.18e-07 |
| i33 q2 n50 | network-forward | forward-jet | rodas4_jet / bdf | 6.19e-06 |
| i33 q2 n50 | forward-jet on Rodas4Jet | closure | rodas4_jet / bdf | 3.18e-07 |
| i33 q2 n50 | forward-jet | closure | bdf / bdf | 6.46e-06 |
| i33 q2 n50 | forward-jet on Rodas4Jet | forward-jet | rodas4_jet / bdf | 6.19e-06 |
| i33 q2 n200 | network-forward | closure | rodas4_jet / bdf | 1.28e-06 |
| i33 q2 n200 | network-forward | forward-jet | rodas4_jet / bdf | 2.25e-05 |
| i33 q2 n200 | forward-jet | closure | bdf / bdf | 2.36e-05 |
<!-- in_rhs_stepper_gaps:end -->

### Reading the verdicts

- **H1 fails on the closure's tolerance, not on the realization.** `network_forward` and the
  forward-jet adjoint on the same stepper agree to `1.4e-12` (gate `1e-9`): the theta-linear jet is
  the forward jet. The full closure runs its fourth-order pass on `bdf`, the policy's default, and
  arms whose solves take different steps differ at the ODE solution's error, not at rounding. `bdf`
  chooses its steps on the whole augmented system, which differs between
  realizations, so even the two `bdf` arms (the forward jet and the closure) are up to `2.4e-5`
  apart, while `Rodas4Jet` chooses its steps on the primal state alone and its two arms take the
  same steps. `network_forward` is nearer the closure (`3e-7` to `1.3e-6`) than the forward-jet
  adjoint a fit used before it (`6e-6` to `2.4e-5`). The declared `1e-6` is the plan's figure for
  an ODE gradient (the preview's 16 subjects gave `1.7e-7`); it is not revised here, and the gate
  stands as failed.
- **H2 passes on memory alone**, as the network_reverse study's G2 did: at 265 weights the
  forward-jet adjoint went past 8 GiB within a second, in every case. Where it runs,
  `network_forward` takes 0.13 to 0.20 of its time and under a tenth of its memory at 33 weights,
  and (from the rerun) 0.015 to 0.019 of its time and 0.013 to 0.014 of its memory at 67, so the
  ratio falls about tenfold for a doubling of the weights.
- **H3 fails as declared, on its budget.** The slope from 67 to 981 weights is 1.01 to 1.03 in the
  three cases the run completed. The fourth arm was stopped by the per-process budget. Rerun with
  the budget per evaluation (403 s a gradient), it gives 1.03, within the declared 1.3; that is
  reported beside the declared verdict, which stays failed.
- **H4**: the 33-weight fit stopped on the gradient test after 354 iterations in 534 s; 25
  iterations at 265 weights took 10 s each.

## What this does not show

Nothing here is a claim about calibration, prediction or uncertainty of fitted networks
(`validation/neural_prediction` is the prediction study), or about networks beyond 981 weights.

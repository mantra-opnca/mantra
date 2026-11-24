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
<!-- in_rhs_gates:end -->

![Population gradient time against network weights for a network inside the right-hand side](assets/neural_gradient_scaling_in_rhs.svg)

<!-- in_rhs_gradients:start -->
<!-- in_rhs_gradients:end -->

<!-- in_rhs_fits:start -->
<!-- in_rhs_fits:end -->

## What this does not show

Nothing here is a claim about calibration, prediction or uncertainty of fitted networks
(`validation/neural_prediction` is the prediction study), or about networks beyond 981 weights.

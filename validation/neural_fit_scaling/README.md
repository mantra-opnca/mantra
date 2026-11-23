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
<!-- gates:end -->

## Gradient cost

![Population gradient time against network weights, by realization](assets/neural_gradient_scaling.svg)

<!-- gradients:start -->
<!-- gradients:end -->

## Fits

<!-- fits:start -->
<!-- fits:end -->

## What this does not show

The networks here are evaluated once per subject (a covariate network), the case
`network_reverse` covers. A network inside a `generic_ode` right-hand side reads the state and has
no such bottleneck; its scalable gradient is the `ode_jet_adjoint` realization still to come under
#103, and its evidence will be added here. Nothing here is a claim about calibration, prediction or
uncertainty of fitted networks, or about networks beyond 977 weights.

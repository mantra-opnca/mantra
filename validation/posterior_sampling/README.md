# Posterior samplers: NUTS and Metropolis-within-Gibbs (issue #304)

This layer holds MANTRA's two posterior samplers (`docs/extended-inference.md`, section 5) to
posteriors whose answer is known some other way. Both sample one declared joint posterior: the
population chart coordinates and every subject's random effects, under a proper population prior
(`mantra.population-prior/v1alpha1`) with each natural-measure factor's Jacobian.

- **NUTS** (`posterior_sampling/nuts.rs`; Stan's `base_nuts`: multinomial trajectories, the
  generalized U-turn criterion, dual averaging, a windowed diagonal metric) samples the
  **non-centred** state, `w_i` with `eta_i = B(c) w_i`.
- **Metropolis-within-Gibbs** (`posterior_sampling/gibbs.rs`) samples the **centred** state with
  each subject's conditional chain, an exact inverse-Wishart draw for Omega, a shear of the
  mu-referenced coefficients built on the shared M-step's regression, and an adaptive random walk on
  the rest.

<!-- provenance:start -->
Not yet run: `just on-demand posterior-sampling`.
<!-- provenance:end -->

The every-commit slice of this study is [`README.smoke.md`](README.smoke.md): the first section
alone, at shorter schedules. The exact-marginal comparisons are also `cargo test` cases, run by
`just check-heavy` (`posterior_target.rs`, `posterior_gibbs.rs`).

## 1. A posterior with an exact marginal

The linear-Gaussian model `y_ij = (A + eta_i0) + (B + eta_i1) t_j + e_ij` (30 subjects, five records
each at `t = 0.5, 1, 2, 4, 8`, simulated at `A = 10`, `B = 0.5`, `Omega = [[1, 0.05], [0.05, 0.04]]`,
`sigma = 0.3`) under a prior chosen not to be conjugate where it matters: a Student's t with four
degrees of freedom on `A`, a normal on `B`, a lognormal on the residual SD and an inverse-Wishart on
Omega (`mode` convention, five degrees of freedom), every factor on the natural measure.

Integrating the random effects out is exact here, `y_i ~ N(D_i theta, D_i Omega D_i' + s^2 I)`, so
the population posterior has a closed-form density on six coordinates. Two references sample it with
no code from either MANTRA sampler:

- a **random-walk Metropolis on the exact marginal**, written from the definitions in the test
  support (`crates/mantra-fit/tests/support/linear_gaussian_posterior.rs`: the prior and the
  inverse-Wishart's log-Cholesky Jacobian `2^q prod L_jj^(q-j+2)` by hand), adapted on a pilot and
  run long. It is the reference every table below is measured against;
- a **conjugate Gibbs sampler in NumPy**, an independent process that reads only the data and the
  prior from this layer's report (`validation/scripts/posterior_sampling_numpy_gibbs.py`): the
  Student's t as a gamma scale mixture, every block exact, a slice step on `ln s`. Its batch-means
  Monte Carlo errors are its own.

Each figure shows draws on the chart MANTRA samples in: `ln s` and the log-Cholesky coordinates
of Omega (`omega_i_j`).

<!-- exact_setup:start -->
Not yet run.
<!-- exact_setup:end -->

A sampler agrees with a reference where its posterior mean and sd are within four combined Monte
Carlo errors (each side's MCSE, `posterior` 1.7.0's definitions for MANTRA's chains) on every
coordinate; the renderer fails otherwise.

<!-- exact_agreement:start -->
Not yet run.
<!-- exact_agreement:end -->

<!-- exact_diagnostics:start -->
Not yet run.
<!-- exact_diagnostics:end -->

## 2. The NUTS defect this layer guards against

Until 74fdad37, NUTS's extra U-turn checks between a trajectory's two parts (Betancourt's additional
criteria, as Stan has them) read the inner end of the last subtree instead of the old trajectory's
outer edge on the side being extended. Which trajectory was built then depended on the direction it
grew in, and the transition no longer kept the target. On every Gaussian, log-gamma and quartic test
target the kernel had, the bias was too small to see. On this posterior it moved
`omega_log_cholesky_1_0` many Monte Carlo errors from the reference, with no divergence and nothing
in the chain diagnostics to show it.
The record (`fixtures/nuts_defect_68371ab4.json`) was transcribed from the diagnosis run's log and
is not rerun; the renderer fails if it stops being far from the reference. The full tier's NUTS run
uses the same schedule and seed as the record.

<!-- defect:start -->
Not yet run.
<!-- defect:end -->

## 3. Cost per effective draw

Both samplers' cost is counted in subject passes: one subject's observation term at one point. NUTS
takes a value and gradient pass of every subject at every leapfrog step; Metropolis-within-Gibbs
takes a value pass of one subject per subject proposal and of every subject per population
proposal (the mean step re-reads every subject to check that the observation terms did not move).
A gradient pass costs more than a value pass, so the full tier also records wall time, with the
chains run in parallel. This is the first evidence for gate GB's choice of a default sampler by
data regime.

<!-- efficiency:start -->
Not yet run.
<!-- efficiency:end -->

## 4. A sparse nonlinear posterior

The one-compartment oral fixture (two subjects; its censored record dropped, which the samplers
refuse) under a proper prior on all eleven coordinates (`tests/support/oral_posterior.rs`). There is
no closed form, so the two samplers are set against each other, and NUTS's per-chain adaptation is
shown. A run with a divergence or an R-hat at or above 1.01 is named unqualified.

<!-- oral:start -->
Not yet run.
<!-- oral:end -->

## Reproducing

```sh
just posterior-sampling-smoke              # every commit: README.smoke.md, about 80 s
just on-demand posterior-sampling          # this page, about 35 minutes
```

`posterior_sampling_evidence.py` runs the release example `posterior_sampling_evidence` (which
writes `reports/evidence.json`), then the NumPy sampler (`reports/numpy_gibbs.json`), then draws the
figures; `render_posterior_sampling.py` renders the tables and checks the bounds above.

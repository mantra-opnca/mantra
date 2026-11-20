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
Run at `f41af2ae`.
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
linear-Gaussian model, 30 subjects, 5 records each; seed 11, 4 chains per sampler.

| sampler | state | warm-up per chain | kept per chain |
|---|---|---:|---:|
| NUTS | non-centred, `w` with `eta = B(c) w` | 1000 | 16000 |
| Metropolis-within-Gibbs | centred, `eta` | 1000 | 16000 |
| random-walk Metropolis on the exact marginal (reference, Rust test support) | population only | 40000 | 100000 |
| NumPy conjugate Gibbs (reference, NumPy 1.26.4, SciPy 1.13.1) | centred | 2000 | 50000 |

![Marginal densities](assets/densities.png)
<!-- exact_setup:end -->

A sampler agrees with a reference where its posterior mean and sd are within four combined Monte
Carlo errors (each side's MCSE, `posterior` 1.7.0's definitions for MANTRA's chains) on every
coordinate; the renderer fails otherwise.

<!-- exact_agreement:start -->
**Posterior mean** (in parentheses, the difference from the reference in combined Monte Carlo errors; bound ±4)

| coordinate | exact-marginal random walk ± MCSE | NUTS | Metropolis-within-Gibbs | NumPy conjugate Gibbs | NUTS against NumPy | Metropolis-within-Gibbs against NumPy |
|---|---:|---:|---:|---:|---:|---:|
| `A` | 9.71949 ± 0.00163 | 9.71645 (-1.18) | 9.71655 (-1.58) | 9.71679 (-1.59) | -0.17 | -0.24 |
| `B` | 0.46660 ± 0.00027 | 0.46668 (+0.21) | 0.46648 (-0.37) | 0.46652 (-0.28) | +0.54 | -0.20 |
| `log_SIGMA_ADD` | -1.27666 ± 0.00052 | -1.27579 (+1.30) | -1.27659 (+0.06) | -1.27585 (+1.39) | +0.12 | -0.80 |
| `omega_0_0` | 0.12118 ± 0.00098 | 0.12172 (+0.39) | 0.12162 (+0.39) | 0.12075 (-0.42) | +0.96 | +1.38 |
| `omega_1_0` | 0.00209 ± 0.00027 | 0.00269 (+1.50) | 0.00216 (+0.21) | 0.00222 (+0.46) | +1.53 | -0.35 |
| `omega_1_1` | -1.63800 ± 0.00095 | -1.63715 (+0.68) | -1.63755 (+0.40) | -1.63764 (+0.36) | +0.58 | +0.13 |

**Posterior sd** (in parentheses, the difference from the reference in combined Monte Carlo errors; bound ±4)

| coordinate | exact-marginal random walk ± MCSE | NUTS | Metropolis-within-Gibbs | NumPy conjugate Gibbs | NUTS against NumPy | Metropolis-within-Gibbs against NumPy |
|---|---:|---:|---:|---:|---:|---:|
| `A` | 0.21148 ± 0.00101 | 0.21228 (+0.48) | 0.21116 (-0.27) | 0.21178 (+0.28) | +0.37 | -0.85 |
| `B` | 0.03766 ± 0.00017 | 0.03763 (-0.09) | 0.03768 (+0.12) | 0.03750 (-0.82) | +0.64 | +1.33 |
| `log_SIGMA_ADD` | 0.07445 ± 0.00031 | 0.07506 (+1.51) | 0.07517 (+1.17) | 0.07487 (+1.23) | +0.63 | +0.55 |
| `omega_0_0` | 0.12794 ± 0.00057 | 0.12838 (+0.51) | 0.12735 (-0.87) | 0.12759 (-0.57) | +1.19 | -0.58 |
| `omega_1_0` | 0.03689 ± 0.00019 | 0.03662 (-0.99) | 0.03632 (-2.61) | 0.03654 (-1.79) | +0.43 | -1.70 |
| `omega_1_1` | 0.12774 ± 0.00056 | 0.12712 (-0.80) | 0.12761 (-0.20) | 0.12771 (-0.05) | -1.03 | -0.25 |

![Agreement in Monte Carlo errors](assets/agreement.png)
<!-- exact_agreement:end -->

<!-- exact_diagnostics:start -->
Rank-normalized split R-hat below 1.01 on every coordinate, no divergence and no failure after warm-up:

| sampler | largest R-hat | smallest bulk ESS | smallest tail ESS | divergences | failures | what each chain did |
|---|---:|---:|---:|---:|---:|---|
| NUTS | 1.0003 | 11382 | 19151 | 0 | 0 | step sizes 0.082 to 0.093, mean depth 5.75, E-BFMI 0.61 or more, 185 divergences in warm-up |
| Metropolis-within-Gibbs | 1.0003 | 7059 | 10212 | - | 0 | 64000 exact inverse-Wishart draws, mean step accepted 63992 of 64000, random walk on `log_SIGMA_ADD` |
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
| run | per chain | mean of `omega_log_cholesky_1_0` ± MCSE | from the reference (errors) |
|---|---:|---:|---:|
| NUTS at `68371ab4` (record) | 1000 + 16000 | -0.00357 ± 0.00036 | -12.6 |
| NUTS now, this page's run | 1000 + 16000 | +0.00269 ± 0.00029 | +1.5 |
| exact-marginal random walk |  | +0.00209 ± 0.00027 |  |

![The NUTS defect](assets/nuts_defect.png)
<!-- defect:end -->

## 3. Cost per effective draw

Both samplers' cost is counted in subject passes: one subject's observation term at one point. NUTS
takes a value and gradient pass of every subject at every leapfrog step; Metropolis-within-Gibbs
takes a value pass of one subject per subject proposal and of every subject per population
proposal (the mean step re-reads every subject to check that the observation terms did not move).
A gradient pass costs more than a value pass, so the full tier also records wall time, with the
chains run in parallel. Gate GB read it: neither sampler is a default, and Metropolis-within-Gibbs
is documented first where its exact blocks apply (`docs/posterior-sampling.md`, "Choosing one").

<!-- efficiency:start -->
| case | sampler | kept draws | subject passes after warm-up | smallest bulk ESS | median bulk ESS | smallest ESS per 1000 passes | wall seconds (warm-up included) | smallest ESS per second |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| linear-Gaussian | NUTS | 64000 | 145,888,320 (gradient) | 11382 | 17564 | 0.078 | 408 | 27.9 |
| linear-Gaussian | Metropolis-within-Gibbs | 64000 | 19,200,000 (value) | 7059 | 50837 | 0.368 | 47 | 151.3 |
| one-compartment oral | NUTS | 32000 | 10,647,592 (gradient) | 6013 | 13448 | 0.565 | 87 | 69.5 |
| one-compartment oral | Metropolis-within-Gibbs | 64000 | 1,664,000 (value) | 3099 | 40080 | 1.862 | 6 | 553.5 |

![Effective draws per subject pass](assets/efficiency.png)
<!-- efficiency:end -->

## 4. A sparse nonlinear posterior

The one-compartment oral fixture (two subjects; its censored record dropped, which the samplers
refuse) under a proper prior on all eleven coordinates (`tests/support/oral_posterior.rs`). There is
no closed form, so the two samplers are set against each other, and NUTS's per-chain adaptation is
shown. A run with a divergence or an R-hat at or above 1.01 is named unqualified.

<!-- oral:start -->
one-compartment oral fixture, 2 subjects, 9 records; NUTS 1000 + 8000 and Metropolis-within-Gibbs 1000 + 16000 per chain, 4 chains each. Metropolis-within-Gibbs: largest R-hat 1.0019. NUTS: largest R-hat 1.001, 459 divergences after warm-up, so this run is **not qualified** (a divergence or R-hat at or above 1.01), and its column is shown as what it gave, not as an estimate.

| coordinate | MwG mean ± MCSE | MwG sd | MwG bulk ESS | NUTS mean ± MCSE | NUTS sd | NUTS bulk ESS | NUTS R-hat | NUTS from MwG (errors) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `log_CL` | 1.3843 ± 0.0013 | 0.2570 | 40080 | 1.3759 ± 0.0029 | 0.2595 | 7891 | 1.001 | -2.6 |
| `log_V` | 3.0886 ± 0.0016 | 0.1972 | 17770 | 3.0879 ± 0.0017 | 0.1960 | 14419 | 1.000 | -0.3 |
| `log_Ka` | 0.1592 ± 0.0019 | 0.3310 | 30067 | 0.1580 ± 0.0033 | 0.3344 | 10267 | 1.001 | -0.3 |
| `log_SIGMA_ADD` | -3.4845 ± 0.0087 | 0.6390 | 5282 | -3.4924 ± 0.0084 | 0.6436 | 6354 | 1.001 | -0.7 |
| `log_SIGMA_PROP` | -3.7061 ± 0.0100 | 0.5476 | 3099 | -3.7161 ± 0.0069 | 0.5455 | 6013 | 1.000 | -0.8 |
| `omega_0_0` | -0.8355 ± 0.0011 | 0.2733 | 58197 | -0.8355 ± 0.0020 | 0.2725 | 19245 | 1.000 | -0.0 |
| `omega_1_0` | 0.0002 ± 0.0007 | 0.1757 | 55262 | -0.0002 ± 0.0016 | 0.1772 | 13129 | 1.001 | -0.2 |
| `omega_1_1` | -0.9201 ± 0.0013 | 0.2529 | 45605 | -0.9216 ± 0.0022 | 0.2506 | 13448 | 1.000 | -0.6 |
| `omega_2_0` | -0.0023 ± 0.0010 | 0.2258 | 51314 | -0.0029 ± 0.0018 | 0.2227 | 16684 | 1.000 | -0.3 |
| `omega_2_1` | 0.0017 ± 0.0011 | 0.1945 | 38767 | -0.0009 ± 0.0016 | 0.1935 | 17572 | 1.000 | -1.3 |
| `omega_2_2` | -0.7579 ± 0.0010 | 0.2423 | 55909 | -0.7609 ± 0.0019 | 0.2404 | 18312 | 1.000 | -1.4 |

| NUTS chain | step size | divergences | mean accept | mean depth | E-BFMI |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.0284 | 208 | 0.877 | 6.78 | 0.66 |
| 1 | 0.0278 | 151 | 0.883 | 6.87 | 0.64 |
| 2 | 0.0273 | 64 | 0.903 | 6.96 | 0.68 |
| 3 | 0.0205 | 36 | 0.945 | 7.41 | 0.61 |

![Oral fixture marginals](assets/oral.png)
<!-- oral:end -->

## Reproducing

```sh
just posterior-sampling-smoke              # every commit: README.smoke.md, about 80 s
just on-demand posterior-sampling          # this page, about 35 minutes
```

`posterior_sampling_evidence.py` runs the release example `posterior_sampling_evidence` (which
writes `reports/evidence.json`), then the NumPy sampler (`reports/numpy_gibbs.json`), then draws the
figures; `render_posterior_sampling.py` renders the tables and checks the bounds above.

<!-- evidence-tier: full -->

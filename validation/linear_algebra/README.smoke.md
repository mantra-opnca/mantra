# `linear_algebra` expression node (issue #68)

> **Smoke slice.** This page is the reduced run of this study at the current tree, rewritten by `just validation`. The full study is [`README.md`](README.md), regenerated on demand by `just linear-algebra-full`; a smoke run never writes it.

`linear_algebra` is a scalar-output expression node over an `n x n` matrix of ordinary
expressions (entries may be `omega` cells, diagonal and off-diagonal): `solve` (component `index`
of `A x = b`), `det`, `inverse_entry` (`row`, `col`) and `quad_form` (`x' A x`), with `n` from 1 to
16. One generic Gauss-Jordan elimination over the dual-number carrier gives exact derivatives at
every order the backend carries; a numerically singular matrix is an explicit error. The motivating
case is a baseline variance-covariance matrix whose conditional slopes `Sigma_xx^-1 Sigma_xy` set
the independent effects of correlated baselines. Specification: `docs/model-ir.md`.

This page is the `smoke` run. `just linear-algebra-full` (on demand) writes `README.md`;
`just linear-algebra` (part of `just validation`) writes `README.smoke.md` and smoke-marked figures
beside it, never the full study's.

## Recovery (primary evidence)

`eta_CL` and `eta_V` are correlated (`Omega = [[0.49, 0.35], [0.35, 0.36]]`), so the variance of
`eta_CL` given `eta_V` is `s2 = Omega_CC - Omega_CV beta` with `beta` the solution of
`Omega_VV beta = Omega_VC`, here `s2 = 0.1497`. A modeler who wants `CLC` to be the mean clearance
at the typical volume writes `CL_i = CLC exp(eta_CL - s2/2)`, which needs a solve over covariance
cells. Cohorts are drawn by a generator independent of the engine (6 seeds, 80 subjects
each) and fitted through the default `Rtr`. The control writes the marginal correction
`exp(-Omega_CC/2)`, which estimates `CLC exp(beta^2 Omega_VV/2)`, a factor `1.1855` too high.

![recovery](assets/recovery-smoke.png)

| model | median CLC | median bias | seeds |
|---|---|---|---|
| solve over omega cells | 3.9201 | -2.0% | 6 |
| marginal correction (control) | 4.5976 | +14.9% | 6 |

## Motivating case: a 5x5 baseline covariance

Three biomarkers (BM1-BM3), a progression-rate baseline (PROG) and a severity-index baseline (SEV)
share one 5x5 covariance, and the model is a path model:

- each biomarker drives progression (`PROG = a . BM + eps_P`; a 3x3 solve over `omega` cells gives `a`);
- progression drives severity (`c`), and each biomarker also acts on severity *directly* (`d`), both
  from a 4x4 solve of severity on (BM1, BM2, BM3, PROG); the indirect effect of BM_j is `a_j c`;
- the independent impacts `eps_P = eta_PROG - a . eta_BM` and `eps_S = eta_SEV - d . eta_BM - c eta_PROG`
  are what the model adds on top of what the conditioned slopes predict, and both act on clearance.

The covariance is *built* from chosen path coefficients, so each slope MANTRA reads back through
its own solves has a ground truth that no solver produced:

| slope | built from | MANTRA (solve over omega cells) | abs. difference |
|---|---|---|---|
| PROG on BM1 | +0.800000 | +0.800000 | 2.9e-15 |
| PROG on BM2 | +0.600000 | +0.600000 | 5.7e-15 |
| PROG on BM3 | -0.500000 | -0.500000 | 0.0e+00 |
| SEV on PROG | +0.900000 | +0.900000 | 5.7e-15 |
| SEV on BM1 (direct) | +0.500000 | +0.500000 | 0.0e+00 |
| SEV on BM2 (direct) | -0.400000 | -0.400000 | 5.7e-15 |
| SEV on BM3 (direct) | +0.600000 | +0.600000 | 5.7e-15 |
| SEV on BM1 (total) | +1.220000 | +1.220000 | 1.3e-15 |
| SEV on BM2 (total) | +0.140000 | +0.140000 | 5.6e-16 |
| SEV on BM3 (total) | +0.150000 | +0.150000 | 5.7e-15 |

![five by five](assets/five_by_five-smoke.png)

Direct plus indirect equals the total effect, which is the slope of a *separate* 3x3 solve of severity
on the biomarkers alone (all values MANTRA's):

| biomarker | direct | indirect (a x c) | direct + indirect | total (3x3 solve) | abs. difference |
|---|---|---|---|---|---|
| BM1 | +0.50000 | +0.72000 | +1.22000 | +1.22000 | 3.1e-15 |
| BM2 | -0.40000 | +0.54000 | +0.14000 | +0.14000 | 8.0e-15 |
| BM3 | +0.60000 | -0.45000 | +0.15000 | +0.15000 | 1.4e-14 |

Evaluated through the real CLI on the seed-1 cohort, the model with every slope a solve has objective
`377.1532038436` and the same model with every solve replaced by its numpy value gives
`377.1532038436` (difference `1.1e-13`). The dense and matrix-free derivative routes also
agree on this model's first-iteration objective and gradient (the heavy test below). Cost is real: every
omega cell read is a derivative coordinate, so a model with seven solves over the block is much slower
per fit than one with literal slopes.

### Recovery for the 5x5 case

PK data inform only `CL` and `V`, so the 15 covariance cells of a 5x5 block are not identifiable from
them; asking for that recovery would be asking the data for something they cannot give. What they do
identify is the mean clearance, whose estimate depends on the block through the residual variances
`s2_P = Sigma_PP - Sigma_P,BM a` and `s2_S = Sigma_SS - Sigma_S,x (d, c)` of the two independent
impacts (Schur complements from the 3x3 and 4x4 solves). The block is held at its truth
(`--held-request`), one independent volume effect keeps a free covariance coordinate, and the data
are drawn by walking the path model forward (biomarkers, progression, severity), never through a
solve. The control writes the marginal correction `exp(-(Sigma_PP + Sigma_SS)/2)`, which absorbs
the explained variance `0.599` and so estimates `CLC` times `exp(0.599/2) =
1.3495`.

| model | median CLC | median bias | seeds |
|---|---|---|---|
| solve over omega cells | 4.2958 | +7.4% | 1 |
| marginal correction (control) | 5.7971 | +44.9% | 1 |

This run fits 1 seed(s): the quick tier fits one (a single cohort of 80 carries about 4%
sampling noise in `CLC`); `just linear-algebra-full` and the heavy test use six. What does not depend on sampling is the
ratio of the two estimates, since both models fit the same data with the same held covariance:
marginal / solve = `1.3495`, predicted `1.3495`.

Recovery of the covariance cells *through the derivative of the solve* is the 2x2 case above, where
the cells are free; the 5x5 derivative is checked by route agreement (below), not by recovery.

## Fixtures

Regenerated by the evidence example; any of them can be run through the real CLI.

| file | what it is |
|---|---|
| `fixtures/solve_initial.model.json` | the model whose `s2` is a `linear_algebra` solve over `omega` cells, at its start values (CLC and V off by 40% and 20%) |
| `fixtures/marginal_initial.model.json` | the control: the same model with the marginal correction `exp(-Omega_CC/2)` |
| `fixtures/population_seed1.events.json` | seed 1 of the generated cohort (80 subjects, truth CLC 4.0) |
| `fixtures/five_by_five_solve_initial.model.json`, `fixtures/five_by_five_marginal_initial.model.json` | the 5x5 path model with the conditional correction from its solves, and the marginal control |
| `fixtures/five_by_five_literal_initial.model.json` | the solve model with every `linear_algebra` node replaced by its numpy value (the objective check above) |
| `fixtures/five_by_five.events.json`, `fixtures/five_by_five.held-request.json` | seed 1 of the 5x5 cohort, and the sidecar holding the 5x5 covariance at its truth |
| `reports/five_by_five_fit_seed1.json` | `mantra fit --held-request` of the 5x5 solve fixture: converged, CLC = 4.296 (one seed) |
| `reports/solve_fit_seed1.json` | `mantra fit` of the solve fixture on the cohort: converged, CLC = 3.343 (one seed; the median over seeds is in the table above) |

`mantra fit validation/linear_algebra/fixtures/solve_initial.model.json validation/linear_algebra/fixtures/population_seed1.events.json`

## Derivative and value checks (every commit)

| claim | test |
|---|---|
| each function through order 2 (3x3 with a pivot swap, 5x5) against central differences; 2x2 closed forms; rejection of a malformed shape, a singular matrix and a `generic_ode` derivative | `cargo test -p mantra-model --lib linear_algebra` |
| orders 1-4 of the elimination through `HigherOrderDual` against differences of the next-lower order | `cargo test -p mantra-model --lib linalg::tests` |
| a 5x5 conditional-slope system over `omega` cells against an independent cofactor/Cramer evaluation, the normal equations `Sigma_xx beta = Sigma_xy`, and a 2x2 hand anchor | `cargo test -p mantra-reference --test linear_algebra` |
| a solve over off-diagonal and diagonal `omega` cells: objective equals the closed-form Schur complement literal, and the dense, matrix-free and simultaneous routes reach one optimum; the same read next to occasion effects is rejected by name | `cargo test -p mantra-cli --test omega_sigma_leaf_cli` |
| the 5x5 case above: objective equals the literal-slope model (independent cofactor/Cramer slopes); dense and matrix-free routes agree on objective and gradient | `cargo test -p mantra-cli --test omega_sigma_leaf_cli five_by_five` (agreement is every commit; the routes test is `just check-heavy`) |
| the 5x5 recovery above (6 seeds, solve within 10% of truth, marginal control near its predicted bias) | `cargo test --release -p mantra-fit --test linear_algebra_recovery -- --ignored` (`just check-heavy`) |
| the recovery above, with the assertion that the solve model is closer to truth than the control | `cargo test --release -p mantra-fit --test linear_algebra_recovery -- --ignored` (`just check-heavy`) |
| the PharmPy adapter rejects the node by name rather than dropping it | `adapters/pharmpy` pytest |

## Limits

- Inside `generic_ode` derivatives (issue #433) the node is one tape operation evaluated by the same
  elimination as the tree walk, to the bit on every carrier, with its pivot and singular decisions
  as guards of a recorded program; the lane carriers refuse it by name, and the affine proof reads it as a
  coefficient only where it reads no state. Checked by `cargo test -p mantra-model --lib linear_algebra`,
  `every_tape_operation_recorded_is_the_walk_to_the_bit`, and `cargo test -p mantra-engine --lib
  a_linear_algebra_right_hand_side_solves_to_the_michaelis_menten_oracle` (the Lambert-W oracle).
- A solve over `omega` cells differentiates on the plain single-level Laplace chain only; next to occasion, period or group tiers the `omega` rejection of issue #97 stands.
- The unit checker infers each matrix entry and leaves the result's unit free, with a note.
- Pivoting is a plain-value branch like `Select`; entries with zero value are never skipped, so
  derivatives are exact across a pivot swap.

<!-- evidence-tier: smoke -->

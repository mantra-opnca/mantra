# Segmented IOV with inferred breakpoints (issue #293)

`SegmentedIovMixtureLaplace` (`docs/segmented-iov.md`) integrates a subject's occasion
boundaries out of the occasion Laplace term: every admissible set of cuts among the declared
candidates, weighted by the declared count law and uniform over the cut sets of each count, the
log-sum-exp of the occasion Laplace terms. This page is the evidence that the objective is computed
right and what it recovers.

The smoke slice ([`README.smoke.md`](README.smoke.md)) is rewritten by `just validation`; this page
is regenerated on demand by `just segmented-iov-full`.

## 1. The objective against an independent oracle

`validation/scripts/segmented_iov_oracle.py` writes two fixtures, runs `mantra
inspect-segmentation` on them, and recomputes every subject's term with nothing of MANTRA's
algorithm. It uses its own:

- candidates, admissibility and enumeration;
- prior over segmentations, `ln p_K - ln N_K - ln sum_A p`;
- kinetics: the one-compartment IV closed form, and the Michaelis-Menten ODE by its exact Lambert W
  solution, where MANTRA integrates it;
- Laplace terms: the mode by a damped, backtracked Newton search on a complex-step gradient, and
  `ln|H|` from a Richardson-extrapolated difference of that gradient;
- log-sum-exp.

The table gives the largest absolute difference over subjects (over candidates and segmentations
for the last two columns).

<!-- oracle:start -->
| Case | Subjects | Segmentations | Mixture term | Posterior over K | Cut inclusion | Laplace term per segmentation |
|---|---:|---:|---:|---:|---:|---:|
| iv | 3 | 114 | 1.9e-09 | 1.2e-10 | 1.2e-09 | 2.4e-07 |
| michaelis_menten | 3 | 24 | 7.4e-09 | 4.7e-10 | 1.7e-09 | 2.2e-08 |
<!-- oracle:end -->

The oracle first disagreed on the IV case by `1.7e2` in one segmentation's Laplace term. The oracle's
own undamped Newton search had stopped at a saddle of a weakly identified short segment. Damped and
backtracked, it agrees to `2.4e-7`. The Michaelis-Menten case's earlier `8.7e-3` was the oracle's
`solve_ivp` error, which the exact solution removed.

## 2. Exact cases: brute force and a product partition

Where the prediction is linear in the random effects and the error is additive normal, each
segmentation's Laplace term is its exact marginal likelihood. The objective is then the subject's
exact marginal likelihood under the declared prior over segmentations.
`validation/scripts/segmented_iov_exact.py` writes two such `generic_ode` fixtures, each with a rate
or level `R + eta + kappa`, `Kmax = 2` and every observation after the first a candidate:

- **`linear_level`:** a record observes the level itself, through an output port. Given `eta` the
  segments are independent, so the marginal is a product-partition sum (Barry and Hartigan). It is
  computed by a forward-backward recursion over (record, cut count) that never lists a
  segmentation, then integrated over `eta` by composite Gauss-Legendre quadrature. The same
  recursion gives the posterior over counts and each cut's inclusion probability. Halving the
  quadrature panels moves the term by less than `1e-13`.
- **`linear_slope`:** a record observes the state `A`, with `A' = R_i` from zero. This is a
  continuous piecewise-linear trajectory whose slope changes at each cut: segmented regression with
  random changepoints, the state carried across every cut. Its segments are not independent, so
  each segmentation's marginal is the closed-form Gaussian `N(R x, omega^2 x x' + pi^2 Z Z' +
  sigma^2 I)`, by brute force.

Both cases are also enumerated by brute force with the closed-form Gaussian. Nothing of MANTRA's
algorithm is used, and each column is the largest absolute difference from `mantra
inspect-segmentation`.

<!-- exact:start -->
| Case | Computed by | Subjects | Segmentations | Mixture term | Posterior over K | Cut inclusion | Exact marginal per segmentation |
|---|---|---:|---:|---:|---:|---:|---:|
| linear_level | brute force | 6 | 138 | 5.3e-15 | 1.2e-15 | 8.3e-16 | 1.4e-14 |
| linear_level | product partition | 6 | – | 1.8e-15 | 7.8e-16 | 1.8e-15 | – |
| linear_slope | brute force | 6 | 138 | 3.8e-13 | 9.2e-14 | 5.9e-14 | 3.7e-12 |
<!-- exact:end -->

The recursion and the enumeration agree with each other to better than `1e-13`. Every difference is
rounding, so nothing of the mixture is approximate on these cases: not the prior's normalization,
the cut placement, the sum over counts nor the log-sum-exp. Neither special case is a claim of
general PK equivalence.

## 3. Simulation and estimation

`validation/scripts/segmented_iov_calibration.py` simulates every replicate with its own generative
model and numpy's RNG. Per subject, it draws:

- a count from the truth's law;
- a cut set uniform over the admissible ones;
- `eta`, one `kappa` per segment, and additive noise.

The concentrations come from the one-compartment IV closed form, the state carried across a cut.
The design is IV doses at 0, 24, 48 and 72 h, each followed by samples 1, 6 and 20 h after it. The
candidates are the three later doses, and `Kmax = 2`.

The scenarios are:

| Scenario | `pi^2` | Count law |
|---|---:|---|
| base | 0.09 | `p(K) = (0.5, 0.3, 0.2)` |
| strong change | 0.36 | `(0.5, 0.3, 0.2)` |
| no change | 0.09 | `(1, 0, 0)` |
| beyond Kmax | 0.36 | `(0.25, 0.25, 0.25, 0.25)` over `K = 0..3`, the fit's `Kmax` still 2 |
| censored | 0.09 | `(0.5, 0.3, 0.2)`; records below 0.5 mg/L left-censored there |
| irregular | 0.09 | `(0.5, 0.3, 0.2)`; each sample's time after its dose scaled by a factor uniform on (0.5, 1.15) |
| small cohort | 0.09 | `(0.5, 0.3, 0.2)`; 20 subjects |
| high error | 0.09 | `(0.5, 0.3, 0.2)`; `sigma = 0.5` |

The last five are RQ3's further designs. They are fitted by the true-cuts, segmented and no-IOV arms
only; beyond `Kmax` adds the fit with `Kmax = 3`.

Every scenario has `CL = 4`, `V = 20`, `sigma = 0.2` and `omega^2 = 0.09`. Every fit starts from
`CL = 3`, `V = 25`, `sigma = 0.3`, `omega^2 = pi^2 = 0.05`.

The arms are:

- **true cuts:** the ordinary occasion fit, told the cuts by a series that changes at each one.
- **segmented, law fixed:** `SegmentedIovMixtureLaplace` with the truth's count law. Where the truth
  has no change, it uses the base design's law, so that a change is possible.
- **segmented, law fitted:** the same objective with the count law fitted from uniform.
- **profile/MAP:** the separately named `SegmentedIovProfileMap` comparator, which selects each
  subject's most probable segmentation and refits until the selection repeats.
- **no IOV:** the model without the occasion block.
- **smooth trend:** no occasion block, and a log clearance that moves linearly in time,
  `ETA_CL + (TREND + ETA_TREND) t / 72 h`: a smooth time-varying comparator, which answers a
  different question.
- **Sensitivity (full run only):**
  - `Kmax = 3` with the law fitted, a third breakpoint the data never had;
  - every record a candidate, not only the doses, with the law fixed.

<!-- design:start -->
100 replicates of 40 subjects per scenario; a false positive or negative is a Bayes factor for a change at least, or below, 3.
<!-- design:end -->

<!-- figure:start -->
![Segmented IOV calibration](assets/calibration.png)
<!-- figure:end -->

### Estimates

Bias is the mean relative error over replicates. Coverage is the share of qualified Wald intervals
(95%, in the fit's chart) that hold the truth.

<!-- arms:start -->
| Scenario | Arm | Converged | CL bias | Sigma bias | omega^2 bias | pi^2 bias | Law at a vertex | Qualified Wald | CL coverage | pi coverage |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | true cuts | 100 / 100 | +0% | -1% | -10% | +2% | – | 100 | 0.90 | 0.95 |
| base | segmented, law fixed | 100 / 100 | +0% | -1% | -8% | +1% | – | 99 | 0.92 | 0.96 |
| base | segmented, law fitted | 98 / 100 | +0% | -0% | -12% | +4% | 2 | 0 | – | – |
| base | profile/MAP | 100 / 100 | +0% | -1% | -63% | +61% | – | 0 | – | – |
| base | no IOV | 100 / 100 | -0% | +36% | +67% | – | – | 100 | 0.91 | – |
| base | smooth trend | 100 / 100 | -0% | +16% | +93% | – | – | 100 | 0.94 | – |
| base | Kmax 3, law fitted | 97 / 100 | +0% | -1% | -11% | +3% | 0 | 0 | – | – |
| base | every record a candidate, law fixed | 100 / 100 | +0% | -1% | -11% | +5% | – | 99 | 0.92 | 0.96 |
| strong change | true cuts | 100 / 100 | +1% | -0% | +11% | -5% | – | 90 | 0.92 | 0.96 |
| strong change | segmented, law fixed | 100 / 100 | +1% | -0% | +13% | -5% | – | 88 | 0.94 | 0.94 |
| strong change | segmented, law fitted | 99 / 100 | +1% | -0% | +16% | -6% | 0 | 0 | – | – |
| strong change | profile/MAP | 99 / 100 | +0% | +0% | -42% | +12% | – | 0 | – | – |
| strong change | no IOV | 100 / 100 | -1% | +112% | +285% | – | – | 100 | 0.92 | – |
| strong change | smooth trend | 100 / 100 | -0% | +58% | +423% | – | – | 100 | 0.93 | – |
| strong change | Kmax 3, law fitted | 95 / 100 | +1% | -0% | +16% | -6% | 0 | 0 | – | – |
| strong change | every record a candidate, law fixed | 99 / 100 | +1% | -1% | +15% | -6% | – | 89 | 0.94 | 0.92 |
| no change | true cuts | 100 / 100 | -1% | -1% | -3% | -3% | – | 0 | – | – |
| no change | segmented, law fixed | 99 / 100 | -1% | -1% | +93% | -99% | – | 60 | 0.92 | 0.52 |
| no change | segmented, law fitted | 100 / 100 | -1% | -1% | +4% | -9% | 92 | 0 | – | – |
| no change | profile/MAP | 100 / 100 | -1% | -2% | +35% | -41% | – | 0 | – | – |
| no change | no IOV | 100 / 100 | -1% | -1% | +94% | – | – | 100 | 0.93 | – |
| no change | smooth trend | 100 / 100 | -1% | -1% | +94% | – | – | 41 | 0.90 | – |
| no change | Kmax 3, law fitted | 100 / 100 | -1% | -1% | +5% | -11% | 91 | 0 | – | – |
| no change | every record a candidate, law fixed | 99 / 100 | -1% | -1% | +93% | -99% | – | 60 | 0.92 | 0.53 |
| beyond Kmax | true cuts | 100 / 100 | -0% | -0% | +3% | -3% | – | 92 | 0.91 | 0.96 |
| beyond Kmax | segmented, law fixed | 100 / 100 | -1% | +11% | -36% | +11% | – | 84 | 0.93 | 1.00 |
| beyond Kmax | segmented, law fitted | 100 / 100 | -0% | +10% | -5% | +0% | 0 | 0 | – | – |
| beyond Kmax | no IOV | 100 / 100 | -4% | +163% | +207% | – | – | 99 | 0.91 | – |
| beyond Kmax | Kmax 3, law fitted | 94 / 100 | +0% | +0% | +6% | -3% | 0 | 0 | – | – |
| censored | true cuts | 100 / 100 | -1% | -0% | -2% | -3% | – | 100 | 0.90 | 0.97 |
| censored | segmented, law fixed | 100 / 100 | -1% | -0% | +1% | -5% | – | 99 | 0.90 | 0.95 |
| censored | segmented, law fitted | 100 / 100 | -1% | -0% | -1% | -3% | 0 | 0 | – | – |
| censored | no IOV | 100 / 100 | -1% | +43% | +72% | – | – | 100 | 0.95 | – |
| irregular | true cuts | 100 / 100 | +0% | +0% | +2% | -2% | – | 100 | 0.94 | 0.93 |
| irregular | segmented, law fixed | 100 / 100 | +0% | -0% | +4% | -4% | – | 99 | 0.93 | 0.96 |
| irregular | segmented, law fitted | 100 / 100 | +0% | -0% | +1% | -2% | 0 | 0 | – | – |
| irregular | no IOV | 100 / 100 | -0% | +36% | +75% | – | – | 100 | 0.93 | – |
| small cohort | true cuts | 100 / 100 | +0% | -1% | -11% | +5% | – | 94 | 0.95 | 0.95 |
| small cohort | segmented, law fixed | 100 / 100 | +0% | -1% | -6% | -0% | – | 96 | 0.97 | 0.92 |
| small cohort | segmented, law fitted | 100 / 100 | +0% | -1% | -10% | +4% | 2 | 0 | – | – |
| small cohort | no IOV | 100 / 100 | -0% | +36% | +64% | – | – | 100 | 0.94 | – |
| high error | true cuts | 100 / 100 | +0% | +0% | +5% | +5% | – | 98 | 0.89 | 0.98 |
| high error | segmented, law fixed | 100 / 100 | +0% | +1% | +11% | -1% | – | 98 | 0.90 | 0.99 |
| high error | segmented, law fitted | 100 / 100 | +0% | +0% | +11% | +0% | 16 | 0 | – | – |
| high error | no IOV | 100 / 100 | -0% | +7% | +84% | – | – | 100 | 0.91 | – |
<!-- arms:end -->

What the table shows:

- **The zeros under "Qualified Wald" for the fitted-law rows are out of date.** This table was
  recorded before #458, when the uncertainty of a fit with a fitted count law was refused. Such a fit
  now reports it, and the smoke run shows it (`README.smoke.md`). The estimates did not move there.
  The coverage of those intervals over 100 replicates has not been measured. Where nothing
  separates `omega^2` from `pi^2`, an interval can be qualified and still far too wide to use: one
  "no change" smoke fit has standard errors above 370 on both log scales.
- **With the count law fixed, the segmented fit tracks the fit that is told the cuts.** Its
  `omega^2` and `pi^2` biases are within 5 points of the true-cuts arm's in the base and strong
  scenarios. Wald coverage of `log CL` is 0.90 to 0.96 in every arm, the true-cuts arm included
  (0.90 to 0.94 in the scenarios with a change). Slightly under 0.95 throughout is a small-sample
  property of the Laplace observed information at 40 subjects, not of segmentation.
- **Without the occasion block, the change goes elsewhere.** The no-IOV fit puts the
  between-segment variation into `omega^2` (+67% base, +285% strong) and the residual error (+36%,
  +112%).
- **The profile/MAP comparator selects a segmentation and then refits.** It splits the variance
  wrongly (`omega^2` -63% and `pi^2` +61% in the base scenario), which is why it is a separately
  named comparator and never the objective.
- **With no change, `pi^2` is not identified.** A subject then has one segment, so the data
  identify only `omega^2 + pi^2 = 0.18`. A fixed law that keeps changes possible puts it into
  `omega^2` (+93%, `pi^2` -99%). This is not an error, and the true-cuts fit's uncertainty is
  unqualified there for the same reason.
- **The fitted count law recovers "no change".** It puts all its mass on `K = 0` in 92 of 100
  replicates, on the face of its simplex, by its KKT condition (`docs/segmented-iov.md`, "The count
  law on a face").
- **A fitted law converges.** In 98 and 99 of 100 replicates with a change, and 97 and 95 with
  `Kmax = 3`, a breakpoint the data never had. That arm's weight on `K = 3` is 0.01 or less on
  average.
- **A smooth trend is not an abrupt change.** The smooth-trend fit absorbs the changes into
  `omega^2` (+93% base, +423% strong) and the residual error (+16%, +58%), as the no-IOV fit does.
- **RQ3's designs keep the segmented fit near the true cuts.** Under censored records, irregular
  sampling, a 20-subject cohort and a residual error two and a half times the base's, every fit
  converged. With the law fixed, the segmented fit's `omega^2` and `pi^2` biases are within 7 points
  of the true-cuts arm's.
- **Non-convergence is named.** Before the face rule, 67 of 100 base fits at `Kmax = 3` ran out of
  budget moving that weight towards zero. The few fits that still do not converge are weakly
  identified interior laws, where `K = 2` and `K = 3` trade off almost freely. Each is named
  unconverged, and its uncertainty is unqualified.

### Detecting a change

A change is detected where the data multiply its prior odds by at least the threshold: a Bayes
factor for `K > 0` against `K = 0`. This rule reads the data's evidence rather than the prior. It
means the same under a fixed and a fitted law, and where `pi^2` is estimated at zero. In that case
every count predicts the same records, so the posterior is the prior and no subject is a positive.
"Decidable" counts the subjects whose prior leaves a change possible. Where a fitted law puts all its
mass on `K = 0`, no subject's change can be decided, and the false-positive rate is over the few
subjects whose replicate's law kept a change possible.

- **False positives:** with the law fixed, 1% of the unchanged subjects reach the threshold in the
  three main scenarios, and 2 to 3% in RQ3's designs.
- **Missed changes:** 39% of the changed subjects are missed in the base scenario and 21% under the
  strong change. A change of the size of the between-subject variation, seen through three samples
  per dose, is often not enough evidence. With the residual error two and a half times the base's,
  78% are missed.

<!-- detection:start -->
| Scenario | Count law | Subjects | Decidable | Prior on a change | Posterior, changed | Posterior, unchanged | False positive | False negative | MAP count right |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | fixed | 4000 | 4000 | 0.50 | 0.74 | 0.28 | 0.01 | 0.39 | 0.71 |
| base | fitted | 4000 | 3920 | 0.52 | 0.74 | 0.29 | 0.01 | 0.39 | 0.68 |
| strong change | fixed | 4000 | 4000 | 0.50 | 0.84 | 0.17 | 0.01 | 0.21 | 0.81 |
| strong change | fitted | 4000 | 4000 | 0.52 | 0.85 | 0.18 | 0.01 | 0.21 | 0.81 |
| no change | fixed | 4000 | 4000 | 0.50 | – | 0.50 | 0.01 | – | 0.99 |
| no change | fitted | 4000 | 320 | 0.01 | – | 0.01 | 0.05 | – | 1.00 |
| beyond Kmax | fixed | 4000 | 4000 | 0.50 | 0.87 | 0.15 | 0.00 | 0.17 | 0.55 |
| beyond Kmax | fitted | 4000 | 4000 | 0.73 | 0.90 | 0.23 | 0.00 | 0.17 | 0.54 |
| censored | fixed | 4000 | 4000 | 0.50 | 0.73 | 0.29 | 0.02 | 0.41 | 0.71 |
| censored | fitted | 4000 | 4000 | 0.52 | 0.73 | 0.30 | 0.02 | 0.41 | 0.68 |
| irregular | fixed | 4000 | 4000 | 0.50 | 0.73 | 0.29 | 0.03 | 0.40 | 0.71 |
| irregular | fitted | 4000 | 4000 | 0.52 | 0.74 | 0.30 | 0.03 | 0.41 | 0.69 |
| small cohort | fixed | 2000 | 2000 | 0.50 | 0.73 | 0.30 | 0.03 | 0.38 | 0.71 |
| small cohort | fitted | 2000 | 1960 | 0.53 | 0.75 | 0.32 | 0.03 | 0.38 | 0.67 |
| high error | fixed | 4000 | 4000 | 0.50 | 0.57 | 0.44 | 0.03 | 0.78 | 0.55 |
| high error | fitted | 4000 | 2920 | 0.65 | 0.71 | 0.59 | 0.02 | 0.75 | 0.45 |
<!-- detection:end -->

### Cut inclusion calibration

Every candidate of every subject is binned by its posterior inclusion probability, with the count
law fixed. Each bin's mean probability stands beside the share of its candidates that were true
cuts. In the base and strong scenarios every bin of at least 100 candidates is within 0.05 of the
diagonal: a candidate given probability 0.3 was a true cut about 30% of the time.

<!-- calibration:start -->
| Scenario | Inclusion bin | Candidates | Mean inclusion probability | Share that were true cuts |
|---|---|---:|---:|---:|
| base | [0.0, 0.2) | 8672 | 0.10 | 0.09 |
| base | [0.2, 0.4) | 1420 | 0.27 | 0.29 |
| base | [0.4, 0.6) | 430 | 0.48 | 0.50 |
| base | [0.6, 0.8) | 281 | 0.69 | 0.67 |
| base | [0.8, 1.0) | 1190 | 0.97 | 0.97 |
| strong change | [0.0, 0.2) | 9030 | 0.06 | 0.06 |
| strong change | [0.2, 0.4) | 638 | 0.28 | 0.27 |
| strong change | [0.4, 0.6) | 218 | 0.49 | 0.44 |
| strong change | [0.6, 0.8) | 173 | 0.69 | 0.74 |
| strong change | [0.8, 1.0) | 1802 | 0.99 | 0.98 |
| no change | [0.0, 0.2) | 486 | 0.19 | 0.00 |
| no change | [0.2, 0.4) | 11450 | 0.23 | 0.00 |
| no change | [0.4, 0.6) | 51 | 0.47 | 0.00 |
| no change | [0.6, 0.8) | 12 | 0.66 | 0.00 |
| no change | [0.8, 1.0) | 1 | 0.82 | 0.00 |
| beyond Kmax | [0.0, 0.2) | 7429 | 0.06 | 0.23 |
| beyond Kmax | [0.2, 0.4) | 596 | 0.28 | 0.59 |
| beyond Kmax | [0.4, 0.6) | 349 | 0.49 | 0.81 |
| beyond Kmax | [0.6, 0.8) | 255 | 0.70 | 0.93 |
| beyond Kmax | [0.8, 1.0) | 3196 | 0.98 | 1.00 |
| censored | [0.0, 0.2) | 8606 | 0.10 | 0.10 |
| censored | [0.2, 0.4) | 1483 | 0.27 | 0.26 |
| censored | [0.4, 0.6) | 453 | 0.49 | 0.50 |
| censored | [0.6, 0.8) | 309 | 0.70 | 0.69 |
| censored | [0.8, 1.0) | 1143 | 0.97 | 0.96 |
| irregular | [0.0, 0.2) | 8636 | 0.10 | 0.10 |
| irregular | [0.2, 0.4) | 1435 | 0.27 | 0.26 |
| irregular | [0.4, 0.6) | 452 | 0.49 | 0.45 |
| irregular | [0.6, 0.8) | 312 | 0.70 | 0.64 |
| irregular | [0.8, 1.0) | 1159 | 0.97 | 0.96 |
| small cohort | [0.0, 0.2) | 4253 | 0.10 | 0.09 |
| small cohort | [0.2, 0.4) | 776 | 0.27 | 0.25 |
| small cohort | [0.4, 0.6) | 217 | 0.49 | 0.46 |
| small cohort | [0.6, 0.8) | 169 | 0.70 | 0.66 |
| small cohort | [0.8, 1.0) | 582 | 0.97 | 0.97 |
| high error | [0.0, 0.2) | 6218 | 0.16 | 0.16 |
| high error | [0.2, 0.4) | 4743 | 0.25 | 0.26 |
| high error | [0.4, 0.6) | 585 | 0.48 | 0.48 |
| high error | [0.6, 0.8) | 242 | 0.70 | 0.76 |
| high error | [0.8, 1.0) | 212 | 0.91 | 0.88 |
<!-- calibration:end -->

<!-- beyond_kmax:start -->
| Count law | Subjects with 3 true changes | Mean posterior at K = 2 | MAP count at K = 2 |
|---|---:|---:|---:|
| fixed | 985 | 0.77 | 0.75 |
| fitted | 985 | 0.89 | 0.90 |

Refitting each replicate with `Kmax = 3` lowers the objective by 24.3 on average, in 99 of 100 replicates.
<!-- beyond_kmax:end -->

**Beyond `Kmax`, the bound shows.** Where a subject's truth has three changes and the fit allows
two, its posterior piles up at the cap: 0.77 of it at `K = 2` with the law fixed, and 0.89 with it
fitted. The fit says so: most of a subject's posterior at `K = max_breakpoints` is a boundary
diagnostic. Refitting with `Kmax = 3` lowers the objective in 99 of 100 replicates. With the law
fixed, the unmodelled third change moves variance out of `omega^2` (-36%).

## 4. A critical-care-style example

`validation/scripts/segmented_iov_critical_care.py` is a method fixture, not a clinical dosing
claim, and not a reproduction of any published patient data. Each patient of a vancomycin-like
one-compartment model gets 1 g infusions at irregular times:

- the nominal 12 h interval is jittered by up to 2.5 h;
- a dose is held, doubling the interval, with probability 0.15;
- an infusion runs over 2 h instead of 1 h with probability 0.3.

Monitoring is a trough before most doses and a peak after every third. Clearance changes abruptly at
up to two times that are never observed and fall between doses, so never on a candidate cut. At
each change the renal function moves by a random factor (`CL = 4 RF^0.75 exp(eta + kappa)`) and the
occasion effect is redrawn. The renal function is measured each morning (`RFN`), 12 h late and with
10% error: informative about a change, but not a label of its time.

Every arm reads `RFN` as a time-varying covariate:

- the covariate alone, with no occasion block;
- **daily occasions:** the ordinary occasion model with a boundary at each morning's measurement;
- the segmented fits, cuts before doses, `Kmax = 2`, with the count law fixed at the truth's or
  fitted.

The segmented model declares `inadmissible_count: renormalize`. A held dose can leave a patient too
few doses for two cuts, and the count law is then renormalized over the counts the patient's design
admits. Under `error`, the first full run refused such a patient by name in 4 of 20 replicates (at
`7c392baa`).

- **Control:** the covariate-only model on the same patients with error-free labs. It separates
  what the lab error does to the renal exponent from what the arms do. With labs measured daily,
  a patient's `RFN` moves from day to day by its error while the clearance does not. The
  concentrations inside each patient are more informative about the exponent than the differences
  between patients, which `eta` largely absorbs. So the measured labs pull the exponent toward
  zero in every arm: errors in a time-varying covariate, not a property of segmentation.

The profiles below draw each arm's individual prediction, from MANTRA's output traces at the arm's
conditional modes, for the first patient of replicate 0 with no, one and two true changes. The
segmented arm's prediction is under the patient's MAP segmentation, with every candidate cut's
posterior inclusion probability beside it.

The cut mass "at the true change's dose" is the share of a changed patient's posterior inclusion
mass on the first dose at or after a true change, the earliest point a cut can represent it.

<!-- critical_care_figure:start -->
![Critical-care profiles by arm](assets/critical-care.png)
<!-- critical_care_figure:end -->

<!-- critical_care:start -->
20 replicate(s) of 30 patients.

| Arm | Converged | CL bias | Renal exponent bias | Sigma bias | omega^2 bias | pi^2 bias |
|---|---:|---:|---:|---:|---:|---:|
| renal covariate only | 20 / 20 | +3% | -45% | +123% | +150% | – |
| control: covariate only, error-free labs | 20 / 20 | +3% | -20% | +118% | +142% | – |
| daily occasions | 20 / 20 | +2% | -57% | +18% | +136% | -63% |
| segmented, law fixed | 20 / 20 | +2% | -87% | +2% | +36% | -1% |
| segmented, law fitted | 20 / 20 | +2% | -87% | +3% | +22% | +7% |

| Count law | Patients changed | Unchanged | Posterior on a change, changed | Unchanged | Bayes factor >= 3, changed | Unchanged | Cut mass at the true change's dose |
|---|---:|---:|---:|---:|---:|---:|---:|
| fixed | 346 | 254 | 0.75 | 0.33 | 0.58 | 0.02 | 0.35 |
| fitted | 346 | 254 | 0.71 | 0.26 | 0.58 | 0.02 | 0.35 |
<!-- critical_care:end -->

- **The segmented fits carry the changes where they are.** The residual error is recovered within 3%,
  and `omega^2` is inflated by 22 to 36%. The covariate alone inflates them by 123% and 150%. Daily
  occasions inflate `omega^2` by 136% and put `pi^2` 63% low: a boundary every morning is in the wrong
  place for a change between doses.
- **The renal exponent is attenuated in every arm.** The control with error-free labs halves the
  attenuation (-20% against -45%): the lab error is part of it. In the segmented fits a change in
  renal function and the occasion effect redrawn with it arrive together, and the segments take
  the within-patient changes (-87%). The exponent is then identified from the patients' baselines
  only.
- **Detection.** Changed patients carry a posterior of 0.75 on a change (law fixed), unchanged ones
  0.33. A Bayes factor of 3 is reached by 58% of the changed and 2% of the unchanged. About a third
  of a changed patient's cut mass is on the first dose after the true change, the earliest place a
  cut can represent it.

## 5. Against an established segmented mixed model

`validation/scripts/segmented_iov_segmented_lme.py` (on demand, `just
segmented-iov-segmented-lme`, R with CRAN `segmented`) compares the two methods on the special case
where both apply: one change per subject in the slope of a continuous piecewise-linear trajectory.
This is the `linear_slope` fixture of section 2 with `p(K = 1) = 1`. Muggeo et al.'s segmented
mixed model (`segmented.lme`) fits a fixed and a random slope, a fixed and a random change in slope,
correlated, and a normal random changepoint. With a mean change of zero the two models share the
slope covariance and differ only in the law of the changepoint:

- MANTRA's is uniform over the observation records that leave two records on each side;
- Muggeo's is normal and continuous.

Each method fits 10 replicates of 40 subjects drawn from each law. Each subject's changepoint is
MANTRA's posterior mean kink time or Muggeo's `psi + g`, scored against the truth. This compares two
fits of one special case. It claims no equivalence and nothing about PK models.

<!-- segmented_lme:start -->
| Data from | Fitted by | Converged | Slope | Slope variance | Change variance | Covariance | Mean change | Sigma | Changepoint RMSE (h) | Within 1 h |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| segmented IOV (uniform cut on the grid) | MANTRA | 10 / 10 | 1.001 | 0.137 | 0.198 | -0.099 | +0.000 | 0.298 | 2.51 | 0.52 |
| segmented IOV (uniform cut on the grid) | segmented.lme | 10 / 10 | 0.979 | 0.134 | 0.156 | -0.078 | +0.031 | 0.303 | 3.33 | 0.43 |
| random changepoint (normal psi) | MANTRA | 10 / 10 | 1.000 | 0.127 | 0.199 | -0.100 | +0.000 | 0.298 | 1.53 | 0.63 |
| random changepoint (normal psi) | segmented.lme | 10 / 10 | 0.991 | 0.123 | 0.178 | -0.088 | +0.017 | 0.300 | 1.43 | 0.64 |
| truth |  |  | 1.000 | 0.130 | 0.180 | -0.090 | +0.000 | 0.300 |  |  |
<!-- segmented_lme:end -->

All 40 fits converged. Both methods recover the slope within 0.03 and the residual standard
deviation within 0.01, under both laws. The variance components are within 0.03 of the truth, except
`segmented.lme`'s change variance on the uniform law (0.156 against 0.180). Each method locates the
change best on its own law:

- **MANTRA's law** (uniform on the record grid): MANTRA's changepoint RMSE is 2.5 h, `segmented.lme`'s
  3.3 h. A change near either end of the window, which the uniform law allows, is far from where a
  normal law centred mid-window looks for it.
- **Muggeo's law** (normal): the two are within 0.1 h, at 1.5 and 1.4 h.

A change between records is placed only on the record grid, by construction of Stage 1's support.
Stage 3's continuous times are the answer to that.

## 6. Against the sequential IMM (RQ4)

`validation/scripts/segmented_iov_imm.py` (on demand, `just segmented-iov-imm`; a smoke slice every
commit) compares the retrospective segmented mixture with the sequential interacting multiple-model
filter (`mantra imm`, `docs/segmented-iov.md` section 10). The setting is a variable-renal-function
analogue motivated by Macdonald et al. (2008): vancomycin-like patients on the critical-care
example's irregular infusions and monitoring, whose clearance changes abruptly at up to two
unobserved times. It reproduces no patient-level result of that study.

**The engine against an independent filter.** `validation/scripts/imm_reference.py` filters the same
test cohort with its own closed form (one compartment, boluses and infusions, the state carried
across updates by its own solution) and its own mixing, scoring and update. The table gives the
largest absolute difference over every patient and update:

<!-- imm_reference:start -->
| Filter | Filtered probability | Predictive log density | Predictive mean |
|---|---:|---:|---:|
| IMM, stable cohort support (53 points), p_jump 0 | 6.4e-14 | 1.2e-13 | 7.1e-14 |
| IMM, stable cohort support (53 points), p_jump 0.02 | 5.2e-14 | 1.0e-13 | 7.8e-14 |
| IMM, stable cohort support (53 points), p_jump 0.05 | 4.5e-14 | 8.1e-14 | 4.6e-14 |
| IMM, stable cohort support (53 points), p_jump 0.1 | 4.4e-14 | 5.5e-14 | 6.4e-14 |
| IMM, stable cohort support (53 points), p_jump 0.2 | 3.0e-14 | 6.4e-14 | 6.4e-14 |
| IMM, test cohort support (26 points), p_jump 0 | 5.4e-15 | 5.3e-15 | 2.8e-14 |
| IMM, test cohort support (26 points), p_jump 0.02 | 5.7e-15 | 6.2e-15 | 2.1e-14 |
| IMM, test cohort support (26 points), p_jump 0.05 | 4.9e-15 | 1.2e-14 | 2.1e-14 |
| IMM, test cohort support (26 points), p_jump 0.1 | 4.7e-15 | 6.2e-15 | 2.1e-14 |
| IMM, test cohort support (26 points), p_jump 0.2 | 4.4e-15 | 4.9e-15 | 1.8e-14 |
<!-- imm_reference:end -->

**The arms.** Each is scored under its own information set:

- **IMM:** filtered at every observation, its support an NPAG fit (`mantra fit --optimizer npag`)
  either to a stable training cohort (as Bayard and Jelliffe build one from population data) or to
  the test cohort itself, which includes the post-change states. `p_jump = 0` is the sequential
  multiple-model filter without interaction.
- **Segmented mixture:** `SegmentedIovMixtureLaplace` with the count law fitted to the test cohort.
  Its one-step-ahead predictive density of a record is the drop in a prefix's mixture term when the
  record is added, at the fitted estimates, so it too sees only the earlier records. The count law
  is renormalized over the counts a prefix admits.
- **No change:** `LaplaceContinuous` without an occasion block, scored the same way.

The scores:

- **Log score:** the sum of one-step-ahead predictive log densities over every record after each
  patient's first.
- **log CL error:** against the truth at the records. The IMM's is filtered, from the records up to
  each update. The segmented fit's is smoothed, from every record, under its MAP segmentation. The
  two use different information sets.
- **Detection:** a change is detected at the first update where the IMM's filtered `log CL` has moved
  at least half the true change, or the first record whose prefix reaches a Bayes factor of 3 for a
  change.
- **False switch:** for a patient with no change, a move of more than 0.2 in the IMM's filtered
  `log CL` between updates, or any prefix reaching that Bayes factor.

<!-- imm:start -->
60 stable training patients, 30 test patients.

| Arm | Records scored | Log score | log CL error (RMSE) | Changes detected | Median delay (h) | Patients with a false switch |
|---|---:|---:|---:|---:|---:|---:|
| IMM, stable cohort support (53 points), p_jump 0 | 176 | -656.5 | 0.201 | 7 / 18 | 21.1 | 6 / 16 |
| IMM, stable cohort support (53 points), p_jump 0.02 | 176 | -446.7 | 0.185 | 10 / 18 | 20.0 | 9 / 16 |
| IMM, stable cohort support (53 points), p_jump 0.05 | 176 | -433.7 | 0.185 | 10 / 18 | 19.2 | 10 / 16 |
| IMM, stable cohort support (53 points), p_jump 0.1 | 176 | -424.3 | 0.186 | 10 / 18 | 19.2 | 10 / 16 |
| IMM, stable cohort support (53 points), p_jump 0.2 | 176 | -417.5 | 0.187 | 12 / 18 | 19.2 | 10 / 16 |
| IMM, test cohort support (26 points), p_jump 0 | 176 | -381.1 | 0.179 | 6 / 18 | 25.2 | 3 / 16 |
| IMM, test cohort support (26 points), p_jump 0.02 | 176 | -365.7 | 0.167 | 8 / 18 | 25.7 | 2 / 16 |
| IMM, test cohort support (26 points), p_jump 0.05 | 176 | -365.0 | 0.164 | 9 / 18 | 20.8 | 2 / 16 |
| IMM, test cohort support (26 points), p_jump 0.1 | 176 | -367.6 | 0.161 | 9 / 18 | 20.8 | 3 / 16 |
| IMM, test cohort support (26 points), p_jump 0.2 | 176 | -376.5 | 0.159 | 9 / 18 | 20.8 | 3 / 16 |
| segmented mixture (prefixes) | 176 | -374.6 | 0.112 | 10 / 18 | 22.2 | 0 / 16 |
| no change, LaplaceContinuous (prefixes) | 176 | -407.6 | – | – | – | – |
<!-- imm:end -->

- **The engine is the independent filter**, to rounding (at most `1.2e-13`), at every jump
  probability and on both supports, the mixing of amounts across an update included.
- **The jump probability matters most where the support lacks the post-change states.** On the
  stable cohort's support, the multiple-model filter (`p_jump = 0`) scores -656.5. A jump of 0.2
  raises it to -417.5, because only a jump reaches a point that fits a changed clearance. That is
  Macdonald et al.'s observation that the jump setting materially changes the result. On the test
  cohort's support the points are there, the score is best at `p_jump = 0.05` (-365.0), and it
  falls again as jumps grow (-376.5 at 0.2).
- **The segmented mixture predicts between the two** (-374.6) without a support built from the
  patients being scored, and better than the no-change model (-407.6). It never switched falsely:
  0 of 16 unchanged patients reached a Bayes factor of 3 on any prefix. Under the IMM's switch rule,
  2 to 3 unchanged patients switched on the test cohort's support and 6 to 10 on the stable one's.
  The two rules differ, and each is stated above.
- **Smoothed against filtered.** The segmented fit's clearance at the records, from every record,
  is within 0.112 in `log CL` (RMSE). The IMM's, from the records up to each update, is within 0.159
  to 0.201. The difference is in what each has seen, not only in the method.
- **Detection is slow for both.** A change is seen about a day after it happens: a median of 19 to 26
  h for the IMM, and 22 h for the segmented mixture, which detects 10 of 18 changes. Monitoring is
  a trough before most doses and a peak after every third.

<!-- imm_figure:start -->
![IMM and segmented profiles](assets/imm.png)
<!-- imm_figure:end -->

## 7. Stage 3: continuous cut times (RQ5, gate G3)

`SegmentedIovOrderedTimeLaplace` (`docs/segmented-iov.md` section 7) puts each count's cut times in
the latent vector as `u ~ N(0, I_K)` pushed onto the window's uniform order statistics, and takes
each count's Laplace term over every latent effect. `mantra inspect-segmentation --ordered-time`
evaluates it from seeded searches. Each count is desugared into a single-level model whose
occasion effect switches by a `select` on the time clock (`crates/mantra-engine/src/ordered_time.rs`).

`validation/scripts/segmented_iov_ordered_time.py` (on demand, `just segmented-iov-ordered-time`; a
smoke slice every commit) qualifies it. On section 2's `linear_slope` fixture the subject and
occasion effects integrate exactly given the cut times. The exact Stage 3 marginal of each count is
then an integral over the cut times alone, computed by adaptive quadrature in one or two dimensions,
with the sample times as breakpoints (the integrand's kinks). There are two designs: a sample every
2 h (section 2's) and every 0.5 h over the same window. With no cut, the desugared model is exact
(the verify script holds `K = 0` to `1e-6`). With cuts, the integral is over the cut times alone, so
every difference is the Laplace approximation in `u`.

<!-- ordered_time:start -->
Each count's term, `-ln p_K(y)`, and the error of each approximation against the exact integral:

| Design | Subject | K | Exact | Laplace error | AGQ (3 nodes) error | Mode on a record | Separated modes | Failed seeds |
|---|---|---:|---:|---:|---:|---|---:|---:|
| sparse | s0 | 1 | 7.694 | +0.441 | +0.622 | yes | 1 | 0 / 9 |
| sparse | s0 | 2 | 8.404 | -0.246 | +0.890 | yes | 1 | 30 / 36 |
| sparse | s1 | 1 | 8.631 | +0.096 | +0.015 | no | 0 | 0 / 9 |
| sparse | s1 | 2 | 8.640 | +0.891 | +0.792 | yes | 2 | 3 / 36 |
| sparse | s2 | 1 | 36.817 | -0.439 | -0.032 | no | 0 | 0 / 9 |
| sparse | s2 | 2 | 13.204 | -0.105 | +0.070 | no | 0 | 1 / 36 |
| sparse | s3 | 1 | 9.610 | +0.153 | +0.167 | no | 0 | 0 / 9 |
| sparse | s3 | 2 | 10.325 | +0.194 | +0.891 | yes | 1 | 5 / 36 |
| sparse | s4 | 1 | 5.010 | +0.586 | +0.403 | no | 0 | 0 / 9 |
| sparse | s4 | 2 | 5.781 | +0.839 | +0.685 | no | 1 | 0 / 36 |
| sparse | s5 | 1 | 15.472 | +0.196 | +0.103 | no | 0 | 0 / 9 |
| sparse | s5 | 2 | 9.660 | -0.277 | +0.051 | yes | 0 | 10 / 36 |
| dense | s0 | 1 | 14.377 | +0.737 | +0.978 | no | 0 | 0 / 34 |
| dense | s0 | 2 | 15.243 | +1.284 | +1.563 | yes | 3 | 0 / 64 |
| dense | s1 | 1 | 10.715 | +0.065 | +0.002 | no | 0 | 0 / 34 |
| dense | s1 | 2 | 11.254 | +0.601 | +1.193 | no | 2 | 0 / 64 |
| dense | s2 | 1 | 80.903 | +0.214 | +0.024 | no | 0 | 0 / 34 |
| dense | s2 | 2 | 20.753 | -0.068 | +0.015 | no | 0 | 14 / 64 |
| dense | s3 | 1 | 10.950 | -0.038 | +0.068 | no | 0 | 0 / 34 |
| dense | s3 | 2 | 11.540 | +0.823 | +1.252 | no | 1 | 1 / 64 |
| dense | s4 | 1 | 11.684 | +0.812 | +0.773 | no | 0 | 0 / 34 |
| dense | s4 | 2 | 12.948 | +0.815 | +0.669 | yes | 2 | 2 / 64 |
| dense | s5 | 1 | 25.847 | -0.148 | -0.003 | no | 0 | 0 / 34 |
| dense | s5 | 2 | 20.712 | +0.350 | +0.198 | yes | 1 | 0 / 64 |

The mixture over counts, and its difference from the exact one:

| Design | Subject | Exact Stage 3 mixture | Laplace | Stage 1 (record grid) |
|---|---|---:|---:|---:|
| sparse | s0 | 7.075 | +0.044 | +0.050 |
| sparse | s1 | 9.328 | +0.342 | +0.120 |
| sparse | s2 | 14.814 | -0.105 | -1.281 |
| sparse | s3 | 10.532 | +0.162 | +1.072 |
| sparse | s4 | 4.223 | +0.088 | +0.041 |
| sparse | s5 | 11.265 | -0.276 | -1.050 |
| dense | s0 | 13.584 | +0.103 | +0.003 |
| dense | s1 | 11.591 | +0.188 | +0.045 |
| dense | s2 | 22.362 | -0.068 | -0.069 |
| dense | s3 | 11.840 | +0.131 | +0.012 |
| dense | s4 | 10.540 | +0.065 | -0.003 |
| dense | s5 | 22.312 | +0.345 | -0.021 |
<!-- ordered_time:end -->

**Not qualified.** The Laplace term in the cut times errs by up to 1.28 nats in a count, and by up
to 0.34 in a subject's mixture, on both designs. Adaptive Gauss-Hermite with three nodes per effect
does no better, because it too is centred at the mode. The causes are the ones section 7
anticipated:

- **The timing posterior is broad and kinked.** Seen through records 0.5 to 2 h apart, a change is
  located only to within a few hours. The likelihood in a cut time has a kink at every record it
  crosses, and the best mode often sits on one.
- **Counts of two have several timing modes.** Seeds land in separated modes, and some searches end
  where the conditional Hessian has no factor (a named failure, never a term).
- **Sampling more densely does not help.** More records mean more kinks, not a more concentrated
  posterior.

**Stage 1 approximates the continuous model where sampling is dense.** With every record a
candidate, Stage 1's exact enumeration over the record grid is within 0.07 nats of the exact
continuous mixture on the dense design. On the sparse design the two laws differ by up to 1.3 nats:
two models rather than an error, a change placed between records against one placed on them.

## What is not claimed

- No NONMEM or other compatibility. The objective is named for what it is.
- Calibration on this design only: one-compartment IV, doses as candidates, at most two changes.
  The sensitivity arms cover `Kmax` and the support. Other designs are not covered here.
- The profile/MAP comparator selects a segmentation and never reports an uncertainty.

<!-- evidence-tier: full -->

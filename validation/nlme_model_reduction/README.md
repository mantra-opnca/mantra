# Boundary reduction of a population predictive law

Issue #446, phase 1, research. The method is in
[`docs/nlme-model-reduction.md`](../../docs/nlme-model-reduction.md). It follows the first-order
Gaussian law of a new subject's records. It has no path of the nonlinear marginal law.

Run it with `just on-demand nlme-model-reduction`. `fixtures/protocol.json` holds the settings, gates and
criteria. It was committed before the scored run.

**What was known before the run.** A pilot on the same three models set the numerical settings. The four
first-order gates are the first values written, and were not changed. Three things were changed after
pilot output was seen, none of them a gate: the linear model's intercept was moved from 2 to 10, because
the comparator's nodes started a state below zero; the limit of the linear model's branch was first
declared as a dropped effect, which was the wrong reading, and is now a merge, with the drop kept as
a case that must be refused; and the quadrature's grid was refined, with its refinement criterion restated
relative to each gate.

**The models.**

1. *Linear mixed.* An intercept and a slope with correlated random effects, irregular times. The
   first-order law is exact.
2. *Eta squared.* $y = \mathrm{BASE} + \mathrm{GAIN}\,\eta^2 + e$, three records a subject.
3. *Two compartments.* An intravenous bolus with correlated random effects on CL and V1 and a
   weak distribution clearance Q. The child sets Q to 0. A second child also drops the volume's random
   effect, as a control that must fail.

The scored run was made twice. The first met every criterion. The second followed two stricter
refusals in the library (a removed parameter or effect that the approach does not name, and a child the
parent does not converge to), a change of the figure's first axis, and findings written from the report.
Settings, gates and criteria were the same. The figure was then redrawn from the report to
move a legend.

The references are computed in Python from closed-form predictions. They share no code with MANTRA.

<!-- results:start -->
Computed at `a751d08c83`, mode `full`.

**Findings.**

- *A false null.* Without its random effect the eta-squared model loses 1.48e-31 under the first-order law, and its gates accept the child. Under the marginal law the loss is 6.51. A Gaussian with the marginal law's own mean and variance still loses 0.324, and holds 0.00134 beyond 3 SD where the marginal law holds 0.0202.
- *The compiled child without distribution* is accepted on the matched regimens and rejected on the late and repeated ones. The control without the volume's variability is rejected on both. The marginal laws give the same verdict on 8 of 8 template rows.
- *The first-order divergence can be far too small.* On the two-record template `dose_400_sparse` it is 4.31e-07; the marginal laws' is 0.00016. Both are below the gate.
- *The first-order law is itself an approximation as large as the gate.* The parent's law differs from its own marginal law by 0.0281 to 0.473 on a single record. The child's gate of 0.02 compares two laws with the same error, and says nothing about that error.
- *The plus branch has no result.* It stopped at length 24.5: derivative unresolved. No boundary is claimed there.

**Branches.**

| model | branch | outcome | stop | went to a limit | steps | length | speed drift | stencil error |
|:--|:--|:--|:--|:--|--:|--:|--:|--:|
| linear mixed | plus | parameter box hit | parameter box | `log_SIGMA_ADD` vanishing, `log_L[ETA_A]` diverging, `log_L[ETA_B]` diverging | 29 | 7.88 | 2.01e-05 | 7.3e-05 |
| linear mixed | minus | boundary candidate | boundary rule | `log_L[ETA_B]` vanishing | 21 | 0.0761 | 1.75e-05 | 8.92e-05 |
| eta squared | plus | rank deficient anchor | anchor rank deficient | none | 0 | 0 | 0 | 0 |
| eta squared | minus | rank deficient anchor | anchor rank deficient | none | 0 | 0 | 0 | 0 |
| two compartment | plus | solver or derivative failure | derivative unresolved | `log_CL` vanishing, `log_Q` diverging, `log_SIGMA_ADD` vanishing, `log_L[ETA_V1]` vanishing | 91 | 24.5 | 1.36e-05 | 0.0011 |
| two compartment | minus | boundary candidate | boundary rule | `log_Q` vanishing | 22 | 0.0244 | 1.36e-05 | 0.00064 |

**Children, by the first-order law's gates.** The largest value over a context's templates.

| model | limit | free parameters | context | gate | divergence | mean error (SD) | log SD ratio | correlation error |
|:--|:--|:--|:--|:--|--:|--:|--:|--:|
| linear mixed | dropped | 6 to 4 | none | refused |  |  |  |  |
| linear mixed | merged | 6 to 5 | design | accepted | 0.003 | 0 | 0.002 | 0.0091 |
| linear mixed | merged | 6 to 5 | late | accepted | 0.000996 | 0 | 0.0156 | 0.00255 |
| eta squared | no effect | 3 to 2 | design | accepted | 1.48e-31 | 0 | 2.22e-16 | 0 |
| two compartment | no distribution | 7 to 6 | matched | accepted | 0.000118 | 0.00385 | 0.000533 | 0.00111 |
| two compartment | no distribution | 7 to 6 | stress | rejected | 0.967 | 0.629 | 0.176 | 0.351 |
| two compartment | no volume variability | 7 to 4 | matched | rejected | 4.97 | 0.81 | 0.596 | 0.862 |
| two compartment | no volume variability | 7 to 4 | stress | rejected | 20.3 | 0.84 | 1.43 | 0.711 |

**The same children, by quadrature of the marginal laws.**

| limit | context | template | first-order gate | marginal gate | record divergence | pair divergence | quantile error (SD) | tail error | correlation error |
|:--|:--|:--|:--|:--|--:|--:|--:|--:|--:|
| no distribution | matched | `dose_350_rich` | passed | passed | 0.000124 | 0.000128 | 0.0236 | 0.00199 | 0.00112 |
| no distribution | matched | `dose_400_sparse` | passed | passed | 0.000131 | 0.00016 | 0.0245 | 0.00204 | 0.00105 |
| no distribution | stress | `multiple_late` | failed | failed | 0.309 | 0.332 | 0.95 | 0.0461 | 0.39 |
| no distribution | stress | `dose_2000_late` | failed | failed | 0.0368 | 0.0402 | 0.322 | 0.0249 | 0.139 |
| no volume variability | matched | `dose_350_rich` | failed | failed | 0.358 | 0.673 | 1.99 | 0.05 | 0.847 |
| no volume variability | matched | `dose_400_sparse` | failed | failed | 0.344 | 0.694 | 1.71 | 0.0491 | 0.111 |
| no volume variability | stress | `multiple_late` | failed | failed | 0.981 | 2.18 | 5.07 | 0.209 | 0.532 |
| no volume variability | stress | `dose_2000_late` | failed | failed | 12.7 | 14.4 | 5.29 | 0.268 | 0.524 |

**The first-order law of the parent against its own marginal law.**

| template | mean error (SD) | log SD ratio | record divergence |
|:--|--:|--:|--:|
| `dose_500` | 0.0837 | 0.0247 | 0.0309 |
| `dose_250` | 0.0823 | 0.0239 | 0.0281 |
| `dose_350_rich` | 0.0832 | 0.0244 | 0.0299 |
| `dose_400_sparse` | 0.0712 | 0.0217 | 0.0282 |
| `multiple_late` | 0.307 | 0.329 | 0.45 |
| `dose_2000_late` | 0.318 | 0.329 | 0.473 |

**The effect the linearization misses.**

| quantity | value |
|:--|--:|
| root information of the effect, first-order law | 0 |
| the same under `PriorMomentGaussianContinuous` | 2.9 |
| the same under the marginal law (quadrature) | 1.37 |
| divergence of the child without the effect, first-order law | 1.48e-31 |
| divergence of that child, marginal law | 6.51 |
| divergence of the Gaussian with the marginal's mean and variance | 0.324 |
| probability beyond 3 SD, marginal law | 0.0202 |
| probability beyond 3 SD, that Gaussian | 0.00134 |

**Criteria.** 61 of 61 passed.

| model | check | found | criterion | result |
|:--|:--|--:|--:|:--|
| linear mixed | same bytes at every thread count | 1, 2, 8 | identical | passed |
| linear mixed | mean and covariance | 2.3e-14 | 1e-06 | passed |
| linear mixed | information | 1.53e-14 | 1e-05 | passed |
| linear mixed | singular values along the plus branch | 3.15e-14 | 1e-06 | passed |
| linear mixed | singular values along the minus branch | 9.29e-15 | 1e-06 | passed |
| linear mixed | the boundary branch against the Levi-Civita path | 2.6e-05 | 0.001 | passed |
| linear mixed | decline at the boundary, by the closed form | 0.0169 | 0.021 | passed |
| linear mixed | one boundary, along the declared coordinate | 1 | 1 | passed |
| linear mixed | tighter trace: same outcome and direction | 1 | 0.99 | passed |
| linear mixed | tighter trace: relative change of length | 0.00161 | 0.01 | passed |
| linear mixed | merged: valid candidate | True | True | passed |
| linear mixed | merged: calibration against scipy | 4.73e-09 | 0.001 | passed |
| linear mixed | merged: child's laws | 9.38e-14 | 1e-06 | passed |
| linear mixed | merged: design context | accepted | accepted | passed |
| linear mixed | merged: design divergences | 1.77e-16 | 1e-06 | passed |
| linear mixed | merged: late context | accepted | accepted | passed |
| linear mixed | merged: late divergences | 4.05e-15 | 1e-06 | passed |
| linear mixed | dropped: valid candidate | False | False | passed |
| eta squared | same bytes at every thread count | 1, 2, 8 | identical | passed |
| eta squared | mean and covariance | 0 | 1e-06 | passed |
| eta squared | information | 7.99e-17 | 1e-05 | passed |
| eta squared | no boundary | 0 | 0 | passed |
| eta squared | false null named by the comparator | True | True | passed |
| eta squared | quadrature mass | 2.46e-12 | 1e-08 | passed |
| eta squared | no effect: valid candidate | True | True | passed |
| eta squared | no effect: calibration against scipy | 1.37e-09 | 0.001 | passed |
| eta squared | no effect: child's laws | 4.63e-16 | 1e-06 | passed |
| eta squared | no effect: design context | accepted | accepted | passed |
| eta squared | no effect: design divergences | 1.48e-31 | 1e-06 | passed |
| two compartment | same bytes at every thread count | 1, 2, 8 | identical | passed |
| two compartment | mean and covariance | 1.16e-13 | 1e-06 | passed |
| two compartment | information | 2.99e-13 | 1e-05 | passed |
| two compartment | singular values along the plus branch | 8.98e-12 | 1e-06 | passed |
| two compartment | singular values along the minus branch | 3.08e-14 | 1e-06 | passed |
| two compartment | the boundary branch against the Levi-Civita path | 1.93e-05 | 0.001 | passed |
| two compartment | decline at the boundary, by the closed form | 0.0175 | 0.021 | passed |
| two compartment | one boundary, along the declared coordinate | 1 | 1 | passed |
| two compartment | tighter trace: same outcome and direction | 1 | 0.99 | passed |
| two compartment | tighter trace: relative change of length | 0.000724 | 0.01 | passed |
| two compartment | no distribution: valid candidate | True | True | passed |
| two compartment | no distribution: calibration against scipy | 7.96e-08 | 0.001 | passed |
| two compartment | no distribution: child's laws | 7.53e-14 | 1e-06 | passed |
| two compartment | no distribution: matched context | accepted | accepted | passed |
| two compartment | no distribution: matched divergences | 2.17e-16 | 1e-06 | passed |
| two compartment | no distribution: matched quadrature mass | 5.73e-12 | 1e-08 | passed |
| two compartment | no distribution: matched quadrature refinement | 1.87e-05 | 0.005 | passed |
| two compartment | no distribution: stress context | rejected | rejected | passed |
| two compartment | no distribution: stress divergences | 3.25e-13 | 1e-06 | passed |
| two compartment | no distribution: stress quadrature mass | 5.73e-12 | 1e-08 | passed |
| two compartment | no distribution: stress quadrature refinement | 1.52e-05 | 0.005 | passed |
| two compartment | no volume variability: valid candidate | True | True | passed |
| two compartment | no volume variability: calibration against scipy | 3.35e-06 | 0.001 | passed |
| two compartment | no volume variability: child's laws | 3.34e-14 | 1e-06 | passed |
| two compartment | no volume variability: matched context | rejected | rejected | passed |
| two compartment | no volume variability: matched divergences | 7.99e-14 | 1e-06 | passed |
| two compartment | no volume variability: matched quadrature mass | 5.74e-12 | 1e-08 | passed |
| two compartment | no volume variability: matched quadrature refinement | 2.05e-09 | 0.005 | passed |
| two compartment | no volume variability: stress context | rejected | rejected | passed |
| two compartment | no volume variability: stress divergences | 2.03e-12 | 1e-06 | passed |
| two compartment | no volume variability: stress quadrature mass | 5.74e-12 | 1e-08 | passed |
| two compartment | no volume variability: stress quadrature refinement | 1.96e-06 | 0.005 | passed |

![The boundary branches, the gates and the marginal laws](assets/reduction.png)
<!-- results:end -->

<!-- evidence-tier: full -->

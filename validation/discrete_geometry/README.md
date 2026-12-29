# Information for discrete, count and event-time data

Issue #57. A binary, ordinal, count or event-time record says little, and its information matrix is
where that shows first. MANTRA has several operators that estimate the information of such data. This
study asks which can be trusted as events become sparse, whether a direction the data cannot inform is
reported as one, and whether the curvature of the information metric says anything its eigenvalues do
not.

Every design is small enough to list all its outcomes, so there is an exact answer. The reference,
[`discrete_geometry_oracle.py`](../scripts/discrete_geometry_oracle.py), sums or integrates over
every outcome and the random effect; MANTRA's operators are evaluated at every outcome and weighted by
the exact probabilities, so an operator's expectation carries no simulation error. The designs,
classes and criteria were fixed in
[`discrete_geometry_evidence.py`](../scripts/discrete_geometry_evidence.py) before the full run.

<!-- stamp:start -->
Computed at `32d0b90f88`. Each cell: 200 data sets of 200 subjects, half in each arm.
<!-- stamp:end -->

## Designs

One log-scale random effect, a treatment effect `B1` between two arms, and an intercept or
thresholds.

<!-- cells:start -->
| cell | a subject has | in the reference arm | variance of the effect |
|---|---|---|---:|
| `binary_even` | 8 binary records | 50.0% are 1 | 0.5 |
| `binary_sparse` | 8 binary records | 9.9% are 1 | 0.5 |
| `binary_rare` | 8 binary records | 2.7% are 1 | 0.5 |
| `binary_wide` | 8 binary records | 50.0% are 1 | 4 |
| `binary_two` | 2 binary records | 30.3% are 1 | 1 |
| `binary_one` | 1 binary record | 30.3% are 1 | 1 |
| `ordinal_even` | 5 three-category records | 64.5% above the lowest category | 0.8 |
| `ordinal_rare` | 5 three-category records | 12.7% above the lowest category | 0.8 |
| `count_rich` | 4 count records | mean 3.00 | 0.2 |
| `count_rare` | 4 count records | mean 0.11 | 0.5 |
| `event_common` | one event time, 24 h of follow-up | 88.8% have the event | 0.5 |
| `event_rare` | one event time, 24 h of follow-up | 11.2% have the event | 0.5 |
<!-- cells:end -->

## Expected information at the truth

The largest ratio, in any direction, between an operator's information and the exact one (1 is exact;
either way counts). **Bold** is supported, at most 1.1; the class ends at 1.5. A conditional operator
covers the fixed effects alone and is compared over them.

<!-- expected:start -->
| cell | conditional, effect at zero | conditional, at the modes | Laplace score outer product | Laplace Hessian |
|---|---:|---:|---:|---:|
| `binary_even` | 2.12 | 2.01 | **1.00** | **1.05** |
| `binary_sparse` | 1.53 | 1.58 | **1.00** | **1.09** |
| `binary_rare` | **1.09** | 1.10 | **1.00** | 2.35 |
| `binary_wide` | 10.13 | 6.63 | **1.02** | **1.02** |
| `binary_two` | 1.70 | 1.60 | **1.01** | 1.58 |
| `ordinal_even` | unavailable | unavailable | **1.00** | **1.04** |
| `ordinal_rare` | unavailable | unavailable | **1.00** | 1.12 |
| `count_rich` | 4.28 | 4.70 | **1.00** | **1.00** |
| `count_rare` | **1.09** | 1.22 | **1.00** | 1.19 |
| `event_common` | 1.76 | unavailable | **1.00** | **1.03** |
| `event_rare` | 1.14 | unavailable | **1.00** | infinite |
<!-- expected:end -->

![Operators against the exact information, interval coverage, and the departure of Wald limits](assets/information.png)

## At fitted points

The same ratio for the information a fit reports, against the exact observed information of the same
data at the same point: the value nine data sets in ten stay under, over the reports called
qualified. In parentheses, where a cell has no qualified report, the same over every converged fit.

<!-- fits:start -->
| cell | Laplace Hessian: qualified | factor | 15-node quadrature Hessian: qualified | factor | expected blocks: qualified | factor |
|---|---:|---:|---:|---:|---:|---:|
| `binary_even` | 158/200 | **1.09** | 200/200 | **1.00** | 158/200 | 1.49 |
| `binary_sparse` | 145/200 | **1.10** | 200/200 | **1.00** | 145/200 | 2.05 |
| `binary_rare` | 114/200 | 2.56 | 175/200 | **1.00** | 114/200 | 3.94 |
| `binary_wide` | 127/200 | **1.02** | 195/200 | **1.00** | 127/200 | 1.87 |
| `binary_two` | 151/200 | 5.67 | 198/200 | **1.00** | 151/200 | 8.50 |
| `ordinal_even` | 153/200 | **1.09** | 200/200 | **1.00** | 0/200 | refused |
| `ordinal_rare` | 102/200 | 1.13 | 200/200 | **1.00** | 0/200 | refused |
| `count_rich` | 199/200 | **1.01** | 200/200 | **1.00** | 199/200 | 1.26 |
| `count_rare` | 145/200 | 1.65 | 196/200 | **1.00** | 145/200 | 3.45 |
| `event_common` | 165/200 | 1.17 | 200/200 | **1.00** | 0/200 | refused |
| `event_rare` | 100/200 | 6.50 | 186/200 | **1.03** | 0/200 | refused |

| fits under | diagnostic that unqualifies the report | data sets |
|---|---|---:|
| Laplace | the trust region found no step the objective could resolve | 592 |
| quadrature | the Omega expected-information metric block had a coordinate with negligible information in some metric assemblies and was kept | 31 |
| Laplace | the Omega expected-information metric block had a coordinate with negligible information in some metric assemblies and was kept | 30 |
| quadrature | the trust region found no step the objective could resolve | 30 |
<!-- fits:end -->

Coverage of the 95% intervals, over qualified reports. *Italic* where 95% lies outside the exact
binomial limits of the rate.

<!-- coverage:start -->
| cell | coordinate | Laplace Hessian | quadrature Hessian | expected blocks |
|---|---|---:|---:|---:|
| `binary_even` | arm effect | 96% of 158 | 97% of 200 | 96% of 158 |
|  | log SD of the effect | 98% of 158 | 98% of 200 | 92% of 158 |
| `binary_sparse` | arm effect | 93% of 145 | 94% of 200 | 93% of 145 |
|  | log SD of the effect | 98% of 145 | 98% of 200 | 97% of 145 |
| `binary_rare` | arm effect | 96% of 114 | 95% of 175 | *99% of 114* |
|  | log SD of the effect | *84% of 114* | 95% of 175 | *84% of 114* |
| `binary_wide` | arm effect | 94% of 127 | 95% of 195 | 93% of 127 |
|  | log SD of the effect | 94% of 127 | 96% of 195 | *83% of 127* |
| `binary_two` | arm effect | 96% of 151 | 97% of 198 | 95% of 151 |
|  | log SD of the effect | *99% of 151* | 94% of 198 | 98% of 151 |
| `ordinal_even` | arm effect | 96% of 153 | 98% of 200 | - |
|  | log SD of the effect | 93% of 153 | 97% of 200 | - |
| `ordinal_rare` | arm effect | 94% of 102 | 95% of 200 | - |
|  | log SD of the effect | *100% of 102* | 98% of 200 | - |
| `count_rich` | arm effect | 95% of 199 | 96% of 200 | 95% of 199 |
|  | log SD of the effect | 94% of 199 | 96% of 200 | 94% of 199 |
| `count_rare` | arm effect | 97% of 145 | 95% of 196 | 97% of 145 |
|  | log SD of the effect | *86% of 145* | 95% of 196 | *87% of 145* |
| `event_common` | arm effect | 96% of 165 | 96% of 200 | - |
|  | log SD of the effect | 96% of 165 | 98% of 200 | - |
| `event_rare` | arm effect | 98% of 100 | 96% of 186 | - |
|  | log SD of the effect | *4% of 100* | *86% of 186* | - |
<!-- coverage:end -->

## A design that cannot identify its variance

One binary record a subject gives two proportions for three coordinates, so the exact information is
singular whatever the sample size.

<!-- singular:start -->
| cell | information | smallest eigenvalue at unit diagonal | reports called qualified |
|---|---|---:|---:|
| `binary_one` | exact | 4e-16 | - |
| `binary_one` | conditional, effect at zero (B0, B1) | 2.6e-01 | - |
| `binary_one` | conditional, at the modes (B0, B1) | 2.6e-01 | - |
| `binary_one` | Laplace score outer product (B0, B1) | 2.7e-01 | - |
| `binary_one` | Laplace Hessian (B0, B1, OMEGA) | 2.2e-01 | - |
| `binary_one` | Laplace Hessian at the fit | 2.4e-01 (median) | 200/200 |
| `binary_one` | 15-node quadrature Hessian at the fit | 4.2e-06 (median) | 88/200 |
| `binary_one` | 40-node quadrature Hessian at the fit | 1.0e-06 (median) | 3/200 |
| `binary_one` | expected blocks at the fit | 2.6e-01 (median) | 200/200 |
<!-- singular:end -->

## Whether curvature adds anything

A Wald interval assumes a quadratic log-likelihood. Its worst limit is compared with the likelihood's
own; the rule asked whether the scalar curvature of the exact metric, beside the metric's largest
standard error and smallest eigenvalue, lowers the error of predicting that departure in a design left
out.

<!-- curvature:start -->
| cell | largest standard error | smallest eigenvalue at unit diagonal | scalar curvature of the exact metric (one subject) | of the conditional metric | worst Wald limit, factor off the likelihood |
|---|---:|---:|---:|---:|---:|
| `binary_even` | 0.15 | 0.30 | -1.75 | 1e-11 | 1.21 |
| `binary_sparse` | 0.19 | 0.21 | -2.49 | 5e-06 | 1.41 |
| `binary_rare` | 0.38 | 0.16 | -5.63 | 4e-05 | 2.78 |
| `binary_wide` | 0.32 | 0.29 | -1.18 | 1e-11 | 1.02 |
| `binary_two` | 0.29 | 0.23 | 0.46 | 8e-07 | 1.82 |
| `ordinal_even` | 0.18 | 0.29 | -0.87 | - | 1.18 |
| `ordinal_rare` | 0.23 | 0.21 | -3.42 | - | 1.34 |
| `count_rich` | 0.07 | 0.27 | -2.89 | 1e-07 | 1.03 |
| `count_rare` | 0.23 | 0.20 | -6.10 | 2e-05 | 1.53 |
| `event_common` | 0.19 | 0.28 | -3.40 | 2e-06 | 1.50 |
| `event_rare` | 2.32 | 0.02 | -10.88 | 1e-04 | 219.05 |

| predictors of the worst Wald departure | error in a cell left out (log units) |
|---|---:|
| largest standard error | 1.144 |
| largest standard error and smallest eigenvalue | 1.999 |
| both, and the scalar curvature | 2.110 |
| scalar curvature alone | 1.518 |

Adding curvature changes that error by +6%; the rule asked for a fall of 20%. Verdict: **adds nothing**.
<!-- curvature:end -->

## Controls

The conditional metric of a design with two arms is flat, so its scalar curvature is zero and what
MANTRA reports is its finite-difference error. A trial at a metric step of `1e-2` missed the
criterion in `event_rare` (`1.9e-3` against `1e-3`). The value fell fourfold at each halving of the
step, which is truncation, so the study uses `2.5e-3`; the criterion is unchanged.

<!-- controls:start -->
| control | found | limit |
|---|---:|---:|
| conditional information against the reference's law with the effect at zero, relative | 2e-13 | 1e-06 |
| Monte Carlo score information against its exact expectation, standard errors | 2.7 | 5 |
| quadrature Hessian against the exact one, median factor less one | 2e-04 | 2e-02 |
<!-- controls:end -->

## Verdict

**Use the exact-likelihood operators, and fit rare data by quadrature.** In order of what they cost:

- **A conditional information is not the data's information.** At a zero random effect it was within
  the supported class only where the random effect hardly matters (`binary_rare`, `count_rare`), and
  overstated a direction up to tenfold where it does (`binary_wide`). Reading it at the
  modes mended neither. Reports over discrete and event-time records now say so.
- **The Laplace score outer product can be trusted for a design.** Its expectation was within 2% of
  exact in every design.
- **The Laplace Hessian can be trusted while events are common.** It fails as they become rare or few
  per subject, and a report can still be called qualified: in `event_rare`, 100 of 200 fits were
  qualified, and their intervals for the effect's variance held the truth 4% of the time. The fault
  is the Laplace objective's, which no test of its own Hessian can see.
- **Quadrature repairs it.** The 15-node Hessian matched the exact one in every regular design, and
  its intervals covered as they should in all but `event_rare`, where a Wald interval is itself wrong.
- **The expected-block product is not an information for such data.** It was 1.3 to 8.5 times off, and
  is refused for ordinal and event-time endpoints.
- **A null can look informed.** One binary record a subject cannot identify a variance. Laplace
  reports called it qualified every time and 15-node quadrature 88 times in 200: the curvature they
  found is the approximation's own error. With 40 nodes the null shows in all but 3 reports of 200. So
  raise the nodes and refit before believing a variance from one record a subject.
- **Curvature adds nothing.** The scalar curvature of the exact metric made the prediction of a Wald
  interval's failure worse, not better; the largest standard error alone was the best predictor. No
  curvature diagnostic is offered for these data.

The rule for the quadrature Hessian was meant for designs whose information has an inverse, but the
first full run applied it to `binary_one` too, which missed it (median factor 1.34 against 1.02).
That miss is the finding above, not an error of the study. The rule now names the designs it covers,
and the 40-node arm was added to that design to test the explanation.

These are twelve small designs with one log-scale effect. They say where an operator fails, not that
it holds elsewhere.

## Reproduce

`just on-demand discrete-geometry`. `just validation` runs two data sets in three cells and writes
[`README.smoke.md`](README.smoke.md).

<!-- evidence-tier: full -->

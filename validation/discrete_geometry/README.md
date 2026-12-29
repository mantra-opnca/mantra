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
<!-- stamp:end -->

## Designs

One log-scale random effect, a treatment effect `B1` between two arms, and an intercept or
thresholds.

<!-- cells:start -->
<!-- cells:end -->

## Expected information at the truth

The largest ratio, in any direction, between an operator's information and the exact one (1 is exact;
either way counts). **Bold** is supported, at most 1.1; the class ends at 1.5. A conditional operator
covers the fixed effects alone and is compared over them.

<!-- expected:start -->
<!-- expected:end -->

![Operators against the exact information, interval coverage, and the departure of Wald limits](assets/information.png)

## At fitted points

The same ratio for the information a fit reports, against the exact observed information of the same
data at the same point: the value nine data sets in ten stay under, over the reports called
qualified. In parentheses, where a cell has no qualified report, the same over every converged fit.

<!-- fits:start -->
<!-- fits:end -->

Coverage of the 95% intervals, over qualified reports. *Italic* where 95% lies outside the exact
binomial limits of the rate.

<!-- coverage:start -->
<!-- coverage:end -->

## A design that cannot identify its variance

One binary record a subject gives two proportions for three coordinates, so the exact information is
singular whatever the sample size.

<!-- singular:start -->
<!-- singular:end -->

## Whether curvature adds anything

A Wald interval assumes a quadratic log-likelihood. Its worst limit is compared with the likelihood's
own; the rule asked whether the scalar curvature of the exact metric, beside the metric's largest
standard error and smallest eigenvalue, lowers the error of predicting that departure in a design left
out.

<!-- curvature:start -->
<!-- curvature:end -->

## Controls

The conditional metric of a design with two arms is flat, so its scalar curvature is zero and what
MANTRA reports is its finite-difference error. A trial at a metric step of `1e-2` missed the
criterion in `event_rare` (`1.9e-3` against `1e-3`). The value fell fourfold at each halving of the
step, which is truncation, so the study uses `2.5e-3`; the criterion is unchanged.

<!-- controls:start -->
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
  found is the approximation's own error. With 40 nodes the null shows. So raise the nodes and refit
  before believing a variance from one record a subject.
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

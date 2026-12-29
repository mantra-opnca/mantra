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

To be written from the full run.

## Reproduce

`just on-demand discrete-geometry`. `just validation` runs two data sets in three cells and writes
[`README.smoke.md`](README.smoke.md).

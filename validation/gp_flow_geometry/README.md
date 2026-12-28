# A shared uncertain correction of a mechanistic ODE (issue #337)

Research, tier X. An oral one-compartment model's elimination rate is multiplied by $e^{r(s)}$, where $r$ is one
unknown function of the scaled concentration $s = C / 5$ mg/L, shared by the whole population and given a
finite-feature Gaussian-process prior. A structured Gaussian posterior over the function and every subject's
random effects is fitted by a lower bound on the evidence. The method is in
[`docs/gp-flow-geometry.md`](../../docs/gp-flow-geometry.md).

The question is whether such a correction recovers an omitted mechanism, improves exposure prediction at doses
not trained on, does no harm where nothing is omitted, and says where the data do not determine it. The
scenarios, arms, budgets, margins and the decision rule are in [`protocol.json`](protocol.json), fixed before
the scored runs.

<!-- decision:start -->
<!-- decision:end -->

<!-- figures:start -->
<!-- figures:end -->

## What is not claimed

- Every interval is conditional on point-estimated conventional parameters and on a fixed kernel. It is not a
  full Bayesian interval.
- The bound is not a marginal likelihood and is not ranked against one. The arms are compared by the predictive
  density of new subjects and by one importance estimate of the evidence at each arm's last point.
- The finite features leave out the full process's conditional variance.
- All data are simulated. The comparison is with this repository's own spline and network, not with any
  published method's implementation.

## Design

The truth is simulated, and every score computed, by a separate Runge-Kutta solver in NumPy
([`gp_flow_geometry_reference.py`](../scripts/gp_flow_geometry_reference.py)). Training subjects take 100 or
300 mg once. New subjects take those doses, 200 mg every 12 hours and 600 mg; the last is outside the trained
concentrations and is scored apart. A data set is the unit of every interval below.

## Every arm

Held-out columns are the mean log predictive density per record. Coverage is of nominal 90% intervals over all
attempted fits, so a failed fit is a miss.

<!-- scenarios:start -->
<!-- scenarios:end -->

## Paired gains

Difference in log predictive density per held-out record, data set by data set, with a 95% bootstrap interval.

<!-- gains:start -->
<!-- gains:end -->

What averaging over the posterior of the field adds to a prediction at its mean, over the trained range:

<!-- plug-in:start -->
<!-- plug-in:end -->

## Against the exact posterior

In draws of the prior, with the conventional parameters held at the truth, the exact posterior's 90% intervals
hold the truth in 90% of data sets by construction. The same intervals from an importance-sampled exact
posterior stand beside the bound's.

<!-- reference:start -->
<!-- reference:end -->

## What the data determine

Eigenvalues of the correction's first-order marginal information in the whitened coordinates, where one is as
much as the prior says, before and after adjusting for KREF, V and KA. A design is flagged where fewer than two
directions are informed. This is a local expected information, not proof of identifiability.

<!-- geometry:start -->
<!-- geometry:end -->

## Evidence at each arm's last point

A nested importance estimate, saturable truth. The evidence is of three different models, each under its own
prior on the coefficients.

<!-- evidence:start -->
<!-- evidence:end -->

## Natural steps and cost

<!-- updates:start -->
<!-- updates:end -->

## Reproduce

```sh
just gp-flow-geometry-smoke
just on-demand gp-flow-geometry
```

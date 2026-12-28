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
Computed at `339ee95da1`.

**Decision by the protocol's rule: no-go.**

| Check | Margin | Found | Met |
|---|---:|---:|---|
| Largest prediction difference, residual SDs, below | 0.1 | 103 | no |
| Lowest coverage of the 90% intervals, at least | 0.85 | field 89.2%, auc 89.4%, trough 89.6% | yes |
| Log density per record against no correction, nothing omitted, at least | -0.01 | +0.005 (+0.000 to +0.012) | yes |
| Share of data sets flagged: sparse above, rich not above | 0.5 | sparse 44.0%, rich 0.0% | no |
| Gain per record over no correction under a saturable truth, interval above | 0 | -0.025 (-0.203 to +0.122) | no |
| Evaluations saved by natural steps, at least | 0.2 | 95.3% | yes |

The process against the spline, log density per held-out record: saturable elimination -0.369 (-1.018 to -0.016); steep drop, outside the basis +0.450 (+0.137 to +0.861). By the rule a claim for the kernel itself is supported.
<!-- decision:end -->

## What it shows

**No-go.** A frozen finite-feature component is not recommended from this study. Two required checks failed.

- **Identifiability.** The sparse design was to be flagged in most data sets and was flagged in 44%. The second
  direction's adjusted information sits at the threshold of one, so the flag falls either way by chance. The
  rich design was never flagged.
- **Numerics.** One fit of all those with a shared field broke the margin: a spline (steep drop, data set 13) whose
  search never left its start, reported itself not converged, and whose curve there the two solvers do not
  agree on. Every process and network fit is within the margin. The rule counts every arm, so this is a miss; the
  decision would be the same without it.

**The recorded predictive gain is mostly the score's own error.** Under a saturable truth the gain over the plain
model was recorded as nothing detectable, with a wide interval. The protocol's score takes 1000 draws of the
effects from the fit's own law; where a new subject lies in its tail no draw comes near, and a mean of 60 nats
a record was found that a sound score puts at 3.5. This was seen after the run, so the recorded check stays
unmet. Scored again with draws that reach the tail, the process gains about 0.09 a record under saturable
elimination and 0.16 under the steep drop, and neither gains nor loses where nothing is omitted. Every other
held-out column and gain on this page carries the same error, the 600 mg ones most of all, and should not be
read closely.

**Intervals are too narrow in practice.** With the conventional parameters held at the truth the structured
posterior covers as it should (89 to 90%) and matches the exact posterior's spread; the mean field holds the
truth in about 40%. With those parameters estimated, as any real analysis would, the 90% intervals of the
correction, AUC and trough hold the truth in 52 to 58% of saturable data sets and 60 to 76% of draws of the
prior. The rule does not test this. It is the strongest reason against using these intervals: the bound carries no
uncertainty of KREF, V, KA or the variances.

**Little is specific to the process.** The rule's test for the kernel is met by the steep drop alone. Scored
again, the process beats the spline there by 0.11, a mean that a few data sets make (the median is 0.03, and one of
the 25 is the stalled spline), and does not differ from it under saturable elimination. The network was fitted
in three data sets, never converged, and is an example, not a comparison.

**Natural steps are far cheaper.** They came within 0.01 nats of the better bound in 20 evaluations at the median;
L-BFGS never did in its budget of about 430.

The full run took 2.5 hours at four fits at once. Its first report was lost to a script error in the cost cells
of 16 and 32 features, whose kernel matrix has no factor; the script now records the program's refusal, and the
report was scored again from the kept fits, so its `wall_hours` is that of the scoring alone.

<!-- figures:start -->
![The correction recovered from one data set, by arm](assets/recovered.png)

![Gains by data set, coverage by quantity, and what the data say of the correction](assets/study.png)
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
| Truth | Arm | Fitted | Converged | 100 mg | 300 mg | 200 mg repeated | 600 mg | Correction | Log rate | AUC | Trough | KREF bias, % | SD of k bias, % | Median s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Draws of the prior | Gaussian process, others held | 200 of 200 | 198 | -0.647 | -1.56 | -1.61 | -2.13 | 89.2% | 89.2% | 89.4% | 89.6% | +0 | +0 | 3.9 |
| Draws of the prior | Mean field, others held | 20 of 20 | 20 | -0.649 | -1.44 | -1.48 | -2.2 | 39.2% | 39.2% | 38.8% | 43.8% | +0 | +0 | 94 |
| Draws of the prior | Gaussian process | 50 of 50 | 49 | -0.669 | -1.54 | -1.55 | -2.26 | 60.0% | 74.3% | 75.5% | 65.0% | -1 | +1 | 31 |
| Nothing omitted | Gaussian process | 200 of 200 | 199 | -0.636 | -1.51 | -1.76 | -2.36 | 73.8% | 84.8% | 74.1% | 73.9% | -1 | -1 | 30 |
| Nothing omitted | Cubic spline | 20 of 20 | 20 | -0.577 | -1.5 | -1.77 | -2.44 | 91.7% | 83.3% | 60.0% | 60.0% | -2 | -1 | 57 |
| Nothing omitted | No correction | 200 of 200 | 200 | -0.636 | -1.51 | -1.78 | -2.74 |  |  |  |  | -0 | -3 | 0.16 |
| Saturable elimination | Gaussian process | 200 of 200 | 200 | -0.919 | -2.38 | -3.17 | -14.1 | 52.0% | 83.5% | 53.1% | 58.2% | -7 | -2 | 34 |
| Saturable elimination | Cubic spline | 30 of 30 | 29 | -0.985 | -2.23 | -2.67 | -3.48 | 25.6% | 81.7% | 66.7% | 65.8% | -10 | +1 | 78 |
| Saturable elimination | Network | 3 of 3 | 0 | -0.931 | -2.18 | -2.48 | -3.03 | 77.8% | 83.3% | 83.3% | 75.0% | -4 | +4 | 8.8e+02 |
| Saturable elimination | No correction | 200 of 200 | 200 | -1.05 | -2.47 | -2.87 | -12.1 |  |  |  |  | -41 | +51 | 0.18 |
| Saturable elimination | True mechanism | 200 of 200 | 200 | -0.921 | -2.35 | -2.6 | -4.4 |  |  |  |  | +1 | -4 | 4.3 |
| Fixed smooth curve | Gaussian process | 50 of 50 | 50 | -0.724 | -1.51 | -1.75 | -2.02 | 63.0% | 79.0% | 77.0% | 71.0% | -4 | -2 | 26 |
| Fixed smooth curve | Process, no anchor | 25 of 25 | 24 | -0.729 | -1.46 | -1.63 | -2.04 | 22.0% | 85.3% | 78.0% | 85.0% | +7 | +1 | 36 |
| Fixed smooth curve | No correction | 50 of 50 | 50 | -0.759 | -1.51 | -1.69 | -2.21 |  |  |  |  | -16 | -4 | 0.15 |
| Steep drop, outside the basis | Gaussian process | 50 of 50 | 50 | -0.642 | -2.18 | -2.31 | -3.7 | 41.0% | 57.7% | 63.5% | 61.5% | -8 | -0 | 34 |
| Steep drop, outside the basis | Cubic spline | 25 of 25 | 24 | -0.652 | -3.07 | -2.83 | -58.7 | 36.7% | 40.7% | 42.0% | 41.0% | +9 | -0 | 68 |
| Steep drop, outside the basis | No correction | 50 of 50 | 50 | -0.92 | -2.27 | -2.28 | -3.42 |  |  |  |  | -14 | +55 | 0.14 |
| Saturable, one dose and 4 samples | Gaussian process | 50 of 50 | 50 | -0.977 | -2.84 | -3.62 | -24.2 | 58.7% | 71.3% | 69.0% | 67.0% | -5 | +1 | 18 |
| Saturable, one dose and 4 samples | No correction | 50 of 50 | 50 | -0.987 | -8.36 | -11.7 | -132 |  |  |  |  | -24 | +5 | 0.092 |
| Saturable, one dose and 4 samples | True mechanism | 50 of 50 | 50 | -0.988 | -2.8 | -2.8 | -9.12 |  |  |  |  | +2 | -4 | 2.5 |

No fit failed.
<!-- scenarios:end -->

## Paired gains

Difference in log predictive density per held-out record, data set by data set, with a 95% bootstrap interval.

<!-- gains:start -->
| Truth | Pair | Data sets | Trained range | 600 mg |
|---|---|---:|---:|---:|
| Draws of the prior | Gaussian process over Gaussian process, others held | 50 | -0.095 (-0.199 to -0.036) | -0.254 (-0.607 to -0.042) |
| Draws of the prior | Gaussian process over mean field, others held | 20 | -0.029 (-0.047 to -0.011) | -0.124 (-0.335 to -0.002) |
| Nothing omitted | Gaussian process over cubic spline | 20 | +0.005 (-0.002 to +0.016) | +0.232 (+0.092 to +0.399) |
| Nothing omitted | Gaussian process over no correction | 200 | +0.005 (+0.000 to +0.012) | +0.376 (+0.078 to +0.785) |
| Nothing omitted | Cubic spline over no correction | 20 | +0.005 (-0.002 to +0.013) | +1.029 (-0.417 to +3.743) |
| Saturable elimination | Gaussian process over cubic spline | 30 | -0.369 (-1.018 to -0.016) | -11.961 (-26.784 to -2.950) |
| Saturable elimination | Gaussian process over network | 3 | -0.734 (-2.125 to -0.010) | -1.370 (-3.070 to -0.158) |
| Saturable elimination | Gaussian process over no correction | 200 | -0.025 (-0.203 to +0.122) | -2.011 (-4.780 to +0.345) |
| Saturable elimination | Gaussian process over true mechanism | 200 | -0.197 (-0.359 to -0.070) | -9.675 (-13.855 to -6.216) |
| Saturable elimination | Cubic spline over no correction | 30 | +0.363 (+0.131 to +0.645) | +10.322 (+2.839 to +20.890) |
| Saturable elimination | Network over no correction | 3 | +1.639 (+0.153 to +3.005) | +7.798 (+0.962 to +20.197) |
| Saturable elimination | True mechanism over no correction | 200 | +0.172 (+0.073 to +0.285) | +7.665 (+5.521 to +10.206) |
| Fixed smooth curve | Gaussian process over process, no anchor | 25 | +0.000 (-0.001 to +0.002) | +0.013 (-0.013 to +0.055) |
| Fixed smooth curve | Gaussian process over no correction | 50 | -0.006 (-0.038 to +0.016) | +0.186 (+0.138 to +0.234) |
| Steep drop, outside the basis | Gaussian process over cubic spline | 25 | +0.450 (+0.137 to +0.861) | +55.774 (+24.557 to +91.293) |
| Steep drop, outside the basis | Gaussian process over no correction | 50 | +0.115 (+0.040 to +0.165) | -0.277 (-1.743 to +0.556) |
| Steep drop, outside the basis | Cubic spline over no correction | 25 | -0.292 (-0.721 to +0.036) | -55.501 (-90.942 to -24.365) |
| Saturable, one dose and 4 samples | Gaussian process over no correction | 50 | +4.526 (+2.406 to +7.367) | +107.843 (+81.970 to +135.021) |
| Saturable, one dose and 4 samples | Gaussian process over true mechanism | 50 | -0.283 (-0.765 to +0.152) | -15.081 (-33.123 to +1.339) |
| Saturable, one dose and 4 samples | True mechanism over no correction | 50 | +4.808 (+2.621 to +7.718) | +122.924 (+89.783 to +158.627) |
<!-- gains:end -->

Scored again after the run was seen, with the effects drawn from an equal mixture of the fit's law and one three
times as wide, weighted back, 8000 draws, twice over. Trained and repeated regimens. This changes no recorded
number and no decision ([`tail_check.json`](reports/tail_check.json)):

<!-- tail-check:start -->
| Truth | Pair | Data sets | Recorded | Again, first draws | Again, second draws | Medians |
|---|---|---:|---:|---:|---:|---:|
| Nothing omitted | Gaussian process over No correction | 200 | +0.005 (+0.000 to +0.012) | -0.001 (-0.003 to +0.002) | +0.000 (-0.002 to +0.003) | -0.000 and +0.001 |
| Saturable elimination | Gaussian process over No correction | 200 | -0.025 (-0.203 to +0.122) | +0.093 (+0.083 to +0.104) | +0.095 (+0.084 to +0.106) | +0.095 and +0.095 |
| Saturable elimination | Gaussian process over Cubic spline | 30 | -0.369 (-1.018 to -0.016) | +0.002 (-0.012 to +0.025) | +0.001 (-0.014 to +0.023) | -0.002 and -0.003 |
| Steep drop, outside the basis | Gaussian process over No correction | 50 | +0.115 (+0.040 to +0.165) | +0.161 (+0.137 to +0.184) | +0.164 (+0.140 to +0.186) | +0.162 and +0.168 |
| Steep drop, outside the basis | Gaussian process over Cubic spline | 25 | +0.450 (+0.137 to +0.861) | +0.108 (+0.045 to +0.194) | +0.105 (+0.044 to +0.185) | +0.031 and +0.029 |
<!-- tail-check:end -->

By the protocol's score, what averaging over the posterior of the field adds to a prediction at its mean, over the trained range:

<!-- plug-in:start -->
| Truth | Arm | Data sets | Gain per record of averaging over the posterior |
|---|---|---:|---:|
| Draws of the prior | Gaussian process | 50 | +0.042 (-0.012 to +0.133) |
| Nothing omitted | Gaussian process | 200 | +0.007 (+0.003 to +0.013) |
| Nothing omitted | Cubic spline | 20 | +0.002 (-0.001 to +0.006) |
| Saturable elimination | Gaussian process | 200 | +0.234 (+0.092 to +0.422) |
| Saturable elimination | Cubic spline | 30 | +0.650 (-0.011 to +1.965) |
| Saturable elimination | Network | 3 | +0.157 (-0.012 to +0.493) |
| Fixed smooth curve | Gaussian process | 50 | +0.001 (-0.004 to +0.006) |
| Steep drop, outside the basis | Gaussian process | 50 | +0.042 (-0.000 to +0.106) |
| Steep drop, outside the basis | Cubic spline | 25 | +0.189 (+0.053 to +0.361) |
| Saturable, one dose and 4 samples | Gaussian process | 50 | +10.794 (+6.575 to +15.975) |
<!-- plug-in:end -->

## Against the exact posterior

In draws of the prior, with the conventional parameters held at the truth, the exact posterior's 90% intervals
hold the truth in 90% of data sets by construction. The same intervals from an importance-sampled exact
posterior stand beside the bound's.

<!-- reference:start -->
20 of 20 data sets have a reference of enough effective draws.

| Quantity | Exact posterior holds | Structured holds | Its SD over the exact | Mean field holds | Its SD over the exact  |
|---|---:|---:|---:|---:|---:|
| Correction | 95.8% | 95.0% | 0.994 | 39.2% | 0.303 |
| Typical AUC | 96.2% | 96.2% | 0.998 | 38.8% | 0.252 |
| Typical trough | 96.2% | 95.0% | 0.998 | 43.8% | 0.301 |
<!-- reference:end -->

## What the data determine

Eigenvalues of the correction's first-order marginal information in the whitened coordinates, where one is as
much as the prior says, before and after adjusting for KREF, V and KA. A design is flagged where fewer than two
directions are informed. This is a local expected information, not proof of identifiability.

<!-- geometry:start -->
| Truth | Four largest, unadjusted | Four largest, adjusted | Informed, unadjusted | Informed, adjusted | Flagged |
|---|---:|---:|---:|---:|---:|
| Draws of the prior | 6.9e+02, 2e+02, 30, 3.9 | 3.1e+02, 1.4e+02, 19, 2.1 | 4 | 4 | 0.0% |
| Nothing omitted | 7.8e+02, 2.3e+02, 34, 4.9 | 3.5e+02, 1.6e+02, 21, 2.8 | 4 | 4 | 0.0% |
| Saturable elimination | 1e+03, 3.9e+02, 76, 16 | 7.1e+02, 3.2e+02, 49, 9.8 | 5 | 4 | 0.0% |
| Fixed smooth curve | 8e+02, 2.3e+02, 31, 4.5 | 3.5e+02, 1.6e+02, 19, 2.4 | 4 | 4 | 0.0% |
| Steep drop, outside the basis | 8.8e+02, 3.7e+02, 68, 13 | 5.7e+02, 2.8e+02, 46, 8.2 | 5 | 4 | 0.0% |
| Saturable, one dose and 4 samples | 57, 3.5, 0.055, 0.00052 | 8.8, 1.1, 0.021, 0.0002 | 2 | 2 | 44.0% |
<!-- geometry:end -->

## Evidence at each arm's last point

A nested importance estimate, saturable truth. The evidence is of three different models, each under its own
prior on the coefficients.

<!-- evidence:start -->
| Arm | Data sets | Median effective draws | Bound less evidence, nats | -ln evidence less the process's |
|---|---:|---:|---:|---:|
| Gaussian process | 20 of 20 | 199 | 0.023 | reference |
| Cubic spline | 20 of 20 | 199 | 0.024 | -1.17 |
| Network | 3 of 3 | 5.19 | -1.5 | +3.03 |
<!-- evidence:end -->

## Natural steps and cost

<!-- updates:start -->
A search that never came within the gap counts every evaluation it used. 20 of 20 data sets: natural steps came within the gap of the better end in a median of 20 evaluations, L-BFGS in 426; not reached in 0 and 20.

| Features | Subjects | Records | Draws | Seconds, one thread | Evaluations | Seconds each |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 20 | 240 | 12 | 2.29 | 24 | 0.095 |
| 8 | 20 | 240 | 20 | 6.04 | 25 | 0.24 |
| 16 | 20 | 240 | 36 | refused |  |  |
| 32 | 20 | 240 | 68 | refused |  |  |
| 8 | 100 | 400 | 20 | 28.6 | 26 | 1.1 |
| 8 | 100 | 1200 | 20 | 27.3 | 22 | 1.2 |

16 features: validation error: the global field's prior: the kernel matrix of 16 inducing points has no usable factor (numerical failure: matrix is not numerically positive definite). No jitter is added; space the points further apart, shorten the length scale or declare a rougher kernel.

32 features: validation error: the global field's prior: the kernel matrix of 32 inducing points has no usable factor (numerical failure: matrix is not numerically positive definite). No jitter is added; space the points further apart, shorten the length scale or declare a rougher kernel.
<!-- updates:end -->

## Reproduce

```sh
just gp-flow-geometry-smoke
just on-demand gp-flow-geometry
```

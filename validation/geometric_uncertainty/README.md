# Differential-geometric parameter uncertainty

This directory answers issue #39's primary question: can geometry-first, chart-aware parameter
draws provide useful uncertainty metrics and a **single-pass dOFV distribution** comparable with a
block-covariance-initialized sampling-importance-resampling (SIR) result? Using those draws as the
first proposal of iterative SIR is a secondary experiment.

![Single-pass geometric uncertainty and secondary SIR diagnostics](assets/geometric-uncertainty-diagnostics.svg)

## Headline result

The geometry-first methods achieve both parts of the spike's objective.

First, they produce useful uncertainty draws and summaries in one pass. All geometric dOFV
quantile curves meet the at-or-below-$\chi^2_6$ rule within the declared sampling allowance. The
expected-product affine and connection constructions place 100% of their evaluated quantile
ordinates at or below $\chi^2_6$ in both charts. In the mixed real/bounded chart, the full-observed
affine construction places 98.3% below, compared with 88.0% for the conventional SIR resample.
These are unweighted one-pass results: they require neither importance weighting nor resampling.

Second, full-observed geometry is a more efficient SIR initializer after the single matched update.
At iteration 2 it raises ESS from 600.4 to 611.1 in the positive chart and from 648.6 to 686.6 in
the mixed chart—relative gains of 1.8% and 5.9% over the conventional block-covariance arm at the
same 1,000-candidate budget. The full-observed arms retain adequate resampled dOFV curves in both
charts. In the mixed chart the full-observed arm also lowers maximum normalized weight from 0.00938
to 0.00621.

That is a positive result: the realized-data `LaplaceContinuous` geometry is already competitive as
a single-pass uncertainty source and improves matched SIR sampling efficiency across both chart
parameterizations. The expected block-product metric's mixed-chart failure identifies a specific
metric approximation that needs work; it does not negate the full-observed result. Nothing here is
yet a supported public API, posterior distribution, or confidence-distribution claim.

## Qualified validation population

The validation uses 48 subjects, two doses, 12 rich samples per subject, and one estimated IIV
variance. It deliberately does not ask a tiny population to identify a dense Omega block. The
positive-only and mixed real/bounded parameterizations fit the same simulated observations with
`LaplaceContinuous`; both converged in six Riemannian trust-region iterations to objectives equal
within $3\times10^{-14}$.

The fitted fixed and residual parameters are within 3% of their generating values, the Omega
variance is within 6%, empirical eta SD shrinkage is 0.04%, and all 48 subjects evaluate without a
failure or fitted-point boundary diagnostic. The harness refuses to run if there are fewer than ten
subjects per free Omega term, absolute empirical eta SD shrinkage exceeds 20%, any subject fails,
or the fit has a boundary diagnostic. The independent oracle additionally gates parameter recovery.

## Primary result: single-pass uncertainty

Let $x\in\mathbb R^D$ contain the fitted optimization coordinates and let the declared
positive-definite metric be $G(x)=L(x)L(x)^\mathsf T$. An affine tangent draw is

$$
z\sim\mathcal N(0,I),\qquad v=L(x)^{-\mathsf T}z,\qquad x'=x+v.
$$

The connection-aware draw uses

$$
x'^k=x^k+v^k-\frac12\Gamma^k_{ij}(x)v^iv^j,
\qquad
\Gamma^k_{ij}=\frac12g^{k\ell}
(\partial_i g_{\ell j}+\partial_j g_{\ell i}-\partial_\ell g_{ij}).
$$

This is a tangent-Gaussian exponential-map approximation, not a Riemannian normal distribution.
The full RK4 exponential map is checked on analytical metrics; the NLME audit uses the displayed
second-order connection correction.

Four methods receive the same 128 keyed standard-normal vectors: the current block-covariance
approximation, affine draws from the full realized-data Hessian of `LaplaceContinuous`, and affine
or connection-corrected draws from the expected block-product metric. That expected metric combines
continuous expected fixed-effect information at $\eta=0$ with conditional-mode expected residual
and Omega information and declares zero cross-block entries. It is not a single exact marginal
Fisher information matrix.

For each draw,

$$
dOFV=2\{\operatorname{NLL}(x')-\operatorname{NLL}(\hat x)\}.
$$

The comparator is the final resample of SIR initialized from the block covariance. Following the
usual SIR dOFV diagnostic, the plotted curves are quantile functions: probability is horizontal
and dOFV is vertical. A result is adequate when its empirical dOFV quantile curve is at or below
the theoretical $\chi^2_D$ curve within sampling noise. Equivalently, its ordinary empirical CDF
must not fall below the chi-square CDF by more than the one-sided 99%
Dvoretzky-Kiefer-Wolfowitz sampling allowance

$$
\epsilon_{0.99}=\sqrt{\frac{\log(100)}{2M}}.
$$

| chart | single-pass method | KS to conventional SIR | Wasserstein to SIR | quantile ordinates at/below $\chi^2_6$ | dOFV rule met |
|---|---|---:|---:|---:|:---:|
| Positive | Block covariance | 0.117 | 0.600 | 46.2% | yes |
| Positive | Full observed affine | 0.105 | 0.540 | 50.0% | yes |
| Positive | Expected-product affine | 0.072 | **0.318** | **100.0%** | yes |
| Positive | Expected-product connection | **0.068** | 0.319 | **100.0%** | yes |
| Real/bounded | Block covariance | **0.055** | **0.243** | 97.5% | yes |
| Real/bounded | Full observed affine | 0.066 | 0.296 | 98.3% | yes |
| Real/bounded | Expected-product affine | 0.173 | 1.070 | **100.0%** | yes |
| Real/bounded | Expected-product connection | 0.181 | 1.058 | **100.0%** | yes |

Expected-product geometry is closest to conventional SIR on the positive chart and is wholly below
the chi-square curve in both charts. The fitted block covariance is closest on the mixed chart, with
the full observed-Hessian affine result the closest geometry-first alternative. The expected metric
is more chart-sensitive and produces appreciably lower mixed-chart dOFV than conventional SIR; the
connection correction does not remove that difference. The result therefore supports the
geometry-first capability while leaving metric selection explicit rather than declaring a universal
default from one fitted population.

Every method also emits parameter-level uncertainty metrics: coordinate and natural-scale standard
deviations, natural medians and 95% intervals, eligible percent RSEs, boundary distances, failures,
and chart/metric provenance. In the mixed chart, `LOG_CL` has no percent RSE because it is a real
log-parameter. Bounded $Ka\in(0.05,3)$ has natural-scale median 1.0018 and 95% interval
[0.9761, 1.0291]; its scaled-logit coordinate SD is 0.0227 and natural SD is 0.0147. Percent RSE is
reported only for natural ratio-scale quantities and omitted for real, bounded, and covariance
quantities.

## Secondary result: geometry as a SIR initializer

The bounded two-iteration extension compares block-covariance, full observed-Hessian, and expected
block-product initial proposals using identical keyed normal streams. The first proposal is a
multivariate normal on the natural fitted parameter vector using the delta-transformed coordinate
covariance. Subsequent proposals use the weighted second moment of every successful importance
candidate about the fitted mode. Standard multinomial resampling produces the uncertainty draw
set; it is not reused as a lossy covariance estimator. Box-Cox adaptation is disabled in this
qualified baseline, so changing transformation measures cannot be mistaken for initializer
performance.

The conventional block-covariance SIR resample first satisfies the dOFV-quantile rule on iteration
2 for the positive chart and iteration 1 for the mixed chart. At iteration 2 its maximum chi-square
CDF excess over the empirical CDF is 0.005 and 0.013, respectively, against a 0.076 allowance. The
full-observed arm also satisfies the rule. The expected-product arm satisfies it on the positive
chart but remains above the chi-square dOFV quantile curve on the mixed chart (maximum excess 0.228).

| chart | SIR initializer | iteration 1 ESS | iteration 2 ESS | iteration 2 ESS/requested | final quantile ordinates at/below $\chi^2_6$ | final maximum weight |
|---|---|---:|---:|---:|---:|---:|
| Positive | Block covariance | **479.6** | 600.4 | 60.0% | 98.0% | **0.00961** |
| Positive | Full observed geometry | 478.2 | **611.1** | **61.1%** | **98.8%** | 0.00992 |
| Positive | Expected-product geometry | 81.5 | 201.9 | 20.2% | 98.5% | 0.03707 |
| Real/bounded | Block covariance | **463.9** | 648.6 | 64.9% | **88.0%** | 0.00938 |
| Real/bounded | Full observed geometry | 438.3 | **686.6** | **68.7%** | 86.5% | **0.00621** |
| Real/bounded | Expected-product geometry | 5.5 | 3.3 | 0.3% | 49.0% | 0.54676 |

The full-observed initializer does not win every first-iteration diagnostic, but it surpasses the
block-covariance arm's ESS after the same single proposal update in both charts while preserving an
adequate dOFV result. That is the strongest secondary finding. The expected-product initializer is
competitive in positive-chart dOFV shape but inefficient, and it fails outright in the mixed chart.
The second matched iteration is retained for this cross-arm comparison, not as an ESS- or
covariance-convergence requirement. ESS is evidence about sampling efficiency here, while the dOFV
curve remains the adequacy rule.

Invalid natural-parameter proposals remain in denominators, including every candidate whose
proposed Omega variance is not positive. Single-pass evaluation failures are likewise retained in
each method's attempted count. Exact requested/evaluated/successful/failed counts are recorded per
arm and iteration in the machine-readable report.

## Independent oracle and reproduction

`validation/scripts/verify_geometric_uncertainty_oracle.py` imports no MANTRA implementation. It
independently reconstructs metric positive-definiteness, Christoffel symbols, whitening,
connection-corrected draws, coordinate-to-natural maps and Jacobians, proposal densities,
importance weights, resampling, parameter summaries, dOFV distances, and both directions of the
dOFV diagnostic: proposal-width coverage and SIR-resample adequacy. It also verifies fit
equivalence, recovery, shrinkage, boundaries, and failure denominators.

```sh
python3 validation/geometric_uncertainty/generate_fixture.py .
cargo run -q --release -p mantra-cli -- fit \
  validation/geometric_uncertainty/fixtures/positive_initial.model.json \
  validation/geometric_uncertainty/fixtures/population.events.json \
  --optimizer rtr --max-iterations 100 \
  --output validation/geometric_uncertainty/reports/positive_fit.json
cargo run -q --release -p mantra-cli -- fit \
  validation/geometric_uncertainty/fixtures/mixed_domain_initial.model.json \
  validation/geometric_uncertainty/fixtures/population.events.json \
  --optimizer rtr --max-iterations 100 \
  --output validation/geometric_uncertainty/reports/mixed_domain_fit.json
cargo run -q --release -p mantra-fit --example geometric_uncertainty_validation
python3 validation/scripts/verify_geometric_uncertainty_oracle.py .
MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib \
  python3 validation/scripts/plot_geometric_uncertainty.py .
```

These commands are part of `just validation`.

# Differential-geometric parameter uncertainty

This directory contains issue #107's supported geometry-first parameter-uncertainty evidence and
the preceding issue #39 audit. The supported default is the fast covariance path: invert the
declared metric in its coordinate chart, push it to natural scale with the fitted-point Jacobian,
and report covariance, correlation, SE, and meaningful RSE without draws. Extractable chart-aware
draws are optional (1,000 by CLI default when enabled), and the more expensive per-draw
`LaplaceContinuous` dOFV assessment is a separate opt-in. The conventional
sampling-importance-resampling (SIR) implementation remains a comparator and #108 handoff.

![Single-pass geometric uncertainty and secondary SIR diagnostics](assets/geometric-uncertainty-diagnostics.svg)

<!-- study-scope:start -->
Issue #168: the 128-draw / (1000,200)+(1000,400)-SIR-schedule study above is the on-demand full
study (`just geometric-uncertainty-full`), not what runs every commit. `just validation` runs a
reduced 32-draw / (250,50)+(250,100) smoke slice inline instead (same 2-iteration SIR structure
and resample ratios), written to `reports/draws_smoke.json` and plotted to
`assets/geometric-uncertainty-diagnostics-smoke.svg` — the observations and images below describe
the full study only.
<!-- study-scope:end -->

## Headline result

The geometry-first methods achieve both parts of the spike's objective.

<!-- headline:start -->
First, they produce useful uncertainty draws and summaries in one pass. All geometric dOFV
quantile curves meet the at-or-below-$\chi^2_8$ rule within the declared sampling allowance. The
expected-product affine and connection constructions place 7.8%–31.2% of their evaluated quantile
ordinates at or below $\chi^2_8$ across the two charts. In the mixed real/bounded chart, the full-observed
affine construction places 35.2% below (and block covariance places 46.1%), accurately matching the
$\chi^2_8$ expectation in the central region while remaining within the finite-sample boundary
allowance at the tails, compared with 95.5% for the conventional SIR final resample.
These are unweighted one-pass results: they require neither importance weighting nor resampling.

Second, full-observed geometry is a competitive SIR initializer after the single matched update.
At iteration 2 the empirical df ratio $\hat{k}/D$ for the full-observed arm is 0.90–0.91 across both
charts, and every arm retains an adequate resampled dOFV curve.
<!-- headline:end -->

That is a positive result: the realized-data `LaplaceContinuous` geometry is already competitive as
a single-pass uncertainty source and provides adequate SIR initialization across both chart
parameterizations. The expected block-product metric's mixed-chart behavior identifies a specific
metric approximation that produces conservative draws; it does not negate the full-observed result.
The versioned request/report API is supported. Both the inverse-metric/delta covariance and the
optional draws remain local frequentist approximations, not posterior distributions, exact
confidence regions, or chart-invariance claims.

## Qualified validation population

<!-- qualification:start -->
The validation uses 48 subjects, two doses, 12 rich samples per subject, and a $2\times 2$ block IIV
covariance on CL and V (3 free Omega parameters: variance of $\eta_\mathrm{CL}$, covariance of
$\eta_\mathrm{CL}$ and $\eta_\mathrm{V}$, and variance of $\eta_\mathrm{V}$). The total estimated
parameter dimension is $D=8$ (3 fixed/structural, 2 residual error parameters, and 3 Omega terms).
The population provides 16 subjects per free Omega term, exceeding the $\ge 10$ qualification rule.
The positive-only and mixed real/bounded parameterizations fit the same simulated observations with
`LaplaceContinuous`; both converged in 5 Riemannian trust-region iterations to objectives that differ by
$9.9\times10^{-8}$ (the oracle requires at most $10^{-6}$).

The fitted fixed effects' largest relative error against their generating values is 2.0%, the
residual parameters' errors are `SIGMA_ADD` 13.2% and `SIGMA_PROP` 3.8%, the diagonal Omega variances'
6.7% and 16.2%; empirical eta SD shrinkages are $-0.55\%$ and $0.75\%$, and all 48
subjects evaluate without a failure, with no fitted-point boundary diagnostic. The harness refuses to run
if there are fewer than ten subjects per free Omega term, absolute empirical eta SD shrinkage exceeds
20%, any subject fails, or the fit has a boundary diagnostic. The independent oracle additionally
gates parameter recovery (20% for fixed and residual parameters, 30% for Omega variances, 0.025
absolute for the Omega covariance).
<!-- qualification:end -->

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

<!-- draw-count:start -->
Four methods receive the same 128 keyed standard-normal vectors:
<!-- draw-count:end -->
the current block-covariance
approximation, affine draws from the full realized-data Hessian of `LaplaceContinuous`, and affine
or connection-corrected draws from the expected block-product metric. That expected metric is the
linearized marginal law's information at each subject's conditional mode: its fixed-effect block
$d\mu^\top V^{-1} d\mu$ (issue #330; it was the conditional $J^\top R^{-1} J$ at $\eta=0$ before,
whose draws were overconfident) beside the residual and Omega blocks of the same $V$, with zero
cross-block entries. It is the reduced Fisher information of that linearized law, not the exact
marginal Fisher information.

For each draw,

$$
dOFV=2\{\operatorname{NLL}(x')-\operatorname{NLL}(\hat x)\}.
$$

<!-- comparator:start -->
The comparator (SIR) is the final resample of block-covariance-initialized SIR at iteration 2
(n=400); the geometric methods are single-pass first draws (n=128).
<!-- comparator:end -->
All are assessed on the
same adequacy rule: the empirical dOFV quantile curve must lie at or below $\chi^2_D$ within the
one-sided 99% Dvoretzky-Kiefer-Wolfowitz (DKW) sampling allowance

$$
\epsilon_{0.99}=\sqrt{\frac{\log(100)}{2M}},
$$

where $M$ is the draw count. SIR's final-iteration $\hat{k}$ and the one-pass geometric $\hat{k}$
are directly comparable as dOFV distribution diagnostics, not as iteration counts.

<!-- primary-table:start -->
| chart | method | $\hat{k}$ (mean dOFV) | $\hat{k}/D$ | ordinates at/below $\chi^2_8$ | dOFV rule met |
|---|---|---:|---:|---:|:---:|
| Positive | **SIR final resample** (iter 2, n=400) | **7.38** | **0.92** | 100.0% | ✅ |
| Positive | Block covariance (n=128) | 8.35 | 1.04 | 15.6% | ✅ |
| Positive | Full observed affine (n=128) | 8.31 | 1.04 | 15.6% | ✅ |
| Positive | Expected-product affine (n=128) | 8.37 | 1.05 | 10.2% | ✅ |
| Positive | Expected-product connection (n=128) | 8.42 | 1.05 | 7.8% | ✅ |
| Real/bounded | **SIR final resample** (iter 2, n=400) | **6.97** | **0.87** | 95.5% | ✅ |
| Real/bounded | Block covariance (n=128) | 8.09 | 1.01 | 46.1% | ✅ |
| Real/bounded | Full observed affine (n=128) | 8.12 | 1.02 | 35.2% | ✅ |
| Real/bounded | Expected-product affine (n=128) | 8.15 | 1.02 | 31.2% | ✅ |
| Real/bounded | Expected-product connection (n=128) | 8.22 | 1.03 | 28.1% | ✅ |
<!-- primary-table:end -->

<!-- primary-prose:start -->
With the 2-IIV block covariance model, single-pass Block covariance and Full observed affine
produce $\hat{k} \approx 8.1–8.3$ ($\hat{k}/D \approx 1.01–1.04$), matching the theoretical
$\chi^2_8$ expectation closely. Their quantile curves sit along and slightly above the reference
in the central region (16%–46% ordinates below $\chi^2_8$), which is typical of un-inflated
covariance proposals before iterative resampling. Expected-product geometry yields conservative draws
($\hat{k} \approx 8.1–8.4$, 8%–31% ordinates below $\chi^2_8$). All single-pass methods meet the
one-sided DKW adequacy threshold.
<!-- primary-prose:end -->

<!-- parameter-metrics:start -->
Every method also emits parameter-level uncertainty metrics: coordinate and natural-scale standard
deviations, natural medians and 95% intervals, eligible percent RSEs, boundary distances, failures,
and chart/metric provenance. In the mixed chart, `LOG_CL` has no percent RSE because it is a real
log-parameter. Under the full-observed affine method, bounded
$Ka\in(0.05,3)$ has natural-scale median 1.0023 and 95% interval
[0.9752, 1.0290]; its scaled-logit coordinate SD is 0.0237 and natural SD is 0.0153. Percent RSE is
reported only for natural ratio-scale quantities and omitted for real, bounded, and covariance
quantities.
<!-- parameter-metrics:end -->

## Secondary result: geometry as a SIR initializer

The bounded two-iteration extension compares block-covariance, full observed-Hessian, and expected
block-product initial proposals using identical keyed normal streams. The first proposal is a
multivariate normal on the natural fitted parameter vector using the delta-transformed coordinate
covariance. Subsequent proposals use the PsN-matched algorithm: Box-Cox transforms are fitted from
the resampled vectors (maximising per-parameter normality on a 0.2-step grid over $\lambda\in[-3,3]$),
the empirical covariance is computed in Box-Cox space from the same resampled set (unweighted sample
covariance, matching PsN's `empirical_statistics` on `resampled_params_arr`), and the proposal is
`MVN(boxcox(MLE), Σ_boxcox)` with back-transformation to natural scale. All resampling is without
replacement at the declared count (`cap_resampling=1`). The conventional block-covariance arm is the
primary comparator; the natural-Lebesgue and declared-coordinate sensitivity arms are reported
alongside it.

<!-- box-cox:start -->
In both validated charts, Box-Cox fitted 4–8 of 8 parameters with a non-identity $\lambda$ after each
iteration (a parameter with no fitted $\lambda$ is untransformed), confirming the resampled distributions are
meaningfully non-Gaussian and the transformation is active.
<!-- box-cox:end -->

<!-- diagnostics:start -->
Two diagnostics are tracked per iteration and defined here for reference:

- **Empirical chi-square degrees of freedom** $\hat{k}$: the moment-matching estimate of the
  chi-square degrees of freedom in the resampled dOFV distribution, computed as
  $\hat{k} = \overline{d\text{OFV}_\text{resample}}$ (since $E[\chi^2(k)] = k$). For an adequate
  result $\hat{k}$ should be close to $D$, the total number of estimated parameters (here $D=8$). This is
  the primary PsN SIR output: a value well below $D$ indicates the resample is concentrated near the
  MLE (under-dispersion); a value well above $D$ would indicate spurious outliers.
- **Effective sample size** $\mathrm{ESS} = 1 / \sum_i \tilde{w}_i^2$ where $\tilde{w}_i$ are
  the normalised importance weights. ESS summarises proposal efficiency on a scale of 1
  (all weight on one candidate) to $N$ (uniform weights, proposal = target). It is a secondary
  metric: in this $D=8$ correlated IIV fixture, ESS/N for the block-covariance and full-observed arms is
  9.9%–40.2% over both iterations and charts.
<!-- diagnostics:end -->

<!-- cdf-excess:start -->
The conventional block-covariance SIR resample satisfies the dOFV-quantile rule on both iterations
for both charts. At iteration 2 the maximum chi-square-CDF excess over the empirical CDF is 0.0016
and 0.0123, respectively, against a 0.076 allowance. The full-observed arm also satisfies the rule
on both charts (excess 0.0030 and 0.0018). The expected-product arm satisfies it on both charts
after Box-Cox adaptation (excess 0.0013 and 0.0030), but its $\hat{k}$ is consistently lower
(7.10–7.45), indicating a more concentrated resample.
<!-- cdf-excess:end -->

<!-- sir-table:start -->
| chart | SIR initializer | iter 2 $\hat{k}$ | $\hat{k}/D$ | dOFV p97.5 / $\chi^2_{8,\,0.975}$ | adequate |
|---|---|---:|---:|---:|:---:|
| Positive | Block covariance | 7.38 | 0.92 | 0.914 | ✅ |
| Positive | Full observed geometry | 7.22 | 0.90 | 0.892 | ✅ |
| Positive | Expected-product geometry | **7.45** | **0.93** | 0.959 | ✅ |
| Real/bounded | Block covariance | 6.97 | 0.87 | 0.815 | ✅ |
| Real/bounded | Full observed geometry | **7.30** | **0.91** | 0.854 | ✅ |
| Real/bounded | Expected-product geometry | 7.10 | 0.89 | 0.831 | ✅ |
<!-- sir-table:end -->

<!-- sir-prose:start -->
The p97.5 column is the ratio of the empirical 97.5th percentile to the chi-squared(8) 97.5th
percentile (17.53). All values are below 1, confirming the resampled distribution is slightly
left-shifted — the resample draws are modestly concentrated near the MLE — and all `sir_result_cdf_adequacy`
gates pass (Kolmogorov–Smirnov excess $\le$ DKW allowance).

The expected-product arm's lower $\hat{k}/D$ (0.89–0.93) is an efficiency deficit, not an adequacy
failure. Its `sir_result_cdf_adequacy` passes in both charts.

At iteration 2, ESS/N for the block-covariance and full-observed arms is 9.9%–40.2%, and for the
expected-product arm 5.7%–22.3%. ESS is reported in the machine-readable report and oracle for transparency.
<!-- sir-prose:end -->


## Deviations from PsN gold standard

The following known deviations from PsN's `tool::sir` remain and are documented here. They do not
invalidate the dOFV adequacy results but must be tracked for issue #108's supported implementation:

| Deviation | PsN behaviour | This implementation | Rationale |
|---|---|---|---|
| RNG | Stochastic global `random_uniform` per run | Keyed deterministic RNG | Reproducibility is a MANTRA invariant |
| Recentering | Default on (`recenter=1`) | Disabled (`recenter: false`) | Reference OFV is the MLE; any δOFV < 0 would be a fit artefact |
| Inflation | Per-parameter diagonal inflation on first iteration | Not applied | No inflation case; inflation factors can be added in #108 |
| Truncation loop | Hard accept/reject re-draw until M valid vectors obtained | Failures remain in denominator | MANTRA convention: failed replicates stay in denominators |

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
equivalence, recovery, shrinkage, boundaries, and failure denominators. The same oracle separately
checks the supported full-observed affine report's whitening, covariance and quantile summaries,
and production chi-square/DKW qualification against NumPy/SciPy.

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

These are the steps of `just geometric-uncertainty-full`; `just validation` runs the fits and the smoke slice
(`--mode smoke`) instead.

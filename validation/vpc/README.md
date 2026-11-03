# Visual predictive checks (issue #87)

`mantra vpc` (`docs/vpc.md`) compares percentiles of the observed records with the same percentiles
of simulations of the fitted model on the same design. This page holds it to an independent oracle.

`validation/scripts/vpc_evidence.py` makes a population of 45 subjects (50, 100 and 200 mg orally,
a body weight between 50 and 109 kg, eleven samples each) by simulating the basic study's truth model
once, and censors every value below 0.05 mg/L. It fits the basic study's initial model to it, simulates
the fitted model 200 times on the design (`mantra simulate --fit`), and again on a reference dataset with
every subject on 100 mg. It runs `mantra vpc` for ten declared checks (`fixtures/requests/`):

- an ordinary VPC;
- the same stratified by weight;
- a prediction-corrected VPC on equal-count bins;
- reference-corrected VPCs without and with the variability correction;
- declared bin edges on time after dose;
- binless: kernel-weighted quantiles (Silverman's bandwidth, and a declared one with prediction
  correction), and additive quantile regression (smoothing chosen by AIC, and a declared one by
  weight stratum).

A NumPy oracle then recomputes every statistic of every bin and compares it within a relative
`1e-9`. The oracle shares no code with the Rust check. It has its own type 7 quantile written out,
its own binning, strata, corrections and censoring. It computes population predictions from the
one-compartment closed form at the fitted estimates, not from the engine.

For the binless checks, the oracle has its own weighted quantile and Gaussian weights. It solves
each quantile regression as the same linear program with scipy's HiGHS, which shares nothing with
MANTRA's solver (`microlp`). A quantile regression's minimum is unique, but its minimizer need not
be. So every fit's minimum (the observed records' and each replicate's) is compared within `1e-7`,
and so is the smoothing parameter AIC chooses. The curves are reported as the largest gap between
the two solvers' minimizers, not failed on it.

A control forms each simulated percentile by pooling every replicate's values into one sample, instead of
taking each replicate's percentile first. The check must not match it: the last column is how far apart
the two are at most, relative to the check's value. The study takes a few seconds and runs in
`just validation` (`just vpc-evidence` alone).

<!-- summary:start -->
|  |  |
|---|---|
| Population | 45 subjects, 473 observations, 22 below 0.05 mg/L |
| Fit | `validation/basic/fixtures/simple_initial.model.json`: CL 4.115, V 19.54, Ka 1.171 (objective -124.3752, converged) |
| Simulations | 200 replicates (seed 87; reference seed 88), 0 failed |
| Statistics compared with the oracle | 6,099 across 10 checks |
| Disagreements beyond a relative 1e-9 | 0 |
| MANTRA revision | `c5c66a7036` |
<!-- summary:end -->

## Each check against the oracle

<!-- checks:start -->
| Check | Kind | Strata | Bins | Records | Censored | Undefined observed percentiles | Statistics compared | Disagreements | Pooled control, largest gap |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `vpc` | `vpc` | all | 11 | 495 | 22 | 1 | 239 | 0 | 10.2% |
| `stratified` | `vpc` | WT < 70, WT >= 70 | 22 | 495 | 22 | 3 | 478 | 0 | 22.5% |
| `pcvpc` | `pcvpc` | all | 6 | 495 | 22 | 1 | 130 | 0 | 6.3% |
| `rcvpc` | `rcvpc` | all | 11 | 495 | 22 | 1 | 239 | 0 | 7.2% |
| `rcvpc_variability` | `rcvpc` | all | 11 | 495 | 22 | 1 | 239 | 0 | 10.1% |
| `edges_tad` | `vpc` | all | 5 | 495 | 22 | 1 | 109 | 0 | 2.7% |
<!-- checks:end -->

## Binless checks against the oracle

<!-- binless:start -->
| Check | Method | Smoothing | Grid points | Compared | Disagreements | Tolerance | Curves: largest gap from the oracle's minimizer |
|---|---|---|---:|---:|---:|---:|---|
| `binless_kernel` | `kernel_quantile` | bandwidth 1.36 h | 49 | 1128 | 0 | 1e-09 | — |
| `binless_kernel_pcvpc` | `kernel_quantile` | bandwidth 1 h | 49 | 1128 | 0 | 1e-09 | — |
| `binless_aqr` | `additive_quantile_regression` | lambda 0.3, 10, 0.3 | 49 | 803 | 0 | 1e-06 | 0.48% (1 defined-or-not) |
| `binless_aqr_stratified` | `additive_quantile_regression` | lambda 0.3, 0.3, 0.3; lambda 0.3, 0.3, 0.3 | 98 | 1606 | 0 | 1e-06 | 5.00% (5 defined-or-not) |
<!-- binless:end -->

The kernel checks agree with the oracle within `1e-9`. A percentile that falls exactly on a value's
share of the cumulative weight (equal weights at a nominal time) is that value; both sides take it so
within `1e-12`. The regression checks reach HiGHS's minimum in every fit. Their curves differ by
under 0.5% across the stratum, and by up to 5% at 24 h, where the minimizer is not unique. There a
fit can sit exactly on the 0.05 mg/L limit in one solver and just above it in the other, which also
decides whether the percentile is defined.

## Categorical and Kaplan-Meier checks

A discrete endpoint is checked by the proportion of each bin's records in each declared category, and
an event-time endpoint by Kaplan-Meier curves (`docs/vpc.md`). `validation/scripts/vpc_discrete_evidence.py`
simulates two designs once from their models as the observed data, and 200 times as each check's
replicates:

- **Counts:** a Poisson count on a one-compartment oral model (`fixtures/counts.events.json`). It is
  checked as the proportion of 0, 1, 2, 3 and 4 or more counts per sample time, and per dose group on
  declared time edges.
- **Event times:** a proportional-hazards Weibull event time (`fixtures/event_times.events.json`), each
  subject followed for 8 h and right-censored there. It is checked as Kaplan-Meier curves read every
  half hour with the follow-up declared as administrative censoring, overall and per dose group.

Each runs against its true model and a misspecified control. For counts, the control has twice the
truth's volume; for event times, a Weibull shape of 1 instead of 1.6.

A pure-Python oracle computes every value again from the event documents and simulation reports alone,
sharing no code with the Rust check. That covers each proportion, the Kaplan-Meier steps (events
counted before censorings at one time), each curve read at each time (undefined beyond its last time),
the type 7 intervals across replicates, the at-risk counts and the denominators. Every value is
compared within a relative `1e-12`.

The study fails if:
- a true model has more than a quarter of its observed values outside the 90% interval;
- a control has less than a quarter outside;
- a request the check must refuse is not refused by name.

It takes a few seconds and runs in `just validation` (`just vpc-evidence` alone).

<!-- discrete_summary:start -->
|  |  |
|---|---|
| Counts | `validation/custom_likelihood/fixtures/one_compartment_poisson.model.json`: 45 subjects, 315 records |
| Event times | `validation/tte/fixtures/weibull_ph_right_censored.model.json`: 60 subjects followed for 8 h, 7 right-censored |
| Simulations | 200 replicates (seed 87) per check |
| Values compared with the oracle | 1,702 across 6 checks |
| Disagreements beyond a relative 1e-12 | 0 |
| Requests refused by name | 5 of 5 |
| MANTRA revision | a working tree based at `07fdc65387` with uncommitted changes to the code |
<!-- discrete_summary:end -->

<!-- discrete_checks:start -->
| Check | Kind | What | Strata | Values compared | Disagreements | Observed outside the 90% interval |
|---|---|---|---|---:|---:|---:|
| `categorical_counts` | categorical | Counts per sample time: 0, 1, 2, 3, 4 or more | all | 219 | 0 | 4 of 35 |
| `categorical_counts_stratified` | categorical | Declared time edges per dose group: 0, 1, 2 or more | DOSEGRP = 25 mg, DOSEGRP = 50 mg, DOSEGRP = 100 mg | 193 | 0 | 2 of 27 |
| `categorical_counts_control` | categorical | The first check on a model with twice the truth's volume | all | 219 | 0 | 12 of 35 |
| `survival` | Kaplan-Meier | Kaplan-Meier, read every half hour to the 8 h follow-up | all | 321 | 0 | 0 of 17 |
| `survival_stratified` | Kaplan-Meier | The same per dose group | DOSEGRP = 1 mg, DOSEGRP = 2 mg | 429 | 0 | 0 of 34 |
| `survival_control` | Kaplan-Meier | The first check on a Weibull shape of 1 (exponential) instead of 1.6 | all | 321 | 0 | 12 of 17 |
<!-- discrete_checks:end -->

<!-- discrete_refusals:start -->
| Request | Refused by name | Message |
|---|---|---|
| a continuous VPC of a count endpoint | yes | Error: endpoint `DV` has a poisson likelihood (discrete): a VPC of quantiles compares a continuous variable, and this endpoint needs a categorical check, `mantra.categorical-vpc-request/v1alpha1` |
| a categorical check of event times | yes | Error: endpoint `T` has a weibull_ph likelihood, which is not discrete: a categorical check compares the categories of a count, binary or ordinal endpoint |
| a Kaplan-Meier check of counts | yes | Error: endpoint `DV` has a poisson likelihood, not one of the time-to-event families a Kaplan-Meier check reads (exponential_tte, exponential, weibull, weibull_ph, gompertz, log_logistic, lognormal) |
| a level the request does not declare | yes | Error: subject c02 source row 14: the value 3 is none of the declared levels; declare every level the endpoint takes |
| a binless categorical check | yes | Error: the categorical VPC request is invalid: binning: a categorical check is binned (edges, equal count or distinct x) |
<!-- discrete_refusals:end -->

<!-- discrete_gallery:start -->
**Counts per sample time: 0, 1, 2, 3, 4 or more** (`categorical_counts`)

![Counts per sample time: 0, 1, 2, 3, 4 or more](assets/categorical_counts.png)

**Declared time edges per dose group: 0, 1, 2 or more** (`categorical_counts_stratified`)

![Declared time edges per dose group: 0, 1, 2 or more](assets/categorical_counts_stratified.png)

**The first check on a model with twice the truth's volume** (`categorical_counts_control`)

![The first check on a model with twice the truth's volume](assets/categorical_counts_control.png)

**Kaplan-Meier, read every half hour to the 8 h follow-up** (`survival`)

![Kaplan-Meier, read every half hour to the 8 h follow-up](assets/survival.png)

**The same per dose group** (`survival_stratified`)

![The same per dose group](assets/survival_stratified.png)

**The first check on a Weibull shape of 1 (exponential) instead of 1.6** (`survival_control`)

![The first check on a Weibull shape of 1 (exponential) instead of 1.6](assets/survival_control.png)
<!-- discrete_gallery:end -->

## Against R (on demand)

`just vpc-r-comparison` remakes the same population, fit and simulation and runs:

- R's `vpc` (`vpc_vpc(..., vpcdb = TRUE)`, quantile type 7) on bin edges at the midpoints between the
  nominal times, uncorrected and prediction-corrected, with the same population predictions;
- `quantreg::rqss(y ~ qss(x, lambda), tau)` on the observed records for every candidate smoothing
  parameter.

`vpc` censors observed records below `lloq` but leaves the simulated values uncensored, where MANTRA
censors both alike. Its simulated percentiles in the 24 h bin differ by that definition, so they are
recorded, not compared. It also drops the limit under prediction correction, so the pcVPC comparison
covers the bins without a censored record.

`rqss` penalizes each slope change with the median's check loss, which is half `lambda` times the
total variation. Its fits at `lambda` are the exact minima at `lambda / 2` of a full-variation
penalty, in all twelve cases checked. MANTRA takes quantreg's convention, so a `lambda` means the same
to `mantra vpc`, `rqss` and tidyvpc. The two then reach the same minimum. Where the minimizer is not
unique, MANTRA's simplex vertex can interpolate one more record than `rqss`'s interior-point
solution. AIC counts interpolated records, so it differs in those fits, and so can the smoothing
parameter it chooses. A declared `lambda` is reproducible across tools; an AIC choice need not be.

<!-- r_comparison:start -->
| Comparison | Bins compared | Statistics | Largest relative gap | Disagreements |
|---|---:|---:|---:|---:|
| `vpc` against `vpc` 1.2.4 | 11 of 11 | 123 | 4.5e-15 | 0 |
| `pcvpc` against `vpc` 1.2.4 | 10 of 11 | 120 | 4.2e-15 | 0 |

| `quantreg::rqss` |  |
|---|---|
| Fits (3 percentiles x 7 smoothing parameters) | 21 |
| `rqss` above the exact minimum (HiGHS), largest relative | 6.0e-10 |
| MANTRA's minimum against `rqss`'s, largest relative gap | 1.4e-11 |
| AIC equal (within 1e-6) | 19 of 21 |
| Smoothing parameter AIC chooses (MANTRA / `rqss`) | 5th: 0.3 / 0.3, 50th: 10 / 1, 95th: 0.3 / 0.3 |
| quantreg | 6.1 |
| Run at | `c5c66a7036` |
<!-- r_comparison:end -->

## Figures

Drawn by `mantra plot vpc` from the summaries above, rendered by `mantra plot render`.

<!-- gallery:start -->
**VPC · DV** (`vpc`: `mantra plot vpc` of `vpc` --points)

![VPC · DV](assets/vpc.png)

**VPC · DV** (`stratified_panels`: `mantra plot vpc` of `stratified` --points)

![VPC · DV](assets/stratified_panels.png)

**VPC · DV** (`stratified_overlay`: `mantra plot vpc` of `stratified` --overlay)

![VPC · DV](assets/stratified_overlay.png)

**Prediction-corrected VPC · DV** (`pcvpc`: `mantra plot vpc` of `pcvpc` --points)

![Prediction-corrected VPC · DV](assets/pcvpc.png)

**Reference-corrected VPC · DV** (`rcvpc`: `mantra plot vpc` of `rcvpc_variability` --points)

![Reference-corrected VPC · DV](assets/rcvpc.png)

**Censored fraction · DV** (`censored_fraction`: `mantra plot vpc` of `vpc` --censored-fraction)

![Censored fraction · DV](assets/censored_fraction.png)

**VPC · DV** (`binless_kernel`: `mantra plot vpc` of `binless_kernel` --points)

![VPC · DV](assets/binless_kernel.png)

**VPC · DV** (`binless_aqr`: `mantra plot vpc` of `binless_aqr` --points)

![VPC · DV](assets/binless_aqr.png)

**VPC · DV** (`binless_aqr_stratified`: `mantra plot vpc` of `binless_aqr_stratified` --overlay)

![VPC · DV](assets/binless_aqr_stratified.png)

**Censored fraction · DV** (`binless_censored_fraction`: `mantra plot vpc` of `binless_kernel` --censored-fraction)

![Censored fraction · DV](assets/binless_censored_fraction.png)
<!-- gallery:end -->

<!-- evidence-tier: full -->

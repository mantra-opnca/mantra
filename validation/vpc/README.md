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
| MANTRA revision | `eae70baead` |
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
- **Counts at scattered times:** the same subjects and doses, each sampled at seven times drawn
  uniformly from 0.25 to 24 h (`fixtures/counts_scattered.events.json`). It is checked binless (no
  bins), by kernel-weighted proportions (Silverman's bandwidth) and by a penalized multinomial logit
  (8 cubic P-spline coefficients, lambda by AIC), overall and per dose group. A binless check of the
  first design's seven nominal times would place most grid points between sample times, where one
  time's chance deviation repeats over several points; scattered times are what a binless check is
  for.
- **Event times:** a proportional-hazards Weibull event time (`fixtures/event_times.events.json`), each
  subject followed for 8 h and right-censored there. It is checked as Kaplan-Meier curves read every
  half hour with the follow-up declared as administrative censoring, overall and per dose group.

Each runs against its true model and a misspecified control. For counts, the control has twice the
truth's volume; for event times, a Weibull shape of 1 instead of 1.6.

A pure-Python oracle computes every value again from the event documents and simulation reports alone,
sharing no code with the Rust check. That covers each proportion, the Kaplan-Meier steps (events
counted before censorings at one time), each curve read at each time (undefined beyond its last time),
the type 7 intervals across replicates, the at-risk counts and the denominators, and the kernel
proportions with their bandwidth and effective numbers of records. Every such value is compared
within a relative `1e-12`.

A penalized logit fit is an optimum, reached here by two optimizers, and is compared within `1e-7`.
The oracle fits it with scipy:
- its own B-spline design matrix (`BSpline.design_matrix`);
- a reference category held at zero with the centred penalty `sum_k ||D (c_k - mean c)||^2` (MANTRA
  eliminates a category from the sum-to-zero constraint instead; both give the same problem, since
  neither the likelihood nor the centred penalty moves with a shift common to every category);
- `trust-exact`, judged by the gradient it reaches.

That covers every candidate's objective, edf and AIC, the chosen lambda, each replicate's objective and
failed fits, and the probabilities and intervals at every grid point.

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
| Counts at scattered times | the same model, 45 subjects, 315 records at times drawn from 0.25 to 24 h |
| Simulations | 200 replicates (seed 87) per check |
| Values compared with the oracle | 6,672 across 11 checks |
| Disagreements beyond a relative 1e-12 (1e-07 for a logit fit) | 0 |
| Requests refused by name | 6 of 6 |
| MANTRA revision | a working tree based at `5dbbb31502` with uncommitted changes to the code |
<!-- discrete_summary:end -->

<!-- discrete_checks:start -->
| Check | Kind | What | Strata | Values compared | Disagreements | Observed outside the 90% interval |
|---|---|---|---|---:|---:|---:|
| `categorical_counts` | categorical | Counts per sample time: 0, 1, 2, 3, 4 or more | all | 219 | 0 | 4 of 35 |
| `categorical_counts_stratified` | categorical | Declared time edges per dose group: 0, 1, 2 or more | DOSEGRP = 25 mg, DOSEGRP = 50 mg, DOSEGRP = 100 mg | 193 | 0 | 2 of 27 |
| `categorical_counts_control` | categorical | The first check on a model with twice the truth's volume | all | 219 | 0 | 12 of 35 |
| `categorical_counts_kernel` | categorical | Binless: kernel proportions, Silverman's bandwidth | all | 681 | 0 | 14 of 125 |
| `categorical_counts_kernel_control` | categorical | The kernel check on the misspecified model | all | 681 | 0 | 71 of 125 |
| `categorical_counts_logit` | categorical | Binless: penalized multinomial logit, 8 cubic P-spline coefficients, lambda by AIC | all | 872 | 0 | 15 of 125 |
| `categorical_counts_logit_stratified` | categorical | The logit per dose group: 0, 1, 2 or more | DOSEGRP = 25 mg, DOSEGRP = 50 mg, DOSEGRP = 100 mg | 1,864 | 0 | 9 of 225 |
| `categorical_counts_logit_control` | categorical | The logit check on the misspecified model | all | 872 | 0 | 67 of 125 |
| `survival` | Kaplan-Meier | Kaplan-Meier, read every half hour to the 8 h follow-up | all | 321 | 0 | 0 of 17 |
| `survival_stratified` | Kaplan-Meier | The same per dose group | DOSEGRP = 1 mg, DOSEGRP = 2 mg | 429 | 0 | 0 of 34 |
| `survival_control` | Kaplan-Meier | The first check on a Weibull shape of 1 (exponential) instead of 1.6 | all | 321 | 0 | 12 of 17 |
<!-- discrete_checks:end -->

The binless checks' smoothing, as each chose it on the observed records and used it for every
replicate:

<!-- discrete_smoothing:start -->
| Check | Stratum | Method | Records | Setting | AIC (edf) per candidate lambda | Failed replicate fits |
|---|---|---|---:|---|---|---:|
| `categorical_counts_kernel` | all | kernel proportion | 315 | bandwidth 1.97 h (Silverman) |  | 0 |
| `categorical_counts_kernel_control` | all | kernel proportion | 315 | bandwidth 1.97 h (Silverman) |  | 0 |
| `categorical_counts_logit` | all | penalized multinomial logit | 315 | 8 coefficients, lambda 0.01 | 0.01: 541.55 (18.1); 0.1: 544.81 (14.7); 1: 543.33 (11.4); 10: 544.52 (9.1); 100: 545.43 (8.2) | 0 |
| `categorical_counts_logit_stratified` | DOSEGRP = 25 mg | penalized multinomial logit | 105 | 8 coefficients, lambda 100 | 0.01: 107.22 (9.0); 0.1: 106.82 (7.3); 1: 107.00 (5.6); 10: 106.64 (4.4); 100: 106.47 (4.0) | 0 |
| `categorical_counts_logit_stratified` | DOSEGRP = 50 mg | penalized multinomial logit | 105 | 8 coefficients, lambda 0.1 | 0.01: 143.53 (9.3); 0.1: 141.98 (7.4); 1: 142.55 (5.7); 10: 142.90 (4.4); 100: 142.69 (4.1) | 0 |
| `categorical_counts_logit_stratified` | DOSEGRP = 100 mg | penalized multinomial logit | 105 | 8 coefficients, lambda 100 | 0.01: 141.06 (9.7); 0.1: 142.30 (7.9); 1: 140.90 (5.8); 10: 139.86 (4.4); 100: 139.68 (4.1) | 0 |
| `categorical_counts_logit_control` | all | penalized multinomial logit | 315 | 8 coefficients, lambda 0.01 | 0.01: 541.55 (18.1); 0.1: 544.81 (14.7); 1: 543.33 (11.4); 10: 544.52 (9.1); 100: 545.43 (8.2) | 0 |
<!-- discrete_smoothing:end -->

<!-- discrete_refusals:start -->
| Request | Refused by name | Message |
|---|---|---|
| a continuous VPC of a count endpoint | yes | Error: endpoint `DV` has a poisson likelihood (discrete): a VPC of quantiles compares a continuous variable, and this endpoint needs a categorical check, `mantra.categorical-vpc-request/v1alpha1` |
| a categorical check of event times | yes | Error: endpoint `T` has a weibull_ph likelihood, which is not discrete: a categorical check compares the categories of a count, binary or ordinal endpoint |
| a Kaplan-Meier check of counts | yes | Error: endpoint `DV` has a poisson likelihood, not one of the time-to-event families a Kaplan-Meier check reads (exponential_tte, exponential, weibull, weibull_ph, gompertz, log_logistic, lognormal) |
| a level the request does not declare | yes | Error: subject c02 source row 14: the value 3 is none of the declared levels; declare every level the endpoint takes |
| a quantile smoother in a categorical check | yes | Error: refusal_binless.json is not a categorical VPC request (`schema_version` mantra.categorical-vpc-request/v1alpha1): unknown variant `kernel_quantile`, expected `kernel_proportion` or `penalized_multinomial_logit` |
| a P-spline of three coefficients | yes | Error: the categorical VPC request is invalid: binning.method.coefficients: a cubic P-spline needs at least four |
<!-- discrete_refusals:end -->

<!-- discrete_gallery:start -->
**Counts per sample time: 0, 1, 2, 3, 4 or more** (`categorical_counts`)

![Counts per sample time: 0, 1, 2, 3, 4 or more](assets/categorical_counts.png)

**Declared time edges per dose group: 0, 1, 2 or more** (`categorical_counts_stratified`)

![Declared time edges per dose group: 0, 1, 2 or more](assets/categorical_counts_stratified.png)

**The first check on a model with twice the truth's volume** (`categorical_counts_control`)

![The first check on a model with twice the truth's volume](assets/categorical_counts_control.png)

**Binless: kernel proportions, Silverman's bandwidth** (`categorical_counts_kernel`)

![Binless: kernel proportions, Silverman's bandwidth](assets/categorical_counts_kernel.png)

**The kernel check on the misspecified model** (`categorical_counts_kernel_control`)

![The kernel check on the misspecified model](assets/categorical_counts_kernel_control.png)

**Binless: penalized multinomial logit, 8 cubic P-spline coefficients, lambda by AIC** (`categorical_counts_logit`)

![Binless: penalized multinomial logit, 8 cubic P-spline coefficients, lambda by AIC](assets/categorical_counts_logit.png)

**The logit per dose group: 0, 1, 2 or more** (`categorical_counts_logit_stratified`)

![The logit per dose group: 0, 1, 2 or more](assets/categorical_counts_logit_stratified.png)

**The logit check on the misspecified model** (`categorical_counts_logit_control`)

![The logit check on the misspecified model](assets/categorical_counts_logit_control.png)

**Kaplan-Meier, read every half hour to the 8 h follow-up** (`survival`)

![Kaplan-Meier, read every half hour to the 8 h follow-up](assets/survival.png)

**The same per dose group** (`survival_stratified`)

![The same per dose group](assets/survival_stratified.png)

**The first check on a Weibull shape of 1 (exponential) instead of 1.6** (`survival_control`)

![The first check on a Weibull shape of 1 (exponential) instead of 1.6](assets/survival_control.png)
<!-- discrete_gallery:end -->

## Against mgcv (on demand)

With two categories the binless check's penalized multinomial logit is an ordinary logistic P-spline:
its log-odds carries the penalty `(lambda / 4) ||D f||^2`, which is `mgcv::gam`'s objective at
`sp = lambda / 2` with the penalty left unscaled (`gam.control(scalePenalty = FALSE)`).
`validation/scripts/vpc_mgcv_comparison.py` (`just vpc-mgcv-comparison`) reads the counts at scattered
times as "no count" against "one or more". For four smoothing parameters it fits the observed records
and 20 replicates with `mantra vpc` and with `gam(y ~ s(x, bs = "ps", k = 8, m = c(2, 2)),
family = binomial)` on MANTRA's knots. It compares the observed fit's penalized objective, its edf and
its probability at every grid point, and every replicate's objective, and fails beyond `1e-6`.

<!-- mgcv_comparison:start -->
| lambda | mgcv sp | Objective (MANTRA) | Objective difference | edf (MANTRA) | edf difference | Largest probability difference | Largest replicate objective difference |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.1 | 0.05 | 142.1945563735 | -4.0e-13 | 5.298431 | 5.3e-15 | 9.2e-16 | 3.8e-15 |
| 1 | 0.5 | 142.6550871872 | -5.7e-13 | 3.950246 | 8.1e-09 | 3.1e-09 | 3.0e-15 |
| 10 | 5 | 142.8775041655 | 0.0e+00 | 2.797953 | 8.4e-10 | 2.7e-10 | 4.2e-15 |
| 100 | 50 | 143.0414849622 | 4.8e-13 | 2.147314 | 2.0e-11 | 2.5e-11 | 4.3e-15 |
mgcv 1.9.4; 315 records, 8 coefficients, 25 grid points, 20 replicates (seed 187); MANTRA revision a working tree based at `5dbbb31502` with uncommitted changes to the code.
<!-- mgcv_comparison:end -->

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

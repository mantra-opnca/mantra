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

Three more checks declare a record selection, on a repeated-dose population of their own (see
"Declared record selection" below). Two more check an occasion-level plan on that
population, uncorrected and prediction-corrected by a declared reference (see "Other latent structures"
below). Categorical, Kaplan-Meier and derived-metric checks (a change from
baseline, responders, competing events, scalars over subjects) and the checks of hidden-Markov states and
of chain and mixture references have sections of their own below.

A NumPy oracle then recomputes every statistic of every bin and compares it within a relative
`1e-9`. The oracle shares no code with the Rust check. It has its own type 7 quantile written out,
its own binning, strata, corrections, censoring and record selection. It computes population
predictions from the one-compartment closed form at the fitted estimates, summed over the doses given
by the record's time, not from the engine.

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
| Repeated-dose population (selection checks) | 36 subjects in studies S1, S2, S3, 100 mg at 0, 24, 48 h, 7 samples after each dose; 714 observations, 42 censored; fit CL 3.806, V 19, Ka 1.346 (converged); simulated with seed 89, 0 failed |
| Statistics compared with the oracle | 7,847 across 15 checks |
| Disagreements beyond a relative 1e-9 | 0 |
| MANTRA revision | `73ecdf75db` |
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
| `selected_last_dose` | `vpc` | all | 5 | 144 | 0 | 0 | 109 | 0 | 12.3% |
| `selected_first_dose_pcvpc` | `pcvpc` | all | 5 | 210 | 10 | 1 | 109 | 0 | 8.5% |
| `occasion_uncorrected` | `vpc` | all | 21 | 756 | 42 | 3 | 477 | 0 | 31.0% |
| `occasion_pcvpc` | `pcvpc` | all | 21 | 756 | 42 | 3 | 477 | 0 | 31.0% |
<!-- checks:end -->

## Binless checks against the oracle

<!-- binless:start -->
| Check | Method | Smoothing | Grid points | Compared | Disagreements | Tolerance | Curves: largest gap from the oracle's minimizer |
|---|---|---|---:|---:|---:|---:|---|
| `binless_kernel` | `kernel_quantile` | bandwidth 1.36 h | 49 | 1128 | 0 | 1e-09 | — |
| `binless_kernel_pcvpc` | `kernel_quantile` | bandwidth 1 h | 49 | 1128 | 0 | 1e-09 | — |
| `binless_aqr` | `additive_quantile_regression` | lambda 0.3, 10, 0.3 | 49 | 803 | 0 | 1e-06 | 0.48% (5 defined-or-not) |
| `binless_aqr_stratified` | `additive_quantile_regression` | lambda 0.3, 0.3, 0.3; lambda 0.3, 0.3, 0.3 | 98 | 1606 | 0 | 1e-06 | 5.30% (5 defined-or-not) |
| `selected_binless` | `kernel_quantile` | bandwidth 1.95 h | 25 | 576 | 0 | 1e-09 | — |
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
- **A zero-inflated count:** the mixed-likelihood study's zero-inflated Poisson
  (`validation/mixed_likelihoods/fixtures/`; a point mass at zero mixed with a Poisson, 24 subjects),
  checked as the proportion of 0, 1, 2, 3 and 4 or more counts per sample time (issue #394). A mixture of
  point masses and discrete distributions is a count; a mixture with a continuous component (a point
  mass at zero mixed with a lognormal) is refused by name, naming the component.
- **Event times:** a proportional-hazards Weibull event time (`fixtures/event_times.events.json`), each
  subject followed for 8 h and right-censored there. It is checked as Kaplan-Meier curves read every
  half hour with the follow-up declared as administrative censoring, overall and per dose group.

The counts and event times run against their true model and a misspecified control. For counts, the control has twice the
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
| Values compared with the oracle | 7,950 across 15 checks |
| Disagreements beyond a relative 1e-12 (1e-07 for a logit fit) | 0 |
| Requests refused by name | 12 of 12 |
| MANTRA revision | `73ecdf75db` |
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
| `categorical_counts_selected` | categorical | Declared selection: the 50 and 100 mg groups, samples to 12 h | all | 188 | 0 | 3 of 30 |
| `categorical_counts_kernel_selected` | categorical | Declared selection, binless: the 100 mg group from 1 h after the dose | all | 681 | 0 | 13 of 125 |
| `survival_selected` | Kaplan-Meier | Declared selection: the 2 mg group | all | 221 | 0 | 0 of 17 |
| `categorical_zero_inflated` | categorical | A zero-inflated Poisson (a point mass at zero mixed with a Poisson): 0, 1, 2, 3, 4 or more | all | 188 | 0 | 2 of 30 |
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
| `categorical_counts_kernel_selected` | all | kernel proportion | 102 | bandwidth 2.563 h (Silverman) |  | 0 |
<!-- discrete_smoothing:end -->

<!-- discrete_refusals:start -->
| Request | Refused by name | Message |
|---|---|---|
| a continuous VPC of a count endpoint | yes | Error: endpoint `DV` has a poisson likelihood (discrete): a VPC of quantiles compares a continuous variable, and this endpoint needs a categorical check, `mantra.categorical-vpc-request/v1alpha1` |
| a categorical check of event times | yes | Error: endpoint `T` has a weibull_ph likelihood, which is not discrete: a categorical check compares the categories of a count, binary or ordinal endpoint |
| a Kaplan-Meier check of counts | yes | Error: endpoint `DV` has a poisson likelihood, not one of the time-to-event families a Kaplan-Meier check reads (exponential_tte, time_to_event, exponential, weibull, weibull_ph, gompertz, log_logistic, lognormal) |
| a level the request does not declare | yes | Error: subject c02 source row 14: the value 3 is none of the declared levels; declare every level the endpoint takes |
| a quantile smoother in a categorical check | yes | Error: refusal_binless.json is not a categorical VPC request (`schema_version` mantra.categorical-vpc-request/v1alpha1): unknown variant `kernel_quantile`, expected `kernel_proportion` or `penalized_multinomial_logit` |
| a P-spline of three coefficients | yes | Error: the categorical VPC request is invalid: binning.method.coefficients: a cubic P-spline needs at least four |
| a selection on a level no subject has | yes | Error: no subject has `DOSEGRP` at `250 mg` (the data hold `100 mg`, `25 mg`, `50 mg`) |
| a range on a categorical covariate | yes | Error: `DOSEGRP` is a categorical covariate: select it by levels, not by a range |
| a selection on the observed values | yes | Error: refusal_on_values.json is not a categorical VPC request (`schema_version` mantra.categorical-vpc-request/v1alpha1): unknown field `value`, expected one of `time`, `doses`, `covariates` |
| a selection that leaves no record | yes | Error: the declared selection leaves no record of the 315 it was given: declared selection: 0 of 315 records (0 of 45 subjects) compared; left out 315 by time window |
| a Kaplan-Meier check selected by time | yes | Error: the Kaplan-Meier VPC request is invalid: select: a Kaplan-Meier check selects subjects by baseline covariates only; an event record's time is its outcome, so a time window or dose number would select on the outcome (bound follow-up with `times` and `administrative_censoring`) |
| a categorical check of a mixture with a continuous component | yes | Error: endpoint `Y` has a mixed_likelihood likelihood with a continuous component (lognormal), which is not discrete: a categorical check compares the categories of a mixture of point masses and discrete distributions |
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

**Declared selection: the 50 and 100 mg groups, samples to 12 h** (`categorical_counts_selected`)

![Declared selection: the 50 and 100 mg groups, samples to 12 h](assets/categorical_counts_selected.png)

**Declared selection, binless: the 100 mg group from 1 h after the dose** (`categorical_counts_kernel_selected`)

![Declared selection, binless: the 100 mg group from 1 h after the dose](assets/categorical_counts_kernel_selected.png)

**Declared selection: the 2 mg group** (`survival_selected`)

![Declared selection: the 2 mg group](assets/survival_selected.png)

**A zero-inflated Poisson (a point mass at zero mixed with a Poisson): 0, 1, 2, 3, 4 or more** (`categorical_zero_inflated`)

![A zero-inflated Poisson (a point mass at zero mixed with a Poisson): 0, 1, 2, 3, 4 or more](assets/categorical_zero_inflated.png)

**Kaplan-Meier, read every half hour to the 8 h follow-up** (`survival`)

![Kaplan-Meier, read every half hour to the 8 h follow-up](assets/survival.png)

**The same per dose group** (`survival_stratified`)

![The same per dose group](assets/survival_stratified.png)

**The first check on a Weibull shape of 1 (exponential) instead of 1.6** (`survival_control`)

![The first check on a Weibull shape of 1 (exponential) instead of 1.6](assets/survival_control.png)
<!-- discrete_gallery:end -->

## Derived-metric checks

A derived-metric check (`docs/vpc.md`, "Derived-metric checks") compares quantities derived from the
records, declared in the derived-metric vocabulary, with the same quantities derived from each replicate.
`validation/scripts/vpc_derived_evidence.py` builds one design for it
(`fixtures/derived_endpoints.model.json`, a `generic_ode`): 60 subjects on 50, 100 or 200 mg orally, a
concentration `CP` and a Poisson grade `GRADE` read at nine visits to 24 h, a biomarker `BIO` (an indirect
response whose input the concentration inhibits) read before the dose and at five visits, and a dropout
`DROP` whose Weibull hazard rises with the concentration. The observed data are one simulation of the
model; a subject's visits after its dropout are not in them. The replicates are simulated on the planned
design (`fixtures/derived_endpoints.design.events.json`, every visit a subject would have had), and the
dropout ends each simulated subject's follow-up (`follow_up_ends_at`).

The checks derive the biomarker's change and percent change from its pre-dose visit, a sustained fall of
25% (held 4 h), a responder at 8 h (a fall of 30 or more), the first grade of 3 or more, the first episode
of a concentration of at least 3 mg/L (lasting while above 2.4, at least 3 h), Cmax, the time above 2 mg/L
and the number of grade episodes. The views: the change from baseline as a VPC of its quantiles; the
sustained fall against dropout as competing events (Aalen-Johansen); grade 3 or dropout as a composite and
the concentration episode (Kaplan-Meier); the responder share; and the quantiles over subjects of the
three scalars. The grade and episode metrics declare `prevalent: count_as_incident`, since their first
visit is after the dose.

An independent pure-Python oracle reads the event documents and simulation reports alone. From the
documented rules it computes every metric of every observed subject and of the same subject in each
replicate (visit states with censored values, the change series, first and sustained attainment,
episodes under hysteresis and a dwell, the maximum, the time above a threshold, the terminal follow-up),
then every view, and compares each value within a relative `1e-12`, with every metric's results by
status. A misspecified control (twice the truth's volume) runs every view. The same request is also run
on a simulation of the observed design, whose visits end at each observed dropout. Here most dropouts
come after the visits that decide the metrics, so the two agree closely; a dropout earlier and more
tied to exposure carries the observed schedule's selection into every replicate (`docs/vpc.md`). In the outside-the-interval column an incidence curve counts once per stratum and
cause, as outside where it leaves the interval at half or more of its times: its time points are not
independent. Two responder checks report the share of grades at or above each level by visit
(`statistic: at_least`), binned and by kernel proportions, against the same oracle's tails.

Three more checks hold `comparison` views (issue #486) of Cmax, the time above 2 mg/L and the number of
grade episodes: overall, per dose group and on the misspecified control, whose 90% intervals must miss at
least a quarter of the observed statistics, as for the other views. The oracle ranks every subject among
its own simulated values, ties at half, and forms every statistic within each replicate. Episode counts
are whole numbers that tie with their simulations, so their figure draws no uniform line. The same Cmax
comparison is run by `mantra nca-check` on the same records and simulation, and every number the two
summaries share must be equal bit for bit.

The observed data set is an unusual draw of its own model: its mean number of grade episodes is above that
of every one of the 200 replicates, and more of its comparison statistics lie outside their intervals than a
quarter. The statistics of one data set move together, so that count says little about the intervals. They
are held instead to 100 further data sets of the true model: on average 4% to 13% of the statistics may lie
outside a 90% interval (counts that tie leave it less often), and at least half against the control.

<!-- derived_summary:start -->
|  |  |
|---|---|
| Design | `validation/vpc/fixtures/derived_endpoints.model.json`: 60 subjects, 50, 100, 200 mg; CP and GRADE at 9 visits, BIO before the dose and at 5; 18 dropouts before 24 h; 11 CP values below 0.2 mg/L |
| Simulations | 200 replicates (seed 287) per check |
| Values compared with the oracle | 24,265 across 11 checks |
| Disagreements beyond a relative 1e-12 | 0 |
| Cmax by the comparison view and by `mantra nca-check` on the same records | 399 values over 60 subjects, 0 not equal bit for bit |
| Cmax 90th percentile: median of the replicates' own, and of the replicates pooled | 9.061 and 9.318 mg/L |
| Comparison statistics outside their 90% interval, over 100 data sets of the true model | 7.2% against the true model, 61.7% against the misspecified one |
| Of those data sets, with a share outside at least the observed data set's | 1 of 100 |
| Requests refused by name | 14 of 14 |
| MANTRA revision | a working tree based at `73ecdf75db` with uncommitted changes to the code |
<!-- derived_summary:end -->

<!-- derived_checks:start -->
| Check | Kind | What | Views | Values compared | Disagreements | Observed outside the 90% interval |
|---|---|---|---|---:|---:|---:|
| `derived` | derived metrics | Every view: change from baseline, three incidences, a responder share, three distributions | cfb (series), fall_25 (incidence), grade_3_or_dropout (incidence), cp_episode (incidence), responder_8h (proportion), cmax (distribution), time_above_2 (distribution), grade_episodes (distribution) | 887 | 0 | 3 of 31 |
| `derived_stratified` | derived metrics | The change from baseline and the competing-risk incidence per dose group | cfb (series), fall_25 (incidence) | 1,247 | 0 | 2 of 60 |
| `derived_selected` | derived metrics | Declared selection: the 100 and 200 mg groups | fall_25 (incidence), cmax (distribution) | 346 | 0 | 1 of 5 |
| `derived_control` | derived metrics | Every view on a model with twice the truth's volume | cfb (series), fall_25 (incidence), grade_3_or_dropout (incidence), cp_episode (incidence), responder_8h (proportion), cmax (distribution), time_above_2 (distribution), grade_episodes (distribution) | 887 | 0 | 18 of 31 |
| `derived_observed_design` | derived metrics | Every view with the true model simulated on the observed design, whose visits end at each observed dropout | cfb (series), fall_25 (incidence), grade_3_or_dropout (incidence), cp_episode (incidence), responder_8h (proportion), cmax (distribution), time_above_2 (distribution), grade_episodes (distribution) | 887 | 0 | 4 of 31 |
| `derived_comparison` | derived metrics | Each subject among its own simulations, and five statistics among the replicates' | cmax_ranks (comparison), time_above_2_ranks (comparison), grade_episode_ranks (comparison) | 4,414 | 0 | 4 of 13 |
| `derived_comparison_stratified` | derived metrics | The same per dose group | cmax_ranks (comparison), time_above_2_ranks (comparison), grade_episode_ranks (comparison) | 10,320 | 0 | 6 of 41 |
| `derived_comparison_control` | derived metrics | The same on a model with twice the truth's volume | cmax_ranks (comparison), time_above_2_ranks (comparison), grade_episode_ranks (comparison) | 4,414 | 0 | 10 of 13 |
| `responders` | categorical, at or above | Grades at or above 1, 2, 3 and 4 at each visit time | grade by visit | 181 | 0 | 0 of 36 |
| `responders_kernel` | categorical, at or above | Binless: kernel proportions at or above each grade, bandwidth 1.5 h | grade by visit | 501 | 0 | 5 of 100 |
| `responders_control` | categorical, at or above | The responder check on the misspecified model | grade by visit | 181 | 0 | 27 of 36 |
<!-- derived_checks:end -->

Every metric's results in `derived`, by status: a subject whose follow-up ended before 8 h has no visit
there, so its responder metric fails by name and is undecided in the share.

<!-- derived_statuses:start -->
| Metric | Endpoint | Observed subjects | Simulated subject-replicates | First failure |
|---|---|---|---|---|
| `fall_25` | BIO | 60 ok | 12000 ok |  |
| `responder_8h` | BIO | 60 ok | 906 failed, 11094 ok | validation error: condition_at_time t=8 is not one of the scheduled times; a sampled trajectory has no value between its samples |
| `cp_episode` | CP | 60 ok | 14 failed, 11986 ok | no visit of `CP` |
| `cmax` | CP | 60 ok | 33 empty_window, 14 failed, 11953 ok | no visit of `CP` |
| `time_above_2` | CP | 60 ok | 33 empty_window, 14 failed, 11953 ok | no visit of `CP` |
| `grade_3` | GRADE | 60 ok | 14 failed, 11986 ok | no visit of `GRADE` |
| `grade_episodes` | GRADE | 60 ok | 14 failed, 11986 ok | no visit of `GRADE` |
<!-- derived_statuses:end -->

<!-- derived_refusals:start -->
| Request | Refused by name | Message |
|---|---|---|
| a comparison of an indicator | yes | Error: the derived-metric VPC request is invalid: views[0].metric: `responder_8h` is not a scalar, time, fraction or count (an event time is an incidence, an indicator a proportion, a series a series view) |
| a comparison in a v1alpha2 request | yes | Error: the derived-metric VPC request is invalid: views[0]: a comparison view is a mantra.derived-metric-vpc-request/v1alpha3 view |
| an incidence of an interval-detected event | yes | Error: the derived-metric VPC request is invalid: views[0].event.source: `x` declares interval detection, which makes every event time interval-censored; its incidence needs a Turnbull estimator this check does not compute (declare visit_time or linear_interpolation) |
| an event without a detection rule | yes | Error: the derived-metric VPC request is invalid: derived[0] (`GRADE`): validation error: metric x: an event on a sampled schedule needs an explicit `detection` (visit_time, interval or linear_interpolation): nothing is known between visits |
| a change from the residual-free trajectory | yes | Error: the derived-metric VPC request is invalid: derived[0] (`BIO`): unsupported feature: series `cfb`: a trajectory_value reference reads the residual-free prediction, which a recorded visit does not have; use observed_schedule_value |
| an incidence of a maximum | yes | Error: the derived-metric VPC request is invalid: views[0].event.source: `cmax` is not an event: an incidence reads first_attainment, first_sustained_attainment, time_to_condition or episodes |
| a distribution of an indicator | yes | Error: the derived-metric VPC request is invalid: views[0].metric: `responder_8h` is not a scalar, time, fraction or count (an event time is an incidence, an indicator a proportion, a series a series view) |
| a proportion of a maximum | yes | Error: the derived-metric VPC request is invalid: views[0].metric: `cmax` is not an indicator (a proportion reads condition_at_time, any_condition or all_condition) |
| metrics on an event-time endpoint | yes | Error: endpoint `DROP` is a time-to-event endpoint: its record is an event time, which an incidence view reads (`endpoint_event_time`), not a value derived metrics reduce |
| an endpoint read as visits and as an event time | yes | Error: the derived-metric VPC request is invalid: `DROP` is read both as visits (derived metrics) and as an event time; an endpoint is one or the other |
| follow-up ended by a concentration | yes | Error: endpoint `CP` has a continuous residual error, not an event time: a Kaplan-Meier check reads event times (exponential_tte or a time-to-event distribution) |
| a selection by time window | yes | Error: the derived-metric VPC request is invalid: select: a derived-metric check selects subjects by baseline covariates only; the metrics are read from the record times, so a time window or dose number would select on what is compared |
| two views of one name | yes | Error: the derived-metric VPC request is invalid: views[1].name: `cmax` is named twice |
| at or above levels declared out of order | yes | Error: the categorical VPC request is invalid: statistic: at_least reads ordered categories; declare the levels ascending |
<!-- derived_refusals:end -->

<!-- derived_gallery:start -->
**Every view: change from baseline, three incidences, a responder share, three distributions: `cfb`** (`derived`)

![Every view: change from baseline, three incidences, a responder share, three distributions: `cfb`](assets/derived_cfb.png)

**Every view: change from baseline, three incidences, a responder share, three distributions: `fall_25`** (`derived`)

![Every view: change from baseline, three incidences, a responder share, three distributions: `fall_25`](assets/derived_fall_25.png)

**Every view: change from baseline, three incidences, a responder share, three distributions: `grade_3_or_dropout`** (`derived`)

![Every view: change from baseline, three incidences, a responder share, three distributions: `grade_3_or_dropout`](assets/derived_grade_3_or_dropout.png)

**Every view: change from baseline, three incidences, a responder share, three distributions: `cp_episode`** (`derived`)

![Every view: change from baseline, three incidences, a responder share, three distributions: `cp_episode`](assets/derived_cp_episode.png)

**Every view: change from baseline, three incidences, a responder share, three distributions: `responder_8h`** (`derived`)

![Every view: change from baseline, three incidences, a responder share, three distributions: `responder_8h`](assets/derived_responder_8h.png)

**Every view: change from baseline, three incidences, a responder share, three distributions: `cmax`** (`derived`)

![Every view: change from baseline, three incidences, a responder share, three distributions: `cmax`](assets/derived_cmax.png)

**Every view: change from baseline, three incidences, a responder share, three distributions: `time_above_2`** (`derived`)

![Every view: change from baseline, three incidences, a responder share, three distributions: `time_above_2`](assets/derived_time_above_2.png)

**Every view: change from baseline, three incidences, a responder share, three distributions: `grade_episodes`** (`derived`)

![Every view: change from baseline, three incidences, a responder share, three distributions: `grade_episodes`](assets/derived_grade_episodes.png)

**The change from baseline and the competing-risk incidence per dose group: `cfb`** (`derived_stratified`)

![The change from baseline and the competing-risk incidence per dose group: `cfb`](assets/derived_stratified_cfb.png)

**The change from baseline and the competing-risk incidence per dose group: `fall_25`** (`derived_stratified`)

![The change from baseline and the competing-risk incidence per dose group: `fall_25`](assets/derived_stratified_fall_25.png)

**Declared selection: the 100 and 200 mg groups: `fall_25`** (`derived_selected`)

![Declared selection: the 100 and 200 mg groups: `fall_25`](assets/derived_selected_fall_25.png)

**Every view on a model with twice the truth's volume: `cfb`** (`derived_control`)

![Every view on a model with twice the truth's volume: `cfb`](assets/derived_control_cfb.png)

**Every view on a model with twice the truth's volume: `fall_25`** (`derived_control`)

![Every view on a model with twice the truth's volume: `fall_25`](assets/derived_control_fall_25.png)

**Every view with the true model simulated on the observed design, whose visits end at each observed dropout: `cfb`** (`derived_observed_design`)

![Every view with the true model simulated on the observed design, whose visits end at each observed dropout: `cfb`](assets/derived_observed_design_cfb.png)

**Every view with the true model simulated on the observed design, whose visits end at each observed dropout: `fall_25`** (`derived_observed_design`)

![Every view with the true model simulated on the observed design, whose visits end at each observed dropout: `fall_25`](assets/derived_observed_design_fall_25.png)

**Each subject among its own simulations, and five statistics among the replicates': `cmax_ranks`** (`derived_comparison`)

![Each subject among its own simulations, and five statistics among the replicates': `cmax_ranks`](assets/derived_comparison_cmax_ranks.png)

**Each subject among its own simulations, and five statistics among the replicates': `cmax_ranks, percentiles`** (`derived_comparison`)

![Each subject among its own simulations, and five statistics among the replicates': `cmax_ranks, percentiles`](assets/derived_comparison_cmax_ranks_percentiles.png)

**Each subject among its own simulations, and five statistics among the replicates': `time_above_2_ranks`** (`derived_comparison`)

![Each subject among its own simulations, and five statistics among the replicates': `time_above_2_ranks`](assets/derived_comparison_time_above_2_ranks.png)

**Each subject among its own simulations, and five statistics among the replicates': `time_above_2_ranks, percentiles`** (`derived_comparison`)

![Each subject among its own simulations, and five statistics among the replicates': `time_above_2_ranks, percentiles`](assets/derived_comparison_time_above_2_ranks_percentiles.png)

**Each subject among its own simulations, and five statistics among the replicates': `grade_episode_ranks`** (`derived_comparison`)

![Each subject among its own simulations, and five statistics among the replicates': `grade_episode_ranks`](assets/derived_comparison_grade_episode_ranks.png)

**Each subject among its own simulations, and five statistics among the replicates': `grade_episode_ranks, percentiles`** (`derived_comparison`)

![Each subject among its own simulations, and five statistics among the replicates': `grade_episode_ranks, percentiles`](assets/derived_comparison_grade_episode_ranks_percentiles.png)

**The same per dose group: `cmax_ranks`** (`derived_comparison_stratified`)

![The same per dose group: `cmax_ranks`](assets/derived_comparison_stratified_cmax_ranks.png)

**The same per dose group: `cmax_ranks, percentiles`** (`derived_comparison_stratified`)

![The same per dose group: `cmax_ranks, percentiles`](assets/derived_comparison_stratified_cmax_ranks_percentiles.png)

**The same on a model with twice the truth's volume: `cmax_ranks`** (`derived_comparison_control`)

![The same on a model with twice the truth's volume: `cmax_ranks`](assets/derived_comparison_control_cmax_ranks.png)

**The same on a model with twice the truth's volume: `cmax_ranks, percentiles`** (`derived_comparison_control`)

![The same on a model with twice the truth's volume: `cmax_ranks, percentiles`](assets/derived_comparison_control_cmax_ranks_percentiles.png)

**Grades at or above 1, 2, 3 and 4 at each visit time** (`responders`)

![Grades at or above 1, 2, 3 and 4 at each visit time](assets/responders.png)

**Binless: kernel proportions at or above each grade, bandwidth 1.5 h** (`responders_kernel`)

![Binless: kernel proportions at or above each grade, bandwidth 1.5 h](assets/responders_kernel.png)

**The responder check on the misspecified model** (`responders_control`)

![The responder check on the misspecified model](assets/responders_control.png)
<!-- derived_gallery:end -->

## Declared record selection

A check may compare a subset of the design's records, declared in its request's `select`
(`docs/vpc.md`, "Selecting records"): a window of time or of time after dose, the doses whose records
are kept (a range of dose numbers, or each subject's last dose), and baseline covariate conditions
(levels of a categorical covariate, a range of a numeric one). The selection reads only the design, so
the same records are compared on the observed side and in every replicate. Every record left out is
counted under its reason, and the count is in the summary and on the figure.

The continuous checks run on a second population: 36 subjects in three studies, 100 mg every 24 h three
times, seven samples after each dose, simulated once from the truth model and fitted like the first. One
compares the last dose's first 12 h in two of the studies, on declared time-after-dose edges. One is a
prediction-corrected check of the first dose in subjects of 60 kg or more. One is a binless kernel check
from the second dose on. The categorical and Kaplan-Meier checks select on the designs above. Each oracle
applies the selection from the request on its own and must keep the same records: the table's counts
are the check's, and agree with the oracle's.

<!-- selection:start -->
| Check | Kind | Selection | Records kept | Subjects kept | Left out |
|---|---|---|---:|---:|---|
| `selected_last_dose` | continuous | STUDY in S1, S2; last dose; time after dose 0 to 12 h | 144 of 756 | 24 of 36 | 252 by covariate, 336 by dose number, 24 by time window |
| `selected_first_dose_pcvpc` | continuous | WT from 60; dose 1 | 210 of 756 | 30 of 36 | 126 by covariate, 420 by dose number |
| `selected_binless` | continuous | dose 2 on | 504 of 756 | 36 of 36 | 252 by dose number |
| `categorical_counts_selected` | categorical | DOSEGRP in 50 mg, 100 mg; time to 12 h | 180 of 315 | 30 of 45 | 105 by covariate, 30 by time window |
| `categorical_counts_kernel_selected` | categorical | DOSEGRP in 100 mg; time after dose from 1 h | 102 of 315 | 15 of 45 | 210 by covariate, 3 by time window |
| `survival_selected` | Kaplan-Meier | DOSEGRP in 2 mg | 30 of 60 | 30 of 60 | 30 by covariate |
<!-- selection:end -->

A Kaplan-Meier check takes covariate conditions only. Its records are event times, so a time window or a
dose number would select subjects by their outcome; its follow-up is bounded by `times` and
`administrative_censoring` instead. A selection on the observed values has no field: choosing records by
what was observed would compare a subset chosen by its outcome with simulations that were not. Those
requests, a level no subject has, a range on a categorical covariate and a selection that leaves nothing
are refused by name (the refusals table above).

## Other latent structures

An uncorrected check compares the records with the replicates alone: it reads no population prediction
(PRED), so it is accepted on any plan `mantra simulate` simulates (issue #393). The study checks one
such plan, `fixtures/occasion.model.json`: the basic initial model with a clearance effect (variance
0.04) drawn anew at each dose, written by `mantra model add-occasion-effect`. It is simulated 200 times
at its own values (seed 90, no fit) on the repeated-dose population, and the check (`occasion_uncorrected`
in "Each check against the oracle" above) is held to the same oracle, which forms no PRED for an uncorrected check.

A corrected check of such a plan declares its reference prediction (issue #405): undeclared, it is refused
by name and the refusal names the kind to declare. `occasion_pcvpc` above is the occasion plan's
prediction-corrected check with `reference_prediction: all_effects_zero` (the subject's and every
occasion's effect at zero), held to the same oracle, which forms the reference from the model's own
values by the same closed form. The design's dose times on a plan whose `model_events` rules generate
doses of their own, and a reference that leaves those doses out, are refused by name:

<!-- structures:start -->
| Request | Refused by name | Message |
|---|---|---|
| a prediction-corrected check of the occasion plan | yes | Error: a prediction- or reference-corrected check reads the population prediction (PRED), every random effect at zero, which is the default only on single-level plans; this plan has occasion-level random effects, so its reference is declared: `reference_prediction` `all_effects_zero` (every random effect, of every level, at zero). An uncorrected check (`correction: none`) reads no PRED and is accepted |
| time after dose on a plan with `model_events` rules | yes | Error: `x: time_after_dose` reads the dose times of the observed design, and this model's `model_events` rules generate doses that are not in it and fall at another time in each replicate; check it against `x: time`, selecting records by time or by covariates |
| a dose-number selection on a plan with `model_events` rules | yes | Error: a selection by dose number (`select.doses`) reads the dose times of the observed design, and this model's `model_events` rules generate doses that are not in it and fall at another time in each replicate; check it against `x: time`, selecting records by time or by covariates |
| a corrected check of a plan with `model_events` rules declaring `all_effects_zero` | yes | Error: reference_prediction `all_effects_zero`: the model's rules generate doses that differ with the trajectory; declare `typical_with_model_events` to read the doses they generate on the typical one |
<!-- structures:end -->

## Hidden-Markov states, chain and mixture references (issue #405)

`validation/scripts/vpc_latent_evidence.py` checks three designs, each simulated 100 times at its
package's own values: the two-state hidden-Markov FEV1 example (`examples/models/hmm-fev1`), the
two-class population mixture example (`examples/models/population-mixture`), and a chain of Poisson
emissions (`validation/hidden_markov_likelihoods/fixtures/seizure_chain`, weekly seizure counts in a
calm and a cluster state), whose records are checked by category: the oracle counts each bin's records
in each category, observed and per replicate.

A chain's states are never observed. A state-occupancy check (`mantra.state-occupancy-vpc-request/v1alpha1`)
compares the share of a bin's visits in each state as decoded from the observed records (at the fitted
parameters and each subject's conditional mode) with each replicate's, and declares what a replicate's
states are: its records decoded the same way (`decoded_replicates`), or the path its simulation drew
(`drawn_paths`). The second compares a decoding with a draw, and a decoding is pulled toward the states
the records favour, so the two sides differ even where the model is right; the summary says so.

The oracle decodes with a forward-backward and a Viterbi recursion written in the script, at the mode and
structural prediction `mantra decode` reports, and first holds `mantra decode`'s own probabilities and
paths to them. It rebuilds each replicate's event document from the simulation, decodes it the same way,
counts the drawn states from the simulation report, bins visits on its own equal-count edges and forms
every share and interval. The corrected checks declare `chain_marginal` (the mean emission over the
chain's state probabilities with no record read), `hidden_state` (one state's mean emission),
`mixture_class` and `mixture_expected`: the oracle forms each reference itself (the chain's prior
recursion on the typical prediction from `mantra simulate --no-random-effects --no-residual-noise`, the
oral closed form at each class's clearance) and recomputes the check with the continuous oracle above.
The study takes about a minute and runs in `just validation` (`just vpc-evidence` alone).

<!-- latent_summary:start -->
|  |  |
|---|---|
| Hidden-Markov design | `examples/models/hmm-fev1/model.json`: 20 subjects, simulated with seed 405, 0 failed |
| Mixture design | `examples/models/population-mixture/model.json`: simulated with seed 406, 0 failed |
| Discrete-emission chain | `validation/hidden_markov_likelihoods/fixtures/seizure_chain.model.json`: 20 subjects, simulated with seed 407 |
| Replicates | 100 |
| Subject decodings held to the oracle's recursion | 2,020 (0 disagreements) |
| Values compared with the oracle | 2,098 across 8 checks |
| Disagreements beyond a relative 1e-09 | 0 |
| Requests refused by name | 8 of 8 |
| MANTRA revision | `73ecdf75db` |
<!-- latent_summary:end -->

<!-- latent_checks:start -->
| Check | Design | What | Bins | Visits or records | Values compared | Disagreements |
|---|---|---|---:|---:|---:|---:|
| `seizure_chain_counts` | seizures | categorical: counts 0 to 9 and 10 or more | 4 | 500 | 268 | 0 |
| `occupancy_decoded_smoothed` | hmm | state occupancy: `decoded_replicates`, `smoothed` | 6 | 600 | 78 | 0 |
| `occupancy_decoded_viterbi` | hmm | state occupancy: `decoded_replicates`, `viterbi` | 6 | 600 | 78 | 0 |
| `occupancy_drawn_smoothed` | hmm | state occupancy: `drawn_paths`, `smoothed` | 6 | 600 | 78 | 0 |
| `chain_marginal_pcvpc` | hmm | prediction-corrected: `chain_marginal` | 30 | 600 | 630 | 0 |
| `hidden_state_pcvpc` | hmm | prediction-corrected: `hidden_state` `exacerbation` | 30 | 600 | 630 | 0 |
| `mixture_class_pcvpc` | mixture | prediction-corrected: `mixture_class` `EM` | 8 | 240 | 168 | 0 |
| `mixture_expected_pcvpc` | mixture | prediction-corrected: `mixture_expected` | 8 | 240 | 168 | 0 |
<!-- latent_checks:end -->

What a check of these plans refuses, by name:

<!-- latent_refusals:start -->
| Request | Refused by name | Message |
|---|---|---|
| a corrected check of a hidden-Markov endpoint with no reference declared | yes | Error: endpoint `FEV1` has a hidden-Markov likelihood: a corrected check divides by PRED, and a record's typical value under a latent state chain depends on the state it is in; declare `reference_prediction` `hidden_state` (one state's mean emission) or `chain_marginal` (the mean over the chain's state probabilities with no record read), or compare its records uncorrected (`correction: none`) |
| `hidden_state` on an endpoint with no chain | yes | Error: reference_prediction `hidden_state` reads a hidden-Markov chain, and endpoint `DV` has none |
| a corrected check of the mixture with no reference declared | yes | Error: a prediction- or reference-corrected check reads the population prediction (PRED), every random effect at zero, which is the default only on single-level plans; this plan has a population mixture, so its reference is declared: `reference_prediction` `mixture_class` (one class's typical prediction) or `mixture_expected` (the weighted mean of the classes'). An uncorrected check (`correction: none`) reads no PRED and is accepted |
| `all_effects_zero` on the mixture | yes | Error: reference_prediction `all_effects_zero`: a population mixture's prediction at zero effects is a class's; declare `mixture_class` or `mixture_expected` |
| a mixture class the model does not declare | yes | Error: reference_prediction `mixture_class`: `UM` is not a class of the mixture (EM, PM) |
| a state the chain does not declare | yes | Error: reference_prediction `hidden_state`: `flare` is not a state of endpoint `FEV1`'s chain (remission, exacerbation) |
| a binless state-occupancy check | yes | Error: the state-occupancy VPC request is invalid: binning: a state-occupancy check bins its visits (edges, equal_count or distinct_x) |
| a state-occupancy check of a model with no chain | yes | Error: the model has no hidden-Markov chain: a state-occupancy check decodes one |
<!-- latent_refusals:end -->

<!-- latent_gallery:start -->
**State-occupancy VPC · FEV1** (`occupancy_decoded`: `mantra plot vpc` of `occupancy_decoded_smoothed`)

![State-occupancy VPC · FEV1](assets/occupancy_decoded.png)

**State-occupancy VPC · FEV1** (`occupancy_drawn`: `mantra plot vpc` of `occupancy_drawn_smoothed`)

![State-occupancy VPC · FEV1](assets/occupancy_drawn.png)

**Prediction-corrected VPC · FEV1** (`chain_marginal_pcvpc`: `mantra plot vpc` of `chain_marginal_pcvpc` --points)

![Prediction-corrected VPC · FEV1](assets/chain_marginal_pcvpc.png)

**Prediction-corrected VPC · DV** (`mixture_expected_pcvpc`: `mantra plot vpc` of `mixture_expected_pcvpc` --points)

![Prediction-corrected VPC · DV](assets/mixture_expected_pcvpc.png)

**Categorical VPC · SEIZURES** (`seizure_chain_counts`: `mantra plot vpc` of `seizure_chain_counts`)

![Categorical VPC · SEIZURES](assets/seizure_chain_counts.png)
<!-- latent_gallery:end -->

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
mgcv 1.9.4; 315 records, 8 coefficients, 25 grid points, 20 replicates (seed 187); MANTRA revision `ea69139819`.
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

**VPC · DV** (`stratified_overlay`: `mantra plot vpc` of `stratified` --layout overlay)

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

**VPC · DV** (`binless_aqr_stratified`: `mantra plot vpc` of `binless_aqr_stratified` --layout overlay)

![VPC · DV](assets/binless_aqr_stratified.png)

**Censored fraction · DV** (`binless_censored_fraction`: `mantra plot vpc` of `binless_kernel` --censored-fraction)

![Censored fraction · DV](assets/binless_censored_fraction.png)

**VPC · DV** (`selected_last_dose`: `mantra plot vpc` of `selected_last_dose` --points)

![VPC · DV](assets/selected_last_dose.png)

**VPC · DV** (`occasion_uncorrected`: `mantra plot vpc` of `occasion_uncorrected` --points)

![VPC · DV](assets/occasion_uncorrected.png)

**VPC · DV** (`vpc_log`: `mantra plot vpc` of `vpc` --points --y-scale log10)

![VPC · DV](assets/vpc_log.png)
<!-- gallery:end -->

<!-- evidence-tier: full -->

# Visual predictive checks

Issue #87, slice 3. A visual predictive check (VPC) compares percentiles of the observed records
with the same percentiles of simulations of the fitted model on the same design. MANTRA computes it
once, as a typed summary (`mantra.vpc-summary/v1alpha1`, crate `mantra-predictive-check`), from
artifacts it does not re-run; the figure is drawn from the summary (`mantra-plot`'s `vpc.rs`), and
nothing is computed while drawing. `validation/vpc/README.md` is the evidence. The NCA-based check of
the same simulations is `mantra nca-check` (`docs/nca-check.md`).

## Workflow

```sh
mantra fit model.json events.json --bundle fit/
mantra simulate model.json events.json --fit fit/ --replicates 200 --seed 87 --bundle sim/
mantra vpc model.json events.json --fit fit/ --simulation sim/ --request vpc.json --output summary.json
mantra plot vpc summary.json --points --unit mg/L --output vpc.plot.json
mantra plot render vpc.plot.json --format png --output vpc.png
```

`simulate --fit FIT` simulates the fitted model: `FIT` is a fit result or a fit's run bundle
(verified; a failed run, or a bundle fitted from another package, is refused by name). Its
estimates replace the package's values, and the simulation report records them
(`provenance.fitted_estimates`: the estimates' digest, the bundle, the objective). The simulation is
a run of its own; `mantra vpc` reads it and runs nothing.

## What the check reads, and what it refuses

- **The fitted model.** `--fit` is applied to the package as for `simulate`. The simulation must carry
  the fitted package's semantic hash, or the check is refused (`simulate the fitted model`). Without
  `--fit` the simulation must be of the package as given (a check before fitting), and the summary
  says the replicates simulate the package's own values.
- **A predictive distribution.** The simulation must draw random effects and residual noise; one
  that draws neither, or only one, is refused by name. A simulation that failed as a whole is refused.
- **The same design.** Every simulated record must be a record of the observed events (subject, source
  row, endpoint), or the simulation "is not of these events". Records of a declared time grid
  (`simulate --sample-grid`) are left out and counted in a note: the design's records draw what they
  draw without the grid, so a gridded simulation gives the same check.
- **A continuous endpoint.** A check of quantiles compares a continuous variable. A discrete endpoint
  (Poisson, negative binomial, Bernoulli, a discrete library distribution), a time-to-event one
  (`exponential_tte`, or the library's event-time-only `weibull_ph`, `gompertz` and `log_logistic`;
  `exponential`, `weibull` and `lognormal` also model continuous variables and are compared as such),
  an observed-lag likelihood, or a hidden-Markov likelihood whose states mix continuous and discrete
  emissions is refused by name, with the check it needs: a categorical check (below) for a discrete
  endpoint, a discrete mixture among them, an observed-lag one whose every branch is discrete (issue
  #512), or a hidden-Markov endpoint whose every state emits a discrete distribution (issue #405); a Kaplan-Meier check (below) for an event time.
  A `mixed_likelihood` with a continuous component (a hurdle: a point mass at zero and a lognormal,
  say) is compared as continuous, and each bin also reports the fraction of its records at each atom,
  observed and the replicates' median and interval (`atom_fractions`): a draw from a continuous
  component has no mass at an atom, so a value is at an atom only where the atom drew it (issue #405).
  A hidden-Markov endpoint (its own chain, or a member of a shared one, #386) whose every state emits
  a continuous distribution is compared as continuous: its records' predictive distribution is a
  mixture over the chain's paths, which the simulation draws path first. A corrected check of one
  declares its reference (`hidden_state` or `chain_marginal`, "Reference predictions" below); derived
  metrics of its records are computed as any endpoint's. Its states are never observed: they are
  checked by decoding, in a check of their own ("Hidden-Markov states" below).
  A user-written `custom` likelihood is compared as continuous, and the summary says so.
- **Population predictions, only where a correction reads them.** PRED is the model's prediction with
  every random effect at zero, computed per record on the fitted plan. Only a prediction- or
  reference-corrected check reads it. An uncorrected check compares the records with the replicates
  alone, so it is accepted on any plan `simulate --fit` simulates, and the records are listed from
  the design without running the model (issue #393). On a plan whose population prediction is not
  that (occasion, group, mixture or chain structure, or model-triggered events), a corrected check
  declares its reference (`reference_prediction`, "Reference predictions" below); undeclared, it is
  refused by name, and the refusal names the kinds to declare.
- **A FREM model** is checked only against a FREM simulation (`mantra frem simulate`), which says which
  experiment it ran ("FREM models" below). A plain simulation of a FREM plan is refused by name: its
  covariate records belong to the joint objective.
- **Model-triggered events.** The doses a model's `model_events` rules generate are not in the
  observed events, and each replicate generates them at its own times. A check of such a model reads
  no dose time of the design: `x: time_after_dose`, a selection by dose number or by a time window
  after dose, and a derived-metric check (whose interpolation breaks at the design's doses) are
  refused by name. Check it against `x: time`, selecting records by time or by covariates.
- **With or without parameter uncertainty.** A simulation made with `--parameter-uncertainty-report`
  makes a check "with parameter uncertainty" (qualified or not, as the uncertainty report was); one
  made with `--posterior-sample` (issue #304) makes a posterior predictive check, naming the sampler,
  its qualification, the thinning and whether the subjects are new or the sampled ones; otherwise
  the summary calls it a fixed-estimate check.

## The request: `mantra.vpc-request/v1alpha1`

| Field | Meaning |
|---|---|
| `endpoint` | The endpoint checked; required where the model has more than one. |
| `x` | `time` (the record's time) or `time_after_dose` (since the latest dose at or before it; a record with none is excluded by name). |
| `binning` | `edges` (declared, `closed: left` is `[a, b)` with the last bin `[a, b]`, `right` the mirror), `equal_count` (`bins` edges at the type-7 quantiles of the stratum's x, ties merged), `distinct_x` (each x its own bin, at most `maximum`), or `binless` (below). A record outside the edges is excluded by name. |
| `quantiles` | The percentiles compared, in (0, 1). |
| `quantile_type` | Hyndman-Fan 1 to 9, used for every quantile the check forms (`mantra_types::quantile`, the one implementation the plot catalog shares). |
| `interval` | The level of each simulated percentile's interval across replicates. |
| `stratify` | A baseline covariate: its declared level, or for a numeric covariate the interval between declared `breaks`. Strata are reported in the request's order: the intervals by their breaks, a categorical covariate's `levels` where the request declares them (a level outside them is refused by name; `levels` on a numeric covariate is refused), then any other level as met. A subject with no value is refused by default (`missing: refuse`): a stratum is read, never inferred. `missing: stratum` (issue #380) makes those subjects a stratum of their own, `<covariate> missing`, last; nothing is imputed. |
| `select` | Optional: the records compared, by a time window, dose numbers and baseline covariates ("Selecting records" below). |
| `correction` | `none`, `prediction {lower_bound}` or `reference {reference_description, variability}`. |
| `simulated_lloq` | The limit simulated values are censored below. Required when an observed record is censored below a limit. |
| `minimum_records` | A bin with fewer records has undefined percentiles. |
| `design_assumptions` | What the simulations assume of dosing, sampling and dropout, printed on the figure (an adaptive design or informative dropout can make a correct model look wrong). Required. |
| `failure_policy` | `keep_in_denominator` or `refuse` (any absent simulated value refuses the check). |

## Selecting records

A check compares every record of its endpoint unless its request declares `select`, which the
continuous, categorical and Kaplan-Meier requests share (`mantra-predictive-check`'s `selection.rs`):

```json
"select": {
  "time": {"on": {"kind": "time_after_dose"}, "from": 0, "to": 12},
  "doses": {"kind": "last"},
  "covariates": [{"kind": "levels", "covariate": "STUDY", "levels": ["S1", "S2"]},
                 {"kind": "range", "covariate": "WT", "from": 60}]
}
```

- **`time`:** `[from, to]` on `time` or `time_after_dose`, both ends included, either one open. On
  time after dose a record before every dose is left out.
- **`doses`:** a record's dose number is the number of distinct dose times at or before it (doses
  at one time are one dose; a record at a dose time follows that dose; 0 before the first).
  `range {from, to}` keeps numbers `from` to `to` (`to` left open keeps every later dose); `last`
  keeps the records after each subject's last dose.
- **`covariates`:** each condition reads a subject's baseline value: `levels` of a categorical
  covariate, or `range {from, to}` (`[from, to)`) of a numeric one. A subject with no value, a
  `levels` on a numeric covariate (or a range on a categorical one), and a level no subject has are
  refused by name, never left to empty the check unremarked.

A record is kept where it meets every part declared. The selection reads only the design (record
times, dose times, covariates), so the same records are compared on the observed side and in every
replicate; it is applied after the simulated values are read against the whole design, so a simulation
of the whole design is still checked as one. There is no selection on the observed values: choosing
records by what was observed compares a subset chosen by its outcome with simulations that were not.
The summary's `selection` gives the records and subjects of the endpoint before and after it and the
records left out by reason (a record failing several parts counts under the first of covariate, dose
number, time window); the same line is a note on the figure, and the request digest covers it. A
selection that leaves no record is refused. A Kaplan-Meier request takes `covariates` only: its records
are event times, so a window or a dose number would select on the outcome, and its follow-up is bounded
by `times` and `administrative_censoring`. The bins, strata and smoothing are then formed from the
records kept, exactly as for a design that held only them.

## The computation

In each stratum and bin:

1. **Observed.** The observed records' values on the check's scale (corrected where the check
   corrects), a record censored below its limit counted at minus infinity (above, plus infinity). Each
   requested percentile is formed by the declared quantile type; a percentile that interpolates into a
   censored value is undefined ("falls among censored records"), never imputed. An order statistic is
   itself even beside a censored neighbour.
2. **Each replicate first.** The same statistics of each replicate's simulated values of the same
   records. A simulated value is censored where the simulator marked it censored against its template
   record's own limit, or where it falls below `simulated_lloq`, on the original scale before any
   correction.
3. **Across replicates.** Each percentile's median over the replicates where it is defined, and the
   declared interval of them; `defined_replicates` says how many. Pooling every replicate's values
   into one sample instead is a different (wrong) statistic, and the evidence's control shows the
   check does not match it.
4. **Denominators.** Records per bin, observed censored records, the simulated values the bin should
   have had and how many are absent (a failed subject simulation), the replicates with an absent value.
   An absent value stays in the denominator and nothing is put in its place; it unqualifies every
   interval of the figure. The fraction below the limit per bin, observed and the replicates' median and
   interval, is kept wherever anything is censored (`plot vpc --censored-fraction`).

Records of other states (missing, excluded, aggregate) are counted under `other_states`, not compared.
Every excluded record is named with its reason.

## Binless checks

`binning: {kind: binless, method, grid_points}` forms each percentile as a smooth function of x,
for the observed records and for each replicate alike, and summarizes the replicates at
`grid_points` evenly spaced x from the stratum's least to its greatest. A grid point is written as a
bin of zero width at its x. Censoring, the failure policy, strata and the reference correction are as
for bins.

**Kernel-weighted quantiles** (`kernel_quantile {bandwidth}`). At each grid point `x0` every record
weighs `exp(-((x - x0) / h)^2 / 2)`. The percentile is the weighted analogue of Hyndman-Fan type 5:
each value sits at the midpoint of its weight's share of the cumulative weight, linear between, the
extreme values beyond. A percentile within `1e-12` of a value's position is that value, and one that
interpolates into a censored value is undefined. Fewer than `minimum_records` effective records
(Kish's `(sum w)^2 / sum w^2`) leave it undefined. `h` is declared (`value {h}`, in x's unit) or
Silverman's rule on the stratum's x (`0.9 min(sd, IQR / 1.34) n^(-1/5)`, IQR by type 7). The fraction
below the limit is the weighted fraction. On a nominal-time design a uniform bandwidth spans gaps
between sampling times: between 12 and 24 h it carries the 12 h records forward, and it flattens a
sharp peak.

**Additive quantile regression** (`additive_quantile_regression {lambda}`; Jamsen, Patel, Nieforth and
Kirkpatrick, *CPT Pharmacometrics Syst Pharmacol* 2018;7(10):678-686, after Koenker, Ng & Portnoy 1994). For each
percentile `tau`, the function `g`, piecewise linear with knots at the distinct x, that minimizes

    sum_i rho_tau(y_i - g(x_i)) + lambda sum_j rho_(1/2)(s_(j+1) - s_j)

where `s` are its slopes: the check loss plus half `lambda` times the slope's total variation. That is
quantreg's convention (`rqss(y ~ qss(x, lambda), tau)` gives each penalty row the median's check
loss), so a `lambda` means the same to MANTRA, `rqss` and tidyvpc. It is solved exactly as a linear
program (`microlp`). `lambda` is declared (`value {lambda}`), or for each percentile the candidate
with the least AIC on the observed records (`aic {candidates}`, quantreg's `AIC.rqss`:
`-2 n (ln(tau (1 - tau)) - 1 - ln(loss / n)) + 2 edf`, `edf` the records the fit interpolates within
`1e-6 max(1, max |y|)`, ties to the first candidate). A candidate whose fit interpolates every
record has no AIC. The chosen `lambda` is used for every replicate, and every fit's minimized
objective is recorded (`smoothing.lambdas`).

A quantile regression's minimum is unique, but its minimizer need not be. Where it is not, two exact
solvers can return different curves with the same objective. They then interpolate different numbers
of records, so the AIC can differ, and so can the `lambda` it chooses (`validation/vpc`: 19 of 21 AICs
equal to `rqss`'s, and one of three choices different). A declared `lambda` is reproducible across
tools; an AIC choice need not be.

Censored records enter the regression at their limit (an observed record at its own, a simulated value
at `simulated_lloq`). A percentile at or below `simulated_lloq` is not identified by them and is
undefined. A record censored above a limit, or censoring together with a correction, is refused by
name (use kernel quantiles). Under prediction correction, `PRED_bin` is replaced by the population
predictions' median smoothed by the same method at each record's x: the kernel's weighted median, or
the regression's `tau = 1/2` fit with its own `lambda` (`smoothing.prediction_lambda`).

## Corrections

**Prediction correction** (Bergstrand, Hooker, Wallin & Karlsson, *AAPS J* 2011):

    Y_pc = lb + (Y - lb) (PRED_bin - lb) / (PRED - lb)

`PRED_bin` is the median population prediction of the bin's records (the declared quantile type),
`lb` the declared lower bound. A record with `PRED - lb <= 0` has no valid correction and is excluded
by name from both sides. The correction depends on the bins. `validation/vpc` holds it to R's
`vpc` 1.2.4 within `1e-14`.

**Reference correction** (Ibrahim, Jonsson & Bergstrand, PAGE 32 (2024) Abstr 11053, whose equation
numbers are used here; and *AAPS J* 2025;27:86, where the same equations are eq. 2 and eq. 1 with a
lower bound `lb`, which MANTRA takes as 0):

    rcY*_ij = Y_ij PRED_ij,ref / PRED_ij                                                (eq. 2)
    rcY_ij  = exp( ln PRED_ij,ref + (ln rcY*_ij - ln PRED_ij,ref)
                   sd(ln Y_ij,ref,1..N) / sd(ln rcY*_ij,ref,1..N) )                     (eq. 1)

`PRED_ref` is the population prediction of the record in a reference dataset the analyst declares:
the same records (subject, source row, endpoint; anything else is refused naming the unmatched ones)
with the reference covariates, dose and times (`--reference-events`). The correction is per record and
does not depend on the bins. Eq. 2 alone is `variability: false`. With `variability: true`, eq. 1
rescales on the log scale about `ln PRED_ref` by the ratio of two standard deviations per record across
the N replicates: of the reference dataset's simulations (`--reference-simulation`, the same fitted
model) and of the analysis dataset's simulations after eq. 2. The abstract writes the denominator as
`rcY*_ij,ref`; MANTRA reads it as the eq.-2-corrected simulations of the analysis dataset, the only
reading under which the correction gives the analysis variability the reference variability, and the
one the AAPS J paper states (p. 3: the standard deviation of the log of the simulated `rcY*_ij` only,
without the observations). Both
standard deviations are the sample SDs (n - 1) of the logs of the replicates' values that are positive
and not censored by either limit; a record with fewer than two such values on either side is left
uncorrected by eq. 1. The reference description is printed on the figure.

## Reference predictions

Where PRED, every random effect at zero, is not a plan's typical prediction, a corrected check
declares the reference it divides by in `reference_prediction` (issue #405). Each kind is refused by
name on a plan it does not describe, a declaration with `correction: none` is refused (nothing reads
it), and the summary names the reference in a note. Undeclared, the check is the one above, byte for
byte, where PRED is defined.

| Kind | The reference of a record | On |
|---|---|---|
| `typical` | PRED, as undeclared | a single-level plan |
| `all_effects_zero` | the prediction with every random effect of every level (subject, occasion, group) at zero, the doses as recorded | occasion and group plans; refused on a mixture (a class's prediction) and on a plan with `model_events` rules, naming `typical_with_model_events` |
| `typical_with_model_events` | the same, with the doses the model's rules generate along that typical trajectory | a plan with `model_events` rules; refused on one without, naming `all_effects_zero` |
| `mixture_class {class}` | the class's prediction at zero random effects | a population mixture; an undeclared class is refused, naming the declared ones |
| `mixture_expected` | each class's prediction at zero random effects, weighted by the class weights | a population mixture |
| `hidden_state {state}` | the state's mean emission at zero random effects | a hidden-Markov endpoint; an undeclared state is refused, naming the chain's |
| `chain_marginal` | the mean emission over the chain's state probabilities with no record read (the initial probabilities carried forward by the transitions), at zero random effects | a hidden-Markov endpoint |

A chain's references read a state's `expected_observation`; an emission with no mean is refused by
name. A chain's reference is built on a single-level plan with no population mixture. A FREM model's
population prediction depends on its covariate experiment, and no reference of one is built: check it
uncorrected. `validation/vpc` holds `all_effects_zero` on an occasion plan, both chain kinds and both
mixture kinds to an independent oracle.

## Hidden-Markov states: `mantra.state-occupancy-vpc-request/v1alpha1`

A chain's states are never observed: they are inferred from the records. This check compares the
share of a bin's visits in each state as decoded from the observed records with the replicates'
(issue #405). The data's side is each subject's records decoded at the fitted parameters and the
subject's own conditional mode (`mantra decode`'s decoding). `decoding` declares how a visit's state
is read: `smoothed`, each state's smoothed probability `P(s_t | y_1..y_T)`, summed over a bin's visits
(an expected count), or `viterbi`, the state on the most probable whole path, counted.

`comparison` declares what a replicate's states are, and has no default:

- `decoded_replicates`: each replicate's records decoded exactly as the observed records are (the
  fitted parameters, the replicate subject's own conditional mode, the same rule). Both sides are
  decodings, so a decoding's pull toward the states the records favour is on both.
- `drawn_paths`: the path each replicate's simulation drew. A decoding is compared with a draw, so the
  two sides differ even where the model is right; the summary says so. It is cheaper, and reads no mode.

`chain` names the chain: an endpoint with its own, or a shared chain's id (issue #386), whose members'
records at one time are one visit, counted once. A model with one chain needs none. Binning is `edges`,
`equal_count` or `distinct_x` (a binless request is refused by name); `minimum_visits` leaves a bin's
share undefined on either side below it. A replicate subject that cannot be decoded keeps its visits
out of that replicate's bins, and the summary lists it (`failed_replicate_subjects`). A subject of the
data that cannot be decoded refuses the check. `mantra plot vpc` draws it: a panel per state, the
share decoded from the data as a line and the replicates' as a ribbon and median, labelled decoded or
drawn as declared.

## FREM models

A FREM model is checked against a FREM simulation (`mantra frem simulate`, issue #405), which declares
its experiment, and the summary names it:

- `conditional_on_recorded_covariates`: the response model given each subject's recorded covariates.
  The response records are checked as any plan's.
- `joint`: each replicate draws the covariates with the random effects. The response records are
  checked as any plan's, and the drawn covariates are checked as their own variables in the summary's
  `frem` section: each continuous covariate's quantiles over subjects, and each ordinal or categorical
  covariate's level proportions, observed against the replicates'. A stratification or a selection
  that reads a covariate the joint experiment draws is refused by name: a subject's stratum would
  differ by replicate.

A corrected check of a FREM model is refused: no reference of one is built.

## Categorical and count endpoints: `mantra.categorical-vpc-request/v1alpha1`

A discrete endpoint (Poisson, negative binomial, Bernoulli-logit, a discrete library distribution, or a
`mixed_likelihood` whose every component is a point mass or a discrete distribution, such as a
zero-inflated Poisson; issue #394) is checked by the proportion of each bin's records in each category.
A hidden-Markov endpoint whose every state emits a discrete distribution is checked the same way: its
records' predictive distribution is a mixture over the chain's paths (issue #405). So is an
`observed_lag_likelihood` whose every branch is a discrete distribution (issue #512): the simulation draws
a subject's records in order, each given the value it drew before. A mixture with a
continuous component is compared by the continuous check, with its atom fractions.

- **Categories:** `levels` (each declared value its own category, any other value refused by name) or
  `counts {maximum}` (`0, 1, ..., maximum - 1` each a category and `>= maximum` the last).
- **Bins:** x, bins (edges, equal count or distinct x) or binless (below), strata, `quantile_type`
  and `interval` as for a continuous check. There is no correction.
- **Selection:** `select` as for a continuous check ("Selecting records").
- **Proportions:** in each bin, the observed proportion is over its observed records. Each replicate's
  proportion is over the values it has (an absent value is left out of that replicate's denominator
  and counted), and the summary gives the replicates' median and interval.
- **Too few records:** fewer than `minimum_records` values leave a side's proportions undefined.
- **Not compared:** censored, missing, excluded and aggregate records are counted in `other_states`.
- **Responders, `statistic: at_least`:** for ordered categories (counts, or levels declared ascending)
  the check reports the proportion at or above each category but the first, `P(Y >= k)`, in place of
  each category's. Each replicate's proportions are summed into its tails before the interval across
  replicates is taken, and the observed tails are formed the same way; binned and binless alike.
  `categories` then names `>= k`; `observed_counts` stay per declared category.
- **Summary:** `mantra.categorical-vpc-summary/v1alpha1`.

### Binless categorical checks

`binning: {kind: binless, method, grid_points}` gives each category's proportion as a smooth function
of x, read at `grid_points` evenly spaced x values from the stratum's least to its greatest. The same
smoother, with the same setting, is applied to the observed records and to each replicate's values,
and the replicates are summarized at each grid point.

- **`kernel_proportion {bandwidth}`:** at x, the share of the Gaussian kernel weight (in x) on each
  category's records, over the values present. The bandwidth is declared (`{kind: value, h}`) or
  Silverman's rule on the stratum's x (`{kind: silverman}`), as for the kernel quantiles. Kish's
  effective number of records is the denominator `minimum_records` is held to, per side.
- **`penalized_multinomial_logit {coefficients, lambda}`:** a multinomial logit in which every category's
  log-odds is a cubic P-spline (Eilers & Marx 1996) with `coefficients` coefficients on equally spaced
  knots over the stratum's x range. It minimizes
  `NLL + (lambda / 2) sum_k ||D b_k||^2`, with `D` the second differences and the sum over every
  category present.
  - **No reference category:** the categories' coefficient vectors sum to zero, so the fit is the same
    whatever order the categories are declared in. The probabilities are a softmax, so they sum to
    one by construction; nothing is renormalized.
  - **Two categories:** the penalty on the log-odds `f = b_2 - b_1` is `(lambda / 4) ||D f||^2`, an
    ordinary logistic P-spline with mgcv's `sp = lambda / 2`.
  - **`lambda`:** declared (`{kind: value, lambda}`) or the candidate with the least AIC on the observed
    records (`{kind: aic, candidates}`), `2 NLL + 2 edf` with `edf = tr((H + lambda S)^-1 H)`, `H` the
    likelihood's information at the fit. It is used for every replicate, as the additive quantile
    regression's is. A choice at the least or greatest candidate is noted.
  - **Solver:** Newton's method with step halving on the convex objective, stopped when a step's
    predicted decrease and observed change are both within `1e-12` of the objective (the step is
    taken).
  - **A category with no record** among those fitted has probability zero (the limit of the fit), and
    the other categories are fitted alone.
  - **A fit with no finite optimum** (records separating the categories along a straight line in x,
    which the penalty leaves free) fails by name after 200 steps. A replicate's failed fit stays in
    the replicate count, is named in `failed_fits` and is left out of the intervals.
- **Summary:** each stratum's `binless` holds its grid points' proportions (with Kish's effective
  number for kernel proportions), the setting used, every candidate's objective, edf and AIC, each
  replicate's objective and the failed fits.

## Time-to-event endpoints: `mantra.survival-vpc-request/v1alpha1`

An event-time endpoint (`exponential_tte`, `time_to_event`, or the `exponential`, `weibull`,
`weibull_ph`, `gompertz`, `log_logistic` or `lognormal` distribution) is checked by Kaplan-Meier
curves. A `time_to_event` endpoint's hazard is driven by the trajectory (issue #387,
`docs/likelihood-library.md`): the simulator places each subject's record at its drawn event time, or
right-censored at the end of follow-up, which it declares (`SimulatedValue::CensoredAt`), so the
template record may be an event with no limit of its own.

- **Records:** a record's value is its event time. A record censored above its limit is right-censored
  there; a left- or interval-censored one is refused by name. The derived-metric check reads event
  times by the same function (`records::observed_event_time`, `simulated_event_time`), and the
  Kaplan-Meier curve is the Aalen-Johansen estimate of one cause (`incidence::aalen_johansen`), so the
  two checks share one estimator and one tie rule.
- **Selection:** `select` takes baseline covariate conditions only ("Selecting records").
- **Administrative censoring:** `administrative_censoring` censors event times beyond it, observed and
  simulated alike. The simulator draws an event time at an observed event record with no limit, so
  without it the replicates would follow every subject for ever.
- **The estimate:** the product-limit estimate, events counted before censorings at one time.
- **Reading it:** each curve is read at the declared `times`, and is undefined beyond its own largest
  time unless it reached zero there (the last subject had the event, so it cannot move again). The summary gives the observed curve's steps, its value and number at risk at each time, and
  the replicates' median and interval there, overall or per stratum.
- **Summary:** `mantra.survival-vpc-summary/v1alpha1`.

## Event processes: `mantra.event-process-vpc-request/v1alpha1`

A `time_to_event` endpoint that declares an entry, risk gaps, a recurrent process, assessments or
competing causes (issue #401, `docs/model-ir.md` "Event processes") is not one event time per subject.
The survival check and the derived-metric check refuse it by name, and this one reads it. The endpoint
decides what is estimated, and the summary names it:

| Endpoint | `quantity` | `estimator` |
| --- | --- | --- |
| one event | `event_free` | `kaplan_meier` |
| competing causes | `cumulative_incidence`, one curve per cause | `aalen_johansen` |
| recurrent | `mean_cumulative_count` | `mean_cumulative_count` |
| assessments | `event_free_by_assessment` | `turnbull` |

- **Request:** `times` (where the curves are read), `quantile_type`, `interval`, `design_assumptions`,
  `failure_policy`, and optionally `endpoint`, `stratify` and `select` (baseline covariates only).
- **Risk sets:** a subject counts at risk only while it was seen at risk: after its entry, outside its
  gaps, up to its event or the end of its follow-up. An early event of a late-entry study therefore has a
  small risk set, reported at each time as `at_risk`.
- **Causes:** a cause's incidence lets the others compete. It is never one minus the cause's own
  Kaplan-Meier curve.
- **Recurrent events:** each time's events over the number then at risk, summed. The unit is the subject;
  the interval comes from replicates of whole subjects, never from pooled events.
- **Assessed events:** Turnbull's estimate puts its mass on the innermost intervals and says nothing of
  where inside one an event fell. The observed curve and the replicates are therefore reported as bounds
  (`observed_bounds`, `lower`, `upper`) with no median where they differ. No event time is imputed: a
  Kaplan-Meier curve at the upper visits would sit too high.
- **The simulation:** `mantra simulate` draws whole histories (every recurrence, the cause, the visit that
  finds the event) under the entry law it was given, which the summary repeats as `simulated_under`.
- **Refused by name:** assessments together with an entry or risk gaps, for which no estimator is
  implemented here.
- **Summary:** `mantra.event-process-vpc-summary/v1alpha1`; `mantra plot vpc` draws it.
  `validation/tte_processes/` is the evidence.

## Derived-metric checks: `mantra.derived-metric-vpc-request/v1alpha2`

`v1alpha2` adds `scores`: composite item scores (`mantra.score-definition/v1alpha1`, issue #422),
each scored from the recorded categories on the observed side and from the drawn categories in each
replicate, then read by `derived` and the views as an endpoint of its own. Its rules are in
`docs/composite-scores.md`. A `v1alpha1` request is still read, and may not declare `scores`.

Quantities derived from the records, rather than the records themselves, are checked against the same
quantities derived from each replicate: a change from baseline, a responder at an assessment, the time
to a threshold, an episode, Cmax, a time above a threshold. They are declared in the derived-metric
vocabulary (`docs/derived-metrics.md`; `mantra_model::metric_contract`), never in the model, and computed
by the derived-metric engine's own sampled reduction
(`mantra_engine::derived_metrics::sampled_profile::metrics_on_visits`), the same code the derived-metric
reports run on an `observed_outcome` schedule.

```json
{"schema_version": "mantra.derived-metric-vpc-request/v1alpha2",
 "derived": [{"endpoint": "BIO", "interpolation": "linear_trapezoid",
              "series": [{"id": "pct", "transform": {"kind": "percent_change_from_reference", "direction": "increase",
                          "reference": {"kind": "observed_schedule_value", "time": 0.0}}}],
              "metrics": [{"id": "fall_25", "kind": "first_sustained_attainment", "sustained_for": 4.0,
                           "detection": "visit_time",
                           "condition": {"series": "pct", "comparison": "less_than_or_equal", "threshold": -25.0}}]}],
 "views": [{"kind": "incidence", "name": "fall_25", "times": [0, 4, 8, 12, 24],
            "event": {"name": "25% fall held 4 h", "source": {"kind": "metric", "metric": "fall_25"}},
            "competing": [{"name": "dropout", "source": {"kind": "endpoint_event_time", "endpoint": "DROP"}}]}],
 "follow_up_ends_at": ["DROP"], "quantile_type": "type7", "interval": 0.9,
 "design_assumptions": "...", "failure_policy": "keep_in_denominator"}
```

- **What is derived:** `derived` lists, per endpoint, its declared `series` and `metrics` and the
  `interpolation` between visits, checked by the derived-metric request's own rules. Metric ids are unique
  over the request. A derived endpoint is continuous or discrete; a time-to-event endpoint is refused
  (its record is an event time, which an incidence view reads).
- **Visits:** a subject's visits of an endpoint are its records observed or censored at a limit, in time
  order; missing and excluded records are not visits on either side. A censored visit is known to lie
  beyond its limit, as an `observed_outcome` sample removed under `drop_flagged` is, so it settles a
  condition where the limit lies on the right side of its threshold and leaves it unknown otherwise.
  `simulated_lloq` censors simulated values below it, as the observed records' limits censor theirs.
- **No residual-free trajectory:** a recorded visit has none behind it, so a `trajectory_value`
  reference and `probability_of_condition` are refused by name; a change from baseline reads the visit
  itself (`observed_schedule_value`), a declared covariate or a declared series.
- **One subject at a time:** every metric is computed for each observed subject and for the same
  subject in each replicate, each metric on its own, so a metric that cannot run for a subject (a time
  its schedule does not have) fails alone. `metrics` in the summary counts every metric's results by
  status (`ok`, `indeterminate`, `empty_window`, ..., `failed` with the first reason): the
  denominators.
- **Follow-up:** `follow_up_ends_at` names time-to-event endpoints (death, dropout) whose event ends a
  subject's follow-up: no visit after it is read, observed or simulated. The simulation draws each
  endpoint independently given the random effects, so without it a simulated subject would be read past
  its own simulated dropout. An event a metric could no longer see is censored at the terminal event
  where every visit it read settles its condition, and at the terminal event where the endpoint had no
  visit before it.
  A simulation that already ended follow-up there (`simulate --follow-up-ends-at`, issue #401) gives the
  same summary; one that did is refused where the request does not name the same endpoint.
- **The simulated design:** each simulated subject's visits are its own records in the simulation. A
  simulation of the observed design gives every replicate the observed visits; where dropout depends
  on what is compared, the observed visit schedule then carries it into every replicate (an observed
  high-exposure subject who dropped out early takes its short schedule into each replicate, where its
  exposure is drawn afresh). Simulating the planned design (every visit a subject would have had) with
  the dropout ending follow-up removes that: the summary records both visit counts (`visits`) and says
  which it was. `validation/vpc/README.md` shows the two side by side.
- **Selection and strata:** `select` takes baseline covariate conditions only; `stratify` is per
  subject, as elsewhere.

Each view names one comparison:

- **`series {endpoint, series, x, binning, quantiles, minimum_records}`:** a declared series (or the
  endpoint's own values) at every visit, compared as an ordinary VPC of its quantiles with the continuous
  check's binning and binless smoothing; its summary is a `mantra.vpc-summary/v1alpha1` whose
  `endpoint` is the view's name. It compares records: the observed records and the same records'
  simulated values; a record after the simulated subject's end of follow-up is not compared
  (`simulated_unfollowed`, not a failure). The endpoint's own values keep their censoring on both
  sides, at the limit the endpoint group declares (`simulated_lloq`), as in the continuous check. A
  derived value that is unknown (a censored visit or reference) is not compared and is counted: on the
  observed side as `unknown_values`, on the simulated side as `simulated_undefined`, never as a failed
  simulation.
- **`incidence {event, competing, times, administrative_censoring}`:** the cumulative incidence of
  `event` read at `times`. An event is a derived event-time metric (`first_attainment`,
  `first_sustained_attainment`, `time_to_condition`), the start of the first counted episode of an
  `episodes` metric (hysteresis by `exit_threshold`, `minimum_dwell`, the prevalence convention), a model
  time-to-event endpoint (`endpoint_event_time`), or the first of several (`first_of`: the earliest
  event, right-censored at the earliest censoring where that comes first). One event is Kaplan-Meier,
  reported as `1 - S`; with `competing` events each cause's incidence is Aalen-Johansen,
  `F_k(t_j) = F_k(t_{j-1}) + S(t_{j-1}) d_kj / n_j`, never `1 - KM` of a cause with the others
  censored. A condition already met at the first visit under `prevalent: already_met` leaves the
  subject out of the risk set (counted as prevalent, and the observed share against the replicates'),
  an outcome the records do not settle is counted as indeterminate, and interval detection is refused
  by name (it needs a Turnbull estimator). A curve is undefined beyond its largest time unless no
  subject is left event-free.
- **`proportion {metric}`:** the share of subjects whose indicator (`condition_at_time`,
  `any_condition`, `all_condition`) holds, of those it is decided for; undecided and failed subjects are
  counted.
- **`distribution {metric, quantiles}`:** the declared quantiles over subjects of a scalar, time,
  fraction or count metric (Cmax, an AUC, a duration above a threshold, an episode count), each against
  the replicates' interval of the same quantile; subjects without a value are counted.
- **`comparison {metric, statistics, minimum_subjects}`** (issue #486; a `v1alpha3` request): the same
  scalar, time, fraction or count, read two ways, as `mantra nca-check` reads a dose profile's
  (`docs/nca-check.md`; one implementation, `comparison.rs`).
  - **Each subject among its own simulations.** The simulated median and interval, and the percentile of
    the observed value: the defined replicates below it plus half of those equal to it, over those
    defined. The tied and defined counts are kept, and a subject with no percentile says why.
  - **Each statistic among the replicates.** A `quantile`, `mean` or `geometric_mean` over the subjects,
    formed within each replicate and only then summarized across them; subjects are never pooled across
    replicates. Every replicate's value is kept under its number, or the reason it has none: fewer than
    `minimum_subjects` with a value, or a geometric mean of a value not positive.
  - **Refused by name:** an indicator, an event time or a series (each has its own view), a geometric
    mean of a time, and the view in an older request.
  - **Counts.** Attempted and defined subjects and subject-replicates per stratum, with every reason. A
    failed simulation is `simulation_absent`; every other reason is the metric's own status.

  A percentile is one subject's place under the model, not a test. Under the right model, percentiles of a
  continuous metric are close to uniform over subjects; tied percentiles of a count are not.

Ordinal and count responders by visit are a categorical check with `statistic: at_least`; "ever reached
level k" is a `first_attainment` of `>= k` as an incidence. Every interval is the replicates' median and
`interval`, Hyndman-Fan type `quantile_type`.

- **Summary:** `mantra.derived-metric-vpc-summary/v1alpha1` (`v1alpha2` with a `comparison` view): the request, the resolved metrics, each
  view's comparison, every metric's statuses, the subjects, absent subject-replicates, follow-up ended
  per side and the visit counts.

## The figure

`mantra plot vpc SUMMARY` draws, per stratum: each simulated percentile's interval as a ribbon (the
outer percentiles one colour, the median another), the replicates' median of each percentile dashed in
its ribbon's colour, and the observed percentiles in ink with their points; `--points` adds the compared
records beneath, faint. A stratified check is one panel per stratum, or with `--layout overlay` one panel with
the strata told apart by colour. A corrected check is titled as one. `--censored-fraction` draws the
fraction below the limit instead. `--y-scale log10` (issue #395) draws y on a log scale, as a
concentration usually is read: a terminal phase, a secondary peak or the records near a limit are no
longer flattened against zero. A percentile, interval bound or record at or below zero has no place
on it: the renderer leaves it out and counts it per layer and panel in a note, and nothing is
clipped (an additive error's lower interval bounds often fall there). The option is refused with
`--censored-fraction` and for a categorical, Kaplan-Meier or derived-metric check, whose proportions
and probabilities are zero where nothing happened. The notes say which percentiles are undefined where, the design
assumptions, whether the check is fixed-estimate, and each interval's definition; a theme's `notes:
count|hidden` keeps them in the metadata only.

For a categorical check `mantra plot vpc` draws a panel per category: the replicates' interval of the
proportion as a ribbon, their median dashed, the observed proportion with its points (a binless
check draws curves at its grid points, without points, and states its smoothing in the notes). Strata
are rows of panels, or overlaid in colours with `--layout overlay`. For a Kaplan-Meier check it draws the observed
curve as a step function to its last time over the replicates' interval and median at the declared
times. Strata are panels, or overlaid with `--layout overlay`.

For a derived-metric check `mantra plot vpc SUMMARY --view NAME` draws one view (the first where none is
named): a series view as a continuous VPC; an incidence as each cause's observed step function over the
replicates' interval and median, a panel per cause and strata as rows (or overlaid); a proportion or a
distribution as the replicates' interval as whiskers with their median and the observed statistic as
points, per stratum or per quantile. A comparison draws each statistic's replicate values as a histogram
with their interval and the observed statistic as a line, a panel per statistic and stratum. With
`--percentiles` it draws the subjects' percentiles against the uniform density instead, and leaves that line
out where subjects tie with their simulations.

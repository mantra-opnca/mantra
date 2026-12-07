# MBMA: aggregate records and aggregate likelihoods (issue #206)

Meta-analysis of summary data scores records that **summarize an underlying sample** rather than
being one observation of it. This directory holds the evidence for that capability, which is being
landed in stages.

| Stage | Scope | Status |
|---|---|---|
| 1 | Typed substrate: the `aggregate_observation` event kind, the `summary_statistics` declaration, the `aggregate` record state, and the explicit rejection of every mismatched record/likelihood pairing | **Complete** |
| 2 | Event-declared `n`: the `summary`/`has_summary` data leaves, `Prediction::summary`, record-aware Fisher weights, and `sample_size_scaled` reading `n` from the record instead of the model | **Complete** |
| 3 | The general `aggregate_likelihood` kind: a term list over the record's reported quantities, each term any existing likelihood with its `observation` leaf rebound | **Complete** |
| 4a | The named `mbma_truncated_summary` composite: a reported mean scored against truncated moments jointly with the censored count | **Complete** |
| 4b | `mbma_order_statistic_summary`: the exact order-statistic likelihood for a reported median and IQR, on the **continuous-rank** convention `r = p(n+1)` (decided by the project owner) | **Complete** |
| 5 | **Parameter recovery** through the default `Rtr`, from independently generated underlying samples, with the naive alternatives as controls | **Complete** — the primary evidence; see "Recovery" below |
| 6 | Numerical-approximation evidence: a committed scipy/Monte-Carlo grid bounding 4a's central-limit approximation as a function of `k` and the censored fraction, with generated tables and figures | **Complete** — secondary to recovery; see "The central-limit approximation" below |
| 7 | `when` guards on aggregate terms and composites usable *as* terms, so one endpoint scores a meta-analysis whose trials reported different summaries; the worked indirect-response biomarker example | **Complete** — see "A biomarker meta-analysis" below |

The kinds themselves are documented, with their formulas and scope, in
[`docs/likelihood-library.md`](../../docs/likelihood-library.md) ("Aggregate likelihoods" and
"Sample-size-scaled likelihoods (MBMA)"); the record and leaf contracts are in
[`docs/model-ir.md`](../../docs/model-ir.md) and the declaration in
[`docs/data-binding.md`](../../docs/data-binding.md).

## Stage 1–2 evidence (every commit)

- **The record is its own state.** `crates/mantra-engine/tests/aggregate_records.rs`'s
  `kernels_carry_an_aggregate_record_as_its_own_prediction_state` drives an aggregate record
  through the kernels and the sensitivity pass and checks it arrives as
  `PredictionRecordState::Aggregate` with its reported value. Every rejection below would be
  vacuous if this state were quietly collapsed into `Observed`, so it is checked first and
  separately.
- **Mismatched pairings are rejected in both directions, by name.**
  `every_scoring_path_rejects_an_aggregate_record_under_a_per_observation_likelihood` drives
  `observation_nll_for_plan`, `conditional_nll`, `conditional_nll_gradient_hessian` and
  `subject_data_fisher_information`; `an_aggregate_endpoint_rejects_an_ordinary_record` checks the
  converse. A path that forgot the guard would return a *finite* number computed on the wrong
  scale, which no finiteness assertion could catch.
- **The declared `n` reaches the likelihood and changes the answer.**
  `an_event_declared_sample_size_scales_the_reported_mean_variance` checks the contribution against
  a hand-computed `V(pred)/n` at two sample sizes and asserts the two differ — a constant-`n`
  implementation returns the same number for both.
- **Simulation is on the summary's scale.** `simulation_draws_an_aggregate_record_on_the_summary_scale`
  draws 200 records at `n = 4` and at `n = 64` and checks the spread ratio is `sqrt(64/4) = 4`. A
  sampler that drew from the per-observation residual model would give a ratio of 1.
- **Declared values are typed, never inferred.** `crates/mantra-data/src/lib.rs`'s
  `aggregate_statistics_reject_undeclared_inferred_or_out_of_bounds_values` covers an undeclared
  statistic, an absent one (absence is never read as missing), an undeclared missing state, a
  forbidden-missingness statistic declared missing, a value outside its declared domain (never
  clamped), a record with nothing to score, and a reported value carrying censoring limits;
  `summary_statistic_declarations_must_be_numeric` rejects marker and categorical declarations, and
  `summary_statistics_enter_the_semantic_fingerprint_without_disturbing_other_documents` checks two
  documents differing only in a reported `n` hash differently while a document declaring none keeps
  its pre-#206 fingerprint (re-derived by hand, so an empty key silently joining the hash fails).
- **Parameter recovery through the default `Rtr`.** `crates/mantra-fit/tests/support/library_recovery.rs`'s
  `sample_size_scaled` scenario now generates aggregate records whose `n` cycles over
  `[12, 24, 6, 36, 18, 9]`, so each record's precision differs by up to a factor of 6 and a
  constant-`n` fit cannot recover `SIGMA_PROP`. Results are in
  [`validation/likelihood/`](../likelihood/README.md)'s generated recovery table.
- **CLI smoke.** `fixtures/one_compartment_sample_size_scaled.{model,events}.json` — a
  `proportional_normal` error with event-declared `n`, including one record whose reported summary
  is itself below a reporting limit — exercises `inspect-model`, `simulate`,
  `evaluate-population`, `information` and `diagnostics`.

## Stage 3 evidence (every commit)

`crates/mantra-engine/tests/aggregate_likelihood.rs` tests the *generality* claim rather than one
worked formula:

| Invariant | Oracle |
|---|---|
| The terms' contributions sum | A joint density computed by hand from its three factors, over a term list mixing a `custom` Gaussian, a library `gamma` and a hand-written binomial — no single code path satisfies all three by accident |
| The rebinding is real | Changing `sd` alone moves only the dispersion term; changing `n_censored` alone moves only the count term |
| The sum is a chain-rule factorization, not a product of marginals | The count term reads `n`, the mean term's statistic: changing `n` moves the joint by strictly more than it moves the mean-only model |
| One `custom` term is the general one-expression form | The same density written as one term and as two agrees to 1e-9 |
| The derivative contract is the existing `custom` AD tape | Exact gradient and Hessian vs. finite differences of the composed objective |
| Expected information combines over terms | `ClosedForm` when every term has a weight; `MonteCarloScore` when a prediction-reading term has none; a term that does not read the prediction contributes exactly zero and does not drag the aggregate off the closed-form path |
| Structural rejections | Empty term list, duplicate term id, nested `aggregate_likelihood`, and a term kind with no expression form, each by name |

`ln Gamma` in the expectations is summed directly as `ln 1 + ... + ln(k-1)` (every argument is an
integer), so the expectation never routes through the production `lgamma` expression it checks.

## Stage 4a evidence (every commit)

`crates/mantra-engine/tests/mbma_truncated_summary.rs`. Every expectation is derived independently
of the production expression builder: the truncated moments by **direct Simpson integration** of the
truncated density over a 400k-point grid (not from the inverse-Mills closed form the production
expressions are built from), the count factor from a hand-summed binomial, and the Fisher weights by
numerically differentiating those integrated moments.

| Invariant | Oracle | Negative control |
|---|---|---|
| The mean term scores the reported mean against the *truncated* moments, and the count factor is scored alongside it | Numerically integrated $(\mu_T, \sigma_T^2)$ + hand-summed $\ln\binom{n}{m}$, agreeing to 2e-4 relative on a fixture placed where truncation bites ($c$ within $2\sigma$ of the prediction) | The naive $N(\text{pred}, \sigma^2/n)$ with no count term, which must differ by more than 1 nat |
| No censoring reduces *exactly* to the plain sample-size scaling | Hand-computed $N(\text{pred}, \sigma^2/n)$ to 1e-10, and the `sample_size_scaled` kind spelled out separately to 1e-10 | — |
| The truncation correction is continuous, not a discontinuity at $m = 0$ | The gap to the uncensored model shrinks monotonically over $m = 40, 10, 2, 0$ at $n = 200$ | — |
| The declared Fisher weight is the terms' sum and equals $E[\text{score}^2]$ | $(\mathrm{d}\mu_T/\mathrm{d}p)^2/V + \tfrac12 (V'/V)^2$ and $n(\mathrm{d}p/\mathrm{d}\text{pred})^2/(p(1-p))$, both finite-differenced from the integrated moments, agreeing to 5e-3 relative | The uncensored $n/\sigma^2$, which must differ by more than 5% |
| The exact derivative contract rides the `custom` AD tape | Exact gradient and Hessian vs. finite differences of the composed objective | — |
| A prediction-dependent $\sigma$ is rejected by name | `proportional_normal` and `combined_sd_normal` both name `sigma'(pred)` in the error | — |

## Recovery (every commit via `just check`) — the primary evidence

`crates/mantra-fit/tests/mbma_recovery.rs`. Everything above checks that the expression tree
computes the density it claims to; this checks the density is the *right* one — that fitting it to
data generated by the process it describes returns the parameters that generated them.

The generator is deliberately **not** production simulation. It draws each timepoint's underlying
sample itself (`n` normal deviates around that subject's own prediction, `n` cycling over
`[18, 40, 12, 60, 25]`), censors at the reporting threshold, and summarizes what survives — the
study's own reporting step, with its own xorshift/Box–Muller RNG. So the data owe nothing to the
likelihood being fitted, and a likelihood with the truncation correction wrong would be fitting
misspecified data and would show it. 60 subjects, 5 timepoints, lognormal IIV on clearance, fits
started 2.2x off on `sigma` and 1.6x/0.8x off on `CL`/`V`. The `(small samples)` row repeats the
truncated composite over `[4, 6, 3, 8, 5]` instead, where censoring leaves several records standing
on one or two retained observations — the worst corner of the stage-6 grid, and the operational test
of its finding that the approximation costs efficiency rather than consistency.

The naive control is what makes this evidence rather than a smoke test: ignoring that part of each
sample was censored inflates the estimated per-observation SD several-fold (the naive control row of the table below) on exactly
the data the composite recovers from. Every fit is required to reach a stationary point
(gradient norm < 1e-2) through the **default `Rtr`**, not a fallback optimizer.

The measured numbers, figures and tables below are generated by `just mbma-evidence-full` (report:
[`reports/evidence.json`](reports/evidence.json), rendered by `validation/scripts/plot_mbma.py`);
the generator, oracles and model builders live in `crates/mantra-fit/tests/support/mbma.rs`, shared
with the every-commit test so both run identical code. Issue #224 moved this on demand out of `just
validation`'s inline path (the recovery fits above dominate its cost) since `mbma_recovery.rs` already
asserts the identical recovery claims every commit via `just check` — nothing in the generated
block is typed by hand, but it is no longer regenerated by `just validation` itself.

<!-- evidence:start -->
### Recovery through the default `Rtr`

Cohorts are generated independently of the engine — each timepoint's underlying sample drawn, censored at the reporting threshold and summarised by the generator's own RNG — then fitted from a start 2.2x off on $\sigma$ and 1.6x/0.8x off on $CL$/$V$. The control is the same likelihood a modeller reaches for by default, fitted to the *same* data.

| model | $\sigma$ (truth 0.45) | rel. err | $CL$ (truth 4) | rel. err | converged | max ‖grad‖ |
|---|--:|--:|--:|--:|:-:|--:|
| `mbma_truncated_summary` | 0.4567 | +1.5% | 3.850 | -3.7% | 5/5 | 7.8e-06 |
| **sample_size_scaled (naive control)** | 1.2658 | +181.3% | 3.361 | -16.0% | 5/5 | 6.2e-06 |
| `mbma_truncated_summary (small samples)` | 0.4632 | +2.9% | 4.063 | +1.6% | 5/5 | 5.3e-06 |
| `mbma_order_statistic_summary` | 0.4457 | -1.0% | 4.013 | +0.3% | 5/5 | 4.6e-06 |
| `mean + SD as two terms` | 0.4478 | -0.5% | 4.072 | +1.8% | 3/3 | 6.5e-06 |

![Recovery](assets/mbma-recovery.png)

### The truncated moments vs. direct integration

Over censored fractions from 0% to 70%, the moments the composite scores the reported mean against agree with the same moments obtained by direct Simpson integration of the truncated density (not the inverse-Mills closed form they are built from) to 9.4e-14 on the mean and 1.4e-11 on the variance.

![Truncated moments](assets/mbma-truncated-moments.png)

### The order-statistic density

The continuous-rank convention $r = p(n+1)$ keeps the density **proper**: it integrates to one to 1.0e-14 across $n$, at non-integer ranks as well as integer ones. Where the rank is an integer it equals the discrete order-statistic density built from explicit factorials (to 2.1e-13), and it matches a 120,000-draw Monte Carlo histogram within 2.0 binomial standard errors.

![Order statistics](assets/mbma-order-statistics.png)

### The central-limit approximation of the reported mean

`mbma_truncated_summary` scores the reported mean as $\bar Y \mid m \sim N(\mu_T, \sigma_T^2/k)$. Conditional on $m$ the retained observations are exactly i.i.d. from the truncated law, so *both of those moments are exact*; the approximation is only that the mean of $k$ skewed draws is treated as normal. At every one of the 49 grid points of [`fixtures/clt_grid.json`](fixtures/clt_grid.json) the production expression tree reproduces `scipy`'s negative log likelihood for the whole record — the exact binomial count factor and the approximate mean factor, the latter carrying the $\ln\sigma$ Jacobian the former must not — to 4.5e-13, and the truncated moments to 1.4e-14 relative. So what is bounded below is what MANTRA ships.

**The approximation costs no consistency.** Because $E[\bar Y \mid m] = \mu_T$ and $\mathrm{Var}(\bar Y \mid m) = \sigma_T^2/k$ hold exactly, the composite is a moment-matched quasi-likelihood and its score has mean zero at the truth for *any* $k$ and any censored fraction. Measured over 200,000 draws per grid point, the largest deviation anywhere on the grid is 2.1 Monte Carlo standard errors. What is lost is the information equality: $B = \mathrm{Var}(\text{score})$ drifts away from $A = E[-\text{Hessian}]$, so a standard error read off the composite's own curvature is wrong by $\sqrt{B/A}$.

| censored fraction | $\gamma_1(\bar Y)$ at $k=2$ | KS at $k=2$ | noise floor | $\sqrt{B/A}$ at $k=2$ | smallest grid $k$ with $\sqrt{B/A} < 1.05$ | KS rate | $B/A - 1$ rate |
|--:|--:|--:|--:|--:|:-:|--:|--:|
| 0% | 0.000 | 0.0012 | 0.0014 | 1.001 | 2 | exact | exact |
| 10% | 0.337 | 0.0235 | 0.0014 | 1.103 | 10 | $k^{-0.45}$ | $k^{-0.57}$ |
| 20% | 0.465 | 0.0329 | 0.0017 | 1.151 | 20 | $k^{-0.58}$ | $k^{-0.70}$ |
| 30% | 0.558 | 0.0394 | 0.0020 | 1.183 | 20 | $k^{-0.45}$ | $k^{-0.76}$ |
| 50% | 0.704 | 0.0511 | 0.0022 | 1.250 | 20 | $k^{-0.52}$ | $k^{-0.87}$ |
| 70% | 0.832 | 0.0607 | 0.0017 | 1.307 | 20 | $k^{-0.51}$ | $k^{-0.90}$ |
| 90% | 0.981 | 0.0712 | 0.0021 | 1.374 | 20 | $k^{-0.51}$ | $k^{-0.94}$ |

With nothing censored the truncated law *is* the normal, and the row measures the grid's own Monte Carlo noise floor rather than an error. Elsewhere the distance falls off as $k^{-1/2}$, and the information misstatement between $k^{-1/2}$ and $k^{-1}$ — its skewness and excess-kurtosis terms — tending to the latter under heavy censoring, where the kurtosis dominates. Both rates are asserted, not eyeballed, so a column that had degenerated into sampling noise would fail rather than render. The worst case on the grid is $k = 2$ at 90% censoring: the 99th percentile of the reported mean is misplaced by 0.65 of its own SD and a model-based standard error is understated by a factor 1.37. From $k \ge 20$ retained observations the misstatement is under 5% at every censored fraction in the grid.

![Central-limit approximation](assets/mbma-clt-approximation.png)

The operational check is the `mbma_truncated_summary (small samples)` row of the recovery table above: 5 cohorts whose reported means stand on samples of `[4, 6, 3, 8, 5]` before censoring — so several records retain one or two observations, the worst corner of this grid — still recover $\sigma$ to +2.9% and $CL$ to +1.6%, which is what the unbiased score predicts.
<!-- evidence:end -->

## A reported dispersion: its own term, beside the mean

The composites score a reported mean (or median and IQR). A reported **SD** is scored as its own
contribution rather than as half of a bivariate density — which is what sidesteps the
`Cov(Ybar, S^2)` truncation induces: the author declares a conditional independence explicitly
instead of a joint form being assumed on their behalf. Under no censoring the sample mean and SD of a
normal sample really are independent, so that factorization is exact there; under truncation it is an
approximation opted into.

The spelling is a second **term**, not a second endpoint. Endpoints must own disjoint residual
parameters (issue #46), so a `reported_mean` endpoint and a `reported_sd` endpoint cannot share the
`SIGMA_ADD` they are both informative about — the compiler rejects that by name, which
`two_endpoints_cannot_share_the_dispersion_they_both_inform` pins. Terms of one
`aggregate_likelihood` share the endpoint's parameters, so a mean term and a dispersion term over the
same record do exactly the intended thing, and recover `SIGMA_ADD` (the `mean + SD as two terms` row of the recovery table above). The
dispersion term reads no `prediction`, so it contributes exactly zero expected information about it
and the aggregate stays closed-form.

## Stage 7: one endpoint, several reporting styles

A meta-analysis is rarely reported one way. Some trials publish a mean, an SD and a count below the
assay's limit; others publish a median and an interquartile range. Both describe the same endpoint
with the same between-patient SD, so they cannot be split across two endpoints — endpoints own
disjoint residual parameters (issue #46), and that is the same constraint the dispersion note above
records.

What makes one endpoint score both is a **guard**: `when`, an optional data-only expression on an
aggregate term. The term contributes where the guard is positive and exactly zero elsewhere, so a
term guarded on `has_summary("sd")` scores the trials that reported a mean and one guarded on
`has_summary("q1")` scores the trials that reported quartiles. `select` evaluates only the branch it
takes, so a guarded term never reads a statistic its record does not carry, and a trial that did not
publish a summary declares it **missing** rather than omitting the key — absence is still an error.

Two smaller pieces make that usable rather than merely possible. A named composite may be a
**term**: `mbma_truncated_summary` and `mbma_order_statistic_summary` are already term lists, so
they lower into the outer list rather than nesting, carrying the outer guard onto each spliced term.
And because every term may be guarded, a record no guard matches would sum to exactly zero — a
negative log-likelihood of zero is a probability of one, which would *flatter* a fit whose guards
missed a reporting style — so the desugaring makes such a record `-ln 0` instead.

### Stage 7 evidence (every commit)

`crates/mantra-engine/tests/aggregate_term_guards.rs`:

| Invariant | Oracle | Negative control |
|---|---|---|
| A guarded term contributes its own density where its guard holds, and nothing elsewhere | Two hand-computed Gaussians, one per reporting style, differing by more than a nat | A guard that leaked gives their *sum*, which matches neither |
| A guarded term never evaluates on a record that cannot supply what it reads | A term dividing by `q1` stays finite on a record that reports no `q1` | — |
| A record no guard matches is not scored as certain | The contribution must be non-finite, never zero | Zero is the failure this exists to catch |
| A guard is a property of the data | A guard reading a parameter is rejected by name | — |
| A composite means the same thing as a term as it does alone | Each record scored by the guarded composite equals the standalone composite's answer to 1e-12 | The two composites disagree by more than a nat, so one running for both records fails |
| A composite term binds the record's own value | An `observation` naming a statistic is rejected by name | — |
| The committed worked example stays scorable | The biomarker fixture scores finitely, and widening every reported IQR or halving every below-limit count both move the objective | A reporting style that stopped being scored moves nothing |

<!-- example:start -->
### A biomarker meta-analysis whose trials reported different summaries

20 published arms across 4 trials of a drug that suppresses production of a biomarker: an indirect-response model `dR/dt = KOUT*(R0*IC50/(IC50 + Drug) - R)` on a drug with known PK. 50 of the 100 published summaries are a **mean and SD**, 50 are a **median and interquartile range**, and every one of them reports how many patients fell below that trial's own assay limit — up to 74% of an arm in the trials reporting means and 24% in those reporting quartiles. The two styles describe the same biomarker with the same between-patient SD, so they cannot be split across two endpoints (issue #46); one `aggregate_likelihood` scores both, each term guarded on the reporting style it describes:

| term | guard | what it scores |
|---|---|---|
| `reported_mean` | `has_summary("sd")` | `mbma_truncated_summary`: the reported mean against the truncated moments, jointly with the count below the limit |
| `reported_quartiles` | `has_summary("q1")` | `mbma_order_statistic_summary`: the exact joint density of the reported median and quartiles |
| `quartile_trial_blq_count` | `has_summary("q1")` | a hand-written `custom` term: the count below the limit **conditional on the reported first quartile**, exactly `Binomial(0.25(n+1) - 1, F(c)/F(q1))` |

The first two are the named composites used as *terms* — they lower into the outer list rather than nesting. The third is the general mechanism doing what no named kind covers: the unconditional `Binomial(n, F(c))` would double-count what the quartiles already say, and conditioning on `q1` is what makes the factorization exact.

The patient-level data are drawn and summarised by [`generate_mbma_biomarker_trials.py`](../scripts/generate_mbma_biomarker_trials.py) with scipy, never by MANTRA's own simulation, then fitted through the default `Rtr` from a start 2.0x off on $K_{out}$ and 0.33x off on $IC_{50}$.

| parameter | truth | start | fitted | rel. err | control | rel. err |
|---|--:|--:|--:|--:|--:|--:|
| `R0` | 100 | 135 | 99.72 | -0.3% | 99.4 | -0.6% |
| `KOUT` | 0.35 | 0.7 | 0.3515 | +0.4% | 0.3356 | -4.1% |
| `IC50` | 60 | 20 | 58.85 | -1.9% | 63.22 | +5.4% |
| `SIGMA_ADD` | 12 | 22 | 11.66 | -2.8% | 19.88 | +65.7% |
| `OMEGA_R0` | 0.15 | 0.22 | 0.1427 | -4.9% | 0.1418 | -5.5% |

The control is the same structural model and the same data scored the way standard practice scores them: every published value read as a plain mean of `n` patients — the medians included, as the Wan/Luo conversion would — with no correction for the patients below each assay's limit. It recovers the structural parameters passably and the between-patient SD at +65.7%, because that is the parameter both corrections bear on.

![Biomarker meta-analysis](assets/mbma-biomarker-meta-analysis.png)
<!-- example:end -->

**Trial-level variability (issue #81 axis 1).** The 20 arms above draw their `ETA_R0` baseline
independently even within a trial — real between-trial heterogeneity is not modeled at all here.
A separate scenario, `biomarker_meta_analysis.trial_nested.*` (own model, own redrawn events,
`generate_mbma_biomarker_trials.py`), nests the same 20 arms under their 4 trials via a genuine
trial-level draw `KAPPA_TRIAL`, declared through a `TRIAL` categorical covariate and a group-level
random-effect block — the real meta-analysis scenario axis 1 was deferred to, reusing this worked
example rather than a toy (`validation/nested_random_effects/README.md`'s stage table). It is a
separate dataset and model, not a superset flag on this one, and the recovery table above stays
pinned to data with no trial-level component. The trial-nested fixture shows that the extended
model compiles and resolves group membership to exactly the right structure (4 groups of 5 arms
each) against the real population (`crates/mantra-engine/tests/aggregate_term_guards.rs`'s
`mbma_biomarker_trial_group_block_compiles_and_resolves_membership`). When this was written no
entry point ran a group-bearing plan; the group and group-chain fitters have since shipped (issue
#81, `validation/nested_random_effects/README.md`), and a recovery of this fixture through them
has not been run. Issue #207's study (`validation/aggregate_integration/`) is where arm means
under a study and an arm effect are scored, by a different objective.

## Stage 4: the derivation

The motivating composite is the joint likelihood of a reported mean and SD when part of the
underlying sample fell below a reporting threshold. With prediction $\mu$, per-observation SD
$\sigma$, threshold $c$, $m$ of $n$ censored and $k = n - m$ retained, and writing
$\alpha = (c-\mu)/\sigma$ and the inverse Mills ratio $\lambda = \phi(\alpha)/(1-\Phi(\alpha))$:

$$P(m \mid n) = \binom{n}{m}\,\Phi(\alpha)^{m}\,(1-\Phi(\alpha))^{k}$$
$$\mu_T = \mu + \sigma\lambda, \qquad \sigma_T^{2} = \sigma^{2}\,(1 + \alpha\lambda - \lambda^{2})$$
$$\bar Y \mid m \;\approx\; N\!\left(\mu_T,\ \sigma_T^{2}/k\right), \qquad \operatorname{Cov}(\bar Y, S^{2}) = \mu_{3,T}/k \neq 0$$

The non-zero $\operatorname{Cov}(\bar Y, S^2)$ is the substantive point: truncation breaks the
mean/variance independence that makes the uncensored case a clean product, so the composite is a
bivariate approximation with delta-method moments, not a product of two marginals. Bounding the
approximation in the first of those factors against `scipy.stats.truncnorm` is RQ2, answered under
"Stage 6" below.

Note what the $\approx$ is and is not. Conditional on $m$, the $k$ retained observations are
*exactly* i.i.d. draws from the truncated law, so $E[\bar Y \mid m] = \mu_T$ and
$\operatorname{Var}(\bar Y \mid m) = \sigma_T^2/k$ are exact statements, not approximations; and
$P(m \mid n)$ is an exact binomial. The only approximation in the shipped composite is that the mean
of $k$ *skewed* draws is scored as normal.

One identity worth recording, because it makes the mean term's Fisher weight closed-form rather
than a research question. Since $\mathrm{d}\lambda/\mathrm{d}\alpha = \lambda^{2} - \alpha\lambda$
and $\mathrm{d}\alpha/\mathrm{d}\mu = -1/\sigma$ for a homoscedastic $\sigma$,

$$\frac{\mathrm{d}\mu_T}{\mathrm{d}\mu} = 1 + \sigma(\lambda^{2}-\alpha\lambda)\left(-\frac{1}{\sigma}\right) = 1 + \alpha\lambda - \lambda^{2} = \frac{\sigma_T^{2}}{\sigma^{2}},$$

so the mean term's Gauss–Newton weight is
$(\mathrm{d}\mu_T/\mathrm{d}\mu)^{2}\,k/\sigma_T^{2} = k\,\sigma_T^{2}/\sigma^{4}$, which reduces to
$k/\sigma^{2}$ with no censoring. A heteroscedastic $\sigma(\mu)$ adds the usual
$\tfrac12 (V'/V)^2$ term, and whether the terms' weights then still sum to the composite's
$E[\text{score}^2]$ is RQ4.

Every branch is expressible in the existing registry (`log_ndtr` for $\Phi$ and $\ln\Phi$, `lgamma`
for the binomial coefficient, `select` on `n_censored` for the $m = 0$ and $m = n$ degenerate
cases — `select` evaluates only the taken branch, so the $k = 0$ division never runs), so the
composite is sugar over a stage-3 term list rather than new derivative code.

`mbma_truncated_summary` ships exactly this, restricted to a homoscedastic $\sigma$
(`additive_normal`): with a prediction-dependent $\sigma$, $\alpha$ depends on $\mu$ through
$\sigma$ as well as directly and the moments' derivatives pick up $\sigma'(\text{pred})$ terms that
have not been derived, so the other four normal-family kinds are rejected by name rather than
scored with a weight that omits them. It also scores the mean and the count only: a reported
dispersion additionally needs the non-zero $\operatorname{Cov}(\bar Y, S^2)$ above, so it is left to
be written as a further term by hand until that bivariate form is derived and bounded.

## Stage 4b: the derivation

For a reported **median and IQR**, the intended form is not the Wan/Luo moment conversion but the
*exact* joint density of the order statistics $X_{(r)} < X_{(s)} < X_{(t)}$ of $n$ i.i.d. draws,

$$f = \frac{n!}{(r-1)!\,(s-r-1)!\,(t-s-1)!\,(n-t)!}\,F_r^{\,r-1} f_r\,(F_s - F_r)^{s-r-1} f_s\,(F_t - F_s)^{t-s-1} f_t\,(1-F_t)^{n-t},$$

which is also expressible here (`lgamma` for the factorials, `log_ndtr` for $F$), and whose
$F_s - F_r$ differences are well separated for quartiles, so no stable $\ln(\Phi(b)-\Phi(a))$ leaf
is needed. How much the standard conversion loses against it is RQ5.

**The rank convention (decided: continuous ranks).** The ranks are functions of the *data* — about
$q(n+1)$, with `n` varying per record — and the expression grammar has no `ceil`/`floor`, so they
cannot be derived from `n` as integers inside a likelihood expression. Three resolutions were on the
table: continuous ranks $r = q(n+1)$, declared ranks as summary statistics, or a data-only
`floor`/`ceil` leaf. The project owner chose **continuous ranks**, and that turned out to be better
than an interpolation whose error needs bounding: writing $a_1 = r_1$, $a_i = r_i - r_{i-1}$,
$a_{k+1} = n - r_k + 1$, the parameters sum to exactly $n+1$ for **any** $n$, so the expression is
the exact $\mathrm{Dirichlet}(a_1, \ldots, a_{k+1})$ density of the spacings pushed through $F$.
It therefore **integrates to one** rather than being an unnormalized interpolation — which is the
headline test — and at an $n$ where the ranks happen to be integers it *is* the discrete joint
order-statistic density, not an approximation of it. For quartiles every $a_j$ is $(n+1)/4$.

## Stage 4b evidence (every commit)

`crates/mantra-engine/tests/mbma_order_statistic_summary.rs`:

| Invariant | Oracle | Negative control |
|---|---|---|
| The continuous-rank density is **proper** | Simpson integration over the reported quantile's range equals 1 to 2e-4 at $n = 9, 10, 23, 40$ — i.e. at non-integer ranks 5.5 and 20.5, the case the convention exists for, as well as integer 5 and 12 | A normalizer wrong by any factor of $n$ fails |
| At an integer rank it is the *discrete* density | The single order statistic's density from explicit factorials, to 1e-8 relative at five positions | — |
| The **joint** quartile density likewise | The three-quantile density from explicit factorials at $n = 7$ (ranks 2, 4, 6), to 1e-7 relative | — |
| It describes the sampling process it claims to | A 200k-draw Monte Carlo histogram of the 5th of 9 normal draws, compared bin-by-bin against the density *integrated across each bin* (a midpoint rule's $O(w^2)$ bias exceeds the sampling error at this precision), within 4 binomial standard errors | — |
| It is not standard practice | — | The Wan/Luo mean-and-SD conversion, which must differ by more than 1 nat; otherwise the kind has no reason to exist |
| Exact derivatives and the information contract | Gradient and Hessian vs. finite differences of the composed objective; `MonteCarloScore` declared | — |
| Data and declaration rejections | Out-of-order reported quantiles (a non-positive spacing); empty list, out-of-range probability, no or several value-bound quantiles, a statistic named twice | — |

$\Phi$ in the oracles is integrated by Simpson rather than taken from an `erf` approximation: A&S
7.1.26's ~1.5e-7 is not accurate enough once a density multiplies $\ln \Phi$ by $n$.

## Stage 6: bounding the central-limit approximation

`validation/scripts/generate_mbma_clt_grid.py` → `fixtures/clt_grid.json`, rendered into the
generated block above. The measured numbers are there; this section is what the measurement *means*.

**What is approximated.** Only the shape of $\bar Y \mid m$. The count factor is an exact binomial,
and conditional on $m$ the retained observations are exactly i.i.d. truncated normals, so the two
moments the composite states are exact. What is not exact is normality: the truncated law is skewed,
so $\bar Y$ carries skewness $\gamma_1/\sqrt{k}$ and excess kurtosis $\gamma_2/k$ that the normal
does not.

**Why that costs no consistency.** Write the mean factor's contribution as
$L = \tfrac12\ln(2\pi\sigma_T^2/k) + k(\bar y - \mu_T)^2 / (2\sigma_T^2)$. Its score is

$$\partial L = \tfrac12\,\partial\ln\sigma_T^2 \;-\; \frac{k(\bar y - \mu_T)}{\sigma_T^2}\,\partial\mu_T \;-\; \frac{k(\bar y - \mu_T)^2}{2\sigma_T^4}\,\partial\sigma_T^2,$$

and taking its expectation under the *exact* law, where $E[\bar Y - \mu_T] = 0$ and
$E[(\bar Y - \mu_T)^2] = \sigma_T^2/k$ hold exactly, the first and third terms cancel and
$E[\partial L] = 0$ — for any $k$, at any censored fraction. The composite is a moment-matched
quasi-likelihood: its estimating equation is unbiased at the truth even where the normal shape is
badly wrong. The grid measures that rather than asserting it (the largest deviation anywhere on the grid is reported in the generated block above), and the `mbma_truncated_summary (small samples)` recovery row is
the operational consequence.

**What it does cost** is the information equality. $B = \operatorname{Var}(\text{score})$ picks up
the skewness and kurtosis the normal omits while $A = E[-\text{Hessian}]$ does not, so a standard
error read off the composite's own curvature is wrong by $\sqrt{B/A}$ — by the factor the generated block above reports for the
grid's worst corner (fewest retained observations, heaviest censoring), and by less than the guidance threshold from the smallest $k$ it lists, at every censored fraction.

That is reported per parameter, one at a time, deliberately. A *single* reported mean makes $\mu$
and $\sigma$ nearly collinear — a joint shift holds $\mu_T$ and $\sigma_T^2$ almost fixed — so one
record's 2×2 sandwich is dominated by a near-null direction no fit leans on. The marginal ratio
$B_{ii}/A_{ii}$ is the well-posed statement, and a fit's total misstatement is a weighted average of
it over records. It also *bounds* the composite's, not just the mean factor's: the count factor is
correctly specified so its own $A$ and $B$ are equal, and since $E[\text{mean-factor score} \mid m] = 0$
the two factors' scores are uncorrelated, so $B - A$ for the composite is this factor's $B - A$ set
against a strictly larger $A$.

<!-- clt-invariants:start -->
| Invariant | Oracle | Negative control |
|---|---|---|
| The bound applies to the shipped expressions, not to a formula written twice | `examples/mbma_evidence.rs` evaluates the production tree at all 49 grid points × 3 probe positions and reproduces scipy's whole-record NLL to 4.5e-13 and the truncated moments to 1.4e-14 relative | The mean factor carries the $\ln\sigma$ Jacobian of the standardised grid and the count factor, a probability, must not: getting either wrong fails |
| With nothing censored the approximation is *exact* | KS distance at the Monte Carlo noise floor and $B/A$ within 0.011 of 1 at every $k$ | The noise floor is measured on draws from the normal itself, not assumed |
| The score is unbiased at the truth | 200k draws per point; worst deviation 2.1 standard errors | A composite that had truncation wrong would fail here first |
| The error falls off at the theoretical rates | KS as $k^{-1/2}$, the information misstatement between $k^{-1/2}$ (skewness) and $k^{-1}$ (kurtosis), fitted and asserted per censored fraction | A column that had degenerated into sampling noise has slope $\approx 0$ |
| The metric stands clear of its own noise | Total variation at $k = 2$ exceeds its noise floor by 5.4–20.7x over the censored fractions 10%–90% | — |
<!-- clt-invariants:end -->

**Not covered.** The grid bounds the mean factor. A reported dispersion written as a further term
inherits the same treatment on $S^2$, whose own approximation is not bounded here; that is the
$\operatorname{Cov}(\bar Y, S^2)$ scope note above, unchanged.

## Stage 5: the research questions

| RQ | Question | Oracle |
|---|---|---|
| RQ1 | Does summing term NLLs reproduce the exact joint likelihood? | Brute-force simulation of the underlying sample — *qualitatively answered*: recovery from independently drawn, censored samples succeeds where the naive model is badly biased (recovery table above) |
| RQ2 | Error of the $\bar Y$ approximation vs. $k$ and censored fraction | **Answered** (stage 6): `scipy.stats.truncnorm` + Monte Carlo. No consistency cost at any $k$; standard errors misstated by the factor the generated block above reports, largest at the fewest retained observations under the heaviest censoring. The $S^2$ half stays out of scope with the dispersion term |
| RQ3 | Does the binomial censored-count term carry information the truncated moments do not? | The composite with vs. without the term; *partly answered* by the recovery control |
| RQ4 | Do the terms' Fisher weights sum to $E[\text{score}^2]$ of the composite? | Quadrature / Monte Carlo score outer product |
| RQ5 | How much does the Wan/Luo median–IQR conversion lose against the exact order-statistic form? | 4b's density; a *qualitative* answer (they differ by more than 1 nat on a realistic record) is already committed, the magnitude as a function of `n` is not |
| RQ6 | Deferred, documented: `n` as a function of a covariate — out of scope per #188, that is ordinary covariate modeling | — |

## Known limitations

- CSV binding does not emit aggregate records; they are authored in the canonical event document.
  A summary-statistic column binding is separately scoped.
- `linearized_kappa` and `hidden_markov_likelihood` reject aggregate records explicitly.
- `monte_carlo_expected_fim` cannot rebuild an aggregate record from a simulated replicate.
- `mbma_truncated_summary` requires `additive_normal`, and scores the mean and count only — a
  reported dispersion is a further term (see above), and a prediction-dependent $\sigma$ must be
  authored in the term grammar by hand.
- `mbma_order_statistic_summary` declares `MonteCarloScore`, so the expected-FIM information kinds
  and the natural-gradient/Fisher-scoring optimizers reject it by name; the default `Rtr` fits it.
  A censored reported quantile is an explicit error, and its simulation keeps `custom`'s
  Gaussian-around-prediction draw rather than the order statistic's own distribution.
- The research questions below bound the *numerical approximation* rather than the capability, and
  are secondary to the recovery evidence above. RQ1/RQ3 are answered qualitatively by that evidence
  (the composite recovers where the naive model does not, so the count factor and the truncated
  moments both earn their place). RQ2 is answered by stage 6: the approximation costs no
  consistency, and misstates a model-based standard error by an amount that falls with the retained
  observations at any censored fraction (generated block above). RQ4 and RQ5's magnitudes remain unmeasured.
- With several guarded `value` terms, **simulation** draws every record from the first one's
  sampler, so simulating a mixed-reporting dataset puts every record on one style's scale; `E[Y]`
  for diagnostics does follow the guards. Nothing statically proves a guard set covers the data
  either — what is enforced is that a record no guard matches contributes `-ln 0` rather than zero.
- The biomarker example's conditional-binomial term is exact only while fewer than a quarter of an
  arm is below the assay limit, which is the same condition under which that arm could report a
  first quartile above the limit at all. Outside it the term's `lgamma` argument goes non-positive
  and the record is rejected rather than scored; the generator refuses to publish such a summary.
- Standard errors reported from `mbma_truncated_summary`'s own curvature are optimistic on records
  with few retained observations under heavy censoring (the grid's worst corner, reported above). MANTRA has
  no sandwich/robust covariance surface to correct that with; the grid says when it matters.

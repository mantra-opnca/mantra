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
| 6 | Numerical-approximation evidence: a committed scipy/Monte-Carlo grid bounding 4a's central-limit approximation as a function of `k` and the censored fraction, with generated tables and figures | **Not started** — secondary to recovery |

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

## Recovery (every commit) — the primary evidence

`crates/mantra-fit/tests/mbma_recovery.rs`. Everything above checks that the expression tree
computes the density it claims to; this checks the density is the *right* one — that fitting it to
data generated by the process it describes returns the parameters that generated them.

The generator is deliberately **not** production simulation. It draws each timepoint's underlying
sample itself (`n` normal deviates around that subject's own prediction, `n` cycling over
`[18, 40, 12, 60, 25]`), censors at the reporting threshold, and summarizes what survives — the
study's own reporting step, with its own xorshift/Box–Muller RNG. So the data owe nothing to the
likelihood being fitted, and a likelihood with the truncation correction wrong would be fitting
misspecified data and would show it. 60 subjects, 5 timepoints, lognormal IIV on clearance, fits
started 2.2x off on `sigma` and 1.6x/0.8x off on `CL`/`V`.

The naive control is what makes this evidence rather than a smoke test: ignoring that part of each
sample was censored inflates the estimated per-observation SD by a factor of nearly three on exactly
the data the composite recovers from. Every fit is required to reach a stationary point
(gradient norm < 1e-2) through the **default `Rtr`**, not a fallback optimizer.

The measured numbers, figures and tables below are generated by
`cargo run -p mantra-fit --example mbma_evidence` (report:
[`reports/evidence.json`](reports/evidence.json)) and rendered by
`validation/scripts/plot_mbma.py`; the generator, oracles and model builders live in
`crates/mantra-fit/tests/support/mbma.rs`, shared with the every-commit test so both run identical
code. Nothing in the generated block is typed by hand.

<!-- evidence:start -->
### Recovery through the default `Rtr`

Cohorts are generated independently of the engine — each timepoint's underlying sample drawn, censored at the reporting threshold and summarised by the generator's own RNG — then fitted from a start 2.2x off on $\sigma$ and 1.6x/0.8x off on $CL$/$V$. The control is the same likelihood a modeller reaches for by default, fitted to the *same* data.

| model | $\sigma$ (truth 0.45) | rel. err | $CL$ (truth 4) | rel. err | converged | max ‖grad‖ |
|---|--:|--:|--:|--:|:-:|--:|
| `mbma_truncated_summary` | 0.4567 | +1.5% | 3.850 | -3.7% | 5/5 | 7.8e-06 |
| **sample_size_scaled (naive control)** | 1.2658 | +181.3% | 3.361 | -16.0% | 5/5 | 6.1e-06 |
| `mbma_order_statistic_summary` | 0.4457 | -1.0% | 4.013 | +0.3% | 5/5 | 2.3e-06 |
| `mean + SD as two terms` | 0.4478 | -0.5% | 4.072 | +1.8% | 3/3 | 8.2e-06 |

![Recovery](assets/mbma-recovery.png)

### The truncated moments vs. direct integration

Over censored fractions from 0% to 70%, the moments the composite scores the reported mean against agree with the same moments obtained by direct Simpson integration of the truncated density (not the inverse-Mills closed form they are built from) to 9.4e-14 on the mean and 1.4e-11 on the variance.

![Truncated moments](assets/mbma-truncated-moments.png)

### The order-statistic density

The continuous-rank convention $r = p(n+1)$ keeps the density **proper**: it integrates to one to 1.0e-14 across $n$, at non-integer ranks as well as integer ones. Where the rank is an integer it equals the discrete order-statistic density built from explicit factorials (to 2.1e-13), and it matches a 120,000-draw Monte Carlo histogram within 2.0 binomial standard errors.

![Order statistics](assets/mbma-order-statistics.png)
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
same record do exactly the intended thing, and recover `SIGMA_ADD` to −0.5% (table above). The
dispersion term reads no `prediction`, so it contributes exactly zero expected information about it
and the aggregate stays closed-form.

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
bivariate approximation with delta-method moments, not a product of two marginals. Bounding that
approximation against `scipy.stats.truncnorm` and simulation is RQ2 below.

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

## Stage 5: the research questions

| RQ | Question | Oracle |
|---|---|---|
| RQ1 | Does summing term NLLs reproduce the exact joint likelihood? | Brute-force simulation of the underlying sample — *qualitatively answered*: recovery from independently drawn, censored samples succeeds where the naive model is +181% biased |
| RQ2 | Error of the bivariate $(\bar Y, S)$ approximation vs. $k$ and censored fraction | `scipy.stats.truncnorm` + Monte Carlo |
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
  moments both earn their place); what is not yet measured is how 4a's central-limit approximation
  of $\bar Y \mid m$ degrades as a function of $k$ and the censored fraction.

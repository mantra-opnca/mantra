# Built-in likelihood library

The `distribution` endpoint likelihood (issue #82) gives Stan-named distributions as a built-in, so a
model author does not hand-write a `custom` expression tree for each. For anything the library does
not cover, a `custom` likelihood (typed `observed_nll` / `censored_nll` / `fisher_weight` /
`expected_observation` expressions, with exact derivatives) remains available and unchanged; it is
the escape hatch beside the built-ins.

## Built-in normal-family residual models

Six `ObservationLikelihood` kinds share the additive-Gaussian shape `nll = 0.5*(ln(2*pi*V) +
(y - pred)^2/V)`, differing only in how the variance `V` (equivalently, the residual SD `sigma`)
depends on the prediction and the declared `role: residual` scale/shape parameters below. Every
scale parameter (`sigma_add`, `sigma_prop`) must declare a domain inside `[0, inf)`
(`positive`/`nonnegative`/`greater_than` with `lower >= 0`/`bounded` with `lower >= 0`); the
compiler rejects a declaration outside that set. All six implement only left (BLQ) censoring and
reject right/interval-censored records explicitly, by name (the `distribution` family `normal`
has all three, if a model needs them). A left-censored record contributes `-ln Phi(z)`, scored with
the same tail-stable `ln Phi` as the `log_ndtr` expression leaf (relative error under 1e-12 down to
`z = -100`; no clamp, no saturation) and its derivatives to fourth order from the inverse Mills
ratio (issue #249). All six declare `ExpectedInformationSupport::ClosedForm`,
so they work with the default `Rtr` optimizer out of the box.

| kind | wire fields | `V(pred)` | notes |
|---|---|---|---|
| `additive_normal` | `sigma_add` | `sigma_add^2` | constant variance |
| `proportional_normal` | `sigma_prop` | `(sigma_prop * pred)^2` | variance scales with `pred^2` |
| `combined_normal` | `sigma_add`, `sigma_prop` | `sigma_add^2 + (sigma_prop * pred)^2` | variance-additive; the usual "combined" error model |
| `power_normal` | `sigma_prop`, `power` | `(sigma_prop * \|pred\|^power)^2` | issue #188: generalizes `proportional_normal`'s fixed exponent `1` to a declared (fixed or fitted) `power`; `power = 1` is exactly `proportional_normal` |
| `combined_sd_normal` | `sigma_add`, `sigma_prop` | `(sigma_add + sigma_prop * \|pred\|)^2` | issue #188: the SD-additive alternative some tools (monolix/nlmixr2) call "combined1", vs. `combined_normal`'s variance-additive "combined2"; simulated as a single shared Gaussian draw, not a sum of two independent noise sources |
| `log_normal` | `sigma_log` | `sigma_log^2` (on the `ln(y)` scale) | `nll` includes the `+ln(y)` Jacobian term; `y`/`pred` must be positive |

`power`'s domain is unrestricted (it is a shape exponent, not a scale) — declare it `real`, or
`bounded` to pin it to a fixed value (e.g. `power = 1` reproduces `proportional_normal`, `power =
0.5` a "power-of-a-half" model). Evidence: [`validation/likelihood/README.md`](../validation/likelihood/README.md).

### A record at zero residual variance (issue #312)

`proportional_normal` and `power_normal` have zero variance at a zero prediction: for example, a
sample taken before the first dose or inside an absorption lag. `additive_normal`,
`combined_normal` and `combined_sd_normal` have zero variance only where their additive scale is
zero. The model then says the record cannot vary, so there is no Gaussian density to score it with.

Such a record is **refused by name**, never scored against a floor:
- The test is `ResidualError::scorable_variance`: a variance of exactly zero, or one that is not
  finite. A tiny positive variance, such as a proportional error at a prediction of `1e-14` at an
  extreme quadrature node or trial point, is the model's own number: its density exists, so it is
  scored as it is, however large the term.
- The refusal names the subject, every such source row with its time, prediction and variance, and
  three remedies.
- Every path refuses: the population objective and its derivatives, the conditional-mode search,
  the expected-curvature term, the first-order laws, every expected-information operator, the
  screening separation and the identifiability probe.
- A diagnostic reports its weighted residuals unavailable, under the name `zero_residual_variance`.
- A failed subject is filed as `zero_residual_variance`.
- Before issue #312 the variance was floored at `1e-24`, so such a record contributed `(y - 0)^2 /
  1e-24` to `LaplaceContinuous`. On FeRx's `oral_with_lagtime` that gave an objective of `1.9e24`.

The remedies are:
- **A combined error model**, whose additive part keeps the variance positive.
- **Declare the records censored**, if they are below a limit of quantification.
- **Exclude them, as a declared part of the analysis**, with `--exclude-zero-variance-records`. This
  flag is an analysis request, not runtime policy, and works as follows:
  - It decides the set once, from the package's population parameters with every random effect at
    zero (`mantra_engine::zero_variance::exclude_zero_variance_records`).
  - Each record in the set becomes `excluded` with the reason `zero_residual_variance`.
  - The output and any bundle list the records under `zero_variance_exclusion`, with the record
    counts by state. Observed, censored, aggregate, missing and excluded are kept distinct.
  - The set does not move with the parameters. A record that reaches zero variance later, such as
    a sample a lengthening lag comes to cover, is still refused by name, so the data an analysis
    scores never change mid-fit.
  - A censored or aggregate record at zero variance is refused rather than excluded.
  - `uncertainty` and `sir` apply the set the fit result recorded, not a new one.

Simulation is unchanged: a draw at zero variance is exactly the prediction, which is the model's own
statement.

## Wire form

```json
"likelihood": {
  "kind": "distribution",
  "family": "student_t",
  "parameters": {
    "nu":    {"residual": {"id": "NU"}},
    "mu":    {"prediction": {"link": "identity"}},
    "sigma": {"residual": {"id": "SCALE"}}
  }
}
```

Every parameter of the family (Stan's names and parametrisation, below) is bound to exactly one source:

| binding | meaning |
|---|---|
| `{"prediction": {"link": L}}` | the endpoint's structural prediction, through `L` = `identity` (default), `log` (`parameter = exp(prediction)`, positive parameters) or `logit` (`expit(prediction)`, probabilities) |
| `{"residual": {"id": P}}` | a fitted population parameter `P` declared `role: residual`; its declared domain must lie inside the family parameter's admissible set |
| `{"constant": {"value": c}}` | a fixed model constant; required for the parameters that shape the support (`n`, `y_min`, `lower`, `upper`) |

A probability reached through the `logit` link enters the `bernoulli`, `binomial`, `shifted_binomial`
and `geometric` mass functions as `ln theta = -softplus(-eta)` and `ln(1 - theta) = -softplus(eta)`,
and an `ordered_logistic` interior category as `ln(-expm1(l - u)) - softplus(-u) - softplus(l)`, so
every law stays finite and saturates to exactly 0 and 1 at any finite linear predictor (issue #443),
where `ln(expit(eta))` gave `ln 0` and `0 * ln 0` NaN at about `|eta| > 745`.

Because residual parameters are charted by their declared domain (`bounded` → scaled logit, `real` →
identity, `greater_than` → shifted log, `positive` → log), a probability, a shift or a shape parameter
is a legal residual parameter. At least one parameter must be bound to the prediction. The compiler
rejects an unknown or unbound parameter, a link that cannot map into the parameter's domain, a residual
whose declared domain is not inside the admissible set, and a non-constant support parameter. Residual
coordinates follow the family's parameter order below (not the JSON key order).

## Families

Every negative log-likelihood is the full density or mass, normalising constants included. `y` outside
the support is a **record error**. Counts and categories are checked to be integers to within
`3e-7`.

| family | parameters (Stan) | support | notes |
|---|---|---|---|
| `normal` | `mu`, `sigma` | ℝ | |
| `student_t` | `nu`, `mu`, `sigma` | ℝ | |
| `cauchy` | `mu`, `sigma` | ℝ | no mean |
| `double_exponential` | `mu`, `sigma` | ℝ | Laplace; nonsmooth at `y = mu` (`abs` convention) |
| `logistic` | `mu`, `sigma` | ℝ | |
| `gumbel` | `mu`, `beta` | ℝ | `beta` is the scale |
| `skew_normal` | `xi`, `omega`, `alpha` | ℝ | location, scale, shape |
| `lognormal` | `mu`, `sigma` | `y > 0` | |
| `gamma` | `alpha`, `beta` | `y > 0` | shape, **rate** |
| `gamma_mean` | `mu`, `alpha` | `y > 0` | `gamma` with mean `mu`, shape `alpha` (rate `alpha / mu`): constant-CV residuals |
| `inv_gamma` | `alpha`, `beta` | `y > 0` | shape, scale; no closed-form mean |
| `chi_square` | `nu` | `y > 0` | |
| `exponential` | `beta` | `y ≥ 0` | rate |
| `weibull` | `alpha`, `sigma` | `y > 0` | shape, scale (accelerated failure time) |
| `weibull_ph` | `lambda`, `k` | `y > 0` | proportional-hazards Weibull, `h(t) = lambda k t^(k-1)`; `k = 1` is `exponential` (MANTRA addition) |
| `gompertz` | `lambda`, `gamma` | `y > 0` | `h(t) = lambda exp(gamma t)`, `gamma > 0` (a proper distribution); no closed-form mean here (MANTRA addition) |
| `log_logistic` | `alpha`, `beta` | `y > 0` | scale `alpha` (the median), shape `beta`; the hazard rises then falls for `beta > 1`; no closed-form mean offered (MANTRA addition, scipy's `fisk`) |
| `frechet` | `alpha`, `sigma` | `y > 0` | shape, scale |
| `rayleigh` | `sigma` | `y > 0` | |
| `pareto` | `y_min`, `alpha` | `y ≥ y_min` | `y_min` constant |
| `beta` | `alpha`, `beta` | `0 < y < 1` | |
| `beta_proportion` | `mu`, `kappa` | `0 < y < 1` | mean `mu ∈ (0,1)`, precision `kappa` |
| `poisson` | `lambda` | integer `y ≥ 0` | |
| `neg_binomial_2` | `mu`, `phi` | integer `y ≥ 0` | variance `mu + mu²/phi` |
| `binomial` | `n`, `theta` | integer `0 ≤ y ≤ n` | `n` constant |
| `bernoulli` | `theta` | `y ∈ {0,1}` | |
| `beta_binomial` | `n`, `alpha`, `beta` | integer `0 ≤ y ≤ n` | `n` constant |
| `geometric` | `p` | integer `y ≥ 0` | failures before the first success |
| `shifted_binomial` | `n`, `theta` | integer `1 ≤ y ≤ n+1` | `y − 1 ~ Binomial(n, theta)`; a CUB rating component |
| `discrete_uniform` | `lower`, `upper` | integer `lower ≤ y ≤ upper` | both constants |
| `ordered_logistic` | `eta`, `c1`, `d2`, …, `d{K-1}` | integer `1 ≤ y ≤ K` | cutpoints `c1`, `c1+d2`, …; increments `d_j > 0`; `K ≥ 3`; mean `1 + Σ_k expit(eta - c_k)` (exact, issue #422: before it the mean fell back to `eta`) |

`weibull_ph`, `gompertz` and `log_logistic` are not Stan families; they exist for time-to-event models.
The `distribution` kind covers a survival endpoint end to end: an observed record contributes the
density, a right-censored record `-ln S(uloq)` and an interval-censored record `-ln(S(lloq) - S(uloq))`
(see the censoring section below), and each family is simulated from its own inverse CDF. Evidence for
the hazard shapes, Kaplan-Meier agreement and right-censored recovery is in
[`validation/tte/README.md`](../validation/tte/README.md). Out of scope: hazards driven by the
structural component over time (each record carries one prediction), left truncation and repeated events.

Stan families that are **not** provided and are rejected as unknown (they need special functions or
multivariate support the grammar does not have): `von_mises`, `wiener`, multivariate normal/Student-t,
`dirichlet`, `lkj`, and the other simplex/matrix families.

## Censoring, means and information

- **Censoring** is provided in all three directions for every family except `skew_normal`,
  `beta_binomial`, `shifted_binomial` and `ordered_logistic` (below): `normal`, `cauchy`,
  `double_exponential`, `logistic`, `gumbel`, `lognormal`, `exponential`, `weibull`, `frechet`,
  `rayleigh`, `pareto` have an elementary closed-form CDF; `gamma`, `gamma_mean`, `inv_gamma`,
  `chi_square`, `poisson` (via the regularized incomplete gamma `lgamma_p`/`lgamma_q`) and `student_t`,
  `beta`, `beta_proportion`, `binomial`, `neg_binomial_2` (via the regularized incomplete beta
  `lgamma_ix`) get theirs from the issue #82 stage 8 special-functions substrate; `bernoulli`,
  `geometric`, `discrete_uniform` have their own elementary step-function CDF (stage 8b) that needs no
  new special function, only an integer-valued threshold (checked explicitly: the grammar has no
  `floor`, so a non-integer `lloq`/`uloq` on a discrete family is a record error rather than a silently
  interpolated value). A left record (BLQ) contributes `-ln P(Y < lloq)`, a right record
  `-ln P(Y > uloq)` (time-to-event: the event has not happened by `uloq`), and an interval record
  `-ln P(lloq < Y < uloq)`. Each family supplies `ln F` and `ln(1 - F)` in a form stable in the tail it
  serves, and the interval is formed as `ln F(u) + ln(1 - F(l)/F(u))`; far in the upper tail (`F(lloq)`
  within rounding of 1) that mass is a difference of nearly equal CDFs and loses relative precision.
  `beta_binomial`, `shifted_binomial` and `ordered_logistic` (finite supports) take their CDF as a
  log-sum-exp of their own pmf over the support points on the correct side of the threshold, unrolled
  into the expression graph (`ordered_logistic` is the cutpoint-indexed `expit`); a support wider than
  512 points is not unrolled and that family **rejects a censored record of any direction with an
  explicit error naming the direction**. `skew_normal`'s CDF `Phi(z) - 2 T(z, alpha)` needs Owen's T; it is the `ln_skew_normal_cdf` expression
  leaf (a dual-number algorithm that switches formula by region, since `Phi - 2T` cancels exactly where `F`
  is small, `z < 0` with `alpha > 0` and, by reflection `S(z; alpha) = F(-z; -alpha)`, the mirrored right
  tail; those tails are integrated directly as positive terms; see `docs/model-ir.md`). It agrees with
  80-digit quadrature to `~1e-13` relative down to `F ~ 1e-25`, and a probability below `~1e-300` is a
  record error. Every library family now has a CDF.
- **Generalized residuals** (issue #67). `mantra diagnostics` reports Pearson (exact variance), deviance
  (`dev_res`), geodesic (`sign(y-IPRED) sqrt(2 KL)` to the saturated member) and randomized-PIT
  (`pit_lower/upper`, `rpit`, `rpit_normal`) residuals for every library `distribution`,
  `mixed_likelihood` (including hurdles), `observed_lag_likelihood` and user-defined likelihood, from the
  declared log-density alone, so it does not depend on the censoring CDF. A
  residual that cannot be produced (heavy-tailed variance, no finite saturated likelihood, an
  unnormalised density, an aggregate record) is listed in `unavailable_residuals` with the
  reason. A user-defined likelihood is simulated by inverse CDF from its declared density. A record of a
  hidden chain or of a `geometric_distance` endpoint has no residual of its own: the report gives the chain's
  decoding and forward pseudo-residuals, or the distances, in their place (issue #512).
- **Expected observation** (the mean, used for IPRED/PRED diagnostics) is provided where it exists in
  closed form; otherwise diagnostics fall back to the prediction itself, and the coverage matrix in
  [`validation/likelihood_library/README.md`](../validation/likelihood_library/README.md) lists which
  families that affects.
- **Fisher weight.** The expected information for the prediction-bound parameter is closed-form for
  the location parameter of the location-scale families, for the rate/scale/mean parameter of the
  positive and count families, and — via the `trigamma` closed form added in issue #82 stage 8 — for
  `chi_square`'s `nu`, `beta`'s `alpha`/`beta`, and `beta_proportion`'s `mu` (verified against
  `E[score²]`); the table in the validation README lists every family and parameter. `beta_binomial`,
  `skew_normal`, and `ordered_logistic` still declare `ExpectedInformationSupport::Unsupported`
  (`skew_normal`'s and `ordered_logistic`'s Fisher weights are structurally different derivations, not
  blocked by the trigamma/incomplete-beta gap that closed the others; `beta_binomial`'s compound-mixture
  information is not a simple trigamma expression either). A consumer that needs the closed-form
  per-record weight (`ExecutableModelPlan::require_expected_information`, e.g. the expected-FIM
  `information` kinds) refuses such an endpoint by name; the fitters' Fisher-type metric (`rtr`,
  natural-gradient, Fisher scoring) takes the Monte Carlo score outer product instead
  (`uses_monte_carlo_information`), and observed-curvature and gradient-only optimizers are unaffected.

## Mixed likelihoods: inflation, hurdles and finite mixtures

The `mixed_likelihood` endpoint kind (issue #82, stage 5) combines library distributions and point masses within
one observation model (the name leaves `mixture` free for population mixture models). It is
documented, with its evidence, in [`validation/mixed_likelihoods/README.md`](../validation/mixed_likelihoods/README.md); in
short:

```json
{"kind": "mixed_likelihood", "components": [
  {"kind": "distribution", "family": "poisson", "parameters": {"lambda": {"prediction": {}}}},
  {"kind": "point_mass", "value": 0.0, "weight": {"residual": {"id": "LOGIT_ZERO"}}}]}
```

- Components are `distribution` (same `family`/`parameters` bindings as above, plus an optional `exclude`
  list of integers for a discrete family, which truncates and renormalises it: a hurdle) or `point_mass`
  (`value`). Zero/value inflation is a point mass beside a base distribution; a CUB rating model is
  `shifted_binomial` beside `discrete_uniform`.
- Exactly one component omits `weight` (the reference, `logit = 0`); every other weight is a relative logit
  `logit_k`, so `w_k = exp(logit_k) / sum_j exp(logit_j)`. A weight is a `real`-domain `residual` parameter, a
  `constant`, or `linear_in_prediction` (`logit = intercept + slope * pred`, or `* ln(pred)` with
  `transform: "log"`), so inflation can depend on the individual prediction.
- The likelihood is `-logsumexp_k(ln w_k - nll_k(y))`; a component that cannot produce the record
  contributes no mass, and a record no component supports is a domain error. Discrete and continuous
  distribution components cannot be mixed, and beside a point mass a continuous component has density but no
  mass at the atom.
- **Information.** The Fisher weight is not closed-form; it is evaluated exactly at run time
  (`ExpectedInformationSupport::Enumerated`): summed over the count support, or integrated by adaptive
  quadrature when every component lives on `(0, 1)` or the positive half line. Other continuous mixtures
  declare `Unsupported`.
- **Censoring** (issue #82, stage 8e). A mixture's own CDF is the weight-average of its components' CDFs, so a
  censored record is scored whenever every component supplies one -- a `point_mass` always does (a data-only step
  function at its own value); a `distribution` component does once its family has a CDF (see the censoring section
  above) *and* has no `exclude` list. A hurdle's truncated CDF is not implemented (permanent, documented gap: it
  would need to sum the excluded mass below the threshold, the same shape of work as the family CDFs themselves),
  so a mixture with any `exclude`d component still rejects censoring explicitly, by name.
- `mixed_likelihood` is not translated by the PharmPy adapter (explicit unsupported error).

## Observed-lag likelihoods: Markov chains on the previous observation

The `observed_lag_likelihood` endpoint kind (issue #82, stage 6) conditions each record on the previous observed
value of the same subject and endpoint. It is documented, with its evidence, in
[`validation/observed_lag_likelihoods/README.md`](../validation/observed_lag_likelihoods/README.md); in short:

```json
{"kind": "observed_lag_likelihood",
 "initial":     {"kind": "distribution", "family": "bernoulli", "parameters": {"theta": {"prediction": {"link": "logit"}}}},
 "transitions": [
   {"from": 0.0, "to": {"kind": "distribution", "family": "bernoulli", "parameters": {"theta": {"prediction": {"link": "logit"}}}}},
   {"from": 1.0, "to": {"kind": "distribution", "family": "bernoulli", "parameters": {"theta": {"lagged": {
        "link": "logit", "terms": [{"source": "lag", "coefficient": {"residual": {"id": "BETA"}}}]}}}}}]}
```

- **The lag rule is strict.** A record's lag is its immediately preceding record of that subject and endpoint, and
  only if that record is an observation (included, uncensored); otherwise the record has no lag and takes the
  `initial` branch (the chain restarts; nothing is skipped or merged). See `docs/model-ir.md` for the `lag`,
  `dt` and `has_lag` leaves the same rule defines for `custom` likelihoods.
- `initial` scores a record with no lag; each `transitions[i]` is used when the previous value equals `from`
  exactly (binary, ordinal and count states); `otherwise` is used for any other lag (continuous or open-ended). A
  lag no branch names is a record error, never a fallback. A branch is a library `distribution`; all branches are
  discrete or all continuous.
- A parameter may be bound `lagged`: `link^-1(prediction + sum_i coefficient_i * g_i(source_i))`, `source` `lag` or
  `dt`, `g` `identity`, `log` or `log1p`, coefficient a `real` residual or a constant. It is legal only in a
  transition or `otherwise` branch. A residual parameter may be shared between branches (a common `sigma`).
- **Information.** The Fisher weight is conditional on the realised lag (the lag is ancillary data, not averaged
  over the chain): `ClosedForm` where every branch has one, `Enumerated` otherwise, so the default `Rtr`
  works. Information reports label this treatment.
- **Simulation** draws each record from the branch its simulated predecessor selects, by the same rule.
- **Censoring** (issue #82, stage 8e). Available for the whole likelihood only when every branch's family has a
  CDF (see the censoring section above): the record's lag picks exactly one branch at runtime, so the compiled
  censored expression must be defined whichever branch is taken. If any branch's family lacks one, censoring is
  rejected explicitly, by name, for every branch (a censored predecessor still restarts the chain regardless). A
  per-state hurdle or inflation (a mixed branch) is not provided.
- `observed_lag_likelihood` is not translated by the PharmPy adapter (explicit unsupported error).

## Hidden-Markov likelihoods: a latent state chain

The `hidden_markov_likelihood` endpoint kind (issue #82, stage 7) puts a latent Markov chain behind an endpoint's
records. In the objective decomposition (issue #225, `docs/objective-decomposition.md`) its term is the forward
marginal over the endpoint's records, attributed to the endpoint whole (`forward_marginal`), never split per record. It is documented, with its evidence and a seizure-count worked example, in
[`validation/hidden_markov_likelihoods/README.md`](../validation/hidden_markov_likelihoods/README.md); in short:

```json
{"kind": "hidden_markov_likelihood",
 "states": [
   {"id": "calm",    "emission": {"kind": "distribution", "family": "poisson",
       "parameters": {"lambda": {"shifted": {"link": "identity", "shift": {"constant": {"value": 0.0}}}}}}},
   {"id": "cluster", "emission": {"kind": "distribution", "family": "poisson",
       "parameters": {"lambda": {"shifted": {"link": "identity", "shift": {"residual": {"id": "BURST"}}}}}}}],
 "initial": [{"state": "calm"}, {"state": "cluster", "logit": {"residual": {"id": "PI"}}}],
 "transitions": [
   {"from": "calm",    "to": [{"state": "calm"}, {"state": "cluster", "logit": {"residual": {"id": "T_CB"}}}]},
   {"from": "cluster", "to": [{"state": "calm", "logit": {"residual": {"id": "T_BC"}}}, {"state": "cluster"}]}]}
```

- Each state emits a library `distribution` or a `mixed_likelihood`. The **`shifted`** parameter binding,
  `parameter = link^-1(prediction + shift)` with a residual (any domain) or constant shift, lets states sit at their
  own offsets from one structural prediction; it is legal wherever a `prediction` binding is.
- **Transitions are discrete-step relative logits** (in each distribution exactly one target omits its `logit` and
  is the reference), as above, **or continuous-time** (issue #82, stage
  8f): `transition_rates` in place of `transitions` declares each generator-matrix off-diagonal rate directly (a
  `positive`/`nonnegative`/`greater_than`-domain residual parameter or a non-negative constant; the diagonal,
  `-sum` of a row, is derived, never declared, and a state may have no row at all -- an absorbing state, no outward
  rate). The transition from one scored record to the next is then `exp(Q dt)`, rebuilt at every step's own gap
  `dt`; a chain declares exactly one of `transitions`/`transition_rates`, never both or neither. Initial
  probabilities are always the discrete-step relative-logit form, regardless of which transition model is used.
  ```json
  "transition_rates": [
    {"from": "calm",    "to": [{"state": "cluster", "rate": {"residual": {"id": "RATE_CB"}}}]},
    {"from": "cluster", "to": [{"state": "calm",    "rate": {"residual": {"id": "RATE_BC"}}}]}]
  ```
- **A chain several endpoints share** (issue #386) is declared on the model, `scientific_model.hidden_markov_chains`,
  and each endpoint joins it with a `hidden_markov_member` likelihood (its emission in every state). One visit, the
  members' scored records at one time, is one step; its density in a state is the product of the present members'
  emissions, and a declared correlation of two `normal` members makes a visit holding both their bivariate normal:
  ```json
  "hidden_markov_chains": [{"id": "copd", "states": ["remission", "exacerbation"],
    "initial": [{"state": "remission"}, {"state": "exacerbation", "logit": {"residual": {"id": "PI_E"}}}],
    "transitions": [...],
    "correlations": [{"members": ["FEV1", "PRO"], "states": [
      {"state": "remission", "rho": {"residual": {"id": "RHO_R"}}},
      {"state": "exacerbation", "rho": {"residual": {"id": "RHO_E"}}}]}]}]
  ```
  A member absent from a visit (missing, excluded or not recorded) contributes no factor, so a correlated partner
  keeps its normal margin. The bivariate density is added as the exact correction
  `0.5 ln(1 - rho^2) + (rho^2 (z_a^2 + z_b^2) - 2 rho z_a z_b) / (2 (1 - rho^2))` to the two members' normal terms,
  `z` each member's standardized residual, in every carrier's algebra. Two records of one member at one time, and a
  censored record of a correlated member beside its observed partner, are refused by name. The sampler draws one
  path per subject (one step per visit) and a correlated pair jointly, the second member from its normal law given
  the first; `mantra decode` reports the chain under `chains`, every record with its visit's probabilities and its
  own one-step-ahead pseudo-residual (its margin within the visit). Evidence:
  `validation/hidden_markov_likelihoods/README.md`, "One chain shared by several endpoints".
- **A logit** (initial or transition) is a `real` residual parameter (`{"residual": {"id": ...}}`, a coordinate of
  its own), a constant, or, since issue #385, an **expression** (`{"expression": {...}}`) over structural-role
  parameters (`fixed`), individual parameters, subject-level random effects and covariates:
  `{"expression": {"op": "add", "args": [{"op": "fixed", "id": "TCB"}, {"op": "multiply", "args": [{"op": "fixed",
  "id": "BETA"}, {"op": "covariate", "id": "TRT"}]}, {"op": "random_effect", "id": "ETA_T"}]}}`. It is one value per
  subject. Compilation lowers it to a constant state of the model's one `generic_ode` (a synthetic individual
  parameter `__hidden_markov::<endpoint>::<n>` holds the expression, a compartment of that name with derivative zero
  starts at it; a closed-form component is lowered to the `generic_ode` it solves, notice `lowered_for_outputs`), and
  the chain reads it from the subject's first scored record's state like a state-reading likelihood
  (`Prediction::state`), so every derivative order, the adjoint, the sampler and decoding take it in their own
  algebra. Refused by name: a leaf with no subject-level value (`prediction`, `observation`, `state`, `lag`, a
  clock, `assessed`, a register, a censoring limit, `sigma`, a mixture leaf), a residual-role parameter read
  through `fixed` (write it `residual`), an occasion- or group-level effect, a covariate that changes within the
  subject (a series covariate), and a subject whose logit state a dose or reset changes. The old
  `linear_in_prediction` form was never accepted and is now not in the grammar. Evidence:
  [`validation/hidden_markov_likelihoods/README.md`](../validation/hidden_markov_likelihoods/README.md),
  "Logits that are expressions".
- The chain steps once per scored record: a missing or excluded record contributes neither an emission nor a
  transition. A censored record's emission is scored through its state's own censored branch, where the state's
  family has one (issue #82, stage 8g/8e: the same per-family closed-form CDFs `docs/likelihood-library.md`'s
  censoring section lists); a state whose family has none still rejects a censored record explicitly, by name.
- The subject likelihood is the forward-algorithm marginal over state paths, evaluated in log space at subject
  level (it is not a sum of per-record terms), so every derivative path, the two-phase `generic_ode` adjoint and the
  occasion-aware carrier have subject-level implementations. Simulation draws the latent path and records the
  emitting state.
- **Information.** There is no per-record Fisher weight: the kind declares
  `ExpectedInformationSupport::MonteCarloScore`. The fitters' Fisher-type metric is a Monte Carlo score outer
  product (fixed seed, 16 simulated population replicates per assembly, reported in the fit's diagnostics); the
  `monte_carlo_expected_fim` information kind works; weighted-Jacobian consumers, the eta identifiability screen and
  the `FisherScoring` eta optimizer are explicit errors.
- **State decoding** (`mantra decode`): predicted/filtered/smoothed state probabilities (forward-backward), the
  Viterbi path, and forward pseudo-residuals (randomised within the jump for a discrete emission, Dunn and Smyth) --
  see [`validation/hidden_markov_likelihoods/README.md`](../validation/hidden_markov_likelihoods/README.md).
- **Permanent limitations**, not open work items: no block-eliminated occasion carrier (a chain couples every pair
  of occasion blocks through the forward algorithm, which the block-eliminated carrier's arrow-structure assumption
  structurally cannot represent without silently dropping real curvature -- proven, not merely unimplemented; only
  the dense occasion-aware carrier is available); diagnostics beyond state decoding (IWRES/CWRES/NPDE need a
  per-record residual, which a chain does not have -- state decoding's forward pseudo-residuals are the
  chain-appropriate diagnostic instead). A `mixed_likelihood` emission with a non-empty `exclude` list, or a
  `beta_binomial`/`shifted_binomial` emission wider than 512 support points, has no CDF (hence no censoring, no
  decoding pseudo-residual there): the same documented gap as the plain `distribution`/`mixed_likelihood` kinds,
  not specific to hidden-Markov chains.
- `hidden_markov_likelihood` is not translated by the PharmPy adapter (explicit unsupported error).

## Transform-both-sides (dTBS)

The `transform_both_sides` endpoint kind (issue #188) treats the observation as if it had already been
transformed onto (approximate) normality: the model is fit on the *transformed* scale directly, so a modeler
never hand-transforms `Y` or `IPRED` — the residual is `g(y) - g(pred)`, not `y - pred`, and the chosen error
model's own variance is evaluated at the *transformed* prediction `g(pred)`, not `pred`.

```json
{"kind": "transform_both_sides",
 "transform": {"kind": "box_cox", "lambda": {"residual": {"id": "LAMBDA"}}},
 "error": {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}}
```

`nll = 0.5*(ln(2*pi*V(g(pred))) + (g(y)-g(pred))^2/V(g(pred))) - ln|dg/dy(y)|`, the last term the Jacobian a
change of variables in the density requires.

- **`transform`** is one of:
  - `box_cox`: `g(y) = (y^lambda - 1)/lambda`, the classical Box & Cox (1964) power transform, with the
    removable-singularity limit `g(y) = ln(y)` at `lambda = 0` — so a fitted `lambda` near `0` recovers
    `log_normal`'s own formula exactly, the "log by default" case. Requires `y > 0` and `pred > 0`, like
    `log_normal`. Built by composing the existing `Expression::BoxCox` node (issue #110's *different*,
    exponential-family `(exp(lambda*u)-1)/lambda` transform) with `u = ln(y)` — `(exp(lambda*ln(y))-1)/lambda =
    (y^lambda-1)/lambda` exactly — which reuses that node's already-validated numerical stability near
    `lambda = 0` directly, rather than a second primitive with the same removable singularity to re-solve.
  - `tukey_gh`: Tukey's g-and-h transform (Wang et al. 2021's parametrization — see
    `RandomEffectTransform::TukeyGH`'s doc comment), reused here as a flexible skew-and-kurtosis-controlling
    *forward* transform applied directly to `y`: `g(y) = s * ((exp(g*y)-1)/g) * exp(h*y^2/2)`. `g` unrestricted,
    `h` in `[0, inf)`, `s` (if given) positive.
  - `heavy_tail_t_dist`: the truncated Cornish-Fisher normal-to-t transform (see
    `RandomEffectTransform::HeavyTailTDist`'s doc comment), reused as a kurtosis-controlling forward transform.
    `df` in `(HEAVY_TAIL_T_DIST_MIN_DF, inf)`.
  - **Not offered**: Yeo & Johnson (2000)'s generalization of Box-Cox to `y <= 0` is genuinely piecewise in the
    sign of `y`, and the grammar's `select` op may condition only on declared record data (`observation`,
    `lloq`, `uloq`, `lag`, `has_lag`, `dt`) — never `prediction`, which depends on the fitted structural
    parameters through the PK model, exactly the kind of parameter-dependent branch the derivative contract
    does not cover. `g(pred)` therefore has no way to branch on `pred`'s sign, so Yeo-Johnson cannot be built
    as a `transform_both_sides` forward map under the current grammar — a structural limitation, not an
    unimplemented one. `RandomEffectTransform`'s own `shash` and `box_cox` (the exponential-family one) are
    likewise not reused here: an earlier draft of this feature reused them directly, which was wrong — they
    describe a random effect's *own* distribution shape, a different problem with no log-transform special
    case, not a residual-normalizing transform.
- **`error`** is one of `additive_normal`, `proportional_normal`, `combined_normal`, `power_normal`,
  `combined_sd_normal` (`docs/likelihood-library.md`'s "Built-in normal-family residual models" section
  above), each evaluated at `V(g(pred))` instead of `V(pred)` — so `proportional_normal` here means "variance
  scales with the transformed prediction". Every shape/scale parameter of both `transform` and `error` must
  have `role: residual`. Written out, `V(g(pred))` per `error` kind (`u = g(pred)`, the transformed
  prediction):

  | `error` | `V(u)` |
  |---|---|
  | `additive_normal` | `sigma_add^2` |
  | `proportional_normal` | `(sigma_prop * u)^2` |
  | `combined_normal` | `sigma_add^2 + (sigma_prop * u)^2` |
  | `power_normal` | `(sigma_prop * \|u\|^power)^2` |
  | `combined_sd_normal` | `(sigma_add + sigma_prop * \|u\|)^2` |

  **This is not the classical NONMEM/Monolix "log-transform-both-sides with combined error" trick.** That
  pattern (e.g. NONMEM `$ERROR`: `Y = LOG(IPRED) + EPS(1)*SQRT(SIGMA_PROP**2 + (SIGMA_ADD/IPRED)**2)`) is a
  **first-order delta-method linearization** of an *identity-scale* combined-normal model
  (`Y ~ N(IPRED, sigma_add^2 + (sigma_prop*IPRED)^2)`) onto the log scale: since `d(ln y)/dy = 1/y`,
  `Var(ln Y) ≈ Var(Y)/IPRED^2 = sigma_prop^2 + (sigma_add/IPRED)^2` — proportional error becomes a *constant*
  term on the log scale, and additive error becomes a term that *shrinks* as `1/IPRED`. `transform_both_sides`'s
  `combined_normal` is a different, **exact** (not linearized) model: `sigma_add^2 + (sigma_prop*g(pred))^2` is
  the actual declared variance *on the transformed scale*, growing with `g(pred)` (e.g. `ln(pred)`), not
  shrinking as `1/pred`. The two are genuinely different distributions, not two notations for the same one —
  reproducing NONMEM's exact delta-method formula needs a `custom` likelihood today (it is not one of the five
  `error` kinds above); if this is a pattern you need supported as a named built-in `error` kind, say so and
  it can be scoped as a follow-up to issue #188.
- **Censoring**: left (BLQ) only, matching every other built-in normal-family kind —
  `-ln(Phi((g(lloq)-g(pred))/sqrt(V(g(pred)))))`, no Jacobian term (censoring contributes a probability, not a
  density).
- **Fisher weight**: `ClosedForm`, works with the default `Rtr` optimizer. `I_outer(pred) = I(g(pred)) *
  g'(pred)^2` — Fisher information scales by the squared score-transformation derivative under
  reparametrization (`score_outer = score_inner * g'(pred)`, `g'(pred)` constant w.r.t. the expectation over
  `Y`), with `I(u)` the chosen `error` kind's own closed-form Fisher weight (evaluated at `u = g(pred)`).
- **Diagnostics (IPRED)**: no closed-form inverse transform is offered for `tukey_gh`/`heavy_tail_t_dist` (and
  `box_cox` isn't special-cased for one either, for uniformity); `expected_observation` falls back to
  `prediction` itself, the same convention the library documents for every other family without a closed-form
  mean.
- **Simulation**: `transform_both_sides` desugars into a `custom` likelihood at compile time (see
  Architecture below), and a user-defined `custom` record is drawn from the law its expressions encode by
  inverting the record's distribution function (`ObservationLaw::at_record(...).quantile(u)`, `mantra-engine`'s
  `simulate.rs`), so a draw follows the transformed-scale distribution, not a Gaussian around the prediction
  (found by the model example library, issue #236: with `lambda = 0` and `sigma = 0.5`, 440 draws gave
  `ln(Y/C)` mean -0.016 and SD 0.52). A record whose density does not integrate to one over the observation's
  support, such as a Box-Cox `lambda > 0` at a prediction near zero, is refused.
- **Architecture**: compiles by desugaring into an equivalent `custom` likelihood
  (`desugar_transform_both_sides_likelihoods`, `crates/mantra-model/src/lib.rs`) before any other
  likelihood-kind dispatch runs, so every derivative, diagnostic and reporting path this grammar already has
  for `custom` applies unchanged — no new native `ResidualError` variant, no new derivative code.
- `transform_both_sides` is not translated by the PharmPy adapter (explicit unsupported error).

## MBMA truncated-normal/censored summary (`mbma_truncated_summary`)

The named composite for the motivating MBMA case (issue #206): a reported mean of `n` underlying
observations, `m` of which fell below a reporting threshold, scored **jointly** with that count.
Scoring such a mean as `N(pred, sigma^2/n)` is wrong twice over — the retained observations' mean is
a *truncated*-normal mean, and the count is itself informative about `pred` — and both errors are
silent, because the naive answer is a perfectly finite number.

```json
{"kind": "mbma_truncated_summary",
 "error": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"},
 "sample_size": "n",
 "censoring": {"count": "n_censored", "threshold": "lloq"}}
```

With `alpha = (c - pred)/sigma`, inverse Mills ratio `lambda = phi(alpha)/(1 - Phi(alpha))`,
`k = n - m` retained and `g(alpha) = 1 + alpha*lambda - lambda^2`:

`P(m|n) = C(n,m) Phi(alpha)^m (1-Phi(alpha))^k`, `mu_T = pred + sigma*lambda`,
`sigma_T^2 = sigma^2 g`, and `Ybar | m ~ N(mu_T, sigma_T^2/k)`.

- **`censoring`** is optional. Omitting it is the uncensored case, which reduces *exactly* to
  `N(pred, sigma^2/n)` — the same answer `sample_size_scaled` gives, checked to 1e-10.
- **`error`** must be `additive_normal`. A prediction-dependent `sigma` makes `alpha` depend on the
  prediction through `sigma` as well as directly, and the truncated moments' derivatives then pick
  up `sigma'(pred)` terms that have not been derived; the other four normal-family kinds are
  rejected **by name** rather than scored with a weight that quietly omits them. Write the terms by
  hand with an `aggregate_likelihood` if you need one.
- **Architecture**: this is *sugar*. It lowers to an ordinary `aggregate_likelihood` term list — a
  count term over `n_censored` and a mean term over the record's value — so it inherits that kind's
  composition, derivative and simulation contracts rather than adding new ones, and `plan.model`
  still reports the authored kind.
- **Fisher weight**: `ClosedForm`. The reported mean's sensitivity to the prediction is exactly
  `dmu_T/dpred = g`, so its weight is `k*g/sigma^2 + g'^2/(2*sigma^2*g^2)` with
  `g' = lambda + lambda*(alpha - 2*lambda)*(lambda - alpha)`; the count term contributes the
  ordinary binomial information through `dp/dpred = -phi(alpha)/sigma`. Both reduce to the
  uncensored answers (`n/sigma^2` and `0`) with no threshold, and the sum is checked against
  `E[score^2]` derived by numerically differentiating independently integrated truncated moments.
- **What is exact and what is not.** The count factor and the truncated moments are exact; the
  *normal* shape of `Ybar | m` is a central-limit approximation, exact only as `k` grows. Because
  the two moments it states are exact, the composite is a moment-matched quasi-likelihood: its
  score has mean zero at the truth for any `k` and any censored fraction, so the approximation costs
  **no consistency**. What it costs is the information equality — a standard error taken from the
  composite's own curvature is optimistic by up to 1.37x at `k = 2` under 90% censoring, and by
  under 5% from `k >= 20` retained observations at any censored fraction. The grid behind those
  numbers is [`validation/mbma/`](../validation/mbma/README.md)'s stage 6.
- **A reported dispersion is a further term, not part of this kind.** A reported SD is scored as its
  own contribution beside the mean, which is what sidesteps the non-zero
  `Cov(Ybar, S^2) = mu_3T/k` truncation induces: the author declares a conditional independence
  explicitly rather than a joint form being assumed for them. Add a `dispersion` term to an
  `aggregate_likelihood` reading the `sd` statistic (the terms of one endpoint share its residual
  parameters, so the same `sigma` serves both). It must be a *term* and not a second endpoint —
  endpoints own disjoint residual parameters (issue #46), so two endpoints cannot share the `sigma`
  they are both informative about, and the compiler says so by name. Under no censoring the sample
  mean and SD of a normal sample are genuinely independent, so the factorization is exact there.
- **Recovery.** Fitting this to summaries of independently drawn, genuinely censored samples recovers
  the per-observation SD to +1.5% and the clearance to −3.7% through the default `Rtr`, where the
  naive `N(pred, sigma^2/n)` on the same data is **+181%** biased on the SD — see
  [`validation/mbma/`](../validation/mbma/README.md).
- **Censoring of the reported summary itself** (a study reporting "mean < LLOQ") is the mean term's
  own left-censored branch, and is a different thing from the underlying sample's censoring.
- `mbma_truncated_summary` is not translated by the PharmPy adapter (explicit unsupported error).

## MBMA order-statistic summary (`mbma_order_statistic_summary`)

Many meta-analysis sources report a **median and interquartile range** rather than a mean and SD.
Standard practice converts those to a mean and SD by the Wan/Luo/Hozo moment formulas and then
scores them as if they had been reported that way — an approximation on top of an approximation that
throws away what the numbers actually are. This kind scores them as *order statistics* of the
underlying sample, through their exact joint density (issue #206).

```json
{"kind": "mbma_order_statistic_summary",
 "error": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"},
 "sample_size": "n",
 "quantiles": [{"probability": 0.25, "statistic": "q1"},
               {"probability": 0.5},
               {"probability": 0.75, "statistic": "q3"}]}
```

With ranks `r_i = p_i (n + 1)`, `F_i = Phi((x_i - pred)/sigma)`, spacings `s_1 = F_1`,
`s_i = F_i - F_{i-1}`, `s_{k+1} = 1 - F_k`, and `a_1 = r_1`, `a_i = r_i - r_{i-1}`,
`a_{k+1} = n - r_k + 1`:

`nll = -[ lnGamma(n+1) - sum_j lnGamma(a_j) + sum_j (a_j - 1) ln s_j + sum_i ln f(x_i) ]`

- **`quantiles`** are in strictly increasing probability, each in `(0, 1)`. Exactly one omits
  `statistic` and is bound to the record's own reported value, so the record has a DV. Any number of
  quantiles is accepted: a median alone, a median and IQR, or a finer set.
- **Continuous ranks keep this a proper density.** `r_i = p_i(n+1)` is not an integer in general, so
  this interpolates the discrete order-statistic density — but the `a_j` sum to exactly `n + 1` for
  any `n`, which makes the expression the exact `Dirichlet(a_1, ..., a_{k+1})` density of the
  spacings pushed through `F`. It **integrates to one**, checked at non-integer ranks as well as
  integer ones, and at an `n` where the ranks are integers it *is* the discrete joint
  order-statistic density (checked against explicit factorials, for a median alone and for a
  quartile triple), not an approximation of it. The density also matches a Monte Carlo histogram of
  the actual order statistic of normal draws, and is checked to *differ* from the Wan/Luo
  conversion — otherwise the kind would have no reason to exist.
- **`error`** may be any of the five normal-family kinds: a prediction-dependent `sigma` enters only
  through `F` and `f`, both differentiated exactly, and there is no closed-form Fisher weight whose
  derivation could omit a term. (This is the opposite of `mbma_truncated_summary`, which needs
  `additive_normal` for exactly that reason.)
- **Fisher weight**: `MonteCarloScore`. The score involves `phi(Phi^-1(U))/spacing` terms whose
  Dirichlet expectation is not analytic, so no closed form is declared — the same contract
  `hidden_markov_likelihood` has, which the default `Rtr` fits. The expected-FIM information kinds
  and the natural-gradient/Fisher-scoring optimizers reject it by name.
- **Numerics**: the two tail spacings go through `log_ndtr`, so neither underflows; the interior
  differences are formed from `erf` and are `O(1/k)` apart for realistic quantiles, where a plain
  subtraction loses nothing. Quantiles reported out of order make a spacing non-positive, which
  `log` rejects — the record is wrong, and saying so beats scoring it.
- **Censoring** is an explicit error: a censored reported quantile would censor every quantile below
  it too, so the joint density is not the marginal, and that has not been derived.
- **Diagnostics/simulation**: `E[X_(r)]` has no elementary closed form, so diagnostics fall back to
  the prediction (the convention every family without one uses), and simulation keeps `custom`'s
  Gaussian-around-prediction draw — a documented gap, not the order statistic's own distribution.
- **Recovery.** Fitting this to the empirical quartiles of independently drawn samples recovers the
  per-observation SD to −1.0% and the clearance to +0.3% through the default `Rtr` — see
  [`validation/mbma/`](../validation/mbma/README.md).
- **Architecture**: sugar. It lowers to an `aggregate_likelihood` with a single `custom` term (the
  density is joint over the quantiles, so it is one term rather than several — the
  "one `custom` term is the general one-expression form" idiom).
- `mbma_order_statistic_summary` is not translated by the PharmPy adapter (explicit unsupported error).

## Aggregate likelihoods: scoring what one summary record reports

The `aggregate_likelihood` endpoint kind (issue #206) scores an **aggregate record** — one that
summarizes an underlying sample rather than being one observation of it, as in meta-analysis of
summary data. Such a record reports several quantities at once: a mean or median, a reported SD or
SE, a sample size, a count below a reporting threshold. They must be scored jointly, so the kind is
a list of **terms**, each an ordinary likelihood scored against one of them, summed.

```json
{"kind": "aggregate_likelihood", "terms": [
  {"id": "censored_count",
   "observation": {"kind": "summary", "statistic": "n_censored"},
   "likelihood": {"kind": "distribution", "family": "binomial", "parameters": {...}}},
  {"id": "mean",
   "observation": {"kind": "value"},
   "likelihood": {"kind": "custom", "observed_nll": ..., "fisher_weight": ...}},
  {"id": "dispersion",
   "observation": {"kind": "summary", "statistic": "sd"},
   "likelihood": {"kind": "distribution", "family": "gamma", "parameters": {...}}}]}
```

- **`observation`** is the rebinding, and it is the whole abstraction: a term is any existing
  likelihood, reading its own `observation` leaf, and this says what that leaf *is* for it.
  `{"kind": "value"}` is the record's own reported value; `{"kind": "summary", "statistic": "<id>"}`
  is a declared summary statistic. Every other leaf is untouched, so a term may read the statistics
  other terms score.
- **`likelihood`** is any of the five built-in normal-family kinds, a library `distribution`, a
  `mixed_likelihood`, or a `custom` expression. A `hidden_markov_likelihood` term is a permanent
  structural exclusion (it is scored at subject level by a forward algorithm over a latent path,
  not as one record's contribution), and a nested `aggregate_likelihood` is rejected because a term
  list inside a term list is the outer list with more entries. The convenience count/TTE kinds are
  not offered as terms; write the density as `custom`.
- **Summing is not an independence assumption.** Because every term can read every statistic, a
  term list states a declared chain-rule factorization `P(m | n) * P(mean, sd | m, n)` — exactly the
  shape of the MBMA truncated-normal/censored likelihood, where the mean term's own moments depend
  on the truncation the count term scores. **A single `custom` term is therefore the general
  one-expression form**, and is a supported idiom: it is checked to agree exactly with the
  multi-term spelling of the same density.
- **`when`** is an optional **guard**: the term contributes only where the expression is positive,
  and exactly zero elsewhere. It must read only record data — typically `has_summary` — never a
  parameter, a random effect or the prediction, so which terms apply to a record is a property of
  the data and not of where the optimizer currently stands. This is what lets one endpoint score a
  meta-analysis whose **trials reported different summaries**: a term guarded on
  `has_summary("sd")` scores the trials that published a mean, one guarded on `has_summary("q1")`
  scores the trials that published quartiles, and each record takes only the terms its own
  reporting style supplies. Two endpoints could not do this, because they own disjoint residual
  parameters (issue #46) and both styles inform the same between-patient SD. A trial that did not
  publish a summary declares it **missing** (issue #60's declared-values substrate); an absent key
  is still an error, so "this trial reported no IQR" is said rather than inferred. `select`
  evaluates only the branch it takes, so a guarded term never reads a statistic its record does not
  carry. If *every* term is guarded, a record no guard matches would sum to zero — a probability of
  one — so the desugaring makes that contribution `-ln 0` instead and the record fails loudly.
- **An MBMA composite may be a term.** `mbma_truncated_summary` and `mbma_order_statistic_summary`
  are themselves term lists, so used as a term they *lower into the outer list* rather than nesting:
  their ids are prefixed with the outer term's and the outer `when` rides along on each. The outer
  term's `observation` must be `{"kind": "value"}`, since a composite binds every quantity it scores
  itself. `validation/mbma/`'s biomarker meta-analysis is the worked example — two guarded
  composites and one hand-written `custom` term on one endpoint.
- **Censoring** is the record's *own* reported value being unobserved, so it changes only the term
  that scores `value`; a term scoring a statistic contributes its ordinary observed density to every
  branch. Censoring of the underlying sample (`m` of `n` below a threshold) is a different thing and
  is reported as declared statistics.
- **Fisher weight**: the terms' weights sum, since each is with respect to the same prediction, and
  the kind declares `ClosedForm` only when every term has one. A term that does not read
  `prediction` contributes exactly zero — a closed form, not a missing one — so a fixed-shape
  dispersion term does not drag the aggregate off the closed-form path. A term that reads the
  prediction and declares no weight falls the whole aggregate back to
  `ExpectedInformationSupport::MonteCarloScore`, never to a silent mix of an information and a unit
  placeholder, so the default `Rtr` still fits it.
- **Simulation** draws the record's reported value from the term that scores it, using that term's
  own family sampler; the declared statistics are design data and are carried over, not redrawn. An
  aggregate likelihood with no `value` term cannot simulate a value and says so. With several
  guarded `value` terms the *first* supplies the sampler for every record, so simulating a
  mixed-reporting dataset draws every record on one style's scale; `E[Y]` for diagnostics does
  follow the guards.
- **Architecture**: compiles by desugaring into an equivalent `custom` likelihood
  (`desugar_aggregate_likelihoods`, `crates/mantra-model/src/aggregate.rs`) before any other
  likelihood-kind dispatch runs — the `transform_both_sides`/`sample_size_scaled` precedent — so the
  derivative contract is the existing `custom` AD tape and no new derivative code exists.
- `aggregate_likelihood` is not translated by the PharmPy adapter (explicit unsupported error).

## Sample-size-scaled likelihoods (MBMA)

The `sample_size_scaled` endpoint kind (issue #188) supports meta-analysis-of-summary-data (MBMA) models
whose "observations" are themselves reported means of `n` underlying observations: `V_eff(pred) = V(pred) /
n`, the standard variance-of-the-mean scaling (e.g. `N(IPRED, sigma)` becomes `N(IPRED, sigma/sqrt(n))`).

```json
{"kind": "sample_size_scaled",
 "n": {"kind": "event", "statistic": "n"},
 "error": {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}}
```

with each record reporting its own `n`, typed against the event document's `summary_statistics`
declaration (see [`data-binding.md`](data-binding.md)):

```json
{"subject": "study-1-arm-A", "time": 2.0, "source_row": 7,
 "kind": "aggregate_observation", "value": 12.4, "statistics": {"n": 24.0}}
```

- **`error`** is a [`TbsErrorModel`](#transform-both-sides-dtbs) — `additive_normal`, `proportional_normal`,
  `combined_normal`, `power_normal` or `combined_sd_normal`, `V(pred)` per kind exactly the table in the
  "Transform-both-sides (dTBS)" section above (`u = pred` here, since there is no transform) — evaluated on
  the *raw* prediction (there is no transform here, unlike `transform_both_sides`): `nll =
  0.5*(ln(2*pi*V(pred)/n) + (y-pred)^2*n/V(pred))`.
- **`n`** is `{"kind": "event", "statistic": "<id>"}`: the model names a declared summary statistic and
  each record supplies its own value, which is the common MBMA case — `n` varies by timepoint and arm.
  The `{"kind": "constant", "value": c}` binding this shipped with in #188 is **withdrawn** (issue #206):
  a literal `n` inside the model package is dataset-bound data living in the model artifact, which breaks
  the model/data-binding separation, the same rule that forbids reading a per-subject covariate out of
  whatever column happens to sit at an event time. `n`'s admissible range is enforced per record against
  the statistic's own declared numeric domain, not once at compile time against a literal.
  Model-parameter-dependent `n` (e.g. `n` as a function of a covariate) is explicitly out of scope, per
  the original issue text: that belongs to ordinary covariate modeling, not this kind.
- **Fisher weight**: `ClosedForm`. `I_eff(pred) = I(pred) + (n-1)/V(pred)`, **not** the naive `n * I(pred)` —
  the naive scaling is wrong for every kind but `additive_normal`, since the heteroscedastic correction term
  in the standard Fisher-information identity `I = 1/V + 0.5*(V'/V)^2` does not itself scale with `n` (the `n`
  cancels in the `V'/V` ratio once `V -> V/n`). Verified against an independent finite-difference check of
  `1/V_eff + 0.5*(V_eff'/V_eff)^2` in `crates/mantra-model/src/lib.rs`'s
  `sample_size_scaled_fisher_weight_matches_finite_difference_hessian` test.
- **Records**: `sample_size_scaled` is an *aggregate* likelihood, so it scores `aggregate_observation`
  records and only those; pairing it with an ordinary observation, or an aggregate record with a
  per-observation likelihood, is an explicit error in both directions (see
  [`model-ir.md`](model-ir.md)).
- **Censoring**: left (BLQ) only, matching every built-in normal-family kind, at the scaled variance —
  a record whose *reported summary* is below a reporting limit, which an `aggregate_observation`
  expresses by omitting `value` and carrying `lloq`. Censoring of the underlying sample (`m` of `n`
  below a threshold) is a different thing and is not this kind; it is the composite case tracked in
  issue #206.
- **Simulation**: drawn from the summary's own sampling distribution, `N(pred, V(pred)/n)`, not from
  the per-observation residual model. `mbma_truncated_summary` draws from `N(mu_T, sigma_T^2/k)` for
  the same reason — the reported mean is the mean of the *retained* observations, so a draw centred
  on the raw prediction would be in the wrong place as well as too wide. The record's declared
  statistics are design data and are carried over, not redrawn; a record whose template reports no
  summary (a censored one) is passed through rather than given an invented value.
- **Architecture**: compiles by desugaring into an equivalent `custom` likelihood
  (`desugar_sample_size_scaled_likelihoods`, `crates/mantra-model/src/lib.rs`) before any other
  likelihood-kind dispatch runs, reusing `TbsErrorModel`'s own variance/Fisher-weight expression builders —
  no new native `ResidualError` variant, no new derivative code.
- `sample_size_scaled` is not translated by the PharmPy adapter (explicit unsupported error).

## A custom likelihood that reads the state (issue #197)

A `custom` likelihood's expressions (observed, censored and expected-observation slots) may read a
compartment's amount at the record through `{"op": "state", "id": ...}`, beside `prediction`: a variance
that grows with another compartment, a censoring limit or an observation law that depends on the state.
The compartment is a `generic_ode` component's; a closed-form component whose likelihood reads one is
compiled as the `generic_ode` it solves (notice `lowered_for_outputs`), its state names unchanged.

The amount carries its own derivatives. Each path that differentiates a record evaluates its NLL in that
path's own derivative algebra, the prediction, the residual parameters on their charts and the state as the
pass carried it (`mantra-engine`'s `state_likelihood.rs`), so nothing is chained by hand: the conditional
objective's eta gradient and Hessian, the joint `[fixed; residual; eta]` gradient and Hessian, the third and
fourth orders and the Hessian-vector jet, the occasion- and group-level carriers, the directional (JVP)
derivative and the checkpointed adjoint (whose seed carries the state's cotangent). A path that carries no
derivative of the state refuses such a record by name.

Its information in the prediction alone is not its information: such a likelihood declares
`ExpectedInformationSupport::MonteCarloScore`, so the default `Rtr` fits on the Monte Carlo score outer
product and a consumer that needs a closed-form weight refuses it by name; a `fisher_weight` that reads the
state is refused at compile time. Simulation draws each record from the declared density at the record's
own state (inverse CDF). `crates/mantra-engine/tests/likelihood_state_reads.rs` holds every path to the
value scored by hand and to central differences, and `crates/mantra-fit/tests/state_reading_likelihood_recovery.rs`
recovers the parameters through the default `Rtr` against a state-free control.

**Individual and structural parameters.** A custom likelihood's expressions may also read an individual
parameter (`{"op": "individual", ...}`) or a structural-role parameter through `fixed`. The engine scores a
record from its prediction, its state and the likelihood's own residual parameters, so until issue #402 such
a read compiled and then failed at run time ("unresolved individual parameter").
Compilation now holds each one as a constant state of the `generic_ode`, the way an expression logit of a
hidden chain is held (issue #385): a compartment `__likelihood_individual::<id>` with derivative zero starts at
the parameter (a structural `fixed(X)` read by way of a synthetic individual parameter
`__likelihood_fixed::X`), and the likelihood reads that state. Everything above then applies: every path
carries its derivatives, and the information is the Monte Carlo score metric. Refused by name: an individual
parameter that reads time (it has no single value to hold), one that reads a covariate changing within the
subject, an occasion-level effect, and a `fisher_weight` that reads either kind of parameter.
`crates/mantra-engine/tests/custom_likelihood_individual_reads.rs` holds the value to a hand computation and
the derivatives to central differences.

That metric simulates every record, so it needs a likelihood the simulator can draw from. A
hand-written time-to-event likelihood that reads a cumulative hazard state cannot be drawn this way: its
event time is not located at the record time, and the draw is refused ("the density has no mass on the
located support"). Declare such an endpoint with the `time_to_event` kind below, which the simulator
draws.

## A hazard driven by the trajectory: `time_to_event` (issue #387)

```json
{"id": "PFS", "component": "PKTTE", "prediction": {"output": {"id": "HAZ"}},
 "likelihood": {"kind": "time_to_event", "end_of_follow_up": "FU"}}
```

The endpoint's **prediction is its hazard** `h(t)`, an output port or a compartment of the one
`generic_ode` component (a closed-form component is lowered to the `generic_ode` it solves), read at
every time along the subject's solve rather than at one record; `central_concentration` is refused by
name. The hazard is declared once. The compiler adds the cumulative hazard as a state of the component,
`__time_to_event::<endpoint>` with `dH/dt = h(t)` and `H = 0` at the start of the subject's state, and
compiles the likelihood to a `custom` one over it (`desugar_time_to_event_likelihoods`,
`crates/mantra-model/src/time_to_event.rs`): an event at `T` scores `H(T) - ln h(T)`, a record right-censored at
`F` scores `H(F)`. Every derivative path is the state-reading likelihood's above, with no code of its
own, and the information is `ExpectedInformationSupport::MonteCarloScore`; the compiled endpoint's
family is `LikelihoodFamily::TimeToEvent` and its plan carries `CompiledEndpoint::time_to_event`.

**Records.** Each subject has at most one scored record of the endpoint:

- an **event** is an `observation` at its time whose value is that time;
- a **censoring** is a `censored_observation` at the censoring time, `direction: right`, with `uloq`
  that time;
- a missing or excluded record is kept in its state and scores nothing.

Refused by name: two scored records of one endpoint in a subject ("repeated events are not
expressed"), an event whose value is not its time, a right censoring whose limit is not its time, a
left- or interval-censored record, an aggregate record, and a `reset` event in a subject with such
an endpoint (it would clear the cumulative hazard). Delayed entry, risk gaps, repeated events, assessed
events and competing causes are declared by the optional fields of
[`docs/model-ir.md`, "Event processes"](model-ir.md#event-processes-issue-401).

**Diagnostics.** The record's observation is a time and its prediction the hazard there, so it has no
residual (issue #512): `mantra diagnostics` names its sections as unavailable, reports the effects and every
residual of another endpoint, and points to `mantra vpc`, which compares the event times with simulated ones.

**Simulation.** The simulator draws `U` on the subject's keyed stream `time_to_event/<endpoint>`
(`mantra-engine`'s `time_to_event.rs`) and solves the subject with the record moved to its end of
follow-up `F`, watching `H` on the solver's dense output; where `H` reaches `-ln U` the root is located
by the model-event Illinois search and the solve stops. The record is placed there as an event (value
`T`), or right-censored at `F` with `uloq = F` when `H(F) < -ln U`. A negative hazard met on the way is
refused by name. `F` is the record's own time where the template record is a censoring; where it is an
event, it is the subject's covariate named by `end_of_follow_up`, refused by name when the likelihood
declares none or the subject has no value. Draws are bitwise thread-invariant. The placed record can
move past the subject's other records, which are kept: the simulator stops other endpoints' records after
an event only where `simulate --follow-up-ends-at ENDPOINT` declares it terminal, and then keeps each one
as excluded with that reason (issue #401). Simulation of an occasion-, group- or FREM-level plan, and of
the per-record observation law, refuses the kind by name; so does a draw-based M-step (SAEM,
importance EM, ITS).

The Monte Carlo score metric's replicates take each placed record's time, so `rtr` fits the endpoint.
A Kaplan-Meier VPC reads the endpoint as an event time (`docs/vpc.md`).
`validation/tte/README.md` ("A hazard driven by the trajectory") is the evidence: event times against
an independent SciPy oracle, the Kaplan-Meier estimate against the marginal survival, and recovery
through `rtr` against a constant-hazard control. `validation/tte_processes/README.md` is the evidence for
the event processes.

## Information for discrete, count and event-time data

Issue #57; the evidence and the verdict are in
[`validation/discrete_geometry`](../validation/discrete_geometry/README.md).

| Question | Use |
|---|---|
| what a design of binary, ordinal or count records tells about the population | the Laplace score outer product (`--kind monte_carlo_expected_fim`), not a conditional kind |
| what an event-time design tells, quickly and exactly, given the random effects | `--kind event_time_expected_information_at_eta_zero` |
| standard errors of a fit to common events | the fit's own report |
| standard errors of a fit to rare events, or to one or two records a subject | the same model fitted with `--agq-nodes 15` or more |
| whether one categorical record a subject gives a variance | it does not; if a report says so, raise the nodes and look again |

- **`event_time_expected_information_at_eta_zero`** is `int S h (d ln h)(d ln h)'` for one exact event, with `h`
  the hazard along the solve and `S` the chance of being event-free. Competing causes sum it over the
  causes, repeated events on the total clock drop the `S`, and an assessed event takes the multinomial
  information of its assessment cells. It respects delayed entry and risk gaps. It is conditional on
  a random effect of zero, so it says more than the marginal data do.
- It is refused by name for repeated events on the gap clock, whose expectation is over histories, and
  for a delayed entry under the origin law. `mantra information` takes no `--entry-law`, so a delayed
  entry is refused there; the library takes the declared law.
- A report on such endpoints says what its conditional expectation leaves out.

## Simulation

Each family is drawn from its own distribution: inverse-CDF where the quantile function is closed-form,
otherwise exact gamma (Marsaglia–Tsang), beta, binomial (Knuth beta splitting) and Poisson
(Ahrens–Dieter gamma splitting) samplers. A plain `custom` likelihood declares no sampler and keeps its
historical Gaussian draw around the prediction; that draw is not the distribution its expressions
encode.

## Evidence

[`validation/likelihood_library/`](../validation/likelihood_library/README.md): scipy.stats grid, an
independent natural-scale oracle, AD derivatives through order 4, normalisation, Fisher-weight
quadrature, sampler goodness of fit, and parameter-recovery fits through the production optimizers,
with generated tables and figures. The lagged kind has its own slice,
[`validation/observed_lag_likelihoods/`](../validation/observed_lag_likelihoods/README.md), the mixture kind has its own slice,
[`validation/mixed_likelihoods/`](../validation/mixed_likelihoods/README.md), the hidden-Markov kind has
[`validation/hidden_markov_likelihoods/`](../validation/hidden_markov_likelihoods/README.md), and the
transform-both-sides kind has [`validation/tbs_likelihoods/`](../validation/tbs_likelihoods/README.md),
and the sample-size-scaled (MBMA) kind has [`validation/mbma/`](../validation/mbma/README.md) —
early, since `n` is a declared constant only today (issue #206 tracks event-declared `n`); the two
kinds share desugaring infrastructure (`TbsErrorModel`'s expression builders) but are validated
separately.

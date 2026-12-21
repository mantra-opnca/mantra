# Observed-lag likelihoods: Markov chains on the previous observation

Issue #82, stage 6. An `observed_lag_likelihood` endpoint conditions each record on the **previous observed value**
of the same subject and endpoint, so a binary, ordinal or count chain (or an autoregression) is a first-class
likelihood rather than custom boilerplate. Hidden-Markov conditioning (a latent state, whose previous *prediction*
would enter) is a different construction and is stage 7.

## The lag rule

A record's lag is its **immediately preceding record** of that subject and endpoint, and only if that record is an
observation (included, uncensored). A first record, or one whose predecessor is missing, excluded or censored, has
**no lag** and takes the likelihood's explicit `initial` branch: the chain restarts rather than skipping over a record
whose value is unknown. Nothing is skipped or merged, and a record whose lag exists but is named by no branch is a
record error, not a fallback. The chain runs over the whole subject (across occasions and resets) and is derived from
the subject's records before any kernel or adjoint chunk splits them. The lag is *data*: it never depends on a
parameter, prediction or random effect, so every eta derivative of a record's contribution stays per-record and the
likelihood needs no cross-record Hessian block.

`lag` (the previous value), `dt` (the time since it) and `has_lag` (1 or 0) are also data leaves in `custom` likelihood
expressions; reading `lag` or `dt` on a record without one is an error, so a `custom` likelihood guards them with
`select` on `has_lag`.

## The kind

```json
{"kind": "observed_lag_likelihood",
 "initial":     {"kind": "distribution", "family": "bernoulli", "parameters": {"theta": {"prediction": {"link": "logit"}}}},
 "transitions": [
   {"from": 0.0, "to": {"kind": "distribution", "family": "bernoulli", "parameters": {"theta": {"prediction": {"link": "logit"}}}}},
   {"from": 1.0, "to": {"kind": "distribution", "family": "bernoulli", "parameters": {"theta": {"lagged": {
        "link": "logit", "terms": [{"source": "lag", "coefficient": {"residual": {"id": "BETA"}}}]}}}}}]}
```

- `initial` scores a record with no lag. Each `transitions[i]` is used when the previous value equals `from` exactly
  (suited to binary, ordinal and count states); `otherwise` is used for any other lag (suited to a continuous or
  open-ended lag). At least one transition or `otherwise` is required.
- A branch is a library `distribution` with the same parameter bindings as a `distribution` endpoint. A parameter may
  also be bound `lagged`: `link^-1(prediction + sum_i coefficient_i * g_i(source_i))` with `source` `lag` or `dt`,
  `g` `identity`, `log` or `log1p`, and a `real` residual or constant coefficient. It is legal only in a transition
  or `otherwise` branch, where the record has a lag.
- A residual parameter may appear in several branches (a common `sigma`): a record scores exactly one branch, so it is
  one coordinate, not a double count. The same id twice within one branch is rejected. All branches must be discrete
  or all continuous.
- **Censoring.** A censored record on this kind is an explicit error naming the likelihood (a *censored predecessor*
  simply restarts the chain). A branch mixture (a hurdle or inflation per lag state) is not provided.

**Expected information** is conditional on the realised lag: `E[(d nll / d pred)^2 | pred, lag]`, with the lag treated
as ancillary data rather than averaged over the chain. It is `ClosedForm` where every branch has a closed-form Fisher
weight (selected by the lag) and `Enumerated` (exact, evaluated at run time) otherwise, so the default `Rtr` optimizer
works; nothing falls back to `Lbfgs`. The report states the expectation treatment.

**Simulation** draws each record from the branch its *simulated* predecessor selects, by the same strict rule, so a
simulated-censored, missing or excluded record restarts the chain. A Monte Carlo refit rebuilds its dataset from the
simulated records and derives the same lags.

## A worked example with no PK in it: weekly seizure counts

The PK fixtures elsewhere in this slice use a concentration only as a stand-in structural prediction (it is fed
through a link as if it were a log-odds or a rate), so their numbers are not meant to look like a real drug
response. This example is closer to how the kind would be used. Weekly seizure counts follow a
disease-progression trend and cluster in time:

- **Structural model.** A `generic_ode` baseline rate `R(t)` relaxes from an individual starting rate
  `R0 * exp(eta)` to a plateau `RINF` at rate `K` (a treatment-onset or placebo-response curve), declared with an
  `initial_state`. There is no dose and no concentration.
- **Observation model.** `observed_lag_likelihood`: a Poisson count with mean `R(t)` in a week with no usable
  previous count, and `R(t) + RHO * (previous week's count)` after one. `RHO` is a `real` residual parameter in a
  `lagged` binding, so a bad week raises the expected count of the next (clustering).
- **Restart.** Half the subjects have two missing weeks; by the strict lag rule the chain restarts after each
  (the next observed week is scored on the initial branch).
- **Files.** `fixtures/seizure_clustering.model.json`, `fixtures/seizure_clustering.events.json` (60 subjects, 26
  weeks, drawn with numpy at `RHO = 0.35`) and a copy of the model with `RHO = 0`. The CLI test
  `a_worked_example_without_pk_recovers_seizure_clustering` fits from `RHO = 0` with the default `Rtr`, and the
  fitted clustering coefficient must land near the true one and score better than the model without it.

## What is checked, and what each check catches

| check | catches |
|---|---|
| lag derivation tests (`crates/mantra-engine/tests/observed_lag.rs`, `observed_lag_paths.rs`) | a lag taken from the adjacent row instead of the endpoint, a chain that skips a missing record, `endpoint: null` and its own id split into two chains, a lag lost across an adjoint reset chunk or an occasion switch, a kernel or derivative order that forgets to attach it |
| production vs scipy (`scipy.stats` / `scipy.special`) | a mistake shared by production and the in-repo oracle |
| production vs the natural-scale oracle | a branch swapped, a lag term with the wrong sign or transform, a shared `sigma` mis-indexed |
| normalisation for every lag state | mass counted twice or dropped in a branch |
| AD derivatives vs oracle stencils, wrt prediction and every residual coordinate | a lag term whose coefficient is not differentiated |
| conditional Fisher weight vs the oracle's expected score squared | a weight evaluated on the initial branch for every record |
| simulated transition frequencies with a lag-blind negative control, strict-chain z statistic, autoregression | a sampler that ignores or mis-orders the lag |
| recovery fits through the default `Rtr` | a likelihood or weight wrong in a way that only shows through an optimizer |
| CLI (`crates/mantra-cli/tests/observed_lag_likelihood_cli.rs`), PharmPy adapter | wire-format and rejection contracts |

Regenerate with `just validation` (the generator is `crates/mantra-fit/examples/observed_lag_evidence.rs`, the committed
scipy grid comes from `validation/scripts/generate_observed_lag_grid.py`, the CLI fixtures from
`validation/scripts/generate_observed_lag_fixtures.py`, and `validation/scripts/plot_observed_lag_likelihoods.py`
writes the figures and the tables below). The tables and figures are generated; nothing between the markers is typed
by hand.

<!-- evidence:start -->
### Scenarios

Every scenario is an `observed_lag_likelihood` on the one-compartment oral fixture; the branch a record scores under is chosen by the previous observed value of its subject and endpoint.

| scenario | model | branches | Fisher information |
|---|---|---|---|
| `binary` | Binary Markov chain: persistence after a 1 | initial and previous = 0: bernoulli(theta = expit(pred))<br>previous = 1: bernoulli(theta = expit(pred + BETA * lag)) | `ClosedForm` |
| `ordinal` | Three-state ordinal chain with state shifts | initial and previous = 1: ordered_logistic(eta = pred)<br>previous = 2: ordered_logistic(eta = pred + G1 * lag)<br>previous = 3: ordered_logistic(eta = pred + G2 * lag) | `Enumerated` |
| `count` | Count autoregression with a log1p(lag) term | initial: poisson(lambda = exp(pred))<br>otherwise: poisson(lambda = exp(pred + RHO * ln(1 + lag))) | `ClosedForm` |
| `gauss` | Gaussian AR with lag and time-gap terms, a shared sigma | initial: normal(mu = pred, sigma = SIG)<br>otherwise: normal(mu = pred + RHO * lag + TAU * ln(1 + dt), sigma = SIG) | `ClosedForm` |

### Accuracy against scipy and the independent oracle

*nll vs scipy* is the largest relative error of the production `observed_nll` against `-ln` of the scipy probability over the committed grid (216 cases: every prediction x lag state x outcome, with the initial branch and each listed previous state); *nll vs oracle* is the same against the natural-scale `mantra-reference` oracle with hand-written parameter arithmetic per lag state, sharing no expression code with the kind. *|total - 1|* sums (states and counts) or integrates (Gaussian) the production probability for every lag state. Derivative columns are the largest relative error of the AD derivatives against central differences of the oracle, with respect to the prediction (orders 1 and 2) and to every residual coordinate, *including the lag-term coefficients*. Limits: nll `1.0e-10`, normalisation `1.0e-08`, order 1 `1.0e-06`, order 2 `1.0e-05`, residual `1.0e-05`.

| scenario | nll vs scipy | nll vs oracle | \|total - 1\| | d/d pred order 1 | d/d pred order 2 | d/d residual |
|---|--:|--:|--:|--:|--:|--:|
| `binary` | 2.7e-16 | 2.7e-16 | 1.1e-16 | 1.3e-10 | 7.2e-08 | 1.3e-10 |
| `ordinal` | 1.3e-16 | 1.8e-16 | 1.1e-16 | 1.7e-10 | 1.4e-07 | 2.8e-09 |
| `count` | 1.8e-15 | 1.8e-15 | 4.4e-16 | 1.2e-08 | 3.9e-07 | 1.4e-07 |
| `gauss` | 1.9e-16 | 1.6e-16 | 6.1e-15 | 4.0e-12 | 1.5e-07 | 4.7e-08 |

### Expected information, conditional on the realised lag

The Fisher weight of the prediction is `E[(d nll / d pred)^2 | pred, lag]`: the previous value is data, so it is held at its realised value rather than averaged over the chain's stationary distribution (a *conditional* expected FIM with the lag treated as ancillary). Where every branch has a closed form the likelihood declares `ClosedForm` and the weight is that branch's formula, selected by the lag; otherwise (`ordered_logistic`) it declares `Enumerated` and the exact expectation is summed at run time. Either way the default `Rtr` metric uses it. It is checked against the oracle's central-difference score summed or integrated on the natural scale, at prediction 0.45. Limit `1.0e-06`.

| scenario | lag state | production weight | oracle weight | relative error |
|---|---|--:|--:|--:|
| `binary` | none (initial) | 0.237759 | 0.237759 | 3.8e-13 |
| `binary` | previous 0 (dt 1) | 0.237759 | 0.237759 | 3.8e-13 |
| `binary` | previous 1 (dt 2.5) | 0.163488 | 0.163488 | 1.3e-11 |
| `ordinal` | none (initial) | 0.290549 | 0.290549 | 2.6e-12 |
| `ordinal` | previous 1 (dt 1) | 0.290549 | 0.290549 | 2.6e-12 |
| `ordinal` | previous 2 (dt 1) | 0.206187 | 0.206187 | 3.9e-13 |
| `ordinal` | previous 3 (dt 3) | 0.26675 | 0.26675 | 7.4e-12 |
| `count` | none (initial) | 1.56831 | 1.56831 | 2.6e-12 |
| `count` | previous 0 (dt 1) | 1.56831 | 1.56831 | 2.6e-12 |
| `count` | previous 3 (dt 1) | 2.54773 | 2.54773 | 5.0e-12 |
| `count` | previous 11 (dt 4) | 3.74236 | 3.74236 | 9.5e-13 |
| `gauss` | none (initial) | 2.04082 | 2.04082 | 3.4e-12 |
| `gauss` | previous -1.3 (dt 0.5) | 2.04082 | 2.04082 | 2.1e-12 |
| `gauss` | previous 0 (dt 2) | 2.04082 | 2.04082 | 8.2e-12 |
| `gauss` | previous 2.2 (dt 7.5) | 2.04082 | 2.04082 | 1.4e-11 |

*A Gaussian location model is the exception that proves the rule: its information about the mean is `1 / sigma^2` whatever the lag, so its weights are equal across states.*

### Sampler

Chains of 400,000 records drawn through the production sampler at a fixed prediction; each record is drawn from the branch its *simulated* predecessor selects. *max abs error* is the largest deviation of an empirical `P(y | previous state)` from the production model probability (limit `0.01`); the *lag-blind control* draws every record without its lag and must deviate by more than `0.05`.

| chain | states | max abs error (lag-aware) | max abs error (lag-blind control) |
|---|---|--:|--:|
| `binary` | 0, 1 | 0.0026 | 0.183 |
| `ordinal` | 1, 2, 3 | 0.0012 | 0.284 |

The binary chain's standardised bias `sum(y_j - P(y_j = 1 | chain)) / sqrt(sum var)` over 20,000 records is `-0.28, -2.43, -1.04` for three seeds (limit `4`, `N(0, 1)` when every draw follows its conditional distribution) against `-30.5` for a lag-blind sampler (must exceed `8`). The Gaussian chain's regression of `y_j` on `y_(j-1)` recovers the declared autoregression: `0.354` against `0.35` (a lag-blind draw finds `0.003`).

### Parameter recovery through the default `Rtr`

Each row simulates 9 independent datasets (60 subjects, 720 observations each, sampled as chains) at the true parameters, then refits from a perturbed start with the default `Rtr` (structural parameters start 1.3x and 0.8x off). *Converged* counts fits meeting the strict `1e-5` gradient certificate; every fit ended below a gradient norm of `6e-05`. The median must be within 35% of the truth.

| scenario | parameter | truth | start | median estimate | IQR | converged |
|---|---|--:|--:|--:|---|:-:|
| binary_markov (persistence after a 1) | `BETA` | 1.2 | 0.3 | 1.14 (-4.6%) | 1.06 to 1.19 | 9/9 |
| ordinal_markov (three states, state shifts) | `G2` | 0.6 | 0.1 | 0.615 (+2.5%) | 0.48 to 0.766 | 9/9 |
| ordinal_markov (three states, state shifts) | `G3` | 0.4 | 0.9 | 0.445 (+11.1%) | 0.268 to 0.552 | 9/9 |
| poisson_ar (counts with a log1p(lag) term) | `RHO` | 0.5 | 0.1 | 0.509 (+1.8%) | 0.473 to 0.515 | 9/9 |
| gaussian_ar_dt (lag and time-gap terms) | `SIGMA` | 0.4 | 0.9 | 0.403 (+0.7%) | 0.392 to 0.411 | 9/9 |
| gaussian_ar_dt (lag and time-gap terms) | `RHO` | 0.5 | 0.1 | 0.516 (+3.1%) | 0.509 to 0.554 | 9/9 |
| gaussian_ar_dt (lag and time-gap terms) | `TAU` | -0.6 | 0.3 | -0.571 (+4.8%) | -0.645 to -0.539 | 9/9 |

### Figures

![Transition frequencies](assets/observed-lag-transitions.png)

![Accuracy](assets/observed-lag-errors.png)

![Fisher weight](assets/observed-lag-fisher.png)

![Parameter recovery](assets/observed-lag-recovery.png)
<!-- evidence:end -->

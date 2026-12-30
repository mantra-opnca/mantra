# The objective decomposed by endpoint and shared term

Issue #225. Every population evaluation and every fit reports the declared population objective
decomposed into each endpoint's conditional data term and the shared terms, at population and
unit level and along a fit's accepted points. The evidence is
[`validation/multi_endpoint_likelihood_contributions/`](../validation/multi_endpoint_likelihood_contributions/README.md).

## 1. What a term is

For a single-level `LaplaceContinuous` evaluation, subject `i`'s term is

```text
L_i = sum_e D_ie + P_i + (1/2 ln|H_i| - q_i/2 ln 2 pi)
```

- `D_ie` is endpoint `e`'s **conditional data negative log-likelihood at the joint mode**: the sum
  of the fully normalized terms of the subject's records of endpoint `e`, at the conditional mode
  `eta_i` that **every** endpoint's records determine together. It is not endpoint `e`'s own
  marginal likelihood, and not its term at the mode endpoint `e`'s records alone would give (a
  different, endpoint-refitted quantity that the report never shows). A density's term can be
  negative.
- `P_i` is the random-effect prior's negative log density at the mode, fully normalized
  (`1/2 eta' Omega^-1 eta + 1/2 ln|Omega| + q/2 ln 2 pi` over the free effects).
- `1/2 ln|H_i| - q_i/2 ln 2 pi` is the Laplace correction, `H_i` the conditional Hessian over the
  integrated random effects.

The prior and the correction are **shared**: each is reported at the level it is added at and is
never divided among endpoints, by record count or any other rule. The population objective is the
sum of the subjects' terms, and so is each population entry: the decomposition is the same
arithmetic regrouped.

## 2. Where the terms come from

The endpoint terms are accumulated by the production carriers that compute the objective
(`mantra_engine::objective_decomposition::EndpointTerms`), beside each record's addition to the
observation term, at the mode the objective is read at. No second scoring pass runs. The shared
terms are the same expressions the objective adds (`EtaSearchBasis::objective_terms`, a prior
block's `PriorWhitening::block_prior_nll`), read at the same point. A record that is missing or
excluded is counted in its endpoint's record states and contributes nothing; a dose, reset or
declared-value record belongs to no endpoint.

A record that does not factorize by record is attributed whole: a `hidden_markov_likelihood`
endpoint's term is its forward-algorithm marginal over its records (`attribution:
forward_marginal`), never split into per-record shares.

## 3. Reconciliation

The parts sum to the total up to the rounding of two summation orders. Each decomposition states
it: `reconciliation.residual` (total minus the parts) against `tolerance`, the declared bound
`2 gamma_n M` for the `n` additions behind either sum and the sum `M` of the magnitudes they add
(Higham's `gamma_n = n eps / (1 - n eps)`), with `additions` and `magnitude` recorded. The total
itself is the objective, bit for bit: `objective_nll` is the subject's `laplace_nll`, and the
population `total_nll` is the evaluation's `objective`. Where the objective is undefined (every
subject failed) every total is absent.

## 4. Scale

The canonical scale is negative log-likelihood. Every `*_nll` field is NLL; every `*_ofv` field is
`OFV = 2 NLL`, the pharmacometric `-2 log L` scale; `scale` names both. The existing `objective`
field is not renamed.

## 5. Levels

| Plan | Endpoint terms | Shared terms |
|---|---|---|
| Single level | per subject | `random_effect_prior (subject)`, `laplace_correction (subject)`, a FREM plan's `frem_covariate_term (subject)` |
| Occasion level | per subject | the prior at `subject` (Omega, one block), `occasion` (Pi, one block per occasion group) and `period` (Rho, one block per period group); the correction tagged by its carrier where it is not the joint Hessian: `block_elimination_truncated`, `shrunk_lifted_mode` |
| Group, group-occasion, group chain | per unit, with each member's own | the group prior once per group instance (`group`, by tier), each member's priors by level, one `laplace_correction (unit)` |

`blocks` counts the prior blocks or units a term sums. A group prior's count is the number of
groups, never the number of members; a member's own terms (`members`) carry no group prior and no
correction, which belong to the unit.

## 6. Other objectives

- **Adaptive Gauss-Hermite** (`docs/agq.md`): the endpoint terms and the prior at the mode, and a
  `quadrature_correction` (the grid marginal minus the conditional objective at the mode) in place
  of the Laplace correction.
- **Expected curvature** (`docs/lower-laplace.md`): an `expected_curvature_correction`,
  `1/2 ln|H_E| - q/2 ln 2 pi`, in place of the observed one.
- **A delayed entry under the origin law** (issue #401, `survival_selected(<objective>)`): a
  `survival_to_entry (population)` term, the sum over subjects of the log marginal probability of
  surviving to entry, which the objective is divided by. It belongs to no endpoint.
- **Population mixtures**: for every class `k`, `L_i = L_ik + m_k` with
  `m_k = -ln w_k + ln P(k | y_i)` exactly (`mixture_marginalization_nll` on each class). Each class
  carries its own decomposition; the subject's is its MAP class's terms plus that class's
  `mixture_marginalization`, and the population tables declare `mixture_assignment: map_class`.
  Nothing is apportioned among classes or endpoints.
- **First-order Gaussian laws** (`docs/first-order-recovery.md`, the conditional and prior-moment
  laws): each subject's records are one joint Gaussian whose covariance couples them across
  endpoints, so the law has no endpoint terms. Its decomposition is `unavailable` by name
  (`joint_gaussian_law`).
- **A hidden chain shared by several endpoints** (issue #386): the forward marginal over the
  members' visits does not factorize by endpoint, so a plan with one has no endpoint terms. Its
  decomposition is `unavailable` by name (`shared_hidden_chain`), naming the chain and its members;
  a single-endpoint chain is still that endpoint's `forward_marginal` term.

## 7. A fit's path

Every fit result carries `objective_decomposition`: the decomposition at its initial point (with
every unit's), at every point it accepted, and at its final point (with every unit's), and the
change between consecutive points. A point is recorded when the fit adopts it (the run context's
`set_point`/`adopt`, a structured problem's `commit`, an iterative two-stage iterate); a step
undone because the derivatives at it could not be computed is removed again, and a rejected trial
is never recorded. Each point names its `cause` (`step`, `cold_reevaluation`, `saddle_escape`,
`lower_modes`: the closing evaluation's lower modes a fit resumed from, issue #385) and the trace
entry that took the step.

A change is `after - before`, so a negative change is an improvement, and reconciles to its
endpoint and shared parts within the bound both points declare. It is given only between two
points that summed the same units; across a change of the evaluated set it is `comparable: false`
with a reason and no numbers. Under a population prior each point carries a
`population_prior (population)` term, so the total is the objective the fit minimized.

`trace_kind` says what the points are: `optimizer_iterations`, `expectation_maximization` (the
iterative two-stage stage), `joint_merit` (the joint-simultaneous step, whose iterates are values
of a merit, not of the declared objective: initial and final points only), or `population_search`
(a population search's start and reported point; a polished search reports its polish fit's path).

## 8. Fingerprints and comparison

The CLI stamps each endpoint's `fingerprint`: the digest of its authored likelihood declaration and
of its observation-class records (time, state, value, limits, exclusion reason, summaries; not the
source row), and a fit's `source` (model hash and event fingerprint).

`mantra objective-decomposition FILE [--against FILE2] [--format text|json] [--subjects N|all]`
reads a population, occasion or group evaluation, a fit result, a stage or pipeline result, or a
run bundle, and prints the population, unit and path tables (`--format json` writes
`mantra.objective-decomposition-report/v1alpha1`, the full-fidelity form). With `--against` it
compares two inputs, deltas being the input minus the other:

- refused: different event fingerprints, an endpoint with no counterpart scoring the same records,
  different objectives, an input with no decomposition or no recorded source;
- marked, not refused: a different model package (`model_differs`), a different likelihood
  declaration on an endpoint (`likelihood_differs`), a different set of units summed
  (`same_units`).

Rows are aligned by the records an endpoint scores, never by position or display name alone.

## 9. Compatibility

The fields are additive, optional v1alpha changes: a document written before them reads as before.
A binary from before them cannot read a document that carries them, since the evaluation types
refuse unknown fields.

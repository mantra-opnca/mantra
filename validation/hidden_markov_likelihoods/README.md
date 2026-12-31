# Hidden-Markov likelihoods: a latent state chain behind the observations

The `hidden_markov_likelihood` endpoint kind (issue #82, stage 7) puts a latent Markov chain behind an
endpoint's records. Each state emits from its own library distribution (or a `mixed_likelihood`), a record's
state is never observed, and the subject's likelihood is the sum over all state paths. Stage 6
(`observed_lag_likelihood`) conditions a record on the previous *observed* value, which is data; here the
conditioning variable is latent, so the likelihood is **not a sum of per-record terms** and every derivative,
the adjoint, the simulator and the information have subject-level implementations. The design decisions came
from a spike whose findings are in [`../hidden_markov_spike/README.md`](../hidden_markov_spike/README.md).

## The kind

```json
{"kind": "hidden_markov_likelihood",
 "states": [
   {"id": "calm",    "emission": {"kind": "distribution", "family": "poisson",
       "parameters": {"lambda": {"shifted": {"link": "identity", "shift": {"constant": {"value": 0.0}}}}}}},
   {"id": "cluster", "emission": {"kind": "distribution", "family": "poisson",
       "parameters": {"lambda": {"shifted": {"link": "identity", "shift": {"residual": {"id": "BURST"}}}}}}}],
 "initial": [{"state": "calm"}, {"state": "cluster", "logit": {"residual": {"id": "PI"}}}],
 "transitions": [
   {"from": "calm",    "to": [{"state": "calm"},    {"state": "cluster", "logit": {"residual": {"id": "T_CB"}}}]},
   {"from": "cluster", "to": [{"state": "calm", "logit": {"residual": {"id": "T_BC"}}}, {"state": "cluster"}]}]}
```

- **States** are named and ordered. A state's `emission` is a library `distribution` or a `mixed_likelihood`
  (inflation, hurdle, CUB), bound to the prediction, residual parameters and constants exactly as it is on its
  own. A residual parameter shared between states (a common `sigma`) is one coordinate.
- **The `shifted` binding** (new): `parameter = link^-1(prediction + shift)`, the shift a `residual` parameter
  of any domain or a constant. It is how states sit at their own offsets from one structural prediction, and it
  is legal wherever a `prediction` binding is.
- **Probabilities are relative logits**, as in `mixed_likelihood`: in the initial distribution and in each
  transition row exactly one target omits its `logit` and is the reference, so `p_k = exp(l_k) / sum_j exp(l_j)`
  and no sum-to-one constraint is needed. A logit is a `real` residual parameter (each its own coordinate), a
  constant, or an expression over fixed effects, individual parameters, random effects and time-invariant
  covariates (issue #385, below), never a function of the prediction.
- **Transitions are discrete-step by default, or continuous-time** (issue #82, stage 8f): `transition_rates` in
  place of `transitions` declares each generator-matrix off-diagonal rate directly (a
  `positive`/`nonnegative`/`greater_than`-domain residual parameter or a non-negative constant; the diagonal,
  `-sum` of its row, is derived, never declared, and a state may have no row at all — an absorbing state, no
  outward rate). The transition from one scored record to the next is then `exp(Q dt)`, rebuilt at every step's
  own gap `dt`; a chain declares exactly one of `transitions`/`transition_rates`, never both or neither. Initial
  probabilities are always the discrete-step relative-logit form, regardless of which transition model is used.
  ```json
  "transition_rates": [
    {"from": "calm",    "to": [{"state": "cluster", "rate": {"residual": {"id": "RATE_CB"}}}]},
    {"from": "cluster", "to": [{"state": "calm",    "rate": {"residual": {"id": "RATE_BC"}}}]}]
  ```
- **The chain steps once per scored record.** A missing or excluded record contributes neither an emission nor a
  transition (the chain continues across the gap); a censored record still steps the chain, scored by the state's
  own censored branch (a library family's CDF) where one exists, else an explicit error. Records are scored in
  execution order, per subject and endpoint.
- The likelihood is `-ln p(y_1..y_T)` from the forward recursion in log space, generic over the dual-number
  types, so the value, eta gradient and Hessian, the joint `[fixed; residual; eta]` derivatives through order 4,
  the Hessian-vector jet and the forward directional derivative all come from one function
  (`crates/mantra-engine/src/hidden_markov.rs`).

## What runs, and what is rejected

| path | status |
|---|---|
| objective, eta gradient/Hessian, joint derivatives through order 4, Hessian-vector jet, directional and cross terms | exact (below) |
| checkpointed `generic_ode` adjoint | two-phase: a forward pass gives the subject-level `d nll / d prediction`, the backward sweep is seeded with it |
| occasion/IOV execution (dense carrier) | exact, the chain crosses occasion switches |
| simulation | draws the latent path, records the emitting state (`hidden_state`) |
| fitting: `Rtr` (default), `Rbfgs`, `Fisher`, `NaturalGradient`, `Euclidean`, `Lbfgs`, `Bfgs` | run; the Fisher-type metric is the Monte Carlo score outer product |
| information kind `monte_carlo_expected_fim`, geometry with that kind, `uncertainty` | run |
| weighted-Jacobian expected information, `individual_expected_fim_at_eta_zero`, the eta identifiability screen (`unidentifiable_eta_policy != ignore`), `FisherScoring` eta optimizer | explicit error: they need a per-record Fisher weight, which a chain does not have |
| block-eliminated (arrow-structured) occasion carrier | explicit error: it assumes occasion blocks couple only through eta, and a chain couples every pair of records |
| diagnostics (IWRES, CWRES, NPDE, epsilon shrinkage) | explicit error: use `mantra decode` instead (state probabilities, Viterbi path, forward pseudo-residuals) |
| `mantra decode`: predicted/filtered/smoothed state probabilities, Viterbi path, forward pseudo-residuals | run, at each subject's conditional mode |
| continuous-time transitions (`transition_rates`, `exp(Q dt)`) | exact: value, eta gradient and structural validation checked against a closed-form 2-state generator oracle (`crates/mantra-engine/tests/hidden_markov_continuous_time.rs`) |
| censored records on an emission whose family has a CDF (most library families, including now the discrete ones: bernoulli, geometric, discrete_uniform, poisson, binomial, neg_binomial_2) | scored by that state's own CDF; steps the chain like any other record |
| censored records on an emission whose family has none (`skew_normal`, `beta_binomial`, `shifted_binomial`, `ordered_logistic`) or a `mixed_likelihood` with a non-empty `exclude` list | explicit error (no closed-form CDF branch) |
| PharmPy translation | explicit unsupported error |

## A worked example with no PK in it: weekly seizure counts

`fixtures/seizure_chain.model.json` and `fixtures/seizure_chain.events.json` model weekly seizure counts. A
`generic_ode` baseline decays from `R0` to `RINF` at rate `K` (individual `R0` carries between-subject
variability), and a hidden `calm` / `cluster` chain adds `BURST` expected seizures in a cluster week. The
clinical picture is a slowly improving baseline with occasional bursts that persist for a week or two; the
bursts are the latent state. The events are data simulated from the true chain (`R0 = 6`, `K = 0.15`,
`RINF = 2.5`, `BURST = 6`, `P(calm -> cluster) = expit(-1.4) = 0.20`, `P(cluster -> calm) = expit(-0.6) = 0.35`,
initial cluster probability `expit(-0.7) = 0.33`), with the true weekly states in
`reports/seizure_chain_states.json`.

```sh
cargo run -p mantra-cli -- evaluate-population validation/hidden_markov_likelihoods/fixtures/seizure_chain.model.json validation/hidden_markov_likelihoods/fixtures/seizure_chain.events.json
cargo run -p mantra-cli -- fit validation/hidden_markov_likelihoods/fixtures/seizure_chain.model.json validation/hidden_markov_likelihoods/fixtures/seizure_chain.events.json
cargo run -p mantra-cli -- information --kind monte_carlo_expected_fim validation/hidden_markov_likelihoods/fixtures/seizure_chain.model.json validation/hidden_markov_likelihoods/fixtures/seizure_chain.events.json
```

## What is checked, and what each check catches

| check | catches |
|---|---|
| value against a committed scipy brute-force grid (every state path, `scipy.stats.poisson`) and an independent Rust oracle | a wrong recursion, a transposed transition matrix, a dropped normalisation, a mishandled mixed emission; a mistake shared by production and the in-repo oracle |
| pipeline with missing and excluded records | a chain that steps across a skipped record |
| derivatives against finite differences, orders 3 and 4 entry by entry | a forward recursion that is right in value but wrong in a mixed partial |
| adjoint against the joint gradient | a per-record cotangent seed used where the chain needs the subject-level one |
| dense occasion path against finite differences | a chain that drops the coupling across an occasion switch |
| sampler: drawn states against the declared probabilities; residual-coordinate score mean over simulated data, with a mismatched-scorer control | a sampler and a likelihood that disagree about the chain (transition orientation, initial state) |
| Monte Carlo information against the observed curvature | a metric layout error (fixed, Omega and residual blocks) and a non-PSD metric |
| recovery through the default `Rtr` | an objective that is exact but cannot be fitted |
| continuous-time value, eta gradient and structural validation against a closed-form 2-state generator (`exp(Q t)` eigenvalue solution, algebraically independent of the production Padé [6/6] matrix exponential) | a wrong generator sign/orientation, a `dt`-scaling bug, a hand-rolled or mis-derived generator-matrix derivative (checked by step-size-independent agreement, not a single finite-difference step), and an ill-formed `transition_rates` declaration (both transition kinds present, neither present, a self-loop rate, a negative constant rate) silently accepted |

<!-- cost:start -->
Every row above except "recovery through the default `Rtr`" is also exercised every commit by
`crates/*/tests/hidden_markov_*.rs` (part of `just check`). The recovery fits are most of the cost of
`examples/hidden_markov_evidence.rs` (9 seeds, 16.8 s of fits in `reports/evidence.json`, median
1.69 s per fit; profiled: almost entirely inside `fit_rtr_with_hessian_action`'s Monte Carlo
metric assembly, expected since this likelihood has no per-record Fisher weight), so `just validation` no longer
regenerates this file's evidence/plots inline: run `just hidden-markov-evidence-full` on demand instead. The
isolated 16-replicate/20-subject assembly takes 0.112 s (`theta.monte_carlo_metric.seconds_per_assembly`) and the 60-replicate/8-subject information-accuracy check 0.215 s. Issue #229 profiled *why* that assembly was expensive:
`monte_carlo_score_information` ran its Monte Carlo replicates as separate, sequential rayon dispatches of only a few
subjects each, rather than one dispatch across all replicates, so dispatch/join overhead, not the per-subject
computation itself, dominated wall time (see History). Batching every `monte_carlo_*_score_information` variant's
replicates into one dispatch (`crates/mantra-information/src/monte_carlo.rs`) is a pure dispatch-mechanics change:
regenerating this file's evidence immediately before and after landing the fix reproduced every seed's iteration
count, convergence flag and objective value to full float precision (the fit behavior is unchanged) and shortened
the timings above.
<!-- cost:end -->

Mutation check (run for this stage): transposing the transition matrix inside the production recursion
(`log_transition[k][j]` for `[j][k]`) fails exactly the three all-paths-oracle tests (`objective`, `occasions`,
`paths`) and moves the scipy-grid errors from rounding level to order one (a hand-run mutation, not recorded in a report). The finite-difference derivative tests still
pass under that mutation, because they check the derivative of *whatever* value is produced; that is why every
value is also checked against an independent oracle. The sampler test is a check of the sampler against the
likelihood at the declared parameters (it stays green under this particular mutation, whose score mean happens to
vanish there), not a value check.

## Logits that are expressions (issue #385)

An initial or transition logit may be `{"expression": ...}`: a subject-level expression over structural-role
parameters, individual parameters (and so random effects) and time-invariant covariates, here
`logit P(calm -> cluster) = TCB + BETA * TRT + ETA_T`. Compilation lowers it to a constant state of the model's
`generic_ode` started at a synthetic individual parameter that holds the expression, and the chain reads it from the
subject's first scored record's state, so the logit enters every carrier the way a state-reading likelihood's state
does. `crates/mantra-engine/tests/hidden_markov_expression_logits.rs` holds the value to the all-paths oracle at the
hand-computed logit; the joint gradient and Hessian to finite differences of the objective; orders three and four to
finite differences of the next lower order; the eta-only, first-order, directional, cross and adjoint paths to the
joint derivatives; the sampler's first transition to the logit's probability (4,000 replicates per arm); decoding to
the forward marginal; and each refusal (a prediction, observation, clock or state leaf, a residual-role parameter
through `fixed`, an occasion effect, a series covariate) to its message. The same file holds the
`hmm-fev1-arm-split` example's two chains, one per arm, equal subject by subject and in the population objective to
one chain whose logit reads the treatment covariate.

The recovery fits below are on five-node adaptive Gauss-Hermite quadrature. On `LaplaceContinuous`, the first
research-gated question below (issue #203) is sharper for a random effect on a transition logit than for one on the
baseline: the reported Laplace arm reaches the truth's neighbourhood but stops short of the convergence test.
The study declares a conditional-mode tolerance of `1e-9` (`RuntimePolicy::eta_tolerance`). At the default `1e-5` the
modes bias the objective along a step by more than the decrease the gradient predicts near the optimum: two of five
fits stopped at a plateau with a gradient norm near `3e-3`, and seed 3 converged in 12 iterations at `1e-9`, to the same
objective.
A subject's conditional of the logit effect can have two modes: where the closing evaluation's search from the prior
mean finds a lower mode than the warm search the optimizer stopped on, the fit adopts it and resumes (issue #392's
rule, made a resumption by issue #385; the table's "resumed from lower modes"). A subject's conditional can also
sit at a fold, its conditional Hessian nearly singular against the prior: a grid scaled by that Hessian is spread far
wider than the prior there, and the objective has a near-cusp a fit can stall in. The study therefore declares the
`prior_floored` grid anchor (issue #403, `docs/agq.md` "The grid anchor"), the conditional-Hessian grid wherever no
prior-whitened eigenvalue is below one. A subject whose conditional has two competing modes is not remedied by either:
the objective follows the kept mode's branch, so it jumps where the kept mode changes and meets a wall where a branch
ends, and a trust region beside such a point collapses (issue #404). The study requires at least four of the five fits
to converge; a fit that does not stays in the table with its final gradient norm and names the subject it stalled
beside, and the estimates' summary is over the converged fits.
The study fits with the default `rtr`. Run with `lbfgs` and a budget of 400 after issue #404, it converged on
none of the five data sets: each line search accepted no step with the gradient norm just above the noise-floor
bound, on the four data sets `rtr` converges on as well (`validation/multimodal_conditionals`, "Other methods at
the stalls"). The report below was recorded before #404 widened a hidden chain's cold search (to two and three
prior SDs) and is kept as it was, by the owner's decision; on data set 2 the wider search leaves the stall where it
was.
`just on-demand hidden-markov-logit-evidence` writes the report.

<!-- expression_logits:start -->
### Values against an independent forward recursion

The model is the seizure chain above with `logit P(calm -> cluster) = TCB + BETA TRT + ETA_T`; `TCB` and `BETA` are real-domain fixed effects, `TRT` a time-invariant covariate and `ETA_T` a random effect in the subject block beside `ETA_R0`. For each of 12 simulated subjects, at a random-effect vector of its own, the production observation NLL is recomputed here from the closed-form baseline `Rate(t) = RINF + (R0 exp(ETA_R0) - RINF) exp(-K t)` and the hand-computed logit, by a forward recursion written for the renderer (NumPy and SciPy's Poisson mass).

| check | result | criterion |
|---|--:|--:|
| largest relative NLL error over 12 subjects | 6.6e-16 | below 1e-08 |

### Recovery

5 data sets of 200 subjects (half treated, a count every week for 26 weeks), each fitted with the default `rtr` with a budget of 120 iterations, on the Monte Carlo score metric, on `AdaptiveGaussHermiteContinuous` with 5 nodes per dimension on the `prior_floored` grid anchor and a declared conditional-mode tolerance of `1e-09`, from a start with no treatment effect and the intercept moved off. Convergence is a criterion. The control fits the same data without the `BETA * TRT` term. The criteria are on the two logit coordinates the issue adds; the variance of `ETA_T` is reported, not held to a criterion (26 binary-like steps per subject inform it weakly).

| parameter | truth | start | median estimate (converged fits) | range | criterion |
|---|--:|--:|--:|---|--:|
| `TCB` | -1.4 | -2.5 | -1.35 | -1.43 to -1.18 | ±0.35 |
| `BETA` | -1 | 0 | -1.06 | -1.19 to -1.03 | ±0.5 |
| `R0` | 6 | 7.33 | 6.2 | 5.51 to 6.42 | — |
| `K` | 0.15 | 0.129 | 0.162 | 0.13 to 0.184 | — |
| `RINF` | 2.5 | 3.05 | 2.51 | 2.42 to 2.58 | — |
| `BURST` | 6 | 8.1 | 5.97 | 5.85 to 6.01 | — |
| `T_BC` | -0.6 | -0.3 | -0.659 | -0.728 to -0.615 | — |
| Var(`ETA_T`) | 0.5 |  | 0.501 | 0.39 to 0.517 | — |

| seed | records in `cluster` | converged | iterations | final gradient norm | resumed from lower modes | objective minus objective at the truth | control without `BETA` minus fit (nats) | subjects the audit flags |
|--:|--:|:-:|--:|--:|--:|--:|--:|---|
| 1 | 1477 | yes | 14 | 8.2e-04 | 0 | -2.94 | 19.6 | — |
| 2 | 1606 | no | 61 | 2.6e-02 | 0 | -6.02 | 22.4 | — |
| 3 | 1554 | yes | 17 | 1.0e-06 | 0 | -4.79 | 20.5 | — |
| 4 | 1537 | yes | 11 | 2.5e-06 | 0 | -4.43 | 23.2 | — |
| 5 | 1638 | yes | 13 | 8.4e-06 | 0 | -7.39 | 21.3 | — |

The same data set (seed 1) fitted on `LaplaceContinuous`, the default objective, reaches the same neighbourhood but does not converge: `rtr` stops when its trust region collapses on steps the Laplace surface does not predict, and the fit's conditional-Hessian audit names the subjects whose conditional distribution of the logit effect is nearly singular or has two modes. A random effect on a transition logit of a 26-step chain is informed by a handful of switches per subject, so those conditional distributions are far from Gaussian and the Laplace term is rough where they change; the quadrature does not have that roughness. This is a finding about the approximation on this model, not a defect of the logit's derivatives, which the tests hold to central differences on every path.

| objective | converged | iterations | last refusal | `TCB` | `BETA` | objective minus objective at the truth | nearly singular subjects | subjects with two modes |
|:--|:-:|--:|:--|--:|--:|--:|--:|--:|
| `LaplaceContinuous` | no | 120 | `poor-model-agreement` | -1.42 | -1.04 | -7.69 | 1 | 0 |

![Recovery of the logit coordinates](assets/hidden-markov-expression-logits.png)
<!-- expression_logits:end -->

## One chain shared by several endpoints (issue #386)

A model may declare a chain of its own, `scientific_model.hidden_markov_chains`, whose states, initial and
transition logits (residual, constant or expression) are the chain's, not an endpoint's; each endpoint that joins it
declares `{"kind": "hidden_markov_member", "chain": ..., "emissions": [...]}`, its emission in every state. A visit is
the members' scored records at one time and is one step of the chain: its density in a state is the product of the
present members' emissions, and where the chain declares a `correlations` entry for two members whose emissions in
that state are both `normal`, a visit holding both is scored by their bivariate normal with that correlation (a
`residual` parameter on a `bounded` domain within `[-1, 1]`, or a constant). A member absent from a visit, missing or
excluded, contributes no factor, so its partner keeps its normal margin; two records of one member at one time, and a
censored record of a correlated member whose partner is observed at the same visit, are refused by name. The chain
owns its residual parameters, which follow every endpoint's in the residual layout. The sampler draws one path per
subject and the second member of a correlated pair from its normal law given the first; decoding reports the chain
once, every record with its visit's state probabilities; the objective decomposition is unavailable by name
(`shared_hidden_chain`), since the forward marginal does not factorize by endpoint.

`crates/mantra-engine/tests/hidden_markov_shared_chain.rs` holds the value to an all-paths enumeration whose visit
density is the bivariate normal written out (not the engine's correction term) over visits with an absent, a missing
and a censored member; the joint gradient and Hessian over every coordinate (the correlation's bounded chart
included) to central differences, with the higher-order and Hessian-vector carriers agreeing; the checkpointed
adjoint on an integrated `generic_ode` whose chain has an expression logit; a one-member chain to the same
`hidden_markov_likelihood`, value and gradient; the sampler's per-state correlation and shared path (4,000
replicates); decoding's smoothed probabilities to the enumeration; and each refusal. `just on-demand
hidden-markov-shared-chain-evidence` writes the report below.

The recovery fits are on `LaplaceContinuous`. A chain reads a subject's visits in either state, so many subjects'
conditionals have more than one mode, and the warm searches an optimizer carries go stale as it moves: the closing
evaluation finds lower modes, the fit resumes from them (#385), and on some data sets the budget runs out first, or a
subject sits at a fold. The `prior_floored` anchor (#403) at one node did not change that on the two data sets it
was tried on, so the study keeps the default objective. Mode-anchored objectives are not smooth where a subject's
kept mode changes (issue #404). Since #404 a cold search also starts two and three prior SDs out, where the
lower modes of subjects at these stalls lay (`validation/multimodal_conditionals`): every fit's objective fell, by
3.4 to 19.6 nats, and the same two data sets still stall. The study requires at least three of the five fits to converge; a fit that does not
stays in the table and names the subjects it stalled beside, and the estimates' summary is over the converged fits.

<!-- shared_chain:start -->
### Values against an independent forward recursion over visits

FEV1 and a patient-reported outcome (PRO) are members of one chain `copd`, so each weekly visit is one step and its state shifts both. FEV1's remission mean is `FEV1R exp(ETA_FEV1R)`, PRO's `PROR + ETA_PROR`; within a state the two are bivariate normal with correlation `RHO_R` (remission) or `RHO_E` (exacerbation), and `logit P(remission -> exacerbation) = TRE - SLP TRT` (an expression logit, issue #385). For each of 12 simulated subjects, with every fifth PRO and every seventh FEV1 record missing (a visit then holds one member, which keeps its normal margin), at a random-effect vector of its own, the production observation NLL is recomputed here by a forward recursion over visits written for the renderer, with SciPy's bivariate normal density for a visit holding both.

| check | result | criterion |
|---|--:|--:|
| largest relative NLL error over 12 subjects | below 1e-12 | below 1e-08 |
| visits holding one member | 96 | at least one |

### Recovery through the default optimizer

5 data sets of 120 subjects (half treated, both outcomes every week for 26 weeks), each fitted with the default `rtr` on the Monte Carlo score metric, on `LaplaceContinuous`, from a start with no treatment effect, no correlation and every other coordinate moved off. Convergence is a criterion. The control fits the same data with the same chain and independent emissions. The values follow Brekkan et al. (2019); the random effects are on the two remission means, where the Laplace approximation is at home (a random effect on the transition logit is issue #385's study above).

| parameter | truth | start | median estimate (converged fits) | range | criterion |
|---|--:|--:|--:|---|--:|
| `SLP` | 0.5 | 0 | 0.661 | 0.173 to 0.776 | ±0.5 |
| `TRE` | -2.94 | -2.2 | -3.06 | -3.29 to -3.02 | — |
| `SHIFT_F` | -0.25 | -0.05 | -0.25 | -0.251 to -0.246 | ±0.05 |
| `SHIFT_P` | 0.5 | 0.7 | 0.506 | 0.499 to 0.528 | ±0.1 |
| `RHO_R` | -0.33 | 0 | -0.335 | -0.356 to -0.313 | ±0.1 |
| `RHO_E` | -0.33 | 0 | -0.352 | -0.364 to -0.299 | ±0.15 |
| `SIG_F` | 0.122 | 0.15 | 0.122 | 0.121 to 0.126 | — |
| `SIG_P` | 0.224 | 0.273 | 0.224 | 0.223 to 0.226 | — |
| `PI_E` | -2.2 | -2 | -2.28 | -2.75 to -2.15 | — |
| `T_ER` | -1.73 | -1.53 | -1.86 | -1.96 to -1.54 | — |
| `FEV1R` | 2 | 2.21 | 2 | 1.99 to 2.02 | — |
| `PROR` | 2.5 | 2.26 | 2.5 | 2.48 to 2.54 | — |

| seed | visits in `exacerbation` | converged | iterations | objective minus objective at the truth | independent emissions minus fit (nats) | subjects the audit flags |
|--:|--:|:-:|--:|--:|--:|--:|
| 1 | 527 | yes | 16 | -9.29 | 135.9 | 0 |
| 2 | 533 | no | 120 | -4.66 | 126.1 | 1 |
| 3 | 564 | yes | 15 | -2.39 | 162.3 | 0 |
| 4 | 616 | no | 120 | -11.06 | 140.4 | 0 |
| 5 | 532 | yes | 17 | -9.22 | 178.7 | 0 |

![Recovery of the shared chain's coordinates](assets/hidden-markov-shared-chain.png)
<!-- shared_chain:end -->

## Research-gated open questions

Issue #82 stage 8 closed every open problem resolvable by writing more code (special-functions
substrate, the remaining censoring/Fisher-weight gaps, continuous-time transitions). Two genuine open
statistical/numerical questions remain and are tracked, with their own substrate → research questions →
evidence → decision-gate framing, in
[issue #203](https://github.com/jprybylski/mantra/issues/203):

1. **The Laplace approximation is shaky for a chain.** The conditional log-posterior of a subject's random
   effect is not always log-concave (an ambiguous subject's data can be explained by several state paths), so its
   observed Hessian can be nearly singular or indefinite, and the Laplace log-determinant then has a very large
   gradient. Some fits therefore end without the strict gradient certificate although the estimates are good (see
   the recovery table). Whether a projected/expected curvature for the log-determinant, or quadrature over eta,
   resolves this — or the conditional posterior is fundamentally multi-modal here — is open.
2. **A chain's transition and initial-state logits recover poorly on a short, thin per-subject occasion design.**
   With state-independent IOV (see "Generality" below), the fixed effects (`CL`, `V`) recover tightly across
   independently simulated datasets, but the chain's own logits do not — one seed's estimate can be far from the
   truth, and none of the runs meets the strict gradient certificate. The design here gives each subject only 2
   occasions and about 5 transitions total, which is thin for 3 logit parameters; whether this is fixable with
   more data, more iterations, or needs the log-determinant fix in (1) is not established.

## Permanent limitations

Not open work items — each has an established reason writing more code does not close it:

3. **No IOV block elimination.** A chain couples every pair of occasion blocks through the forward algorithm,
   which the block-eliminated carrier's arrow-structure assumption (occasion blocks couple only through eta)
   structurally cannot represent without silently dropping real curvature — proven, not merely unimplemented
   (`reject_arrow_structured`, `crates/mantra-engine/src/hidden_markov.rs`). The dense occasion-aware carrier is
   the only path, and its cost scales accordingly with the occasion count.
4. **A discrete or `mixed_likelihood` emission still has no CDF, hence no censored branch and no closed-form CDF
   for decoding's pseudo-residuals, for a family that itself has none**: `skew_normal` (needs Owen's T function),
   `beta_binomial` and `shifted_binomial` (their CDFs are sums that do not reduce to a single
   regularized-incomplete-beta call), `ordered_logistic` (its "censoring" would be a cutpoint-indexed sum, a
   different shape of computation from every other family), and a `mixed_likelihood` with a non-empty `exclude`
   list. Every other library family — including, since issue #82 stage 8, the discrete ones (bernoulli,
   geometric, discrete_uniform, poisson, binomial, neg_binomial_2) — is censorable. The same permanent/documented
   gap as the plain `distribution`/`mixed_likelihood` kinds, not specific to hidden-Markov chains.
5. **A trial step can leave the emission support.** An identity-link Poisson rate that a random-effect step drives
   below zero is a record error, and it aborts that fit; a log-link baseline avoids it.
6. **The fitter's metric is a Monte Carlo estimate** (16 simulated population replicates per assembly, a fixed
   seed): a noisy preconditioner, not an exact expected information, with cross-block information dropped. It costs
   about 16 extra gradient evaluations per outer iteration. This is not specific to hidden-Markov chains: it is
   the metric for *any* likelihood whose closed-form Fisher weight is `Unsupported` (e.g. `skew_normal`), and it
   extends to the occasion-aware fitter (fixed, Omega, Pi and residual blocks) for a chain with IOV.

<!-- evidence:start -->
### Scenarios

| scenario | states | what it is |
|---|--:|---|
| `two_state` | 2 | Two states on a one-compartment prediction: quiet: poisson(lambda = exp(pred)); active: poisson(lambda = exp(pred + DELTA)); initial and transition probabilities are relative logits (PI_ACTIVE, T_QA, T_AQ) |
| `three_state_mixed` | 3 | Three states, the third a zero-inflated Poisson: quiet and active as above; burst: mixed_likelihood, a point mass at 0 beside poisson(lambda = exp(pred + DELTA_B)), weight logit Z |
| `biomarker` | 2 | A continuous biomarker with left and right censoring: low: normal(pred, SIG); high: normal(pred + SHIFT, SIG); a censored record steps the chain with each state's own CDF mass |
| `two_state_gap` | 2 | Two states with gap-dependent transitions: as two_state; logit(quiet -> active) = T_QA + G_QA ln(1 + dt), logit(active -> quiet) = T_AQ + G_AQ ln(1 + dt); dt is the time since the previous scored record (a missing record's slot is included) |

### Accuracy against scipy and the independent oracle

The production subject-level forward algorithm scores every case of a committed scipy brute-force grid (`fixtures/scipy_grid.json`, written by `validation/scripts/generate_hidden_markov_grid.py`: every state path enumerated in natural scale with `scipy.stats.poisson`, no recursion) and the same cases against an independent Rust all-paths oracle. *Pipeline* rows push a subject with missing and excluded records through prediction, record states and the objective at three random-effect values. A transposed transition matrix moves the value by the *control* amount, so agreement is not vacuous.

| scenario | grid cases | max rel. error vs scipy | vs Rust oracle | pipeline (all observed / missing+excluded) | transposed-chain control |
|---|--:|--:|--:|---|--:|
| `two_state` | 24 | 5.7e-16 | 3.8e-16 | 1.9e-16 / 2.0e-16 | 0.82 |
| `three_state_mixed` | 24 | 1.0e-15 | 3.4e-16 | 3.2e-16 / 2.0e-16 | 1.03 |
| `biomarker` | 24 | 2.3e-16 | 2.3e-16 | 1.7e-16 / 1.1e-16 | 0.14 |
| `two_state_gap` | 24 | 9.9e-16 | 2.0e-16 | 0.0e+00 / 1.4e-16 | 1.79 |

### Derivatives

Automatic derivatives of the forward algorithm against finite differences of the production objective (orders 3 and 4: against finite differences of the next lower automatic order, every tensor entry). The Hessian-vector jet contracts the Hessian against the direction; on `generic_ode` the two-phase adjoint (forward pass, subject-level `d nll / d prediction`, backward sweep), the forward directional derivative and the conditional-mode cross term are checked against the joint gradient and finite differences.

| scenario | quantity | errors |
|---|---|---|
| `two_state` | eta gradient and Hessian (3 coordinates) | gradient 2.7e-10, hessian 6.2e-08 |
| `two_state` | joint fixed, residual and eta (10 coordinates) | gradient 2.8e-10, hessian 4.1e-07 |
| `three_state_mixed` | eta gradient and Hessian (3 coordinates) | gradient 2.1e-10, hessian 8.8e-08 |
| `three_state_mixed` | joint fixed, residual and eta (17 coordinates) | gradient 2.2e-10, hessian 3.4e-07 |
| `two_state` | orders 3 and 4 (10 coordinates, every entry) | fourth_order 1.7e-06, third_order 4.6e-07 |
| `two_state` | Hessian-vector jet against the contracted Hessian | error 5.2e-15 |
| `seizure_chain` | generic_ode: two-phase adjoint, directional, eta-theta cross | adjoint 5.0e-06, cross 3.2e-09, directional 2.5e-09 |

Limits: value `1e-12`; gradient `1e-07`; Hessian `1e-05`; order 3 `1e-05`; order 4 `0.0001` (finite-difference limited); adjoint `0.0001`.

### Simulation

Simulation draws the latent path (one step per scored record) and then each record from the state it reaches. Over 3000 simulated subjects the drawn first state and every transition follow the declared probabilities, and the residual-coordinate score of the objective has mean zero over simulated data. The same score with a different `T_QA` is decisively off zero.

| scenario | states | max abs z, initial state | max abs z, transitions |
|---|---|--:|--:|
| `two_state` | quiet, active | 1.18 | 1.15 |
| `three_state_mixed` | quiet, active, burst | 0.56 | 2.31 |

Score-mean check (`two_state`): worst |z| `1.24` when the scorer is the sampler's model (limit `4.5`), `27.8` when `T_QA` is off by 0.8 (must exceed `8`).

### State decoding and forward pseudo-residuals

`mantra decode` reports, at each subject's conditional mode, the predicted/filtered/smoothed state probabilities (forward-backward), the Viterbi most probable path, and forward pseudo-residuals (`Phi^-1` of the forward predictive CDF; uniform, hence `N(0, 1)`, when the model is right). All four agree with brute-force enumeration of every state path to machine precision, and the pseudo-residuals are calibrated under the sampling model but not under a shifted one.

| scenario | scored records | max error: predicted | filtered | smoothed | Viterbi log-prob. error |
|---|--:|--:|--:|--:|--:|
| `two_state` | 5 | 1.1e-16 | 1.1e-16 | 3.2e-15 | 1.4e-14 |
| `three_state_mixed` | 3 | 1.1e-16 | 2.2e-16 | 8.9e-16 | 3.6e-15 |
| `biomarker` | 5 | 6.7e-15 | 1.3e-14 | 3.4e-15 | 4.6e-14 |
| `two_state_gap` | 5 | 1.1e-16 | 3.3e-16 | 5.6e-16 | 7.1e-15 |

| scenario | wrong parameter | matched mean, sd, KS | wrong (+shift) mean, sd, KS |
|---|---|---|---|
| `biomarker` | `SHIFT` +1.5 | -0.009, 0.990, 0.008 | -0.197, 0.797, 0.134 |
| `two_state` | `DELTA` +1.5 | +0.005, 0.968, 0.022 | +0.017, 0.792, 0.176 |

Limits: decoding agreement `1e-09`; matched KS `< 0.05`; wrong-model KS `> 0.1` (11200 records per matched run).

The `biomarker` scenario behind the left panel below is a two-state disease-severity chain — `low` and `high` — observed through one continuous marker rather than a count: `low` is `Normal(pred, SIG)`, `high` is `Normal(pred + SHIFT, SIG)` with `SHIFT = 3.0`, `SIG = 0.8`, and transitions `P(low -> high) = expit(T_QA) = 0.18`/record, `P(high -> low) = expit(T_AQ) = 0.31`/record (fixture: `crates/mantra-engine/tests/support/hidden_markov_scenarios.rs::biomarker`). It is the scenario the censored-emissions figure below uses too, since a continuous marker (unlike a Poisson count) is what gives a BLQ-style detection limit. Each QQ panel plots a forward pseudo-residual quantile against its theoretical `N(0, 1)` quantile twice: once scored under the model the data was actually simulated from (`matched`, teal — on the `y = x` line if the chain, its transitions and its emissions are all correct) and once scored as if `SHIFT` (`biomarker`, left) or `DELTA` (`two_state`, right) were 1.5 larger than the truth (`wrong`, pink — visibly off the line in the tails, with a larger Kolmogorov-Smirnov statistic in the legend). A residual diagnostic is only useful if it does both.

![Decoding](assets/hidden-markov-decoding.png)

### Censored emissions

A state's censored branch (the library family's own CDF) scores a censored record without dropping it from the chain: the record still steps the transition, contributing `ln F_k(lloq)` (or the right/interval form) instead of the density. Checked against the scipy grid and the Rust oracle above (the `biomarker` row) and, here, against a long simulated run with a fixed detection limit.

On a 40-record run at `LLOQ = 1`: 23 records fell below it (23 of 27 true-`low` weeks, 0 of 13 true-`high` weeks), and the Viterbi path recovered the true state in 100% of records despite the censoring.

![Censoring](assets/hidden-markov-censoring.png)

### Gap-dependent transitions

A transition target may carry `gap_terms`: `logit + sum coefficient * g(dt)`, `dt` the time since the previous *scored* record (a missing record's slot is included in the gap, not stepped separately). Simulated frequencies over 6000 subjects agree with the model probabilities at every tested gap (worst |z| `2.01`, limit `4.5`); `G_QA = 0.6`, `G_AQ = -0.5`.

![Gap-dependent transitions](assets/hidden-markov-gap.png)

### Generality: the Monte Carlo metric is not hidden-Markov-only

The Monte Carlo score-outer-product metric applies to any likelihood with no usable per-record Fisher weight, not only a hidden-Markov chain: `skew_normal` (needs Owen's T for a closed form) used to be refused by every Fisher-type optimizer and had to run under a gradient-only one (`Lbfgs`); it now fits through the **default `Rtr`**.

| | over 9 seeds |
|---|---|
| truth (`OMEGA_SN`) | 0.3 |
| median estimate | 0.29 |
| converged (strict `1e-5` certificate) | 9/9 |

A hidden-Markov chain with a **state-independent** occasion-level random effect (IOV on `CL`, the chain running unchanged across the occasion switch) fits through the occasion-aware trust-region fitter (`fit_trust_region_occasion`), whose metric is likewise the Monte Carlo score outer product of the occasion-aware closure (fixed, Omega, Pi and residual blocks), over 3 independently simulated datasets refit from the same perturbed start. `CL` and `V` (fixed effects driven directly by the observed concentrations) recover to a tight median; the chain's own logits (`PI`, `T_CB`, `T_BC`) do not, and are reported rather than asserted tight (see the note below the table).

| parameter | truth | perturbed start | median fitted | per-seed estimates | median rel. error |
|---|--:|--:|--:|---|--:|
| `CL` | 4 | 4.89 | 3.45 | 3.45, 7.29, 2.37 | 14% |
| `V` | 20 | 24.4 | 20.4 | 20.4, 17.2, 25.3 | 2% |
| `SHIFT` | 2 | 2.4 | 2.38 | 0.591, 2.38, 2.38 | 19% |
| `PI` | -0.4 | -0.7 | 0.161 | 17.5, -1.41, 0.161 | 112% |
| `T_CB` | -1.1 | -0.7 | -4.9 | -10.5, 2.99, -4.9 | 345% |
| `T_BC` | -0.7 | -1 | -2.54 | -2.54, -76.7, 0.247 | 263% |

None of the 3 runs met the strict `1e-5` gradient certificate within 40 iterations (a short, thin design: 2 occasions and about 6 scored records per subject), though every run's trust-region objective did not increase from its start; per-seed objectives and iteration counts are in `reports/evidence.json`. The fit's own metric is confirmed Monte Carlo in every run (`metric_is_monte_carlo: True`). Parameter uncertainty (`estimate_occasion_parameter_uncertainty`, the same Monte Carlo estimate read as a dense covariance) returns status `Warning` rather than erroring, on the first seed's fit (1.7 s). The chain-logit instability on this short, thin per-subject design (transition and initial-state parameters estimated from only ~5 transitions per subject) is noted as an open problem alongside the Laplace-approximation caveat below.

![Generality](assets/hidden-markov-generality.png)

### Expected information: the Monte Carlo score outer product

On the seizure chain at its true parameters (8 subjects, 60 simulated replicates, 480 subject scores, 0.2 s) the per-subject score outer product `(1/S) sum s s^T` is positive semi-definite and has the same diagonal scale as the mean observed Laplace Hessian of the same replicates (ratio within `3`x; they differ because the Laplace approximation is not exact). The observed curvature is not a usable metric on its own: **95%** of the subject Hessians are not positive definite.

| coordinate | Monte Carlo outer product | mean observed Hessian |
|---|--:|--:|
| `log_R0` | 41.7 | 32.2 |
| `log_K` | 13.6 | 14.3 |
| `log_RINF` | 110 | 110 |
| `log_BURST` | 170 | 168 |
| `PI` | 0.969 | 0.755 |
| `T_CB` | 12.3 | 13.7 |
| `T_BC` | 10.1 | 10.2 |
| `omega_log_cholesky_0_0` | 3.38 | 6.83 |

### Parameter recovery through the default `Rtr`

Each of 9 datasets simulates 20 subjects for 26 weeks from the true chain (random effects and latent path drawn), then refits from a perturbed start (fixed effects by `exp(+/-0.25)`, residual coordinates by +0.5 / -0.4) with the default `Rtr` (the metric is the Monte Carlo score outer product, reported in every fit's diagnostics). Failed and non-converged fits stay in the denominator; each estimate is the returned model.

| parameter | truth | median | IQR | relative error |
|---|--:|--:|---|--:|
| `R0` | 6 | 6.07 | 5.95 to 6.34 | 1.1% |
| `K` | 0.15 | 0.152 | 0.132 to 0.177 | 1.5% |
| `RINF` | 2.5 | 2.45 | 2.41 to 2.49 | 2.0% |
| `BURST` | 6 | 5.9 | 5.71 to 6.36 | 1.7% |
| `PI` | -0.7 | -0.684 | -1.05 to -0.084 | 2.3% |
| `T_CB` | -1.4 | -1.45 | -1.46 to -1.4 | 3.5% |
| `T_BC` | -0.6 | -0.599 | -0.711 to -0.518 | 0.2% |
| `omega R0` (variance) | 0.09 | 0.0496 | | 45% |

Of 9 fits, 9 met the strict `1e-5` gradient certificate, 0 returned without it (all below a final gradient norm of `0e+00`) and 0 raised an error (seed(s) none: a trial random-effect step drove the ODE baseline negative, so an identity-link Poisson rate left its support). Median wall time per fit `1.7` s. Every median is within 25% of the truth (in units of `max(|truth|, 0.5)`).


### The worked example: simulated data and latent states

The data in `fixtures/seizure_chain.events.json` are recovery dataset seed 3: 20 subjects, 500 scored weeks (20 missing weeks, which the chain steps across without a transition), simulated from the true chain. The true weekly states are in `reports/seizure_chain_states.json`; the figures below show them beside what the fitted chain implies.

![The chain](assets/hidden-markov-model.png)

![Simulated states, posterior and counts](assets/hidden-markov-states.png)

![Four subjects](assets/hidden-markov-seizures.png)

#### Per-subject summary of the simulated data

| subject | scored weeks | missing weeks | total seizures | true cluster weeks | longest cluster run | conditional-mode eta(R0) |
|---|--:|--:|--:|--:|--:|--:|
| P00 | 24 | 2 | 115 | 8 | 3 | +0.03 |
| P01 | 26 | 0 | 125 | 10 | 3 | +0.09 |
| P02 | 24 | 2 | 120 | 8 | 4 | +0.09 |
| P03 | 26 | 0 | 186 | 14 | 6 | +0.06 |
| P04 | 24 | 2 | 97 | 5 | 3 | -0.08 |
| P05 | 26 | 0 | 141 | 16 | 10 | -0.15 |
| P06 | 24 | 2 | 141 | 9 | 4 | +0.06 |
| P07 | 26 | 0 | 105 | 3 | 2 | -0.07 |
| P08 | 24 | 2 | 114 | 5 | 2 | +0.05 |
| P09 | 26 | 0 | 105 | 5 | 3 | -0.12 |
| P10 | 24 | 2 | 118 | 8 | 6 | -0.08 |
| P11 | 26 | 0 | 195 | 15 | 6 | +0.05 |
| P12 | 24 | 2 | 116 | 6 | 3 | -0.00 |
| P13 | 26 | 0 | 163 | 10 | 4 | -0.00 |
| P14 | 24 | 2 | 110 | 4 | 3 | +0.09 |
| P15 | 26 | 0 | 119 | 7 | 2 | -0.11 |
| P16 | 24 | 2 | 137 | 8 | 3 | +0.11 |
| P17 | 26 | 0 | 115 | 6 | 4 | -0.02 |
| P18 | 24 | 2 | 142 | 11 | 9 | +0.06 |
| P19 | 26 | 0 | 154 | 10 | 5 | +0.09 |

#### Latent states: occupancy, transitions and emissions

| | calm | cluster |
|---|--:|--:|
| weeks in the state (true) | 332 | 168 |
| mean seizures per week (true state) | 3.19 | 9.29 |
| initial probability, true / fitted | 0.668 / 0.665 | 0.332 / 0.335 |

| transition | true | simulated (count) | fitted |
|---|--:|--:|--:|
| calm -> calm | 0.802 | 0.813 (256) | 0.811 |
| calm -> cluster | 0.198 | 0.187 (59) | 0.189 |
| cluster -> calm | 0.354 | 0.388 (64) | 0.401 |
| cluster -> cluster | 0.646 | 0.612 (101) | 0.599 |

`BURST` (extra weekly seizures in a cluster): true 6, fitted 6.36. The fit returned objective `1243.82` in 8 iterations (converged: True) against `1246.49` at the true parameters on the same data.

![Counts by state](assets/hidden-markov-emissions.png)

#### What the fitted chain implies about each week

Smoothed `P(cluster)` by an independent forward-backward at the fitted parameters (an illustration computed by the evidence example; MANTRA does not decode states): mean `0.82` in true cluster weeks against `0.07` in true calm weeks, `92%` of the 500 weeks classified correctly at 0.5, mean log loss `0.23`.

#### The first weeks of the first subject

| week | count | true state | true baseline | fitted baseline | fitted P(cluster) |
|--:|--:|---|--:|--:|--:|
| 1 | 7 | calm | 4.20 | 5.54 | 0.09 |
| 2 | 4 | calm | 3.96 | 5.04 | 0.01 |
| 3 | 5 | calm | 3.76 | 4.63 | 0.09 |
| 4 | 15 | cluster | 3.58 | 4.28 | 1.00 |
| 5 | 5 | calm | 3.43 | 3.99 | 0.14 |
| 6 | 4 | calm | 3.30 | 3.74 | 0.02 |
| 9 | 2 | cluster | 3.01 | 3.22 | 0.01 |
| 10 | 8 | cluster | 2.94 | 3.10 | 0.91 |
| 11 | 16 | cluster | 2.88 | 3.00 | 1.00 |
| 12 | 0 | calm | 2.83 | 2.92 | 0.00 |
| 13 | 2 | calm | 2.78 | 2.85 | 0.00 |
| 14 | 3 | cluster | 2.74 | 2.79 | 0.04 |

### Implementation inside MANTRA

#### The compiled chain

The wire kind compiles to a `CompiledCustomLikelihood` with family `hidden_markov_likelihood` and expected-information support `MonteCarloScore`; each state keeps the stand-alone likelihood its emission would have on its own, and the initial and transition tables are relative logits indexed by declared state order. The per-record `observed_nll` slot is a sentinel (`ln(-1)`): a path that scores one record alone fails loudly.

| state | emission family | emission's own residual parameters |
|---|---|---|
| `calm` | poisson | none |
| `cluster` | poisson | `BURST` |

| logit table | to `calm` | to `cluster` |
|---|---|---|
| initial | constant 0 | PI (residual coordinate 1) |
| from `calm` | constant 0 | T_CB (residual coordinate 2) |
| from `cluster` | T_BC (residual coordinate 3) | constant 0 |

Residual coordinate layout (the chain's `parameter_ids`, emission parameters first, then the initial logits, then each transition row): `BURST`, `PI`, `T_CB`, `T_BC`.

#### Coordinates and the fitters' metric

The Laplace closure's `theta` is `[fixed_log; residual; omega_log_cholesky; pi]`: 3 fixed, 4 residual and 1 Omega coordinate(s) here (`log_R0`, `log_K`, `log_RINF`, `log_BURST`, `PI`, `T_CB`, `T_BC`, `omega_log_cholesky_0_0`). The fitters' Fisher-type metric is block-diagonal `[fixed | omega | residual]`. With no per-record Fisher weight it is the diagonal blocks of a Monte Carlo score outer product: 16 simulated population replicates of 20 subjects give 320 subject scores and cost `0.11` s per assembly (once per accepted iterate, shared by the three blocks).

#### Which paths run the chain, and their cost

| path | `hidden_markov_likelihood` (ms) | plain Poisson (ms) | ratio |
|---|--:|--:|--:|
| objective value | 0.17 | 0.0736 | 2.3x |
| eta gradient + Hessian | 0.081 | 0.0405 | 2.0x |
| joint gradient + Hessian | 0.195 | 0.134 | 1.5x |
| joint orders 3+4 (dense) | 5.03 | 1.04 | 4.8x |
| two-phase adjoint gradient | 2.8 | 2.18 | 1.3x |

Timings are one call on a 26-record `generic_ode` subject on the same baseline (the chain against a plain per-record Poisson); the dense third/fourth-order tensors dominate. The forward recursion itself is linear in the record count and about `K^2` in the state count.

![Cost](assets/hidden-markov-cost.png)

### Figures

![Accuracy](assets/hidden-markov-errors.png)

![Sampler](assets/hidden-markov-sampler.png)

![Decoding](assets/hidden-markov-decoding.png)

![Censoring](assets/hidden-markov-censoring.png)

![Gap-dependent transitions](assets/hidden-markov-gap.png)

![Information](assets/hidden-markov-information.png)

![Recovery](assets/hidden-markov-recovery.png)

![Generality](assets/hidden-markov-generality.png)
<!-- evidence:end -->

## History

- Issue #224 (before the dispatch fix): the 9-seed recovery fits alone cost about 115 s of the roughly 119 s `examples/hidden_markov_evidence.rs` took, almost entirely in the Monte Carlo metric assembly; superseded by the cost paragraph above (the measured seconds are in `reports/evidence.json`); the profile was never written to a report.
- Issue #229: profiling found 98.8% of the sampled time in rayon's worker-wait latch, not arithmetic. Batching the replicates into one dispatch moved the isolated assembly from 0.44 s to 0.34 s, the information-accuracy check from 0.83 s to 0.53 s, and the 9-seed recovery total from 60.2 s to 50.5 s (median per fit 6.0 s to 5.0 s), with every seed's iteration count, convergence flag and objective unchanged; superseded by the current timings in `reports/evidence.json`; the before values were never written to a report.

<!-- evidence-tier: full -->

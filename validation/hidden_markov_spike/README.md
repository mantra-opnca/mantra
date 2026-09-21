# Hidden-Markov likelihood spike (issue #82, stage 7a)

This is a research spike, not a shipped kernel. It answers whether a subject-level forward-algorithm
likelihood can be built on MANTRA's existing dual-number machinery with exact derivatives, what the
adjoint, expected information and simulation would need, and which decisions the user must take before
stage 7 is built. It is **not** part of `just validation`.

## Context

Stage 6 (`observed_lag_likelihood`) conditions a record on the previous *observed* value. That value is
data, so every derivative stays per-record and the objective is still a sum over records. A hidden state
is different: the subject's likelihood is `p(y_1..y_T) = sum over state paths`, which is not a sum of
per-record terms, and the state posterior depends on eta through every earlier prediction.

The survey of the engine found that the per-subject `nll` is a plain per-record sum at about ten places
(value, eta gradient/Hessian, joint `[fixed; residual; eta]` derivatives, order 3/4, the Hessian-vector
jet, directional and cross-directional derivatives, the occasion/IOV and block-elimination copies), that
the checkpointed ODE adjoint seeds a per-record cotangent through a `dgdu` closure, and that
`ResidualError::fisher_weight` is a per-record scalar consumed by every information path.

## Method

`crates/mantra-engine/tests/hidden_markov_spike.rs`, using only public APIs:

- `forward_nll<D: DualNumber>` is a log-space forward recursion (`alpha_t(k) = logsumexp_j(alpha_{t-1}(j) +
  ln A_jk) - nll_emission(t, k)`), generic over the dual type, so the same code gives the value, the eta
  gradient/Hessian (`SecondOrderDual`) and orders 3 and 4 (`HigherOrderDual`).
- Per-state emissions are scored by the **production** `distribution` (Poisson) expression, evaluated at
  the production eta-dual prediction (`simulate_subject_with_second_order_sensitivities`) scaled by
  `exp(delta_k)`.
- The oracle enumerates all `K^T` state paths in natural scale with `mantra_reference`'s Poisson pmf; it
  shares no code with the recursion.

## Results

| question | evidence | result |
|---|---|---|
| RQ1 value | forward vs all-path enumeration, K = 2 and 3, T = 6 | agree to 1e-12 |
| RQ1 eta derivatives | AD gradient/Hessian (3 etas) vs finite differences of the oracle | gradient 1e-7, Hessian 1e-5 relative |
| RQ1 orders 3, 4 | `HigherOrderDual` d3, d4 vs finite differences of the next lower AD order, all entries, plus order-0/1/2 agreement with `SecondOrderDual` | d3 1e-6, d4 1e-5 relative |
| RQ1 stability | transition probability 4e-18 (logit -40) | value and derivatives finite, equal across dual types |
| negative controls | transposed transition matrix, transitions dropped (static mixture), unnormalised initial distribution | each moves the value by more than 1e-3 and fails the oracle test |

### RQ2: missing, excluded and censored records

Dropping a record (no time step) and keeping it as a step with unit emission (a transition happens, no
data) give different likelihoods (test `skipping_a_record_and_scoring_it_with_unit_emission_are_different_models`),
so this is a modelling decision, not bookkeeping. A censored record has a proper contribution in principle
(`ln` of a CDF mass per state) but stays an explicit error for the library kinds until the CDF gap of #82
is closed.

### RQ3: cost

Milliseconds for one forward pass, release build (`cost.json`); cost is linear in `T` and about `K^2 T`:

| K | T | order 2, dim 3 | order 2, dim 12 | order 3, dim 6 | order 4, dim 6 |
|---|---|---|---|---|---|
| 2 | 10 | 0.26 | 0.21 | 0.43 | 1.51 |
| 2 | 50 | 0.42 | 0.84 | 1.73 | 7.05 |
| 2 | 200 | 0.72 | 2.08 | 4.00 | 21.21 |
| 3 | 10 | 0.05 | 0.14 | 0.38 | 1.96 |
| 3 | 50 | 0.23 | 0.74 | 2.05 | 10.31 |
| 3 | 200 | 0.88 | 3.00 | 7.89 | 39.99 |
| 5 | 10 | 0.09 | 0.34 | 0.92 | 4.72 |
| 5 | 50 | 0.47 | 1.80 | 4.94 | 25.41 |
| 5 | 200 | 1.89 | 7.32 | 19.64 | 102.22 |

The order-4 cost is a dense `HigherOrderDual` of dimension 6; a production run would use the gradings
the per-record path already uses (`HigherOrderDual` constants combine with graded operands).

### RQ4: expected information

There is no per-record Fisher weight for an HMM, and `subject_data_fisher_information` runs in the default
identifiability screen at the top of `evaluate_subject_detailed_inner`, so an `Unsupported` HMM would fail
`evaluate_subject` under the default policy (only `unidentifiable_eta_policy = Ignore` skips it). Options
measured on 20 000 simulated 6-record datasets at the true parameters (`information.json`, 4 coordinates):

- **Observed information** (the Hessian of the forward objective) is not usable as a metric: it is not
  positive definite in **88.6 %** of datasets.
- **Monte Carlo score outer product** `mean(s s^T)` is positive semi-definite by construction and unbiased
  for the expected information: it matches the mean Hessian on the diagonal (2.338 vs 2.363, 5.935 vs 5.980,
  0.161 vs 0.162, 0.156 vs 0.156), and the `H - s s^T` identity holds (z = -0.57 on the checked entry).
- Exact forward-backward marginals give the score directly (RQ5), so the MC route costs one forward pass
  with gradient per simulated dataset and is deterministic for a fixed seed.

Not established: how many draws `Rtr` needs per subject per iteration, and whether a noisy metric hurts
convergence. That needs the production kernel; it is a decision-gate item.

### RQ5: the adjoint seed

`dL/dpred_t` for every record comes from one forward pass with each record's prediction seeded as its own
coordinate, and equals the forward-backward posterior expectation of the per-state emission derivative
(`sum_k gamma_t(k) d nll_emission(t,k) / d pred_t`, checked to 1e-11 against an independent natural-scale
forward-backward). The chain rule `sum_t g_t grad_eta pred_t` reproduces the forward objective's eta
gradient to 1e-11. So the adjoint can be made two-phase: a forward pass over all chunks producing
predictions, one subject-level pass producing the `g_t` vector, then the backward chunks seeded with `g_t`
in place of the per-record `dgdu` closure (`ode.rs:4437-4452`). Not built: the redesign of
`ode::simulate_subject_ode_forward_adjoint`, which today evaluates `dgdu` while sweeping.

### RQ6: simulation

Simulating the latent path then the emissions and scoring the result with the forward objective gives
scores with mean zero (all four coordinates within |z| <= 3.3 at 20 000 draws; a scan of three further
seeds stays within |z| <= 2.7). A sampler that walks the transition matrix along the wrong axis gives
transition-logit scores at z = -16.5 and +23.3, so the check has power.

## Decision gate

Taken by the user on 2026-09-21:

1. **Skip semantics: no step over the gap.** A missing/excluded record contributes no emission and no
   transition; the chain advances one step per scored record.
2. **Expected information: Monte Carlo score outer product** with a fixed per-subject seed stream, declared
   as a new `ExpectedInformationSupport` variant so default `Rtr` works. Observed information is rejected as
   a metric (88.6 % indefinite).
3. **Adjoint: two-phase** (forward pass, subject-level `dL/dpred`, backward chunks seeded with it).
4. **Emissions: library `distribution` and `mixed_likelihood`** (a state's emission may be a
   `mixed_likelihood`, so zero-inflated states work from the start).
5. **State parameters:** transition and initial probabilities as relative-logit residual parameters with the
   row-stochastic constraint built in.

## Scope limits

The spike covers eta derivatives (second order through the production seam) and orders 3 and 4 on a
generic coordinate vector. It does not differentiate through residual-typed transition logits inside a full
plan, the occasion/IOV paths, the joint `[fixed; residual; eta]` assembly, or the CLI. Findings are about the
recursion, not the ten summation sites, which must all switch to a subject-level function together in
production.

## Reproducing

```sh
cargo test -p mantra-engine --test hidden_markov_spike
cargo test --release -p mantra-engine --test hidden_markov_spike -- --include-ignored   # rewrites reports/
```

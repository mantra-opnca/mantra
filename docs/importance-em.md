# Importance-sampling EM (issue #304)

`--optimizer importance-em --population-objective importance-sampling-em
--importance-em-request RULES.json` (`mantra_fit::fit_importance_em`, `FitConfig::importance_em`,
`mantra fit-pipeline`). The design and its sources are in
[`extended-inference.md`](extended-inference.md) section 4; this page says what the stage does,
what it reports and what it refuses.

Importance-sampling EM is Monte Carlo EM. Its E-step is an importance sample of each subject's
conditional distribution, drawn by the same sampler the `importance-sampling` evaluation uses
(`mantra_engine::importance_sampling`). Its M-step is the shared one of
[`iterative-two-stage.md`](iterative-two-stage.md), unchanged. It is an opt-in stage, never the
production estimator, and never authoritative in a pipeline. NONMEM's `IMP` and `IMPMAP` name the
proposal policies it offers (see "Mode-refreshed normal proposals" below); no compatibility with
any tool is claimed.

## One iterate

At iterate `k`, from the current point `psi_k`:

1. **Proposals.** Each subject's proposal comes from the declared policy:
   - `mode_curvature`: the subject's conditional mode and the inverse of its conditional Hessian,
     from a production Laplace evaluation at `psi_k`.
   - `moment_adaptation`: the previous iterate's weighted mean and covariance of the subject's
     draws, moved with the M-step's means and written in the new factor. A subject whose effective
     sample size fell below `refresh_below_effective_sample_size`, or whose weighted covariance has
     no factor, is refreshed from its mode, and named in `refreshed_subjects`.
   - `hybrid` (the default, every 5 iterates, refresh floor 50): `moment_adaptation`, with every
     subject refreshed from its mode every `mode_refresh_every` iterates.

   The proposal is a Student's t (default four degrees of freedom) or a normal with that centre and
   covariance, times `proposal_scale`. A subject with no conditional covariance has no proposal: it
   is named, and no repaired factor stands in.
2. **E-step.** Each subject draws its sample on a stream keyed by `(seed, "importance-em/v1", k,
   subject)`. Only draws with a positive weight become the M-step's points, with their weights
   normalized over all `S` draws. A draw whose integrand is exactly zero adds nothing to either sum.
   A draw whose evaluation failed is counted, and an iterate with one cannot be `stationary`.
3. **M-step.** The shared one: Omega and the mu-referenced population parameters in closed form,
   everything else by the conditional maximization of the surrogate `Q` over the weighted draws. A
   population prior makes it a MAP-EM, as for SAEM and the iterative two-stage stage.
   `conditional_maximization` declares how the surrogate is descended. `trust_region` (the default)
   steps in its exact Hessian. `first_order` (issue #177) takes limited-memory BFGS steps on its
   gradient, by the plan's own gradient route (one reverse sweep for a network's weights), so its
   cost does not grow with the square of the weights. The surrogate, its coordinates and the ascent
   rule are the same; many cheap steps replace a few expensive ones, so declare more of them in
   `conditional_maximization_steps`.
4. **Ascent.** The change in `Q` the step makes, `dQ`, is estimated at the same draws, with the
   latent variable the M-step holds fixed. `ASE` is its asymptotic standard error (Caffo, Jank and
   Jones 2005, expressions 7 and 14).
   - If `dQ - z_alpha ASE > 0`, the step is accepted.
   - Otherwise `m / growth_divisor` draws are appended to every subject's sample on the same
     stream, so the first `m` draws are unchanged, and the M-step is taken again from the larger
     sample.
   - A step that would need more than `maximum_draws` stops the stage as `draw_budget`.
5. **Next start.** The next iterate starts from
   `max(m_start, m ASE^2 (z_alpha + z_beta)^2 / dQ^2)` draws (their equation 15), capped at
   `maximum_draws`.

The stage is `stationary` when a step's upper bound `dQ + z_gamma ASE` is below `tolerance`, at an
iterate with no failed draw and no carried subject. The bound is read at every ascent, accepted or
not, as Caffo, Jank and Jones read their expression 13: a step whose ascent is not shown but whose
change in `Q` is bounded below the tolerance is too small to resolve by appending draws, and the
stage stops at the last accepted iterate without adopting it (named in the iterate's `refusal`).
Read on accepted steps only, the bound left 8 of 60 recovery runs appending to `maximum_draws` with
it already between `1e-4` and `3e-4`. It is the only converged stop. The others are:

| Stop | Meaning |
|---|---|
| `budget` | `iterations` accepted iterates ran |
| `draw_budget` | a step's ascent could not be shown within `maximum_draws` |
| `failed_subject_update` | a subject had no proposal or no weighted draw, and `failed_subject` is `refuse_iteration` (the default) |
| `failed_evaluation` | the Laplace evaluation that places proposals failed |
| `covariance_pivot_floor` | the M-step's Omega reached the fit's covariance pivot floor |
| `m_step_failed` | the M-step could not be formed, or its candidate could not be scored at the draws |

Under `failed_subject: carry_previous`, a subject with no weighted draw takes its last accepted
points, kept at the individual parameters the M-step held, and is named with the iterate they came
from.

## The rules

```json
{
  "seed": 20261304,
  "draws": 300,
  "proposal": {"kind": "student_t", "degrees_of_freedom": 4.0},
  "proposal_scale": 1.0,
  "proposal_policy": {"kind": "hybrid", "mode_refresh_every": 5,
                      "refresh_below_effective_sample_size": 50.0},
  "iterations": 50,
  "ascent": {"alpha": 0.25, "beta": 0.25, "gamma": 0.05, "tolerance": 0.001,
             "growth_divisor": 3, "maximum_draws": 6000},
  "conditional_maximization_steps": 3,
  "failed_subject": "refuse_iteration",
  "final_evaluation": { "...": "the importance-sampling evaluation's own rules" }
}
```

The defaults were decided at issue #304's gate GA from the evidence in `validation/importance_em/`:
- `hybrid` proposals, as accurate as re-centring every iterate on both recovery fixtures at a
  quarter of its Laplace evaluations;
- a tolerance of `1e-3` nats of the population's sum, since at `1e-2` the stage stopped with
  0.03 to 0.05 standard errors of Monte Carlo error that nlmixr2's longer runs did not keep;
- Caffo et al.'s `alpha = beta = 0.25` and nimble's `gamma = 0.05`;
- no resampling of the surrogate's points, since the draws are not the bottleneck.

## Mode-refreshed normal proposals (the `IMPMAP`-style preset, issue #438)

`docs/requests/importance-em-mode-refreshed-normal.json` is a ready-to-run request:
- `proposal: normal` at `proposal_scale: 1.0`;
- `proposal_policy: mode_curvature`, so every subject is re-centred at every iterate;
- the default `refuse_iteration`;
- a production-sized budget (300 starting draws, 100 iterates, up to 6000 draws);
- its own `final_evaluation` (1000 Student's t draws on a separate seed).

At iterate `k` each subject's proposal is `q_i = N(z_i, W_i^-1)`. Here `z_i` is the mode of its
conditional law at the current population point, in the basis `eta = L_k z` of the current prior
factor. `W_i` is the undamped **observed** conditional Hessian there, read from the same production
`LaplaceContinuous` evaluation that places every proposal. A draw's log weight is
`log p(y_i | L_k z, psi_k) + log phi(z) - log q_i(z)`, with `phi` the standard normal density. Positive
weights are normalized per subject by the sampler. The M-step, the ascent rule, the stops and the
final evaluation are the stage's own, unchanged.

```sh
mantra fit MODEL EVENTS --optimizer importance-em \
  --population-objective importance-sampling-em \
  --importance-em-request docs/requests/importance-em-mode-refreshed-normal.json
```

**What the name refers to.** NONMEM's guide (Bauer 2022, section I.37) describes `IMPMAP` as a
multivariate normal proposal at the conditional modes, refreshed every iteration, with a
*first-order (expected)* variance. MANTRA's preset uses the exact observed conditional Hessian
instead. "IMPMAP-style" is a search term only, and no compatibility with NONMEM or nlmixr2 is
claimed. A proposal curvature from an expected information would be a separately declared option,
with its own likelihood envelope and evidence, and it is not built.

**What makes it exact on a linear-Gaussian model.** There the conditional law is Gaussian, and the
mode and observed Hessian are its mean and precision. The proposal is then the conditional law
itself: every raw weight equals the subject's marginal likelihood, and the effective sample size
equals the sample. `crates/mantra-fit/tests/importance_em.rs` holds this at every iterate of the
checked-in preset, which also reaches the exact maximum-likelihood estimate. The engine's sampler
test `every_weight_is_the_marginal_likelihood_under_the_exact_posterior` holds the same identity
draw by draw. On a nonlinear model the proposal is a Gaussian approximation: the weights correct
for it, and a thin tail shows up in the effective sample size and Pareto `k`.

**The four related procedures**, which are different estimands or roles:

| procedure | E-step | points per subject | what is reported |
|---|---|---|---|
| iterative two-stage (`iterative-two-stage`, `IterativeTwoStageGaussian`) | a Gaussian at each mode, with its covariance | 1, with its covariance `C_i` | a recovery stage; `LaplaceContinuous` evaluates its iterates |
| mode-refreshed importance EM (this preset) | normal draws at each mode, refreshed every iterate | `S` weighted draws | `ImportanceSamplingEm`, objective by the final `ImportanceSamplingContinuous` evaluation |
| moment-adapted and hybrid importance EM (the default `hybrid`) | Student's t draws at the previous iterate's weighted moments, re-centred on modes every 5 iterates | `S` weighted draws | as above |
| importance-sampling evaluation (`importance-sampling`) | none: no population parameter moves | `S` weighted draws | `ImportanceSamplingContinuous` at a fixed point, with its standard error |

`docs/requests/its-then-mode-refreshed-importance-em-then-laplace.pipeline.json` chains the first
two into a `LaplaceContinuous` fit (`rtr`). Only that last stage can be authoritative, and only by
its own convergence (`docs/fit-pipeline.md`).

## What it reports

`ImportanceEmFitResult` (the stage payload `importance_em`):

- **The fitted model**: the last accepted iterate.
- **`objective`**: the evaluation-only importance estimate (`importance-sampling`, under
  `final_evaluation`'s rules and on its own streams) at that point, with its standard error.
  `final_evaluation` keeps that evaluation whole. Where a population prior is declared, the
  objective is `map(ImportanceSamplingContinuous)`.
- **Per iterate**:
  - the proposals placed by a mode, and the subjects refreshed;
  - zero-weight and failed draws, and the smallest effective sample size;
  - every ascent with its draws, `dQ`, `ASE` and both bounds;
  - the closed form's moves, and the surrogate before and after;
  - the chart change and the next starting sample.
- **At the reported point**: the conditional-Hessian audit and the block evaluations of its Laplace
  evaluation, the latent seed for a following stage, the counts of Laplace evaluations, surrogate
  evaluations and draws, and the mu-reference analysis.

The surrogate `Q`, each iterate's change in it and the final objective are three different
numbers. `dQ` is maximized on the sample it is evaluated on, so it is biased up.

## Scope

Single-level plans, and since issue #308 ones with occasion effects, since issue #494 ones with
period effects and with group effects (a group is one unit), `iov_lumped`, FREM blocks of continuous, categorical or ordinal covariates and population mixtures, each as SAEM
takes it (`docs/saem.md` "Scope"). On a mixture both importance stages sample one integral per class
a subject can be in, each at that class's own mode, and sum them under the class weights,
$L_i = \sum_k w_k L_{ik}$. The EM stage's points carry each class's share, and its ascent test
includes the class weights' own change. The evaluation-only stage reports each class's share, and
also takes classes with their own covariances. A cell a FREM subject's
observed categories exclude has no integral: it takes no draw and is in no count (issue #494). Refused in the
shared M-step's words (`expectation_maximization::refuse_unsupported_for`, consumer `DrawMStep`):
a mixture class with a covariance of its own, residual-effect bindings above the subject level, a free `omega` cell read
beside a FREM block, and scaled charts. A plan that reads a free `omega` cell anywhere else has its Omega moved by the
surrogate (`docs/iterative-two-stage.md`, "Omega read in an expression"), which the declared
`conditional_maximization: first_order` does not do and refuses. An effect held at zero is taken out of the model first (issue #494, `docs/model-ir.md` "Held parameters"). Its records and model-triggered events are SAEM's too (`docs/saem.md`, "Scope");
the evaluation takes events on any plan, because it reads values alone.

A subject's density jumps where a model-triggered event crosses a record, so its mode search can end
where there is no curvature to scale a proposal by. On a plan with `model_events` such a subject's
proposal is the prior's own location and scale: an importance estimate is unbiased under any proposal
that covers the prior, and what this one costs is effective sample size. It is counted, never silent.
The evaluation leaves the subject's `laplace_negative_log_likelihood` out and names it in the boundary
diagnostics, and each EM iterate lists it in `prior_placed_subjects`. On every other plan, and on a
mixture, a subject without a mode is a named failure as before.

It refused `poisson` until issue #356. A draw far in the Student's t tail keeps a positive weight,
and there a count's rate can be below `1e-154`. The record's curvature in its rate, `y / lambda^2`,
then overflows while its value `lambda - y ln lambda` is finite, so the second-order pass at that
draw failed and the M-step over it was refused: one of two seeds on the count fixture stopped at
`m_step_failed`. A chain never accepts such a state, so SAEM did not meet it. Every second-order and
higher pass now takes a custom likelihood's record derivatives with respect to `prediction / s`,
`s` a power of two near the prediction, and composes them with the prediction's sensitivities
divided by `s`; the logarithm of every jet is formed the same way (`mantra_model::binary_scale`). The
composed derivatives are the same numbers, and the rate's scale cancels before anything leaves the
normal numbers. Where the prediction is within `2^128` of one nothing changes, bit for bit. On the
count fixture all three seeds now recover the exact estimate and end `stationary`. A draw whose rate
underflows to zero in the kinetics, a failure of the value that no change of unit reaches, is
scored in log space since issue #357 (`docs/log-space-predictions.md`). Before that, two seeds
ended at `draw_budget`, because their late iterates kept failing such draws.

## Resuming

`--resume DIR` on `fit` and `fit-pipeline` (`docs/extended-inference.md`, "Checkpoints") writes
the stage's whole state after every iterate, with its stop. A rerun of the same analysis with the
same directory resumes after the last iterate written and gives the same result bytes, timings
aside. The proposals, the next starting sample, the trace, the model package and, under
`carry_previous`, the carried points come back with the bits they were stored with. An optimizer
that writes no checkpoints refuses the flag.

## Parallel invariance

Every draw comes from a stream keyed by `(seed, run, iterate, subject)`, consumed in order, so a
grown sample keeps its prefix. Subjects run through `mantra_exec`. `dQ`, its variance and the
M-step's statistics are summed through `reduce::Accumulator` in subject order. The result is the
same bytes at 1, 2 and 8 threads, on the failure paths too
(`crates/mantra-fit/tests/stochastic_parallel_invariance.rs`, `just stochastic-invariance-smoke`).

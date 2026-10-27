# Iterative two-stage recovery and the shared EM M-step (issue #307)

Status: **stage 1, derivation and interface, reviewed 2026-10-27.** The *Decision* notes record the
owner's choices at the stage-1 gate; the sections are updated as later stages land.

`IterativeTwoStageGaussian` (optimizer `iterative-two-stage`) is a separately declared recovery stage: an EM-type
iteration whose E-step is a Gaussian approximation at each subject's conditional mode and whose
M-step moves Omega by a moment update. Like `FirstOrderGaussianContinuous`
(`docs/first-order-recovery.md`) it is an initializer for a following `LaplaceContinuous` stage,
never an authoritative estimate, and it carries no uncertainty. It is not `LaplaceContinuous`,
FOCE/FOCEI or NONMEM's `METHOD=ITS`, and MANTRA makes no compatibility claim for it.

Its second purpose is the reason it is built in G2: one M-step and one set of sufficient-statistic
types that SAEM (#54) and importance-sampling EM (#304) call unchanged, adding only their own
E-step providers.

## Notation

For subject `i` at the population point `psi_k = (theta, Omega, sigma)`:

- `L_k` is the lower factor of Omega's free sub-block that the plan carries
  (`ExecutableModelPlan::free_omega_lower`, issue #278); `eta = L_k z`.
- `A_i(eta; psi) = d2/deta2 nll_obs,i(eta; psi)` is the observation term's Hessian in the effects.
- `W_i = I + L_k^T A_i L_k` is the whitened conditional Hessian at the mode, the matrix whose
  Cholesky factor the Laplace term already reads (`mantra-engine`'s `evaluate_subject_detailed_inner`,
  `ln|H| = ln|W| - ln|Omega|`).
- `N` is the number of subjects in the population, failed subjects included.

Everything below is stated over Omega's **free** effects. A held group is uncorrelated with every
other effect by the held request's own rule (`resolve_held_parameters` refuses a group whose
cross-covariance is not exactly zero), and a held-zero group has no effect at all, so neither enters
a statistic; their rows of the factor are written back unchanged by `with_free_omega_factor`.

## E-step: the ITS provider

At `psi_k` the stage runs **one complete production `LaplaceContinuous` evaluation** (the run
context's `try_trial`, warm-started from the previous iterate's modes). For each subject it reads:

- `z_i`: `SubjectEvaluation::eta_whitened`, the mode in the `L_k` basis as the search left it, never
  `L_k^-1 eta`;
- `C_{w,i} = W_i^-1`: from the Cholesky factor of `W_i` that the same evaluation formed for its
  Laplace term, by triangular solves. No second factorization, no dense inverse in the latent basis.

The Gaussian approximation is `z | y_i ~ N(z_i, C_{w,i})`, so in latent units
`eta | y_i ~ N(m_i, C_i)` with `m_i = L_k z_i` and `C_i = L_k C_{w,i} L_k^T`. Nothing below forms
`C_i`; the statistics stay in the whitened basis.

*Decision (taken):* `A_i` is the **exact observed** observation Hessian, the one the Laplace term and
the #271 audit read. A subject whose `W_i` has no Cholesky factor at its mode has no Laplace term
(#276); under ITS it is a **failed subject update**, named, kept in `N`, and never given a shifted
factor as a covariance.

The evaluation is an ordinary production evaluation, so everything that applies to one applies
here: the conditional-Hessian audit, stopped-short searches through the fit's `block_evaluations`
collector, record-state counts. The engine change is one opt-in retention of `C_{w,i}` beside
`eta_whitened` (a `#[serde(skip)]` field computed from the existing factor through a full-matrix
sibling of `PriorWhitening::latent_inverse_diagonal`). Off by default, so every existing evaluation is
byte-identical.

## The shared interface (for #54 and #304)

Every E-step provider supplies, per subject, a weighted set of latent points in the `L_k` basis of
the point it was formed at:

```rust
/// One latent point: a whitened effect vector, its normalized weight within its subject, and an
/// optional covariance around it (ITS: the Gaussian's; importance or MCMC draws: none).
pub struct LatentPoint {
    pub z: Vec<f64>,
    pub weight: f64,
    pub covariance: Option<Vec<Vec<f64>>>,
}

/// A subject's points, or the named reason it has none at this iterate.
pub enum SubjectLatentSet {
    Points { subject: SubjectId, points: Vec<LatentPoint> },
    Failed { subject: SubjectId, reason: SubjectUpdateFailure },
}

/// Per-subject sufficient statistics, in the whitened basis of `basis` (the factor they were
/// formed under), one entry per free prior block, plus the mu-reference regression statistics.
pub struct SufficientStatistics {
    pub basis: Vec<Vec<f64>>,              // L_k, the free factor
    pub blocks: Vec<BlockMoments>,         // per PriorBlock: sum w z, sum w (z z^T + C), weight
    pub regression: RegressionMoments,     // per mu-referenced parameter (below)
    pub subjects: usize,                   // N, failures counted
    pub failed: Vec<(SubjectId, SubjectUpdateFailure)>,
}

impl SufficientStatistics {
    /// Sums subjects' sets in canonical subject order through `mantra_exec::reduce::Accumulator`
    /// under the runtime policy's declared reduction order.
    pub fn accumulate(sets: &[SubjectLatentSet], basis: &Factor, plan: &ExecutableModelPlan,
                      order: ReductionOrder) -> Result<Self>;
    /// `S <- (1 - gamma) S + gamma S_new`, re-expressed in `S_new`'s basis first: SAEM's stochastic
    /// approximation (#54). ITS never calls it (gamma = 1).
    pub fn blend(&mut self, new: &Self, gamma: f64) -> Result<()>;
}

/// The closed-form part of the M-step: Omega's new free factor and the mu-referenced fixed
/// effects, from statistics alone.
pub fn closed_form_m_step(plan: &ExecutableModelPlan, stats: &SufficientStatistics)
    -> Result<ClosedFormUpdate>;

/// The surrogate `Q` over the same weighted point sets, its exact gradient and Hessian on the
/// fit chart, for the conditional-maximization step of every parameter the closed form does not
/// cover (below).
pub struct ConditionalSurrogate<'a> { /* plan, population, sets */ }
```

What each method needs from it:

| Need | ITS (#307) | Importance EM (#304) | SAEM (#54) |
|---|---|---|---|
| Points per subject | 1, weight 1 | `S` draws, normalized weights | `S` chain states, weight `1/S` |
| Covariance per point | `C_{w,i}` | none | none |
| Statistics across iterations | replaced (`gamma = 1`) | replaced | `blend(gamma_k)` |
| Basis change between iterates | factor of `psi_k` | factor of `psi_k` | `blend` re-expresses the running average in the new factor (`z' = L_{k+1}^-1 L_k z`, `C' = M C M^T`, `M = L_{k+1}^-1 L_k`, by triangular solves) |
| Failed subject | named, policy below | named, never renormalized away (#304 §2) | named |
| Surrogate | `Q` with the spread term | `Q` over draws (term vanishes) | `Q` over SA-averaged statistics |

Louis information (#54) and marginal-likelihood estimation (#304) are not part of this interface.

## M-step

### Omega, unstructured free block

The complete-data maximizer is the average second moment. In the `L_k` basis,

```text
S_w = (1/N) sum_i sum_s w_is (z_is z_is^T + C_is)
Omega_{k+1} = L_k S_w L_k^T,      free factor L_{k+1} = L_k chol(S_w)
```

The new factor is a product of triangular factors: positive definite by construction, formed without
assembling `Omega_{k+1}` and refactoring it, and without the `Omega^-1` that loses digits as a pivot
collapses (#280). It is handed to the plan through `with_free_omega_factor` and refused, by name,
at or below `FitConfig::covariance_pivot_floor` (`chart::covariance_pivot_refusal`).

### Omega with structure

The unconstrained average is not the constrained maximizer, and is never projected. The structures
a single-level plan can declare each have an exact closed form, because the complete-data
log-likelihood separates:

- **Block-diagonal and diagonal** (`structure`, issue #34; diagonal is one effect per group): the
  free factor is exactly zero between groups, `L_k` is block-diagonal, so each group's update is
  that group's `L_g chol(S_{w,g})` and every cross-group cell stays zero.
- **Held groups** (#199/#209): uncorrelated with the free effects by rule, so they are simply not
  part of `S_w`; the free update is the exact constrained maximizer.
- **`same` replicas.** A replica's covariance is the principal sub-block of its source, and it is
  uncorrelated with everything else. The source can sit inside a larger dense block (in
  `fixtures/one_compartment_oral_iov_same.model.json` the source `ETA_CL_OCC1` shares a block with
  `ETA_V` and `ETA_KA`). Ordering the block source-first and writing its density as
  `p(eta_s) p(eta_o | eta_s)`, the complete-data log-likelihood is

  ```text
  N log N(eta_s; Omega_ss) + N log N(eta_o | eta_s; B eta_s, Omega_o|s) + sum_r log N(eta_r; Omega_ss)
  ```

  which separates in `(Omega_ss, B, Omega_o|s)`:

  ```text
  Omega_ss = (S_ss + sum_r S_rr) / (1 + R)
  B        = S_os S_ss^-1
  Omega_o|s = S_oo - S_os S_ss^-1 S_so
  ```

  All three are read from the whitened statistics in the source-first order, where the leading
  block of the factor is the source's own factor, so the new factor is assembled by blocks
  (`[L_ss, 0; B L_ss, L_o|s]`) without inverting a latent-basis matrix.
- **A fully fixed block** is unchanged.

*Decision (taken):* every structure in scope has a closed form, so the first release has **no
ECM step on Omega**. A future structure without one (an occasion `same` across levels, #81) takes one
conditional-maximization step on `CovarianceChart` in the ECM sense (Meng & Rubin 1993), and is
refused until it is derived.

### Mu-referenced fixed effects

An individual parameter is **mu-referenced** when the plan proves

```text
g(P_i) = g(theta) + x_i^T beta + eta_j
```

where `g` is the chart of `theta`'s domain (identity for `real`, `ln` for `positive`,
`ln(theta - lower)` for `greater_than`, the bounded logit, the reflected log for `less_than`),
`x_i` is data only (covariates, no effects, no other individual parameter), `beta` are fixed
effects that enter only here and linearly, `eta_j` is **one** free effect that appears in no other
expression, and `theta` and `beta` are read nowhere else in the plan. Then the complete-data
likelihood depends on `(theta, beta)` only through the prior of `phi_i = g(P_i)`, and their update is
a Gaussian regression of the expected chart values on the population terms.

- The update is the GLS of the expected chart values on the population terms, weighted by
  `Omega_k^-1`, over each prior block at once. It is computed in the whitened basis as an ordinary
  least-squares problem, `min sum_i sum_s w_is |z_is - L_k^-1 D_i delta|^2` over the change `delta`
  of the block's population terms, where `D_i` places `[1, x_i]` on the mu-referenced effects' rows
  (`L_k^-1 D_i` by triangular solves; no `Omega^-1` is formed).
- *Intercept only, every effect of the block mu-referenced:* identical regressors, so GLS is OLS for
  any Omega (Zellner) and `g(theta)_{k+1} = g(theta_k) + (L_k zbar)_j`, with `zbar` the weighted mean
  of the whitened points. A block that also holds an effect that is not mu-referenced (whose mean is
  fixed at zero) does not reduce to the mean: the GLS then shifts the mu-referenced means by the
  regression on the other effects' means, `Omega_jk Omega_kk^-1`, which the whitened least squares
  gives without forming it.
- *With covariates:* the same least squares with `x_i` in `D_i`.
- The CM cycle is: the regression update at `Omega_k`, then the Omega update from the second
  moments **centered at the new means** (in the whitened basis: `z_is - L_k^-1 D_i delta`). Each is a conditional maximization of the
  complete-data likelihood, so the cycle is an ECM iteration.

The decomposition is recorded once in the compiled plan (*Decision, taken: both sources*):

1. `desugar_bounded_variability` (#109) emits a typed `CompiledMuReference` for each declaration as
   it expands it (`source: declared`), at that one site; nothing re-derives it from the desugared
   expression.
2. A structural proof over hand-written individual expressions (`source: proved`), on the
   `affine_state.rs` pattern: a recursive rewrite of the expression into `g^-1(intercept + linear
   terms + eta)` over the forms `theta * exp(S)`, `exp(ln theta + S)`, `theta + S`, and the bounded
   and shifted forms the desugaring emits; anything else is `NotMuReferenced { reason }`.

Both are followed by the plan-wide check that `theta`, `beta` and `eta_j` are read nowhere else (every
expression the plan executes: individual parameters, components, likelihoods, residual bindings).
Nothing is decided from a name. `inspect-model` reports each parameter's status. A parameter that is
not mu-referenced, a fixed effect with no effect, and a parameter with two effects summed in it go
to the conditional-maximization step below.

### Everything else: the declared surrogate

Fixed effects outside the closed form and residual parameters maximize a **declared surrogate**,
named `ConditionalGaussianMomentSurrogate`:

```text
Q(psi) = sum_i sum_s w_is [ nll_obs,i(eta_is; psi) + 1/2 tr(C_is A_i(eta_is; psi)) ]   (minimized)
```

The second term is the second-order expectation of the observation term under the Gaussian E-step:
`E[nll_obs(eta)] = nll_obs(m) + 1/2 tr(C A(m)) + O(third moments)`. For a model linear in the
effects with a Gaussian observation it is exact, so `Q` is the exact EM objective there; for draws
(`covariance: None`) it vanishes and `Q` is the Monte Carlo EM objective of #304 and #54.

Its derivatives on the fit chart (`[free fixed; free residual (log chart)]`) come from the existing
joint derivatives at fixed effects, with no new derivative code:

- `dQ/dpsi = sum w [ d nll_obs / dpsi + 1/2 sum_jk C_jk d3 nll_obs / dpsi deta_j deta_k ]`, from
  `conditional_nll_joint_third_order_derivatives` (the eta-only prior has no `psi` dependence);
- the exact Hessian from `conditional_nll_joint_higher_order_derivatives` (order 4).

At the E-step point with `C = H^-1`, `dQ/dpsi` is the Laplace objective's explicit partial at fixed
modes; the two differ by the log-determinant's implicit term `1/2 tr(H^-1 dH/deta . deta/dpsi)`. That
difference is the known source of the ITS fixed point's offset from the Laplace optimum, and the
reason the stage is an initializer.

The CM step runs the shared objective-generic trust region (`rtr_core::minimize_on_manifold`) on `Q`
with Omega and the mu-referenced parameters held at their new values and every point shifted with
them (`eta_is - D_i delta`, which leaves each individual parameter where the E-step found it), from
`psi_k`'s other coordinates, for at most
`conditional_maximization_steps` iterations (Lange 1995's EM-gradient algorithm is the one-step case).
Each accepted step decreases `Q`; the trace records `Q` under its own name, never as a marginal
likelihood and never in one sequence with the Laplace value.

*Decision (taken):* the spread term `1/2 tr(C A)` is **in** the surrogate (rather than the plain
plug-in at the mode, which biases residual variances down by ignoring the effects' spread), and the
default is **3** CM iterations per M-step.

## Iteration, trace and stopping

One iteration: E-step at `psi_k` (a complete Laplace evaluation), closed-form update, CM step, the
candidate `psi_{k+1}`. The stage records, per iteration:

- the Laplace value at `psi_k`, reported as `LaplaceContinuous`'s value;
- `Q` before and after the CM step;
- the parameter change in chart units (`chart_units.rs`: one for a logged or logit coordinate, the
  row effect's prior SD for a strict-lower log-Cholesky coordinate);
- failed and stopped-short subjects.

An approximate E-step does not inherit EM's monotonicity, so the stops are distinct and named:

| Stop | Rule | `converged` |
|---|---|---|
| `fixed_point` | max chart-unit change below `fixed_point_tolerance` (default `1e-4`) | yes |
| `laplace_resolved` | Laplace change below the evaluator's resolution (`population_objective_noise_floor`) for two consecutive iterations | yes |
| `laplace_increase` | Laplace value up by more than that resolution: the last accepted iterate is kept and the event reported | no |
| `budget` | iteration budget spent; `seed_available` when the last point is finite | no |
| `failed_subject_update` | a subject has no Gaussian under the `refuse_iteration` policy | no |
| `failed_evaluation` | the Laplace evaluation itself failed | no |

The reported point is always the last point the E-step evaluated, so the reported Laplace value,
the modes and the seed all describe the same point.

Failed-subject policy (*Decision, taken*): `refuse_iteration` by default (stop at the last accepted
iterate, named); `carry_previous` by declaration (the subject's last good set is used, its age is
traced, and a subject with no previous set refuses). A subject is never dropped from `N`.

## Capability and refusals

The first release covers single-level, Gaussian-effect plans with continuous likelihoods that the
production single-level `LaplaceContinuous` evaluation supports. Refused by feature name: population
mixtures; occasion, period and group effects (Pi, Rho, group sigma, `iov_lumped`); FREM terms;
hidden-Markov and observed-lag likelihoods; censored records; non-continuous likelihood families; the
AGQ marginal approximation; `ShrinkToPriorMean`; the saddle audit, global search and latent-coordinate
requests. Missing, excluded, dose and aggregate records keep their states and counts. Statistics are
per prior block, so occasion and group blocks are a later provider and M-step extension, not a
rewrite.

## Hand-off

The stage result is #305's `mantra.stage-result/v1alpha1` with a new `StagePayload` variant and
`StageHeader::latent_seed` set: `prior_whitened` coordinates, the effect ids in order (an added
field), the exact free factor `L` of the reported point, and each subject's `z_i`.

The transfer stays `mantra_model::estimate_transfer` for the population values. The seed is used
when the transfer request says so (*Decision, taken:* `latent_seed: use` by default, `discard`
available): the destination maps effects by id, converts `eta = L_s z`, refuses a subject or effect it
cannot place (named, the seed then discarded and recorded so), and seeds its mode cache. It still
recompiles, re-searches every mode and recomputes every Hessian, Laplace term, derivative, metric,
audit, optimizer state and uncertainty; optimizer and metric state, exclusions and stopping state are
discarded as `DISCARDED_AT_HANDOVER` lists. The no-leak test becomes: a seeded Laplace stage equals,
byte for byte, an ordinary fit from the transferred package started from the same modes. A durable
stage is an attempt with an `initialized_from` edge; its seed travels as an artifact of the source
attempt.

## Independent evidence (planned)

- `mantra-reference`: closed-form EM on a linear-Gaussian model (random intercept and slope, dense
  Omega, additive normal), where the E-step is exact; production ITS with the CM step run to
  convergence matches the EM sequence iterate by iterate and the exact MLE at the fixed point.
- Low-dimensional nonlinear fixtures: Gauss-Hermite posterior moments against the E-step's
  `(m_i, C_i)`; quadrature nodes fed as weighted points to the production M-step against a reference
  M-step, which exercises the interface #54 and #304 use.
- Mu-reference proofs and refusals, every structure, every refused feature and record state, both
  failed-subject policies.
- The ablation inside #305's frozen factorial (`its_laplace`, `fo_its_laplace`) under a dated
  protocol amendment written before any held-out run.

## References

Steimer et al. 1984; Dempster, Laird & Rubin 1977; Meng & Rubin 1993; Lange 1995; Lindstrom & Bates
1990; Schumitzky 1995; Walker 1996; Wang, Schumitzky & D'Argenio 2007; Delyon, Lavielle & Moulines
1999; Kuhn & Lavielle 2005. Full citations are on issue #307.

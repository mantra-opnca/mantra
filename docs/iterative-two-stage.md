# Iterative two-stage recovery and the shared EM M-step (issue #307)

Status: derivation reviewed at the stage-1 gate (2026-10-27); the substrate, the stage, its
oracles and its pipeline hand-off are implemented as described (`mantra-fit`'s
`expectation_maximization/` and `iterative_two_stage/`, `mantra-model`'s `mu_reference.rs`). The
*Decision* notes record the owner's choices.

```sh
mantra fit MODEL EVENTS --optimizer iterative-two-stage \
  --population-objective iterative-two-stage-gaussian [--its-request RULES.json]
```

writes a `mantra.stage-result` (no uncertainty); `mantra fit-pipeline` chains it into a Laplace
stage (`docs/fit-pipeline.md`).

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
`eta_whitened` (`SubjectEvaluation::conditional_covariance_whitened`, computed from the existing
factor by `prior_whitening::inverse_from_cholesky`), asked for by the never-serialized
`RuntimePolicy::retain_conditional_covariance` on the stage's private copy of the policy. Off by
default, so every existing evaluation is byte-identical. The stage's copy also captures subject
failures, so a failed subject is named rather than failing the evaluation as a whole.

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
    Failed(SubjectUpdateFailure),            // subject, stage, message
}

/// One prior block's moments in the whitened basis of `basis` (the factor they were formed under).
pub struct BlockStatistics {
    pub basis: Vec<Vec<f64>>,                // L_k
    pub first: Vec<f64>,                     // sum_i sum_s w z
    pub second: Vec<Vec<f64>>,               // sum_i sum_s w (z z^T + C)
    pub subject_first: Vec<Vec<f64>>,        // each subject's sum_s w z: the mean regression's
}

pub struct SufficientStatistics {
    pub blocks: Vec<BlockStatistics>,        // the subject-level block, for a single-level plan
    pub subjects: usize,                     // N: a failed subject refuses accumulation
}

impl SufficientStatistics {
    /// Sums subjects' sets in canonical subject order through `mantra_exec::reduce::Accumulator`
    /// under the runtime policy's declared reduction order.
    pub fn accumulate(sets: &[SubjectLatentSet], basis: &[Vec<f64>], order: ReductionOrder)
        -> Result<Self>;
    /// The same statistics in another factor's basis.
    pub fn rebased(&self, new_basis: &[Vec<f64>]) -> Result<Self>;
    /// The same statistics with each subject's points moved by its own shift: what a running
    /// average takes after each M-step moved the means (#54).
    pub fn shifted(&self, shift: &[Vec<f64>], order: ReductionOrder) -> Result<Self>;
    /// `S <- (1 - gamma) S + gamma S_new`, re-expressed in `S_new`'s basis first: SAEM's stochastic
    /// approximation (#54). ITS never calls it (gamma = 1).
    pub fn blend(&mut self, new: &Self, gamma: f64) -> Result<()>;
}

/// The closed-form part of the M-step: Omega's new free factor and the mu-referenced fixed
/// effects, from statistics and the regression's design.
pub fn closed_form_m_step(plan: &ExecutableModelPlan, stats: &SufficientStatistics,
                          design: &MuDesign, order: ReductionOrder) -> Result<ClosedFormUpdate>;

/// The surrogate `Q` over weighted points in latent units, its exact gradient and Hessian on the
/// fit chart, for the conditional-maximization step of every parameter the closed form does not
/// cover (below). `surrogate::conditional_maximization` is the step both drivers take.
pub struct ConditionalSurrogate<'a> { /* base plan, population, points, coordinates */ }
```

What each method needs from it:

| Need | ITS (#307) | Importance EM (#304) | SAEM (#54) |
|---|---|---|---|
| Points per subject | 1, weight 1 | `S` draws, normalized weights | `S` chain states, weight `1/S` |
| Covariance per point | `C_{w,i}` | none | none |
| Statistics across iterations | replaced (`gamma = 1`) | replaced | `blend(gamma_k)` |
| Basis change between iterates | factor of `psi_k` | factor of `psi_k` | `blend` re-expresses the running average in the new factor (`z' = L_{k+1}^-1 L_k z`, `C' = M C M^T`, `M = L_{k+1}^-1 L_k`, by triangular solves), after `shifted` re-centred it on the M-step's means |
| Failed subject | named, policy below | named, never renormalized away (#304 §2) | named |
| Surrogate | `Q` with the spread term | `Q` over draws (term vanishes) | `Q` over the retained iterations' states, each with its stochastic-approximation weight (`docs/saem.md`) |
| Records beyond continuous, uncensored ones (issues #355, #440) | left-censored on a built-in normal error: the spread term reads the record's `-ln Phi` curvature from the fourth-order pass (#440) | left-censored on a built-in normal error; `poisson` (#356) | left-censored on a built-in normal error; `poisson` |

Louis information (#54, `mantra_information::louis`, which reads the M-step's mean design as its
latent centering) and marginal-likelihood estimation (#304) are not part of this interface.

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

### Omega read in an expression

Where an expression reads a free cell of Omega (`docs/model-ir.md`, "Omega and sigma leaves"), the
records still depend on Omega once the effects are given, and the average second moment is not the
maximizer (issue #494, `expectation_maximization/omega_read.rs`). The GLS step runs first, as
everywhere. Then the surrogate below moves every free coordinate together, Omega's log-Cholesky
chart among them, on

```text
Q(psi, c) = sum_i sum_s w_is [nll_obs,i(eta_is; psi, Omega(c)) + 1/2 tr(C_is A_is)]
            + N [ln|L(c)| + 1/2 tr(Omega(c)^-1 S)] + prior
```

with `S` the second moments about the GLS step's means, the matrix the closed form would have written.
A population prior's factors on Omega are in it like every other. The mu-referenced means move again
here because a read can shift them: with a mean held while Omega moves, the iteration takes many
short steps to the same point. `tests/omega_read_em_stages.rs` is the evidence, on a linear model
whose marginal law is an exact normal density: `Q` and its derivatives against the written-out sum,
the exact optimum unmoved by a step of the stage, and the second moment alone 12% off it.

### Omega with structure

The unconstrained average is not the constrained maximizer, and is never projected. The structures
a single-level plan can declare each have an exact closed form, because the complete-data
log-likelihood separates:

- **Block-diagonal and diagonal** (`structure`, issue #34; diagonal is one effect per group): the
  free factor is exactly zero between groups, `L_k` is block-diagonal, so each group's update is
  that group's `L_g chol(S_{w,g})` and every cross-group cell stays zero.
- **Held groups** (#199/#209): uncorrelated with the free effects by rule, so they are simply not
  part of `S_w`; the free update is the exact constrained maximizer.
- **A held interior cell** (#209): the constrained maximizer of `ln|Omega| + tr(Omega^-1 M)` subject to
  `Omega_ij = c` has no closed form (its stationarity is `K - K M K = lambda (E_ij + E_ji)`, `K =
  Omega^-1`); it is Newton's method on the held chart with exact derivatives from the E-step's own Omega
  (`expectation_maximization/held_cell.rs`), stopping on the gradient, never a projection. Beside a
  `same` replica it is refused.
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

  The moments are taken to latent units through the factors they were whitened by, the three
  blocks are formed there (`S_ss^-1` only through a Cholesky solve of the source block), and the new
  free matrix (each other group its own average) is factored once by `mantra_model::cholesky`, the
  relative-pivot test included. This is the one place the update forms a matrix before its factor:
  the source need not lead its block, so the block factor `[L_ss, 0; B L_ss, L_o|s]` is not a
  factor of the free block in its own order.
- **A fully fixed block** is unchanged.

*Decision (taken):* every structure in scope has a closed form, so the stage has **no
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
- *With covariates (Decision, taken 2026-10-27):* a covariate term `beta * x` on a parameter's
  chart is part of its mu, and `beta` joins the same least squares (`x_i` in `D_i`, so each subject
  has its own design and its own shift), when `beta` is a free `real` parameter read nowhere else
  (no other parameter, mu-referenced or not, shares it) and `x` is constant within each subject. On
  the log chart an estimated exponent is such a term, `x^beta = exp(beta ln x)`, and a fixed
  adjustment (standard allometry, `(WT/70)^0.75`) is a known offset that neither blocks the closed
  form nor moves. Within-subject constancy is decided on the plan bound to the population's
  declarations: a regressor reading only covariates declared once per subject qualifies, one reading
  an event series does not (`MuDesign`, `mantra-fit`'s `expectation_maximization/m_step.rs`). A term
  that does not qualify leaves its `beta` to the surrogate, named in the result
  (`unregressed_coefficients`), and the intercept keeps its closed form: with `beta` held,
  `phi_i = g(theta) + eta_j` still carries `theta` into the prior alone. The statistics keep each
  subject's weighted mean for this regression. With subject-specific regressors the joint maximizer
  of the means and Omega has no closed form, so the regression at `Omega_k` and Omega at the new
  means are two conditional maximizations; the reference oracle runs the same ECM.
- The CM cycle is: the regression update at `Omega_k`, then the Omega update from the second
  moments **centered at the new means** (in the whitened basis: `z_is - L_k^-1 D_i delta`). Each is a conditional maximization of the
  complete-data likelihood, so the cycle is an ECM iteration.

The decomposition is recorded once in the compiled plan (*Decision, taken: both sources*):

1. `desugar_bounded_variability` (#109) emits a typed `CompiledMuReference` for each declaration as
   it expands it (`source: declared`), at that one site; nothing re-derives it from the desugared
   expression.
2. A structural proof over hand-written individual expressions (`source: proved`,
   `mantra-model`'s `mu_reference.rs`), on the `affine_state.rs` pattern: `theta * exp(S) * F` and
   `exp(ln theta + S)` on a `positive` `theta`, `theta + S` on a `real` one, where `S` is a sum that
   holds the effect once as a bare summand and `F` and the rest of `S` read neither `theta` nor the
   effect (they may read covariates, other fixed effects and other individual parameters). The
   bounded, shifted and reflected forms are recognized only through their declaration. Anything else
   is `not_referenced` with its reason (`form_not_recognized`, `several_random_effects`,
   `transformed_effect`, `domain_chart`, `population_read_elsewhere`, `effect_read_elsewhere`, ...).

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
| `fixed_point` | max chart-unit change below `fixed_point_tolerance` (default `1e-4`); a `real` fixed effect, which has no chart unit, measured relative to its own size | yes |
| `laplace_resolved` | Laplace change within its resolution, `max(population_objective_noise_floor, 1e-12 max(1, abs(L)))`, on two consecutive iterations, over the subjects both iterates evaluated | yes |
| `laplace_increase` | Laplace value up by more than that resolution: the last accepted iterate is kept and the event reported | no |
| `budget` | iteration budget spent; `seed_available` when the last point is finite | no |
| `failed_subject_update` | a subject has no Gaussian under the `refuse_iteration` policy | no |
| `failed_evaluation` | the Laplace evaluation itself failed | no |
| `covariance_pivot_floor` | the M-step's Omega is at or below `covariance_pivot_floor` | no |
| `m_step_failed` | a moment matrix has no factor, a population value leaves its chart, or the surrogate cannot be evaluated at its start | no |

The reported point is always the last point the E-step evaluated, so the reported Laplace value,
the modes and the seed all describe the same point.

Failed-subject policy (*Decision, taken*): `refuse_iteration` by default (stop at the last accepted
iterate, named); `carry_previous` by declaration (the subject's last good set is used, its age is
traced, and a subject with no previous set refuses). A subject is never dropped from `N`.

## Capability and refusals

The stage takes plans with Gaussian effects that the `LaplaceContinuous` evaluation supports:
single-level ones, since issue #308 occasion effects, since issue #494 group effects (a group is one
unit, `docs/saem.md` "Scope"),
`iov_lumped`, a FREM block of continuous, categorical or ordinal covariates (the last two since issue #494) and population mixtures. It takes every record family that evaluation
scores, process noise with an exact Kalman law included (issue #494).

Refused by name: a population mixture in which a class has a covariance of its own; a held occasion, period or group covariance; a FREM block with
`same` replicas or held covariances; a right- or interval-censored record on a
likelihood that defines no probability for one (the built-in normal errors); a free `omega` cell read
beside a FREM block;
a scaled chart; the AGQ marginal approximation; the saddle audit, global search,
latent-coordinate and fixed-effect-metric requests; and the per-iteration
`conditional_hessian_stop_below` (the audit runs at the reported point). A user-written `custom`
likelihood is taken as written. An effect held at zero is taken out of the model first (issue #494,
`docs/model-ir.md` "Held parameters"). Missing, excluded, dose and aggregate records keep their states and
counts.

**Population mixtures (issue #308).** A subject's class is a second latent variable. No label is
drawn or assigned: every latent point is of one class and carries `P(k | y_i)` times its weight
within the class, so a subject's weights still sum to one.

- *Class weights.* `w_k` moves to the mean over subjects of `P(k | y_i)`. Declared (`fixed`) weights
  stay.
- *Typical values.* The regression has one unit per subject **and class**, weighted by `P(k | y_i)`.
  Within a class each read of the class is a constant, so `CL = select(class, CL_1, CL_2) exp(eta)`
  is mu-referenced to `CL_1` in one class and to `CL_2` in the other, and both have their closed form
  (`mantra_model::mu_reference::by_mixture_class`). A parameter joins only where every class
  references it by the same effect or reads it nowhere; otherwise the surrogate moves it.
- *Omega.* One update over every point, because the classes share the covariance. A class with its
  own is refused.
- *The surrogate* evaluates each point under its own class.

**Categorical FREM covariates (issue #494, `docs/frem.md`).** The cells of the cell table are the
classes of such a mixture, and the complete data are the cell, the effects and the covariates'
coordinates.

- *The E-step.* A subject has points of the cells its observed categories allow and of no other. A
  point's missing covariates are completed by their conditional law **in its own cell**, about that
  cell's means.
- *Level shifts.* A shift is a column of the regression, one in the cells it applies to and zero in
  the rest, beside the typical values and the covariate means, in one weighted least squares over
  the joint block. Every read of a shifted effect is of `eta' + delta`, so moving `delta` with
  `eta'` leaves the individual parameters where the E-step found them, however the effect enters.
- *Typical values.* The compiled plan reads `CL = g(mu + eta' + delta)`, whose structure does not say
  which of `mu` and `delta` is the mean on the identity chart. The analysis reads the model before
  that change of variable (`mantra_model::mu_reference::within_frem_cells`), where it is plain, and
  moving `mu` with `eta'` gives the same value in every cell.
- *Cell probabilities* move as class weights do; held logits and held shifts stay.

On a linear-Gaussian model the stage's step equals the exact EM step written out densely in the
natural units (`crates/mantra-fit/tests/frem_categorical_em_stages.rs`), and differs from the step
of an implementation that completes a missing covariate about the reference cell or counts a subject
in its most probable cell alone.

**Ordinal FREM covariates (issue #494, `docs/frem.md`, "The latent threshold model").** A recorded
level says which interval a latent coordinate `u` is in. The complete data are the effects and every
covariate coordinate, the latent ones included.

- *The E-step.* Given the effects and the other covariates, `u` is normal, and given its interval
  (or, for two ordinals, its rectangle) a truncated normal. Its mean and covariance come exactly from
  the gradient and Hessian of the rectangle's log-probability. The two-stage stage's Gaussian point
  is averaged over the interval by an 11-node Gauss-Hermite rule along each direction the latent mean
  moves in.
- *The M-step.* The latent threshold model fixes `u`'s mean at zero and its factor's diagonal at one.
  The closed form moves both freely with the thresholds held, and then the same law is written with
  the definition restored, which moves the thresholds: `tau' = (tau - m) / s`, the latent row over
  `s`. That is parameter-expanded EM (Liu, Rubin and Wu 1998), and it raises the same likelihood. A
  covariate with three thresholds or more has gaps this does not reach; a trust-region step on the
  rectangles' own log-probability moves them. Held thresholds stay, and `u` then keeps its scale.

The two-stage stage's Gaussian is an approximation here: the exact conditional law of the effects is
a normal density times the interval's probability. On the linear-Gaussian fixture of
`crates/mantra-fit/tests/frem_ordinal_em_stages.rs`, whose likelihood `mantra-reference` has exactly,
the stage ends 1.6e-5 above the exact optimum. A fit that never reads the levels ends 23.6 above.

The class-wise regression is what makes the stage usable here. On ten subjects with rich records
(`validation/population_mixture`'s fixture), leaving the two clearances to the surrogate put the
stage 4.3 above `rtr`'s objective after 400 iterations, with twice the clearance variance; with the
regression it is within 0.2 after 30. `tests/mixture_em_stages.rs` holds the stages to a mixture
whose marginal likelihood is a sum of normal densities written out in the test.

**Other record families (issue #308).** The E-step reads a mode and a curvature, and the spread term
`1/2 tr(C A)` the observation term's own fourth-order joint pass, so a family with that pass needs
no derivation of its own. `tests/record_family_consumers.rs` writes one iteration out for thirteen
families, limits in all three directions among them: each subject's mode and curvature from its
density, the clearance and its variance from their moments, and the other parameters where the
spread-corrected surrogate is stationary. `tests/hidden_markov_em.rs` does the same for a chain.
Where a conditional law is far from Gaussian the fixed point is not the maximum-likelihood estimate:
the stage is a start for another fit.

**Left-censored records (issue #440).** A record below its limit on a built-in normal residual
error (additive, proportional, combined, power, combined-SD or log-normal) is taken where the M-step
over draws takes it. Its term is the tail probability `-ln Phi((LLOQ - f) / g)`, the same record term
the Laplace evaluation, SAEM and importance EM score. The spread term `1/2 tr(C A)` needs nothing
new: `A` is the data term's Hessian in the effects, which the fourth-order joint pass already
differentiates through `-ln Phi` to the order the surrogate's gradient and Hessian read. Censoring
makes the conditional law non-Gaussian, so the E-step's Gaussian at the mode is an approximation
there even on a linear model, and the stage's fixed point is not the maximum-likelihood estimate.
It stays a recovery stage, a start for a `LaplaceContinuous` stage. Evidence:

- `mantra-reference`'s `reference_censored_linear_gaussian_its_step` writes the iteration from its
  definition: its own Newton mode with `-ln Phi` terms, the inverse conditional Hessian, the
  closed-form moments, and a bisection on the derivative of the second-order surrogate in
  `ln sigma` for the sigma update (a search on the surrogate's value would stop at the square root
  of its rounding). The stage matches it iterate by iterate to `1e-7` on the linear-Gaussian
  fixture with about a quarter of the records censored (`tests/iterative_two_stage.rs`), and the
  reference reduces to exact EM with no censored record. Because the Gaussian E-step is an
  approximation there, the iteration is not monotone in the Laplace value: on that fixture the
  third iterate raises it and the stage stops at the second, `laplace_increase`, by name. The test
  compares every accepted iterate and requires at least two.
- On the censored concentrations of issue #355 (`tests/saem_records.rs`, heavy), the fixed point lies
  within half a standard error, root mean square, of the exact estimate by quadrature (measured on
  2026-12-19: 0.006 standard errors, root mean square over the four parameters).
- A right- or interval-censored record is taken where the likelihood defines its probability
  (above).

**Occasion effects and FREM (issue #308).** Issue #315 kept the stage single-level because the
occasion evaluators do not expose a conditional covariance and the M-step had no Pi update. An
occasion plan now runs in its single-level form, where the single-level Laplace term gives that
covariance and the `same`-replica update is the Pi update; `docs/saem.md` "Scope" states the form
and the check it must pass. A FREM plan's moments are over the effects and the covariates together.
On linear-Gaussian models, where the stage is exact EM, the exact maximum-likelihood estimate is a
fixed point of its map (`tests/occasion_em_stages.rs`, `tests/frem_fit.rs`). On a
group-level plan the statistics are sums over the groups, which are independent, and the group
fitter's posterior mode is a fixed point of the map (`tests/group_units.rs`).

## Hand-off

The stage result is #305's `mantra.stage-result/v1alpha1` with a new `StagePayload` variant and
`StageHeader::latent_seed` set: `prior_whitened` coordinates, the effect ids in order (an added
field), the exact free factor `L` of the reported point, and each subject's `z_i`.

The transfer stays `mantra_model::estimate_transfer` for the population values. The seed is used
when the transfer request says so (*Decision, taken:* `latent_seed: use` by default, `discard`
available): the destination maps effects by id, converts `eta = L_s z`, discards a seed whose
effects are not exactly its own (named, and recorded so), and starts its mode cache from it
(`FitConfig::latent_start`; `mantra fit --latent-seed`). An optimizer that does not start from
modes discards it by name. It still
recompiles, re-searches every mode and recomputes every Hessian, Laplace term, derivative, metric,
audit, optimizer state and uncertainty; optimizer and metric state, exclusions and stopping state are
discarded as `DISCARDED_AT_HANDOVER` lists. The no-leak test becomes: a seeded Laplace stage equals,
byte for byte, an ordinary fit from the transferred package started from the same modes. A durable
stage is an attempt with an `initialized_from` edge; its seed travels as an artifact of the source
attempt.

## The recovery workflow (issue #438)

The stage is a recovery stage. Its result starts a marginal fit and is never one. The documented
chain is `docs/requests/its-then-mode-refreshed-importance-em-then-laplace.pipeline.json`:

1. **Iterative two-stage** moves the population close cheaply, one Gaussian per subject.
2. **Mode-refreshed importance EM** moves the population by weighted draws. Its normal proposals
   are re-centred at every iterate on the modes and observed conditional Hessians of the current
   point, so the remaining Gaussian-approximation bias is corrected by importance weights. Its value
   is an importance-sampling estimate of the exact marginal likelihood.
3. **`LaplaceContinuous` by `rtr`** gives the authoritative fit, under its own convergence rule,
   with its uncertainty.

`docs/importance-em.md` compares the two-stage stage, the importance-EM policies and the
importance-sampling evaluation.

## Evidence

- `validation/iterative_two_stage/README.md`: on a linear Gaussian model, with and without a
  regressed time-invariant covariate, the stage is `mantra-reference`'s EM / ECM iterate by iterate
  and stops at the exact maximum-likelihood estimate; the hand-over into Laplace on two nonlinear
  fixtures, seeded and cold, beside a direct Laplace fit.
- `crates/mantra-fit/tests/iterative_two_stage.rs`: the same oracles, the weighted-point M-step
  against the reference M-step (draws without covariances included), the structured M-step
  (block-diagonal, `same` replicas) by complete-data stationarity, mu-referenced covariate terms
  (regressed, time-varying, shared), failed subjects, every refusal, bitwise thread invariance.
- `validation/first_order_recovery` (amendment 1): `its_laplace` recovers 57 of 80 adverse held-out
  starts against direct Laplace's 39 (an improvement whose interval excludes zero), but misses the
  frozen p90 cost ceiling and the ordinary-start bound, so the preset is `not_recommended`;
  `fo_its_laplace` recovers what FO alone does. The stage stays opt-in and pipeable.
- `validation/parallel`: the stage's benchmark row, bitwise identical at 1 and 14 threads.

## References

Steimer et al. 1984; Dempster, Laird & Rubin 1977; Meng & Rubin 1993; Lange 1995; Lindstrom & Bates
1990; Schumitzky 1995; Walker 1996; Wang, Schumitzky & D'Argenio 2007; Delyon, Lavielle & Moulines
1999; Kuhn & Lavielle 2005. Full citations are on issue #307.

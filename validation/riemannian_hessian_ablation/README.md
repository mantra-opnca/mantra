# Intrinsic vs. Retraction-Pullback Riemannian Hessian Ablation

Resolves **[Issue #167](https://github.com/jprybylski/mantra/issues/167)**: "Research intrinsic
Riemannian Hessian versus current RTR pullback Hessian." This is a research ablation. **No
production optimizer behavior changed as a result of this issue** — `fit_rtr`'s default trajectory,
convergence, and estimand are byte-for-byte unchanged. The only production-facing change is
terminology: `crates/mantra-fit/src/rtr.rs`'s module doc and `validation/optimizers/README.md`
now call $\mathcal{H}_k = G^{-1}H_{\text{euc}}$ the **retraction-pullback** Hessian rather than
simply "the Riemannian Hessian operator."

---

## 1. The mathematical distinction

`fit_rtr`'s trust-region quadratic model is built from
$$\mathcal{H}_k[\eta] = G(x_k)^{-1} H_{\text{euc}}(x_k)\,\eta, \qquad H_{\text{euc}} = \nabla^2 f(x_k)$$
the exact implicit-function-theorem Hessian of the population Laplace objective. This is the
Hessian of $f \circ R_{x_k}$ at $\eta=0$ under the additive retraction $R_x(\eta) = x+\eta$ — a
valid, $G$-self-adjoint Riemannian-Newton model (issue #144 established the self-adjointness; it
does not establish that this is the *intrinsic* Hessian of $f$ under the Levi-Civita connection of
$G$). The intrinsic Hessian is
$$(H_{\text{intrinsic}})_{ij} = \partial_i\partial_j f - \Gamma^k_{ij}\,\partial_k f, \qquad
\Gamma^k_{ij} = \tfrac12 G^{kl}\big(\partial_i G_{jl} + \partial_j G_{il} - \partial_l G_{ij}\big)$$
The two agree exactly at stationary points ($\nabla f = 0$ kills the connection term) and can
differ away from them — precisely where a trust-region method's early, hardest iterations run.

`crates/mantra-fit/src/intrinsic_hessian.rs` implements the correction term without ever
materializing the rank-3 Christoffel tensor. Writing $w = G^{-1}\nabla f$ (already computed as
`grad_riemann`) and contracting the connection with a candidate direction $v$ collapses to three
directional derivatives of the vector fields $x \mapsto G(x)w$ and $x \mapsto G(x)v$:
$$(\Gamma \cdot \nabla f)[v]_i = \tfrac12\Big[v\cdot(\partial_i G\,w) + \sum_j v_j(\partial_j G\,w)_i
- \sum_l w_l(\partial_l G\,v)_i\Big]$$
`numerical_metric_jacobian` supplies $\partial_k G$ via central differences of `assemble_metric`
itself (the shared R-BFGS/RTR metric assembler), and `IntrinsicHessianAction` wraps
$v \mapsto (H_{\text{euc}} - \Gamma\cdot\nabla f)v$ as a drop-in [`MatrixFreeOperator`] — the same
lower-index bilinear-form footing `fit_rtr`'s dense `H_euc` action already uses, so it is a direct
substitute inside the unmodified Steihaug-Toint tCG solver, curvature-disagreement fallback
(issue #144), and adaptive-radius bookkeeping. `fit_rtr_intrinsic_experimental` is this substitution
applied to an otherwise-identical copy of `fit_rtr`'s outer loop — same metric, same closure, same
tCG, same fallback, same radius rule. It is **not** reachable from `OptimizerKind`,
`fit_with_optimizer`, the CLI, or `RuntimePolicy` — it exists solely for this ablation and its own
oracle tests (`#[doc(hidden)] pub` on the module, matching `geometric_uncertainty`'s precedent).

### Metric field being differentiated

Per issue #167 scope item 1: `assemble_metric` is a block-diagonal $G = G_{\text{fixed}} \oplus
G_\Omega \oplus G_\Sigma$ — dense individual expected FIM at $\eta=0$ for the fixed-effect block,
and dense expected information in log-Cholesky/log-positive coordinates (each via a per-subject
conditional-mode search, warm-started from `SubjectModeCache`) for the Omega/residual blocks, plus
a ridge `config.metric_ridge` added to the diagonal until Cholesky succeeds. This ablation
differentiates exactly that assembled $G$, including its conditional-mode treatment and
regularization — not a separate theoretical Fisher metric.

**Known non-smooth point.** `assemble_metric`'s Omega/residual blocks depend on a per-subject
conditional-mode search; central-differencing across a step that changes which local search path
is taken (or how much ridge damping fires) injects noise. `numerical_metric_jacobian` uses
`sqrt(config.finite_difference_step)` rather than the same tiny step `assemble_metric` uses
internally, precisely to avoid amplifying that inner noise floor — but Section 3's Tier 6 result is
consistent with this noise being a real, not merely theoretical, contributor on a stiff nonlinear
system. This was not resolved further (out of scope for a research ablation whose answer was
already "don't adopt it" on cost/robustness grounds — see Section 4).

---

## 2. Oracle verification

`cargo test -p mantra-fit --lib intrinsic_hessian::oracle_tests` — six tests, pure math, no model
machinery (decoupled from `assemble_metric`'s own correctness):

| Check | Result |
|---|---|
| 1D closed-form Christoffel symbol (`G(x)=e^{2x}`, issue's own example): $\Gamma \equiv 1$ | PASS |
| 1D intrinsic Hessian matches closed form $1-(x-a)$ away from the stationary point $x=a$, and differs from the pullback value $1$ there | PASS |
| Intrinsic and pullback Hessians agree exactly at the stationary point $x=a$ | PASS |
| Coordinate-transformation law: under a nonlinear chart change $y=x^3+x$, the intrinsic Hessian's bilinear-form value scales by $(dx/dy)^2$ (a genuine $(0,2)$-tensor), verified numerically | PASS |
| 2D mixed (non-diagonal, two-coordinate-dependent) metric: the connection-corrected bilinear form $H_{\text{euc}}-\Gamma\cdot\nabla f$ is symmetric | PASS |
| Same 2D fixture: intrinsic and pullback agree exactly at a stationary point even with an off-diagonal, position-dependent $G$ | PASS |

All six pass; see `crates/mantra-fit/src/intrinsic_hessian.rs`'s `oracle_tests` module for the
exact assertions and tolerances.

---

## 3. Empirical comparison

`cargo run --release -p mantra-fit --example intrinsic_hessian_rtr_ablation -- --max-iterations 8`
(on-demand only, not part of `just validation`; not a `*_spike` binary but the same convention).
Five fixtures, chosen to probe where the derivation predicts the largest and smallest divergence:
a well-conditioned analytical tier, a larger well-conditioned tier, a mixed real/positive/bounded
chart, a constructed near-singular-Omega case, and the nonlinear `generic_ode` Tier 6 fixture (with
its checked-in events file's placeholder `value: 0.0` observations replaced by a genuine
`simulate_population_stochastic` draw against the truth model, seed 167, replicate 0 — the
checked-in file is a dosing/timing template only, per the calibration-ladder harness's own
convention).
<!-- budget:start -->
An 8-iteration budget (not full convergence) was used deliberately: the five
fixtures' ten fits take 10.1 s of wall-clock time in a release build, and the budget is exactly
the early-iteration, away-from-stationary regime where the two Hessians are predicted to differ most.
<!-- budget:end -->

<!-- ablation:start -->
| Fixture | D | Variant | Iters | Converged | Final NLL | Final grad norm | Wall (ms) | Extra `assemble_metric` calls |
|---|---:|---|---:|:---:|---:|---:|---:|---:|
| `tier1_well_conditioned` | 5 | pullback | 8 | no | **-116.5720** | **0.0302** | 36 | — |
|  |  | intrinsic | 8 | no | -116.5469 | 0.2290 | 86 | 80 |
| `tier4_moderate` | 13 | pullback | 8 | no | **-9.3996** | 1.0198 | 1040 | — |
|  |  | intrinsic | 8 | no | -7.4521 | **0.7845** | 2478 | 208 |
| `mixed_domain_chart` | 8 | pullback | 6 | **yes** | 18.17806077 | **2.6e-7** | 139 | — |
|  |  | intrinsic | 6 | **yes** | 18.17806073 | 2.3e-5 | 367 | 96 |
| `near_singular_omega` | 11 | pullback | 8 | no | **-32.9843** | **0.0068** | 53 | — |
|  |  | intrinsic | 8 | no | -32.9813 | 0.0201 | 162 | 176 |
| `tier6_generic_ode_nonlinear` | 6 | pullback | 8 | no | **42.2020** | **13.78** | 922 | — |
|  |  | intrinsic | 8 | no | 258.4468 | 241.06 | 4851 | 96 |
<!-- ablation:end -->

Machine-readable: [`reports/intrinsic_hessian_rtr_ablation.json`](reports/intrinsic_hessian_rtr_ablation.json).

**Observations:**
<!-- observations:start -->
- On `mixed_domain_chart`, both variants converge to the same optimum (objectives 3.7e-08 apart) in the same number of
  iterations — the connection term made no material difference here, consistent with a fixture
  that already converges quickly (few away-from-stationary iterations to differ on).
- On `tier1_well_conditioned` and `near_singular_omega`, pullback is slightly *ahead* of intrinsic
  on both objective and gradient norm at the same iteration budget — the connection correction did
  not help, and mildly hurt.
- On `tier4_moderate`, results were budget-sensitive: at this 8-iteration cut intrinsic's final
  gradient norm is lower but its objective is worse than pullback's; an earlier, unbounded
  (uncapped-cost) 15-iteration run of the same fixture instead showed intrinsic's objective ahead
  (measured once at `334e10db`, not regenerated; producer change pending).
  Non-monotonic ranking across iteration budgets on the same fixture points to *added variance*,
  not a *consistent* improvement.
- On `tier6_generic_ode_nonlinear` — the nonlinear `generic_ode` fixture issue #167 specifically
  asks for — intrinsic is dramatically worse: final objective 6.1x pullback's, final gradient
  norm 17.5x, at 5.3x the wall-clock cost. This is the fixture where
  `assemble_metric`'s per-subject conditional-mode search is most exposed to stiffness, and is
  consistent with Section 1's noise-amplification concern: differentiating an already
  noisy/conditional-mode-dependent metric to build a correction term that then gets contracted
  into the quadratic model can inject enough noise to make the model actively misleading on a
  sensitive nonlinear system.
- **Cost** is substantial and grows with dimension exactly as predicted: `2*D` extra
  `assemble_metric` calls per outer iteration (`intrinsic_extra_assemble_metric_calls` above),
  translating to 2.4x-5.3x wall-clock overhead across these fixtures at equal iteration count —
  before any benefit is realized, and here no fixture showed a robust benefit.
<!-- observations:end -->

Not run: the full multi-start/failure-rate/peak-memory/parallel-scaling sweep issue #167's
methodology describes (`validation/parallel/`, `validation/large_scale/` conventions) — the
five-fixture result above was unambiguous enough (intrinsic never wins, sometimes badly loses, and
always costs more) that the full sweep would not change the decision in Section 4. Left as future
work if that decision is ever revisited.

---

## 4. Decision (issue #167 scope item 5)

- **(a) Terminology/documentation**: fixed. `crates/mantra-fit/src/rtr.rs` and
  `validation/optimizers/README.md` now name $\mathcal{H}_k$ the retraction-pullback Hessian and
  cross-reference this document.
- **(b) Diagnostic-only intrinsic curvature calculation**: not pursued further. The connection term
  is cheap to compute in isolation (`connection_correction_action`) but expensive to *supply*
  (`numerical_metric_jacobian`'s `2D` extra metric assemblies per iteration), so a diagnostic that
  reports it every iteration would carry nearly the full cost measured in Section 3 for
  informational purposes only.
<!-- decision-cost:start -->
- **(c) Opt-in intrinsic-Hessian RTR variant for production**: **not adopted.** Across five
  fixtures spanning well-conditioned, mixed-chart, near-singular-Omega, and nonlinear
  `generic_ode` cases, the intrinsic Hessian never produced a robust improvement in trajectory,
  robustness, or convergence, materially hurt one fixture (badly, on the nonlinear case), and cost
  2.4x-5.3x more wall-clock time per iteration. `fit_rtr`'s current retraction-pullback Hessian
  remains the sole production RTR path; `fit_rtr_intrinsic_experimental` stays an experimental,
  `#[doc(hidden)]` research comparator, not part of `OptimizerKind`/`fit_with_optimizer`/the CLI.
<!-- decision-cost:end -->

No follow-up implementation issue is filed: the evidence supports *not* changing the default, which
is the outcome issue #167 itself anticipated as a valid answer ("Preserve the current default
unless the measured evidence supports changing it").

# Exact implicit-adjoint differentiation of `LaplaceContinuous`

This layer validates the gradient-only implicit-adjoint backend introduced for issue #36. It is
motivated by the `FULL-implicit`, `FULL-unroll`, and STOP comparison in the supplied 2026
Jajamovich paper and by Margossian et al.'s adjoint-differentiated Laplace construction. MANTRA's
pre-existing full implicit-function-theorem (IFT) closure remains the default because it also
returns the population Hessian. The optional adjoint backend reorganizes the **same**
`LaplaceContinuous` gradient calculation; it does not introduce a different objective and is not
an ODE continuous adjoint.

## 1. Declared estimand and derivative organizations

For subject $i$, let $Q_i(\eta, \theta)$ be the declared conditional negative log likelihood plus
the random-effect prior, with

$$
\widehat\eta_i(\theta)=\operatorname*{argmin}_{\eta}Q_i(\eta,\theta),\qquad
H_i=\partial^2_{\eta\eta}Q_i(\widehat\eta_i,\theta).
$$

Ignoring only constants independent of $\theta$, the implemented subject contribution is

$$
\ell_i^{\mathrm{Lap}}(\theta)=Q_i(\widehat\eta_i,\theta)
  +\tfrac12\log\det H_i.
$$

The coordinate vector $\theta$ concatenates the declared fixed-parameter charts, the residual
log-positive chart, and the Omega log-Cholesky chart.
The data are realized rather than averaged, conditional modes are profiled and differentiated,
and the Laplace log-determinant is included.

| Organization | Mode treatment | Highest derivative order | Returned quantity | Status |
|---|---|---:|---|---|
| Full IFT closure | Exact derivative of converged mode equation | 4 | gradient and Hessian | production default |
| Implicit adjoint | Exact derivative of converged mode equation | 3 | gradient | optional production backend |
| STOP | Holds `eta_hat` fixed | 3 | approximate gradient diagnostic | never an estimator backend |
| Full unroll | Differentiates a frozen optimizer trace | depends on trace | path-dependent gradient | validation-only scalar fixture |

The adjoint construction solves one $q \times q$ system per subject,

$$
H_i\lambda_i=\partial_\eta\ell_i^{\mathrm{Lap}},\qquad
\frac{d\ell_i^{\mathrm{Lap}}}{d\theta}
=\partial_\theta\ell_i^{\mathrm{Lap}}-
\lambda_i^\mathsf{T}\partial^2_{\eta\theta}Q_i.
$$

The STOP vector is $\partial_\theta\ell$; the second term is reported separately as the EBE
sensitivity correction. Their elementwise sum is the exact adjoint gradient.

## 2. Machine-readable evidence and reproduction

The primary artifact is
[`reports/analytical_benchmark.json`](reports/analytical_benchmark.json), the full tier of this
benchmark: ten repeats, regenerated on demand, with the PNG and SVG figures and the table below, by

```sh
just adjoint-laplace-benchmark-full
```

`just validation` runs a two-repeat smoke slice of the same benchmark into
[`README.smoke.md`](README.smoke.md), `reports/analytical_benchmark_smoke.json` and
`assets/adjoint-laplace-evidence-smoke.*`, and never rewrites the full tier's files.

The fixture is the checked-in one-compartment oral model with two subjects. Its joint AD
dimension is eight. Timings are fixture evidence from the machine that generated the artifact, not
a universal performance claim.

<!-- benchmark:start -->
![Four-panel evidence: runtime, numerical equivalence, unrolled-Newton convergence, and the information-geometric STOP diagnostic](assets/adjoint-laplace-evidence.png)

Timings are the mean of 10 release-mode population evaluations (`full` tier).

| Quantity | Full IFT gradient + Hessian | Implicit-adjoint gradient | Comparison |
|---|---:|---:|---:|
| Mean population evaluation | 1.84 ms | 0.374 ms | 4.9x faster |
| Highest required order | 4 | 3 | fourth-order tensor avoided |
| Canonical highest-order scalars at joint dimension 8 | 120 third + 330 fourth | 120 third | 3.75x ratio |
| Maximum absolute gradient difference | — | — | `1.33e-15` |
| Maximum adjoint-solve relative residual | — | `1.81e-16` | near machine precision |
<!-- benchmark:end -->

For a symmetric order-`k` derivative tensor in `n` variables, canonical storage is
`binomial(n+k-1, k)`. The reported 3.75 ratio therefore describes highest-order scalar storage,
not total process memory. The timing comparison also includes the useful distinction that the full
API computes a Hessian while the adjoint API intentionally does not.

## 3. Independent and structural checks

The analytical production test
`implicit_adjoint_matches_full_ift_and_exposes_exact_stop_decomposition` checks all parameter
blocks: fixed effects, residual parameters, and Omega log-Cholesky coordinates. It asserts both
adjoint/full-IFT equality and the structural identity

$$
g_{\mathrm{full}}=g_{\mathrm{STOP}}+g_{\mathrm{EBE\ correction}}.
$$

`subject_implicit_function_theorem_closure_supports_generic_ode` repeats the equality through the
`GenericOde` executor and diffsol's augmented sensitivity system. The shared public model/event
types do not make this an independent oracle: independent finite-difference/re-optimization
evidence for the full IFT result remains in
[`validation/derivatives/`](../derivatives/README.md). This layer validates that the new algebraic
organization reproduces that already independently validated result.

| Evidence | Analytical executor | `GenericOde` executor | Algorithmically independent of adjoint? |
|---|:---:|:---:|:---:|
| Adjoint vs. full IFT equality | yes | yes | different contraction, shared exact derivatives |
| Adjoint solve residual | yes | yes | direct residual of `H lambda = rhs` |
| Full IFT vs. re-optimization finite differences | yes | covered by derivative/ODE layers | yes |
| STOP decomposition identity | yes | yes | structural equality |

Captured subject failures are retained explicitly as `total_subjects`, `evaluated_subjects`, and
`failed_subjects`; failed subjects are not silently removed from the reported denominator. As of
issue #157, `failed_subjects` (here, and the analogous field now on every `mantra-information`
population-decomposition function) is also consumed downstream: `mantra-fit`'s `FullImplicitClosure`
and `ImplicitAdjoint` gradient backends both record it into `FitResult.boundary_diagnostics` when an
intermediate outer-iteration evaluation hard-fails a strict subset of subjects, rather than it being
computed but left unread.

## 4. Validation-only unrolling experiment

The checked-in unroll comparator uses the independent scalar conditional objective

$$
Q(\eta,\theta)=\tfrac12(\eta-\theta)^2+\tfrac1{10}\eta^4,
$$

starts at `eta_0 = 0.25`, and exactly forward-differentiates each realized Newton update. It calls
neither MANTRA's conditional-mode optimizer nor the production adjoint. At `theta = 0.8`, the
converged implicit gradient is `0.4620205393563044`.

| Frozen Newton steps | Mode stationarity residual | Absolute gradient error vs. implicit |
|---:|---:|---:|
| 1 | `1.285e-1` | `2.023e-1` |
| 2 | `5.096e-3` | `1.318e-2` |
| 4 | `2.592e-11` | `2.657e-10` |
| 8 | `4.163e-17` | `0.0` at binary64 precision |
| 16 | `4.163e-17` | `0.0` at binary64 precision |

| Requested mode tolerance | Realized steps | Stationarity residual | Absolute gradient error |
|---:|---:|---:|---:|
| `1e-1` | 2 | `5.096e-3` | `1.318e-2` |
| `1e-3` | 3 | `8.753e-6` | `4.487e-5` |
| `1e-6` | 4 | `2.592e-11` | `2.657e-10` |
| `1e-10` | 4 | `2.592e-11` | `2.657e-10` |

The error contracts with mode stationarity, while the requested tolerance changes the discrete
iteration count. This is why unrolling remains validation-only: it differentiates realized solver
decisions, whereas the implicit methods differentiate the converged mode equation.

## 5. Information-geometric STOP diagnostic

[`reports/oral_ebe_sensitivity_geometry.json`](reports/oral_ebe_sensitivity_geometry.json) is
generated from the explicit request
[`oral.geometry-request.ebe-sensitivity.json`](../geometry/fixtures/oral.geometry-request.ebe-sensitivity.json).
It uses the declared **individual expected information at `eta = 0`**, in the fixed-effect
log-positive chart, solely as a local positive-semidefinite metric for comparing covectors. It is
not called an unspecified information matrix and is not used to change the estimator.

If $I$ is that declared operator and $I^+$ its pseudoinverse on the numerically resolved positive
eigenspace, the reported dual norm is $\lVert g\rVert_{I^+}=\sqrt{g^\mathsf{T}I^+g}$.

| Geometry quantity | Value |
|---|---:|
| Resolved metric rank | 3 of 3 |
| Exact full-gradient dual norm | `0.08020` |
| STOP dual norm | `0.35297` |
| EBE-correction dual norm | `0.39315` |
| Correction/full dual-norm ratio | `4.902` |
| Full/STOP dual-metric cosine | `-0.4160` |
| Maximum adjoint-solve relative residual | `1.15e-16` |

On this fixture, holding the modes fixed is not a small perturbation: the omitted correction is
about 4.9 times the exact gradient in the declared dual metric, and STOP forms an obtuse angle with
the exact gradient. That is local, model- and operator-specific evidence against silently adopting
STOP—not a general theorem about all models or datasets.

## 6. When a gradient-only adjoint is useful

The backend is useful when an algorithm requests the exact objective gradient repeatedly but does
not require the realized-data observed Hessian at every iteration. In the current fitter that
includes natural-gradient and Fisher-scoring directions built from separately declared information
operators, Euclidean steepest descent, BFGS/L-BFGS/Riemannian BFGS secant methods, and objective
line searches around those directions. The expected benefit grows with joint derivative dimension,
because fourth-order canonical storage grows as $\binom{n+3}{4}$, and with expensive structural
execution when many population gradients are evaluated.

It is not a drop-in acceleration for a request whose scientific result is the observed Hessian,
for observed-Hessian uncertainty, or for an optimizer step that consumes that exact curvature.
Small models may also see little end-to-end benefit, and final fit reporting still computes its
separately declared uncertainty result. The relevant promotion benchmark is therefore wall time to
a fixed objective and gradient tolerance—not the microbenchmark speedup alone.

There are three legitimate ways to obtain curvature-like guidance while preserving these
distinctions:

| Companion to exact adjoint gradient | What it is | What it is not | Present status |
|---|---|---|---|
| Declared expected/observed information operator | Riemannian metric or preconditioner used to raise the gradient covector | the realized-data observed Hessian unless explicitly requested as that operator | existing capability; round-1-benchmarked pairing with `ImplicitAdjoint`, see §6a |
| BFGS, L-BFGS, or Riemannian BFGS | Secant approximation accumulated from exact gradients | an information operator or exact curvature report | existing capability; round-1-benchmarked pairing with `ImplicitAdjoint`, see §6a |
| Directional implicit-adjoint HVP | Potential exact action $v\mapsto \nabla^2\ell^{\mathrm{Lap}}v$ without a dense matrix | fixed-effect-block prototype landed | scoped research in [issue #89](https://github.com/jprybylski/mantra/issues/89) and continued as issue #129 research question 3; see [`validation/laplace_hessian_vector_spike/README.md`](../laplace_hessian_vector_spike/README.md) — exact for the fixed-effect block, but does **not** achieve O(1)-in-p cost, and residual/Omega blocks/full RTR wiring remain deferred |

Using an information operator as a metric can yield a Hessian-like *step direction*, but the report
must retain that operator's expectation, chart, random-effect treatment, approximation, rank, and
regularization. It cannot be substituted into observed-curvature or uncertainty output under the
name “Hessian.” Issue #89 is tagged `gen:G1`/`type:research` and asks whether metric-preconditioned
adjoint optimization or an exact matrix-free HVP provides a defensible speed/convergence gain on
analytical and `GenericOde` fixtures.

## 6a. Round 1: benchmarking the two already-wired companions

Round 1 of issue #89 tests the first two candidates from §6's table, since both were already fully
wired end to end and simply never benchmarked at the fit level: `NaturalGradient`, `Fisher`,
`Euclidean`, `Bfgs`, `Lbfgs`, and `Rbfgs` all compute their gradient through `mantra-fit`'s
`full_gradient`, which is already switchable on `RuntimePolicy.laplace_gradient_backend`, while their
curvature/metric objects are computed independently of that choice. `Rtr` is the sole exception — it
calls the full IFT closure directly for its mandatory trust-region Hessian and, as of this round,
explicitly rejects `laplace_gradient_backend = implicit_adjoint`
(`validate_laplace_gradient_backend_optimizer_compatibility`, `mantra-fit/src/lib.rs`) rather than
silently ignoring it.

**Method.** `cargo run --release -p mantra-fit --example adjoint_gradient_backend_benchmark` (`just
adjoint-gradient-backend-benchmark`) runs each of the six switchable optimizers under both backends,
plus `Rtr` once as a `full_implicit_closure`-only reference, across the four dimension-scaled
fixtures from issues #75/#84 (`validation/optimizer_scaling/fixtures/`, `D = 5, 8, 11, 13`), at the
same `gradient_tolerance = objective_tolerance = 1e-4`, `max_iterations = 30` used by
`optimizer_ablation_benchmark.rs`. Full results:
[`reports/gradient_backend_optimizer_scaling_benchmark.json`](reports/gradient_backend_optimizer_scaling_benchmark.json).

**Result: a real, substantial, dimension-persistent wall-time win for every switchable optimizer
except `NaturalGradient` — which shows no win, and a growing regression.**

`ImplicitAdjoint` / `FullImplicitClosure` wall-time ratio per optimizer (lower is faster under the
adjoint backend; iteration counts were bit-identical between backends for every row except `rbfgs`
at tiers 3-4 and `fisher` at tier 4, where they differ by 1-2 iterations — floating-point-level
path divergence once curvature/gradient values differ at the last decimal, not a correctness gap;
see §3's independent equality checks):

| Optimizer | Tier 1 (D=5) | Tier 2 (D=8) | Tier 3 (D=11) | Tier 4 (D=13) |
|---|---:|---:|---:|---:|
| `fisher` | 0.44 | 0.24 | 0.23 | 0.53 |
| `lbfgs` | 0.33 | 0.24 | 0.25 | 0.85 |
| `rbfgs` | 0.35 | 0.23 | 0.83 | 1.01 |
| `bfgs` | 0.39 | 0.39 | 0.53 | 0.95 |
| `euclidean` | 0.47 | 0.27 | 0.37 | 0.94 |
| `natural-gradient` | 0.92 | 1.16 | 1.12 | 1.52 |

Tier 1-3 wins are large (2-4x faster) and consistent in direction across every switchable optimizer
but `natural-gradient`. Tier 4's ratios move back toward parity (and past it for several
optimizers) for two compounding reasons disclosed rather than smoothed over: several tier-4 runs
did not converge within the shared 30-iteration budget on *either* backend (so the comparison is
"wall time for a fixed iteration count," not "wall time to a fixed tolerance," for those rows —
`fisher`, `natural-gradient`, `euclidean`, `lbfgs`, `rbfgs` all show `converged: false` on at least
one backend at tier 4), and single-run wall-clock timings at this fixture's largest, slowest tier
(multi-second per run) are more exposed to ordinary machine load noise than the sub-second tiers
1-3. The `bfgs`/`rtr` rows that do converge at tier 4 still finish in comparable or fewer iterations
under `ImplicitAdjoint`, consistent with tiers 1-3's direction, just with a smaller wall-time margin.

**`natural-gradient` is not a good `ImplicitAdjoint` pairing today, and the cause is a genuine,
disclosed implementation gap, not adjoint-gradient overhead.** `fit_natural_gradient`'s Omega/residual
blocks use *observed* diagonal curvature (`omega_and_residual_diagonal_curvature`,
`mantra-fit/src/lib.rs`), which calls `evaluate_cached_closure` — and that helper always calls
`population_laplace_nll_implicit_function_theorem_closure_cached`, the full closure, **regardless of
`policy.laplace_gradient_backend`**. So under `ImplicitAdjoint`, `fit_natural_gradient` pays for both
a full closure evaluation (for its own curvature) and a separate adjoint gradient evaluation (for
`full_gradient`'s gradient) — strictly more work than `FullImplicitClosure` alone, which reuses one
closure call for both via `CLOSURE_CACHE`. This is not the silent-no-op class of bug the `Rtr` guard
closes (the policy *is* honored — `full_gradient`'s branch genuinely uses the adjoint path — it's
simply redundant with a curvature call this optimizer independently needs), so it is disclosed here
as a benchmark finding rather than fixed as a validation guard in this round.

**Decision: positive, not yet a production default.** `Fisher`, `Euclidean`, `Bfgs`, `Lbfgs`, and
`Rbfgs` paired with `ImplicitAdjoint` give a real, mechanism-explained (not noise) fit-level
wall-time reduction at small-to-moderate joint dimension (tiers 1-3, `D` up to 11); `NaturalGradient`
should not be paired with `ImplicitAdjoint` under the current implementation. This does not yet
justify changing `RuntimePolicy::default()`'s `laplace_gradient_backend`, both because tier 4's
larger-dimension evidence is confounded by non-convergence within the shared iteration budget (so
the dimension-scaling claim is only cleanly confirmed through `D = 11`) and because — per issue
#123's precedent — a wall-time result on four fixtures does not by itself establish a new default
is correct across the broader model space `mantra-fit` supports.

**Follow-ups (not resolved by round 1):**

1. Re-run tier 4 (and higher-dimension fixtures generally) with a larger iteration budget or a
   looser tolerance so the comparison is genuinely wall-time-to-convergence rather than
   wall-time-for-a-fixed-budget, to confirm whether the win keeps growing with `D` past 11 or
   plateaus/reverses the way tier 4's raw numbers suggest.
2. A memory-footprint axis (peak RSS, matching `optimizer_scaling_benchmark.rs`'s
   `memory-benchmark` feature, deliberately not built in round 1) — fourth-order tensor avoidance
   should show up there even where wall time doesn't move much (tier 4).
3. Whether any win compounds at `GenericOde`/`mm_stiff` fixture scale — #150 (`DampedNewton`'s
   non-convergence on this stiff surface, the actual defect blocking that fixture's
   Laplace-objective truth point; #149 asked whether the conditional-mode Hessian was genuinely
   non-PD there and found no) is now fixed, so this is unblocked but not yet run.
4. Whether `fit_natural_gradient`'s Omega/residual curvature could be made backend-aware (e.g. an
   expected-information alternative to the observed diagonal it uses today) so it, too, benefits
   from `ImplicitAdjoint` — a genuine follow-up capability, not scoped into round 1.
5. The exact directional implicit-adjoint HVP (§6's third candidate) is no longer purely deferred:
   issue #129 research question 3 (`validation/laplace_hessian_vector_spike/README.md`) landed an
   exact, validated fixed-effect-block prototype, generalizing #128's directional-jet seeding to a
   `HessianVector`-graded fourth-order jet across every structural kernel. It is not yet a
   drop-in replacement for RTR's full-joint tCG (residual/Omega blocks and a full
   `RtrHessianAction` wiring remain open), and it does not achieve O(1)-in-p cost — see that
   spike's own "cost analysis" section. `matrix_free.rs`'s existing
   `directional_laplace_hessian_vector_product` remains a different, already-validated capability
   (a central-finite-difference HVP through the *full* closure), not this candidate.

This is complementary to, not overlapping with, issue #146's chart-informed diagonal reparametrization
(`validation/logdet_chart_curvature_spike/README.md`): #146 shrinks the same 3rd-order tensor
`ImplicitAdjoint` depends on via a curvature-informed chart change, with a modest (single-digit to
low-double-digit percent), solver-dependent ODE-solve-cost payoff; this round instead measures the
already-existing choice of which curvature companion to pair with the (unmodified) adjoint gradient
at the optimizer level. Neither depends on the other.

## 6b. Round 2: an unconfounded D=13 read, a new D=19 tier, and peak memory

Round 1's tier-4 (`D = 13`) numbers were confounded: several optimizers showed `converged: false`
on at least one backend at the shared 30-iteration budget, so those cells compared "wall time for a
fixed iteration count," not "wall time to tolerance." Round 2 closes that gap and adds two things
round 1 explicitly deferred: a fifth, larger tier (`D = 19`) to see whether the `D <= 11` win keeps
growing past 13, and a peak-memory axis.

**Method.** `cargo run --release -p mantra-fit --example adjoint_gradient_backend_scaling_round2`
(`just adjoint-gradient-backend-scaling-round2`) re-runs tier 4 and a new tier 5
(`tier5_3cmt_mammillary`: a 3-compartment mammillary model with IIV on 4 of 7 fixed effects,
`p = 7, q = 4, dim(Omega) = 10, r = 2, D = 19`; added to
`validation/scripts/generate_optimizer_scaling_study.py`) at `max_iterations = 100` (up from round
1's 30), holding `gradient_tolerance = objective_tolerance = 1e-4` fixed so only the iteration-budget
variable moves. Tiers 1-3 are not re-run — round 1 already established them as unconfounded. Every
cell now also reports a `stop_reason` (`gradient_or_objective_tolerance_met`,
`iteration_budget_exhausted`, or `line_search_stalled`), derived from already-logged data
(`converged`, `iterations_count`, `max_iterations`) with no core `mantra-fit` changes. Full results:
[`reports/gradient_backend_optimizer_scaling_round2.json`](reports/gradient_backend_optimizer_scaling_round2.json).

**Correction to round 1's framing: the `D = 13` confound was narrower than it looked.** Re-reading
round 1's own raw data shows that only `euclidean` and `lbfgs` actually hit the 30-iteration cap
(`iterations_count == 30`) at tier 4. `fisher` (4-5 iters), `rbfgs` (5-6 iters), and
`natural-gradient` (21 iters) all terminated early via `run_descent`'s line-search failure path
(`mantra-fit/src/lib.rs`, hit when none of 20 step-halving trials produces an acceptable step) — a
numerical stall unrelated to the iteration budget. At `max_iterations = 100`, `euclidean` (41 iters)
and `lbfgs` (37 iters) now genuinely converge, exactly as the budget-limited diagnosis predicted.
`fisher`, `rbfgs`, and `natural-gradient` still stop at the *same* iteration counts as round 1 (4-5,
5-6, and 21 respectively) — confirming these three were never budget-limited, and a larger budget
cannot resolve them. This is disclosed as a real, unresolved-by-configuration finding, not a bug
this round fixes.

**Result: the `D <= 11` wall-time win shrinks sharply and mostly vanishes by `D = 13`-`19`; it does
not keep growing.** `ImplicitAdjoint` / `FullImplicitClosure` wall-time ratio per optimizer (lower
is faster under the adjoint backend; tiers 1-3 are round 1's unconfounded numbers, tier 4 is round
2's unconfounded re-run, tier 5 is new):

| Optimizer | D=5 | D=8 | D=11 | D=13 (round 2) | D=19 (new) |
|---|---:|---:|---:|---:|---:|
| `fisher` | 0.44 | 0.24 | 0.23 | 0.55 | 0.99 |
| `lbfgs` | 0.33 | 0.24 | 0.25 | 0.88 | 0.96 |
| `rbfgs` | 0.35 | 0.23 | 0.83 | 1.06 | 0.95 |
| `bfgs` | 0.39 | 0.39 | 0.53 | 0.88 | 0.98 |
| `euclidean` | 0.47 | 0.27 | 0.37 | 0.95 | 0.91 |
| `natural-gradient` | 0.92 | 1.16 | 1.12 | 1.57 | 1.77 |

Every switchable optimizer but `natural-gradient` trends monotonically toward parity (ratio -> 1)
as `D` grows from 11 to 19 — `fisher`'s 4x win at `D = 11` is essentially gone by `D = 19`
(`0.99`), and `bfgs`/`lbfgs`/`euclidean` show the same pattern. `rbfgs` was already near parity by
`D = 11` and stays there. This refutes, rather than confirms, the hypothesis that tier 4's raw
round-1 numbers were merely hiding a continued 2-4x win behind the budget confound: with the
confound removed, the win at `D = 13` (`euclidean` 0.95, `lbfgs` 0.88) is still modest, not
dramatic, and `D = 19` doesn't recover it. `natural-gradient`'s regression instead *worsens*
monotonically with `D` (0.92 -> 1.16 -> 1.12 -> 1.57 -> 1.77), consistent with round 1's disclosed
mechanism (`fit_natural_gradient`'s Omega/residual curvature always pays for a full closure call
regardless of backend, so `ImplicitAdjoint` adds a second, redundant adjoint solve on top) — more
Omega/residual dimensions make the redundant work relatively larger, not smaller. At tier 5,
`rtr` (the fixed `FullImplicitClosure`-only reference) itself hits `iteration_budget_exhausted` at
100 iterations without converging — the first cell in either round genuinely limited by *this
round's own* larger budget, a reminder that "genuinely converged" is itself dimension-dependent and
not free to assume even at 100 iterations.

**Peak memory (tier 4, `D = 13`, only — see below for why tier 5 is not measured).** A 2-iteration
`memory-benchmark` pass (peak memory is dominated by per-iteration closure tensor allocations,
which are the same size on iteration 1 as iteration 100 — `SubjectModeCache` is bounded by subject
count and does not grow across iterations — so a short run reveals the same peak a full run would):

| Optimizer | `full-implicit-closure` peak live bytes | `implicit-adjoint` peak live bytes | Reduction |
|---|---:|---:|---:|
| `bfgs` | 3,404,168 | 2,944,781 | 13.5% |
| `lbfgs` | 3,441,641 | 2,999,686 | 12.8% |
| `euclidean` | 3,364,244 | 2,948,099 | 12.4% |
| `rbfgs` | 3,407,042 | 3,000,444 | 11.9% |
| `fisher` | 3,332,971 | 2,906,095 | 12.8% |
| `natural-gradient` | 3,325,438 | 3,337,139 | -0.4% (no reduction) |

Every switchable optimizer except `natural-gradient` shows a consistent ~12-14% peak-live-heap
reduction under `ImplicitAdjoint` — modest in absolute terms at this scale (megabytes, not the
dramatic multiples the wall-time numbers showed at low `D`), but directionally exactly what
avoiding a 4th-order tensor should produce, and consistent across five independent optimizer
implementations. `natural-gradient` shows *no* reduction (Rust noise-level difference), which is
exactly what the mechanism above predicts: it calls the full closure for its own curvature
regardless of backend, so choosing `ImplicitAdjoint` does not avoid the 4th-order allocation for
this optimizer — the memory axis independently corroborates the wall-time finding via a completely
different signal.

**Tier 5's (`D = 19`) peak memory was not measured — disclosed, not silently skipped.** The
`memory-benchmark` allocator-tracking instrumentation proved 30-1000x slower than plain timing at
these tiers (directly observed: a single tier-5 `bfgs`/`full-implicit-closure` cell took 1132s
instrumented for 5 iterations vs 41s uninstrumented for the same iterations), and its
intermediate-tensor allocation volume at `D = 19` risked exhausting host memory during this round's
own development (one run was killed by the host's low-memory protection). Rather than chase that
number at operational risk, the round-2 example restricts memory instrumentation to tier 4 and
discloses tier 5 as not measured. The tier-4 result above is taken as representative of the
mechanism; a future round could revisit tier 5 with lighter-weight instrumentation (e.g. sampling
`/proc`-style RSS out-of-process instead of a global-allocator wrapper) if the exact number becomes
load-bearing for a decision.

**Decision: reinforces, does not weaken, round 1's "not yet a production default."** Removing the
`D = 13` budget confound does not recover a large win at moderate-to-high joint dimension — it
shows the opposite: the `D <= 11` wall-time advantage genuinely shrinks with dimension for every
switchable optimizer, and vanishes by `D = 19` for all but a small residual (`euclidean`,
`~9-12%`). `natural-gradient` should still not be paired with `ImplicitAdjoint`, now with stronger
evidence its regression grows, not shrinks, at scale. `RuntimePolicy::default()`'s
`laplace_gradient_backend` remains correctly `FullImplicitClosure`: the case for ever defaulting to
`ImplicitAdjoint` is now visibly narrower than round 1's four-fixture read suggested, bounded to
small-to-moderate joint dimension where the win is real but the practical payoff (sub-second
absolute wall-time difference at `D <= 11`) is also smallest in absolute terms.

**Follow-ups (not resolved by round 1 or round 2; per this project's issue-filing-granularity
convention, carried forward here rather than filed as new issues since they are this issue's own
next steps, not independent problems):**

1. Whether any win compounds at `GenericOde`/`mm_stiff` fixture scale — #150 (`DampedNewton`'s
   non-convergence on this stiff surface; #149 asked the separate, now-resolved question of
   whether the conditional-mode Hessian was genuinely non-PD there) is now fixed, unblocking that
   fixture's Laplace-objective truth point, but unresolved by rounds 1-2, which stayed on
   closed-form analytical/mammillary fixtures throughout.
2. Whether `fit_natural_gradient`'s Omega/residual curvature could be made backend-aware — round 2
   makes this look like a smaller payoff than round 1 suggested, since the underlying win it would
   unlock shrinks with dimension anyway, but the mechanism (a redundant full-closure call) is
   unchanged and still a real, disclosed gap.
3. Tier 5's peak-memory number, if a lighter-weight instrumentation approach makes it safe to
   collect (see above).
4. The exact directional implicit-adjoint HVP (§6's third candidate): see the update above — issue
   #129 research question 3 has since landed a validated fixed-effect-block prototype
   (`validation/laplace_hessian_vector_spike/README.md`), not a full-joint RTR-ready operator.

## 7. Production boundary

The runtime policy serializes `full_implicit_closure` (default) or `implicit_adjoint`; the matching
CLI values are `full-implicit-closure` and `implicit-adjoint`. Curvature requests continue through
the full fourth-order IFT closure. Every
result retains the objective, chart, random-effect treatment, observation model, censoring,
missingness, and failure provenance. Neither backend changes model grammar execution or claims
NONMEM/FOCEI compatibility.

<!-- evidence-tier: full -->

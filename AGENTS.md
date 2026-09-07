# MANTRA scientific constraints

See [CLAUDE.md](CLAUDE.md) for Claude Code-specific workflow (dev commands, repo
map, testing philosophy). This file is the tool-agnostic list of invariants.

- Never call a quantity simply "the FIM" when its expectation, chart, random-effect
  treatment, or approximation is not declared.
- Missing, censored, excluded, dose, and observed records are distinct states.
- Ambiguous simultaneous events are errors; no source record is silently dropped.
- The production and reference paths may share types, but not scientific algorithms.
- Model, data binding, analysis request, and runtime policy remain separate artifacts.
- Lossy model translation is rejected unless a caller explicitly opts in.
- Estimator failures and failed simulation replicates remain in denominators and reports.
- Do not claim NONMEM/FOCEI compatibility; the initial objective is `LaplaceContinuous`.
- The model grammar (`mantra.model-package/v1alpha3`) is the executable contract;
  production algorithms consume compiled `ExecutableModelPlan`s, not source graphs
  or hard-coded fields directly.

## Roadmap tiers

The roadmap is tiered G0 → G1 → G2 → G3/X, defined in section 6.1 of
[`docs/fim_riemannian_nlme_engine_scientific_development_spec.md`](docs/fim_riemannian_nlme_engine_scientific_development_spec.md):

- **G0** — portable geometric numerical kernel: model package, data bindings,
  simulation, sensitivities, likelihood, information operators, manifold
  primitives, analytical fixtures.
- **G1** — population geometry and commutability release: transparent
  Laplace/FOCE-style objective, first bidirectional adapter, expected/observed
  information, natural-gradient/Riemannian optimization, eigenspectrum/
  curvature/initialization analyses, CLI/R parity, calibration bundle.
- **G2** — design and screening release: ordered-time/group design, robust/
  Bayesian design criteria, compositional model-space evidence, population-aware
  IIV/IOV proposals, simulation verification, established-tool comparisons.
- **G3** — broader hierarchical geometry: BLQ/IOV/multi-endpoint information,
  importance-based metric audits, stochastic/Louis information.
- **X** — exploratory research (variational geometry, neural components,
  discrete/TTE geometry, nonparametric manifolds, accelerator backends), never
  presented as G1/G2/G3 evidence.

Every issue is expected to carry one `gen:G0`/`gen:G1`/`gen:G2`/`gen:G3`/
`gen:X` label, or `roadmap:unscheduled` for work explicitly outside this tier
scheme (see this file's closing paragraph). See `CLAUDE.md`'s "Issue and
roadmap hygiene" section for the Claude-Code-session mechanics of keeping this
current.

## G0 scope and exit criteria

**Roadmap G0 is the only G0.** Its authoritative definition is the G0 tier in
section 6 of
[`docs/fim_riemannian_nlme_engine_scientific_development_spec.md`](docs/fim_riemannian_nlme_engine_scientific_development_spec.md),
not the narrower one-compartment vertical slice described elsewhere in the
repository. The current v1alpha3 implementation is partial G0 progress; it must
not be presented as a complete G0 release.

At commit `ad091cf`, implemented progress includes the v1alpha2 model compiler and
lossless v1alpha1 migration, executable CSV binding with lineage and semantic
fingerprints, deterministic event execution, exact state sensitivities for the
supported analytical component, continuous and BLQ likelihood kernels,
`LaplaceContinuous`, distinct expected/observed/score/Gauss-Newton information
reports, dense-Omega fitting, analytical/adversarial fixtures, CLI/API surfaces,
and a bounded semantic PharmPy envelope. These are evidence of progress, not G0
exit evidence.

Do not call G0 complete until all roadmap-G0 deliverables have an implemented
contract, production path, independent reference or analytical oracle, adversarial
tests, machine-readable validation artifact, and user-facing documentation. The
remaining work includes:

1. **Derivative closure (#2, #25, #27):** the conditional-mode objective's
   gradient/Hessian and the full population `laplace_nll` gradient/Hessian
   (including the Laplace log-determinant term) now use validated exact
   forward-mode AD/implicit-function-theorem plans instead of finite differences
   end to end — `mantra_engine::conditional_nll_gradient_hessian` (eta-only,
   second order), `mantra_engine::conditional_nll_joint_gradient_hessian`/
   `conditional_nll_joint_higher_order_derivatives` (joint `[fixed_log;
   residual_log; eta]`, second/third/fourth order, `mantra_model::HigherOrderDual`),
   and `mantra_information::population_laplace_nll_implicit_function_theorem_closure`
   (the full closure, wired into `mantra-fit`'s `block_gradient`/
   `block_diagonal_curvature` and `mantra-information`'s
   `PopulationObservedHessian`/`SubjectScoreOuterProduct`) — each with an
   algorithmically independent finite-difference/re-optimization oracle and
   published step-size error grids under `validation/derivatives/`. The
   Omega/residual *expected*-information operators
   (`OmegaExpectedInformationLogCholesky`/`ResidualExpectedInformationLogPositive`)
   now linearize at each subject's own conditional mode (`eta_hat`, via
   `evaluate_subject`) rather than a fixed eta=0, closing the gap tracked in
   #26. Do not replace one unchecked derivative path with another.
2. **Full model/event execution (#4 and the model-grammar follow-ups):** add the
   roadmap's two- and three-compartment analytical models and arbitrary ODE
   execution with event landing, dense output, time-varying covariates, repeated
   dosing, and derivative contracts. The current one-component closed-form path is
   only one G0 fixture, not the G0 solver surface. Issue #4's time-boxed spike is
   resolved: `diffsol` (MIT) is the production ODE-solver candidate, validated
   against an independent closed-form oracle across all 14 spec §7.5 fixtures
   (state, forward sensitivity, event/root-finding, adjoint sensitivity, tolerance
   convergence); `pharmsol` is rejected as an embedded dependency on license
   grounds (GPL-3.0) and has no sensitivity API of its own — see
   `validation/solver-spike/README.md` for the full decision record. Issue #29
   lands the production integration that spike deliberately deferred: the v1alpha2
   grammar's `generic_ode` component (`docs/model-ir.md`), an `ExecutableModelPlan`
   `CompiledComponent::GenericOde` variant, and diffsol's plain-Rust closure API
   wired into `mantra-engine::ode` alongside (not replacing) the closed-form
   kernel, with independent-oracle validation
   (`validation/ode/README.md`, `crates/mantra-reference::ode`) on a two-compartment
   linear fixture. Its capability boundary is precise and documented
   (`docs/architecture.md`): value simulation and first-order `[fixed_log; eta]`
   forward sensitivities under any policy, plus `FisherScoring`-only
   conditional-mode fitting (`ode::evaluate_subject_conditional_mode`) at issue
   #29's own landing. Issue #30 closes second-/third-/fourth-order (Hessian and
   beyond) eta and joint sensitivity for `DampedNewton` mode without diffsol's
   help, via forward-over-forward sensitivity ODEs seeded through
   `mantra_model::HigherOrderDual`/`SecondOrderDual`: `evaluate_subject`/
   `evaluate_population` under either `EtaOptimizerMode`, and the population
   fixed-effect/Omega/residual gradient/Hessian/information reports depending on
   the joint second-/higher-order closure, now support `GenericOde` on equal
   footing with the analytical kernel. Issue #31 closes `generic_ode`'s last
   capability gap: a genuinely nonlinear-RHS fixture
   (`fixtures/one_compartment_iv_bolus_michaelis_menten`, `State`-dependent
   denominator) validated to state/first-/second-order against
   `crates/mantra-reference::nonlinear_ode`'s closed-form Lambert-W oracle — an
   algorithmically independent root-find on a scalar transcendental equation, not
   a second numerical ODE solve (`validation/ode/README.md`'s Michaelis-Menten
   section). Third-/fourth-order validation against that nonlinear oracle is an
   explicitly documented scope limit (the linear fixture's monomial/pure-
   exponential higher-order trick does not transfer to a Lambert-W closed form),
   not a silent gap — this is evidence of progress on #4, not G0 solver-surface
   completion. Issue #35 removes `ode::evaluate_subject_conditional_mode`/
   `evaluate_population_conditional_mode` entirely, now that #30 made them
   byte-for-byte duplicates of `evaluate_subject`/`evaluate_population`:
   conditional-mode fitting for `GenericOde` models goes through those crate-root
   entry points like every other kernel, with no separate `ode`-module path.
3. **Reproducible simulation/runtime (#11):** add native stochastic population and
   residual simulation with run/subject/occasion/replicate-keyed streams,
   deterministic subject scheduling and reductions, and explicit seed/scheduler/
   numerical-mode provenance. The current `simulate` command is a deterministic
   eta-zero prediction path, not simulation with uncertainty.
4. **Likelihood and information closure (#72):** the continuous/censored
   likelihood registry and subject reference evaluator are backed by an independent
   clean-room evaluator in `mantra-reference::likelihood` (continuous normal, BLQ/M3
   tail integrals, Simpson quadrature with Laplace continued fraction for extreme tails,
   Gauss-Jordan matrix inversion, central-difference and HVP oracles); Monte Carlo
   expected Fisher Information Matrix provider in `mantra-information::monte_carlo`
   evaluates E_{Y ~ p(Y|θ)} [ score scoreᵀ ] with deterministic keyed RNG streams and
   explicit standard error bounds; and matrix-free operators and directional HVPs in
   `mantra-information::matrix_free` evaluate v ↦ I v in O(N_records · p) time and
   O(p) memory without dense matrix allocation. Information kinds keep their
   expectation, chart, random-effect treatment, approximation, and provenance distinct
   per AGENTS.md invariant 1, verified in `validation/information/README.md` and
   `validation/geometry/`.
5. **Portable result artifacts (#6 and #12):** define and generate atomic,
   schema-validated run bundles containing the model, binding, analysis request,
   runtime policy, estimates, named information results, subject statuses,
   warnings/failures, environment, and hashes. Add interrupted-write tests and a
   validation manifest. Model/event/request/report schema work already landed; the
   run-bundle portion remains.
6. **Commutability (#7):** replace the semantic-only PharmPy envelope with
   construction and parsing of actual model objects, capability negotiation,
   source maps, exact/equivalent/unsupported certificates, semantic fixed points,
   and cross-runtime prediction/likelihood fingerprints. This is not a request for
   broad PharmPy or NONMEM parity.
7. **Manifold and optimizer coverage:** add bounded/fractional, ordered-simplex,
   and product-manifold factors; vector transports and boundary diagnostics;
   natural-gradient line search, trust-region, Euclidean/BFGS, and Fisher-scoring
   comparators; plus coordinate/unit reparameterization and geometric-initialization
   evidence. Benchmark population optimizer scaling with number of fixed, random,
   and residual effect parameters (Issue #75) across structured dimension tiers
   ($D=5, 8, 11, 13$), validating monotonic objective decrease ($\Delta\text{NLL} > 0$),
   parameter recovery error, and empirical step complexity across all 7 optimizers
   (`validation/optimizer_scaling/`). Whenever new optimizer efficiencies are discovered or additional
   optimizers/preconditioners are added to `mantra-fit`, update the parallel and
   large-scale validation layers (`validation/parallel/` and `validation/large_scale/`):
   re-benchmark execution times, re-verify bitwise numerical invariance across thread
   counts ($\Delta \mathcal{L} \equiv 0.0$), confirm Amdahl scaling consistency ($p \ge 0.95$),
   and regenerate the validation assets (`plot_parallel_scaling.py`).
8. **Information, design, and diagnostics:** add analytic/sensitivity and Monte
   Carlo expected information, observed Hessian and score products with distinct
   provenance, ordered sampling/allocation optimization, eigenspectrum/rank/
   contribution/boundary/curvature reports, and simulation-estimation verification.
9. **Automated gates (#13, deferred to G2):** #13 (Rust formatting/Clippy/tests,
   schema and validation drift checks, adapter tests, R checks, and authenticated
   private-submodule checks in CI) was reclassified from `gen:G0` to `gen:G2` —
   G0/G1 are engine-foundation and scientific generations, and CI's main value
   (cross-platform coverage, environmental-bias reduction, submodule/release
   gating) is load-bearing closer to the G2 design-and-screening release, not
   while laying kernel foundations. It is therefore not a G0 exit criterion.
   Until CI lands, record local `just check`, `just schemas-check`, and
   `just validation` execution rather than implying an automated gate exists.

Custom scripting (#19) and user-defined likelihoods (#15) are `roadmap:unscheduled`
— not part of the tiered G0-G3/X scheme at all. DDE/PDE/SDE research (#22) is
`gen:X`. SAEM/Louis information (#54) and estimator parity remain outside G0 as
later research or compatibility work. An open issue title or a finite/no-panic
test is not completion evidence.

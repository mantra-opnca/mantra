# Lumped-eta IOV (`iov_lumped`, issue #183)

This layer validates `iov_lumped`, a lighter-weight alternative to MANTRA's occasion-level
(kappa/Pi) IOV machinery for small, known occasion counts: one ordinary subject-level eta per
IOV-carrying parameter per occasion group, with the groups after the first tied to the first by
covariance replication (`same`, issue #186) so they share one fitted variance. The model compiles
to an ordinary Omega/eta `ExecutableModelPlan` (`occasion_block: None`), so it reaches every
production optimizer, `information`, `geometry` and `diagnostics` entry point without the
occasion path's separate fitter, metric type and diagnostics hierarchy. The naive way to write this,
summing every occasion's eta into one expression
(`fixtures/one_compartment_oral_iov_same.model.json`), identifies only the etas' *sum*
(`validation/iov/README.md`); the evidence here has to show that each record sees exactly its own
occasion group's eta, at the value and at every derivative order, and that the lumped and
occasion-level representations recover the same population structure with the same uncertainty.

## Status and decisions

Issue #183 is closed (`02ca6edf`, 2026-09-18). Shipped:

- **Grammar** (`crates/mantra-model/src/lib.rs`): `ScientificModel.iov_lumped:
  Vec<IovLumpedDeclaration>` (empty by default, zero-cost when unused). Each declaration names the
  driven parameter, reuses `OccasionRule` for boundary detection only, and declares a fixed
  **maximum** group count `max_groups` with one eta per group (`group_etas`). `compile()` checks that
  the parameter resolves, that every group eta belongs to the single subject-level block, that no eta
  plays two IOV roles, and that a `same` tie covers either all of a declaration's groups beyond the
  first or none. Declarations sharing a model must share one identical `rule` (reconciling
  independently-boundaried schedules is unsupported, not mishandled). It resolves to
  `ExecutableModelPlan.iov_lumped: Vec<CompiledIovLumped>`, each group eta pre-resolved to an index
  into the block's `eta_ids`/`omega` coordinates.
- **Mutual exclusivity**: `compile()` rejects a model declaring both `iov_lumped` and an
  occasion-level block (`iov_lumped_and_an_occasion_level_block_are_mutually_exclusive`).
  `occasion_execution.rs` has no `iov_lumped` awareness and would otherwise treat the group etas as
  subject-level IIV acting across every occasion, the "sum everything" error through a different
  door.
- **Execution** (`crates/mantra-engine/src/iov_lumped.rs`): masked-eta segment re-evaluation (below)
  through every derivative order. The kernels it covers are listed in `docs/model-ir.md`
  ("Lumped-eta IOV", "Execution status"); `generic_ode` is an explicit rejection.
- **Entry points**: every eta-only entry point reaches an `iov_lumped` model except the raw
  first-order `simulate_subject_with_sensitivities`, which stays guarded by `reject_iov_lumped`
  (occasion-block models reject it too); callers that need first-order sensitivities route around
  it through `subject_sensitivities`. `conditional_nll_gradient` and
  `subject_data_fisher_information` dispatch to the masked first-order path, so
  `EtaOptimizerMode::FisherScoring` runs on an `iov_lumped` model (issue #192).
- **Optimizers and uncertainty**: all 8 `mantra fit` optimizers, including the default `rtr`, and
  both `mantra uncertainty` metric operators (`full_observed_laplace_hessian`,
  `expected_block_product_information`).
- **Diagnostics**: `compute_population_diagnostics` reaches the model and reports a presentational
  `PopulationDiagnostics.iov_lumped_groups` (one entry per declaration: ordered group eta names,
  `OccasionRule`, `max_groups`), a cross-reference into the existing `eta_shrinkage`/per-subject
  entries that adds no statistics (`schemas/diagnostics-report.schema.json`).
- **CLI**: no dedicated subcommand is needed (the result is `FitResult`-shaped, unlike
  `OccasionFitResult`). `crates/mantra-cli/tests/iov_lumped_cli.rs` covers the default and all 8
  `--optimizer` values, both uncertainty metrics, `iov_lumped_groups` in `mantra diagnostics`, and
  the rejection of `fixtures/one_compartment_oral_iov_lumped_and_occasion_block.model.json`.
  Fixtures: `fixtures/one_compartment_oral_iov_lumped.{model,events}.json` (six subjects, three
  doses each, exactly `max_groups: 3`; noiseless observations from `mantra simulate` against the
  model itself). The model file's expression still literally sums all three etas; correctness comes
  entirely from the engine's per-segment masking.

**Decision: which uncertainty metric.** `expected_block_product_information` is the metric to use when
comparing against, or replacing, an occasion-level fit with an `iov_lumped` one.
`full_observed_laplace_hessian` reports inflated fixed-effect SEs for `iov_lumped` models (RQ-e).

**Not built.** A kappa-shaped plot/report-template surface for the grouped diagnostics; a single
structurally unified metric between the two representations (see RQ-e for why the comparison is
empirical instead).

## Mechanism: masked-eta segment re-evaluation

Time-varying occasion-indicator covariates (`eta_1*indicator_1 + eta_2*indicator_2 + ...`) do not
fit the architecture and were rejected before any code was written: `Expression` has no
time-varying/covariate leaf (an individual-parameter definition may reference `Fixed`,
`RandomEffect`, `Individual` and, inside `generic_ode`, `State`; covariates are issue #60), and the
forward simulators compute individual parameters once per subject, before the record loop.

Instead, the occasion-boundary machinery (`RandomEffectLevel::Occasion(OccasionRule)` and
`crates/mantra-engine/src/occasions.rs`'s `build_subject_schedule`/`lower_for_execution`) is used only
to decide which segment a record falls in; the individual-parameter expression is re-evaluated once
per segment with every other group's eta masked to zero, and ODE state is carried continuously across
segment boundaries.

- `resolve_iov_lumped_schedule` hard-errors (never truncates or pools) when a subject's realized
  occasion count exceeds `max_groups`.
- A generic `iov_lumped_forward<T: DualNumber>` core, parameterized by a per-segment
  `seed(active_group)` closure, serves the value path and the masked sensitivities
  (`simulate_subject_with_iov_lumped_second_order_sensitivities`,
  `..._joint_second_order_sensitivities`, `..._joint_derivatives_through_order`, the last carrying the
  Hessian-vector direction column, which passes through masking unchanged), plus a first-order repack
  `simulate_subject_with_iov_lumped_sensitivities` (the joint second-order gradient split at `p`,
  Hessian discarded).
- Three dispatch branches in `crates/mantra-engine/src/lib.rs` route every downstream caller
  (`mantra-fit`, `mantra-information`, `mantra-geometry`) to the masked path with no changes in those
  crates, because the group etas are ordinary members of the eta vector rather than a widened latent
  block (no `embed`/`kappa_slot_map`/`CarryOverTracker`). `simulate_subject` itself is dispatched too:
  the Newton conditional-mode line search calls `conditional_nll`, which calls it; this also makes
  `simulate_subject_stochastic`/`simulate_population_stochastic` reach `iov_lumped` models.
- `mantra-information`'s `subject_sensitivities` dispatch serves its two first-order call sites
  (`weighted_jacobian_decomposition`, feeding `expected_fim_eta_zero`, hence `rtr`'s trust-region
  metric and `ExpectedBlockProductInformation`'s fixed-effect block; and `subject_linearization`,
  feeding the Omega and residual expected-information blocks) and `matrix_free.rs`'s
  `collect_weighted_jacobian_records`; `mantra-engine/src/diagnostics/` mirrors it locally for
  `ipred_sens`/CWRES.

**The masked-eta derivative contract.** An inactive group's eta must contribute *zero derivative*,
not merely evaluate at zero (`CL*exp(eta1+eta2+eta3)` has a nonzero partial in `eta2` at `eta2=0`).
A masked eta's dual is seeded as a pure constant (`SecondOrderDual::constant(0.0, dim)` /
`HigherOrderDual::constant_through_order_graded(0.0, ...)`), which contributes zero derivative through
every product and composition rule at every order with no per-order special-casing and no packed
tensor index surgery. The masked seeds are siblings in `mantra-model`
(`second_order_individual_values_masked`, `joint_second_order_individual_values_masked`,
`joint_higher_order_seeds_masked` + `joint_higher_order_individual_values_seeded_masked`) following
the `_with_kappa` convention (same evaluator, alternate seed).

**Finding: masking is local, causality is not.** A group that is masked at a record but was
*previously* active keeps a nonzero derivative there, through carried-over ODE state; masking zeroes
only a group's own segment contribution. Only a group that has *never yet* been active at the record
can be asserted exactly zero, which is what the `..._zero_future_group_gradient_and_hessian` tests
assert (a draft asserting "every masked index is zero" failed against the real carried derivatives).

## Correctness evidence (cargo tests)

All in `just check`.

- **Grammar** (`crates/mantra-model/src/lib.rs`): compile-time validation cases, including the
  mutual-exclusivity rejection.
- **Value path** (`crates/mantra-engine/src/iov_lumped.rs`):
  - *Causal invariance*: changing only group 2's eta must not move a prediction recorded strictly
    before group 2's dose, and must move one inside group 2's window (the direct guard against
    summing: a summed expression moves the earlier prediction too).
  - *Closed-form oracle*: an independent piecewise-constant-elimination-rate one-compartment IV-bolus
    superposition (three doses, three occasion-specific clearances, state carried across switches)
    matches `simulate_subject_with_iov_lumped` to `1e-9` at every observation.
  - *Heterogeneous occasion counts*:
    `heterogeneous_occasion_counts_across_a_population_each_resolve_independently` (subjects with one,
    two, exactly `max_groups` (3) and over `max_groups` (4) realized occasions resolve or fail
    independently, through `resolve_iov_lumped_schedule` and the full simulation entry point).
- **Sensitivities**, per order (second-order, joint second-order, joint higher/third-order + HVP), the
  same five checks: value consistency with the oracle-validated value path; the never-yet-active zero
  check; a hand-differentiated closed form for the first occasion
  (`pred1 = 2*exp(-5*k0 - eta_v)`, `k0 = 0.1*exp(eta_1-eta_v)`) to `1e-9`; a central finite-difference
  cross-check for the later occasions (necessary, not sufficient); causal invariance at the derivative
  level. Cross-order identities: the joint second-order Hessian's eta-eta block equals the plain
  second-order Hessian; the joint higher-order dual's `d1`/`d2` slices equal the joint second-order
  result; `max_order=3` equals `max_order=4`'s `.truncate_to_third_order()`; every mixed partial of the
  HVP direction column equals the contraction of the dense jet's partial against the fixed-effect
  direction. The first-order repack is pinned by
  `iov_lumped_sensitivities_matches_joint_second_order_gradient_split_at_p`.
- **Entry-point guards** (`crates/mantra-engine/src/lib.rs`): `eta_only_entry_points_reject_iov_lumped`
  and `eta_only_entry_points_reach_iov_lumped_via_masked_eta_sensitivities`.
- **First-order dispatch**: `fisher_scoring_reaches_iov_lumped_via_masked_first_order_sensitivities`
  (finite-difference gradient at distinct nonzero per-group etas, agreement with the masked
  second-order gradient, an independently rebuilt Gauss-Newton data information, exact zero
  derivative for not-yet-active groups, `FisherScoring`/`DampedNewton` agreeing on the mode).
- **Information** (`mantra-information`):
  `expected_fim_eta_zero_reaches_an_iov_lumped_model_and_matches_finite_differences` (symmetric/SPD,
  and each record's *prediction* differentiated by central finite differences in each fixed-effect
  log-coordinate must match `fixed_log_derivatives`);
  `expected_information_omega_and_residual_blocks_reach_an_iov_lumped_model`;
  `matrix_free_expected_fim_eta_zero_reaches_an_iov_lumped_model` and
  `matrix_free_conditional_gauss_newton_reaches_an_iov_lumped_model` (the matrix-free result matches
  the dense operator it reformulates).
- **Optimizers**: `fit_with_optimizer_dispatches_all_variants_for_an_iov_lumped_model` (`mantra-fit`)
  and `fit_every_optimizer_reaches_an_iov_lumped_model_via_cli` (`iov_lumped_cli.rs`).
- **Diagnostics**: `compute_population_diagnostics_reaches_an_iov_lumped_model_with_grouped_reporting`
  (`crates/mantra-engine/src/diagnostics/`; RQ-d below).

## Research questions

### RQ-a: population equivalence

**Answer: the two representations recover the same population structure from the same data.**

Design (`validation/iov_lumped_eta/fixtures/`, `generate_fixture.py`): one-compartment IV bolus,
K = 3 occasion groups ("every dose" trigger, independent sharing), 50 subjects, 5 samples per
occasion. `truth.model.json` is the `iov_lumped` representation (one eta per group, `same`-tied) at
CL=5.0, V=50.0, SIGMA_ADD=0.3, Omega_V=0.04, shared occasion variance 0.05; the truth is lumped
because `simulate_population_stochastic` rejects a model with an occasion block, while an
`iov_lumped` model reaches stochastic simulation through `simulate_subject`. Two initial models are
fit to the one simulated population: `initial_occasion.model.json` (the occasion-level representation
of the same generative structure) via `mantra fit` (the occasion fitter), and
`initial_iov_lumped.model.json` via `mantra fit` on its single-level plan.

Results (`reports/fit_occasion.json`, `uncertainty_iov_lumped.json`; truth in parentheses, from
`fixtures/truth.model.json`):

<!-- rq-a-table:start -->
| Parameter (truth) | Occasion arm (`fit`, occasion fitter) | `iov_lumped` arm (`fit --optimizer joint-simultaneous`) |
|---|---|---|
| CL (5) | 4.9633 (SE 0.1253) | 4.9635 (SE 0.1275) |
| V (50) | 49.549 (SE 1.391) | 49.562 (SE 1.412) |
| SIGMA_ADD (0.3) | 0.2790 (SE 0.00836) | 0.2789 (SE 0.00850) |
| Omega_V (0.04) | 0.02971 (SE 0.00779) | 0.03018 (SE 0.00797) |
| Shared occasion variance (0.05) | Pi = 0.06226 (SE 0.01246) | tied Omega = 0.06320 (SE 0.01321) |
<!-- rq-a-table:end -->

Every point estimate of one arm falls well within the other arm's standard error. The lumped arm's
SEs come from `mantra uncertainty --request full_observed_laplace_hessian`, which reports
`omega_variance[ETA_CL_OCC2]` and `[ETA_CL_OCC3]` as bit-identical
`derivation: tied_to(omega_variance[ETA_CL_OCC1])` entries, the reporting convention of
`validation/covariance_replication/README.md`; this is end-to-end evidence that the exact joint
higher-order machinery of `mantra-information`/`mantra-geometry` reaches an `iov_lumped` model. The
lumped arm's SEs are within a few percent of the occasion arm's; RQ-e compares the metrics behind them.

<!-- rq-a-rtr:start -->
With the default optimizer (`rtr`, no `--optimizer` flag; `reports/fit_iov_lumped_rtr.json`) the lumped arm converges to CL=4.9633, V=49.549, SIGMA_ADD=0.2790, tied Omega=0.06226, matching the `joint-simultaneous` arm well within either arm's SE, and
<!-- rq-a-rtr:end -->
`mantra uncertainty --request expected_block_product.uncertainty-request.json` succeeds on that fit
(`reports/uncertainty_iov_lumped_expected_block_product.json`).

### RQ-b: fixed maximum K and heterogeneous occasion counts

**Answer: a fixed `max_groups` works across a heterogeneous population.** Each subject's realized
occasion count resolves (or overflows, as a hard error) independently, with no cross-subject
interference (`heterogeneous_occasion_counts_across_a_population_each_resolve_independently`).

Since issue #512 lumped effects may also stand beside an occasion-level block with the same rule.
Such a model and the one that holds both effects in the block are the same model with the latent
coordinates in another order, so `crates/mantra-fit/tests/lumped_beside_occasions.rs` compares them:
Laplace value, its gradient and the profiled Hessian on five closed-form kernels, with and without a
transform that is not zero at the origin, and against tied effects switched by indicator covariates;
and the fit and its standard errors on the zero-order kernel.

### RQ-c: usability through the ordinary entry points

**Answer: yes.** Every `mantra fit` optimizer, both uncertainty metrics, `information`, `geometry`,
`diagnostics` and stochastic simulation reach an `iov_lumped` model (see Status). Before the
guards were completed, an `iov_lumped` model handed to `fit`/`information`/`geometry` reached the
Newton conditional-mode search with the raw, unmasked eta vector, which is exactly the summing error;
the guards plus the masked dispatch close that.

### RQ-d: diagnostics for a never-realized occasion group

**Answer: no kappa/Pi-style Estimated/Pinned/Marginalized provenance model is needed.** A group eta is
an ordinary member of the eta vector, so a group a subject never realizes has zero likelihood
curvature for that subject: its conditional mode collapses to the prior mean (0) and its posterior
variance stays at the prior variance, which the existing eta-shrinkage math reports correctly.

Evidence: `compute_population_diagnostics_reaches_an_iov_lumped_model_with_grouped_reporting` builds
ten subjects with exactly two dose-triggered occasions each, so `ETA_CL_OCC3` is never realized. Its
population-level `var_shrinkage_percent` is >90%, its `empirical_mean` is exactly 0, and it shrinks at
least 20 percentage points more than `ETA_CL_OCC1`. *Population*-level EBE shrinkage is high for a
structurally uninformed group even though the *individual* (posterior-variance) shrinkage of the same
eta stays near 0%: the known divergence between the two shrinkage metrics in sparse designs, here
produced by design structure (a group nobody realizes) rather than sparse sampling.

### RQ-e: occasion vs. lumped uncertainty

**Answer: the two representations report the same uncertainty. Under the like-for-like metric their
mean SEs agree within 3% for every parameter, and the lumped arm's observed Laplace Hessian agrees
with both.**

A structurally unified metric is out of scope: the occasion Laplace closure deliberately excludes the
log-determinant's curvature (research question A of [`../occasion_logdet_backend_spike`](../occasion_logdet_backend_spike/README.md),
which measured a dense treatment as costlier than finite differences at K=181 and stays open/negative), so
the occasion side has no dense observed-Hessian analog, and the two natural charts differ (the
occasion chart carries a Pi block with dense Omega x Pi and Pi x residual cross-terms; the ordinary
`PopulationMetricField` has no Pi). The comparison is therefore a three-arm Monte Carlo coverage study,
`crates/mantra-fit/examples/iov_lumped_uncertainty_comparison.rs` (seeded keyed-ChaCha8 replicates and
empirical-quantile coverage draws, the `calibration_ladder.rs` conventions), simulating replicates of
the RQ-a design (K=3, 50 subjects) and fitting three arms per replicate: the occasion arm
(`fit_trust_region_occasion` + `estimate_occasion_parameter_uncertainty`) and two lumped
arms sharing one `rtr` fit, `expected_block_product_information` (the like-for-like pairing: both it
and the occasion metric are expected-information-family) and `full_observed_laplace_hessian`.
`validation/scripts/verify_iov_lumped_uncertainty_comparison.py` checks, per arm and parameter, a
Wilson 95% CI on empirical 95% coverage (boundary-respecting, the `verify_calibration_ladder.py`
convention) and reports the ratio of the across-replicate SD of the estimates to the mean reported SE.

<!-- rq-e-table:start -->
Full run (N=150; Wilson half-width about ±3.5% at p=0.95), mean reported SE (`reports/uncertainty_comparison_full.json`, `reports/uncertainty_comparison_verification_full.json`):

| Parameter | occasion SE | lumped `expected_block_product` SE (ratio) | lumped `full_observed_laplace_hessian` SE (ratio) |
|---|---|---|---|
| CL | 0.1192 | 0.1192 (1.00x) | 0.1209 (1.01x) |
| V | 1.548 | 1.548 (1.00x) | 1.561 (1.01x) |
| omega_variance[ETA_V] | 0.009626 | 0.00961 (1.00x) | 0.009765 (1.01x) |
| shared occasion variance | 0.01152 | 0.01118 (0.97x) | 0.01175 (1.02x) |
| SIGMA_ADD | 0.00895 | 0.008662 (0.97x) | 0.009002 (1.01x) |
<!-- rq-e-table:end -->

<!-- rq-e-reading:start -->
- `expected_block_product_information` tracks the occasion arm's SE for every parameter (0.97-1.00x). `full_observed_laplace_hessian` is 1.01x the occasion arm's for the two fixed effects and within about 2% on every variance-type parameter.
- CL/V empirical 95% coverage is alike in the occasion and `expected_block_product` arms (CL 98.0%, V 91.3%) and under `full_observed_laplace_hessian` (CL 98.0%, V 91.3%): the interval on the coverage of V misses the nominal 95% in at least one arm; it is reported, not gated.
<!-- rq-e-reading:end -->
<!-- rq-e-verification:start -->
- Verification: smoke (N=20) 37/37 checks pass; full 36/37. The failing check is `lumped_expected_block_product`'s `SIGMA_ADD` coverage at 90.7% against nominal 95% (Wilson CI `[0.849, 0.944]`), left gated and failing rather than tuned away; it matches the boundary-constrained-parameter coverage pattern the calibration-ladder work documents, not a new defect.
<!-- rq-e-verification:end -->

## Regenerating

Everything here is on demand; nothing in this directory is part of `just validation`.
`just evidence-age --path validation/iov_lumped_eta` lists how far each report is behind the source.
`python3 validation/scripts/render_iov_lumped_eta.py .` renders RQ-a's and RQ-e's tables and figures from
the reports.

- Unit and CLI tests: `just check` (includes `cargo test -p mantra-cli --test iov_lumped_cli`).
- RQ-e: `just iov-lumped-uncertainty-comparison` (full, 150 replicates) and
  `just iov-lumped-uncertainty-comparison-smoke` (20 replicates; coverage gated, SD/SE ratio reported
  only).
- RQ-a fixtures and fits:

```sh
python3 validation/iov_lumped_eta/generate_fixture.py .
cargo run -q --release -p mantra-cli -- fit validation/iov_lumped_eta/fixtures/initial_occasion.model.json validation/iov_lumped_eta/fixtures/population.events.json --max-iterations 60 --output validation/iov_lumped_eta/reports/fit_occasion.json
cargo run -q --release -p mantra-cli -- fit validation/iov_lumped_eta/fixtures/initial_iov_lumped.model.json validation/iov_lumped_eta/fixtures/population.events.json --optimizer joint-simultaneous --max-iterations 100 --no-uncertainty --output validation/iov_lumped_eta/reports/fit_iov_lumped.json
cargo run -q --release -p mantra-cli -- uncertainty validation/iov_lumped_eta/fixtures/initial_iov_lumped.model.json validation/iov_lumped_eta/fixtures/population.events.json --fit-result validation/iov_lumped_eta/reports/fit_iov_lumped.json --request validation/iov_lumped_eta/fixtures/full_observed_laplace_hessian.uncertainty-request.json --output validation/iov_lumped_eta/reports/uncertainty_iov_lumped.json
cargo run -q --release -p mantra-cli -- fit validation/iov_lumped_eta/fixtures/initial_iov_lumped.model.json validation/iov_lumped_eta/fixtures/population.events.json --max-iterations 100 --no-uncertainty --output validation/iov_lumped_eta/reports/fit_iov_lumped_rtr.json
cargo run -q --release -p mantra-cli -- uncertainty validation/iov_lumped_eta/fixtures/initial_iov_lumped.model.json validation/iov_lumped_eta/fixtures/population.events.json --fit-result validation/iov_lumped_eta/reports/fit_iov_lumped_rtr.json --request validation/iov_lumped_eta/fixtures/expected_block_product.uncertainty-request.json --output validation/iov_lumped_eta/reports/uncertainty_iov_lumped_expected_block_product.json
```

## History

- 2026-09-17 (`513ba304`): grammar and masked value path; indicator covariates rejected in favour of masked-eta segment re-evaluation.
- 2026-09-17 (`c8c8d938`, `b02b06d9`): masked sensitivities, guard completion and RQ-a; `rtr` and `expected_block_product_information` did not yet reach the model, so RQ-a's lumped arm used `joint-simultaneous`.
- 2026-09-17 (`5072da61`): `rtr` gap closed; RQ-b, RQ-d; a model declaring both representations had compiled until the mutual-exclusivity check.
- 2026-09-18 (`02ca6edf`): RQ-e answered, CLI tests and docs, all 8 optimizers confirmed, `matrix_free.rs` moved off the guarded first-order call; issue #183 closed.
- 2026-09-19 (`ee492504`, issue #192): masked first-order dispatch for `conditional_nll_gradient` and `subject_data_fisher_information`; `FisherScoring` reaches `iov_lumped`.
- Issue #100: masked execution extended beyond the one-compartment kernel (`docs/model-ir.md`).
- Issue #506: the lumped block was dense, and `same` left the first occasion's covariance with `ETA_V` free while the later occasions' were zero, so the lumped arm was a slightly larger model (`rtr`: CL 4.9612, tied Omega 0.06270); superseded by the declared block-diagonal structure, under which `rtr` gives the occasion arm's estimates.
- Issue #330: RQ-e once found the lumped arm's observed-Hessian SEs 1.5 and 2.1 times the other two
  arms' for CL and V, with coverage near 57% for V, because the expected-information fixed block left out
  the random effects' variance; superseded by the marginal fixed block, under which the three agree.

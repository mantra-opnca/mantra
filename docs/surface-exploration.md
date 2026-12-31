# Surface exploration (issue #65)

`mantra explore MODEL EVENTS REQUEST [--fit-report FIT] [--bundle DIR]` maps a *named* surface over a
declared region of parameter space. It is not an optimizer, a posterior sampler or a
structural-identifiability proof. Model, events, request and runtime policy are separate artifacts;
the request changes neither the model hash nor the fitted-data objective.

Artifacts: `mantra.surface-exploration-request/v1alpha2`, `mantra.surface-exploration-report/v1alpha1`
and an NDJSON point table that is a separately hashed bundle artifact; the report carries only its row
count and SHA-256. The table's first line is a stream header (`mantra.surface-exploration-stream/v1alpha1`:
the canonical request hash, the resolved `marginal_approximation` declaration with its node count and grid
factor, `objective_name` where the points score another objective (`FixedEffectsLikelihood` for a plan
with no random effect, a supplied objective's own name; #412), and the anchor kind and coordinates). A
resume compares the objective name too; every other line is a `mantra.surface-exploration-point/v1alpha1` row.

## Worked examples

Every request below is a checked-in fixture under `validation/explore/fixtures/` run on the simple population
fixture (`simple.model.json`, `simple.events.json` in the same directory). Add `--bundle OUT` for an atomic,
hash-verified run bundle (`mantra verify-bundle OUT`), `--threads N` for space-filling designs and `--resume
points.ndjson` to continue an interrupted run.

```sh
M=validation/explore/fixtures
mantra explore $M/simple.model.json $M/simple.events.json $M/cl_held.request.json          # 1D slice, others held
mantra explore $M/simple.model.json $M/simple.events.json $M/cl_profile.request.json       # nuisance profile + Wilks set
mantra explore $M/simple.model.json $M/simple.events.json $M/sobol_held.request.json       # scrambled Sobol' cloud
mantra explore $M/simple.model.json $M/simple.events.json $M/sobol_indices.request.json    # first/total Sobol' indices
mantra explore $M/simple.model.json $M/simple.events.json $M/gradient_activity.request.json  # activity matrix + DGSM
mantra explore $M/simple.model.json $M/simple.events.json $M/projections.request.json      # binned axis/pair projections
mantra fit $M/simple.model.json $M/simple.events.json --output fit.json
mantra explore $M/simple.model.json $M/simple.events.json $M/radial_observed_chart.request.json --fit-report fit.json
```

A request names the coordinates (labels from the model's own chart order, echoed in every report), how the other
coordinates are treated, the evaluand, the design and the summaries; the report states the anchor, the
denominators (requested/attempted/successful/failed, with failures kept as typed rows) and each summary's
definition. Evidence and its limits: [`validation/explore/README.md`](../validation/explore/README.md) and
[`evidence_index.json`](../validation/explore/evidence_index.json).

## Stage 1 decisions (implemented)

* **Evaluand taxonomy.** `evaluands[].kind` is a closed enum and a request has exactly one evaluand; every report
  states it, its random-effect treatment and the chart, and the point table's `value` is that evaluand's value
  (never a bare number). `laplace_continuous_observed_nll` is the observed-data `LaplaceContinuous` population
  negative log likelihood with each subject's conditional modes re-solved at every point (no anchor modes are
  reused). `metric_log_determinant` and `metric_min_eigenvalue` (D- and E-optimality functionals) are spectral
  functionals of a declared full-dimension metric in the model's chart coordinates; the `metric` field is required
  (`expected_block_product`, the optimizer's, or `observed_laplace_hessian`, the exact observed Hessian) and is never
  defaulted. A log-determinant is not invariant to reparameterization (a chart change shifts it by the log-Jacobian);
  where the metric is not positive definite the log-determinant is an `evaluation_failed` row, while the minimum
  eigenvalue is reported (negative when indefinite) because that is itself the finding. `derived_metric` reads one
  #64 derived metric (value or time) of one named subject under the typical realisation (`population: typical`,
  eta exactly zero, no noise); a non-`ok` metric status is a failed row. Non-NLL evaluands run held-at-anchor or at a
  materialized point over any box design; profiling, Wilks sets, `gradient_activity` and the radial audit are defined
  for the negative log likelihood and are explicit errors for the others. #66 decision criteria are not evaluands:
  `mantra decision` consumes this substrate (shared Sobol' generator) and keeps decisions out of the model.
* **Coordinates and charts.** An axis names what it scans by a typed `target` (issues #507, #510), never
  by a label: `{"kind": "parameter", "id": "CL"}`; `{"kind": "variance", "effect": "ETA_CL"}`;
  `{"kind": "covariance_factor", "effects": ["ETA_V", "ETA_CL"]}`, the same effect twice for a
  diagonal entry; `{"kind": "mixture_weight", "class": "SLOW"}`. A command-line flag takes `CL`,
  `variance(ETA_CL)`, `factor(ETA_V, ETA_CL)` or `weight(SLOW)`. Every id is the one the model
  declares, and what a coordinate is comes from that declaration: a parameter called `log_CL` and the
  logarithm of a parameter called `CL` are two different targets. A range is `natural`,
  `natural_offset`, `chart` or `chart_offset`, so the scale is always stated; `natural` on a covariance
  entry is accepted only where it maps exactly to one coordinate. An old label is refused with the
  typed form to write instead. Off-diagonal covariance axes are entries of the model's log-Cholesky
  chart and are reported as such, never as covariance/correlation values. The report's labels are
  display text beside the typed coordinates.
* **Anchor.** `model` (the package's declared values) or `fit_report` (`FitResult.model`, passed with
  `--fit-report`; the CLI refuses a mismatch so provenance cannot be mislabeled).
* **Nuisance treatment.** `held_at_anchor`; `profiled` (axis coordinates fixed, all other chart
  coordinates re-optimized by a deterministic quasi-Newton with finite-difference chart gradients,
  single start, optional neighbor warm start); `materialized_point` (every non-scanned chart coordinate is
  held at a caller-stated chart value, each named exactly once -- nothing is filled in from the anchor; each point
  record carries the full coordinates; not supported with `fisher_radial`, which is anchored at the model/fit point).
* **Profile policy.** Warm starts are a performance policy only: final values must agree with cold
  starts within the gradient tolerance (tested). A point that does not meet the gradient tolerance
  is `profile_not_converged` -- kept, flagged, and counted, never dropped. Only a converged optimum seeds
  the next grid point, and a warm start that fails to evaluate is retried once from the anchor with the
  reason recorded in the point's `start_fallback` (#247). On sparse data (`fixtures/one_compartment_oral`)
  the Laplace objective can be unbounded below as variances collapse (log sigma and omega diagonals run to
  -10..-15); such a profile has no minimum and stays `profile_not_converged` rather than being bounded
  silently. `profile.bounds` (opt-in, default none) declares box bounds on nuisance chart coordinates; an
  optimum that sits on one is `profile_at_bound` (counted in `denominators.profile_at_bound`, never
  `evaluated`), because the bound, not the data, then decides the value. The projected gradient decides
  convergence, so a coordinate pinned by its bound does not block it. Bounds cannot make an unidentified
  problem identified: `fixtures/one_compartment_oral` (2 subjects, 3 etas, 11 nuisance coordinates) stays
  `profile_not_converged` at every point even with variance floors, the line search stalling at large
  gradients. Opt-in `profile.extra_starts` (labelled nuisance overrides on top of the anchor) run each start to its own optimum
  beside the primary one; every start's status/value is kept in the point's `starts`, the reported optimum is the lowest
  converged value (ties to the earlier start, so the result is start-order invariant), and converged starts further apart
  than `start_agreement_tolerance` set `multi_start_disagreement` (counted in the denominators, never reconciled). A warm
  primary inherits the neighbor's basin, so a disagreement is most visible at the first point or with `warm_start: false`;
  the optimizer takes an unscaled first step, so where a start lands is not predictable from its label. Multi-start would
  not help an objective unbounded below.
* **Failure accounting.** A failed point is a typed row (`evaluation_failed`, reason) and stays in
  `requested/attempted/successful/failed`. Nothing is imputed.
* **Confidence sets.** `profile_confidence_set` is calibrated by a Wilks chi-square approximation
  (df = number of axes, any df via an incomplete-gamma inversion) and requires `profiled`; on a Sobol' design it reports set membership only (no crossings), and its reference minimum is the anchor value when that is lower than the design's minimum, else the design minimum, labelled `design_minimum_may_exceed_true_minimum`. The reference minimum is
  `min(anchor objective, grid minimum)` and the report says which. One-axis crossings are
  grid-interpolated and `range_ended_before_*_crossing` is set when the range stops first.
* **Point table.** NDJSON, row-major with the last axis fastest, `point_id` stable.

## Stage 2 decisions (implemented)

* **Generator: in-house.** No QMC dependency exists in the workspace and the generator is ~100 lines.
  Joe-Kuo direction numbers for 20 dimensions (more axes are rejected), natural-order indexed
  generation (`point(i)` costs O(log i), no state, nothing skipped) and Owen's nested uniform
  scramble from a keyed SplitMix64 hash. Evidence: digital-net checks and an independent SciPy
  comparison at equal budget (`validation/explore/space_filling.md`). Reversible: swapping in a
  dependency only changes `sobol.rs`.
* **Design.** `scrambled_sobol {log2_points, replicates, seed, max_candidates}`; counts are powers of
  two so the net property holds; replicates are independent scrambles keyed by `(seed, replicate)`;
  `point_id = replicate * 2^m + index`.
* **Scheduling.** Points are independent: each starts from the anchor (no neighbour warm start) and is
  evaluated in parallel, collected by stable id, so results are bitwise thread-count invariant.
  `--threads` is a runtime option, not part of the request.
* **Checkpoint/resume.** `mantra explore --resume points.ndjson` reuses earlier records. The stream
  header must equal this run's (issue #266): a stream from another request, objective (a Laplace stream under
  an adaptive request, another node count or grid factor) or anchor is refused with the differing fields
  named on both sides, and a stream with points but no header is refused because the axis values alone cannot
  say which objective scored a point. The request hash is over the parsed request, so reformatting the file
  is fine and any content change (including adding a summary) is not. Each record is then verified against
  the point the design regenerates (bitwise axis values); any mismatch or duplicate is an error. Failed records are reused too, so a resume never silently retries and
  re-denominates.
* `profile_confidence_set` still requires a tensor grid.

## Stage 3 decisions (implemented)

* **Design.** `saltelli_sobol {log2_points, replicates, seed}`: per replicate one scrambled
  2d-dimensional Sobol' sequence, `A` = first d columns, `B` = last d, and `AB_i` = `A` with column
  i from `B`; `2^m (d + 2)` points per replicate, at most 10 axes. Two separately scrambled d-dimensional
  sequences that reuse a sequence index are *not* independent: that first version biased Ishigami
  `S_1` by +0.10 and is the reason for the joint sequence (the closed-form tests catch it).
* **Measure.** Independent uniform on the chart box. Correlated ensembles are not expressible, so they
  are rejected by construction rather than approximated.
* **Estimators.** Saltelli (2010) first order and Jansen total, replicate mean with the replicate SD as
  the uncertainty. Raw estimates are reported; clipped copies and a `clipped` flag are alongside.
* **Failures.** Objective indices use complete rows only and say so (`rows_complete`/`rows_total`);
  the indicator `1[evaluation failed]` has its own indices over all rows. A selection-conditioned index
  is never presented as an unconditional one.
* **Gradient activity** (`gradient_activity`, `scrambled_sobol` design, any nuisance treatment): `C =
  mean(g g^T)` over the scanned axes with eigenpairs and the DGSM bound on `ST_i`. Gradients are the
  exact implicit-adjoint chart gradient (`population_laplace_nll_implicit_adjoint_gradient_cached`),
  cross-checked against central finite differences in `validation/explore/sensitivity.md`; it rejects
  `population_mixture` plans through the adjoint itself. A point whose gradient fails stays in the
  table with `gradient_failure` and is counted, not dropped. On a profiled surface it is the envelope
  gradient (see "Follow-ups" below).

## Stage 4 decisions (implemented)

* **Design.** `fisher_radial {radii, directions, curve, metric}`: rays from the anchor in directions of unit
  Fisher norm at strictly increasing Fisher radii, both senses. Axes name a coordinate subspace and take no
  range (a range is rejected). `directions` is `coordinate_axes` (`e_i / sqrt(G_ii)`) or `metric_eigenvectors`
  (`u_k / sqrt(lambda_k)`). The center point (radius 0) is evaluated like every other point, so a profiled audit
  has its own profiled `f0`.
* **Objective (issue #252).** A request may declare `marginal_approximation = {kind:
  adaptive_gauss_hermite_continuous, nodes_per_dimension: n}` (default: absent, `LaplaceContinuous`; one node resolves to
  it). The declaration is part of the request, so of its hash. It pairs with `adaptive_gauss_hermite_observed_nll` (the
  finite-`n` marginal, never the Laplace term under another name) and the `observed_adaptive_gauss_hermite_hessian` metric;
  the Laplace-named evaluand and metric under an adaptive declaration, and the reverse, are errors naming both.
  `gradient_activity` then uses the adaptive objective's own exact chart gradient. A fit result that optimized the adaptive
  objective may anchor only a request that declares the same node count. Structured (occasion/period/group) plans reject the
  adaptive request by name. The expected block product and derived metrics do not read the marginal objective and pair
  with either. Evidence: [`validation/explore/agq.md`](../validation/explore/agq.md).
* **Metric.** `expected_block_product` (the fitters' metric, default) or `observed_laplace_hessian` (exact IFT
  Hessian of the objective). `held_at_anchor` restricts it to the axes' sub-block; `profiled` uses the Schur
  complement over the profiled coordinates (the report also carries the plain block). Other metric kinds do not
  qualify and are not offered; `population_mixture` plans are rejected by the metric. A FREM plan has no expected
  blocks: its surfaces, which read no metric, are explored as any plan's, and a radial design declares
  `observed_laplace_hessian` (issue #512).
* **Reading.** `q = 2 (f(x(r)) - f0) / r^2`, `q_even = (f(+r) + f(-r) - 2 f0) / r^2` (slope-free),
  `odd_slope = (f(+r) - f(-r)) / (2r)` and `odd_to_even`. `q = 1` where the metric is the surface's curvature. An anchor
  that is not stationary puts a slope term into `q(+-r)`; `q_even` is the number to compare with 1.
* **Curves.** `chart_ray` (the chart retraction); `natural_ray` (straight in natural scale for `log_positive`
  axes, a typed failure where it leaves the positive domain -- the reparameterization ablation); `geodesic` (RK4
  with Christoffel symbols from central differences of the metric; held-at-anchor only; arc-length drift is
  reported). A point a curve cannot reach is a failed row with its reason and stays in the denominators.
* **Boundary distance** is reported as the first failing radius per ray (chart charts are unbounded, so there is no
  chart-space boundary to measure to); it is a statement about where evaluation or the curve ends.
* **Evidence outcome** (`validation/explore/radial.md`): with the observed Hessian `q_even = 1.0000` at small radius
  on the real fixture, an independent check of the audit; the optimizer metric overstates this fixture's
  curvature 4-35x; the natural-scale ray is far from the metric's quadratic where the log chart is not; the
  geodesic arm loses positive definiteness of both metrics at moderate radius, so it is a research arm.

## Stage 5 decisions (implemented so far)

* **Projections.** `projections {evaluand, bins}` bins any box design's points onto each axis and axis pair and
  reports per-cell counts (points, failed, evaluated) with min and mean objective. Failures are counted, never
  imputed. Under `held_at_anchor` a cell minimum is a projection of a slice, not a profile (the report says so).

* **#66 shares the generator and the scheduling pattern** (decided with the issue owner): `mantra-design`'s
  `scan` strategy gained `scrambled_sobol {log2_points, seed}`, built on `mantra_explore::ScrambledSobol` and
  evaluated with the same stable-index parallel collection. The dependency runs design -> explore; no
  parameter-space type crosses into a decision. Closed-form check: `cargo test -p mantra-design --test optimize`.

## Decision gates still open (stage 5)

* Profile branch policy for multi-start/continuation (preserve every start's status).

## A plan with no random effect, and a supplied objective (issues #410, #329)

* On a plan with no random effect (#389) every marginal approximation is the likelihood of its records, so
  `laplace_continuous_observed_nll` (and the adaptive evaluand) is reported as `FixedEffectsLikelihood`: the
  evaluand's description, the random-effect treatment ("none") and an observed Hessian's description name it, and
  never `LaplaceContinuous` or a conditional mode (#410). The values are unchanged.
* `supplied_objective` is a caller's own objective, named in the evaluand's `supplied` field with whether it is on a
  likelihood scale. Only a caller that builds its own `SurfaceContext` runs it (`explore_surface`; `mantra qsp
  profile`, `docs/qsp.md`); `mantra explore` refuses it. It can be profiled. A `profile_confidence_set` is read
  from it only on a likelihood scale, and the summaries and designs that need a gradient or metric refuse it.
* `supplied_quantity` (#329, slice 4) is a caller's own scalar, such as a QSP protocol output (`mantra qsp sensitivity`,
  `docs/qsp-vpop.md`). It is named in `supplied` with `likelihood_scale: false` and run only through `explore_surface`.
  It is not an objective, so it is never minimized: a profiled nuisance treatment, a `profile_confidence_set`, the
  radial audit and every gradient or metric summary refuse it.

## Morris elementary effects (issue #329, slice 4)

* **Design.** `morris {scheme, trajectories, seed, groups}` over the axes' chart box taken as the unit box, under
  the independent uniform measure of the Sobol' designs: a correlated or weighted measure is not representable.
  It has `trajectories * (factors + 1)` points, at most 20 axes (10 radial).
  * `scheme: trajectory {levels, jump}` is Morris's one-at-a-time path in Campolongo, Cariboni and Saltelli's
    (2007) form. Per trajectory, on its own keyed stream, it draws a base point on the `levels`-level grid, a
    direction per axis and a random order of the factors. Each step moves one factor by `jump / (levels - 1)` from
    the point before it. `jump = levels / 2` for an even `levels` is Morris's own choice; nothing is defaulted.
  * `scheme: radial` (Campolongo, Saltelli and Cariboni 2011) takes the base and auxiliary points as the two halves
    of one scrambled Sobol' point. Each step moves one axis from the base to the auxiliary value.
  * `groups` (trajectory only) is a declared partition of the axes into factors moved together.
* **Summary.** `morris_elementary_effects {evaluand, bootstrap}` gives, per factor:
  * `mu`, `mu_star` (the mean absolute effect) and `sigma` (sample SD);
  * effects per unit of each axis's chart range, the range reported with them;
  * `effects_total`, `effects_evaluated` and `effects_failed`: a failed point fails the effects that read it.

  A group's axes move in their own directions, so its effect has a size and no sign: `mu_star` only. The optional
  bootstrap resamples trajectories.
* **Evidence.** `crates/mantra-explore/tests/morris.rs`:
  * a linear function's effects are its coefficients times the ranges, with `sigma` zero;
  * an inert axis has `mu_star` zero;
  * a trajectory step moves exactly one axis by the jump on the grid;
  * failures are counted;
  * the results do not depend on the threads.

## Follow-ups (implemented)

* `gradient_activity` on a `profiled` surface is the envelope gradient (axis components of the adjoint gradient at each
  point's nuisance optimum); non-converged points are excluded and counted in `points_not_converged`.
* `sobol_indices.bootstrap {resamples, seed, level}` adds percentile intervals (rows resampled within each replicate).
  It treats rows as iid, which is conservative for a randomized quasi-Monte Carlo design; the replicate SD is sharper.
  The first-order estimator is centered at the pooled mean of A and B (shift invariant).
* `profile.extra_starts` multi-start profiling, `materialized_point` nuisance, `metric_*` and `derived_metric` evaluands
  are described above. Evidence: `validation/explore/` (`confounded.md`, `failures.md`, `two_axis.md`,
  `profile_oracle.md`, `evaluands.md`, `followups.md`; on demand: `coverage.md` via `just explore-coverage`).

## Occasion, period and group models (implemented)

`mantra explore` evaluates a model with an occasion/period, group or group+occasion random-effect structure through
the same field that structure's own fit and uncertainty code use (`OccasionMetricField`, `GroupMetricField`,
`GroupOccasionMetricField`, `GroupChainMetricField`), never through the subject-level evaluator and never through a
second objective written for exploration. A plan with only `iov_lumped` groups is a subject-level plan and is
unchanged.

* **Objective.** `laplace_continuous_observed_nll` is that structure's own Laplace objective: the joint
  `[eta; occasion kappa; period kappa]` Laplace for an occasion model, the group-hub Laplace over each group's
  `[group effect; member latents]` for group models, re-solved at every point. The report's `random_effect_treatment`
  names which one.
* **Coordinates and charts.** The axis labels are the structure's natural parameter names (`CL`, `omega_variance[..]`,
  `pi_variance[..]`, `sigma_group_variance[..]`, the residual parameters), but a coordinate is the chart value, not the
  natural value: `CL` is log-positive, a variance is its log-Cholesky coordinate. Each axis's `chart` field is read from the
  structure's parameter descriptors (the field refuses to report if they cannot be paired one to one with the
  coordinates), and the anchor's `natural_values` carry the natural-scale values beside the chart ones.
* **Evaluands.** The negative log likelihood (held, materialized or profiled, grids and Sobol' designs) and the spectral
  functionals of the structure's `expected_block_product` metric (expected block product with variance-component cross
  terms, dense across Omega, the occasion/period/group covariances and the residual). A multi-tier group chain combined
  with an occasion block is an explicit error.
* **Not available for these structures, and rejected rather than substituted:** `observed_laplace_hessian` (the
  observed-Hessian metric exists for the subject-level structure only), and therefore `gradient_activity` (it needs the
  adjoint chart gradient, built for the subject-level structure only) and the radial audit under the observed metric.
  `derived_metric` evaluates through #64, which states its own structure limits.

## Local parametric sensitivity (implemented)

`mantra explore-sensitivity MODEL EVENTS REQUEST` (`mantra.local-sensitivity-request/v1alpha1`) is the PMx-style
companion to the global indices: derivatives of an endpoint at one point, with the definition stated rather than assumed.

* **Required, never defaulted.** `definition` (`absolute` `d y/d c`; `relative` `(d y/d c)/y`, which on the log chart
  is the elasticity `d ln y/d ln theta`; `scaled` `(d y/d c) s` with a caller-declared spread per parameter), `chart`
  (`model_chart`, each parameter's domain coordinate named by `coordinate_labels`, or `natural`) and the realisation
  (the output-trace `context`: typical, explicit latents, or fitted conditional modes).
* **Longitudinal endpoints** (`target.kind = trajectory`). The schedule is an output-trace schedule, so the curve may
  be read at record times, at arbitrary times that are not events, or both (`union`). Each point is the residual-free
  endpoint prediction with its exact first-order forward derivative: `output_trace::compute_output_trace_sensitivities`
  reads a runtime-only `AnalysisProbe` through the same first-order kernel pass `simulate_subject_with_sensitivities`
  uses (the probe sink of every kernel's sensitivity method; `generic_ode` reads it from the first-order solve), so it
  is never a second sensitivity implementation. Occasion, period, group and `iov_lumped` models are answered by the
  occasion-aware, group-aware and masked-eta passes at the context's own latent values; the report carries the occasion
  group in force and one `latent_sensitivities` entry per occasion / period / group effect (model coordinate, no chart,
  the request's definition). See `docs/output-traces.md`.
* **Point metrics** (`target.kind = derived_metrics`). #64 metrics carry no parameter gradient, so each entry is a
  central finite difference in the model chart with a required `finite_difference_step` and a step-doubling error
  estimate; only `population: typical` is defined.
* **Typed, counted.** A failed row, a relative sensitivity at `y = 0`, a vanishing chart derivative, or a missing scale
  is a typed entry (`null` plus a reason or a `failed` row) counted in `denominators`; none becomes zero.

Evidence: `validation/explore/local_sensitivity.md` (closed forms, independent finite differences of `mantra outputs`
and of the closed forms, figures), `cargo test -p mantra-explore --test local_sensitivity`,
`cargo test -p mantra-engine --test output_trace`.

An eFAST comparator (validation only, `validation/scripts/explore_efast.py`) sits beside the Sobol'/LHS/Monte Carlo rows
of the closed-form calibration in `sensitivity.md`; it is not a production design (a failed evaluation cannot stay a typed
row on a periodic search curve, and its truncation bias floors the error).

## Directional profile (implemented, issue #47)

A coordinate profile fixes one chart coordinate and re-optimizes the rest. The weak eigendirection of
an information matrix is generally a combination of coordinates, so `mantra-explore` also profiles
along a declared **direction** `u` of the chart: `t = u . (x - x0)` is fixed and every other degree
of freedom (the Euclidean orthogonal complement of `u` in the model's chart coordinates) is
re-optimized with the same nuisance optimizer, warm starts and convergence labels as a coordinate
profile. It is a change of basis of the surface, not a second optimizer: the existing grid/profile
driver runs unmodified on the rotated frame `[u, q_1, ..., q_{n-1}]`. The profile does not depend on
the choice of the complement's basis, because the constraint set does not.

* **Entry points.** `run_directional_profile` (a model, a population, a `DirectionalProfileRequest`)
  and `directional_profile_on` (any `SurfaceContext`, used by the analytic oracles). The request
  names the direction by chart-coordinate label (normalized to unit Euclidean chart norm and echoed),
  `half_range`, and `points_per_side` (the grid has `2 * points_per_side + 1` points, `t = 0` exactly).
* **The curvature of a profile is a Schur complement.** For `f = 1/2 x^T H x`, the profile along `u`
  is `t^2 / (2 u^T H^-1 u)`, not the straight slice `t^2 u^T H u / 2`. They agree when `u` is an
  eigenvector of the *full* Hessian, and only then. The tests use non-eigenvector directions and a
  cubic term in `t` (which the profile carries through unchanged) so that a profile that held the
  complement at the anchor fails them.
* **Explicit rejections, never approximations.** Chart-coordinate `bounds` and `extra_starts` name
  model coordinates a rotated frame has no counterpart for, so a directional request with either is
  an error. A failed point stays in the denominators with its `failure`.
* **Geometry reports.** `mantra geometry` composes it: a request with `profile_probes` profiles each
  weak eigendirection the report selects, at the same chart radius as the straight probe, and
  attaches `profile_probes` to the report (`mantra_api::geometry_probes`). `mantra-geometry` cannot
  call it itself (explore depends on geometry through `mantra-fit`), so plain `analyze_geometry`
  refuses a request that asks for profile probes. Evidence: `validation/weak_direction_probes/`.

## Grid differentials (issue #363)

* `grid_differential` (`tensor_grid` design, a negative log likelihood evaluand) keeps the same exact chart
  gradient `gradient_activity` reads at every point of the grid, restricted to the scanned axes, and forms no
  statistic from it: each point's `axis_gradient` is in the point table, and the summary says what the gradient
  is and counts the points with one, the points whose gradient failed (each keeps `gradient_failure`), the
  points whose evaluation failed and, on a profiled surface, the points whose profile did not converge (kept:
  their gradient is not the profile's, and a plot marks them unqualified).
* It is the one summary a frame axis takes: each point's gradient is read at its own frame value, and the
  frame coordinate's component is not kept. Without the summary no gradient is computed and the point table
  is byte-identical.
* `mantra plot vectors --from gradients` reads it as `gradient_activity`'s, and `mantra plot slice --vectors`
  draws it over the grid's own tiles or contour view, each arrow joined to its grid point by point id
  (`docs/plotting.md`).


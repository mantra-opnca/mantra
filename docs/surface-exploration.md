# Surface exploration (issue #65)

`mantra explore MODEL EVENTS REQUEST [--fit-report FIT] [--bundle DIR]` maps a *named* surface over a
declared region of parameter space. It is not an optimizer, a posterior sampler or a
structural-identifiability proof. Model, events, request and runtime policy are separate artifacts;
the request changes neither the model hash nor the fitted-data objective.

Artifacts: `mantra.surface-exploration-request/v1alpha1`, `mantra.surface-exploration-report/v1alpha1`
and an NDJSON point table (`mantra.surface-exploration-point/v1alpha1` rows) that is a separately
hashed bundle artifact; the report carries only its row count and SHA-256.

## Stage 1 decisions (implemented)

* **Evaluand taxonomy.** `evaluands[].kind` is a closed enum. Stage 1 has one:
  `laplace_continuous_observed_nll` -- the observed-data `LaplaceContinuous` population negative log
  likelihood with each subject's conditional modes re-solved at every point (no anchor modes are
  reused). Information functionals, predictions/#64 metrics, geometry quantities and #66 criteria
  are deferred and are *rejected*, not approximated. The report never emits a bare `value`.
* **Coordinates and charts.** An axis names a label from the model's own chart-coordinate order
  (`log_CL`, `omega_log_cholesky_1_0`, ...; the report echoes the full list). Ranges are declared in
  chart coordinates, either absolute or as an offset from the anchor. Covariance axes are entries of
  the model's log-Cholesky chart and are reported as such, never as covariance/correlation values.
* **Anchor.** `model` (the package's declared values) or `fit_report` (`FitResult.model`, passed with
  `--fit-report`; the CLI refuses a mismatch so provenance cannot be mislabeled).
* **Nuisance treatment.** `held_at_anchor`; `profiled` (axis coordinates fixed, all other chart
  coordinates re-optimized by a deterministic quasi-Newton with finite-difference chart gradients,
  single start, optional neighbor warm start). `materialized_point` is not yet implemented.
* **Profile policy.** Warm starts are a performance policy only: final values must agree with cold
  starts within the gradient tolerance (tested). A point that does not meet the gradient tolerance
  is `profile_not_converged` -- kept, flagged, and counted, never dropped.
* **Failure accounting.** A failed point is a typed row (`evaluation_failed`, reason) and stays in
  `requested/attempted/successful/failed`. Nothing is imputed.
* **Confidence sets.** `profile_confidence_set` is calibrated by a Wilks chi-square approximation
  (df = number of axes; df 1 and 2 implemented) and requires `profiled`. The reference minimum is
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
* **Checkpoint/resume.** `mantra explore --resume points.ndjson` reuses earlier records after
  verifying each against the point the design regenerates (bitwise axis values); any mismatch or
  duplicate is an error. Failed records are reused too, so a resume never silently retries and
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
* **Gradient activity** (`gradient_activity`, `scrambled_sobol` design, `held_at_anchor`): `C =
  mean(g g^T)` over the scanned axes with eigenpairs and the DGSM bound on `ST_i`. Gradients are the
  exact implicit-adjoint chart gradient (`population_laplace_nll_implicit_adjoint_gradient_cached`),
  cross-checked against central finite differences in `validation/explore/sensitivity.md`; it rejects
  `population_mixture` plans through the adjoint itself. A point whose gradient fails stays in the
  table with `gradient_failure` and is counted, not dropped. A profiled surface is rejected: its
  gradient is an envelope quantity that is not computed.

## Decision gates still open (stages 4-5)

* Profile branch policy for multi-start/continuation (preserve every start's status).
* Geodesic arm of the Fisher-radial audit and which metric kinds qualify.
* Whether #66 consumes a shared indexed-point scheduler (none exists in `mantra-design` today).

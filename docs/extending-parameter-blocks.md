# Adding a parameter block or a latent structure

A *parameter block* is a contiguous group of free coordinates in a fit's chart: the fixed
effects, a covariance block in its log-Cholesky chart, the residual parameters, the mixture
weights. A *latent structure* is a random-effect arrangement with its own Laplace closure: subject
effects only, occasions, a group hub, a group chain. This page says what each needs in
`crates/mantra-fit/src/` (issue #231).

## Parameter blocks

`coordinates.rs` owns the order of blocks. `ParameterBlockKind` names them; a `CoordinateLayout`
holds two orders over the same blocks:

- the **chart order** the optimizers step in — `[fixed; omega; pi; rho; sigma_group; residual;
  weights]` for the joint layout;
- the **theta order** the Laplace closures differentiate in — `[fixed; residual; omega; pi; rho;
  sigma_group]`, with the mixture weights outside it.

Nothing else may compute a block offset. `layout.range(kind)` and `layout.theta_range(kind)` give
the ranges; `theta_vector_in_chart_order` and `theta_matrix_in_chart_order` permute a closure's
gradient and Hessian; `JointCoordinates` carries values with their layout.

To add a block:

1. Add the `ParameterBlockKind` variant and place it in `JOINT_CHART_ORDER` and, if the closure
   differentiates with respect to it, `JOINT_THETA_ORDER`. `CoordinateLayout::joint` rejects an
   unknown or duplicated block, and the norm and inner product cover every registered block.
2. Read and write it in `chart.rs` (`read_coordinates`, `apply_coordinates`), in its declared
   chart. A held coordinate is left out of the chart and stays at its declared value.
3. Give it a metric block in `metric_blocks.rs` if a Fisher-type optimizer preconditions it, and
   place it with `metric_assembly::place_blocks` in the same order as the chart. A block with no
   closed-form expected information says which estimator it uses instead, in the metric
   description (`finalize.rs`). Say what one unit of each of its coordinates is
   (`chart_units.rs`, a `ChartBlock`): one for a logged or logit coordinate, the scale it is
   measured in for one that carries units (a strict-lower Cholesky entry is in its row effect's
   standard deviation), and no unit at all for a raw real number, whose ridge is then relative to
   its own entry and whose exactly-zero information is an error by name. The metric ridge and the
   uninformed-coordinate rule are applied in those units, so a fit does not depend on how the
   block's quantities were written (issue #278).
4. Give it natural-scale descriptors and a Jacobian in the metric field that reports it
   (`geometric_uncertainty*.rs`), so uncertainty is reported on the scale the model declares.

The descent optimizers assert that the occasion, period and group blocks are empty; an optimizer
that cannot step a block must reject the plan by name (`catalog::validate_plan_structure`), not
skip the block.

## Latent structures

A structure with its own closure has four parts. Each has one shared implementation behind it.
There is one fit for every structure (issue #185, `mantra_fit::any_fit`): `mantra fit` reads the
plan's structure and runs that structure's fitter, so a new structure joins that dispatch rather
than adding a command.

| Part | Supply | Shared |
|---|---|---|
| Fit | a `LatentClosure` (evaluate, record modes, objective, model at a point, its derivatives in chart order with the log-determinant gradient separate, its chart units and its expected-information metric), or a full `TrustRegionProblem` and `StructuredLineSearchProblem` when it has its own metric | `trust_region::run_trust_region`, `structured_line_search` (the line-search optimizers, issue #314), `LatentClosureProblem`, `global_search::structured` (the population searches) |
| Metric field | coordinates, the metric at a point, the connection, the objective at a point, the parameter point (natural values and Jacobian), descriptors, provenance | `impl_metric_field_adapter!`, `impl_descriptor_view!` |
| Uncertainty report | the request, report, qualification and provenance types with their own schema ids; request validation; structure guards; the fit qualification | `uncertainty_pipeline`: `compile_unheld_fit`, `escalate_ridge`, `run_uncertainty`, `square_summaries`, `matrix_summaries`, the provenance strings |
| Dispatch | a `LatentStructure` variant and its classification (`mantra_engine::latent_structure`, which refuses by name a combination no fitter fits); a variant of `AnyFitConfig` with its request checks in `AnyFitConfig::resolve`, of `AnyFitResult` (serialized as the fitter's own result plus the `latent_structure` tag) and of `AnyUncertaintyRequest`; the structure in the `OptimizerSpec::latent_structures` of `rtr` and of every optimizer shown to reach `rtr`'s optimum on it (issue #314; `tests/structured_optimizers.rs`, `tests/global_search_structured.rs`); the structure's artifacts in the `fit` bundle | `mantra fit` and `mantra uncertainty --fit-result`, which route by the plan's structure and the result's tag; a project comparison, which reads a fit by its tag |

The report types are deliberately not merged: each structure's descriptor kinds, fit
qualification and provenance are different serialized contracts. What is shared is the
computation between the metric and the report.

Rules that hold for every structure:

- A report states which metric it inverted, in which chart, and how its draws were constructed;
  the provenance strings come from the pipeline so the label cannot drift from the construction.
- A failed draw stays in the counts; a subject or group that failed stays in the fit
  qualification.
- The metric is factored first with no ridge, and its spectrum before any ridge is reported
  (`metric_spectrum`, `crate::metric_spectrum`, issue #106): eigenvalues in chart units, inertia
  at the null cutoff, condition, the ridge that made it factor (`effective_relative_ridge`) and its
  outcome. A covariance read from a ridged metric, or from one that factors but is numerically
  rank-deficient, is reported and is not qualified (`validation/uncertainty_failure`).
- A new structure gets a case group in `examples/fit_characterization.rs` (fit, and uncertainty
  with affine and connection-aware draws), and recovery evidence with a naive control before it
  is described as supported.

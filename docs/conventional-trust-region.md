# The conventional trust region: a declared step for `rtr` (issue #413)

```json
"trust_region_step": {
  "kind": "conventional",
  "bounds": [{ "target": {"kind": "parameter", "id": "KON"}, "range": { "chart": [-18.42, 18.42] } }],
  "scales": [{ "target": {"kind": "parameter", "id": "EMAX"}, "scale": 10.0 }]
}
```

`rtr` takes the Riemannian trust-region step: the truncated conjugate-gradient solve of the
trust-region subproblem in the fit's own metric. That step is unchanged, and it stays the default.
`trust_region_step` is an analysis request that replaces that step, for one fit, with the
conventional interior trust region of Coleman and Li (1994, 1996), over a declared box of the chart
coordinates. The rules are those of fides 0.8.2 (Fröhlich and Sorger 2022). The default,
`riemannian`, serializes to nothing, so every existing request, fingerprint and result keeps its
bytes.

It exists because of one finding. A boxed QSP calibration is fitted from unknown starts only with
Coleman and Li's treatment of the box (#413, from the Fujita benchmark of #329):

- the scaling by distance to the side;
- the model's augmentation;
- the two-dimensional subspace;
- the alternatives tried when a step meets a side.

Removing any one of them stalled fides between 516 and 5050, against an optimum of 380.4. Plain
trust regions stalled at 3200 to 8700 with or without a box, MANTRA's Riemannian one included.

## Where it is read

- **`mantra fit`** with `--optimizer rtr` (the default): `--trust-region-step conventional` and
  `--trust-region-bounds FILE`, a document holding the `bounds` and `scales` above (absent, every
  coordinate is unbounded). A stage request or a fit pipeline's stage carries it in its
  `FitConfig`. The population fitters' trust region (`trust_region.rs`) takes it on every structure
  `rtr` fits: single-level, occasion, group, group chain and group with occasions. Each resolves
  the box against its plan's chart (the chart a population search boxes,
  `global_search/structured.rs`) at the start and carries it to the coordinates the fitter steps,
  whose order puts Omega before the residual parameters; a point that is not that chart's
  coordinates is refused by name. The result's optimizer names it, `<optimizer>[trust_region=
  conventional]`, after any structure suffix (`rtr[group][trust_region=conventional]`); the
  single-level `rtr` names itself `riemannian_trust_region_product_manifold`, which keeps its name.
- **`mantra qsp fit`** (`docs/qsp.md`): the calibration request's `trust_region_step`, for
  `WeightedResidualCost`'s own trust region (`rtr_core`), its local fit and a population search's
  polishes alike, and for `DeterministicMechanisticLikelihood` through `mantra fit`'s path above.
  The header's optimizer names it: `rtr[trust_region=conventional]`, or
  `multistart[trust_region=conventional]` and the like for a search.
- **A population search** (`multistart`, `cma-es`, `gage`) takes the step only to hand it to an
  `rtr` polish, under `mantra fit` and `mantra qsp fit` alike; a search with no polish or another
  polish refuses it before any candidate is scored. The box is the search's: an `offset` side is
  read from the searched package's value, as the search's own box is, so every polish reads the
  same box from wherever the search started it (`anchored_at` writes each offset side absolute
  before the polishes run). Only each polish's own start must lie inside it, never the package's
  point.
- **Refused by name.** Every optimizer other than `rtr`, a line-search polish included; a fit whose
  Hessian is a matrix-free action too expensive to form whole (`rtr`'s `apply_is_expensive`); the
  experimental intrinsic-Hessian fit (`fit_rtr_intrinsic_experimental`), whose step carries a
  connection term; a segmented occasion-level plan; a population mixture's fitted class weights,
  stepped on their own chart, which has no box (fixed weights add no coordinate and are taken). `rtr_core`'s internal callers that expose no optimizer choice keep the Riemannian step:
  design, the causal-ER nuisance models, aggregation, PostRe and the EM surrogate.

The Hessian the step reads is the trust region's own model Hessian, formed whole from its action
on the unit vectors and symmetrized. Everything else is shared with the Riemannian step: the
evaluation, the fresh re-evaluation and its adoption (#34), the plateau and noise-floor stops, the
conditional-Hessian audit, the two-start closing and the trace.

## A coordinate the box holds

Where an estimate ends within `1e-3` of its unit from a declared side
(`AT_DECLARED_BOUND_WITHIN`; the step-back keeps every iterate strictly inside, so a held
coordinate approaches its side geometrically), the fit names it:

```text
estimate_at_declared_bound: CL (log scale) = 1.414 is within 0.001 of its units (1) of its declared upper
side 1.414...; the conventional trust region's box holds it there, not the data, and its
uncertainty is not qualified (issue #413)
```

On a population fit the line is a boundary diagnostic, so its uncertainty report is not qualified;
the estimate is kept, as #323 keeps a fit. On `WeightedResidualCost` it is listed in the result's
`declared_bounds`, and the covariance its weights would support is `unavailable`, naming it.

## The box and the units

The box is the population search's `CoordinateBox`, resolved against the fit's chart by the same
resolver (`mantra-fit`'s `chart_box.rs`). That gives:

- the same typed targets (`mantra explore`'s);
- `natural`, `natural_offset`, `chart` or `chart_offset` ranges, each side of which may be left out;
- the same unit rules: a logged coordinate has unit one, a strict-lower log-Cholesky entry its row
  effect's prior SD, and a `real`-domain coordinate on the identity chart none of its own.

A coordinate not named in `bounds` is unbounded. Each coordinate is divided by its unit before the
step, so the radius is Euclidean in chart units (#278). An unbounded `real`-domain coordinate needs
its unit from `scales`.

Refused by name, before any evaluation:

- a target the plan has no coordinate for, listing what it has, and an old coordinate label;
- a coordinate named twice;
- a side that is not finite, or a box with no interior;
- a scale on a coordinate with a unit of its own (`unitless_real_coordinate` for a `real`
  coordinate with none);
- a start that is not strictly inside the box (`start_outside_box`), checked by each fit at the
  point it starts from (`StepGeometry::require_start_inside`), not where the box is resolved: a
  search's polish starts where the search put it. A start is never clipped.

## The step

At the iterate `x`, with gradient `g` and Hessian model `H`, all in unit-scaled chart coordinates,
and radius `Delta`:

1. **Affine scaling** (Coleman and Li 1994, Definition 2, as fides cites it). Each coordinate has a distance `v_i` to the
   side its gradient points toward: the upper side where `g_i < 0`, else the lower. With `dv_i = 1`
   where that side is declared, `v_i = x_i - side`. Where it is not, `v_i = sign(g_i)` and
   `dv_i = 0`. Then `D = diag(sqrt|v|)`.
2. **The augmented model** `m(s) = sg' s + s' Hhat s / 2` in the scaled step `s`, with
   `sg = D g` and `Hhat = D H D + diag(|g| dv)`. The augmentation is what stops a coordinate
   creeping toward its side when the gradient pushes it there.
3. **A two-dimensional subspace, solved exactly.**
   - Where `Hhat` is positive definite: the Newton direction alone if it lies inside the radius,
     else the Newton direction and `sg`.
   - Where it is not: its most negative eigenvector and `D sign(sg)`.
   - The subproblem in that span is solved by eigendecomposition and bisection
     (`mantra_model::eigen`), the hard case completed along the lowest eigenvector.
4. **The step-back.** The chart step `D s` is cut at `theta` of the distance to the first side it
   meets, with `theta = max(0.95, 1 - |v g|_inf)`.
5. **The alternatives.** Where the step was cut, two more proposals are formed:
   - the scaled gradient step;
   - a chain of truncated re-solves: each blocking coordinate is fixed at its breakpoint, its row of
     the subspace zeroed, the rest made orthonormal again, until the basis is empty or a step goes
     uncut.

   The proposal with the lowest model value is taken, the first on a tie. The trace's `subproblem`
   names it: `subspace`, `gradient` or `truncated`.

**Acceptance and radius** (constants in `conventional_trust_region.rs`):

- A trial is accepted where `rho > 0`, with `rho = (actual - aug) / predicted` and
  `aug = s' diag(|g| dv) s / 2`.
- The radius shrinks to `min(Delta / 4, |s| / 4)` where `rho <= 0.25` or the trial failed.
- It doubles, up to the maximum radius, where `rho >= 0.75` and the proposal reached the radius
  (`|s| >= 0.9 Delta` before the step-back).
- It stays put otherwise.
- There is no reset schedule. The fit stops where the radius falls below the minimum.

The evaluation, the value-only screening of a trial, the plateau test and the trace are shared with
the Riemannian step. Only the step, the acceptance, the radius and the gradient measure differ.

**What the gradient stop reads.** The Riemannian step's test is the metric gradient norm
`sqrt(g' G^-1 g)`. The conventional step's is the same norm under the box's scaling,
`sqrt(sg' M^-1 sg)` with `M = D G D + diag(|g| dv)` (`scaled_metric_gradient_norm`):

- Where nothing is bounded it is the Riemannian number, whatever the units.
- At a first-order optimum on the box it vanishes, because a coordinate pushed out of its side is
  weighted by its distance to it. The Riemannian norm does not vanish there.

A declared `predicted_decrease_tolerance` keeps its meaning where no side binds.

**At a side.** The iterate stays strictly inside in exact arithmetic. In floating point the last
step to an optimum on a side can round onto it. There `D = 0` in that coordinate, so no later step
moves it outward and the box stays closed.

## Determinism

The step is a pure function of the iterate, its derivatives, the box and the radius. A fit under it
is the same bytes at any thread count (`crates/mantra-qsp/tests/wrc.rs`, 1, 2 and 8 threads).

## Evidence

- Unit tests (`crates/mantra-fit/src/tests/conventional_trust_region.rs`), each failing under a
  plausible wrong implementation:
  - the step without a box is the exact Euclidean trust-region step;
  - a unit moves nothing;
  - a bound scales the model and the step-back stops short of it;
  - a step that meets the box is compared with the truncated re-solve;
  - fides's radius and acceptance rules;
  - the stop measure;
  - every step stays strictly inside the box.

  Dropping the augmentation fails two of them, and dropping the alternatives fails one.
- `validation/conventional_trust_region/oracle.py`: an independent NumPy implementation (LAPACK
  where MANTRA uses its Jacobi eigensolver) replays every iteration of
  `crates/mantra-fit/examples/conventional_trust_region_trace.rs`. Those are Rosenbrock in a box
  that cuts off its optimum, and a nonnegative least squares with unequal units. For each iteration
  it compares the trial point, the step's length, the proposal, the ratio, the decision, the next
  radius and the stop measure. Both fits end at the known constrained optimum. The worst relative
  difference is `1.4e-14` (`2e-12` on a ratio).
- QSP (`crates/mantra-qsp/tests/wrc.rs`):
  - the option fits the demonstrator's cost to the Riemannian optimum where no side binds;
  - a side that cuts off the optimum holds the fit just inside it, named
    `estimate_at_declared_bound` with no covariance;
  - a line-search optimizer, and a start outside the box, are refused by name;
  - a multistart polishes under a box that holds every start but not the package's point
    (`crates/mantra-qsp/tests/search.rs`); the Fujita study's local multistart stopped on this
    before the check moved to each fit's start.
- Population fits (`crates/mantra-fit/tests/conventional_trust_region_fit.rs`):
  - under a box ten units wide the step reaches `rtr`'s own optimum within `1e-4` on the
    single-level fixture and on each structure's cohort (occasion, group, group with occasions,
    group chain), and names no coordinate at a side;
  - a side halfway from the start to the logged parameter the fit moves furthest holds that
    coordinate within `1e-3` of the side, converged on the scaled gradient, and names it alone;
  - the fit is the same bytes at 1, 2 and 8 threads;
  - `lbfgs`, a start outside the box and a mixture's fitted class weights are refused by name,
    and a mixture with fixed weights is fitted.
  - a multistart hands the step to its `rtr` polishes under an `offset` box read at the searched
    package, which holds every start but not the package's point: each polish runs under the step
    and ends inside that box. Read at each polish's own start, the box would refuse every polish.
    A `lbfgs` polish is refused before any candidate is scored.
- `mantra fit` (`crates/mantra-cli/tests/conventional_trust_region_cli.rs`): the box reaches the
  fit, a binding side is named, and a box without the step, the step under `lbfgs` and a malformed
  box are refused.
- The Fujita benchmark, start 29 of the recorded multistart, box `±ln(1e8)` on every estimated
  coordinate, `rtol 1e-8` / `atol 1e-12`, `bdf` (a scratch check, not a recorded study):

  | first-order solve | cost | stop | iterations | gradient solves over the step budget |
  |---|---|---|---|---|
  | `bdf`, sensitivities in its step control (the default) | 436.1 | radius collapsed | 389 | 18 |
  | `esdirk34`, sensitivities in its step control | 511.3 | radius collapsed | 378 | 26 |
  | `bdf`, `sensitivity_error_control = excluded` | 380.41 | converged | 600 | 0 |
  | fides 0.8.2 GN (diffrax `Kvaerno5`, forward mode through the solve) | 380.41 | `ftol` | 756 | |

  The step reached fides's optimum only once the gradient was computed as fides computes it: on
  the state's own steps (`GenericOdeTolerances::sensitivity_error_control`, issue #414,
  `docs/architecture.md`). With the sensitivities in the step-size control, a gradient solve at a
  point whose cost solved fine ran out of the step budget, the trial was refused and the radius
  was driven to collapse. `rodas4` and `rodas4_jet`, which already test the state alone, could not
  start: their minimum step underflowed at `t = 0`.
- Cost and scaling (AGENTS.md's optimizer rule), each a row `rtr-conventional-trust-region` beside
  `rtr`:
  - `validation/optimizer_scaling/` (section 5b): four iterations on each of the four dimension
    tiers (`D = 5` to `13`), a box of three chart units either side of the start, with its peak
    heap;
  - `validation/parallel/` and `validation/large_scale/`: one iteration of the 300-subject cohort
    in a box of one chart unit, on one thread and on fourteen, bitwise identical, with its serial
    time held to a bound like every other row's (`verify_parallel_scaling.py`).
- From unknown starts (scratch, issue #413's comments): on Fujita, a multistart polishing every
  start under the step reached the published optimum about as rarely as fides from the same
  starts (2 of 100 against 3 of the 58 the scratch objective could evaluate).

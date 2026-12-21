# PDE slice 1 handoff (issue #22): 1D reaction-diffusion spatial fields

Built in the worktree branch of the PDE agent. The user doc is `docs/differential-pde.md`; the
example package and records are `validation/differential_classes/slices/pde/tissue.*.json`. Files
this agent may not edit are drafted below for the coordinator to place.

## Drafted paragraph for `docs/model-ir.md` (new section "Spatial fields", after "Networks")

> ### Spatial fields (issue #22, PDE slice 1)
>
> `scientific_model.spatial_fields` declares at most one 1D reaction-diffusion field
> (`docs/differential-pde.md`); omitted when empty, so a package without one keeps its bytes and
> semantic hash. A field has an `id` (the component its endpoints name and the state its reaction
> reads), a `unit`, a `domain` (`dimension: 1`, `geometry: planar`, `extent: fixed {length}`, a
> domain `unit` and an optional `coordinate` the reaction reads as an individual parameter), a
> `mesh` (`uniform_cell_centred {cells}`, 2 to 512 cells), a `diffusivity` expression of
> parameters, effects and covariates, an optional `reaction` of the field, time, the coordinate and
> parameters, an `initial` profile (`uniform` or `polynomial` in `x / L`, cell-averaged exactly), a
> `zero_flux`, `dirichlet {value}` or `robin {transfer, exterior}` condition at each end, and a
> `sensors` table (`output`, an optional `selector` record value, sensors with a code and a `point
> {x}` or `region {from, to}` inside the domain). The mesh and the sensor positions are part of the
> law and of the hash; the domain length is never estimable. Compilation lowers the field first,
> to the model's one `generic_ode` on cell-centred finite volumes (states `__field::<id>::NNNN`,
> typed constants `__field::<id>::dx` and `__field::<id>::x::NNNN`, one output port per sensor),
> so every downstream path runs the lowered ODE; the plan keeps the authored package and lowers it
> again on every recompile. Every endpoint that observes the table's output is one endpoint with
> one residual law: the plan's `spatial_fields` table maps a record's selector code to its sensor
> port, and a record with no code or an undeclared code is refused by name. Refused by name:
> dimension other than 1; cylindrical and spherical geometry; a moving domain; a `faces` mesh;
> advection; a diffusivity reading the field, time or position; a reaction reading another state;
> a `record_coordinate` sensor; a sensor outside the domain; a dose into the field; model events;
> a time-to-event endpoint on the field; a second field or a field beside a component; a field in
> a composition child; a field in a v1alpha3/v1alpha4 package; and, at a read with no record (a
> window integral, the checkpointed adjoint, structural identifiability, the factored dynamics), a
> sensor-table endpoint.

## Drafted paragraph for `docs/agent-context/capabilities.md`

> **Spatial fields (issue #22, PDE slice 1; `docs/differential-pde.md`).** A package may declare
> one 1D reaction-diffusion field with a declared mesh and a sensor table; compilation lowers it
> to cell-centred finite volumes in a `generic_ode`, so every objective and stage runs on it
> unchanged (a linear field runs on the matrix exponential). The mesh is part of the package, and
> the spatial error it leaves is reported, never controlled: `mantra spatial-refinement` solves
> the typical subject at N, 2N and 4N cells and reports per record the bound
> `|u_N - u_4N| * 16/15`, the observed order and the ratio of the bound to the record's residual
> SD against a declared fraction (default 0.1). It never changes the package. Second order in
> space is verified against the Fourier series, a manufactured Michaelis-Menten solution and the
> Robin steady state (`mantra_reference::pde`); conservation to rounding under zero flux. The
> checkpointed adjoint, model events, doses into the field and every path that reads an endpoint
> without a record refuse a field by name.

## Drafted paragraph for `docs/agent-context/grammar-boundary.md`

> - **Spatial fields** (#22 slice 1, `docs/differential-pde.md`): `scientific_model.spatial_fields`
>   (one field, omitted when empty). Lowered first in compilation to a `generic_ode` on the
>   declared mesh; never alongside another component. The sensor table makes K positions one
>   endpoint and one residual law; records select by a declared `record_value` code, refused by
>   name when missing or undeclared. Readers with no record refuse a sensor endpoint
>   (`ode::readout_unsupported`). Authoring: `add_spatial_field`/`remove_spatial_field`
>   operations; `review::references::Section::SpatialFields`; rename classes field id as a
>   component (and the reaction's `state(<id>)` leaf with it, so a rename moves both), the table
>   output as an output and the coordinate as an individual. The model map draws the cells as
>   states and each sensor port as a readout the endpoint observes; status counts a field as the
>   model's component.

## The one CLAUDE.md line (under "The grammar boundary", "Other grammar features")

> 1D reaction-diffusion spatial fields (#22, `docs/differential-pde.md`, `mantra spatial-refinement`),

## Method credits (status `pending`: no source read in this session)

`crates/mantra-cli/tests/attribution.rs` FAILS until `spatial-refinement` is a method's surface:
add these to `docs/references/methods.json` `methods` (shape of the existing entries):

```json
{
  "method": "spatial-field-finite-volume",
  "name": "SpatialFieldCellCentredFiniteVolume",
  "title": "1D reaction-diffusion by cell-centred finite volumes (method of lines)",
  "surfaces": [{"command": "inspect-model"}],
  "doc": "docs/differential-pde.md",
  "variant": "A declared 1D field on a uniform cell-centred mesh: two-point diffusive fluxes, midpoint reaction, Dirichlet held half a cell out, Robin face value eliminated; second order in space; lowered to a generic_ode and integrated by the plan's solver.",
  "credits": [
    {"key": "leveque2002", "role": "method", "claim": "Cell-centred finite-volume discretization of conservation laws with flux differences over cells.", "locator": "pending: section to be located", "status": "pending", "pending_reason": "not read in this session"},
    {"key": "schiesser1991", "role": "method", "claim": "The numerical method of lines: semi-discretize in space, integrate the ODE system in time.", "locator": "pending: section to be located", "status": "pending", "pending_reason": "not read in this session"}
  ]
},
{
  "method": "spatial-refinement",
  "name": "SpatialRefinementRichardsonBound",
  "title": "Mesh-refinement error bound by Richardson extrapolation",
  "surfaces": [{"command": "spatial-refinement"}],
  "doc": "docs/differential-pde.md",
  "variant": "Solves the typical subject at N, 2N, 4N cells; bound |u_N - u_4N| * 16/15 for a second-order scheme, observed order log2 of successive differences, compared with a declared fraction of the residual SD.",
  "credits": [
    {"key": "richardson1911", "role": "origin", "claim": "Richardson extrapolation of finite-difference solutions over successively refined meshes.", "locator": "pending: section to be located", "status": "pending", "pending_reason": "not read in this session"},
    {"key": "roache1998", "role": "method", "claim": "Observed order of accuracy and grid-convergence error estimates for code and solution verification.", "locator": "pending: section to be located", "status": "pending", "pending_reason": "not read in this session"}
  ]
}
```

If `inspect-model` already has a surface elsewhere, drop that surface from the first entry (the
test only needs `spatial-refinement`). `docs/references/bibliography.json` `entries` (details from
memory; every field needs checking against a catalogue page):

```json
{"key": "leveque2002", "type": "book", "authors": [{"family": "LeVeque", "given": "Randall J."}], "title": "Finite Volume Methods for Hyperbolic Problems", "container": "Cambridge University Press", "year": 2002, "doi": "10.1017/CBO9780511791253", "verification": {"status": "pending", "metadata_source": "memory", "pending_reason": "not checked"}},
{"key": "schiesser1991", "type": "book", "authors": [{"family": "Schiesser", "given": "William E."}], "title": "The Numerical Method of Lines: Integration of Partial Differential Equations", "container": "Academic Press", "year": 1991, "verification": {"status": "pending", "metadata_source": "memory", "pending_reason": "not checked"}},
{"key": "richardson1911", "type": "article", "authors": [{"family": "Richardson", "given": "Lewis Fry"}], "title": "The approximate arithmetical solution by finite differences of physical problems involving differential equations, with an application to the stresses in a masonry dam", "container": "Philosophical Transactions of the Royal Society A", "year": 1911, "doi": "10.1098/rsta.1911.0009", "verification": {"status": "pending", "metadata_source": "memory", "pending_reason": "not checked"}},
{"key": "roache1998", "type": "book", "authors": [{"family": "Roache", "given": "Patrick J."}], "title": "Verification and Validation in Computational Science and Engineering", "container": "Hermosa Publishers", "year": 1998, "verification": {"status": "pending", "metadata_source": "memory", "pending_reason": "not checked"}}
```

## New CLI surface (R regeneration and a parity case)

- New command `mantra spatial-refinement MODEL EVENTS [--sd-fraction F] [--output PATH]`
  (schema `mantra.spatial-refinement/v1alpha1`; `--sd-fraction` default 0.1). Writes JSON to
  stdout or `--output`. It needs an `R/commands.R` regeneration (`just check-r`) and a parity case
  under `validation/r_cli_parity/`: `validation/differential_classes/slices/pde/tissue.model.json`
  with `tissue.events.json` is a ready input (12 records, three sensors, 32 cells).
- `mantra inspect-model` gains a `spatial_fields` array (id, unit, length, cells, cell width,
  first and last state, output, selector, endpoints, sensors with code, location, cell weights and
  whether the weights depend on a Robin parameter). The key is absent for a package without a
  field, so existing `inspect-model` output is unchanged.
- New typed operations `add_spatial_field {field}` and `remove_spatial_field {id}` (reached
  through `mantra model apply --op`; no dedicated `mantra model` leaf was added). The operations'
  schema changes, so `just schemas` must regenerate `schemas/` (and the model-package schema gains
  `spatial_fields`).

## Decisions made without the owner

1. The field's `id` is both its component id (what endpoints name) and the state its reaction
   reads as the local value. No separate component declaration.
2. The initial profile is `uniform` or a polynomial in the relative position `s = x / L`, cell
   averaged exactly; a negative cell average is refused. No arbitrary expression of x.
3. The coordinate is read as an individual parameter (`individual(<coordinate>)`), lowered to a
   typed constant per cell, in the domain unit; it exists only when declared.
4. The reaction is evaluated at the cell centre (midpoint rule), second order like the flux.
5. Boundary values (`dirichlet.value`, `robin.transfer`, `robin.exterior`) are expressions of
   parameters only (no state, no time) in slice 1. A literal value meets the field additively and
   so takes the field's unit; the transfer coefficient must be a parameter with a unit.
6. The `selector` may be omitted only when the table has one sensor. Sensor codes are integers
   (`i64`); a record value is matched when it is that integer exactly.
7. `MAX_CELLS = 512`, `MIN_CELLS = 2`; the refinement check needs `4N <= 512`.
8. The refinement check solves the typical subject (random effects zero, the package's values) and
   uses the widest pair (`N` vs `4N`, factor 16/15) for the bound; the fraction defaults to 0.1;
   only Gaussian residual laws on the prediction's scale are read for the SD (log-normal and custom
   refused by name). It is a CLI command `mantra spatial-refinement`, not a fit option.
9. Every read without a record (window integrals, the checkpointed adjoint, model-event guards,
   structural identifiability, the factored dynamics) refuses a sensor-table endpoint, rather than
   defaulting to the first sensor. Model events are refused with a field at compile time.
10. A dose into a field is refused at event preparation for any subject with a dose (the lowering
    has no place a dose lands; route-to-cell mapping is a later slice).
11. A `state(<field>)` leaf in a field's expression is classed as the field (component) for
    rename and status, since it is the only state a field may read; renaming the field moves
    both. The model map has one observe relation per sensor of a field endpoint (its invariant
    test was widened to count them).
12. A linear field is not forced to the integrator: the backend inference proves it affine and
    runs the matrix exponential, verified to agree with the integrator within 1e-9.

## What stays refused (each by name)

Dimension other than 1; cylindrical, spherical geometry; moving domain; `faces` (non-uniform) mesh;
fewer than 2 or more than 512 cells; advection; diffusivity that reads the field, time or position;
reaction that reads another state; boundary values that read state or time; `record_coordinate`
sensors (continuous positions bound to records); positions outside `[0, L]`; empty regions;
duplicate sensor ids or codes; a sensor output that clashes with an interface output; doses into
the field; model events; time-to-event endpoints on a field; more than one field; a field beside a
component; a field in a composition child; v1alpha3/v1alpha4 packages; and the record-free reads
listed in decision 9. The refinement check refuses `4N > 512`, non-Gaussian residual laws and a
non-positive fraction.

## Evidence

- `crates/mantra-engine/tests/spatial_fields.rs` (11 tests, about 2 s): second-order convergence
  against the Fourier series (zero flux), a Dirichlet parabola with its `d/d log D` derivative
  (worst error 9.2e-5), a manufactured Michaelis-Menten solution reading the coordinate and time,
  the Robin steady state, conservation to 1e-12, sensor dispatch bitwise equal to one-sensor
  packages, refusals, the refinement bound within 0.8-1.2x of the actual error, a population
  Laplace evaluation bitwise identical at 1, 2 and 8 threads, and matrix exponential vs integrator.
- `crates/mantra-model/src/spatial_fields.rs` tests: unchanged bytes and hash without a field;
  mesh and sensor position change the hash; lowering structure, weights and initial averages;
  v1alpha4 and composition refusals.
- `crates/mantra-authoring`: the explain note's example applies and compiles; every operation word
  is its serde tag; removing an observed field is refused by name.

- CLI, by hand on `slices/pde/tissue.*.json` (32 cells, Robin left end, three sensors on one
  endpoint): `inspect-model` lists the mesh and sensor weights; `spatial-refinement` reports
  observed orders near 2 and a largest bound/SD ratio of 0.0097 (within 0.1); `simulate` runs on
  the matrix-exponential backend; `fit` on records simulated from the package with N(0, 0.05)
  noise (one subject, 12 records) returns D 0.047 (0.05), K 0.184 (0.2), H 0.314 (0.3) with
  uncertainty `ok`. On the all-zero placeholder records the fit drives H toward 0, where the Robin
  resistance `1/H` diverges; the fit is kept with `uncertainty_unavailable` (#323), as designed.

Not run here (coordinator's gates): `just check`, `just schemas`, `just validation`, coverage.

## Known test failures the coordinator must clear

`cargo test --no-fail-fast -p mantra-engine -p mantra-cli` (2610 passed, 7 failed), plus
`mantra-model` and `mantra-authoring` all passing:

- `mantra-cli` `schema_cli` (4 tests): schema drift in `schemas/model-package.schema.json` (and
  the operations schema) from the new `spatial_fields` types; `just schemas` clears it.
- `mantra-cli` `attribution::every_command_and_selector_value_is_credited_or_excluded`:
  `spatial-refinement` needs the `methods.json` surface drafted above.
- `mantra-engine` `model_events_execution` (2 tests: `conditional_nll_adjoint_gradient ran but
  ignored the generated events`): already on batch-22 at 1b5863027, from the #451 merge
  (b080f8a45) that carries model events through the checkpointed adjoint. Not from this slice:
  every engine hunk here is the identity for a plan without a field.
- `mantra-fit` tests were not rerun after the usage halt; its edits are only
  `spatial_fields: Vec::new()` in ScientificModel literals (clippy `--tests --examples` clean).
- The semantic-hash golden file gained five entries (the spike's four PDE fixtures already on
  batch-22, and `slices/pde/tissue.model.json`); no existing hash changed.

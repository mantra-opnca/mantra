# Spatial fields: 1D reaction-diffusion (issue #22, PDE slice 1)

A model package may declare one **spatial field**: a concentration `u(x, t)` on a fixed
one-dimensional domain `[0, L]` that obeys

```text
du/dt = d/dx (D du/dx) + R(u, t, x)
```

with a declared condition at each end. Compilation lowers the field, before any other pass, to the
model's one `generic_ode` component on the mesh the package declares, so simulation, evaluation,
fitting, information and design run the lowered ODE unchanged. The authored package is what the
plan carries: every recompile (a fit's `with_omega`, a checkpoint restore) lowers it again.

Evidence: `crates/mantra-engine/tests/spatial_fields.rs` (oracles in `mantra_reference::pde`) and
`crates/mantra-model/src/spatial_fields.rs`'s tests. The spike that chose this route is
`validation/differential_classes/notes/pde.md`.

## Declaration

`scientific_model.spatial_fields` holds at most one field; it is omitted when empty, so a package
without one keeps its bytes and semantic hash.

```json
{
  "id": "TISSUE",
  "unit": {"symbol": "mg/L"},
  "domain": {"dimension": 1, "geometry": "planar",
             "extent": {"kind": "fixed", "length": 1.0}, "unit": {"symbol": "cm"},
             "coordinate": "X"},
  "mesh": {"kind": "uniform_cell_centred", "cells": 32},
  "diffusivity": {"op": "fixed", "id": "D"},
  "reaction": {"op": "negate", "arg": {"op": "multiply",
               "args": [{"op": "fixed", "id": "K"}, {"op": "state", "id": "TISSUE"}]}},
  "initial": {"kind": "polynomial", "coefficients": [1.0, 0.0, 3.0, -2.0]},
  "boundaries": {"left": {"kind": "robin", "transfer": {"op": "fixed", "id": "H"},
                          "exterior": {"op": "constant", "value": 2.0}},
                 "right": {"kind": "zero_flux"}},
  "sensors": {"output": "C_TISSUE", "selector": "sensor", "sensors": [
    {"id": "SURFACE", "code": 1, "location": {"kind": "point", "x": 0.0}},
    {"id": "CORE", "code": 2, "location": {"kind": "region", "from": 0.5, "to": 1.0}}]}
}
```

- `id` is the component the endpoints name (`"component": "TISSUE"`) and the state a reaction
  reads as the local value (`state(TISSUE)`).
- `unit` is the field's unit: every cell's state unit and every sensor's unit.
- `domain`: one dimension, `planar` geometry, a `fixed` positive length in the domain's unit.
  `coordinate`, when declared, names the cell centre a reaction may read as
  `individual(<coordinate>)`, a typed constant in the domain's unit.
- `mesh`: `uniform_cell_centred` with `cells` between 2 and 512. The mesh is part of the law the
  package states and of its semantic hash; it is never runtime policy.
- `diffusivity`: an expression of parameters, random effects and covariates, in length squared
  per time. It may not read the field, time or position. Put a variable diffusivity in an
  individual parameter (`D_I = D exp(ETA_D)`) and read it here.
- `reaction` (optional): the local reaction term in the field's unit per time. It reads
  `state(<id>)`, time, the coordinate and parameters; never another state.
- `initial`: `uniform {value}` or `polynomial {coefficients}` in the relative position
  `s = x / L`. Each cell starts at the exact average of the profile over the cell; a negative
  cell average is refused.
- `boundaries`: `left` at `x = 0`, `right` at `x = L`. `zero_flux`; `dirichlet {value}`;
  `robin {transfer, exterior}` with inward flux `transfer (exterior - u(end))`. Each expression is
  of the parameters only. A literal `value` or `exterior` is in the field's unit (it meets the
  field only additively); give `transfer` as a parameter with a unit (length per time).
- `sensors`: the table's `output` is what an endpoint observes (`{"output": {"id": "C_TISSUE"}}`);
  `selector` names the declared record value whose number is the code of the sensor a record
  reads (required with more than one sensor). Each sensor is a `point {x}` or a
  `region {from, to}` inside `[0, L]`.

## What compilation writes

On a mesh of `N` cells, `dx = L / N` and centres `x_i = (i + 1/2) dx`:

```text
du_i/dt = (F_{i-1/2} - F_{i+1/2}) / dx + R(u_i, t, x_i)
F_{i+1/2} = -D (u_{i+1} - u_i) / dx
```

Each end contributes its inward flux over `dx`: none for `zero_flux`, `2 D (g - u_b) / dx` for
`dirichlet` (the value held half a cell from the boundary cell's centre), and
`(u_ext - u_b) / (1/h + dx / (2 D))` for `robin` (the face value eliminated). States are named
`__field::<id>::0000`, ...; the cell width is the typed constant `__field::<id>::dx` (the domain's
unit), and with a coordinate each centre is `__field::<id>::x::0000`, .... The domain length is
never an estimable parameter.

Each sensor is lowered to an output port `__field::<id>::sensor::<sensor>`, a linear combination
of cells: a point interpolates linearly between centres, and inside the first or last half cell
towards the value the boundary condition implies there (the cell itself under zero flux, `g`
under Dirichlet, `u + h (u_ext - u) / (h + 2 D / dx)` under Robin, the one case whose weights
depend on the parameters); a region averages the piecewise-constant cell field exactly.

A linear field (a reaction affine in the field, no time read) is proved affine and runs on the
matrix-exponential backend; any other runs on the integrator.

## Sensors and records

Every endpoint that observes the table's output reads the field through ONE residual law. Each
record selects its sensor by the code it carries in the selector record value, so `K` positions
are one endpoint and one residual law, and a design may move a record between sensors without
changing the model. Positions stay in the package and are hashed.

- A position outside `[0, L]`, an empty region or a duplicated sensor id or code is a compile
  error.
- A record that carries no selector, or a code the table does not declare, is refused by name
  when it is read, naming the declared codes.
- A path that reads an endpoint with no record (a model-event guard, the checkpointed adjoint
  `--ode-gradient adjoint`, a window integral, structural identifiability, the factored first-order
  rate) refuses a sensor-table endpoint by name.

## The refinement check

`mantra spatial-refinement MODEL EVENTS [--sd-fraction F] [--output PATH]`
(`mantra.spatial-refinement/v1alpha1`) solves the package's typical subject (random effects zero,
the package's values) at `N`, `2N` and `4N` cells and reports per record

```text
bound = |u_N - u_4N| * 16 / 15
```

the error a second-order scheme leaves at `N`, beside the observed order
`log2(|u_N - u_2N| / |u_2N - u_4N|)` and the record's residual standard deviation at `u_N`. A
record is `within` when `bound <= F * sd` (default `F = 0.1`). The widest pair is used because a
point value's error oscillates under doubling. The check is an analysis: it never changes the
package. It needs `4N <= 512` and a Gaussian residual law on the prediction's scale (additive,
proportional, combined, power); a log-normal or custom law is refused by name.

## Refused by name in slice 1

More than one dimension; a cylindrical or spherical geometry; a moving domain; a mesh that is not
uniform (`faces`); fewer than 2 or more than 512 cells; an advection term; a diffusivity that reads
the field, time or position; a reaction that reads another state; a boundary value that reads the
state or time; a sensor bound to a record's continuous coordinate (`record_coordinate`); a dose into
the field (a subject with any dose); model-triggered events; a time-to-event endpoint on the field;
more than one field; a field beside another structural component; a field in a composition child;
a field in a v1alpha3/v1alpha4 package.

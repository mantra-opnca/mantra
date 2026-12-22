//! Spatial fields (issue #22, PDE track, slice 1; `docs/differential-pde.md`).
//!
//! A spatial field is a concentration `u(x, t)` on a fixed one-dimensional domain `[0, L]` that
//! obeys a reaction-diffusion law,
//!
//! ```text
//! du/dt = d/dx (D du/dx) + R(u, t, x),
//! ```
//!
//! with a declared condition at each end. The package declares the mesh: a uniform cell-centred
//! finite-volume mesh of `N` cells (`dx = L / N`, centres `x_i = (i + 1/2) dx`), so the spatial
//! discretization is part of the law the package states, recorded and hashed with it, never a
//! runtime choice. Compilation lowers the field, before any other pass, to the model's one
//! `generic_ode` component with one state per cell:
//!
//! ```text
//! du_i/dt = (F_{i-1/2} - F_{i+1/2}) / dx + R(u_i, t, x_i),
//! F_{i+1/2} = -D (u_{i+1} - u_i) / dx                    (interior faces)
//! ```
//!
//! and each boundary contributes its inward flux over `dx`: none for `zero_flux`,
//! `2 D (g - u_b) / dx` for `dirichlet` (the value `g` half a cell from the boundary cell's
//! centre), and `(u_ext - u_b) / (1/h + dx / (2 D))` for `robin` (inward flux `h (u_ext - u(0))`,
//! the face value eliminated). The scheme is second order in space on averages over whole cells and
//! conserves the field's integral exactly under zero flux.
//!
//! Every mesh quantity enters the lowered derivatives as a typed constant: a synthetic definition
//! `__field::<F>::dx` in the domain's length unit (and, when the field declares a `coordinate`, one
//! cell centre per cell), so the unit check reads `D (u_j - u_i) / (dx dx)` in the field's unit per
//! time and the domain length is never an estimable parameter.
//!
//! Observations read the field through one **sensor table** per field: named sensors, each a point
//! (linear interpolation between cell centres; inside the first or last half cell, towards the
//! value the boundary condition implies there) or a region average (the exact integral of the
//! piecewise-constant cell field). Each sensor is lowered to an output port that is a linear
//! combination of cells. Every endpoint whose prediction is the table's `output` observes the
//! field through ONE residual law, and each record selects its sensor by the code it carries in the
//! declared record value `selector` (issue #329's `record_value`), so `K` sensor positions are one
//! endpoint and one residual law, not `K`. Positions stay in the package and are hashed; a
//! position outside the domain is a compile error, and a record carrying a code the table does not
//! declare is refused by name when it is read.
//!
//! What slice 1 refuses by name (`MantraError::Unsupported`): more than one dimension, a
//! cylindrical or spherical geometry, a moving domain, a mesh that is not uniform, an advection
//! term, a diffusivity that reads the state, time or position, a reaction that reads another state,
//! a boundary condition that reads the state or time, a sensor bound to a record's continuous
//! coordinate, a dose into the field, model-triggered events, a time-to-event endpoint on the field,
//! more than one field, a field beside another structural component, and a field declared by a
//! composition child.

use std::collections::{BTreeMap, BTreeSet};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use mantra_types::{MantraError, Result, SemanticId, Unit};

use crate::{
    ExecutableModelPlan, Expression, ObservationLikelihood, PredictionSource, ScientificModel,
};

/// The prefix of every id a field's lowering writes (states, definitions, output ports).
pub const SYNTHETIC_PREFIX: &str = "__field::";

/// The fewest cells a mesh may have: two, so that every cell has an interior face.
pub const MIN_CELLS: usize = 2;

/// The most cells a mesh may have in slice 1: each cell is a state of the lowered ODE, whose dense
/// sensitivity system grows with the square of the state count (`validation/differential_classes/
/// notes/pde.md`).
pub const MAX_CELLS: usize = 512;

/// One declared spatial field (see the module documentation).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SpatialField {
    /// The field's id: the id of the `generic_ode` component it is lowered to (an endpoint's
    /// `component`), and the state a `reaction` reads as the local value (`{"op": "state", "id":
    /// <id>}`).
    pub id: SemanticId,
    /// The field's unit, each cell's state unit and every sensor's unit.
    pub unit: Unit,
    pub domain: SpatialDomain,
    pub mesh: SpatialMesh,
    /// The diffusivity `D`, in the domain's length unit squared per time: an expression of fixed
    /// and individual parameters, random effects and covariates, never of the field, time or
    /// position.
    pub diffusivity: Expression,
    /// The local reaction term `R`, in the field's unit per time: an expression that may read the
    /// local value (`state(<id>)`), time, the cell centre (`individual(<coordinate>)`) and the
    /// parameters. Omitted for pure diffusion.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reaction: Option<Expression>,
    /// An advection velocity. Refused by name in slice 1; declared so the refusal is explicit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub advection: Option<Expression>,
    pub initial: InitialField,
    pub boundaries: FieldBoundaries,
    pub sensors: SensorTable,
}

/// The domain `[0, length]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SpatialDomain {
    /// The number of spatial dimensions. Slice 1 lowers one; any other is refused by name.
    pub dimension: u8,
    pub geometry: DomainGeometry,
    pub extent: DomainExtent,
    /// The unit of the length, of every position and of the cell width.
    pub unit: Unit,
    /// An id the reaction may read as `individual(<coordinate>)`: the cell centre `x_i`, a typed
    /// constant in the domain's unit (a reaction evaluated at the centre of each cell).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coordinate: Option<SemanticId>,
}

/// The coordinate system of a one-dimensional domain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DomainGeometry {
    /// A slab: faces of equal area.
    Planar,
    /// A radial coordinate in a cylinder. Refused by name in slice 1.
    Cylindrical,
    /// A radial coordinate in a sphere. Refused by name in slice 1.
    Spherical,
}

/// The extent of the domain.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum DomainExtent {
    /// A fixed length, a positive literal in the domain's unit.
    Fixed { length: f64 },
    /// A length that changes with time or the parameters (a moving boundary). Refused by name.
    Moving { length: Expression },
}

/// The spatial mesh, part of the law the package states.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SpatialMesh {
    /// `cells` cells of width `length / cells`, values at their centres.
    UniformCellCentred { cells: usize },
    /// Cells bounded by the declared faces. Refused by name in slice 1.
    Faces { faces: Vec<f64> },
}

/// The initial field, as a function of the relative position `s = x / L` in `[0, 1]`. Each cell
/// starts at the exact average of the profile over the cell.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum InitialField {
    /// The same value everywhere.
    Uniform { value: f64 },
    /// `sum_k coefficients[k] s^k`.
    Polynomial { coefficients: Vec<f64> },
}

/// The condition at each end: `left` at `x = 0`, `right` at `x = L`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FieldBoundaries {
    pub left: FieldBoundary,
    pub right: FieldBoundary,
}

/// One boundary condition. Every expression is of the parameters (never the state or time).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum FieldBoundary {
    /// No flux through the end.
    ZeroFlux,
    /// The field holds `value` (in the field's unit) at the end.
    Dirichlet { value: Expression },
    /// The inward flux through the end is `transfer (exterior - u(end))`: `transfer` in the
    /// domain's length unit per time, `exterior` in the field's unit.
    Robin {
        transfer: Expression,
        exterior: Expression,
    },
}

/// The field's sensors and how a record chooses one.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SensorTable {
    /// The output id an endpoint observes (`{"output": {"id": <output>}}`) to read the field
    /// through the sensor each record selects.
    pub output: SemanticId,
    /// The declared record value whose number is the code of the sensor a record reads. Required
    /// when the table has more than one sensor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selector: Option<SemanticId>,
    pub sensors: Vec<Sensor>,
}

/// One sensor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Sensor {
    pub id: SemanticId,
    /// The integer a record's selector carries to read this sensor.
    pub code: i64,
    pub location: SensorLocation,
}

/// Where a sensor reads the field, in the domain's unit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SensorLocation {
    /// The value at `x`, linearly interpolated between cell centres.
    Point { x: f64 },
    /// The average over `[from, to]`.
    Region { from: f64, to: f64 },
    /// A position each record carries as a continuous record value. Refused by name in slice 1:
    /// the observation operator would change with the data.
    RecordCoordinate { record_value: SemanticId },
}

/// A compiled field: its mesh, its sensors resolved to output ports and the endpoints that read it.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledSpatialField {
    pub id: SemanticId,
    pub unit: Unit,
    pub length: f64,
    pub length_unit: Unit,
    pub cells: usize,
    /// The ids of the lowered states, cell by cell.
    pub states: Vec<SemanticId>,
    pub output: SemanticId,
    pub selector: Option<SemanticId>,
    pub sensors: Vec<CompiledSensor>,
    /// The plan's endpoint indices that observe the field through the sensor table.
    pub endpoints: Vec<usize>,
}

/// A compiled sensor: its output port and the cell weights of its observation operator (a weight
/// is `None` where it depends on the parameters: a point in a half cell beside a Robin end).
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledSensor {
    pub id: SemanticId,
    pub code: i64,
    pub location: SensorLocation,
    pub output_id: SemanticId,
    /// The index into the plan's output ports, resolved after compilation.
    pub output: usize,
    pub weights: Vec<(usize, f64)>,
    /// True when the operator reads the boundary value a Robin condition implies.
    pub reads_robin_boundary: bool,
}

/// True when `model` declares a spatial field.
pub(crate) fn has_spatial_fields(model: &ScientificModel) -> bool {
    !model.spatial_fields.is_empty()
}

/// True when `id` names something a field's lowering wrote.
pub fn is_synthetic(id: &SemanticId) -> bool {
    id.0.starts_with(SYNTHETIC_PREFIX)
}

fn unsupported(field: &SemanticId, message: impl std::fmt::Display) -> MantraError {
    MantraError::Unsupported(format!(
        "spatial field `{}`: {message} (issue #22, slice 1; docs/differential-pde.md)",
        field.0
    ))
}

fn invalid(field: &SemanticId, message: impl std::fmt::Display) -> MantraError {
    MantraError::Validation(format!("spatial field `{}`: {message}", field.0))
}

/// The id of cell `i`'s state.
pub fn cell_state_id(field: &SemanticId, i: usize) -> SemanticId {
    SemanticId(format!("{SYNTHETIC_PREFIX}{}::{i:04}", field.0))
}

fn dx_id(field: &SemanticId) -> String {
    format!("{SYNTHETIC_PREFIX}{}::dx", field.0)
}

fn centre_id(field: &SemanticId, i: usize) -> String {
    format!("{SYNTHETIC_PREFIX}{}::x::{i:04}", field.0)
}

/// The id of the output port a sensor is lowered to.
pub fn sensor_output_id(field: &SemanticId, sensor: &SemanticId) -> SemanticId {
    SemanticId(format!(
        "{SYNTHETIC_PREFIX}{}::sensor::{}",
        field.0, sensor.0
    ))
}

impl SpatialField {
    /// The domain's fixed length, refusing what slice 1 does not lower.
    pub fn length(&self) -> Result<f64> {
        match &self.domain.extent {
            DomainExtent::Fixed { length } if length.is_finite() && *length > 0.0 => Ok(*length),
            DomainExtent::Fixed { length } => Err(invalid(
                &self.id,
                format!("the domain length must be a positive finite number, not {length}"),
            )),
            DomainExtent::Moving { .. } => Err(unsupported(
                &self.id,
                "a moving domain (a length that changes) is not lowered",
            )),
        }
    }

    /// The declared cell count, refusing what slice 1 does not lower.
    pub fn cells(&self) -> Result<usize> {
        match &self.mesh {
            SpatialMesh::UniformCellCentred { cells }
                if (MIN_CELLS..=MAX_CELLS).contains(cells) =>
            {
                Ok(*cells)
            }
            SpatialMesh::UniformCellCentred { cells } => Err(invalid(
                &self.id,
                format!(
                    "a uniform mesh has between {MIN_CELLS} and {MAX_CELLS} cells, not {cells}"
                ),
            )),
            SpatialMesh::Faces { .. } => Err(unsupported(
                &self.id,
                "a mesh that is not uniform (`faces`) is not lowered",
            )),
        }
    }

    /// This field with its mesh at `cells` cells: what a refinement check solves (the package
    /// itself never changes).
    pub fn with_cells(&self, cells: usize) -> Self {
        let mut field = self.clone();
        field.mesh = SpatialMesh::UniformCellCentred { cells };
        field
    }

    /// Checks everything that does not depend on the rest of the model.
    pub fn validate(&self) -> Result<()> {
        let id = &self.id;
        if self.domain.dimension != 1 {
            return Err(unsupported(
                id,
                format!(
                    "a {}-dimensional domain is not lowered; slice 1 lowers one dimension",
                    self.domain.dimension
                ),
            ));
        }
        match self.domain.geometry {
            DomainGeometry::Planar => {}
            DomainGeometry::Cylindrical => {
                return Err(unsupported(id, "a cylindrical geometry is not lowered"))
            }
            DomainGeometry::Spherical => {
                return Err(unsupported(id, "a spherical geometry is not lowered"))
            }
        }
        let length = self.length()?;
        self.cells()?;
        if self.advection.is_some() {
            return Err(unsupported(id, "an advection term is not lowered"));
        }
        let coordinate = self.domain.coordinate.as_ref();
        let refuse_dynamic =
            |what: &str, expression: &Expression, allow_time: bool| -> Result<()> {
                let value = to_value(expression)?;
                if let Some(op) = first_op(&value, &DYNAMIC_OPS) {
                    if !(allow_time && TIME_OPS.contains(&op)) {
                        return Err(unsupported(id, format!("the {what} reads `{op}`")));
                    }
                }
                if let Some(state) = leaf_ids(&value, "state").into_iter().next() {
                    return Err(unsupported(
                        id,
                        format!(
                        "the {what} reads the state `{state}`; it is a function of the parameters"
                    ),
                    ));
                }
                if let Some(coordinate) = coordinate {
                    if leaf_ids(&value, "individual").contains(&coordinate.0) {
                        return Err(unsupported(
                            id,
                            format!("the {what} reads the position `{}`", coordinate.0),
                        ));
                    }
                }
                Ok(())
            };
        refuse_dynamic("diffusivity", &self.diffusivity, false)?;
        for (side, boundary) in [
            ("left", &self.boundaries.left),
            ("right", &self.boundaries.right),
        ] {
            match boundary {
                FieldBoundary::ZeroFlux => {}
                FieldBoundary::Dirichlet { value } => {
                    refuse_dynamic(&format!("{side} Dirichlet value"), value, false)?
                }
                FieldBoundary::Robin { transfer, exterior } => {
                    refuse_dynamic(
                        &format!("{side} Robin transfer coefficient"),
                        transfer,
                        false,
                    )?;
                    refuse_dynamic(&format!("{side} Robin exterior value"), exterior, false)?;
                }
            }
        }
        if let Some(reaction) = &self.reaction {
            let value = to_value(reaction)?;
            if let Some(op) = first_op(&value, &DYNAMIC_OPS) {
                if !TIME_OPS.contains(&op) {
                    return Err(unsupported(id, format!("the reaction reads `{op}`")));
                }
            }
            if let Some(state) = leaf_ids(&value, "state")
                .into_iter()
                .find(|state| *state != id.0)
            {
                return Err(unsupported(
                    id,
                    format!(
                        "the reaction reads the state `{state}`; a reaction reads only its own \
field's local value (`state({})`)",
                        id.0
                    ),
                ));
            }
        }
        match &self.initial {
            InitialField::Uniform { value } if !value.is_finite() => {
                return Err(invalid(id, "the initial value is not finite"))
            }
            InitialField::Polynomial { coefficients }
                if coefficients.is_empty() || coefficients.iter().any(|c| !c.is_finite()) =>
            {
                return Err(invalid(
                    id,
                    "an initial polynomial needs at least one coefficient, each finite",
                ))
            }
            _ => {}
        }
        let table = &self.sensors;
        if table.sensors.is_empty() {
            return Err(invalid(id, "the sensor table declares no sensor"));
        }
        if table.sensors.len() > 1 && table.selector.is_none() {
            return Err(invalid(
                id,
                "a sensor table with more than one sensor needs a `selector` record value",
            ));
        }
        let mut ids = BTreeSet::new();
        let mut codes = BTreeSet::new();
        for sensor in &table.sensors {
            if !ids.insert(&sensor.id) {
                return Err(invalid(
                    id,
                    format!("sensor `{}` is declared twice", sensor.id.0),
                ));
            }
            if !codes.insert(sensor.code) {
                return Err(invalid(
                    id,
                    format!("sensor code {} is declared twice", sensor.code),
                ));
            }
            let inside = |x: f64| x.is_finite() && (0.0..=length).contains(&x);
            match &sensor.location {
                SensorLocation::Point { x } if !inside(*x) => {
                    return Err(invalid(
                        id,
                        format!(
                            "sensor `{}` is at x = {x}, outside the domain [0, {length}] {}",
                            sensor.id.0, self.domain.unit.symbol
                        ),
                    ))
                }
                SensorLocation::Region { from, to } if !(inside(*from) && inside(*to)) => {
                    return Err(invalid(
                        id,
                        format!(
                            "sensor `{}` averages over [{from}, {to}], outside the domain [0, \
{length}] {}",
                            sensor.id.0, self.domain.unit.symbol
                        ),
                    ))
                }
                SensorLocation::Region { from, to } if to <= from => {
                    return Err(invalid(
                        id,
                        format!(
                            "sensor `{}` averages over [{from}, {to}], which is empty",
                            sensor.id.0
                        ),
                    ))
                }
                SensorLocation::RecordCoordinate { record_value } => {
                    return Err(unsupported(
                        id,
                        format!(
                            "sensor `{}` reads its position from the record value `{}`; a \
record-bound continuous coordinate is not lowered",
                            sensor.id.0, record_value.0
                        ),
                    ))
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// The exact average of the initial profile over cell `i` of `cells`.
    pub fn initial_average(&self, i: usize, cells: usize) -> f64 {
        match &self.initial {
            InitialField::Uniform { value } => *value,
            InitialField::Polynomial { coefficients } => {
                let (lo, hi) = (i as f64 / cells as f64, (i + 1) as f64 / cells as f64);
                // The antiderivative `sum c_k s^(k+1) / (k + 1)` at both ends.
                let antiderivative = |s: f64| {
                    let mut power = s;
                    let mut total = 0.0;
                    for (k, c) in coefficients.iter().enumerate() {
                        total += c * power / (k + 1) as f64;
                        power *= s;
                    }
                    total
                };
                (antiderivative(hi) - antiderivative(lo)) / (hi - lo)
            }
        }
    }
}

/// Expression ops a diffusivity or boundary value may not read (the time-like ones are allowed in
/// a reaction).
const DYNAMIC_OPS: [&str; 12] = [
    "time",
    "time_since",
    "time_until",
    "nominal_time",
    "regimen_cycle_time",
    "calendar",
    "phase",
    "dt",
    "register",
    "record_value",
    "model_event_reached",
    "network",
];
const TIME_OPS: [&str; 6] = [
    "time",
    "time_since",
    "time_until",
    "nominal_time",
    "regimen_cycle_time",
    "calendar",
];

fn to_value(expression: &Expression) -> Result<Value> {
    serde_json::to_value(expression).map_err(|e| MantraError::Serialization(e.to_string()))
}

fn first_op<'a>(value: &Value, ops: &[&'a str]) -> Option<&'a str> {
    match value {
        Value::Object(map) => {
            if let Some(Value::String(op)) = map.get("op") {
                if let Some(found) = ops.iter().find(|candidate| **candidate == op.as_str()) {
                    return Some(found);
                }
            }
            map.values().find_map(|child| first_op(child, ops))
        }
        Value::Array(items) => items.iter().find_map(|child| first_op(child, ops)),
        _ => None,
    }
}

fn leaf_ids(value: &Value, op: &str) -> BTreeSet<String> {
    let mut found = BTreeSet::new();
    fn walk(value: &Value, op: &str, found: &mut BTreeSet<String>) {
        match value {
            Value::Object(map) => {
                if map.get("op").and_then(Value::as_str) == Some(op) {
                    if let Some(Value::String(id)) = map.get("id") {
                        found.insert(id.clone());
                    }
                }
                map.values().for_each(|child| walk(child, op, found));
            }
            Value::Array(items) => items.iter().for_each(|child| walk(child, op, found)),
            _ => {}
        }
    }
    walk(value, op, &mut found);
    found
}

/// `value` with every `{"op": op, "id": from}` leaf's id replaced by `to`.
fn replace_leaf(value: &mut Value, op: &str, from: &str, to: &str) {
    match value {
        Value::Object(map) => {
            if map.get("op").and_then(Value::as_str) == Some(op)
                && map.get("id").and_then(Value::as_str) == Some(from)
            {
                map.insert("id".into(), Value::String(to.into()));
            }
            map.values_mut()
                .for_each(|child| replace_leaf(child, op, from, to));
        }
        Value::Array(items) => items
            .iter_mut()
            .for_each(|child| replace_leaf(child, op, from, to)),
        _ => {}
    }
}

fn constant(value: f64) -> Value {
    json!({"op": "constant", "value": value})
}
fn individual(id: &str) -> Value {
    json!({"op": "individual", "id": id})
}
fn state(id: &SemanticId) -> Value {
    json!({"op": "state", "id": id.0})
}
fn add(mut args: Vec<Value>) -> Value {
    match args.len() {
        0 => constant(0.0),
        1 => args.pop().expect("one term"),
        _ => json!({"op": "add", "args": args}),
    }
}
fn multiply(args: Vec<Value>) -> Value {
    json!({"op": "multiply", "args": args})
}
fn subtract(left: Value, right: Value) -> Value {
    json!({"op": "subtract", "left": left, "right": right})
}
fn divide(numerator: Value, denominator: Value) -> Value {
    json!({"op": "divide", "numerator": numerator, "denominator": denominator})
}

/// One field's lowering, at its declared mesh.
/// A sensor's lowered read: its expression, its constant cell weights, and whether it reads a
/// Robin boundary value (whose weights then depend on parameters).
type Observation = (Value, Vec<(usize, f64)>, bool);

struct FieldLowering<'a> {
    field: &'a SpatialField,
    cells: usize,
    length: f64,
    diffusivity: Value,
    states: Vec<SemanticId>,
}

impl FieldLowering<'_> {
    fn dx(&self) -> f64 {
        self.length / self.cells as f64
    }
    fn centre(&self, i: usize) -> f64 {
        (i as f64 + 0.5) * self.dx()
    }
    fn u(&self, i: usize) -> Value {
        state(&self.states[i])
    }
    fn dx_leaf(&self) -> Value {
        individual(&dx_id(&self.field.id))
    }
    /// `dx dx`, the typed square of the cell width.
    fn dx2(&self) -> Value {
        multiply(vec![self.dx_leaf(), self.dx_leaf()])
    }

    /// The flux into the domain through the face of `boundary` beside cell `cell`, times `1/dx`:
    /// the boundary's whole contribution to `du_cell/dt`.
    fn boundary_term(&self, boundary: &FieldBoundary, cell: usize) -> Result<Option<Value>> {
        let u = self.u(cell);
        Ok(match boundary {
            FieldBoundary::ZeroFlux => None,
            FieldBoundary::Dirichlet { value } => Some(divide(
                multiply(vec![
                    constant(2.0),
                    self.diffusivity.clone(),
                    subtract(to_value(value)?, u),
                ]),
                self.dx2(),
            )),
            FieldBoundary::Robin { transfer, exterior } => Some(divide(
                subtract(to_value(exterior)?, u),
                multiply(vec![self.robin_resistance(transfer)?, self.dx_leaf()]),
            )),
        })
    }

    /// `1/h + dx / (2 D)`, a Robin face's resistance.
    fn robin_resistance(&self, transfer: &Expression) -> Result<Value> {
        Ok(add(vec![
            divide(constant(1.0), to_value(transfer)?),
            divide(
                self.dx_leaf(),
                multiply(vec![constant(2.0), self.diffusivity.clone()]),
            ),
        ]))
    }

    /// The value the condition implies at the end beside cell `cell`.
    fn boundary_value(&self, boundary: &FieldBoundary, cell: usize) -> Result<Value> {
        let u = self.u(cell);
        Ok(match boundary {
            FieldBoundary::ZeroFlux => u,
            FieldBoundary::Dirichlet { value } => to_value(value)?,
            FieldBoundary::Robin { transfer, exterior } => {
                // `(h u_ext + (2 D / dx) u) / (h + 2 D / dx)`, the face value at which the flux
                // through the half cell equals the transfer flux, written as
                // `u + h (u_ext - u) / (h + 2 D / dx)` so the exterior value only ever meets the
                // field additively (a literal there is in the field's unit).
                let conductance = divide(
                    multiply(vec![constant(2.0), self.diffusivity.clone()]),
                    self.dx_leaf(),
                );
                let h = to_value(transfer)?;
                add(vec![
                    u.clone(),
                    divide(
                        multiply(vec![h.clone(), subtract(to_value(exterior)?, u)]),
                        add(vec![h, conductance]),
                    ),
                ])
            }
        })
    }

    fn derivative(&self, i: usize, reaction: Option<&Value>) -> Result<Value> {
        let n = self.cells;
        let u = self.u(i);
        let mut terms = Vec::new();
        let exchange = |j: usize| {
            divide(
                multiply(vec![
                    self.diffusivity.clone(),
                    subtract(self.u(j), u.clone()),
                ]),
                self.dx2(),
            )
        };
        if i > 0 {
            terms.push(exchange(i - 1));
        } else if let Some(term) = self.boundary_term(&self.field.boundaries.left, 0)? {
            terms.push(term);
        }
        if i + 1 < n {
            terms.push(exchange(i + 1));
        } else if let Some(term) = self.boundary_term(&self.field.boundaries.right, n - 1)? {
            terms.push(term);
        }
        if let Some(reaction) = reaction {
            let mut local = reaction.clone();
            replace_leaf(&mut local, "state", &self.field.id.0, &self.states[i].0);
            if let Some(coordinate) = &self.field.domain.coordinate {
                replace_leaf(
                    &mut local,
                    "individual",
                    &coordinate.0,
                    &centre_id(&self.field.id, i),
                );
            }
            terms.push(local);
        }
        Ok(add(terms))
    }

    /// A sensor's observation operator: its expression, constant cell weights and whether it
    /// reads a Robin boundary value.
    fn observation(&self, location: &SensorLocation) -> Result<Observation> {
        let n = self.cells;
        let dx = self.dx();
        let mut weights: Vec<(usize, f64)> = Vec::new();
        let mut terms = Vec::new();
        let mut robin = false;
        let push_cell = |weights: &mut Vec<(usize, f64)>, terms: &mut Vec<Value>, i, w: f64| {
            if w != 0.0 {
                weights.push((i, w));
                terms.push(if w == 1.0 {
                    self.u(i)
                } else {
                    multiply(vec![constant(w), self.u(i)])
                });
            }
        };
        match location {
            SensorLocation::Point { x } => {
                let x = *x;
                let edge = if x <= self.centre(0) {
                    Some((&self.field.boundaries.left, 0, x / (0.5 * dx)))
                } else if x >= self.centre(n - 1) {
                    Some((
                        &self.field.boundaries.right,
                        n - 1,
                        (self.length - x) / (0.5 * dx),
                    ))
                } else {
                    None
                };
                match edge {
                    Some((boundary, cell, w)) => {
                        let w = w.clamp(0.0, 1.0);
                        push_cell(&mut weights, &mut terms, cell, w);
                        if w < 1.0 {
                            match boundary {
                                FieldBoundary::ZeroFlux => {
                                    push_cell(&mut weights, &mut terms, cell, 1.0 - w)
                                }
                                FieldBoundary::Dirichlet { .. } => terms.push(multiply(vec![
                                    constant(1.0 - w),
                                    self.boundary_value(boundary, cell)?,
                                ])),
                                FieldBoundary::Robin { .. } => {
                                    robin = true;
                                    terms.push(multiply(vec![
                                        constant(1.0 - w),
                                        self.boundary_value(boundary, cell)?,
                                    ]));
                                }
                            }
                        }
                    }
                    None => {
                        let j = (((x - 0.5 * dx) / dx).floor() as usize).min(n - 2);
                        let theta = (x - self.centre(j)) / dx;
                        push_cell(&mut weights, &mut terms, j, 1.0 - theta);
                        push_cell(&mut weights, &mut terms, j + 1, theta);
                    }
                }
            }
            SensorLocation::Region { from, to } => {
                for i in 0..n {
                    let lo = i as f64 * dx;
                    let hi = lo + dx;
                    let overlap = hi.min(*to) - lo.max(*from);
                    if overlap > 1e-15 * dx {
                        push_cell(&mut weights, &mut terms, i, overlap / (to - from));
                    }
                }
            }
            SensorLocation::RecordCoordinate { .. } => {
                unreachable!("refused by SpatialField::validate")
            }
        }
        // Merge the two zero-flux half-cell weights on one cell.
        let mut merged: BTreeMap<usize, f64> = BTreeMap::new();
        for (i, w) in weights {
            *merged.entry(i).or_default() += w;
        }
        Ok((add(terms), merged.into_iter().collect(), robin))
    }
}

/// `model` with its spatial field lowered to the one `generic_ode` component it solves, the
/// sensors to output ports and every endpoint that observes the field to the first sensor's port
/// (the plan's sensor table, attached by [`attach_compiled`], replaces that read per record); and
/// what the lowering produced.
pub fn lower_spatial_fields(
    model: &ScientificModel,
) -> Result<(ScientificModel, Vec<CompiledSpatialField>)> {
    let [field] = model.spatial_fields.as_slice() else {
        return Err(MantraError::Unsupported(format!(
            "this model declares {} spatial fields; slice 1 of issue #22 lowers one",
            model.spatial_fields.len()
        )));
    };
    field.validate()?;
    if let Some(component) = model.components.first() {
        let kind = serde_json::to_value(component)
            .ok()
            .and_then(|v| v.get("kind").and_then(Value::as_str).map(str::to_owned))
            .unwrap_or_default();
        return Err(unsupported(
            &field.id,
            format!(
                "a field is the model's one structural component, so it cannot be declared beside \
the {kind} component `{}`",
                component.id().0
            ),
        ));
    }
    if !model.model_events.is_empty() {
        return Err(unsupported(
            &field.id,
            "model-triggered events are not lowered on a field",
        ));
    }
    let interface_outputs: BTreeSet<&SemanticId> = model
        .interface
        .as_ref()
        .map(|i| i.outputs.iter().map(|o| &o.id).collect())
        .unwrap_or_default();
    if interface_outputs.contains(&field.sensors.output) {
        return Err(invalid(
            &field.id,
            format!(
                "the sensor output `{}` is also an interface output port",
                field.sensors.output.0
            ),
        ));
    }
    let length = field.length()?;
    let cells = field.cells()?;
    let states: Vec<SemanticId> = (0..cells).map(|i| cell_state_id(&field.id, i)).collect();
    let lowering = FieldLowering {
        field,
        cells,
        length,
        diffusivity: to_value(&field.diffusivity)?,
        states: states.clone(),
    };
    for i in 0..cells {
        let average = field.initial_average(i, cells);
        if !(average.is_finite() && average >= 0.0) {
            return Err(invalid(
                &field.id,
                format!(
                    "the initial field averages {average} over cell {i}; a field starts \
non-negative"
                ),
            ));
        }
    }
    let reaction = field.reaction.as_ref().map(to_value).transpose()?;
    let derivatives = (0..cells)
        .map(|i| lowering.derivative(i, reaction.as_ref()))
        .collect::<Result<Vec<_>>>()?;
    let initial: serde_json::Map<String, Value> = (0..cells)
        .map(|i| {
            (
                states[i].0.clone(),
                json!({"source": "literal", "value": field.initial_average(i, cells)}),
            )
        })
        .collect();
    let state_units: serde_json::Map<String, Value> = states
        .iter()
        .map(|id| (id.0.clone(), json!(field.unit)))
        .collect();
    let mut value = serde_json::to_value(model)
        .map_err(|error| MantraError::Serialization(error.to_string()))?;
    let object = value
        .as_object_mut()
        .expect("a scientific model serializes to an object");
    object.remove("spatial_fields");
    object.insert(
        "components".into(),
        json!([{
            "kind": "generic_ode",
            "id": field.id.0,
            "compartments": states,
            "derivatives": derivatives,
            "dosing": {"mode": "direct", "dose_compartment": states[0].0},
            "initial_state": initial,
            "state_units": state_units,
        }]),
    );
    let mut definitions = vec![json!({
        "id": dx_id(&field.id),
        "unit": field.domain.unit,
        "expression": constant(lowering.dx()),
    })];
    if field.domain.coordinate.is_some() {
        definitions.extend((0..cells).map(|i| {
            json!({
                "id": centre_id(&field.id, i),
                "unit": field.domain.unit,
                "expression": constant(lowering.centre(i)),
            })
        }));
    }
    object
        .get_mut("individual_parameters")
        .and_then(Value::as_array_mut)
        .expect("a scientific model has individual parameters")
        .extend(definitions);
    let mut sensors = Vec::with_capacity(field.sensors.sensors.len());
    let mut ports = Vec::new();
    for sensor in &field.sensors.sensors {
        let (expression, weights, reads_robin_boundary) = lowering.observation(&sensor.location)?;
        let output_id = sensor_output_id(&field.id, &sensor.id);
        ports.push(json!({"id": output_id.0, "unit": field.unit, "expression": expression}));
        sensors.push(CompiledSensor {
            id: sensor.id.clone(),
            code: sensor.code,
            location: sensor.location.clone(),
            output_id,
            output: usize::MAX,
            weights,
            reads_robin_boundary,
        });
    }
    let interface = object
        .entry("interface")
        .or_insert_with(|| json!({}))
        .as_object_mut()
        .expect("an interface serializes to an object");
    match interface.get_mut("outputs").and_then(Value::as_array_mut) {
        Some(outputs) => outputs.extend(ports),
        None => {
            interface.insert("outputs".into(), Value::Array(ports));
        }
    }
    let first = sensors[0].output_id.clone();
    for endpoint in &model.endpoints {
        let PredictionSource::Output { id } = &endpoint.prediction else {
            continue;
        };
        if *id != field.sensors.output {
            continue;
        }
        if matches!(
            endpoint.likelihood,
            ObservationLikelihood::TimeToEvent { .. }
        ) {
            return Err(unsupported(
                &field.id,
                format!(
                    "the time-to-event endpoint `{}` integrates its hazard along the solve, which \
a sensor chosen per record cannot be",
                    endpoint.id.0
                ),
            ));
        }
    }
    for endpoint in object
        .get_mut("endpoints")
        .and_then(Value::as_array_mut)
        .expect("a scientific model has endpoints")
    {
        let reads_field = endpoint
            .pointer("/prediction/output/id")
            .and_then(Value::as_str)
            == Some(field.sensors.output.0.as_str());
        if reads_field {
            endpoint["prediction"] = json!({"output": {"id": first.0}});
        }
    }
    let lowered: ScientificModel = serde_json::from_value(value)
        .map_err(|error| MantraError::Serialization(error.to_string()))?;
    let endpoints = model
        .endpoints
        .iter()
        .enumerate()
        .filter(|(_, endpoint)| {
            matches!(&endpoint.prediction, PredictionSource::Output { id } if *id == field.sensors.output)
        })
        .map(|(index, _)| index)
        .collect();
    Ok((
        lowered,
        vec![CompiledSpatialField {
            id: field.id.clone(),
            unit: field.unit.clone(),
            length,
            length_unit: field.domain.unit.clone(),
            cells,
            states,
            output: field.sensors.output.clone(),
            selector: field.sensors.selector.clone(),
            sensors,
            endpoints,
        }],
    ))
}

/// Resolves each sensor's output port on the compiled `plan` and detaches every field endpoint
/// from the port it was compiled against, so nothing reads a sensor the record did not select:
/// such an endpoint has neither a compartment nor an output, and every reader that was not taught
/// the sensor table refuses it.
pub(crate) fn attach_compiled(
    plan: &mut ExecutableModelPlan,
    mut fields: Vec<CompiledSpatialField>,
) -> Result<()> {
    for field in &mut fields {
        for sensor in &mut field.sensors {
            sensor.output = plan
                .outputs
                .iter()
                .position(|port| port.id == sensor.output_id)
                .ok_or_else(|| {
                    MantraError::Validation(format!(
                        "spatial field `{}`: sensor `{}` has no compiled output port",
                        field.id.0, sensor.id.0
                    ))
                })?;
        }
        for &endpoint in &field.endpoints {
            plan.endpoints[endpoint].output = None;
        }
    }
    plan.spatial_fields = fields;
    Ok(())
}

impl ExecutableModelPlan {
    /// The spatial field endpoint `endpoint` observes through its sensor table, if any.
    pub fn spatial_field_of_endpoint(&self, endpoint: usize) -> Option<&CompiledSpatialField> {
        self.spatial_fields
            .iter()
            .find(|field| field.endpoints.contains(&endpoint))
    }

    /// The output port a record of endpoint `endpoint` reads, for an endpoint that observes a
    /// spatial field: the sensor whose code is `selector` (the record's selector value, `None`
    /// when the record carries none). `Ok(None)` for every other endpoint. A missing selector or a
    /// code the table does not declare is refused by name.
    pub fn spatial_sensor_output(
        &self,
        endpoint: usize,
        selector: Option<f64>,
        record: impl std::fmt::Display,
    ) -> Result<Option<usize>> {
        let Some(field) = self.spatial_field_of_endpoint(endpoint) else {
            return Ok(None);
        };
        let Some(selector_id) = &field.selector else {
            return Ok(Some(field.sensors[0].output));
        };
        let declared = || {
            field
                .sensors
                .iter()
                .map(|s| format!("{} ({})", s.code, s.id.0))
                .collect::<Vec<_>>()
                .join(", ")
        };
        let Some(code) = selector else {
            return Err(MantraError::Validation(format!(
                "{record} observes spatial field `{}` but carries no `{}` record value to select \
its sensor; the table declares {}",
                field.id.0,
                selector_id.0,
                declared()
            )));
        };
        field
            .sensors
            .iter()
            .find(|sensor| sensor.code as f64 == code)
            .map(|sensor| Some(sensor.output))
            .ok_or_else(|| {
                MantraError::Validation(format!(
                    "{record} selects sensor {code} of spatial field `{}`, which its table does \
not declare; the table declares {}",
                    field.id.0,
                    declared()
                ))
            })
    }

    /// The refusal for a path that reads endpoint `endpoint`'s prediction without a record, when
    /// it observes a spatial field through its sensor table.
    pub fn spatial_sensor_refusal(&self, endpoint: usize, path: &str) -> Option<MantraError> {
        self.spatial_field_of_endpoint(endpoint).map(|field| {
            MantraError::Unsupported(format!(
                "endpoint `{}` observes spatial field `{}` through the sensor each record selects, \
which {path} does not read (issue #22, slice 1)",
                self.endpoints[endpoint].id.0, field.id.0
            ))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{load_model_package, scientific_model_semantic_hash, CompiledComponent};

    fn package(cells: usize) -> Value {
        json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "capability_requirements": ["pk.generic_ode"],
            "data_bindings": [],
            "extensions": {},
            "scientific_model": {
                "id": "field",
                "parameters": [
                    {"id": "D", "role": "structural", "domain": "positive",
                     "unit": {"symbol": "cm2/h"}, "value": 0.05},
                    {"id": "K", "role": "structural", "domain": "positive",
                     "unit": {"symbol": "1/h"}, "value": 0.2},
                    {"id": "SD", "role": "residual", "domain": "nonnegative",
                     "unit": {"symbol": "mg/L"}, "value": 0.05},
                ],
                "random_effects": [],
                "individual_parameters": [],
                "components": [],
                "endpoints": [{
                    "id": "C", "component": "FIELD", "unit": {"symbol": "mg/L"},
                    "prediction": {"output": {"id": "C_FIELD"}},
                    "likelihood": {"kind": "additive_normal", "sigma_add": "SD"},
                }],
                "spatial_fields": [{
                    "id": "FIELD",
                    "unit": {"symbol": "mg/L"},
                    "domain": {"dimension": 1, "geometry": "planar",
                               "extent": {"kind": "fixed", "length": 2.0},
                               "unit": {"symbol": "cm"}},
                    "mesh": {"kind": "uniform_cell_centred", "cells": cells},
                    "diffusivity": {"op": "fixed", "id": "D"},
                    "reaction": {"op": "negate", "arg": {"op": "multiply", "args": [
                        {"op": "fixed", "id": "K"}, {"op": "state", "id": "FIELD"}]}},
                    "initial": {"kind": "polynomial", "coefficients": [1.0, 2.0]},
                    "boundaries": {"left": {"kind": "zero_flux"},
                                   "right": {"kind": "dirichlet",
                                             "value": {"op": "constant", "value": 0.5}}},
                    "sensors": {"output": "C_FIELD", "selector": "sensor", "sensors": [
                        {"id": "MID", "code": 1, "location": {"kind": "point", "x": 1.1}},
                        {"id": "LEFT", "code": 2,
                         "location": {"kind": "region", "from": 0.0, "to": 0.5}},
                    ]},
                }],
            }
        })
    }

    fn load(value: &Value) -> crate::ModelPackage {
        load_model_package(&serde_json::to_vec(value).unwrap())
            .unwrap()
            .package
    }

    #[test]
    fn a_package_without_a_field_keeps_its_bytes_and_hash() {
        let bytes = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap();
        let original: Value = serde_json::from_slice(&bytes).unwrap();
        let loaded = load_model_package(&bytes).unwrap().package;
        assert!(loaded.scientific_model.spatial_fields.is_empty());
        let written = serde_json::to_value(&loaded).unwrap();
        assert!(written["scientific_model"].get("spatial_fields").is_none());
        assert_eq!(written, original);
    }

    #[test]
    fn the_mesh_is_part_of_the_hashed_law() {
        let coarse = load(&package(8));
        let fine = load(&package(16));
        let hash =
            |p: &crate::ModelPackage| scientific_model_semantic_hash(&p.scientific_model).unwrap();
        assert_ne!(hash(&coarse), hash(&fine));
        assert_eq!(hash(&coarse), hash(&load(&package(8))));
        // So is a sensor's position.
        let mut moved = package(8);
        moved["scientific_model"]["spatial_fields"][0]["sensors"]["sensors"][0]["location"]["x"] =
            json!(1.2);
        assert_ne!(hash(&coarse), hash(&load(&moved)));
    }

    #[test]
    fn lowering_writes_cells_typed_constants_and_one_port_per_sensor() {
        let plan = load(&package(8)).compile().unwrap();
        let CompiledComponent::GenericOde(ode) = &plan.kernel else {
            panic!("a field lowers to a generic_ode");
        };
        assert_eq!(ode.compartments.len(), 8);
        assert_eq!(ode.compartments[3].0, "__field::FIELD::0003");
        // The domain length is never a parameter: the cell width is a typed constant.
        assert!(plan.fixed_parameter_ids.iter().all(|id| id.0 != "L"));
        let field = &plan.spatial_fields[0];
        assert_eq!((field.cells, field.length), (8, 2.0));
        assert_eq!(field.endpoints, vec![0]);
        assert!(plan.endpoints[0].output.is_none());
        assert!(plan.endpoints[0].compartment_index.is_none());
        // dx = 0.25 cm; centres 0.125, 0.375, ...: x = 1.1 sits between cells 3 (1.125 is cell 4)
        // and 4: theta = (1.1 - 0.875) / 0.25 = 0.9.
        let mid = &field.sensors[0];
        assert_eq!(mid.weights.len(), 2);
        assert_eq!(mid.weights[0].0, 3);
        assert!((mid.weights[0].1 - 0.1).abs() < 1e-12);
        assert!((mid.weights[1].1 - 0.9).abs() < 1e-12);
        // [0, 0.5] covers cells 0 and 1 equally.
        assert_eq!(field.sensors[1].weights, vec![(0, 0.5), (1, 0.5)]);
        // The exact cell average of 1 + 2 s over cell 0, s in [0, 1/8]: 1 + 1/8.
        let model = &plan.model;
        assert!((model.spatial_fields[0].initial_average(0, 8) - 1.125).abs() < 1e-15);
        // The selector reaches a sensor's port by code, and an undeclared code is refused.
        assert_eq!(
            plan.spatial_sensor_output(0, Some(2.0), "r").unwrap(),
            Some(field.sensors[1].output)
        );
        let error = plan
            .spatial_sensor_output(0, Some(4.0), "the record")
            .unwrap_err()
            .to_string();
        assert!(error.contains("selects sensor 4"), "{error}");
        // The authored model is what the plan carries.
        assert!(model.components.is_empty());
    }

    #[test]
    fn a_composition_child_and_a_legacy_package_refuse_a_field() {
        let mut legacy = package(8);
        legacy["schema_version"] = json!("mantra.model-package/v1alpha4");
        let error = load_model_package(&serde_json::to_vec(&legacy).unwrap())
            .unwrap_err()
            .to_string();
        assert!(error.contains("cannot declare spatial fields"), "{error}");
        let child = load(&package(8));
        let error = crate::composition::flatten::check_supported("pk", &child.scientific_model)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("child pk declares spatial_fields"),
            "{error}"
        );
    }

    fn compile(value: &Value) -> Result<crate::ExecutableModelPlan> {
        load_model_package(&serde_json::to_vec(value).unwrap())?
            .package
            .compile()
    }

    /// `package(8)` with `edit` applied to its field, refused naming `needle`.
    fn refused(edit: impl FnOnce(&mut Value), needle: &str) {
        let mut document = package(8);
        edit(&mut document["scientific_model"]["spatial_fields"][0]);
        let error = compile(&document).expect_err(needle).to_string();
        assert!(error.contains(needle), "expected `{needle}` in: {error}");
    }

    #[test]
    fn what_a_field_cannot_declare_is_refused_by_name() {
        refused(
            |f| f["domain"]["extent"]["length"] = json!(0.0),
            "the domain length must be a positive finite number",
        );
        refused(
            |f| f["diffusivity"] = json!({"op": "state", "id": "FIELD"}),
            "reads the state `FIELD`",
        );
        refused(
            |f| {
                f["reaction"] = json!({"op": "negate", "arg": {"op": "state", "id": "OTHER"}});
            },
            "a reaction reads only its own field's local value",
        );
        refused(
            |f| f["initial"] = json!({"kind": "polynomial", "coefficients": []}),
            "at least one coefficient",
        );
        refused(
            |f| f["initial"] = json!({"kind": "polynomial", "coefficients": [-1.0]}),
            "a field starts non-negative",
        );
        refused(
            |f| f["sensors"]["sensors"] = json!([]),
            "declares no sensor",
        );
        refused(
            |f| {
                f["sensors"].as_object_mut().unwrap().remove("selector");
            },
            "needs a `selector` record value",
        );
        refused(
            |f| f["sensors"]["sensors"][1]["id"] = json!("MID"),
            "sensor `MID` is declared twice",
        );
        refused(
            |f| f["sensors"]["sensors"][1]["code"] = json!(1),
            "sensor code 1 is declared twice",
        );
        refused(
            |f| f["sensors"]["sensors"][0]["location"]["x"] = json!(2.5),
            "outside the domain [0, 2] cm",
        );
        refused(
            |f| f["sensors"]["sensors"][1]["location"]["to"] = json!(3.0),
            "outside the domain",
        );
        refused(
            |f| {
                f["sensors"]["sensors"][1]["location"] =
                    json!({"kind": "region", "from": 0.5, "to": 0.2});
            },
            "which is empty",
        );
    }

    #[test]
    fn a_field_is_the_model_s_one_component_and_owns_its_ports() {
        // Beside another structural component.
        let mut beside = package(8);
        beside["scientific_model"]["components"] = json!([{
            "kind": "generic_ode", "id": "PK", "compartments": ["A"],
            "derivatives": [{"op": "negate", "arg": {"op": "state", "id": "A"}}],
            "dosing": {"mode": "direct", "dose_compartment": "A"}
        }]);
        let error = compile(&beside).unwrap_err().to_string();
        assert!(error.contains("cannot be declared beside"), "{error}");
        // Two fields.
        let mut two = package(8);
        let field = two["scientific_model"]["spatial_fields"][0].clone();
        two["scientific_model"]["spatial_fields"]
            .as_array_mut()
            .unwrap()
            .push(field);
        let error = compile(&two).unwrap_err().to_string();
        assert!(error.contains("declares 2 spatial fields"), "{error}");
        // A sensor table's output that an interface port already names.
        let mut shared = package(8);
        shared["scientific_model"]["interface"] = json!({"outputs": [
            {"id": "C_FIELD", "expression": {"op": "fixed", "id": "K"}}
        ]});
        let error = compile(&shared).unwrap_err().to_string();
        assert!(
            error.contains("is also an interface output port"),
            "{error}"
        );
    }

    #[test]
    fn a_reader_with_no_record_is_refused_and_a_wall_side_sensor_reads_its_cell() {
        let plan = compile(&package(8)).unwrap();
        let error = plan
            .spatial_sensor_refusal(0, "the population prediction")
            .expect("the sensor endpoint")
            .to_string();
        assert!(
            error.contains("which the population prediction does not read"),
            "{error}"
        );
        assert!(crate::spatial_fields::is_synthetic(&SemanticId(
            "__field::FIELD::0000".into()
        )));
        // Between the wall and the first centre (0.125 cm) a zero-flux wall's face value is the
        // cell's own: the read is cell 0 alone, at weight one.
        let mut wall = package(8);
        wall["scientific_model"]["spatial_fields"][0]["sensors"]["sensors"][0]["location"]["x"] =
            json!(0.05);
        let plan = compile(&wall).unwrap();
        let weights = &plan.spatial_fields[0].sensors[0].weights;
        assert!(weights.iter().all(|(cell, _)| *cell == 0), "{weights:?}");
        let total: f64 = weights.iter().map(|(_, w)| w).sum();
        assert!((total - 1.0).abs() < 1e-15, "{weights:?}");
    }
}

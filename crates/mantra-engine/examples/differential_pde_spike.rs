//! Research spike E2 of issue #22: a bounded one-dimensional reaction-diffusion equation,
//! `u_t = D u_xx + R(u, p)` on `[0, L]`, lowered offline to an ordinary `generic_ode` package of
//! cell-centred finite volumes (the generator in `lowering` below), solved and differentiated by
//! the engine as it stands, and checked against `mantra_reference::pde`'s closed forms.
//!
//! Writes `validation/differential_classes/reports/pde.json` and a few generated packages under
//! `validation/differential_classes/fixtures/pde/`. No production code is changed: the lowering
//! is the spike's own, and a production slice would move it into compilation.
//!
//!     cargo run --release -p mantra-engine --example differential_pde_spike [-- ROOT]
//!
//! `--cost-one CELLS METHOD LINEAR ORDER` is the child mode the cost section runs under
//! `/usr/bin/time -l` to read each solve's peak resident memory.

use std::path::{Path, PathBuf};
use std::time::Instant;

use mantra_data::{compile_event_document, CanonicalEventDocument, SubjectEvents};
use mantra_engine::{
    simulate_subject, simulate_subject_with_second_order_sensitivities,
    simulate_subject_with_sensitivities,
};
use mantra_model::{
    eigen::symmetric_eigen, load_model_package, ExecutableModelPlan, GenericOdeBackendChoice,
    GenericOdeLinearSolver, GenericOdeSolverMethod, GenericOdeSolverPolicy,
};
use mantra_reference::pde::{
    robin_decay_steady_state, robin_decay_steady_state_average, Consumption, HeatSeries,
    ManufacturedSmoothstep,
};
use mantra_types::math;
use serde_json::{json, Value};

use lowering::{Boundary, InitialField, Manufactured, Observation, Reaction, Spec};

/// The offline lowering: a declared field problem to a `mantra.model-package/v1alpha5` package
/// with one `generic_ode` component of `cells` states, the cell averages `u_i` on a uniform mesh
/// of width `dx = L / cells`, centres `x_i = (i + 1/2) dx`.
///
/// Each cell's derivative is the flux balance `(F_{i-1/2} - F_{i+1/2}) / dx + R(u_i) + S_i(t)`,
/// with `F` the flux in `+x`: an interior face carries `-D (u_{i+1} - u_i) / dx`; a zero-flux face
/// none; a Dirichlet face `-D (g - u)/(dx/2)` across the half cell; a Robin face, whose inward
/// flux is `h (u_ext - u_b)`, the series resistance `(u_ext - u) / (1/h + dx / (2 D))` (the
/// boundary value `u_b` eliminated). A point observation interpolates linearly between centres
/// (and, inside the first or last half cell, towards the boundary value its condition implies);
/// a region average integrates the piecewise-constant cell values. Both are declared outputs, a
/// linear combination of states with parameter-valued weights only at a Robin boundary.
mod lowering {
    use serde_json::{json, Value};

    #[derive(Debug, Clone, Copy, PartialEq)]
    pub enum Boundary {
        ZeroFlux,
        Dirichlet {
            value: f64,
        },
        /// Transfer coefficient the parameter `H`, exterior value a literal.
        Robin {
            exterior: f64,
        },
    }

    impl Boundary {
        pub fn label(self) -> String {
            match self {
                Self::ZeroFlux => "zero_flux".into(),
                Self::Dirichlet { value } => format!("dirichlet({value})"),
                Self::Robin { exterior } => format!("robin(u_ext={exterior})"),
            }
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq)]
    pub enum Reaction {
        None,
        /// `-K u`.
        Linear,
        /// `-VMAX u / (KM + u)`.
        MichaelisMenten,
    }

    #[derive(Debug, Clone, Copy, PartialEq)]
    pub enum InitialField {
        /// `offset + amplitude (3 s^2 - 2 s^3)`, `s = x / L`.
        Smoothstep { offset: f64, amplitude: f64 },
        /// `amplitude 4 s (1 - s)`.
        Parabola { amplitude: f64 },
    }

    #[derive(Debug, Clone, PartialEq)]
    pub enum Observation {
        Point { id: String, x: f64 },
        Average { id: String, a: f64, b: f64 },
    }

    impl Observation {
        pub fn id(&self) -> &str {
            match self {
                Self::Point { id, .. } | Self::Average { id, .. } => id,
            }
        }
        pub fn point(id: &str, x: f64) -> Self {
            Self::Point { id: id.into(), x }
        }
        pub fn average(id: &str, a: f64, b: f64) -> Self {
            Self::Average {
                id: id.into(),
                a,
                b,
            }
        }
    }

    /// The source that makes `exp(-a t) (offset + g(s))` a solution (requires a smoothstep initial
    /// field of amplitude one), evaluated at each cell centre, its decay rate the parameter `A_MS`.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct Manufactured {
        pub decay_rate: f64,
    }

    #[derive(Debug, Clone)]
    pub struct Spec {
        pub cells: usize,
        pub length: f64,
        pub left: Boundary,
        pub right: Boundary,
        pub reaction: Reaction,
        pub initial: InitialField,
        pub manufactured: Option<Manufactured>,
        pub observations: Vec<Observation>,
        pub diffusivity: f64,
        pub rate: f64,
        pub vmax: f64,
        pub km: f64,
        pub transfer: f64,
        pub residual_sd: f64,
        /// A log-normal random effect on `D` with this variance (`D_i = D exp(ETA_D)`).
        pub diffusivity_variance: Option<f64>,
    }

    fn c(value: f64) -> Value {
        json!({"op": "constant", "value": value})
    }
    fn fixed(id: &str) -> Value {
        json!({"op": "fixed", "id": id})
    }
    fn add(args: Vec<Value>) -> Value {
        if args.len() == 1 {
            return args.into_iter().next().unwrap();
        }
        json!({"op": "add", "args": args})
    }
    fn mul(args: Vec<Value>) -> Value {
        json!({"op": "multiply", "args": args})
    }
    fn sub(left: Value, right: Value) -> Value {
        json!({"op": "subtract", "left": left, "right": right})
    }
    fn div(numerator: Value, denominator: Value) -> Value {
        json!({"op": "divide", "numerator": numerator, "denominator": denominator})
    }
    fn neg(arg: Value) -> Value {
        json!({"op": "negate", "arg": arg})
    }

    pub fn state_name(i: usize) -> String {
        format!("u{i:04}")
    }

    impl Spec {
        pub fn dx(&self) -> f64 {
            self.length / self.cells as f64
        }

        fn state(&self, i: usize) -> Value {
            json!({"op": "state", "id": state_name(i)})
        }

        fn diffusivity_expr(&self) -> Value {
            if self.diffusivity_variance.is_some() {
                json!({"op": "individual", "id": "D_i"})
            } else {
                fixed("D")
            }
        }

        /// `1 / dx = N / L`, in `1/cm`: the grammar has no literal with a unit, so the mesh
        /// width reaches every coefficient through the domain length `L`, a declared parameter.
        fn inv_dx(&self) -> Value {
            div(c(self.cells as f64), fixed("L"))
        }

        /// `1 / dx^2 = N^2 / L^2`.
        fn inv_dx2(&self) -> Value {
            div(
                c((self.cells * self.cells) as f64),
                mul(vec![fixed("L"), fixed("L")]),
            )
        }

        /// `1/h + dx / (2 D)`, the resistance of a Robin face.
        fn robin_resistance(&self) -> Value {
            add(vec![
                div(c(1.0), fixed("H")),
                div(
                    mul(vec![c(0.5 / self.cells as f64), fixed("L")]),
                    self.diffusivity_expr(),
                ),
            ])
        }

        /// The flux into the domain through the face at `x = 0` (`left`) or out of it at `x = L`.
        fn boundary_flux(&self, boundary: Boundary, cell: usize, inward: bool) -> Option<Value> {
            let u = self.state(cell);
            match boundary {
                Boundary::ZeroFlux => None,
                Boundary::Dirichlet { value } => {
                    let jump = if inward {
                        sub(c(value), u)
                    } else {
                        sub(u, c(value))
                    };
                    Some(mul(vec![
                        self.diffusivity_expr(),
                        c(2.0),
                        self.inv_dx(),
                        jump,
                    ]))
                }
                Boundary::Robin { exterior } => {
                    let jump = if inward {
                        sub(c(exterior), u)
                    } else {
                        sub(u, c(exterior))
                    };
                    Some(div(jump, self.robin_resistance()))
                }
            }
        }

        /// The value at the boundary its condition implies, from the adjacent cell.
        fn boundary_value(&self, boundary: Boundary, cell: usize) -> Value {
            let u = self.state(cell);
            match boundary {
                Boundary::ZeroFlux => u,
                Boundary::Dirichlet { value } => c(value),
                Boundary::Robin { exterior } => {
                    let conductance = mul(vec![self.diffusivity_expr(), c(2.0), self.inv_dx()]);
                    div(
                        add(vec![
                            mul(vec![fixed("H"), c(exterior)]),
                            mul(vec![conductance.clone(), u]),
                        ]),
                        add(vec![fixed("H"), conductance]),
                    )
                }
            }
        }

        fn centre(&self, i: usize) -> f64 {
            (i as f64 + 0.5) * self.dx()
        }

        fn profile(&self, s: f64) -> f64 {
            match self.initial {
                InitialField::Smoothstep { offset, amplitude } => {
                    offset + amplitude * s * s * (3.0 - 2.0 * s)
                }
                InitialField::Parabola { amplitude } => amplitude * 4.0 * s * (1.0 - s),
            }
        }

        /// The exact cell average of the initial field, from its antiderivative.
        pub fn initial_average(&self, i: usize) -> f64 {
            let (lo, hi) = (
                i as f64 / self.cells as f64,
                (i + 1) as f64 / self.cells as f64,
            );
            match self.initial {
                InitialField::Smoothstep { offset, amplitude } => {
                    let g = |s: f64| s * s * s - 0.5 * s * s * s * s;
                    offset + amplitude * (g(hi) - g(lo)) / (hi - lo)
                }
                InitialField::Parabola { amplitude } => {
                    let g = |s: f64| 0.5 * s * s - s * s * s / 3.0;
                    amplitude * 4.0 * (g(hi) - g(lo)) / (hi - lo)
                }
            }
        }

        fn derivative(&self, i: usize) -> Value {
            let n = self.cells;
            let u = self.state(i);
            let mut terms = Vec::new();
            let lap = self.inv_dx2();
            if i > 0 {
                terms.push(mul(vec![
                    self.diffusivity_expr(),
                    lap.clone(),
                    sub(self.state(i - 1), u.clone()),
                ]));
            } else if let Some(flux) = self.boundary_flux(self.left, 0, true) {
                terms.push(mul(vec![self.inv_dx(), flux]));
            }
            if i + 1 < n {
                terms.push(mul(vec![
                    self.diffusivity_expr(),
                    lap,
                    sub(self.state(i + 1), u.clone()),
                ]));
            } else if let Some(flux) = self.boundary_flux(self.right, n - 1, false) {
                terms.push(neg(mul(vec![self.inv_dx(), flux])));
            }
            match self.reaction {
                Reaction::None => {}
                Reaction::Linear => terms.push(neg(mul(vec![fixed("K"), u.clone()]))),
                Reaction::MichaelisMenten => terms.push(neg(div(
                    mul(vec![fixed("VMAX"), u.clone()]),
                    add(vec![fixed("KM"), u.clone()]),
                ))),
            }
            if self.manufactured.is_some() {
                terms.push(self.manufactured_source(i));
            }
            if terms.is_empty() {
                return c(0.0);
            }
            add(terms)
        }

        /// `f = -a u_m - D u_m'' - R(u_m)` at the cell centre, `u_m = exp(-a t) P(s)`.
        fn manufactured_source(&self, i: usize) -> Value {
            let s = self.centre(i) / self.length;
            let profile = self.profile(s);
            let curvature = div(c(6.0 - 12.0 * s), mul(vec![fixed("L"), fixed("L")]));
            let envelope = json!({"op": "exp", "arg": neg(mul(vec![
                fixed("A_MS"), json!({"op": "time", "unit": {"symbol": "h"}})]))});
            let field = mul(vec![envelope.clone(), c(profile)]);
            let mut terms = vec![
                neg(mul(vec![fixed("A_MS"), field.clone()])),
                neg(mul(vec![self.diffusivity_expr(), envelope, curvature])),
            ];
            match self.reaction {
                Reaction::None => {}
                Reaction::Linear => terms.push(mul(vec![fixed("K"), field])),
                Reaction::MichaelisMenten => terms.push(div(
                    mul(vec![fixed("VMAX"), field.clone()]),
                    add(vec![fixed("KM"), field]),
                )),
            }
            add(terms)
        }

        /// The output expression of an observation operator.
        pub fn observation_expr(&self, observation: &Observation) -> Value {
            let n = self.cells;
            let dx = self.dx();
            let weighted = |pairs: Vec<(f64, Value)>| {
                add(pairs
                    .into_iter()
                    .filter(|(w, _)| *w != 0.0)
                    .map(|(w, v)| if w == 1.0 { v } else { mul(vec![c(w), v]) })
                    .collect())
            };
            match observation {
                Observation::Point { x, .. } => {
                    let x = *x;
                    if x <= self.centre(0) {
                        let w = x / (0.5 * dx);
                        weighted(vec![
                            (1.0 - w, self.boundary_value(self.left, 0)),
                            (w, self.state(0)),
                        ])
                    } else if x >= self.centre(n - 1) {
                        let w = (self.length - x) / (0.5 * dx);
                        weighted(vec![
                            (1.0 - w, self.boundary_value(self.right, n - 1)),
                            (w, self.state(n - 1)),
                        ])
                    } else {
                        let j = (((x - 0.5 * dx) / dx).floor() as usize).min(n - 2);
                        let theta = (x - self.centre(j)) / dx;
                        weighted(vec![
                            (1.0 - theta, self.state(j)),
                            (theta, self.state(j + 1)),
                        ])
                    }
                }
                Observation::Average { a, b, .. } => {
                    let pairs = (0..n)
                        .filter_map(|i| {
                            let lo = i as f64 * dx;
                            let hi = lo + dx;
                            let overlap = hi.min(*b) - lo.max(*a);
                            (overlap > 1e-15 * dx).then(|| (overlap / (b - a), self.state(i)))
                        })
                        .collect();
                    weighted(pairs)
                }
            }
        }

        fn parameter(id: &str, unit: &str, value: f64, role: &str, domain: &str) -> Value {
            json!({"id": id, "role": role, "domain": domain, "unit": {"symbol": unit},
                   "value": value})
        }

        pub fn package(&self) -> Value {
            let compartments: Vec<String> = (0..self.cells).map(state_name).collect();
            let derivatives: Vec<Value> = (0..self.cells).map(|i| self.derivative(i)).collect();
            let initial: serde_json::Map<String, Value> = (0..self.cells)
                .map(|i| {
                    (
                        state_name(i),
                        json!({"source": "literal", "value": self.initial_average(i)}),
                    )
                })
                .collect();
            let mut parameters = vec![
                Self::parameter("D", "cm2/h", self.diffusivity, "structural", "positive"),
                Self::parameter("L", "cm", self.length, "structural", "positive"),
            ];
            match self.reaction {
                Reaction::None => {}
                Reaction::Linear => parameters.push(Self::parameter(
                    "K",
                    "1/h",
                    self.rate,
                    "structural",
                    "positive",
                )),
                Reaction::MichaelisMenten => {
                    parameters.push(Self::parameter(
                        "VMAX",
                        "mg/L/h",
                        self.vmax,
                        "structural",
                        "positive",
                    ));
                    parameters.push(Self::parameter(
                        "KM",
                        "mg/L",
                        self.km,
                        "structural",
                        "positive",
                    ));
                }
            }
            if matches!(self.left, Boundary::Robin { .. })
                || matches!(self.right, Boundary::Robin { .. })
            {
                parameters.push(Self::parameter(
                    "H",
                    "cm/h",
                    self.transfer,
                    "structural",
                    "positive",
                ));
            }
            if let Some(manufactured) = self.manufactured {
                parameters.push(Self::parameter(
                    "A_MS",
                    "1/h",
                    manufactured.decay_rate,
                    "structural",
                    "positive",
                ));
            }
            // Endpoints must own disjoint residual parameters: one SD per observation operator.
            for o in &self.observations {
                parameters.push(Self::parameter(
                    &format!("SD_{}", o.id()),
                    "mg/L",
                    self.residual_sd,
                    "residual",
                    "nonnegative",
                ));
            }
            let outputs: Vec<Value> = self
                .observations
                .iter()
                .map(|o| json!({"id": o.id(), "expression": self.observation_expr(o)}))
                .collect();
            let endpoints: Vec<Value> = self
                .observations
                .iter()
                .map(|o| {
                    json!({"id": o.id(), "component": "FIELD",
                           "prediction": {"output": {"id": o.id()}},
                           "likelihood": {"kind": "additive_normal",
                                          "sigma_add": format!("SD_{}", o.id())}})
                })
                .collect();
            let (random_effects, individual, capabilities) = match self.diffusivity_variance {
                Some(variance) => (
                    json!([{"id": "IIV", "effects": ["ETA_D"], "covariance": [[variance]]}]),
                    json!([{"id": "D_i", "unit": {"symbol": "cm2/h"},
                            "expression": mul(vec![fixed("D"),
                                json!({"op": "exp", "arg": {"op": "random_effect", "id": "ETA_D"}})])}]),
                    json!(["pk.generic_ode", "iiv.lognormal"]),
                ),
                None => (json!([]), json!([]), json!(["pk.generic_ode"])),
            };
            json!({
                "schema_version": "mantra.model-package/v1alpha5",
                "capability_requirements": capabilities,
                "data_bindings": [],
                "extensions": {},
                "scientific_model": {
                    "id": format!("pde-1d-{}-cells", self.cells),
                    "parameters": parameters,
                    "random_effects": random_effects,
                    "individual_parameters": individual,
                    "components": [{
                        "kind": "generic_ode",
                        "id": "FIELD",
                        "compartments": compartments,
                        "derivatives": derivatives,
                        "dosing": {"mode": "direct", "dose_compartment": state_name(0)},
                        "initial_state": initial,
                    }],
                    "endpoints": endpoints,
                    "interface": {"outputs": outputs},
                }
            })
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Shared settings.

const LENGTH: f64 = 1.0;
const DIFFUSIVITY: f64 = 0.05;
const RATE: f64 = 0.2;
const VMAX: f64 = 0.5;
const KM: f64 = 1.0;
const TRANSFER: f64 = 0.3;
const SD: f64 = 0.05;
const TIMES: [f64; 5] = [0.5, 1.0, 2.0, 4.0, 8.0];
const MESHES: [usize; 6] = [8, 16, 32, 64, 128, 256];

fn base_spec(cells: usize) -> Spec {
    Spec {
        cells,
        length: LENGTH,
        left: Boundary::ZeroFlux,
        right: Boundary::ZeroFlux,
        reaction: Reaction::Linear,
        initial: InitialField::Smoothstep {
            offset: 1.0,
            amplitude: 1.0,
        },
        manufactured: None,
        observations: convergence_observations(),
        diffusivity: DIFFUSIVITY,
        rate: RATE,
        vmax: VMAX,
        km: KM,
        transfer: TRANSFER,
        residual_sd: SD,
        diffusivity_variance: None,
    }
}

/// An interior point, a point inside the first half cell of the coarse meshes, an aligned and an
/// unaligned region, and the whole domain.
fn convergence_observations() -> Vec<Observation> {
    vec![
        Observation::point("P_0_30", 0.30 * LENGTH),
        Observation::point("P_0_02", 0.02 * LENGTH),
        Observation::average("A_0_25_0_50", 0.25 * LENGTH, 0.50 * LENGTH),
        Observation::average("A_0_13_0_71", 0.13 * LENGTH, 0.71 * LENGTH),
        Observation::average("A_ALL", 0.0, LENGTH),
    ]
}

fn compile(spec: &Spec) -> ExecutableModelPlan {
    let bytes = serde_json::to_vec(&spec.package()).unwrap();
    let plan = load_model_package(&bytes)
        .unwrap_or_else(|e| panic!("load: {e}"))
        .package
        .compile()
        .unwrap_or_else(|e| panic!("compile: {e}"));
    for (k, observation) in spec.observations.iter().enumerate() {
        assert_eq!(plan.endpoints[k].id.0, observation.id(), "endpoint order");
    }
    plan
}

fn events_document(observations: &[Observation], times: &[f64]) -> Value {
    let mut records = Vec::new();
    for &time in times {
        for (order, observation) in observations.iter().enumerate() {
            records.push(json!({
                "time": time, "order": order, "kind": "observation",
                "endpoint": observation.id(), "value": 0.0, "subject": "1",
                "source_row": records.len(),
            }));
        }
    }
    json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": records,
    })
}

fn subject(observations: &[Observation], times: &[f64]) -> SubjectEvents {
    let document: CanonicalEventDocument =
        serde_json::from_value(events_document(observations, times)).unwrap();
    compile_event_document(&document)
        .unwrap()
        .subjects
        .remove(0)
}

fn policy(
    method: GenericOdeSolverMethod,
    rtol: f64,
    atol: f64,
    backend: GenericOdeBackendChoice,
    linear: GenericOdeLinearSolver,
) -> GenericOdeSolverPolicy {
    let mut policy = GenericOdeSolverPolicy {
        value_only: method,
        first_order: method,
        backend,
        linear_solver: linear,
        ..GenericOdeSolverPolicy::default()
    };
    policy.tolerances.rtol = rtol;
    policy.tolerances.atol = atol;
    policy
}

fn exact_time() -> GenericOdeSolverPolicy {
    policy(
        GenericOdeSolverMethod::Bdf,
        1e-8,
        1e-10,
        GenericOdeBackendChoice::Auto,
        GenericOdeLinearSolver::Dense,
    )
}

fn tight_bdf() -> GenericOdeSolverPolicy {
    policy(
        GenericOdeSolverMethod::Bdf,
        1e-12,
        1e-14,
        GenericOdeBackendChoice::Integrator,
        GenericOdeLinearSolver::Dense,
    )
}

fn time_index(times: &[f64], time: f64) -> usize {
    times.iter().position(|t| *t == time).expect("record time")
}

/// `[observation][time]` values.
fn values(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    times: &[f64],
    eta: &[f64],
    policy: GenericOdeSolverPolicy,
) -> mantra_types::Result<Vec<Vec<f64>>> {
    let predictions = simulate_subject(plan, subject, eta, policy)?;
    let mut out = vec![vec![f64::NAN; times.len()]; plan.endpoints.len()];
    for p in predictions {
        out[p.endpoint][time_index(times, p.time)] = p.prediction;
    }
    Ok(out)
}

/// `[observation][time][coordinate]` derivatives in the plan's fixed coordinates followed by eta.
fn sensitivities(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    times: &[f64],
    eta: &[f64],
    policy: GenericOdeSolverPolicy,
) -> mantra_types::Result<Vec<Vec<Vec<f64>>>> {
    let rows = simulate_subject_with_sensitivities(plan, subject, eta, policy)?;
    let mut out = vec![vec![Vec::new(); times.len()]; plan.endpoints.len()];
    for row in rows {
        let mut gradient = row.fixed_log_derivatives.clone();
        gradient.extend(&row.eta_derivatives);
        out[row.prediction.endpoint][time_index(times, row.prediction.time)] = gradient;
    }
    Ok(out)
}

/// Coordinates the spike holds: the domain length (mesh geometry, a parameter only because the
/// grammar has no literal with a unit) and the manufactured solution's decay rate.
const HELD: [&str; 2] = ["L", "A_MS"];

/// The plan's fixed coordinates the analyses read, as `(column, label, parameter id)`.
fn analysis_columns(plan: &ExecutableModelPlan) -> Vec<(usize, String, String)> {
    let labels = plan.fixed_coordinate_labels();
    plan.fixed_parameter_ids
        .iter()
        .enumerate()
        .filter(|(_, id)| !HELD.contains(&id.0.as_str()))
        .map(|(c, id)| (c, labels[c].clone(), id.0.clone()))
        .collect()
}

fn column_of(plan: &ExecutableModelPlan, id: &str) -> usize {
    plan.fixed_parameter_ids
        .iter()
        .position(|p| p.0 == id)
        .unwrap_or_else(|| panic!("no coordinate {id}"))
}

fn order(coarse: f64, fine: f64) -> Option<f64> {
    (coarse > 0.0 && fine > 0.0).then(|| math::log2(coarse / fine))
}

fn max_abs(values: impl IntoIterator<Item = f64>) -> f64 {
    values.into_iter().fold(0.0, |m: f64, v| m.max(v.abs()))
}

fn timed<T>(f: impl FnOnce() -> T) -> (T, f64) {
    let start = Instant::now();
    let out = f();
    (out, start.elapsed().as_secs_f64())
}

/// Median wall time of at least `reps` runs and at least 0.2 s in total.
fn median_seconds(reps: usize, mut f: impl FnMut()) -> (f64, usize) {
    let mut samples = Vec::new();
    let start = Instant::now();
    while samples.len() < reps || (start.elapsed().as_secs_f64() < 0.2 && samples.len() < 50) {
        let (_, s) = timed(&mut f);
        samples.push(s);
    }
    samples.sort_by(f64::total_cmp);
    (samples[samples.len() / 2], samples.len())
}

// ---------------------------------------------------------------------------------------------
// Exact values for an observation operator.

enum Exact {
    Series(HeatSeries),
    Manufactured(ManufacturedSmoothstep),
}

impl Exact {
    fn at(&self, observation: &Observation, time: f64) -> f64 {
        match (self, observation) {
            (Self::Series(s), Observation::Point { x, .. }) => s.value(*x, time),
            (Self::Series(s), Observation::Average { a, b, .. }) => s.average(*a, *b, time),
            (Self::Manufactured(m), Observation::Point { x, .. }) => m.value(*x, time),
            (Self::Manufactured(m), Observation::Average { a, b, .. }) => m.average(*a, *b, time),
        }
    }
}

/// Max over times of `|model - exact|`, per observation.
fn errors(spec: &Spec, model: &[Vec<f64>], exact: &Exact, times: &[f64]) -> Vec<f64> {
    spec.observations
        .iter()
        .enumerate()
        .map(|(k, o)| {
            max_abs(
                times
                    .iter()
                    .enumerate()
                    .map(|(j, &t)| model[k][j] - exact.at(o, t)),
            )
        })
        .collect()
}

fn convergence_table(
    label: &str,
    spec_of: impl Fn(usize) -> Spec,
    exact: &Exact,
    runs: &[(&str, GenericOdeSolverPolicy, usize)],
) -> Value {
    let mut out = Vec::new();
    for &(run, solver, max_cells) in runs {
        let mut rows = Vec::new();
        let mut previous: Option<Vec<f64>> = None;
        for &cells in MESHES.iter().filter(|&&n| n <= max_cells) {
            let spec = spec_of(cells);
            let plan = compile(&spec);
            let subject = subject(&spec.observations, &TIMES);
            let (model, seconds) = timed(|| values(&plan, &subject, &TIMES, &[], solver));
            let model = model.unwrap_or_else(|e| panic!("{label} {run} {cells}: {e}"));
            let err = errors(&spec, &model, exact, &TIMES);
            let orders: Vec<Option<f64>> = match &previous {
                Some(p) => p.iter().zip(&err).map(|(a, b)| order(*a, *b)).collect(),
                None => vec![None; err.len()],
            };
            let by_observation: serde_json::Map<String, Value> = spec
                .observations
                .iter()
                .enumerate()
                .map(|(k, o)| {
                    (
                        o.id().to_string(),
                        json!({"max_abs_error": err[k], "observed_order": orders[k]}),
                    )
                })
                .collect();
            println!(
                "  {label:<28} {run:<22} N={cells:<4} errors {}",
                err.iter()
                    .map(|e| format!("{e:9.2e}"))
                    .collect::<Vec<_>>()
                    .join(" ")
            );
            rows.push(json!({"cells": cells, "dx": spec.dx(), "seconds": seconds,
                             "observations": by_observation}));
            previous = Some(err);
        }
        out.push(json!({"run": run, "rows": rows}));
    }
    json!({"case": label, "runs": out})
}

// ---------------------------------------------------------------------------------------------
// Sections.

fn compile_section(root: &Path) -> Value {
    println!("[compile] lowering and compiling, writing sample packages");
    let dir = root.join("validation/differential_classes/fixtures/pde");
    std::fs::create_dir_all(&dir).unwrap();
    let mut cases = Vec::new();
    let samples: Vec<(&str, Spec)> = vec![
        ("zero_flux_linear", base_spec(16)),
        (
            "dirichlet_linear",
            Spec {
                left: Boundary::Dirichlet { value: 0.0 },
                right: Boundary::Dirichlet { value: 0.0 },
                initial: InitialField::Parabola { amplitude: 2.0 },
                ..base_spec(16)
            },
        ),
        (
            "robin_zero_flux_michaelis_menten",
            Spec {
                left: Boundary::Robin { exterior: 2.0 },
                reaction: Reaction::MichaelisMenten,
                ..base_spec(16)
            },
        ),
        (
            "zero_flux_michaelis_menten_manufactured",
            Spec {
                reaction: Reaction::MichaelisMenten,
                manufactured: Some(Manufactured { decay_rate: 0.3 }),
                ..base_spec(16)
            },
        ),
    ];
    for (name, spec) in &samples {
        let package = spec.package();
        let text = serde_json::to_string_pretty(&package).unwrap() + "\n";
        std::fs::write(dir.join(format!("{name}_16.model.json")), &text).unwrap();
        let plan = compile(spec);
        let notices: Vec<Value> = plan
            .compilation_notices()
            .iter()
            .map(|n| serde_json::to_value(n).unwrap())
            .collect();
        cases.push(json!({
            "case": name,
            "cells": spec.cells,
            "left": spec.left.label(), "right": spec.right.label(),
            "package_bytes": text.len(),
            "fixed_coordinates": plan.fixed_coordinate_labels(),
            "integrated_under_auto": plan.is_numerically_integrated(GenericOdeBackendChoice::Auto),
            "compilation_notices": notices,
        }));
    }
    let events = events_document(&convergence_observations(), &TIMES);
    std::fs::write(
        dir.join("convergence.events.json"),
        serde_json::to_string_pretty(&events).unwrap() + "\n",
    )
    .unwrap();
    // Package size and compile time as the mesh grows.
    let mut growth = Vec::new();
    for cells in [16, 64, 256, 1024] {
        let spec = Spec {
            reaction: Reaction::MichaelisMenten,
            ..base_spec(cells)
        };
        let (bytes, gen_s) = timed(|| serde_json::to_vec(&spec.package()).unwrap());
        let (plan, compile_s) = timed(|| {
            load_model_package(&bytes)
                .unwrap()
                .package
                .compile()
                .unwrap()
        });
        drop(plan);
        println!(
            "  N={cells:<5} package {} bytes, compile {compile_s:.3} s",
            bytes.len()
        );
        growth.push(json!({"cells": cells, "package_bytes": bytes.len(),
                           "generate_seconds": gen_s, "compile_seconds": compile_s}));
    }
    json!({"samples": cases, "growth": growth,
           "fixtures": "validation/differential_classes/fixtures/pde/"})
}

fn convergence_section() -> Value {
    println!("[convergence] spatial error against the closed forms");
    let exponential = exact_time();
    let integrator = tight_bdf();
    let neumann = Exact::Series(HeatSeries::zero_flux_smoothstep(
        LENGTH,
        DIFFUSIVITY,
        RATE,
        1.0,
        1.0,
    ));
    let zero_flux = convergence_table(
        "zero_flux_linear_decay",
        base_spec,
        &neumann,
        &[
            ("matrix_exponential", exponential, 256),
            ("bdf_rtol1e-12_atol1e-14", integrator, 128),
        ],
    );
    let dirichlet_exact = Exact::Series(HeatSeries::dirichlet_parabola(
        LENGTH,
        DIFFUSIVITY,
        RATE,
        2.0,
    ));
    let dirichlet_spec = |cells| Spec {
        left: Boundary::Dirichlet { value: 0.0 },
        right: Boundary::Dirichlet { value: 0.0 },
        initial: InitialField::Parabola { amplitude: 2.0 },
        ..base_spec(cells)
    };
    let dirichlet = convergence_table(
        "dirichlet_linear_decay",
        dirichlet_spec,
        &dirichlet_exact,
        &[
            ("matrix_exponential", exponential, 256),
            ("bdf_rtol1e-12_atol1e-14", integrator, 128),
        ],
    );
    let manufactured_exact = Exact::Manufactured(ManufacturedSmoothstep {
        length: LENGTH,
        diffusivity: DIFFUSIVITY,
        decay_rate: 0.3,
        offset: 1.0,
        consumption: Consumption::MichaelisMenten { vmax: VMAX, km: KM },
    });
    let manufactured_spec = |cells| Spec {
        reaction: Reaction::MichaelisMenten,
        manufactured: Some(Manufactured { decay_rate: 0.3 }),
        ..base_spec(cells)
    };
    let manufactured = convergence_table(
        "manufactured_michaelis_menten_source",
        manufactured_spec,
        &manufactured_exact,
        &[("bdf_rtol1e-12_atol1e-14", integrator, 256)],
    );
    // Robin at x = 0, zero flux at L, linear decay: the steady state, reached at t = 400 h (every
    // transient decays at least as exp(-K t)).
    let steady_times = [400.0];
    let mut robin_rows = Vec::new();
    let mut previous: Option<Vec<f64>> = None;
    for &cells in &MESHES {
        let spec = Spec {
            left: Boundary::Robin { exterior: 2.0 },
            ..base_spec(cells)
        };
        let plan = compile(&spec);
        let subject = subject(&spec.observations, &steady_times);
        let model = values(&plan, &subject, &steady_times, &[], exponential).unwrap();
        let err: Vec<f64> = spec
            .observations
            .iter()
            .enumerate()
            .map(|(k, o)| {
                let exact = match o {
                    Observation::Point { x, .. } => {
                        robin_decay_steady_state(LENGTH, DIFFUSIVITY, RATE, TRANSFER, 2.0, *x)
                    }
                    Observation::Average { a, b, .. } => robin_decay_steady_state_average(
                        LENGTH,
                        DIFFUSIVITY,
                        RATE,
                        TRANSFER,
                        2.0,
                        *a,
                        *b,
                    ),
                };
                (model[k][0] - exact).abs()
            })
            .collect();
        let orders: Vec<Option<f64>> = match &previous {
            Some(p) => p.iter().zip(&err).map(|(a, b)| order(*a, *b)).collect(),
            None => vec![None; err.len()],
        };
        println!(
            "  robin_steady_state           matrix_exponential     N={cells:<4} errors {}",
            err.iter()
                .map(|e| format!("{e:9.2e}"))
                .collect::<Vec<_>>()
                .join(" ")
        );
        let by_observation: serde_json::Map<String, Value> = spec
            .observations
            .iter()
            .enumerate()
            .map(|(k, o)| {
                (
                    o.id().to_string(),
                    json!({"max_abs_error": err[k], "observed_order": orders[k]}),
                )
            })
            .collect();
        robin_rows.push(json!({"cells": cells, "dx": spec.dx(), "observations": by_observation}));
        previous = Some(err);
    }
    json!({
        "settings": {"length_cm": LENGTH, "D_cm2_per_h": DIFFUSIVITY, "K_per_h": RATE,
                     "VMAX": VMAX, "KM": KM, "H_cm_per_h": TRANSFER, "times_h": TIMES,
                     "error": "max over the record times of |prediction - closed form|"},
        "cases": [zero_flux, dirichlet, manufactured,
                  {"case": "robin_left_zero_flux_right_linear_decay_steady_state",
                   "time_h": 400.0, "exterior": 2.0,
                   "runs": [{"run": "matrix_exponential", "rows": robin_rows}]}],
    })
}

fn time_tolerance_section() -> Value {
    println!("[time] time-tolerance error at a fixed mesh (N = 64)");
    let cells = 64;
    let mut out = Vec::new();
    // Linear: the matrix exponential is the semi-discrete system's exact solution in time.
    let spec = base_spec(cells);
    let plan = compile(&spec);
    let subject_events = subject(&spec.observations, &TIMES);
    let reference = values(&plan, &subject_events, &TIMES, &[], exact_time()).unwrap();
    let series = Exact::Series(HeatSeries::zero_flux_smoothstep(
        LENGTH,
        DIFFUSIVITY,
        RATE,
        1.0,
        1.0,
    ));
    let spatial = max_abs(errors(&spec, &reference, &series, &TIMES));
    let mut rows = Vec::new();
    for rtol in [1e-4, 1e-6, 1e-8, 1e-10, 1e-12] {
        let solver = policy(
            GenericOdeSolverMethod::Bdf,
            rtol,
            rtol * 1e-2,
            GenericOdeBackendChoice::Integrator,
            GenericOdeLinearSolver::Dense,
        );
        let (model, seconds) = timed(|| values(&plan, &subject_events, &TIMES, &[], solver));
        let model = model.unwrap();
        let err = max_abs(
            model
                .iter()
                .flatten()
                .zip(reference.iter().flatten())
                .map(|(a, b)| a - b),
        );
        println!("  linear  rtol {rtol:7.0e}  time error {err:9.2e}  (spatial {spatial:9.2e})");
        rows.push(json!({"rtol": rtol, "atol": rtol * 1e-2,
                         "max_abs_error_vs_matrix_exponential": err, "seconds": seconds}));
    }
    out.push(json!({"case": "zero_flux_linear_decay", "cells": cells,
                    "reference": "matrix exponential of the same 64-cell system (exact in time)",
                    "spatial_error_at_this_mesh": spatial, "rows": rows}));
    // Michaelis-Menten with the manufactured source: against the same mesh at rtol 1e-13.
    let spec = Spec {
        reaction: Reaction::MichaelisMenten,
        manufactured: Some(Manufactured { decay_rate: 0.3 }),
        ..base_spec(cells)
    };
    let plan = compile(&spec);
    let reference_policy = policy(
        GenericOdeSolverMethod::Bdf,
        1e-13,
        1e-15,
        GenericOdeBackendChoice::Integrator,
        GenericOdeLinearSolver::Dense,
    );
    let reference = values(&plan, &subject_events, &TIMES, &[], reference_policy).unwrap();
    let manufactured = Exact::Manufactured(ManufacturedSmoothstep {
        length: LENGTH,
        diffusivity: DIFFUSIVITY,
        decay_rate: 0.3,
        offset: 1.0,
        consumption: Consumption::MichaelisMenten { vmax: VMAX, km: KM },
    });
    let spatial = max_abs(errors(&spec, &reference, &manufactured, &TIMES));
    let mut rows = Vec::new();
    for rtol in [1e-4, 1e-6, 1e-8, 1e-10, 1e-12] {
        let solver = policy(
            GenericOdeSolverMethod::Bdf,
            rtol,
            rtol * 1e-2,
            GenericOdeBackendChoice::Integrator,
            GenericOdeLinearSolver::Dense,
        );
        let (model, seconds) = timed(|| values(&plan, &subject_events, &TIMES, &[], solver));
        let model = model.unwrap();
        let err = max_abs(
            model
                .iter()
                .flatten()
                .zip(reference.iter().flatten())
                .map(|(a, b)| a - b),
        );
        println!("  MM+src  rtol {rtol:7.0e}  time error {err:9.2e}  (spatial {spatial:9.2e})");
        rows.push(json!({"rtol": rtol, "atol": rtol * 1e-2,
                         "max_abs_error_vs_rtol_1e-13": err, "seconds": seconds}));
    }
    out.push(
        json!({"case": "manufactured_michaelis_menten_source", "cells": cells,
                    "reference": "bdf at rtol 1e-13, atol 1e-15 on the same mesh",
                    "spatial_error_at_this_mesh": spatial, "rows": rows}),
    );
    json!({"cases": out})
}

fn conservation_section() -> Value {
    println!("[conservation] total amount under zero flux, no reaction");
    let times: Vec<f64> = vec![0.1, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0];
    let observations = vec![Observation::average("A_ALL", 0.0, LENGTH)];
    let exact_mean = 1.5;
    let mut rows = Vec::new();
    for cells in [16, 64, 128] {
        let spec = Spec {
            reaction: Reaction::None,
            observations: observations.clone(),
            ..base_spec(cells)
        };
        let initial_mean: f64 =
            (0..cells).map(|i| spec.initial_average(i)).sum::<f64>() / cells as f64;
        let plan = compile(&spec);
        let subject_events = subject(&observations, &times);
        let runs = [
            ("matrix_exponential", exact_time()),
            (
                "bdf_rtol1e-4_atol1e-6",
                policy(
                    GenericOdeSolverMethod::Bdf,
                    1e-4,
                    1e-6,
                    GenericOdeBackendChoice::Integrator,
                    GenericOdeLinearSolver::Dense,
                ),
            ),
            (
                "bdf_default_rtol1e-8_atol1e-10",
                policy(
                    GenericOdeSolverMethod::Bdf,
                    1e-8,
                    1e-10,
                    GenericOdeBackendChoice::Integrator,
                    GenericOdeLinearSolver::Dense,
                ),
            ),
            ("bdf_rtol1e-12_atol1e-14", tight_bdf()),
            (
                "bdf_default_sparse",
                policy(
                    GenericOdeSolverMethod::Bdf,
                    1e-8,
                    1e-10,
                    GenericOdeBackendChoice::Integrator,
                    GenericOdeLinearSolver::Sparse,
                ),
            ),
        ];
        for (run, solver) in runs {
            let model = values(&plan, &subject_events, &times, &[], solver).unwrap();
            let drift = max_abs(model[0].iter().map(|m| (m - exact_mean) / exact_mean));
            println!("  N={cells:<4} {run:<32} max relative drift {drift:9.2e}");
            rows.push(
                json!({"cells": cells, "run": run, "max_relative_drift": drift,
                             "initial_discrete_mean_minus_exact": initial_mean - exact_mean}),
            );
        }
    }
    json!({"times_h": times, "exact_mean": exact_mean, "rows": rows})
}

fn relative_error(engine: f64, reference: f64, scale: f64) -> f64 {
    (engine - reference).abs() / scale.max(1e-300)
}

/// Engine first-order sensitivities against central differences in the chart coordinate.
fn sensitivity_check(
    label_case: &str,
    spec: &Spec,
    solver: GenericOdeSolverPolicy,
    fd_solver: GenericOdeSolverPolicy,
    step: f64,
) -> Value {
    let plan = compile(spec);
    let subject_events = subject(&spec.observations, &TIMES);
    let eta = vec![0.0; plan.eta_dimension()];
    let (engine, seconds) = timed(|| sensitivities(&plan, &subject_events, &TIMES, &eta, solver));
    let engine = engine.unwrap();
    let mut per_coordinate = Vec::new();
    for (c, label, id) in analysis_columns(&plan) {
        let shifted = |sign: f64| {
            let mut s = spec.clone();
            let factor = math::exp(sign * step);
            match id.as_str() {
                "D" => s.diffusivity *= factor,
                "K" => s.rate *= factor,
                "VMAX" => s.vmax *= factor,
                "KM" => s.km *= factor,
                "H" => s.transfer *= factor,
                other => panic!("unexpected coordinate {other}"),
            }
            values(&compile(&s), &subject_events, &TIMES, &eta, fd_solver).unwrap()
        };
        let (plus, minus) = (shifted(1.0), shifted(-1.0));
        let scale = max_abs(engine.iter().flatten().map(|g| g[c]));
        let mut worst = 0.0_f64;
        for k in 0..spec.observations.len() {
            for j in 0..TIMES.len() {
                let fd = (plus[k][j] - minus[k][j]) / (2.0 * step);
                worst = worst.max(relative_error(engine[k][j][c], fd, scale));
            }
        }
        println!(
            "  {label_case:<44} d/d{label:<10} max |engine - FD| / max|engine| = {worst:9.2e}"
        );
        per_coordinate.push(json!({"coordinate": label,
                                   "max_abs_derivative": scale,
                                   "max_error_relative_to_largest_derivative": worst}));
    }
    json!({"case": label_case, "cells": spec.cells, "fd_step_in_chart": step,
           "engine_seconds": seconds, "coordinates": per_coordinate})
}

fn sensitivity_section() -> Value {
    println!("[sensitivities] engine against central differences and the closed form");
    let mut out = Vec::new();
    let linear = base_spec(32);
    out.push(sensitivity_check(
        "zero_flux_linear (matrix exponential)",
        &linear,
        exact_time(),
        exact_time(),
        1e-5,
    ));
    out.push(sensitivity_check(
        "zero_flux_linear (bdf rtol 1e-12)",
        &linear,
        tight_bdf(),
        tight_bdf(),
        1e-4,
    ));
    let mm = Spec {
        reaction: Reaction::MichaelisMenten,
        ..base_spec(32)
    };
    out.push(sensitivity_check(
        "zero_flux_michaelis_menten (bdf rtol 1e-12)",
        &mm,
        tight_bdf(),
        tight_bdf(),
        1e-4,
    ));
    let robin = Spec {
        left: Boundary::Robin { exterior: 2.0 },
        right: Boundary::Dirichlet { value: 0.5 },
        reaction: Reaction::MichaelisMenten,
        ..base_spec(32)
    };
    out.push(sensitivity_check(
        "robin_dirichlet_michaelis_menten (bdf 1e-12)",
        &robin,
        tight_bdf(),
        tight_bdf(),
        1e-4,
    ));
    out.push(sensitivity_check(
        "robin_dirichlet_michaelis_menten (sparse)",
        &robin,
        policy(
            GenericOdeSolverMethod::Bdf,
            1e-12,
            1e-14,
            GenericOdeBackendChoice::Integrator,
            GenericOdeLinearSolver::Sparse,
        ),
        tight_bdf(),
        1e-4,
    ));

    // The engine's D-derivative against the closed form's, which carries the mesh's error too.
    let mut analytic = Vec::new();
    for cells in [16, 32, 64, 128] {
        let spec = base_spec(cells);
        let plan = compile(&spec);
        let subject_events = subject(&spec.observations, &TIMES);
        let engine = sensitivities(&plan, &subject_events, &TIMES, &[], exact_time()).unwrap();
        let (cd, ck) = (column_of(&plan, "D"), column_of(&plan, "K"));
        let series = HeatSeries::zero_flux_smoothstep(LENGTH, DIFFUSIVITY, RATE, 1.0, 1.0);
        let mut worst_d = 0.0_f64;
        let mut worst_k = 0.0_f64;
        let mut all_d = 0.0_f64;
        for (k, o) in spec.observations.iter().enumerate() {
            for (j, &t) in TIMES.iter().enumerate() {
                let (dd, dk) = match o {
                    Observation::Point { x, .. } => {
                        (series.d_diffusivity(*x, t), series.d_decay(*x, t))
                    }
                    Observation::Average { a, b, .. } => (
                        series.d_diffusivity_average(*a, *b, t),
                        -t * series.average(*a, *b, t),
                    ),
                };
                worst_d = worst_d.max((engine[k][j][cd] - DIFFUSIVITY * dd).abs());
                worst_k = worst_k.max((engine[k][j][ck] - RATE * dk).abs());
                if o.id() == "A_ALL" {
                    all_d = all_d.max(engine[k][j][cd].abs());
                }
            }
        }
        println!(
            "  closed form N={cells:<4} |d/dlogD - exact| {worst_d:9.2e}  |d/dlogK - exact| {worst_k:9.2e}  |dA_ALL/dlogD| {all_d:9.2e}"
        );
        analytic.push(json!({"cells": cells, "max_abs_error_dlogD": worst_d,
                             "max_abs_error_dlogK": worst_k,
                             "max_abs_dA_ALL_dlogD_exact_zero": all_d}));
    }

    // Eta on D: the first-order eta derivative and the second-order eta Hessian against central
    // differences of the value and of the first-order eta derivative.
    let spec = Spec {
        reaction: Reaction::MichaelisMenten,
        diffusivity_variance: Some(0.09),
        ..base_spec(32)
    };
    let plan = compile(&spec);
    let subject_events = subject(&spec.observations, &TIMES);
    let solver = tight_bdf();
    let mut second_policy = solver;
    second_policy.second_order = GenericOdeSolverMethod::Bdf;
    let second = simulate_subject_with_second_order_sensitivities(
        &plan,
        &subject_events,
        &[0.0],
        second_policy,
    );
    let h = 1e-4;
    let first_at =
        |eta: f64| sensitivities(&plan, &subject_events, &TIMES, &[eta], solver).unwrap();
    let value_at = |eta: f64| values(&plan, &subject_events, &TIMES, &[eta], solver).unwrap();
    let (gp, gm) = (first_at(h), first_at(-h));
    let (vp, vm) = (value_at(h), value_at(-h));
    let g0 = first_at(0.0);
    let eta_column = plan.fixed_parameter_ids.len();
    let mut gradient_error = 0.0_f64;
    let mut gradient_scale = 0.0_f64;
    for k in 0..spec.observations.len() {
        for j in 0..TIMES.len() {
            let fd = (vp[k][j] - vm[k][j]) / (2.0 * h);
            gradient_error = gradient_error.max((g0[k][j][eta_column] - fd).abs());
            gradient_scale = gradient_scale.max(fd.abs());
        }
    }
    let eta_second = match second {
        Ok(rows) => {
            let mut hessian_error = 0.0_f64;
            let mut hessian_scale = 0.0_f64;
            for row in &rows {
                let k = row.prediction.endpoint;
                let j = time_index(&TIMES, row.prediction.time);
                let fd = (gp[k][j][eta_column] - gm[k][j][eta_column]) / (2.0 * h);
                hessian_error = hessian_error.max((row.eta_hessian[0][0] - fd).abs());
                hessian_scale = hessian_scale.max(fd.abs());
            }
            println!(
                "  eta on D: |dpred/deta - FD| / max = {:9.2e}; |d2pred/deta2 - FD| / max = {:9.2e}",
                gradient_error / gradient_scale,
                hessian_error / hessian_scale
            );
            json!({"status": "ok",
                   "max_error_relative_eta_gradient": gradient_error / gradient_scale,
                   "max_error_relative_eta_hessian": hessian_error / hessian_scale,
                   "max_abs_eta_hessian": hessian_scale})
        }
        Err(e) => {
            println!("  eta on D: second order failed: {e}");
            json!({"status": "failed", "error": e.to_string(),
                   "max_error_relative_eta_gradient": gradient_error / gradient_scale})
        }
    };
    json!({"finite_difference": out, "closed_form_linear": analytic,
           "eta_on_diffusivity_michaelis_menten_32_cells": eta_second})
}

// ---------------------------------------------------------------------------------------------
// The conditional expected Fisher information.

type Matrix = Vec<Vec<f64>>;

fn outer_sum(rows: &[&Vec<f64>], sigma: f64) -> Matrix {
    let p = rows[0].len();
    let mut m = vec![vec![0.0; p]; p];
    for r in rows {
        for a in 0..p {
            for b in 0..p {
                m[a][b] += r[a] * r[b] / (sigma * sigma);
            }
        }
    }
    m
}

fn add_matrix(a: &Matrix, b: &Matrix) -> Matrix {
    a.iter()
        .zip(b)
        .map(|(x, y)| x.iter().zip(y).map(|(u, v)| u + v).collect())
        .collect()
}

struct Spectrum {
    values: Vec<f64>,
    log_det: f64,
    condition: f64,
    /// Correlations of the inverse, `None` where the matrix is rank deficient at `1e-12`.
    correlation: Option<Matrix>,
}

fn spectrum(m: &Matrix) -> Spectrum {
    let system = symmetric_eigen(m).unwrap();
    let largest = system.values[0];
    let smallest = *system.values.last().unwrap();
    let full_rank = smallest > 1e-12 * largest;
    let log_det = if full_rank {
        system.values.iter().map(|v| math::ln(*v)).sum()
    } else {
        f64::NEG_INFINITY
    };
    let correlation = full_rank.then(|| {
        let p = m.len();
        let mut inverse = vec![vec![0.0; p]; p];
        for (value, vector) in system.values.iter().zip(&system.vectors) {
            for a in 0..p {
                for b in 0..p {
                    inverse[a][b] += vector[a] * vector[b] / value;
                }
            }
        }
        (0..p)
            .map(|a| {
                (0..p)
                    .map(|b| inverse[a][b] / (inverse[a][a] * inverse[b][b]).sqrt())
                    .collect()
            })
            .collect()
    });
    Spectrum {
        values: system.values,
        log_det,
        condition: if smallest > 0.0 {
            largest / smallest
        } else {
            f64::INFINITY
        },
        correlation,
    }
}

fn spectrum_json(s: &Spectrum, labels: &[String]) -> Value {
    json!({"eigenvalues": s.values,
           "log_det": if s.log_det.is_finite() { json!(s.log_det) } else { Value::Null },
           "condition_number": if s.condition.is_finite() { json!(s.condition) } else { Value::Null },
           "correlation_of_inverse": s.correlation, "coordinates": labels})
}

fn ranks(scores: &[f64]) -> Vec<f64> {
    let mut index: Vec<usize> = (0..scores.len()).collect();
    index.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]));
    let mut rank = vec![0.0; scores.len()];
    for (r, i) in index.into_iter().enumerate() {
        rank[i] = r as f64;
    }
    rank
}

fn spearman(a: &[f64], b: &[f64]) -> f64 {
    let (ra, rb) = (ranks(a), ranks(b));
    let n = a.len() as f64;
    let d2: f64 = ra.iter().zip(&rb).map(|(x, y)| (x - y) * (x - y)).sum();
    1.0 - 6.0 * d2 / (n * (n * n - 1.0))
}

fn top(scores: &[f64], k: usize) -> Vec<usize> {
    let mut index: Vec<usize> = (0..scores.len()).collect();
    index.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]));
    index.truncate(k);
    index
}

const CANDIDATES: usize = 21;

fn candidate_positions() -> Vec<f64> {
    (0..CANDIDATES)
        .map(|j| j as f64 * LENGTH / (CANDIDATES - 1) as f64)
        .collect()
}

struct DesignResult {
    single: Vec<f64>,
    pairs: Vec<f64>,
    pair_labels: Vec<(usize, usize)>,
    report: Value,
}

/// A mesh-indexed family of specifications.
type SpecOf<'a> = &'a dyn Fn(usize) -> Spec;

fn design_at(
    spec_of: &dyn Fn(usize) -> Spec,
    cells: usize,
    solver: GenericOdeSolverPolicy,
) -> DesignResult {
    let positions = candidate_positions();
    let observations: Vec<Observation> = positions
        .iter()
        .enumerate()
        .map(|(j, x)| Observation::point(&format!("X{j:02}"), *x))
        .collect();
    let spec = Spec {
        observations: observations.clone(),
        ..spec_of(cells)
    };
    let plan = compile(&spec);
    let columns = analysis_columns(&plan);
    let labels: Vec<String> = columns.iter().map(|(_, l, _)| l.clone()).collect();
    let subject_events = subject(&observations, &TIMES);
    let jac: Vec<Vec<Vec<f64>>> = sensitivities(&plan, &subject_events, &TIMES, &[], solver)
        .unwrap()
        .into_iter()
        .map(|by_time| {
            by_time
                .into_iter()
                .map(|g| columns.iter().map(|(c, _, _)| g[*c]).collect())
                .collect()
        })
        .collect();
    // Per position over the schedule.
    let per_position: Vec<Matrix> = (0..CANDIDATES)
        .map(|j| outer_sum(&jac[j].iter().collect::<Vec<_>>(), SD))
        .collect();
    let single: Vec<f64> = per_position.iter().map(|m| spectrum(m).log_det).collect();
    let mut pairs = Vec::new();
    let mut pair_labels = Vec::new();
    for a in 0..CANDIDATES {
        for b in a + 1..CANDIDATES {
            pairs.push(spectrum(&add_matrix(&per_position[a], &per_position[b])).log_det);
            pair_labels.push((a, b));
        }
    }
    let position_rows: Vec<Value> = (0..CANDIDATES)
        .map(|j| {
            let s = spectrum(&per_position[j]);
            json!({"x_cm": positions[j], "spectrum": spectrum_json(&s, &labels)})
        })
        .collect();
    let snapshot_rows: Vec<Value> = TIMES
        .iter()
        .enumerate()
        .map(|(t, time)| {
            let rows: Vec<&Vec<f64>> = (0..CANDIDATES).map(|j| &jac[j][t]).collect();
            let s = spectrum(&outer_sum(&rows, SD));
            json!({"time_h": time, "spectrum": spectrum_json(&s, &labels)})
        })
        .collect();
    let all_rows: Vec<&Vec<f64>> = jac.iter().flatten().collect();
    let full = spectrum(&outer_sum(&all_rows, SD));
    let sensitivity_field: Vec<Value> = (0..CANDIDATES)
        .map(|j| json!({"x_cm": positions[j], "by_time": jac[j]}))
        .collect();
    DesignResult {
        single,
        pairs,
        pair_labels,
        report: json!({
            "cells": cells, "coordinates": labels,
            "per_position_over_schedule": position_rows,
            "per_time_snapshot_all_positions": snapshot_rows,
            "full_design": spectrum_json(&full, &labels),
            "sensitivity_field": sensitivity_field,
        }),
    }
}

fn design_section() -> Value {
    println!("[information] conditional expected Fisher information and design ranking");
    let mm_spec = |cells| Spec {
        reaction: Reaction::MichaelisMenten,
        ..base_spec(cells)
    };
    let linear_spec = |cells| base_spec(cells);
    let solver = policy(
        GenericOdeSolverMethod::Bdf,
        1e-11,
        1e-13,
        GenericOdeBackendChoice::Integrator,
        GenericOdeLinearSolver::Dense,
    );
    let mut cases = Vec::new();
    let models: [(&str, SpecOf<'_>, GenericOdeSolverPolicy); 2] = [
        ("zero_flux_michaelis_menten", &mm_spec, solver),
        ("zero_flux_linear_decay", &linear_spec, exact_time()),
    ];
    for (name, spec_of, solver) in models {
        let meshes = [16, 32, 64, 128];
        let results: Vec<DesignResult> = meshes
            .iter()
            .map(|&cells| design_at(spec_of, cells, solver))
            .collect();
        let mut stability = Vec::new();
        for (a, b) in [(0, 1), (1, 2), (2, 3), (1, 3)] {
            let (ra, rb) = (&results[a], &results[b]);
            let single_rho = spearman(&ra.single, &rb.single);
            let pair_rho = spearman(&ra.pairs, &rb.pairs);
            let top_single = (top(&ra.single, 3), top(&rb.single, 3));
            let top_pairs = (top(&ra.pairs, 3), top(&rb.pairs, 3));
            let max_logdet_change = max_abs(ra.single.iter().zip(&rb.single).map(|(x, y)| x - y));
            println!(
                "  {name:<28} N={}/{}: Spearman single {single_rho:.5}, pairs {pair_rho:.5}; top3 single {:?}/{:?}; best pair {:?}/{:?}",
                meshes[a], meshes[b], top_single.0, top_single.1,
                ra.pair_labels[top_pairs.0[0]], rb.pair_labels[top_pairs.1[0]]
            );
            stability.push(json!({
                "meshes": [meshes[a], meshes[b]],
                "spearman_single_positions": single_rho,
                "spearman_position_pairs": pair_rho,
                "top3_single_positions": [top_single.0, top_single.1],
                "top3_single_identical": top_single.0 == top_single.1,
                "top3_pairs": [top_pairs.0.iter().map(|&i| ra.pair_labels[i]).collect::<Vec<_>>(),
                               top_pairs.1.iter().map(|&i| rb.pair_labels[i]).collect::<Vec<_>>()],
                "top3_pairs_identical": top_pairs.0 == top_pairs.1,
                "max_abs_change_single_log_det": max_logdet_change,
            }));
        }
        let finest = results.last().unwrap();
        for row in finest.report["per_position_over_schedule"]
            .as_array()
            .unwrap()
        {
            let s = &row["spectrum"];
            println!(
                "    N=128 x={:.2} logdet {:>9} cond {:>10} corr(D,·) {}",
                row["x_cm"].as_f64().unwrap(),
                s["log_det"]
                    .as_f64()
                    .map_or("-inf".into(), |v| format!("{v:.3}")),
                s["condition_number"]
                    .as_f64()
                    .map_or("inf".into(), |v| format!("{v:.3e}")),
                s["correlation_of_inverse"]
                    .as_array()
                    .map_or("singular".into(), |m| {
                        let r = m[0].as_array().unwrap();
                        r[1..]
                            .iter()
                            .map(|v| format!("{:+.4}", v.as_f64().unwrap()))
                            .collect::<Vec<_>>()
                            .join(" ")
                    })
            );
        }
        cases.push(json!({
            "model": name,
            "meshes": results.iter().map(|r| &r.report).collect::<Vec<_>>(),
            "single_position_log_det_by_mesh": results.iter().map(|r| &r.single).collect::<Vec<_>>(),
            "ranking_stability": stability,
        }));
    }
    json!({
        "law": "additive normal, SD 0.05 mg/L held (not a coordinate); the residual block is orthogonal to the mean block for a constant-variance Gaussian, so leaving it out is exact for the structural block",
        "information": "expected Fisher information of the records J' S^-1 J, S = SD^2 I, J the derivative of the predicted means in the plan's fixed chart (log D, log VMAX, log KM or log D, log K); no random effect declared, so conditional and marginal coincide",
        "candidates_x_cm": candidate_positions(),
        "schedule_h": TIMES,
        "design_criterion": "log det of the information summed over a design's positions and the schedule (D-optimality)",
        "cases": cases,
    })
}

// ---------------------------------------------------------------------------------------------
// Cost.

fn method_of(name: &str) -> GenericOdeSolverMethod {
    match name {
        "bdf" => GenericOdeSolverMethod::Bdf,
        "rodas4" => GenericOdeSolverMethod::Rodas4,
        "esdirk34" => GenericOdeSolverMethod::Esdirk34,
        "tsit45" => GenericOdeSolverMethod::Tsit45,
        other => panic!("method {other}"),
    }
}

fn linear_of(name: &str) -> GenericOdeLinearSolver {
    match name {
        "dense" => GenericOdeLinearSolver::Dense,
        "sparse" => GenericOdeLinearSolver::Sparse,
        "auto" => GenericOdeLinearSolver::Auto,
        other => panic!("linear solver {other}"),
    }
}

fn cost_spec(cells: usize) -> Spec {
    Spec {
        reaction: Reaction::MichaelisMenten,
        observations: vec![
            Observation::point("P_0_30", 0.30 * LENGTH),
            Observation::average("A_0_25_0_50", 0.25 * LENGTH, 0.50 * LENGTH),
        ],
        ..base_spec(cells)
    }
}

/// One timing in this process: median seconds of the value (`order` 0) or first-order solve.
fn cost_one(
    cells: usize,
    method: &str,
    linear: &str,
    order: usize,
    fixed_reps: Option<usize>,
) -> Value {
    let spec = cost_spec(cells);
    let plan = compile(&spec);
    let subject_events = subject(&spec.observations, &TIMES);
    let backend = if method == "exponential" {
        GenericOdeBackendChoice::Auto
    } else {
        GenericOdeBackendChoice::Integrator
    };
    let (plan, method_value) = if method == "exponential" {
        // The linear model: proved affine, solved by the exponential.
        (
            compile(&Spec {
                reaction: Reaction::Linear,
                ..spec.clone()
            }),
            GenericOdeSolverMethod::Bdf,
        )
    } else {
        (plan, method_of(method))
    };
    let solver = policy(method_value, 1e-8, 1e-10, backend, linear_of(linear));
    let attempt = if order == 0 {
        values(&plan, &subject_events, &TIMES, &[], solver).map(|_| ())
    } else {
        sensitivities(&plan, &subject_events, &TIMES, &[], solver).map(|_| ())
    };
    if let Err(e) = attempt {
        return json!({"cells": cells, "method": method, "linear_solver": linear,
                      "order": order, "status": "failed", "error": e.to_string()});
    }
    let run = || {
        if order == 0 {
            values(&plan, &subject_events, &TIMES, &[], solver).unwrap();
        } else {
            sensitivities(&plan, &subject_events, &TIMES, &[], solver).unwrap();
        }
    };
    // The attempt above was the first solve; a fixed count adds `reps - 1` more and no timing floor.
    // A single solve is the untimed attempt: no seconds.
    let (seconds, reps) = match fixed_reps {
        Some(reps) => {
            let (_, s) = timed(|| (1..reps).for_each(|_| run()));
            let mean = (reps > 1).then(|| s / (reps - 1) as f64);
            (json!(mean), reps)
        }
        None => {
            let (seconds, reps) = median_seconds(3, run);
            (json!(seconds), reps + 1)
        }
    };
    json!({"cells": cells, "method": method, "linear_solver": linear, "order": order,
           "status": "ok", "median_seconds": seconds, "solves": reps})
}

fn cost_section() -> Value {
    println!("[cost] dense against sparse LU as the mesh grows (each run in a child process)");
    let exe = std::env::current_exe().unwrap();
    let time_tool = Path::new("/usr/bin/time");
    let mut rows = Vec::new();
    let configurations: Vec<(&str, &str, Vec<usize>)> = vec![
        ("bdf", "dense", vec![16, 32, 64, 128, 256, 512]),
        ("bdf", "sparse", vec![16, 32, 64, 128, 256, 512]),
        ("rodas4", "dense", vec![16, 32, 64, 128]),
        ("rodas4", "sparse", vec![16, 32, 64, 128]),
        ("tsit45", "dense", vec![16, 32, 64, 128]),
        ("exponential", "dense", vec![16, 32, 64, 128, 256]),
    ];
    let mut jobs: Vec<(usize, &str, &str, usize, Option<usize>)> = Vec::new();
    for (method, linear, meshes) in configurations {
        for cells in meshes {
            for order in [0usize, 1] {
                jobs.push((cells, method, linear, order, None));
            }
        }
    }
    // Peak memory after exactly one and exactly five solves: growth per solve or a one-off.
    for linear in ["dense", "sparse"] {
        for reps in [1, 5, 20] {
            jobs.push((256, "bdf", linear, 0, Some(reps)));
        }
        for reps in [1, 11] {
            jobs.push((128, "bdf", linear, 0, Some(reps)));
        }
    }
    jobs.push((512, "bdf", "sparse", 0, Some(1)));
    jobs.push((512, "bdf", "dense", 0, Some(1)));
    {
        for (cells, method, linear, order, fixed_reps) in jobs {
            {
                let mut command = if time_tool.exists() {
                    let mut c = std::process::Command::new(time_tool);
                    c.arg("-l").arg(&exe);
                    c
                } else {
                    std::process::Command::new(&exe)
                };
                command.args([
                    "--cost-one",
                    &cells.to_string(),
                    method,
                    linear,
                    &order.to_string(),
                ]);
                if let Some(reps) = fixed_reps {
                    command.arg(reps.to_string());
                }
                let output = command.output().unwrap();
                let stdout = String::from_utf8_lossy(&output.stdout);
                let stderr = String::from_utf8_lossy(&output.stderr);
                let mut row: Value = stdout
                    .lines()
                    .rev()
                    .find_map(|l| serde_json::from_str(l).ok())
                    .unwrap_or_else(|| {
                        json!({"cells": cells, "method": method, "linear_solver": linear,
                               "order": order, "status": "child_failed",
                               "stderr_tail": stderr.lines().rev().take(3).collect::<Vec<_>>()})
                    });
                let rss = stderr
                    .lines()
                    .find(|l| l.contains("maximum resident set size"))
                    .and_then(|l| l.split_whitespace().next())
                    .and_then(|v| v.parse::<u64>().ok());
                row["max_rss_bytes"] = json!(rss);
                row["fixed_solves"] = json!(fixed_reps);
                println!(
                    "  {method:<11} {linear:<6} N={cells:<4} order {order} solves {fixed_reps:?}: {} {}  rss {} MB",
                    row["status"].as_str().unwrap_or("?"),
                    row["median_seconds"]
                        .as_f64()
                        .map_or_else(|| row["error"].to_string(), |s| format!("{s:.4} s")),
                    rss.map_or("-".into(), |b| format!("{:.1}", b as f64 / 1e6))
                );
                rows.push(row);
            }
        }
    }
    json!({
        "model": "zero-flux Michaelis-Menten (the exponential rows: the same mesh with linear decay, proved affine); 2 outputs x 5 times; rtol 1e-8, atol 1e-10; first order = 4 chart coordinates, D, L, VMAX, KM (3 for the exponential rows, D, L, K)",
        "rss_tool": if time_tool.exists() { "/usr/bin/time -l (macOS), peak resident set of the whole child: load, compile and solves" } else { "unavailable" },
        "rows": rows,
    })
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("--cost-one") {
        let cells: usize = args[1].parse().unwrap();
        let order: usize = args[4].parse().unwrap();
        let fixed_reps = args.get(5).map(|r| r.parse().unwrap());
        println!("{}", cost_one(cells, &args[2], &args[3], order, fixed_reps));
        return;
    }
    let root = args
        .iter()
        .find(|a| !a.starts_with("--"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../.."));
    let only: Vec<&str> = args
        .iter()
        .filter_map(|a| a.strip_prefix("--only="))
        .collect();
    let wanted = |name: &str| only.is_empty() || only.contains(&name);
    let start = Instant::now();
    let mut report = json!({
        "schema": "mantra.spike-report/differential-classes/pde/v1",
        "issue": 22,
        "spike": "E2: bounded 1D reaction-diffusion lowered to a generic_ode of cell-centred finite volumes",
        "oracle": "mantra_reference::pde (closed-form series, manufactured solution, Robin steady state)",
        "generator": "crates/mantra-engine/examples/differential_pde_spike.rs, module lowering",
    });
    let sections: [(&str, &dyn Fn() -> Value); 7] = [
        ("compile", &|| compile_section(&root)),
        ("convergence", &convergence_section),
        ("time_tolerance", &time_tolerance_section),
        ("conservation", &conservation_section),
        ("sensitivities", &sensitivity_section),
        ("information", &design_section),
        ("cost", &cost_section),
    ];
    for (name, section) in sections {
        if wanted(name) {
            let (value, seconds) = timed(section);
            println!("  ({name}: {seconds:.1} s)");
            report[name] = value;
        }
    }
    report["total_seconds"] = json!(start.elapsed().as_secs_f64());
    let path = root.join("validation/differential_classes/reports/pde.json");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    // A partial run is a probe: it never overwrites the report.
    let path = if only.is_empty() {
        path
    } else {
        std::env::temp_dir().join(format!("pde_{}.json", only.join("_")))
    };
    std::fs::write(&path, serde_json::to_string_pretty(&report).unwrap() + "\n").unwrap();
    println!("wrote {}", path.display());
}

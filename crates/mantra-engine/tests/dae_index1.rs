//! Issue #22, the index-1 DAE slice (`docs/differential-dae.md`): a `generic_ode` component with
//! algebraic variables, executed by eliminating them inside the right-hand side, against oracles
//! that never eliminate them.
//!
//! - The linear DAE `x' = -a x + b z`, `0 = e z - c x - d` against its closed form with exact
//!   gradient and Hessian (`mantra_reference::dae::linear_closed_form`).
//! - Robertson's index-1 form and a quasi-equilibrium TMDD against the reference's Radau IIA
//!   collocation of the whole system, differentiated by central differences on its fixed mesh.
//! - A fold `0 = z^3 - 3 z + x`: the upper branch until it ends, then a named refusal, never a
//!   value on the lower branch.
//! - A near-singular `g_z`: refused by name below the declared pivot floor.
//! - One population objective, the same bits at 1, 2 and 8 threads.
//!
//! An elimination that kept `z` constant along a step, took one chord step (first order only), or
//! dropped `g_x`'s contribution, misses these by orders of magnitude more than the bounds.
use mantra_data::{compile_events, EventKind, EventRecord, SegmentedPopulation, SubjectEvents};
use mantra_engine::{
    evaluate_population, simulate_subject, simulate_subject_with_joint_second_order_sensitivities,
    simulate_subject_with_sensitivities,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverMethod, GenericOdeSolverPolicy,
    GenericOdeTolerances, RuntimePolicy, SemanticId, StateAtol,
};
use mantra_reference::dae as oracle;
use mantra_types::{math, SubjectId};
use serde_json::{json, Value};
use std::collections::BTreeMap;

// --- Expressions ---------------------------------------------------------------------------

fn state(id: &str) -> Value {
    json!({"op": "state", "id": id})
}
fn individual(id: &str) -> Value {
    json!({"op": "individual", "id": id})
}
fn constant(value: f64) -> Value {
    json!({"op": "constant", "value": value})
}
fn add(args: Vec<Value>) -> Value {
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
fn exp(arg: Value) -> Value {
    json!({"op": "exp", "arg": arg})
}

/// A DAE package: real-domain parameters `params` (read by the dynamics as `<id>_i`, the first
/// with an additive subject effect `ETA`), states `compartments` with `derivatives`, algebraic
/// variables `(id, constraint, guess)`, and one endpoint per state and per algebraic variable
/// (an output reading it).
struct Dae {
    params: Vec<(&'static str, f64)>,
    compartments: Vec<&'static str>,
    derivatives: Vec<Value>,
    algebraic: Vec<(&'static str, Value, f64)>,
    initial: Vec<(&'static str, f64)>,
}

impl Dae {
    fn document(&self) -> Value {
        let mut parameters: Vec<Value> = self
            .params
            .iter()
            .map(|(id, value)| {
                json!({"id": id, "value": value, "unit": {"symbol": "1"}, "domain": "real",
                       "role": "structural"})
            })
            .collect();
        for endpoint in self.endpoints() {
            parameters.push(json!({"id": format!("SIGMA_{endpoint}"), "value": 0.1,
                                   "unit": {"symbol": "1"}, "domain": "nonnegative",
                                   "role": "residual"}));
        }
        let individuals: Vec<Value> = self
            .params
            .iter()
            .enumerate()
            .map(|(k, (id, _))| {
                let fixed = json!({"op": "fixed", "id": id});
                let expression = if k == 0 {
                    add(vec![fixed, json!({"op": "random_effect", "id": "ETA"})])
                } else {
                    fixed
                };
                json!({"id": format!("{id}_i"), "unit": {"symbol": "1"},
                       "expression": expression})
            })
            .collect();
        let algebraic: Vec<Value> = self
            .algebraic
            .iter()
            .map(|(id, constraint, guess)| {
                json!({"id": id, "constraint": constraint, "guess": guess})
            })
            .collect();
        let outputs: Vec<Value> = self
            .algebraic
            .iter()
            .map(|(id, _, _)| {
                json!({"id": format!("{id}_OUT"), "unit": {"symbol": "1"}, "expression": state(id)})
            })
            .collect();
        let endpoints: Vec<Value> = self
            .compartments
            .iter()
            .map(|id| {
                json!({"id": format!("DV_{id}"), "component": "DAE",
                       "prediction": {"compartment": {"id": id}},
                       "likelihood": {"kind": "additive_normal",
                                      "sigma_add": format!("SIGMA_DV_{id}")}})
            })
            .chain(self.algebraic.iter().map(|(id, _, _)| {
                json!({"id": format!("DV_{id}"), "component": "DAE",
                       "prediction": {"output": {"id": format!("{id}_OUT")}},
                       "likelihood": {"kind": "additive_normal",
                                      "sigma_add": format!("SIGMA_DV_{id}")}})
            }))
            .collect();
        let initial: serde_json::Map<String, Value> = self
            .initial
            .iter()
            .map(|(id, value)| (id.to_string(), json!({"source": "literal", "value": value})))
            .collect();
        json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": "dae", "parameters": parameters,
                "random_effects": [{"id": "IIV", "effects": ["ETA"], "covariance": [[0.04]]}],
                "individual_parameters": individuals,
                "components": [{
                    "kind": "generic_ode", "id": "DAE",
                    "compartments": self.compartments,
                    "derivatives": self.derivatives,
                    "algebraic": algebraic,
                    "dosing": {"mode": "direct", "dose_compartment": self.compartments[0]},
                    "initial_state": initial
                }],
                "interface": {"outputs": outputs},
                "endpoints": endpoints
            },
            "data_bindings": [], "capability_requirements": [], "extensions": {}
        })
    }

    fn plan(&self) -> ExecutableModelPlan {
        compile(self.document())
    }

    /// The endpoint ids in state order: the states, then the algebraic variables.
    fn endpoints(&self) -> Vec<String> {
        self.compartments
            .iter()
            .map(|id| format!("DV_{id}"))
            .chain(self.algebraic.iter().map(|(id, _, _)| format!("DV_{id}")))
            .collect()
    }
}

fn compile(document: Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn linear(p: [f64; 5]) -> Dae {
    let [a, b, c, d, e] = ["A", "B", "C", "D", "E"].map(|id| individual(&format!("{id}_i")));
    Dae {
        params: vec![
            ("A", p[0]),
            ("B", p[1]),
            ("C", p[2]),
            ("D", p[3]),
            ("E", p[4]),
        ],
        compartments: vec!["X"],
        derivatives: vec![add(vec![
            neg(mul(vec![a, state("X")])),
            mul(vec![b, state("Z")]),
        ])],
        algebraic: vec![(
            "Z",
            sub(sub(mul(vec![e, state("Z")]), mul(vec![c, state("X")])), d),
            0.0,
        )],
        initial: vec![("X", 1.0)],
    }
}

const LINEAR: [f64; 5] = [0.5, 1.0, -0.8, 2.0, 1.0];
const LINEAR_TIMES: [f64; 5] = [0.5, 1.0, 2.0, 5.0, 10.0];

fn robertson() -> Dae {
    let k = |id: &str| exp(individual(&format!("{id}_i")));
    let (k1, k2, k3) = (k("LK1"), k("LK2"), k("LK3"));
    let binding = mul(vec![k3, state("Y2"), state("Y3")]);
    Dae {
        params: vec![
            ("LK1", math::ln(0.04)),
            ("LK2", math::ln(3e7)),
            ("LK3", math::ln(1e4)),
        ],
        compartments: vec!["Y1", "Y2"],
        derivatives: vec![
            add(vec![
                neg(mul(vec![k1.clone(), state("Y1")])),
                binding.clone(),
            ]),
            sub(
                sub(mul(vec![k1, state("Y1")]), binding),
                mul(vec![k2, state("Y2"), state("Y2")]),
            ),
        ],
        algebraic: vec![(
            "Y3",
            sub(
                add(vec![state("Y1"), state("Y2"), state("Y3")]),
                constant(1.0),
            ),
            0.5,
        )],
        initial: vec![("Y1", 1.0)],
    }
}

const ROBERTSON_TIMES: [f64; 7] = [0.4, 4.0, 40.0, 400.0, 4e3, 4e4, 4e5];
const TMDD_KSYN: f64 = 0.4;
const TMDD_KDEG: f64 = 0.2;
const TMDD_TIMES: [f64; 6] = [1.0, 6.0, 24.0, 72.0, 168.0, 336.0];

fn tmdd() -> Dae {
    let (kel, kint, kd) = (
        individual("KEL_i"),
        individual("KINT_i"),
        individual("KD_i"),
    );
    let complex = div(
        mul(vec![state("RTOT"), state("C")]),
        add(vec![kd, state("C")]),
    );
    Dae {
        params: vec![("KEL", 0.1), ("KINT", 0.03), ("KD", 1.0)],
        compartments: vec!["CTOT", "RTOT"],
        derivatives: vec![
            neg(add(vec![
                mul(vec![kel, state("C")]),
                mul(vec![kint.clone(), complex.clone()]),
            ])),
            sub(
                sub(
                    constant(TMDD_KSYN),
                    mul(vec![constant(TMDD_KDEG), state("RTOT")]),
                ),
                mul(vec![sub(kint, constant(TMDD_KDEG)), complex.clone()]),
            ),
        ],
        algebraic: vec![("C", sub(add(vec![state("C"), complex]), state("CTOT")), 0.0)],
        initial: vec![("CTOT", 20.0), ("RTOT", TMDD_KSYN / TMDD_KDEG)],
    }
}

// --- The oracles' own statements -------------------------------------------------------------

struct RobertsonOracle;
impl oracle::SemiExplicitDae for RobertsonOracle {
    fn nx(&self) -> usize {
        2
    }
    fn nz(&self) -> usize {
        1
    }
    fn f(&self, p: &[f64], _t: f64, x: &[f64], z: &[f64], out: &mut [f64]) {
        let (k1, k2, k3) = (math::exp(p[0]), math::exp(p[1]), math::exp(p[2]));
        out[0] = -k1 * x[0] + k3 * x[1] * z[0];
        out[1] = k1 * x[0] - k3 * x[1] * z[0] - k2 * x[1] * x[1];
    }
    fn g(&self, _p: &[f64], _t: f64, x: &[f64], z: &[f64], out: &mut [f64]) {
        out[0] = x[0] + x[1] + z[0] - 1.0;
    }
    fn scale(&self) -> Vec<f64> {
        vec![1e-12, 1e-14, 1e-2]
    }
}

struct TmddOracle;
impl oracle::SemiExplicitDae for TmddOracle {
    fn nx(&self) -> usize {
        2
    }
    fn nz(&self) -> usize {
        1
    }
    fn f(&self, p: &[f64], _t: f64, x: &[f64], z: &[f64], out: &mut [f64]) {
        let rc = x[1] * z[0] / (p[2] + z[0]);
        out[0] = -p[0] * z[0] - p[1] * rc;
        out[1] = TMDD_KSYN - TMDD_KDEG * x[1] - (p[1] - TMDD_KDEG) * rc;
    }
    fn g(&self, p: &[f64], _t: f64, x: &[f64], z: &[f64], out: &mut [f64]) {
        out[0] = z[0] + x[1] * z[0] / (p[2] + z[0]) - x[0];
    }
    fn scale(&self) -> Vec<f64> {
        vec![1e-12, 1e-12, 1e-1]
    }
}

/// Values, gradient and Hessian at every output time, `[time][state]` with the states then the
/// algebraic variables.
struct Reference {
    values: Vec<Vec<f64>>,
    gradient: Vec<Vec<Vec<f64>>>,
    hessian: Vec<Vec<Vec<Vec<f64>>>>,
}

fn linear_reference(p: [f64; 5], times: &[f64]) -> Reference {
    let mut reference = Reference {
        values: Vec::new(),
        gradient: Vec::new(),
        hessian: Vec::new(),
    };
    for &t in times {
        let (x, z) = oracle::linear_closed_form(&p, 1.0, t);
        reference.values.push(vec![x.value, z.value]);
        reference
            .gradient
            .push(vec![x.gradient.clone(), z.gradient.clone()]);
        reference
            .hessian
            .push(vec![x.hessian.clone(), z.hessian.clone()]);
    }
    reference
}

/// The Radau oracle on the mesh its own halving settles on, differentiated by central differences
/// on that fixed mesh (steps `h1` for the gradient and `h2` for the Hessian, relative to each
/// parameter where `relative`).
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn radau_reference<D: oracle::SemiExplicitDae>(
    dae: &D,
    p: &[f64],
    x0: &[f64],
    guess: &[f64],
    times: &[f64],
    grading: f64,
    initial_steps: usize,
    (h1, h2, relative): (f64, f64, bool),
) -> Reference {
    let start = |q: &[f64]| oracle::consistent_start(dae, q, 0.0, x0, guess).unwrap();
    let solved = oracle::solve(
        dae,
        p,
        x0,
        &start(p),
        times,
        grading,
        initial_steps,
        1e-11,
        1 << 16,
    )
    .unwrap();
    let steps = solved[0].steps;
    let at = |q: &[f64]| -> Vec<Vec<f64>> {
        oracle::solve_fixed(dae, q, x0, &start(q), times, grading, steps)
            .unwrap()
            .into_iter()
            .map(|(x, z)| x.into_iter().chain(z).collect())
            .collect()
    };
    let np = p.len();
    let step = |j: usize, h: f64| if relative { h * p[j].abs() } else { h };
    let shifted = |shifts: &[(usize, f64)]| {
        let mut q = p.to_vec();
        for (j, s) in shifts {
            q[*j] += s;
        }
        at(&q)
    };
    let base = at(p);
    let (nt, ns) = (times.len(), base[0].len());
    let mut gradient = vec![vec![vec![0.0; np]; ns]; nt];
    let mut hessian = vec![vec![vec![vec![0.0; np]; np]; ns]; nt];
    for j in 0..np {
        let hj = step(j, h1);
        let (up, down) = (shifted(&[(j, hj)]), shifted(&[(j, -hj)]));
        for t in 0..nt {
            for s in 0..ns {
                gradient[t][s][j] = (up[t][s] - down[t][s]) / (2.0 * hj);
            }
        }
    }
    for i in 0..np {
        for j in i..np {
            let (hi, hj) = (step(i, h2), step(j, h2));
            let entry: Vec<Vec<f64>> = if i == j {
                let (up, down) = (shifted(&[(i, hi)]), shifted(&[(i, -hi)]));
                (0..nt)
                    .map(|t| {
                        (0..ns)
                            .map(|s| (up[t][s] - 2.0 * base[t][s] + down[t][s]) / (hi * hi))
                            .collect()
                    })
                    .collect()
            } else {
                let pp = shifted(&[(i, hi), (j, hj)]);
                let pm = shifted(&[(i, hi), (j, -hj)]);
                let mp = shifted(&[(i, -hi), (j, hj)]);
                let mm = shifted(&[(i, -hi), (j, -hj)]);
                (0..nt)
                    .map(|t| {
                        (0..ns)
                            .map(|s| (pp[t][s] - pm[t][s] - mp[t][s] + mm[t][s]) / (4.0 * hi * hj))
                            .collect()
                    })
                    .collect()
            };
            for t in 0..nt {
                for s in 0..ns {
                    hessian[t][s][i][j] = entry[t][s];
                    hessian[t][s][j][i] = entry[t][s];
                }
            }
        }
    }
    Reference {
        values: base,
        gradient,
        hessian,
    }
}

// --- Events and comparisons ------------------------------------------------------------------

fn observations(endpoints: &[String], times: &[f64]) -> SubjectEvents {
    let mut records = Vec::new();
    for &time in times {
        for endpoint in endpoints {
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: Some(SemanticId(endpoint.clone())),
                subject: SubjectId("s1".into()),
                time,
                order: Some(records.len() as i32),
                source_row: records.len(),
                event: EventKind::Observation { value: 1.0 },
            });
        }
    }
    compile_events(&records).unwrap().subjects.remove(0)
}

fn policy(rtol: f64, method: GenericOdeSolverMethod) -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy {
        value_only: method,
        first_order: method,
        second_order: method,
        higher_order: method,
        tolerances: GenericOdeTolerances {
            rtol,
            atol: rtol * 1e-2,
            ..GenericOdeTolerances::default()
        },
        ..GenericOdeSolverPolicy::default()
    }
}

/// The position of each parameter in the joint coordinate: a real-domain parameter's chart is the
/// identity, so the derivatives are the parameters' own.
fn coordinates(plan: &ExecutableModelPlan, dae: &Dae) -> Vec<usize> {
    let labels = plan.fixed_coordinate_labels();
    dae.params
        .iter()
        .map(|(id, _)| labels.iter().position(|label| label == id).unwrap())
        .collect()
}

/// Worst errors: values relative to `|reference| + floor`, gradient and Hessian normwise per state
/// (each over that state's largest reference entry).
#[derive(Debug, Default)]
struct Errors {
    value: f64,
    gradient: f64,
    hessian: f64,
    first_order_gradient: f64,
}

fn compare(
    dae: &Dae,
    plan: &ExecutableModelPlan,
    reference: &Reference,
    times: &[f64],
    floors: &[f64],
    solver: GenericOdeSolverPolicy,
) -> Errors {
    let endpoints = dae.endpoints();
    let subject = observations(&endpoints, times);
    let index = coordinates(plan, dae);
    let np = index.len();
    let ns = endpoints.len();
    let largest =
        |entries: &mut dyn Iterator<Item = f64>| entries.fold(0.0_f64, |m, v| m.max(v.abs()));
    let gradient_scale: Vec<f64> = (0..ns)
        .map(|s| largest(&mut (0..times.len()).flat_map(|t| reference.gradient[t][s].clone())))
        .collect();
    let hessian_scale: Vec<f64> = (0..ns)
        .map(|s| {
            largest(&mut (0..times.len()).flat_map(|t| {
                reference.hessian[t][s]
                    .iter()
                    .flatten()
                    .copied()
                    .collect::<Vec<_>>()
            }))
        })
        .collect();
    let locate = |time: f64, endpoint: usize| {
        let t = times.iter().position(|&x| x == time).unwrap();
        let name = &plan.endpoints[endpoint].id.0;
        let s = endpoints.iter().position(|e| e == name).unwrap();
        (t, s)
    };
    let mut errors = Errors::default();
    let values = simulate_subject(plan, &subject, &[0.0], solver).unwrap();
    assert_eq!(values.len(), times.len() * ns);
    for prediction in &values {
        let (t, s) = locate(prediction.time, prediction.endpoint);
        let want = reference.values[t][s];
        errors.value = errors
            .value
            .max((prediction.prediction - want).abs() / (want.abs() + floors[s]));
    }
    let first = simulate_subject_with_sensitivities(plan, &subject, &[0.0], solver).unwrap();
    for row in &first {
        let (t, s) = locate(row.prediction.time, row.prediction.endpoint);
        for (k, &j) in index.iter().enumerate() {
            let error = (row.fixed_log_derivatives[j] - reference.gradient[t][s][k]).abs()
                / gradient_scale[s];
            errors.first_order_gradient = errors.first_order_gradient.max(error);
        }
    }
    let second =
        simulate_subject_with_joint_second_order_sensitivities(plan, &subject, &[0.0], solver)
            .unwrap();
    for row in &second {
        let (t, s) = locate(row.prediction.time, row.prediction.endpoint);
        for k in 0..np {
            let error =
                (row.gradient[index[k]] - reference.gradient[t][s][k]).abs() / gradient_scale[s];
            errors.gradient = errors.gradient.max(error);
            for l in 0..np {
                let error = (row.hessian[index[k]][index[l]] - reference.hessian[t][s][k][l]).abs()
                    / hessian_scale[s];
                errors.hessian = errors.hessian.max(error);
            }
        }
    }
    errors
}

// --- Tests -----------------------------------------------------------------------------------

#[test]
fn the_linear_dae_reaches_its_closed_form_at_every_order() {
    let dae = linear(LINEAR);
    let plan = dae.plan();
    let reference = linear_reference(LINEAR, &LINEAR_TIMES);
    let errors = compare(
        &dae,
        &plan,
        &reference,
        &LINEAR_TIMES,
        &[1e-12, 1e-12],
        policy(1e-8, GenericOdeSolverMethod::Bdf),
    );
    eprintln!("linear, bdf: {errors:?}");
    assert!(errors.value < 1e-6, "{errors:?}");
    assert!(errors.first_order_gradient < 1e-5, "{errors:?}");
    assert!(errors.gradient < 1e-5, "{errors:?}");
    assert!(errors.hessian < 1e-5, "{errors:?}");
}

#[test]
fn every_integrator_runs_the_reduced_system_or_refuses_it_by_name() {
    let dae = linear(LINEAR);
    let plan = dae.plan();
    let reference = linear_reference(LINEAR, &LINEAR_TIMES);
    for method in [
        GenericOdeSolverMethod::Auto,
        GenericOdeSolverMethod::Tsit45,
        GenericOdeSolverMethod::Esdirk34,
        GenericOdeSolverMethod::Rodas4,
    ] {
        let errors = compare(
            &dae,
            &plan,
            &reference,
            &LINEAR_TIMES,
            &[1e-12, 1e-12],
            policy(1e-8, method),
        );
        eprintln!("linear, {method:?}: {errors:?}");
        assert!(errors.value < 1e-6, "{method:?}: {errors:?}");
        assert!(errors.gradient < 1e-4, "{method:?}: {errors:?}");
        assert!(errors.hessian < 1e-4, "{method:?}: {errors:?}");
    }
}

#[test]
fn robertson_reaches_the_radau_reference() {
    let dae = robertson();
    let plan = dae.plan();
    let p: Vec<f64> = dae.params.iter().map(|(_, v)| *v).collect();
    let reference = radau_reference(
        &RobertsonOracle,
        &p,
        &[1.0, 0.0],
        &[0.5],
        &ROBERTSON_TIMES,
        12.0,
        64,
        (1e-4, 1e-3, false),
    );
    let mut solver = policy(1e-8, GenericOdeSolverMethod::Bdf);
    solver.tolerances.state_atol = StateAtol::new(&BTreeMap::from([("Y2".to_string(), 1e-14)]));
    let errors = compare(
        &dae,
        &plan,
        &reference,
        &ROBERTSON_TIMES,
        &[1.0, 1e-6, 1.0],
        solver,
    );
    eprintln!("robertson, bdf: {errors:?}");
    assert!(errors.value < 1e-6, "{errors:?}");
    assert!(errors.gradient < 1e-5, "{errors:?}");
    assert!(errors.hessian < 1e-4, "{errors:?}");
}

#[test]
fn tmdd_reaches_the_radau_reference() {
    let dae = tmdd();
    let plan = dae.plan();
    let p: Vec<f64> = dae.params.iter().map(|(_, v)| *v).collect();
    let reference = radau_reference(
        &TmddOracle,
        &p,
        &[20.0, TMDD_KSYN / TMDD_KDEG],
        &[0.0],
        &TMDD_TIMES,
        0.0,
        16,
        (1e-4, 1e-3, true),
    );
    let errors = compare(
        &dae,
        &plan,
        &reference,
        &TMDD_TIMES,
        &[0.01, 0.01, 0.01],
        policy(1e-8, GenericOdeSolverMethod::Bdf),
    );
    eprintln!("tmdd, bdf: {errors:?}");
    assert!(errors.value < 1e-6, "{errors:?}");
    assert!(errors.gradient < 1e-5, "{errors:?}");
    assert!(errors.hessian < 1e-4, "{errors:?}");
}

/// `X' = r`, `0 = z^3 - 3 z + x` with `x = X - 1.9` from `X = 0`, on the upper branch
/// `z = 2 cos(acos(-x/2)/3)`, which ends at the fold `x = 2` (`t = 3.9`), where `z = 1`.
fn fold() -> Dae {
    Dae {
        params: vec![("R", 1.0)],
        compartments: vec!["X"],
        derivatives: vec![individual("R_i")],
        algebraic: vec![(
            "Z",
            add(vec![
                mul(vec![state("Z"), state("Z"), state("Z")]),
                mul(vec![constant(-3.0), state("Z")]),
                state("X"),
                constant(-1.9),
            ]),
            1.5,
        )],
        initial: vec![("X", 0.0)],
    }
}

fn upper_branch(x: f64) -> f64 {
    2.0 * math::cos(math::acos(-x / 2.0) / 3.0)
}

#[test]
fn a_fold_is_followed_on_its_branch_and_refused_past_its_end() {
    let dae = fold();
    let plan = dae.plan();
    for method in [
        GenericOdeSolverMethod::Bdf,
        GenericOdeSolverMethod::Tsit45,
        GenericOdeSolverMethod::Esdirk34,
        GenericOdeSolverMethod::Rodas4,
        GenericOdeSolverMethod::Tsit45Jet,
        GenericOdeSolverMethod::Vern7Jet,
    ] {
        let solver = policy(1e-8, method);
        // Up to the fold: every reported z on the upper branch.
        let before = [1.0, 3.0, 3.8, 3.89, 3.899];
        let subject = observations(&dae.endpoints(), &before);
        let mut values = simulate_subject(&plan, &subject, &[0.0], solver).unwrap();
        // And the first-order solve, whose stepper carries the sensitivities through the same
        // rejections.
        values.extend(
            simulate_subject_with_sensitivities(&plan, &subject, &[0.0], solver)
                .unwrap()
                .into_iter()
                .map(|row| row.prediction),
        );
        for prediction in &values {
            let want = if plan.endpoints[prediction.endpoint].id.0 == "DV_Z" {
                upper_branch(prediction.time - 1.9)
            } else {
                prediction.time
            };
            assert!(
                (prediction.prediction - want).abs() < 1e-5,
                "{method:?} at t = {}: {} against {want}",
                prediction.time,
                prediction.prediction
            );
        }
        // Past it: no upper root exists. The lower one does (z near -2.1); the solve must refuse,
        // never report it.
        let past = [1.0, 3.95];
        let subject = observations(&dae.endpoints(), &past);
        match simulate_subject(&plan, &subject, &[0.0], solver) {
            Ok(values) => panic!("{method:?}: a solve past the fold reported {values:?}"),
            Err(error) => {
                let message = error.to_string();
                eprintln!("{method:?} past the fold: {message}");
                assert!(message.contains("algebraic"), "{method:?}: {message}");
            }
        }
    }
}

#[test]
fn a_near_singular_constraint_is_refused_below_the_declared_floor() {
    let p = [0.5, 1.0, -0.8, 2.0, 1e-8];
    let dae = linear(p);
    let plan = dae.plan();
    let subject = observations(&dae.endpoints(), &LINEAR_TIMES);
    let solver = policy(1e-8, GenericOdeSolverMethod::Bdf);
    for run in [
        simulate_subject(&plan, &subject, &[0.0], solver).map(|_| ()),
        simulate_subject_with_sensitivities(&plan, &subject, &[0.0], solver).map(|_| ()),
        simulate_subject_with_joint_second_order_sensitivities(&plan, &subject, &[0.0], solver)
            .map(|_| ()),
    ] {
        let message = run.unwrap_err().to_string();
        assert!(message.contains("below the declared floor"), "{message}");
    }
    // The floor is the policy's: lowered past the pivot (about 1.25e-8), the pivot rule passes.
    let mut lowered = solver;
    lowered.tolerances.algebraic_pivot_floor = 1e-9;
    if let Err(error) = simulate_subject(&plan, &subject, &[0.0], lowered) {
        assert!(
            !error.to_string().contains("below the declared floor"),
            "{error}"
        );
    }
    // And a well-conditioned pivot well above it is accepted at the default floor.
    let dae = linear([0.5, 1.0, -0.8, 2.0, 1e-4]);
    let plan = dae.plan();
    simulate_subject(&plan, &subject, &[0.0], solver).unwrap();
}

#[test]
fn a_root_reached_to_rounding_from_a_zero_guess_is_accepted() {
    // SBML Test Suite cases 00534 and 00570: 0 = z - k3 - 0.2 with k3 = 0.7 from a guess of 0.
    // The first Newton step lands within rounding of the root, where no step lowers the residual;
    // the start was refused when that step was measured against the guess's weight (1e-10)
    // instead of the iterate's (0.9).
    let dae = Dae {
        params: vec![("K3", 0.7)],
        compartments: vec!["X"],
        derivatives: vec![neg(mul(vec![state("Z"), state("X")]))],
        algebraic: vec![(
            "Z",
            add(vec![
                state("Z"),
                mul(vec![constant(-1.0), individual("K3_i")]),
                constant(-0.2),
            ]),
            0.0,
        )],
        initial: vec![("X", 1.0)],
    };
    let plan = dae.plan();
    let subject = observations(&dae.endpoints(), &[0.5, 1.0]);
    let values = simulate_subject(&plan, &subject, &[0.0], GenericOdeSolverPolicy::default())
        .expect("a root to rounding is a root");
    for prediction in &values {
        // Endpoint 0 is the state X, endpoint 1 the algebraic variable Z.
        let want = if prediction.endpoint == 1 {
            0.9
        } else {
            mantra_types::math::exp(-0.9 * prediction.time)
        };
        assert!(
            (prediction.prediction - want).abs() < 1e-6 * want,
            "endpoint {} at {}: {} against {want}",
            prediction.endpoint,
            prediction.time,
            prediction.prediction
        );
    }
}

#[test]
fn an_inconsistent_start_with_no_root_is_refused_by_name() {
    // 0 = z^2 + 1 has no real root from any guess.
    let dae = Dae {
        params: vec![("R", 1.0)],
        compartments: vec!["X"],
        derivatives: vec![individual("R_i")],
        algebraic: vec![(
            "Z",
            add(vec![mul(vec![state("Z"), state("Z")]), constant(1.0)]),
            0.3,
        )],
        initial: vec![("X", 0.0)],
    };
    let plan = dae.plan();
    let subject = observations(&dae.endpoints(), &[1.0]);
    let message = simulate_subject(&plan, &subject, &[0.0], GenericOdeSolverPolicy::default())
        .unwrap_err()
        .to_string();
    assert!(message.contains("consistent start"), "{message}");
}

fn population(dae: &Dae, subjects: usize) -> SegmentedPopulation {
    let endpoints = dae.endpoints();
    let mut records = Vec::new();
    for s in 0..subjects {
        for &time in &LINEAR_TIMES {
            for (k, endpoint) in endpoints.iter().enumerate() {
                let (x, z) = oracle::linear_closed_form(&LINEAR, 1.0, time);
                let value = [x.value, z.value][k] * (1.0 + 0.05 * math::sin(s as f64 + time));
                records.push(EventRecord {
                    record_values: Default::default(),
                    nominal_time: None,
                    endpoint: Some(SemanticId(endpoint.clone())),
                    subject: SubjectId(format!("s{s}")),
                    time,
                    order: Some(records.len() as i32),
                    source_row: records.len(),
                    event: EventKind::Observation { value },
                });
            }
        }
    }
    compile_events(&records).unwrap()
}

#[test]
fn a_population_objective_is_the_same_bits_at_any_thread_count() {
    let dae = linear(LINEAR);
    let plan = dae.plan();
    let population = population(&dae, 6);
    let runtime = RuntimePolicy {
        generic_ode_solver: policy(1e-8, GenericOdeSolverMethod::Bdf),
        ..RuntimePolicy::default()
    };
    let at = |threads: usize| {
        mantra_exec::scope(Some(threads), || {
            let evaluation = evaluate_population(&plan, &population, &runtime).unwrap();
            serde_json::to_string(&evaluation).unwrap()
        })
        .unwrap()
    };
    let one = at(1);
    assert!(one.contains("objective"), "{one}");
    for threads in [2, 8] {
        assert_eq!(one, at(threads), "{threads} threads");
    }
}

#[test]
fn the_jet_steppers_run_the_reduced_system() {
    let dae = linear(LINEAR);
    let plan = dae.plan();
    let reference = linear_reference(LINEAR, &LINEAR_TIMES);
    for method in [
        GenericOdeSolverMethod::Tsit45Jet,
        GenericOdeSolverMethod::Vern7Jet,
        GenericOdeSolverMethod::Rodas4Jet,
    ] {
        let mut solver = policy(1e-8, method);
        // `rodas4_jet` has no value-only solve: its value is `rodas4`'s.
        if method == GenericOdeSolverMethod::Rodas4Jet {
            solver.value_only = GenericOdeSolverMethod::Rodas4;
        }
        let errors = compare(
            &dae,
            &plan,
            &reference,
            &LINEAR_TIMES,
            &[1e-12, 1e-12],
            solver,
        );
        eprintln!("linear, {method:?}: {errors:?}");
        assert!(errors.value < 1e-6, "{method:?}: {errors:?}");
        assert!(errors.first_order_gradient < 1e-5, "{method:?}: {errors:?}");
        assert!(errors.gradient < 1e-5, "{method:?}: {errors:?}");
        assert!(errors.hessian < 1e-5, "{method:?}: {errors:?}");
    }
}

/// Third and fourth order (the Laplace log-determinant's sensitivities) and the matrix-free
/// directional derivatives against the closed form: the third derivative by central differences
/// of its exact Hessian.
#[test]
fn the_higher_orders_and_directional_derivatives_reach_the_closed_form() {
    use mantra_engine::{
        simulate_subject_with_directional_sensitivities,
        simulate_subject_with_joint_higher_order_sensitivities,
    };
    use mantra_model::GradingPolicy;
    let dae = linear(LINEAR);
    let plan = dae.plan();
    let endpoints = dae.endpoints();
    let subject = observations(&endpoints, &LINEAR_TIMES);
    let index = coordinates(&plan, &dae);
    let solver = policy(1e-8, GenericOdeSolverMethod::Bdf);
    let closed = |p: [f64; 5], t: f64, s: usize| {
        let (x, z) = oracle::linear_closed_form(&p, 1.0, t);
        [x, z][s].clone()
    };
    let rows = simulate_subject_with_joint_higher_order_sensitivities(
        &plan,
        &subject,
        &[0.0],
        GradingPolicy::Dense,
        solver,
    )
    .unwrap();
    assert_eq!(rows.len(), LINEAR_TIMES.len() * endpoints.len());
    let (mut gradient, mut third) = (0.0_f64, 0.0_f64);
    for row in &rows {
        let t = row.prediction.time;
        let s = endpoints
            .iter()
            .position(|e| *e == plan.endpoints[row.prediction.endpoint].id.0)
            .unwrap();
        let exact = closed(LINEAR, t, s);
        for k in 0..5 {
            gradient = gradient.max(
                (row.dual.d1[index[k]] - exact.gradient[k]).abs()
                    / (exact.gradient[k].abs() + 1e-3),
            );
            let h = 1e-5;
            let (mut up, mut down) = (LINEAR, LINEAR);
            up[k] += h;
            down[k] -= h;
            let (hu, hd) = (closed(up, t, s).hessian, closed(down, t, s).hessian);
            for i in 0..5 {
                for j in 0..5 {
                    let want = (hu[i][j] - hd[i][j]) / (2.0 * h);
                    let got = row.dual.d3[[index[i], index[j], index[k]]];
                    third = third.max((got - want).abs() / (want.abs() + 1e-2));
                }
            }
        }
    }
    eprintln!("linear, fourth-order solve: gradient {gradient:e}, third {third:e}");
    assert!(gradient < 1e-5, "{gradient:e}");
    assert!(third < 1e-4, "{third:e}");

    // One direction along each parameter, and one along their sum.
    let width = plan.fixed_coordinate_labels().len() + 1;
    let mut directions: Vec<Vec<f64>> = index
        .iter()
        .map(|&j| (0..width).map(|i| f64::from(u8::from(i == j))).collect())
        .collect();
    directions.push(
        (0..width)
            .map(|i| f64::from(u8::from(index.contains(&i))))
            .collect(),
    );
    let rows = simulate_subject_with_directional_sensitivities(
        &plan,
        &subject,
        &[0.0],
        &directions,
        solver,
    )
    .unwrap();
    let mut directional = 0.0_f64;
    for row in &rows {
        let t = row.prediction.time;
        let s = endpoints
            .iter()
            .position(|e| *e == plan.endpoints[row.prediction.endpoint].id.0)
            .unwrap();
        let exact = closed(LINEAR, t, s);
        let mut want: Vec<f64> = exact.gradient.clone();
        want.push(exact.gradient.iter().sum());
        for (got, want) in row.directional_derivatives.iter().zip(&want) {
            directional = directional.max((got - want).abs() / (want.abs() + 1e-3));
        }
    }
    eprintln!("linear, directional: {directional:e}");
    assert!(directional < 1e-5, "{directional:e}");
}

/// What slice 1 does not reach is refused by name: the checkpointed adjoint and the affine split.
#[test]
fn the_adjoint_and_the_affine_split_are_refused_by_name() {
    use mantra_engine::conditional_nll_adjoint_gradient;
    use mantra_model::GenericOdeBackendChoice;
    let dae = linear(LINEAR);
    let plan = dae.plan();
    let subject = observations(&dae.endpoints(), &LINEAR_TIMES);
    let message = conditional_nll_adjoint_gradient(
        &plan,
        &subject,
        &[0.0],
        policy(1e-8, GenericOdeSolverMethod::Bdf),
    )
    .unwrap_err()
    .to_string();
    assert!(
        message.contains("checkpointed adjoint") && message.contains("algebraic variables"),
        "{message}"
    );
    let mut split = policy(1e-8, GenericOdeSolverMethod::Tsit45Jet);
    split.backend = GenericOdeBackendChoice::AffineSplit;
    let message = simulate_subject(&plan, &subject, &[0.0], split)
        .unwrap_err()
        .to_string();
    assert!(
        message.contains("affine_split") && message.contains("algebraic variables"),
        "{message}"
    );
}

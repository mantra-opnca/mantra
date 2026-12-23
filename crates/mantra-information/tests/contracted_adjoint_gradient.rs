//! The implicit-adjoint `LaplaceContinuous` gradient by the contracted adjoint (issue #455): one
//! forward solve on the random effects' second-order jets and one backward sweep. It is held to
//! the forward realizations term by term, and to an oracle that shares no derivative code and
//! solves every mode again from the prior mean. A plan outside its envelope is refused by name.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_information::{
    population_laplace_nll_implicit_adjoint_gradient,
    population_laplace_nll_implicit_adjoint_gradient_contracted,
    population_laplace_nll_implicit_adjoint_gradient_network_forward, ContractedAdjointGradient,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeBackendChoice, GenericOdeSolverMethod,
    GradingPolicy, RuntimePolicy,
};
use mantra_types::math::{exp, ln};
use serde_json::{json, Value};

fn read(path: &str) -> Vec<u8> {
    std::fs::read(format!("{}/../../{path}", env!("CARGO_MANIFEST_DIR"))).unwrap()
}

fn read_json(path: &str) -> Value {
    serde_json::from_slice(&read(path)).unwrap()
}

fn population(events: &Value) -> SegmentedPopulation {
    let bytes = serde_json::to_vec(events).unwrap();
    compile_event_document(&load_event_document(&bytes).unwrap().document).unwrap()
}

fn compile(model: &Value, population: &SegmentedPopulation) -> ExecutableModelPlan {
    let plan = load_model_package(&serde_json::to_vec(model).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    mantra_engine::covariates::bind_series_backed_covariates(plan, &population.declarations)
        .unwrap()
}

fn policy(method: GenericOdeSolverMethod) -> RuntimePolicy {
    let mut policy = RuntimePolicy::default();
    policy.generic_ode_solver.higher_order = method;
    policy.generic_ode_solver.backend = GenericOdeBackendChoice::Integrator;
    policy
}

const EXPLICIT: [GenericOdeSolverMethod; 2] = [
    GenericOdeSolverMethod::Tsit45Jet,
    GenericOdeSolverMethod::Vern7Jet,
];

/// Absorption, then elimination that saturates, with an infusion, a bolus, an extravascular dose
/// and a reset, two endpoints (a compartment, and an output that reads a parameter and a random
/// effect), an additive and a prediction-dependent residual variance and a correlated Omega.
fn saturable() -> (Value, Value) {
    let unit = |symbol: &str| json!({"symbol": symbol});
    let fixed = |id: &str| json!({"op": "fixed", "id": id});
    let state = |id: &str| json!({"op": "state", "id": id});
    let individual = |id: &str| json!({"op": "individual", "id": id});
    let lognormal = |id: &str, eta: &str| {
        json!({"op": "multiply", "args": [fixed(id),
            {"op": "exp", "arg": {"op": "random_effect", "id": eta}}]})
    };
    let parameter = |id: &str, value: f64, symbol: &str, role: &str| json!({"id": id, "value": value, "unit": unit(symbol), "domain": "positive", "role": role});
    let absorbed = json!({"op": "multiply", "args": [individual("Ka_i"), state("Depot")]});
    let model = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "saturable",
            "parameters": [
                parameter("VMAX", 30.0, "mg/h", "structural"),
                parameter("KM", 60.0, "mg", "structural"),
                parameter("KA", 0.9, "1/h", "structural"),
                parameter("V", 25.0, "L", "structural"),
                parameter("SIGMA_ADD", 3.0, "mg", "residual"),
                parameter("SIGMA_A", 0.1, "mg/L", "residual"),
                parameter("SIGMA_P", 0.15, "1", "residual"),
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_VMAX", "ETA_V"],
                "covariance": [[0.09, 0.03], [0.03, 0.04]]}],
            "individual_parameters": [
                {"id": "Vmax_i", "unit": unit("mg/h"), "expression": lognormal("VMAX", "ETA_VMAX")},
                {"id": "Km_i", "unit": unit("mg"), "expression": fixed("KM")},
                {"id": "Ka_i", "unit": unit("1/h"), "expression": fixed("KA")},
                {"id": "V_i", "unit": unit("L"), "expression": lognormal("V", "ETA_V")},
            ],
            "components": [{
                "kind": "generic_ode", "id": "PK", "compartments": ["Depot", "Central"],
                "derivatives": [
                    {"op": "negate", "arg": absorbed},
                    {"op": "subtract", "left": absorbed, "right": {"op": "divide",
                        "numerator": {"op": "multiply",
                            "args": [individual("Vmax_i"), state("Central")]},
                        "denominator": {"op": "add",
                            "args": [individual("Km_i"), state("Central")]}}},
                ],
                "dosing": {"mode": "routes", "iv": {"compartment": "Central"},
                    "extravascular": {"compartment": "Depot", "kind": "direct"}},
            }],
            "interface": {"outputs": [{"id": "CONC", "unit": unit("mg/L"), "expression": {
                "op": "divide", "numerator": state("Central"),
                "denominator": individual("V_i")}}]},
            "endpoints": [
                {"id": "AMOUNT", "component": "PK",
                 "prediction": {"compartment": {"id": "Central"}},
                 "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}},
                {"id": "CONC", "component": "PK", "prediction": {"output": {"id": "CONC"}},
                 "likelihood": {"kind": "combined_normal", "sigma_add": "SIGMA_A",
                    "sigma_prop": "SIGMA_P"}},
            ],
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {},
    });
    let mut records = Vec::new();
    for (s, scale) in [(0usize, 1.0), (1, 1.25), (2, 0.8)] {
        let subject = format!("s{s}");
        let row = |records: &Vec<Value>| records.len();
        let mut push = |time: f64, order: Option<i32>, body: Value| {
            let mut record = body;
            let at = row(&records);
            record["subject"] = json!(subject);
            record["time"] = json!(time);
            record["order"] = json!(order);
            record["source_row"] = json!(at);
            records.push(record);
        };
        push(
            0.0,
            Some(0),
            json!({"kind": "dose", "administration": "iv", "amount": 80.0}),
        );
        push(
            2.0,
            Some(0),
            json!({"kind": "dose", "administration": "iv", "amount": 60.0, "rate": 30.0,
                "duration": 2.0}),
        );
        push(
            6.0,
            Some(0),
            json!({"kind": "dose", "administration": "extravascular", "amount": 100.0}),
        );
        push(14.0, Some(0), json!({"kind": "reset"}));
        push(
            14.0,
            Some(1),
            json!({"kind": "dose", "administration": "iv", "amount": 50.0}),
        );
        for (time, value) in [
            (1.0, 62.0),
            (3.0, 72.0),
            (5.0, 60.0),
            (8.0, 88.0),
            (15.0, 36.0),
        ] {
            push(
                time,
                None,
                json!({"kind": "observation", "endpoint": "AMOUNT",
                "value": value * scale}),
            );
        }
        for (time, value) in [(1.5, 2.3), (4.0, 3.2), (9.0, 3.3), (12.0, 2.2), (16.0, 1.1)] {
            push(
                time,
                None,
                json!({"kind": "observation", "endpoint": "CONC",
                "value": value / scale}),
            );
        }
    }
    let events = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": records,
    });
    (model, events)
}

fn neural() -> (Value, Value) {
    (
        read_json("fixtures/neural_hybrid_ode.model.json"),
        read_json("fixtures/neural_hybrid_ode.events.json"),
    )
}

fn worst(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let scale = want.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    assert!(scale > 0.0, "the reference is all zero");
    got.iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs() / scale)
        .fold(0.0, f64::max)
}

/// Every term of the gradient is the forward realization's on the same stepper: the direct term,
/// the log-determinant term, the mode's correction and the adjoint, by subject.
#[test]
fn every_term_is_the_forward_realization_s_on_the_same_stepper() {
    for (label, (model, events), network) in [
        ("neural", neural(), true),
        ("saturable", saturable(), false),
    ] {
        let population = population(&events);
        let plan = compile(&model, &population);
        for method in EXPLICIT {
            let policy = policy(method);
            let label = format!("{label}, {method:?}");
            let forward = if network {
                population_laplace_nll_implicit_adjoint_gradient_network_forward(
                    &plan,
                    &population,
                    &policy,
                    None,
                )
            } else {
                population_laplace_nll_implicit_adjoint_gradient(&plan, &population, &policy)
            }
            .unwrap();
            let ContractedAdjointGradient {
                gradient: contracted,
                direct_terms,
                work,
            } = population_laplace_nll_implicit_adjoint_gradient_contracted(
                &plan,
                &population,
                &policy,
                None,
            )
            .unwrap();
            assert!(contracted.failed_subjects.is_empty(), "{label}");
            assert!(
                work.accepted_steps > 0 && work.backward_walks > 0,
                "{label}"
            );
            for (what, got, want) in [
                (
                    "gradient",
                    &contracted.gradient.gradient.values,
                    &forward.gradient.gradient.values,
                ),
                ("stop", &contracted.stop_values, &forward.stop_values),
                (
                    "correction",
                    &contracted.ebe_sensitivity_correction,
                    &forward.ebe_sensitivity_correction,
                ),
            ] {
                let gap = worst(got, want);
                assert!(gap < 1e-9, "{label}: {what} differs by {gap:e}");
            }
            let theta = plan.fixed_parameter_ids.len() + plan.residual_parameter_count();
            for ((a, b), (subject, direct)) in contracted
                .subjects
                .iter()
                .zip(&forward.subjects)
                .zip(&direct_terms)
            {
                assert_eq!((&a.subject, &a.eta_hat), (&b.subject, &b.eta_hat));
                assert!(worst(&a.adjoint, &b.adjoint) < 1e-8, "{label}: adjoint");
                // The conditional objective's own gradient at the mode is the direct term; what
                // is left of the mode-held gradient is the log-determinant's.
                let events = population.subjects.iter().find(|s| s.subject == *subject);
                let bound =
                    mantra_engine::covariates::bind_subject_covariates(&plan, events.unwrap())
                        .unwrap();
                let jet = mantra_engine::conditional_nll_joint_third_order_derivatives(
                    bound.as_ref().unwrap_or(&plan),
                    events.unwrap(),
                    &a.eta_hat,
                    GradingPolicy::Gradient,
                    policy.generic_ode_solver,
                )
                .unwrap();
                assert!(
                    worst(&direct[..theta], &jet.d1[..theta]) < 1e-9,
                    "{label}: direct"
                );
                let log_determinant = |stop: &[f64], direct: &[f64]| -> Vec<f64> {
                    stop[..theta]
                        .iter()
                        .zip(direct)
                        .map(|(s, d)| s - d)
                        .collect()
                };
                assert!(
                    worst(
                        &log_determinant(&a.stop_gradient, direct),
                        &log_determinant(&b.stop_gradient, &jet.d1),
                    ) < 1e-8,
                    "{label}: log-determinant"
                );
            }
        }
    }
}

/// One compartment with first-order elimination in closed form, scored and maximized here:
/// nothing of the engine, its jets or its mode search.
struct Closed {
    doses: Vec<(f64, f64)>,
    records: Vec<(f64, f64)>,
}

impl Closed {
    /// `[ln CL, ln V, ln sigma_add, ln sigma_prop, ln L11, L21, ln L22]` and a mode search from
    /// zero: `Q + 1/2 ln det (Q_ww)`, in the whitened latent `w`.
    fn objective(&self, x: &[f64; 7]) -> f64 {
        let factor = [[exp(x[4]), 0.0], [x[5], exp(x[6])]];
        let (additive, proportional) = (exp(2.0 * x[2]), exp(2.0 * x[3]));
        let evaluate = |w: [f64; 2]| {
            let eta = [
                factor[0][0] * w[0],
                factor[1][0] * w[0] + factor[1][1] * w[1],
            ];
            let (a, b) = (x[0] + eta[0], x[1] + eta[1]);
            let rate = exp(a - b);
            let (mut q, mut g, mut h) = (0.0, [0.0; 2], [[0.0; 2]; 2]);
            for &(time, value) in &self.records {
                let (mut c, mut c1, mut c2) = (0.0, [0.0; 2], [[0.0; 2]; 2]);
                for &(at, amount) in self.doses.iter().filter(|(at, _)| *at < time) {
                    let kt = rate * (time - at);
                    let term = amount * exp(-b - kt);
                    let u = [-kt, -1.0 + kt];
                    let uu = [[-kt, kt], [kt, -kt]];
                    c += term;
                    for i in 0..2 {
                        c1[i] += term * u[i];
                        for j in 0..2 {
                            c2[i][j] += term * (u[i] * u[j] + uu[i][j]);
                        }
                    }
                }
                let v = additive + proportional * c * c;
                let (v1, v2) = (2.0 * proportional * c, 2.0 * proportional);
                let r = value - c;
                q += 0.5 * (ln(2.0 * std::f64::consts::PI * v) + r * r / v);
                let f1 = 0.5 * (v1 / v - 2.0 * r / v - r * r * v1 / (v * v));
                let f2 = 0.5
                    * (v2 / v - v1 * v1 / (v * v) + 2.0 / v + 4.0 * r * v1 / (v * v)
                        - r * r * v2 / (v * v)
                        + 2.0 * r * r * v1 * v1 / (v * v * v));
                for i in 0..2 {
                    g[i] += f1 * c1[i];
                    for j in 0..2 {
                        h[i][j] += f2 * c1[i] * c1[j] + f1 * c2[i][j];
                    }
                }
            }
            let mut gw = w;
            let mut hw = [[1.0, 0.0], [0.0, 1.0]];
            for i in 0..2 {
                q += 0.5 * w[i] * w[i];
                for a in 0..2 {
                    gw[i] += factor[a][i] * g[a];
                    for j in 0..2 {
                        for b in 0..2 {
                            hw[i][j] += factor[a][i] * h[a][b] * factor[b][j];
                        }
                    }
                }
            }
            (q, gw, hw)
        };
        let mut w = [0.0; 2];
        for _ in 0..50 {
            let (_, g, h) = evaluate(w);
            let det = h[0][0] * h[1][1] - h[0][1] * h[1][0];
            w[0] -= (h[1][1] * g[0] - h[0][1] * g[1]) / det;
            w[1] -= (h[0][0] * g[1] - h[1][0] * g[0]) / det;
        }
        let (q, g, h) = evaluate(w);
        assert!(g[0].abs() + g[1].abs() < 1e-9, "the oracle's mode: {g:?}");
        q + 0.5 * ln(h[0][0] * h[1][1] - h[0][1] * h[1][0])
    }

    /// Richardson's fourth-order central difference, every mode solved again from zero.
    fn gradient(&self, x: &[f64; 7]) -> Vec<f64> {
        (0..7)
            .map(|i| {
                let central = |h: f64| {
                    let at = |by: f64| {
                        let mut x = *x;
                        x[i] += by;
                        self.objective(&x)
                    };
                    (at(h) - at(-h)) / (2.0 * h)
                };
                (4.0 * central(1e-3) - central(2e-3)) / 3.0
            })
            .collect()
    }
}

/// A closed-form one-compartment model solved as an ODE has the gradient of the oracle above, for
/// a correlated and a diagonal Omega and a prediction-dependent residual variance.
#[test]
fn the_gradient_is_an_independent_oracle_s_with_cold_modes() {
    let doses = vec![(0.0, 100.0), (8.0, 60.0)];
    let records = vec![
        (1.0, 5.6),
        (3.0, 3.4),
        (6.0, 1.9),
        (9.0, 4.4),
        (12.0, 2.2),
        (16.0, 0.8),
    ];
    let oracle = Closed { doses, records };
    let mut rows = Vec::new();
    let row = |time: f64, order: Option<i32>, body: Value, rows: &mut Vec<Value>| {
        let mut record = body;
        record["subject"] = json!("s1");
        record["time"] = json!(time);
        record["order"] = json!(order);
        record["source_row"] = json!(rows.len());
        rows.push(record);
    };
    for &(time, amount) in &oracle.doses {
        row(
            time,
            Some(0),
            json!({"kind": "dose", "administration": "iv", "amount": amount}),
            &mut rows,
        );
    }
    for &(time, value) in &oracle.records {
        row(
            time,
            None,
            json!({"kind": "observation", "value": value}),
            &mut rows,
        );
    }
    let population = population(&json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": rows}));
    for covariance in [0.03, 0.0] {
        let lognormal = |id: &str, eta: &str| {
            json!({"op": "multiply", "args": [{"op": "fixed", "id": id},
                {"op": "exp", "arg": {"op": "random_effect", "id": eta}}]})
        };
        let parameter = |id: &str, value: f64, unit: &str, role: &str| {
            json!({"id": id, "value": value, "unit": {"symbol": unit}, "domain": "positive",
                "role": role})
        };
        let model = json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": "closed",
                "parameters": [parameter("CL", 4.0, "L/h", "structural"),
                    parameter("V", 17.0, "L", "structural"),
                    parameter("S_ADD", 0.2, "mg/L", "residual"),
                    parameter("S_PROP", 0.12, "1", "residual")],
                "random_effects": [{"id": "IIV", "effects": ["ETA_CL", "ETA_V"],
                    "covariance": [[0.09, covariance], [covariance, 0.05]]}],
                "individual_parameters": [
                    {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": lognormal("CL", "ETA_CL")},
                    {"id": "V_i", "unit": {"symbol": "L"}, "expression": lognormal("V", "ETA_V")}],
                "components": [{"kind": "generic_ode", "id": "PK", "compartments": ["Central"],
                    "derivatives": [{"op": "negate", "arg": {"op": "multiply", "args": [
                        {"op": "divide", "numerator": {"op": "individual", "id": "CL_i"},
                         "denominator": {"op": "individual", "id": "V_i"}},
                        {"op": "state", "id": "Central"}]}}],
                    "dosing": {"mode": "routes", "iv": {"compartment": "Central"}}}],
                "interface": {"outputs": [{"id": "CONC", "unit": {"symbol": "mg/L"},
                    "expression": {"op": "divide",
                        "numerator": {"op": "state", "id": "Central"},
                        "denominator": {"op": "individual", "id": "V_i"}}}]},
                "endpoints": [{"id": "DV", "component": "PK",
                    "prediction": {"output": {"id": "CONC"}},
                    "likelihood": {"kind": "combined_normal", "sigma_add": "S_ADD",
                        "sigma_prop": "S_PROP"}}],
            },
            "data_bindings": [], "capability_requirements": [], "extensions": {},
        });
        let plan = compile(&model, &population);
        let l11 = 0.09_f64.sqrt();
        let l21 = covariance / l11;
        let l22 = (0.05 - l21 * l21).sqrt();
        let x = [ln(4.0), ln(17.0), ln(0.2), ln(0.12), ln(l11), l21, ln(l22)];
        let expected = oracle.gradient(&x);
        for method in EXPLICIT {
            let mut policy = policy(method);
            policy.generic_ode_solver.tolerances.rtol = 1e-11;
            policy.generic_ode_solver.tolerances.atol = 1e-11;
            policy.eta_tolerance = 1e-10;
            let got = population_laplace_nll_implicit_adjoint_gradient_contracted(
                &plan,
                &population,
                &policy,
                None,
            )
            .unwrap()
            .gradient;
            let names = &got.gradient.gradient.parameters;
            assert_eq!(names.len(), 7, "{names:?}");
            let gap = worst(&got.gradient.gradient.values, &expected);
            assert!(
                gap < 2e-7,
                "{method:?}, covariance {covariance}: {gap:e}\n{names:?}\n{:?}\n{expected:?}",
                got.gradient.gradient.values
            );
        }
    }
}

/// The log-determinant term holds the inverse Hessian where it is. The sweep's `1/2 <H^-1, dG>`
/// is the central difference of `1/2 <H^-1, G>` with the weight frozen, and not that of the same
/// scalar with the weight moving, which is another number.
#[test]
fn the_inverse_hessian_is_a_held_weight() {
    let (model, events) = saturable();
    let population = population(&events);
    let plan = compile(&model, &population);
    let subject = &population.subjects[0];
    let mut policy = policy(GenericOdeSolverMethod::Tsit45Jet);
    policy.generic_ode_solver.tolerances.rtol = 1e-11;
    policy.generic_ode_solver.tolerances.atol = 1e-11;
    let solver = policy.generic_ode_solver;
    let pass = mantra_engine::contracted_adjoint::ContractedAdjoint::new(&plan, solver).unwrap();
    // Prior precision one: `H = G + I` and `D` its inverse's Cholesky-like factor.
    let directions = |g: &[Vec<f64>]| {
        let (a, b, d) = (g[0][0] + 1.0, g[0][1], g[1][1] + 1.0);
        let l11 = a.sqrt();
        let l21 = b / l11;
        let l22 = (d - l21 * l21).sqrt();
        vec![vec![1.0 / l11, -l21 / (l11 * l22)], vec![0.0, 1.0 / l22]]
    };
    let eta = [0.08, -0.05];
    let mut held = None;
    let at = pass
        .pass(&plan, subject, &eta, solver, &mut |g| {
            let d = directions(g);
            held = Some(d.clone());
            Ok(d)
        })
        .unwrap();
    let held = held.unwrap();
    // `1/2 sum_j D_j' G D_j` at another point, with the weight held or taken there.
    let half_trace = |eta: [f64; 2], weight: Option<&Vec<Vec<f64>>>| {
        let mut sum = 0.0;
        pass.pass(&plan, subject, &eta, solver, &mut |g| {
            let d = weight.cloned().unwrap_or_else(|| directions(g));
            for (a, b, j) in [(0, 0), (0, 1), (1, 0), (1, 1)]
                .into_iter()
                .flat_map(|(a, b)| [(a, b, 0), (a, b, 1)])
            {
                sum += 0.5 * d[a][j] * g[a][b] * d[b][j];
            }
            Ok(d)
        })
        .unwrap();
        sum
    };
    let offset = plan.fixed_parameter_ids.len() + plan.residual_parameter_count();
    let mut told_apart = false;
    for a in 0..2 {
        let difference = |weight: Option<&Vec<Vec<f64>>>| {
            let h = 1e-4;
            let moved = |by: f64| {
                let mut eta = eta;
                eta[a] += by;
                half_trace(eta, weight)
            };
            (moved(h) - moved(-h)) / (2.0 * h)
        };
        let swept = at.stop[offset + a] - at.direct[offset + a];
        let frozen = difference(Some(&held));
        assert!(
            (swept - frozen).abs() < 1e-5 * frozen.abs().max(1.0),
            "{swept} {frozen}"
        );
        told_apart |= (swept - difference(None)).abs() > 1e-2 * swept.abs();
    }
    assert!(told_apart, "the two weights give one derivative here");
}

#[test]
fn the_gradient_is_bitwise_thread_invariant() {
    let (model, events) = neural();
    let population = population(&events);
    let plan = compile(&model, &population);
    let run = |threads: usize| {
        let policy = RuntimePolicy {
            num_threads: Some(threads),
            ..policy(GenericOdeSolverMethod::Tsit45Jet)
        };
        let result = population_laplace_nll_implicit_adjoint_gradient_contracted(
            &plan,
            &population,
            &policy,
            None,
        )
        .unwrap();
        let bits: Vec<u64> = result
            .gradient
            .gradient
            .gradient
            .values
            .iter()
            .map(|v| v.to_bits())
            .collect();
        (bits, result.work)
    };
    let one = run(1);
    assert_eq!(one, run(2));
    assert_eq!(one, run(8));
}

/// What a subject's mode search or factorization leaves short is named as the forward realization
/// names it: a search stopped short, a Hessian that is not positive definite, a subject that fails.
#[test]
fn failures_are_named_and_counted_as_the_forward_realization_does() {
    let (model, mut events) = saturable();
    let clean = population(&events);
    let plan = compile(&model, &clean);
    let mut policy = policy(GenericOdeSolverMethod::Tsit45Jet);
    policy.capture_subject_failures = true;
    let compare = |population: &SegmentedPopulation, policy: &RuntimePolicy| {
        let forward =
            population_laplace_nll_implicit_adjoint_gradient(&plan, population, policy).unwrap();
        let contracted = population_laplace_nll_implicit_adjoint_gradient_contracted(
            &plan, population, policy, None,
        )
        .unwrap()
        .gradient;
        assert_eq!(contracted.failed_subjects, forward.failed_subjects);
        assert_eq!(
            contracted.unconverged_subjects,
            forward.unconverged_subjects
        );
        assert_eq!(contracted.damped_subjects, forward.damped_subjects);
        assert_eq!(contracted.total_subjects, forward.total_subjects);
        assert_eq!(contracted.evaluated_subjects, forward.evaluated_subjects);
        forward
    };
    let short = RuntimePolicy {
        eta_max_iterations: 1,
        ..policy.clone()
    };
    assert!(!compare(&clean, &short).unconverged_subjects.is_empty());

    // A search left after one step where the conditional objective is not convex: the subject has
    // no Laplace term, so it fails by that name and stays in the denominator.
    let stranded = &clean.subjects[0].subject;
    let mut cache = mantra_engine::SubjectModeCache::new();
    cache.record(stranded.clone(), vec![-4.0, 0.0]);
    let from_there = |policy: &RuntimePolicy| {
        population_laplace_nll_implicit_adjoint_gradient_contracted(
            &plan,
            &clean,
            policy,
            Some(&cache),
        )
    };
    let captured = from_there(&short).unwrap().gradient;
    assert_eq!(captured.failed_subjects, std::slice::from_ref(stranded));
    assert_eq!(
        (captured.total_subjects, captured.evaluated_subjects),
        (3, 2)
    );
    let error = from_there(&RuntimePolicy {
        capture_subject_failures: false,
        ..short.clone()
    })
    .unwrap_err()
    .to_string();
    assert!(error.contains("positive definite"), "{error}");

    // An observation whose square overflows: the subject fails, stays in the denominator, and the
    // others are evaluated.
    let records = events["records"].as_array_mut().unwrap();
    for record in records.iter_mut() {
        if record["subject"] == "s2" && record["kind"] == "observation" {
            record["value"] = json!(1e200);
        }
    }
    let broken = population(&events);
    let forward = compare(&broken, &policy);
    assert_eq!(forward.failed_subjects.len(), 1);
    assert_eq!(forward.total_subjects, 3);
}

/// Every feature outside the envelope is refused by its own name.
#[test]
fn a_plan_outside_the_envelope_is_refused_by_name() {
    let refusal = |model: &Value, policy: &RuntimePolicy| {
        let empty = population(&neural().1);
        let plan = load_model_package(&serde_json::to_vec(model).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap();
        population_laplace_nll_implicit_adjoint_gradient_contracted(&plan, &empty, policy, None)
            .expect_err("accepted")
            .to_string()
    };
    let covered = policy(GenericOdeSolverMethod::Tsit45Jet);
    for (path, reason) in [
        (
            "fixtures/one_compartment_oral.model.json",
            "not a generic_ode",
        ),
        (
            "fixtures/generic_ode_transit_savic_nonlinear.model.json",
            "transit input",
        ),
        (
            "fixtures/one_compartment_oral_iov_same.model.json",
            "not a generic_ode",
        ),
    ] {
        let message = refusal(&read_json(path), &covered);
        assert!(message.contains(reason), "{path}: {message}");
    }
    let (model, _) = saturable();
    for (method, reason) in [
        (GenericOdeSolverMethod::Bdf, "higher-order method is Bdf"),
        (
            GenericOdeSolverMethod::Rodas4Jet,
            "higher-order method is Rodas4Jet",
        ),
    ] {
        let message = refusal(&model, &policy(method));
        assert!(message.contains(reason), "{message}");
    }
    let mut split = covered.clone();
    split.generic_ode_solver.backend = GenericOdeBackendChoice::AffineSplit;
    assert!(refusal(&model, &split).contains("affine_split"));

    let edit = |change: &dyn Fn(&mut Value)| {
        let mut model = model.clone();
        change(&mut model["scientific_model"]);
        model
    };
    let central = json!({"op": "state", "id": "Central"});
    for (changed, reason) in [
        (
            edit(&|m| {
                let inner = m["components"][0]["derivatives"][0].clone();
                m["components"][0]["derivatives"][0] =
                    json!({"op": "negate", "arg": {"op": "abs", "arg": inner}});
            }),
            "`abs`",
        ),
        (
            edit(&|m| {
                m["interface"]["outputs"][0]["expression"]["numerator"] = json!({"op": "max", "left": central, "right": {"op": "multiply",
                        "args": [{"op": "constant", "value": 0.5}, central]}});
            }),
            "`max`",
        ),
        (
            edit(&|m| {
                m["components"][0]["initial_state"] =
                    json!({"Central": {"source": "individual", "id": "Km_i"}});
            }),
            "initial states",
        ),
    ] {
        let message = refusal(&changed, &covered);
        assert!(message.contains(reason), "{reason}: {message}");
        assert!(message.contains("contracted adjoint"), "{message}");
    }
}

/// Every committed `generic_ode` fixture either has the forward realization's gradient or is
/// refused by the pass's own name: a feature the envelope forgets would give a third outcome.
#[test]
fn every_generic_ode_fixture_agrees_with_the_forward_gradient_or_is_refused_by_name() {
    let mut agreed = Vec::new();
    let mut refused = Vec::new();
    for stem in [
        "generic_ode_multi_route",
        "hidden_markov_fev1_emission_treatment",
        "hidden_markov_shared_chain_bivariate",
        "neural_hybrid_ode",
        "one_compartment_iv_bolus_michaelis_menten",
        "two_compartment_iv_bolus",
        "frem/linear_ordinal",
    ] {
        let mut population = population(&read_json(&format!("fixtures/{stem}.events.json")));
        population.subjects.truncate(2);
        let plan = compile(
            &read_json(&format!("fixtures/{stem}.model.json")),
            &population,
        );
        let policy = policy(GenericOdeSolverMethod::Tsit45Jet);
        match population_laplace_nll_implicit_adjoint_gradient_contracted(
            &plan,
            &population,
            &policy,
            None,
        ) {
            Ok(result) => {
                let forward =
                    population_laplace_nll_implicit_adjoint_gradient(&plan, &population, &policy)
                        .unwrap();
                let gap = worst(
                    &result.gradient.gradient.gradient.values,
                    &forward.gradient.gradient.values,
                );
                assert!(gap < 1e-8, "{stem}: {gap:e}");
                agreed.push(stem);
            }
            Err(error) => {
                let message = error.to_string();
                assert!(message.contains("contracted adjoint"), "{stem}: {message}");
                refused.push(stem);
            }
        }
    }
    assert_eq!(
        (agreed.len(), refused.len()),
        (4, 3),
        "{agreed:?} {refused:?}"
    );
}

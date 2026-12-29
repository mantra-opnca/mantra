//! The contracted adjoint beyond six random effects (issue #502,
//! `validation/contracted_adjoint_width/protocol.json`): the gradient at 7, 8, 12 and 16 effects
//! against an oracle written here in closed form (W2), against differences of the engine's
//! objective with every mode solved again (W3), at 1, 2 and 8 threads (W4), and its Hessian's
//! action against differences of the gradient (W6). No width is refused: one with no compiled copy
//! of the pass runs the copy sized as it starts, which gives a compiled width its bits.

use mantra_data::SegmentedPopulation;
use mantra_information::contracted_curvature::PopulationContractedCurvature;
use mantra_information::population_laplace_nll_implicit_adjoint_gradient_contracted;
use mantra_information::MatrixFreeOperator;
use mantra_model::{ExecutableModelPlan, GenericOdeSolverMethod, RuntimePolicy};
use mantra_types::math::{cos, exp, ln, sin};
use serde_json::{json, Value};

#[path = "support/contracted_cases.rs"]
mod cases;
use cases::*;

const SAMPLES: [f64; 10] = [0.25, 0.5, 1.0, 2.0, 3.5, 5.0, 8.0, 12.0, 16.0, 24.0];

fn clearance(k: usize) -> f64 {
    2.0 + 1.5 * k as f64
}

fn volume(k: usize) -> f64 {
    10.0 + 3.0 * k as f64
}

fn start(k: usize) -> f64 {
    1.0 + 5.0 / (k as f64 + 1.0)
}

fn deviation(e: usize) -> f64 {
    (0.04 + 0.01 * e as f64).sqrt()
}

/// `terms` one-compartment disposition curves summed in one concentration, with `effects` random
/// effects: the clearance and the volume of each term in turn. Scored and maximized here, with
/// nothing of the engine, its jets or its mode search.
struct Sum {
    effects: usize,
    subjects: Vec<Vec<(f64, f64)>>,
}

impl Sum {
    fn terms(&self) -> usize {
        self.effects.div_ceil(2)
    }

    fn of(effects: usize) -> Self {
        let terms = effects.div_ceil(2);
        let subjects = (0..2)
            .map(|s| {
                SAMPLES
                    .iter()
                    .enumerate()
                    .map(|(i, &time)| {
                        let clean: f64 = (0..terms)
                            .map(|k| start(k) * exp(-clearance(k) / volume(k) * time))
                            .sum();
                        let value = clean * (1.0 + 0.08 * sin(3.1 * i as f64 + s as f64))
                            + 0.05 * cos(1.3 * i as f64 + 2.0 * s as f64);
                        (time, value)
                    })
                    .collect()
            })
            .collect();
        Self { effects, subjects }
    }

    /// The chart point: `ln CL_k, ln V_k` by term, `ln C0_k`, the two residual scales' logarithms
    /// and the Omega factor's lower triangle by rows, a diagonal entry by its logarithm.
    fn point(&self, correlation: f64) -> Vec<f64> {
        let (q, m) = (self.effects, self.terms());
        let mut x = Vec::new();
        for k in 0..m {
            x.extend([ln(clearance(k)), ln(volume(k))]);
        }
        x.extend((0..m).map(|k| ln(start(k))));
        x.extend([ln(0.05), ln(0.1)]);
        let factor = cholesky(&covariance(q, correlation)).expect("a covariance");
        for (i, row) in factor.iter().enumerate() {
            for (j, &entry) in row.iter().enumerate().take(i + 1) {
                x.push(if i == j { ln(entry) } else { entry });
            }
        }
        x
    }

    fn objective(&self, x: &[f64]) -> f64 {
        let (q, m) = (self.effects, self.terms());
        let residual = 3 * m;
        let (additive, proportional) = (exp(2.0 * x[residual]), exp(2.0 * x[residual + 1]));
        let mut factor = vec![vec![0.0; q]; q];
        let mut at = residual + 2;
        for (i, row) in factor.iter_mut().enumerate() {
            for (j, entry) in row.iter_mut().enumerate().take(i + 1) {
                *entry = if i == j { exp(x[at]) } else { x[at] };
                at += 1;
            }
        }
        assert_eq!(at, x.len());
        let mut total = 0.0;
        for records in &self.subjects {
            let evaluate = |w: &[f64]| {
                let eta: Vec<f64> = (0..q)
                    .map(|i| (0..=i).map(|j| factor[i][j] * w[j]).sum())
                    .collect();
                let (mut value, mut g, mut h) = (0.0, vec![0.0; q], vec![vec![0.0; q]; q]);
                for &(time, observed) in records {
                    let (mut c, mut c1, mut c2) = (0.0, vec![0.0; q], vec![vec![0.0; q]; q]);
                    for k in 0..m {
                        let (a, b) = (2 * k, 2 * k + 1);
                        let log_rate = x[a] + eta[a] - x[b] - if b < q { eta[b] } else { 0.0 };
                        let kt = exp(log_rate) * time;
                        let term = exp(x[2 * m + k] - kt);
                        c += term;
                        c1[a] -= kt * term;
                        c2[a][a] += term * (kt * kt - kt);
                        if b < q {
                            c1[b] += kt * term;
                            c2[b][b] += term * (kt * kt - kt);
                            c2[a][b] += term * (kt - kt * kt);
                            c2[b][a] += term * (kt - kt * kt);
                        }
                    }
                    let v = additive + proportional * c * c;
                    let (v1, v2) = (2.0 * proportional * c, 2.0 * proportional);
                    let r = observed - c;
                    value += 0.5 * (ln(2.0 * std::f64::consts::PI * v) + r * r / v);
                    let f1 = 0.5 * (v1 / v - 2.0 * r / v - r * r * v1 / (v * v));
                    let f2 = 0.5
                        * (v2 / v - v1 * v1 / (v * v) + 2.0 / v + 4.0 * r * v1 / (v * v)
                            - r * r * v2 / (v * v)
                            + 2.0 * r * r * v1 * v1 / (v * v * v));
                    for i in 0..q {
                        g[i] += f1 * c1[i];
                        for j in 0..q {
                            h[i][j] += f2 * c1[i] * c1[j] + f1 * c2[i][j];
                        }
                    }
                }
                // In the whitened latent: `L' g + w` and `L' h L + I`.
                let mut gw = w.to_vec();
                let mut hw = vec![vec![0.0; q]; q];
                for i in 0..q {
                    value += 0.5 * w[i] * w[i];
                    hw[i][i] = 1.0;
                    for a in i..q {
                        gw[i] += factor[a][i] * g[a];
                        for j in 0..q {
                            for b in j..q {
                                hw[i][j] += factor[a][i] * h[a][b] * factor[b][j];
                            }
                        }
                    }
                }
                (value, gw, hw)
            };
            let mut w = vec![0.0; q];
            let mut ended = false;
            for _ in 0..200 {
                let (value, g, h) = evaluate(&w);
                if g.iter().fold(0.0_f64, |m, v| m.max(v.abs())) < 1e-11 {
                    ended = true;
                    break;
                }
                // A damped Newton step: the Hessian shifted until it factors, the step halved
                // until the value falls.
                let mut shift = 0.0;
                let lower = loop {
                    let mut shifted = h.clone();
                    for (i, row) in shifted.iter_mut().enumerate() {
                        row[i] += shift;
                    }
                    match cholesky(&shifted) {
                        Some(lower) => break lower,
                        None => shift = if shift == 0.0 { 1e-3 } else { 10.0 * shift },
                    }
                };
                let step = solve(&lower, &g);
                let mut scale = 1.0;
                loop {
                    let trial: Vec<f64> = w.iter().zip(&step).map(|(w, s)| w - scale * s).collect();
                    // Near the mode the fall is below rounding, so the full step is taken there.
                    if evaluate(&trial).0 <= value + 1e-13 * (1.0 + value.abs()) || scale < 1e-12 {
                        w = trial;
                        break;
                    }
                    scale *= 0.5;
                }
            }
            assert!(ended, "the oracle's mode search did not end");
            let (value, _, h) = evaluate(&w);
            let lower = cholesky(&h).expect("the oracle's Hessian at its mode");
            total += value + (0..q).map(|i| ln(lower[i][i])).sum::<f64>();
        }
        total
    }

    /// Richardson's fourth-order central difference, every mode solved again from zero.
    fn gradient(&self, x: &[f64]) -> Vec<f64> {
        (0..x.len())
            .map(|i| {
                let central = |h: f64| {
                    let at = |by: f64| {
                        let mut x = x.to_vec();
                        x[i] += by;
                        self.objective(&x)
                    };
                    (at(h) - at(-h)) / (2.0 * h)
                };
                (4.0 * central(1e-3) - central(2e-3)) / 3.0
            })
            .collect()
    }

    /// The same model as a package: a `generic_ode` whose every start reads a volume and its
    /// random effect, and one endpoint with a combined residual variance.
    fn package(&self, correlation: f64) -> (Value, Value) {
        let (q, m) = (self.effects, self.terms());
        let fixed = |id: String| json!({"op": "fixed", "id": id});
        let individual = |id: String| json!({"op": "individual", "id": id});
        let positive = |id: String, value: f64, unit: &str, role: &str| {
            json!({"id": id, "value": value, "unit": {"symbol": unit}, "domain": "positive",
                "role": role})
        };
        let (mut parameters, mut individuals, mut effects) = (Vec::new(), Vec::new(), Vec::new());
        let (mut compartments, mut derivatives, mut outputs) = (Vec::new(), Vec::new(), Vec::new());
        let mut starts = serde_json::Map::new();
        for k in 0..m {
            parameters.push(positive(
                format!("CL{k}"),
                clearance(k),
                "L/h",
                "structural",
            ));
            parameters.push(positive(format!("V{k}"), volume(k), "L", "structural"));
        }
        for k in 0..m {
            parameters.push(positive(format!("C0{k}"), start(k), "mg/L", "structural"));
            for (name, unit, effect) in [("CL", "L/h", 2 * k), ("V", "L", 2 * k + 1)] {
                let expression = if effect < q {
                    effects.push(format!("ETA_{name}{k}"));
                    json!({"op": "multiply", "args": [fixed(format!("{name}{k}")),
                        {"op": "exp", "arg": {"op": "random_effect", "id": format!("ETA_{name}{k}")}}]})
                } else {
                    fixed(format!("{name}{k}"))
                };
                individuals.push(
                    json!({"id": format!("{name}{k}_i"), "unit": {"symbol": unit},
                    "expression": expression}),
                );
            }
            individuals.push(json!({"id": format!("A{k}"), "unit": {"symbol": "mg"},
                "expression": {"op": "multiply",
                    "args": [fixed(format!("C0{k}")), individual(format!("V{k}_i"))]}}));
            compartments.push(format!("P{k}"));
            derivatives.push(json!({"op": "negate", "arg": {"op": "multiply", "args": [
                {"op": "divide", "numerator": individual(format!("CL{k}_i")),
                 "denominator": individual(format!("V{k}_i"))},
                {"op": "state", "id": format!("P{k}")}]}}));
            starts.insert(
                format!("P{k}"),
                json!({"source": "individual", "id": format!("A{k}")}),
            );
            outputs.push(json!({"op": "divide",
                "numerator": {"op": "state", "id": format!("P{k}")},
                "denominator": individual(format!("V{k}_i"))}));
        }
        parameters.push(positive("S_ADD".into(), 0.05, "mg/L", "residual"));
        parameters.push(positive("S_PROP".into(), 0.1, "1", "residual"));
        let model = json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": "summed",
                "parameters": parameters,
                "random_effects": [{"id": "IIV", "effects": effects,
                    "covariance": covariance(q, correlation)}],
                "individual_parameters": individuals,
                "components": [{"kind": "generic_ode", "id": "PK", "compartments": compartments,
                    "derivatives": derivatives, "initial_state": starts,
                    "dosing": {"mode": "routes", "iv": {"compartment": "P0"}}}],
                "interface": {"outputs": [{"id": "CONC", "unit": {"symbol": "mg/L"},
                    "expression": {"op": "add", "args": outputs}}]},
                "endpoints": [{"id": "DV", "component": "PK",
                    "prediction": {"output": {"id": "CONC"}},
                    "likelihood": {"kind": "combined_normal", "sigma_add": "S_ADD",
                        "sigma_prop": "S_PROP"}}],
            },
            "data_bindings": [], "capability_requirements": [], "extensions": {},
        });
        let mut rows = Vec::new();
        for (s, records) in self.subjects.iter().enumerate() {
            for &(time, value) in records {
                rows.push(json!({"kind": "observation", "value": value,
                    "subject": format!("s{s}"), "time": time, "order": null,
                    "source_row": rows.len()}));
            }
        }
        let events = json!({
            "schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": rows});
        (model, events)
    }
}

fn covariance(q: usize, correlation: f64) -> Vec<Vec<f64>> {
    (0..q)
        .map(|i| {
            (0..q)
                .map(|j| deviation(i) * deviation(j) * if i == j { 1.0 } else { correlation })
                .collect()
        })
        .collect()
}

/// The lower factor of a symmetric matrix, or `None` where a pivot is not positive: the test's
/// own, so that the oracle shares nothing with what it checks.
fn cholesky(a: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
    let n = a.len();
    let mut l = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let sum: f64 = a[i][j] - (0..j).map(|k| l[i][k] * l[j][k]).sum::<f64>();
            if i == j {
                if sum <= 0.0 {
                    return None;
                }
                l[i][i] = sum.sqrt();
            } else {
                l[i][j] = sum / l[j][j];
            }
        }
    }
    Some(l)
}

fn solve(lower: &[Vec<f64>], right: &[f64]) -> Vec<f64> {
    let n = right.len();
    let mut y = right.to_vec();
    for i in 0..n {
        for k in 0..i {
            y[i] -= lower[i][k] * y[k];
        }
        y[i] /= lower[i][i];
    }
    for i in (0..n).rev() {
        for k in i + 1..n {
            y[i] -= lower[k][i] * y[k];
        }
        y[i] /= lower[i][i];
    }
    y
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

fn tight(method: GenericOdeSolverMethod) -> RuntimePolicy {
    let mut policy = policy(method);
    policy.generic_ode_solver.second_order = method;
    policy.generic_ode_solver.tolerances.rtol = 1e-11;
    policy.generic_ode_solver.tolerances.atol = 1e-11;
    policy.eta_tolerance = 1e-10;
    policy
}

/// W2 at one width: the gradient is the oracle's, for a correlated and a diagonal Omega.
fn holds_to_the_oracle(effects: usize) {
    let oracle = Sum::of(effects);
    for correlation in [0.2, 0.0] {
        let (model, events) = oracle.package(correlation);
        let population = population(&events);
        let plan = compile(&model, &population);
        let x = oracle.point(correlation);
        let expected = oracle.gradient(&x);
        for method in EXPLICIT {
            let got = population_laplace_nll_implicit_adjoint_gradient_contracted(
                &plan,
                &population,
                &tight(method),
                None,
            )
            .unwrap()
            .gradient;
            assert!(got.failed_subjects.is_empty());
            let names = &got.gradient.gradient.parameters;
            assert_eq!(names.len(), x.len(), "{names:?}");
            let gap = worst(&got.gradient.gradient.values, &expected);
            println!("{effects} effects, {method:?}, correlation {correlation}: {gap:e}");
            assert!(
                gap < 2e-7,
                "{effects} effects, {method:?}, correlation {correlation}: {gap:e}\n{names:?}\n{:?}\n{expected:?}",
                got.gradient.gradient.values
            );
        }
    }
}

#[test]
fn seven_effects_hold_to_the_closed_form_oracle() {
    holds_to_the_oracle(7);
}

#[test]
fn eight_effects_hold_to_the_closed_form_oracle() {
    holds_to_the_oracle(8);
}

#[test]
fn twelve_effects_hold_to_the_closed_form_oracle() {
    holds_to_the_oracle(12);
}

#[test]
fn sixteen_effects_hold_to_the_closed_form_oracle() {
    holds_to_the_oracle(16);
}

/// The hybrid neural ODE with `effects` random effects: lognormal on CL, Ka, V1, Q and V2 in
/// turn, then each a network input of its own.
fn wide_network(effects: usize) -> (ExecutableModelPlan, SegmentedPopulation) {
    let (mut model, events) = neural();
    let scientific = &mut model["scientific_model"];
    let carriers = [
        ("CL", "ETA_CL"),
        ("Ka", "ETA_KA"),
        ("V1", "ETA_V1"),
        ("Q", "ETA_Q"),
        ("V2", "ETA_V2"),
    ];
    let mut ids = Vec::new();
    for (name, effect) in carriers.iter().take(effects) {
        ids.push(effect.to_string());
        for individual in scientific["individual_parameters"].as_array_mut().unwrap() {
            if individual["id"] == format!("{name}_i") {
                individual["expression"] = json!({"op": "multiply", "args": [
                    {"op": "fixed", "id": name},
                    {"op": "exp", "arg": {"op": "random_effect", "id": effect}}]});
            }
        }
    }
    // A carrier the fixture gives an effect that this width does not keep reads its typical value.
    for (name, effect) in carriers.iter().skip(effects) {
        for individual in scientific["individual_parameters"].as_array_mut().unwrap() {
            if individual["id"] == format!("{name}_i")
                && individual["expression"].to_string().contains(effect)
            {
                individual["expression"] = json!({"op": "fixed", "id": name});
            }
        }
    }
    let extra = effects.saturating_sub(carriers.len());
    let network = &mut scientific["networks"][0];
    network.as_object_mut().unwrap().remove("initialization");
    let before = network["inputs"].as_array().unwrap().len();
    let units = network["layers"][0]["width"].as_u64().unwrap() as usize;
    let mut added = Vec::new();
    for z in 0..extra {
        ids.push(format!("ETA_Z{z}"));
        network["inputs"].as_array_mut().unwrap().push(
            json!({"id": format!("Z{z}"), "center": 0.0, "scale": 1.0, "unit": {"symbol": "1"}}),
        );
    }
    let old: Vec<Value> = network["layers"][0]["weights"].as_array().unwrap().clone();
    let mut weights = Vec::new();
    for unit in 0..units {
        weights.extend(old[unit * before..(unit + 1) * before].iter().cloned());
        for z in 0..extra {
            let name = format!("FLUX_L1_W{unit}_{}", before + z);
            weights.push(json!({"parameter": name}));
            added.push(json!({"id": name, "domain": "real", "role": "structural",
                "unit": {"symbol": "1"},
                "value": 0.35 * sin(1.0 + 2.3 * unit as f64 + 0.9 * z as f64)}));
        }
    }
    network["layers"][0]["weights"] = json!(weights);
    scientific["parameters"]
        .as_array_mut()
        .unwrap()
        .extend(added);
    let deviations: Vec<f64> = (0..effects).map(|e| 0.3 + 0.02 * e as f64).collect();
    scientific["random_effects"] = json!([{"id": "IIV", "effects": ids,
        "covariance": (0..effects).map(|i| (0..effects).map(|j|
            deviations[i] * deviations[j] * if i == j { 1.0 } else { 0.2 }).collect::<Vec<_>>())
            .collect::<Vec<_>>()}]);
    // Every call of the network takes the new inputs after its own.
    fn extend(node: &mut Value, extra: usize) {
        match node {
            Value::Object(map) => {
                if map.get("op") == Some(&json!("network")) {
                    let inputs = map["inputs"].as_array_mut().unwrap();
                    for z in 0..extra {
                        inputs.push(json!({"op": "random_effect", "id": format!("ETA_Z{z}")}));
                    }
                }
                for value in map.values_mut() {
                    extend(value, extra);
                }
            }
            Value::Array(items) => items.iter_mut().for_each(|item| extend(item, extra)),
            _ => {}
        }
    }
    extend(&mut scientific["components"], extra);
    let mut population = population(&events);
    // Two subjects keep these tests in the quick tier; the study runs all of them.
    population.subjects.truncate(2);
    (compile(&model, &population), population)
}

/// A direction over every coordinate, no two entries alike.
fn mixed_direction(dimension: usize, offset: f64) -> Vec<f64> {
    (0..dimension)
        .map(|i| sin(offset + 1.7 * i as f64))
        .collect()
}

/// The plan moved by `by` along `direction` on its charts.
fn moved(plan: &ExecutableModelPlan, direction: &[f64], by: f64) -> ExecutableModelPlan {
    let fixed = plan.fixed_log_coordinates();
    let residual = plan.residual_log_coordinates();
    let mut lower = plan.omega_lower().unwrap().to_vec();
    for (k, (a, b)) in plan.omega_free_coordinate_entries().into_iter().enumerate() {
        let by = by * direction[fixed.len() + residual.len() + k];
        lower[a][b] = if a == b {
            lower[a][b] * exp(by)
        } else {
            lower[a][b] + by
        };
    }
    let step = |at: &[f64], from: usize| -> Vec<f64> {
        at.iter()
            .enumerate()
            .map(|(i, x)| x + by * direction[from + i])
            .collect()
    };
    plan.with_fixed_log_coordinates(&step(&fixed, 0))
        .unwrap()
        .with_residual_log_coordinates(&step(&residual, fixed.len()))
        .unwrap()
        .with_omega_factor(&lower)
        .unwrap()
}

/// W3: at sixteen effects on the network model the gradient along a direction that mixes every
/// coordinate is the central difference of the engine's objective, every mode searched again
/// from the prior mean. The objective is the production one; the derivative code is not shared.
#[test]
fn sixteen_effects_on_a_network_are_the_differences_of_the_objective() {
    let (plan, population) = wide_network(16);
    let mut policy = tight(GenericOdeSolverMethod::Vern7Jet);
    policy.generic_ode_solver.tolerances.rtol = 1e-12;
    policy.generic_ode_solver.tolerances.atol = 1e-13;
    policy.eta_tolerance = 1e-11;
    let got = population_laplace_nll_implicit_adjoint_gradient_contracted(
        &plan,
        &population,
        &policy,
        None,
    )
    .unwrap()
    .gradient;
    assert!(got.failed_subjects.is_empty());
    let gradient = &got.gradient.gradient.values;
    let objective = |plan: &ExecutableModelPlan| {
        mantra_engine::evaluate_population(plan, &population, &policy)
            .unwrap()
            .objective
            .expect("an objective")
    };
    let offset = 0.4;
    let direction = mixed_direction(gradient.len(), offset);
    let central = |h: f64| {
        (objective(&moved(&plan, &direction, h)) - objective(&moved(&plan, &direction, -h)))
            / (2.0 * h)
    };
    let want = (4.0 * central(5e-4) - central(1e-3)) / 3.0;
    let along: f64 = gradient.iter().zip(&direction).map(|(g, d)| g * d).sum();
    let scale = gradient
        .iter()
        .zip(&direction)
        .fold(0.0_f64, |m, (g, d)| m.max((g * d).abs()));
    let gap = (along - want).abs() / scale;
    println!("offset {offset}: {along:e} against {want:e}, {gap:e}");
    assert!(
        gap < 1e-5,
        "offset {offset}: {along} against {want}, {gap:e}"
    );
}

/// W4: the same bytes at 1, 2 and 8 threads at sixteen effects.
#[test]
fn sixteen_effects_are_bitwise_thread_invariant() {
    let (plan, population) = wide_network(16);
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

/// W6: at eight effects the Hessian's action is the difference of the gradient, every mode
/// searched again.
#[test]
fn eight_effects_have_the_hessian_of_their_gradient() {
    let (plan, population) = wide_network(8);
    let mut policy = policy(GenericOdeSolverMethod::Vern7Jet);
    policy.generic_ode_solver.tolerances.rtol = 1e-12;
    policy.generic_ode_solver.tolerances.atol = 1e-13;
    policy.eta_tolerance = 1e-11;
    let curvature = PopulationContractedCurvature::new(&plan, &population, &policy, None).unwrap();
    let direction = mixed_direction(curvature.dimension(), 0.8);
    let gradient = |by: f64| {
        population_laplace_nll_implicit_adjoint_gradient_contracted(
            &moved(&plan, &direction, by),
            &population,
            &policy,
            None,
        )
        .unwrap()
        .gradient
        .gradient
        .gradient
        .values
    };
    let central = |h: f64| -> Vec<f64> {
        gradient(h)
            .iter()
            .zip(&gradient(-h))
            .map(|(u, d)| (u - d) / (2.0 * h))
            .collect()
    };
    let (near, far) = (central(5e-4), central(1e-3));
    let want: Vec<f64> = near
        .iter()
        .zip(&far)
        .map(|(n, f)| (4.0 * n - f) / 3.0)
        .collect();
    let gap = worst(&curvature.apply(&direction).unwrap(), &want);
    println!("eight effects: {gap:e} from the differences");
    assert!(gap < 1e-6, "{gap:e}");
}

/// No width is refused: the widths between the compiled ones, and two past the widest, hold to
/// the oracle on the copy of the pass sized as it starts.
#[test]
fn nine_effects_hold_to_the_closed_form_oracle() {
    holds_to_the_oracle(9);
}

#[test]
fn thirteen_effects_hold_to_the_closed_form_oracle() {
    holds_to_the_oracle(13);
}

#[test]
fn twenty_effects_hold_to_the_closed_form_oracle() {
    holds_to_the_oracle(20);
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn thirty_two_effects_hold_to_the_closed_form_oracle() {
    holds_to_the_oracle(32);
}

/// The copy sized as it starts gives every compiled width its bits: the pass, and the pass with
/// its derivatives along two directions.
#[test]
fn the_run_time_width_gives_a_compiled_width_its_bits() {
    use mantra_engine::contracted_adjoint::{compiled_for, ContractedAdjoint};
    use mantra_model::Tangent;
    for effects in (1..=16).filter(|q| compiled_for(*q)) {
        let (plan, population) = wide_network(effects);
        let subject = &population.subjects[0];
        let solver = policy(GenericOdeSolverMethod::Tsit45Jet).generic_ode_solver;
        let compiled = ContractedAdjoint::new(&plan, solver).unwrap();
        let sized = compiled.clone().at_run_time_width();
        let eta: Vec<f64> = (0..effects).map(|e| 0.07 * deviation(e)).collect();
        // Directions that are not the identity, so that every entry of a jet is read.
        let directions = |q: usize| -> Vec<Vec<f64>> {
            (0..q)
                .map(|a| {
                    (0..q)
                        .map(|j| {
                            if a == j {
                                0.9
                            } else {
                                0.03 * (a + 2 * j) as f64
                            }
                        })
                        .collect()
                })
                .collect()
        };
        let pass = |pass: &ContractedAdjoint| {
            pass.pass(&plan, subject, &eta, solver, &mut |g| {
                Ok(directions(g.len()))
            })
            .unwrap()
        };
        let (one, two) = (pass(&compiled), pass(&sized));
        let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(one.observation_nll.to_bits(), two.observation_nll.to_bits());
        assert_eq!(bits(&one.direct), bits(&two.direct), "{effects} effects");
        assert_eq!(bits(&one.stop), bits(&two.stop), "{effects} effects");
        for (a, b) in one.mixed.iter().zip(&two.mixed) {
            assert_eq!(bits(a), bits(b), "{effects} effects");
        }
        assert_eq!(one.work, two.work);
        assert!(one.stop.iter().any(|entry| *entry != 0.0));

        let theta = plan.fixed_parameter_ids.len() + plan.residual_parameter_count();
        let along_theta: Vec<[f64; 2]> = (0..theta)
            .map(|x| [0.3 + 0.1 * x as f64, -0.2 + 0.05 * x as f64])
            .collect();
        let along = |pass: &ContractedAdjoint| {
            let eta: Vec<Tangent<2>> = eta
                .iter()
                .enumerate()
                .map(|(e, &value)| Tangent {
                    value,
                    along: [0.1 * (e + 1) as f64, -0.05 * e as f64],
                })
                .collect();
            pass.pass_along(&plan, subject, eta, &along_theta, solver, &mut |g| {
                Ok(directions(g.len())
                    .into_iter()
                    .map(|row| {
                        row.into_iter()
                            .map(|value| Tangent {
                                value,
                                along: [0.0; 2],
                            })
                            .collect()
                    })
                    .collect())
            })
            .unwrap()
        };
        let (one, two) = (along(&compiled), along(&sized));
        assert_eq!(one, two, "{effects} effects along two directions");
    }
}

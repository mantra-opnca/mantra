//! Issue #337: a mechanistic ODE with one uncertain correction shared by the population.
//!
//! Where the records are linear in the field and the effects, the structured family holds the
//! exact posterior, so the bound is the evidence and every block is known; the oracle is
//! `mantra-reference`'s `gp_flow.rs`, which shares no code with the fit. The nonlinear checks are
//! on an oral one-compartment model whose elimination rate is corrected on the log scale.
#![allow(clippy::needless_range_loop)]

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::variational::global_field::{
    correction_information, fit_global_field, FieldBound, FieldFit, FieldKernel, FieldObjective,
    FieldPosterior, FieldPrior, FieldStop, FieldUpdate, FiniteFeatureGp, GlobalFieldRequest,
    FINITE_FEATURE_GP_ODE_ELBO,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverMethod, RuntimePolicy,
};
use mantra_reference::gp_flow::{
    linear_correction_information, linear_field_posterior, mean_field_gap, squared_exponential,
    FieldSubject,
};
use mantra_types::{math, OdeGradientRealization, SemanticId};
use serde_json::{json, Value};

const SIGMA: f64 = 0.2;
const TIMES: [f64; 5] = [0.5, 1.5, 3.0, 5.0, 8.0];
const EFFECT_SD: [f64; 2] = [0.8, 0.15];

fn number(v: f64) -> Value {
    json!({"op": "constant", "value": v})
}
fn read(op: &str, id: &str) -> Value {
    json!({"op": op, "id": id})
}
fn sum(args: Vec<Value>) -> Value {
    json!({"op": "add", "args": args})
}
fn product(args: Vec<Value>) -> Value {
    json!({"op": "multiply", "args": args})
}
fn less(a: Value, b: Value) -> Value {
    json!({"op": "subtract", "left": a, "right": b})
}
fn over(a: Value, b: Value) -> Value {
    json!({"op": "divide", "numerator": a, "denominator": b})
}
fn exp(a: Value) -> Value {
    json!({"op": "exp", "arg": a})
}

fn process(inducing: &[f64], length_scale: f64, amplitude: f64) -> FiniteFeatureGp {
    FiniteFeatureGp {
        kernel: FieldKernel::SquaredExponential,
        amplitude,
        length_scale,
        inducing: inducing.to_vec(),
        anchor: Some(0.0),
        support: [0.0, 10.0],
    }
}

/// `sum_l W_l (k(z_l, s) - k(z_l, s0))` in the package's own expressions.
fn field(p: &FiniteFeatureGp, s: &Value) -> Value {
    let terms = p.inducing.iter().enumerate().map(|(l, z)| {
        let d = over(less(s.clone(), number(*z)), number(p.length_scale));
        let kernel = product(vec![
            number(p.amplitude * p.amplitude),
            exp(product(vec![number(-0.5), d.clone(), d])),
        ]);
        let at_anchor = p.kernel(*z, p.anchor.unwrap());
        product(vec![
            read("fixed", &format!("W{l}")),
            less(kernel, number(at_anchor)),
        ])
    });
    sum(terms.collect())
}

fn package(
    parameters: Vec<Value>,
    individuals: Value,
    component: Value,
    output: Value,
    variances: [f64; 2],
) -> Value {
    json!({"schema_version": "mantra.model-package/v1alpha5", "data_bindings": [], "extensions": {},
        "capability_requirements": [], "scientific_model": {
            "id": "shared-field", "parameters": parameters,
            "random_effects": [{"id": "IIV", "effects": ["ETA_A", "ETA_B"],
                "covariance": [[variances[0], 0.0], [0.0, variances[1]]]}],
            "interface": {"inputs": [], "outputs": [{"id": "Y", "unit": {"symbol": "1"}, "expression": output}]},
            "individual_parameters": individuals, "components": [component],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": {"output": {"id": "Y"}},
                "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}]}})
}

fn parameter(id: &str, value: f64, domain: &str) -> Value {
    let role = if id.starts_with("SIGMA") {
        "residual"
    } else {
        "structural"
    };
    json!({"id": id, "value": value, "unit": {"symbol": "1"}, "domain": domain, "role": role})
}

fn weights(m: usize) -> Vec<Value> {
    (0..m)
        .map(|l| parameter(&format!("W{l}"), 0.0, "real"))
        .collect()
}

fn compiled(package: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// `y = A_i + B_i t + int_0^t r(u) du + e`: linear in the field and both effects.
fn forcing(p: &FiniteFeatureGp) -> ExecutableModelPlan {
    let mut parameters = weights(p.inducing.len());
    parameters.extend([
        parameter("A", 3.0, "real"),
        parameter("B", 0.4, "real"),
        parameter("SIGMA_ADD", SIGMA, "nonnegative"),
    ]);
    let shifted = |id: &str| {
        json!({"id": format!("{id}_i"), "unit": {"symbol": "1"},
        "expression": sum(vec![read("fixed", id), read("random_effect", &format!("ETA_{id}"))])})
    };
    let component = json!({"kind": "generic_ode", "id": "PK", "compartments": ["X", "U"],
        "derivatives": [sum(vec![read("individual", "B_i"), field(p, &read("state", "U"))]), number(1.0)],
        "dosing": {"mode": "routes", "iv": {"compartment": "X"}}});
    let variances = EFFECT_SD.map(|s| s * s);
    compiled(&package(
        parameters,
        json!([shifted("A"), shifted("B")]),
        component,
        sum(vec![read("state", "X"), read("individual", "A_i")]),
        variances,
    ))
}

fn population(subjects: &[Vec<Value>]) -> SegmentedPopulation {
    let mut records = Vec::new();
    for (i, own) in subjects.iter().enumerate() {
        for record in own {
            let mut record = record.clone();
            record["subject"] = json!(format!("s{i:03}"));
            record["source_row"] = json!(records.len());
            records.push(record);
        }
    }
    let document = json!({"schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records});
    let events = load_event_document(&serde_json::to_vec(&document).unwrap()).unwrap();
    compile_event_document(&events.document).unwrap()
}

fn observation(t: f64, y: f64) -> Value {
    json!({"time": t, "order": 2, "kind": "observation", "value": y})
}

/// The forcing law's records and its rows, the field's by the reference's own quadrature.
fn forcing_data(p: &FiniteFeatureGp, subjects: usize) -> (SegmentedPopulation, Vec<FieldSubject>) {
    let lower = {
        let gram: Vec<Vec<f64>> = (p.inducing.iter())
            .map(|a| p.inducing.iter().map(|b| kernel(p, *a, *b)).collect())
            .collect();
        mantra_reference::gp_flow::lower_factor(&gram)
    };
    let row = |t: f64| -> Vec<f64> {
        // Simpson's rule on the anchored kernel columns, then `L^-1`.
        let n = 4000;
        let h = t / f64::from(n);
        let column: Vec<f64> = (p.inducing.iter())
            .map(|z| {
                let f = |u: f64| kernel(p, *z, u) - kernel(p, *z, 0.0);
                (0..=n)
                    .map(|k| {
                        let weight = match k {
                            0 => 1.0,
                            _ if k == n => 1.0,
                            _ if k % 2 == 1 => 4.0,
                            _ => 2.0,
                        };
                        weight * f(f64::from(k) * h)
                    })
                    .sum::<f64>()
                    * h
                    / 3.0
            })
            .collect();
        let mut out: Vec<f64> = Vec::new();
        for i in 0..column.len() {
            let done: f64 = (0..i).map(|j| lower[i][j] * out[j]).sum();
            out.push((column[i] - done) / lower[i][i]);
        }
        out
    };
    let rows: Vec<Vec<f64>> = TIMES.iter().map(|&t| row(t)).collect();
    let mut data = Vec::new();
    let mut reference = Vec::new();
    for i in 0..subjects {
        let x = i as f64;
        let (a, b) = (0.7 * math::sin(1.3 * x + 0.2), 0.1 * math::cos(2.1 * x));
        let residual: Vec<f64> = (TIMES.iter().enumerate())
            .map(|(j, t)| {
                a + b * t + 0.6 * math::sin(0.7 * t) + 0.15 * math::sin(5.0 * x + 3.0 * j as f64)
            })
            .collect();
        data.push(
            (TIMES.iter().zip(&residual))
                .map(|(t, r)| observation(*t, 3.0 + 0.4 * t + r))
                .collect(),
        );
        reference.push(FieldSubject {
            residual,
            field: rows.clone(),
            effects: TIMES
                .iter()
                .map(|t| vec![EFFECT_SD[0], EFFECT_SD[1] * t])
                .collect(),
        });
    }
    (population(&data), reference)
}

fn kernel(p: &FiniteFeatureGp, s: f64, t: f64) -> f64 {
    p.amplitude * p.amplitude * squared_exponential((s - t) / p.length_scale)
}

fn request(p: &FiniteFeatureGp, draws: usize) -> GlobalFieldRequest {
    GlobalFieldRequest {
        coefficients: (0..p.inducing.len())
            .map(|l| SemanticId(format!("W{l}")))
            .collect(),
        prior: FieldPrior::FiniteFeatureGp(p.clone()),
        field_start: None,
        structured: true,
        update: FieldUpdate::Natural,
        estimate_population: false,
        draws,
        seed: 337,
        posterior_iterations: 200,
        posterior_tolerance: 1e-6,
        population_iterations: 40,
        population_tolerance: 1e-3,
        evaluation_draws: 64,
        evidence_draws: 0,
        evidence_effect_draws: 0,
    }
}

fn policy() -> RuntimePolicy {
    let mut policy = RuntimePolicy::default();
    policy.generic_ode_solver.tolerances.rtol = 1e-10;
    policy.generic_ode_solver.tolerances.atol = 1e-12;
    policy
}

fn fit(plan: &ExecutableModelPlan, data: &SegmentedPopulation, r: &GlobalFieldRequest) -> FieldFit {
    fit_global_field(plan, data, &policy(), r).unwrap()
}

/// The structured family's covariance from its stored factor, written out.
fn covariance(p: &[f64], k: usize) -> Vec<Vec<f64>> {
    let entry = |i: usize, j: usize| match j.cmp(&i) {
        std::cmp::Ordering::Less => p[k + i * (i + 1) / 2 + j],
        std::cmp::Ordering::Equal => math::exp(p[k + i * (i + 1) / 2 + i]),
        std::cmp::Ordering::Greater => 0.0,
    };
    (0..k)
        .map(|a| {
            (0..k)
                .map(|b| (0..k).map(|l| entry(a, l) * entry(b, l)).sum())
                .collect()
        })
        .collect()
}

#[test]
fn the_structured_bound_is_the_evidence_of_a_linear_law() {
    let p = process(&[0.0, 2.0, 4.0, 7.0], 2.0, 0.5);
    let (data, reference) = forcing_data(&p, 6);
    let exact = linear_field_posterior(&reference, SIGMA * SIGMA);
    let found = fit(&forcing(&p), &data, &request(&p, 12));
    assert_eq!(found.objective, FINITE_FEATURE_GP_ODE_ELBO);
    assert_eq!(found.stop, FieldStop::Stationary, "{:?}", found.steps);
    // A quadratic term is a few whole natural steps away.
    assert!(found.steps.len() <= 8, "{:?}", found.steps);
    let error = (found.bound - exact.negative_log_evidence).abs();
    assert!(
        error < 1e-6,
        "{} against {}",
        found.bound,
        exact.negative_log_evidence
    );
    // What the plausible mistakes would add: the field's divergence paid by every subject, or the
    // effects' prior inside the expectation too.
    assert!(5.0 * found.field_divergence > 1.0);
    let m = 4;
    let s = covariance(&found.posterior.global, m);
    for a in 0..m {
        assert!((found.posterior.global[a] - exact.mean[a]).abs() < 1e-5);
        for b in 0..m {
            assert!((s[a][b] - exact.covariance[a][b]).abs() < 1e-5, "S {a}{b}");
        }
    }
    let mut largest_cross = 0.0f64;
    for (i, own) in found.posterior.subjects.iter().enumerate() {
        let at = m + 2 * i;
        let t = covariance(&own.local, 2);
        for a in 0..2 {
            assert!((own.local[a] - exact.mean[at + a]).abs() < 1e-5);
            // `Cov(xi, w) = C S`, and `Cov(xi) = T + C S C'`.
            let cross: Vec<f64> = (0..m)
                .map(|b| (0..m).map(|l| own.coupling[a][l] * s[l][b]).sum())
                .collect();
            for b in 0..m {
                assert!((cross[b] - exact.covariance[at + a][b]).abs() < 1e-5);
                largest_cross = largest_cross.max(cross[b].abs());
            }
            for b in 0..2 {
                let through: f64 = (0..m).map(|l| cross[l] * own.coupling[b][l]).sum();
                assert!((t[a][b] + through - exact.covariance[at + a][at + b]).abs() < 1e-5);
            }
        }
    }
    // A dropped cross-covariance is no rounding here.
    assert!(largest_cross > 0.01, "{largest_cross}");
    let fresh = found.fresh.value.unwrap();
    assert!(
        (fresh - exact.negative_log_evidence).abs() < 4.0 * found.fresh.standard_error.unwrap()
    );
}

#[test]
fn the_mean_field_ablation_pays_the_closed_form_gap() {
    let p = process(&[0.0, 2.0, 4.0], 2.0, 0.5);
    let (data, reference) = forcing_data(&p, 5);
    let exact = linear_field_posterior(&reference, SIGMA * SIGMA);
    let gap = mean_field_gap(&exact, 3, 2);
    assert!(gap > 0.1, "{gap}");
    let found = fit(
        &forcing(&p),
        &data,
        &GlobalFieldRequest {
            structured: false,
            posterior_iterations: 2000,
            posterior_tolerance: 1e-3,
            ..request(&p, 10)
        },
    );
    assert_eq!(
        found.stop,
        FieldStop::Stationary,
        "{:?}",
        found.steps.last()
    );
    assert!((found.bound - exact.negative_log_evidence - gap).abs() < 1e-5);
    assert!(found.posterior.subjects.iter().all(|s| s
        .coupling
        .iter()
        .flatten()
        .all(|c| *c == 0.0)));
}

#[test]
fn the_importance_evidence_is_the_linear_law_s() {
    let p = process(&[0.0, 2.0, 4.0], 2.0, 0.01);
    let (data, reference) = forcing_data(&p, 2);
    let exact = linear_field_posterior(&reference, SIGMA * SIGMA);
    // The mean field's precision is the posterior's block diagonal, so its weights have a variance,
    // and a standard error a meaning, only where the precision with its cross blocks doubled is
    // positive definite; the small amplitude is chosen for it.
    let block = |i: usize| if i < 3 { 0 } else { 1 + (i - 3) / 2 };
    let doubled: Vec<Vec<f64>> = (exact.precision.iter().enumerate())
        .map(|(i, row)| {
            (row.iter().enumerate())
                .map(|(j, v)| if block(i) == block(j) { *v } else { 2.0 * v })
                .collect()
        })
        .collect();
    let factor = mantra_reference::gp_flow::lower_factor(&doubled);
    assert!((0..factor.len()).all(|i| factor[i][i] > 0.0));
    // The ablation is still another posterior, not the exact one.
    assert!(mean_field_gap(&exact, 3, 2) > 1e-3);
    for structured in [true, false] {
        let found = fit(
            &forcing(&p),
            &data,
            &GlobalFieldRequest {
                structured,
                posterior_tolerance: 1e-4,
                evidence_draws: 300,
                evidence_effect_draws: 8,
                ..request(&p, 10)
            },
        );
        let evidence = found.evidence.unwrap();
        let error = evidence.negative_log_evidence.unwrap() - exact.negative_log_evidence;
        // At the exact posterior every weight is the evidence itself.
        let allowed = if structured {
            1e-5
        } else {
            5.0 * evidence.standard_error.unwrap()
        };
        assert!(
            error.abs() < allowed,
            "{structured}: {error} against {allowed}"
        );
        assert_eq!(evidence.failed_solves, 0);
    }
}

/// Oral one-compartment, `k = KREF exp(ETA_A + r(C / CREF))`, `V = V0 exp(ETA_B)`. `amount` and
/// `hour` are the size of the document's units in mg and hours, `CREF` moving with them.
fn oral(p: &FiniteFeatureGp, amount: f64, hour: f64) -> ExecutableModelPlan {
    let mut parameters = weights(p.inducing.len());
    parameters.extend([
        parameter("KA", 1.1 * hour, "positive"),
        parameter("KREF", 0.15 * hour, "positive"),
        parameter("V", 20.0, "positive"),
        parameter("SIGMA_ADD", 0.25 / amount, "nonnegative"),
    ]);
    let individuals = json!([
        {"id": "K_i", "unit": {"symbol": "1"}, "expression": product(vec![read("fixed", "KREF"), exp(read("random_effect", "ETA_A"))])},
        {"id": "V_i", "unit": {"symbol": "1"}, "expression": product(vec![read("fixed", "V"), exp(read("random_effect", "ETA_B"))])},
        {"id": "KA_i", "unit": {"symbol": "1"}, "expression": read("fixed", "KA")}]);
    let concentration = over(read("state", "C"), read("individual", "V_i"));
    let input = over(concentration.clone(), number(1.0 / amount));
    let absorbed = product(vec![read("individual", "KA_i"), read("state", "D")]);
    let eliminated = product(vec![
        read("individual", "K_i"),
        exp(field(p, &input)),
        read("state", "C"),
    ]);
    let component = json!({"kind": "generic_ode", "id": "PK", "compartments": ["D", "C"],
        "derivatives": [product(vec![number(-1.0), absorbed.clone()]), less(absorbed, eliminated)],
        "dosing": {"mode": "routes", "extravascular": {"kind": "direct", "compartment": "D"}, "iv": {"compartment": "C"}}});
    compiled(&package(
        parameters,
        individuals,
        component,
        concentration,
        [0.06, 0.04],
    ))
}

/// A dose each, a second at a sampling time for every other subject, an infusion and a reset.
fn oral_data(subjects: usize, amount: f64, hour: f64) -> SegmentedPopulation {
    let dose = |t: f64, a: f64, route: &str| json!({"time": t / hour, "order": 1, "kind": "dose", "administration": route, "amount": a / amount});
    let each = (0..subjects)
        .map(|i| {
            let x = i as f64;
            let a = [100.0, 200.0][i % 2];
            let mut records = vec![dose(0.0, a, "extravascular")];
            for (j, t) in [0.5f64, 1.5, 3.0, 6.0, 12.0].into_iter().enumerate() {
                if j == 3 && i % 2 == 1 {
                    records.push(dose(t, 60.0, "extravascular"));
                }
                if j == 4 && i % 3 == 2 {
                    records.push(json!({"time": t / hour, "order": 0, "kind": "reset"}));
                    records.push(dose(t, 50.0, "iv"));
                }
                let c = a / 20.0 * (math::exp(-0.12 * t) - math::exp(-1.1 * t))
                    + 0.3 * math::sin(3.0 * x + 1.7 * j as f64);
                records.push(observation(t / hour, c / amount));
            }
            records
        })
        .collect::<Vec<_>>();
    population(&each)
}

#[test]
fn every_gradient_is_the_bound_s_central_difference() {
    let p = process(&[0.0, 2.0, 5.0], 2.0, 0.6);
    let plan = oral(&p, 1.0, 1.0);
    let data = oral_data(3, 1.0, 1.0);
    let policy = policy();
    let r = request(&p, 10);
    let mut objective = FieldObjective::new(
        &plan,
        &data,
        &policy,
        &r.coefficients,
        r.prior.mapped().unwrap(),
        2,
    )
    .unwrap();
    objective.draw_noise(9, "test", 10).unwrap();
    let mut state = FieldPosterior::prior(3, 2, 3);
    let mut value = 0.0;
    let mut vary = || {
        value += 1.0;
        0.25 * math::sin(1.9 * value)
    };
    state.global.iter_mut().for_each(|v| *v = vary() - 0.5);
    for own in &mut state.subjects {
        own.local.iter_mut().for_each(|v| *v = vary() - 0.5);
        own.coupling.iter_mut().flatten().for_each(|v| *v = vary());
    }
    let psi = objective.conventional_start();
    let at = objective.evaluate(&psi, &state).unwrap();
    // The declared adjoint is used, and gives the same gradient.
    let mut adjoint = policy.clone();
    adjoint.generic_ode_solver.first_order = GenericOdeSolverMethod::Tsit45Jet;
    adjoint.execution.ode_gradient = OdeGradientRealization::CheckpointedAdjoint;
    let mut by_adjoint = FieldObjective::new(
        &plan,
        &data,
        &adjoint,
        &r.coefficients,
        r.prior.mapped().unwrap(),
        2,
    )
    .unwrap();
    by_adjoint.draw_noise(9, "test", 10).unwrap();
    let swept = by_adjoint.evaluate(&psi, &state).unwrap();
    let blocks = |b: &FieldBound| -> Vec<f64> {
        let mut all = b.population_gradient.clone();
        all.extend(&b.gradient.global);
        for s in &b.gradient.subjects {
            all.extend(&s.local);
            all.extend(s.coupling.iter().flatten());
        }
        all
    };
    let (forward, swept) = (blocks(&at), blocks(&swept));
    assert_ne!(forward, swept);
    for (a, b) in forward.iter().zip(&swept) {
        assert!((a - b).abs() < 1e-6 * (1.0 + a.abs()), "{a} against {b}");
    }
    let h = 1e-4;
    let check = |name: String, gradient: f64, move_by: &dyn Fn(f64) -> f64| {
        let difference = (move_by(h) - move_by(-h)) / (2.0 * h);
        assert!(
            (difference - gradient).abs() < 1e-4 * (1.0 + gradient.abs()),
            "{name}: {gradient} against {difference}"
        );
    };
    for c in 0..psi.len() {
        check(format!("psi {c}"), at.population_gradient[c], &|h| {
            let mut moved = psi.clone();
            moved[c] += h;
            objective.evaluate(&moved, &state).unwrap().value()
        });
    }
    for c in 0..state.global.len() {
        check(format!("q(w) {c}"), at.gradient.global[c], &|h| {
            let mut moved = state.clone();
            moved.global[c] += h;
            objective.evaluate(&psi, &moved).unwrap().value()
        });
    }
    let own = &at.gradient.subjects[1];
    for c in 0..5 {
        check(format!("local {c}"), own.local[c], &|h| {
            let mut moved = state.clone();
            moved.subjects[1].local[c] += h;
            objective.evaluate(&psi, &moved).unwrap().value()
        });
    }
    for a in 0..2 {
        for l in 0..3 {
            check(format!("coupling {a}{l}"), own.coupling[a][l], &|h| {
                let mut moved = state.clone();
                moved.subjects[1].coupling[a][l] += h;
                objective.evaluate(&psi, &moved).unwrap().value()
            });
        }
    }
}

#[test]
fn a_fit_is_the_same_bits_at_any_thread_count() {
    let p = process(&[0.0, 2.0, 5.0], 2.0, 0.6);
    let (plan, data) = (oral(&p, 1.0, 1.0), oral_data(3, 1.0, 1.0));
    let request = GlobalFieldRequest {
        posterior_iterations: 3,
        estimate_population: true,
        population_iterations: 1,
        evaluation_draws: 8,
        evidence_draws: 4,
        evidence_effect_draws: 3,
        ..request(&p, 10)
    };
    let run = |threads: usize| {
        let policy = RuntimePolicy {
            num_threads: Some(threads),
            ..RuntimePolicy::default()
        };
        serde_json::to_string(&fit_global_field(&plan, &data, &policy, &request).unwrap()).unwrap()
    };
    let one = run(1);
    assert_eq!(one, run(2));
    assert_eq!(one, run(8));
}

#[test]
fn natural_and_ordinary_steps_reach_one_bound() {
    let p = process(&[0.0, 2.0, 5.0], 2.0, 0.6);
    let (plan, data) = (oral(&p, 1.0, 1.0), oral_data(2, 1.0, 1.0));
    let held = GlobalFieldRequest {
        posterior_iterations: 500,
        posterior_tolerance: 1e-3,
        ..request(&p, 10)
    };
    let natural = fit_loosely(&plan, &data, &held);
    let ordinary = fit_loosely(
        &plan,
        &data,
        &GlobalFieldRequest {
            update: FieldUpdate::Ordinary,
            ..held.clone()
        },
    );
    assert_eq!(natural.stop, FieldStop::Stationary);
    assert!(
        (natural.bound - ordinary.bound).abs() < 1e-3,
        "{} {}",
        natural.bound,
        ordinary.bound
    );
    assert!(
        natural.evaluations < ordinary.evaluations,
        "{} {}",
        natural.evaluations,
        ordinary.evaluations
    );
}

/// At the default solver's tolerances, which a comparison of two searches does not need tightened.
fn fit_loosely(
    plan: &ExecutableModelPlan,
    data: &SegmentedPopulation,
    request: &GlobalFieldRequest,
) -> FieldFit {
    fit_global_field(plan, data, &RuntimePolicy::default(), request).unwrap()
}

/// The same process in other units of amount and time gives the same posterior and the same bound
/// but for the density's own scale; the kernel written again on `ln(1 + s)` is another prior.
#[test]
fn a_transported_field_is_the_same_field_and_a_reapplied_kernel_is_not() {
    let p = process(&[0.0, 2.0, 5.0], 2.0, 0.6);
    let r = GlobalFieldRequest {
        posterior_tolerance: 1e-5,
        evaluation_draws: 2,
        ..request(&p, 10)
    };
    let (amount, hour) = (1e-3, 1.0 / 60.0);
    let own = fit(&oral(&p, 1.0, 1.0), &oral_data(2, 1.0, 1.0), &r);
    let other = fit(&oral(&p, amount, hour), &oral_data(2, amount, hour), &r);
    let density = 10.0 * math::ln(amount);
    assert!(
        (own.bound - (other.bound + density)).abs() < 1e-5,
        "{} {}",
        own.bound,
        other.bound
    );
    for (a, b) in own.posterior.global.iter().zip(&other.posterior.global) {
        assert!((a - b).abs() < 1e-4, "{a} {b}");
    }
    let warp = |s: f64| 3.0 * math::ln(1.0 + s);
    let reapplied = process(
        &p.inducing.iter().map(|z| warp(*z)).collect::<Vec<_>>(),
        2.0,
        0.6,
    );
    let (map, naive) = (p.factored().unwrap(), reapplied.factored().unwrap());
    let moved = (map.covariance(1.0, 4.0) - naive.covariance(warp(1.0), warp(4.0))).abs();
    assert!(moved > 0.01, "{moved}");
    let held = mantra_reference::gp_flow::finite_feature_covariance(
        |s, t| kernel(&p, s, t),
        &p.inducing,
        p.anchor,
        1.0,
        4.0,
    );
    assert!((map.covariance(1.0, 4.0) - held).abs() < 1e-12);
}

#[test]
fn the_correction_s_information_is_the_linear_law_s() {
    let p = process(&[0.0, 2.0, 4.0, 7.0], 2.0, 0.5);
    let (data, reference) = forcing_data(&p, 6);
    let plan = forcing(&p);
    let policy = policy();
    let r = request(&p, 12);
    let objective = FieldObjective::new(
        &plan,
        &data,
        &policy,
        &r.coefficients,
        r.prior.mapped().unwrap(),
        2,
    )
    .unwrap();
    let state = FieldPosterior::prior(4, 2, 6);
    let nuisance = ["A", "B"].map(|id| SemanticId(id.into()));
    let psi = objective.conventional_start();
    let found = correction_information(&objective, &psi, &state, &nuisance, 1, 3).unwrap();
    let rows = vec![TIMES.iter().map(|t| vec![1.0, *t]).collect::<Vec<_>>(); 6];
    for (integrated, spectrum) in [
        (false, &found.conditional),
        (true, &found.first_order_marginal),
    ] {
        let spectrum = spectrum.as_ref().unwrap();
        let expected = linear_correction_information(&reference, &rows, SIGMA * SIGMA, integrated);
        assert_eq!(spectrum.nuisance_rank, 2);
        assert!(spectrum.outside_nuisance_range < 1e-12);
        let trace: f64 = (0..4).map(|a| expected[a][a]).sum();
        let own: f64 = spectrum.adjusted.iter().sum();
        assert!(
            (trace - own).abs() < 1e-6 * trace,
            "{integrated}: {own} against {trace}"
        );
        // Each reported direction is an eigenvector of the reference's matrix.
        for (value, v) in spectrum.adjusted.iter().zip(&spectrum.directions) {
            for a in 0..4 {
                let image: f64 = (0..4).map(|b| expected[a][b] * v[b]).sum();
                assert!((image - value * v[a]).abs() < 1e-6 * trace);
            }
        }
        assert!(spectrum.unadjusted[0] > spectrum.adjusted[0]);
    }
}

#[test]
fn what_the_fit_cannot_take_is_refused_by_name() {
    let p = process(&[0.0, 2.0, 5.0], 2.0, 0.6);
    let plan = oral(&p, 1.0, 1.0);
    let data = oral_data(3, 1.0, 1.0);
    let base = request(&p, 10);
    let refusal = |r: GlobalFieldRequest| {
        fit_global_field(&plan, &data, &policy(), &r)
            .unwrap_err()
            .to_string()
    };
    let few = refusal(GlobalFieldRequest {
        draws: 8,
        ..base.clone()
    });
    assert!(few.contains("at least 10"), "{few}");
    let mut wrong = base.clone();
    wrong.coefficients[1] = SemanticId("KA".into());
    assert!(refusal(wrong).contains("not on the real domain"));
    let mut twice = base.clone();
    twice.coefficients[1] = twice.coefficients[0].clone();
    assert!(refusal(twice).contains("named twice"));
    let mut short = base;
    short.coefficients.pop();
    assert!(refusal(short).contains("2 parameters are named"));
}

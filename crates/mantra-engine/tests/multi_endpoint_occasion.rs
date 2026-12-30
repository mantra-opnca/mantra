//! Issue #46 Stage 2: several continuous endpoints under occasion-level random effects.
//!
//! Every occasion path scored records with the first endpoint's error model and labelled every
//! prediction endpoint 0. Two plans exercise the lifted paths:
//!
//! * an analytical one-compartment IV model observed by two assays of one analyte (additive
//!   `SIGMA_A`, proportional `SIGMA_P`), so a wrong-error-model mutant moves the likelihood;
//! * a `generic_ode` parent -> metabolite chain, each endpoint reading its own compartment, so an
//!   endpoint-0-compartment mutant is caught too.
//!
//! Oracles: the conditional objective factorizes into endpoint-filtered single-endpoint objectives
//! (`NLL_multi = NLL_A + NLL_B - prior`, block by block in the joint coordinate, with exactly zero
//! cross-endpoint residual curvature), and central finite differences of the joint objective
//! (including each endpoint's *own* residual coordinate) reproduce the gradient, the Hessian and
//! the directional third-order contraction.

use mantra_data::{compile_events, DoseAdministration, EventKind, EventRecord, SubjectEvents};
use mantra_engine::occasion_execution::{
    conditional_nll_occasion_aware_directional_third_order_contraction,
    conditional_nll_occasion_aware_joint_gradient_hessian, simulate_subject_occasion_aware,
};
use mantra_engine::occasions::{build_subject_schedule, SubjectOccasionSchedule};
use mantra_model::{load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy};
use mantra_types::{SemanticId, SubjectId};
use serde_json::{json, Value};

const SIGMA_A: f64 = 0.5;
const SIGMA_P: f64 = 0.12;

/// The unit a fixture parameter must carry for its individual parameter's declared unit to check
/// dimensionally (issue #71); everything else in these fixtures is a plain number.
fn param_unit(id: &str) -> &'static str {
    match id {
        "CL" => "L/h",
        "V" => "L",
        "K12" | "KM" => "1/h",
        _ => "1",
    }
}

fn param(id: &str, value: f64, role: &str, domain: &str) -> Value {
    json!({"id": id, "value": value, "unit": {"symbol": param_unit(id)}, "domain": domain, "role": role})
}

fn random_effects() -> Value {
    json!([
        {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.09]]},
        {"id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[0.04]],
         "level": {"occasion": {
             "trigger": {"kind": "dose"},
             "sharing": {"mode": "independent"},
             "before_first_boundary": "own_occasion"}}}
    ])
}

fn clearance() -> Value {
    json!({"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
        {"op": "fixed", "id": "CL"},
        {"op": "exp", "arg": {"op": "add", "args": [
            {"op": "random_effect", "id": "ETA_CL"},
            {"op": "random_effect", "id": "KAPPA_CL"}]}}]}})
}

fn assay_a() -> Value {
    json!({"id": "ASSAY_A", "component": "PK", "prediction": "central_concentration",
           "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_A"}})
}

fn assay_b() -> Value {
    json!({"id": "ASSAY_B", "component": "PK", "prediction": "central_concentration",
           "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_P"}})
}

fn compile(document: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn analytical(endpoints: Vec<Value>, sigmas: &[&str]) -> ExecutableModelPlan {
    let mut parameters = vec![
        param("CL", 4.0, "structural", "positive"),
        param("V", 20.0, "structural", "positive"),
    ];
    for id in sigmas {
        let value = if *id == "SIGMA_P" { SIGMA_P } else { SIGMA_A };
        parameters.push(param(id, value, "residual", "nonnegative"));
    }
    compile(&json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "two-assay-occasion",
            "parameters": parameters,
            "random_effects": random_effects(),
            "individual_parameters": [
                clearance(),
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
            ],
            "components": [{"kind": "one_compartment_linear", "id": "PK",
                            "administration": "iv_bolus", "clearance": "CL_i", "volume": "V_i"}],
            "endpoints": endpoints
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    }))
}

fn chain(endpoints: Vec<Value>, sigmas: &[&str]) -> ExecutableModelPlan {
    let mut parameters = vec![
        param("K12", 0.35, "structural", "positive"),
        // In this chain model `CL` is a first-order elimination rate, not a clearance.
        json!({"id": "CL", "value": 0.25, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"}),
        param("KM", 0.12, "structural", "positive"),
    ];
    for id in sigmas {
        let value = if *id == "SIGMA_P" { SIGMA_P } else { SIGMA_A };
        parameters.push(param(id, value, "residual", "nonnegative"));
    }
    let state = |id: &str| json!({"op": "state", "id": id});
    let individual = |id: &str| json!({"op": "individual", "id": id});
    let mut effects = random_effects();
    effects[0]["effects"] = json!(["ETA_CL"]);
    compile(&json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "chain-occasion",
            "parameters": parameters,
            "random_effects": effects,
            "individual_parameters": [
                {"id": "k12", "unit": {"symbol": "1/h"}, "expression": {"op": "fixed", "id": "K12"}},
                {"id": "ke", "unit": {"symbol": "1/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "CL"},
                    {"op": "exp", "arg": {"op": "add", "args": [
                        {"op": "random_effect", "id": "ETA_CL"},
                        {"op": "random_effect", "id": "KAPPA_CL"}]}}]}},
                {"id": "km", "unit": {"symbol": "1/h"}, "expression": {"op": "fixed", "id": "KM"}}
            ],
            "components": [{
                "kind": "generic_ode", "id": "PK", "compartments": ["Parent", "Metabolite"],
                "derivatives": [
                    {"op": "multiply", "args": [
                        {"op": "subtract", "left": {"op": "constant", "value": 0.0},
                         "right": {"op": "add", "args": [individual("k12"), individual("ke")]}},
                        state("Parent")]},
                    {"op": "subtract",
                     "left": {"op": "multiply", "args": [individual("k12"), state("Parent")]},
                     "right": {"op": "multiply", "args": [individual("km"), state("Metabolite")]}}
                ],
                "dosing": {"mode": "direct", "dose_compartment": "Parent"}
            }],
            "endpoints": endpoints
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    }))
}

fn chain_parent() -> Value {
    json!({"id": "PARENT", "component": "PK", "prediction": {"compartment": {"id": "Parent"}},
           "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_A"}})
}

fn chain_metabolite() -> Value {
    json!({"id": "METABOLITE", "component": "PK",
           "prediction": {"compartment": {"id": "Metabolite"}},
           "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_P"}})
}

fn record(row: usize, time: f64, endpoint: Option<&str>, event: EventKind) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: endpoint.map(|id| SemanticId(id.into())),
        subject: SubjectId("s1".into()),
        time,
        order: None,
        source_row: row,
        event,
    }
}

fn dose(row: usize, time: f64) -> EventRecord {
    record(
        row,
        time,
        None,
        EventKind::Dose {
            administration: DoseAdministration::Iv,
            amount: Some(100.0),
            rate: None,
            duration: None,
            lag: None,
            bioavailability: None,
            tags: Default::default(),
        },
    )
}

fn observed(row: usize, time: f64, endpoint: &str, value: f64) -> EventRecord {
    record(row, time, Some(endpoint), EventKind::Observation { value })
}

/// Two dosing occasions; both endpoints sampled in each, with a censored, a missing and an
/// excluded row so every record state is on some endpoint's path. `first_scale`/`second_scale`
/// set each endpoint's plausible magnitude (concentration for the analytical plan, amounts for
/// the chain); `lloq` sits near the censored row's prediction so the censored likelihood is
/// evaluated where the normal CDF is moderate (the engine's censored term is tail-stable since
/// issue #249, but this fixture predates that and its finite-difference tolerances are unchanged).
/// Only comparisons across the same data matter.
fn records(
    first: &str,
    second: &str,
    first_scale: f64,
    second_scale: f64,
    lloq: f64,
) -> Vec<EventRecord> {
    vec![
        dose(0, 0.0),
        observed(1, 1.0, first, 4.4 * first_scale),
        observed(2, 1.0, second, 3.9 * second_scale),
        observed(3, 3.0, first, 2.6 * first_scale),
        record(4, 3.0, Some(second), EventKind::left_censored(lloq)),
        dose(5, 6.0),
        observed(6, 7.0, first, 3.4 * first_scale),
        observed(7, 7.0, second, 3.0 * second_scale),
        record(8, 9.0, Some(first), EventKind::MissingObservation),
        observed(9, 9.0, second, 1.9 * second_scale),
        record(
            10,
            11.0,
            Some(first),
            EventKind::ExcludedObservation {
                value: Some(77.0),
                reason: "sample mix-up".into(),
            },
        ),
        observed(11, 11.0, first, 1.8 * first_scale),
    ]
}

fn subject_of(records: &[EventRecord]) -> SubjectEvents {
    compile_events(records).unwrap().subjects.remove(0)
}

fn schedule(model: &ExecutableModelPlan, subject: &SubjectEvents) -> SubjectOccasionSchedule {
    build_subject_schedule(
        model
            .occasion_block
            .as_ref()
            .unwrap()
            .observed_rule("test")
            .unwrap(),
        subject,
    )
    .unwrap()
}

fn only(records: &[EventRecord], endpoint: &str) -> Vec<EventRecord> {
    records
        .iter()
        .filter(|record| record.endpoint.as_ref().is_none_or(|id| id.0 == endpoint))
        .cloned()
        .collect()
}

type Joint = (f64, Vec<f64>, Vec<Vec<f64>>);

fn joint(model: &ExecutableModelPlan, subject: &SubjectEvents, latent: &[f64]) -> Joint {
    conditional_nll_occasion_aware_joint_gradient_hessian(
        model,
        subject,
        &schedule(model, subject),
        latent,
        GenericOdeSolverPolicy::default(),
    )
    .unwrap()
}

const LATENT: [f64; 3] = [0.15, -0.2, 0.3];

/// `[fixed (p); residual (s); latent (L)]` indices of the multi-endpoint joint coordinate mapped
/// into a single-endpoint plan whose residual block is the one coordinate `own`.
fn index_in_single(multi: usize, p: usize, s_multi: usize, own: usize) -> Option<usize> {
    if multi < p {
        Some(multi)
    } else if multi < p + s_multi {
        (multi - p == own).then_some(p)
    } else {
        Some(multi - s_multi + 1)
    }
}

fn assert_factorizes(
    multi_plan: &ExecutableModelPlan,
    first_plan: &ExecutableModelPlan,
    second_plan: &ExecutableModelPlan,
    all: &[EventRecord],
    first: &str,
    second: &str,
) {
    let subject = subject_of(all);
    let (value, gradient, hessian) = joint(multi_plan, &subject, &LATENT);
    let (value_a, gradient_a, hessian_a) =
        joint(first_plan, &subject_of(&only(all, first)), &LATENT);
    let (value_b, gradient_b, hessian_b) =
        joint(second_plan, &subject_of(&only(all, second)), &LATENT);
    let prior_only: Vec<EventRecord> = all
        .iter()
        .filter(|record| record.endpoint.is_none())
        .cloned()
        .collect();
    let (value_prior, gradient_prior, hessian_prior) =
        joint(first_plan, &subject_of(&prior_only), &LATENT);
    let p = multi_plan.fixed_parameter_ids.len();
    let n = gradient.len();
    assert_eq!(multi_plan.residual_parameter_count(), 2);
    assert!(
        (value - (value_a + value_b - value_prior)).abs() <= 1e-9 * (1.0 + value.abs()),
        "objective {value} vs {}",
        value_a + value_b - value_prior
    );
    for i in 0..n {
        let is_residual = (p..p + 2).contains(&i);
        let expected = if is_residual {
            // A residual coordinate's gradient comes from its own endpoint's data alone.
            let own = i - p;
            let source = if own == 0 { &gradient_a } else { &gradient_b };
            source[index_in_single(i, p, 2, own).unwrap()]
        } else {
            let a = index_in_single(i, p, 2, 0).map_or(0.0, |k| gradient_a[k]);
            let b = index_in_single(i, p, 2, 1).map_or(0.0, |k| gradient_b[k]);
            let prior = index_in_single(i, p, 2, 0).map_or(0.0, |k| gradient_prior[k]);
            a + b - prior
        };
        assert!(
            (gradient[i] - expected).abs() <= 1e-8 * (1.0 + expected.abs()),
            "gradient[{i}] = {} vs factorized {expected}",
            gradient[i]
        );
    }
    for i in 0..n {
        for j in 0..n {
            let ri = (p..p + 2).contains(&i).then(|| i - p);
            let rj = (p..p + 2).contains(&j).then(|| j - p);
            let entry = |h_a: &Vec<Vec<f64>>, h_b: &Vec<Vec<f64>>, h_prior: &Vec<Vec<f64>>| {
                match (ri, rj) {
                    // A residual coordinate only ever pairs with its own endpoint's data.
                    (Some(a), Some(b)) if a != b => 0.0,
                    (Some(a), _) | (_, Some(a)) => {
                        let h = if a == 0 { h_a } else { h_b };
                        let ki = index_in_single(i, p, 2, a).unwrap();
                        let kj = index_in_single(j, p, 2, a).unwrap();
                        h[ki][kj]
                    }
                    (None, None) => {
                        let at = |h: &Vec<Vec<f64>>, own: usize| {
                            h[index_in_single(i, p, 2, own).unwrap()]
                                [index_in_single(j, p, 2, own).unwrap()]
                        };
                        at(h_a, 0) + at(h_b, 1) - at(h_prior, 0)
                    }
                }
            };
            let expected = entry(&hessian_a, &hessian_b, &hessian_prior);
            assert!(
                (hessian[i][j] - expected).abs() <= 1e-7 * (1.0 + expected.abs()),
                "hessian[{i}][{j}] = {} vs factorized {expected}",
                hessian[i][j]
            );
        }
    }
}

#[test]
fn analytical_occasion_objective_factorizes_across_assays() {
    let all = records("ASSAY_A", "ASSAY_B", 1.0, 1.0, 2.7);
    assert_factorizes(
        &analytical(vec![assay_a(), assay_b()], &["SIGMA_A", "SIGMA_P"]),
        &analytical(vec![assay_a()], &["SIGMA_A"]),
        &analytical(vec![assay_b()], &["SIGMA_P"]),
        &all,
        "ASSAY_A",
        "ASSAY_B",
    );
}

#[test]
fn generic_ode_occasion_objective_factorizes_across_compartment_endpoints() {
    let all = records("PARENT", "METABOLITE", 12.0, 8.0, 39.0);
    assert_factorizes(
        &chain(
            vec![chain_parent(), chain_metabolite()],
            &["SIGMA_A", "SIGMA_P"],
        ),
        &chain(vec![chain_parent()], &["SIGMA_A"]),
        &chain(vec![chain_metabolite()], &["SIGMA_P"]),
        &all,
        "PARENT",
        "METABOLITE",
    );
}

#[test]
fn predictions_carry_each_records_endpoint() {
    for (plan, all, first) in [
        (
            analytical(vec![assay_a(), assay_b()], &["SIGMA_A", "SIGMA_P"]),
            records("ASSAY_A", "ASSAY_B", 1.0, 1.0, 2.7),
            "ASSAY_A",
        ),
        (
            chain(
                vec![chain_parent(), chain_metabolite()],
                &["SIGMA_A", "SIGMA_P"],
            ),
            records("PARENT", "METABOLITE", 12.0, 8.0, 39.0),
            "PARENT",
        ),
    ] {
        let subject = subject_of(&all);
        let predictions = simulate_subject_occasion_aware(
            &plan,
            &subject,
            &schedule(&plan, &subject),
            &LATENT,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        assert_eq!(
            predictions.len(),
            all.iter().filter(|r| r.endpoint.is_some()).count()
        );
        for prediction in &predictions {
            let source = all
                .iter()
                .find(|r| r.source_row == prediction.source_row)
                .unwrap();
            let expected = if source.endpoint.as_ref().unwrap().0 == first {
                0
            } else {
                1
            };
            assert_eq!(
                prediction.endpoint, expected,
                "row {}",
                prediction.source_row
            );
        }
    }
}

/// Central difference of `f` in `h`.
fn central(f: impl Fn(f64) -> f64, h: f64) -> f64 {
    (f(h) - f(-h)) / (2.0 * h)
}

#[test]
fn joint_gradient_matches_finite_differences_on_every_endpoints_residual_coordinate() {
    let plan = analytical(vec![assay_a(), assay_b()], &["SIGMA_A", "SIGMA_P"]);
    let subject = subject_of(&records("ASSAY_A", "ASSAY_B", 1.0, 1.0, 2.7));
    let (_, gradient, _) = joint(&plan, &subject, &LATENT);
    let p = plan.fixed_parameter_ids.len();
    let value_at = |fixed: &[f64], residual: &[f64], latent: &[f64]| {
        let moved = plan
            .with_fixed_log_coordinates(fixed)
            .unwrap()
            .with_residual_log_coordinates(residual)
            .unwrap();
        joint(&moved, &subject, latent).0
    };
    let fixed0 = plan.fixed_log_coordinates();
    let residual0 = plan.residual_log_coordinates();
    let h = 1e-5;
    for k in 0..p {
        let fd = central(
            |t| {
                let mut f = fixed0.clone();
                f[k] += t;
                value_at(&f, &residual0, &LATENT)
            },
            h,
        );
        assert!(
            (gradient[k] - fd).abs() <= 1e-6 * (1.0 + fd.abs()),
            "fixed {k}: {} vs {fd}",
            gradient[k]
        );
    }
    for a in 0..2 {
        let fd = central(
            |t| {
                let mut r = residual0.clone();
                r[a] += t;
                value_at(&fixed0, &r, &LATENT)
            },
            h,
        );
        assert!(
            (gradient[p + a] - fd).abs() <= 1e-6 * (1.0 + fd.abs()),
            "residual coordinate {a}: {} vs {fd}",
            gradient[p + a]
        );
    }
    for k in 0..LATENT.len() {
        let fd = central(
            |t| {
                let mut l = LATENT;
                l[k] += t;
                value_at(&fixed0, &residual0, &l)
            },
            h,
        );
        let index = p + 2 + k;
        assert!(
            (gradient[index] - fd).abs() <= 1e-6 * (1.0 + fd.abs()),
            "latent {k}: {} vs {fd}",
            gradient[index]
        );
    }
}

#[test]
fn directional_third_order_contraction_scores_each_record_on_its_own_endpoint() {
    // Data term only: the latent-latent Hessian block's derivative along a combined
    // fixed/residual/latent direction, from a central difference of the joint Hessian.
    let plan = analytical(vec![assay_a(), assay_b()], &["SIGMA_A", "SIGMA_P"]);
    let subject = subject_of(&records("ASSAY_A", "ASSAY_B", 1.0, 1.0, 2.7));
    let schedule = schedule(&plan, &subject);
    let p = plan.fixed_parameter_ids.len();
    let fixed_residual_direction = [0.4, -0.3, 0.7, -0.5];
    let latent_direction = [0.2, -0.1, 0.35];
    let contraction = conditional_nll_occasion_aware_directional_third_order_contraction(
        &plan,
        &subject,
        &schedule,
        &LATENT,
        &fixed_residual_direction,
        &latent_direction,
    )
    .unwrap();
    let fixed0 = plan.fixed_log_coordinates();
    let residual0 = plan.residual_log_coordinates();
    let hessian_at = |t: f64| {
        let mut fixed = fixed0.clone();
        for k in 0..p {
            fixed[k] += t * fixed_residual_direction[k];
        }
        let mut residual = residual0.clone();
        for a in 0..2 {
            residual[a] += t * fixed_residual_direction[p + a];
        }
        let moved = plan
            .with_fixed_log_coordinates(&fixed)
            .unwrap()
            .with_residual_log_coordinates(&residual)
            .unwrap();
        let mut latent = LATENT;
        for k in 0..3 {
            latent[k] += t * latent_direction[k];
        }
        joint(&moved, &subject, &latent).2
    };
    let h = 1e-4;
    let plus = hessian_at(h);
    let minus = hessian_at(-h);
    for k in 0..3 {
        for l in 0..3 {
            let fd = (plus[p + 2 + k][p + 2 + l] - minus[p + 2 + k][p + 2 + l]) / (2.0 * h);
            assert!(
                (contraction[k][l] - fd).abs() <= 1e-5 * (1.0 + fd.abs()),
                "contraction[{k}][{l}] = {} vs finite difference {fd}",
                contraction[k][l]
            );
        }
    }
}

#[test]
fn an_endpoint_that_reads_the_wrong_error_model_changes_the_objective() {
    // Guard against a vacuous oracle: swapping the two assays' error models changes the value.
    let all = records("ASSAY_A", "ASSAY_B", 1.0, 1.0, 2.7);
    let subject = subject_of(&all);
    let genuine = joint(
        &analytical(vec![assay_a(), assay_b()], &["SIGMA_A", "SIGMA_P"]),
        &subject,
        &LATENT,
    )
    .0;
    let swapped_a = json!({"id": "ASSAY_A", "component": "PK", "prediction": "central_concentration",
           "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_P"}});
    let swapped_b = json!({"id": "ASSAY_B", "component": "PK", "prediction": "central_concentration",
           "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_A"}});
    let swapped = joint(
        &analytical(vec![swapped_a, swapped_b], &["SIGMA_P", "SIGMA_A"]),
        &subject,
        &LATENT,
    )
    .0;
    assert!((genuine - swapped).abs() > 1e-3);
}

/// The same scientific model with its endpoints (and residual parameters) declared in the other
/// order. Whatever an occasion strategy computes must not depend on which endpoint is declared
/// first; a path that scored every record with `primary_residual()` or labelled every prediction
/// endpoint 0 would answer with the additive model in one order and the proportional one in the
/// other. Applies to the *marginal* objectives too, which do not factorize by endpoint.
fn both_orders() -> (ExecutableModelPlan, ExecutableModelPlan) {
    (
        analytical(vec![assay_a(), assay_b()], &["SIGMA_A", "SIGMA_P"]),
        analytical(vec![assay_b(), assay_a()], &["SIGMA_P", "SIGMA_A"]),
    )
}

fn close(a: f64, b: f64, what: &str) {
    assert!(
        (a - b).abs() <= 1e-8 * (1.0 + a.abs()),
        "{what}: declared A-first {a} vs B-first {b}"
    );
}

#[test]
fn every_occasion_strategy_is_invariant_to_endpoint_declaration_order() {
    use mantra_engine::block_elimination::{
        evaluate_subject_occasion_aware_block_elimination, BlockSearchDirection,
    };
    use mantra_engine::linearized_kappa::{
        evaluate_subject_occasion_aware_linearized_kappa, LinearizationPoint,
    };
    use mantra_engine::occasion_execution::evaluate_subject_occasion_aware_laplace;
    let (a_first, b_first) = both_orders();
    let subject = subject_of(&records("ASSAY_A", "ASSAY_B", 1.0, 1.0, 2.7));
    let schedule_a = schedule(&a_first, &subject);
    let schedule_b = schedule(&b_first, &subject);
    let solver = GenericOdeSolverPolicy::default();

    let laplace_a =
        evaluate_subject_occasion_aware_laplace(&a_first, &subject, &schedule_a, 1e-9, 100, solver)
            .unwrap();
    let laplace_b =
        evaluate_subject_occasion_aware_laplace(&b_first, &subject, &schedule_b, 1e-9, 100, solver)
            .unwrap();
    close(
        laplace_a.laplace_nll,
        laplace_b.laplace_nll,
        "joint Laplace",
    );

    let block_a = evaluate_subject_occasion_aware_block_elimination(
        &a_first,
        &subject,
        &schedule_a,
        None,
        BlockSearchDirection::TruncatedHessian,
        1e-9,
        100,
        solver,
    )
    .unwrap();
    let block_b = evaluate_subject_occasion_aware_block_elimination(
        &b_first,
        &subject,
        &schedule_b,
        None,
        BlockSearchDirection::TruncatedHessian,
        1e-9,
        100,
        solver,
    )
    .unwrap();
    close(
        block_a.laplace_nll,
        block_b.laplace_nll,
        "block elimination",
    );

    // `linearized_kappa` requires Gaussian records, so it gets the observed-only subset (and its
    // own schedule).
    let observed_only: Vec<EventRecord> = records("ASSAY_A", "ASSAY_B", 1.0, 1.0, 2.7)
        .into_iter()
        .filter(|record| {
            matches!(
                record.event,
                EventKind::Dose { .. } | EventKind::Observation { .. }
            )
        })
        .collect();
    let gaussian = subject_of(&observed_only);
    let gaussian_schedule_a = schedule(&a_first, &gaussian);
    let gaussian_schedule_b = schedule(&b_first, &gaussian);
    for point in [
        LinearizationPoint::Zero,
        LinearizationPoint::ConditionalMode,
    ] {
        let linear_a = evaluate_subject_occasion_aware_linearized_kappa(
            &a_first,
            &gaussian,
            &gaussian_schedule_a,
            point,
            1e-9,
            100,
            solver,
        )
        .unwrap();
        let linear_b = evaluate_subject_occasion_aware_linearized_kappa(
            &b_first,
            &gaussian,
            &gaussian_schedule_b,
            point,
            1e-9,
            100,
            solver,
        )
        .unwrap();
        close(
            linear_a.laplace_nll,
            linear_b.laplace_nll,
            &format!("linearized kappa {point:?}"),
        );
    }

    // The invariance is not vacuous: the two error models give different objectives on the
    // same data, so a path that ignored the record's endpoint could not satisfy it.
    let additive_only = analytical(
        vec![
            assay_a(),
            json!({"id": "ASSAY_B", "component": "PK", "prediction": "central_concentration",
                   "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_B"}}),
        ],
        &["SIGMA_A", "SIGMA_B"],
    );
    let schedule_additive = schedule(&additive_only, &subject);
    let additive = evaluate_subject_occasion_aware_laplace(
        &additive_only,
        &subject,
        &schedule_additive,
        1e-9,
        100,
        solver,
    )
    .unwrap();
    assert!((additive.laplace_nll - laplace_a.laplace_nll).abs() > 1e-3);
}

/// One-compartment IV model whose clearance carries a lumped per-occasion eta (`iov_lumped`,
/// two groups), observed by the given endpoints.
fn lumped(endpoints: Vec<Value>, sigmas: &[&str]) -> ExecutableModelPlan {
    let mut parameters = vec![
        param("CL", 4.0, "structural", "positive"),
        param("V", 20.0, "structural", "positive"),
    ];
    for id in sigmas {
        let value = if *id == "SIGMA_P" { SIGMA_P } else { SIGMA_A };
        parameters.push(param(id, value, "residual", "nonnegative"));
    }
    compile(&json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "two-assay-iov-lumped",
            "parameters": parameters,
            "random_effects": [{
                "id": "IIV", "effects": ["ETA_CL_OCC1", "ETA_CL_OCC2"],
                "covariance": [[0.05, 0.0], [0.0, 0.05]],
                "structure": {"kind": "block_diagonal",
                              "blocks": [["ETA_CL_OCC1"], ["ETA_CL_OCC2"]]}
            }],
            "iov_lumped": [{
                "id": "CL_IOV", "parameter": "CL_i",
                "rule": {"trigger": {"kind": "dose"}, "sharing": {"mode": "independent"},
                         "before_first_boundary": "own_occasion"},
                "max_groups": 2, "group_etas": ["ETA_CL_OCC1", "ETA_CL_OCC2"]
            }],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "CL"},
                    {"op": "exp", "arg": {"op": "add", "args": [
                        {"op": "random_effect", "id": "ETA_CL_OCC1"},
                        {"op": "random_effect", "id": "ETA_CL_OCC2"}]}}]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
            ],
            "components": [{"kind": "one_compartment_linear", "id": "PK",
                            "administration": "iv_bolus", "clearance": "CL_i", "volume": "V_i"}],
            "endpoints": endpoints
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    }))
}

#[test]
fn iov_lumped_routes_each_record_to_its_own_endpoint() {
    use mantra_engine::conditional_nll;
    use mantra_engine::iov_lumped::simulate_subject_with_iov_lumped;
    let eta = [0.15, -0.2];
    let all = records("ASSAY_A", "ASSAY_B", 1.0, 1.0, 2.7);
    let subject = subject_of(&all);
    let solver = GenericOdeSolverPolicy::default();
    let multi = lumped(vec![assay_a(), assay_b()], &["SIGMA_A", "SIGMA_P"]);

    let predictions = simulate_subject_with_iov_lumped(&multi, &subject, &eta).unwrap();
    for prediction in &predictions {
        let source = all
            .iter()
            .find(|record| record.source_row == prediction.source_row)
            .unwrap();
        let expected = usize::from(source.endpoint.as_ref().unwrap().0 == "ASSAY_B");
        assert_eq!(
            prediction.endpoint, expected,
            "row {}",
            prediction.source_row
        );
    }

    // Factorization: NLL_multi = NLL_A + NLL_B - prior (the prior term is shared).
    let nll = |plan: &ExecutableModelPlan, records: &[EventRecord]| {
        conditional_nll(plan, &subject_of(records), &eta, solver).unwrap()
    };
    let prior_only: Vec<EventRecord> = all
        .iter()
        .filter(|record| record.endpoint.is_none())
        .cloned()
        .collect();
    let expected = nll(
        &lumped(vec![assay_a()], &["SIGMA_A"]),
        &only(&all, "ASSAY_A"),
    ) + nll(
        &lumped(vec![assay_b()], &["SIGMA_P"]),
        &only(&all, "ASSAY_B"),
    ) - nll(&lumped(vec![assay_a()], &["SIGMA_A"]), &prior_only);
    let value = nll(&multi, &all);
    assert!(
        (value - expected).abs() <= 1e-9 * (1.0 + value.abs()),
        "iov_lumped objective {value} vs factorized {expected}"
    );

    // Declaration order is irrelevant.
    let swapped = lumped(vec![assay_b(), assay_a()], &["SIGMA_P", "SIGMA_A"]);
    let swapped_value = nll(&swapped, &all);
    assert!((value - swapped_value).abs() <= 1e-9 * (1.0 + value.abs()));
}

//! Lumped occasion effects beside an occasion block (issue #512), held to two models that say the
//! same thing with no `iov_lumped`:
//!
//! * **an occasion block with both effects.** A tied effect per occasion, each drawn from one
//!   variance and read in its own occasion, is a kappa. The latent vectors are permutations of each
//!   other, and a subject with fewer occasions than the declaration has effects leaves the spare
//!   ones at their prior, which integrate to one. So the Laplace value, its derivatives,
//!   the fit and its standard errors are the same numbers, reached with other masks, other
//!   seeds and another covariance chart.
//! * **tied subject effects switched by an indicator covariate** (`ETA_1 * OCC1 + ETA_2 * OCC2 +
//!   ...`), beside the same block: the same latent vector, and every effect present in every seed.

#[path = "support/occasion_kernel_recovery.rs"]
mod fixture;

use fixture::{policy, population, unit_of, Kernel, Mode};
use mantra_data::{EventKind, SegmentedPopulation, SubjectEvents};
use mantra_engine::occasion_population::{
    evaluate_population_occasion_aware, OccasionPopulationEvaluation,
};
use mantra_engine::occasions::build_subject_schedule;
use mantra_fit::occasion_fit::{settings_for, OccasionFitResult};
use mantra_fit::{
    estimate_occasion_parameter_uncertainty, fit_any, AnyFitResult, FitConfig, OptimizerKind,
};
use mantra_information::{
    subject_occasion_laplace_closure, OccasionClosureSettings, OmegaPrecomputedDerivatives,
};
use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use serde_json::{json, Value};

const SEED: u64 = 0x512_1077;
const LUMPED_VARIANCE: f64 = 0.09;
const BLOCK_VARIANCE: f64 = 0.03;

/// The second parameter, which carries the block's own effect: `(individual id, fixed id)`.
fn second(kernel: Kernel) -> (&'static str, &'static str) {
    match kernel {
        Kernel::MichaelisMenten => ("Km_i", "KM"),
        Kernel::ZeroOrder | Kernel::Mammillary | Kernel::Transit => ("V_i", "V"),
        Kernel::MatrixExponential => ("K12_i", "K12"),
    }
}

fn individual<'a>(document: &'a mut Value, id: &str) -> &'a mut Value {
    document["scientific_model"]["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|p| p["id"] == id)
        .unwrap()
}

fn occasion_block(effects: &[&str], variances: &[f64]) -> Value {
    let covariance: Vec<Vec<f64>> = (0..effects.len())
        .map(|i| {
            (0..effects.len())
                .map(|j| if i == j { variances[i] } else { 0.0 })
                .collect()
        })
        .collect();
    json!({"id": "IOV", "effects": effects, "covariance": covariance,
        "level": {"occasion": {"trigger": {"kind": "dose"}, "sharing": {"mode": "independent"},
            "before_first_boundary": "own_occasion"}}})
}

/// The plan, its occasion block's two effects held uncorrelated where it has two: a lumped effect
/// and a block's are independent.
fn plan(document: &Value) -> ExecutableModelPlan {
    let plan = fixture::plan(document);
    let effects = plan.occasion_block.as_ref().unwrap().kappa_ids.clone();
    if effects.len() < 2 {
        return plan;
    }
    let request = HeldParameterRequest::new(vec![HeldTarget::CovarianceCell {
        block: mantra_types::SemanticId("IOV".into()),
        effects: [effects[0].clone(), effects[1].clone()],
    }]);
    plan.with_held_parameters(&resolve_held_parameters(&plan.model, &request).unwrap())
        .unwrap()
}

fn read_second_kappa(document: &mut Value, kernel: Kernel) {
    let (id, fixed) = second(kernel);
    individual(document, id)["expression"] = json!({"op": "multiply", "args": [
        {"op": "fixed", "id": fixed},
        {"op": "exp", "arg": {"op": "random_effect", "id": "KAPPA_2"}}]});
    assert!(!unit_of(id).is_empty());
}

/// `kernel`'s model with lumped effects on its rate parameter and an occasion block on the second.
fn lumped_beside_block(kernel: Kernel) -> Value {
    let mut document = kernel.model(
        &kernel.truth(),
        LUMPED_VARIANCE,
        kernel.sigma(),
        Mode::Lumped,
    );
    read_second_kappa(&mut document, kernel);
    document["scientific_model"]["random_effects"]
        .as_array_mut()
        .unwrap()
        .push(occasion_block(&["KAPPA_2"], &[BLOCK_VARIANCE]));
    document
}

/// The same model with both effects in the occasion block.
fn both_in_the_block(kernel: Kernel) -> Value {
    let mut document = kernel.model(
        &kernel.truth(),
        LUMPED_VARIANCE,
        kernel.sigma(),
        Mode::Occasion,
    );
    read_second_kappa(&mut document, kernel);
    let effects = document["scientific_model"]["random_effects"]
        .as_array_mut()
        .unwrap();
    let rate = effects[1]["effects"][0].as_str().unwrap().to_string();
    effects[1] = occasion_block(&[&rate, "KAPPA_2"], &[LUMPED_VARIANCE, BLOCK_VARIANCE]);
    document
}

/// A SHASH on each of `effects`, sharing one pair of shape parameters. At zero it is not zero, so an
/// effect that is only held at the origin still moves its parameter.
fn with_shash(mut document: Value, effects: &[String]) -> Value {
    let model = &mut document["scientific_model"];
    model["parameters"].as_array_mut().unwrap().extend([
        json!({"id": "EPSILON", "value": 0.4, "unit": {"symbol": "1"}, "domain": "real",
            "role": "structural"}),
        json!({"id": "DELTA", "value": 1.2, "unit": {"symbol": "1"},
            "domain": {"greater_than": {"lower": 0.05}}, "role": "structural"}),
    ]);
    model["random_effect_transforms"] = effects
        .iter()
        .map(|effect| {
            json!({"id": format!("{effect}_SHASH"), "effect": effect,
                "transform": {"kind": "shash", "epsilon": "EPSILON", "delta": "DELTA"}})
        })
        .collect();
    document
}

fn lumped_effects() -> Vec<String> {
    (1..=3).map(|g| format!("ETA_OCC{g}")).collect()
}

fn rate_kappa(document: &Value) -> Vec<String> {
    vec![
        document["scientific_model"]["random_effects"][1]["effects"][0]
            .as_str()
            .unwrap()
            .to_string(),
    ]
}

/// `subjects` of the kernel's own data, the second one left with two occasions, so the third
/// lumped effect is read by no record of it.
fn cohort(kernel: Kernel, subjects: usize) -> SegmentedPopulation {
    let mut data = population(kernel, SEED, subjects);
    let last_dose = kernel.dose_times()[2];
    data.subjects[1]
        .events
        .retain(|record| record.time < last_dose);
    data.total_records = data.subjects.iter().map(|s| s.events.len()).sum();
    data
}

fn close(what: &str, left: f64, right: f64, relative: f64, absolute: f64) -> f64 {
    let gap = (left - right).abs();
    assert!(
        gap <= absolute + relative * left.abs().max(right.abs()),
        "{what}: {left} against {right}, {gap:e} apart"
    );
    gap / left.abs().max(right.abs()).max(1.0)
}

fn objective(plan: &ExecutableModelPlan, data: &SegmentedPopulation) -> f64 {
    let evaluation = evaluation(plan, data, &policy());
    assert_eq!(
        (
            evaluation.failed_subjects,
            evaluation.non_converged_subjects
        ),
        (0, 0)
    );
    evaluation.objective.unwrap()
}

fn evaluation(
    plan: &ExecutableModelPlan,
    data: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> OccasionPopulationEvaluation {
    evaluate_population_occasion_aware(plan, data, &settings_for(policy)).unwrap()
}

/// One subject's Laplace gradient and the Hessian of its profiled conditional objective, as the
/// occasion fitter reads them: `[fixed; sigma; omega; pi]`.
fn derivatives(plan: &ExecutableModelPlan, subject: &SubjectEvents) -> (Vec<f64>, Vec<Vec<f64>>) {
    let rule = plan
        .occasion_block
        .as_ref()
        .unwrap()
        .observed_rule("test")
        .unwrap();
    let schedule = build_subject_schedule(rule, subject).unwrap();
    let closure = subject_occasion_laplace_closure(
        plan,
        subject,
        &schedule,
        None,
        &RuntimePolicy {
            eta_tolerance: 1e-10,
            ..policy()
        },
        &OccasionClosureSettings::default(),
        &OmegaPrecomputedDerivatives::for_omega(plan).unwrap(),
        &OmegaPrecomputedDerivatives::for_pi(plan).unwrap(),
        None,
        None,
    )
    .unwrap();
    assert!(closure.converged);
    (closure.laplace_gradient(), closure.conditional_hessian)
}

fn compare_models(kernel: Kernel, left: &Value, right: &Value, what: &str) {
    let label = format!("{} {what}", kernel.label());
    let data = cohort(kernel, 4);
    let (left, right) = (plan(left), plan(right));
    let gap = close(
        &label,
        objective(&left, &data),
        objective(&right, &data),
        1e-11,
        0.0,
    );
    let mut worst = (0.0_f64, 0.0_f64);
    for subject in &data.subjects[..2] {
        let (lg, lh) = derivatives(&left, subject);
        let (rg, rh) = derivatives(&right, subject);
        assert_eq!(lg.len(), rg.len(), "{label}: the charts have one width");
        for (i, (a, b)) in lg.iter().zip(&rg).enumerate() {
            let name = format!("{label} gradient {i}");
            worst.0 = worst.0.max(close(&name, *a, *b, 1e-7, 1e-7));
            for (j, (a, b)) in lh[i].iter().zip(&rh[i]).enumerate() {
                let name = format!("{label} Hessian {i},{j}");
                worst.1 = worst.1.max(close(&name, *a, *b, 1e-6, 1e-6));
            }
        }
    }
    println!(
        "{label}: objective {gap:.1e}, gradient {:.1e}, Hessian {:.1e} apart",
        worst.0, worst.1
    );
}

#[test]
fn lumped_effects_beside_a_block_are_the_block_that_holds_both() {
    for kernel in Kernel::ALL {
        compare_models(
            kernel,
            &lumped_beside_block(kernel),
            &both_in_the_block(kernel),
            "both effects",
        );
    }
}

/// An effect out of its occasion is absent, not at zero: a transform that is not zero at the origin
/// tells the two apart.
#[test]
fn a_transformed_lumped_effect_is_absent_outside_its_occasion() {
    for kernel in Kernel::ALL {
        let block = both_in_the_block(kernel);
        let kappa = rate_kappa(&block);
        compare_models(
            kernel,
            &with_shash(lumped_beside_block(kernel), &lumped_effects()),
            &with_shash(block, &kappa),
            "under a SHASH",
        );
    }
}

/// The same with no block beside the lumped effects, on the single-level path. The matrix
/// exponential's loop read its generator through every transform at once.
#[test]
fn a_transformed_lumped_effect_alone_is_absent_outside_its_occasion() {
    for kernel in Kernel::ALL {
        let data = cohort(kernel, 4);
        let document = |mode| kernel.model(&kernel.truth(), LUMPED_VARIANCE, kernel.sigma(), mode);
        let block = document(Mode::Occasion);
        let kappa = rate_kappa(&block);
        let lumped = fixture::plan(&with_shash(document(Mode::Lumped), &lumped_effects()));
        let alone = mantra_engine::evaluate_population(&lumped, &data, &policy()).unwrap();
        close(
            kernel.label(),
            alone.objective.unwrap(),
            objective(&plan(&with_shash(block, &kappa)), &data),
            1e-10,
            0.0,
        );
    }
}

/// `document` with its lumped effects read through indicator covariates `OCC1`..`OCC3`, and no
/// `iov_lumped`.
fn switched_by_indicators(mut document: Value) -> Value {
    let model = &mut document["scientific_model"];
    model.as_object_mut().unwrap().remove("iov_lumped");
    model["covariates"] = (1..=3)
        .map(|g| json!({"id": format!("OCC{g}"), "imputation": "step_forward"}))
        .collect();
    fn rewrite(value: &mut Value) {
        if let Some(g) = value["id"]
            .as_str()
            .and_then(|id| id.strip_prefix("ETA_OCC"))
        {
            let covariate = json!({"op": "covariate", "id": format!("OCC{g}")});
            *value = json!({"op": "multiply", "args": [value.clone(), covariate]});
            return;
        }
        match value {
            Value::Object(fields) => fields.values_mut().for_each(rewrite),
            Value::Array(items) => items.iter_mut().for_each(rewrite),
            _ => {}
        }
    }
    model["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .for_each(|parameter| rewrite(&mut parameter["expression"]));
    document
}

/// `data` as an event document whose series switch `OCC1`..`OCC3` on at the doses, `shift` occasions
/// late.
fn with_indicators(data: &SegmentedPopulation, shift: usize) -> SegmentedPopulation {
    let mut records = Vec::new();
    for subject in &data.subjects {
        let mut occasion = 0;
        for record in &subject.events {
            let at = |order: i64, rest: Value| {
                let mut out = json!({"subject": record.subject.0, "time": record.time,
                    "order": order, "source_row": record.source_row});
                out.as_object_mut()
                    .unwrap()
                    .extend(rest.as_object().unwrap().clone());
                out
            };
            match &record.event {
                EventKind::Dose { amount, .. } => {
                    occasion += 1;
                    for g in 1..=3 {
                        let on = f64::from(u8::from(g + shift == occasion));
                        records.push(at(
                            g as i64 - 1,
                            json!({"kind": "series_event",
                            "series": format!("OCC{g}"), "value": on}),
                        ));
                    }
                    records.push(at(
                        3,
                        json!({"kind": "dose", "administration": "iv", "amount": amount}),
                    ));
                }
                EventKind::Observation { value } => {
                    records.push(at(4, json!({"kind": "observation", "value": value})));
                }
                other => panic!("the cohort has no {other:?}"),
            }
        }
    }
    // One row per record: the series events of a dose are rows of their own.
    for (row, record) in records.iter_mut().enumerate() {
        record["source_row"] = json!(row);
    }
    let series: Vec<Value> = (1..=3)
        .map(|g| {
            json!({"id": format!("OCC{g}"), "value": {"type": "numeric", "unit": "1",
                "lower": 0.0, "upper": 1.0}, "missingness": {"policy": "forbidden"}})
        })
        .collect();
    let document = json!({"schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "series": series, "records": records});
    let document = mantra_data::load_event_document(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .document;
    mantra_data::compile_event_document(&document).unwrap()
}

#[test]
fn lumped_effects_beside_a_block_are_tied_effects_switched_by_an_indicator() {
    let kernel = Kernel::Mammillary;
    let data = cohort(kernel, 4);
    let lumped = lumped_beside_block(kernel);
    let switched = |shift| {
        let data = with_indicators(&data, shift);
        let plan = plan(&switched_by_indicators(lumped.clone()));
        let plan =
            mantra_engine::covariates::bind_series_backed_covariates(plan, &data.declarations)
                .unwrap();
        (plan, data)
    };
    let (reference, switched_data) = switched(0);
    let lumped = plan(&lumped);
    let value = objective(&lumped, &data);
    close(
        "mammillary objective",
        value,
        objective(&reference, &switched_data),
        1e-11,
        0.0,
    );
    for (subject, twin) in data.subjects.iter().zip(&switched_data.subjects).take(2) {
        let (lg, lh) = derivatives(&lumped, subject);
        let bound = mantra_engine::covariates::bind_subject_covariates(&reference, twin)
            .unwrap()
            .unwrap_or_else(|| reference.clone());
        let (rg, rh) = derivatives(&bound, twin);
        for i in 0..lg.len() {
            close("gradient", lg[i], rg[i], 1e-7, 1e-7);
            for j in 0..lg.len() {
                close("Hessian", lh[i][j], rh[i][j], 1e-6, 1e-6);
            }
        }
    }
    // The check has teeth: indicators one occasion late are another model.
    let (late, late_data) = switched(1);
    assert!((objective(&late, &late_data) - value).abs() > 1e-2);
}

#[test]
fn more_occasions_than_lumped_effects_is_refused_for_the_subject() {
    let kernel = Kernel::Mammillary;
    let mut document = lumped_beside_block(kernel);
    let model = &mut document["scientific_model"];
    let lumped = &mut model["iov_lumped"][0];
    lumped["max_groups"] = json!(2);
    lumped["group_etas"] = json!(["ETA_OCC1", "ETA_OCC2"]);
    let evaluation = evaluation(&plan(&document), &cohort(kernel, 4), &policy());
    // The second subject has two occasions and every other has three.
    assert_eq!(
        (evaluation.failed_subjects, evaluation.evaluated_subjects),
        (3, 1)
    );
    assert_eq!(evaluation.objective, None);
}

fn fit(document: &Value, data: &SegmentedPopulation, policy: &RuntimePolicy) -> OccasionFitResult {
    fit_plan(&plan(document), data, policy)
}

fn fit_plan(
    plan: &ExecutableModelPlan,
    data: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> OccasionFitResult {
    let fitted = fit_any(
        OptimizerKind::Rtr,
        plan,
        data,
        policy,
        &FitConfig {
            max_iterations: 100,
            ..FitConfig::default()
        },
        &Default::default(),
    )
    .unwrap();
    match fitted {
        AnyFitResult::Occasion(fit) => *fit,
        other => panic!("fitted as {}", other.optimizer()),
    }
}

#[test]
fn a_lumped_evaluation_beside_a_block_holds_its_bits_at_any_thread_count() {
    let kernel = Kernel::MatrixExponential;
    let data = cohort(kernel, 6);
    let plan = plan(&lumped_beside_block(kernel));
    let bytes = |threads| {
        let policy = RuntimePolicy {
            num_threads: Some(threads),
            ..policy()
        };
        serde_json::to_vec(&evaluation(&plan, &data, &policy)).unwrap()
    };
    let one = bytes(1);
    assert_eq!(one, bytes(2));
    assert_eq!(one, bytes(8));
}

#[test]
fn a_lumped_fit_beside_a_block_is_the_fit_of_the_block_that_holds_both() {
    let kernel = Kernel::ZeroOrder;
    let data = cohort(kernel, 16);
    let lumped = fit(&lumped_beside_block(kernel), &data, &policy());
    let block = fit(&both_in_the_block(kernel), &data, &policy());
    assert!(lumped.converged && block.converged);
    close("objective", lumped.objective, block.objective, 1e-8, 0.0);
    for (a, b) in lumped.model.parameters.iter().zip(&block.model.parameters) {
        close(&a.id.0, a.value, b.value, 1e-3, 0.0);
    }
    let omega = &lumped.model.random_effects[0].covariance;
    let pi = &block.model.random_effects[1].covariance;
    close("lumped variance", omega[1][1], pi[0][0], 1e-2, 0.0);
    assert!(omega[1][1] == omega[2][2] && omega[1][1] == omega[3][3]);
    close(
        "block variance",
        lumped.model.random_effects[1].covariance[0][0],
        pi[1][1],
        1e-2,
        0.0,
    );
    let (lumped, block) = (
        standard_errors(&lumped_beside_block(kernel), &lumped, &data),
        standard_errors(&both_in_the_block(kernel), &block, &data),
    );
    println!("standard errors {lumped:?} against {block:?}");
    assert_eq!(lumped.len(), block.len());
    for (a, b) in lumped.iter().zip(&block) {
        close("standard error", *a, *b, 1e-3, 0.0);
    }
}

/// The standard error of every estimated coordinate, `[fixed; omega; pi; sigma]`.
fn standard_errors(
    document: &Value,
    fit: &OccasionFitResult,
    data: &SegmentedPopulation,
) -> Vec<f64> {
    let package = mantra_model::load_model_package(&serde_json::to_vec(document).unwrap())
        .unwrap()
        .package;
    let report = estimate_occasion_parameter_uncertainty(
        &package,
        fit,
        data,
        &policy(),
        &Default::default(),
    )
    .unwrap();
    let covariance = report.coordinate_matrix_summary.covariance.unwrap();
    (0..covariance.len())
        .map(|i| covariance[i][i].sqrt())
        .collect()
}

/// A subject block's structural zero (issue #34) on the occasion path: a second subject effect,
/// uncorrelated with the first by the declared structure, or by a covariance cell held at zero.
#[test]
fn a_structured_subject_block_is_the_block_with_its_covariance_held_at_zero() {
    let kernel = Kernel::Mammillary;
    let mut structured = kernel.model(
        &kernel.truth(),
        LUMPED_VARIANCE,
        kernel.sigma(),
        Mode::Occasion,
    );
    read_second_kappa(&mut structured, kernel);
    let text = structured.to_string().replace("KAPPA_2", "ETA_2");
    let mut structured: Value = serde_json::from_str(&text).unwrap();
    let block = &mut structured["scientific_model"]["random_effects"][0];
    let first = block["effects"][0].clone();
    let variance = block["covariance"][0][0].clone();
    block["effects"] = json!([first, "ETA_2"]);
    block["covariance"] = json!([[variance, 0.0], [0.0, BLOCK_VARIANCE]]);
    let mut dense = structured.clone();
    structured["scientific_model"]["random_effects"][0]["structure"] =
        json!({"kind": "block_diagonal", "blocks": [[first], ["ETA_2"]]});

    let structured = fixture::plan(&structured);
    let free = fixture::plan(&dense.take());
    let request = HeldParameterRequest::new(vec![HeldTarget::CovarianceCell {
        block: free.model.random_effects[0].id.clone(),
        effects: [free.eta_ids[0].clone(), free.eta_ids[1].clone()],
    }]);
    let held = free
        .with_held_parameters(&resolve_held_parameters(&free.model, &request).unwrap())
        .unwrap();
    // Data simulated from the model itself: without a subject effect on the second parameter in
    // the data, ETA_2's variance goes to zero and the two fits end at different points of a flat
    // direction.
    let data = mantra_information::monte_carlo::simulate_keyed_replicate(
        &structured,
        "structured",
        &cohort(kernel, 30),
        "structured-block",
        SEED,
        0,
        1,
        &policy(),
    )
    .unwrap();
    let (sg, sh) = derivatives(&structured, &data.subjects[0]);
    let (hg, hh) = derivatives(&held, &data.subjects[0]);
    // A dense chart would have one coordinate more.
    assert_eq!(sg.len() + 1, derivatives(&free, &data.subjects[0]).0.len());
    assert_eq!((&sg, &sh), (&hg, &hh));
    // The metric the fit steps in and the report reads.
    let blocks = |plan: &ExecutableModelPlan| {
        let blocks = mantra_information::occasion_expected_information_blocks_cached(
            plan,
            &data,
            &policy(),
            1e-5,
            None,
        )
        .unwrap();
        [
            blocks.fixed,
            blocks.omega,
            blocks.pi,
            blocks.residual,
            blocks.omega_pi_cross,
        ]
    };
    for (a, b) in blocks(&structured).iter().zip(&blocks(&held)) {
        assert_eq!((a.len(), a[0].len()), (b.len(), b[0].len()));
        for (a, b) in a.iter().flatten().zip(b.iter().flatten()) {
            close("information", *a, *b, 1e-12, 1e-12);
        }
    }
    let (structured, held) = (
        fit_plan(&structured, &data, &policy()),
        fit_plan(&held, &data, &policy()),
    );
    assert!(structured.converged && held.converged);
    close(
        "objective",
        structured.objective,
        held.objective,
        1e-10,
        0.0,
    );
    let omega = &structured.model.random_effects[0].covariance;
    assert_eq!((omega[0][1], omega[1][0]), (0.0, 0.0));
    for (i, row) in omega.iter().enumerate() {
        let other = held.model.random_effects[0].covariance[i][i];
        assert!(row[i] > 0.01, "the data inform {}", row[i]);
        close("subject variance", row[i], other, 1e-6, 0.0);
    }
}

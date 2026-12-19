//! Declared reference predictions of a corrected check (issue #405): each kind's value at every
//! record against a closed form written here (an oral one-compartment superposition, a two-state
//! chain's forward recursion), and each kind refused by name on a plan it does not describe.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_predictive_check::records::{
    observed_records, response_records, with_reference_predictions, CheckRecord,
};
use mantra_predictive_check::vpc::ReferencePrediction;
use mantra_types::math;
use serde_json::Value;

fn root(path: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(path)
}

fn load(model: &str, events: &str) -> (ExecutableModelPlan, SegmentedPopulation, Value, Value) {
    let model_bytes = std::fs::read(root(model)).unwrap();
    let events_bytes = std::fs::read(root(events)).unwrap();
    let plan = load_model_package(&model_bytes)
        .unwrap()
        .package
        .compile()
        .unwrap();
    let population =
        compile_event_document(&load_event_document(&events_bytes).unwrap().document).unwrap();
    (
        plan,
        population,
        serde_json::from_slice(&model_bytes).unwrap(),
        serde_json::from_slice(&events_bytes).unwrap(),
    )
}

fn parameter(model: &Value, id: &str) -> f64 {
    model["scientific_model"]["parameters"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["id"] == id)
        .unwrap()["value"]
        .as_f64()
        .unwrap()
}

/// The oral one-compartment concentration of `subject` at `t` by superposition of its doses.
fn oral(events: &Value, subject: &str, t: f64, cl: f64, v: f64, ka: f64) -> f64 {
    let k = cl / v;
    events["records"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| r["kind"] == "dose" && r["subject"] == subject)
        .filter(|r| r["time"].as_f64().unwrap() <= t)
        .map(|r| {
            let dt = t - r["time"].as_f64().unwrap();
            r["amount"].as_f64().unwrap() * ka / (v * (ka - k))
                * (math::exp(-k * dt) - math::exp(-ka * dt))
        })
        .sum()
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1e-12)
}

fn filled(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    reference: Option<&ReferencePrediction>,
    endpoint: &str,
    records: fn(&ExecutableModelPlan, &SegmentedPopulation) -> Result<Vec<CheckRecord>, String>,
) -> Result<Vec<CheckRecord>, String> {
    let mut records = records(plan, population)?;
    with_reference_predictions(
        plan,
        population,
        &RuntimePolicy::default(),
        reference,
        endpoint,
        &mut records,
    )?;
    Ok(records)
}

#[test]
fn every_effect_at_zero_on_an_occasion_plan_is_the_typical_concentration() {
    let (plan, population, model, events) = load(
        "examples/models/iov-occasions/model.json",
        "examples/models/iov-occasions/events.json",
    );
    let endpoint = plan.endpoints[0].id.0.clone();
    // Undeclared, PRED stays refused on an occasion plan.
    let error = filled(&plan, &population, None, &endpoint, observed_records).unwrap_err();
    assert!(error.contains("occasion"), "{error}");
    let records = filled(
        &plan,
        &population,
        Some(&ReferencePrediction::AllEffectsZero),
        &endpoint,
        observed_records,
    )
    .unwrap();
    let (cl, v, ka) = (
        parameter(&model, "CL"),
        parameter(&model, "V"),
        parameter(&model, "Ka"),
    );
    for r in &records {
        let want = oral(&events, &r.subject, r.time, cl, v, ka);
        assert!(close(r.pred.unwrap(), want), "{r:?}: {want}");
    }
}

#[test]
fn a_mixture_reference_is_a_class_or_the_class_weighted_mean() {
    let (plan, population, model, events) = load(
        "examples/models/population-mixture/model.json",
        "examples/models/population-mixture/events.json",
    );
    let endpoint = plan.endpoints[0].id.0.clone();
    let error = filled(
        &plan,
        &population,
        Some(&ReferencePrediction::AllEffectsZero),
        &endpoint,
        observed_records,
    )
    .unwrap_err();
    assert!(
        error.contains("declare `mixture_class` or `mixture_expected`"),
        "{error}"
    );
    let error = filled(
        &plan,
        &population,
        Some(&ReferencePrediction::MixtureClass { class: "XX".into() }),
        &endpoint,
        observed_records,
    )
    .unwrap_err();
    assert!(
        error.contains("`XX` is not a class of the mixture (EM, PM)"),
        "{error}"
    );
    let (v, ka) = (parameter(&model, "V"), parameter(&model, "Ka"));
    let (em, pm) = (parameter(&model, "CL_EM"), parameter(&model, "CL_PM"));
    let em_records = filled(
        &plan,
        &population,
        Some(&ReferencePrediction::MixtureClass { class: "EM".into() }),
        &endpoint,
        observed_records,
    )
    .unwrap();
    let expected = filled(
        &plan,
        &population,
        Some(&ReferencePrediction::MixtureExpected),
        &endpoint,
        observed_records,
    )
    .unwrap();
    for (a, b) in em_records.iter().zip(&expected) {
        let c_em = oral(&events, &a.subject, a.time, em, v, ka);
        let c_pm = oral(&events, &a.subject, a.time, pm, v, ka);
        assert!(close(a.pred.unwrap(), c_em), "{a:?}");
        assert!(close(b.pred.unwrap(), 0.75 * c_em + 0.25 * c_pm), "{b:?}");
    }
}

#[test]
fn a_chain_reference_is_a_state_s_mean_or_the_mean_over_the_prior_path() {
    let (plan, population, model, events) = load(
        "examples/models/hmm-fev1/model.json",
        "examples/models/hmm-fev1/events.json",
    );
    let endpoint = plan.endpoints[0].id.0.clone();
    let typical = |subject: &str| -> Vec<(usize, f64)> {
        let s = population
            .subjects
            .iter()
            .find(|s| s.subject.0 == subject)
            .unwrap();
        mantra_engine::simulate_subject_predictions(
            &plan,
            s,
            &vec![0.0; plan.eta_dimension()],
            RuntimePolicy::default().generic_ode_solver,
        )
        .unwrap()
        .into_iter()
        .map(|p| (p.source_row, p.prediction))
        .collect()
    };
    let shift = parameter(&model, "SHIFT_E");
    let exacerbation = filled(
        &plan,
        &population,
        Some(&ReferencePrediction::HiddenState {
            state: "exacerbation".into(),
        }),
        &endpoint,
        observed_records,
    )
    .unwrap();
    let marginal = filled(
        &plan,
        &population,
        Some(&ReferencePrediction::ChainMarginal),
        &endpoint,
        observed_records,
    )
    .unwrap();
    let error = filled(
        &plan,
        &population,
        Some(&ReferencePrediction::HiddenState {
            state: "flare".into(),
        }),
        &endpoint,
        observed_records,
    )
    .unwrap_err();
    assert!(
        error.contains(
            "`flare` is not a state of endpoint `FEV1`'s chain (remission, exacerbation)"
        ),
        "{error}"
    );
    // The two-state chain's prior path, by hand: softmax of the initial logits, then each step
    // by the transition logits (TRT read per subject).
    let (pi_e, t_re, slp, t_er) = (
        parameter(&model, "PI_E"),
        parameter(&model, "T_RE"),
        parameter(&model, "SLP"),
        parameter(&model, "T_ER"),
    );
    let expit = |x: f64| 1.0 / (1.0 + math::exp(-x));
    for subject in &population.subjects {
        let id = subject.subject.0.as_str();
        let trt = events["records"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["subject"] == id && r["covariate"] == "TRT")
            .unwrap()["value"]
            .as_f64()
            .unwrap();
        let p_re = expit(t_re - slp * trt);
        let p_er = expit(t_er);
        let typical = typical(id);
        let mut p_e = expit(pi_e);
        let mut first = true;
        for r in marginal.iter().filter(|r| r.subject == id) {
            if !first {
                p_e = (1.0 - p_e) * p_re + p_e * (1.0 - p_er);
            }
            first = false;
            let pred = typical
                .iter()
                .find(|(row, _)| *row == r.source_row)
                .unwrap()
                .1;
            assert!(close(r.pred.unwrap(), pred + p_e * shift), "{r:?}");
            let e = exacerbation
                .iter()
                .find(|x| x.subject == r.subject && x.source_row == r.source_row)
                .unwrap();
            assert!(close(e.pred.unwrap(), pred + shift), "{e:?}");
        }
    }
    // A chain's reference on a plan with no chain has nothing to read.
    let (plan, population, _, _) = load(
        "examples/models/iov-occasions/model.json",
        "examples/models/iov-occasions/events.json",
    );
    let endpoint = plan.endpoints[0].id.0.clone();
    let error = filled(
        &plan,
        &population,
        Some(&ReferencePrediction::ChainMarginal),
        &endpoint,
        response_records,
    )
    .unwrap_err();
    assert!(error.contains("single-level plan"), "{error}");
}

#[test]
fn every_effect_at_zero_on_a_group_and_occasion_plan_is_the_typical_concentration() {
    let (plan, population, model, events) = load(
        "fixtures/one_compartment_iv_bolus_group_iov.model.json",
        "fixtures/one_compartment_iv_bolus_group_iov.events.json",
    );
    let endpoint = plan.endpoints[0].id.0.clone();
    let records = filled(
        &plan,
        &population,
        Some(&ReferencePrediction::AllEffectsZero),
        &endpoint,
        observed_records,
    )
    .unwrap();
    let (cl, v) = (parameter(&model, "CL"), parameter(&model, "V"));
    for r in &records {
        let want: f64 = events["records"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|d| d["kind"] == "dose" && d["subject"] == r.subject.as_str())
            .filter(|d| d["time"].as_f64().unwrap() <= r.time)
            .map(|d| {
                d["amount"].as_f64().unwrap() / v
                    * math::exp(-cl / v * (r.time - d["time"].as_f64().unwrap()))
            })
            .sum();
        assert!(close(r.pred.unwrap(), want), "{r:?}: {want}");
    }
}

#[test]
fn a_model_event_plan_declares_that_its_reference_follows_the_rules() {
    let (plan, population, _, _) = load(
        "examples/models/model-events-rescue-dosing/model.json",
        "examples/models/model-events-rescue-dosing/events.json",
    );
    let endpoint = plan.endpoints[0].id.0.clone();
    let error = filled(&plan, &population, None, &endpoint, observed_records).unwrap_err();
    assert!(error.contains("model_events"), "{error}");
    let error = filled(
        &plan,
        &population,
        Some(&ReferencePrediction::AllEffectsZero),
        &endpoint,
        observed_records,
    )
    .unwrap_err();
    assert!(
        error.contains("declare `typical_with_model_events`"),
        "{error}"
    );
    let records = filled(
        &plan,
        &population,
        Some(&ReferencePrediction::TypicalWithModelEvents),
        &endpoint,
        observed_records,
    )
    .unwrap();
    assert!(records.iter().all(|r| r.pred.is_some_and(f64::is_finite)));
    // On a plan with no rules it is refused, naming the plain kind.
    let (plan, population, _, _) = load(
        "examples/models/iov-occasions/model.json",
        "examples/models/iov-occasions/events.json",
    );
    let error = filled(
        &plan,
        &population,
        Some(&ReferencePrediction::TypicalWithModelEvents),
        &plan.endpoints[0].id.0.clone(),
        observed_records,
    )
    .unwrap_err();
    assert!(error.contains("declare `all_effects_zero`"), "{error}");
}

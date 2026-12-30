//! Bitwise parity guard for the occasion-aware and `iov_lumped` event loops (issue #99).
//!
//! Every loop below walks a subject's events under a per-group parameter seed. Issue #99 changes how
//! those loops obtain their dose actions (an event scheduler instead of static lowering), and the
//! change must leave every model *without* `dose_values` exactly as it was. This test runs each loop
//! at every derivative order it supports on models that stress the parts of the loop a dose change
//! could disturb — a lagged dose that crosses the next occasion's start (group ping-pong), recorded
//! bioavailability, finite infusions, and resets — and compares a hash of the complete `Debug`
//! rendering of the result (which prints every `f64` in its shortest exactly-round-tripping form)
//! with `tests/golden/occasion_dose_paths.json`.
//!
//! The golden file was generated from the code *before* issue #99's loop changes. Regenerate only
//! for an intended numerical change: `MANTRA_UPDATE_GOLDEN=1 cargo test -p mantra-engine --test
//! occasion_dose_paths_golden`. The eight `block_elimination_*` entries, which record a whole
//! mode search and not a loop's own output, were regenerated when that search moved to the basis
//! where the prior is the identity (issue #280); every loop entry is still the pre-#99 record.
//! The two `generic_ode_bolus/block_elimination_*` entries were regenerated again at issue #276:
//! that scenario is a deliberate misfit (an amount near 100 against observations near 1), its
//! truncated Hessian has no Cholesky factor where either block search ends, and the recorded
//! results carried a Laplace term read from a matrix shifted by over a hundred; they now record
//! the refusal (`the_misfit_block_searches_have_no_laplace_term`). At issue #296 the six analytical
//! ones and the four `joint_gradient_hessian` entries, which record a carrier's curvature rather
//! than a loop's output, were regenerated for two rounding-level changes: the scalar record
//! derivatives became the same closed form as the joint ones, and each record's curvature is
//! assembled as `d2 * (g_i * g_j)`, symmetric by construction. The two refusals and every loop
//! entry are unchanged. At issue #312 every entry that scores a likelihood (the occasion
//! `joint_gradient_hessian`, `third_order_directional` and `block_elimination_*` ones) moved to
//! `scored_subject`: in `subject` the three samples after the reset have a prediction of exactly
//! zero, which has no density under the proportional error and is now refused by name, and the
//! recorded results had scored them against the old `1e-24` variance floor. Every loop entry is
//! unchanged.
use mantra_types::math;

use std::collections::BTreeMap;
use std::path::PathBuf;

use mantra_data::{compile_events, DoseAdministration, EventKind, EventRecord, SubjectEvents};
use mantra_engine::block_elimination::{
    evaluate_subject_occasion_aware_block_elimination, BlockSearchDirection,
};
use mantra_engine::iov_lumped::{
    simulate_subject_with_iov_lumped,
    simulate_subject_with_iov_lumped_joint_derivatives_through_order,
    simulate_subject_with_iov_lumped_joint_second_order_sensitivities,
    simulate_subject_with_iov_lumped_second_order_sensitivities,
    simulate_subject_with_iov_lumped_sensitivities,
};
use mantra_engine::occasion_execution::{
    conditional_nll_occasion_aware_directional_third_order_contraction,
    conditional_nll_occasion_aware_joint_gradient_hessian, simulate_subject_occasion_aware,
    simulate_subject_occasion_aware_with_joint_sensitivities,
    simulate_subject_occasion_aware_with_second_order_sensitivities,
};
use mantra_engine::occasions::build_subject_schedule;
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, GradingPolicy,
};
use mantra_types::SubjectId;
use serde_json::{json, Value};

const T_OBS: [f64; 9] = [1.0, 6.0, 14.0, 20.0, 24.5, 26.0, 31.0, 40.0, 58.0];

fn record(row: usize, time: f64, event: EventKind) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId("s1".into()),
        time,
        order: None,
        source_row: row,
        event,
    }
}

#[allow(clippy::too_many_arguments)]
fn dose(
    row: usize,
    time: f64,
    administration: DoseAdministration,
    amount: f64,
    duration: Option<f64>,
    lag: Option<f64>,
    bioavailability: Option<f64>,
) -> EventRecord {
    record(
        row,
        time,
        EventKind::Dose {
            administration,
            amount: Some(amount),
            rate: None,
            duration,
            lag,
            bioavailability,
            tags: Default::default(),
        },
    )
}

/// Doses at 0, 12 and 24 open three occasions. The dose at 12 has a 13 h lag, so its action lands at
/// 25 h — after the dose at 24 h opened occasion 2 — and the loop must switch back to occasion 1 for
/// it and then forward again. Recorded bioavailability, a finite infusion (when `infusion`), and a
/// reset in occasion 2 complete the stress.
fn subject(administration: DoseAdministration, infusion: bool) -> SubjectEvents {
    let duration = |value: f64| infusion.then_some(value);
    let mut records = vec![
        dose(0, 0.0, administration, 100.0, duration(2.0), None, None),
        record(1, T_OBS[0], EventKind::Observation { value: 0.0 }),
        record(2, T_OBS[1], EventKind::Observation { value: 0.0 }),
        dose(
            3,
            12.0,
            administration,
            80.0,
            duration(1.5),
            Some(13.0),
            Some(0.8),
        ),
        record(4, T_OBS[2], EventKind::Observation { value: 0.0 }),
        record(5, T_OBS[3], EventKind::Observation { value: 0.0 }),
        dose(
            6,
            24.0,
            administration,
            120.0,
            duration(3.0),
            None,
            Some(0.9),
        ),
        record(7, T_OBS[4], EventKind::Observation { value: 0.0 }),
        record(8, T_OBS[5], EventKind::Observation { value: 0.0 }),
        record(
            9,
            30.0,
            EventKind::Reset {
                compartments: Vec::new(),
                assignment: None,
                steady_state: None,
            },
        ),
        record(10, T_OBS[6], EventKind::Observation { value: 0.0 }),
        record(11, T_OBS[7], EventKind::Observation { value: 0.0 }),
        record(12, T_OBS[8], EventKind::Observation { value: 0.0 }),
    ];
    for record in &mut records {
        if let EventKind::Observation { value } = &mut record.event {
            *value = 1.0 + 0.01 * record.source_row as f64;
        }
    }
    compile_events(&records).unwrap().subjects.remove(0)
}

/// [`subject`] with a dose half an hour after the reset, for the entries that score a likelihood
/// (issue #312). In [`subject`] the reset at 30 h empties every compartment and no dose follows, so
/// its three later samples have a prediction of exactly zero, which has no density under the
/// proportional error; the recorded results of these entries carried those samples scored against
/// the old `1e-24` variance floor. With the dose the samples after the reset are positive and still
/// see the reset. The loop entries keep [`subject`], so they stay the pre-#99 records.
fn scored_subject(administration: DoseAdministration, infusion: bool) -> SubjectEvents {
    let mut subject = subject(administration, infusion);
    let reset = subject
        .events
        .iter()
        .position(|e| matches!(e.event, EventKind::Reset { .. }))
        .unwrap();
    subject.events.insert(
        reset + 1,
        dose(
            13,
            30.5,
            administration,
            60.0,
            infusion.then_some(1.0),
            None,
            None,
        ),
    );
    subject
}

fn parameters() -> Value {
    json!([
        {"id": "CL", "value": 4.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
        {"id": "V", "value": 20.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
        {"id": "KA", "value": 1.2, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
        {"id": "SIGMA_PROP", "value": 0.1, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
    ])
}

fn exp_of(base: &str, effects: &[&str]) -> Value {
    json!({"op": "multiply", "args": [
        {"op": "fixed", "id": base},
        {"op": "exp", "arg": {"op": "add", "args": effects.iter().map(|id| json!({"op": "random_effect", "id": id})).collect::<Vec<_>>()}}
    ]})
}

/// One eta pair (`ETA_CL`, `ETA_V`) and two kappas per occasion (`KAPPA_CL`, `KAPPA_V`).
fn occasion_document(kernel: &str, route: &str) -> Value {
    let component = match kernel {
        "analytical" => {
            let mut component = json!({
                "kind": "one_compartment_linear", "id": "PK", "administration": route,
                "clearance": "CL_i", "volume": "V_i"
            });
            if route == "extravascular_first_order" {
                component["absorption_rate"] = json!("KA_i");
            }
            component
        }
        _ => json!({
            "kind": "generic_ode", "id": "PK", "compartments": ["Central"],
            "derivatives": [{"op": "negate", "arg": {"op": "multiply", "args": [
                {"op": "divide", "numerator": {"op": "individual", "id": "CL_i"},
                 "denominator": {"op": "individual", "id": "V_i"}},
                {"op": "state", "id": "Central"}]}}],
            "dosing": {"mode": "direct", "dose_compartment": "Central"}
        }),
    };
    let prediction = match kernel {
        "analytical" => json!("central_concentration"),
        _ => json!({"compartment": {"id": "Central"}}),
    };
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "occasion-dose-paths",
            "parameters": parameters(),
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_CL", "ETA_V"], "covariance": [[0.09, 0.0], [0.0, 0.05]]},
                {"id": "IOV", "effects": ["KAPPA_CL", "KAPPA_V"],
                 "covariance": [[0.04, 0.0], [0.0, 0.03]],
                 "level": {"occasion": {
                     "trigger": {"kind": "dose"},
                     "sharing": {"mode": "independent"},
                     "before_first_boundary": "own_occasion"}}}
            ],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": exp_of("CL", &["ETA_CL", "KAPPA_CL"])},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": exp_of("V", &["ETA_V", "KAPPA_V"])},
                {"id": "KA_i", "unit": {"symbol": "1/h"}, "expression": {"op": "fixed", "id": "KA"}}
            ],
            "components": [component],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": prediction,
                           "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}}]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    })
}

fn plan_of(document: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// The lumped-IOV model: the checked-in oral fixture, with the route swapped when needed.
fn iov_document(route: &str) -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/one_compartment_oral_iov_lumped.model.json");
    let mut document: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let component = &mut document["scientific_model"]["components"][0];
    component["administration"] = json!(route);
    if route != "extravascular_first_order" {
        component.as_object_mut().unwrap().remove("absorption_rate");
    }
    document
}

fn digest(text: &str) -> String {
    // FNV-1a, 64 bit: the golden only needs a stable fingerprint of the exact text.
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for byte in text.bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}:{}", text.len())
}

fn fingerprint<T: std::fmt::Debug, E: std::fmt::Debug>(result: Result<T, E>) -> String {
    match result {
        // `Prediction.endpoint` (issue #46) is always 0, and `Prediction.uloq`/`lag` (issue #82)
        // and `Prediction.summary` (issue #206) always `None`, for these cases; none of them
        // existed when the goldens were recorded. Stripping their Debug text keeps every recorded
        // digest valid, so agreement still proves every other field is bit-for-bit unchanged.
        // `summary` is stripped before `lag` because it is the later field: removing it first
        // restores the exact suffix the `lag` strip expects.
        Ok(value) => digest(
            &format!("{value:?}")
                .replace("objective_decomposition: None, ", "")
                .replace("endpoint: 0, ", "")
                .replace("uloq: None, ", "")
                // `Prediction.state` (issue #197) is `None` here too, and the last field.
                .replace(", state: None }", " }")
                .replace(", record_values: None }", " }")
                .replace(", clocks: None }", " }")
                .replace(", summary: None }", " }")
                .replace(", lag: None }", " }"),
        ),
        Err(error) => format!("error:{}", digest(&format!("{error:?}"))),
    }
}

fn occasion_scenarios(out: &mut BTreeMap<String, String>) {
    let solver = GenericOdeSolverPolicy::default();
    let cases = [
        (
            "analytical_bolus",
            "analytical",
            "iv_bolus",
            DoseAdministration::Iv,
            false,
        ),
        (
            "analytical_infusion",
            "analytical",
            "infusion",
            DoseAdministration::Iv,
            true,
        ),
        (
            "analytical_oral",
            "analytical",
            "extravascular_first_order",
            DoseAdministration::Extravascular,
            false,
        ),
        (
            "generic_ode_bolus",
            "ode",
            "iv_bolus",
            DoseAdministration::Iv,
            false,
        ),
    ];
    for (name, kernel, route, administration, infusion) in cases {
        let model = plan_of(&occasion_document(kernel, route));
        let subject = subject(administration, infusion);
        let schedule = build_subject_schedule(
            model
                .occasion_block
                .as_ref()
                .unwrap()
                .observed_rule("test")
                .unwrap(),
            &subject,
        )
        .unwrap();
        let groups = schedule.group_count();
        assert_eq!(groups, 3, "{name}: the subject must open three occasions");
        let latent: Vec<f64> = (0..model.eta_dimension() + model.kappa_dimension() * groups)
            .map(|i| 0.12 * (math::sin(i as f64 * 1.7)) + 0.05)
            .collect();
        let mut put = |what: &str, value: String| {
            out.insert(format!("occasion/{name}/{what}"), value);
        };
        put(
            "value",
            fingerprint(simulate_subject_occasion_aware(
                &model, &subject, &schedule, &latent, solver,
            )),
        );
        put(
            "second_order",
            fingerprint(
                simulate_subject_occasion_aware_with_second_order_sensitivities(
                    &model, &subject, &schedule, &latent, solver,
                ),
            ),
        );
        put(
            "joint",
            fingerprint(simulate_subject_occasion_aware_with_joint_sensitivities(
                &model, &subject, &schedule, &latent, solver,
            )),
        );
        // The entries below score a likelihood, on the subject whose samples all have a density.
        let subject = scored_subject(administration, infusion);
        let schedule = build_subject_schedule(
            model
                .occasion_block
                .as_ref()
                .unwrap()
                .observed_rule("test")
                .unwrap(),
            &subject,
        )
        .unwrap();
        let latent: Vec<f64> = (0..model.eta_dimension()
            + model.kappa_dimension() * schedule.group_count())
            .map(|i| 0.12 * (math::sin(i as f64 * 1.7)) + 0.05)
            .collect();
        put(
            "joint_gradient_hessian",
            fingerprint(conditional_nll_occasion_aware_joint_gradient_hessian(
                &model, &subject, &schedule, &latent, solver,
            )),
        );
        let p_plus_s = model.fixed_parameter_ids.len() + model.residual_parameter_count();
        let fixed_direction: Vec<f64> = (0..p_plus_s).map(|i| 0.3 - 0.07 * i as f64).collect();
        let latent_direction: Vec<f64> = (0..latent.len()).map(|i| 0.2 + 0.03 * i as f64).collect();
        put(
            "third_order_directional",
            fingerprint(
                conditional_nll_occasion_aware_directional_third_order_contraction(
                    &model,
                    &subject,
                    &schedule,
                    &latent,
                    &fixed_direction,
                    &latent_direction,
                ),
            ),
        );
        for (label, direction) in [
            (
                "block_elimination_truncated",
                BlockSearchDirection::TruncatedHessian,
            ),
            (
                "block_elimination_lookahead",
                BlockSearchDirection::LookaheadJacobian,
            ),
        ] {
            put(
                label,
                // The decomposition (issue #225) is new and is checked on its own; clearing it
                // keeps the recorded digest a proof that every other field is unchanged.
                fingerprint(
                    evaluate_subject_occasion_aware_block_elimination(
                        &model, &subject, &schedule, None, direction, 1e-8, 25, solver,
                    )
                    .map(|mut result| {
                        result.objective_decomposition = None;
                        result
                    }),
                ),
            );
        }
    }
}

fn iov_scenarios(out: &mut BTreeMap<String, String>) {
    let cases = [
        ("bolus", "iv_bolus", DoseAdministration::Iv, false),
        ("infusion", "infusion", DoseAdministration::Iv, true),
        (
            "oral",
            "extravascular_first_order",
            DoseAdministration::Extravascular,
            false,
        ),
    ];
    for (name, route, administration, infusion) in cases {
        let model = plan_of(&iov_document(route));
        let subject = subject(administration, infusion);
        let eta: Vec<f64> = (0..model.eta_dimension())
            .map(|i| 0.1 * (math::cos(i as f64 * 1.3)) - 0.02)
            .collect();
        let mut put = |what: &str, value: String| {
            out.insert(format!("iov_lumped/{name}/{what}"), value);
        };
        put(
            "value",
            fingerprint(simulate_subject_with_iov_lumped(&model, &subject, &eta)),
        );
        put(
            "second_order",
            fingerprint(simulate_subject_with_iov_lumped_second_order_sensitivities(
                &model, &subject, &eta,
            )),
        );
        put(
            "joint_second_order",
            fingerprint(
                simulate_subject_with_iov_lumped_joint_second_order_sensitivities(
                    &model, &subject, &eta,
                ),
            ),
        );
        put(
            "first_order",
            fingerprint(simulate_subject_with_iov_lumped_sensitivities(
                &model, &subject, &eta,
            )),
        );
        put(
            "joint_higher_order",
            fingerprint(
                simulate_subject_with_iov_lumped_joint_derivatives_through_order(
                    &model,
                    &subject,
                    &eta,
                    3,
                    GradingPolicy::HessianVector,
                    Some(&vec![0.25; model.fixed_parameter_ids.len()]),
                ),
            ),
        );
    }
}

fn golden_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden/occasion_dose_paths.json")
}

#[test]
fn occasion_and_iov_loops_reproduce_the_recorded_results_bit_for_bit() {
    let mut actual = BTreeMap::new();
    occasion_scenarios(&mut actual);
    iov_scenarios(&mut actual);
    let path = golden_path();
    if std::env::var_os("MANTRA_UPDATE_GOLDEN").is_some() {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, serde_json::to_string_pretty(&actual).unwrap() + "\n").unwrap();
        return;
    }
    let expected: BTreeMap<String, String> =
        serde_json::from_slice(&std::fs::read(&path).expect("golden file")).unwrap();
    let mut differences = Vec::new();
    for (key, want) in &expected {
        match actual.get(key) {
            Some(got) if got == want => {}
            Some(got) => differences.push(format!("{key}: recorded {want}, now {got}")),
            None => differences.push(format!("{key}: no longer produced")),
        }
    }
    for key in actual.keys().filter(|key| !expected.contains_key(*key)) {
        differences.push(format!("{key}: not in the golden file"));
    }
    assert!(differences.is_empty(), "{}", differences.join("\n"));
}

/// Issue #276: a block search whose truncated Hessian has no Cholesky factor where it ends has
/// no Laplace term, and says so by name, whether the search stopped at its limit or reports
/// that it converged: a root of the truncated estimating equation is not a minimum of an
/// objective, so nothing makes that Hessian positive definite there. The analytical scenarios,
/// which fit, return their results.
#[test]
fn the_misfit_block_searches_have_no_laplace_term() {
    let solver = GenericOdeSolverPolicy::default();
    for (kernel, route, misfit) in [("analytical", "iv_bolus", false), ("ode", "iv_bolus", true)] {
        let model = plan_of(&occasion_document(kernel, route));
        let subject = scored_subject(DoseAdministration::Iv, false);
        let schedule = build_subject_schedule(
            model
                .occasion_block
                .as_ref()
                .unwrap()
                .observed_rule("test")
                .unwrap(),
            &subject,
        )
        .unwrap();
        let mut stopped = Vec::new();
        for direction in [
            BlockSearchDirection::TruncatedHessian,
            BlockSearchDirection::LookaheadJacobian,
        ] {
            let result = evaluate_subject_occasion_aware_block_elimination(
                &model, &subject, &schedule, None, direction, 1e-8, 25, solver,
            );
            match result {
                Ok(result) => assert!(!misfit, "{kernel}: {result:?}"),
                Err(error) => {
                    assert!(misfit, "{kernel}: {error}");
                    let message = error.to_string();
                    assert!(
                        message.contains("not positive definite where its mode search ended")
                            && message.contains("no Laplace term"),
                        "{message}"
                    );
                    stopped.push(message);
                }
            }
        }
        if misfit {
            // One search stopped short and the other reports convergence.
            assert!(!stopped[0].contains("Converged after"), "{}", stopped[0]);
            assert!(stopped[1].contains("Converged after"), "{}", stopped[1]);
        }
    }
}

/// The composed treatment does not keep a block result that has no Laplace term. On the misfit
/// scenario its production block search (the lookahead direction) reports convergence at a root
/// where the truncated Hessian has no factor: the attempt is recorded with what the search
/// found and no value, and the treatment falls back for that reason.
#[test]
fn the_composed_treatment_falls_back_from_a_converged_block_search_with_no_laplace_term() {
    use mantra_engine::composed_latent_treatment::{
        evaluate_subject_occasion_aware_composed, ComposedLatentTreatmentPolicy, FallbackReason,
    };
    let model = plan_of(&occasion_document("ode", "iv_bolus"));
    let subject = scored_subject(DoseAdministration::Iv, false);
    let schedule = build_subject_schedule(
        model
            .occasion_block
            .as_ref()
            .unwrap()
            .observed_rule("test")
            .unwrap(),
        &subject,
    )
    .unwrap();
    let outcome = evaluate_subject_occasion_aware_composed(
        &model,
        &subject,
        &schedule,
        None,
        &ComposedLatentTreatmentPolicy::production(),
        1e-8,
        25,
        GenericOdeSolverPolicy::default(),
    );
    match outcome {
        // The joint carrier it falls back to evaluated: the fallback names the block's reason.
        Ok(result) => {
            let attempt = result.block_attempt.as_ref().expect("a block attempt");
            assert!(attempt.converged, "{attempt:?}");
            assert_eq!(attempt.laplace_nll, None);
            assert!(attempt.iterations > 0);
            let Some(FallbackReason::BlockFailed { error }) = &result.fallback else {
                panic!("{:?}", result.fallback);
            };
            assert!(error.contains("(Converged after"), "{error}");
            assert!(error.contains("no Laplace term"), "{error}");
        }
        // Or the joint carrier has no Laplace term on this misfit either, and says so.
        Err(error) => {
            let message = error.to_string();
            assert!(message.contains("no Laplace term"), "{message}");
            panic!("the joint fallback failed too: {message}");
        }
    }
}

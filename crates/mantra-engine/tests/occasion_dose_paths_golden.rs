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

/// `text` with every `name: <value>, ` of a `Debug` rendering removed, `<value>` a scalar.
fn without_field(text: &str, name: &str) -> String {
    let needle = format!("{name}: ");
    let mut kept = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find(&needle) {
        kept.push_str(&rest[..start]);
        let after = &rest[start + needle.len()..];
        let end = after
            .find(", ")
            .expect("a scalar field that is not the last");
        rest = &after[end + 2..];
    }
    kept.push_str(rest);
    kept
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
        //
        // `hessian_damping` (issue #276) says by how much a factorization behind a Laplace term
        // was shifted. It is stripped whatever its value, so that the recorded digest still
        // proves the term itself, damped or not, is the recorded one; what it says is held by
        // `the_recorded_block_searches_say_which_laplace_terms_were_damped`.
        Ok(value) => digest(
            &without_field(&format!("{value:?}"), "hessian_damping")
                .replace("endpoint: 0, ", "")
                .replace("uloq: None, ", "")
                .replace(", summary: None }", " }")
                .replace(", lag: None }", " }"),
        ),
        Err(error) => format!("error:{}", digest(&format!("{error:?}"))),
    }
}

fn occasion_scenarios(
    out: &mut BTreeMap<String, String>,
    dampings: &mut BTreeMap<String, (f64, bool)>,
) {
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
        let schedule =
            build_subject_schedule(&model.occasion_block.as_ref().unwrap().rule, &subject).unwrap();
        let groups = schedule.group_count();
        assert_eq!(groups, 3, "{name}: the subject must open three occasions");
        let latent: Vec<f64> = (0..model.eta_dimension() + model.kappa_dimension() * groups)
            .map(|i| 0.12 * ((i as f64 * 1.7).sin()) + 0.05)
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
        put(
            "joint_gradient_hessian",
            fingerprint(conditional_nll_occasion_aware_joint_gradient_hessian(
                &model, &subject, &schedule, &latent, solver,
            )),
        );
        let p_plus_s = model.fixed_parameter_ids.len() + model.residual_parameter_ids().len();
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
            let result = evaluate_subject_occasion_aware_block_elimination(
                &model, &subject, &schedule, None, direction, 1e-8, 25, solver,
            );
            if let Ok(result) = &result {
                dampings.insert(
                    format!("{name}/{label}"),
                    (result.hessian_damping, result.converged),
                );
            }
            put(label, fingerprint(result));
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
            .map(|i| 0.1 * ((i as f64 * 1.3).cos()) - 0.02)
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
    occasion_scenarios(&mut actual, &mut BTreeMap::new());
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

/// Issue #276: the block searches recorded above include two whose Laplace term was read from a
/// shifted factor, and until that issue nothing in their results said so. The `generic_ode`
/// scenario predicts an amount near 100 against observations near 1, a deliberate misfit; its
/// washout-truncated Hessian has no factor at the point either search ends, including the
/// lookahead search, which reports `converged`: a root of the truncated estimating equation is
/// not a minimum of an objective, so nothing makes that Hessian positive definite there. Both
/// log-determinants are those of a matrix shifted by over a hundred prior curvatures. The
/// analytical scenarios, which fit, report none.
#[test]
fn the_recorded_block_searches_say_which_laplace_terms_were_damped() {
    let mut dampings = BTreeMap::new();
    occasion_scenarios(&mut BTreeMap::new(), &mut dampings);
    assert_eq!(dampings.len(), 8);
    for (key, (damping, converged)) in &dampings {
        if key.starts_with("generic_ode_bolus/") {
            assert!(*damping > 100.0, "{key}: {damping}");
        } else {
            assert_eq!(*damping, 0.0, "{key}");
        }
        if key == "generic_ode_bolus/block_elimination_lookahead" {
            assert!(converged, "{key}");
        }
    }
}

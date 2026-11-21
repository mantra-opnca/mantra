//! Issue #237: the MIE bioequivalence analysis against an independent oracle.
//!
//! One fit of the crossover analogue (`validation/mie_bioequivalence/fixtures`) and its geometric
//! uncertainty ensemble. Every draw's GMR must be the closed form of that draw's parameters
//! (`mantra_reference::mie_be`), the interval the sort-based quantiles of those, and the population
//! target's pairs the closed forms at the effects the documented stream keys give. The plausible
//! wrong implementations differ from what is computed: independent test/reference effects where
//! the pairing is shared, sequence or period effects left in the counterfactual, a ratio of means,
//! a typical-subject result labelled population, a dropped failed draw, an unqualified report
//! accepted without the opt-in, and a different result on another thread count.

use mantra_data::{
    compile_event_document, load_event_document, CanonicalEventDocument, SegmentedPopulation,
};
use mantra_engine::KeyedRng;
use mantra_evidence::mie_be::{analyse, MieBeInputs, MieBeReport, MieBeRequest, Verdict};
use mantra_fit::{
    fit_any, record_uncertainty_for, AnyFitResult, AnyUncertaintyRequest, FitConfig,
    LatentStructure, LatentStructureSettings, OptimizerKind, UncertaintyEnsemble,
    UncertaintySource,
};
use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use mantra_reference::mie_be::{empirical_interval, paired_gmr, ratio_of_means, OralDose};
use mantra_types::math;

const FIXTURES: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../validation/mie_bioequivalence/fixtures"
);
const DOSE: f64 = 4.0;

fn read(name: &str) -> Vec<u8> {
    std::fs::read(format!("{FIXTURES}/{name}")).unwrap()
}

struct Analysis {
    package: ModelPackage,
    study: SegmentedPopulation,
    fit: AnyFitResult,
    ensemble: UncertaintyEnsemble,
    scenario: CanonicalEventDocument,
}

fn analysis(draws: usize) -> Analysis {
    let package = load_model_package(&read("analysis.model.json"))
        .unwrap()
        .package;
    let study = compile_event_document(
        &load_event_document(&read("study_n24_rich.events.json"))
            .unwrap()
            .document,
    )
    .unwrap();
    let held: mantra_model::held::HeldParameterRequest =
        serde_json::from_slice(&read("independent_iiv.held-request.json")).unwrap();
    let plan = mantra_fit::compile_with_held(&package, Some(&held), &study).unwrap();
    let policy = RuntimePolicy::default();
    let mut fit = fit_any(
        OptimizerKind::Rtr,
        &plan,
        &study,
        &policy,
        &FitConfig::default(),
        &LatentStructureSettings::default(),
    )
    .unwrap();
    assert!(fit.converged());
    let request =
        AnyUncertaintyRequest::parse(LatentStructure::Occasion, None, Some(draws), false).unwrap();
    assert!(record_uncertainty_for(&package, &mut fit, &study, &policy, &request).is_none());
    let ensemble =
        UncertaintyEnsemble::from_fit(&package, &fit, &study, UncertaintySource::Recorded, false)
            .unwrap();
    let scenario = load_event_document(&read("scenario.events.json"))
        .unwrap()
        .document;
    Analysis {
        package,
        study,
        fit,
        ensemble,
        scenario,
    }
}

fn request(name: &str) -> MieBeRequest {
    serde_json::from_slice(&read(name)).unwrap()
}

fn run(analysis: &Analysis, request: &MieBeRequest, threads: Option<usize>) -> MieBeReport {
    analyse(&MieBeInputs {
        package: &analysis.package,
        study: &analysis.study,
        fit: &analysis.fit,
        ensemble: &analysis.ensemble,
        scenario: &analysis.scenario,
        request,
        policy: &RuntimePolicy {
            num_threads: threads,
            ..RuntimePolicy::default()
        },
    })
    .unwrap()
}

/// A draw's natural value of `parameter`.
fn value(analysis: &Analysis, draw: usize, parameter: &str) -> f64 {
    let index = analysis
        .ensemble
        .provenance
        .parameters
        .iter()
        .position(|name| name == parameter)
        .unwrap_or_else(|| panic!("{parameter} is a natural parameter"));
    analysis.ensemble.members[draw]
        .natural_values
        .as_ref()
        .unwrap()[index]
}

/// The draw's subject at `(eta_cl, eta_v, eta_ka, kappa_f)` under `trt`, period and sequence at
/// their reference levels.
fn subject(analysis: &Analysis, draw: usize, trt: f64, effects: [f64; 4]) -> OralDose {
    let v = |name: &str| value(analysis, draw, name);
    OralDose {
        clearance: v("CL") * math::exp(effects[0]),
        volume: v("V") * math::exp(effects[1]),
        absorption_rate: v("KA") * math::exp(v("LKA_TRT") * trt + effects[2]),
        bioavailability: math::exp(v("LF_TRT") * trt + effects[3]),
        dose: DOSE,
    }
}

fn metric_values(dose: &OralDose) -> [f64; 3] {
    [dose.cmax(24.0), dose.auc(24.0), dose.auc_inf()]
}

#[test]
fn the_typical_subject_gmr_of_every_draw_is_its_closed_form() {
    let analysis = analysis(200);
    let report = run(&analysis, &request("typical.mie-request.json"), None);
    assert_eq!(report.estimand.target, "typical");
    assert_eq!(report.draws.len(), 200);
    let mut oracle: [Vec<f64>; 3] = Default::default();
    for (draw, result) in report.draws.iter().enumerate() {
        let test = metric_values(&subject(&analysis, draw, 1.0, [0.0; 4]));
        let reference = metric_values(&subject(&analysis, draw, 0.0, [0.0; 4]));
        for metric in 0..3 {
            let expected = test[metric] / reference[metric];
            let gmr = result.metrics[metric].gmr.unwrap();
            assert!(
                (gmr - expected).abs() < 1e-7 * expected,
                "draw {draw} metric {metric}: {gmr} vs {expected}"
            );
            oracle[metric].push(expected);
        }
        // The certified AUC to infinity is exp(LF_TRT): sequence and period effects are at
        // their reference levels, so neither enters.
        let auc_inf = result.metrics[2].gmr.unwrap();
        assert!((auc_inf - math::exp(value(&analysis, draw, "LF_TRT"))).abs() < 1e-7);
        let with_sequence =
            math::exp(value(&analysis, draw, "LF_TRT") + value(&analysis, draw, "LF_SEQ"));
        assert!(
            (auc_inf - with_sequence).abs() > 1e-6 || value(&analysis, draw, "LF_SEQ").abs() < 1e-9
        );
    }
    for (metric, decision) in report.metrics.iter().enumerate() {
        let (lower, upper) = empirical_interval(&oracle[metric], 0.9);
        assert!((decision.lower.unwrap() - lower).abs() < 1e-7 * lower);
        assert!((decision.upper.unwrap() - upper).abs() < 1e-7 * upper);
        assert_eq!(decision.draws_successful, 200);
        let inside = lower > 0.8 && upper < 1.25;
        if decision.verdict != Verdict::Indeterminate {
            assert_eq!(decision.verdict == Verdict::Pass, inside, "{decision:?}");
        }
    }
}

/// The effects of virtual subject `j` of `draw` by the documented keys.
fn drawn(
    analysis: &Analysis,
    request: &MieBeRequest,
    draw: usize,
    j: usize,
    purpose: &str,
) -> Vec<f64> {
    let plan = analysis.ensemble.members[draw].plan.as_ref().unwrap();
    let lower = if purpose == "mie_be/iiv" {
        plan.omega_lower().unwrap().to_vec()
    } else {
        plan.pi_lower().unwrap().to_vec()
    };
    let mut rng = KeyedRng::new(
        request.seed,
        Some("mie-be-v1"),
        draw,
        &format!("virtual/{j}"),
        purpose,
    );
    mantra_engine::simulate::sample_eta(&lower, &mut rng)
}

#[test]
fn population_pairs_are_the_closed_forms_at_the_keyed_effects() {
    let analysis = analysis(12);
    for pairing in ["shared", "independent", "zero"] {
        let mut request = request(&format!("population_{pairing}.mie-request.json"));
        request.report_subject_metrics = true;
        let report = run(&analysis, &request, None);
        assert_eq!(report.estimand.target, "population");
        for (draw, result) in report.draws.iter().enumerate() {
            let mut test_values: [Vec<f64>; 3] = Default::default();
            let mut reference_values: [Vec<f64>; 3] = Default::default();
            for j in 0..50 {
                let eta = drawn(&analysis, &request, draw, j, "mie_be/iiv");
                let (kappa_t, kappa_r) = match pairing {
                    "shared" => {
                        let k = drawn(&analysis, &request, draw, j, "mie_be/iov:0")[0];
                        (k, k)
                    }
                    "independent" => (
                        drawn(&analysis, &request, draw, j, "mie_be/iov:test:0")[0],
                        drawn(&analysis, &request, draw, j, "mie_be/iov:reference:0")[0],
                    ),
                    _ => (0.0, 0.0),
                };
                let test = metric_values(&subject(
                    &analysis,
                    draw,
                    1.0,
                    [eta[0], eta[1], eta[2], kappa_t],
                ));
                let reference = metric_values(&subject(
                    &analysis,
                    draw,
                    0.0,
                    [eta[0], eta[1], eta[2], kappa_r],
                ));
                for metric in 0..3 {
                    let pair = &result.metrics[metric].pairs.as_ref().unwrap()[j];
                    assert!((pair.test.unwrap() - test[metric]).abs() < 1e-7 * test[metric]);
                    assert!(
                        (pair.reference.unwrap() - reference[metric]).abs()
                            < 1e-7 * reference[metric]
                    );
                    test_values[metric].push(test[metric]);
                    reference_values[metric].push(reference[metric]);
                }
            }
            for metric in 0..3 {
                let expected = paired_gmr(&test_values[metric], &reference_values[metric]);
                let gmr = result.metrics[metric].gmr.unwrap();
                assert!(
                    (gmr - expected).abs() < 1e-9 * expected,
                    "{pairing} {gmr} vs {expected}"
                );
                // A ratio of means is a different number wherever the subjects' ratios differ:
                // with independent occasion effects on F they do for every metric (with shared or
                // zero ones the fitted ka effect is too small to tell them apart at 1e-6).
                if pairing == "independent" {
                    let wrong = ratio_of_means(&test_values[metric], &reference_values[metric]);
                    assert!(
                        (wrong - gmr).abs() > 1e-6 * gmr,
                        "{pairing} metric {metric}"
                    );
                }
            }
            // Shared effects cancel in the AUC to infinity (F D / CL): the paired ratio is
            // exp(LF_TRT) for every subject; independent ones do not.
            let auc_inf = result.metrics[2].gmr.unwrap();
            let lf = math::exp(value(&analysis, draw, "LF_TRT"));
            if pairing == "independent" {
                assert!((auc_inf - lf).abs() > 1e-6);
            } else {
                assert!((auc_inf - lf).abs() < 1e-9);
            }
        }
    }
}

#[test]
fn the_report_is_the_same_on_every_thread_count() {
    let analysis = analysis(12);
    let request = request("population_shared.mie-request.json");
    let bytes = |threads| {
        let mut report = run(&analysis, &request, threads);
        report.streams.threads = None;
        serde_json::to_vec(&report).unwrap()
    };
    let one = bytes(Some(1));
    assert!(one == bytes(Some(2)), "two threads");
    assert!(one == bytes(Some(8)), "eight threads");
}

#[test]
fn a_failed_draw_stays_in_the_denominator_and_unsettles_the_decision() {
    let mut analysis = analysis(20);
    analysis.ensemble.members[4].plan = Err("the provider could not evaluate this draw".into());
    let report = run(&analysis, &request("typical.mie-request.json"), None);
    assert_eq!(report.denominators.draws_requested, 20);
    assert_eq!(report.denominators.draws_without_plan, 1);
    for metric in &report.metrics {
        assert_eq!(metric.draws_failed, 1);
        assert_eq!(metric.verdict, Verdict::Indeterminate, "{metric:?}");
    }
    assert_eq!(report.decision.verdict, Verdict::Indeterminate);
}

#[test]
fn what_the_analysis_cannot_define_is_refused_by_name() {
    let fitted = analysis(8);
    let inputs = |request: &MieBeRequest| {
        analyse(&MieBeInputs {
            package: &fitted.package,
            study: &fitted.study,
            fit: &fitted.fit,
            ensemble: &fitted.ensemble,
            scenario: &fitted.scenario,
            request,
            policy: &RuntimePolicy::default(),
        })
        .unwrap_err()
        .to_string()
    };
    // An effect reaching a parameter not declared absorption.
    let mut narrow = request("typical.mie-request.json");
    narrow.effects.absorption_parameters = vec!["F_i".into()];
    assert!(
        inputs(&narrow).contains("reaches `Ka_i`"),
        "{}",
        inputs(&narrow)
    );
    // A population target on an occasion plan with no pairing.
    let mut unpaired = request("population_shared.mie-request.json");
    unpaired.iov_pairing = None;
    assert!(inputs(&unpaired).contains("iov_pairing"));
    // A sampled trajectory is an observed-sample estimand.
    let mut sampled = request("typical.mie-request.json");
    sampled.metrics[0].trajectory = serde_json::from_value(serde_json::json!({
        "kind": "sampled_prediction", "times": [1.0, 2.0], "interpolation": "linear_trapezoid"}))
    .unwrap();
    assert!(inputs(&sampled).contains("observed-sample"));
    // An unqualified report without the opt-in.
    let mut unqualified = analysis(8);
    unqualified.ensemble.provenance.qualified = false;
    let error = analyse(&MieBeInputs {
        package: &unqualified.package,
        study: &unqualified.study,
        fit: &unqualified.fit,
        ensemble: &unqualified.ensemble,
        scenario: &unqualified.scenario,
        request: &request("typical.mie-request.json"),
        policy: &RuntimePolicy::default(),
    })
    .unwrap_err()
    .to_string();
    assert!(error.contains("unqualified"), "{error}");
}

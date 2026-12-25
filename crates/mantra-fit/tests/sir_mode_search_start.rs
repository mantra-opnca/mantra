//! SIR's declared `mode_search_start` (issue #480): the default is absent from every document, a
//! run from the fit's modes gives the cold run's candidates and objective values to the search's
//! tolerance near and far from the fit, its bits do not depend on the thread count, a block with
//! no usable fitted mode starts cold and is named, and where a subject has two modes the start
//! decides which one is found.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::{evaluate_population, SubjectModeCache};
use mantra_fit::fitted_modes::FittedModes;
use mantra_fit::geometric_uncertainty::{ExperimentalMetricKind, PopulationMetricField};
use mantra_fit::{
    estimate_sir_uncertainty_for, fit_any, AnyFitResult, AnySirReport, FitConfig, FitResult,
    LatentStructureSettings, OptimizerKind, SirCandidate, SirModeSearchStart, SirModeStarts,
    SirProposalSource, SirRequest, SirStage,
};
use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};

type Case = (ModelPackage, AnyFitResult, SegmentedPopulation);

fn read(path: &str) -> Vec<u8> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    std::fs::read(root.join(path)).unwrap()
}

fn load(model: &str, events: &str) -> (ModelPackage, SegmentedPopulation) {
    let package = load_model_package(&read(model)).unwrap().package;
    let events = load_event_document(&read(events)).unwrap();
    (package, compile_event_document(&events.document).unwrap())
}

fn single_level() -> Case {
    let folder = "validation/geometric_uncertainty";
    let (package, population) = load(
        &format!("{folder}/fixtures/positive_initial.model.json"),
        &format!("{folder}/fixtures/population.events.json"),
    );
    let fit: FitResult =
        serde_json::from_slice(&read(&format!("{folder}/reports/positive_fit.json"))).unwrap();
    (
        package,
        AnyFitResult::SingleLevel(Box::new(fit)),
        population,
    )
}

fn occasion() -> Case {
    let folder = "validation/mie_bioequivalence/fixtures";
    let (package, population) = load(
        &format!("{folder}/analysis.model.json"),
        &format!("{folder}/study_n24_rich.events.json"),
    );
    let held = serde_json::from_slice(&read(&format!(
        "{folder}/independent_iiv.held-request.json"
    )))
    .unwrap();
    let plan = mantra_fit::compile_with_held(&package, Some(&held), &population).unwrap();
    let fit = fit_any(
        OptimizerKind::Rtr,
        &plan,
        &population,
        &policy(4),
        &FitConfig {
            max_iterations: 40,
            ..FitConfig::default()
        },
        &LatentStructureSettings::default(),
    )
    .unwrap();
    (package, fit, population)
}

fn policy(threads: usize) -> RuntimePolicy {
    RuntimePolicy {
        num_threads: Some(threads),
        ..RuntimePolicy::default()
    }
}

/// One stage, so that both starts score the same candidates.
fn request(start: SirModeSearchStart, inflation: f64) -> SirRequest {
    SirRequest {
        proposal_source: SirProposalSource::ExpectedProductGeometry,
        initial_variance_inflation: inflation,
        schedule: vec![SirStage {
            candidates: 40,
            resamples: 10,
        }],
        mode_search_start: start,
        ..SirRequest::default()
    }
}

struct Run {
    candidates: Vec<SirCandidate>,
    starts: Option<SirModeStarts>,
    bytes: Vec<u8>,
}

fn run((package, fit, population): &Case, threads: usize, request: &SirRequest) -> Run {
    let report =
        estimate_sir_uncertainty_for(package, fit, population, &policy(threads), request).unwrap();
    let mut value = serde_json::to_value(&report).unwrap();
    // The report records the thread count it ran on; nothing else may differ.
    value["uncertainty"]
        .as_object_mut()
        .unwrap()
        .remove("runtime_policy");
    let bytes = serde_json::to_vec(&value).unwrap();
    let (candidates, starts) = match report {
        AnySirReport::SingleLevel(r) => (r.iterations[0].candidates.clone(), r.mode_starts),
        AnySirReport::Occasion(r) => (r.iterations[0].candidates.clone(), r.mode_starts),
    };
    Run {
        candidates,
        starts,
        bytes,
    }
}

/// Same draws, same dispositions, and dOFV within `1e-6` or `1e-8` of it. Returns the largest
/// dOFV and whether any value differs in its bits, so that a start that never reached the
/// searches fails the caller.
fn assert_agree(cold: &Run, fitted: &Run) -> (f64, bool) {
    assert_eq!(cold.candidates.len(), fitted.candidates.len());
    let (mut largest, mut moved) = (0.0_f64, false);
    for (a, b) in cold.candidates.iter().zip(&fitted.candidates) {
        assert_eq!(a.coordinates, b.coordinates);
        assert_eq!(a.disposition, b.disposition);
        assert_eq!(a.unconverged_blocks, b.unconverged_blocks);
        if let (Some(x), Some(y)) = (a.d_ofv, b.d_ofv) {
            assert!((x - y).abs() <= 1e-6_f64.max(1e-8 * x.abs()), "{x} vs {y}");
            largest = largest.max(x);
            moved |= x.to_bits() != y.to_bits();
        }
    }
    (largest, moved)
}

fn agrees_near_and_far(case: &Case, blocks: usize) {
    for (inflation, reach) in [(1.0, 5.0), (4.0, 40.0)] {
        let cold = run(case, 4, &request(SirModeSearchStart::Cold, inflation));
        let fitted = run(
            case,
            4,
            &request(SirModeSearchStart::FittedModes, inflation),
        );
        let (largest, moved) = assert_agree(&cold, &fitted);
        assert!(largest > reach, "no candidate is far enough: {largest}");
        assert!(
            moved,
            "every value has the cold run's bits: no search was seeded"
        );
        assert!(cold.starts.is_none());
        let starts = fitted.starts.unwrap();
        assert_eq!(starts.start, SirModeSearchStart::FittedModes);
        assert_eq!(
            (starts.blocks_from_fitted_modes, starts.blocks_cold),
            (blocks, 0)
        );
    }
}

#[test]
fn the_default_start_is_absent_from_the_request_and_the_report() {
    let text = serde_json::to_string(&SirRequest::default()).unwrap();
    assert!(!text.contains("mode_search_start"), "{text}");
    let declared = serde_json::to_value(request(SirModeSearchStart::FittedModes, 1.0)).unwrap();
    assert_eq!(declared["mode_search_start"], "fitted_modes");
    let cold = run(&single_level(), 4, &request(SirModeSearchStart::Cold, 1.0));
    let text = String::from_utf8(cold.bytes).unwrap();
    assert!(!text.contains("mode_search_start") && !text.contains("mode_starts"));
}

#[test]
fn a_single_level_run_from_the_fitted_modes_agrees_with_the_cold_run() {
    agrees_near_and_far(&single_level(), 48);
}

#[test]
fn an_occasion_run_from_the_fitted_modes_agrees_with_the_cold_run() {
    agrees_near_and_far(&occasion(), 24);
}

#[test]
fn a_run_from_the_fitted_modes_is_thread_invariant() {
    let request = request(SirModeSearchStart::FittedModes, 4.0);
    for case in [single_level(), occasion()] {
        assert!(run(&case, 1, &request).bytes == run(&case, 4, &request).bytes);
    }
}

/// Fails if a mode that is not finite reaches a search, or if a block without one is dropped
/// from the record.
#[test]
fn a_block_with_no_usable_fitted_mode_starts_cold_and_is_named() {
    let (package, fit, population) = single_level();
    let AnyFitResult::SingleLevel(mut fit) = fit else {
        unreachable!()
    };
    let subjects = &mut fit.population_evaluation.subjects;
    let not_finite = subjects[3].subject.0.clone();
    subjects[3].eta[0] = f64::NAN;
    let missing = subjects.remove(7).subject.0;
    let case = (package, AnyFitResult::SingleLevel(fit), population);
    let cold = run(&case, 4, &request(SirModeSearchStart::Cold, 1.0));
    let fitted = run(&case, 4, &request(SirModeSearchStart::FittedModes, 1.0));
    assert_agree(&cold, &fitted);
    let starts = fitted.starts.unwrap();
    assert_eq!(
        (starts.blocks_from_fitted_modes, starts.blocks_cold),
        (46, 2)
    );
    let reason = |block: &str| {
        let found = starts.cold_blocks.iter().find(|b| b.block == block);
        found
            .unwrap_or_else(|| panic!("{block} is not named"))
            .reason
            .clone()
    };
    assert!(reason(&not_finite).contains("not finite"));
    assert!(reason(&missing).contains("no conditional mode"));
}

/// Two modes are not special to hidden chains. Sixteen times the proposal's variance puts a few
/// candidates of this one-compartment oral model where a subject has two, and there the two
/// starts can give different converged values. Those candidates are more than 1,000 units of
/// dOFV out and weigh nothing (under `1e-100` of the total).
#[test]
fn only_candidates_without_weight_differ_far_from_a_well_informed_fit() {
    let case = single_level();
    let at = |start| {
        let mut request = request(start, 16.0);
        request.schedule[0].candidates = 400;
        run(&case, 4, &request)
    };
    let (cold, fitted) = (
        at(SirModeSearchStart::Cold),
        at(SirModeSearchStart::FittedModes),
    );
    let mut differ = 0;
    for (a, b) in cold.candidates.iter().zip(&fitted.candidates) {
        assert_eq!(a.coordinates, b.coordinates);
        let (Some(x), Some(y)) = (a.d_ofv, b.d_ofv) else {
            continue;
        };
        if (x - y).abs() > 1e-6_f64.max(1e-8 * x.abs()) {
            differ += 1;
            assert!(x.min(y) > 1000.0, "{x} vs {y}");
            assert!(a.unconverged_blocks.is_empty() && b.unconverged_blocks.is_empty());
            assert!(a.normalized_weight.max(b.normalized_weight) < 1e-100);
        }
    }
    assert!((1..=20).contains(&differ), "{differ} candidates differ");
}

/// The hidden-chain fixture's subjects have two modes, and a cold search there compares several
/// starts (issue #386). A search from a fitted mode is one search: started at the mode the cold
/// search keeps it stays, and started at the other one it ends 5 nats or more above. So the two
/// starts can give different objectives, which the documentation states.
#[test]
fn where_a_subject_has_two_modes_the_start_decides_which_one_is_found() {
    let (package, population) = load(
        "fixtures/hidden_markov_shared_chain_bivariate.model.json",
        "fixtures/hidden_markov_shared_chain_bivariate.events.json",
    );
    let plan = package.compile().unwrap();
    let policy = policy(4);
    let field = PopulationMetricField::new(
        &plan,
        &population,
        &policy,
        ExperimentalMetricKind::ObservedLaplaceHessian,
        1e-4,
        0.0,
    )
    .unwrap();
    let point = field.coordinates().unwrap();
    let objective = |starts: Option<&FittedModes>| {
        field
            .laplace_evaluation_from(&point, starts)
            .unwrap()
            .objective
    };
    let mut evaluation = evaluate_population(&plan, &population, &policy).unwrap();
    let cold = objective(None);
    let kept = objective(Some(&FittedModes::of(&evaluation, &population.subjects)));
    assert!((kept - cold).abs() < 1e-5, "{kept} vs {cold}");
    // `s23`'s other mode (`crates/mantra-engine/tests/hidden_markov_cold_starts.rs`).
    let subject = evaluation
        .subjects
        .iter_mut()
        .find(|s| s.subject.0 == "s23");
    subject.unwrap().eta = vec![-0.055, -0.235, 0.009];
    let other = objective(Some(&FittedModes::of(&evaluation, &population.subjects)));
    assert!(other > cold + 2.0, "{other} vs {cold}");
}

/// The surface bank's starts are the fit's modes as they were before it shared this code.
#[test]
fn the_shared_starts_are_the_evaluation_s_modes() {
    let (_, fit, population) = single_level();
    let AnyFitResult::SingleLevel(fit) = fit else {
        unreachable!()
    };
    let mut direct = SubjectModeCache::new();
    for subject in &fit.population_evaluation.subjects {
        direct.record(subject.subject.clone(), subject.eta.clone());
    }
    let shared = FittedModes::of(&fit.population_evaluation, &population.subjects).subjects;
    for subject in &population.subjects {
        let id = &subject.subject;
        assert!(shared.seed_for(id).is_some());
        assert_eq!(shared.seed_for(id), direct.seed_for(id));
    }
}

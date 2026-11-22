//! Issue #237: the provider-neutral uncertainty ensemble, and SIR on an occasion-level fit.
//!
//! One occasion fit (IOV on clearance, `fixtures/one_compartment_oral_iov_formulation`) feeds both
//! providers. Each ensemble member must be the plan of exactly its draw: the draw's own chart
//! coordinates read back from the member's plan by the provider's own chart (`Pi` included), so
//! an applier that dropped a tier, reordered the joint chart or applied the draws to the source
//! package instead of the fitted plan fails. A failed draw stays a failed member; another model's
//! or fit's report, an unqualified report without the opt-in, and a SIR report of another
//! structure are refused by name. The SIR resample is bitwise the same on one and four threads.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::{
    estimate_sir_uncertainty_for, fit_any, record_uncertainty_for, AnyFitResult, AnySirReport,
    AnyUncertaintyRequest, DrawWeights, FitConfig, LatentStructure, LatentStructureSettings,
    OptimizerKind, SirProposalSource, SirRequest, SirStage, StatisticalTarget, UncertaintyEnsemble,
    UncertaintySource,
};
use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use mantra_types::Status;

fn read(path: &str) -> Vec<u8> {
    std::fs::read(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(path)).unwrap()
}

fn occasion_fit(threads: usize) -> (ModelPackage, AnyFitResult, SegmentedPopulation) {
    // The MIE crossover analogue (issue #237): IIV on CL, V and ka with their covariances held at
    // zero, IOV on F, 24 subjects with rich sampling.
    let fixtures = "../../validation/mie_bioequivalence/fixtures";
    let package = load_model_package(&read(&format!("{fixtures}/analysis.model.json")))
        .unwrap()
        .package;
    let population = compile_event_document(
        &load_event_document(&read(&format!("{fixtures}/study_n24_rich.events.json")))
            .unwrap()
            .document,
    )
    .unwrap();
    let held: mantra_model::held::HeldParameterRequest = serde_json::from_slice(&read(&format!(
        "{fixtures}/independent_iiv.held-request.json"
    )))
    .unwrap();
    let plan = mantra_fit::compile_with_held(&package, Some(&held), &population).unwrap();
    let policy = RuntimePolicy {
        num_threads: Some(threads),
        ..RuntimePolicy::default()
    };
    let mut fit = fit_any(
        OptimizerKind::Rtr,
        &plan,
        &population,
        &policy,
        &FitConfig {
            max_iterations: 40,
            ..FitConfig::default()
        },
        &LatentStructureSettings::default(),
    )
    .unwrap();
    let request =
        AnyUncertaintyRequest::parse(LatentStructure::Occasion, None, Some(24), false).unwrap();
    assert!(record_uncertainty_for(&package, &mut fit, &population, &policy, &request).is_none());
    (package, fit, population)
}

fn small_sir() -> SirRequest {
    SirRequest {
        proposal_source: SirProposalSource::ExpectedProductGeometry,
        schedule: vec![
            SirStage {
                candidates: 40,
                resamples: 12,
            },
            SirStage {
                candidates: 40,
                resamples: 16,
            },
        ],
        ..SirRequest::default()
    }
}

/// The joint chart point a plan reads, `[fixed; omega; pi; rho; residual]`, as the occasion
/// provider writes its draws.
fn joint_coordinates(plan: &mantra_model::ExecutableModelPlan) -> Vec<f64> {
    mantra_fit::joint_chart_coordinates(plan).unwrap()
}

fn assert_members_are_their_draws(ensemble: &UncertaintyEnsemble, coordinates: &[Vec<f64>]) {
    assert_eq!(ensemble.members.len(), coordinates.len());
    for (member, draw) in ensemble.members.iter().zip(coordinates) {
        let plan = member.plan.as_ref().expect("a usable member");
        let read = joint_coordinates(plan);
        assert_eq!(read.len(), draw.len(), "the joint chart includes Pi");
        for (a, b) in read.iter().zip(draw) {
            assert!((a - b).abs() <= 1e-12 * b.abs().max(1.0), "{a} vs {b}");
        }
    }
}

#[test]
fn an_occasion_fit_s_geometric_and_sir_draws_are_complete_plans() {
    let (package, fit, population) = occasion_fit(1);
    let policy = RuntimePolicy::default();

    // Geometric: the fit's recorded report.
    let geometric = UncertaintyEnsemble::from_fit(
        &package,
        &fit,
        &population,
        UncertaintySource::Recorded,
        true,
    )
    .unwrap();
    assert_eq!(geometric.provenance.provider, "geometry");
    assert_eq!(geometric.provenance.weights, DrawWeights::Uniform);
    assert_eq!(
        geometric.provenance.statistical_target,
        StatisticalTarget::LocalFrequentistApproximation
    );
    assert_eq!(
        geometric.provenance.latent_structure,
        LatentStructure::Occasion
    );
    let report = fit.occasion().unwrap().uncertainty.as_ref().unwrap();
    let draws: Vec<Vec<f64>> = report
        .draws
        .iter()
        .map(|draw| draw.coordinates.clone().unwrap())
        .collect();
    assert_members_are_their_draws(&geometric, &draws);
    // A member differs from the fitted point (the draws were applied, not dropped).
    let fitted = joint_coordinates(
        &mantra_fit::compile_with_held(
            &{
                let mut fitted = package.clone();
                fitted.scientific_model = fit.model().clone();
                fitted
            },
            fit.held(),
            &population,
        )
        .unwrap(),
    );
    assert!(draws
        .iter()
        .any(|draw| draw.iter().zip(&fitted).any(|(a, b)| a != b)));

    // SIR on the occasion fit.
    let sir =
        estimate_sir_uncertainty_for(&package, &fit, &population, &policy, &small_sir()).unwrap();
    let AnySirReport::Occasion(occasion) = &sir else {
        panic!("an occasion fit's SIR report is the occasion report")
    };
    assert_eq!(occasion.uncertainty.draws.len(), 16);
    assert!(occasion
        .uncertainty
        .parameters
        .iter()
        .any(|descriptor| descriptor.parameter.starts_with("pi_variance")));
    let ensemble = UncertaintyEnsemble::from_fit(
        &package,
        &fit,
        &population,
        UncertaintySource::Sir(&sir),
        true,
    )
    .unwrap();
    assert_eq!(ensemble.provenance.provider, "sir");
    assert_eq!(
        ensemble.provenance.statistical_target,
        StatisticalTarget::ImportanceResampledFrequentist
    );
    assert!(ensemble.provenance.candidate_counts.is_some());
    // SIR's qualification adds a condition its resample's record does not hold (the final
    // proposal was not under-dispersed), so the ensemble's record carries SIR's stopping record
    // beside it, every condition the qualified flag was decided by.
    let qualification = &ensemble.provenance.qualification;
    assert_eq!(
        qualification["sir_stopping"]["final_proposal_under_dispersed"],
        serde_json::json!(occasion.stopping.final_proposal_under_dispersed)
    );
    assert_eq!(
        qualification["qualified"],
        serde_json::json!(occasion.uncertainty.qualification.qualified)
    );
    let recorded = UncertaintyEnsemble::from_fit(
        &package,
        &fit,
        &population,
        UncertaintySource::Recorded,
        true,
    )
    .unwrap();
    assert!(recorded
        .provenance
        .qualification
        .get("sir_stopping")
        .is_none());
    let sir_draws: Vec<Vec<f64>> = occasion
        .uncertainty
        .draws
        .iter()
        .map(|draw| draw.coordinates.clone().unwrap())
        .collect();
    assert_members_are_their_draws(&ensemble, &sir_draws);
}

#[test]
fn a_failed_draw_stays_a_failed_member_and_mismatches_are_refused() {
    let (package, mut fit, population) = occasion_fit(1);
    // A draw the provider reported as failed.
    if let AnyFitResult::Occasion(result) = &mut fit {
        let report = result.uncertainty.as_mut().unwrap();
        report.draws[3].status = Status::Failed;
        report.draws[3].coordinates = None;
        report.draws[3].error = Some("candidate evaluation failed".into());
    }
    let ensemble = UncertaintyEnsemble::from_fit(
        &package,
        &fit,
        &population,
        UncertaintySource::Recorded,
        true,
    )
    .unwrap();
    assert_eq!(ensemble.members.len(), 24);
    assert_eq!(ensemble.usable(), 23);
    assert!(ensemble.members[3]
        .plan
        .as_ref()
        .unwrap_err()
        .contains("candidate evaluation failed"));

    // An unqualified report without the opt-in.
    if let AnyFitResult::Occasion(result) = &mut fit {
        result.uncertainty.as_mut().unwrap().qualification.qualified = false;
    }
    let error = UncertaintyEnsemble::from_fit(
        &package,
        &fit,
        &population,
        UncertaintySource::Recorded,
        false,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("unqualified"), "{error}");
    let accepted = UncertaintyEnsemble::from_fit(
        &package,
        &fit,
        &population,
        UncertaintySource::Recorded,
        true,
    )
    .unwrap();
    assert!(accepted.provenance.accepted_unqualified);

    // Another fit (the fitted model moved) is refused.
    let mut other = fit.clone();
    if let AnyFitResult::Occasion(result) = &mut other {
        result.model.parameters[0].value *= 1.01;
    }
    let error = UncertaintyEnsemble::from_fit(
        &package,
        &other,
        &population,
        UncertaintySource::Recorded,
        true,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("fitted model hash"), "{error}");
}

#[test]
fn occasion_sir_is_thread_invariant_and_refuses_an_observed_proposal() {
    let (package, fit, population) = occasion_fit(1);
    let run = |threads: usize| {
        let policy = RuntimePolicy {
            num_threads: Some(threads),
            ..RuntimePolicy::default()
        };
        let mut value = serde_json::to_value(
            estimate_sir_uncertainty_for(&package, &fit, &population, &policy, &small_sir())
                .unwrap(),
        )
        .unwrap();
        // The report records the thread count it ran on; nothing else may differ.
        value["uncertainty"]
            .as_object_mut()
            .unwrap()
            .remove("runtime_policy");
        serde_json::to_vec(&value).unwrap()
    };
    assert!(run(1) == run(4), "SIR is bitwise thread-invariant");
    let observed = SirRequest {
        proposal_source: SirProposalSource::FittedBlockCovariance,
        ..small_sir()
    };
    let error = estimate_sir_uncertainty_for(
        &package,
        &fit,
        &population,
        &RuntimePolicy::default(),
        &observed,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("expected_product_geometry"), "{error}");
}

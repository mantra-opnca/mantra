//! The joint-simultaneous trust region under its Schur-corrected metric (issue #21): the metric
//! shapes the region, never the fixed point, so it converges to the block-Jacobi fit's merit and
//! estimates, and the result names the metric it ran under.

use mantra_data::{compile_events, load_event_document};
use mantra_fit::joint_simultaneous::{
    fit_joint_simultaneous_experimental, EtaInitialization, JointSimultaneousConfig,
    JointStepControl, LogDetCurvature, PerSubjectSafeguard, SimultaneousMerit, TrustRegionMetric,
};
use mantra_fit::FitConfig;
use mantra_model::{load_model_package, RuntimePolicy};

fn config(trust_region_metric: TrustRegionMetric) -> JointSimultaneousConfig {
    JointSimultaneousConfig {
        fit: FitConfig {
            max_iterations: 300,
            gradient_tolerance: 1e-6,
            ..FitConfig::default()
        },
        merit: SimultaneousMerit::LaplaceAtCurrentEta,
        eta_initialization: EtaInitialization::ConditionalModes,
        logdet_curvature: LogDetCurvature::Secant,
        step_control: JointStepControl::TrustRegion,
        trust_region_metric,
        per_subject_safeguard: PerSubjectSafeguard::Disabled,
    }
}

#[test]
fn the_schur_corrected_metric_reaches_the_block_jacobi_fixed_point() {
    let plan = load_model_package(include_bytes!(
        "../../../validation/basic/fixtures/simple_initial.model.json"
    ))
    .unwrap()
    .package
    .compile()
    .unwrap();
    let population = compile_events(
        &load_event_document(include_bytes!(
            "../../../validation/basic/fixtures/simple_population.events.json"
        ))
        .unwrap()
        .document
        .records,
    )
    .unwrap();
    let policy = RuntimePolicy::default();
    let fit = |metric| {
        fit_joint_simultaneous_experimental(&plan, &population, &policy, &config(metric)).unwrap()
    };
    let block_jacobi = fit(TrustRegionMetric::BlockJacobi);
    let schur = fit(TrustRegionMetric::SchurCorrected);
    assert!(block_jacobi.converged, "{}", block_jacobi.optimizer);
    assert!(schur.converged, "{}", schur.optimizer);
    assert!(
        schur
            .optimizer
            .contains("trust_region_metric=schur_corrected"),
        "{}",
        schur.optimizer
    );
    assert!(
        block_jacobi
            .optimizer
            .contains("trust_region_metric=block_jacobi"),
        "{}",
        block_jacobi.optimizer
    );
    assert!(
        (schur.merit_value - block_jacobi.merit_value).abs()
            <= 1e-7 * block_jacobi.merit_value.abs().max(1.0),
        "merit {} under the Schur metric vs {} under block Jacobi",
        schur.merit_value,
        block_jacobi.merit_value
    );
    for (a, b) in schur
        .model
        .parameters
        .iter()
        .zip(&block_jacobi.model.parameters)
    {
        assert_eq!(a.id, b.id);
        assert!(
            (a.value - b.value).abs() <= 1e-3 * b.value.abs().max(1e-2),
            "{}: {} vs {}",
            a.id.0,
            a.value,
            b.value
        );
    }
    // The metrics differ, so the two runs took different paths to that point: a run that
    // ignored the request would repeat the block-Jacobi iterations exactly.
    let merits = |result: &mantra_fit::joint_simultaneous::JointSimultaneousResult| {
        result
            .iterations
            .iter()
            .map(|it| it.objective)
            .collect::<Vec<_>>()
    };
    assert_ne!(merits(&schur), merits(&block_jacobi));
}

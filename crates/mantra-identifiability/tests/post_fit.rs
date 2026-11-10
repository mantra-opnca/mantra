//! Stage 3 (issue #61): the #46 parent/metabolite fit is the first post-fit regression. The fit
//! reported convergence, yet its fitted-point geometry has null combinations, two estimates that
//! ran to a boundary along them, and an endpoint attribution that explains why.
//!
//! The fitted point is frozen (`tests/fixtures/parent_metabolite_fitted.model.json`: the starting
//! package with the fit's model, from `validation/multi_endpoint/reports/fit.json` at issue #324),
//! since `just validation` refits and rewrites that report.

mod support;

use mantra_data::{compile_event_document, load_event_document};
use mantra_fit::uncertainty::compile_with_held;
use mantra_identifiability::*;
use mantra_model::{ExecutableModelPlan, ModelPackage, RuntimePolicy};

const MODEL: &str = include_str!(
    "../../../validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint_initial.model.json"
);
const EVENTS: &str = include_str!(
    "../../../validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.population.events.json"
);
const FITTED: &str = include_str!("fixtures/parent_metabolite_fitted.model.json");

struct Case {
    package: ModelPackage,
    population: mantra_data::SegmentedPopulation,
    start: ExecutableModelPlan,
    fitted: ExecutableModelPlan,
}

fn case() -> Case {
    let package: ModelPackage = serde_json::from_str(MODEL).unwrap();
    let loaded = load_event_document(EVENTS.as_bytes()).unwrap();
    let population = compile_event_document(&loaded.document).unwrap();
    let fitted: ModelPackage = serde_json::from_str(FITTED).unwrap();
    // The fitted model is the starting one with its estimates moved, nothing else.
    let mut moved = fitted.clone();
    moved.scientific_model.parameters = package.scientific_model.parameters.clone();
    moved.scientific_model.random_effects = package.scientific_model.random_effects.clone();
    assert_eq!(
        moved.semantic_hash().unwrap(),
        package.semantic_hash().unwrap()
    );
    let fitted = compile_with_held(&fitted, None, &population).unwrap();
    let start = package.compile().unwrap();
    Case {
        package,
        population,
        start,
        fitted,
    }
}

fn post_fit_request(block: HessianBlock) -> IdentifiabilityRequest {
    IdentifiabilityRequest {
        marginal_approximation: Default::default(),
        schema_version: IDENTIFIABILITY_REQUEST_SCHEMA.into(),
        mode: AssessmentMode::PostFit,
        operator: OperatorSpec::LaplaceObservedHessian { block },
        thresholds: ThresholdSpec::default(),
        evaluation_points: Vec::new(),
        censoring: CensoringTreatment::TreatAsObservedDesignApproximation,
        loading_display_threshold: 0.05,
        time_windows: Vec::new(),
        robustness: RobustnessSpec::default(),
        deficient_membership_threshold: 0.5,
        post_fit: PostFitSpec::default(),
        ambiguity_probe: None,
    }
}

fn policy() -> RuntimePolicy {
    RuntimePolicy {
        capture_subject_failures: true,
        ..RuntimePolicy::default()
    }
}

fn lineage_fitted() -> Lineage {
    Lineage {
        model_hash: "m".into(),
        event_fingerprint: "e".into(),
        request_hash: "r".into(),
        fitted_model_hash: Some("fit".into()),
        engine_version: "test".into(),
    }
}

fn run(case: &Case, request: &IdentifiabilityRequest) -> IdentifiabilityReport {
    assess_post_fit(
        &case.fitted,
        &case.start,
        &case.population,
        request,
        &policy(),
        lineage_fitted(),
    )
    .unwrap()
}

fn terms(c: &Combination) -> Vec<&str> {
    c.terms.iter().map(|t| t.parameter.as_str()).collect()
}

#[test]
fn converged_fit_has_null_combinations_the_optimizer_exit_did_not_reveal() {
    let case = case();
    let report = run(&case, &post_fit_request(HessianBlock::FullTheta));
    assert_eq!(
        report.state,
        IdentifiabilityState::LocallyUnidentifiableUnderDesign
    );
    let operator = &report.operator;
    assert_eq!(
        operator.kind,
        mantra_information::InformationKind::PopulationLaplaceNllObservedHessian
    );
    assert!(!operator.positive_semidefinite_by_construction);
    let spectrum = report.points[0].spectrum.as_ref().unwrap();
    assert_eq!(spectrum.eigenvalues.len(), operator.parameters.len());
    assert!(spectrum.null_dimension >= 4, "{:?}", spectrum.eigenvalues);

    let combos = &report.points[0].null_combinations;
    assert!(
        combos.iter().any(|c| {
            let t = terms(c);
            t.contains(&"log_CL_MET") && t.contains(&"log_V_MET")
        }),
        "CL_MET/V_MET scale invariance missing: {combos:?}"
    );
    // the amount readout of the parent is invariant to a joint volume/clearance scaling
    assert!(
        combos.iter().any(|c| {
            let t = terms(c);
            t.contains(&"log_V_PARENT") && t.contains(&"log_CL_HEPATIC")
        }),
        "parent scale invariance missing: {combos:?}"
    );
    // CL_MET and V_MET are NOT individually unidentifiable: neither is an isolated null axis
    let membership = &report.points[0].membership;
    for name in ["log_CL_MET", "log_V_MET"] {
        let m = membership.iter().find(|m| m.parameter == name).unwrap();
        assert!(!m.isolated_null_coordinate, "{m:?}");
        assert!(m.null > 0.3 && m.null < 0.7, "{m:?}");
    }
    // the tissue volume the data barely see is an isolated null coordinate
    assert!(
        membership
            .iter()
            .find(|m| m.parameter == "log_V_TISSUE")
            .unwrap()
            .isolated_null_coordinate
    );
}

#[test]
fn boundary_runs_are_flagged_only_where_the_displacement_lies_in_the_deficient_subspace() {
    let case = case();
    let report = run(&case, &post_fit_request(HessianBlock::FullTheta));
    let post = report.post_fit.as_ref().unwrap();
    let find = |name: &str| {
        post.displacement
            .iter()
            .find(|d| d.coordinate == name)
            .unwrap()
    };
    for name in ["log_Q_TISSUE", "log_V_TISSUE"] {
        let d = find(name);
        assert!(
            d.boundary_running,
            "{name} should have run to a boundary: {d:?}"
        );
        assert!(
            d.flag.as_ref().unwrap().contains("consistent with"),
            "{d:?}"
        );
    }
    assert!(post.displacement_alignment.unwrap() > 0.9);
    // coordinates that did not run are never flagged
    for d in post.displacement.iter().filter(|d| !d.boundary_running) {
        assert!(d.flag.is_none(), "{d:?}");
    }

    // with an unreachable alignment threshold the same runs are reported as bound contact alone
    let mut strict = post_fit_request(HessianBlock::FullTheta);
    strict.post_fit.displacement_alignment_threshold = 1.0;
    let report = run(&case, &strict);
    let post = report.post_fit.as_ref().unwrap();
    let d = post
        .displacement
        .iter()
        .find(|d| d.coordinate == "log_V_TISSUE")
        .unwrap();
    assert!(d
        .flag
        .as_ref()
        .unwrap()
        .contains("does not show non-identifiability"));
}

#[test]
fn both_endpoints_are_numerically_zero_on_the_null_subspace() {
    let case = case();
    let report = run(&case, &post_fit_request(HessianBlock::FullTheta));
    let post = report.post_fit.as_ref().unwrap();
    let null = post
        .endpoint_attribution
        .iter()
        .find(|c| c.class == DirectionClass::Null)
        .expect("a null attribution");
    let endpoints: Vec<_> = null
        .by_endpoint
        .iter()
        .filter(|r| r.key.starts_with("DV_"))
        .collect();
    assert_eq!(endpoints.len(), 2);
    for row in endpoints {
        assert!(row.projected_information.abs() < 1e-6, "{row:?}");
    }
    assert!(post
        .attribution_note
        .contains("no additive per-record decomposition"));
}

#[test]
#[allow(clippy::needless_range_loop)]
fn the_parent_endpoint_has_exactly_zero_information_on_the_metabolite_only_parameters() {
    // The expected information of the parent's own records, in the fitted chart, has zero rows
    // and columns for the metabolite-only coordinates (CL_MET, V_MET: K_MET also removes parent, so it is not one), by structure rather than by tolerance.
    let case = case();
    let decomposition = mantra_information::information_decomposition(
        mantra_information::InformationKind::IndividualExpectedFimAtEtaZero,
        &case.fitted,
        &case.population,
        &policy(),
        1e-6,
    )
    .unwrap();
    let parameters = &decomposition.information.parameters;
    let metabolite_only: Vec<usize> = ["log_CL_MET", "log_V_MET"]
        .iter()
        .map(|n| parameters.iter().position(|p| p == n).unwrap())
        .collect();
    let n = parameters.len();
    let mut parent = vec![vec![0.0; n]; n];
    let mut metabolite_total = 0.0;
    for record in &decomposition.records {
        match record.endpoint.as_deref() {
            Some("DV_Parent") => {
                for i in 0..n {
                    for j in 0..n {
                        parent[i][j] += record.values[i][j];
                    }
                }
            }
            Some("DV_Metabolite") => {
                metabolite_total += record.values[metabolite_only[0]][metabolite_only[0]]
            }
            _ => {}
        }
    }
    for &i in &metabolite_only {
        for j in 0..n {
            assert_eq!(
                parent[i][j], 0.0,
                "parent information on {} x {}",
                parameters[i], parameters[j]
            );
        }
    }
    assert!(
        metabolite_total > 0.0,
        "the metabolite endpoint does inform K_MET"
    );
}

#[test]
fn pre_fit_and_fitted_point_expected_designs_are_both_reported_without_requiring_agreement() {
    let case = case();
    let report = run(&case, &post_fit_request(HessianBlock::FullTheta));
    let post = report.post_fit.as_ref().unwrap();
    let start = post.expected_design_at_start.as_ref().unwrap();
    let fitted = post.expected_design_at_fitted.as_ref().unwrap();
    assert_eq!(start.numerical_rank, Some(10), "{start:?}");
    // at the boundary-running fitted values the expected design loses further rank
    assert!(fitted.numerical_rank.unwrap() < start.numerical_rank.unwrap());
    assert!(post.comparison_note.contains("need not agree"));
}

#[test]
fn directional_probe_is_a_labelled_slice_with_every_step_reported() {
    let case = case();
    let mut request = post_fit_request(HessianBlock::FullTheta);
    request.post_fit.directional_probe = Some(DirectionalProbeSpec {
        directions: 2,
        steps: vec![-1.0, 1.0],
    });
    let report = run(&case, &request);
    let post = report.post_fit.as_ref().unwrap();
    assert!(!post.directional_probes.is_empty());
    for probe in &post.directional_probes {
        assert_eq!(probe.points.len(), 2);
        let norm: f64 = probe
            .fixed_effect_direction
            .iter()
            .map(|l| l.loading * l.loading)
            .sum();
        assert!(
            norm > 0.99 && norm < 1.0 + 1e-9,
            "unit direction, got {norm}"
        );
    }
    assert!(post.limitations.iter().any(|l| l.contains("slice")));
}

#[test]
fn the_fitted_operator_is_never_called_the_marginal_fixed_effect_information() {
    let case = case();
    let report = run(&case, &post_fit_request(HessianBlock::FixedEffectBlock));
    assert!(report.operator.expectation.contains("not the marginal"));
    assert_eq!(
        report.operator.parameters.len(),
        case.fitted.free_fixed_parameter_ids().len()
    );
}

#[test]
fn a_starting_point_that_is_not_a_minimum_is_not_classified_as_if_it_were_one() {
    // The package's own starting values, evaluated as if fitted: the objective gradient there is
    // large, so the observed Hessian has negative curvature or the evaluation fails outright.
    // Either way the result must not be a clean classification, and failures stay counted.
    let case = case();
    let request = post_fit_request(HessianBlock::FullTheta);
    let report = assess(
        &case.start,
        &case.population,
        &request,
        &policy(),
        lineage_fitted(),
    )
    .unwrap();
    let point = &report.points[0];
    assert_eq!(report.state, IdentifiabilityState::Indeterminate);
    assert!(point
        .diagnostics
        .iter()
        .any(|d| d.code == "negative_curvature_direction"));
    // the negative directions are left unclassified rather than rounded into the null subspace
    let spectrum = point.spectrum.as_ref().unwrap();
    assert!(spectrum.indeterminate_dimension >= 1);
    let _ = &case.package;
}

#[test]
fn an_epsilon_shrinkage_that_was_not_computed_round_trips_through_json() {
    let not_computed = EpsilonShrinkage {
        sd_shrinkage_fraction: f64::NAN,
        sd_shrinkage_percent: f64::NAN,
        sd_iwres: f64::NAN,
        sd_npde: None,
        observation_count: 0,
        by_endpoint: Vec::new(),
    };
    let json = serde_json::to_string(&not_computed).unwrap();
    assert!(json.contains("\"sd_iwres\":null"), "{json}");
    let back: EpsilonShrinkage = serde_json::from_str(&json).unwrap();
    assert!(back.sd_shrinkage_fraction.is_nan() && back.sd_iwres.is_nan());
    assert_eq!(back.observation_count, 0);
    let computed: EpsilonShrinkage = serde_json::from_str(
        r#"{"sd_shrinkage_fraction": 0.1, "sd_shrinkage_percent": 10.0, "sd_iwres": 0.9,
            "sd_npde": null, "observation_count": 4}"#,
    )
    .unwrap();
    assert_eq!(computed.sd_iwres, 0.9);
}
use super::whitening::compute_cwres_vector;
use super::*;
use crate::evaluate_population;
use mantra_data::{compile_events, CanonicalEventDocument};
use mantra_model::{ExecutableModelPlan, ModelPackage, RuntimePolicy};
use mantra_types::math;

#[test]
fn standard_normal_quantile_matches_known_values() {
    assert!((standard_normal_quantile(0.5) - 0.0).abs() < 1e-10);
    assert!((standard_normal_quantile(0.8413447460685429) - 1.0).abs() < 1e-5);
    assert!((standard_normal_quantile(0.9772498680518208) - 2.0).abs() < 1e-5);
    assert!((standard_normal_quantile(0.15865525393145705) - (-1.0)).abs() < 1e-5);
    assert!((standard_normal_quantile(0.022750131948179195) - (-2.0)).abs() < 1e-5);
}

#[test]
fn standard_normal_quantile_is_symmetric() {
    for p in [0.001, 0.01, 0.05, 0.1, 0.25, 0.4, 0.49] {
        let q_low = standard_normal_quantile(p);
        let q_high = standard_normal_quantile(1.0 - p);
        assert!(
            (q_low + q_high).abs() < 1e-9,
            "asymmetry at p={p}: {q_low} vs {q_high}"
        );
    }
}

#[test]
fn cwres_matches_independent_reference_eigendecomposition_oracle() {
    let y = vec![1.2, 3.4, 2.8, 1.5];
    let ipred = vec![1.1, 3.2, 2.9, 1.6];
    let sensitivities = vec![
        vec![0.5, -0.2],
        vec![1.2, 0.3],
        vec![0.8, 0.7],
        vec![0.3, 0.9],
    ];
    let eta_hat = vec![0.15, -0.08];
    let omega = vec![vec![0.09, 0.02], vec![0.02, 0.16]];
    let sigma_vars = vec![0.04, 0.09, 0.05, 0.03];

    let production_cwres =
        compute_cwres_vector(&y, &ipred, &sensitivities, &eta_hat, &omega, &sigma_vars).unwrap();

    let reference_cwres = mantra_reference::diagnostics::reference_cwres_via_eigendecomposition(
        &y,
        &ipred,
        &sensitivities,
        &eta_hat,
        &omega,
        &sigma_vars,
    )
    .unwrap();

    assert_eq!(production_cwres.len(), reference_cwres.len());
    // Both production (Cholesky) and reference (Jacobi Eigendecomposition) decorrelate V,
    // so their squared norm (Mahalanobis distance) r^T V^{-1} r matches exactly.
    let prod_norm_sq: f64 = production_cwres.iter().map(|w| w * w).sum();
    let ref_norm_sq: f64 = reference_cwres.iter().map(|w| w * w).sum();
    assert!(
        (prod_norm_sq - ref_norm_sq).abs() < 1e-8,
        "Mahalanobis norm mismatch: {prod_norm_sq} vs {ref_norm_sq}"
    );
}

/// Issue #277: CWRES used to add an absolute `1e-12` to every diagonal of `V`. In molar-scale
/// units (observations of order 1e-9, variances of order 1e-18) that ridge was a million times
/// `V`, and every CWRES came out near zero. CWRES is dimensionless, so rescaling the data must
/// not change it; the reference oracle factors `V` by a different algorithm on the raw scale.
#[test]
fn cwres_does_not_depend_on_the_units_of_the_data() {
    let y = vec![1.2, 3.4, 2.8, 1.5];
    let ipred = vec![1.1, 3.2, 2.9, 1.6];
    let sensitivities = vec![
        vec![0.5, -0.2],
        vec![1.2, 0.3],
        vec![0.8, 0.7],
        vec![0.3, 0.9],
    ];
    let eta_hat = vec![0.15, -0.08];
    let omega = vec![vec![0.09, 0.02], vec![0.02, 0.16]];
    let sigma_vars = vec![0.04, 0.09, 0.05, 0.03];
    let unit_scale =
        compute_cwres_vector(&y, &ipred, &sensitivities, &eta_hat, &omega, &sigma_vars).unwrap();

    for unit in [1e-9, 1e6] {
        let scale = |values: &[f64]| values.iter().map(|x| x * unit).collect::<Vec<f64>>();
        let (y, ipred) = (scale(&y), scale(&ipred));
        let sensitivities: Vec<Vec<f64>> = sensitivities.iter().map(|row| scale(row)).collect();
        let sigma_vars: Vec<f64> = sigma_vars.iter().map(|v| v * unit * unit).collect();
        let rescaled =
            compute_cwres_vector(&y, &ipred, &sensitivities, &eta_hat, &omega, &sigma_vars)
                .unwrap();
        for (value, expected) in rescaled.iter().zip(&unit_scale) {
            assert!(
                (value - expected).abs() < 1e-10,
                "unit {unit:e}: CWRES {value} vs {expected}"
            );
        }
        let reference = mantra_reference::diagnostics::reference_cwres_via_eigendecomposition(
            &y,
            &ipred,
            &sensitivities,
            &eta_hat,
            &omega,
            &sigma_vars,
        )
        .unwrap();
        let production_norm: f64 = rescaled.iter().map(|w| w * w).sum();
        let reference_norm: f64 = reference.iter().map(|w| w * w).sum();
        assert!(
            (production_norm - reference_norm).abs() < 1e-9,
            "unit {unit:e}: Mahalanobis {production_norm} vs {reference_norm}"
        );
    }
}

/// A subject with a hundred observations: a 100x100 `V` for the production Cholesky and for
/// the oracle's Jacobi eigendecomposition (issue #275: the oracle used to stop after 100
/// rotations, which is wrong from about ten observations). Three random effects, a smooth
/// sensitivity profile and a combined residual error, in two unit systems.
#[test]
fn cwres_of_a_hundred_observations_matches_the_reference_oracle() {
    let n = 100;
    let time = |i: usize| 0.25 * (i + 1) as f64;
    let ipred: Vec<f64> = (0..n)
        .map(|i| 8.0 * (math::exp(-0.11 * time(i)) - math::exp(-1.3 * time(i))))
        .collect();
    let sensitivities: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            let t = time(i);
            vec![
                -0.9 * t * math::exp(-0.11 * t),
                -ipred[i],
                6.0 * t * math::exp(-1.3 * t),
            ]
        })
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            ipred[i] * (1.0 + 0.07 * math::sin(1.7 * i as f64)) + 0.03 * math::cos(0.9 * i as f64)
        })
        .collect();
    let eta_hat = vec![0.12, -0.2, 0.31];
    let omega = vec![
        vec![0.09, 0.02, 0.0],
        vec![0.02, 0.16, 0.01],
        vec![0.0, 0.01, 0.25],
    ];
    let sigma_vars: Vec<f64> = ipred
        .iter()
        .map(|f| 0.05_f64.powi(2) + (0.1 * f).powi(2))
        .collect();

    let mut by_unit = Vec::new();
    for unit in [1.0, 1e-9] {
        let scale = |values: &[f64]| values.iter().map(|x| x * unit).collect::<Vec<f64>>();
        let (y, ipred) = (scale(&y), scale(&ipred));
        let sensitivities: Vec<Vec<f64>> = sensitivities.iter().map(|row| scale(row)).collect();
        let sigma_vars: Vec<f64> = sigma_vars.iter().map(|v| v * unit * unit).collect();
        let production =
            compute_cwres_vector(&y, &ipred, &sensitivities, &eta_hat, &omega, &sigma_vars)
                .unwrap();
        let reference = mantra_reference::diagnostics::reference_cwres_via_eigendecomposition(
            &y,
            &ipred,
            &sensitivities,
            &eta_hat,
            &omega,
            &sigma_vars,
        )
        .unwrap();
        assert_eq!(production.len(), n);
        let production_norm: f64 = production.iter().map(|w| w * w).sum();
        let reference_norm: f64 = reference.iter().map(|w| w * w).sum();
        assert!(
            (production_norm / reference_norm - 1.0).abs() < 1e-10,
            "unit {unit:e}: Mahalanobis {production_norm} vs {reference_norm}"
        );
        by_unit.push(production);
    }
    for (a, b) in by_unit[0].iter().zip(&by_unit[1]) {
        assert!((a - b).abs() < 1e-9, "CWRES {a} vs {b} after rescaling");
    }
}

/// Issue #277: a `V` that is not positive definite used to become a number on both sides (a
/// ridge in production, a clamped eigenvalue in the oracle), so the two agreed by sharing the
/// fudge. Here three observations share one random effect and the residual variance is
/// negligible against it, so `V` has rank one to working precision.
#[test]
fn cwres_of_a_singular_v_is_an_error_in_production_and_in_the_oracle() {
    let y = vec![1.0, 2.1, 2.9];
    let ipred = vec![1.0, 2.0, 3.0];
    let sensitivities = vec![vec![1.0], vec![2.0], vec![3.0]];
    let eta_hat = vec![0.1];
    let omega = vec![vec![1.0]];
    let sigma_vars = vec![1e-20; 3];

    let error = compute_cwres_vector(&y, &ipred, &sensitivities, &eta_hat, &omega, &sigma_vars)
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("V = J Omega J^T + Sigma is not positive definite to working precision"),
        "{error}"
    );
    let reference = mantra_reference::diagnostics::reference_cwres_via_eigendecomposition(
        &y,
        &ipred,
        &sensitivities,
        &eta_hat,
        &omega,
        &sigma_vars,
    )
    .unwrap_err();
    assert!(reference.contains("not positive definite"), "{reference}");

    let zero_variance = compute_cwres_vector(
        &y,
        &ipred,
        &[vec![0.0], vec![2.0], vec![3.0]],
        &eta_hat,
        &omega,
        &[0.0, 1.0, 1.0],
    )
    .unwrap_err();
    assert!(zero_variance
        .to_string()
        .contains("variance 0e0 at observation 0"));
}

/// Issue #277 at the report: with a residual error negligible against the between-subject
/// variability, five observations driven by three random effects have a `V` of rank three, and
/// two NPDE replicates cannot span five observations. Neither residual may be a number; both
/// are `None` on every affected record and counted, with the reason, in the report.
#[test]
fn a_singular_covariance_makes_cwres_and_npde_unavailable_with_a_reason() {
    let model_bytes = include_bytes!("../../../../fixtures/one_compartment_oral.model.json");
    let events_bytes = include_bytes!("../../../../fixtures/one_compartment_oral.events.json");
    let package: ModelPackage = serde_json::from_slice(model_bytes).unwrap();
    let model = package.clone().compile().unwrap();
    let events: CanonicalEventDocument = serde_json::from_slice(events_bytes).unwrap();
    let population = compile_events(&events.records).unwrap();
    let policy = RuntimePolicy::default();
    let eval = evaluate_population(&model, &population, &policy).unwrap();

    // The same model with both residual scales collapsed; the conditional modes are the ones
    // above, which is all the residual computation needs from the evaluation.
    let mut collapsed = package;
    for parameter in &mut collapsed.scientific_model.parameters {
        if parameter.id.0.starts_with("SIGMA") {
            parameter.value = 1e-9;
        }
    }
    let collapsed = collapsed.compile().unwrap();
    let config = DiagnosticsConfig {
        npde_replicates: 2,
        npde_seed: Some(20260901),
        enable_shash: None,
    };
    let diag = compute_population_diagnostics(
        &collapsed,
        &population,
        "test_model_hash",
        &policy,
        &eval,
        &config,
    )
    .unwrap();

    let observed: Vec<&ResidualRecord> = diag
        .residuals
        .iter()
        .filter(|r| r.record_state == PredictionRecordState::Observed && r.observation.is_some())
        .collect();
    assert_eq!(observed.len(), 10);
    for record in &observed {
        assert_eq!(record.cwres, None, "{record:?}");
        assert_eq!(record.npde, None, "{record:?}");
        assert_eq!(record.pde, None, "{record:?}");
        // The per-record residuals do not need the joint covariance and are still reported.
        assert!(record.iwres.is_some() && record.wres.is_some());
    }
    let unavailable = |name: &str| {
        diag.unavailable_residuals
            .iter()
            .find(|entry| entry.residual == name)
            .unwrap_or_else(|| panic!("no {name} entry in {:?}", diag.unavailable_residuals))
    };
    let cwres = unavailable("cwres");
    assert_eq!(cwres.affected_records, 10);
    assert!(
        cwres
            .reason
            .contains("V = J Omega J^T + Sigma is not positive definite to working precision"),
        "{}",
        cwres.reason
    );
    let npde = unavailable("npde");
    assert_eq!(npde.affected_records, 10);
    assert!(
        npde.reason.contains("has rank at most 1 from 2 replicates"),
        "{}",
        npde.reason
    );
}

/// Issue #218: `evaluate_all_individual_parameters` never read `series_backed_covariates`, so
/// `compute_population_diagnostics` failed with "unresolved fixed parameter or covariate WT"
/// on any model with a series-backed covariate — regardless of imputation kind. Fails under a
/// reversion that drops the `initial_series_covariate_state` re-bind before that call.
#[test]
fn diagnostics_resolves_a_series_backed_covariates_individual_parameter() {
    let model_bytes = include_bytes!(
        "../../../../validation/covariates_time_varying/fixtures/initial_covariate_step_backward.model.json"
    );
    let events_bytes = include_bytes!(
        "../../../../validation/covariates_time_varying/fixtures/population_stage3.events.json"
    );

    let package: ModelPackage = serde_json::from_slice(model_bytes).unwrap();
    let model = package.compile().unwrap();
    let events: CanonicalEventDocument = serde_json::from_slice(events_bytes).unwrap();
    let population = mantra_data::compile_event_document(&events).unwrap();
    let model =
        crate::covariates::bind_series_backed_covariates(model, &population.declarations).unwrap();
    assert!(!model.series_backed_covariates.is_empty());
    let policy = RuntimePolicy::default();

    let eval = evaluate_population(&model, &population, &policy).unwrap();
    let config = DiagnosticsConfig {
        npde_replicates: 50,
        npde_seed: Some(20260901),
        enable_shash: None,
    };

    let diag = compute_population_diagnostics(
        &model,
        &population,
        "test_model_hash",
        &policy,
        &eval,
        &config,
    )
    .unwrap();

    assert_eq!(diag.subjects.len(), population.subjects.len());
    for subject in &diag.subjects {
        let cl_i = subject
            .individual_parameters
            .iter()
            .find(|p| p.name == "CL_i")
            .expect("CL_i reported for every subject");
        assert!(cl_i.value.is_finite() && cl_i.value > 0.0);
    }
}

#[test]
fn diagnostics_computes_all_metrics_on_oral_fixture() {
    let model_bytes = include_bytes!("../../../../fixtures/one_compartment_oral.model.json");
    let events_bytes = include_bytes!("../../../../fixtures/one_compartment_oral.events.json");

    let package: ModelPackage = serde_json::from_slice(model_bytes).unwrap();
    let model = package.compile().unwrap();
    let events: CanonicalEventDocument = serde_json::from_slice(events_bytes).unwrap();
    let population = compile_events(&events.records).unwrap();
    let policy = RuntimePolicy::default();

    let eval = evaluate_population(&model, &population, &policy).unwrap();
    let config = DiagnosticsConfig {
        npde_replicates: 50,
        npde_seed: Some(20260901),
        enable_shash: None,
    };

    let diag = compute_population_diagnostics(
        &model,
        &population,
        "test_model_hash",
        &policy,
        &eval,
        &config,
    )
    .unwrap();

    assert_eq!(diag.schema_version, DIAGNOSTICS_REPORT_SCHEMA);
    assert_eq!(diag.subjects.len(), population.subjects.len());
    assert!(!diag.residuals.is_empty());
    assert_eq!(diag.eta_shrinkage.len(), model.eta_dimension());
    assert_eq!(diag.variability.len(), model.eta_dimension());

    for eta_sh in &diag.eta_shrinkage {
        assert!((0.0..=100.0).contains(&eta_sh.sd_shrinkage_percent));
        assert!((0.0..=100.0).contains(&eta_sh.var_shrinkage_percent));
        assert!(eta_sh.population_sd > 0.0);
        // Automatic SHASH is not active because N=2 < 10
        assert!(eta_sh.sample_skewness.is_none());
        assert!(eta_sh.shash_epsilon.is_none());
    }

    for var in &diag.variability {
        assert!(var.intrinsic_riemannian_dispersion > 0.0);
        assert!(var.conventional_integration_cv_percent > 0.0);
        assert!(var.conventional_delta_cv_percent > 0.0);
    }

    assert!(diag.epsilon_shrinkage.observation_count > 0);
    assert!(diag.epsilon_shrinkage.sd_iwres > 0.0);

    for sub in &diag.subjects {
        assert_eq!(sub.eta.len(), model.eta_dimension());
        assert_eq!(sub.eta_standard_errors.len(), model.eta_dimension());
        assert!(sub.information_distance.unwrap() >= 0.0);
        if let Some(lev) = sub.mean_leverage {
            assert!((0.0..=1.0).contains(&lev));
        }
        assert!(!sub.individual_parameters.is_empty());
    }

    for res in &diag.residuals {
        if res.record_state == PredictionRecordState::Observed && res.observation.is_some() {
            assert!(res.pred.is_some());
            assert!(res.ipred.is_some());
            assert!(res.res.is_some());
            assert!(res.ires.is_some());
            assert!(res.wres.is_some());
            assert!(res.iwres.is_some());
            assert!(res.cwres.is_some());
            assert!(res.npde.is_some());
            assert!(res.pde.is_some());
            assert!(res.geometric_leverage.is_some());
        }
    }
}

/// One-compartment IV-bolus model with a `CL_IOV` `iov_lumped` declaration (issue #183 round
/// 3, RQ-d): three occasion groups tied to `CL_i`, independent `ETA_V`, mirroring `mantra-
/// engine`'s own `iov_lumped::tests::test_model`/`mantra-information`'s `iov_lumped_model`
/// shape.
fn iov_lumped_diagnostics_model() -> ExecutableModelPlan {
    use mantra_model::{
        AdministrationRoute, Endpoint, Expression, IndividualParameter, IovLumpedDeclaration,
        ObservationLikelihood, OccasionRule, OccasionSharing, OccasionTrigger, ParameterDomain,
        ParameterRole, PopulationParameter, PreBoundaryPolicy, PredictionSource, RandomEffectBlock,
        ScientificModel, SemanticId, StructuralComponent, Unit,
    };
    let fixed = |id: &str| Expression::Fixed {
        id: SemanticId(id.into()),
    };
    let random = |id: &str| Expression::RandomEffect {
        id: SemanticId(id.into()),
    };
    let model = ScientificModel {
        unit_definitions: None,
        parameter_relations: Vec::new(),
        model_events: Vec::new(),
        model_event_registers: Vec::new(),
        hidden_markov_chains: Vec::new(),
        networks: Vec::new(),
        spatial_fields: Vec::new(),
        iov_lumped: vec![IovLumpedDeclaration {
            id: SemanticId("CL_IOV".into()),
            parameter: SemanticId("CL_i".into()),
            rule: OccasionRule {
                trigger: OccasionTrigger::Dose {
                    every_nth: None,
                    administration_change: false,
                    tag_change: None,
                },
                sharing: OccasionSharing::Independent,
                before_first_boundary: PreBoundaryPolicy::OwnOccasion,
                missing_value: None,
            },
            max_groups: 3,
            group_etas: vec![
                SemanticId("ETA_CL_OCC1".into()),
                SemanticId("ETA_CL_OCC2".into()),
                SemanticId("ETA_CL_OCC3".into()),
            ],
        }],
        random_effect_transforms: Vec::new(),
        residual_effects: Vec::new(),
        bounded_variability: Vec::new(),
        frem: None,
        processed_values: Vec::new(),
        dose_values: None,
        population_mixture: None,
        gauss_hermite_cohort: None,
        covariates: Vec::new(),
        id: SemanticId("iov_lumped_diagnostics_test".into()),
        parameters: vec![
            PopulationParameter {
                id: SemanticId("CL".into()),
                value: 5.0,
                unit: Unit::new("L/h").unwrap(),
                domain: ParameterDomain::Positive,
                role: ParameterRole::Structural,
            },
            PopulationParameter {
                id: SemanticId("V".into()),
                value: 50.0,
                unit: Unit::new("L").unwrap(),
                domain: ParameterDomain::Positive,
                role: ParameterRole::Structural,
            },
            PopulationParameter {
                id: SemanticId("SIGMA_ADD".into()),
                value: 0.1,
                unit: Unit::new("mg/L").unwrap(),
                domain: ParameterDomain::Positive,
                role: ParameterRole::Residual,
            },
        ],
        random_effects: vec![RandomEffectBlock {
            id: SemanticId("OMEGA".into()),
            effects: vec![
                SemanticId("ETA_V".into()),
                SemanticId("ETA_CL_OCC1".into()),
                SemanticId("ETA_CL_OCC2".into()),
                SemanticId("ETA_CL_OCC3".into()),
            ],
            covariance: vec![
                vec![0.04, 0.00, 0.00, 0.00],
                vec![0.00, 0.05, 0.00, 0.00],
                vec![0.00, 0.00, 0.05, 0.00],
                vec![0.00, 0.00, 0.00, 0.05],
            ],
            level: Default::default(),
            same: Vec::new(),
            covariance_cholesky: None,
            structure: Some(mantra_model::CovarianceStructure::BlockDiagonal {
                blocks: ["ETA_V", "ETA_CL_OCC1", "ETA_CL_OCC2", "ETA_CL_OCC3"]
                    .map(|id| vec![SemanticId(id.into())])
                    .to_vec(),
            }),
        }],
        individual_parameters: vec![
            IndividualParameter {
                id: SemanticId("CL_i".into()),
                unit: Unit::new("L/h").unwrap(),
                expression: Expression::Multiply {
                    args: vec![
                        fixed("CL"),
                        Expression::Exp {
                            arg: Box::new(Expression::Add {
                                args: vec![
                                    random("ETA_CL_OCC1"),
                                    random("ETA_CL_OCC2"),
                                    random("ETA_CL_OCC3"),
                                ],
                            }),
                        },
                    ],
                },
            },
            IndividualParameter {
                id: SemanticId("V_i".into()),
                unit: Unit::new("L").unwrap(),
                expression: Expression::Multiply {
                    args: vec![
                        fixed("V"),
                        Expression::Exp {
                            arg: Box::new(random("ETA_V")),
                        },
                    ],
                },
            },
        ],
        components: vec![StructuralComponent::OneCompartmentLinear {
            initial_state: Default::default(),
            id: SemanticId("PK".into()),
            administration: Some(AdministrationRoute::IvBolus),
            routes: None,
            clearance: SemanticId("CL_i".into()),
            volume: SemanticId("V_i".into()),
            absorption_rate: None,
        }],
        endpoints: vec![Endpoint {
            unit: None,
            id: SemanticId("DV".into()),
            component: SemanticId("PK".into()),
            prediction: PredictionSource::CentralConcentration,
            likelihood: ObservationLikelihood::AdditiveNormal {
                sigma_add: SemanticId("SIGMA_ADD".into()),
            },
        }],
        interface: None,
    };
    model.compile().unwrap()
}

/// Ten subjects, each with only **two** dose-triggered occasions (never a third), so
/// `ETA_CL_OCC3` is never realized by any subject in the population — the case this round's
/// RQ-d light approach predicts should show *population*-level shrinkage near 100% (every
/// subject's conditional mode for that eta collapses to the same uninformed value, the prior
/// mean 0), unlike `ETA_CL_OCC1`/`ETA_CL_OCC2`, which real per-subject observation variation
/// informs differently for each subject.
fn iov_lumped_diagnostics_population() -> mantra_data::SegmentedPopulation {
    use mantra_data::{DoseAdministration, EventKind, EventRecord};
    use mantra_types::SubjectId;
    let mut records = Vec::new();
    let mut source_row = 0;
    for subject_index in 0..10 {
        let subject = SubjectId(format!("s{subject_index}"));
        let offset = 0.08 * (subject_index as f64 - 4.5);
        let dose = |time: f64, source_row: &mut usize| {
            let record = EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: subject.clone(),
                time,
                order: None,
                source_row: *source_row,
                event: EventKind::Dose {
                    administration: DoseAdministration::Iv,
                    amount: Some(100.0),
                    rate: None,
                    duration: None,
                    lag: None,
                    bioavailability: None,
                    tags: Default::default(),
                },
            };
            *source_row += 1;
            record
        };
        let observation = |time: f64, value: f64, source_row: &mut usize| {
            let record = EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: subject.clone(),
                time,
                order: None,
                source_row: *source_row,
                event: EventKind::Observation { value },
            };
            *source_row += 1;
            record
        };
        records.push(dose(0.0, &mut source_row));
        records.push(observation(5.0, 1.213 + offset, &mut source_row));
        records.push(dose(10.0, &mut source_row));
        records.push(observation(15.0, 0.736 - offset, &mut source_row));
    }
    compile_events(&records).unwrap()
}

/// Issue #183 round 3, RQ-d (light approach): `compute_population_diagnostics` now reaches an
/// `iov_lumped` model instead of rejecting it outright, and its ordinary eta-shrinkage math —
/// no new provenance/marginalization concept — correctly reports a never-realized occasion
/// group's high population-level shrinkage, exactly as any other structurally-uninformed eta
/// would. `iov_lumped_groups` cross-references which eta names belong to the one declaration.
#[test]
fn compute_population_diagnostics_reaches_an_iov_lumped_model_with_grouped_reporting() {
    let model = iov_lumped_diagnostics_model();
    let population = iov_lumped_diagnostics_population();
    let policy = RuntimePolicy::default();

    let eval = evaluate_population(&model, &population, &policy).unwrap();
    let config = DiagnosticsConfig::default();
    let diag = compute_population_diagnostics(
        &model,
        &population,
        "iov_lumped_diagnostics_hash",
        &policy,
        &eval,
        &config,
    )
    .unwrap();

    assert_eq!(diag.iov_lumped_groups.len(), 1);
    let group = &diag.iov_lumped_groups[0];
    assert_eq!(group.declaration, "CL_IOV");
    assert_eq!(group.parameter, "CL_i");
    assert_eq!(group.max_groups, 3);
    assert_eq!(
        group.group_eta_names,
        vec!["ETA_CL_OCC1", "ETA_CL_OCC2", "ETA_CL_OCC3"]
    );

    let shrinkage = |name: &str| {
        diag.eta_shrinkage
            .iter()
            .find(|s| s.name == name)
            .unwrap_or_else(|| panic!("no eta_shrinkage entry for {name}"))
    };
    let occ1 = shrinkage("ETA_CL_OCC1");
    let occ3 = shrinkage("ETA_CL_OCC3");
    assert!(
        occ3.var_shrinkage_percent > 90.0,
        "never-realized ETA_CL_OCC3 should show near-total population shrinkage, got {}",
        occ3.var_shrinkage_percent
    );
    assert!(
        occ3.empirical_mean.abs() < 1e-6,
        "never-realized ETA_CL_OCC3's EBEs should collapse exactly to the prior mean 0, got {}",
        occ3.empirical_mean
    );
    assert!(
        occ3.var_shrinkage_percent - occ1.var_shrinkage_percent > 20.0,
        "an occasion group real observations inform (OCC1) should shrink noticeably less than \
one no subject ever realizes (OCC3): OCC1={}, OCC3={}",
        occ1.var_shrinkage_percent,
        occ3.var_shrinkage_percent
    );

    for subject in &diag.subjects {
        assert_eq!(subject.eta.len(), model.eta_dimension());
    }
}

#[test]
fn test_custom_and_convenience_likelihood_expected_observation_diagnostics() {
    use mantra_data::load_event_document;
    use mantra_model::load_model_package;

    let model_bytes = include_bytes!(
        "../../../../validation/custom_likelihood/fixtures/one_compartment_poisson.model.json"
    );
    let model = load_model_package(model_bytes)
        .unwrap()
        .package
        .compile()
        .unwrap();

    let events_bytes = include_bytes!(
        "../../../../validation/custom_likelihood/fixtures/one_compartment_poisson.events.json"
    );
    let events = load_event_document(events_bytes).unwrap().document;
    let population = compile_events(&events.records).unwrap();
    let policy = RuntimePolicy::default();

    let eval = evaluate_population(&model, &population, &policy).unwrap();
    let config = DiagnosticsConfig::default();

    let diag = compute_population_diagnostics(
        &model,
        &population,
        "test_poisson_hash",
        &policy,
        &eval,
        &config,
    )
    .unwrap();

    assert_eq!(diag.residuals.len(), 6);
    for res in &diag.residuals {
        let obs = res.observation.expect("observation present");
        let pred = res.pred.expect("PRED present");
        let ipred = res.ipred.expect("IPRED present");

        // PRED and IPRED must be real continuous expected values, not integers
        assert!(pred > 0.0);
        assert!(ipred > 0.0);
        assert!(
            (pred - pred.round()).abs() > 1e-4,
            "PRED is a continuous expected count"
        );
        assert!(
            (ipred - ipred.round()).abs() > 1e-4,
            "IPRED is a continuous expected count"
        );

        // Residuals are exact differences against expected observations
        let expected_res = obs - pred;
        let expected_ires = obs - ipred;
        assert!((res.res.unwrap() - expected_res).abs() < 1e-12);
        assert!((res.ires.unwrap() - expected_ires).abs() < 1e-12);

        // Pearson weighted residuals match (obs - expected) / sqrt(variance)
        let pred_sd = model.primary_residual().variance(pred, None).sqrt();
        let ipred_sd = model.primary_residual().variance(ipred, None).sqrt();
        assert!((res.wres.unwrap() - expected_res / pred_sd).abs() < 1e-12);
        assert!((res.iwres.unwrap() - expected_ires / ipred_sd).abs() < 1e-12);
    }

    // Test Bernoulli Logit expected observation mechanics
    use mantra_model::{resolve_likelihood, ObservationLikelihood};
    use std::collections::BTreeMap;
    let bernoulli_spec = ObservationLikelihood::BernoulliLogit;
    let bernoulli_res = resolve_likelihood(&bernoulli_spec, &BTreeMap::new()).unwrap();
    let logit_val = 1.25_f64;
    let expected_p = 1.0 / (1.0 + math::exp(-logit_val));
    assert!((bernoulli_res.expected_observation(logit_val, None) - expected_p).abs() < 1e-12);
    assert!((0.0..=1.0).contains(&bernoulli_res.expected_observation(logit_val, None)));

    // Derivative d(p)/d(logit) = p * (1 - p)
    let expected_deriv = expected_p * (1.0 - expected_p);
    assert!(
        (bernoulli_res.expected_observation_derivative(logit_val, None) - expected_deriv).abs()
            < 1e-12
    );
    assert!((bernoulli_res.variance(logit_val, None) - expected_deriv).abs() < 1e-12);
}

#[test]
fn diagnostics_shash_threshold_and_flags() {
    let etas = [-1.2, -0.8, -0.4, 0.0, 0.3, 0.7, 1.1]; // N = 7
                                                       // Default (None): N = 7 < 10 => should not run
    let cfg_default = DiagnosticsConfig {
        npde_replicates: 0,
        npde_seed: None,
        enable_shash: None,
    };
    let should_run_default = cfg_default.enable_shash.unwrap_or(etas.len() >= 10);
    assert!(!should_run_default);

    // Opt-in (Some(true)): should run even though N = 7 < 10
    let cfg_opt_in = DiagnosticsConfig {
        npde_replicates: 0,
        npde_seed: None,
        enable_shash: Some(true),
    };
    let should_run_opt_in = cfg_opt_in.enable_shash.unwrap_or(etas.len() >= 10);
    assert!(should_run_opt_in);

    // Opt-out (Some(false)): should skip even if N = 15 >= 10
    let cfg_opt_out = DiagnosticsConfig {
        npde_replicates: 0,
        npde_seed: None,
        enable_shash: Some(false),
    };
    let should_run_opt_out = cfg_opt_out.enable_shash.unwrap_or(15 >= 10);
    assert!(!should_run_opt_out);
}

/// A replicate's rows are read by source row, since an event process beside an endpoint draws as many
/// rows as it has events; a record no row answers is an error and never another's value.
#[test]
fn a_replicates_rows_are_matched_by_source_row() {
    let (model, population) = oral();
    let subject = &population.subjects[0];
    let mut observed = super::residuals::ObservedRecords::default();
    observed.indices = vec![(0, 0), (1, 0)];
    observed.source_rows = vec![4, 7];
    observed.values = vec![0.3, -0.2];
    observed.discrete = vec![false, false];
    let row = |replicate: usize, source_row: usize, value: f64| crate::simulate::SimulatedRecord {
        replicate,
        subject: subject.subject.clone(),
        time: 0.0,
        source_row,
        endpoint: None,
        prediction: 0.0,
        simulated_observation: Some(value),
        record_state: crate::PredictionRecordState::Observed,
        lloq: None,
        uloq: None,
        hidden_state: None,
        cause: None,
        eta: Vec::new(),
        mixture_class: None,
        grid: false,
    };
    let draw = |replicate: usize| {
        let x = replicate as f64;
        (
            mantra_types::math::sin(1.7 * x),
            mantra_types::math::sin(2.3 * x + 0.4),
        )
    };
    let npde = |rows: &dyn Fn(usize) -> Vec<crate::simulate::SimulatedRecord>| {
        super::npde::subject_npde(&model, &subject.subject, &observed, 60, 1, |replicate| {
            Ok(rows(replicate))
        })
    };
    let in_place = npde(&|replicate| {
        let (a, b) = draw(replicate);
        vec![row(replicate, 4, a), row(replicate, 7, b)]
    })
    .unwrap();
    let shifted = npde(&|replicate| {
        let (a, b) = draw(replicate);
        let mut rows = vec![row(replicate, 2, 1e6); replicate % 3];
        rows.extend([row(replicate, 4, a), row(replicate, 7, b)]);
        rows
    })
    .unwrap();
    assert!(in_place.values.iter().all(|value| value.is_some()));
    assert_eq!(in_place.values, shifted.values);
    let missing = npde(&|replicate| vec![row(replicate, 4, 0.0)])
        .map(drop)
        .unwrap_err();
    assert!(missing.to_string().contains("source row 7"), "{missing}");
}

fn oral() -> (ExecutableModelPlan, mantra_data::SegmentedPopulation) {
    let package: ModelPackage = serde_json::from_slice(include_bytes!(
        "../../../../fixtures/one_compartment_oral.model.json"
    ))
    .unwrap();
    let document: CanonicalEventDocument = serde_json::from_slice(include_bytes!(
        "../../../../fixtures/one_compartment_oral.events.json"
    ))
    .unwrap();
    (
        package.compile().unwrap(),
        compile_events(&document.records).unwrap(),
    )
}

/// Issue #512: a failed subject is counted and named, and the others' sections are the ones a
/// population without it gives.
#[test]
fn a_failed_subject_is_counted_and_leaves_the_others_unchanged() {
    let (model, population) = oral();
    let policy = RuntimePolicy::default();
    let mut evaluation = evaluate_population(&model, &population, &policy).unwrap();
    let lost = evaluation.subjects.remove(0);
    evaluation.evaluated_subjects -= 1;
    evaluation.failed_subjects += 1;
    evaluation.failures.push(crate::SubjectFailure {
        subject: lost.subject.clone(),
        stage: crate::EvaluationStage::ConditionalModeSearch,
        error_kind: crate::SubjectErrorKind::NumericalDivergence,
        message: "no mode".into(),
        partial_state: None,
    });
    let config = DiagnosticsConfig {
        npde_replicates: 40,
        ..Default::default()
    };
    let report =
        compute_population_diagnostics(&model, &population, "h", &policy, &evaluation, &config)
            .unwrap();
    let failures = report.evaluation_failures.as_ref().unwrap();
    let total = population.subjects.len();
    assert_eq!(
        (
            failures.total_subjects,
            failures.evaluated_subjects,
            failures.failed_subjects
        ),
        (total, total - 1, 1)
    );
    assert_eq!(failures.subjects[0].subject, lost.subject);
    assert_eq!(failures.subjects[0].reason, "no mode");
    assert!(report.residuals.iter().all(|r| r.subject != lost.subject));

    let mut rest = population.clone();
    rest.subjects
        .retain(|subject| subject.subject != lost.subject);
    let alone = evaluate_population(&model, &rest, &policy).unwrap();
    let without =
        compute_population_diagnostics(&model, &rest, "h", &policy, &alone, &config).unwrap();
    assert!(without.evaluation_failures.is_none());
    assert_eq!(report.residuals, without.residuals);
    assert_eq!(report.subjects, without.subjects);

    // A subject neither evaluated nor failed is a mismatch, never a silent gap.
    evaluation.failures.clear();
    let error =
        compute_population_diagnostics(&model, &population, "h", &policy, &evaluation, &config)
            .unwrap_err()
            .to_string();
    assert!(
        error.contains("does not match evaluation subject count"),
        "{error}"
    );
}

/// Issue #512: one subject has a mean and no spread, so its shrinkage is no number, where it was
/// written as an SD of zero and a shrinkage of 100%.
#[test]
fn one_subject_has_no_shrinkage() {
    let (model, mut population) = oral();
    population.subjects.truncate(1);
    let policy = RuntimePolicy::default();
    let evaluation = evaluate_population(&model, &population, &policy).unwrap();
    let report = compute_population_diagnostics(
        &model,
        &population,
        "h",
        &policy,
        &evaluation,
        &DiagnosticsConfig::default(),
    )
    .unwrap();
    let eta = &report.eta_shrinkage[0];
    assert!(eta.empirical_mean.is_finite() && eta.sd_shrinkage_fraction.is_nan());
    let json = serde_json::to_value(&report).unwrap();
    assert!(json["eta_shrinkage"][0]["empirical_sd"].is_null());
    let back: PopulationDiagnostics = serde_json::from_value(json).unwrap();
    assert!(back.eta_shrinkage[0].empirical_sd.is_nan());
}

#[test]
fn a_section_is_named_as_it_is_written() {
    for section in [
        DiagnosticsSection::EtaShrinkage,
        DiagnosticsSection::EpsilonShrinkage,
        DiagnosticsSection::IndividualParameters,
        DiagnosticsSection::InformationDistance,
        DiagnosticsSection::GeometricLeverage,
        DiagnosticsSection::Residuals,
        DiagnosticsSection::Npde,
    ] {
        assert_eq!(serde_json::to_value(section).unwrap(), section.name());
    }
}

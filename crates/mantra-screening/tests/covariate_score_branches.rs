//! Issue #85: the covariate screen's request validation, null qualification, gate adjustments and
//! confirmation outcomes, each held to what the report must then say.
//!
//! - A request is refused by name before anything is evaluated.
//! - A null that is not a regular fitted point qualifies no candidate, and says why.
//! - Bonferroni multiplies every read p-value by the declared family; the robust gate reads the
//!   robust statistic's p-value.
//! - A confirmation fit that stops short, lands above the null, or fails is counted as such.
//! - The null's objective is named in the report, AGQ's node count included.

use mantra_authoring::EffectEntry;
use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::{fit_with_optimizer, FitConfig, FitResult, OptimizerKind};
use mantra_model::{
    load_model_package, AgqSpec, GridFactor, MarginalApproximation, ModelPackage, RuntimePolicy,
};
use mantra_screening::covariate_score::{
    default_information, screen_covariates, CandidateOutcome, CandidateSpec, ConfirmOutcome,
    ConfirmSelect, ConfirmSpec, CovariateScreeningReport, CovariateScreeningRequest, Evaluation,
    FormSpec, GateDecision, GateRule, GateStatistic, KnotSpec, Multiplicity, NullFit,
    COVARIATE_SCREENING_REQUEST_SCHEMA,
};
use mantra_screening::FitRequest;

const MODEL: &str = "validation/covariates/fixtures/initial_naive.model.json";
const EVENTS: &str = "validation/covariates/fixtures/population.events.json";

fn root(path: &str) -> String {
    format!("{}/../../{path}", env!("CARGO_MANIFEST_DIR"))
}

fn package() -> ModelPackage {
    load_model_package(&std::fs::read(root(MODEL)).unwrap())
        .unwrap()
        .package
}

fn population() -> SegmentedPopulation {
    let loaded = load_event_document(&std::fs::read(root(EVENTS)).unwrap()).unwrap();
    compile_event_document(&loaded.document).unwrap()
}

fn fit(package: &ModelPackage, population: &SegmentedPopulation, config: FitConfig) -> FitResult {
    let plan = mantra_fit::uncertainty::compile_with_held(package, None, population).unwrap();
    fit_with_optimizer(
        OptimizerKind::Rtr,
        &plan,
        population,
        &RuntimePolicy::default(),
        &config,
    )
    .unwrap()
}

fn null_fit(package: &ModelPackage, population: &SegmentedPopulation) -> FitResult {
    let fit = fit(
        package,
        population,
        FitConfig {
            max_iterations: 200,
            ..FitConfig::default()
        },
    );
    assert!(fit.converged);
    fit
}

fn fit_request(max_iterations: usize) -> FitRequest {
    FitRequest {
        max_iterations,
        fixed_effect_metric: Default::default(),
        latent_coordinates: Default::default(),
        stopping: Default::default(),
        conditional_hessian_flag_below: None,
        covariance_pivot_floor: None,
        saddle_audit: Default::default(),
    }
}

fn weight(forms: Vec<FormSpec>) -> CandidateSpec {
    CandidateSpec {
        individual_parameter: "CL_i".into(),
        covariate: "WT".into(),
        entry: EffectEntry::Multiplicative,
        chart: None,
        forms,
    }
}

fn request(candidates: Vec<CandidateSpec>) -> CovariateScreeningRequest {
    CovariateScreeningRequest {
        schema_version: COVARIATE_SCREENING_REQUEST_SCHEMA.into(),
        information: default_information(),
        evaluation: Evaluation::PerCandidate,
        gate: GateRule {
            statistic: GateStatistic::Information,
            alpha: 0.05,
            multiplicity: Multiplicity::Holm,
            reference: Default::default(),
        },
        candidates,
        confirm: None,
    }
}

fn linear() -> FormSpec {
    FormSpec::Linear {
        reference: Some(70.0),
    }
}

fn screen(
    package: &ModelPackage,
    null: &NullFit,
    population: &SegmentedPopulation,
    request: &CovariateScreeningRequest,
) -> CovariateScreeningReport {
    screen_covariates(
        package,
        null,
        population,
        &RuntimePolicy::default(),
        request,
    )
    .unwrap()
    .report
}

#[test]
fn a_request_is_refused_by_name_before_anything_is_evaluated() {
    let refused = |edit: &dyn Fn(&mut CovariateScreeningRequest)| {
        let mut request = request(vec![weight(vec![linear()])]);
        edit(&mut request);
        request.validate().unwrap_err().to_string()
    };
    assert!(request(vec![weight(vec![linear()])]).validate().is_ok());
    let message = refused(&|r| r.schema_version = "mantra.covariate-screening/v0".into());
    assert!(
        message.contains(
            "unsupported covariate screening request schema mantra.covariate-screening/v0"
        ),
        "{message}"
    );
    for alpha in [0.0, 1.0, f64::NAN] {
        let message = refused(&|r| r.gate.alpha = alpha);
        assert!(
            message.contains("the gate's alpha must lie in (0, 1)"),
            "{message}"
        );
    }
    let message = refused(&|r| {
        r.gate.reference = serde_json::from_value(serde_json::json!(
            {"kind": "weighted_chi_square", "bootstrap": {"draws": 0, "seed": 1}}
        ))
        .unwrap()
    });
    assert!(message.contains("at least one draw"), "{message}");
    let message = refused(&|r| r.candidates.clear());
    assert!(message.contains("declares no candidate"), "{message}");
    let message = refused(&|r| r.candidates[0].forms.clear());
    assert!(
        message.contains("the candidate WT on CL_i declares no form"),
        "{message}"
    );
    for quantiles in [vec![0.1, 0.9], vec![0.0, 0.5, 0.9], vec![0.1, 0.5, 0.5]] {
        let message = refused(&|r| {
            r.candidates[0].forms = vec![FormSpec::RestrictedCubicSpline {
                knots: KnotSpec::Quantiles {
                    quantiles: quantiles.clone(),
                },
                reference: None,
            }]
        });
        assert!(message.contains("spline knot quantiles"), "{message}");
    }
    let message = refused(&|r| {
        r.confirm = Some(ConfirmSpec {
            select: ConfirmSelect::Top { count: 0 },
            optimizer: OptimizerKind::Rtr,
            fit: fit_request(10),
        })
    });
    assert!(message.contains("a count of at least one"), "{message}");

    // The screen itself refuses the same request before it evaluates the null.
    let package = package();
    let population = population();
    let null = NullFit {
        model: package.scientific_model.clone(),
        objective: 0.0,
        converged: true,
        optimizer: "none".into(),
        held: None,
        conditional_hessian_audit: None,
        approximation: MarginalApproximation::LaplaceContinuous,
        population_prior: None,
        penalized: None,
        execution: None,
    };
    let mut bad = request(vec![]);
    bad.gate.alpha = 0.05;
    let error = screen_covariates(
        &package,
        &null,
        &population,
        &RuntimePolicy::default(),
        &bad,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("declares no candidate"), "{error}");
}

#[test]
fn a_null_that_is_not_a_regular_fitted_point_qualifies_no_candidate() {
    let package = package();
    let population = population();
    // Every Laplace block is flagged at a threshold no whitened Hessian falls below.
    let flagged = fit(
        &package,
        &population,
        FitConfig {
            max_iterations: 200,
            conditional_hessian_flag_below: Some(1e6),
            ..FitConfig::default()
        },
    );
    let audit = flagged.conditional_hessian_audit.as_ref().expect("flagged");
    assert!(!audit.flagged.is_empty());
    let mut null = NullFit::from(&flagged);
    null.converged = false;
    let mut screened = request(vec![weight(vec![linear()])]);
    screened.confirm = Some(ConfirmSpec {
        select: ConfirmSelect::Top { count: 1 },
        optimizer: OptimizerKind::Rtr,
        fit: fit_request(10),
    });
    let report = screen(&package, &null, &population, &screened);
    assert!(!report.null.qualified);
    assert_eq!(
        report.null.unqualified_because,
        vec![
            "the null fit did not converge".to_string(),
            "the null fit's conditional-Hessian audit names a block (issue #271)".to_string(),
        ]
    );
    assert!(!report.null.fit_converged);
    assert!(report.null.conditional_hessian_audit.is_some());

    // The candidate is evaluated, carries the null's reasons and is never read by the gate.
    let candidate = &report.candidates[0];
    assert_eq!(candidate.outcome, CandidateOutcome::Evaluated);
    assert!(!candidate.qualified);
    assert!(candidate
        .unqualified_because
        .iter()
        .any(|r| r == "null: the null fit did not converge"));
    assert!(candidate.gate.p_value.is_some());
    assert_eq!(candidate.gate.adjusted_p_value, None);
    assert_eq!(candidate.gate.decision, GateDecision::NotDecided);
    assert_eq!(report.counts.qualified, 0);
    assert_eq!(report.counts.unqualified, 1);
    assert_eq!(report.counts.not_decided, 1);
    // Nothing qualified, so a top-one confirmation selects nothing and fits nothing.
    let confirm = report.counts.confirm.as_ref().unwrap();
    assert_eq!(confirm.attempted, 0);
    assert!(candidate.confirm.is_none());
    assert!(report.diagnostics.iter().any(|d| d
        .starts_with("the null is not a regular fitted point (the null fit did not converge; ")
        && d.ends_with("): no candidate is qualified")));
}

#[test]
fn bonferroni_multiplies_by_the_family_and_the_robust_gate_reads_the_robust_p_value() {
    let package = package();
    let population = population();
    let null = NullFit::from(&null_fit(&package, &population));
    let mut screened = request(vec![
        weight(vec![
            linear(),
            FormSpec::FractionalPolynomial {
                powers: vec![0.5],
                reference: None,
            },
        ]),
        // Refused: still a member of the declared family the adjustment counts.
        CandidateSpec {
            individual_parameter: "CL_i".into(),
            covariate: "AGE".into(),
            entry: EffectEntry::Multiplicative,
            chart: None,
            forms: vec![linear()],
        },
    ]);
    screened.gate = GateRule {
        statistic: GateStatistic::Robust,
        alpha: 0.05,
        multiplicity: Multiplicity::Bonferroni,
        reference: Default::default(),
    };
    // Every passed candidate is confirmed, by a fit allowed a single iteration.
    screened.confirm = Some(ConfirmSpec {
        select: ConfirmSelect::Passed,
        optimizer: OptimizerKind::Rtr,
        fit: fit_request(1),
    });
    let report = screen(&package, &null, &population, &screened);
    assert_eq!(report.counts.declared, 3);
    assert_eq!(report.counts.refused, 1);
    for candidate in report.candidates.iter().take(2) {
        assert!(candidate.qualified, "{:?}", candidate.unqualified_because);
        let robust = candidate.score.as_ref().unwrap().robust.p_value.unwrap();
        assert_eq!(candidate.gate.p_value, Some(robust));
        let adjusted = candidate.gate.adjusted_p_value.unwrap();
        assert_eq!(adjusted, (3.0 * robust).min(1.0));
        assert_eq!(
            candidate.gate.decision,
            if adjusted <= 0.05 {
                GateDecision::Passed
            } else {
                GateDecision::NotPassed
            }
        );
    }
    assert!(report.counts.passed >= 1, "{:?}", report.counts);
    let confirm = report.counts.confirm.as_ref().unwrap();
    assert_eq!(confirm.attempted, report.counts.passed);
    assert_eq!(confirm.not_converged, confirm.attempted);
    for candidate in &report.candidates {
        assert_eq!(
            candidate.confirm.is_some(),
            candidate.gate.decision == GateDecision::Passed
        );
        if let Some(record) = &candidate.confirm {
            assert_eq!(record.outcome, ConfirmOutcome::NotConverged);
            assert_eq!(record.selection, "post_selection_exploratory");
            let objective = record.objective.unwrap();
            assert_eq!(
                record.two_delta_nll,
                Some(2.0 * (null.objective - objective))
            );
        }
    }
}

#[test]
fn a_confirmation_above_the_null_and_a_failed_one_are_counted_as_such() {
    let package = package();
    let population = population();
    let fitted = null_fit(&package, &population);
    let mut null = NullFit::from(&fitted);
    // A null objective far below what any candidate reaches: every converged confirmation lands
    // above it.
    null.objective -= 1000.0;
    let mut screened = request(vec![weight(vec![linear()])]);
    screened.confirm = Some(ConfirmSpec {
        select: ConfirmSelect::Top { count: 1 },
        optimizer: OptimizerKind::Rtr,
        fit: fit_request(200),
    });
    let report = screen(&package, &null, &population, &screened);
    let record = report.candidates[0].confirm.as_ref().unwrap();
    assert_eq!(record.outcome, ConfirmOutcome::AboveNull);
    let two_delta_nll = record.two_delta_nll.unwrap();
    assert!(two_delta_nll < 0.0);
    assert_eq!(
        two_delta_nll,
        2.0 * (null.objective - record.objective.unwrap())
    );
    let counts = report.counts.confirm.as_ref().unwrap();
    assert_eq!((counts.attempted, counts.above_null), (1, 1));
    // The estimates are the candidate's own coefficients only.
    assert_eq!(
        record.estimates.keys().cloned().collect::<Vec<_>>(),
        report.candidates[0].coefficients
    );

    // A confirmation the fitter refuses is a failed record with the fitter's reason.
    let null = NullFit::from(&fitted);
    let mut request = screened.clone();
    let mut refused = fit_request(200);
    refused.latent_coordinates = mantra_fit::LatentCoordinates::NonCentered;
    request.confirm.as_mut().unwrap().fit = refused;
    let report = screen(&package, &null, &population, &request);
    let record = report.candidates[0].confirm.as_ref().unwrap();
    assert_eq!(record.outcome, ConfirmOutcome::Failed);
    assert_eq!(record.objective, None);
    let error = record.error.as_ref().unwrap();
    assert!(
        error.contains("latent_coordinates = non-centered has no effect under fit_rtr"),
        "{error}"
    );
    assert_eq!(report.counts.confirm.as_ref().unwrap().failed, 1);
}

#[test]
fn the_report_names_an_agq_null_by_its_node_count() {
    let package = package();
    let population = population();
    let agq = MarginalApproximation::from_spec(AgqSpec::new(3, GridFactor::default())).unwrap();
    let fitted = fit(
        &package,
        &population,
        FitConfig {
            max_iterations: 200,
            marginal_approximation: agq,
            ..FitConfig::default()
        },
    );
    let null = NullFit::from(&fitted);
    assert_eq!(null.approximation, agq);
    assert_eq!(
        null.objective_name(),
        "AdaptiveGaussHermiteContinuous (3 nodes per dimension)"
    );
    let factor =
        MarginalApproximation::from_spec(AgqSpec::new(3, GridFactor::InverseTransposeCholesky))
            .unwrap();
    let other = NullFit {
        approximation: factor,
        ..null.clone()
    };
    assert!(other
        .objective_name()
        .starts_with("AdaptiveGaussHermiteContinuous (3 nodes per dimension, grid factor "));
    // One node per dimension is Laplace, under Laplace's name.
    let one = NullFit {
        approximation: MarginalApproximation::from_spec(AgqSpec::new(1, GridFactor::default()))
            .unwrap(),
        ..null.clone()
    };
    assert_eq!(one.objective_name(), "LaplaceContinuous");

    // The default information is the Laplace one: an AGQ null has none, and each candidate's
    // evaluation fails naming the null's objective; the envelope fails the same way.
    let refusal = "AdaptiveGaussHermiteContinuous (3 nodes per dimension) has no expected or \
                   first-order information";
    let mut screened = request(vec![weight(vec![linear()])]);
    let report = screen(&package, &null, &population, &screened);
    assert_eq!(report.objective, null.objective_name());
    assert!(
        report.null.qualified,
        "{:?}",
        report.null.unqualified_because
    );
    let candidate = &report.candidates[0];
    assert_eq!(candidate.outcome, CandidateOutcome::EvaluationFailed);
    assert!(
        candidate.error.as_ref().unwrap().contains(refusal),
        "{:?}",
        candidate.error
    );
    assert_eq!(report.counts.evaluation_failed, 1);
    assert_eq!(candidate.gate.decision, GateDecision::NotDecided);
    screened.evaluation = Evaluation::Envelope;
    let report = screen(&package, &null, &population, &screened);
    let error = report.candidates[0].error.as_ref().unwrap();
    assert!(
        error.starts_with("the envelope evaluation failed: "),
        "{error}"
    );
    assert!(error.contains(refusal), "{error}");
    // The observed Hessian is one it has.
    screened.evaluation = Evaluation::PerCandidate;
    screened.information = mantra_information::score_test::ScoreInformationForm::ObservedHessian;
    let report = screen(&package, &null, &population, &screened);
    let candidate = &report.candidates[0];
    assert_eq!(
        candidate.outcome,
        CandidateOutcome::Evaluated,
        "{:?}",
        candidate.error
    );
    assert_eq!(
        candidate.score.as_ref().unwrap().declaration.objective,
        null.objective_name()
    );

    // A fit result is read back as the fitter's; anything else is refused by name.
    let round_trip = NullFit::from_json(&serde_json::to_vec(&fitted).unwrap()).unwrap();
    assert_eq!(round_trip, null);
    let error = NullFit::from_json(br#"{"objective": 1.0}"#)
        .unwrap_err()
        .to_string();
    assert!(error.contains("is not a single-level fit"), "{error}");
}

/// A term on an individual parameter nothing reads has a zero score and a zero efficient
/// information: evaluated, but its information has no full rank, so it is unqualified by name and
/// never reaches the gate.
#[test]
fn a_term_on_a_parameter_nothing_reads_is_unqualified_by_its_information() {
    let mut package = package();
    let mut model = serde_json::to_value(&package.scientific_model).unwrap();
    model["individual_parameters"].as_array_mut().unwrap().push(
        serde_json::json!({"id": "UNUSED_i", "unit": {"symbol": "L"},
            "expression": {"op": "fixed", "id": "V"}}),
    );
    package.scientific_model = serde_json::from_value(model).unwrap();
    let population = population();
    let null = NullFit::from(&null_fit(&package, &population));
    let mut spec = weight(vec![linear()]);
    spec.individual_parameter = "UNUSED_i".into();
    let report = screen(&package, &null, &population, &request(vec![spec]));
    let candidate = &report.candidates[0];
    assert_eq!(candidate.outcome, CandidateOutcome::Evaluated);
    let score = candidate.score.as_ref().unwrap();
    assert_eq!(score.efficient_score, vec![0.0]);
    assert_eq!(score.efficient_information, vec![vec![0.0]]);
    assert_eq!(score.statistic, None);
    assert!(
        report.null.qualified,
        "{:?}",
        report.null.unqualified_because
    );
    assert!(!candidate.qualified);
    assert_eq!(candidate.unqualified_because.len(), 2);
    assert!(candidate.unqualified_because[0]
        .starts_with("the efficient information is not positive definite with full rank"));
    assert!(candidate.unqualified_because[1].contains("data carry no information"));
    assert_eq!(candidate.gate.decision, GateDecision::NotDecided);
    assert_eq!(report.counts.unqualified, 1);
}

/// Mode searches capped short of convergence are named at the null and on every candidate that
/// read them; with no iteration at all, the subjects that fail are counted at the null, and a
/// candidate has no statistic summed over the rest.
#[test]
fn mode_searches_that_stop_short_or_fail_are_named_at_the_null_and_on_the_candidate() {
    let package = package();
    let population = population();
    let null = NullFit::from(&null_fit(&package, &population));
    let screened = request(vec![weight(vec![linear()])]);
    let stopped_short = "a conditional-mode search stopped short or was damped (issue #283)";

    let capped = RuntimePolicy {
        eta_max_iterations: 4,
        ..RuntimePolicy::default()
    };
    let report = screen_covariates(&package, &null, &population, &capped, &screened)
        .unwrap()
        .report;
    assert_eq!(
        report.null.unqualified_because,
        vec!["a conditional-mode search at the null stopped short or was damped (issue #283)"]
    );
    let blocks = report.null.block_evaluations.as_ref().unwrap();
    // The null's block report is repeated among the diagnostics, after the null's own line.
    assert!(report.diagnostics[0].starts_with("the null is not a regular fitted point"));
    assert!(blocks
        .messages
        .iter()
        .all(|m| report.diagnostics.contains(m)));
    let candidate = &report.candidates[0];
    assert_eq!(candidate.outcome, CandidateOutcome::Evaluated);
    assert!(candidate.block_evaluations.is_some());
    assert_eq!(
        candidate.unqualified_because,
        vec![
            "null: a conditional-mode search at the null stopped short or was damped (issue #283)"
                .to_string(),
            stopped_short.to_string(),
        ]
    );
    assert_eq!(candidate.gate.decision, GateDecision::NotDecided);

    let none = RuntimePolicy {
        eta_max_iterations: 0,
        capture_subject_failures: true,
        ..RuntimePolicy::default()
    };
    let report = screen_covariates(&package, &null, &population, &none, &screened)
        .unwrap()
        .report;
    let failed = report.null.failed_subjects.len();
    assert!(failed > 0 && failed < population.subjects.len(), "{failed}");
    assert_eq!(
        report.null.unqualified_because[1],
        format!("{failed} subject(s) failed at the null")
    );
    // No inputs are summed over a partial population: no coordinates, no spectrum.
    assert!(report.null.coordinates.is_empty());
    assert!(report.null.metric_spectrum.is_none());
    assert_eq!(report.null.stationarity, None);
    let candidate = &report.candidates[0];
    assert_eq!(candidate.outcome, CandidateOutcome::EvaluationFailed);
    assert_eq!(candidate.failed_subjects.len(), failed);
    assert_eq!(
        candidate.error.as_deref(),
        Some(
            format!(
                "{failed} subject(s) failed at the null point: no statistic is summed over the rest"
            )
            .as_str()
        )
    );
    assert!(candidate.score.is_none());
    assert_eq!(report.counts.evaluation_failed, 1);
}

/// A covariate with the id of a model parameter is refused by name before evaluation: the engine
/// refuses that binding for every subject, which would otherwise read as every subject failing.
#[test]
fn a_covariate_with_a_parameter_id_is_refused_by_name() {
    let package = package();
    let null = NullFit::from(&null_fit(&package, &population()));
    let renamed = std::fs::read_to_string(root(EVENTS))
        .unwrap()
        .replace("\"WT\"", "\"V\"");
    let loaded = load_event_document(renamed.as_bytes()).unwrap();
    let population = compile_event_document(&loaded.document).unwrap();
    let mut candidate = weight(vec![linear()]);
    candidate.covariate = "V".into();
    let report = screen(&package, &null, &population, &request(vec![candidate]));
    let candidate = &report.candidates[0];
    assert_eq!(candidate.outcome, CandidateOutcome::Refused);
    let refusal = candidate.refusal.as_ref().unwrap();
    assert_eq!(refusal.code, "covariate_parameter_collision");
    assert!(
        refusal
            .message
            .contains("covariate `V` has the id of a model parameter"),
        "{}",
        refusal.message
    );
}

//! Issue #300: a group, group-occasion or group-chain fit is read back as the screen's null from
//! its own JSON, and the screen confirms a candidate with that shape's own fitter.

use mantra_authoring::EffectEntry;
use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::FitConfig;
use mantra_information::score_shapes::GROUP_LOGDET_STEP;
use mantra_model::{load_model_package, MarginalApproximation, ModelPackage, RuntimePolicy};
use mantra_screening::covariate_score::{
    default_information, screen_covariates, CandidateSpec, ConfirmOutcome, ConfirmSelect,
    ConfirmSpec, CovariateScreeningRequest, Evaluation, FormSpec, GateRule, GateStatistic,
    Multiplicity, NullFit, COVARIATE_SCREENING_REQUEST_SCHEMA,
};
use serde_json::{json, Value};

fn root(path: &str) -> String {
    format!("{}/../../{path}", env!("CARGO_MANIFEST_DIR"))
}

/// The fixture's events with a numeric covariate `Z` declared and carried once per subject.
fn population_with_covariate(events: &str) -> SegmentedPopulation {
    let mut document: Value =
        serde_json::from_slice(&std::fs::read(root(events)).unwrap()).unwrap();
    let declaration = json!({"id": "Z", "value": {"type": "numeric", "unit": "kg", "lower": 1.0},
        "missingness": {"policy": "forbidden"}});
    match document.get_mut("covariates").and_then(Value::as_array_mut) {
        Some(list) => list.push(declaration),
        None => document["covariates"] = json!([declaration]),
    }
    let mut subjects: Vec<String> = document["records"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["subject"].as_str().unwrap().to_string())
        .collect();
    subjects.sort();
    subjects.dedup();
    let rows = document["records"].as_array().unwrap().len();
    for (index, subject) in subjects.iter().enumerate() {
        document["records"].as_array_mut().unwrap().push(json!({
            "subject": subject, "time": 0.0, "source_row": rows + index,
            "kind": "covariate_value", "covariate": "Z",
            "value": 40.0 + 9.0 * ((index * 5) % 7) as f64
        }));
    }
    let loaded = load_event_document(&serde_json::to_vec(&document).unwrap()).unwrap();
    compile_event_document(&loaded.document).unwrap()
}

#[derive(Clone, Copy, Debug)]
enum Shape {
    Group,
    GroupOccasion,
    GroupChain,
}

/// The shape's own fit of the fixture, as the JSON its command writes, and the null read from it.
fn fitted_null(
    shape: Shape,
    max_iterations: usize,
    package: &ModelPackage,
    population: &SegmentedPopulation,
) -> (Vec<u8>, NullFit) {
    let plan = mantra_fit::uncertainty::compile_with_held(package, None, population).unwrap();
    let policy = RuntimePolicy::default();
    let fit = FitConfig {
        max_iterations,
        ..FitConfig::default()
    };
    let (bytes, null) = match shape {
        Shape::Group => {
            let result = mantra_fit::group_fit::fit_trust_region_group_experimental(
                &plan,
                population,
                &policy,
                &mantra_fit::group_fit::GroupFitConfig {
                    fit,
                    logdet_step: GROUP_LOGDET_STEP,
                },
            )
            .unwrap();
            // As `mantra fit` writes it: the fitter's result under its structure's tag.
            let result = mantra_fit::AnyFitResult::from(result);
            (serde_json::to_vec(&result).unwrap(), NullFit::from(&result))
        }
        Shape::GroupOccasion => {
            let result =
                mantra_fit::group_occasion_fit::fit_trust_region_group_occasion_experimental(
                    &plan,
                    population,
                    &policy,
                    &mantra_fit::group_occasion_fit::GroupOccasionFitConfig {
                        fit,
                        logdet_step: GROUP_LOGDET_STEP,
                    },
                )
                .unwrap();
            // As `mantra fit` writes it: the fitter's result under its structure's tag.
            let result = mantra_fit::AnyFitResult::from(result);
            (serde_json::to_vec(&result).unwrap(), NullFit::from(&result))
        }
        Shape::GroupChain => {
            let result = mantra_fit::group_chain_fit::fit_trust_region_group_chain_experimental(
                &plan,
                population,
                &policy,
                &mantra_fit::group_chain_fit::GroupChainFitConfig {
                    fit,
                    logdet_step: GROUP_LOGDET_STEP,
                },
            )
            .unwrap();
            // As `mantra fit` writes it: the fitter's result under its structure's tag.
            let result = mantra_fit::AnyFitResult::from(result);
            (serde_json::to_vec(&result).unwrap(), NullFit::from(&result))
        }
    };
    (bytes, null)
}

fn request() -> CovariateScreeningRequest {
    CovariateScreeningRequest {
        schema_version: COVARIATE_SCREENING_REQUEST_SCHEMA.into(),
        information: default_information(),
        evaluation: Evaluation::PerCandidate,
        gate: GateRule {
            statistic: GateStatistic::Information,
            alpha: 0.05,
            multiplicity: Multiplicity::None,
        },
        candidates: vec![CandidateSpec {
            individual_parameter: "CL_i".into(),
            covariate: "Z".into(),
            entry: EffectEntry::Multiplicative,
            chart: None,
            forms: vec![FormSpec::Linear {
                reference: Some(60.0),
            }],
        }],
        confirm: Some(ConfirmSpec {
            select: ConfirmSelect::Top { count: 1 },
            optimizer: mantra_fit::OptimizerKind::Rtr,
            fit: mantra_screening::FitRequest {
                max_iterations: 2,
                fixed_effect_metric: Default::default(),
                latent_coordinates: Default::default(),
                stopping: Default::default(),
                conditional_hessian_flag_below: None,
                covariance_pivot_floor: None,
                saddle_audit: Default::default(),
            },
        }),
    }
}

fn check(shape: Shape, model: &str, events: &str) {
    let population = population_with_covariate(events);
    let package = load_model_package(&std::fs::read(root(model)).unwrap())
        .unwrap()
        .package;
    let (bytes, null) = fitted_null(shape, 1, &package, &population);
    // The structured fitters fit Laplace and hold nothing; the JSON reads back as the same null.
    assert_eq!(null.approximation, MarginalApproximation::LaplaceContinuous);
    assert_eq!(null.held, None);
    assert_eq!(NullFit::from_json(&bytes).unwrap(), null, "{shape:?}");
    // Fitted to convergence these fixtures collapse a variance, and the screen then (rightly)
    // qualifies nothing; one iteration from the start keeps every coordinate informed, and the
    // null is declared a regular point so the confirmation path is reached.
    let mut null = null;
    null.converged = true;

    let request = request();
    let report = screen_covariates(
        &package,
        &null,
        &population,
        &RuntimePolicy::default(),
        &request,
    )
    .unwrap()
    .report;
    assert_eq!(report.null.optimizer, null.optimizer);

    let candidate = &report.candidates[0];
    assert!(
        candidate.qualified,
        "{shape:?}: {:?}",
        candidate.unqualified_because
    );
    let record = candidate
        .confirm
        .as_ref()
        .expect("the only qualified candidate");
    assert!(record.error.is_none(), "{shape:?}: {:?}", record.error);
    let objective = record.objective.unwrap();
    assert_eq!(
        record.two_delta_nll,
        Some(2.0 * (null.objective - objective))
    );
    // The confirmation fit starts at the null, where its coefficient is zero: the shape's own
    // fitter never ends above where it started.
    assert!(
        objective <= null.objective + 1e-9,
        "{shape:?}: {objective} {}",
        null.objective
    );
    assert_ne!(record.outcome, ConfirmOutcome::Failed);
    assert_ne!(record.outcome, ConfirmOutcome::AboveNull);
    assert!(record.estimates.contains_key(&candidate.coefficients[0]));
}

/// Fitted to convergence, the group-only fixture's subject-level variance collapses: the declared
/// information at the null has a null direction along it, the null is not a regular point, and no
/// candidate is qualified or confirmed.
#[test]
fn a_converged_group_null_with_a_collapsed_variance_qualifies_nothing() {
    let population =
        population_with_covariate("fixtures/one_compartment_iv_bolus_group_iov.events.json");
    let package = load_model_package(
        &std::fs::read(root(
            "fixtures/one_compartment_iv_bolus_group_only.model.json",
        ))
        .unwrap(),
    )
    .unwrap()
    .package;
    let (_, null) = fitted_null(Shape::Group, 100, &package, &population);
    assert!(null.converged);
    let report = screen_covariates(
        &package,
        &null,
        &population,
        &RuntimePolicy::default(),
        &request(),
    )
    .unwrap()
    .report;
    assert_eq!(
        report.null.unqualified_because,
        vec![
            "the declared information at the null is not positive definite with full rank \
             (RegularizedRankDeficient)"
                .to_string()
        ]
    );
    let spectrum = report.null.metric_spectrum.as_ref().unwrap();
    assert_eq!(spectrum.numerically_zero, 1);
    // The null direction is the subject-level variance's coordinate.
    let direction = &spectrum.directions[0];
    let at = spectrum
        .parameters
        .iter()
        .position(|p| p == "omega_log_cholesky_0_0")
        .unwrap();
    assert!(direction.vector[at].abs() > 0.999, "{:?}", direction.vector);
    let candidate = &report.candidates[0];
    assert!(!candidate.qualified);
    assert!(candidate.confirm.is_none());
    assert_eq!(report.counts.confirm.as_ref().unwrap().attempted, 0);
}

#[test]
fn a_group_null_is_confirmed_with_the_group_fitter() {
    check(
        Shape::Group,
        "fixtures/one_compartment_iv_bolus_group_only.model.json",
        "fixtures/one_compartment_iv_bolus_group_iov.events.json",
    );
}

#[test]
fn a_group_occasion_null_is_confirmed_with_the_group_occasion_fitter() {
    check(
        Shape::GroupOccasion,
        "fixtures/one_compartment_iv_bolus_group_iov.model.json",
        "fixtures/one_compartment_iv_bolus_group_iov.events.json",
    );
}

#[test]
fn a_group_chain_null_is_confirmed_with_the_group_chain_fitter() {
    check(
        Shape::GroupChain,
        "validation/r_cli_parity/fixtures/group_chain.model.json",
        "validation/r_cli_parity/fixtures/group_chain.events.json",
    );
}

/// A group null has no observed Hessian of its objective: a request that declares one is refused
/// by name before any candidate is built.
#[test]
fn a_group_null_refuses_an_observed_hessian_by_name() {
    let population =
        population_with_covariate("fixtures/one_compartment_iv_bolus_group_iov.events.json");
    let package = load_model_package(
        &std::fs::read(root(
            "fixtures/one_compartment_iv_bolus_group_only.model.json",
        ))
        .unwrap(),
    )
    .unwrap()
    .package;
    let (_, null) = fitted_null(Shape::Group, 1, &package, &population);
    let mut request = request();
    request.information = mantra_information::score_test::ScoreInformationForm::ObservedHessian;
    let error = screen_covariates(
        &package,
        &null,
        &population,
        &RuntimePolicy::default(),
        &request,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("observed Hessian"), "{error}");
}

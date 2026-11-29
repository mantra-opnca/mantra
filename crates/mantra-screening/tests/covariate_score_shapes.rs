//! Issue #300: score tests at occasion-level, group-level, group-occasion and group-chain nulls.
//!
//! Each fixture gets a declared covariate `Z` and a candidate term on clearance written by
//! `add_covariate_term`. The score the test reads is held to a central difference of the shape's
//! own population objective in the coefficient (so it is that objective's score, under its declared
//! log-determinant treatment); the statistic is read against the score outer product by Monte
//! Carlo, the information these shapes have, and an observed Hessian, which they do not have, is
//! refused by name.

use mantra_authoring::{
    apply_operations, CovariateChart, CovariateTerm, EffectEntry, Gate, NewParameter,
    TransformOperation,
};
use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_information::laplace_expected::{LaplaceDraws, LaplaceInformationForm};
use mantra_information::score_shapes::{score_inputs, NullShape, GROUP_LOGDET_STEP};
use mantra_information::score_test::{ScoreInformationForm, ScoreTestPartition};
use mantra_model::{load_model_package, ExecutableModelPlan, MarginalApproximation, RuntimePolicy};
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

/// The fixture's model with the term on `CL_i` at coefficient `value`.
fn candidate(model: &str, population: &SegmentedPopulation, value: f64) -> ExecutableModelPlan {
    let source = std::fs::read(root(model)).unwrap();
    let out = apply_operations(
        &source,
        &[TransformOperation::AddCovariateTerm {
            individual_parameter: "CL_i".into(),
            covariate: "Z".into(),
            term: CovariateTerm::Linear {
                chart: CovariateChart::Log,
                reference: 60.0,
            },
            entry: EffectEntry::Multiplicative,
            coefficients: vec![NewParameter {
                id: "THETA_Z".into(),
                value,
                unit: "1".into(),
                domain: "real".into(),
            }],
        }],
        Gate::Compile,
    )
    .unwrap();
    let package = load_model_package(&out.bytes).unwrap().package;
    mantra_fit::uncertainty::compile_with_held(&package, None, population).unwrap()
}

/// The shape's own population objective.
fn objective(
    shape: NullShape,
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
) -> f64 {
    let policy = RuntimePolicy::default();
    match shape {
        NullShape::Occasion => mantra_information::population_occasion_laplace_nll_closure(
            plan,
            population,
            &policy,
            &mantra_information::OccasionClosureSettings::default(),
            None,
        )
        .unwrap()
        .objective
        .unwrap(),
        NullShape::Group => {
            mantra_information::population_group_laplace_nll_closure(
                plan,
                population,
                &policy,
                GROUP_LOGDET_STEP,
                None,
            )
            .unwrap()
            .objective
        }
        NullShape::GroupOccasion => {
            mantra_information::population_group_occasion_laplace_nll_closure(
                plan,
                population,
                &policy,
                GROUP_LOGDET_STEP,
                None,
            )
            .unwrap()
            .objective
        }
        NullShape::GroupChain => {
            mantra_information::population_group_chain_laplace_nll_closure(
                plan,
                population,
                &policy,
                GROUP_LOGDET_STEP,
                None,
            )
            .unwrap()
            .objective
        }
        _ => unreachable!(),
    }
}

fn check(model: &str, events: &str, expected: NullShape) {
    let population = population_with_covariate(events);
    let null = candidate(model, &population, 0.0);
    let shape = NullShape::of(&null).unwrap();
    assert_eq!(shape, expected, "{model}");
    let form = ScoreInformationForm::LaplaceExpected {
        form: LaplaceInformationForm::ScoreOuterProduct,
        draws: LaplaceDraws {
            virtual_subjects: 6,
            seed: 300,
            run_id: None,
        },
        conditional_hessian_flag_below: 0.3,
        flagged_draws: Default::default(),
    };
    let inputs = score_inputs(
        &null,
        &population,
        &RuntimePolicy::default(),
        &form,
        &MarginalApproximation::LaplaceContinuous,
        None,
    )
    .unwrap();
    let evaluation = inputs
        .test(&ScoreTestPartition::tested(vec!["THETA_Z".into()]))
        .unwrap();
    let result = evaluation.result.expect("no subject failed");
    assert_eq!(result.declaration.objective, "LaplaceContinuous");
    assert!(result.declaration.information_kind.contains("monte_carlo"));
    assert!(
        result.statistic.unwrap().is_finite(),
        "{model}: {:?}",
        result.withheld
    );
    // The score is the objective's own: a central difference in the coefficient.
    let h = 1e-4;
    let difference = -(objective(shape, &candidate(model, &population, h), &population)
        - objective(shape, &candidate(model, &population, -h), &population))
        / (2.0 * h);
    let score = result.score[0];
    assert!(
        (score - difference).abs() <= 1e-3 * score.abs().max(1.0),
        "{model}: score {score} against the objective's difference {difference}"
    );
    // These shapes have no observed Hessian of their objective: refused by name.
    let message = score_inputs(
        &null,
        &population,
        &RuntimePolicy::default(),
        &ScoreInformationForm::ObservedHessian,
        &MarginalApproximation::LaplaceContinuous,
        None,
    )
    .unwrap_err()
    .to_string();
    assert!(message.contains("observed Hessian"), "{message}");
}

#[test]
fn an_occasion_level_null_is_scored_under_its_own_objective() {
    check(
        "fixtures/one_compartment_oral_iov_formulation.model.json",
        "fixtures/one_compartment_oral_iov.events.json",
        NullShape::Occasion,
    );
}

#[test]
fn a_group_level_null_is_scored_under_its_own_objective() {
    check(
        "fixtures/one_compartment_iv_bolus_group_only.model.json",
        "fixtures/one_compartment_iv_bolus_group_iov.events.json",
        NullShape::Group,
    );
}

#[test]
fn a_group_and_occasion_level_null_is_scored_under_its_own_objective() {
    check(
        "fixtures/one_compartment_iv_bolus_group_iov.model.json",
        "fixtures/one_compartment_iv_bolus_group_iov.events.json",
        NullShape::GroupOccasion,
    );
}

#[test]
fn a_group_chain_null_is_scored_under_its_own_objective() {
    check(
        "validation/r_cli_parity/fixtures/group_chain.model.json",
        "validation/r_cli_parity/fixtures/group_chain.events.json",
        NullShape::GroupChain,
    );
}

/// The screen reads an occasion fitter's result as its null, scores the candidates against the
/// default information, and confirms the best one with the occasion fitter itself.
#[test]
fn the_screen_takes_an_occasion_fit_as_its_null_and_confirms_with_its_fitter() {
    use mantra_screening::covariate_score::{
        default_information, screen_covariates, CandidateSpec, ConfirmSelect, ConfirmSpec,
        CovariateScreeningRequest, Evaluation, FormSpec, GateRule, GateStatistic, Multiplicity,
        NullFit, COVARIATE_SCREENING_REQUEST_SCHEMA,
    };
    // The committed fit of `validation/iov_lumped_eta` (50 subjects, converged, audit quiet).
    let model = "validation/iov_lumped_eta/fixtures/initial_occasion.model.json";
    let population =
        population_with_covariate("validation/iov_lumped_eta/fixtures/population.events.json");
    let package = load_model_package(&std::fs::read(root(model)).unwrap())
        .unwrap()
        .package;
    // Written by `fit-occasion` before results carried their `latent_structure` tag (issue
    // #185): read as the occasion fit it is.
    let committed: mantra_fit::occasion_fit::OccasionFitResult = serde_json::from_slice(
        &std::fs::read(root("validation/iov_lumped_eta/reports/fit_occasion.json")).unwrap(),
    )
    .unwrap();
    let null = NullFit::from(&mantra_fit::AnyFitResult::from(committed));
    assert!(null.converged);
    let request = CovariateScreeningRequest {
        schema_version: COVARIATE_SCREENING_REQUEST_SCHEMA.into(),
        information: default_information(),
        evaluation: Evaluation::PerCandidate,
        gate: GateRule {
            statistic: GateStatistic::Information,
            alpha: 0.05,
            multiplicity: Multiplicity::None,
            reference: Default::default(),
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
                max_iterations: 60,
                fixed_effect_metric: Default::default(),
                latent_coordinates: Default::default(),
                stopping: Default::default(),
                conditional_hessian_flag_below: None,
                covariance_pivot_floor: None,
                saddle_audit: Default::default(),
            },
        }),
    };
    let report = screen_covariates(
        &package,
        &null,
        &population,
        &RuntimePolicy::default(),
        &request,
    )
    .unwrap()
    .report;
    assert_eq!(report.objective, "LaplaceContinuous");
    let candidate = &report.candidates[0];
    assert!(candidate.qualified, "{:?}", candidate.unqualified_because);
    assert!(candidate.score.as_ref().unwrap().statistic.is_some());
    let confirm = candidate
        .confirm
        .as_ref()
        .expect("the top candidate was confirmed");
    assert!(confirm.error.is_none(), "{:?}", confirm.error);
    assert!(confirm.objective.is_some());
}

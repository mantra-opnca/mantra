//! Issue #85: the covariate screen end to end on the time-invariant covariate fixtures.
//!
//! - The weight effect on clearance the fixture simulates (`(WT/70)^0.75`) passes the gate at its
//!   naive fit, and its score statistic and the confirmation fit's `2 dNLL` agree to first order.
//! - The linear term on the log chart is the spline's first function, so its projection from the
//!   spline reproduces its own statistic exactly (to rounding).
//! - The envelope evaluation equals the per-candidate evaluation, candidate by candidate.
//! - Treatment contrasts of a two-level covariate have one degree of freedom, and the statistic
//!   does not depend on the reference level at the fitted null.
//! - What cannot be screened is refused by name, and every denominator sums to the declared
//!   family.

use mantra_authoring::{CovariateChart, EffectEntry};
use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::{fit_with_optimizer, FitConfig, FitResult, OptimizerKind};
use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use mantra_screening::covariate_score::{
    screen_covariates, CandidateOutcome, CandidateSpec, ConfirmSelect, ConfirmSpec,
    CovariateScreeningRequest, Evaluation, FormSpec, GateDecision, GateRule, GateStatistic,
    KnotSpec, Multiplicity, NullFit, ProjectionRelation, COVARIATE_SCREENING_REQUEST_SCHEMA,
};
use mantra_screening::FitRequest;

fn root(path: &str) -> String {
    format!("{}/../../{path}", env!("CARGO_MANIFEST_DIR"))
}

fn package(path: &str) -> ModelPackage {
    load_model_package(&std::fs::read(root(path)).unwrap())
        .unwrap()
        .package
}

fn population(path: &str) -> SegmentedPopulation {
    let loaded = load_event_document(&std::fs::read(root(path)).unwrap()).unwrap();
    compile_event_document(&loaded.document).unwrap()
}

fn null_fit(package: &ModelPackage, population: &SegmentedPopulation) -> FitResult {
    let plan = mantra_fit::uncertainty::compile_with_held(package, None, population).unwrap();
    let fit = fit_with_optimizer(
        OptimizerKind::Rtr,
        &plan,
        population,
        &RuntimePolicy::default(),
        &FitConfig {
            max_iterations: 200,
            ..FitConfig::default()
        },
    )
    .unwrap();
    assert!(fit.converged);
    fit
}

fn request(candidates: Vec<CandidateSpec>, evaluation: Evaluation) -> CovariateScreeningRequest {
    CovariateScreeningRequest {
        schema_version: COVARIATE_SCREENING_REQUEST_SCHEMA.into(),
        information: mantra_screening::covariate_score::default_information(),
        evaluation,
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

fn weight_candidates() -> Vec<CandidateSpec> {
    vec![
        CandidateSpec {
            individual_parameter: "CL_i".into(),
            covariate: "WT".into(),
            entry: EffectEntry::Multiplicative,
            chart: None,
            forms: vec![
                FormSpec::Linear {
                    reference: Some(70.0),
                },
                FormSpec::FractionalPolynomial {
                    powers: vec![0.5],
                    reference: None,
                },
                FormSpec::RestrictedCubicSpline {
                    knots: KnotSpec::Quantiles {
                        quantiles: vec![0.1, 0.5, 0.9],
                    },
                    reference: None,
                },
            ],
        },
        CandidateSpec {
            individual_parameter: "V_i".into(),
            covariate: "WT".into(),
            entry: EffectEntry::Multiplicative,
            chart: Some(CovariateChart::Identity),
            forms: vec![FormSpec::Linear { reference: None }],
        },
    ]
}

fn relative(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(1e-300)
}

#[test]
fn the_simulated_weight_effect_passes_and_its_projection_and_envelope_agree() {
    let package = package("validation/covariates/fixtures/initial_naive.model.json");
    let population = population("validation/covariates/fixtures/population.events.json");
    let fit = null_fit(&package, &population);
    let policy = RuntimePolicy::default();

    let mut per_candidate = request(weight_candidates(), Evaluation::PerCandidate);
    per_candidate.confirm = Some(ConfirmSpec {
        select: ConfirmSelect::Top { count: 1 },
        optimizer: OptimizerKind::Rtr,
        fit: FitRequest {
            max_iterations: 200,
            fixed_effect_metric: Default::default(),
            latent_coordinates: Default::default(),
            stopping: Default::default(),
            conditional_hessian_flag_below: None,
            covariance_pivot_floor: None,
            saddle_audit: Default::default(),
        },
    });
    let screen = screen_covariates(
        &package,
        &NullFit::from(&fit),
        &population,
        &policy,
        &per_candidate,
    )
    .unwrap();
    let report = &screen.report;
    assert!(
        report.null.qualified,
        "{:?}",
        report.null.unqualified_because
    );
    let counts = &report.counts;
    assert_eq!(counts.declared, 4);
    assert_eq!(
        counts.refused + counts.evaluation_failed + counts.evaluated,
        4
    );
    assert_eq!(counts.passed + counts.not_passed + counts.not_decided, 4);
    assert_eq!(screen.candidate_packages.len(), 4);

    let by_id = |id: &str| report.candidates.iter().find(|c| c.id == id).unwrap();
    let power = by_id("CL_i~WT:linear-log");
    assert_eq!(power.outcome, CandidateOutcome::Evaluated);
    assert!(power.qualified, "{:?}", power.unqualified_because);
    assert_eq!(power.gate.decision, GateDecision::Passed);
    let t_power = power.score.as_ref().unwrap().statistic.unwrap();
    // The confirmation fit of the best candidate: the score statistic and the likelihood ratio
    // agree to first order at a moderate effect.
    let confirmed = report
        .candidates
        .iter()
        .find(|c| c.confirm.is_some())
        .unwrap();
    let confirm = confirmed.confirm.as_ref().unwrap();
    let lrt = confirm.two_delta_nll.unwrap();
    let t_confirmed = confirmed.score.as_ref().unwrap().statistic.unwrap();
    assert!(lrt > 3.84 && t_confirmed > 3.84, "{lrt} {t_confirmed}");
    assert!(
        (0.5..2.0).contains(&(t_confirmed / lrt)),
        "score {t_confirmed} vs 2 dNLL {lrt}"
    );
    assert_eq!(confirm.selection, "post_selection_exploratory");

    // The spline's first function is the linear term on the log chart.
    let group = report
        .attribution
        .iter()
        .find(|a| a.individual_parameter == "CL_i")
        .unwrap();
    assert_eq!(group.spline_degrees_of_freedom, 2);
    let exact = group
        .forms
        .iter()
        .find(|f| f.candidate == "CL_i~WT:linear-log")
        .unwrap();
    assert_eq!(exact.relation, ProjectionRelation::ExactProjection);
    assert!(relative(exact.projected_statistic.unwrap(), t_power) < 1e-8);
    let fp = group
        .forms
        .iter()
        .find(|f| f.candidate.starts_with("CL_i~WT:fp"))
        .unwrap();
    assert_eq!(fp.relation, ProjectionRelation::ApproximateProjection);
    assert!(fp.span_r_squared[0] > 0.9 && fp.span_r_squared[0] <= 1.0);

    // The envelope reads every candidate from one evaluation and agrees.
    let envelope = screen_covariates(
        &package,
        &NullFit::from(&fit),
        &population,
        &policy,
        &request(weight_candidates(), Evaluation::Envelope),
    )
    .unwrap();
    for (a, b) in report.candidates.iter().zip(&envelope.report.candidates) {
        let (a, b) = (a.score.as_ref().unwrap(), b.score.as_ref().unwrap());
        assert!(
            relative(a.statistic.unwrap(), b.statistic.unwrap()) < 1e-8,
            "{:?} {:?}",
            a.statistic,
            b.statistic
        );
        assert_eq!(a.nuisance, b.nuisance);
    }
}

#[test]
fn contrasts_of_a_two_level_covariate_do_not_depend_on_the_reference_level() {
    let package =
        package("validation/categorical_covariates/fixtures/initial_sex_naive_ocl.model.json");
    let population =
        population("validation/categorical_covariates/fixtures/population_sex.events.json");
    let fit = null_fit(&package, &population);
    let candidate = |reference: &str| CandidateSpec {
        individual_parameter: "CL_i".into(),
        covariate: "SEX".into(),
        entry: EffectEntry::Multiplicative,
        chart: None,
        forms: vec![FormSpec::TreatmentContrasts {
            reference_level: Some(reference.into()),
        }],
    };
    let run = |reference: &str| {
        screen_covariates(
            &package,
            &NullFit::from(&fit),
            &population,
            &RuntimePolicy::default(),
            &request(vec![candidate(reference)], Evaluation::PerCandidate),
        )
        .unwrap()
        .report
    };
    let (female, male) = (run("F"), run("M"));
    let (f, m) = (
        female.candidates[0].score.as_ref().unwrap(),
        male.candidates[0].score.as_ref().unwrap(),
    );
    assert_eq!(f.degrees_of_freedom, 1);
    assert!(relative(f.statistic.unwrap(), m.statistic.unwrap()) < 1e-6);
    // The raw score is the same indicator's score with its sign turned: the invariance is the
    // nuisance projection's.
    assert!(relative(f.efficient_score[0], -m.efficient_score[0]) < 1e-6);
}

#[test]
fn what_cannot_be_screened_is_refused_by_name_and_counted() {
    let package = package("validation/covariates/fixtures/initial_naive.model.json");
    let population = population("validation/covariates/fixtures/population.events.json");
    let fit = null_fit(&package, &population);
    let candidates = vec![
        CandidateSpec {
            individual_parameter: "CL_i".into(),
            covariate: "AGE".into(),
            entry: EffectEntry::Multiplicative,
            chart: None,
            forms: vec![FormSpec::Linear { reference: None }],
        },
        CandidateSpec {
            individual_parameter: "CL_i".into(),
            covariate: "WT".into(),
            entry: EffectEntry::Multiplicative,
            chart: None,
            forms: vec![
                FormSpec::TreatmentContrasts {
                    reference_level: None,
                },
                FormSpec::Linear {
                    reference: Some(-5.0),
                },
                FormSpec::RestrictedCubicSpline {
                    knots: KnotSpec::Values {
                        values: vec![60.0, 60.0, 80.0],
                    },
                    reference: None,
                },
            ],
        },
        CandidateSpec {
            individual_parameter: "NOT_A_PARAMETER".into(),
            covariate: "WT".into(),
            entry: EffectEntry::Multiplicative,
            chart: None,
            forms: vec![FormSpec::Linear { reference: None }],
        },
        CandidateSpec {
            individual_parameter: "CL_i".into(),
            covariate: "WT".into(),
            entry: EffectEntry::Multiplicative,
            chart: Some(CovariateChart::Logit {
                lower: 0.0,
                upper: 70.0,
            }),
            forms: vec![FormSpec::Linear {
                reference: Some(50.0),
            }],
        },
    ];
    let report = screen_covariates(
        &package,
        &NullFit::from(&fit),
        &population,
        &RuntimePolicy::default(),
        &request(candidates, Evaluation::PerCandidate),
    )
    .unwrap()
    .report;
    let codes: Vec<&str> = report
        .candidates
        .iter()
        .map(|c| c.refusal.as_ref().map_or("none", |r| r.code.as_str()))
        .collect();
    assert_eq!(
        codes,
        vec![
            "covariate_not_declared",
            "form_does_not_fit_covariate",
            "covariate_outside_chart_domain",
            "knots_not_distinct",
            "individual_parameter_not_declared",
            "covariate_outside_chart_domain",
        ]
    );
    // The logit chart's refusal names how many subjects fall outside it.
    assert!(
        report.candidates[5]
            .refusal
            .as_ref()
            .unwrap()
            .subjects
            .unwrap()
            > 0
    );
    assert_eq!(report.counts.refused, 6);
    assert_eq!(report.counts.not_decided, 6);
    assert!(report
        .candidates
        .iter()
        .all(|c| c.gate.decision == GateDecision::NotDecided));
}

/// The expressions `add_covariate_term` writes evaluate, through the engine's own covariate
/// binding, to `P * exp(sum_k theta_k f_k(c))` with `f` the numbers `term_functions` gives: the
/// attribution's regressions and the candidate packages describe the same functions.
#[test]
fn the_written_terms_evaluate_to_their_functions_at_every_subject() {
    use mantra_authoring::{
        apply_operations, term_functions, CovariateTerm, Gate, NewParameter, TermValue,
        TransformOperation,
    };
    use mantra_data::{EventKind, SeriesValue};
    let cases: Vec<(&str, &str, &str, CovariateTerm)> = vec![
        (
            "validation/covariates/fixtures/initial_naive.model.json",
            "validation/covariates/fixtures/population.events.json",
            "WT",
            CovariateTerm::RestrictedCubicSpline {
                chart: CovariateChart::Log,
                knots: vec![3.9, 4.2, 4.4, 4.7],
                reference: 70.0,
            },
        ),
        (
            "validation/covariates/fixtures/initial_naive.model.json",
            "validation/covariates/fixtures/population.events.json",
            "WT",
            CovariateTerm::FractionalPolynomial {
                powers: vec![-1.0, 2.0, 2.0],
                reference: 70.0,
            },
        ),
        (
            "validation/covariates/fixtures/initial_naive.model.json",
            "validation/covariates/fixtures/population.events.json",
            "WT",
            CovariateTerm::Linear {
                chart: CovariateChart::Logit {
                    lower: 1.0,
                    upper: 400.0,
                },
                reference: 70.0,
            },
        ),
        (
            "validation/categorical_covariates/fixtures/initial_sex_naive_ocl.model.json",
            "validation/categorical_covariates/fixtures/population_sex.events.json",
            "SEX",
            CovariateTerm::TreatmentContrasts {
                levels: vec!["F".into(), "M".into()],
                reference_level: "F".into(),
            },
        ),
    ];
    for (model, events, covariate, term) in cases {
        let population = population(events);
        let thetas: Vec<f64> = (0..term.coefficient_count())
            .map(|k| 0.3 - 0.2 * k as f64)
            .collect();
        let operation = TransformOperation::AddCovariateTerm {
            individual_parameter: "CL_i".into(),
            covariate: covariate.into(),
            term: term.clone(),
            entry: EffectEntry::Multiplicative,
            coefficients: thetas
                .iter()
                .enumerate()
                .map(|(k, &value)| NewParameter {
                    id: format!("K{k}"),
                    value,
                    unit: "1".into(),
                    domain: "real".into(),
                })
                .collect(),
        };
        let source = std::fs::read(root(model)).unwrap();
        let out = apply_operations(&source, &[operation], Gate::Compile).unwrap();
        let candidate = load_model_package(&out.bytes).unwrap().package;
        let plan =
            mantra_fit::uncertainty::compile_with_held(&candidate, None, &population).unwrap();
        let cl = candidate
            .scientific_model
            .parameters
            .iter()
            .find(|p| p.id.0 == "CL")
            .unwrap()
            .value;
        for subject in population.subjects.iter().take(12) {
            let value = subject
                .events
                .iter()
                .find_map(|record| match &record.event {
                    EventKind::CovariateValue {
                        covariate: id,
                        value: Some(value),
                        ..
                    } if id == covariate => Some(value.clone()),
                    _ => None,
                })
                .unwrap();
            let functions = term_functions(
                &term,
                &match value {
                    SeriesValue::Number(x) => TermValue::Numeric(x),
                    SeriesValue::Level(level) => TermValue::Level(level),
                },
            )
            .unwrap();
            let predictor: f64 = functions.iter().zip(&thetas).map(|(f, t)| f * t).sum();
            let bound = mantra_engine::covariates::bind_subject_covariates(&plan, subject)
                .unwrap()
                .unwrap();
            let eta = vec![0.0; bound.eta_ids.len()];
            let values = bound.evaluate_all_individual_parameters(&eta).unwrap();
            let cl_i = values.iter().find(|(id, _)| id == "CL_i").unwrap().1;
            let expected = cl * mantra_types::math::exp(predictor);
            assert!(
                relative(cl_i, expected) < 1e-12,
                "{covariate}: {cl_i} vs {expected}"
            );
        }
    }
}

/// Issue #299: a covariate term on a bounded-variability parameter enters on its chart, and the
/// screen scores it there. With the exponential form, `CL exp(theta f + eta)` is the model the
/// multiplicative entry writes on the plain parameter, `CL exp(eta) exp(theta f)`, so at the same
/// null the two statistics agree.
#[test]
fn a_term_on_a_bounded_parameter_is_scored_on_its_chart() {
    let plain = package("validation/covariates/fixtures/initial_naive.model.json");
    let population = population("validation/covariates/fixtures/population.events.json");
    let fit = null_fit(&plain, &population);
    let bounded_model = |model: &mantra_model::ScientificModel| {
        let mut value = serde_json::to_value(model).unwrap();
        let cl = value["individual_parameters"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|p| p["id"] == "CL_i")
            .unwrap();
        cl["expression"] = serde_json::json!({"op": "fixed", "id": "CL"});
        value["bounded_variability"] = serde_json::json!([
            {"id": "BV_CL", "parameter": "CL_i", "effects": ["ETA_CL"], "form": "exponential"}
        ]);
        serde_json::from_value::<mantra_model::ScientificModel>(value).unwrap()
    };
    let mut bounded = plain.clone();
    bounded.scientific_model = bounded_model(&plain.scientific_model);
    let mut bounded_fit = fit.clone();
    bounded_fit.model = bounded_model(&fit.model);
    let spec = |entry| CandidateSpec {
        individual_parameter: "CL_i".into(),
        covariate: "WT".into(),
        entry,
        chart: None,
        forms: vec![FormSpec::Linear {
            reference: Some(70.0),
        }],
    };
    let run = |package: &ModelPackage, fit: &FitResult, entry| {
        screen_covariates(
            package,
            &NullFit::from(fit),
            &population,
            &RuntimePolicy::default(),
            &request(vec![spec(entry)], Evaluation::PerCandidate),
        )
        .unwrap()
        .report
    };
    let on_chart = run(&bounded, &bounded_fit, EffectEntry::Chart);
    let multiplied = run(&plain, &fit, EffectEntry::Multiplicative);
    let (a, b) = (
        on_chart.candidates[0].score.as_ref().unwrap(),
        multiplied.candidates[0].score.as_ref().unwrap(),
    );
    assert!(
        on_chart.candidates[0].qualified,
        "{:?}",
        on_chart.candidates[0].unqualified_because
    );
    assert!(
        relative(a.statistic.unwrap(), b.statistic.unwrap()) < 1e-8,
        "{:?} {:?}",
        a.statistic,
        b.statistic
    );
    // The wrong entry for either parameter is refused by name.
    let refused = run(&bounded, &bounded_fit, EffectEntry::Multiplicative);
    assert_eq!(
        refused.candidates[0].refusal.as_ref().unwrap().code,
        "entry_does_not_fit_parameter"
    );
    let refused = run(&plain, &fit, EffectEntry::Chart);
    assert_eq!(
        refused.candidates[0].refusal.as_ref().unwrap().code,
        "entry_does_not_fit_parameter"
    );
}

#[test]
fn a_weighted_reference_changes_only_the_information_gate_and_the_default_is_untouched() {
    use mantra_information::score_calibration::WeightBootstrap;
    use mantra_model::weighted_chi_square::WeightedChiSquare;
    use mantra_screening::covariate_score::GateReference;

    let package = package("validation/covariates/fixtures/initial_naive.model.json");
    let population = population("validation/covariates/fixtures/population.events.json");
    let fit = null_fit(&package, &population);
    let policy = RuntimePolicy::default();
    let null = NullFit::from(&fit);

    let default = request(weight_candidates(), Evaluation::Envelope);
    let plain = screen_covariates(&package, &null, &population, &policy, &default).unwrap();
    let text = serde_json::to_string(&plain.report).unwrap();
    assert!(!text.contains("weighted_reference") && !text.contains("weighted_chi_square"));

    let mut weighted = default.clone();
    weighted.gate.reference = GateReference::WeightedChiSquare {
        bootstrap: Some(WeightBootstrap {
            draws: 100,
            seed: 195,
        }),
    };
    let screen = screen_covariates(&package, &null, &population, &policy, &weighted).unwrap();
    let mut compared = 0;
    for (a, b) in plain
        .report
        .candidates
        .iter()
        .zip(&screen.report.candidates)
    {
        assert_eq!(a.id, b.id);
        // The statistic and its information are the screen's own either way.
        assert_eq!(a.score, b.score);
        let Some(reference) = &b.weighted_reference else {
            assert!(a.weighted_reference.is_none());
            continue;
        };
        let score = b.score.as_ref().unwrap();
        assert_eq!(reference.degrees_of_freedom, score.degrees_of_freedom);
        if reference.withheld.is_some() {
            assert!(!b.qualified && b.gate.p_value.is_none());
            continue;
        }
        // The gate's p-value is the weighted law's tail of the same statistic, computed again
        // here from the reported weights.
        let law = WeightedChiSquare::new(&reference.weights).unwrap();
        let expected = law.sf(score.statistic.unwrap());
        assert!((b.gate.p_value.unwrap() - expected).abs() < 1e-12);
        assert_eq!(reference.weights.len(), score.degrees_of_freedom);
        let bootstrap = reference.bootstrap.as_ref().unwrap();
        assert_eq!(bootstrap.draws, 100);
        assert_eq!(reference.critical_values.len(), 1);
        compared += 1;
    }
    assert!(
        compared >= 2,
        "{compared} candidates had a weighted reference"
    );

    // The robust statistic has no weighted reference.
    let mut robust = weighted.clone();
    robust.gate.statistic = GateStatistic::Robust;
    let error = robust.validate().unwrap_err().to_string();
    assert!(error.contains("no weighted reference"), "{error}");
}

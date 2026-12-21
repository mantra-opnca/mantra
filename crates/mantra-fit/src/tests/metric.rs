//! The fixed-effect, Omega and residual metric blocks: selection, rank and degeneracy.

use super::support::*;
use crate::*;
use mantra_model::{ParameterDomain, RuntimePolicy, ScientificModel};
use mantra_types::{MantraError, SemanticId, SubjectId};

/// Issue #190: `Auto`'s rank test must flag an exactly uninformed coordinate and an exactly
/// collinear pair (the eta=0 block's two degeneracy shapes for transform shape parameters),
/// but not a full-rank block that is merely ill-conditioned — otherwise `Auto` would leave the
/// default metric on ordinary models.
use crate::chart_units::{covariance_chart_units, unit_free};

/// The rank test on a block of unit-free coordinates.
fn fixed_degenerate(values: &[Vec<f64>]) -> bool {
    fixed_effect_metric_is_degenerate(values, &unit_free(values.len()))
}

/// The uninformed-coordinate test on a block of unit-free coordinates.
fn degenerate(values: &[Vec<f64>]) -> bool {
    expected_information_metric_is_degenerate(values, &unit_free(values.len()))
}

#[test]
fn fixed_effect_metric_rank_test_flags_only_numerical_rank_deficiency() {
    let zero_row = vec![
        vec![4.0e5, 1.0e4, 0.0],
        vec![1.0e4, 2.0e5, 0.0],
        vec![0.0, 0.0, 0.0],
    ];
    assert!(fixed_degenerate(&zero_row));

    // Third coordinate exactly -2x the first: shash's eta=0 epsilon/log_CL collinearity shape.
    let a = [1.0, 0.3, -2.0];
    let b = [0.2, 1.0, -0.4];
    let collinear: Vec<Vec<f64>> = (0..3)
        .map(|i| {
            (0..3)
                .map(|j| 3.0e5 * a[i] * a[j] + 1.0e5 * b[i] * b[j])
                .collect()
        })
        .collect();
    assert!(fixed_degenerate(&collinear));
    // The raw matrix's vanishing pivot is rounding noise of `+2.3e-10` at this scale, which an
    // absolute pivot test accepted; relative to its diagonal entry it is `1.9e-16` (issue #278).
    assert!(mantra_model::cholesky(&collinear).is_err());

    // Correlation 0.999999 between two coordinates on wildly different scales: condition
    // number ~1e13 in raw units, but full numerical rank (correlation pivot ~2e-6).
    let rho = 0.999_999;
    let (s1, s2) = (1.0e6_f64.sqrt(), 1.0e-3_f64.sqrt());
    let ill_conditioned = vec![vec![s1 * s1, rho * s1 * s2], vec![rho * s1 * s2, s2 * s2]];
    assert!(!fixed_degenerate(&ill_conditioned));
    let rank = fixed_effect_metric_rank_diagnostic(&ill_conditioned, &unit_free(2));
    assert!(rank.min_correlation_pivot > 1e-6 && rank.min_correlation_pivot < 1e-5);

    assert!(!fixed_degenerate(&[vec![2.0, 0.5], vec![0.5, 1.0]]));
}

/// Issue #200: the residual-metric fallback must trigger on an exactly-zero (or non-finite)
/// diagonal entry, which the ridge would otherwise turn into a `1/metric_ridge` inverse metric,
/// and leave every ordinary positive block (however small next to another) on the expected
/// information.
#[test]
fn residual_metric_degeneracy_flags_only_an_uninformed_coordinate() {
    assert!(degenerate(&[vec![0.0]]));
    assert!(degenerate(&[vec![300.0, 0.0], vec![0.0, 0.0]]));
    assert!(degenerate(&[vec![f64::NAN]]));
    assert!(!degenerate(&[]));
    assert!(!degenerate(&[vec![2.0e-3]]));
    assert!(!degenerate(&[vec![4.0e5, 0.0], vec![0.0, 1.0e-2]]));
}

/// Issue #81 axis 3 phase 11: `omega_expected_information_metric` must not leave a degenerate
/// (near-zero) diagonal entry for an Omega coordinate touching a random effect referenced only
/// by a residual-effect binding (zero mean sensitivity) — the exact bug found while scoping
/// this phase (`Rtr`'s trust-region step froze every other coordinate once the metric ridge
/// turned that exact zero into a near-zero divisor). `ETA_SIGMA` here drives nothing structural
/// at all; only `ETA_CL` drives `CL_i`.
#[test]
fn omega_metric_is_not_degenerate_for_a_residual_only_random_effect() {
    use mantra_data::{DoseAdministration, EventKind, EventRecord};
    use mantra_model::{
        AdministrationRoute, Endpoint, Expression, IndividualParameter, ObservationLikelihood,
        ParameterRole, PopulationParameter, PredictionSource, RandomEffectBlock, RandomEffectLevel,
        ResidualEffectBinding, StructuralComponent, Unit,
    };
    use std::collections::BTreeMap;

    let model = ScientificModel {
        unit_definitions: None,
        parameter_relations: Vec::new(),
        model_events: Vec::new(),
        model_event_registers: Vec::new(),
        hidden_markov_chains: Vec::new(),
        networks: Vec::new(),
        spatial_fields: Vec::new(),
        id: SemanticId("omega-metric-residual-only-test".into()),
        parameters: vec![
            PopulationParameter {
                id: SemanticId("CL".into()),
                value: 4.0,
                unit: Unit::new("L/h").unwrap(),
                domain: ParameterDomain::Positive,
                role: ParameterRole::Structural,
            },
            PopulationParameter {
                id: SemanticId("V".into()),
                value: 20.0,
                unit: Unit::new("L").unwrap(),
                domain: ParameterDomain::Positive,
                role: ParameterRole::Structural,
            },
            PopulationParameter {
                id: SemanticId("SIGMA_PROP".into()),
                value: 0.15,
                unit: Unit::new("1").unwrap(),
                domain: ParameterDomain::Nonnegative,
                role: ParameterRole::Residual,
            },
        ],
        random_effects: vec![RandomEffectBlock {
            id: SemanticId("IIV".into()),
            effects: vec![SemanticId("ETA_CL".into()), SemanticId("ETA_SIGMA".into())],
            covariance: vec![vec![0.25, 0.0], vec![0.0, 0.2]],
            level: RandomEffectLevel::Subject,
            same: Vec::new(),
            covariance_cholesky: None,
            structure: None,
        }],
        individual_parameters: vec![
            IndividualParameter {
                id: SemanticId("CL_i".into()),
                unit: Unit::new("L/h").unwrap(),
                expression: Expression::Multiply {
                    args: vec![
                        Expression::Fixed {
                            id: SemanticId("CL".into()),
                        },
                        Expression::Exp {
                            arg: Box::new(Expression::RandomEffect {
                                id: SemanticId("ETA_CL".into()),
                            }),
                        },
                    ],
                },
            },
            IndividualParameter {
                id: SemanticId("V_i".into()),
                unit: Unit::new("L").unwrap(),
                expression: Expression::Fixed {
                    id: SemanticId("V".into()),
                },
            },
        ],
        components: vec![StructuralComponent::OneCompartmentLinear {
            id: SemanticId("PK".into()),
            administration: Some(AdministrationRoute::IvBolus),
            routes: None,
            clearance: SemanticId("CL_i".into()),
            volume: SemanticId("V_i".into()),
            absorption_rate: None,
            initial_state: BTreeMap::new(),
        }],
        endpoints: vec![Endpoint {
            unit: None,
            id: SemanticId("DV".into()),
            component: SemanticId("PK".into()),
            prediction: PredictionSource::CentralConcentration,
            likelihood: ObservationLikelihood::ProportionalNormal {
                sigma_prop: SemanticId("SIGMA_PROP".into()),
            },
        }],
        covariates: Vec::new(),
        iov_lumped: Vec::new(),
        random_effect_transforms: Vec::new(),
        bounded_variability: Vec::new(),
        frem: None,
        processed_values: Vec::new(),
        residual_effects: vec![ResidualEffectBinding {
            id: SemanticId("ROG_SIGMA_PROP".into()),
            scale: SemanticId("SIGMA_PROP".into()),
            effect: SemanticId("ETA_SIGMA".into()),
        }],
        dose_values: None,
        population_mixture: None,
        gauss_hermite_cohort: None,
        interface: None,
    }
    .compile()
    .unwrap();

    let dose = |id: &str, row: usize| EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId(id.into()),
        time: 0.0,
        order: Some(0),
        source_row: row,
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
    let observe = |id: &str, row: usize, time: f64, value: f64| EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId(id.into()),
        time,
        order: None,
        source_row: row,
        event: EventKind::Observation { value },
    };
    let mut subjects = Vec::new();
    for i in 0..8 {
        let id = format!("s{i}");
        let dv = 2.5 + 0.1 * (i as f64);
        subjects.push(mantra_data::SubjectEvents {
            subject: SubjectId(id.clone()),
            events: vec![
                dose(&id, 0),
                observe(&id, 1, 1.0, dv),
                observe(&id, 2, 4.0, dv * 0.6),
            ],
        });
    }
    let total_records = subjects.iter().map(|s| s.events.len()).sum();
    let population = mantra_data::SegmentedPopulation {
        subjects,
        total_records,
        declarations: Default::default(),
    };

    let policy = RuntimePolicy::default();
    let values = omega_expected_information_metric(
        &model,
        &population,
        &policy,
        mantra_model::MarginalApproximation::LaplaceContinuous,
        1e-4,
        None,
    )
    .unwrap();
    assert!(
        !expected_information_metric_is_degenerate(
            &values,
            &covariance_chart_units(&model.free_omega_matrix())
        ),
        "expected the empirical-score fallback to produce a non-degenerate Omega metric, got \
         {values:?}"
    );
    let assemblies = OMEGA_METRIC_ASSEMBLIES.with(|c| *c.borrow());
    assert_eq!(
        assemblies,
        BlockMetricAssemblies {
            empirical: 1,
            ..BlockMetricAssemblies::NONE
        },
        "expected exactly one empirical-score fallback assembly"
    );
}

thread_local! {
    static CHOOSER_ASSEMBLIES: std::cell::RefCell<BlockMetricAssemblies> =
        const { std::cell::RefCell::new(BlockMetricAssemblies::NONE) };
}

/// Issue #272: the empirical-score block replaces a degenerate expected-information block only
/// where it informs a coordinate the expectation does not. A coordinate neither block informs
/// (a variance going to zero) leaves the expected block in place; the rule c9347b6d shipped
/// replaced it whenever the expected block was degenerate, whatever the scores held.
#[test]
fn empirical_block_replaces_the_expected_one_only_where_it_repairs_it() {
    let reset = || CHOOSER_ASSEMBLIES.with(|c| *c.borrow_mut() = BlockMetricAssemblies::NONE);
    let counts = || CHOOSER_ASSEMBLIES.with(|c| *c.borrow());
    let choose = |expected: &[Vec<f64>], empirical: &[Vec<f64>]| {
        expected_block_or_empirical_repair(
            expected.to_vec(),
            &unit_free(expected.len()),
            &CHOOSER_ASSEMBLIES,
            || Ok(empirical.to_vec()),
        )
        .unwrap()
    };

    // Every coordinate informed: the scores are not even computed.
    reset();
    let informed = vec![vec![300.0, 1.0], vec![1.0, 2.0]];
    let chosen = expected_block_or_empirical_repair(
        informed.clone(),
        &unit_free(2),
        &CHOOSER_ASSEMBLIES,
        || panic!("the empirical block is not needed for an informed expected block"),
    )
    .unwrap();
    assert_eq!(chosen, informed);
    assert_eq!(counts().expected, 1);

    // A structural zero the scores do see (issues #200, #81): replaced.
    reset();
    let structural_zero = vec![vec![300.0, 0.0], vec![0.0, 0.0]];
    let seen_by_scores = vec![vec![250.0, 3.0], vec![3.0, 40.0]];
    assert_eq!(choose(&structural_zero, &seen_by_scores), seen_by_scores);
    assert_eq!(counts().empirical, 1);

    // A collapsing variance: both blocks decay together, so the expected block stays.
    reset();
    let collapsing = vec![vec![3.5e3, 0.0], vec![0.0, 1.8e-14]];
    let scores_decay_too = vec![vec![1.6e3, 0.0], vec![0.0, 1.6e-13]];
    assert_eq!(choose(&collapsing, &scores_decay_too), collapsing);
    assert_eq!(counts().expected_uninformed, 1);
    assert_eq!(counts().empirical, 0);

    // Two uninformed coordinates of which the scores repair one: replaced.
    reset();
    let two_uninformed = vec![
        vec![3.5e3, 0.0, 0.0],
        vec![0.0, 0.0, 0.0],
        vec![0.0, 0.0, 1.8e-14],
    ];
    let one_repaired = vec![
        vec![1.6e3, 0.0, 0.0],
        vec![0.0, 40.0, 0.0],
        vec![0.0, 0.0, 1.6e-13],
    ];
    assert_eq!(choose(&two_uninformed, &one_repaired), one_repaired);
    assert_eq!(counts().empirical, 1);
}

/// Issue #272, on a model: an Omega whose `ETA_V` variance has collapsed has an expected-
/// information entry of rounding size for that log-Cholesky coordinate, and the empirical scores
/// carry nothing there either, so the Omega metric block is the expected information. Issue
/// #280: that one coordinate's own entry is then the information the random effects would carry
/// if observed — for the log of the last Cholesky pivot, `(N/2) tr(S S)` with `S = 2 e e^T`, so
/// `2 N` — and no other entry of the block moves.
#[test]
fn omega_metric_keeps_expected_information_at_a_collapsed_variance() {
    let model = iv_model(
        TRUTH_CL,
        TRUTH_V,
        [[0.09, 0.0], [0.0, 1e-11]],
        TRUTH_SIGMA_ADD,
    );
    let population = truth_population();
    let policy = RuntimePolicy::default();
    let approximation = mantra_model::MarginalApproximation::LaplaceContinuous;

    let expected = mantra_information::expected_information_omega_log_cholesky_metric_cached(
        &model,
        &population,
        &policy,
        1e-4,
        None,
    )
    .unwrap()
    .values;
    let empirical =
        empirical_score_omega_metric(&model, &population, &policy, approximation, 1e-4, None)
            .unwrap();
    let collapsed = expected.len() - 1;
    let units = covariance_chart_units(&model.free_omega_matrix());
    assert_eq!(uninformed_coordinates(&expected, &units), vec![collapsed]);
    assert_eq!(uninformed_coordinates(&empirical, &units), vec![collapsed]);

    OMEGA_METRIC_ASSEMBLIES.with(|c| *c.borrow_mut() = BlockMetricAssemblies::NONE);
    let values =
        omega_expected_information_metric(&model, &population, &policy, approximation, 1e-4, None)
            .unwrap();
    let subjects = population.subjects.len() as f64;
    assert!(
        (values[collapsed][collapsed] - 2.0 * subjects).abs() < 1e-9 * subjects,
        "the collapsed coordinate's entry should be 2 N = {}, got {}",
        2.0 * subjects,
        values[collapsed][collapsed]
    );
    let mut rest = values.clone();
    rest[collapsed][collapsed] = expected[collapsed][collapsed];
    assert_eq!(rest, expected);
    assert_eq!(
        OMEGA_METRIC_ASSEMBLIES.with(|c| *c.borrow()),
        BlockMetricAssemblies {
            expected_uninformed: 1,
            ..BlockMetricAssemblies::NONE
        }
    );
}

/// Issue #278: the closed form the occasion fitter gives an uninformed Pi or Rho coordinate is
/// the quantity the Omega block has taken since issue #280, which comes from the whitened chart
/// derivatives instead. Scaling one effect's units leaves a logged diagonal's entry alone and
/// scales a strict-lower one by the inverse square of its row's unit, which is what its chart
/// unit undoes.
#[test]
fn the_effect_information_of_a_factor_is_the_omega_block_s_and_unit_free_in_chart_units() {
    let lower = vec![vec![0.3, 0.0], vec![0.05, 0.2]];
    let model = iv_model(
        TRUTH_CL,
        TRUTH_V,
        [[0.05, 0.0], [0.0, 0.05]],
        TRUTH_SIGMA_ADD,
    )
    .with_omega_factor(&lower)
    .unwrap();
    let subjects = 7;
    let closed = covariance_random_effect_information(&lower, subjects);
    let whitened = random_effect_information_diagonal(&model, subjects).unwrap();
    assert_eq!(closed.len(), whitened.len());
    for (c, (a, b)) in closed.iter().zip(&whitened).enumerate() {
        assert!(
            (a - b).abs() <= 1e-12 * b.abs(),
            "coordinate {c}: {a} vs {b}"
        );
    }
    // Not the count times a constant: the off-diagonal factor entry is in it.
    assert!((closed[0] - 2.0 * subjects as f64).abs() > 0.1);

    let in_chart_units = |lower: &[Vec<f64>]| {
        let covariance = mantra_model::covariance_from_lower(lower);
        covariance_random_effect_information(lower, subjects)
            .into_iter()
            .zip(covariance_chart_units(&covariance))
            .map(|(value, unit)| unit.in_chart_units(value).unwrap())
            .collect::<Vec<_>>()
    };
    let reference = in_chart_units(&lower);
    for exponent in [-40, 40] {
        let unit = 2.0_f64.powi(exponent);
        // The second effect written in other units: its row of the factor scales.
        let scaled = vec![
            lower[0].clone(),
            lower[1].iter().map(|v| v * unit).collect(),
        ];
        assert_eq!(in_chart_units(&scaled), reference, "2^{exponent}");
    }
}

/// The default `Auto` must reproduce the historical eta=0 fit bit for bit on a model whose
/// eta=0 fixed block has full rank — same objective, model, trace, diagnostics, and metric
/// description (no switch happened, so nothing to declare).
#[test]
fn auto_fixed_effect_metric_is_bitwise_identical_to_eta_zero_on_a_full_rank_model() {
    let etas = [
        (0.1, -0.05),
        (-0.08, 0.12),
        (0.05, 0.03),
        (-0.15, -0.02),
        (0.02, 0.09),
    ];
    let noise = [0.1, -0.2, 0.3, -0.1, 0.2];
    let population = synthetic_population(4.0, 20.0, &etas, 0.5, &noise);
    let initial = iv_model(3.5, 22.0, [[0.05, 0.0], [0.0, 0.05]], 0.6);
    let policy = RuntimePolicy::default();
    for optimizer in [OptimizerKind::Rtr, OptimizerKind::NaturalGradient] {
        let run = |metric| {
            let config = FitConfig {
                max_iterations: 3,
                fixed_effect_metric: metric,
                ..FitConfig::default()
            };
            fit_with_optimizer(optimizer, &initial, &population, &policy, &config).unwrap()
        };
        assert_eq!(FixedEffectMetric::default(), FixedEffectMetric::Auto);
        let eta_zero = run(FixedEffectMetric::EtaZeroExpected);
        let auto = run(FixedEffectMetric::Auto);
        assert_eq!(eta_zero.objective.to_bits(), auto.objective.to_bits());
        assert_eq!(eta_zero.model, auto.model);
        assert_eq!(eta_zero.iterations, auto.iterations);
        assert_eq!(eta_zero.boundary_diagnostics, auto.boundary_diagnostics);
        assert_eq!(eta_zero.metric, auto.metric);
        assert!(!auto.metric.contains("overridden"));
    }
}

/// Issue #190: on a declared-transform model the eta=0 fixed block is rank-deficient, so
/// `Auto` must switch to conditional Gauss-Newton and say so in the fit's diagnostics and
/// metric description — never silently.
#[test]
fn auto_fixed_effect_metric_switches_on_a_transform_model_and_reports_it() {
    let (plan, population) = box_cox_declared_fixture(24);
    let config = FitConfig {
        max_iterations: 2,
        fixed_effect_metric: FixedEffectMetric::Auto,
        ..FitConfig::default()
    };
    let fit = fit_with_optimizer(
        OptimizerKind::Rtr,
        &plan,
        &population,
        &RuntimePolicy::default(),
        &config,
    )
    .unwrap();
    // How the fit's metric was built is provenance, never a boundary finding (issue #390).
    assert!(
        fit.fit_metric_provenance
            .iter()
            .any(|d| d.contains("fixed_effect_metric = Auto replaced"))
            && !fit
                .boundary_diagnostics
                .iter()
                .any(|d| d.contains("fixed_effect_metric = Auto replaced")),
        "{:?} {:?}",
        fit.fit_metric_provenance,
        fit.boundary_diagnostics
    );
    assert!(fit
        .metric
        .contains("auto: individual_expected_fim_at_eta_zero"));
}

/// Issue #190's failure mode, in miniature. Under the eta=0 fixed block the Riemannian gradient
/// of a `box_cox` model was almost entirely along the uninformed shape coordinate, which the
/// metric ridge had lifted by `1e-6`, and RTR's curvature-disagreement fallback fired on every
/// iteration. That coordinate is on the identity chart of a real-domain parameter and has no unit
/// a ridge could lift it in (issue #278), so the block is now refused by name when it is asked
/// for, with the remedy; the conditional Gauss-Newton block lets tCG run and lowers the
/// objective from the same start.
#[test]
#[ignore = "heavy: run with just check-heavy"]
fn conditional_gauss_newton_fixed_metric_unblocks_rtr_on_a_transform_model() {
    let (plan, population) = box_cox_declared_fixture(24);
    let run = |metric| {
        let config = FitConfig {
            max_iterations: 4,
            fixed_effect_metric: metric,
            ..FitConfig::default()
        };
        fit_with_optimizer(
            OptimizerKind::Rtr,
            &plan,
            &population,
            &RuntimePolicy::default(),
            &config,
        )
    };
    let refused = run(FixedEffectMetric::EtaZeroExpected)
        .expect_err("the eta=0 block has no information on the shape parameter")
        .to_string();
    assert!(
        refused.contains("carries no information on `ETA_CL_LAMBDA`")
            && refused.contains("conditional-gauss-newton"),
        "{refused}"
    );
    let gauss_newton = run(FixedEffectMetric::ConditionalGaussNewton).unwrap();
    let fallback_flags: Vec<bool> = gauss_newton
        .iterations
        .iter()
        .filter_map(|iteration| iteration.used_curvature_fallback)
        .collect();
    assert!(!fallback_flags.is_empty() && fallback_flags.iter().all(|used| !*used));
    let start = gauss_newton.iterations[0].objective;
    assert!(
        gauss_newton.objective < start - 1e-3,
        "conditional Gauss-Newton {} from {start}",
        gauss_newton.objective
    );
}

/// A non-default fixed-effect metric is rejected, not silently ignored, by every optimizer
/// without a Fisher-type fixed-effect metric block.
#[test]
fn fixed_effect_metric_is_rejected_for_optimizers_without_a_fisher_block() {
    let etas = [(0.1, -0.05), (-0.08, 0.12), (0.05, 0.03)];
    let noise = [0.1, -0.2, 0.3];
    let population = synthetic_population(4.0, 20.0, &etas, 0.5, &noise);
    let initial = iv_model(3.5, 22.0, [[0.05, 0.0], [0.0, 0.05]], 0.6);
    let config = FitConfig {
        max_iterations: 1,
        fixed_effect_metric: FixedEffectMetric::ConditionalGaussNewton,
        ..FitConfig::default()
    };
    // The catalog states which optimizers have the block; the entry points must agree with
    // it in both directions, so neither a new optimizer nor a moved validator can drift.
    for optimizer in OptimizerKind::ALL {
        // The first-order recovery step optimizes another objective and returns a stage
        // result, not a marginal fit (issue #305; `tests/first_order_recovery.rs`).
        if !optimizer.fits_marginal_objective() {
            continue;
        }
        // A penalized fit needs coefficients to penalize (issue #368): `tests/group_lasso_catalog.rs`.
        if optimizer.is_penalized() {
            continue;
        }
        let config = crate::global_search::probe_config(optimizer, &initial, &config);
        let outcome = fit_with_optimizer(
            optimizer,
            &initial,
            &population,
            &RuntimePolicy::default(),
            &config,
        );
        let polish = config
            .global_search
            .as_deref()
            .and_then(|request| request.polish.as_ref())
            .map(|polish| polish.optimizer);
        if let Some(polish) = polish {
            // A polished search (multistart's local fits are its polish) checks the block against
            // its polish optimizer, which takes it (issue #306).
            assert!(polish.spec().fisher_fixed_effect_metric);
            assert!(outcome.is_ok(), "{optimizer:?}: {:?}", outcome.err());
            continue;
        }
        if optimizer.is_population_search() {
            // An unpolished search takes no local step: the declared metric block is refused as
            // one it would drop (issue #306).
            match outcome {
                Err(MantraError::Validation(message)) => assert!(
                    message.contains("fixed_effect_metric")
                        && message.contains(optimizer.spec().entry_point),
                    "{optimizer:?}: {message}"
                ),
                other => panic!("{optimizer:?}: expected a rejection, got {other:?}"),
            }
            continue;
        }
        if optimizer.spec().fisher_fixed_effect_metric {
            assert!(outcome.is_ok(), "{optimizer:?}: {:?}", outcome.err());
            continue;
        }
        match outcome {
            Err(MantraError::Validation(message)) => {
                assert!(
                    message.contains("issue #190")
                        && message.contains(optimizer.spec().entry_point),
                    "{optimizer:?}: {message}"
                )
            }
            other => panic!("{optimizer:?}: expected a rejection, got {other:?}"),
        }
    }
}

/// The conditional Gauss-Newton block is assembled with the same deterministic per-subject
/// reduction as every other operator, so a fit using it stays bitwise identical across
/// thread counts.
#[test]
fn conditional_gauss_newton_fixed_metric_is_bitwise_identical_across_thread_counts() {
    let etas = [
        (0.1, -0.05),
        (-0.08, 0.12),
        (0.05, 0.03),
        (-0.15, -0.02),
        (0.02, 0.09),
    ];
    let noise = [0.1, -0.2, 0.3, -0.1, 0.2];
    let population = synthetic_population(4.0, 20.0, &etas, 0.5, &noise);
    let initial = iv_model(3.5, 22.0, [[0.05, 0.0], [0.0, 0.05]], 0.6);
    let config = FitConfig {
        max_iterations: 2,
        fixed_effect_metric: FixedEffectMetric::ConditionalGaussNewton,
        ..FitConfig::default()
    };
    let run = |threads| {
        let policy = RuntimePolicy {
            num_threads: Some(threads),
            ..RuntimePolicy::default()
        };
        fit_with_optimizer(OptimizerKind::Rtr, &initial, &population, &policy, &config).unwrap()
    };
    let one = run(1);
    let four = run(4);
    assert_eq!(one.objective.to_bits(), four.objective.to_bits());
    assert_eq!(one.model, four.model);
    assert_eq!(one.iterations, four.iterations);
}

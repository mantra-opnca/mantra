//! Issue #85: the score test at a null point, against an independent oracle and under the
//! mutations it must catch.
//!
//! - **Oracle** (linear-Gaussian, Laplace exact): the score, the efficient information and the
//!   statistic of `B = 0` in `r_i = R exp(B (C_i - ref)) + eta_i` match `mantra-reference`'s dense
//!   jet elimination and Gauss-Jordan quadratic forms at a point that is *not* the fitted null, so
//!   the nuisance projection does real work. Testing against `H_psi,psi` instead of the Schur
//!   complement, or dropping the projection of the nuisance score, moves the statistic by far more
//!   than the tolerance (asserted, so the fixture keeps discriminating).
//! - **Reference invariance**: moving the covariate's reference value adds a multiple of the
//!   `R` direction to the tested tangent; the efficient statistic does not move, the naive one does.
//! - **Robust statistic**: the subjects' efficient scores sum to the efficient score, and the
//!   robust statistic never exceeds the subject count.
//! - Named refusals: an excluded log-determinant Hessian, an unknown or held coordinate, an
//!   occasion-level plan.

use mantra_data::{load_event_document, SegmentedPopulation};
use mantra_information::score_test::{
    score_test, ScoreInformationForm, ScoreTestPartition, SCORE_TEST_REFERENCE_DISTRIBUTION,
};
use mantra_model::MarginalApproximation;

const SCORE_TEST_OBJECTIVE: &str = "LaplaceContinuous";

/// The single-level `LaplaceContinuous` score test.
fn laplace_score_test(
    model: &mantra_model::ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    partition: &ScoreTestPartition,
    form: &ScoreInformationForm,
    cache: Option<&mantra_engine::SubjectModeCache>,
) -> mantra_types::Result<mantra_information::score_test::ScoreTestEvaluation> {
    score_test(
        model,
        population,
        policy,
        partition,
        form,
        &MarginalApproximation::LaplaceContinuous,
        cache,
    )
}
use mantra_model::{load_model_package, ExecutableModelPlan, LogDetHessianModel, RuntimePolicy};
use mantra_reference::jet::Jet3;
use mantra_reference::score_test::{
    reference_gaussian_population_nll_jet, reference_score_test, ReferenceGaussianSubject,
};
use mantra_types::math;
use serde_json::{json, Value};

const DOSE: f64 = 10.0;

/// A point `(R, SIG, OMEGA2)` of the null model.
#[derive(Clone, Copy)]
struct Point {
    r: f64,
    sig: f64,
    omega2: f64,
}

/// `(subject, covariate, [(time, value)])`: simulated (numpy, seed 85) from `R = 1.5`,
/// `B = 0.004`, `omega = 0.5`, `sigma = 0.7`, a weak effect, so the null is a regular point.
/// `(time, value)` observations of one subject.
type Observations = Vec<(f64, f64)>;

fn subjects() -> Vec<(&'static str, f64, Observations)> {
    vec![
        (
            "s1",
            52.0,
            vec![(1.0, 11.266), (2.0, 13.437), (4.0, 17.529)],
        ),
        (
            "s2",
            61.0,
            vec![(1.0, 11.667), (3.0, 14.496), (5.0, 17.188)],
        ),
        (
            "s3",
            70.0,
            vec![(0.5, 10.278), (2.0, 12.213), (6.0, 16.037)],
        ),
        (
            "s4",
            83.0,
            vec![(1.0, 12.307), (2.5, 12.163), (4.0, 13.011)],
        ),
        (
            "s5",
            95.0,
            vec![(1.5, 11.084), (3.0, 12.176), (5.0, 16.309)],
        ),
        ("s6", 66.0, vec![(2.0, 12.776), (4.0, 17.398)]),
        (
            "s7",
            77.0,
            vec![(1.0, 12.363), (3.0, 14.525), (6.0, 20.737)],
        ),
        ("s8", 58.0, vec![(0.5, 9.877), (1.5, 11.13), (4.5, 15.386)]),
    ]
}

fn model(reference: f64, at: Point) -> ExecutableModelPlan {
    compile_document(document(reference, at))
}

fn compile_document(document: Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn document(reference: f64, at: Point) -> Value {
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "score-test-linear-gaussian",
            "parameters": [
                {"id": "R", "value": at.r, "unit": {"symbol": "1"}, "domain": "real", "role": "structural"},
                {"id": "B", "value": 0.0, "unit": {"symbol": "1"}, "domain": "real", "role": "structural"},
                {"id": "SIG", "value": at.sig, "unit": {"symbol": "1"}, "domain": "positive", "role": "residual"}
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA"], "covariance": [[at.omega2]]}],
            "individual_parameters": [
                {"id": "r_i", "unit": {"symbol": "1"}, "expression": {"op": "add", "args": [
                    {"op": "multiply", "args": [
                        {"op": "fixed", "id": "R"},
                        {"op": "exp", "arg": {"op": "multiply", "args": [
                            {"op": "fixed", "id": "B"},
                            {"op": "subtract", "left": {"op": "covariate", "id": "C"},
                             "right": {"op": "constant", "value": reference}}]}}]},
                    {"op": "random_effect", "id": "ETA"}]}}
            ],
            "components": [{
                "kind": "generic_ode", "id": "PK", "compartments": ["Central"],
                "derivatives": [{"op": "individual", "id": "r_i"}],
                "dosing": {"mode": "direct", "dose_compartment": "Central"}
            }],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": {"compartment": {"id": "Central"}},
                "likelihood": {"kind": "additive_normal", "sigma_add": "SIG"}}]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    })
}

fn population() -> SegmentedPopulation {
    let mut records: Vec<Value> = Vec::new();
    let mut row = 0;
    for (subject, covariate, observations) in subjects() {
        records.push(
            json!({"subject": subject, "time": 0.0, "source_row": row, "kind": "dose",
            "administration": "iv", "amount": DOSE}),
        );
        row += 1;
        records.push(json!({"subject": subject, "time": 0.0, "source_row": row,
            "kind": "covariate_value", "covariate": "C", "value": covariate}));
        row += 1;
        for (time, value) in observations {
            records.push(json!({"subject": subject, "time": time, "source_row": row,
                "kind": "observation", "value": value}));
            row += 1;
        }
    }
    let document = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "covariates": [{"id": "C", "value": {"type": "numeric", "unit": "kg", "lower": 1.0},
            "missingness": {"policy": "forbidden"}}],
        "records": records
    });
    let loaded = load_event_document(&serde_json::to_vec(&document).unwrap()).unwrap();
    mantra_data::compile_event_document(&loaded.document).unwrap()
}

fn plan_for(reference: f64) -> ExecutableModelPlan {
    plan_at(reference, null_point(reference))
}

fn plan_at(reference: f64, at: Point) -> ExecutableModelPlan {
    mantra_engine::covariates::bind_series_backed_covariates(
        model(reference, at),
        &population().declarations,
    )
    .unwrap()
}

fn policy() -> RuntimePolicy {
    RuntimePolicy {
        eta_tolerance: 1e-12,
        eta_max_iterations: 400,
        ..RuntimePolicy::default()
    }
}

fn tested() -> ScoreTestPartition {
    ScoreTestPartition::tested(vec!["B".into()])
}

/// The oracle's `(score, Hessian)` over `[R, B, ln SIG, ln omega]` at `B = 0`.
fn oracle(reference: f64, at: Point) -> (Vec<f64>, Vec<Vec<f64>>) {
    let m = 4;
    let x = [at.r, 0.0, math::ln(at.sig), 0.5 * math::ln(at.omega2)];
    let r = Jet3::variable(m, 0, x[0]);
    let b = Jet3::variable(m, 1, x[1]);
    let sigma = Jet3::variable(m, 2, x[2]).exp();
    let omega = Jet3::variable(m, 3, x[3]).exp();
    let reference_subjects: Vec<ReferenceGaussianSubject> = subjects()
        .into_iter()
        .map(|(_, covariate, observations)| {
            let typical = r.mul(&b.scale(covariate - reference).exp());
            ReferenceGaussianSubject {
                y: observations.iter().map(|o| o.1).collect(),
                mean: observations
                    .iter()
                    .map(|&(t, _)| typical.scale(t).add_constant(DOSE))
                    .collect(),
                residual_variance: observations.iter().map(|_| sigma.mul(&sigma)).collect(),
                z: observations
                    .iter()
                    .map(|&(t, _)| Jet3::constant(m, t))
                    .collect(),
                latent_variance: omega.mul(&omega),
            }
        })
        .collect();
    let nll = reference_gaussian_population_nll_jet(&reference_subjects);
    let score = nll.g.iter().map(|g| -g).collect();
    let hessian = (0..m)
        .map(|i| (0..m).map(|j| nll.h_at(i, j)).collect())
        .collect();
    (score, hessian)
}

/// The fitted null moved off the fit along `R`: a regular point near the fit where the nuisance
/// score is not zero, so the agreement rests on the projection.
fn null_point(reference: f64) -> Point {
    let mut at = fitted_null(reference);
    at.r *= 1.01;
    at
}

/// The null fitted by the oracle's own Newton steps over `(R, ln SIG, ln omega)` at `B = 0`.
fn fitted_null(reference: f64) -> Point {
    let mut at = Point {
        r: 1.5,
        sig: 0.7,
        omega2: 0.25,
    };
    let nuisance = [0usize, 2, 3];
    for _ in 0..50 {
        let (score, hessian) = oracle(reference, at);
        let h: Vec<Vec<f64>> = nuisance
            .iter()
            .map(|&i| nuisance.iter().map(|&j| hessian[i][j]).collect())
            .collect();
        let g: Vec<f64> = nuisance.iter().map(|&i| score[i]).collect();
        let lower = mantra_model::cholesky(&h).unwrap();
        let step = mantra_engine::solve_cholesky(&lower, &g).unwrap();
        at.r += step[0];
        at.sig *= math::exp(step[1]);
        at.omega2 *= math::exp(2.0 * step[2]);
    }
    at
}

fn relative(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(1e-300)
}

#[test]
fn the_score_test_matches_the_independent_oracle_away_from_the_fitted_null() {
    let reference = 70.0;
    let evaluation = laplace_score_test(
        &plan_for(reference),
        &population(),
        &policy(),
        &tested(),
        &ScoreInformationForm::ObservedHessian,
        None,
    )
    .unwrap();
    assert!(evaluation.failed_subjects.is_empty());
    let result = evaluation.result.unwrap();
    assert_eq!(result.declaration.objective, SCORE_TEST_OBJECTIVE);
    assert_eq!(
        result.declaration.reference_distribution,
        SCORE_TEST_REFERENCE_DISTRIBUTION
    );
    assert_eq!(result.tested, vec!["B".to_string()]);
    assert_eq!(result.nuisance.len(), 3);
    assert_eq!(result.degrees_of_freedom, 1);

    let (score, hessian) = oracle(reference, null_point(reference));
    let (statistic, efficient_information) = reference_score_test(&score, &hessian, &[1]).unwrap();
    assert!(
        relative(result.score[0], score[1]) < 1e-7,
        "{} {}",
        result.score[0],
        score[1]
    );
    assert!(
        relative(
            result.efficient_information[0][0],
            efficient_information[0][0]
        ) < 1e-7
    );
    let t = result.statistic.unwrap();
    assert!(relative(t, statistic) < 1e-7, "{t} {statistic}");
    // The null point is off the fit: the nuisance score is not zero, so the projection is what
    // the agreement rests on.
    assert!(
        result.nuisance_stationarity > 1e-3,
        "{}",
        result.nuisance_stationarity
    );
    // Mutants: the raw tested score against H_psi,psi, or the raw score against the Schur
    // complement.
    let naive = score[1] * score[1] / hessian[1][1];
    let unprojected = score[1] * score[1] / efficient_information[0][0];
    assert!(relative(naive, statistic) > 0.1, "{naive} {statistic}");
    assert!(
        relative(unprojected, statistic) > 1e-2,
        "{unprojected} {statistic}"
    );
    let p = result.p_value.unwrap();
    assert!((p - mantra_model::chi_square::sf(t, 1)).abs() < 1e-15);
}

#[test]
fn the_efficient_statistic_does_not_depend_on_the_covariates_reference_value() {
    // At the fitted null (where `B = 0` makes the reference irrelevant to the model itself):
    // off the fit, a change of reference is a nonlinear change of chart that mixes `B` into `R`,
    // and the observed Hessian is not a tensor where the gradient is not zero.
    let null = fitted_null(70.0);
    let at = |reference: f64| {
        laplace_score_test(
            &plan_at(reference, null),
            &population(),
            &policy(),
            &tested(),
            &ScoreInformationForm::ObservedHessian,
            None,
        )
        .unwrap()
        .result
        .unwrap()
    };
    let (centred, shifted) = (at(70.0), at(40.0));
    assert!(
        relative(shifted.statistic.unwrap(), centred.statistic.unwrap()) < 1e-8,
        "{:?} {:?}",
        shifted.statistic,
        centred.statistic
    );
    // `H_BB` moves with the reference (it carries `(C - ref)^2`): a statistic read against it
    // instead of the Schur complement would move.
    let naive = |reference: f64| {
        let (score, hessian) = oracle(reference, null);
        score[1] * score[1] / hessian[1][1]
    };
    assert!(
        relative(naive(40.0), naive(70.0)) > 0.1,
        "{} {}",
        naive(40.0),
        naive(70.0)
    );
}

#[test]
fn the_robust_statistic_is_built_from_the_subjects_efficient_scores() {
    let result = laplace_score_test(
        &plan_for(70.0),
        &population(),
        &policy(),
        &tested(),
        &ScoreInformationForm::ObservedHessian,
        None,
    )
    .unwrap()
    .result
    .unwrap();
    let robust = &result.robust;
    assert_eq!(robust.subjects, subjects().len());
    let t = robust.statistic.unwrap();
    assert!(t <= robust.subjects as f64 + 1e-12);
    // u^T V^-1 u for k = 1 is u^2 / sum u_i^2 = u^2 / V.
    let u = result.efficient_score[0];
    assert!(relative(t, u * u / robust.covariance[0][0]) < 1e-12);
}

#[test]
fn every_declared_information_names_itself() {
    let population = population();
    let plan = plan_for(70.0);
    let first_order = laplace_score_test(
        &plan,
        &population,
        &policy(),
        &tested(),
        &ScoreInformationForm::FirstOrderFisherRao {
            variant: mantra_information::first_order_marginal::FirstOrderInformationVariant::Full,
        },
        None,
    )
    .unwrap()
    .result
    .unwrap();
    assert!(first_order
        .declaration
        .information_kind
        .contains("first_order"));
    let observed = laplace_score_test(
        &plan,
        &population,
        &policy(),
        &tested(),
        &ScoreInformationForm::ObservedHessian,
        None,
    )
    .unwrap()
    .result
    .unwrap();
    // Same score, different information: different statistics, both finite.
    assert_eq!(first_order.efficient_score.len(), 1);
    assert!(first_order.statistic.unwrap().is_finite());
    assert!(first_order.efficient_information != observed.efficient_information);
}

#[test]
fn shapes_and_policies_outside_the_closure_are_refused_by_name() {
    let population = population();
    let plan = plan_for(70.0);
    let excluded = RuntimePolicy {
        logdet_hessian: LogDetHessianModel::Excluded,
        ..policy()
    };
    let message = laplace_score_test(
        &plan,
        &population,
        &excluded,
        &tested(),
        &ScoreInformationForm::ObservedHessian,
        None,
    )
    .unwrap_err()
    .to_string();
    assert!(
        message.contains("score_test") && message.contains("logdet_hessian"),
        "{message}"
    );
    let unknown = ScoreTestPartition::tested(vec!["NOT_A_COORDINATE".into()]);
    let message = laplace_score_test(
        &plan,
        &population,
        &policy(),
        &unknown,
        &ScoreInformationForm::ObservedHessian,
        None,
    )
    .unwrap_err()
    .to_string();
    assert!(message.contains("NOT_A_COORDINATE"), "{message}");

    let occasion = load_model_package(
        &std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/one_compartment_oral_iov_formulation.model.json"
        ))
        .unwrap(),
    )
    .unwrap()
    .package
    .compile()
    .unwrap();
    let message = laplace_score_test(
        &occasion,
        &population,
        &policy(),
        &tested(),
        &ScoreInformationForm::ObservedHessian,
        None,
    )
    .unwrap_err()
    .to_string();
    assert!(message.contains("score_test"), "{message}");
}

/// The exact expected information of the Gaussian marginal, `sum_i J_i^T C_i^-1 J_i +
/// (1/2) tr(C_i^-1 dC_a C_i^-1 dC_b)`, from the oracle's jets.
#[allow(clippy::needless_range_loop)]
fn exact_expected_information(reference: f64, at: Point) -> Vec<Vec<f64>> {
    let m = 4;
    let x = [at.r, 0.0, math::ln(at.sig), 0.5 * math::ln(at.omega2)];
    let r = Jet3::variable(m, 0, x[0]);
    let b = Jet3::variable(m, 1, x[1]);
    let sigma = Jet3::variable(m, 2, x[2]).exp();
    let omega = Jet3::variable(m, 3, x[3]).exp();
    let mut information = vec![vec![0.0; m]; m];
    for (_, covariate, observations) in subjects() {
        let typical = r.mul(&b.scale(covariate - reference).exp());
        let n = observations.len();
        let mean: Vec<Jet3> = observations
            .iter()
            .map(|&(t, _)| typical.scale(t).add_constant(DOSE))
            .collect();
        let covariance: Vec<Vec<Jet3>> = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| {
                        let shared = omega
                            .mul(&omega)
                            .scale(observations[i].0 * observations[j].0);
                        if i == j {
                            shared.add(&sigma.mul(&sigma))
                        } else {
                            shared
                        }
                    })
                    .collect()
            })
            .collect();
        let value = |k: Option<usize>| -> Vec<Vec<f64>> {
            covariance
                .iter()
                .map(|row| row.iter().map(|e| k.map_or(e.v, |k| e.g[k])).collect())
                .collect()
        };
        let lower = mantra_model::cholesky(&value(None)).unwrap();
        let inverse: Vec<Vec<f64>> = (0..n)
            .map(|k| {
                let mut unit = vec![0.0; n];
                unit[k] = 1.0;
                mantra_engine::solve_cholesky(&lower, &unit).unwrap()
            })
            .collect();
        let product = |p: &[Vec<f64>], q: &[Vec<f64>]| -> Vec<Vec<f64>> {
            (0..n)
                .map(|i| {
                    (0..n)
                        .map(|j| (0..n).map(|k| p[i][k] * q[k][j]).sum())
                        .collect()
                })
                .collect()
        };
        for a in 0..m {
            let pa = product(&inverse, &value(Some(a)));
            for c in 0..m {
                let pc = product(&inverse, &value(Some(c)));
                let mean_part: f64 = (0..n)
                    .map(|i| {
                        (0..n)
                            .map(|j| mean[i].g[a] * inverse[i][j] * mean[j].g[c])
                            .sum::<f64>()
                    })
                    .sum();
                let trace: f64 = (0..n)
                    .map(|i| (0..n).map(|k| pa[i][k] * pc[k][i]).sum::<f64>())
                    .sum();
                information[a][c] += mean_part + 0.5 * trace;
            }
        }
    }
    information
}

/// On a model linear in its random effect with normal residuals, the first-order marginal law is
/// exact, so the score test against the first-order information is the score test against the
/// exact expected information.
#[test]
fn the_first_order_form_is_the_exact_expected_information_of_a_linear_gaussian_marginal() {
    let reference = 70.0;
    let at = null_point(reference);
    let result = laplace_score_test(
        &plan_at(reference, at),
        &population(),
        &policy(),
        &tested(),
        &ScoreInformationForm::FirstOrderFisherRao {
            variant: mantra_information::first_order_marginal::FirstOrderInformationVariant::Full,
        },
        None,
    )
    .unwrap()
    .result
    .unwrap();
    let (score, _) = oracle(reference, at);
    let (statistic, efficient_information) =
        reference_score_test(&score, &exact_expected_information(reference, at), &[1]).unwrap();
    assert!(relative(result.statistic.unwrap(), statistic) < 1e-9);
    assert!(
        relative(
            result.efficient_information[0][0],
            efficient_information[0][0]
        ) < 1e-9
    );
}

/// The score outer product from the adjoint path equals the full closure's on the same virtual
/// subjects: two exact algorithms for each virtual subject's score.
#[test]
fn the_score_only_expected_information_equals_the_full_closures_score_outer_product() {
    use mantra_information::laplace_expected::{
        laplace_expected_information, laplace_expected_score_information, LaplaceDraws,
        LaplaceInformationForm,
    };
    let plan = plan_for(70.0);
    let population = population();
    let draws = LaplaceDraws {
        virtual_subjects: 4,
        seed: 85,
        run_id: None,
    };
    let full = laplace_expected_information(&plan, &population, &draws, 0.0, &policy()).unwrap();
    let score_only =
        laplace_expected_score_information(&plan, &population, &draws, 0.0, &policy()).unwrap();
    assert!(score_only.hessian.is_none() && score_only.hessian_standard_error.is_none());
    assert!(full.failures.is_empty() && score_only.failures.is_empty());
    let (a, b) = (full.score.unwrap(), score_only.score.unwrap());
    for (row_a, row_b) in a.iter().zip(&b) {
        for (x, y) in row_a.iter().zip(row_b) {
            assert!((x - y).abs() <= 1e-9 * x.abs().max(1.0), "{x} {y}");
        }
    }
    // The score test's score-outer-product form reads the adjoint path.
    let result = laplace_score_test(
        &plan,
        &population,
        &policy(),
        &tested(),
        &ScoreInformationForm::LaplaceExpected {
            form: LaplaceInformationForm::ScoreOuterProduct,
            draws,
            conditional_hessian_flag_below: 0.0,
            flagged_draws: Default::default(),
        },
        None,
    )
    .unwrap()
    .result
    .unwrap();
    assert!(result
        .declaration
        .information_expectation
        .contains("adjoint"));
    assert!(result.statistic.unwrap().is_finite());
}

fn bound(plan: ExecutableModelPlan) -> ExecutableModelPlan {
    mantra_engine::covariates::bind_series_backed_covariates(plan, &population().declarations)
        .unwrap()
}

/// Issue #300: on a model linear in its random effect, adaptive Gauss-Hermite quadrature is the
/// exact marginal as Laplace is, at every node count, so its score test (under its own objective's
/// name, against its own observed Hessian) is Laplace's.
#[test]
fn the_adaptive_gauss_hermite_score_test_is_laplaces_where_both_are_exact() {
    let plan = plan_for(70.0);
    let laplace = laplace_score_test(
        &plan,
        &population(),
        &policy(),
        &tested(),
        &ScoreInformationForm::ObservedHessian,
        None,
    )
    .unwrap()
    .result
    .unwrap();
    let agq = score_test(
        &plan,
        &population(),
        &policy(),
        &tested(),
        &ScoreInformationForm::ObservedHessian,
        &MarginalApproximation::from_nodes(3).unwrap(),
        None,
    )
    .unwrap()
    .result
    .unwrap();
    assert!(agq
        .declaration
        .objective
        .starts_with("AdaptiveGaussHermiteContinuous"));
    assert!(relative(agq.statistic.unwrap(), laplace.statistic.unwrap()) < 1e-7);
    // AGQ has no expected information here: refused by name, never substituted.
    let message = score_test(
        &plan,
        &population(),
        &policy(),
        &tested(),
        &mantra_screening_default_form(),
        &MarginalApproximation::from_nodes(3).unwrap(),
        None,
    )
    .unwrap_err()
    .to_string();
    assert!(
        message.contains("AdaptiveGaussHermiteContinuous"),
        "{message}"
    );
}

fn mantra_screening_default_form() -> ScoreInformationForm {
    ScoreInformationForm::LaplaceExpected {
        form: mantra_information::laplace_expected::LaplaceInformationForm::ScoreOuterProduct,
        draws: mantra_information::laplace_expected::LaplaceDraws {
            virtual_subjects: 4,
            seed: 85,
            run_id: None,
        },
        conditional_hessian_flag_below: 0.0,
        flagged_draws: Default::default(),
    }
}

/// Issue #300: a population mixture of two identical classes at fixed weights is the
/// single-level model, so its score test (through the class-marginalized closure) is the
/// single-level one, under either information it has.
#[test]
fn an_identical_class_mixture_scores_as_the_single_level_model() {
    let reference = 70.0;
    let at = null_point(reference);
    let mut mixed = document(reference, at);
    mixed["scientific_model"]["population_mixture"] = json!({
        "id": "COHORT",
        "classes": [{"id": "CLASS_A"}, {"id": "CLASS_B"}],
        "weights": {"kind": "fixed", "values": [0.3, 0.7]}
    });
    let mixture = bound(compile_document(mixed));
    let single = plan_at(reference, at);
    for form in [
        ScoreInformationForm::ObservedHessian,
        mantra_screening_default_form(),
    ] {
        let a = laplace_score_test(&mixture, &population(), &policy(), &tested(), &form, None)
            .unwrap()
            .result
            .unwrap();
        let b = laplace_score_test(&single, &population(), &policy(), &tested(), &form, None)
            .unwrap()
            .result
            .unwrap();
        // The score is the same closure's; the efficient score and statistic read the information.
        assert!(
            relative(a.score[0], b.score[0]) < 1e-10,
            "{:?} {:?}",
            a.score,
            b.score
        );
        if let ScoreInformationForm::ObservedHessian = form {
            assert!(relative(a.efficient_score[0], b.efficient_score[0]) < 1e-8);
            assert!(relative(a.statistic.unwrap(), b.statistic.unwrap()) < 1e-8);
        } else {
            // A different Monte Carlo operator over the same law (population replicates against
            // per-subject virtual draws): finite, not the same draws.
            assert!(a.statistic.unwrap().is_finite());
            assert!(a.declaration.information_kind.contains("monte_carlo"));
        }
    }
}

/// Issue #300: a declared approximation or policy the null's closure does not have is refused by
/// name before anything is evaluated: AGQ for an occasion-level null (it has a Laplace closure
/// only), and an unidentifiable-eta policy that projects random effects off their modes.
#[test]
fn an_approximation_or_eta_policy_outside_the_closure_is_refused_by_name() {
    let occasion = load_model_package(include_bytes!(
        "../../../fixtures/one_compartment_oral_iov_formulation.model.json"
    ))
    .unwrap()
    .package
    .compile()
    .unwrap();
    let message = score_test(
        &occasion,
        &population(),
        &policy(),
        &tested(),
        &ScoreInformationForm::ObservedHessian,
        &MarginalApproximation::from_nodes(3).unwrap(),
        None,
    )
    .unwrap_err()
    .to_string();
    assert!(
        message.contains("AdaptiveGaussHermiteContinuous has no occasion-level closure"),
        "{message}"
    );
    let projecting = RuntimePolicy {
        unidentifiable_eta_policy: mantra_model::UnidentifiableEtaPolicy::ShrinkToPriorMean,
        ..policy()
    };
    let message = laplace_score_test(
        &plan_for(70.0),
        &population(),
        &projecting,
        &tested(),
        &ScoreInformationForm::ObservedHessian,
        None,
    )
    .unwrap_err()
    .to_string();
    assert!(
        message.contains("unidentifiable-eta policy other than `ignore`")
            && message.contains(SCORE_TEST_OBJECTIVE),
        "{message}"
    );
}

/// Issue #300: under adaptive Gauss-Hermite quadrature a mixture of two identical classes at fixed
/// weights is the single-level model too, through the class-marginalized AGQ closure; and the
/// informations a mixture null does not have are refused by name (first-order, and the Monte Carlo
/// score outer product under AGQ).
#[test]
fn an_identical_class_mixture_under_agq_scores_as_the_single_level_model() {
    let reference = 70.0;
    let at = null_point(reference);
    let mut mixed = document(reference, at);
    mixed["scientific_model"]["population_mixture"] = json!({
        "id": "COHORT",
        "classes": [{"id": "CLASS_A"}, {"id": "CLASS_B"}],
        "weights": {"kind": "fixed", "values": [0.3, 0.7]}
    });
    let mixture = bound(compile_document(mixed));
    let single = plan_at(reference, at);
    let agq = MarginalApproximation::from_nodes(3).unwrap();
    let run = |plan: &ExecutableModelPlan, form: &ScoreInformationForm| {
        score_test(plan, &population(), &policy(), &tested(), form, &agq, None)
    };
    let a = run(&mixture, &ScoreInformationForm::ObservedHessian)
        .unwrap()
        .result
        .unwrap();
    let b = run(&single, &ScoreInformationForm::ObservedHessian)
        .unwrap()
        .result
        .unwrap();
    assert!(a
        .declaration
        .objective
        .starts_with("AdaptiveGaussHermiteContinuous"));
    assert!(
        relative(a.score[0], b.score[0]) < 1e-9,
        "{:?} {:?}",
        a.score,
        b.score
    );
    assert!(relative(a.statistic.unwrap(), b.statistic.unwrap()) < 1e-7);

    let message = run(&mixture, &mantra_screening_default_form())
        .unwrap_err()
        .to_string();
    assert!(
        message.contains("population-mixture null")
            && message
                .contains("Monte Carlo score information over its fitted weights or under AGQ"),
        "{message}"
    );
    let first_order = ScoreInformationForm::FirstOrderFisherRao {
        variant: mantra_information::FirstOrderInformationVariant::Full,
    };
    let message = laplace_score_test(
        &mixture,
        &population(),
        &policy(),
        &tested(),
        &first_order,
        None,
    )
    .unwrap_err()
    .to_string();
    assert!(
        message.contains("population-mixture null under LaplaceContinuous")
            && message.contains("has no Laplace expected Hessian or first-order information"),
        "{message}"
    );
}

//! Population priors in every estimator (issue #202, `docs/population-priors.md`).
//!
//! The oracle is the Gaussian update. On the linear mixed model, at any Omega and sigma every
//! subject's marginal likelihood is exactly Gaussian in the fixed effects `x = (A, B)`
//! (`LaplaceContinuous` is exact there), so the likelihood is the quadratic of precision
//! `H_D = sum_i X_i' V_i^-1 X_i` about the GLS estimate `x_hat`. Under a Gaussian prior
//! `N(mu, C)` on `x` alone, the maximum a posteriori point therefore has
//! `x = (H_D + C^-1)^-1 (H_D x_hat + C^-1 mu)` with `H_D` and `x_hat` taken at its own Omega and
//! sigma. The GLS and the update are computed here, independently of the engine, with
//! `mantra-reference`'s inverse.
//!
//! The prior is placed far from the data's estimate, so a fitter that ignored it, or applied it
//! to its value but not its gradient (or the reverse), lands visibly elsewhere.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::population_prior::{population_prior_value, PopulationPriorDocument};
use mantra_fit::{fit_with_optimizer, FitConfig, FitResult, OptimizerKind};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_reference::likelihood::reference_matrix_inverse;
use mantra_reference::population_prior::reference_gaussian_update;
use mantra_types::math;
use serde_json::{json, Value};
use std::path::PathBuf;

const TIMES: [f64; 5] = [0.5, 1.0, 2.0, 4.0, 8.0];
const SIGMA: f64 = 0.3;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// A deterministic standard normal stream (a 64-bit LCG through Box-Muller).
struct Normals(u64);

impl Normals {
    fn uniform(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn next(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * math::ln(u)).sqrt() * math::cos(2.0 * std::f64::consts::PI * v)
    }
}

/// `subjects` subjects at `(A, B) = (10, 0.5)`; returns each subject's observations too.
fn lmm_data(subjects: usize, seed: u64) -> (Vec<Vec<f64>>, SegmentedPopulation) {
    let mut normals = Normals(seed);
    let mut records = Vec::new();
    let mut observations = Vec::new();
    let mut row = 0;
    for i in 0..subjects {
        let z1 = normals.next();
        let z2 = normals.next();
        let eta_a = z1;
        let eta_b = 0.05 * z1 + (0.04f64 - 0.0025).sqrt() * z2;
        let mut y = Vec::new();
        for &t in &TIMES {
            let value = 10.0 + eta_a + (0.5 + eta_b) * t + SIGMA * normals.next();
            y.push(value);
            records.push(
                json!({"subject": format!("s{i:03}"), "time": t, "order": null,
                                "source_row": row, "kind": "observation", "value": value}),
            );
            row += 1;
        }
        observations.push(y);
    }
    let document = json!({"schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records});
    let events = load_event_document(&serde_json::to_vec(&document).unwrap()).unwrap();
    (
        observations,
        compile_event_document(&events.document).unwrap(),
    )
}

/// The LMM, started at `(A, B) = start`.
fn lmm(start: (f64, f64)) -> ExecutableModelPlan {
    let bytes = std::fs::read(root().join("validation/design_information/fixtures/lmm.model.json"))
        .unwrap();
    let mut package: Value = serde_json::from_slice(&bytes).unwrap();
    for parameter in package["scientific_model"]["parameters"]
        .as_array_mut()
        .unwrap()
    {
        match parameter["id"].as_str().unwrap() {
            "A" => parameter["value"] = json!(start.0),
            "B" => parameter["value"] = json!(start.1),
            _ => {}
        }
    }
    load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// `(H_D, x_hat)`: the GLS precision and estimate of `(A, B)` at Omega `omega` and sigma `sigma`.
fn gls(observations: &[Vec<f64>], omega: &[Vec<f64>], sigma: f64) -> (Vec<Vec<f64>>, Vec<f64>) {
    let n = TIMES.len();
    let mut v = vec![vec![0.0; n]; n];
    for (a, &ta) in TIMES.iter().enumerate() {
        for (b, &tb) in TIMES.iter().enumerate() {
            let za = [1.0, ta];
            let zb = [1.0, tb];
            v[a][b] = (0..2)
                .map(|i| (0..2).map(|j| za[i] * omega[i][j] * zb[j]).sum::<f64>())
                .sum::<f64>()
                + if a == b { sigma * sigma } else { 0.0 };
        }
    }
    let v_inverse = reference_matrix_inverse(&v).unwrap();
    let x: Vec<[f64; 2]> = TIMES.iter().map(|&t| [1.0, t]).collect();
    let mut h = vec![vec![0.0; 2]; 2];
    let mut rhs = [0.0; 2];
    for y in observations {
        for i in 0..2 {
            for a in 0..n {
                for b in 0..n {
                    let w = x[a][i] * v_inverse[a][b];
                    rhs[i] += w * y[b];
                    for j in 0..2 {
                        h[i][j] += w * x[b][j];
                    }
                }
            }
        }
    }
    let covariance = reference_matrix_inverse(&h).unwrap();
    let x_hat = (0..2)
        .map(|i| (0..2).map(|j| covariance[i][j] * rhs[j]).sum())
        .collect();
    (h, x_hat)
}

fn prior(mean: [f64; 2], covariance: [[f64; 2]; 2]) -> PopulationPriorDocument {
    serde_json::from_value(json!({
        "schema_version": "mantra.population-prior/v1alpha1",
        "factors": [{"kind": "multivariate_normal", "parameters": ["A", "B"],
                     "measure": "natural", "mean": mean, "covariance": covariance}]
    }))
    .unwrap()
}

fn value(fit: &FitResult, id: &str) -> f64 {
    fit.model
        .parameters
        .iter()
        .find(|p| p.id.0 == id)
        .unwrap()
        .value
}

/// The fitted `(A, B)`, and the GLS precision and estimate at the fit's own Omega and sigma.
fn estimate_and_gls(
    fit: &FitResult,
    observations: &[Vec<f64>],
) -> (Vec<f64>, Vec<Vec<f64>>, Vec<f64>) {
    let omega = fit.model.random_effects[0].covariance.clone();
    let (h_d, x_hat) = gls(observations, &omega, value(fit, "SIGMA_ADD"));
    (vec![value(fit, "A"), value(fit, "B")], h_d, x_hat)
}

fn config(prior: PopulationPriorDocument) -> FitConfig {
    FitConfig {
        max_iterations: 400,
        gradient_tolerance: 1e-7,
        objective_tolerance: 1e-14,
        population_prior: Some(Box::new(prior)),
        ..FitConfig::default()
    }
}

/// The estimators that read a population prior through the shared run context.
const LINE_SEARCHES: [OptimizerKind; 7] = [
    OptimizerKind::Rtr,
    OptimizerKind::Euclidean,
    OptimizerKind::Bfgs,
    OptimizerKind::Lbfgs,
    OptimizerKind::NaturalGradient,
    OptimizerKind::Fisher,
    OptimizerKind::Rbfgs,
];

fn assert_lands_on_the_gaussian_update(
    optimizer: OptimizerKind,
    mean: [f64; 2],
    c: [[f64; 2]; 2],
    separated: bool,
) {
    let (observations, population) = lmm_data(30, 202);
    let plan = lmm((9.0, 0.7));
    let fit = fit_with_optimizer(
        optimizer,
        &plan,
        &population,
        &RuntimePolicy::default(),
        &config(prior(mean, c)),
    )
    .unwrap();
    let (got, h_d, x_hat) = estimate_and_gls(&fit, &observations);
    let c_rows: Vec<Vec<f64>> = c.iter().map(|row| row.to_vec()).collect();
    let (map, _) = reference_gaussian_update(&h_d, &x_hat, &c_rows, &mean).unwrap();
    for k in 0..2 {
        assert!(
            (got[k] - map[k]).abs() < 2e-4 * (1.0 + map[k].abs()),
            "{optimizer:?}: coordinate {k} at {} where the Gaussian update is {} (MLE {})",
            got[k],
            map[k],
            x_hat[k]
        );
    }
    // The prior moved the estimate away from the data's: an estimator that ignored it fails.
    assert!(
        !separated
            || (0..2).any(|k| (map[k] - x_hat[k]).abs() > 50.0 * 2e-4 * (1.0 + map[k].abs())),
        "the case does not separate the MAP from the MLE"
    );
    let record = fit
        .population_prior
        .as_ref()
        .expect("a prior-informed record");
    assert_eq!(record.objective, "map(LaplaceContinuous)");
    assert_eq!(record.components.total, fit.objective);
    assert!(
        (record.components.likelihood - fit.population_evaluation.objective_value().unwrap()).abs()
            < 1e-12 * (1.0 + record.components.likelihood.abs())
    );
    assert!(fit.metric.contains("population prior"), "{}", fit.metric);
}

#[test]
fn a_correlated_prior_moves_every_line_search_to_the_gaussian_update() {
    for optimizer in LINE_SEARCHES {
        assert_lands_on_the_gaussian_update(
            optimizer,
            [8.0, 0.9],
            [[0.04, 0.002], [0.002, 0.0025]],
            true,
        );
    }
}

#[test]
fn the_joint_step_reads_the_prior_in_either_latent_state() {
    let (observations, population) = lmm_data(30, 202);
    let mean = [8.0, 0.9];
    let c = [[0.04, 0.002], [0.002, 0.0025]];
    for latent_coordinates in [
        mantra_fit::LatentCoordinates::Centered,
        mantra_fit::LatentCoordinates::NonCentered,
    ] {
        let fit = fit_with_optimizer(
            OptimizerKind::JointSimultaneous,
            &lmm((9.0, 0.7)),
            &population,
            &RuntimePolicy::default(),
            &FitConfig {
                latent_coordinates,
                ..config(prior(mean, c))
            },
        )
        .unwrap();
        let (got, h_d, x_hat) = estimate_and_gls(&fit, &observations);
        let c_rows: Vec<Vec<f64>> = c.iter().map(|row| row.to_vec()).collect();
        let (map, _) = reference_gaussian_update(&h_d, &x_hat, &c_rows, &mean).unwrap();
        for k in 0..2 {
            assert!(
                (got[k] - map[k]).abs() < 2e-4 * (1.0 + map[k].abs()),
                "{latent_coordinates:?}: {got:?} vs {map:?}"
            );
        }
        let record = fit.population_prior.as_ref().unwrap();
        assert_eq!(record.components.total, fit.objective);
    }
}

#[test]
fn a_weak_prior_barely_moves_and_a_strong_one_dominates() {
    // Weak: the MAP is near the MLE; strong: near the prior mean. Both are the update exactly.
    assert_lands_on_the_gaussian_update(
        OptimizerKind::Bfgs,
        [8.0, 0.9],
        [[4.0, 0.0], [0.0, 0.25]],
        false,
    );
    assert_lands_on_the_gaussian_update(
        OptimizerKind::Bfgs,
        [8.0, 0.9],
        [[1e-4, 0.0], [0.0, 1e-5]],
        true,
    );
}

#[test]
fn a_fit_without_a_prior_has_no_prior_record() {
    let (_, population) = lmm_data(30, 202);
    let fit = fit_with_optimizer(
        OptimizerKind::Bfgs,
        &lmm((9.0, 0.7)),
        &population,
        &RuntimePolicy::default(),
        &FitConfig::default(),
    )
    .unwrap();
    assert!(fit.population_prior.is_none());
    assert_eq!(
        fit.objective,
        fit.population_evaluation.objective_value().unwrap()
    );
    let serialized = serde_json::to_value(&fit).unwrap();
    assert!(serialized.get("population_prior").is_none());
}

#[test]
fn an_experimental_entry_point_refuses_a_prior_by_name() {
    // Every catalog optimizer reads a population prior; the research entry points outside the
    // catalog do not, and say so rather than ignore it.
    let (_, population) = lmm_data(30, 202);
    let error = mantra_fit::fit_rtr_intrinsic_experimental(
        &lmm((9.0, 0.7)),
        &population,
        &RuntimePolicy::default(),
        &config(prior([8.0, 0.9], [[0.04, 0.0], [0.0, 0.0025]])),
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("does not read a population prior"),
        "{error}"
    );
}

/// The package with `fit`'s parameter values and Omega, perturbed by `edit`, compiled.
fn plan_at(fit: &FitResult, edit: impl FnOnce(&mut Value)) -> ExecutableModelPlan {
    let bytes = std::fs::read(root().join("validation/design_information/fixtures/lmm.model.json"))
        .unwrap();
    let mut package: Value = serde_json::from_slice(&bytes).unwrap();
    package["scientific_model"] = serde_json::to_value(&fit.model).unwrap();
    edit(&mut package["scientific_model"]);
    load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// `(dJ/dp, dL/dp)` by central differences along `edit(model, +-h)`.
fn derivative_along(
    fit: &FitResult,
    population: &SegmentedPopulation,
    document: &PopulationPriorDocument,
    edit: impl Fn(&mut Value, f64),
    h: f64,
) -> (f64, f64) {
    let policy = RuntimePolicy::default();
    let at = |delta: f64| {
        let plan = plan_at(fit, |model| edit(model, delta));
        let likelihood = mantra_engine::evaluate_population(&plan, population, &policy)
            .unwrap()
            .objective_value()
            .unwrap();
        (
            likelihood + population_prior_value(document, &plan).unwrap(),
            likelihood,
        )
    };
    let (plus, minus) = (at(h), at(-h));
    (
        (plus.0 - minus.0) / (2.0 * h),
        (plus.1 - minus.1) / (2.0 * h),
    )
}

/// A perturbation of a model document by a signed amount.
type Shift = Box<dyn Fn(&mut Value, f64)>;

fn shift_parameter(id: &'static str) -> impl Fn(&mut Value, f64) {
    move |model: &mut Value, delta: f64| {
        for parameter in model["parameters"].as_array_mut().unwrap() {
            if parameter["id"] == id {
                let value = parameter["value"].as_f64().unwrap();
                parameter["value"] = json!(value + delta);
            }
        }
    }
}

fn shift_omega(i: usize, j: usize) -> impl Fn(&mut Value, f64) {
    move |model: &mut Value, delta: f64| {
        let block = &mut model["random_effects"][0];
        block.as_object_mut().unwrap().remove("covariance_cholesky");
        let value = block["covariance"][i][j].as_f64().unwrap();
        block["covariance"][i][j] = json!(value + delta);
        if i != j {
            block["covariance"][j][i] = json!(value + delta);
        }
    }
}

#[test]
fn an_inverse_wishart_and_a_natural_residual_prior_are_stationary_for_the_posterior() {
    // No closed form: at the reported point the gradient of J vanishes in every direction while
    // the likelihood's, which the prior balances, does not.
    let (_, population) = lmm_data(12, 2021);
    let document: PopulationPriorDocument = serde_json::from_value(json!({
        "schema_version": "mantra.population-prior/v1alpha1",
        "factors": [
            {"kind": "inverse_wishart", "block": "IIV", "effects": ["ETA_A", "ETA_B"],
             "input": {"convention": "mode", "matrix": [[0.25, 0.0], [0.0, 0.09]], "df": 30.0}},
            {"kind": "scalar", "parameter": "SIGMA_ADD", "measure": "natural",
             "family": {"kind": "normal", "mean": 0.5, "dispersion": {"sd": 0.02}},
             "support": "truncate_to_parameter_domain"}
        ]
    }))
    .unwrap();
    for optimizer in [
        OptimizerKind::Rtr,
        OptimizerKind::Bfgs,
        OptimizerKind::Fisher,
    ] {
        let fit = fit_with_optimizer(
            optimizer,
            &lmm((9.0, 0.7)),
            &population,
            &RuntimePolicy::default(),
            &FitConfig {
                gradient_tolerance: 1e-8,
                ..config(document.clone())
            },
        )
        .unwrap();
        assert!(fit.converged, "{optimizer:?} did not converge");
        let directions: Vec<(&str, Shift, f64)> = vec![
            ("A", Box::new(shift_parameter("A")), 1e-4),
            ("SIGMA_ADD", Box::new(shift_parameter("SIGMA_ADD")), 1e-5),
            ("omega_00", Box::new(shift_omega(0, 0)), 1e-5),
            ("omega_11", Box::new(shift_omega(1, 1)), 1e-6),
            ("omega_10", Box::new(shift_omega(1, 0)), 1e-6),
        ];
        let mut balanced = 0;
        for (name, edit, h) in directions {
            let (dj, dl) = derivative_along(&fit, &population, &document, edit, h);
            assert!(
                dj.abs() < 1e-3 * (1.0 + dl.abs()),
                "{optimizer:?}: dJ/d{name} = {dj} (dL = {dl})"
            );
            if dl.abs() > 1.0 {
                balanced += 1;
            }
        }
        assert!(
            balanced >= 2,
            "{optimizer:?}: the prior balanced too few directions"
        );
    }
}

#[test]
fn the_matrix_free_trust_region_reads_the_prior() {
    let (observations, population) = lmm_data(30, 202);
    let policy = RuntimePolicy {
        laplace_gradient_backend: mantra_model::LaplaceGradientBackend::ImplicitAdjoint,
        ..RuntimePolicy::default()
    };
    let mean = [8.0, 0.9];
    let c = [[0.04, 0.002], [0.002, 0.0025]];
    let fit = fit_with_optimizer(
        OptimizerKind::Rtr,
        &lmm((9.0, 0.7)),
        &population,
        &policy,
        &config(prior(mean, c)),
    )
    .unwrap();
    let (got, h_d, x_hat) = estimate_and_gls(&fit, &observations);
    let c_rows: Vec<Vec<f64>> = c.iter().map(|row| row.to_vec()).collect();
    let (map, _) = reference_gaussian_update(&h_d, &x_hat, &c_rows, &mean).unwrap();
    for k in 0..2 {
        assert!(
            (got[k] - map[k]).abs() < 2e-4 * (1.0 + map[k].abs()),
            "{got:?} vs {map:?}"
        );
    }
}

#[test]
fn every_marginal_approximation_reads_the_prior() {
    let (observations, population) = lmm_data(30, 202);
    let mean = [8.0, 0.9];
    let c = [[0.04, 0.002], [0.002, 0.0025]];
    for approximation in [
        mantra_model::MarginalApproximation::AdaptiveGaussHermiteContinuous {
            nodes_per_dimension: std::num::NonZeroUsize::new(3).unwrap(),
            grid_factor: Default::default(),
            anchor: mantra_model::GridAnchor::default(),
        },
        mantra_model::MarginalApproximation::LaplaceExpectedCurvatureContinuous,
    ] {
        let fit = fit_with_optimizer(
            OptimizerKind::Rtr,
            &lmm((9.0, 0.7)),
            &population,
            &RuntimePolicy::default(),
            &FitConfig {
                marginal_approximation: approximation,
                ..config(prior(mean, c))
            },
        )
        .unwrap();
        // The model is linear-Gaussian: every approximation is exact, and the update holds.
        let (got, h_d, x_hat) = estimate_and_gls(&fit, &observations);
        let c_rows: Vec<Vec<f64>> = c.iter().map(|row| row.to_vec()).collect();
        let (map, _) = reference_gaussian_update(&h_d, &x_hat, &c_rows, &mean).unwrap();
        for k in 0..2 {
            assert!(
                (got[k] - map[k]).abs() < 2e-4 * (1.0 + map[k].abs()),
                "{approximation:?}: {got:?} vs {map:?}"
            );
        }
        let record = fit.population_prior.as_ref().unwrap();
        assert!(record.objective.starts_with("map("), "{}", record.objective);
    }
}

#[test]
fn a_population_search_ranks_by_the_posterior_and_its_polish_reads_the_prior() {
    use mantra_fit::global_search::*;
    let (observations, population) = lmm_data(30, 202);
    let mean = [8.0, 0.9];
    let c = [[0.04, 0.002], [0.002, 0.0025]];
    let request = GlobalSearchRequest {
        schema_version: GLOBAL_SEARCH_REQUEST_SCHEMA.into(),
        algorithm: SearchAlgorithm::Multistart(MultistartSpec {
            starts: 6,
            include_package_start: true,
            same_optimum_radius: 0.1,
        }),
        coordinates: vec![
            CoordinateBox {
                target: CoordinateTarget::parameter("A"),
                range: CoordinateRange::chart_offset(-2.0, 2.0),
                scale: Some(1.0),
            },
            CoordinateBox {
                target: CoordinateTarget::parameter("B"),
                range: CoordinateRange::chart_offset(-0.5, 0.5),
                scale: Some(0.1),
            },
        ],
        held: HeldCoordinates::PackageValues,
        box_policy: BoxPolicy::Reflect,
        budget: SearchBudget { evaluations: 7 },
        seed: 202,
        stops: None,
        inventory: None,
        polish: Some(PolishSpec {
            optimizer: OptimizerKind::Rtr,
            representatives: 1,
            alternative_optimum_tolerance: 1e-3,
        }),
    };
    let fit = fit_with_optimizer(
        OptimizerKind::Multistart,
        &lmm((9.0, 0.7)),
        &population,
        &RuntimePolicy::default(),
        &FitConfig {
            global_search: Some(Box::new(request)),
            ..config(prior(mean, c))
        },
    )
    .unwrap();
    let report = fit.global_search.as_ref().expect("a search report");
    assert!(
        report.objective.contains("population prior sha256:"),
        "{}",
        report.objective
    );
    let (got, h_d, x_hat) = estimate_and_gls(&fit, &observations);
    let c_rows: Vec<Vec<f64>> = c.iter().map(|row| row.to_vec()).collect();
    let (map, _) = reference_gaussian_update(&h_d, &x_hat, &c_rows, &mean).unwrap();
    for k in 0..2 {
        assert!(
            (got[k] - map[k]).abs() < 2e-4 * (1.0 + map[k].abs()),
            "{got:?} vs {map:?}"
        );
    }
    assert!(fit.population_prior.is_some());
}

#[test]
fn the_first_order_law_reads_the_prior() {
    // The linear model is Gaussian in the effects: the first-order law at eta = 0 is its exact
    // marginal, so the update holds there too.
    let (observations, population) = lmm_data(30, 202);
    let mean = [8.0, 0.9];
    let c = [[0.04, 0.002], [0.002, 0.0025]];
    let result = mantra_fit::fit_first_order_gaussian(
        &lmm((9.0, 0.7)),
        &population,
        &RuntimePolicy::default(),
        &FitConfig {
            population_objective: mantra_fit::PopulationObjective::FirstOrderGaussianContinuous {
                information: Default::default(),
            },
            gradient_tolerance: 1e-5,
            ..config(prior(mean, c))
        },
    )
    .unwrap();
    assert!(result.converged, "{:?}", result.stop);
    let value = |id: &str| {
        result
            .model
            .parameters
            .iter()
            .find(|p| p.id.0 == id)
            .unwrap()
            .value
    };
    let omega = result.model.random_effects[0].covariance.clone();
    let (h_d, x_hat) = gls(&observations, &omega, value("SIGMA_ADD"));
    let c_rows: Vec<Vec<f64>> = c.iter().map(|row| row.to_vec()).collect();
    let (map, _) = reference_gaussian_update(&h_d, &x_hat, &c_rows, &mean).unwrap();
    let got = [value("A"), value("B")];
    for k in 0..2 {
        assert!(
            (got[k] - map[k]).abs() < 2e-4 * (1.0 + map[k].abs()),
            "{got:?} vs {map:?}"
        );
    }
    let record = result.population_prior.as_ref().unwrap();
    assert_eq!(record.components.total, result.objective);
    // The law's Fisher information is positive semidefinite, so the information share is
    // reported, and on this Gaussian law its (A, B) block is the GLS precision h_d with no cross
    // term to the variances: the two nonzero shares are the roots of det(P - s (h_d + P)) = 0,
    // P = C^-1, solved here in closed form.
    let uncertainty = result.uncertainty.as_ref().unwrap();
    let share = uncertainty
        .posterior_local
        .as_ref()
        .unwrap()
        .information_share
        .as_ref()
        .unwrap();
    assert!(share.unavailable.is_none(), "{:?}", share.unavailable);
    assert_eq!(
        share.likelihood_metric,
        uncertainty.coordinate_matrix_summary.method
    );
    assert_eq!(share.subjects, 30);
    let shares: Vec<f64> = share.directions.iter().map(|d| d.share).collect();
    assert_eq!(
        shares.iter().filter(|s| **s > 1e-8).count(),
        2,
        "{shares:?}"
    );
    // det(P - s A) = (p00 - s a00)(p11 - s a11) - (p01 - s a01)^2 = q2 s^2 + q1 s + q0, with
    // A = h_d + P.
    let p = reference_matrix_inverse(&c_rows).unwrap();
    let a: Vec<Vec<f64>> = (0..2)
        .map(|i| (0..2).map(|j| h_d[i][j] + p[i][j]).collect())
        .collect();
    let q2 = a[0][0] * a[1][1] - a[0][1] * a[0][1];
    let q1 = -(p[0][0] * a[1][1] + p[1][1] * a[0][0]) + 2.0 * p[0][1] * a[0][1];
    let q0 = p[0][0] * p[1][1] - p[0][1] * p[0][1];
    let root = (q1 * q1 - 4.0 * q2 * q0).sqrt();
    let oracle = [(-q1 + root) / (2.0 * q2), (-q1 - root) / (2.0 * q2)];
    for k in 0..2 {
        assert!(
            (shares[k] - oracle[k]).abs() < 1e-6,
            "{shares:?} against {oracle:?}"
        );
    }
    assert_eq!(
        share.prior_dominated,
        oracle.iter().filter(|s| **s > 0.5).count()
    );
    assert_eq!(share.subject_equivalent.len(), 2);
}

#[test]
fn the_iterative_two_stage_map_em_reaches_the_trust_region_s_map() {
    // On the linear model the E-step's Gaussian is the exact posterior of the effects, so the
    // MAP-EM's fixed point is the posterior mode the trust region finds by a different
    // algorithm: a conjugate inverse-Wishart M-step for Omega and a penalized GLS for (A, B).
    let (_, population) = lmm_data(30, 202);
    let document: PopulationPriorDocument = serde_json::from_value(json!({
        "schema_version": "mantra.population-prior/v1alpha1",
        "factors": [
            {"kind": "inverse_wishart", "block": "IIV", "effects": ["ETA_A", "ETA_B"],
             "input": {"convention": "nwpri", "omega_p": [[0.5, 0.0], [0.0, 0.02]], "df": 25.0}},
            {"kind": "multivariate_normal", "parameters": ["A", "B"], "measure": "natural",
             "mean": [8.0, 0.9], "covariance": [[0.04, 0.002], [0.002, 0.0025]]},
            {"kind": "scalar", "parameter": "SIGMA_ADD", "measure": "chart", "chart": "log_positive",
             "family": {"kind": "normal", "mean": -1.5, "dispersion": {"sd": 0.1}}}
        ]
    }))
    .unwrap();
    let its = mantra_fit::fit_iterative_two_stage(
        &lmm((9.0, 0.7)),
        &population,
        &RuntimePolicy::default(),
        &FitConfig {
            max_iterations: 500,
            gradient_tolerance: 1e-12,
            population_objective: mantra_fit::PopulationObjective::IterativeTwoStageGaussian,
            iterative_two_stage: Some(mantra_fit::IterativeTwoStagePolicy {
                conditional_maximization_steps: 60,
                fixed_point_tolerance: 1e-11,
                ..mantra_fit::IterativeTwoStagePolicy::default()
            }),
            population_prior: Some(Box::new(document.clone())),
            ..FitConfig::default()
        },
    )
    .unwrap();
    assert!(its.converged, "{:?}", its.stop);
    let rtr = fit_with_optimizer(
        OptimizerKind::Rtr,
        &lmm((9.0, 0.7)),
        &population,
        &RuntimePolicy::default(),
        &FitConfig {
            gradient_tolerance: 1e-9,
            ..config(document)
        },
    )
    .unwrap();
    let record = its.population_prior.as_ref().unwrap();
    assert_eq!(record.components.total, its.objective);
    assert!(
        (its.objective - rtr.objective).abs() < 1e-6 * (1.0 + rtr.objective.abs()),
        "MAP-EM objective {} vs trust region {}",
        its.objective,
        rtr.objective
    );
    let value = |model: &mantra_model::ScientificModel, id: &str| {
        model
            .parameters
            .iter()
            .find(|p| p.id.0 == id)
            .unwrap()
            .value
    };
    for id in ["A", "B", "SIGMA_ADD"] {
        let (a, b) = (value(&its.model, id), value(&rtr.model, id));
        assert!((a - b).abs() < 1e-4 * (1.0 + b.abs()), "{id}: {a} vs {b}");
    }
    let (oa, ob) = (
        &its.model.random_effects[0].covariance,
        &rtr.model.random_effects[0].covariance,
    );
    for i in 0..2 {
        for j in 0..2 {
            let scale = (ob[i][i] * ob[j][j]).sqrt();
            assert!(
                (oa[i][j] - ob[i][j]).abs() < 1e-4 * scale,
                "omega[{i}][{j}]: {oa:?} vs {ob:?}"
            );
        }
    }
}

fn lmm_package() -> mantra_model::ModelPackage {
    let bytes = std::fs::read(root().join("validation/design_information/fixtures/lmm.model.json"))
        .unwrap();
    load_model_package(&bytes).unwrap().package
}

#[test]
fn posterior_local_is_the_gaussian_update_s_precision_and_frequentist_calibration_is_refused() {
    let (observations, population) = lmm_data(30, 202);
    let mean = [8.0, 0.9];
    let c = [[0.04, 0.002], [0.002, 0.0025]];
    let fit = fit_with_optimizer(
        OptimizerKind::Rtr,
        &lmm((9.0, 0.7)),
        &population,
        &RuntimePolicy::default(),
        &config(prior(mean, c)),
    )
    .unwrap();
    // The exact observed Laplace Hessian: on the linear model its (A, B) block is the GLS
    // precision H_D at the fit's Omega and sigma, and the prior adds C^-1 there. So the (A, B)
    // block of the inverse of the posterior's covariance is H_D + C^-1, whatever the cross terms
    // with the variances.
    let request = mantra_fit::ParameterUncertaintyRequest::default();
    let report = mantra_fit::estimate_parameter_uncertainty(
        &lmm_package(),
        &fit,
        &population,
        &RuntimePolicy::default(),
        &request,
    )
    .unwrap();
    let posterior = report.posterior_local.as_ref().expect("a posterior block");
    assert!(posterior.qualified());
    let (_, h_d, _) = estimate_and_gls(&fit, &observations);
    let c_inverse =
        reference_matrix_inverse(&c.iter().map(|row| row.to_vec()).collect::<Vec<_>>()).unwrap();
    let precision = |summary: &mantra_fit::MatrixSummary| {
        reference_matrix_inverse(summary.covariance.as_ref().unwrap()).unwrap()
    };
    let posterior_precision = precision(&posterior.coordinate_matrix_summary);
    for i in 0..2 {
        for j in 0..2 {
            let expected = h_d[i][j] + c_inverse[i][j];
            assert!(
                (posterior_precision[i][j] - expected).abs() < 1e-5 * expected.abs().max(h_d[i][i]),
                "posterior precision [{i}][{j}]: {} vs {expected}",
                posterior_precision[i][j]
            );
        }
    }
    // At the posterior mode the likelihood is not stationary: here its observed Hessian is not
    // positive definite, takes a ridge, and could not qualify a report, which the posterior's
    // curvature (positive definite, no ridge) does.
    assert_eq!(
        report.metric_spectrum.outcome,
        mantra_fit::MetricOutcome::RegularizedIndefinite
    );
    assert!(report.provenance.effective_relative_ridge > 0.0);
    assert_eq!(posterior.effective_relative_ridge, 0.0);
    assert!(report.qualification.qualified);
    assert!(report
        .coordinate_matrix_summary
        .method
        .starts_with(mantra_fit::population_prior::LIKELIHOOD_METRIC_AT_POPULATION_PRIOR_MODE));
    // The information share (section 6) needs two positive semidefinite curvatures: this metric
    // is indefinite at the MAP, so the share is unavailable and says which one.
    let share = posterior.information_share.as_ref().unwrap();
    assert_eq!(
        share.likelihood_metric,
        report.coordinate_matrix_summary.method
    );
    assert_eq!(share.subjects, 30);
    let why = share
        .unavailable
        .as_deref()
        .expect("no share of an indefinite metric");
    assert!(why.contains("the likelihood metric"), "{why}");
    assert!(share.directions.is_empty());
    // Under the expected information (positive semidefinite) it is reported. With no ridge on
    // either side, I_D is the likelihood block's precision and P the posterior's less it; the
    // shares are the eigenvalues of (I_D + P)^-1 P, so their sum and product are the trace and the
    // determinant of Sigma_post P, computed here without the share's own solver.
    let expected = mantra_fit::ParameterUncertaintyRequest {
        metric_operator: mantra_fit::MetricOperator::ExpectedBlockProductInformation,
        ..request.clone()
    };
    let report = mantra_fit::estimate_parameter_uncertainty(
        &lmm_package(),
        &fit,
        &population,
        &RuntimePolicy::default(),
        &expected,
    )
    .unwrap();
    assert_eq!(report.provenance.effective_relative_ridge, 0.0);
    let posterior = report.posterior_local.as_ref().unwrap();
    assert_eq!(posterior.effective_relative_ridge, 0.0);
    let share = posterior.information_share.as_ref().unwrap();
    assert!(share.unavailable.is_none(), "{:?}", share.unavailable);
    let sigma_post = posterior
        .coordinate_matrix_summary
        .covariance
        .clone()
        .unwrap();
    let i_d = precision(&report.coordinate_matrix_summary);
    let post = precision(&posterior.coordinate_matrix_summary);
    let n = i_d.len();
    let p: Vec<Vec<f64>> = (0..n)
        .map(|i| (0..n).map(|j| post[i][j] - i_d[i][j]).collect())
        .collect();
    let product: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| (0..n).map(|k| sigma_post[i][k] * p[k][j]).sum())
                .collect()
        })
        .collect();
    let trace: f64 = (0..n).map(|i| product[i][i]).sum();
    let shares: Vec<f64> = share.directions.iter().map(|d| d.share).collect();
    assert!(
        (shares.iter().sum::<f64>() - trace).abs() < 1e-6,
        "{shares:?} against trace {trace}"
    );
    // The prior covers the two coefficients only: two shares, the rest zero.
    assert_eq!(
        shares.iter().filter(|s| **s > 1e-8).count(),
        2,
        "{shares:?}"
    );
    let covered: Vec<&str> = share
        .subject_equivalent
        .iter()
        .map(|s| s.coordinate.as_str())
        .collect();
    assert_eq!(covered.len(), 2, "{covered:?}");
    for count in &share.subject_equivalent {
        let j = share
            .coordinates
            .iter()
            .position(|c| *c == count.coordinate)
            .unwrap();
        let expected = 30.0 * p[j][j] / i_d[j][j];
        let got = count.subjects.unwrap();
        assert!(
            (got - expected).abs() < 1e-5 * expected,
            "{got} vs {expected}"
        );
    }
    // Draws, dOFV and SIR are calibrated for a likelihood and refused by name.
    let draws = mantra_fit::ParameterUncertaintyRequest {
        draws: Some(mantra_fit::UncertaintyDrawRequest::default()),
        ..request.clone()
    };
    let error = mantra_fit::estimate_parameter_uncertainty(
        &lmm_package(),
        &fit,
        &population,
        &RuntimePolicy::default(),
        &draws,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("maximum a posteriori"), "{error}");
    let error = mantra_fit::estimate_sir_uncertainty(
        &lmm_package(),
        &fit,
        &population,
        &RuntimePolicy::default(),
        &mantra_fit::SirRequest::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("maximum a posteriori"), "{error}");
}

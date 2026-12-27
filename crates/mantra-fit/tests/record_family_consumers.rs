//! Issue #308: the stages that refused every likelihood but a continuous one, each held to the
//! families' densities written out in `support/draw_families.rs`: the posterior samplers' target
//! and its gradient, NPAG's support likelihood, the variational bound against the exact marginal,
//! and one whole step of the iterative two-stage iteration.

#[path = "support/draw_families.rs"]
mod draw_families;
#[path = "support/record_families.rs"]
mod record_families;

use draw_families::{cases, Case, Point};
use mantra_data::SegmentedPopulation;
use mantra_fit::population_prior::{PopulationPriorDocument, POPULATION_PRIOR_SCHEMA};
use mantra_fit::posterior_sampling::PosteriorTarget;
use mantra_fit::{
    fit_iterative_two_stage, fit_support_distribution, fit_variational, FitConfig,
    IterativeTwoStagePolicy, PopulationObjective, VariationalPolicy,
};
use mantra_model::{ExecutableModelPlan, RuntimePolicy, ScientificModel};
use mantra_types::math;
use serde_json::json;

fn small(case: Case, subjects: usize) -> Case {
    Case { subjects, ..case }
}

/// What the production observation term leaves out of the written-out density, over a subject: the
/// normalizing constants a built-in kind drops (`tests/draw_m_step_families.rs` shows that it is
/// the same at every random effect).
fn dropped(
    case: &Case,
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    reference: &[Vec<f64>],
    at: &Point,
) -> Vec<f64> {
    let solver = RuntimePolicy::default().generic_ode_solver;
    population
        .subjects
        .iter()
        .zip(reference)
        .map(|(subject, values)| {
            case.data_nll(at, values, 0.0)
                - mantra_engine::observation_nll_at_eta(plan, subject, &[0.0], solver).unwrap()
        })
        .collect()
}

fn point_of(model: &ScientificModel) -> Point {
    let value = |id: &str| {
        model
            .parameters
            .iter()
            .find(|p| p.id.0 == id)
            .map(|p| p.value)
    };
    Point {
        cl: value("CL").unwrap(),
        v: value("V").unwrap(),
        extra: value("EXTRA").unwrap_or(0.0),
        omega: model.random_effects[0].covariance[0][0],
    }
}

#[test]
fn a_samplers_target_is_every_familys_density() {
    for case in cases() {
        let case = small(case, 5);
        let start = case.start();
        let (plan, (population, reference)) = (case.plan(&start), case.simulate(308));
        let scalar = |id: &str| {
            json!({"kind": "scalar", "parameter": id, "measure": "chart",
                "chart": if id == "EXTRA" && !case.extra.unwrap().positive { "identity_euclidean" } else { "log_positive" },
                "family": {"kind": "normal", "mean": 0.0, "dispersion": {"sd": 2.0}}})
        };
        let mut factors = vec![scalar("CL"), scalar("V")];
        if case.extra.is_some() {
            factors.push(scalar("EXTRA"));
        }
        factors.push(
            json!({"kind": "inverse_wishart", "block": "IIV", "effects": ["ETA_CL"],
            "input": {"convention": "mode", "matrix": [[0.2]], "df": 6.0}}),
        );
        let prior: PopulationPriorDocument = serde_json::from_value(
            json!({"schema_version": POPULATION_PRIOR_SCHEMA, "factors": factors}),
        )
        .unwrap();
        let policy = RuntimePolicy::default();
        let target = PosteriorTarget::new(&plan, &population, &policy, &prior, "nuts").unwrap();
        let population_dimension = target.population_dimension();
        let mut state = target.start().unwrap();
        for (i, x) in state.iter_mut().enumerate() {
            *x += 0.2 * math::sin(0.9 * i as f64 + 0.3);
        }
        let point = point_of(&target.plan_at(&state).unwrap().model);
        let constants = dropped(
            &case,
            &target.plan_at(&state).unwrap(),
            &population,
            &reference,
            &point,
        );
        let exact: f64 = reference
            .iter()
            .enumerate()
            .map(|(i, values)| {
                let eta = point.omega.sqrt() * state[population_dimension + i];
                case.data_nll(&point, values, eta) - constants[i]
            })
            .sum();
        let found = target.potential_with_gradient(&state).unwrap();
        assert!(
            (found.parts.likelihood - exact).abs() < 1e-9 * exact.abs().max(1.0),
            "{}: {} against {exact}",
            case.key,
            found.parts.likelihood
        );
        for (i, gradient) in found.gradient.iter().enumerate() {
            let at = |delta: f64| {
                let mut moved = state.clone();
                moved[i] += delta;
                target.potential(&moved).unwrap().total()
            };
            let difference = (at(1e-5) - at(-1e-5)) / 2e-5;
            assert!(
                (gradient - difference).abs() < 1e-5 * (1.0 + gradient.abs()),
                "{} coordinate {i}: {gradient} against {difference}",
                case.key
            );
        }
    }
}

#[test]
fn a_support_distributions_likelihood_is_every_familys_density() {
    for case in cases() {
        let case = small(case, 12);
        let (plan, (population, reference)) = (case.plan(&case.truth()), case.simulate(308));
        let config = FitConfig {
            population_objective: PopulationObjective::DiscreteMixingContinuous,
            support_distribution: Some(
                serde_json::from_value(json!({
                    "box": {"lower": [-2.0], "upper": [2.0]}, "initial_points": 32,
                }))
                .unwrap(),
            ),
            ..FitConfig::default()
        };
        let policy = RuntimePolicy::default();
        let found = fit_support_distribution(&plan, &population, &policy, &config).unwrap();
        let point = point_of(&found.model);
        let constants = dropped(&case, &case.plan(&point), &population, &reference, &point);
        for ((subject, values), constant) in found.subjects.iter().zip(&reference).zip(&constants) {
            let terms: Vec<f64> = found
                .support
                .iter()
                .map(|s| math::ln(s.weight) - case.data_nll(&point, values, s.eta[0]) + constant)
                .collect();
            let exact = math::log_sum_exp(&terms);
            assert!(
                (subject.log_density - exact).abs() < 1e-8 * exact.abs().max(1.0),
                "{} {}: {} against {exact}",
                case.key,
                subject.subject,
                subject.log_density
            );
        }
    }
}

/// A variational bound is above the exact negative log marginal likelihood at the same point, and
/// close to it where a posterior is nearly Gaussian; a wrong record term would break one or the
/// other.
#[test]
fn the_variational_bound_sits_just_above_the_exact_marginal() {
    for case in cases() {
        let case = small(case, 24);
        let (plan, (population, reference)) = (case.plan(&case.start()), case.simulate(308));
        let config = FitConfig {
            population_objective: PopulationObjective::GaussianVariationalBound,
            variational: Some(VariationalPolicy {
                iterations: 40,
                ..VariationalPolicy::default()
            }),
            ..FitConfig::default()
        };
        let policy = RuntimePolicy::default();
        let found = fit_variational(&plan, &population, &policy, &config).unwrap();
        let point = point_of(&found.model);
        let constants = dropped(&case, &case.plan(&point), &population, &reference, &point);
        let exact =
            case.population_nll(&reference, &case.chart(&point)) - constants.iter().sum::<f64>();
        let gap = found.objective.unwrap() - exact;
        let error = found.objective_standard_error.unwrap();
        println!("{}: gap {gap:.4} (se {error:.4})", case.key);
        assert!(gap > -4.0 * error, "{}: {gap} (se {error})", case.key);
        assert!(
            gap < 0.05 * 24.0 + 4.0 * error,
            "{}: {gap} (se {error})",
            case.key
        );
    }
}

/// One iteration against the two-stage step written out: each subject's mode and curvature by
/// search and differences of the density, the clearance and its variance from their moments, and
/// the other parameters where the spread-corrected surrogate is stationary.
#[test]
fn one_two_stage_iteration_is_the_written_out_step() {
    for case in cases() {
        let case = small(case, 40);
        let start = case.start();
        let (plan, (population, reference)) = (case.plan(&start), case.simulate(308));
        let config = FitConfig {
            population_objective: PopulationObjective::IterativeTwoStageGaussian,
            iterative_two_stage: Some(IterativeTwoStagePolicy {
                conditional_maximization_steps: 60,
                ..IterativeTwoStagePolicy::default()
            }),
            max_iterations: 1,
            ..FitConfig::default()
        };
        let policy = RuntimePolicy {
            eta_tolerance: 1e-9,
            ..RuntimePolicy::default()
        };
        let found = fit_iterative_two_stage(&plan, &population, &policy, &config).unwrap();
        assert!(
            found.iterations[0].accepted,
            "{}: {:?}",
            case.key, found.iterations[0]
        );
        let curvature = |f: &dyn Fn(f64) -> f64, x: f64| {
            let h = 1e-3;
            (-f(x + 2.0 * h) + 16.0 * f(x + h) - 30.0 * f(x) + 16.0 * f(x - h) - f(x - 2.0 * h))
                / (12.0 * h * h)
        };
        let gaussians: Vec<(f64, f64)> = reference
            .iter()
            .map(|values| {
                let joint =
                    |eta: f64| case.data_nll(&start, values, eta) + 0.5 * eta * eta / start.omega;
                // A golden-section search, then Newton steps on differences.
                let (mut low, mut high) = (-6.0_f64, 6.0_f64);
                let ratio = 0.618_033_988_749_895;
                for _ in 0..60 {
                    let (a, b) = (high - ratio * (high - low), low + ratio * (high - low));
                    if joint(a) < joint(b) {
                        high = b;
                    } else {
                        low = a;
                    }
                }
                let mut mode = 0.5 * (low + high);
                for _ in 0..5 {
                    let h = 1e-4;
                    let slope = (joint(mode + h) - joint(mode - h)) / (2.0 * h);
                    mode -= slope / curvature(&joint, mode);
                }
                (mode, 1.0 / curvature(&joint, mode))
            })
            .collect();
        let n = gaussians.len() as f64;
        let mean = gaussians.iter().map(|g| g.0).sum::<f64>() / n;
        let variance = gaussians
            .iter()
            .map(|g| (g.0 - mean) * (g.0 - mean) + g.1)
            .sum::<f64>()
            / n;
        let point = point_of(&found.model);
        let moved = math::ln(point.cl / start.cl);
        assert!(
            (moved - mean).abs() < 1e-5,
            "{}: {moved} against {mean}",
            case.key
        );
        assert!(
            (point.omega / variance - 1.0).abs() < 1e-5,
            "{}: {} against {variance}",
            case.key,
            point.omega
        );
        let surrogate = |v: f64, extra: f64| -> f64 {
            let at = Point { v, extra, ..start };
            reference
                .iter()
                .zip(&gaussians)
                .map(|(values, (mode, spread))| {
                    let data = |eta: f64| case.data_nll(&at, values, eta);
                    data(*mode) + 0.5 * spread * curvature(&data, *mode)
                })
                .sum()
        };
        // Newton's distance to the surrogate's stationary point along each coordinate.
        let along = |f: &dyn Fn(f64) -> f64| {
            let h = 1e-3;
            let slope = (f(h) - f(-h)) / (2.0 * h);
            slope / ((f(h) - 2.0 * f(0.0) + f(-h)) / (h * h))
        };
        let volume = along(&|d| surrogate(point.v * math::exp(d), point.extra));
        assert!(volume.abs() < 1e-3, "{}: ln V is {volume} away", case.key);
        if let Some(extra) = case.extra {
            let distance = along(&|d| {
                let moved = if extra.positive {
                    point.extra * math::exp(d)
                } else {
                    point.extra + d
                };
                surrogate(point.v, moved)
            });
            assert!(
                distance.abs() < 1e-3,
                "{}: EXTRA is {distance} away",
                case.key
            );
        }
    }
}

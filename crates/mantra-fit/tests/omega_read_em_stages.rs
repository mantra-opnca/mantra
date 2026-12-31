//! Issue #494: the EM stages on a plan whose expressions read a free Omega cell (issue #97).
//!
//! The first fixture is linear and Gaussian: `y = A_i + B_i t + e` with a declared coefficient of
//! variation in place of a typical intercept, `A_i = 10 sd(ETA_A) + ETA_A`, and
//! `B_i = B + 2 Omega[A, B] + ETA_B`. The variance of `ETA_A` is then in the records' mean as well as
//! in their covariance, and no fixed effect takes it up. The marginal law is a normal density,
//! written out here apart from every production path; on it the Laplace value is exact, the
//! two-stage stage's step is EM's, and every stage's fixed point is the maximum likelihood
//! estimate.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::expectation_maximization::{
    closed_form_m_step, ConditionalSurrogate, LatentPoint, MuDesign, SubjectLatentSet,
    SufficientStatistics, SurrogateBlock, SurrogatePoint,
};
use mantra_fit::{
    fit_importance_em, fit_iterative_two_stage, fit_saem, fit_with_optimizer,
    ConditionalMaximizationMethod, FitConfig, ImportanceEmPolicy, IterativeTwoStagePolicy,
    OptimizerKind, PopulationObjective, SaemAnnealing, SaemPolicy,
};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy, ScientificModel};
use mantra_types::{math, ReductionOrder};
use serde_json::{json, Value};

#[path = "support/linear_gaussian.rs"]
mod linear_gaussian;
#[path = "support/omega_sigma.rs"]
mod omega_sigma;
use linear_gaussian::{root, Normals, LMM_MODEL, TIMES};

const SIGMA: f64 = 1.0;

fn data(subjects: usize) -> (Vec<Vec<f64>>, SegmentedPopulation) {
    let mut z = Normals(494);
    let (mut records, mut all) = (Vec::new(), Vec::new());
    for i in 0..subjects {
        let (a, b) = (z.next(), 0.2 * z.next());
        let mut y = Vec::new();
        for &t in &TIMES {
            let value = 10.0 + a + (0.5 + b) * t + SIGMA * z.next();
            y.push(value);
            records.push(
                json!({"subject": format!("s{i:03}"), "time": t, "order": null,
                "source_row": records.len(), "kind": "observation", "value": value}),
            );
        }
        all.push(y);
    }
    let document = json!({"schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records});
    let events = load_event_document(&serde_json::to_vec(&document).unwrap()).unwrap();
    (all, compile_event_document(&events.document).unwrap())
}

fn cell(row: &str, col: &str, form: &str) -> Value {
    json!({"op": "omega", "block": "IIV", "row": row, "col": col, "form": form})
}

fn times(factor: f64, node: Value) -> Value {
    json!({"op": "multiply", "args": [{"op": "constant", "value": factor}, node]})
}

fn plan() -> ExecutableModelPlan {
    let mut document: Value =
        serde_json::from_slice(&std::fs::read(root().join(LMM_MODEL)).unwrap()).unwrap();
    let model = &mut document["scientific_model"];
    let parameters = model["parameters"].as_array_mut().unwrap();
    parameters.remove(0);
    parameters[0]["value"] = json!(0.8);
    parameters[1]["value"] = json!(0.7);
    model["random_effects"][0]["covariance"] = json!([[1.6, 0.0], [0.0, 0.1]]);
    model["individual_parameters"][0]["expression"] = json!({"op": "add", "args": [
        times(10.0, cell("ETA_A", "ETA_A", "sd")), {"op": "random_effect", "id": "ETA_A"}]});
    model["individual_parameters"][1]["expression"] = json!({"op": "add", "args": [
        {"op": "fixed", "id": "B"}, times(2.0, cell("ETA_A", "ETA_B", "variance")),
        {"op": "random_effect", "id": "ETA_B"}]});
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn value(model: &ScientificModel, id: &str) -> f64 {
    let mut parameters = model.parameters.iter();
    parameters.find(|p| p.id.0 == id).unwrap().value
}

/// The typical intercept and slope the model's expressions give.
fn means(model: &ScientificModel) -> [f64; 2] {
    let omega = &model.random_effects[0].covariance;
    [
        10.0 * omega[0][0].sqrt(),
        value(model, "B") + 2.0 * omega[0][1],
    ]
}

/// `-ln p(y)` at `model`, each subject a normal density by Gaussian elimination.
fn exact(model: &ScientificModel, subjects: &[Vec<f64>]) -> f64 {
    let omega = &model.random_effects[0].covariance;
    let s2 = value(model, "SIGMA_ADD").powi(2);
    let [a, b] = means(model);
    let n = TIMES.len();
    let mut total = 0.0;
    for y in subjects {
        let mut v = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in 0..n {
                let (s, t) = (TIMES[i], TIMES[j]);
                v[i][j] = omega[0][0] + omega[0][1] * (s + t) + omega[1][1] * s * t;
            }
            v[i][i] += s2;
        }
        let mut r: Vec<f64> = (0..n).map(|i| y[i] - a - b * TIMES[i]).collect();
        for i in 0..n {
            let pivot = v[i][i];
            total += 0.5 * (math::ln(2.0 * std::f64::consts::PI * pivot) + r[i] * r[i] / pivot);
            for j in i + 1..n {
                let factor = v[j][i] / pivot;
                let above = v[i].clone();
                for (entry, above) in v[j].iter_mut().zip(&above).skip(i) {
                    *entry -= factor * above;
                }
                r[j] -= factor * r[i];
            }
        }
    }
    total
}

/// Each subject's exact conditional law of its effects at `model`: its mean and covariance.
fn posteriors(model: &ScientificModel, subjects: &[Vec<f64>]) -> Vec<([f64; 2], [[f64; 2]; 2])> {
    let omega = &model.random_effects[0].covariance;
    let s2 = value(model, "SIGMA_ADD").powi(2);
    let [a, b] = means(model);
    let determinant = omega[0][0] * omega[1][1] - omega[0][1] * omega[0][1];
    let mut precision = [
        [omega[1][1] / determinant, -omega[0][1] / determinant],
        [-omega[0][1] / determinant, omega[0][0] / determinant],
    ];
    for &t in &TIMES {
        for (i, x) in [1.0, t].into_iter().enumerate() {
            for (j, z) in [1.0, t].into_iter().enumerate() {
                precision[i][j] += x * z / s2;
            }
        }
    }
    let d = precision[0][0] * precision[1][1] - precision[0][1] * precision[1][0];
    let c = [
        [precision[1][1] / d, -precision[0][1] / d],
        [-precision[1][0] / d, precision[0][0] / d],
    ];
    subjects
        .iter()
        .map(|y| {
            let mut g = [0.0; 2];
            for (y, &t) in y.iter().zip(&TIMES) {
                let r = (y - a - b * t) / s2;
                g[0] += r;
                g[1] += r * t;
            }
            let mean = [
                c[0][0] * g[0] + c[0][1] * g[1],
                c[1][0] * g[0] + c[1][1] * g[1],
            ];
            (mean, c)
        })
        .collect()
}

fn policy(threads: usize) -> RuntimePolicy {
    RuntimePolicy {
        num_threads: Some(threads),
        ..RuntimePolicy::default()
    }
}

fn two_stage(iterations: usize) -> FitConfig {
    FitConfig {
        population_objective: PopulationObjective::IterativeTwoStageGaussian,
        iterative_two_stage: Some(IterativeTwoStagePolicy::default()),
        max_iterations: iterations,
        ..FitConfig::default()
    }
}

fn saem(burn_in: usize, accumulation: usize) -> FitConfig {
    FitConfig {
        population_objective: PopulationObjective::StochasticApproximationEm,
        saem: Some(SaemPolicy {
            chains: 2,
            adaptation_iterations: burn_in / 2,
            burn_in_iterations: burn_in,
            accumulation_iterations: accumulation,
            ..SaemPolicy::default()
        }),
        ..FitConfig::default()
    }
}

fn importance_em(iterations: usize) -> FitConfig {
    FitConfig {
        population_objective: PopulationObjective::ImportanceSamplingEm,
        importance_em: Some(ImportanceEmPolicy::default()),
        max_iterations: iterations,
        ..FitConfig::default()
    }
}

fn marginal() -> FitConfig {
    FitConfig {
        max_iterations: 200,
        gradient_tolerance: 1e-7,
        ..FitConfig::default()
    }
}

fn optimum(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    config: &FitConfig,
) -> ScientificModel {
    fit_with_optimizer(OptimizerKind::Rtr, plan, population, &policy(4), config)
        .unwrap()
        .model
}

/// `Q` over points of the effects, written out, against the surrogate's value; its derivatives
/// against differences of that value. A read held constant, a fold without the cells' own
/// curvature and an effects' term on another chart each fail one of the three.
#[test]
fn the_surrogate_is_the_written_out_expectation_with_its_exact_derivatives() {
    let (subjects, population) = data(4);
    let plan = plan();
    let laws = posteriors(&plan.model, &subjects);
    let lower = plan.omega_lower().unwrap().to_vec();
    let sets: Vec<SubjectLatentSet> = population
        .subjects
        .iter()
        .zip(&laws)
        .map(|(subject, (mean, _))| {
            let z0 = mean[0] / lower[0][0];
            SubjectLatentSet::Points {
                subject: subject.subject.clone(),
                points: vec![LatentPoint {
                    z: vec![z0, (mean[1] - lower[1][0] * z0) / lower[1][1]],
                    weight: 1.0,
                    covariance: None,
                }],
            }
        })
        .collect();
    let order = ReductionOrder::default();
    let statistics = SufficientStatistics::accumulate(&sets, &lower, order).unwrap();
    // With no design the closed form moves no mean, so the moments are about the present ones.
    let mut design = MuDesign::new(&plan, vec![Default::default(); 4]);
    design.by_class = vec![Default::default()];
    let closed = closed_form_m_step(&plan, &statistics, &design, order).unwrap();
    assert!(closed.moves.is_empty());
    // The closed form writes no Omega here.
    assert_eq!(closed.plan.omega, plan.omega);
    let points = laws
        .iter()
        .map(|(mean, _)| {
            vec![SurrogatePoint {
                eta: mean.to_vec(),
                weight: 1.0,
                covariance: None,
                class: None,
                predictions: None,
            }]
        })
        .collect();
    let policy = policy(1);
    let mut surrogate =
        ConditionalSurrogate::new(plan.clone(), &population, &policy, points, Vec::new())
            .unwrap()
            .over_omega(closed.omega_moments.clone().unwrap());
    let blocks: Vec<SurrogateBlock> = surrogate.coordinates().iter().map(|c| c.block).collect();
    use SurrogateBlock::{Fixed, Omega, Residual};
    assert_eq!(blocks, [Fixed, Residual, Omega, Omega, Omega]);

    let written = |model: &ScientificModel| -> f64 {
        let omega = &model.random_effects[0].covariance;
        let d = omega[0][0] * omega[1][1] - omega[0][1] * omega[0][1];
        let s2 = value(model, "SIGMA_ADD").powi(2);
        let [a, b] = means(model);
        let mut q = 0.0;
        for (y, (eta, _)) in subjects.iter().zip(&laws) {
            for (y, &t) in y.iter().zip(&TIMES) {
                let r = y - a - eta[0] - (b + eta[1]) * t;
                q += 0.5 * (math::ln(2.0 * std::f64::consts::PI * s2) + r * r / s2);
            }
            let form = omega[1][1] * eta[0] * eta[0] - 2.0 * omega[0][1] * eta[0] * eta[1]
                + omega[0][0] * eta[1] * eta[1];
            q += 0.5 * (math::ln(d) + form / d);
        }
        q
    };
    let mut x = surrogate.start().unwrap();
    for (value, by) in x.iter_mut().zip([0.1, -0.2, 0.15, 0.3, -0.1]) {
        *value += by;
    }
    let found = surrogate.evaluate_at(&x).unwrap();
    let direct = written(&surrogate.plan_at(&x).unwrap().model);
    assert!(
        (found.value - direct).abs() < 1e-8 * direct.abs(),
        "{} {direct}",
        found.value
    );
    let h = 1e-5;
    for a in 0..x.len() {
        let mut side = |by: f64| {
            let mut at = x.clone();
            at[a] += by;
            surrogate.evaluate_at(&at).unwrap()
        };
        let (up, down) = (side(h), side(-h));
        let slope = (up.value - down.value) / (2.0 * h);
        assert!(
            (slope - found.gradient[a]).abs() < 1e-5 * slope.abs().max(1.0),
            "gradient {a}: {slope} {}",
            found.gradient[a]
        );
        for b in 0..x.len() {
            let slope = (up.gradient[b] - down.gradient[b]) / (2.0 * h);
            assert!(
                (slope - found.hessian[a][b]).abs() < 1e-5 * slope.abs().max(1.0),
                "Hessian {a} {b}: {slope} {}",
                found.hessian[a][b]
            );
        }
    }
}

/// The two-stage stage's step is EM's here, so the exact optimum does not move and the stage
/// reaches it. The effects' second moment, the closed form with the records' term left out, moves
/// the optimum's variance by more than a tenth.
#[test]
fn the_two_stage_stage_ends_at_the_exact_optimum() {
    let (subjects, population) = data(60);
    let plan = plan();
    let best = optimum(&plan, &population, &marginal());
    let start = plan.with_model_values(best.clone()).unwrap();
    let moved = fit_iterative_two_stage(&start, &population, &policy(4), &two_stage(1)).unwrap();
    let change = moved.iterations[0].chart_change.expect("an iteration");
    assert!(change < 1e-4, "the optimum moved by {change}");
    let direct = exact(&best, &subjects);
    let laplace = moved.iterations[0].laplace_objective;
    assert!(
        (laplace - direct).abs() < 1e-6 * direct,
        "{laplace} {direct}"
    );

    let laws = posteriors(&best, &subjects);
    let second: f64 =
        laws.iter().map(|(m, c)| m[0] * m[0] + c[0][0]).sum::<f64>() / laws.len() as f64;
    let variance = best.random_effects[0].covariance[0][0];
    eprintln!("variance {variance}, second moment {second}");
    assert!((second / variance - 1.0).abs() > 0.1, "{second} {variance}");

    let fit = fit_iterative_two_stage(&plan, &population, &policy(4), &two_stage(300)).unwrap();
    let excess = exact(&fit.model, &subjects) - direct;
    eprintln!("{excess} after {} ({:?})", fit.iterations.len(), fit.stop);
    assert!((-1e-6..1e-3).contains(&excess), "it ends {excess} above");
}

/// Under a population prior on every coordinate, Omega's inverse-Wishart among them, the stage's
/// fixed point is the penalized marginal fit's optimum.
#[test]
fn a_prior_on_omega_joins_the_numerical_step() {
    let (_, population) = data(20);
    let plan = plan();
    let prior = json!({"schema_version": "mantra.population-prior/v1alpha1", "factors": [
            {"kind": "scalar", "parameter": "B", "measure": "chart", "chart": "identity_euclidean",
             "family": {"kind": "normal", "mean": 0.0, "dispersion": {"sd": 0.1}}},
            {"kind": "inverse_wishart", "block": "IIV", "effects": ["ETA_A", "ETA_B"],
             "input": {"convention": "mode", "matrix": [[2.0, 0.0], [0.0, 0.1]], "df": 30}}]});
    let with = |config: FitConfig| FitConfig {
        population_prior: Some(Box::new(serde_json::from_value(prior.clone()).unwrap())),
        ..config
    };
    let free = optimum(&plan, &population, &marginal());
    let best = optimum(&plan, &population, &with(marginal()));
    let gap = |a: &ScientificModel, b: &ScientificModel| {
        (a.random_effects[0].covariance[0][0] / b.random_effects[0].covariance[0][0] - 1.0).abs()
    };
    assert!(gap(&best, &free) > 0.01, "the prior must matter");
    let start = plan.with_model_values(best.clone()).unwrap();
    let moved =
        fit_iterative_two_stage(&start, &population, &policy(1), &with(two_stage(1))).unwrap();
    let change = moved.iterations[0].chart_change.expect("an iteration");
    assert!(change < 1e-4, "the penalized optimum moved by {change}");
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn the_draw_stages_reach_the_exact_optimum() {
    let (subjects, population) = data(60);
    let plan = plan();
    let direct = exact(&optimum(&plan, &population, &marginal()), &subjects);
    let fit = fit_saem(&plan, &population, &policy(4), &saem(300, 300)).unwrap();
    let excess = exact(&fit.model, &subjects) - direct;
    eprintln!("SAEM {excess} {:?}", fit.stop);
    assert!((-1e-6..0.2).contains(&excess), "SAEM ends {excess} above");
    let fit = fit_importance_em(&plan, &population, &policy(4), &importance_em(100)).unwrap();
    let excess = exact(&fit.model, &subjects) - direct;
    eprintln!("importance EM {excess} {:?}", fit.stop);
    assert!((-1e-6..0.2).contains(&excess), "it ends {excess} above");
}

#[test]
fn a_stage_that_moves_omega_is_the_same_at_any_thread_count() {
    let (_, population) = data(9);
    let plan = plan();
    let run = |threads: usize| {
        let policy = policy(threads);
        let mut annealed = saem(4, 4);
        annealed.saem.as_mut().unwrap().annealing = Some(SaemAnnealing {
            iterations: 3,
            factor: 0.95,
        });
        let sampled = fit_saem(&plan, &population, &policy, &annealed).unwrap();
        assert!(sampled.iterations[0].annealed_variances.is_some());
        assert!(sampled
            .iterations
            .last()
            .unwrap()
            .annealed_variances
            .is_none());
        let stages = [
            fit_iterative_two_stage(&plan, &population, &policy, &two_stage(3))
                .unwrap()
                .model,
            sampled.model,
            fit_importance_em(&plan, &population, &policy, &importance_em(2))
                .unwrap()
                .model,
        ];
        stages.map(|model| serde_json::to_string(&model).unwrap())
    };
    let one = run(1);
    assert_eq!(one, run(2));
    assert_eq!(one, run(8));
}

/// The stages take a nonlinear plan that reads every cell of Omega, and refuse what is not derived.
#[test]
fn a_nonlinear_plan_runs_and_a_first_order_maximization_is_refused() {
    let plan = omega_sigma::OmegaModel::VarianceForm.start_plan();
    let population = omega_sigma::omega_cohort(1, 10);
    let policy = policy(4);
    let moved = |model: &ScientificModel| {
        assert_ne!(
            model.random_effects[0].covariance,
            plan.model.random_effects[0].covariance
        );
    };
    let fit = fit_iterative_two_stage(&plan, &population, &policy, &two_stage(3)).unwrap();
    assert!(fit.iterations.iter().any(|i| i.accepted), "{:?}", fit.stop);
    moved(&fit.model);
    moved(
        &fit_saem(&plan, &population, &policy, &saem(4, 4))
            .unwrap()
            .model,
    );
    moved(
        &fit_importance_em(&plan, &population, &policy, &importance_em(2))
            .unwrap()
            .model,
    );

    let mut first_order = importance_em(2);
    first_order
        .importance_em
        .as_mut()
        .unwrap()
        .conditional_maximization = ConditionalMaximizationMethod::FirstOrder;
    let message = fit_importance_em(&plan, &population, &policy, &first_order)
        .unwrap_err()
        .to_string();
    assert!(message.contains("moves no coordinate of it"), "{message}");
}

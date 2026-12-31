//! Issue #494: the `npag` stage on plans with occasion effects.
//!
//! The first fixture is linear and Gaussian: `y = A_i + integral (B_i + kappa(t)) dt + e`, the
//! subject's intercept and slope from two atoms and one slope deviation `N(0, Pi)` per occasion. At
//! a support point the records are then a normal vector with covariance `Pi sum_k g_k g_k' +
//! sigma^2 I`, `g_k(t)` the time spent in occasion `k` by `t`, and the mixture's likelihood is
//! written out here apart from every production path. Its last subject has fewer occasions than the
//! rest.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::nonparametric::result::SharedStop;
use mantra_fit::stage::fit_stage;
use mantra_fit::{FitConfig, OptimizerKind, PopulationObjective, SupportDistributionResult};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy, ScientificModel};
use mantra_types::math;
use serde_json::{json, Value};

#[path = "support/linear_gaussian.rs"]
mod linear_gaussian;
#[path = "support/occasion_kernel_recovery.rs"]
mod occasions;
use linear_gaussian::{root, Normals, LMM_MODEL};

const TIMES: [f64; 7] = [0.5, 1.5, 2.5, 4.0, 5.5, 7.0, 8.5];
/// The records that declare each occasion, and where the engine switches to its effects: the
/// occasion's first observation.
const OCCASIONS: [f64; 3] = [0.0, 3.0, 6.0];
const SWITCHES: [f64; 3] = [0.0, 4.0, 7.0];
const ATOMS: [[f64; 2]; 2] = [[-2.0, 0.3], [2.0, -0.3]];

struct Subject {
    occasions: usize,
    y: Vec<f64>,
}

/// The time a subject has spent in `occasion` by `t`.
fn spent(occasions: usize, occasion: usize, t: f64) -> f64 {
    if occasion >= occasions {
        return 0.0;
    }
    let end = if occasion + 1 < occasions {
        SWITCHES[occasion + 1]
    } else {
        f64::INFINITY
    };
    (t.min(end) - SWITCHES[occasion]).max(0.0)
}

fn data(n: usize) -> (Vec<Subject>, SegmentedPopulation) {
    let mut z = Normals(494);
    let (mut records, mut subjects) = (Vec::new(), Vec::new());
    for i in 0..n {
        let occasions = if i + 1 == n { 2 } else { 3 };
        let [a, b] = ATOMS[usize::from(i % 3 > 0)];
        let kappa: Vec<f64> = (0..3).map(|_| 0.4 * z.next()).collect();
        let id = format!("s{i:03}");
        for (k, start) in OCCASIONS.iter().enumerate().take(occasions) {
            records.push(json!({"subject": id, "time": start, "order": 1,
                "source_row": records.len(), "kind": "series_event", "series": "period",
                "value": format!("{}", k + 1)}));
        }
        let mut y = Vec::new();
        for &t in &TIMES {
            let slope: f64 = (0..3).map(|k| kappa[k] * spent(occasions, k, t)).sum();
            let value = 10.0 + a + (0.5 + b) * t + slope + 0.3 * z.next();
            y.push(value);
            records.push(json!({"subject": id, "time": t, "order": null,
                "source_row": records.len(), "kind": "observation", "value": value}));
        }
        subjects.push(Subject { occasions, y });
    }
    let document = json!({"schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "series": [{"id": "period", "value": {"type": "categorical", "levels": ["1", "2", "3"]},
                    "missingness": {"policy": "forbidden"}}],
        "records": records});
    let events = load_event_document(&serde_json::to_vec(&document).unwrap()).unwrap();
    (subjects, compile_event_document(&events.document).unwrap())
}

fn plan() -> ExecutableModelPlan {
    let mut document: Value =
        serde_json::from_slice(&std::fs::read(root().join(LMM_MODEL)).unwrap()).unwrap();
    let model = &mut document["scientific_model"];
    model["parameters"][2]["value"] = json!(0.6);
    model["random_effects"].as_array_mut().unwrap().push(json!({
        "id": "IOV", "effects": ["KAPPA_B"], "covariance": [[0.05]],
        "level": {"occasion": {"trigger": {"kind": "series_change", "series": "period"},
                  "sharing": {"mode": "independent"}, "before_first_boundary": "reject"}}}));
    model["individual_parameters"][1]["expression"]["args"]
        .as_array_mut()
        .unwrap()
        .push(json!({"op": "random_effect", "id": "KAPPA_B"}));
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// Where the occasion effects act in a density written out below.
#[derive(Clone, Copy, PartialEq)]
enum Kappa {
    PerOccasion,
    /// The two readings the stage must not have: no occasion effect, and one drawn afresh for
    /// every record.
    Zero,
    PerRecord,
}

/// `ln N(y; X (theta + eta), V)`.
fn log_density(subject: &Subject, eta: &[f64], pi: f64, sigma: f64, kappa: Kappa) -> f64 {
    let n = TIMES.len();
    let mut v = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            let shared = match kappa {
                Kappa::PerOccasion => true,
                Kappa::Zero => false,
                Kappa::PerRecord => i == j,
            };
            for k in (0..3).filter(|_| shared) {
                let g = |t| spent(subject.occasions, k, t);
                v[i][j] += pi * g(TIMES[i]) * g(TIMES[j]);
            }
        }
        v[i][i] += sigma * sigma;
    }
    let mut r: Vec<f64> = (0..n)
        .map(|i| subject.y[i] - 10.0 - eta[0] - (0.5 + eta[1]) * TIMES[i])
        .collect();
    let mut value = 0.0;
    for i in 0..n {
        let pivot = v[i][i];
        value -= 0.5 * (math::ln(2.0 * std::f64::consts::PI * pivot) + r[i] * r[i] / pivot);
        for j in i + 1..n {
            let factor = v[j][i] / pivot;
            let above = v[i].clone();
            for (entry, above) in v[j].iter_mut().zip(&above).skip(i) {
                *entry -= factor * above;
            }
            r[j] -= factor * r[i];
        }
    }
    value
}

/// Each subject's `ln sum_k p_k Psi_ik` at the fit's support and weights.
fn subjects_at(
    fit: &SupportDistributionResult,
    subjects: &[Subject],
    (pi, sigma): (f64, f64),
    kappa: Kappa,
) -> Vec<f64> {
    subjects
        .iter()
        .map(|subject| {
            let terms: Vec<f64> = fit
                .support
                .iter()
                .map(|p| math::ln(p.weight) + log_density(subject, &p.eta, pi, sigma, kappa))
                .collect();
            math::log_sum_exp(&terms)
        })
        .collect()
}

fn scales(model: &ScientificModel) -> (f64, f64) {
    let sigma = model.parameters.iter().find(|p| p.id.0 == "SIGMA_ADD");
    let pi = model.random_effects.iter().find(|b| b.id.0 == "IOV");
    (pi.unwrap().covariance[0][0], sigma.unwrap().value)
}

fn config(rules: Value) -> FitConfig {
    let mut declared = json!({"box": {"lower": [-4.0, -1.5], "upper": [4.0, 1.5]},
        "initial_points": 128, "probes": 64, "occasion_nodes_per_effect": 2,
        "shared": {"max_rounds": 60, "tolerance": 1e-7}});
    let merged = declared.as_object_mut().unwrap();
    merged.extend(rules.as_object().unwrap().clone());
    FitConfig {
        population_objective: PopulationObjective::DiscreteMixingContinuous,
        support_distribution: Some(serde_json::from_value(declared).unwrap()),
        ..FitConfig::default()
    }
}

fn run(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    threads: usize,
    config: &FitConfig,
) -> mantra_types::Result<SupportDistributionResult> {
    let policy = RuntimePolicy {
        num_threads: Some(threads),
        ..RuntimePolicy::default()
    };
    // The entry point the command line and a pipeline take, which reads the catalog first.
    let stage = fit_stage(
        "npag",
        OptimizerKind::Npag,
        plan,
        population,
        &policy,
        config,
    )?;
    Ok(stage.support_distribution().unwrap().clone())
}

/// The mixture's likelihood, its maximum over the support and the shared parameters, all against
/// the densities written out above.
#[test]
fn the_occasion_effects_are_integrated_and_their_covariance_estimated() {
    let (plan, (subjects, population)) = (plan(), data(15));
    let fit = run(&plan, &population, 4, &config(json!({}))).unwrap();
    assert!(fit.completed(), "{:?} {:?}", fit.grid_stop, fit.shared_stop);
    assert_eq!(fit.shared_stop, SharedStop::Settled);
    assert_eq!(fit.objective_name, "DiscreteMixingContinuous");
    assert_eq!(fit.effects, ["ETA_A", "ETA_B"]);
    assert_eq!(fit.held_as_reference, ["A", "B"]);
    let at = scales(&fit.model);
    let exact = subjects_at(&fit, &subjects, at, Kappa::PerOccasion);
    for (found, exact) in fit.subjects.iter().zip(&exact) {
        let value = found.log_density;
        assert!((value - exact).abs() < 1e-8, "{value} vs {exact}");
    }
    let total: f64 = exact.iter().sum();
    assert!((fit.log_likelihood - total).abs() < 1e-7);
    // Either wrong reading of the occasion effects is another number.
    for wrong in [Kappa::Zero, Kappa::PerRecord] {
        let other: f64 = subjects_at(&fit, &subjects, at, wrong).iter().sum();
        println!("another reading is {} away", (other - total).abs());
        assert!((other - total).abs() > 1.0);
    }
    // The grid is exact here, so two more nodes change nothing.
    let integral = fit.occasion_integral.as_ref().unwrap();
    assert!((integral.log_likelihood_two_more_nodes - total).abs() < 1e-7);
    assert_eq!((integral.nodes_per_effect, integral.nodes), (2, 8));
    assert_eq!((integral.occasions, integral.unconverged_modes), (3, 0));
    assert_eq!(integral.effects, ["KAPPA_B"]);
    assert!(integral.covariance_moved);

    // At the fit's support no shared parameter improves the exact likelihood.
    let moved = |pi: f64, sigma: f64| -> f64 {
        let at = (at.0 * math::exp(pi), at.1 * math::exp(sigma));
        subjects_at(&fit, &subjects, at, Kappa::PerOccasion)
            .iter()
            .sum()
    };
    let h = 1e-4;
    let slopes = [
        (moved(h, 0.0) - moved(-h, 0.0)) / (2.0 * h),
        (moved(0.0, h) - moved(0.0, -h)) / (2.0 * h),
    ];
    println!("Pi {} sigma {} slopes {slopes:?}", at.0, at.1);
    assert!(slopes.iter().all(|s| s.abs() < 0.02), "{slopes:?}");
    assert!(moved(0.2, 0.0) < total - 0.05 && moved(-0.2, 0.0) < total - 0.05);
    let start = subjects_at(&fit, &subjects, scales(&plan.model), Kappa::PerOccasion);
    assert!(total - start.iter().sum::<f64>() > 10.0, "both moved");
    assert!((0.08..0.3).contains(&at.0) && (0.2..0.4).contains(&at.1));

    // Nor does another support: the exact directional derivative over the box.
    let mut largest = f64::NEG_INFINITY;
    for i in 0..=80 {
        for j in 0..=60 {
            let eta = [-4.0 + 0.1 * i as f64, -1.5 + 0.05 * j as f64];
            let ratios = subjects.iter().zip(&exact).map(|(subject, whole)| {
                let point = log_density(subject, &eta, at.0, at.1, Kappa::PerOccasion);
                math::exp(point - whole)
            });
            largest = largest.max(ratios.sum::<f64>() - subjects.len() as f64);
        }
    }
    println!("largest directional derivative {largest}");
    assert!(largest < 0.1, "{largest}");

    // The subject-level covariance is not read; the package's own form comes back.
    assert_eq!(fit.model.random_effects[0], plan.model.random_effects[0]);
    assert_eq!(fit.model.random_effects.len(), 2);
    let ids = |m: &ScientificModel| -> Vec<String> {
        m.parameters.iter().map(|p| p.id.0.clone()).collect()
    };
    assert_eq!(ids(&fit.model), ids(&plan.model));
}

/// A simulation of new subjects would need fresh occasion effects beside each support point.
#[test]
fn a_simulation_from_the_support_is_refused_by_name() {
    let (plan, (_, population)) = (plan(), data(6));
    let fit = run(
        &plan,
        &population,
        4,
        &config(json!({"shared": {"update": false}})),
    )
    .unwrap();
    let error = mantra_fit::nonparametric::predictive::support_predictive(
        &fit,
        &plan,
        &population,
        &RuntimePolicy::default(),
        &mantra_engine::SimulationConfig::default(),
        "",
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("occasion-level random effects"), "{error}");
}

/// The same bits at any thread count, both bootstraps included, and a held shared stage keeps the
/// package's occasion covariance.
#[test]
fn results_do_not_depend_on_the_thread_count() {
    let (plan, (_, population)) = (plan(), data(6));
    for mode in ["fixed_support", "adaptive"] {
        let config = config(json!({"shared": {"max_rounds": 1}, "initial_points": 32,
            "bootstrap": {"replicates": 2, "seed": 7, "mode": mode}}));
        let mut runs = [1, 2, 8].map(|threads| {
            let mut fit = run(&plan, &population, threads, &config).unwrap();
            fit.execution = None;
            serde_json::to_string(&fit).unwrap()
        });
        let fit: SupportDistributionResult = serde_json::from_str(&runs[0]).unwrap();
        let bootstrap = fit.bootstrap.unwrap();
        assert_eq!((bootstrap.replicates.len(), bootstrap.failed), (2, 0));
        assert_eq!(bootstrap.replicates[0].mean.as_ref().unwrap().len(), 2);
        let first = std::mem::take(&mut runs[0]);
        assert!(runs[1..].iter().all(|other| *other == first), "{mode}");
    }
    let held = run(
        &plan,
        &population,
        4,
        &config(json!({"shared": {"update": false}})),
    )
    .unwrap();
    assert_eq!(held.shared_stop, SharedStop::Held);
    assert_eq!(held.model, plan.model);
    assert!(!held.occasion_integral.unwrap().covariance_moved);
}

/// An occasion effect on a nonlinear kernel, where the grid is an approximation: more nodes come
/// closer to a fine grid's value, and the result says how far two more are.
#[test]
fn a_nonlinear_kernel_reports_what_its_grid_leaves_out() {
    let kernel = occasions::Kernel::ALL[0];
    let start = occasions::start_of(kernel);
    let model = kernel.model(&start, 0.2, 2.0 * kernel.sigma(), occasions::Mode::Occasion);
    let plan = occasions::plan(&model);
    let population = occasions::population(kernel, occasions::SEED, 8);
    let effects = plan.eta_dimension();
    let at = |nodes: usize| {
        let config = config(json!({
            "box": {"lower": vec![-1.0; effects], "upper": vec![1.0; effects]},
            "initial_points": 24, "grid": {"max_cycles": 2}, "probes": 8,
            "occasion_nodes_per_effect": nodes, "shared": {"update": false}}));
        run(&plan, &population, 4, &config).unwrap()
    };
    let (one, five) = (at(1), at(5));
    let left_out = |fit: &SupportDistributionResult| {
        let integral = fit.occasion_integral.as_ref().unwrap();
        (integral.log_likelihood_two_more_nodes - fit.log_likelihood).abs()
    };
    println!(
        "two more nodes: {} at one, {} at five",
        left_out(&one),
        left_out(&five)
    );
    assert!(left_out(&five) < 1e-3 && left_out(&five) < left_out(&one));
    let moving = config(json!({
        "box": {"lower": vec![-1.0; effects], "upper": vec![1.0; effects]},
        "initial_points": 24, "grid": {"max_cycles": 2}, "probes": 8,
        "shared": {"max_rounds": 2}}));
    let fit = run(&plan, &population, 4, &moving).unwrap();
    assert!(
        fit.log_likelihood > five.log_likelihood,
        "the shared step gains"
    );
}

#[test]
fn a_grid_that_cannot_be_formed_is_refused_by_name() {
    let (plan, (_, population)) = (plan(), data(6));
    let refused = |rules: Value| {
        run(&plan, &population, 2, &config(rules))
            .unwrap_err()
            .to_string()
    };
    let none = refused(json!({"occasion_nodes_per_effect": 0}));
    assert!(none.contains("occasion_nodes_per_effect"), "{none}");
    let many = refused(json!({"occasion_nodes_per_effect": 60}));
    assert!(many.contains("points"), "{many}");
    // The box is over the subject-level effects alone.
    let wide = refused(json!({"box": {"lower": vec![-1.0; 3], "upper": vec![1.0; 3]}}));
    assert!(wide.contains("support box"), "{wide}");
}

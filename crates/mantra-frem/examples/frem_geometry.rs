// Matrices here are indexed by row and column together.
#![allow(clippy::needless_range_loop)]

//! Issue #213's research prototype (`validation/frem_geometry/`): at one point of a baseline FREM
//! package (a fit's estimates, or the truth), what the joint model says of the association
//! between the response effects and the covariates, and what the realized experiment says of the
//! parameters, each by production code and by `mantra-reference`.
//!
//! `cargo run --release -p mantra-frem --example frem_geometry -- <package.json> <events.json>
//! <oracle.json> <out.json> [--nodes N] [--threads N] [--louis CHAINS,BURN_IN,DRAWS,SEED[;...]]`
//! writes:
//!
//! - **association**: for each covariate subset, `A(S)`, the squared canonical correlations, the
//!   coefficients `B_S`, the remaining covariance `V_S` and each effect's fraction explained, with
//!   the gradient of each over the closures' chart (first-order duals through `mantra-frem`'s
//!   Cholesky-based conditioning, the code `frem report` runs), and the same values from the
//!   oracle's sweep, elimination determinants and inertia bisection;
//! - **laplace**: the production objective, its gradient and its observed Hessian
//!   (`LaplaceContinuous`'s own closure);
//! - **exact**: the exact marginal `-ln p(y, c_O)`, its gradient, its observed information and
//!   Louis' two terms, by the oracle's quadrature at `N` and `2N` nodes per effect, with the sum
//!   over subjects of the outer product of their scores;
//! - **louis** (on request): the production Louis information with its Monte Carlo error, once
//!   per declared setting.
//!
//! The response model is the study's own: one-compartment oral with log-normal clearance and
//! volume, a known absorption rate and a proportional error. `oracle.json` carries the records as
//! the script that simulated them holds them (times, concentrations, covariate coordinates), so
//! the oracle reads nothing the engine parsed.

use mantra_data::{compile_event_document, load_event_document};
use mantra_engine::covariates::bind_series_backed_covariates;
use mantra_engine::evaluate_population;
use mantra_fit::expectation_maximization::{latent_centering, MuDesign};
use mantra_frem::coefficients::{cholesky_generic, conditional_coefficients};
use mantra_information::louis::{complete_data_louis_information, LouisRequest};
use mantra_information::{
    population_laplace_nll_implicit_function_theorem_closure, theta_parameter_names,
};
use mantra_manifolds::CovarianceChart;
use mantra_model::{load_model_package, DualNumber, ForwardValue, RuntimePolicy};
use mantra_reference::frem_geometry::{
    jet_normal_loglik_sd, jet_one_compartment_oral, reference_frem_association,
    reference_frem_incremental_association, reference_frem_quadrature_marginal, Jet2,
    ReferenceFremJoint,
};
use serde_json::{json, Value};

const RESPONSES: usize = 2;
const SUBSETS: [(&str, &[usize]); 3] = [("WT", &[0]), ("AGE", &[1]), ("WT+AGE", &[0, 1])];
const EFFECTS: [&str; 2] = ["ETA_CL", "ETA_V"];
const COVARIATES: [&str; 2] = ["WT", "AGE"];

/// The joint factor's cell a chart coordinate moves, from its label.
fn factor_cell(label: &str) -> Option<(usize, usize)> {
    let rest = label
        .strip_prefix("omega_log_cholesky_")
        .or_else(|| label.strip_prefix("frem_log_cholesky_"))?;
    let (row, column) = rest.split_once('_')?;
    Some((row.parse().ok()?, column.parse().ok()?))
}

fn position(labels: &[String], label: &str) -> usize {
    labels
        .iter()
        .position(|name| name == label)
        .unwrap_or_else(|| panic!("the chart has no coordinate {label}: {labels:?}"))
}

/// The joint covariance over `(eta, z)` as first-order duals of the chart, through its factor.
fn joint_covariance(labels: &[String], point: &[f64]) -> Vec<Vec<ForwardValue>> {
    let d = point.len();
    let dimension = RESPONSES + COVARIATES.len();
    let zero = ForwardValue::constant(0.0, d);
    let mut factor = vec![vec![zero.clone(); dimension]; dimension];
    for (index, label) in labels.iter().enumerate() {
        let Some((row, column)) = factor_cell(label) else {
            continue;
        };
        let mut gradient = vec![0.0; d];
        gradient[index] = 1.0;
        let coordinate = ForwardValue::with_gradient(point[index], &gradient).expect("first order");
        factor[row][column] = if row == column {
            coordinate.exp()
        } else {
            coordinate
        };
    }
    (0..dimension)
        .map(|a| {
            (0..dimension)
                .map(|b| {
                    (0..dimension).fold(zero.clone(), |sum, c| {
                        sum.add(&factor[a][c].multiply(&factor[b][c]))
                    })
                })
                .collect()
        })
        .collect()
}

fn dual(value: &ForwardValue) -> Value {
    json!({"value": value.value, "gradient": value.derivatives})
}

fn log_determinant(matrix: &[Vec<ForwardValue>]) -> ForwardValue {
    let lower = cholesky_generic(matrix).expect("a positive definite block");
    let d = matrix[0][0].dimension();
    (0..matrix.len()).fold(ForwardValue::constant(0.0, d), |sum, i| {
        sum.add(&lower[i][i].log().expect("a positive pivot").scale(2.0))
    })
}

/// `A(S)` with its gradient, from Cholesky pivots of the marginal and remaining covariances.
fn association_of(omega: &[Vec<ForwardValue>], remaining: &[Vec<ForwardValue>]) -> ForwardValue {
    let marginal: Vec<Vec<ForwardValue>> = (0..RESPONSES)
        .map(|a| (0..RESPONSES).map(|b| omega[a][b].clone()).collect())
        .collect();
    log_determinant(&marginal)
        .subtract(&log_determinant(remaining))
        .scale(0.5)
}

fn association_section(labels: &[String], point: &[f64]) -> Value {
    let omega = joint_covariance(labels, point);
    let plain: Vec<Vec<f64>> = omega
        .iter()
        .map(|row| row.iter().map(|cell| cell.value).collect())
        .collect();
    let at = |a: usize, b: usize| omega[a][b].clone();
    let mut subsets = Vec::new();
    let mut remaining_of = Vec::new();
    for (name, subset) in SUBSETS {
        let conditional = conditional_coefficients(&at, RESPONSES, subset).expect("conditioning");
        let nats = association_of(&omega, &conditional.remaining);
        // rho^2: the eigenvalues of L^-1 (Omega_ee - V_S) L^-T, by the workspace's Jacobi solver.
        let marginal: Vec<Vec<f64>> = (0..RESPONSES)
            .map(|a| (0..RESPONSES).map(|b| plain[a][b]).collect())
            .collect();
        let lower = mantra_model::cholesky(&marginal).expect("the response block");
        let mut whitened = vec![vec![0.0; RESPONSES]; RESPONSES];
        // Forward substitution on both sides.
        let explained: Vec<Vec<f64>> = (0..RESPONSES)
            .map(|a| {
                (0..RESPONSES)
                    .map(|b| plain[a][b] - conditional.remaining[a][b].value)
                    .collect()
            })
            .collect();
        let solve = |column: &[f64]| -> Vec<f64> {
            let mut x = vec![0.0; RESPONSES];
            for i in 0..RESPONSES {
                let partial: f64 = (0..i).map(|c| lower[i][c] * x[c]).sum();
                x[i] = (column[i] - partial) / lower[i][i];
            }
            x
        };
        let half: Vec<Vec<f64>> = (0..RESPONSES)
            .map(|b| solve(&(0..RESPONSES).map(|a| explained[a][b]).collect::<Vec<_>>()))
            .collect();
        for a in 0..RESPONSES {
            let row = solve(&(0..RESPONSES).map(|b| half[b][a]).collect::<Vec<_>>());
            whitened[a].copy_from_slice(&row);
        }
        for a in 0..RESPONSES {
            for b in 0..a {
                let mean = 0.5 * (whitened[a][b] + whitened[b][a]);
                whitened[a][b] = mean;
                whitened[b][a] = mean;
            }
        }
        let squared = mantra_model::eigen::symmetric_eigenvalues(&whitened).expect("eigenvalues");
        let oracle = reference_frem_association(&plain, RESPONSES, subset);
        let fraction: Vec<Value> = (0..RESPONSES)
            .map(|r| {
                let explained = ForwardValue::constant(1.0, point.len())
                    .subtract(&conditional.remaining[r][r].divide(&omega[r][r]));
                json!({"effect": EFFECTS[r], "fraction_explained": dual(&explained),
                       "remaining_variance": dual(&conditional.remaining[r][r]),
                       "coefficients": subset.iter().enumerate().map(|(k, &covariate)| json!({
                           "covariate": COVARIATES[covariate],
                           "coefficient": dual(&conditional.coefficients[r][k])})).collect::<Vec<_>>()})
            })
            .collect();
        subsets.push(json!({
            "subset": name,
            "nats": dual(&nats),
            "squared_canonical_correlations": squared,
            "effects": fraction,
            "oracle": oracle.as_ref().map(|found| json!({
                "nats": found.nats,
                "squared_canonical_correlations": found.squared_canonical_correlations,
                "smallest_unexplained": found.smallest_unexplained})),
        }));
        remaining_of.push(conditional.remaining);
    }
    // A(T | S) = 1/2 ln(det V_S / det V_{S u T}).
    let incremental: Vec<Value> = [("AGE|WT", 0usize, [0usize], [1usize]), ("WT|AGE", 1, [1], [0])]
        .iter()
        .map(|(name, given, given_set, added)| {
            let nats = log_determinant(&remaining_of[*given])
                .subtract(&log_determinant(&remaining_of[2]))
                .scale(0.5);
            json!({"name": name, "nats": dual(&nats),
                   "oracle": reference_frem_incremental_association(&plain, RESPONSES, given_set, added)})
        })
        .collect();
    json!({"joint_covariance": plain, "subsets": subsets, "incremental": incremental})
}

struct OracleSubject {
    times: Vec<f64>,
    concentrations: Vec<f64>,
    covariates: [Option<f64>; 2],
    /// `ln |dz/dc|` summed over the subject's observed covariates: the density is of the recorded
    /// values, and this term of it has no parameter.
    log_jacobian: f64,
}

struct Exact {
    nll: f64,
    gradient: Vec<f64>,
    information: Vec<Vec<f64>>,
    expected_complete: Vec<Vec<f64>>,
    missing: Vec<Vec<f64>>,
    score_outer: Vec<Vec<f64>>,
    failed: Vec<usize>,
    nodes_without_density: usize,
}

/// The exact marginal over the chart `labels` at `point`, summed over the subjects.
fn exact(
    labels: &[String],
    point: &[f64],
    dose: f64,
    absorption_rate: f64,
    subjects: &[OracleSubject],
    nodes: usize,
) -> Exact {
    let m = point.len();
    let coordinate = |label: &str| {
        let index = position(labels, label);
        Jet2::variable(m, index, point[index])
    };
    let zero = Jet2::constant(m, 0.0);
    let dimension = RESPONSES + COVARIATES.len();
    let mut factor = vec![vec![zero.clone(); dimension]; dimension];
    for (index, label) in labels.iter().enumerate() {
        if let Some((row, column)) = factor_cell(label) {
            let value = Jet2::variable(m, index, point[index]);
            factor[row][column] = if row == column { value.exp() } else { value };
        }
    }
    let omega: Vec<Vec<Jet2>> = (0..dimension)
        .map(|a| {
            (0..dimension)
                .map(|b| {
                    (0..dimension).fold(zero.clone(), |sum, c| {
                        sum.add(&factor[a][c].mul(&factor[b][c]))
                    })
                })
                .collect()
        })
        .collect();
    let mu = [coordinate("frem_mean_WT"), coordinate("frem_mean_AGE")];
    let (log_cl, log_v) = (coordinate("log_CL"), coordinate("log_V"));
    let sigma = coordinate("log_SIGMA_PROP").exp();
    let ka = Jet2::constant(m, absorption_rate);
    let mut out = Exact {
        nll: 0.0,
        gradient: vec![0.0; m],
        information: vec![vec![0.0; m]; m],
        expected_complete: vec![vec![0.0; m]; m],
        missing: vec![vec![0.0; m]; m],
        score_outer: vec![vec![0.0; m]; m],
        failed: Vec::new(),
        nodes_without_density: 0,
    };
    for (index, subject) in subjects.iter().enumerate() {
        let response = |eta: &[f64]| -> Jet2 {
            let cl = log_cl.add_constant(eta[0]).exp();
            let v = log_v.add_constant(eta[1]).exp();
            subject.times.iter().zip(&subject.concentrations).fold(
                zero.clone(),
                |sum, (&time, &observed)| {
                    let prediction = jet_one_compartment_oral(dose, &cl, &v, &ka, time);
                    sum.add(&jet_normal_loglik_sd(
                        observed,
                        &prediction,
                        &sigma.mul(&prediction),
                    ))
                },
            )
        };
        let Some(marginal) = reference_frem_quadrature_marginal(
            &response,
            &ReferenceFremJoint {
                omega: &omega,
                mu: &mu,
                covariates: &subject.covariates,
            },
            nodes,
        ) else {
            out.failed.push(index);
            continue;
        };
        out.nll -= marginal.loglik + subject.log_jacobian;
        out.nodes_without_density += marginal.nodes_without_density;
        for a in 0..m {
            out.gradient[a] -= marginal.score[a];
            for b in 0..m {
                out.information[a][b] += marginal.observed_information[a][b];
                out.expected_complete[a][b] += marginal.expected_complete[a][b];
                out.missing[a][b] += marginal.missing[a][b];
                out.score_outer[a][b] += marginal.score[a] * marginal.score[b];
            }
        }
    }
    out
}

/// The production Louis information under `CHAINS,BURN_IN,DRAWS,SEED`.
fn louis_estimate(
    plan: &mantra_model::ExecutableModelPlan,
    population: &mantra_data::SegmentedPopulation,
    policy: &RuntimePolicy,
    setting: &str,
) -> Value {
    let parts: Vec<u64> = setting.split(',').map(|v| v.parse().unwrap()).collect();
    let request = LouisRequest {
        chains: parts[0] as usize,
        burn_in_sweeps: parts[1] as usize,
        draws: parts[2] as usize,
        seed: parts[3],
        ..LouisRequest::default()
    };
    let design = MuDesign::new(
        plan,
        population
            .subjects
            .iter()
            .map(mantra_engine::covariates::resolve_subject_covariates)
            .collect(),
    );
    let started = std::time::Instant::now();
    let found = match latent_centering(plan, &design) {
        Ok(centering) => {
            complete_data_louis_information(plan, population, policy, &centering, &request)
                .map_err(|error| error.to_string())
        }
        Err(error) => Err(error.to_string()),
    };
    match found {
        Ok(found) => json!({
            "status": "ok",
            "setting": setting,
            "information": found.information.values,
            "standard_error": found.standard_error,
            "standard_error_degrees_of_freedom": found.standard_error_degrees_of_freedom,
            "gradient": found.score,
            "gradient_standard_error": found.score_standard_error,
            "centered": found.centered,
            "request": found.request,
            "proposals": found.proposals,
            "failed_proposals": found.failed_proposals.len(),
            "worst_r_hat": found.worst_r_hat.map(|worst| worst.0),
            "smallest_effective_sample_size": found.smallest_effective_sample_size.map(|least| least.0),
            "seconds": started.elapsed().as_secs_f64()}),
        Err(error) => json!({"status": "failed", "setting": setting, "error": error}),
    }
}

fn largest_difference(a: &[Vec<f64>], b: &[Vec<f64>]) -> f64 {
    let scale = b
        .iter()
        .flatten()
        .fold(0.0_f64, |largest, value| largest.max(value.abs()))
        .max(f64::MIN_POSITIVE);
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .fold(0.0_f64, |largest, (x, y)| largest.max((x - y).abs()))
        / scale
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    assert!(
        args.len() >= 4,
        "usage: frem_geometry <package.json> <events.json> <oracle.json> <out.json> [--nodes N] \
         [--threads N] [--louis CHAINS,BURN_IN,DRAWS,SEED[;...]]"
    );
    let option = |name: &str| {
        args.iter()
            .position(|arg| arg == name)
            .map(|index| args[index + 1].clone())
    };
    let nodes: usize = option("--nodes").map_or(12, |value| value.parse().unwrap());
    let package = std::fs::read(&args[0]).unwrap();
    let population = compile_event_document(
        &load_event_document(&std::fs::read(&args[1]).unwrap())
            .unwrap()
            .document,
    )
    .unwrap();
    let plan = bind_series_backed_covariates(
        load_model_package(&package)
            .unwrap()
            .package
            .compile()
            .unwrap(),
        &population.declarations,
    )
    .unwrap();
    let labels = theta_parameter_names(&plan);
    let mut point = plan.free_fixed_coordinates();
    point.extend(plan.free_residual_log_coordinates());
    point.extend(
        plan.free_omega_chart_point()
            .unwrap()
            .coordinates()
            .unwrap(),
    );
    point.extend(plan.frem_coordinates());
    assert_eq!(labels.len(), point.len());

    let oracle: Value = serde_json::from_slice(&std::fs::read(&args[2]).unwrap()).unwrap();
    let numbers = |value: &Value| -> Vec<f64> {
        value
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect()
    };
    let subjects: Vec<OracleSubject> = oracle["subjects"]
        .as_array()
        .unwrap()
        .iter()
        .map(|subject| OracleSubject {
            times: numbers(&subject["times"]),
            concentrations: numbers(&subject["concentrations"]),
            covariates: [subject["z"][0].as_f64(), subject["z"][1].as_f64()],
            log_jacobian: subject["log_jacobian"].as_f64().unwrap(),
        })
        .collect();
    assert_eq!(subjects.len(), population.subjects.len());
    let dose = oracle["dose"].as_f64().unwrap();
    let absorption_rate = oracle["absorption_rate"].as_f64().unwrap();

    let policy = RuntimePolicy {
        eta_tolerance: 1e-10,
        eta_max_iterations: 500,
        num_threads: option("--threads").map(|value| value.parse().unwrap()),
        ..RuntimePolicy::default()
    };
    let laplace = match (
        evaluate_population(&plan, &population, &policy).map(|evaluation| evaluation.objective),
        population_laplace_nll_implicit_function_theorem_closure(&plan, &population, &policy),
    ) {
        (Ok(Some(objective)), Ok((gradient, hessian))) => json!({
            "status": "ok", "objective": objective,
            "gradient": gradient.gradient.values,
            "hessian": hessian.information.values}),
        (objective, closure) => json!({
            "status": "failed",
            "error": objective.err().map(|e| e.to_string())
                .or_else(|| closure.err().map(|e| e.to_string()))
                .unwrap_or_else(|| "no objective".into())}),
    };

    let coarse = exact(&labels, &point, dose, absorption_rate, &subjects, nodes);
    let fine = exact(&labels, &point, dose, absorption_rate, &subjects, 2 * nodes);
    let exact_section = json!({
        "nodes": [nodes, 2 * nodes],
        "failed_subjects": fine.failed,
        "nodes_without_density": fine.nodes_without_density,
        "nll": fine.nll,
        "gradient": fine.gradient,
        "observed_information": fine.information,
        "expected_complete_information": fine.expected_complete,
        "missing_information": fine.missing,
        "score_outer_product": fine.score_outer,
        "integration_error": {
            "nll": (coarse.nll - fine.nll).abs(),
            "information_over_largest_entry": largest_difference(&coarse.information, &fine.information)},
    });

    // One estimate per declared setting, `;`-separated: the production default and a longer run
    // answer different questions of the same identity.
    let louis: Vec<Value> = option("--louis")
        .map(|settings| {
            settings
                .split(';')
                .map(|setting| louis_estimate(&plan, &population, &policy, setting))
                .collect()
        })
        .unwrap_or_default();

    let report = json!({
        "parameters": labels,
        "point": point,
        "subjects": subjects.len(),
        "association": association_section(&labels, &point),
        "laplace": laplace,
        "exact": exact_section,
        "louis": louis,
    });
    std::fs::write(&args[3], serde_json::to_vec_pretty(&report).unwrap()).unwrap();
}

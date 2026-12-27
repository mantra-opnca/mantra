//! `mantra qsp posterior` (issue #450): the sample against a grid quadrature of the closed-form
//! posterior, both gradient realizations, a failing region, threads, names and refusals.

mod decay;

use decay::{measurements, package, policy, protocol, KMAX, LOG_VALUES, TIMES};
use mantra_model::{GenericOdeBackendChoice, RuntimePolicy};
use mantra_qsp::posterior::{run, QspPosteriorRequest, QspPosteriorResult};
use mantra_types::{math, OdeGradientRealization};
use serde_json::{json, Value};

const SIGMA: f64 = 0.3;
/// Mean and SD of the normal priors on `ln A0` and `ln K`.
const PRIORS: [(f64, f64); 2] = [(1.0, 0.8), (-0.5, 0.6)];

fn request() -> Value {
    let factor = |id: &str, (mean, sd): (f64, f64)| {
        json!({"kind": "scalar", "parameter": id, "measure": "chart", "chart": "log_positive",
               "family": {"kind": "normal", "mean": mean, "dispersion": {"sd": sd}}})
    };
    json!({
        "schema_version": "mantra.qsp-posterior-request/v1alpha1",
        "held": {"schema_version": "mantra.held-parameter-request/v1alpha1",
                 "held": [{"kind": "parameter", "id": "SIGMA"}]},
        "dependence": "independent_records",
        "failure_policy": "refuse_trial",
        "prior": {"schema_version": "mantra.population-prior/v1alpha1",
                  "factors": [factor("A0", PRIORS[0]), factor("K", PRIORS[1])]},
        "sampling": {"seed": 11, "chains": 4, "warmup": 500, "draws": 1500}
    })
}

fn sampled(request: Value, policy: &RuntimePolicy) -> mantra_types::Result<QspPosteriorResult> {
    let request: QspPosteriorRequest = serde_json::from_value(request).unwrap();
    run(
        &package(false),
        &protocol(),
        &measurements(),
        &request,
        policy,
    )
}

/// Mean and SD of each coordinate by a product grid over ten prior SDs.
fn grid() -> [(f64, f64); 2] {
    const N: usize = 1201;
    let axis = |(mean, sd): (f64, f64)| {
        (0..N).map(move |i| mean + sd * 5.0 * (2.0 * i as f64 / (N - 1) as f64 - 1.0))
    };
    let mut sums = [0.0; 5];
    for a in axis(PRIORS[0]) {
        for k in axis(PRIORS[1]) {
            let misfit: f64 = LOG_VALUES
                .iter()
                .flat_map(|(_, values)| TIMES.iter().zip(values))
                .map(|(t, y)| ((math::exp(*y) - math::exp(a - math::exp(k) * t)) / SIGMA).powi(2))
                .sum();
            let prior = ((a - PRIORS[0].0) / PRIORS[0].1).powi(2)
                + ((k - PRIORS[1].0) / PRIORS[1].1).powi(2);
            let w = math::exp(-0.5 * (misfit + prior));
            for (sum, x) in sums.iter_mut().zip([1.0, a, a * a, k, k * k]) {
                *sum += w * x;
            }
        }
    }
    let moments = |first: f64, second: f64| {
        let mean = first / sums[0];
        (mean, (second / sums[0] - mean * mean).sqrt())
    };
    [moments(sums[1], sums[2]), moments(sums[3], sums[4])]
}

fn assert_on_the_grid(result: &QspPosteriorResult) {
    let sample = &result.sample;
    assert!(sample.qualified(), "{:?}", sample.qualification);
    for (s, (mean, sd)) in sample.coordinates.iter().zip(grid()) {
        let (mean_error, sd_error) = (s.mcse_mean.unwrap(), s.mcse_sd.unwrap());
        assert!((s.mean - mean).abs() < 4.0 * mean_error, "{s:?} {mean}");
        assert!((s.sd - sd).abs() < 4.0 * sd_error, "{s:?} {sd}");
        assert!(mean_error < 0.1 * sd, "too few draws to tell: {s:?}");
    }
}

#[test]
fn the_sample_is_the_grids_posterior_under_its_own_name() {
    let result = sampled(request(), &policy(4)).unwrap();
    assert_eq!(
        result.header.objective_name,
        "DeterministicMechanisticPosterior"
    );
    assert_eq!(result.sample.objective_name, result.header.objective_name);
    assert_eq!(result.sample.parameters, ["log_A0", "log_K"]);
    assert!(result.sample.state.contains("no latent vector"));
    assert!(result.sample.start.subjects_at_prior_mean.is_empty());
    assert_on_the_grid(&result);
}

#[test]
fn the_adjoint_gradient_samples_the_same_posterior() {
    let mut adjoint = policy(4);
    // The adjoint transposes the integrator, not the matrix exponential this affine model takes.
    adjoint.generic_ode_solver.backend = GenericOdeBackendChoice::Integrator;
    adjoint.execution.ode_gradient = OdeGradientRealization::CheckpointedAdjoint;
    assert_on_the_grid(&sampled(request(), &adjoint).unwrap());

    let mut contracted = policy(1);
    contracted.execution.ode_gradient = OdeGradientRealization::ContractedAdjoint;
    let error = sampled(request(), &contracted).unwrap_err().to_string();
    assert!(error.contains("contracted adjoint"), "{error}");
}

#[test]
fn threads_change_nothing() {
    let mut short = request();
    short["sampling"] = json!({"seed": 3, "chains": 3, "warmup": 40, "draws": 20});
    let bytes = |threads| {
        serde_json::to_string(&sampled(short.clone(), &policy(threads)).unwrap()).unwrap()
    };
    let one = bytes(1);
    assert_eq!(one, bytes(2));
    assert_eq!(one, bytes(8));
}

/// From `K = KMAX` on the dynamics have no value. The transitions that met it are counted and the
/// sample is not qualified: a density over the experiments that did not fail is never formed.
#[test]
fn a_region_with_no_value_is_counted_and_unqualifies() {
    let mut held = request();
    held["held"]["held"]
        .as_array_mut()
        .unwrap()
        .push(json!({"kind": "parameter", "id": "KMAX"}));
    let request: QspPosteriorRequest = serde_json::from_value(held).unwrap();
    let result = run(
        &package(true),
        &protocol(),
        &measurements(),
        &request,
        &policy(4),
    )
    .unwrap();
    let sample = &result.sample;
    assert!(sample.counts.failed_transitions > 0, "{:?}", sample.counts);
    assert!(!sample.qualified());
    let draws = sample.draws.as_ref().unwrap();
    assert!(draws.iter().all(|d| d.population[1] < math::ln(KMAX)));
}

#[test]
fn what_is_not_this_posterior_is_refused_by_name() {
    let refused = |edit: &dyn Fn(&mut Value), expected: &str| {
        let mut value = request();
        edit(&mut value);
        let error = sampled(value, &policy(1)).unwrap_err().to_string();
        assert!(error.contains(expected), "{error}");
    };
    refused(
        &|r| r["sampling"]["retain_latent"] = json!(true),
        "there are none",
    );
    refused(
        &|r| r["sampling"]["metropolis_gibbs"] = json!({}),
        "metropolis",
    );
    // Every coordinate sampled needs a declared prior.
    refused(
        &|r| {
            r["prior"]["factors"].as_array_mut().unwrap().pop();
        },
        "K",
    );
    let mut captured = policy(1);
    captured.capture_subject_failures = true;
    assert!(sampled(request(), &captured).is_err());
}

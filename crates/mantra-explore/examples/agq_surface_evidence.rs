//! Machine-readable evidence that `mantra explore` scores the adaptive Gauss-Hermite surface
//! (issue #252 follow-up): `agq_surface_evidence [OUTPUT.json]`.
//!
//! One weakly identified, skewed one-eta model (sparse data, wide prior). The oracle is the *true*
//! marginal integral by unwindowed composite Simpson over the whole prior domain (an algorithm
//! unrelated to Gauss-Hermite), so the table says how close each explored surface is to the truth,
//! not only whether it agrees with another quadrature:
//!
//! - `slice`: the held-at-anchor `log_KE` slice of the Laplace evaluand and of the adaptive evaluand
//!   at n = 3, 5, 9, each through `run_exploration` (the code the CLI runs), against the oracle;
//! - `gradient`: the `gradient_activity` chart gradient of the adaptive surface and of the Laplace
//!   surface against central differences of the oracle at the same points;
//! - `curvature`: the Fisher-radial audit's `observed_*_hessian` metric against second differences
//!   of the oracle at the anchor.

use mantra_data::{
    compile_events, DoseAdministration, EventKind, EventRecord, SegmentedPopulation,
};
use mantra_engine::{observation_nll, simulate_subject};
use mantra_explore::*;
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, RuntimePolicy,
};
use mantra_reference::variability::reference_simpson_normal_expectation_on_interval;
use mantra_types::math;
use mantra_types::{SemanticId, SubjectId};
use serde_json::{json, Value};

const OMEGA: f64 = 0.6;
const SLICE_POINTS: usize = 21;
const HALF_WIDTH: f64 = 0.6;

fn plan() -> ExecutableModelPlan {
    load_model_package(
        &serde_json::to_vec(&json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": "agq-explore-evidence",
                "parameters": [
                    {"id": "KE", "value": 0.2, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
                    {"id": "SIGMA", "value": 5.0, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
                ],
                "random_effects": [{"id": "IIV", "effects": ["ETA_KE"], "covariance": [[OMEGA]]}],
                "individual_parameters": [
                    {"id": "ke", "unit": {"symbol": "1/h"}, "expression": {"op": "multiply", "args": [
                        {"op": "fixed", "id": "KE"},
                        {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_KE"}}]}}
                ],
                "components": [{
                    "kind": "matrix_exponential", "id": "PK", "compartments": ["Central"], "transfers": [],
                    "eliminations": [{"compartment": "Central", "rate": "ke"}],
                    "dose_compartment": "Central"
                }],
                "endpoints": [{"id": "DV", "component": "PK",
                               "prediction": {"compartment": {"id": "Central"}},
                               "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA"}}]
            },
            "data_bindings": [], "capability_requirements": [], "extensions": {}
        }))
        .unwrap(),
    )
    .unwrap()
    .package
    .compile()
    .unwrap()
}

fn population() -> SegmentedPopulation {
    let rows: [(&str, &[(f64, f64)]); 5] = [
        ("a", &[(2.0, 61.0), (9.0, 14.0)]),
        ("b", &[(3.0, 40.0)]),
        ("c", &[(1.5, 78.0)]),
        ("d", &[(6.0, 12.0)]),
        ("e", &[(4.0, 55.0)]),
    ];
    let mut records = Vec::new();
    for (name, observations) in rows {
        records.push(EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId(name.into()),
            time: 0.0,
            order: None,
            source_row: 0,
            event: EventKind::Dose {
                administration: DoseAdministration::Iv,
                amount: Some(100.0),
                rate: None,
                duration: None,
                lag: None,
                bioavailability: None,
                tags: Default::default(),
            },
        });
        for (row, (time, value)) in observations.iter().enumerate() {
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: Some(SemanticId("DV".into())),
                subject: SubjectId(name.into()),
                time: *time,
                order: None,
                source_row: row + 1,
                event: EventKind::Observation { value: *value },
            });
        }
    }
    compile_events(&records).unwrap()
}

fn policy() -> RuntimePolicy {
    RuntimePolicy {
        eta_tolerance: 1e-11,
        eta_max_iterations: 400,
        ..RuntimePolicy::default()
    }
}

fn lineage() -> Lineage {
    Lineage {
        model_sha256: "evidence".into(),
        events_sha256: "evidence".into(),
        request_sha256: "evidence".into(),
        runtime_policy_sha256: "evidence".into(),
        engine_version: env!("CARGO_PKG_VERSION").into(),
    }
}

/// `-ln E_z[exp(-g(z))]`, `z ~ N(0, 1)`, by composite Simpson over `[-9, 9]` shifted by the
/// minimum of a coarse scan; the panel count is doubled by the caller to check convergence.
fn neg_log_marginal(g: &dyn Fn(f64) -> f64, intervals: usize) -> f64 {
    let (lo, hi) = (-9.0, 9.0);
    let minimum = (0..=400)
        .map(|i| g(lo + (hi - lo) * i as f64 / 400.0))
        .fold(f64::INFINITY, f64::min);
    let integral = reference_simpson_normal_expectation_on_interval(
        |z| math::exp(-(g(z) - minimum)),
        lo,
        hi,
        intervals,
    );
    minimum - math::ln(integral)
}

/// The true total negative log marginal at `log_KE = c` (other coordinates at the anchor).
fn oracle_total(base: &ExecutableModelPlan, population: &SegmentedPopulation, c: f64) -> f64 {
    let mut coordinates = base.fixed_log_coordinates();
    coordinates[0] = c;
    let candidate = base.with_fixed_log_coordinates(&coordinates).unwrap();
    let scale = OMEGA.sqrt();
    population
        .subjects
        .iter()
        .map(|subject| {
            let data_nll = |z: f64| -> f64 {
                simulate_subject(
                    &candidate,
                    subject,
                    &[scale * z],
                    GenericOdeSolverPolicy::default(),
                )
                .and_then(|predictions| observation_nll(&predictions, candidate.primary_residual()))
                .unwrap_or(f64::INFINITY)
            };
            let coarse = neg_log_marginal(&data_nll, 4000);
            let fine = neg_log_marginal(&data_nll, 8000);
            assert!(
                (coarse - fine).abs() < 1e-7,
                "the Simpson oracle must be converged ({coarse} vs {fine})"
            );
            fine
        })
        .sum()
}

fn request(approximation: Option<usize>, design: Value, summaries: Value, axis: Value) -> Value {
    let mut request = json!({
        "schema_version": "mantra.surface-exploration-request/v1alpha2",
        "anchor": {"kind": "model"},
        "axes": [axis],
        "nuisance_treatment": {"kind": "held_at_anchor"},
        "evaluands": [{
            "id": "nll",
            "kind": if approximation.is_some() {
                "adaptive_gauss_hermite_observed_nll"
            } else {
                "laplace_continuous_observed_nll"
            }
        }],
        "design": design,
        "summaries": summaries,
    });
    if let Some(nodes) = approximation {
        request["marginal_approximation"] =
            json!({"kind": "adaptive_gauss_hermite_continuous", "nodes_per_dimension": nodes});
    }
    request
}

fn explore(request: Value) -> Exploration {
    let request: ExplorationRequest = serde_json::from_value(request).unwrap();
    run_exploration(&plan(), &population(), &request, &policy(), lineage()).unwrap()
}

fn slice_axis() -> Value {
    json!({"target": {"kind": "parameter", "id": "KE"},
           "range": {"chart_offset": [-HALF_WIDTH, HALF_WIDTH]}})
}

fn main() {
    let output = std::env::args().nth(1);
    let base = plan();
    let people = population();
    let design = json!({"kind": "tensor_grid", "points_per_axis": SLICE_POINTS});

    // -- slice
    let laplace = explore(request(None, design.clone(), json!([]), slice_axis()));
    let coordinates: Vec<f64> = laplace.points.iter().map(|p| p.axis_values[0]).collect();
    let oracle: Vec<f64> = coordinates
        .iter()
        .map(|&c| oracle_total(&base, &people, c))
        .collect();
    let mut surfaces = vec![json!({
        "objective": "LaplaceContinuous",
        "nodes_per_dimension": 1,
        "values": laplace.points.iter().map(|p| p.value.unwrap()).collect::<Vec<_>>(),
    })];
    for nodes in [3usize, 5, 9] {
        let adaptive = explore(request(
            Some(nodes),
            design.clone(),
            json!([]),
            slice_axis(),
        ));
        surfaces.push(json!({
            "objective": "AdaptiveGaussHermiteContinuous",
            "nodes_per_dimension": nodes,
            "values": adaptive.points.iter().map(|p| p.value.unwrap()).collect::<Vec<_>>(),
        }));
    }

    // -- gradient activity at Sobol' points
    let sobol = json!({"kind": "scrambled_sobol", "log2_points": 3, "replicates": 1, "seed": 11});
    let activity = json!([{"kind": "gradient_activity", "evaluand": "nll"}]);
    let gradient_runs: Vec<(String, usize, Exploration)> = vec![
        (
            "LaplaceContinuous".into(),
            1,
            explore(request(None, sobol.clone(), activity.clone(), slice_axis())),
        ),
        (
            "AdaptiveGaussHermiteContinuous".into(),
            5,
            explore(request(
                Some(5),
                sobol.clone(),
                activity.clone(),
                slice_axis(),
            )),
        ),
    ];
    let h = 1e-4;
    let mut gradient_rows = Vec::new();
    for (objective, nodes, run) in &gradient_runs {
        for point in &run.points {
            let c = point.axis_values[0];
            let truth = (oracle_total(&base, &people, c + h) - oracle_total(&base, &people, c - h))
                / (2.0 * h);
            gradient_rows.push(json!({
                "objective": objective,
                "nodes_per_dimension": nodes,
                "log_KE": c,
                "explore_gradient": point.axis_gradient.as_ref().unwrap()[0],
                "oracle_gradient": truth,
            }));
        }
    }

    // -- curvature at the anchor
    let anchor = base.fixed_log_coordinates()[0];
    let hh = 2e-3;
    let truth_second = (oracle_total(&base, &people, anchor + hh)
        - 2.0 * oracle_total(&base, &people, anchor)
        + oracle_total(&base, &people, anchor - hh))
        / (hh * hh);
    let radial = |approximation: Option<usize>| -> f64 {
        let metric = if approximation.is_some() {
            "observed_adaptive_gauss_hermite_hessian"
        } else {
            "observed_laplace_hessian"
        };
        let run = explore(request(
            approximation,
            json!({"kind": "fisher_radial", "radii": [0.02], "directions": "coordinate_axes",
                   "curve": {"kind": "chart_ray"}, "metric": metric}),
            json!([{"kind": "fisher_radial_audit", "evaluand": "nll"}]),
            json!({"target": {"kind": "parameter", "id": "KE"}}),
        ));
        let Some(SummaryResult::FisherRadialAudit(audit)) = run.report.summaries.first() else {
            panic!("expected an audit");
        };
        audit.metric_matrix[0][0]
    };
    let adaptive_hessians: Vec<Value> = [3usize, 5, 9]
        .iter()
        .map(|&n| json!({"nodes_per_dimension": n, "hessian": radial(Some(n))}))
        .collect();
    let curvature = json!({
        "log_KE": anchor,
        "oracle_second_difference": truth_second,
        "laplace_hessian": radial(None),
        "adaptive_hessian": adaptive_hessians,
    });

    let report = json!({
        "schema": "agq-surface-evidence/v1",
        "model": "one-eta IV bolus, KE with exp(eta), omega 0.6, 5 sparse subjects",
        "oracle": "unwindowed composite Simpson over [-9, 9] sigma of the prior, 4000 vs 8000 panels",
        "slice": {"axis": "log_KE", "coordinates": coordinates, "oracle": oracle, "surfaces": surfaces},
        "gradient": gradient_rows,
        "curvature": curvature,
    });
    let text = serde_json::to_string_pretty(&report).unwrap();
    match output {
        Some(path) => std::fs::write(path, text + "\n").unwrap(),
        None => println!("{text}"),
    }
}

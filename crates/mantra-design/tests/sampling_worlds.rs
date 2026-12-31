//! Issue #49: the worlds a Bayesian or robust design criterion is evaluated in (declared scenarios,
//! a replacement Omega, a Gauss-Hermite rule, a versioned draw set) and how their values combine,
//! each against the same criterion computed on its own at that world's parameters.

use mantra_data::CanonicalEventDocument;
use mantra_design::sampling::*;
use mantra_model::{ModelPackage, RuntimePolicy};
use mantra_types::math;
use nalgebra::DMatrix;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::PathBuf;

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../validation/design_criteria/fixtures")
}

fn model_json() -> Value {
    serde_json::from_str(
        &std::fs::read_to_string(fixtures().join("oral_combined.model.json")).unwrap(),
    )
    .unwrap()
}

fn template() -> CanonicalEventDocument {
    serde_json::from_str(
        &std::fs::read_to_string(fixtures().join("oral_four.events.json")).unwrap(),
    )
    .unwrap()
}

const OMEGA: [[f64; 3]; 3] = [[0.09, 0.03, 0.0], [0.03, 0.04, 0.0], [0.0, 0.0, 0.25]];
const THETA: [(&str, f64); 5] = [
    ("CL", 4.0),
    ("V", 20.0),
    ("Ka", 1.2),
    ("SIGMA_ADD", 0.1),
    ("SIGMA_PROP", 0.15),
];

/// The model package with some parameters (and optionally Omega) replaced.
fn package_with(parameters: &[(&str, f64)], omega: Option<[[f64; 3]; 3]>) -> ModelPackage {
    let mut m = model_json();
    for p in m["scientific_model"]["parameters"].as_array_mut().unwrap() {
        if let Some((_, v)) = parameters.iter().find(|(id, _)| p["id"] == *id) {
            p["value"] = json!(v);
        }
    }
    if let Some(omega) = omega {
        m["scientific_model"]["random_effects"][0]["covariance"] = json!(omega);
    }
    serde_json::from_value(m).unwrap()
}

const EFFECTS: [&str; 3] = ["ETA_CL", "ETA_V", "ETA_KA"];

fn local_point(parameters: &[(&str, f64)], omega: [[f64; 3]; 3]) -> Value {
    let mut c: Vec<Value> = THETA
        .iter()
        .map(|(id, v)| {
            let v = parameters
                .iter()
                .find(|(p, _)| p == id)
                .map_or(*v, |(_, v)| *v);
            json!({"target": {"kind": "parameter", "id": id}, "natural_value": v})
        })
        .collect();
    for (a, row) in omega.iter().enumerate() {
        for (b, v) in row.iter().enumerate().take(a + 1) {
            let effects = [EFFECTS[a], EFFECTS[b]];
            c.push(
                json!({"target": {"kind": "covariance", "effects": effects}, "natural_value": v}),
            );
        }
    }
    json!({"coordinates": c})
}

/// The first-order Fisher-Rao D-criterion of 24 subjects at 0.5, 2, 6 and 12 h, at the baseline.
fn request(uncertainty: Value) -> Value {
    json!({
        "schema_version": EXPERIMENTAL_DESIGN_REQUEST_SCHEMA,
        "information": {"operator": {"kind": "first_order_fisher_rao", "variant": "full"},
                        "local_point": local_point(&[], OMEGA)},
        "uncertainty": uncertainty,
        "design": {"horizon": {"start": 0.0, "end": 24.0},
                   "groups": [{"id": "g", "subjects": ["subject-1"], "size": 24, "samples": [
                       {"id": "s1", "time": 0.5}, {"id": "s2", "time": 2.0},
                       {"id": "s3", "time": 6.0}, {"id": "s4", "time": 12.0}]}]},
        "search": {"mode": {"kind": "evaluate_only", "designs": []}, "starts": 1, "seed": 1,
                   "max_iterations": 1, "gradient_tolerance": 1e-6, "start_spread": 1.0,
                   "comparators": {"grid_points": 0, "grid_limit": 1, "euclidean": false}},
    })
}

fn run_request(
    package: &ModelPackage,
    request: &ExperimentalDesignRequest,
) -> Result<ExperimentalDesignReport, String> {
    run_experimental_design(package, &template(), request, &RuntimePolicy::default())
        .map_err(|e| e.to_string())
}

fn run(request: Value) -> Result<ExperimentalDesignReport, String> {
    let req: ExperimentalDesignRequest =
        serde_json::from_value(request).map_err(|e| e.to_string())?;
    run_request(&package_with(&[], None), &req)
}

fn refused(request: Value, expected: &str) {
    let error = run(request).expect_err(expected);
    assert!(error.contains(expected), "expected {expected:?} in {error}");
}

/// The local D-criterion of a package compiled at these parameters, computed on its own.
fn local_value(parameters: &[(&str, f64)], omega: Option<[[f64; 3]; 3]>) -> f64 {
    let mut r = request(json!({"kind": "local"}));
    r["information"]["local_point"] = local_point(parameters, omega.unwrap_or(OMEGA));
    let req: ExperimentalDesignRequest = serde_json::from_value(r).unwrap();
    run_request(&package_with(parameters, omega), &req)
        .unwrap()
        .baseline
        .value
        .unwrap()
}

fn scenarios(list: Value) -> Value {
    json!({"source": "scenarios", "scenarios": list})
}

fn two_worlds() -> Value {
    scenarios(json!([
        {"id": "slow", "weight": 0.25, "parameters": {"CL": 3.0}},
        {"id": "fast", "weight": 0.75, "parameters": {"Ka": 2.0}}]))
}

fn close(a: f64, b: f64, rel: f64) -> bool {
    (a - b).abs() <= rel * a.abs().max(b.abs()).max(1.0)
}

fn dm(rows: &[Vec<f64>]) -> DMatrix<f64> {
    DMatrix::from_fn(rows.len(), rows[0].len(), |i, j| rows[i][j])
}

/// `E_pi[Phi]`: each world's value is the criterion computed on its own at that world's
/// parameters, and the aggregate is their declared-weight mean.
#[test]
fn the_bayesian_expected_utility_is_the_weighted_mean_of_each_worlds_own_criterion() {
    let report = run(request(json!({"kind": "bayesian", "worlds": two_worlds()}))).unwrap();
    assert_eq!(report.criterion.aggregation, "bayesian_expected_utility");
    let described = &report.worlds.worlds;
    assert_eq!(described[0].id, "slow");
    assert_eq!(
        described[0].parameters,
        BTreeMap::from([("CL".to_string(), 3.0)])
    );
    assert_eq!(
        described[1].parameters,
        BTreeMap::from([("Ka".to_string(), 2.0)])
    );
    assert!(described[0].omega.is_none());
    assert_ne!(described[0].model_hash, described[1].model_hash);
    let slow = local_value(&[("CL", 3.0)], None);
    let fast = local_value(&[("Ka", 2.0)], None);
    let worlds = &report.baseline.worlds;
    assert!(close(worlds[0].value.unwrap(), slow, 1e-12));
    assert!(close(worlds[1].value.unwrap(), fast, 1e-12));
    let want = 0.25 * slow + 0.75 * fast;
    assert!(close(report.baseline.value.unwrap(), want, 1e-12));
    // An evaluation-only run has nothing to converge.
    assert!(report.selected_converged());
}

/// `Phi(E_pi[G])` is one evaluation on the weighted mean information, a different number from
/// `E_pi[Phi]`: by the concavity of `ln det` it is at least as large.
#[test]
fn the_criterion_of_expected_information_reads_the_weighted_mean_information() {
    let expected = run(request(json!({"kind": "bayesian", "worlds": two_worlds()}))).unwrap();
    let report = run(request(json!({"kind": "bayesian", "worlds": two_worlds(),
                                    "formulation": "criterion_of_expected_information"})))
    .unwrap();
    assert_eq!(
        report.criterion.aggregation,
        "bayesian_criterion_of_expected_information"
    );
    let world = &report.baseline.worlds[0];
    assert_eq!(world.world, "expected_information");
    let g = |i: usize| dm(expected.baseline.worlds[i].information.as_ref().unwrap());
    let mean = g(0) * 0.25 + g(1) * 0.75;
    let want = math::ln(mean.clone().lu().determinant());
    let got = report.baseline.value.unwrap();
    assert!(close(got, want, 1e-10), "{got} vs {want}");
    let reported = dm(world.information.as_ref().unwrap());
    assert!((reported - &mean).amax() <= 1e-12 * mean.amax());
    // ln det is concave: the criterion of the mean is at least the mean of the criteria.
    assert!(got >= expected.baseline.value.unwrap());
}

/// Minimax efficiency against declared references: each world's D-efficiency is
/// `exp((Phi_s - ref_s) / k)`, and the criterion is the smallest.
#[test]
fn robust_minimax_efficiency_is_the_smallest_declared_reference_efficiency() {
    let slow = local_value(&[("CL", 3.0)], None);
    let fast = local_value(&[("Ka", 2.0)], None);
    let report = run(request(json!({"kind": "robust", "worlds": two_worlds(),
        "rule": {"rule": "minimax_efficiency", "references": {"kind": "declared",
                 "values": {"slow": slow + 0.33, "fast": fast + 0.11}, "source": "hand-set"}},
        "surrogate": {"kind": "soft_minimum", "temperature": 0.002}})))
    .unwrap();
    assert_eq!(report.criterion.aggregation, "robust_minimax_efficiency");
    assert!(report
        .criterion
        .surrogate
        .as_ref()
        .unwrap()
        .contains("soft minimum at temperature 0.002"));
    let k = 11.0;
    let want = math::exp(-0.33 / k);
    let got = report.baseline.value.unwrap();
    assert!(close(got, want, 1e-12), "{got} vs {want}");
    let terms = &report.baseline.worlds[1].terms[0];
    assert!(close(terms.log_efficiency.unwrap(), -0.11 / k, 1e-9));
    assert_eq!(terms.reference, Some(fast + 0.11));
    // The soft minimum is below the minimum by at most tau ln 2.
    let search = report.baseline.search_value.unwrap();
    assert!(search <= got && search >= got - 0.002 * math::ln(2.0));
    assert_eq!(report.worlds.reference_optima.len(), 2);
    assert_eq!(report.worlds.reference_optima[0].source, "hand-set");
    // A declared reference set that misses a world is refused by the world's name.
    refused(
        request(json!({"kind": "robust", "worlds": two_worlds(),
            "rule": {"rule": "minimax_efficiency", "references": {"kind": "declared",
                     "values": {"slow": slow}, "source": "hand-set"}}})),
        "robust references declare no value for world fast",
    );
}

/// CVaR at `alpha` is the weighted mean of the worst `alpha` share of the worlds, with a fractional
/// boundary weight; two worlds tied at the boundary leave the value the tied one.
#[test]
fn robust_cvar_takes_the_worst_share_with_a_fractional_boundary_weight() {
    let slow = local_value(&[("CL", 3.0)], None);
    let fast = local_value(&[("Ka", 2.0)], None);
    let report = run(request(json!({"kind": "robust", "worlds": two_worlds(),
        "rule": {"rule": "cvar", "alpha": 0.5}})))
    .unwrap();
    assert_eq!(report.criterion.aggregation, "robust_cvar_0.5");
    // The worst share of 0.5: the worse world's whole weight, then the rest from the other.
    let (worse, worse_weight, better) = if slow < fast {
        (slow, 0.25, fast)
    } else {
        (fast, 0.75, slow)
    };
    let take = f64::min(worse_weight, 0.5);
    let want = (take * worse + (0.5 - take) * better) / 0.5;
    assert!(close(report.baseline.value.unwrap(), want, 1e-12));
    // Tied worlds at the boundary.
    let tied = run(request(json!({"kind": "robust",
        "worlds": scenarios(json!([
            {"id": "a", "weight": 0.5, "parameters": {"CL": 3.0}},
            {"id": "b", "weight": 0.5, "parameters": {"CL": 3.0}}])),
        "rule": {"rule": "cvar", "alpha": 0.5},
        "surrogate": {"kind": "smoothed_tail", "temperature": 0.001}})))
    .unwrap();
    assert!(close(tied.baseline.value.unwrap(), slow, 1e-12));
}

/// A tensor Gauss-Hermite rule on the chart coordinates: with two nodes per dimension the
/// probabilists' nodes are -1 and +1 with weight one half each, so the worlds sit at
/// `theta exp(-+ sd)`.
#[test]
fn a_gauss_hermite_rule_places_its_worlds_at_the_nodes_of_the_declared_prior() {
    let report = run(request(
        json!({"kind": "bayesian", "worlds": {"source": "quadrature",
        "coordinates": [{"parameter": "CL", "sd": 0.3}, {"parameter": "Ka", "sd": 0.5}],
        "nodes_per_dimension": 2}}),
    ))
    .unwrap();
    let worlds = &report.worlds.worlds;
    let ids: Vec<&str> = worlds.iter().map(|w| w.id.as_str()).collect();
    assert_eq!(
        ids,
        ["gh:CL1,Ka1", "gh:CL2,Ka1", "gh:CL1,Ka2", "gh:CL2,Ka2"]
    );
    for w in worlds {
        assert!(close(w.weight, 0.25, 1e-12), "{}", w.weight);
    }
    let cl = |w: &WorldDescription| w.parameters["CL"];
    let ka = |w: &WorldDescription| w.parameters["Ka"];
    assert!(close(cl(&worlds[0]), 4.0 * math::exp(-0.3), 1e-12));
    assert!(close(cl(&worlds[1]), 4.0 * math::exp(0.3), 1e-12));
    assert!(close(ka(&worlds[3]), 1.2 * math::exp(0.5), 1e-12));
    // The aggregate is the mean of the four worlds' own criteria.
    let mean: f64 = worlds
        .iter()
        .map(|w| 0.25 * local_value(&[("CL", cl(w)), ("Ka", ka(w))], None))
        .sum();
    assert!(close(report.baseline.value.unwrap(), mean, 1e-10));
}

/// A versioned draw set is a world per draw, and a scenario may replace Omega.
#[test]
fn a_draw_set_and_a_replacement_omega_are_worlds_of_their_own() {
    let omega = [[0.16, 0.0, 0.0], [0.0, 0.04, 0.0], [0.0, 0.0, 0.09]];
    let report = run(request(
        json!({"kind": "bayesian", "worlds": {"source": "draw_set",
        "version": "v1", "provenance": "two hand-made draws",
        "draws": [{"id": "d1", "weight": 0.5, "omega": omega},
                  {"id": "d2", "weight": 0.5, "parameters": {"V": 25.0}}]}}),
    ))
    .unwrap();
    let worlds = &report.worlds.worlds;
    assert_eq!(worlds[0].id, "d1");
    let described = worlds[0].omega.as_ref().unwrap();
    for (row, want) in described.iter().zip(&omega) {
        for (x, y) in row.iter().zip(want) {
            assert!((x - y).abs() < 1e-15);
        }
    }
    assert!(worlds[0].parameters.is_empty());
    let d1 = local_value(&[], Some(omega));
    let d2 = local_value(&[("V", 25.0)], None);
    assert!(close(report.baseline.worlds[0].value.unwrap(), d1, 1e-12));
    assert!(close(
        report.baseline.value.unwrap(),
        0.5 * d1 + 0.5 * d2,
        1e-12
    ));
}

/// The world set's refusals, each naming the world, parameter or rule it refuses.
#[test]
fn malformed_world_sets_and_rules_are_refused_by_name() {
    let bayes = |worlds: Value| request(json!({"kind": "bayesian", "worlds": worlds}));
    refused(bayes(scenarios(json!([]))), "the world set is empty");
    refused(
        bayes(scenarios(
            json!([{"id": "a", "weight": 0.5}, {"id": "a", "weight": 0.5}]),
        )),
        "world id a is repeated",
    );
    refused(
        bayes(scenarios(
            json!([{"id": "a", "weight": 1.5}, {"id": "b", "weight": -0.5}]),
        )),
        "world b has weight -0.5",
    );
    refused(
        bayes(scenarios(
            json!([{"id": "a", "weight": 1.0, "parameters": {"K": 1.0}}]),
        )),
        "world a: no parameter K",
    );
    refused(
        bayes(scenarios(
            json!([{"id": "a", "weight": 1.0, "omega": [[0.1]]}]),
        )),
        "world a: omega must be 3 x 3",
    );
    refused(
        bayes(
            json!({"source": "draw_set", "version": " ", "provenance": "x",
                     "draws": [{"id": "a", "weight": 1.0}]}),
        ),
        "a draw set needs its version and provenance",
    );
    let quadrature = |coordinates: Value, nodes: usize| {
        bayes(
            json!({"source": "quadrature", "coordinates": coordinates, "nodes_per_dimension": nodes}),
        )
    };
    refused(
        quadrature(json!([]), 3),
        "a quadrature rule needs coordinates and at least one node",
    );
    refused(
        quadrature(json!([{"parameter": "CL", "sd": 0.3}]), 0),
        "a quadrature rule needs coordinates and at least one node",
    );
    refused(
        quadrature(json!([{"parameter": "K", "sd": 0.3}]), 2),
        "quadrature: no parameter K",
    );
    refused(
        quadrature(json!([{"parameter": "CL", "sd": 0.0}]), 2),
        "quadrature: CL needs a positive sd",
    );
    let robust = |rule: Value, surrogate: Value| {
        request(
            json!({"kind": "robust", "worlds": two_worlds(), "rule": rule, "surrogate": surrogate}),
        )
    };
    let minimax = json!({"rule": "minimax_efficiency", "references": {"kind": "computed"}});
    let cvar = json!({"rule": "cvar", "alpha": 0.25});
    refused(
        robust(
            minimax.clone(),
            json!({"kind": "soft_minimum", "temperature": 0.0}),
        ),
        "a surrogate's temperature must be positive",
    );
    refused(
        robust(
            minimax,
            json!({"kind": "smoothed_tail", "temperature": 0.01}),
        ),
        "the minimax-efficiency rule's surrogate is `soft_minimum`",
    );
    refused(
        robust(
            cvar.clone(),
            json!({"kind": "soft_minimum", "temperature": 0.01}),
        ),
        "the CVaR rule's surrogate is `smoothed_tail`",
    );
    refused(
        robust(cvar, json!({"kind": "smoothed_tail", "temperature": -1.0})),
        "a surrogate's temperature must be positive",
    );
    refused(
        request(
            json!({"kind": "robust", "worlds": two_worlds(), "rule": {"rule": "cvar", "alpha": 0.0}}),
        ),
        "CVaR alpha must be in (0, 1]",
    );
}

/// A non-finite scenario value cannot be written in JSON, so it is refused on the typed request.
#[test]
fn a_non_finite_scenario_parameter_is_refused_by_name() {
    let mut req: ExperimentalDesignRequest =
        serde_json::from_value(request(json!({"kind": "bayesian", "worlds": two_worlds()})))
            .unwrap();
    let UncertaintySpec::Bayesian {
        worlds: WorldSource::Scenarios { scenarios },
        ..
    } = &mut req.uncertainty
    else {
        unreachable!()
    };
    scenarios[0].parameters.insert("CL".into(), f64::INFINITY);
    let error = run_request(&package_with(&[], None), &req).unwrap_err();
    assert!(error.contains("world slow: parameter CL is inf"), "{error}");
}

/// A Gaussian prior on (log CL, log V) on the chart: its curvature is the constant precision
/// `C^-1` on those two coordinates in every world.
const PRIOR_COVARIANCE: [[f64; 2]; 2] = [[0.01, 0.006], [0.006, 0.04]];

fn with_prior(mut request: Value, factor: Value) -> Value {
    request["analysis_prior"] =
        json!({"schema_version": "mantra.population-prior/v1alpha1", "factors": [factor]});
    request
}

/// Issue #383 under the criterion of the expected information: the prior's curvature is averaged
/// over the worlds by their weights and added to the averaged likelihood information once,
/// `Phi(E_pi[I_L + P_A])`, never added per world and then averaged twice.
#[test]
fn the_criterion_of_expected_information_adds_the_weighted_mean_prior_curvature() {
    let factor = json!({"kind": "multivariate_normal", "parameters": ["CL", "V"],
        "measure": "chart", "charts": ["log_positive", "log_positive"],
        "mean": [math::ln(4.0), math::ln(20.0)],
        "covariance": [PRIOR_COVARIANCE[0], PRIOR_COVARIANCE[1]]});
    let report = run(with_prior(
        request(json!({"kind": "bayesian", "worlds": two_worlds(),
                       "formulation": "criterion_of_expected_information"})),
        factor,
    ))
    .unwrap();
    let world = &report.baseline.worlds[0];
    assert_eq!(world.world, "expected_information");
    let information = dm(world.information.as_ref().unwrap());
    let posterior = dm(world.approximate_posterior_precision.as_ref().unwrap());
    let n = information.nrows();
    let c = DMatrix::from_fn(2, 2, |i, j| PRIOR_COVARIANCE[i][j]);
    let p = c.lu().try_inverse().unwrap();
    let mut prior = DMatrix::zeros(n, n);
    for i in 0..2 {
        for j in 0..2 {
            prior[(i, j)] = p[(i, j)];
        }
    }
    let want = &information + &prior;
    assert!((&posterior - &want).amax() <= 1e-10 * want.amax());
    let value = report.baseline.value.unwrap();
    let expected = math::ln(want.lu().determinant());
    assert!(close(value, expected, 1e-10), "{value} vs {expected}");
}

/// A prior whose curvature is indefinite in a world leaves the averaged criterion with no value:
/// the expected prior is not formed from the worlds that have one.
#[test]
fn an_indefinite_prior_curvature_leaves_the_expected_information_criterion_unevaluable() {
    // A normal on CL's natural value has chart curvature CL (2 CL - m) / s^2 on log CL, negative
    // where CL < m / 2: at CL = 3 and CL = 4 with m = 10 it is indefinite in both worlds.
    let factor = json!({"kind": "scalar", "parameter": "CL", "measure": "natural",
         "family": {"kind": "normal", "mean": 10.0, "dispersion": {"sd": 3.0}},
         "support": "truncate_to_parameter_domain"});
    let report = run(with_prior(
        request(json!({"kind": "bayesian", "worlds": two_worlds(),
                       "formulation": "criterion_of_expected_information"})),
        factor,
    ))
    .unwrap();
    assert!(report.baseline.value.is_none());
    let message = report.baseline.message.as_deref().unwrap();
    assert!(message.contains("indefinite"), "{message}");
}

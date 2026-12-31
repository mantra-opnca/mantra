//! Issue #383: a design criterion under a declared analysis prior reads the approximate posterior
//! precision `Q = I_L + P_A`, assembled in the operator's coordinates before any nuisance is
//! eliminated, named so, beside the data-only criterion and the information share; an indefinite
//! prior curvature is not evaluable and an operator that cannot carry the prior refuses it.
//! Closed forms here are computed from the reported matrices by nalgebra's LU, not by the
//! crate's criteria.

use mantra_data::CanonicalEventDocument;
use mantra_design::sampling::*;
use mantra_model::{ModelPackage, RuntimePolicy};
use mantra_types::math;
use nalgebra::DMatrix;
use serde_json::{json, Value};
use std::path::PathBuf;

/// The #49 oral combined-error model and one template subject observed at 0.5, 2, 6 and 12 h.
fn load() -> (ModelPackage, CanonicalEventDocument) {
    let fixtures =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../validation/design_criteria/fixtures");
    let model = std::fs::read_to_string(fixtures.join("oral_combined.model.json")).unwrap();
    let events = std::fs::read_to_string(fixtures.join("oral_four.events.json")).unwrap();
    (
        serde_json::from_str(&model).unwrap(),
        serde_json::from_str(&events).unwrap(),
    )
}

const OMEGA: [[f64; 3]; 3] = [[0.09, 0.03, 0.0], [0.03, 0.04, 0.0], [0.0, 0.0, 0.25]];
const THETA: [(&str, f64); 5] = [
    ("CL", 4.0),
    ("V", 20.0),
    ("Ka", 1.2),
    ("SIGMA_ADD", 0.1),
    ("SIGMA_PROP", 0.15),
];

const EFFECTS: [&str; 3] = ["ETA_CL", "ETA_V", "ETA_KA"];

fn local_point() -> Value {
    let mut c: Vec<Value> = THETA
        .iter()
        .map(|(id, v)| json!({"target": {"kind": "parameter", "id": id}, "natural_value": v}))
        .collect();
    for (a, row) in OMEGA.iter().enumerate() {
        for (b, v) in row.iter().enumerate().take(a + 1) {
            let effects = [EFFECTS[a], EFFECTS[b]];
            c.push(
                json!({"target": {"kind": "covariance", "effects": effects}, "natural_value": v}),
            );
        }
    }
    json!({"coordinates": c})
}

/// Twelve subjects (few, so the prior matters) on the template's four samples, evaluated at the
/// baseline only.
fn request(operator: Value, prior: Option<Value>) -> Value {
    let mut r = json!({
        "schema_version": EXPERIMENTAL_DESIGN_REQUEST_SCHEMA,
        "information": {"operator": operator, "local_point": local_point()},
        "design": {"horizon": {"start": 0.0, "end": 24.0},
                   "groups": [{"id": "g", "subjects": ["subject-1"], "size": 12, "samples": [
                       {"id": "s1", "time": 0.5}, {"id": "s2", "time": 2.0},
                       {"id": "s3", "time": 6.0}, {"id": "s4", "time": 12.0}]}]},
        "search": {"mode": {"kind": "evaluate_only", "designs": []}, "starts": 1, "seed": 1,
                   "max_iterations": 1, "gradient_tolerance": 1e-6, "start_spread": 1.0,
                   "comparators": {"grid_points": 0, "grid_limit": 1, "euclidean": false}},
    });
    if let Some(prior) = prior {
        r["analysis_prior"] = prior;
    }
    r
}

fn first_order() -> Value {
    json!({"kind": "first_order_fisher_rao", "variant": "full"})
}

/// A correlated Gaussian prior on (log CL, log V), on the chart: its curvature is the constant
/// precision `C^-1` on those two coordinates.
const C: [[f64; 2]; 2] = [[0.01, 0.006], [0.006, 0.04]];

fn chart_prior() -> Value {
    json!({"schema_version": "mantra.population-prior/v1alpha1", "factors": [
        {"kind": "multivariate_normal", "parameters": ["CL", "V"], "measure": "chart",
         "charts": ["log_positive", "log_positive"], "mean": [math::ln(4.0), math::ln(20.0)],
         "covariance": [C[0], C[1]]}]})
}

fn run(request: Value) -> Result<ExperimentalDesignReport, String> {
    let (package, template) = load();
    let req: ExperimentalDesignRequest =
        serde_json::from_value(request).map_err(|e| e.to_string())?;
    run_experimental_design(&package, &template, &req, &RuntimePolicy::default())
        .map_err(|e| e.to_string())
}

fn dm(rows: &[Vec<f64>]) -> DMatrix<f64> {
    DMatrix::from_fn(rows.len(), rows[0].len(), |i, j| rows[i][j])
}

fn log_det(m: &DMatrix<f64>) -> f64 {
    math::ln(m.clone().lu().determinant().abs())
}

fn block(m: &DMatrix<f64>, rows: &[usize], cols: &[usize]) -> DMatrix<f64> {
    DMatrix::from_fn(rows.len(), cols.len(), |i, j| m[(rows[i], cols[j])])
}

fn close(a: f64, b: f64, rel: f64) -> bool {
    (a - b).abs() <= rel * a.abs().max(b.abs()).max(1.0)
}

/// `C^-1` placed on (log CL, log V) of an `n`-coordinate matrix.
fn prior_precision(n: usize) -> DMatrix<f64> {
    let c = DMatrix::from_fn(2, 2, |i, j| C[i][j]);
    let p = c.lu().try_inverse().unwrap();
    let mut out = DMatrix::zeros(n, n);
    for i in 0..2 {
        for j in 0..2 {
            out[(i, j)] = p[(i, j)];
        }
    }
    out
}

#[test]
fn the_criterion_reads_the_likelihood_information_plus_the_prior_curvature_named_so() {
    let report = run(request(first_order(), Some(chart_prior()))).unwrap();
    let world = &report.baseline.worlds[0];
    let i_l = dm(world.information.as_ref().unwrap());
    let q = dm(world.approximate_posterior_precision.as_ref().unwrap());
    let n = i_l.nrows();
    let p = prior_precision(n);
    // Q = I_L + C^-1 on the two covered coordinates, nothing elsewhere.
    for r in 0..n {
        for c in 0..n {
            let want = i_l[(r, c)] + p[(r, c)];
            assert!(
                (q[(r, c)] - want).abs() <= 1e-9 * want.abs().max(1.0),
                "Q[{r}][{c}] = {} vs {want}",
                q[(r, c)]
            );
        }
    }
    // The default D criterion of Q, and the data-only one of I_L beside it.
    let value = report.baseline.value.unwrap();
    assert!(
        close(value, log_det(&q), 1e-9),
        "{value} vs {}",
        log_det(&q)
    );
    let prior = report.analysis_prior.as_ref().expect("the prior's report");
    assert!(prior
        .description
        .contains("approximate posterior precision"));
    assert!(!prior.population_prior_digest.is_empty());
    let baseline = &prior.designs[0];
    assert_eq!(baseline.design, "baseline");
    assert_eq!(baseline.subjects, 12);
    assert!(close(baseline.criterion_with_prior.unwrap(), value, 1e-12));
    assert!(close(
        baseline.criterion_data_only.unwrap(),
        log_det(&i_l),
        1e-9
    ));
    // The information share: its sum is tr(Q^-1 P), from the reported matrices.
    let share = baseline.worlds[0].information_share.as_ref().unwrap();
    assert!(share.unavailable.is_none(), "{:?}", share.unavailable);
    let trace = (q.clone().lu().try_inverse().unwrap() * &p).trace();
    let sum: f64 = share.directions.iter().map(|d| d.share).sum();
    assert!(close(sum, trace, 1e-8), "{sum} vs {trace}");
    assert_eq!(share.subjects, 12);
    // The prior's curvature is reported per world in the operator's coordinates.
    let curvature = dm(prior.worlds[0].curvature.as_ref().unwrap());
    assert!((curvature - &p).amax() < 1e-9 * p.amax());
    assert_eq!(prior.labels[0], "log_CL");
}

#[test]
fn a_nuisance_is_eliminated_after_the_prior_is_added_never_before() {
    // Ds for log CL with every other coordinate a nuisance: the Schur complement of Q, where the
    // prior's correlation between log CL and log V reaches through the nuisance block. Adding the
    // prior's (log CL) entry to the data's Schur complement answers a different question and
    // gives a different number.
    let mut r = request(first_order(), Some(chart_prior()));
    r["parameters"] = json!({"treatment": {"treatment": "schur_complement", "interest": [{"kind": "parameter", "id": "CL"}]}});
    let report = run(r).unwrap();
    let world = &report.baseline.worlds[0];
    let q = dm(world.approximate_posterior_precision.as_ref().unwrap());
    let i_l = dm(world.information.as_ref().unwrap());
    let n = q.nrows();
    let nuisance: Vec<usize> = (1..n).collect();
    let schur = |m: &DMatrix<f64>| log_det(m) - log_det(&block(m, &nuisance, &nuisance));
    let value = report.baseline.value.unwrap();
    assert!(close(value, schur(&q), 1e-8), "{value} vs {}", schur(&q));
    let p = prior_precision(n);
    let wrong = math::ln(math::exp(schur(&i_l)) + p[(0, 0)]);
    assert!(
        (value - wrong).abs() > 1e-3,
        "the wrong order gives {wrong}, too close to {value} to tell"
    );
}

#[test]
fn an_indefinite_prior_curvature_is_not_evaluable_and_names_why() {
    // A normal on CL's natural value has chart curvature CL (2 CL - m) / s^2 on log CL, negative
    // where CL < m / 2: at CL = 4 with m = 10 it is indefinite, and the world is not evaluable
    // rather than ridged into an information.
    let prior = json!({"schema_version": "mantra.population-prior/v1alpha1", "factors": [
        {"kind": "scalar", "parameter": "CL", "measure": "natural",
         "family": {"kind": "normal", "mean": 10.0, "dispersion": {"sd": 3.0}},
         "support": "truncate_to_parameter_domain"}]});
    let report = run(request(first_order(), Some(prior))).unwrap();
    assert!(report.baseline.value.is_none());
    let message = report.baseline.worlds[0].message.as_deref().unwrap();
    assert!(message.contains("indefinite"), "{message}");
    let unavailable = report.analysis_prior.as_ref().unwrap().worlds[0]
        .unavailable
        .as_deref()
        .unwrap();
    assert!(
        unavailable.contains("positive semidefinite"),
        "{unavailable}"
    );
}

#[test]
fn the_eta_zero_fim_refuses_an_analysis_prior() {
    let mut r = request(
        json!({"kind": "individual_expected_fim_at_eta_zero", "step": 1e-6}),
        Some(chart_prior()),
    );
    // The eta-zero FIM's coordinates are the fixed effects.
    let fixed: Vec<Value> = THETA[..3]
        .iter()
        .map(|(id, v)| json!({"target": {"kind": "parameter", "id": id}, "natural_value": v}))
        .collect();
    r["information"]["local_point"] = json!({ "coordinates": fixed });
    let error = run(r).unwrap_err();
    assert!(error.contains("eta-zero"), "{error}");
}

#[test]
fn without_a_prior_nothing_is_added_or_reported() {
    let report = run(request(first_order(), None)).unwrap();
    assert!(report.analysis_prior.is_none());
    let world = &report.baseline.worlds[0];
    assert!(world.approximate_posterior_precision.is_none());
    let value = report.baseline.value.unwrap();
    assert!(close(
        value,
        log_det(&dm(world.information.as_ref().unwrap())),
        1e-9
    ));
    let text = serde_json::to_string(&report).unwrap();
    assert!(!text.contains("approximate_posterior_precision"));
    assert!(!text.contains("analysis_prior"));
}

fn with_simulation(mut r: Value, generating: Option<Value>) -> Value {
    r["simulation_estimation"] = json!({
        "replicates": 4, "seed": 383, "run_id": "analysis-prior", "start_multiplier": 1.2,
        "max_iterations": 60, "level": 0.95, "parameters": "fixed_effects"});
    if let Some(g) = generating {
        r["simulation_estimation"]["generating_prior"] = g;
    }
    r
}

#[test]
fn simulation_estimation_fits_map_estimates_and_reads_posterior_local_standard_errors() {
    let report = run(with_simulation(
        request(first_order(), Some(chart_prior())),
        None,
    ))
    .unwrap();
    let simest = report.simulation_estimation.as_ref().unwrap();
    assert!(simest
        .inference
        .as_deref()
        .unwrap()
        .starts_with("map(LaplaceContinuous)"));
    assert!(simest.analysis_prior_digest.is_some());
    assert!(simest.generating_prior_digest.is_none());
    let design = &simest.designs[0];
    assert_eq!(design.replicates.len(), 4);

    // The prediction is the approximate posterior precision's, named so; its log CL standard
    // error is below the prior's own SD sqrt(C_00) = 0.1, since the likelihood information adds
    // precision.
    let cl = design
        .summaries
        .iter()
        .find(|s| s.parameter == "log_CL")
        .unwrap();
    let predicted = &cl.predicted_by_operator[0];
    assert!(
        predicted
            .operator
            .starts_with("approximate_posterior_precision("),
        "{}",
        predicted.operator
    );
    assert!(predicted.predicted_se < 0.1, "{}", predicted.predicted_se);
    // Without the prior the same replicates fit the likelihood: other estimates, no MAP name.
    let plain = run(with_simulation(request(first_order(), None), None)).unwrap();
    let plain = plain.simulation_estimation.as_ref().unwrap();
    assert!(plain.inference.is_none());
    assert_ne!(
        plain.designs[0].replicates[0].estimates,
        design.replicates[0].estimates
    );
    // posterior_local's standard errors, never the likelihood block relabelled: on log CL, where
    // the prior adds a precision of C^-1, each replicate's is below its likelihood-only one.
    for (with_prior, without) in design.replicates.iter().zip(&plain.designs[0].replicates) {
        let (Some(a), Some(b)) = (&with_prior.fit_se, &without.fit_se) else {
            panic!("a covariance failed: {with_prior:?} {without:?}");
        };
        assert!(a[0] < b[0], "{} vs {}", a[0], b[0]);
    }
}

#[test]
fn a_generating_prior_draws_each_replicate_s_truth_and_recovery_is_measured_against_it() {
    let generating = json!({"schema_version": "mantra.population-prior/v1alpha1", "factors": [
        {"kind": "scalar", "parameter": "CL", "measure": "chart", "chart": "log_positive",
         "family": {"kind": "normal", "mean": math::ln(4.0), "dispersion": {"sd": 0.3}}}]});
    let report = run(with_simulation(
        request(first_order(), None),
        Some(generating.clone()),
    ))
    .unwrap();
    let simest = report.simulation_estimation.as_ref().unwrap();
    assert!(simest.generating_prior_digest.is_some());
    let replicates = &simest.designs[0].replicates;
    let truths: Vec<f64> = replicates
        .iter()
        .map(|o| o.truth.as_ref().expect("a drawn truth")[0])
        .collect();
    // Drawn per replicate on its keyed stream: different replicates, different truths, and
    // log V (not covered) at the local point in every one.
    assert!(truths.windows(2).all(|w| w[0] != w[1]), "{truths:?}");
    for o in replicates {
        assert!((o.truth.as_ref().unwrap()[1] - math::ln(20.0)).abs() < 1e-12);
    }
    // Bias is of the errors against each replicate's own truth.
    let cl = simest.designs[0]
        .summaries
        .iter()
        .find(|s| s.parameter == "log_CL")
        .unwrap();
    let errors: Vec<f64> = replicates
        .iter()
        .filter(|o| o.status == ReplicateStatus::Converged)
        .filter_map(|o| Some(o.estimates.as_ref()?[0] - o.truth.as_ref()?[0]))
        .collect();
    if let Some(bias) = cl.converged_only.bias {
        let want = errors.iter().sum::<f64>() / errors.len() as f64;
        assert!((bias - want).abs() < 1e-12, "{bias} vs {want}");
    }
    // The same keyed draw for the same replicate, run after run.
    let again = run(with_simulation(
        request(first_order(), None),
        Some(generating),
    ))
    .unwrap();
    let again: Vec<f64> = again.simulation_estimation.as_ref().unwrap().designs[0]
        .replicates
        .iter()
        .map(|o| o.truth.as_ref().unwrap()[0])
        .collect();
    assert_eq!(truths, again);
}

#[test]
fn an_improper_generating_prior_is_refused_before_any_replicate() {
    let flat = json!({"schema_version": "mantra.population-prior/v1alpha1", "factors": [
        {"kind": "flat", "parameters": ["CL"], "measure": "chart"}]});
    let error = run(with_simulation(request(first_order(), None), Some(flat))).unwrap_err();
    assert!(error.contains("the generating prior"), "{error}");
    assert!(error.contains("no draws"), "{error}");
}

#[test]
fn two_coefficients_the_data_identify_only_as_a_product_are_refused_unless_the_prior_splits_them() {
    // CL_i = CL * CL2 * exp(ETA_CL): log CL and log CL2 enter as a sum, so only a prior can split
    // them, and its curvature would make the split look identified.
    let (package, template) = load();
    let mut value = serde_json::to_value(&package).unwrap();
    let model = &mut value["scientific_model"];
    let mut cl2 = model["parameters"][0].clone();
    cl2["id"] = json!("CL2");
    cl2["value"] = json!(1.0);
    cl2["unit"] = json!({"symbol": "1"});
    model["parameters"].as_array_mut().unwrap().push(cl2);
    let cl = model["individual_parameters"][0]["expression"].clone();
    model["individual_parameters"][0]["expression"] =
        json!({"op": "multiply", "args": [cl, {"op": "fixed", "id": "CL2"}]});
    let package: ModelPackage = serde_json::from_value(value).unwrap();
    let with_prior = |prior: Value| {
        let mut r = request(first_order(), Some(prior));
        r["information"]["local_point"]["coordinates"]
            .as_array_mut()
            .unwrap()
            .insert(
                3,
                json!({"target": {"kind": "parameter", "id": "CL2"}, "natural_value": 1.0}),
            );
        r
    };
    let evaluate = |r: &Value| {
        let req: ExperimentalDesignRequest = serde_json::from_value(r.clone()).unwrap();
        run_experimental_design(&package, &template, &req, &RuntimePolicy::default())
            .map_err(|e| e.to_string())
    };
    // Neither restricted (a prior on V alone, or a flat factor on CL): refused by name.
    for prior in [
        json!({"schema_version": "mantra.population-prior/v1alpha1", "factors": [
            {"kind": "scalar", "parameter": "V", "measure": "chart", "chart": "log_positive",
             "family": {"kind": "normal", "mean": math::ln(20.0), "dispersion": {"sd": 0.2}}}]}),
        json!({"schema_version": "mantra.population-prior/v1alpha1", "factors": [
            {"kind": "flat", "parameters": ["CL"], "measure": "chart"}]}),
    ] {
        let error = evaluate(&with_prior(prior)).unwrap_err();
        assert!(
            error.contains("`CL` and `CL2`") && error.contains("only their sum"),
            "{error}"
        );
    }
    // CL restricted by the prior: the split is the prior's, evaluated and reported by name.
    let r = with_prior(chart_prior());
    let report = evaluate(&r).unwrap();
    let split = &report.analysis_prior.as_ref().unwrap().prior_split;
    assert_eq!(split.len(), 1, "{split:?}");
    assert_eq!(
        (split[0].first.as_str(), split[0].second.as_str()),
        ("CL", "CL2")
    );
    assert_eq!(split[0].restricted_by, vec!["CL".to_string()]);
    // Without a prior the design is evaluated as before: the criterion reads the data alone, whose
    // rank deficiency is its own report.
    let mut r = r;
    r.as_object_mut().unwrap().remove("analysis_prior");
    if let Err(error) = evaluate(&r) {
        assert!(!error.contains("only their sum"), "{error}");
    }
}

/// `P(|x - h0| > margin)` for `x ~ N(mean, sd^2)`, from `erf`.
fn gaussian_exceedance(mean: f64, sd: f64, h0: f64, margin: f64) -> f64 {
    let phi = |x: f64| 0.5 * (1.0 + mantra_model::special::erf(x / std::f64::consts::SQRT_2));
    phi((h0 - margin - mean) / sd) + 1.0 - phi((h0 + margin - mean) / sd)
}

/// `prior` with proper factors on the IIV block and the residual scales.
fn proper_everywhere(mut prior: Value) -> Value {
    for factor in [
        json!({"kind": "inverse_wishart", "block": "IIV", "effects": ["ETA_CL", "ETA_V", "ETA_KA"],
               "input": {"convention": "nwpri", "omega_p": OMEGA, "df": 20.0}}),
        json!({"kind": "scalar", "parameter": "Ka", "measure": "chart",
               "chart": "log_positive",
               "family": {"kind": "normal", "mean": math::ln(1.2), "dispersion": {"sd": 0.5}}}),
        json!({"kind": "scalar", "parameter": "SIGMA_ADD", "measure": "chart",
               "chart": "log_positive",
               "family": {"kind": "normal", "mean": math::ln(0.1), "dispersion": {"sd": 0.5}}}),
        json!({"kind": "scalar", "parameter": "SIGMA_PROP", "measure": "chart",
               "chart": "log_positive",
               "family": {"kind": "normal", "mean": math::ln(0.15), "dispersion": {"sd": 0.5}}}),
    ] {
        prior["factors"].as_array_mut().unwrap().push(factor);
    }
    prior
}

fn coordinate_decision(margin: f64) -> Value {
    json!({"id": "cl", "target": {"kind": "coordinate", "target": {"kind": "parameter", "id": "CL"}},
           "null_value": math::ln(4.0), "margin": margin, "probability": 0.5, "draws": 2000})
}

#[test]
fn a_posterior_decision_reads_the_local_gaussian_at_each_map_and_names_its_rate_by_the_truth() {
    // Proper factors on the IIV block and the residual scales keep every direction of the local
    // posterior proper: these replicates inform neither ETA_KA's variance nor the additive SD
    // beside the proportional one, and a covariance read through a ridge is no posterior (the
    // decision refuses it as `no_posterior`).
    let mut r = with_simulation(
        request(first_order(), Some(proper_everywhere(chart_prior()))),
        None,
    );
    r["simulation_estimation"]["decision"] = coordinate_decision(0.05);
    let report = run(r.clone()).unwrap();
    let design = &report.simulation_estimation.as_ref().unwrap().designs[0];
    let summary = design.decision.as_ref().unwrap();
    assert_eq!(summary.approximation, LOCAL_GAUSSIAN_APPROXIMATION);
    assert_eq!(summary.truth, "fixed");
    let c = &summary.counts;
    assert_eq!(c.requested, 4);
    assert_eq!(c.act + c.no_act + c.unresolved + c.no_posterior, 4);
    // The truth is the null value itself: an action is a false one, whatever it is called.
    assert_eq!((c.condition_true, c.condition_false), (0, 4));
    assert_eq!(summary.rates.len(), 1);
    assert_eq!(summary.rates[0].name, "false_action_rate");
    // Each replicate's probability is the Gaussian at its MAP with posterior_local's SE: the
    // closed form, within four Monte Carlo errors. A probability read from the likelihood's
    // covariance (larger SE) or centred at the truth misses it.
    let mut checked = 0;
    for outcome in &design.replicates {
        let decision = outcome.decision.as_ref().unwrap();
        let (Some(estimates), Some(se)) = (&outcome.estimates, &outcome.fit_se) else {
            assert_eq!(decision.action, DecisionAction::NoPosterior);
            continue;
        };
        let p = decision
            .probability_lower
            .unwrap_or_else(|| panic!("{decision:?}"));
        assert_eq!(decision.probability_upper, Some(p));
        let exact = gaussian_exceedance(estimates[0], se[0], math::ln(4.0), 0.05);
        let mcse = decision.monte_carlo_se.unwrap();
        assert!(
            (p - exact).abs() <= 4.0 * mcse + 1e-12,
            "{p} vs {exact} (mcse {mcse})"
        );
        checked += 1;
    }
    assert!(checked >= 3, "{checked}");
    // Keyed draws: the same at one thread and at four.
    let (package, template) = load();
    let req: ExperimentalDesignRequest = serde_json::from_value(r.clone()).unwrap();
    let threaded = run_experimental_design(
        &package,
        &template,
        &req,
        &RuntimePolicy {
            num_threads: Some(4),
            ..RuntimePolicy::default()
        },
    )
    .unwrap();
    assert_eq!(
        serde_json::to_string(&threaded.simulation_estimation.unwrap().designs[0].replicates)
            .unwrap(),
        serde_json::to_string(&design.replicates).unwrap()
    );
    // A decision needs a posterior.
    let mut plain = with_simulation(request(first_order(), None), None);
    plain["simulation_estimation"]["decision"] = coordinate_decision(0.05);
    let error = run(plain).unwrap_err();
    assert!(error.contains("needs a posterior"), "{error}");
    // Declarations are checked before any replicate.
    for (field, value, needle) in [
        ("probability", json!(1.0), "(0, 1)"),
        ("draws", json!(10), "at least 100"),
        ("margin", json!(-1.0), "nonnegative"),
    ] {
        let mut bad = r.clone();
        bad["simulation_estimation"]["decision"][field] = value;
        let error = run(bad).unwrap_err();
        assert!(error.contains(needle), "{field}: {error}");
    }
    let mut bad = r;
    bad["simulation_estimation"]["decision"]["target"]["target"] =
        json!({"kind": "parameter", "id": "SIGMA_ADD"});
    let error = run(bad).unwrap_err();
    assert!(error.contains("SIGMA_ADD"), "{error}");
}

#[test]
fn a_covariate_contrast_the_data_do_not_inform_is_decided_by_the_prior_and_reports_its_extrapolation(
) {
    // Every template subject weighs 70 kg, so the data say nothing of BETA_WT: its posterior is
    // the prior N(0.75, 0.1^2) and the contrast at 50 kg against 70 kg is BETA_WT ln(50/70).
    let (package, mut template) = load();
    let mut value = serde_json::to_value(&package).unwrap();
    let model = &mut value["scientific_model"];
    model["parameters"].as_array_mut().unwrap().push(json!(
        {"id": "BETA_WT", "value": 0.75, "unit": {"symbol": "1"}, "domain": "real",
         "role": "structural"}));
    let cl = model["individual_parameters"][0]["expression"].clone();
    model["individual_parameters"][0]["expression"] = json!({"op": "multiply", "args": [cl,
        {"op": "exp", "arg": {"op": "multiply", "args": [{"op": "fixed", "id": "BETA_WT"},
            {"op": "log", "arg": {"op": "divide", "numerator": {"op": "covariate", "id": "WT"},
                                   "denominator": {"op": "constant", "value": 70.0}}}]}}]});
    let package: ModelPackage = serde_json::from_value(value).unwrap();
    let mut events = serde_json::to_value(&template).unwrap();
    events["covariates"] = json!([{"id": "WT", "value": {"type": "numeric", "unit": "kg",
        "lower": 30.0, "upper": 200.0}, "missingness": {"policy": "forbidden"}}]);
    let next_row = events["records"].as_array().unwrap().len();
    events["records"].as_array_mut().unwrap().insert(
        1,
        json!(
        {"subject": "subject-1", "time": 0.0, "source_row": next_row, "kind": "covariate_value",
         "covariate": "WT", "value": 70.0}),
    );
    template = serde_json::from_value(events).unwrap();
    let prior = json!({"schema_version": "mantra.population-prior/v1alpha1", "factors": [
        {"kind": "multivariate_normal", "parameters": ["CL", "V"], "measure": "chart",
         "charts": ["log_positive", "log_positive"], "mean": [math::ln(4.0), math::ln(20.0)],
         "covariance": [C[0], C[1]]},
        {"kind": "scalar", "parameter": "BETA_WT", "measure": "chart", "chart": "identity_euclidean",
         "family": {"kind": "normal", "mean": 0.75, "dispersion": {"sd": 0.1}}}]});
    let mut r = with_simulation(request(first_order(), Some(proper_everywhere(prior))), None);
    r["information"]["local_point"]["coordinates"]
        .as_array_mut()
        .unwrap()
        .insert(
            3,
            json!({"target": {"kind": "parameter", "id": "BETA_WT"}, "natural_value": 0.75}),
        );
    r["simulation_estimation"]["decision"] = json!({"id": "weight",
        "target": {"kind": "parameter_contrast", "parameter": "CL_i",
                   "profile": {"WT": 50.0}, "reference": {"WT": 70.0}},
        "null_value": 0.0, "margin": 0.1, "probability": 0.9, "draws": 1000});
    let req: ExperimentalDesignRequest = serde_json::from_value(r).unwrap();
    let report =
        run_experimental_design(&package, &template, &req, &RuntimePolicy::default()).unwrap();
    let design = &report.simulation_estimation.as_ref().unwrap().designs[0];
    let summary = design.decision.as_ref().unwrap();
    assert_eq!(
        summary.extrapolated,
        ["profile WT = 50 (template 70 to 70)"],
        "{summary:?}"
    );
    // The truth's contrast departs by more than the margin: the rate is power.
    let truth = 0.75 * math::ln(50.0 / 70.0);
    for outcome in &design.replicates {
        let d = outcome.decision.as_ref().unwrap();
        assert!((d.truth_value - truth).abs() < 1e-12, "{}", d.truth_value);
        assert!(d.truth_condition);
    }
    assert_eq!(summary.rates[0].name, "power");
    // With the prior alone, P(|BETA_WT ln(5/7)| > 0.1) = P(|BETA_WT| > 0.297), about 1 at
    // N(0.75, 0.1^2): every replicate with a posterior acts.
    let c = &summary.counts;
    assert_eq!(c.act + c.no_posterior, 4, "{c:?}");
    assert!(c.act >= 3, "{c:?}");
}

fn sampled(r: &mut Value, minimum_ess_per_chain: f64) {
    sampled_by(r, minimum_ess_per_chain, "nuts", 200);
}

fn sampled_by(r: &mut Value, minimum_ess_per_chain: f64, sampler: &str, draws: usize) {
    r["simulation_estimation"]["replicates"] = json!(2);
    r["simulation_estimation"]["posterior_sampler"] = json!(sampler);
    r["simulation_estimation"]["posterior_sampling"] = json!({
        "chains": 2, "warmup": draws, "draws": draws, "seed": 11,
        "qualification": {"maximum_r_hat": 1.05, "minimum_ess_per_chain": minimum_ess_per_chain,
                          "maximum_divergences": 5}});
}

#[test]
fn a_fixed_design_posterior_study_samples_each_replicate_and_scores_qualified_samples_only() {
    posterior_study_scores_qualified_samples_only("nuts", 200, SAMPLED_POSTERIOR_APPROXIMATION);
}

#[test]
fn a_posterior_study_by_metropolis_gibbs_is_named_and_scores_qualified_samples_only() {
    posterior_study_scores_qualified_samples_only(
        "metropolis-gibbs",
        1000,
        SAMPLED_POSTERIOR_APPROXIMATION_METROPOLIS_GIBBS,
    );
}

fn posterior_study_scores_qualified_samples_only(sampler: &str, draws: usize, approximation: &str) {
    let mut r = with_simulation(
        request(first_order(), Some(proper_everywhere(chart_prior()))),
        None,
    );
    r["simulation_estimation"]["decision"] = coordinate_decision(0.05);
    sampled_by(&mut r, 25.0, sampler, draws);
    let report = run(r.clone()).unwrap();
    let design = &report.simulation_estimation.as_ref().unwrap().designs[0];
    let study = design.posterior_study.as_ref().unwrap();
    assert_eq!(
        (study.sampler.as_str(), study.objective.as_str()),
        (sampler, "BayesianJointContinuous")
    );
    assert_eq!(study.requested, 2);
    assert_eq!(study.qualified + study.not_qualified + study.failed, 2);
    assert!(study.qualified >= 1, "{study:?}");
    let decision = design.decision.as_ref().unwrap();
    assert_eq!(decision.approximation, approximation);
    // Each replicate samples on its own derived seed.
    let seeds: Vec<u64> = design
        .replicates
        .iter()
        .map(|o| o.posterior_sample.as_ref().unwrap().seed)
        .collect();
    assert_ne!(seeds[0], seeds[1]);
    // A qualified sample's probability is close to the local Gaussian's at the MAP: this
    // posterior is nearly Gaussian, and the two read it independently.
    for outcome in &design.replicates {
        let ledger = outcome.posterior_sample.as_ref().unwrap();
        let d = outcome.decision.as_ref().unwrap();
        if !ledger.qualified {
            assert_eq!(d.action, DecisionAction::NoPosterior);
            continue;
        }
        let (estimates, se) = (
            outcome.estimates.as_ref().unwrap(),
            outcome.fit_se.as_ref().unwrap(),
        );
        let gaussian = gaussian_exceedance(estimates[0], se[0], math::ln(4.0), 0.05);
        let p = d.probability_lower.unwrap();
        assert!((p - gaussian).abs() < 0.15, "{p} vs {gaussian}");
        assert!(ledger.max_r_hat.unwrap() <= 1.05 && ledger.retained_draws == 2 * draws);
    }
    // Only a qualified sample is scored: under a rule no sample meets, no replicate decides.
    let mut strict = r;
    sampled_by(&mut strict, 1e6, sampler, draws);
    let report = run(strict).unwrap();
    let design = &report.simulation_estimation.as_ref().unwrap().designs[0];
    assert_eq!(design.posterior_study.as_ref().unwrap().qualified, 0);
    for outcome in &design.replicates {
        let d = outcome.decision.as_ref().unwrap();
        assert_eq!(d.action, DecisionAction::NoPosterior);
        assert!(
            d.message.as_deref().unwrap().contains("not qualified"),
            "{d:?}"
        );
    }
}

#[test]
fn a_posterior_study_needs_the_analysis_prior() {
    let mut r = with_simulation(request(first_order(), None), None);
    sampled(&mut r, 25.0);
    let error = run(r).unwrap_err();
    assert!(error.contains("posterior study samples"), "{error}");
    // A prior that leaves a coordinate without a density is refused before any replicate.
    let mut r = with_simulation(request(first_order(), Some(chart_prior())), None);
    sampled(&mut r, 25.0);
    let error = run(r).unwrap_err();
    assert!(error.contains("no prior factor covers"), "{error}");
}

#[test]
fn a_posterior_studys_sampler_is_declared_and_reads_only_its_own_settings() {
    let base = with_simulation(
        request(first_order(), Some(proper_everywhere(chart_prior()))),
        None,
    );
    // Rules with no sampler: never defaulted.
    let mut r = base.clone();
    sampled(&mut r, 25.0);
    r["simulation_estimation"]
        .as_object_mut()
        .unwrap()
        .remove("posterior_sampler");
    let error = run(r).unwrap_err();
    assert!(error.contains("needs posterior_sampler"), "{error}");
    // A sampler with no rules.
    let mut r = base.clone();
    r["simulation_estimation"]["posterior_sampler"] = json!("metropolis-gibbs");
    let error = run(r).unwrap_err();
    assert!(
        error.contains("declare its rules in posterior_sampling"),
        "{error}"
    );
    // The other sampler's settings are refused by name.
    let mut r = base.clone();
    sampled_by(&mut r, 25.0, "metropolis-gibbs", 200);
    r["simulation_estimation"]["posterior_sampling"]["nuts"] = json!({});
    let error = run(r).unwrap_err();
    assert!(error.contains("read only by the nuts sampler"), "{error}");
    // An unknown sampler is not a sampler.
    let mut r = base;
    sampled_by(&mut r, 25.0, "gibbs", 200);
    assert!(run(r).is_err());
}

// The compatibility matrix (docs/experimental-design.md "Under an analysis prior"): each cell the
// tests above do not already hold.

#[test]
fn the_laplace_expected_operator_carries_an_analysis_prior() {
    let laplace = json!({"kind": "laplace_expected", "form": "score_outer_product",
                         "draws": {"virtual_subjects": 16, "seed": 49}});
    let with = run(request(laplace.clone(), Some(chart_prior()))).unwrap();
    let without = run(request(laplace, None)).unwrap();
    let prior = with
        .analysis_prior
        .as_ref()
        .expect("an analysis prior report");
    assert!(without.analysis_prior.is_none());
    // Q = I_L + P_A: the prior adds information, so the D-criterion's log determinant rises.
    let value = |r: &ExperimentalDesignReport| r.baseline.value.unwrap();
    assert!(value(&with) != value(&without), "{prior:?}");
}

fn shrinkage_prior() -> Value {
    json!({"schema_version": "mantra.population-prior/v1alpha1", "factors": [
        {"kind": "bayesian_group_lasso", "groups": [{"id": "g", "parameters": ["CL"]}],
         "rate": {"kind": "gamma", "shape": 2.0, "rate": 0.5}}]})
}

#[test]
fn a_hierarchical_shrinkage_prior_is_refused_by_the_criterion_and_the_map_fits() {
    let error = run(request(first_order(), Some(shrinkage_prior()))).unwrap_err();
    assert!(error.contains("no mode to report"), "{error}");
    let mut r = with_simulation(request(first_order(), None), None);
    r["analysis_prior"] = shrinkage_prior();
    let error = run(r).unwrap_err();
    assert!(error.contains("no mode to report"), "{error}");
}

/// A replicate whose fit stops on its iteration budget has no local posterior: its covariance is
/// not attempted, no runaway is read from an unconverged point, and its decision is
/// `no_posterior` with the reason, in the denominator. The fits are given the realized times of a
/// timing error wider than the horizon itself, each reflected back inside.
#[test]
fn an_unconverged_replicate_has_no_posterior_and_stays_in_every_denominator() {
    let mut r = with_simulation(
        request(first_order(), Some(proper_everywhere(chart_prior()))),
        None,
    );
    r["simulation_estimation"]["replicates"] = json!(2);
    r["simulation_estimation"]["max_iterations"] = json!(1);
    r["simulation_estimation"]["timing"] = json!({"half_width": 100.0});
    r["simulation_estimation"]["decision"] = coordinate_decision(0.05);
    let report = run(r).unwrap();
    let design = &report.simulation_estimation.as_ref().unwrap().designs[0];
    assert_eq!(design.denominators.requested, 2);
    assert_eq!(design.denominators.not_converged, 2);
    assert_eq!(design.denominators.converged, 0);
    for outcome in &design.replicates {
        assert_eq!(outcome.status, ReplicateStatus::NotConverged, "{outcome:?}");
        assert_eq!(outcome.covariance, CovarianceStatus::NotAttempted);
        assert!(outcome.fit_se.is_none());
        assert!(!outcome.boundary);
        assert!(outcome.boundary_coordinates.is_empty());
        let decision = outcome.decision.as_ref().unwrap();
        assert_eq!(decision.action, DecisionAction::NoPosterior);
        assert_eq!(
            decision.message.as_deref(),
            Some("the fit did not converge")
        );
    }
    let counts = &design.decision.as_ref().unwrap().counts;
    assert_eq!((counts.requested, counts.no_posterior), (2, 2));
}

/// A searched design's prior diagnostics are read at the baseline and at the selected design,
/// each with and without the prior, and the selected one's criterion with the prior is the
/// selected evaluation's own value.
#[test]
fn a_searched_design_reports_the_prior_at_the_baseline_and_the_selected_design() {
    let mut r = request(first_order(), Some(chart_prior()));
    r["search"]["mode"] = json!({"kind": "optimize"});
    let report = run(r).unwrap();
    let prior = report.analysis_prior.as_ref().unwrap();
    let designs: Vec<&str> = prior.designs.iter().map(|d| d.design.as_str()).collect();
    assert_eq!(designs, ["baseline", "selected"]);
    let selected = &prior.designs[1];
    assert_eq!(
        selected.criterion_with_prior,
        report.selected.as_ref().unwrap().value
    );
    assert_eq!(selected.subjects, 12);
    // The prior adds precision, so the D-criterion with it is the larger.
    assert!(selected.criterion_with_prior.unwrap() > selected.criterion_data_only.unwrap());
}

/// A replicate whose fit fails keeps its place: it is a `fit_error` with the fitter's message in
/// every denominator, with no estimate and no covariance, and its decision is `no_posterior`
/// with the same reason. (A lane count of three is refused by every fit's lane passes, which the
/// analytical model's design information never takes.)
#[test]
fn a_replicate_whose_fit_fails_is_a_fit_error_in_every_denominator() {
    let mut r = with_simulation(
        request(first_order(), Some(proper_everywhere(chart_prior()))),
        None,
    );
    r["simulation_estimation"]["replicates"] = json!(2);
    r["simulation_estimation"]["decision"] = coordinate_decision(0.05);
    let (package, template) = load();
    let req: ExperimentalDesignRequest = serde_json::from_value(r).unwrap();
    let policy = RuntimePolicy {
        lanes: Some(3),
        ..RuntimePolicy::default()
    };
    let report = run_experimental_design(&package, &template, &req, &policy).unwrap();
    let design = &report.simulation_estimation.as_ref().unwrap().designs[0];
    assert_eq!(
        (
            design.denominators.requested,
            design.denominators.fit_errors
        ),
        (2, 2)
    );
    assert_eq!(design.denominators.converged, 0);
    let reason = "runtime policy lanes must be 1, 2, 4 or 8, got 3";
    for outcome in &design.replicates {
        assert_eq!(outcome.status, ReplicateStatus::FitError);
        assert!(outcome.message.as_deref().unwrap().contains(reason));
        assert!(outcome.estimates.is_none() && outcome.objective.is_none());
        assert_eq!(outcome.covariance, CovarianceStatus::NotAttempted);
        assert_eq!(outcome.iterations, 0);
        let decision = outcome.decision.as_ref().unwrap();
        assert_eq!(decision.action, DecisionAction::NoPosterior);
        assert!(decision.message.as_deref().unwrap().contains(reason));
        // The truth is the null value itself.
        assert!((decision.truth_value - math::ln(4.0)).abs() < 1e-15);
        assert!(!decision.truth_condition);
    }
    let summary = design.decision.as_ref().unwrap();
    assert_eq!(
        (summary.counts.requested, summary.counts.no_posterior),
        (2, 2)
    );
    assert_eq!(summary.rates[0].name, "false_action_rate");
    assert_eq!(
        (summary.rates[0].successes, summary.rates[0].trials),
        (0, 2)
    );
}

/// Issue #444: a runtime policy every replicate's fit would refuse is refused once, before any
/// replicate runs, by name.
#[test]
fn a_policy_every_fit_would_refuse_is_refused_before_the_design_runs() {
    let mut r = with_simulation(
        request(first_order(), Some(proper_everywhere(chart_prior()))),
        None,
    );
    r["simulation_estimation"]["replicates"] = json!(2);
    let (package, template) = load();
    let req: ExperimentalDesignRequest = serde_json::from_value(r).unwrap();
    let mut policy = RuntimePolicy::default();
    policy.generic_ode_solver.tolerances.step_budget = 0;
    let error = run_experimental_design(&package, &template, &req, &policy)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("generic_ode step_budget must be at least 1 step, got 0"),
        "{error}"
    );
}

//! Issues #45 and #49: D-optimal observation times against an independent analytical optimum, on
//! the `v1alpha2` contract.
//!
//! The reference (`validation/design_sampling/reports/oracle.json`) is produced by
//! `validation/scripts/design_sampling_oracle.py`, which shares no code with mantra: sympy
//! derivatives of the closed-form concentration, its own FIM assembly, and scipy BFGS over a plain
//! softmax parameterization of ordered times.

use mantra_data::{compile_event_document, CanonicalEventDocument, EventKind};
use mantra_design::sampling::*;
use mantra_model::{ModelPackage, RuntimePolicy};
use mantra_types::math;
use serde_json::{json, Value};
use std::path::PathBuf;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../validation/design_sampling")
}

fn load(kind: &str) -> (ModelPackage, CanonicalEventDocument) {
    let fixtures = root().join("fixtures");
    let model = std::fs::read_to_string(fixtures.join(format!("{kind}.model.json"))).unwrap();
    let events = std::fs::read_to_string(fixtures.join(format!("{kind}.events.json"))).unwrap();
    (
        serde_json::from_str(&model).unwrap(),
        serde_json::from_str(&events).unwrap(),
    )
}

fn oracle() -> Value {
    serde_json::from_str(&std::fs::read_to_string(root().join("reports/oracle.json")).unwrap())
        .unwrap()
}

fn floats(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn slots(times: &[f64]) -> Value {
    let mut map = serde_json::Map::new();
    for (i, t) in times.iter().enumerate() {
        map.insert(format!("slot_{}", i + 1), json!(t));
    }
    Value::Object(map)
}

/// A one-group request over `subjects` template subjects with the eta-zero FIM.
fn request(
    kind: &str,
    baseline: &[f64],
    reference: &[f64],
    declared: Option<f64>,
) -> ExperimentalDesignRequest {
    let mut coordinates = vec![
        json!({"target": {"kind": "parameter", "id": "CL"}, "natural_value": 4.0}),
        json!({"target": {"kind": "parameter", "id": "V"}, "natural_value": 20.0}),
    ];
    if kind == "oral" {
        coordinates
            .push(json!({"target": {"kind": "parameter", "id": "Ka"}, "natural_value": 1.2}));
    }
    let subjects: Vec<String> = (1..=24).map(|i| format!("subject-{i}")).collect();
    let samples: Vec<Value> = baseline
        .iter()
        .enumerate()
        .map(|(i, t)| json!({"id": format!("slot_{}", i + 1), "time": t}))
        .collect();
    serde_json::from_value(json!({
        "schema_version": EXPERIMENTAL_DESIGN_REQUEST_SCHEMA,
        "information": {"operator": {"kind": "individual_expected_fim_at_eta_zero", "step": 1e-6},
                        "local_point": {"coordinates": coordinates}},
        "design": {"horizon": {"start": 0.0, "end": 24.0},
                   "groups": [{"id": "all", "subjects": subjects, "samples": samples}]},
        "search": {"starts": 8, "seed": 20260929, "max_iterations": 100, "gradient_tolerance": 1e-6,
                   "start_spread": 1.0, "comparators": {"grid_points": 24, "grid_limit": 20000, "euclidean": false}},
        "references": [{"kind": "analytical", "source": "validation/scripts/design_sampling_oracle.py",
                        "design": {"id": "analytical", "groups": [{"group": "all", "times": slots(reference)}]},
                        "criterion_value": declared}],
    }))
    .unwrap()
}

fn oral_request() -> ExperimentalDesignRequest {
    let o = oracle();
    let k3 = &o["oral_k3"];
    request(
        "oral",
        &floats(&k3["baseline_times"]),
        &floats(&k3["optimum_times"]),
        k3["optimum_log_det"].as_f64(),
    )
}

fn oral_report() -> ExperimentalDesignReport {
    let (package, template) = load("oral");
    run_experimental_design(
        &package,
        &template,
        &oral_request(),
        &RuntimePolicy::default(),
    )
    .unwrap()
}

fn times(design: &NamedDesign) -> Vec<f64> {
    let g = &design.groups[0];
    (1..=g.times.len())
        .map(|i| g.times[&format!("slot_{i}")])
        .collect()
}

/// **The primary check**: the search over the ordered-simplex chart finds the independent
/// analytical optimum's times and value.
#[test]
fn the_selected_schedule_is_the_independent_analytical_optimum() {
    let report = oral_report();
    let o = oracle();
    let want = floats(&o["oral_k3"]["optimum_times"]);
    let selected = report.selected.as_ref().unwrap();
    let got = times(&selected.design);
    for (g, w) in got.iter().zip(&want) {
        assert!(
            (g - w).abs() < 1e-5,
            "selected {got:?} vs analytical optimum {want:?}"
        );
    }
    let phi_ref = o["oral_k3"]["optimum_log_det"].as_f64().unwrap();
    assert!((selected.value.unwrap() - phi_ref).abs() < 1e-9);
    assert!(report.selected_converged());
    let reference = &report.references[0];
    assert!(reference.gap_to_declared.unwrap().abs() < 1e-9);
    assert!(reference.selected_minus_reference.unwrap() > -1e-9);
    // the exact design is the template with the selected times
    let events = report.selected_events.as_ref().unwrap();
    assert!(events.removed.is_empty());
    assert_eq!(events.lineage.len(), events.document.records.len());
    compile_event_document(&events.document).unwrap();
}

/// The comparator shares only the criterion: its best grid schedule cannot beat the selection, and
/// the selection beats the baseline by the oracle's efficiency.
#[test]
fn the_comparator_search_and_baseline_bound_the_selection() {
    let report = oral_report();
    let grid = report
        .search
        .as_ref()
        .unwrap()
        .grid_comparator
        .as_ref()
        .unwrap();
    assert!(grid.selected_minus_best.unwrap() >= -1e-9);
    assert_eq!(grid.evaluated + grid.infeasible, 2024); // C(24, 3)
    let expected = oracle()["oral_k3"]["d_efficiency_baseline_vs_optimum"]
        .as_f64()
        .unwrap();
    let got = report.baseline_efficiency.unwrap();
    assert!(
        (got - expected).abs() < 1e-6,
        "baseline D-efficiency {got} vs oracle {expected}"
    );
}

/// mantra's information operator reproduces the oracle's fixed-schedule FIM cell by cell (the
/// group's total over its 24 subjects).
#[test]
fn the_fixed_schedule_information_matches_the_oracle_fim() {
    let report = oral_report();
    let want = &oracle()["fixed_schedule_fim"]["oral"]["values"];
    let got = report.baseline.worlds[0].information.as_ref().unwrap();
    for (i, row) in got.iter().enumerate() {
        for (j, cell) in row.iter().enumerate() {
            let w = want[i][j].as_f64().unwrap();
            assert!(
                (cell - w).abs() < 1e-5 * w.abs().max(1.0),
                "G[{i}][{j}] {cell} vs {w}"
            );
        }
    }
    assert_eq!(report.information.parameters, ["log_CL", "log_V", "log_Ka"]);
    assert_eq!(
        report.information.operator,
        "individual_expected_fim_at_eta_zero"
    );
}

/// Every start is reported; starts that converge agree with the selection.
#[test]
fn every_start_is_reported_and_the_converged_ones_agree() {
    let report = oral_report();
    let branch = &report.search.as_ref().unwrap().branches[0];
    assert_eq!(branch.starts.len(), 8);
    let converged = branch.starts.iter().filter(|s| s.converged).count();
    assert!(converged >= 6, "only {converged} of 8 starts converged");
    assert!(branch.agreeing_starts >= converged);
    for s in &branch.starts {
        assert!(!s.trace.is_empty() || !s.converged);
        let t = times(&s.final_design);
        assert!(t.windows(2).all(|w| w[0] < w[1]));
    }
}

/// The oral optimum is interior: no constraint is active.
#[test]
fn an_interior_optimum_has_no_active_boundary_constraint() {
    let report = oral_report();
    let b = report.selected.as_ref().unwrap().boundary.as_ref().unwrap();
    assert!(b.active.is_empty() && b.pressing.is_empty(), "{b:?}");
    assert!(b
        .constraints
        .iter()
        .any(|c| c.label == "spacing:slot_1..slot_2"));
    assert!(!report.provenance.engine_version.is_empty());
}

/// **The exact time derivative**: at the non-stationary baseline it equals the oracle's analytic
/// gradient `tr(G^-1 dG/dt)` (sympy, no differencing) and the central differences of the criterion
/// converge to it; a sign-flipped or rescaled gradient would miss both.
#[test]
fn the_exact_time_gradient_matches_the_independent_analytic_gradient() {
    let report = oral_report();
    assert_eq!(
        report.information.time_derivative,
        TimeDerivativeSpec::Exact
    );
    let want = floats(&oracle()["oral_k3"]["analytic_gradient_baseline"]);
    assert_eq!(report.time_derivative_check.len(), 3);
    for (check, w) in report.time_derivative_check.iter().zip(&want) {
        let declared = check.declared.unwrap();
        assert!(
            (declared - w).abs() < 1e-8 * w.abs().max(1.0),
            "{}: {declared} vs analytic {w}",
            check.coordinate
        );
        let finest = check.central_differences.last().unwrap().1.unwrap();
        assert!((finest - declared).abs() < 1e-6 * w.abs().max(1.0));
        // A misdeclared derivative would be far off the analytic one.
        assert!((-declared - w).abs() > 0.1 * w.abs());
    }
    // and the gradient vanishes where the search stopped
    let gradient = &report.selected.as_ref().unwrap().gradient;
    assert!(gradient.iter().all(|(_, g)| g.abs() < 1e-4), "{gradient:?}");
}

/// The IV-bolus K=2 D-optimum is a boundary supremum (`t_1 -> 0`, `t_2 -> V/CL`): the search
/// approaches it from below, `t_1` collapses, and the horizon start is reported active and pressed.
#[test]
fn the_iv_bolus_optimum_approaches_its_boundary_supremum_without_exceeding_it() {
    let (package, template) = load("iv_bolus");
    let o = oracle();
    let sup = &o["iv_bolus_k2"];
    let mut req = request(
        "iv_bolus",
        &[1.0, 6.0],
        &[1e-3, sup["supremum_t2"].as_f64().unwrap()],
        None,
    );
    req.search.max_iterations = 200;
    let report =
        run_experimental_design(&package, &template, &req, &RuntimePolicy::default()).unwrap();
    let selected = report.selected.as_ref().unwrap();
    let t = times(&selected.design);
    let phi = selected.value.unwrap();
    assert!(t[0] < 0.05, "t_1 must collapse toward 0, got {t:?}");
    assert!(
        (t[1] - 5.0).abs() < 0.05,
        "t_2 must approach V/CL = 5, got {t:?}"
    );
    let phi_sup = sup["supremum_log_det"].as_f64().unwrap();
    assert!(
        phi < phi_sup && phi > phi_sup - 0.1,
        "Phi {phi} vs supremum {phi_sup}"
    );
    let b = selected.boundary.as_ref().unwrap();
    assert_eq!(
        b.pressing,
        vec!["horizon_start:slot_1".to_string()],
        "{b:?}"
    );
    let closed = sup["closed_form_log_det_baseline"].as_f64().unwrap();
    assert!((report.baseline.value.unwrap() - closed).abs() < 1e-6);
}

/// A rank-deficient design is not evaluable: an explicit error naming why, never `-inf`.
#[test]
fn a_singular_schedule_is_not_evaluable() {
    let (package, events) = load("iv_bolus");
    let mut one = events.clone();
    let mut seen = std::collections::BTreeSet::new();
    one.records
        .retain(|r| !r.event.is_observation() || seen.insert(r.subject.0.clone()));
    let req = request("iv_bolus", &[1.0], &[2.0], None);
    let err = run_experimental_design(&package, &one, &req, &RuntimePolicy::default())
        .expect_err("with no evaluable design there is nothing to select");
    let message = err.to_string();
    assert!(
        message.contains("no branch produced an evaluable design")
            && message.contains("rank deficient"),
        "{message}"
    );
}

/// Samples are ordinary observations: any other observation state is an explicit error.
#[test]
fn a_censored_observation_is_not_silently_moved() {
    let (package, template) = load("oral");
    let mut value = serde_json::to_value(&template).unwrap();
    let records = value["records"].as_array_mut().unwrap();
    let row = records
        .iter()
        .position(|r| r["kind"] == "observation")
        .unwrap();
    let r = records[row].clone();
    records[row] = json!({"subject": r["subject"], "time": r["time"], "order": null,
                          "source_row": r["source_row"], "kind": "censored_observation", "lloq": 0.1});
    let template: CanonicalEventDocument = serde_json::from_value(value).unwrap();
    let err = run_experimental_design(
        &package,
        &template,
        &oral_request(),
        &RuntimePolicy::default(),
    )
    .unwrap_err();
    assert!(err.to_string().contains("non-ordinary"), "{err}");
}

/// A sample whose declared time is not the template's is rejected rather than trusted.
#[test]
fn a_sample_that_disagrees_with_the_template_is_rejected() {
    let (package, template) = load("oral");
    let req = request("oral", &[2.0, 6.0, 13.0], &[1.0, 3.0, 9.0], None);
    let err =
        run_experimental_design(&package, &template, &req, &RuntimePolicy::default()).unwrap_err();
    assert!(
        err.to_string().contains("is not a sample of group all"),
        "{err}"
    );
}

/// A local point that disagrees with the model is rejected.
#[test]
fn a_local_point_that_disagrees_with_the_model_is_rejected() {
    let (package, template) = load("oral");
    let mut req = oral_request();
    req.information.local_point.coordinates[1].natural_value = 21.0;
    let err =
        run_experimental_design(&package, &template, &req, &RuntimePolicy::default()).unwrap_err();
    assert!(err.to_string().contains("V is declared as 21"), "{err}");
    // Every quantity is declared once; the order they are written in carries no meaning.
    let twice = req.information.local_point.coordinates[0].clone();
    req.information.local_point.coordinates[1] = twice;
    let err =
        run_experimental_design(&package, &template, &req, &RuntimePolicy::default()).unwrap_err();
    assert!(err.to_string().contains("CL is declared twice"), "{err}");
    req.information.local_point.coordinates.remove(1);
    let err =
        run_experimental_design(&package, &template, &req, &RuntimePolicy::default()).unwrap_err();
    assert!(
        err.to_string()
            .contains("is also about V, which it does not declare"),
        "{err}"
    );
}

/// The report is a deterministic function of the request once the measured runtime is set aside.
#[test]
fn the_report_is_deterministic() {
    let unclocked = || {
        let mut report = oral_report();
        report.runtime = DesignRuntime {
            search_wall_seconds: 0.0,
            comparator_wall_seconds: 0.0,
            simulation_estimation_wall_seconds: 0.0,
            total_wall_seconds: 0.0,
        };
        serde_json::to_string(&report).unwrap()
    };
    assert_eq!(unclocked(), unclocked());
}

fn simulation_spec(replicates: usize) -> SimulationEstimationSpec {
    SimulationEstimationSpec {
        replicates,
        seed: 45,
        run_id: Some("design-sampling-v1".into()),
        start_multiplier: 1.3,
        max_iterations: 200,
        level: 0.95,
        parameters: RecoveryParameters::FixedEffects,
        truth: None,
        timing: None,
        generating_prior: None,
        decision: None,
        posterior_sampling: None,
        posterior_sampler: None,
    }
}

fn simulation_report_with(
    spec: SimulationEstimationSpec,
    edit: impl FnOnce(&mut ExperimentalDesignRequest),
) -> SimulationEstimationReport {
    let (package, template) = load("oral");
    let mut req = oral_request();
    req.search.starts = 3;
    req.search.comparators.grid_points = 4;
    req.simulation_estimation = Some(spec);
    edit(&mut req);
    run_experimental_design(&package, &template, &req, &RuntimePolicy::default())
        .unwrap()
        .simulation_estimation
        .unwrap()
}

fn simulation_report(replicates: usize) -> SimulationEstimationReport {
    simulation_report_with(simulation_spec(replicates), |_| {})
}

fn estimates(r: &SimulationEstimationReport, design: usize) -> Vec<Option<Vec<f64>>> {
    r.designs[design]
        .replicates
        .iter()
        .map(|o| o.estimates.clone())
        .collect()
}

/// A timing perturbation of width zero is no perturbation: the same replicates, the same fits. A
/// positive width moves the samples (the fits change) and keeps every replicate in its
/// denominator.
#[test]
fn a_timing_perturbation_moves_the_samples_and_width_zero_is_none() {
    let plain = simulation_report(4);
    let mut spec = simulation_spec(4);
    spec.timing = Some(TimingPerturbation { half_width: 0.0 });
    let zero = simulation_report_with(spec.clone(), |_| {});
    assert_eq!(estimates(&plain, 0), estimates(&zero, 0));
    spec.timing = Some(TimingPerturbation { half_width: 0.5 });
    let moved = simulation_report_with(spec, |_| {});
    assert_ne!(estimates(&plain, 0), estimates(&moved, 0));
    assert_eq!(moved.designs[0].replicates.len(), 4);
}

/// A declared truth is what the replicates are simulated from and what recovery is measured
/// against; the fits still start from the design's local point.
#[test]
fn a_declared_truth_is_simulated_and_recovered_against() {
    let mut spec = simulation_spec(12);
    spec.truth = Some(SimulationTruth {
        id: "CL 30% above the design point".into(),
        parameters: [("CL".to_string(), 5.2)].into_iter().collect(),
        omega: None,
        structure: None,
    });
    let r = simulation_report_with(spec, |_| {});
    assert_eq!(r.truth_source, "CL 30% above the design point");
    assert!((r.truth[0] - math::ln(5.2)).abs() < 1e-12, "{:?}", r.truth);
    // Measured against the declared truth, log CL is recovered; against the local point it would be
    // off by ln 1.3 = 0.26.
    let bias = stat(&r.designs[1], "log_CL").converged_only.bias.unwrap();
    assert!(bias.abs() < 0.1, "{bias}");
}

/// A declared generating structure is what the replicates are simulated from: CL_i scaled by 1.3
/// inside its expression, the parameters unchanged, gives estimates of log CL about ln 1.3 above
/// the shared parameter's generating value, the analysis model's pseudo-true value under that
/// structure. A structure with other parameters is refused by name.
#[test]
fn a_declared_generating_structure_is_simulated_and_recovered_against_its_parameters() {
    let (package, _) = load("oral");
    let mut structure = serde_json::to_value(&package).unwrap();
    let cl = structure["scientific_model"]["individual_parameters"][0]["expression"].clone();
    structure["scientific_model"]["individual_parameters"][0]["expression"] =
        json!({"op": "multiply", "args": [cl, {"op": "constant", "value": 1.3}]});
    let mut spec = simulation_spec(12);
    spec.truth = Some(SimulationTruth {
        id: "CL_i 30% above its expression".into(),
        parameters: Default::default(),
        omega: None,
        structure: Some(Box::new(serde_json::from_value(structure.clone()).unwrap())),
    });
    let r = simulation_report_with(spec.clone(), |_| {});
    assert_eq!(r.truth_source, "CL_i 30% above its expression");
    let bias = stat(&r.designs[1], "log_CL").converged_only.bias.unwrap();
    assert!((bias - math::ln(1.3)).abs() < 0.1, "{bias}");
    // Another parameter set is refused.
    structure["scientific_model"]["parameters"][0]["id"] = json!("CL_OTHER");
    structure["scientific_model"]["individual_parameters"][0]["expression"]["args"][0]["args"][0]
        ["id"] = json!("CL_OTHER");
    spec.truth.as_mut().unwrap().structure =
        Some(Box::new(serde_json::from_value(structure).unwrap()));
    let (package, template) = load("oral");
    let mut req = oral_request();
    req.simulation_estimation = Some(spec);
    let error = run_experimental_design(&package, &template, &req, &RuntimePolicy::default())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("truth.structure") && error.contains("parameters"),
        "{error}"
    );
}

/// Every operator's prediction is reported, and the gain over the baseline each predicts sits
/// beside the gain the replicates realize.
#[test]
fn each_operator_predicts_and_the_gains_are_reported() {
    let r = simulation_report_with(simulation_spec(12), |req| {
        req.information.comparators = vec![serde_json::from_value(json!({
            "kind": "individual_expected_fim_at_eta_zero", "step": 1e-4}))
        .unwrap()];
    });
    for d in &r.designs {
        assert_eq!(
            d.predicted_log_det_covariance.len(),
            2,
            "{:?}",
            d.predicted_log_det_covariance
        );
        for p in &d.summaries {
            assert_eq!(p.predicted_by_operator.len(), 2);
            assert_eq!(
                p.predicted_by_operator[0].predicted_se,
                p.predicted_se.unwrap()
            );
        }
        assert!(d.empirical_log_det_covariance.is_some());
    }
    assert_eq!(r.gains.len(), r.designs.len() - 1);
    let gain = &r.gains[0];
    assert_eq!(gain.design, "selected");
    // The two eta-zero operators (steps 1e-6 and 1e-4) predict the same gain.
    assert!(
        (gain.predicted[0].1 - gain.predicted[1].1).abs() < 1e-4,
        "{gain:?}"
    );
    assert!(gain.empirical.is_some() && gain.empirical_standard_error.is_some());
}

fn stat<'a>(s: &'a DesignSimulation, parameter: &str) -> &'a ParameterRecovery {
    s.summaries
        .iter()
        .find(|p| p.parameter == parameter)
        .unwrap()
}

/// Quick tier: the replicate bookkeeping and the common random numbers. The selected and reference
/// designs are the same to solver tolerance, so on shared keyed draws their fits must agree
/// replicate by replicate; a design-dependent stream would break this.
#[test]
fn simulation_estimation_keeps_every_replicate_and_shares_random_numbers_across_designs() {
    let r = simulation_report(12);
    assert_eq!(r.designs.len(), 3);
    for s in &r.designs {
        let d = &s.denominators;
        assert_eq!(d.requested, 12);
        assert_eq!(s.replicates.len(), 12);
        assert_eq!(
            d.converged + d.not_converged + d.fit_errors + d.simulation_failures,
            12
        );
    }
    let (selected, reference) = (&r.designs[1], &r.designs[2]);
    for (a, b) in selected.replicates.iter().zip(&reference.replicates) {
        let (ea, eb) = (a.estimates.as_ref().unwrap(), b.estimates.as_ref().unwrap());
        for (x, y) in ea.iter().zip(eb) {
            assert!(
                (x - y).abs() < 1e-3,
                "replicate {}: {ea:?} vs {eb:?}",
                a.replicate
            );
        }
    }
}

/// Heavy tier, fixed before it was run: 400 keyed replicates per design (Monte Carlo error of a
/// standard-deviation ratio ~ 3.5%; of a coverage <= 2.5%). The optimized design must recover the
/// parameters the baseline cannot: the baseline (2, 6, 12) has no sample before absorption is
/// over, so its Ka runs away in some replicates.
#[test]
#[ignore = "heavy: run with just check-heavy"]
fn the_optimized_schedule_recovers_parameters_the_baseline_schedule_cannot() {
    let r = simulation_report(400);
    let (baseline, selected) = (&r.designs[0], &r.designs[1]);
    let d = &selected.denominators;
    assert!(d.converged as f64 >= 0.95 * d.requested as f64, "{d:?}");
    let (ka_base, ka_sel) = (stat(baseline, "log_Ka"), stat(selected, "log_Ka"));
    assert!(ka_sel.converged_only.rmse.unwrap() < 0.5 * ka_base.converged_only.rmse.unwrap());
    // V and Ka carry no IIV, so the eta-zero information predicts their spread (SD/SE ~ 1); CL's
    // spread adds omega^2 / N to the prediction, `sqrt(0.04 / 24 + SE^2)`.
    for name in ["log_V", "log_Ka"] {
        let s = stat(selected, name);
        let ratio = s.sd_over_predicted_se.unwrap();
        assert!((0.85..1.15).contains(&ratio), "{name}: SD/SE {ratio}");
        assert!((s.coverage_all_requested.unwrap() - 0.95).abs() < 0.04);
    }
    let cl = stat(selected, "log_CL");
    let expected = (0.04 / 24.0 + cl.predicted_se.unwrap().powi(2)).sqrt();
    let sd = cl.converged_only.sd.unwrap();
    assert!(
        (sd / expected - 1.0).abs() < 0.12,
        "CL SD {sd} vs sqrt(omega^2/N + SE^2) {expected}"
    );
    // the baseline's runaway Ka replicates are counted at the boundary, not dropped
    assert!(baseline.denominators.boundary_or_runaway > 0);
    assert_eq!(selected.denominators.boundary_or_runaway, 0);
}

fn log_error_stats(estimates: &[f64], truth: f64) -> (f64, f64) {
    let e: Vec<f64> = estimates
        .iter()
        .map(|v| math::ln(*v) - math::ln(truth))
        .collect();
    let mean = e.iter().sum::<f64>() / e.len() as f64;
    let sd = (e.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (e.len() as f64 - 1.0)).sqrt();
    (mean, sd)
}

/// Replicate datasets from an independent numpy generator
/// (`validation/scripts/design_sampling_independent_generator.py`), fitted with mantra, must
/// recover the parameters with the same SD as the mantra-simulated replicates (to Monte Carlo
/// error), so the main simulation-estimation cannot be passing on a shared simulator error.
/// With `MANTRA_WRITE_EVIDENCE` set the summary is written for the validation README.
#[test]
#[ignore = "heavy: run with just check-heavy"]
fn an_independent_generator_reproduces_the_recovery_mantra_simulated() {
    use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};

    let generated: Value = serde_json::from_str(
        &std::fs::read_to_string(root().join("reports/independent_generator.json")).unwrap(),
    )
    .unwrap();
    let (package, template) = load("oral");
    let mut start_package = package.clone();
    for parameter in &mut start_package.scientific_model.parameters {
        parameter.value *= 1.3;
    }
    let start = start_package.compile().unwrap();
    let policy = RuntimePolicy::default();
    let config = FitConfig {
        max_iterations: 200,
        ..FitConfig::default()
    };
    let truth = [("CL", 4.0), ("V", 20.0), ("Ka", 1.2)];
    let mantra = simulation_report(200);
    let mut summary = serde_json::Map::new();
    let mut sd = std::collections::BTreeMap::new();
    for (label, sim_label) in [("baseline", "baseline"), ("optimum", "selected")] {
        let entry = &generated["schedules"][label];
        let schedule = floats(&entry["times"]);
        // The template with the k-th observation of every subject at schedule[k].
        let mut document = template.clone();
        let mut k = std::collections::BTreeMap::new();
        for record in &mut document.records {
            if record.event.is_observation() {
                let i = k.entry(record.subject.0.clone()).or_insert(0usize);
                record.time = schedule[*i];
                *i += 1;
            }
        }
        let fits: Vec<Option<Vec<f64>>> = mantra_exec::map_outer_items(
            mantra_exec::Axis::Replicate,
            None,
            entry["observations"].as_array().unwrap(),
            |replicate| {
                let y = floats(replicate);
                let mut data = document.clone();
                let mut next = y.iter();
                for record in &mut data.records {
                    if let EventKind::Observation { value } = &mut record.event {
                        *value = *next.next().unwrap();
                    }
                }
                let population = compile_event_document(&data).unwrap();
                let fit =
                    fit_with_optimizer(OptimizerKind::Rtr, &start, &population, &policy, &config)
                        .ok()?;
                if !fit.converged {
                    return None;
                }
                let plan = fit.model.compile().ok()?;
                let values: std::collections::BTreeMap<_, _> =
                    plan.fixed_parameter_values().into_iter().collect();
                Some(truth.iter().map(|(n, _)| values[*n]).collect())
            },
        )
        .unwrap();
        let converged: Vec<&Vec<f64>> = fits.iter().flatten().collect();
        assert!(
            converged.len() >= 150,
            "{label}: {} converged of 200",
            converged.len()
        );
        let sim = mantra
            .designs
            .iter()
            .find(|s| s.label == sim_label)
            .unwrap();
        let mut rows = serde_json::Map::new();
        for (p, (name, value)) in truth.iter().enumerate() {
            let estimates: Vec<f64> = converged.iter().map(|e| e[p]).collect();
            let (bias, independent_sd) = log_error_stats(&estimates, *value);
            let mantra_sd = stat(sim, &format!("log_{name}")).converged_only.sd.unwrap();
            sd.insert((label, *name), (independent_sd, mantra_sd));
            rows.insert(
                name.to_string(),
                json!({"converged": converged.len(), "bias": bias, "independent_sd": independent_sd,
                       "mantra_simulated_sd": mantra_sd, "ratio": independent_sd / mantra_sd}),
            );
        }
        summary.insert(label.into(), Value::Object(rows));
    }
    if std::env::var_os("MANTRA_WRITE_EVIDENCE").is_some() {
        std::fs::write(
            root().join("reports/independent_generator_recovery.json"),
            serde_json::to_string_pretty(&Value::Object(summary)).unwrap() + "\n",
        )
        .unwrap();
    }
    for name in ["CL", "V", "Ka"] {
        let (a, b) = sd[&("optimum", name)];
        assert!(
            (0.75..1.33).contains(&(a / b)),
            "{name}: independent {a} vs mantra {b}"
        );
    }
    for name in ["CL", "V"] {
        let (a, b) = sd[&("baseline", name)];
        assert!(
            (0.7..1.4).contains(&(a / b)),
            "{name}: independent {a} vs mantra {b}"
        );
    }
    assert!(sd[&("baseline", "Ka")].0 > 3.0 * sd[&("optimum", "Ka")].0);
}

/// Issue #372: asked to, the grid comparator keeps every candidate it met over the searched times,
/// each at its row-major index, and each one's value is the criterion of that design evaluated on
/// its own (`evaluate_only`), to the bit. Fails under: an index off its times (the odometer's
/// digits read in the wrong order), a value from another candidate, a candidate dropped, a flag
/// that moves anything but the kept grid, or a written report that does not read back.
#[test]
fn a_retained_sampling_grid_holds_each_candidate_at_its_own_times() {
    let (package, template) = load("oral");
    let policy = RuntimePolicy::default();
    let mut req = oral_request();
    req.search.starts = 2;
    req.search.comparators.grid_points = 5;
    let plain = run_experimental_design(&package, &template, &req, &policy).unwrap();
    req.search.comparators.retain_grid = true;
    let report = run_experimental_design(&package, &template, &req, &policy).unwrap();
    let comparison = report
        .search
        .as_ref()
        .unwrap()
        .grid_comparator
        .as_ref()
        .unwrap();
    let grid = comparison.grid.as_ref().expect("a kept grid");
    assert_eq!(grid.order, mantra_design::DECISION_GRID_ORDER);
    // The written report reads back: a kept candidate's flattened state is not an unknown field.
    let text = serde_json::to_string(&report).unwrap();
    let read: ExperimentalDesignReport = serde_json::from_str(&text).unwrap();
    assert_eq!(read.search, report.search);
    let mut extra: Value = serde_json::to_value(grid.candidates[0].clone()).unwrap();
    extra["stray"] = json!(1);
    assert!(serde_json::from_value::<SamplingGridCandidate>(extra).is_err());
    let nodes: Vec<f64> = (1..=5).map(|i| 24.0 * i as f64 / 6.0).collect();
    let axes: Vec<(&str, &str, &[f64])> = grid
        .axes
        .iter()
        .map(|a| (a.group.as_str(), a.sample.as_str(), a.values.as_slice()))
        .collect();
    assert_eq!(
        axes,
        [
            ("all", "slot_1", nodes.as_slice()),
            ("all", "slot_2", nodes.as_slice()),
            ("all", "slot_3", nodes.as_slice())
        ]
    );
    // Five times choose three in order: every ordered selection is a candidate, and only those.
    assert_eq!(grid.candidates.len(), 10);
    assert_eq!(comparison.combinations, 10);
    for pair in grid.candidates.windows(2) {
        assert!(pair[0].index < pair[1].index);
    }
    for candidate in &grid.candidates {
        let at = grid.coordinates(candidate.index);
        assert!(at[0] < at[1] && at[1] < at[2], "{at:?}");
    }
    let value = |c: &SamplingGridCandidate| match &c.state {
        SamplingGridState::Evaluated { value } => Some(*value),
        _ => None,
    };
    let best = grid
        .candidates
        .iter()
        .filter_map(value)
        .fold(f64::NEG_INFINITY, f64::max);
    assert_eq!(
        Some(best.to_bits()),
        comparison.best_value.map(f64::to_bits)
    );
    // Each candidate evaluated alone.
    let size = comparison.best.as_ref().unwrap().groups[0].size;
    let designs: Vec<Value> = grid
        .candidates
        .iter()
        .map(|c| {
            let at = grid.coordinates(c.index);
            let times: serde_json::Map<String, Value> = grid
                .axes
                .iter()
                .zip(&at)
                .map(|(a, k)| (a.sample.clone(), json!(a.values[*k])))
                .collect();
            json!({"id": format!("candidate {}", c.index),
                   "groups": [{"group": "all", "times": times, "size": size}]})
        })
        .collect();
    let mut alone = oral_request();
    alone.search.mode =
        serde_json::from_value(json!({"kind": "evaluate_only", "designs": designs})).unwrap();
    let alone = run_experimental_design(&package, &template, &alone, &policy).unwrap();
    assert_eq!(alone.evaluated.len(), 10);
    for (candidate, evaluation) in grid.candidates.iter().zip(&alone.evaluated) {
        assert_eq!(
            value(candidate).map(f64::to_bits),
            evaluation.value.map(f64::to_bits),
            "candidate {}",
            candidate.index
        );
    }
    // Nothing but the kept grid moves.
    let strip = |r: &ExperimentalDesignReport| {
        let mut v = serde_json::to_value(r).unwrap();
        v.as_object_mut().unwrap().remove("runtime");
        v.as_object_mut().unwrap().remove("request_hash");
        v["search"]["grid_comparator"]
            .as_object_mut()
            .unwrap()
            .remove("grid");
        v
    };
    assert_eq!(strip(&plain), strip(&report));
    assert!(
        serde_json::to_value(&plain).unwrap()["search"]["grid_comparator"]
            .get("grid")
            .is_none()
    );
}

/// Issue #429: a dose axis keeps the grid at each declared dose. At the template's own dose the
/// slice is the kept grid to the bit; at another dose it is the grid of the template with every
/// dose at that amount, rerun on its own; nothing but the dose grid moves. Fails under: a slice
/// from the wrong dose, a dose applied to records it does not own, a dose grid that moves the
/// selected design, or a unit converted rather than refused.
#[test]
fn a_dose_axis_keeps_the_grid_at_each_dose_and_moves_nothing_else() {
    let (package, template) = load("oral");
    let policy = RuntimePolicy::default();
    let mut req = oral_request();
    req.search.starts = 2;
    req.search.comparators.grid_points = 4;
    req.search.comparators.retain_grid = true;
    let kept = run_experimental_design(&package, &template, &req, &policy).unwrap();
    req.search.comparators.dose_axis = Some(DoseAxisSpec {
        amounts: vec![50.0, 100.0],
        unit: "mg".into(),
    });
    let report = run_experimental_design(&package, &template, &req, &policy).unwrap();
    let comparison = report
        .search
        .as_ref()
        .unwrap()
        .grid_comparator
        .as_ref()
        .unwrap();
    let doses = comparison.dose_grid.as_ref().expect("a dose grid");
    assert_eq!(doses.unit, "mg");
    assert_eq!(
        doses.slices.iter().map(|s| s.amount).collect::<Vec<_>>(),
        [50.0, 100.0]
    );
    let grid_at = |k: usize| match &doses.slices[k].state {
        DoseSliceState::Kept { grid } => grid.clone(),
        DoseSliceState::Failed { reason } => panic!("dose {k} failed: {reason}"),
    };
    // The template's own dose (100 mg) is the kept grid, to the bit.
    let own = kept
        .search
        .as_ref()
        .unwrap()
        .grid_comparator
        .as_ref()
        .unwrap()
        .grid
        .clone()
        .unwrap();
    assert_eq!(
        serde_json::to_string(&grid_at(1)).unwrap(),
        serde_json::to_string(&own).unwrap()
    );
    // Half the dose is the grid of a template whose every dose is 50 mg.
    let mut halved = template.clone();
    for record in &mut halved.records {
        if let EventKind::Dose { amount, .. } = &mut record.event {
            *amount = Some(50.0);
        }
    }
    let mut alone_req = req.clone();
    alone_req.search.comparators.dose_axis = None;
    let alone = run_experimental_design(&package, &halved, &alone_req, &policy).unwrap();
    let alone_grid = alone.search.unwrap().grid_comparator.unwrap().grid.unwrap();
    assert_eq!(
        serde_json::to_string(&grid_at(0)).unwrap(),
        serde_json::to_string(&alone_grid).unwrap()
    );
    assert_ne!(
        serde_json::to_string(&grid_at(0)).unwrap(),
        serde_json::to_string(&own).unwrap(),
        "the criterion of this model's design moves with dose"
    );
    // Nothing but the dose grid moves.
    let strip = |r: &ExperimentalDesignReport| {
        let mut v = serde_json::to_value(r).unwrap();
        v.as_object_mut().unwrap().remove("runtime");
        v.as_object_mut().unwrap().remove("request_hash");
        v["search"]["grid_comparator"]
            .as_object_mut()
            .unwrap()
            .remove("dose_grid");
        v
    };
    assert_eq!(strip(&kept), strip(&report));
    // The written report reads back.
    let read: ExperimentalDesignReport =
        serde_json::from_str(&serde_json::to_string(&report).unwrap()).unwrap();
    assert_eq!(read.search, report.search);
}

/// Issue #429: a dose axis is refused by name before any design runs: in another unit (never
/// converted), without a kept grid, out of order, or over a dose given by rate.
#[test]
fn a_dose_axis_is_refused_in_another_unit_without_a_kept_grid_or_over_a_rate() {
    let (package, template) = load("oral");
    let policy = RuntimePolicy::default();
    let mut req = oral_request();
    req.search.comparators.grid_points = 4;
    req.search.comparators.retain_grid = true;
    let axis = |amounts: Vec<f64>, unit: &str| {
        Some(DoseAxisSpec {
            amounts,
            unit: unit.into(),
        })
    };
    let refusal = |req: &ExperimentalDesignRequest, events: &CanonicalEventDocument| {
        run_experimental_design(&package, events, req, &policy)
            .unwrap_err()
            .to_string()
    };
    let mut wrong_unit = req.clone();
    wrong_unit.search.comparators.dose_axis = axis(vec![100_000.0], "ug");
    let said = refusal(&wrong_unit, &template);
    assert!(
        said.contains("`ug`") && said.contains("`mg`") && said.contains("never converted"),
        "{said}"
    );
    let mut unkept = req.clone();
    unkept.search.comparators.retain_grid = false;
    unkept.search.comparators.dose_axis = axis(vec![100.0], "mg");
    assert!(refusal(&unkept, &template).contains("retain_grid"));
    let mut unordered = req.clone();
    unordered.search.comparators.dose_axis = axis(vec![100.0, 50.0], "mg");
    assert!(refusal(&unordered, &template).contains("strictly increasing"));
    let mut by_rate = template.clone();
    for record in &mut by_rate.records {
        if let EventKind::Dose { rate, .. } = &mut record.event {
            *rate = Some(100.0);
        }
    }
    let mut rated = req.clone();
    rated.search.comparators.dose_axis = axis(vec![100.0], "mg");
    let said = refusal(&rated, &by_rate);
    assert!(said.contains("by rate"), "{said}");
}

/// Issue #429: a dose axis sets the amounts of the template's own doses, so a template whose
/// design subjects hold no dose, or a dose with no amount of its own, is refused by name; and a
/// dose at which the design cannot run is a failed slice with its reason, never a stop of the
/// others. Fails under: a dose axis that invents a dose, overwrites a model-supplied one, or lets
/// one dose's failure drop the slices that ran.
#[test]
fn a_dose_axis_needs_the_templates_own_amounts_and_keeps_a_failed_dose_as_a_slice() {
    let (package, template) = load("oral");
    let policy = RuntimePolicy::default();
    let mut req = oral_request();
    req.search.starts = 2;
    req.search.comparators.grid_points = 4;
    req.search.comparators.retain_grid = true;
    req.search.comparators.dose_axis = Some(DoseAxisSpec {
        amounts: vec![100.0],
        unit: "mg".into(),
    });
    let refusal = |events: &CanonicalEventDocument| {
        run_experimental_design(&package, events, &req, &policy)
            .unwrap_err()
            .to_string()
    };
    let mut no_amount = template.clone();
    for record in &mut no_amount.records {
        if let EventKind::Dose { amount, .. } = &mut record.event {
            *amount = None;
        }
    }
    let said = refusal(&no_amount);
    assert!(said.contains("has no amount"), "{said}");
    let mut no_dose = template.clone();
    no_dose
        .records
        .retain(|r| !matches!(r.event, EventKind::Dose { .. }));
    let said = refusal(&no_dose);
    assert!(said.contains("needs a dose record"), "{said}");

    let mut failing = req.clone();
    failing.search.comparators.dose_axis = Some(DoseAxisSpec {
        amounts: vec![100.0, 1e300],
        unit: "mg".into(),
    });
    // A template subject no design group uses is passed over by the dose axis and refused by
    // name by the design, never given the axis's dose and run.
    let mut spare = template.clone();
    let first = spare.records[0].subject.clone();
    let rows = spare.records.iter().map(|r| r.source_row).max().unwrap() + 1;
    let extra: Vec<_> = spare
        .records
        .iter()
        .filter(|r| r.subject == first)
        .cloned()
        .map(|mut r| {
            r.subject.0 = "spare".into();
            r.source_row += rows;
            r
        })
        .collect();
    spare.records.extend(extra);
    let said = refusal(&spare);
    assert!(
        said.contains("template subject spare is in no group"),
        "{said}"
    );

    let report = run_experimental_design(&package, &template, &failing, &policy).unwrap();
    let doses = report
        .search
        .unwrap()
        .grid_comparator
        .unwrap()
        .dose_grid
        .unwrap();
    assert_eq!(
        doses.slices.iter().map(|s| s.amount).collect::<Vec<_>>(),
        [100.0, 1e300]
    );
    // The template's own dose still keeps its grid.
    assert!(matches!(doses.slices[0].state, DoseSliceState::Kept { .. }));
    // At 1e300 mg the information is not finite: the slice fails with the design's own reason.
    match &doses.slices[1].state {
        DoseSliceState::Failed { reason } => assert!(
            reason.starts_with("the design at this dose did not run")
                && reason.contains("not finite"),
            "{reason}"
        ),
        DoseSliceState::Kept { .. } => panic!("a design with no finite information kept a grid"),
    }

    // A comparator skipped for its combination limit keeps no grid at any dose: every slice is
    // failed with that reason, none is an empty grid.
    let mut limited = failing.clone();
    limited.search.comparators.grid_limit = 1;
    let report = run_experimental_design(&package, &template, &limited, &policy).unwrap();
    let comparison = report.search.unwrap().grid_comparator.unwrap();
    assert!(comparison.grid.is_none());
    assert!(
        comparison
            .skipped
            .as_deref()
            .is_some_and(|s| s.contains("ordered combinations")),
        "{:?}",
        comparison.skipped
    );
    let doses = comparison.dose_grid.unwrap();
    assert_eq!(doses.slices.len(), 2);
    for slice in &doses.slices {
        match &slice.state {
            DoseSliceState::Failed { reason } => assert!(
                reason.contains("kept no grid")
                    || reason.starts_with("the design at this dose did not run"),
                "{reason}"
            ),
            DoseSliceState::Kept { .. } => {
                panic!("a skipped comparator kept a grid at {}", slice.amount)
            }
        }
    }
    assert!(matches!(
        &doses.slices[0].state,
        DoseSliceState::Failed { reason } if reason.contains("kept no grid")
    ));
}

/// Issue #429: a dose axis keeps the grid comparator's grid at each dose, and an evaluation-only
/// run has no search and so no comparator: the axis is refused by name rather than read as an
/// empty grid.
#[test]
fn a_dose_axis_on_an_evaluation_only_run_is_refused_by_name() {
    let (package, template) = load("oral");
    let mut req = oral_request();
    req.search.mode = SearchMode::EvaluateOnly {
        designs: Vec::new(),
    };
    req.search.comparators.grid_points = 4;
    req.search.comparators.retain_grid = true;
    req.search.comparators.dose_axis = Some(DoseAxisSpec {
        amounts: vec![50.0, 100.0],
        unit: "mg".into(),
    });
    let error = run_experimental_design(&package, &template, &req, &RuntimePolicy::default())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("this design ran no grid comparator"),
        "{error}"
    );
}

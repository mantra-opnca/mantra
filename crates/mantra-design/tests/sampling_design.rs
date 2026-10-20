//! Issue #45: D-optimal observation times against an independent analytical optimum.
//!
//! The reference (`validation/design_sampling/reports/oracle.json`) is produced by
//! `validation/scripts/design_sampling_oracle.py`, which shares no code with mantra: sympy
//! derivatives of the closed-form concentration, its own FIM assembly, and scipy BFGS over a plain
//! softmax parameterization of ordered times.

use mantra_data::CanonicalEventDocument;
use mantra_design::sampling::*;
use mantra_model::{ModelPackage, RuntimePolicy};
use mantra_types::math;
use serde_json::Value;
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

fn oral_information() -> InformationSpec {
    let coordinate = |label: &str, natural_value| LocalCoordinate {
        label: label.into(),
        natural_value,
    };
    InformationSpec::eta_zero_fim(
        1e-6,
        LocalPoint {
            chart: "log-positive".into(),
            coordinates: vec![
                coordinate("log_CL", 4.0),
                coordinate("log_V", 20.0),
                coordinate("log_Ka", 1.2),
            ],
        },
    )
}

fn iv_information() -> InformationSpec {
    let mut info = oral_information();
    info.local_point.coordinates.pop();
    info
}

fn request(
    baseline: Vec<f64>,
    reference: Vec<f64>,
    declared: Option<f64>,
) -> ExperimentalDesignRequest {
    ExperimentalDesignRequest {
        schema_version: EXPERIMENTAL_DESIGN_REQUEST_SCHEMA.into(),
        information: oral_information(),
        observation_times: ObservationTimeSpec {
            max_time: 24.0,
            baseline,
            slots: Vec::new(),
            endpoint: None,
        },
        criterion: DesignCriterion::LogDet,
        singularity: SingularityPolicy::default(),
        optimizer: OptimizerSpec::default(),
        comparator: ComparatorSpec { grid_points: 24 },
        reference: ReferenceSpec {
            kind: ReferenceKind::Analytical,
            source: "validation/scripts/design_sampling_oracle.py".into(),
            times: reference,
            log_det: declared,
        },
        simulation_estimation: None,
    }
}

fn oral_report() -> ExperimentalDesignReport {
    let (package, template) = load("oral");
    let o = oracle();
    let k3 = &o["oral_k3"];
    let req = request(
        floats(&k3["baseline_times"]),
        floats(&k3["optimum_times"]),
        k3["optimum_log_det"].as_f64(),
    );
    run_experimental_design(&package, &template, &req, &RuntimePolicy::default()).unwrap()
}

/// **The primary check**: the optimizer over the ordered-simplex chart finds the independent
/// analytical optimum's times and value.
#[test]
fn the_selected_schedule_is_the_independent_analytical_optimum() {
    let report = oral_report();
    let o = oracle();
    let want = floats(&o["oral_k3"]["optimum_times"]);
    let got = &report.selected.schedule.times;
    for (g, w) in got.iter().zip(&want) {
        assert!(
            (g - w).abs() < 2e-3,
            "selected {got:?} vs analytical optimum {want:?}"
        );
    }
    let phi = report.selected.schedule.log_det.unwrap();
    let phi_ref = o["oral_k3"]["optimum_log_det"].as_f64().unwrap();
    assert!(
        (phi - phi_ref).abs() < 1e-6,
        "Phi {phi} vs analytical {phi_ref}"
    );
    assert!(report.selected.converged);
    // mantra's own value at the reference times agrees with the reference's declared value
    assert!(report.reference.log_det_gap_to_declared.unwrap().abs() < 1e-6);
    // The selection is at least as good as the reference schedule, up to solver tolerance.
    assert!(report.reference.selected_minus_reference.unwrap() > -1e-7);
}

/// The comparator search shares only the criterion: its best grid schedule cannot beat the
/// selection, and the selection strictly beats the baseline the way the oracle's efficiency says.
#[test]
fn the_comparator_search_and_baseline_bound_the_selection() {
    let report = oral_report();
    assert!(report.comparator_search.selected_minus_best.unwrap() >= -1e-9);
    let expected = oracle()["oral_k3"]["d_efficiency_baseline_vs_optimum"]
        .as_f64()
        .unwrap();
    let got = report.efficiencies.baseline_relative_to_selected.unwrap();
    assert!(
        (got - expected).abs() < 1e-6,
        "baseline D-efficiency {got} vs oracle {expected}"
    );
    assert_eq!(report.comparator_search.evaluations, 2024); // C(24, 3)
}

/// mantra's information operator reproduces the oracle's fixed-schedule FIM cell by cell.
#[test]
fn the_fixed_schedule_information_matches_the_oracle_fim() {
    let report = oral_report();
    let want = &oracle()["fixed_schedule_fim"]["oral"]["values"];
    let got = &report.baseline.information.as_ref().unwrap().values;
    for (i, row) in got.iter().enumerate() {
        for (j, cell) in row.iter().enumerate() {
            let w = want[i][j].as_f64().unwrap();
            assert!(
                (cell - w).abs() < 1e-5 * w.abs().max(1.0),
                "G[{i}][{j}] {cell} vs {w}"
            );
        }
    }
    let info = report.baseline.information.as_ref().unwrap();
    assert_eq!(info.parameters, ["log_CL", "log_V", "log_Ka"]);
    assert!(info.expectation.contains("eta=0"));
}

/// Every start's status is reported; starts that converge agree with the selection.
#[test]
fn every_start_is_reported_and_the_converged_ones_agree() {
    let report = oral_report();
    assert_eq!(
        report.optimization.starts.len(),
        OptimizerSpec::default().starts
    );
    let converged: Vec<_> = report
        .optimization
        .starts
        .iter()
        .filter(|s| s.converged)
        .collect();
    assert!(
        converged.len() >= 6,
        "only {} of 8 starts converged",
        converged.len()
    );
    assert_eq!(report.selected.agreeing_starts, converged.len());
    for s in &report.optimization.starts {
        assert!(!s.trace.is_empty() || !s.converged);
        for t in s.final_times.windows(2) {
            assert!(t[0] < t[1]);
        }
    }
}

/// The oral optimum is interior: no chart constraint is active, and the report carries the
/// software provenance and stage runtimes.
#[test]
fn an_interior_optimum_has_no_active_boundary_constraint() {
    let report = oral_report();
    let b = report.selected.boundary.as_ref().unwrap();
    assert_eq!(b.constraints.len(), 4, "K + 1 constraints for K = 3");
    assert!(b.active.is_empty() && b.pressing.is_empty(), "{b:?}");
    assert_eq!(b.constraints[0].label, "lower_bound");
    assert_eq!(b.constraints[3].label, "upper_bound");
    assert!(b.constraints[1].label.starts_with("spacing:slot_1..slot_2"));
    assert!(report
        .optimization
        .starts
        .iter()
        .all(|s| s.boundary.is_some()));
    assert!(!report.provenance.engine_version.is_empty());
    assert!(report.runtime.total_wall_seconds >= report.runtime.search_wall_seconds);
}

/// The finite-difference gradient is a named approximation: it must plateau over the step ladder.
#[test]
fn the_finite_difference_gradient_plateaus_over_the_step_ladder() {
    let report = oral_report();
    let at_baseline = &report.gradient_step_study[0];
    let scale = at_baseline.steps[1]
        .gradient
        .as_ref()
        .unwrap()
        .iter()
        .fold(0.0_f64, |a, g| a.max(g.abs()));
    assert!(
        scale > 1.0,
        "the baseline gradient must be non-trivial to test convergence, got {scale}"
    );
    assert!(
        at_baseline.plateau_max_difference.unwrap() < 1e-4 * scale,
        "gradient not converged in h: {:?}",
        at_baseline.plateau_max_difference
    );
    // and the gradient is (numerically) zero where the search stopped
    let g = report.selected.gradient.as_ref().unwrap();
    assert!(
        g.iter().all(|v| v.abs() < 1e-3),
        "gradient at selected {g:?}"
    );
}

/// The IV-bolus K=2 D-optimum is a boundary supremum (`t_1 -> 0`, `t_2 -> V/CL`), not an interior
/// point. The chart cannot reach the boundary, so the search must approach it monotonically: the
/// selected `t_1` collapses toward 0, `t_2` lands at `V/CL`, and the value approaches the supremum
/// from below without ever exceeding it.
#[test]
fn the_iv_bolus_optimum_approaches_its_boundary_supremum_without_exceeding_it() {
    let (package, template) = load("iv_bolus");
    let o = oracle();
    let sup = &o["iv_bolus_k2"];
    let mut req = request(
        vec![1.0, 6.0],
        vec![1e-3, sup["supremum_t2"].as_f64().unwrap()],
        None,
    );
    req.information = iv_information();
    req.comparator.grid_points = 24;
    req.optimizer.max_iterations = 200;
    let report =
        run_experimental_design(&package, &template, &req, &RuntimePolicy::default()).unwrap();
    let t = &report.selected.schedule.times;
    let phi = report.selected.schedule.log_det.unwrap();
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
    // the collapsing t_1 is reported as an active lower bound the criterion still presses into;
    // t_2 sits interior. A never-active or sign-flipped diagnostic fails here.
    let b = report.selected.boundary.as_ref().unwrap();
    assert_eq!(b.active, vec!["lower_bound".to_string()], "{b:?}");
    assert_eq!(b.pressing, vec!["lower_bound".to_string()], "{b:?}");
    assert!(b.constraints[0].closing_derivative.unwrap() > 0.0);
    // the fixed-schedule closed form matches mantra's information at the baseline
    let closed = sup["closed_form_log_det_baseline"].as_f64().unwrap();
    assert!((report.baseline.log_det.unwrap() - closed).abs() < 1e-6);
}

/// A rank-deficient design is not evaluable: it is an explicit error naming the status, never scored `-inf`.
#[test]
fn a_singular_schedule_is_not_evaluable() {
    let (package, _) = load("iv_bolus");
    let events: CanonicalEventDocument = serde_json::from_str(
        &std::fs::read_to_string(root().join("fixtures/iv_bolus.events.json")).unwrap(),
    )
    .unwrap();
    // keep only the first observation of each subject: 1 observation, 2 parameters
    let mut one = events.clone();
    let mut seen = std::collections::BTreeSet::new();
    one.records
        .retain(|r| !r.event.is_observation() || seen.insert(r.subject.0.clone()));
    let mut req = request(vec![1.0], vec![2.0], None);
    req.information = iv_information();
    let err = run_experimental_design(&package, &one, &req, &RuntimePolicy::default())
        .expect_err("with no evaluable schedule there is nothing to select");
    let message = err.to_string();
    assert!(
        message.contains("no start produced an evaluable schedule")
            && message.contains("NotPositiveDefinite")
            && message.contains("rank deficient"),
        "{message}"
    );
}

/// Slots move only ordinary observations: any other observation state is an explicit error.
#[test]
fn a_censored_observation_is_not_silently_moved() {
    let (package, mut template) = load("oral");
    let value = serde_json::to_value(&template).unwrap();
    let mut records = value["records"].as_array().unwrap().clone();
    let row = records
        .iter()
        .position(|r| r["kind"] == "observation")
        .unwrap();
    records[row] = serde_json::json!({
        "subject": records[row]["subject"], "time": records[row]["time"], "order": null,
        "source_row": records[row]["source_row"], "kind": "censored_observation", "lloq": 0.1
    });
    let mut v = value.clone();
    v["records"] = records.into();
    template = serde_json::from_value(v).unwrap();
    let req = request(vec![2.0, 6.0, 12.0], vec![1.0, 3.0, 9.0], None);
    let err =
        run_experimental_design(&package, &template, &req, &RuntimePolicy::default()).unwrap_err();
    assert!(
        err.to_string().contains("non-ordinary") || err.to_string().contains("ordinary"),
        "{err}"
    );
}

/// A baseline that is not the template's own schedule is rejected rather than trusted.
#[test]
fn a_baseline_that_disagrees_with_the_template_is_rejected() {
    let (package, template) = load("oral");
    let req = request(vec![2.0, 6.0, 13.0], vec![1.0, 3.0, 9.0], None);
    let err =
        run_experimental_design(&package, &template, &req, &RuntimePolicy::default()).unwrap_err();
    assert!(err.to_string().contains("baseline"), "{err}");
}

/// The report is a deterministic function of the request (no clocks, thread-order or hash-map
/// dependence): two runs serialize identically once the measured wall-clock runtime is set aside.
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

fn simulation_report(replicates: usize) -> SimulationEstimationReport {
    let (package, template) = load("oral");
    let o = oracle();
    let k3 = &o["oral_k3"];
    let mut req = request(
        floats(&k3["baseline_times"]),
        floats(&k3["optimum_times"]),
        k3["optimum_log_det"].as_f64(),
    );
    req.optimizer.starts = 3;
    req.comparator.grid_points = 4;
    req.simulation_estimation = Some(SimulationEstimationSpec {
        replicates,
        seed: 45,
        run_id: Some("design-sampling-v1".into()),
        start_multiplier: 1.3,
        max_iterations: 200,
        level: 0.95,
    });
    run_experimental_design(&package, &template, &req, &RuntimePolicy::default())
        .unwrap()
        .simulation_estimation
        .unwrap()
}

fn stat<'a>(s: &'a ScheduleSimulation, parameter: &str) -> &'a ParameterRecovery {
    s.summaries
        .iter()
        .find(|p| p.parameter == parameter)
        .unwrap()
}

/// Quick tier: the replicate bookkeeping and the common random numbers. The selected and reference
/// schedules are the same design up to solver tolerance, so on shared keyed draws their fits must
/// agree replicate by replicate; a schedule-dependent stream would break this.
#[test]
fn simulation_estimation_keeps_every_replicate_and_shares_random_numbers_across_schedules() {
    let r = simulation_report(12);
    assert_eq!(r.schedules.len(), 3);
    for s in &r.schedules {
        let d = &s.denominators;
        assert_eq!(d.requested, 12);
        assert_eq!(s.replicates.len(), 12);
        assert_eq!(
            d.converged + d.not_converged + d.fit_errors + d.simulation_failures,
            12
        );
    }
    let (selected, reference) = (&r.schedules[1], &r.schedules[2]);
    for (a, b) in selected.replicates.iter().zip(&reference.replicates) {
        let (ea, eb) = (a.estimates.as_ref().unwrap(), b.estimates.as_ref().unwrap());
        for (x, y) in ea.iter().zip(eb) {
            assert!(
                (math::ln(*x) - math::ln(*y)).abs() < 1e-3,
                "replicate {}: {ea:?} vs {eb:?}",
                a.replicate
            );
        }
    }
}

/// Heavy tier, fixed before it was run: 400 keyed replicates per schedule (Monte Carlo error of a
/// standard-deviation ratio ~ 1/sqrt(2 * 400) = 3.5%; of a coverage <= 2.5%). The optimized design
/// must recover the parameters the baseline cannot: the baseline (2, 6, 12) samples too little of
/// the absorption phase to separate Ka from k (flip-flop), which the D-criterion sees as a small
/// determinant.
#[test]
#[ignore = "heavy: run with just check-heavy"]
fn the_optimized_schedule_recovers_parameters_the_baseline_schedule_cannot() {
    let r = simulation_report(400);
    let (baseline, selected) = (&r.schedules[0], &r.schedules[1]);
    for s in [baseline, selected] {
        println!("{} {:?} {:?}", s.label, s.times, s.denominators);
        for p in &s.summaries {
            println!(
                "  {}: bias {:?} sd {:?} rmse {:?} predicted {:?} ratio {:?} coverage {:?} (mc {:?})",
                p.parameter, p.converged_only.bias, p.converged_only.sd, p.converged_only.rmse,
                p.predicted_se, p.sd_over_predicted_se, p.coverage_all_requested, p.coverage_mc_error
            );
        }
    }
    let d = &selected.denominators;
    assert!(d.converged as f64 >= 0.95 * d.requested as f64, "{d:?}");
    // The design is better in the metric the criterion targets, and by a wide margin on the
    // parameter it is worst for.
    let (ka_base, ka_sel) = (stat(baseline, "Ka"), stat(selected, "Ka"));
    assert!(
        ka_sel.converged_only.rmse.unwrap() < 0.5 * ka_base.converged_only.rmse.unwrap(),
        "Ka RMSE: selected {:?} vs baseline {:?}",
        ka_sel.converged_only.rmse,
        ka_base.converged_only.rmse
    );
    for name in ["CL", "V", "Ka"] {
        let (b, s) = (stat(baseline, name), stat(selected, name));
        assert!(
            s.converged_only.rmse.unwrap() <= 1.05 * b.converged_only.rmse.unwrap(),
            "{name}: selected RMSE {:?} vs baseline {:?}",
            s.converged_only.rmse,
            b.converged_only.rmse
        );
    }
    // Where the baseline fails: a heavy tail of runaway Ka estimates (flat likelihood as Ka -> inf)
    // that the selected schedule does not have, while the baseline's bulk still matches the
    // FIM-predicted SE. These counts are tied to the fixed keys (seed 45) and were observed, not
    // derived: 11 baseline replicates ran away, 0 selected.
    let runaway = |s: &ScheduleSimulation| {
        let i = r.parameters.iter().position(|p| p == "Ka").unwrap();
        s.replicates
            .iter()
            .filter_map(|x| x.estimates.as_ref())
            .filter(|e| math::ln(e[i] / 1.2).abs() > 1.0)
            .count()
    };
    assert_eq!(runaway(selected), 0);
    assert!(
        runaway(baseline) >= 5,
        "baseline runaway replicates: {}",
        runaway(baseline)
    );
    // Where the FIM's assumptions hold (no IIV on V or Ka) the design-predicted SE is the
    // empirical SD; CL carries the IIV the eta=0 FIM does not marginalize, so it is allowed above.
    for name in ["V", "Ka"] {
        let ratio = stat(selected, name).sd_over_predicted_se.unwrap();
        assert!(
            (0.8..=1.25).contains(&ratio),
            "{name}: SD / predicted SE = {ratio}"
        );
        let p = stat(selected, name);
        let (c, mc) = (
            p.coverage_all_requested.unwrap(),
            p.coverage_mc_error.unwrap(),
        );
        assert!(
            (c - 0.95).abs() < 3.0 * mc + 0.03,
            "{name}: coverage {c} (mc {mc})"
        );
    }
    // CL carries the IIV the eta=0 FIM does not marginalize. Each subject's individual CL is
    // scattered by omega^2 = 0.04, so the population estimate's variance is omega^2 / N plus the
    // residual-noise variance the FIM predicts: sd = sqrt(omega^2 / N + se^2). (An earlier band of
    // 1.0-1.6 times the predicted SE was a guess made before this was worked out; it failed at
    // 1.76 and this derived expectation, 1.76, replaced it.)
    let cl = stat(selected, "CL");
    let se = cl.predicted_se.unwrap();
    let expected = (0.04 / 24.0 + se * se).sqrt();
    let sd = cl.converged_only.sd.unwrap();
    assert!(
        (sd / expected - 1.0).abs() < 0.10,
        "CL: SD {sd} vs sqrt(omega^2/N + se^2) = {expected}"
    );
}

/// The production gradient is a finite difference; the oracle's is analytic (sympy `d/dt` of the
/// sensitivities, `tr(G^-1 dG/dt_j)`). Compared at the non-stationary baseline, where every
/// component is O(1), so a sign, scale or index error cannot hide behind a near-zero gradient.
#[test]
fn the_finite_difference_gradient_matches_the_independent_analytic_gradient() {
    let report = oral_report();
    let oracle = oracle();
    let analytic = floats(&oracle["oral_k3"]["analytic_gradient_baseline"]);
    let study = &report.gradient_step_study[0];
    assert_eq!(study.at, "baseline");
    let fd = study.steps[3].gradient.as_ref().unwrap(); // h = 1e-5 T_max, on the plateau
    let scale = analytic.iter().fold(0.0_f64, |a, g| a.max(g.abs()));
    assert!(
        analytic.iter().all(|g| g.abs() > 0.03),
        "{analytic:?} must be non-stationary"
    );
    for (a, b) in analytic.iter().zip(fd) {
        assert!(
            (a - b).abs() < 1e-5 * scale,
            "fd {fd:?} vs analytic {analytic:?}"
        );
    }
    // controls: a flipped sign or a scaled gradient must fail the same band
    assert!(analytic
        .iter()
        .zip(fd)
        .any(|(a, b)| (a + b).abs() > 1e-5 * scale));
    assert!(analytic
        .iter()
        .zip(fd)
        .any(|(a, b)| (a - 1.01 * b).abs() > 1e-5 * scale));
}

/// Trace rows carry the trial schedule, and every candidate carries a scenario fingerprint.
#[test]
fn trace_rows_carry_trial_schedules_and_candidates_carry_fingerprints() {
    let report = oral_report();
    let k = report.observation_count;
    for s in &report.optimization.starts {
        assert!(s.start_fingerprint.is_some() && s.final_fingerprint.is_some());
        for row in &s.trace {
            let times = row.trial_natural.as_ref().expect("trial schedule");
            assert_eq!(times.len(), k);
            assert!(times.windows(2).all(|w| w[0] < w[1]));
            assert!(times[0] > 0.0 && times[k - 1] < report.max_time);
        }
    }
    // the selected start's final fingerprint is the selected schedule's fingerprint
    let chosen = &report.optimization.starts[report.selected.start_index];
    assert_eq!(
        chosen.final_fingerprint,
        report.selected.schedule.fingerprint
    );
    // distinct schedules get distinct fingerprints
    assert_ne!(
        report.baseline.fingerprint,
        report.selected.schedule.fingerprint
    );
    assert!(report.comparator_search.best_fingerprint.is_some());
}

fn quick(mut req: ExperimentalDesignRequest) -> ExperimentalDesignRequest {
    req.optimizer.starts = 1;
    req.optimizer.max_iterations = 3;
    req
}

/// A slot is identified by its declared id and by the template rows it rewrites, not by its
/// position in a schedule.
#[test]
fn slots_carry_declared_identity_and_source_row_lineage() {
    let (package, template) = load("oral");
    let o = oracle();
    let k3 = &o["oral_k3"];
    let mut req = quick(request(
        floats(&k3["baseline_times"]),
        floats(&k3["optimum_times"]),
        None,
    ));
    req.observation_times.slots = vec!["early".into(), "mid".into(), "late".into()];
    let report =
        run_experimental_design(&package, &template, &req, &RuntimePolicy::default()).unwrap();
    let ids: Vec<&str> = report.slots.iter().map(|s| s.id.as_str()).collect();
    assert_eq!(ids, ["early", "mid", "late"]);
    // independent derivation: each subject's k-th observation by time
    for (k, slot) in report.slots.iter().enumerate() {
        assert_eq!(slot.lineage.len(), report.subjects);
        for entry in &slot.lineage {
            let mut rows: Vec<_> = template
                .records
                .iter()
                .filter(|r| r.subject.0 == entry.subject && r.event.is_observation())
                .collect();
            rows.sort_by(|a, b| a.time.partial_cmp(&b.time).unwrap());
            assert_eq!(rows[k].source_row, entry.source_row, "slot {}", slot.id);
        }
    }
    // the default ids are positional names, echoed
    let default = run_experimental_design(
        &package,
        &template,
        &quick(request(
            floats(&k3["baseline_times"]),
            floats(&k3["optimum_times"]),
            None,
        )),
        &RuntimePolicy::default(),
    )
    .unwrap();
    assert_eq!(default.slots[0].id, "slot_1");
    assert_eq!(default.slots[0].lineage, report.slots[0].lineage);
}

#[test]
fn malformed_slot_declarations_are_rejected() {
    let (package, template) = load("oral");
    let o = oracle();
    let k3 = &o["oral_k3"];
    for slots in [
        vec!["a".to_string(), "a".into(), "b".into()],
        vec!["a".to_string(), "b".into()],
        vec!["a".to_string(), " ".into(), "b".into()],
    ] {
        let mut req = quick(request(
            floats(&k3["baseline_times"]),
            floats(&k3["optimum_times"]),
            None,
        ));
        req.observation_times.slots = slots.clone();
        assert!(
            run_experimental_design(&package, &template, &req, &RuntimePolicy::default()).is_err(),
            "{slots:?} must be rejected"
        );
    }
}

/// The request's own local point must be the compiled model's point; a wrong value, a swapped
/// coordinate order and a wrong chart are each an explicit error naming the disagreement.
#[test]
fn a_local_point_that_disagrees_with_the_model_is_rejected() {
    let (package, template) = load("oral");
    let o = oracle();
    let k3 = &o["oral_k3"];
    let base = || {
        quick(request(
            floats(&k3["baseline_times"]),
            floats(&k3["optimum_times"]),
            None,
        ))
    };
    let run = |req: &ExperimentalDesignRequest| {
        run_experimental_design(&package, &template, req, &RuntimePolicy::default())
    };
    assert!(run(&base()).is_ok());

    let mut wrong_value = base();
    wrong_value.information.local_point.coordinates[1].natural_value = 21.0;
    let e = run(&wrong_value).unwrap_err().to_string();
    assert!(e.contains("local_point") && e.contains("V"), "{e}");

    let mut swapped = base();
    swapped.information.local_point.coordinates.swap(0, 1);
    assert!(run(&swapped)
        .unwrap_err()
        .to_string()
        .contains("ordered coordinates"));

    let mut chart = base();
    chart.information.local_point.chart = "identity".into();
    assert!(run(&chart).unwrap_err().to_string().contains("chart"));

    let mut missing = base();
    missing.information.local_point.coordinates.pop();
    assert!(run(&missing).is_err());
}

/// Fit-reported SE metrics are recomputed here from the raw replicate rows, so a coverage that
/// silently dropped covariance failures, or a bias on the wrong scale, would disagree.
#[test]
fn fit_reported_se_metrics_are_recomputable_from_the_replicates_and_keep_every_denominator() {
    let r = simulation_report(16);
    let z = 1.959963984540054;
    for s in &r.schedules {
        let d = &s.denominators;
        let attempted = s
            .replicates
            .iter()
            .filter(|o| o.covariance != CovarianceStatus::NotAttempted)
            .count();
        assert_eq!(attempted, d.converged, "only converged fits are asked");
        assert_eq!(d.covariance_succeeded + d.covariance_failed, d.converged);
        assert!(d.covariance_succeeded > 0, "{d:?}");
        assert!(s.runtime.wall_seconds > 0.0 && s.runtime.fit_iterations > 0);
        for (p, name) in r.parameters.iter().enumerate() {
            let rec = stat(s, name);
            let truth = r.truth[p];
            let rows: Vec<(f64, f64)> = s
                .replicates
                .iter()
                .filter_map(|o| Some((o.estimates.as_ref()?[p], o.fit_se_log.as_ref()?[p])))
                .collect();
            assert_eq!(rows.len(), d.covariance_succeeded);
            let hits = rows
                .iter()
                .filter(|(e, se)| (math::ln(*e) - math::ln(truth)).abs() <= z * se)
                .count();
            assert_eq!(
                rec.fit_coverage_all_requested.unwrap(),
                hits as f64 / 16.0,
                "{name}: every requested replicate is in the denominator"
            );
            assert_eq!(
                rec.fit_coverage_given_covariance.unwrap(),
                hits as f64 / rows.len() as f64
            );
            let mean_se = rows.iter().map(|(_, se)| se).sum::<f64>() / rows.len() as f64;
            assert!((rec.mean_fit_se.unwrap() - mean_se).abs() < 1e-15);
            assert!((rec.mean_fit_interval_width.unwrap() - 2.0 * z * mean_se).abs() < 1e-12);
            let converged: Vec<f64> = s
                .replicates
                .iter()
                .filter(|o| o.status == ReplicateStatus::Converged)
                .map(|o| o.estimates.as_ref().unwrap()[p] / truth - 1.0)
                .collect();
            let rel = converged.iter().sum::<f64>() / converged.len() as f64;
            assert!((rec.relative_bias.unwrap() - rel).abs() < 1e-12);
        }
        // Marginalizing the random effects cannot make CL's SE smaller than the eta-zero design
        // prediction, which ignores IIV.
        let cl = stat(s, "CL");
        assert!(
            cl.mean_fit_se.unwrap() > cl.predicted_se.unwrap(),
            "fit SE {:?} vs design SE {:?}",
            cl.mean_fit_se,
            cl.predicted_se
        );
    }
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
    use mantra_data::{compile_event_document, EventKind};
    use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};

    let generated: Value = serde_json::from_str(
        &std::fs::read_to_string(root().join("reports/independent_generator.json")).unwrap(),
    )
    .unwrap();
    let (package, template) = load("oral");
    let o = oracle();
    let k3 = &o["oral_k3"];
    let req = request(
        floats(&k3["baseline_times"]),
        floats(&k3["optimum_times"]),
        None,
    );
    let materializer = Materializer::new(&template, &req.observation_times).unwrap();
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
        let document = materializer.materialize(&floats(&entry["times"])).unwrap();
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
                assert!(next.next().is_none());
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
            .schedules
            .iter()
            .find(|s| s.label == sim_label)
            .unwrap();
        let mut rows = serde_json::Map::new();
        for (p, (name, value)) in truth.iter().enumerate() {
            let estimates: Vec<f64> = converged.iter().map(|e| e[p]).collect();
            let (bias, independent_sd) = log_error_stats(&estimates, *value);
            let mantra_sd = stat(sim, name).converged_only.sd.unwrap();
            sd.insert((label, *name), (independent_sd, mantra_sd));
            rows.insert(
                name.to_string(),
                serde_json::json!({
                    "converged": converged.len(),
                    "bias": bias,
                    "independent_sd": independent_sd,
                    "mantra_simulated_sd": mantra_sd,
                    "ratio": independent_sd / mantra_sd,
                }),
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
    // Well-conditioned schedule: SD of an SD estimate from 200 replicates is ~5%, so the ratio of
    // two independent ones sits well inside [0.75, 1.33] unless the two generators differ.
    for name in ["CL", "V", "Ka"] {
        let (a, b) = sd[&("optimum", name)];
        assert!(
            (0.75..1.33).contains(&(a / b)),
            "{name}: independent {a} vs mantra {b}"
        );
    }
    // The baseline's V and CL are well identified too; its Ka is dominated by runaway replicates,
    // and the independent data must show the same failure: an SD several times the optimum's.
    for name in ["CL", "V"] {
        let (a, b) = sd[&("baseline", name)];
        assert!(
            (0.7..1.4).contains(&(a / b)),
            "{name}: independent {a} vs mantra {b}"
        );
    }
    assert!(
        sd[&("baseline", "Ka")].0 > 3.0 * sd[&("optimum", "Ka")].0,
        "the independent data must show the baseline's Ka failure"
    );
}

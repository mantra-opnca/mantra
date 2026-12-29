//! The follow-ups of issue #338 on the committed `followups.*` and `joint.*` fixtures: dynamic
//! regimes, a competing event, informative censoring with its tipping point, the doubly robust
//! estimators and the joint-model route. Every path is bitwise the same at one and four threads,
//! and each estimate is checked against the fixture's own interventional truth.

mod support;

use mantra_causal_er::{run, Arm, CausalErReport, CausalErRequest, Inputs};
use mantra_model::{load_model_package, RuntimePolicy};
use serde_json::Value;
use std::sync::LazyLock;

static ONE: LazyLock<RuntimePolicy> = LazyLock::new(|| RuntimePolicy {
    num_threads: Some(1),
    ..RuntimePolicy::default()
});
static FOUR: LazyLock<RuntimePolicy> = LazyLock::new(|| RuntimePolicy {
    num_threads: Some(4),
    ..RuntimePolicy::default()
});

/// The fixtures hold 60 subjects and a few dozen events, so a fixture's estimate sits within this
/// of its interventional truth (the committed `dose` fixture is 18 pp off at e = 2 and 22 pp at
/// e = 2.5); accuracy at scale is the evidence study's claim (`validation/causal_er/followups`),
/// not these tests', which check structure, agreement and ordering.
const FIXTURE_TOLERANCE: f64 = 0.25;

fn request(name: &str) -> CausalErRequest {
    serde_json::from_slice(&std::fs::read(support::fixture(name)).unwrap()).unwrap()
}

fn truth_of(file: &str) -> Value {
    serde_json::from_slice(&std::fs::read(support::fixture(file)).unwrap()).unwrap()
}

fn truth() -> Value {
    serde_json::from_slice(&std::fs::read(support::fixture("followups.truth.json")).unwrap())
        .unwrap()
}

fn truth_at_horizon(truth: &Value, arm: &str) -> f64 {
    truth["cumulative_risk"][arm]
        .as_array()
        .unwrap()
        .last()
        .unwrap()
        .as_f64()
        .unwrap()
}

fn arm_result<'a>(
    report: &'a CausalErReport,
    arm: &Arm,
) -> &'a mantra_causal_er::InterventionResult {
    report.grids[0]
        .curve
        .iter()
        .find(|c| &c.arm() == arm)
        .unwrap_or_else(|| panic!("arm {arm:?} is in the curve"))
}

fn same_at_every_thread_count<'a>(
    inputs: impl Fn(&'a RuntimePolicy) -> Inputs<'a>,
    request: &CausalErRequest,
) -> CausalErReport {
    let mut a = run(&inputs(&ONE), request).unwrap();
    let mut b = run(&inputs(&FOUR), request).unwrap();
    a.provenance.threads = 0;
    b.provenance.threads = 0;
    assert_eq!(a, b, "the report differs between one and four threads");
    a
}

#[test]
fn a_dynamic_exposure_rule_fires_on_the_drawn_mediator_and_tracks_its_truth() {
    let study = support::study_with(
        "followups",
        "followups.events.json",
        "followups.dynamic.request.json",
    );
    let report = same_at_every_thread_count(|p| study.inputs(p), &study.request);
    assert_eq!(report.estimator, "ParametricGFormula");
    assert_eq!(
        report.monte_carlo_approximation.estimator,
        mantra_causal_er::ESTIMATOR_NAME
    );
    assert_eq!(
        report.identifying_functional.name,
        mantra_causal_er::DYNAMIC_FUNCTIONAL_NAME
    );
    let grid = &report.grids[0];
    assert_eq!(grid.regimes.len(), 2);
    let hold = grid.regimes.iter().find(|r| r.regime == "e2_hold").unwrap();
    assert!(hold.rule_fired[0] == 0.0 || hold.rule_fired.iter().any(|f| *f > 0.0));
    assert!(
        hold.rule_fired.iter().skip(2).any(|f| *f > 0.05),
        "the rule fires once the biomarker falls: {:?}",
        hold.rule_fired
    );
    // Holding exposure at zero where the rule fires assigns less than the step to 1.0.
    let step = grid.regimes.iter().find(|r| r.regime == "e2_step").unwrap();
    for (h, s) in hold
        .mean_assigned_exposure
        .iter()
        .zip(&step.mean_assigned_exposure)
    {
        assert!(h <= s, "{h} > {s}");
    }
    let truth = truth();
    for id in ["e2_hold", "e2_step"] {
        let estimate = arm_result(&report, &Arm::Regime(id.into())).acerc;
        let exact = truth_at_horizon(&truth, id);
        assert!(
            (estimate - exact).abs() < FIXTURE_TOLERANCE,
            "{id}: {estimate} vs the interventional truth {exact}"
        );
    }
    let hold_risk = arm_result(&report, &Arm::Regime("e2_hold".into())).acerc;
    let step_risk = arm_result(&report, &Arm::Regime("e2_step".into())).acerc;
    assert!(
        hold_risk < step_risk,
        "holding at zero lowers the risk: {hold_risk} vs {step_risk}"
    );
    let contrast = &grid.contrasts[0];
    assert_eq!(contrast.from, Arm::Regime("e2_hold".into()));
    assert!((contrast.risk_difference - (step_risk - hold_risk)).abs() < 1e-12);
    assert!(grid
        .positivity
        .iter()
        .all(|p| p.regime.is_some() && p.level.is_none()));
}

#[test]
fn a_dose_rule_propagates_the_dose_through_the_fitted_plan_per_draw() {
    let study = support::study_with(
        "followups",
        "followups.events.json",
        "followups.dose_rule.request.json",
    );
    let report = same_at_every_thread_count(|p| study.inputs(p), &study.request);
    let grid = &report.grids[0];
    let hold = grid
        .regimes
        .iter()
        .find(|r| r.regime == "dose_hold")
        .unwrap();
    let half = grid
        .regimes
        .iter()
        .find(|r| r.regime == "dose_half")
        .unwrap();
    assert!(hold.exposure_integrals.requested > 0 && hold.exposure_integrals.failed == 0);
    assert!(hold.rule_fired.iter().skip(2).any(|f| *f > 0.05));
    // The held dose leaves less exposure than the halved one wherever the rule fires.
    assert!(
        hold.mean_assigned_exposure.last().unwrap() < half.mean_assigned_exposure.last().unwrap()
    );
    // The first interval's exposure is the dose's own, with no rule yet: carryover is kept,
    // so later intervals under the halved dose exceed the first interval's exposure less often.
    assert!(hold.mean_assigned_exposure[0] > 0.0);
    let truth = truth();
    for id in ["dose_hold", "dose_half"] {
        let estimate = arm_result(&report, &Arm::Regime(id.into())).acerc;
        let exact = truth_at_horizon(&truth, id);
        assert!(
            (estimate - exact).abs() < FIXTURE_TOLERANCE,
            "{id}: {estimate} vs the interventional truth {exact}"
        );
    }
}

#[test]
fn a_competing_event_gives_cause_specific_incidence_under_the_declared_estimand() {
    let study = support::study_with(
        "followups",
        "followups.events.json",
        "followups.competing.request.json",
    );
    let total = same_at_every_thread_count(|p| study.inputs(p), &study.request);
    assert_eq!(
        total.identifying_functional.name,
        mantra_causal_er::COMPETING_FUNCTIONAL_NAME
    );
    let grid = &total.grids[0];
    assert!(
        grid.table.competing_events > 0,
        "the table counts the competing events"
    );
    assert!(grid
        .nuisance_fits
        .iter()
        .any(|f| f.role == "competing_hazard"));
    let truth = truth();
    for c in &grid.curve {
        let level = c.level.unwrap();
        let competing = c
            .competing_cumulative_incidence
            .as_ref()
            .expect("incidence per cause");
        let n = c.cumulative_risk.len();
        // Survival is what neither cause has taken, never 1 - risk.
        for ((s, r), d) in c.survival.iter().zip(&c.cumulative_risk).zip(competing) {
            assert!((s - (1.0 - r - d)).abs() < 1e-12);
        }
        let exact = &truth["competing"][format!("{level:?}")];
        let primary = exact["total_effect"]
            .as_array()
            .unwrap()
            .last()
            .unwrap()
            .as_f64()
            .unwrap();
        let comp = exact["competing"]
            .as_array()
            .unwrap()
            .last()
            .unwrap()
            .as_f64()
            .unwrap();
        assert!(
            (c.acerc - primary).abs() < FIXTURE_TOLERANCE,
            "e={level}: {} vs {primary}",
            c.acerc
        );
        assert!(
            (competing[n - 1] - comp).abs() < FIXTURE_TOLERANCE,
            "e={level}: competing {} vs {comp}",
            competing[n - 1]
        );
    }
    // The controlled direct effect removes the competing event: a larger primary risk, and a
    // curve that a reader of the total effect must not mistake for it.
    let cde_request = request("followups.competing_cde.request.json");
    let cde = run(&study.inputs(&RuntimePolicy::default()), &cde_request).unwrap();
    for (t, d) in total.grids[0].curve.iter().zip(&cde.grids[0].curve) {
        assert!(
            d.acerc > t.acerc + 0.05,
            "e={:?}: CDE {} vs total {}",
            t.level,
            d.acerc,
            t.acerc
        );
        let exact = truth["competing"][format!("{:?}", t.level.unwrap())]
            ["controlled_direct_effect"]
            .as_array()
            .unwrap()
            .last()
            .unwrap()
            .as_f64()
            .unwrap();
        assert!(
            (d.acerc - exact).abs() < FIXTURE_TOLERANCE,
            "CDE {} vs {exact}",
            d.acerc
        );
        assert!(d
            .competing_cumulative_incidence
            .as_ref()
            .unwrap()
            .iter()
            .all(|v| *v == 0.0));
    }
    let estimand = |report: &mantra_causal_er::CausalErReport| {
        serde_json::to_value(&report.identifying_functional.declarations).unwrap()
            ["competing_events"]["estimand"]
            .clone()
    };
    assert_eq!(estimand(&total), "total_effect");
    assert_eq!(estimand(&cde), "controlled_direct_effect");
}

#[test]
fn informative_censoring_weighs_every_fit_and_the_tipping_point_is_a_range() {
    let study = support::study_with(
        "followups",
        "followups.censoring.events.json",
        "followups.censoring.request.json",
    );
    let report = same_at_every_thread_count(|p| study.inputs(p), &study.request);
    let grid = &report.grids[0];
    assert!(grid.table.censored_subjects > 0);
    let weights = grid
        .table
        .censoring_weights
        .as_ref()
        .expect("weights reported");
    assert!(weights.stabilized && weights.min > 0.0 && weights.max > weights.min);
    assert!(weights
        .statement
        .contains("not in the nuisance fits' sandwich"));
    assert!(grid.nuisance_fits.iter().any(|f| f.role == "censoring"));
    assert_eq!(grid.dropout_sensitivity.len(), 3);
    let shifts: Vec<f64> = grid
        .dropout_sensitivity
        .iter()
        .map(|d| d.log_odds_shift)
        .collect();
    assert_eq!(shifts, vec![-1.0, 0.0, 1.0]);
    // The zero shift is the declared model itself.
    let at_zero = &grid.dropout_sensitivity[1];
    for (arm, value) in &at_zero.acerc {
        assert_eq!(*value, arm_result(&report, arm).acerc);
    }
    // The range moves the estimate; it is reported as a range, never collapsed.
    let at = |k: usize| at_zero.acerc[3].1 - grid.dropout_sensitivity[k].acerc[3].1;
    assert!(at(0).abs() > 1e-6 && at(2).abs() > 1e-6);
    let truth = truth();
    let estimate = arm_result(&report, &Arm::Level(2.0)).acerc;
    let exact = truth_at_horizon(&truth, "2.0");
    assert!(
        (estimate - exact).abs() < FIXTURE_TOLERANCE,
        "{estimate} vs {exact} under weights"
    );
    // The weight statement names what the sandwich does not hold.
    assert!(weights.statement.contains("sandwich"));
}

fn doubly_robust(name: &str) -> (support::Study, CausalErReport) {
    let study = support::study_with("followups", "followups_dr.events.json", name);
    let report = same_at_every_thread_count(|p| study.inputs(p), &study.request);
    (study, report)
}

#[test]
fn the_doubly_robust_estimators_are_named_apart_and_track_the_binned_truth() {
    let (_, aipw) = doubly_robust("followups.aipw.request.json");
    let (_, tmle) = doubly_robust("followups.tmle.request.json");
    assert_eq!(aipw.estimator, "LongitudinalAipw");
    assert_eq!(tmle.estimator, "LongitudinalTmle");
    for report in [&aipw, &tmle] {
        assert_eq!(
            report.identifying_functional.name,
            mantra_causal_er::REGULAR_REGIME_FUNCTIONAL_NAME
        );
        assert_eq!(
            report.monte_carlo_approximation.estimator,
            mantra_causal_er::NO_MONTE_CARLO
        );
        let grid = &report.grids[0];
        let dr = grid
            .doubly_robust
            .as_ref()
            .expect("the estimator reports itself");
        assert_eq!(dr.estimator, report.estimator);
        assert!(grid
            .nuisance_fits
            .iter()
            .all(|f| f.role != "transition" && f.role != "hazard"));
        assert!(grid
            .nuisance_fits
            .iter()
            .any(|f| f.role.starts_with("exposure_density")));
        for c in &grid.curve {
            let ic = c
                .influence_curve
                .as_ref()
                .expect("an influence-curve interval");
            assert!(ic.standard_error > 0.0 && ic.lower < c.acerc && c.acerc < ic.upper);
            assert!(c.mc_standard_error.is_none());
        }
        assert!(grid.positivity.is_empty());
    }
    let tmle_dr = tmle.grids[0].doubly_robust.as_ref().unwrap();
    assert!(!tmle_dr.fluctuations.is_empty() && tmle_dr.fluctuations.iter().all(|f| f.converged));
    assert!(aipw.grids[0]
        .doubly_robust
        .as_ref()
        .unwrap()
        .fluctuations
        .is_empty());
    let truth = truth_of("followups_dr.truth.json");
    for (report, name) in [(&aipw, "AIPW"), (&tmle, "TMLE")] {
        for (level, arm) in [(1.0, "bin1"), (1.5, "bin15")] {
            let c = arm_result(report, &Arm::Level(level));
            let exact = truth_at_horizon(&truth, arm);
            let ic = c.influence_curve.as_ref().unwrap();
            assert!(
                (c.acerc - exact).abs() < FIXTURE_TOLERANCE.max(3.0 * ic.standard_error),
                "{name} e={level}: {} vs the binned truth {exact} (se {})",
                c.acerc,
                ic.standard_error
            );
        }
    }
    // The two estimators are different estimators of one estimand: close where the regime is
    // well supported (the upper bin), never identical.
    let a = arm_result(&aipw, &Arm::Level(1.5)).acerc;
    let t = arm_result(&tmle, &Arm::Level(1.5)).acerc;
    assert!(a != t && (a - t).abs() < 0.05, "{a} vs {t}");
    // The lower bin is positivity-hungry on 200 subjects ("always within the bin" over ten
    // intervals): the targeted estimate is a plug-in and stays a risk, while the one-step
    // estimate is unbounded and its influence curve says so.
    let a = arm_result(&aipw, &Arm::Level(1.0));
    let t = arm_result(&tmle, &Arm::Level(1.0));
    assert!(
        (0.0..=1.0).contains(&t.acerc),
        "TMLE at the lower bin: {}",
        t.acerc
    );
    let a_se = a.influence_curve.as_ref().unwrap().standard_error;
    let t_se = t.influence_curve.as_ref().unwrap().standard_error;
    assert!(
        a_se > t_se,
        "AIPW se {a_se} vs TMLE se {t_se} at the lower bin"
    );
}

#[test]
fn a_shift_regime_with_cross_fitting_is_keyed_and_tracks_its_truth() {
    let (_, report) = doubly_robust("followups.tmle_shift.request.json");
    let grid = &report.grids[0];
    let dr = grid.doubly_robust.as_ref().unwrap();
    assert_eq!(dr.cross_fitting_folds, Some(2));
    assert!(dr.truncations.requested > 0);
    let truth = truth_of("followups_dr.truth.json");
    for id in ["up", "down"] {
        let c = arm_result(&report, &Arm::Regime(id.into()));
        let exact = truth_at_horizon(&truth, id);
        let se = c.influence_curve.as_ref().unwrap().standard_error;
        assert!(
            (c.acerc - exact).abs() < FIXTURE_TOLERANCE.max(3.0 * se),
            "{id}: {} vs {exact} (se {se})",
            c.acerc
        );
    }
    let up = arm_result(&report, &Arm::Regime("up".into())).acerc;
    let down = arm_result(&report, &Arm::Regime("down".into())).acerc;
    assert!(up > down, "more exposure, more risk: {up} vs {down}");
    assert_eq!(grid.contrasts[0].from, Arm::Regime("down".into()));
    assert!(grid.contrasts[0].influence_curve.is_some());
}

#[test]
fn a_constant_level_under_a_doubly_robust_estimator_is_refused_by_name() {
    let mut request = request("followups.tmle_shift.request.json");
    request.estimand.interventions.levels = vec![1.0];
    let error = request.validate().unwrap_err().to_string();
    assert!(error.contains("irregular estimand"), "{error}");
}

struct Joint {
    study: support::Study,
    intervention: mantra_model::ModelPackage,
}

/// The joint fixture's fit takes most of a minute in a debug build: the tests share one.
static JOINT: LazyLock<Joint> = LazyLock::new(|| {
    let study = support::study_with("joint", "joint.events.json", "joint.request.json");
    let intervention = joint_intervention(|_| {});
    Joint {
        study,
        intervention,
    }
});

fn joint() -> &'static Joint {
    &JOINT
}

/// The committed intervention package, edited.
fn joint_intervention(f: impl FnOnce(&mut Value)) -> mantra_model::ModelPackage {
    let mut document = truth_of("joint.intervention.model.json");
    f(&mut document);
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
}

/// The joint route on two levels and a grid of two intervals, short enough for every commit: the
/// horizon's risk does not depend on where the grid is cut and rises with exposure, and a package
/// the route cannot use fails by name.
#[test]
fn the_joint_route_reads_one_cumulative_hazard_wherever_the_grid_is_cut() {
    let joint = joint();
    let small = |boundaries: Value| -> CausalErRequest {
        let mut request = serde_json::to_value(&joint.study.request).unwrap();
        request["estimand"]["grids"][0]["boundaries"] = boundaries;
        request["estimand"]["interventions"]["levels"] = serde_json::json!([1.0, 2.0]);
        request["numerics"]["draws_per_subject"] = serde_json::json!(2);
        request["outputs"] = serde_json::json!({"person_interval_rows": true});
        serde_json::from_value(request).unwrap()
    };
    let halves = small(serde_json::json!([0.0, 5.0, 10.0]));
    let report = same_at_every_thread_count(|p| joint.inputs(p), &halves);
    assert_eq!(report.estimator, "JointModelGFormula");
    assert_eq!(
        report.identifying_functional.name,
        mantra_causal_er::JOINT_FUNCTIONAL_NAME
    );
    assert!(report.provenance.intervention_model_hash.is_some());
    assert!(report
        .continuous_time
        .as_ref()
        .expect("the continuous-time statement")
        .hazard
        .contains("along the solve"));
    let grid = &report.grids[0];
    assert!(
        grid.nuisance_fits.is_empty(),
        "no discrete-time model is fit"
    );
    assert!(grid.rows.as_ref().is_some_and(|rows| !rows.is_empty()));
    assert_eq!(grid.curve.len(), 2);
    let truth = truth_of("joint.truth.json");
    for arm in &grid.curve {
        let risk = &arm.cumulative_risk;
        assert_eq!(risk.len(), 2);
        assert!(
            0.0 < risk[0] && risk[0] < risk[1] && risk[1] < 1.0,
            "{risk:?}"
        );
        let level = arm.level.unwrap();
        let exact = truth["cumulative_risk"][format!("{level:?}")]
            .as_array()
            .unwrap()
            .last()
            .unwrap()
            .as_f64()
            .unwrap();
        assert!(
            (risk[1] - exact).abs() < FIXTURE_TOLERANCE,
            "e={level}: {} vs {exact}",
            risk[1]
        );
    }
    let low = grid.curve[0].cumulative_risk[1];
    let high = grid.curve[1].cumulative_risk[1];
    assert!(high > low, "the risk rises with exposure: {low}, {high}");
    assert_eq!(grid.contrasts.len(), 1);
    assert!((grid.contrasts[0].risk_difference - (high - low)).abs() < 1e-12);
    // One interval over the same horizon, on the same draws (the grid's id keys them): the same
    // cumulative hazard, so the same risk to the solver's tolerance. A risk formed from the last
    // interval alone would be the smaller by the first half's share.
    let whole = run(&joint.inputs(&ONE), &small(serde_json::json!([0.0, 10.0]))).unwrap();
    for (arm, cut) in whole.grids[0].curve.iter().zip(&grid.curve) {
        let uncut = arm.cumulative_risk[0];
        assert!(
            (uncut - cut.cumulative_risk[1]).abs() < 1e-4,
            "{uncut} vs {:?}",
            cut.cumulative_risk
        );
    }

    // An intervention package the fit cannot fill is refused before any draw.
    let unfilled = joint_intervention(|document| {
        document["scientific_model"]["parameters"]
            .as_array_mut()
            .unwrap()
            .push(
                serde_json::json!({"id": "EXTRA", "value": 1.0, "unit": {"symbol": "1"},
                "domain": "positive", "role": "structural"}),
            );
    });
    let error = run(
        &Inputs {
            intervention_model: Some(&unfilled),
            ..joint.study.inputs(&ONE)
        },
        &halves,
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("could not write the fitted joint model's estimates"),
        "{error}"
    );

    // A hazard that is not one: every subject fails by name and none is given a risk.
    let negative = joint_intervention(|document| {
        let model = &mut document["scientific_model"];
        let output = model["endpoints"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["id"] == "EVT")
            .unwrap()["prediction"]["output"]["id"]
            .clone();
        for declared in model["interface"]["outputs"].as_array_mut().unwrap() {
            if declared["id"] == output {
                declared["expression"] =
                    serde_json::json!({"op": "negate", "arg": declared["expression"]});
            }
        }
    });
    let error = run(
        &Inputs {
            intervention_model: Some(&negative),
            ..joint.study.inputs(&ONE)
        },
        &halves,
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("no subject of grid 'unit' could be simulated under the joint route"),
        "{error}"
    );
    assert!(error.contains("60 of 60 failed"), "{error}");
}

impl Joint {
    fn inputs<'a>(&'a self, policy: &'a RuntimePolicy) -> Inputs<'a> {
        Inputs {
            intervention_model: Some(&self.intervention),
            ..self.study.inputs(policy)
        }
    }
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn the_joint_route_integrates_the_hazard_along_the_solve_over_the_fitted_latent() {
    let joint = joint();
    let report = same_at_every_thread_count(|p| joint.inputs(p), &joint.study.request);
    assert_eq!(report.estimator, "JointModelGFormula");
    assert_eq!(
        report.identifying_functional.name,
        mantra_causal_er::JOINT_FUNCTIONAL_NAME
    );
    let statement = report
        .continuous_time
        .as_ref()
        .expect("the continuous-time statement");
    assert!(statement.hazard.contains("along the solve"));
    assert!(report.provenance.intervention_model_hash.is_some());
    let grid = &report.grids[0];
    assert!(
        grid.nuisance_fits.is_empty(),
        "no discrete-time nuisance model is fit"
    );
    let truth: Value =
        serde_json::from_slice(&std::fs::read(support::fixture("joint.truth.json")).unwrap())
            .unwrap();
    let mut last = 0.0;
    for c in &grid.curve {
        let level = c.level.unwrap();
        assert!(c.acerc > last, "the curve rises with exposure");
        last = c.acerc;
        let exact = truth["cumulative_risk"][format!("{level:?}")]
            .as_array()
            .unwrap()
            .last()
            .unwrap()
            .as_f64()
            .unwrap();
        assert!(
            (c.acerc - exact).abs() < FIXTURE_TOLERANCE,
            "e={level}: {} vs {exact}",
            c.acerc
        );
    }
    // The grid only chooses where the risk is read: a coarser grid reports the same horizon.
    assert!(
        report.grid_sensitivity.is_empty()
            || report
                .grid_sensitivity
                .iter()
                .all(|g| g.acerc_shift.iter().all(|(_, s)| s.abs() < 1e-9))
    );
}

#[test]
fn the_joint_route_refuses_what_it_does_not_take_by_name() {
    let joint = joint();
    let policy = RuntimePolicy::default();
    // No intervention package.
    let error = run(&joint.study.inputs(&policy), &joint.study.request)
        .unwrap_err()
        .to_string();
    assert!(error.contains("intervention"), "{error}");
    // An event endpoint that is not a hazard.
    let mut request = joint.study.request.clone();
    request.joint_model.as_mut().unwrap().event_endpoint = mantra_model::SemanticId("BIO".into());
    let error = run(&joint.inputs(&policy), &request)
        .unwrap_err()
        .to_string();
    assert!(error.contains("not a time_to_event endpoint"), "{error}");
    // An event process of its own (issue #401): its risk is another estimand.
    let mut package = serde_json::to_value(&joint.intervention).unwrap();
    let event = &joint
        .study
        .request
        .joint_model
        .as_ref()
        .unwrap()
        .event_endpoint;
    for endpoint in package["scientific_model"]["endpoints"]
        .as_array_mut()
        .unwrap()
    {
        if endpoint["id"] == event.0.as_str() {
            endpoint["likelihood"]["process"] =
                serde_json::json!({"kind": "recurrent", "clock": "total"});
        }
    }
    let recurrent = serde_json::from_value(package).unwrap();
    let error = run(
        &Inputs {
            intervention_model: Some(&recurrent),
            ..joint.study.inputs(&policy)
        },
        &joint.study.request,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("declares an event process"), "{error}");
}

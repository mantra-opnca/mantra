//! Surface exploration (issue #65) on a model with an occasion-level random effect. The data are
//! simulated here from the IV-bolus closed form with a known clearance, independently of the
//! engine, so a recovered location is evidence about the route and not about the objective's own
//! arithmetic. Each test fails under a plausible wrong implementation: a dispatch that falls back to
//! the subject-level evaluator, a profile that ignores the occasion covariance, or a chart reported
//! in the wrong units.

use mantra_data::compile_event_document;
use mantra_explore::*;
use mantra_model::{load_model_package, RuntimePolicy};
use mantra_types::math;
use serde_json::json;

const TRUE_CL: f64 = 5.6;
const TRUE_V: f64 = 44.0;
const SUBJECTS: usize = 40;

fn lineage() -> Lineage {
    Lineage {
        model_sha256: "m".into(),
        events_sha256: "e".into(),
        request_sha256: "r".into(),
        runtime_policy_sha256: "p".into(),
        engine_version: "test".into(),
    }
}

struct Lcg(u64);

impl Lcg {
    fn uniform(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        let (a, b) = (self.uniform(), self.uniform());
        (-2.0 * math::ln(a)).sqrt() * math::cos(2.0 * std::f64::consts::PI * b)
    }
}

/// Subjects dosed at 0, 12 and 24 h (three occasions), each read twice per occasion, from a
/// piecewise-constant-clearance one-compartment decay that carries the amount across each dose.
fn events() -> serde_json::Value {
    let mut rng = Lcg(20260930);
    let mut records = Vec::new();
    let mut row = 0usize;
    for s in 0..SUBJECTS {
        let id = format!("s{s:02}");
        let eta_v = 0.03_f64.sqrt() * rng.normal();
        let v = TRUE_V * math::exp(eta_v);
        let mut amount = 0.0;
        for occasion in 0..3 {
            let kappa = 0.035_f64.sqrt() * rng.normal();
            let k = TRUE_CL * math::exp(kappa) / v;
            let t0 = 12.0 * occasion as f64;
            amount += 100.0;
            records.push(
                json!({"subject": id, "time": t0, "order": 0, "source_row": row,
                "kind": "dose", "administration": "iv", "amount": 100.0}),
            );
            row += 1;
            let mut previous = 0.0;
            for dt in [2.0, 8.0] {
                let concentration = amount * math::exp(-k * (dt - previous)) / v;
                amount *= math::exp(-k * (dt - previous));
                previous = dt;
                records.push(
                    json!({"subject": id, "time": t0 + dt, "order": 0, "source_row": row,
                    "kind": "observation", "value": concentration + 0.25 * rng.normal()}),
                );
                row += 1;
            }
            amount *= math::exp(-k * (12.0 - previous));
        }
    }
    json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": records,
    })
}

fn explore(request: serde_json::Value) -> Result<Exploration, String> {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../");
    let package = load_model_package(
        &std::fs::read(format!(
            "{root}validation/iov_lumped_eta/fixtures/initial_occasion.model.json"
        ))
        .unwrap(),
    )
    .unwrap()
    .package;
    let plan = package.compile().unwrap();
    let document = mantra_data::load_event_document(&serde_json::to_vec(&events()).unwrap())
        .unwrap()
        .document;
    let population = compile_event_document(&document).unwrap();
    let request: ExplorationRequest = serde_json::from_value(request).unwrap();
    run_exploration(
        &plan,
        &population,
        &request,
        &RuntimePolicy::default(),
        lineage(),
    )
}

fn request(nuisance: serde_json::Value, points: usize) -> serde_json::Value {
    json!({
        "schema_version": "mantra.surface-exploration-request/v1alpha2",
        "anchor": {"kind": "model"},
        // The model's CL is 4.3; the data were generated at 5.6, so the minimum is off the anchor.
        "axes": [{"target": {"kind": "parameter", "id": "CL"}, "range": {"kind": "chart_offset_from_anchor",
                                                  "min": -0.4, "max": 0.6}}],
        "nuisance_treatment": nuisance,
        "evaluands": [{"id": "population_nll", "kind": "laplace_continuous_observed_nll"}],
        "design": {"kind": "tensor_grid", "points_per_axis": points},
        "summaries": [],
    })
}

fn values(exploration: &Exploration) -> Vec<(f64, f64)> {
    exploration
        .points
        .iter()
        .map(|p| (p.axis_values[0], p.value.expect("every point evaluates")))
        .collect()
}

/// The report names the structure's own chart for each coordinate: a coordinate called `CL` is a
/// log-positive chart value, so the scanned range is in log units, and the occasion and residual
/// coordinates are present rather than dropped.
#[test]
fn occasion_model_reports_its_own_coordinates_and_charts() {
    let exploration = explore(request(json!({"kind": "held_at_anchor"}), 3)).unwrap();
    let report = &exploration.report;
    assert!(report
        .coordinate_labels
        .contains(&"pi_variance[KAPPA_CL]".to_string()));
    let axis = &report.axes[0];
    assert_eq!(axis.chart, "log_positive");
    assert!((axis.anchor_value - math::ln(4.3_f64)).abs() < 1e-12);
    let pi = report
        .coordinate_labels
        .iter()
        .position(|l| l == "pi_variance[KAPPA_CL]")
        .unwrap();
    assert_eq!(report.axes.len(), 1);
    // A variance on its log-Cholesky chart: the anchor coordinate is ln(sd), not the variance.
    assert!((report.anchor.coordinates[pi] - math::ln(0.035_f64.sqrt())).abs() < 1e-12);
    assert!((report.anchor.natural_values[pi] - 0.035).abs() < 1e-12);
    assert!(report.random_effect_treatment.contains("occasion kappa"));
    assert_eq!(report.denominators.failed, 0);
}

/// The held-at-anchor slice is the occasion-aware Laplace objective: it is not the subject-level
/// one (which would not see the occasion variance and rejects the model), and it is smooth with an
/// interior minimum near the clearance the data were generated at, not at the anchor.
#[test]
fn held_slice_has_its_minimum_near_the_generating_clearance() {
    let exploration = explore(request(json!({"kind": "held_at_anchor"}), 41)).unwrap();
    let grid = values(&exploration);
    let (best, _) = grid
        .iter()
        .copied()
        .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
        .unwrap();
    assert!(
        (best - math::ln(TRUE_CL)).abs() < 0.12,
        "slice minimum at log CL {best}, generating {}",
        math::ln(TRUE_CL)
    );
    assert!(grid[0].1 > grid.iter().map(|g| g.1).fold(f64::INFINITY, f64::min) + 1.0);
}

/// A profile moves every nuisance coordinate, the occasion covariance included, so it can only
/// lower the objective at each scanned value; it is also lower than the held slice somewhere by more
/// than rounding, which a profile that did not reach the occasion coordinates could not achieve.
#[test]
fn profile_over_occasion_nuisances_is_below_the_held_slice() {
    let held = values(&explore(request(json!({"kind": "held_at_anchor"}), 9)).unwrap());
    let profiled = explore(request(json!({"kind": "profiled"}), 9)).unwrap();
    let profile = values(&profiled);
    for ((_, held_value), (_, profile_value)) in held.iter().zip(&profile) {
        assert!(
            *profile_value <= held_value + 1e-6,
            "profile {profile_value} above held {held_value}"
        );
    }
    let gain = held
        .iter()
        .zip(&profile)
        .map(|(h, p)| h.1 - p.1)
        .fold(0.0_f64, f64::max);
    assert!(gain > 1.0, "profiling gained only {gain}");
    // The nuisance optimum moves the occasion variance off its anchor at some scanned value.
    let pi = profiled
        .report
        .coordinate_labels
        .iter()
        .position(|l| l == "pi_variance[KAPPA_CL]")
        .unwrap();
    let anchor_pi = profiled.report.anchor.coordinates[pi];
    assert!(profiled
        .points
        .iter()
        .any(|p| (p.coordinates.as_ref().unwrap()[pi] - anchor_pi).abs() > 1e-3));
}

/// The adjoint chart gradient exists only for the subject-level structure, so a structured model
/// reports `gradient_activity` as unavailable instead of computing something else.
#[test]
fn gradient_activity_is_rejected_for_an_occasion_model() {
    let mut r = request(json!({"kind": "held_at_anchor"}), 3);
    r["summaries"] = json!([{"kind": "gradient_activity", "evaluand": "population_nll"}]);
    let error = explore(r).expect_err("gradient activity must be rejected");
    assert!(error.contains("gradient"), "unexpected error: {error}");
}

/// The structure's own expected block-product metric reaches the spectral functionals; the
/// observed-Hessian metric exists only for the subject-level structure and is rejected by name.
#[test]
fn metric_functionals_use_the_structured_block_product() {
    let mut r = request(json!({"kind": "held_at_anchor"}), 3);
    r["evaluands"] = json!([{"id": "m", "kind": "metric_log_determinant",
                              "metric": "expected_block_product"}]);
    let exploration = explore(r).unwrap();
    assert!(exploration.points.iter().all(|p| p.value.is_some()));
    let mut r = request(json!({"kind": "held_at_anchor"}), 3);
    r["evaluands"] = json!([{"id": "m", "kind": "metric_log_determinant",
                              "metric": "observed_laplace_hessian"}]);
    let error = explore(r).expect_err("observed Hessian must be rejected");
    assert!(error.contains("observed Laplace Hessian"), "{error}");
}

/// A derived-metric evaluand on an occasion model is evaluated on the occasion field's plan at each
/// point (issue #512): every random effect at zero, the first dose alone falls through the
/// threshold at `ln(D / (V c)) V / CL`, with CL the point's own.
#[test]
fn a_derived_metric_on_an_occasion_model_is_the_closed_form_at_every_point() {
    let (volume, threshold) = (44.0, 1.2);
    let mut r = request(json!({"kind": "held_at_anchor"}), 3);
    r["evaluands"] = json!([{"id": "falls", "kind": "derived_metric", "derived_metric": {
        "request": {
            "schema_version": "mantra.derived-metric-request/v1alpha1",
            "target": {"endpoint": "DV"},
            "trajectory": {"kind": "continuous_prediction",
                           "window": {"start": 0.0, "end": 11.0}, "event_side": "after"},
            "metrics": [{"id": "falls", "kind": "first_crossing", "threshold": threshold,
                         "direction": "falling"}],
            "population": {"kind": "typical"}},
        "metric": "falls", "subject": "s00", "quantity": "time"}}]);
    let exploration = explore(r).unwrap();
    assert_eq!(exploration.report.denominators.requested, 3);
    assert_eq!(exploration.report.denominators.failed, 0);
    assert!(exploration
        .report
        .random_effect_treatment
        .ends_with("none: eta fixed at exactly zero for every point (typical realisation)"));
    for (point, offset) in exploration.points.iter().zip([-0.4, 0.1, 0.6]) {
        let clearance = 4.3 * math::exp(offset);
        let exact = math::ln(100.0 / (volume * threshold)) * volume / clearance;
        let found = point.value.expect("every point evaluates");
        assert!((found - exact).abs() < 1e-6, "{found} {exact}");
    }
}

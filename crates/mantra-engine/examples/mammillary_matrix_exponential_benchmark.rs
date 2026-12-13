//! Issue #92: what the matrix-exponential backend of `mammillary_linear` costs, by disposition
//! dimension, beside the analytical backend on the models both execute.
//!
//! One subject (an IV bolus, an overlapping infusion and twenty reads over 48 h) per model;
//! `peripherals` from one to eleven (two to twelve disposition compartments). Every peripheral
//! shares one clearance and one volume scaled by fixed constants, so the derivative carrier has the
//! same width at every dimension (`CL`, `V`, `Q`, `VP` and two random effects) and the timings
//! measure how the propagation grows with the dimension alone. Each evaluation is timed at the
//! value, first order, joint second order and joint fourth order: the median of five repeats of
//! as many evaluations as fill 0.2 s. The largest live heap above the start of one evaluation is
//! its peak memory. The log-log slope of time against dimension, fitted over the
//! matrix-exponential rows at 5, 8 and 12 compartments, is what
//! `validation/scripts/mammillary_matrix_exponential_evidence.py` holds below `3.5`: a dense
//! `n^3` exponential per segment, not something worse.
//!
//! On demand (`just mammillary-matrix-exponential-benchmark`); the report is stamped with the
//! revision it ran at.

use mantra_types::math;
#[path = "../../support/evidence_provenance.rs"]
mod evidence_provenance;

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use mantra_data::{compile_events, DoseAdministration, EventKind, EventRecord, SubjectEvents};
use mantra_engine::{
    simulate_subject, simulate_subject_with_joint_higher_order_sensitivities,
    simulate_subject_with_joint_second_order_sensitivities, simulate_subject_with_sensitivities,
};
use mantra_model::{
    load_model_package, CompiledMammillaryBackend, ExecutableModelPlan, GenericOdeSolverPolicy,
    GradingPolicy,
};
use mantra_types::SubjectId;
use serde_json::{json, Value};

struct PeakAllocator;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for PeakAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let live = LIVE.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
        PEAK.fetch_max(live, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: PeakAllocator = PeakAllocator;

/// The largest live heap above its start while `body` ran.
fn peak_bytes<R>(body: impl FnOnce() -> R) -> (R, usize) {
    let start = LIVE.load(Ordering::Relaxed);
    PEAK.store(start, Ordering::Relaxed);
    let out = body();
    (out, PEAK.load(Ordering::Relaxed).saturating_sub(start))
}

fn model(peripherals: usize) -> ExecutableModelPlan {
    let mut individuals = vec![
        json!({"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
            {"op": "fixed", "id": "CL"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]}}),
        json!({"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "multiply", "args": [
            {"op": "fixed", "id": "V"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_V"}}]}}),
    ];
    let mut component_peripherals = Vec::new();
    for j in 0..peripherals {
        // Exchange clearances and volumes spread over two decades, so the spectrum is distinct.
        let (q_scale, v_scale) = (0.5 + 0.37 * j as f64, 1.0 + 1.9 * j as f64);
        individuals.push(json!({"id": format!("Q{j}_i"), "unit": {"symbol": "L/h"},
            "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "Q"},
                {"op": "constant", "value": q_scale}]}}));
        individuals.push(json!({"id": format!("VP{j}_i"), "unit": {"symbol": "L"},
            "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "VP"},
                {"op": "constant", "value": v_scale}]}}));
        component_peripherals
            .push(json!({"clearance": format!("Q{j}_i"), "volume": format!("VP{j}_i")}));
    }
    let parameter = |id: &str, value: f64, unit: &str| {
        json!({"id": id, "value": value, "unit": {"symbol": unit}, "domain": "positive",
               "role": "structural"})
    };
    let document = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": format!("mammillary-benchmark-{peripherals}"),
            "parameters": [parameter("CL", 2.0, "L/h"), parameter("V", 12.0, "L"),
                parameter("Q", 1.5, "L/h"), parameter("VP", 8.0, "L"),
                {"id": "SIGMA_ADD", "value": 0.05, "unit": {"symbol": "mg/L"},
                 "domain": "nonnegative", "role": "residual"}],
            "random_effects": [{"id": "IIV", "effects": ["ETA_CL", "ETA_V"],
                                "covariance": [[0.09, 0.0], [0.0, 0.04]]}],
            "individual_parameters": individuals,
            "components": [{"kind": "mammillary_linear", "id": "PK",
                "dosing": {"mode": "routes", "iv": {}},
                "central_clearance": "CL_i", "central_volume": "V_i",
                "peripherals": component_peripherals}],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration",
                "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    });
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn subject() -> SubjectEvents {
    let record = |row: usize, time: f64, order: i32, event: EventKind| EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId("s1".into()),
        time,
        order: Some(order),
        source_row: row,
        event,
    };
    let dose = |amount: f64, duration: Option<f64>| EventKind::Dose {
        administration: DoseAdministration::Iv,
        amount: Some(amount),
        rate: None,
        duration,
        lag: None,
        bioavailability: None,
        tags: Default::default(),
    };
    let mut records = vec![
        record(0, 0.0, 0, dose(100.0, None)),
        record(1, 6.0, 0, dose(50.0, Some(4.0))),
    ];
    for i in 0..20 {
        let time = 0.25 + 2.4 * i as f64;
        records.push(record(
            2 + i,
            time,
            1,
            EventKind::Observation { value: 1.0 },
        ));
    }
    records.sort_by(|a, b| a.time.total_cmp(&b.time));
    compile_events(&records).unwrap().subjects.remove(0)
}

/// One timed evaluation of a plan on the benchmark subject.
type Evaluation<'a> = dyn Fn(&ExecutableModelPlan) + 'a;

/// Median seconds of one evaluation, over five repeats of as many as fill 0.2 s.
fn time(evaluate: &dyn Fn()) -> f64 {
    let start = Instant::now();
    evaluate();
    let once = start.elapsed().as_secs_f64().max(1e-7);
    let count = ((0.2 / once).ceil() as usize).clamp(1, 100_000);
    let mut medians: Vec<f64> = (0..5)
        .map(|_| {
            let start = Instant::now();
            for _ in 0..count {
                evaluate();
            }
            start.elapsed().as_secs_f64() / count as f64
        })
        .collect();
    medians.sort_by(f64::total_cmp);
    medians[2]
}

/// Least-squares slope of `ln y` against `ln x`.
fn log_log_slope(points: &[(f64, f64)]) -> f64 {
    let n = points.len() as f64;
    let (lx, ly): (Vec<f64>, Vec<f64>) = points
        .iter()
        .map(|(x, y)| (math::ln(*x), math::ln(*y)))
        .unzip();
    let (mx, my) = (lx.iter().sum::<f64>() / n, ly.iter().sum::<f64>() / n);
    let covariance: f64 = lx.iter().zip(&ly).map(|(x, y)| (x - mx) * (y - my)).sum();
    let variance: f64 = lx.iter().map(|x| (x - mx).powi(2)).sum();
    covariance / variance
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let output =
        root.join("validation/mammillary/reports/matrix_exponential_backend/benchmark.json");
    let mut report = json!({"issue": 92});
    evidence_provenance::stamp(&mut report, &root);
    let solver = GenericOdeSolverPolicy::default();
    let subject = subject();
    let eta = [0.05, -0.03];
    let orders: [(&str, &Evaluation); 4] = [
        ("value", &|plan| {
            black_box(simulate_subject(plan, &subject, &eta, solver).unwrap());
        }),
        ("first", &|plan| {
            black_box(simulate_subject_with_sensitivities(plan, &subject, &eta, solver).unwrap());
        }),
        ("joint_second", &|plan| {
            black_box(
                simulate_subject_with_joint_second_order_sensitivities(
                    plan, &subject, &eta, solver,
                )
                .unwrap(),
            );
        }),
        ("joint_fourth", &|plan| {
            black_box(
                simulate_subject_with_joint_higher_order_sensitivities(
                    plan,
                    &subject,
                    &eta,
                    GradingPolicy::Dense,
                    solver,
                )
                .unwrap(),
            );
        }),
    ];
    let mut rows = Vec::new();
    let mut slopes = serde_json::Map::new();
    for (order, evaluate) in orders {
        let mut exponential_points = Vec::new();
        for peripherals in [1, 2, 3, 4, 7, 11] {
            let compiled = model(peripherals);
            let mut backends = vec![(
                "matrix exponential",
                compiled.with_mammillary_backend(CompiledMammillaryBackend::MatrixExponential)?,
            )];
            if peripherals <= 3 {
                backends.push(("analytical", compiled));
            }
            for (backend, plan) in backends {
                let seconds = time(&|| evaluate(&plan));
                let ((), bytes) = peak_bytes(|| evaluate(&plan));
                let dimension = peripherals + 1;
                if backend == "matrix exponential" && peripherals >= 4 {
                    exponential_points.push((dimension as f64, seconds));
                }
                println!("{order:>13} {backend:>18} n={dimension:>2}: {seconds:.3e} s, {bytes} B");
                rows.push(
                    json!({"order": order, "backend": backend, "peripherals": peripherals,
                    "dimension": dimension, "median_seconds": seconds, "peak_bytes": bytes}),
                );
            }
        }
        slopes.insert(order.into(), json!(log_log_slope(&exponential_points)));
    }
    report["description"] = json!(
        "Per-subject evaluation cost of mammillary_linear by disposition dimension: the \
matrix-exponential backend at every dimension and the analytical backend where it executes."
    );
    report["subject"] = json!({"doses": 2, "reads": 20, "horizon_hours": 48.0});
    report["rows"] = json!(rows);
    report["matrix_exponential_log_log_slope"] = Value::Object(slopes);
    report["slope_dimensions"] = json!([5, 8, 12]);
    std::fs::create_dir_all(output.parent().unwrap())?;
    std::fs::write(&output, serde_json::to_string_pretty(&report)? + "\n")?;
    println!("wrote {}", output.display());
    Ok(())
}

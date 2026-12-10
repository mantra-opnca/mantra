//! Issue #387: evidence for a `time_to_event` endpoint whose hazard is driven by the trajectory.
//!
//! Writes `validation/tte/reports/trajectory_hazard.json`:
//!
//! - **Draws.** One replicate of 2,000 subjects simulated through the production simulator: per
//!   subject its random effect, the uniform the simulator drew on its keyed stream, and the event or
//!   censoring time it placed. `validation/scripts/render_tte_trajectory.py` solves each subject's
//!   event time again from the uniform (quadrature of the hazard and a bracketing root, in SciPy),
//!   and compares the Kaplan-Meier estimate of the draws with the marginal survival it integrates
//!   over the random effect.
//! - **Recovery.** Five data sets of 300 subjects fitted with the default `Rtr` from a start moved
//!   off the truth, and the same data fitted with the hazard held constant (the control).
#[path = "../tests/support/trajectory_hazard.rs"]
mod trajectory_hazard;

use mantra_engine::{KeyedRng, PredictionRecordState};
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_model::RuntimePolicy;
use serde_json::{json, Map, Value};
use trajectory_hazard::*;

const DRAW_SUBJECTS: usize = 2_000;
const DRAW_SEED: u64 = 20261210;
const RECOVERY_SUBJECTS: usize = 300;
const RECOVERY_SEEDS: [u64; 5] = [1, 2, 3, 4, 5];

fn by_parameter(value: impl Fn(&str) -> f64) -> Value {
    Value::Object(
        TRUTH
            .iter()
            .map(|(id, _)| (id.to_string(), json!(value(id))))
            .collect::<Map<_, _>>(),
    )
}

fn draws() -> Value {
    let truth = plan(true);
    let mut subjects = Vec::new();
    for record in simulated_records(&truth, DRAW_SUBJECTS, DRAW_SEED)
        .iter()
        .filter(|r| r.endpoint.as_ref().is_some_and(|e| e.0 == "EVENT"))
    {
        let uniform = KeyedRng::new(DRAW_SEED, None, 0, &record.subject.0, "time_to_event/EVENT")
            .sample_uniform();
        let event = match record.record_state {
            PredictionRecordState::Observed => true,
            PredictionRecordState::Censored => false,
            other => panic!("subject {}: state {other:?}", record.subject.0),
        };
        subjects.push(json!({
            "subject": record.subject.0,
            "eta": record.eta[0],
            "uniform": uniform,
            "time": record.time,
            "event": event,
        }));
    }
    json!({"seed": DRAW_SEED, "subjects": subjects})
}

fn recovery() -> Value {
    let truth = plan(true);
    let start = perturbed(&truth);
    let config = FitConfig {
        max_iterations: 80,
        ..FitConfig::default()
    };
    let policy = RuntimePolicy::default();
    let mut fits = Vec::new();
    for seed in RECOVERY_SEEDS {
        let population = simulated(&truth, RECOVERY_SUBJECTS, seed);
        let events = population
            .subjects
            .iter()
            .flat_map(|s| &s.events)
            .filter(|r| {
                r.endpoint.as_ref().is_some_and(|e| e.0 == "EVENT")
                    && matches!(r.event, mantra_data::EventKind::Observation { .. })
            })
            .count();
        let fit =
            fit_with_optimizer(OptimizerKind::Rtr, &start, &population, &policy, &config).unwrap();
        let at_truth = mantra_engine::evaluate_population(&truth, &population, &policy)
            .unwrap()
            .objective_value()
            .unwrap();
        let control = fit_with_optimizer(
            OptimizerKind::Rtr,
            &perturbed(&plan(false)),
            &population,
            &policy,
            &config,
        )
        .unwrap();
        fits.push(json!({
            "seed": seed,
            "events": events,
            "converged": fit.converged,
            "metric_is_monte_carlo_score": fit.metric.contains("Monte Carlo score outer product"),
            "objective": fit.objective,
            "objective_at_truth": at_truth,
            "estimates": by_parameter(|id| estimate(&fit.model, id)),
            "control_converged": control.converged,
            "control_objective": control.objective,
        }));
    }
    json!({
        "subjects": RECOVERY_SUBJECTS,
        "optimizer": "rtr",
        "start": by_parameter(|id| estimate(&start.model, id)),
        "fits": fits,
    })
}

fn main() {
    let report = json!({
        "schema": "mantra.validation.tte-trajectory/v1",
        "issue": 387,
        "model": {
            "dose": DOSE,
            "follow_up": FOLLOW_UP,
            "omega": OMEGA,
            "truth": by_parameter(|id| TRUTH.iter().find(|(p, _)| *p == id).unwrap().1),
            "hazard": "H0 + B A(t), A(t) = dose exp(-K exp(eta) t)",
        },
        "draws": draws(),
        "recovery": recovery(),
    });
    let path = std::path::Path::new("validation/tte/reports/trajectory_hazard.json");
    std::fs::write(path, serde_json::to_string_pretty(&report).unwrap() + "\n").unwrap();
    println!("wrote {}", path.display());
}

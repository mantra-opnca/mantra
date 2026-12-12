//! Issue #386: evidence for one hidden chain shared by FEV1 and a patient-reported outcome, with
//! their correlation within each state.
//!
//! Writes `validation/hidden_markov_likelihoods/reports/shared_chain.json`:
//!
//! - **Values.** For twelve subjects of one simulated data set, at a fixed random-effect vector each,
//!   the production observation NLL with the subject's visits (some FEV1 and some PRO records made
//!   missing, so a visit may hold one member). `validation/scripts/render_hidden_markov_shared_chain.py`
//!   recomputes each by a forward recursion of its own, with SciPy's bivariate normal density for a
//!   visit holding both members.
//! - **Recovery.** Data sets of 120 subjects (half treated, both outcomes every week) fitted with the
//!   default `Rtr` on `LaplaceContinuous` from a start with no treatment effect, no correlation and
//!   every other coordinate moved off; the same data fitted with independent emissions (the
//!   control).
//!
//! `cargo run --release -p mantra-fit --example hidden_markov_shared_chain_evidence [seeds] [report]`.
//! `seeds` is a count `n` (data sets 1 to `n`) or a comma-separated list (`2,4`, or `2,` for one); `report` is
//! where the report is written, by default the study's own. A probe of the data sets that have
//! stalled writes to a scratch path, never over the study's report.
#[path = "../tests/support/shared_chain.rs"]
mod shared_chain;

use mantra_data::{EventKind, SegmentedPopulation};
use mantra_engine::{
    evaluate_population_with_approximation, observation_nll_for_plan, simulate_subject,
};
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_model::{
    ExecutableModelPlan, GenericOdeSolverPolicy, MarginalApproximation, RuntimePolicy,
};
use serde_json::{json, Map, Value};
use shared_chain::*;

const VALUE_SEED: u64 = 20261210;
const VALUE_SUBJECTS: usize = 12;
const RECOVERY_SUBJECTS: usize = 120;

fn by_parameter(value: impl Fn(&str) -> f64) -> Value {
    Value::Object(
        TRUTH
            .iter()
            .map(|(id, _)| (id.to_string(), json!(value(id))))
            .collect::<Map<_, _>>(),
    )
}

fn values() -> Value {
    let truth = plan(true);
    let population = simulated(&truth, VALUE_SUBJECTS, VALUE_SEED);
    let mut subjects = Vec::new();
    for (index, subject) in population.subjects.iter().enumerate() {
        // Every fifth PRO and every seventh FEV1 record missing, so some visits hold one member.
        let mut subject = subject.clone();
        for record in &mut subject.events {
            let week = record.time.round() as usize;
            let endpoint = record.endpoint.as_ref().map(|e| e.0.as_str());
            let missing = matches!(endpoint, Some("PRO")) && week.is_multiple_of(5)
                || matches!(endpoint, Some("FEV1")) && week.is_multiple_of(7);
            if missing && matches!(record.event, EventKind::Observation { .. }) {
                record.event = EventKind::MissingObservation;
            }
        }
        let plan = mantra_engine::covariates::bind_subject_covariates(&truth, &subject)
            .unwrap()
            .unwrap_or_else(|| truth.clone());
        let eta = [
            0.15 * mantra_types::math::sin(index as f64),
            0.3 * mantra_types::math::cos(1.0 + index as f64),
        ];
        let predictions =
            simulate_subject(&plan, &subject, &eta, GenericOdeSolverPolicy::default()).unwrap();
        let nll = observation_nll_for_plan(&predictions, &plan).unwrap();
        let records: Vec<Value> = subject
            .events
            .iter()
            .filter_map(|r| match r.event {
                EventKind::Observation { value } => {
                    Some(json!([r.time, r.endpoint.as_ref().unwrap().0, value]))
                }
                _ => None,
            })
            .collect();
        subjects.push(json!({
            "subject": subject.subject.0,
            "trt": if index >= VALUE_SUBJECTS / 2 { 1.0 } else { 0.0 },
            "eta": eta,
            "records": records,
            "nll": nll,
        }));
    }
    json!({"seed": VALUE_SEED, "subjects": subjects})
}

fn objective_at(plan: &ExecutableModelPlan, population: &SegmentedPopulation) -> f64 {
    evaluate_population_with_approximation(
        plan,
        population,
        &RuntimePolicy::default(),
        MarginalApproximation::LaplaceContinuous,
        None,
        None,
    )
    .unwrap()
    .objective_value()
    .unwrap()
}

fn last_rejection(fit: &mantra_fit::FitResult) -> Value {
    fit.iterations
        .iter()
        .rev()
        .find_map(|it| it.rejection_reason.as_ref())
        .map_or(Value::Null, |reason| json!(reason))
}

fn audit(fit: &mantra_fit::FitResult) -> Value {
    let audit = fit.conditional_hessian_audit.as_ref();
    json!({
        "flagged": audit.map_or(Vec::new(), |a| a.flagged.iter().map(|b| b.block.clone()).collect()),
        "start_dependent_modes": audit.map_or(Vec::new(), |a| {
            a.start_dependent_modes.iter().map(|m| json!(m)).collect()
        }),
        "boundary_diagnostics": fit.boundary_diagnostics,
    })
}

fn recovery(seeds: &[u64]) -> Value {
    let truth = plan(true);
    let policy = RuntimePolicy::default();
    let config = FitConfig {
        max_iterations: 120,
        ..FitConfig::default()
    };
    let start = perturbed(&truth);
    let control_start = perturbed(&plan(false));
    let mut fits = Vec::new();
    for &seed in seeds {
        let population = simulated(&truth, RECOVERY_SUBJECTS, seed);
        let exacerbation_visits = simulated_records(&truth, RECOVERY_SUBJECTS, seed)
            .iter()
            .filter(|r| {
                r.endpoint.as_ref().is_some_and(|e| e.0 == "FEV1")
                    && r.hidden_state
                        .as_ref()
                        .is_some_and(|s| s.0 == "exacerbation")
            })
            .count();
        let started = std::time::Instant::now();
        let fit =
            fit_with_optimizer(OptimizerKind::Rtr, &start, &population, &policy, &config).unwrap();
        let seconds = started.elapsed().as_secs_f64();
        let at_truth = objective_at(&truth, &population);
        let control = fit_with_optimizer(
            OptimizerKind::Rtr,
            &control_start,
            &population,
            &policy,
            &config,
        )
        .unwrap();
        eprintln!(
            "seed {seed}: converged {} in {} iterations ({seconds:.0} s), SLP {:.3} RHO_R {:.3} \
RHO_E {:.3}, objective {:.2} (truth {at_truth:.2}, control {:.2})",
            fit.converged,
            fit.iterations.len(),
            estimate(&fit.model, "SLP"),
            estimate(&fit.model, "RHO_R"),
            estimate(&fit.model, "RHO_E"),
            fit.objective,
            control.objective
        );
        fits.push(json!({
            "seed": seed,
            "exacerbation_visits": exacerbation_visits,
            "converged": fit.converged,
            "iterations": fit.iterations.len(),
            "seconds": seconds,
            "last_rejection": last_rejection(&fit),
            "metric": fit.metric,
            "objective": fit.objective,
            "objective_at_truth": at_truth,
            "estimates": by_parameter(|id| estimate(&fit.model, id)),
            "audit": audit(&fit),
            "control": {
                "converged": control.converged,
                "objective": control.objective,
            },
        }));
    }
    json!({
        "subjects": RECOVERY_SUBJECTS,
        "weeks": WEEKS,
        "objective_name": "LaplaceContinuous",
        "truth": by_parameter(value),
        "start": by_parameter(|id| estimate(&start.model, id)),
        "criteria": Value::Object(
            CRITERIA
                .iter()
                .map(|(id, tolerance)| (id.to_string(), json!(tolerance)))
                .collect::<Map<_, _>>(),
        ),
        "fits": fits,
    })
}

fn main() {
    let seeds: Vec<u64> = match std::env::args().nth(1) {
        Some(list) if list.contains(',') => list
            .split(',')
            .filter(|s| !s.is_empty())
            .map(|s| s.parse().unwrap())
            .collect(),
        Some(count) => (1..=count.parse::<u64>().unwrap()).collect(),
        None => (1..=5).collect(),
    };
    let path = std::env::args().nth(2).map(std::path::PathBuf::from);
    let report = json!({
        "schema": "mantra.validation.hidden-markov-shared-chain/v1",
        "issue": 386,
        "model": {
            "truth": by_parameter(value),
            "omega_fev1r": OMEGA_FEV1R,
            "omega_pror": OMEGA_PROR,
            "weeks": WEEKS,
            "fev1": "FEV1R exp(ETA_FEV1R), plus SHIFT_F in exacerbation, sd SIG_F",
            "pro": "PROR + ETA_PROR, plus SHIFT_P in exacerbation, sd SIG_P",
            "logit": "logit P(remission -> exacerbation) = TRE - SLP TRT",
        },
        "values": values(),
        "recovery": recovery(&seeds),
    });
    let path = path
        .unwrap_or_else(|| "validation/hidden_markov_likelihoods/reports/shared_chain.json".into());
    std::fs::write(&path, serde_json::to_string_pretty(&report).unwrap() + "\n").unwrap();
    println!("wrote {}", path.display());
}

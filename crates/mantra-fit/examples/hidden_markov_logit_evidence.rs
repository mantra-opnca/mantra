//! Issue #385: evidence for a hidden chain whose transition logit is an expression over a fixed
//! effect, a covariate and a random effect.
//!
//! Writes `validation/hidden_markov_likelihoods/reports/expression_logits.json`:
//!
//! - **Values.** For twelve subjects of one simulated data set, at a fixed random-effect vector each,
//!   the production observation NLL with the subject's counts, treatment and Rate trajectory inputs.
//!   `validation/scripts/render_hidden_markov_logits.py` recomputes each from the closed-form
//!   baseline and the hand-computed logit by a forward recursion of its own (NumPy).
//! - **Recovery.** Data sets of 200 subjects (half treated) fitted with the default `Rtr` ([`OPTIMIZER`]) on
//!   `AdaptiveGaussHermiteContinuous` with five nodes per dimension on the prior-floored grid
//!   anchor, from a start with no treatment
//!   effect and the intercept moved off; the same data fitted without the treatment term (the
//!   control). The first data set is also fitted on `LaplaceContinuous`, reported with its audit:
//!   on this chain the Laplace surface stops the optimizer short of convergence next to subjects
//!   whose conditional distribution of the logit effect is nearly singular or has two modes.
//!
//! `cargo run --release -p mantra-fit --example hidden_markov_logit_evidence [seeds] [report]`.
//! `seeds` is a count `n` (data sets 1 to `n`) or a comma-separated list (`2,4`, or `2,` for one); `report` is
//! where the report is written, by default the study's own. A probe of the data sets that have
//! stalled writes to a scratch path, never over the study's report.
#[path = "../tests/support/logit_chain.rs"]
mod logit_chain;

use logit_chain::*;
use mantra_data::SegmentedPopulation;
use mantra_engine::{
    evaluate_population_with_approximation, observation_nll_for_plan, simulate_subject,
};
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_model::{
    ExecutableModelPlan, GenericOdeSolverPolicy, MarginalApproximation, RuntimePolicy,
};
use serde_json::{json, Map, Value};
use std::num::NonZeroUsize;

const VALUE_SEED: u64 = 20261211;
const VALUE_SUBJECTS: usize = 12;
const RECOVERY_SUBJECTS: usize = 200;
const NODES: usize = 5;
/// The study's optimizer, for every fit here: recovery, control and the Laplace arm. With `Lbfgs`
/// and a budget of 400 the study converged on none of its five data sets (issue #404): each line
/// search accepted no step with the gradient norm just above the noise-floor bound, `0.04` to
/// `0.7`, on the four data sets `Rtr` converges on as well (`validation/multimodal_conditionals`,
/// "Other methods at the stalls").
const OPTIMIZER: OptimizerKind = OptimizerKind::Rtr;
const MAX_ITERATIONS: usize = 120;
/// The conditional-mode tolerance the study declares. At the default `1e-5` the modes bias the
/// objective along a step by more than the decrease the gradient predicts near the optimum, and two
/// of five fits stalled there with a gradient norm near `3e-3` (seed 3 converged in 12 iterations
/// at `1e-9`, to the same objective).
const ETA_TOLERANCE: f64 = 1e-9;
/// The grid anchor the study declares (issue #403, `docs/agq.md` "The grid anchor"). A subject's
/// conditional of the logit effect can sit at a fold, where the conditional-Hessian grid is spread
/// far wider than the prior and the objective has a near-cusp a fit can stall in; the floored grid
/// is the conditional-Hessian one wherever no prior-whitened eigenvalue is below one.
const ANCHOR: mantra_model::GridAnchor = mantra_model::GridAnchor::PriorFloored;

fn policy() -> RuntimePolicy {
    RuntimePolicy {
        eta_tolerance: ETA_TOLERANCE,
        ..RuntimePolicy::default()
    }
}

fn by_parameter(value: impl Fn(&str) -> f64) -> Value {
    Value::Object(
        TRUTH
            .iter()
            .map(|(id, _)| (id.to_string(), json!(value(id))))
            .collect::<Map<_, _>>(),
    )
}

fn values() -> Value {
    let truth = plan(true, true);
    let population = simulated(&truth, VALUE_SUBJECTS, VALUE_SEED);
    let mut subjects = Vec::new();
    for (index, subject) in population.subjects.iter().enumerate() {
        let plan = mantra_engine::covariates::bind_subject_covariates(&truth, subject)
            .unwrap()
            .unwrap_or_else(|| truth.clone());
        let eta = [
            0.3 * mantra_types::math::sin(index as f64),
            0.8 * mantra_types::math::cos(1.0 + index as f64),
        ];
        let predictions =
            simulate_subject(&plan, subject, &eta, GenericOdeSolverPolicy::default()).unwrap();
        let nll = observation_nll_for_plan(&predictions, &plan).unwrap();
        let counts: Vec<f64> = subject
            .events
            .iter()
            .filter_map(|r| match r.event {
                mantra_data::EventKind::Observation { value } => Some(value),
                _ => None,
            })
            .collect();
        subjects.push(json!({
            "subject": subject.subject.0,
            "trt": if index >= VALUE_SUBJECTS / 2 { 1.0 } else { 0.0 },
            "eta": eta,
            "counts": counts,
            "nll": nll,
        }));
    }
    json!({"seed": VALUE_SEED, "subjects": subjects})
}

/// Five-node adaptive Gauss-Hermite: the recovery fits' objective.
fn quadrature() -> MarginalApproximation {
    MarginalApproximation::AdaptiveGaussHermiteContinuous {
        nodes_per_dimension: NonZeroUsize::new(NODES).unwrap(),
        grid_factor: Default::default(),
        anchor: ANCHOR,
    }
}

fn objective_at(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    approximation: MarginalApproximation,
) -> f64 {
    evaluate_population_with_approximation(plan, population, &policy(), approximation, None, None)
        .unwrap()
        .objective_value()
        .unwrap()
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

/// The gradient norm of the fit's last trace entry: where it stopped.
fn final_gradient_norm(fit: &mantra_fit::FitResult) -> Value {
    fit.iterations
        .last()
        .map_or(Value::Null, |it| json!(it.gradient_norm))
}

fn last_rejection(fit: &mantra_fit::FitResult) -> Value {
    fit.iterations
        .iter()
        .rev()
        .find_map(|it| it.rejection_reason.as_ref())
        .map_or(Value::Null, |reason| json!(reason))
}

fn recovery(seeds: &[u64]) -> Value {
    let truth = plan(true, true);
    let policy = policy();
    let quadrature_config = FitConfig {
        max_iterations: MAX_ITERATIONS,
        marginal_approximation: quadrature(),
        ..FitConfig::default()
    };
    let laplace_config = FitConfig {
        max_iterations: MAX_ITERATIONS,
        ..FitConfig::default()
    };
    let start = perturbed(&truth);
    let control_start = perturbed(&plan(false, true));
    let mut fits = Vec::new();
    let mut laplace = Value::Null;
    for &seed in seeds {
        let population = simulated(&truth, RECOVERY_SUBJECTS, seed);
        let clusters = simulated_records(&truth, RECOVERY_SUBJECTS, seed)
            .iter()
            .filter(|r| r.hidden_state.as_ref().is_some_and(|s| s.0 == "cluster"))
            .count();
        let started = std::time::Instant::now();
        let fit = fit_with_optimizer(OPTIMIZER, &start, &population, &policy, &quadrature_config)
            .unwrap();
        let seconds = started.elapsed().as_secs_f64();
        let at_truth = objective_at(&truth, &population, quadrature());
        let control = fit_with_optimizer(
            OPTIMIZER,
            &control_start,
            &population,
            &policy,
            &quadrature_config,
        )
        .unwrap();
        eprintln!(
            "seed {seed}: converged {} in {} iterations ({seconds:.0} s), TCB {:.3} BETA {:.3} \
omega_T {:.3}, objective {:.2} (truth {at_truth:.2}, control {:.2})",
            fit.converged,
            fit.iterations.len(),
            estimate(&fit.model, "TCB"),
            estimate(&fit.model, "BETA"),
            omega_t(&fit.model),
            fit.objective,
            control.objective
        );
        fits.push(json!({
            "seed": seed,
            "cluster_records": clusters,
            "converged": fit.converged,
            "iterations": fit.iterations.len(),
            "last_rejection": last_rejection(&fit),
            "final_gradient_norm": final_gradient_norm(&fit),
            "metric": fit.metric,
            "objective": fit.objective,
            "objective_at_truth": at_truth,
            "estimates": by_parameter(|id| estimate(&fit.model, id)),
            "omega_t": omega_t(&fit.model),
            "audit": audit(&fit),
            "control": {
                "converged": control.converged,
                "objective": control.objective,
            },
        }));
        if laplace.is_null() {
            // The same data under the default objective: reported, not a criterion.
            let fit = fit_with_optimizer(OPTIMIZER, &start, &population, &policy, &laplace_config)
                .unwrap();
            eprintln!(
                "seed {seed} LaplaceContinuous: converged {} in {} iterations, TCB {:.3} BETA {:.3}",
                fit.converged,
                fit.iterations.len(),
                estimate(&fit.model, "TCB"),
                estimate(&fit.model, "BETA"),
            );
            laplace = json!({
                "seed": seed,
                "objective_name": "LaplaceContinuous",
                "converged": fit.converged,
                "iterations": fit.iterations.len(),
                "last_rejection": last_rejection(&fit),
            "final_gradient_norm": final_gradient_norm(&fit),
                "objective": fit.objective,
                "objective_at_truth": objective_at(&truth, &population, MarginalApproximation::LaplaceContinuous),
                "estimates": by_parameter(|id| estimate(&fit.model, id)),
                "omega_t": omega_t(&fit.model),
                "audit": audit(&fit),
            });
        }
    }
    let truth_values = by_parameter(|id| TRUTH.iter().find(|(p, _)| *p == id).unwrap().1);
    json!({
        "optimizer": OPTIMIZER.spec().name,
        "max_iterations": MAX_ITERATIONS,
        "subjects": RECOVERY_SUBJECTS,
        "weeks": WEEKS,
        "objective_name": "AdaptiveGaussHermiteContinuous",
        "nodes_per_dimension": NODES,
        "anchor": ANCHOR.name(),
        "eta_tolerance": ETA_TOLERANCE,
        "start": by_parameter(|id| estimate(&start.model, id)),
        "truth": truth_values,
        "fits": fits,
        "laplace": laplace,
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
        "schema": "mantra.validation.hidden-markov-expression-logits/v1",
        "issue": 385,
        "model": {
            "truth": by_parameter(|id| TRUTH.iter().find(|(p, _)| *p == id).unwrap().1),
            "pi": PI,
            "omega_r0": OMEGA_R0,
            "omega_t": OMEGA_T,
            "weeks": WEEKS,
            "baseline": "Rate(t) = RINF + (R0 exp(ETA_R0) - RINF) exp(-K t)",
            "logit": "logit P(calm -> cluster) = TCB + BETA TRT + ETA_T",
        },
        "values": values(),
        "recovery": recovery(&seeds),
    });
    let path = path.unwrap_or_else(|| {
        "validation/hidden_markov_likelihoods/reports/expression_logits.json".into()
    });
    std::fs::write(&path, serde_json::to_string_pretty(&report).unwrap() + "\n").unwrap();
    println!("wrote {}", path.display());
}

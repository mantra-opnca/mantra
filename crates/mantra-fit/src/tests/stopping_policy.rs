//! Issue #263: each declared stopping and step-acceptance rule changes the behavior it names, so a
//! rule that is ignored fails one of these.

use super::support::*;
use crate::rtr::DenseHessianAction;
use crate::trust_region::{run_trust_region, TrustRegionProblem};
use crate::*;
use mantra_manifolds::MatrixFreeOperator;
use mantra_model::RuntimePolicy;
use mantra_types::{MantraError, Result};

fn run(optimizer: OptimizerKind, config: &FitConfig) -> FitResult {
    fit_with_optimizer(
        optimizer,
        &perturbed_initial_model(),
        &truth_population(),
        &RuntimePolicy::default(),
        config,
    )
    .unwrap()
}

/// `f(x) = a x^2 / 2` under the identity metric, with a trust-region model whose Hessian is `h`.
/// The first Newton-model step has `rho = 2 - a/h` exactly, so `h` sets the agreement ratio the
/// acceptance rule sees. `candidates_fail` makes every trial an evaluation error;
/// `failing_commits` makes that many accepted candidates fail to be adopted.
pub(super) struct Toy {
    a: f64,
    pub(super) point: Vec<f64>,
    gradient: Vec<f64>,
    hessian: Vec<Vec<f64>>,
    identity: Vec<Vec<f64>>,
    candidates_fail: bool,
    pub(super) failing_commits: usize,
    pub(super) trace: Vec<FitIteration>,
}

impl Toy {
    pub(super) fn new(a: f64, model_hessian: f64, start: f64) -> Self {
        Self {
            a,
            point: vec![start],
            gradient: vec![a * start],
            hessian: vec![vec![model_hessian]],
            identity: vec![vec![1.0]],
            candidates_fail: false,
            failing_commits: 0,
            trace: Vec::new(),
        }
    }

    pub(super) fn value(&self, x: f64) -> f64 {
        0.5 * self.a * x * x
    }
}

impl TrustRegionProblem for Toy {
    type Candidate = Vec<f64>;

    fn point(&self) -> &[f64] {
        &self.point
    }
    fn objective(&self) -> f64 {
        self.value(self.point[0])
    }
    fn gradient(&self) -> &[f64] {
        &self.gradient
    }
    fn metric(&self) -> &[Vec<f64>] {
        &self.identity
    }
    fn metric_factor(&self) -> &[Vec<f64>] {
        &self.identity
    }
    fn hessian(&self) -> Box<dyn MatrixFreeOperator + '_> {
        Box::new(DenseHessianAction {
            h_euc: &self.hessian,
        })
    }
    fn evaluate(&mut self, candidate_point: Vec<f64>) -> Result<Vec<f64>> {
        if self.candidates_fail {
            return Err(MantraError::Validation("toy trial failure".into()));
        }
        Ok(candidate_point)
    }
    fn actual_reduction(&self, candidate: &Vec<f64>) -> Option<f64> {
        Some(self.objective() - self.value(candidate[0]))
    }
    fn commit(&mut self, candidate: Vec<f64>, _iteration: usize) -> Result<()> {
        if self.failing_commits > 0 {
            self.failing_commits -= 1;
            return Err(MantraError::Numerical("toy refresh failure".into()));
        }
        self.gradient = vec![self.a * candidate[0]];
        self.point = candidate;
        Ok(())
    }
    fn record(&mut self, entry: FitIteration) {
        self.trace.push(entry);
    }
    fn block_curvatures(&self) -> Vec<mantra_engine::prior_whitened_curvature::BlockCurvature> {
        Vec::new()
    }
}

fn with(stopping: StoppingPolicy, base: FitConfig) -> FitConfig {
    FitConfig { stopping, ..base }
}

/// The first step has `rho = 0.1`: accepted at the historical `1e-4`, rejected as a poor model
/// once the declared ratio is above it.
#[test]
fn acceptance_ratio_decides_which_steps_the_trust_region_takes() {
    let base = FitConfig {
        max_iterations: 1,
        ..FitConfig::default()
    };
    let first_rejection = |config: &FitConfig| {
        // The full model step (0.76) is inside the unit starting radius.
        let mut toy = Toy::new(1.9, 1.0, 0.4);
        run_trust_region(&mut toy, config).unwrap();
        toy.trace[0].rejection_reason
    };
    assert_eq!(first_rejection(&base), None);
    let strict = with(
        StoppingPolicy {
            acceptance_ratio: Some(0.2),
            ..Default::default()
        },
        base.clone(),
    );
    assert_eq!(
        first_rejection(&strict),
        Some(IterationRejectionReason::PoorModelAgreement)
    );
    // Below the ratio the step has, a declared value changes nothing.
    let lax = with(
        StoppingPolicy {
            acceptance_ratio: Some(0.05),
            ..Default::default()
        },
        base,
    );
    assert_eq!(first_rejection(&lax), None);
}

#[test]
fn radius_bounds_cap_and_floor_the_trust_region() {
    let base = FitConfig {
        max_iterations: 100,
        gradient_tolerance: 1e-12,
        ..FitConfig::default()
    };
    // A well-modelled problem grows its radius to the maximum; the declared one holds it.
    let max_radius = |config: &FitConfig| {
        let mut toy = Toy::new(1.0, 1.0, 50.0);
        run_trust_region(&mut toy, config).unwrap();
        toy.trace
            .iter()
            .filter_map(|entry| entry.trust_region_radius)
            .fold(0.0, f64::max)
    };
    assert!(max_radius(&base) > 1.0);
    let capped = with(
        StoppingPolicy {
            radius_max: Some(0.5),
            ..Default::default()
        },
        base.clone(),
    );
    assert_eq!(max_radius(&capped), 0.5);
    // Every trial failing shrinks the radius until it hits the floor and the fit reports the
    // collapse; a higher floor reaches it in far fewer iterations.
    let iterations_to_collapse = |config: &FitConfig| {
        let mut toy = Toy::new(1.0, 1.0, 50.0);
        toy.candidates_fail = true;
        run_trust_region(&mut toy, config).unwrap();
        assert_eq!(
            toy.trace.last().unwrap().rejection_reason,
            Some(IterationRejectionReason::TrustRegionCollapsed)
        );
        toy.trace.len()
    };
    let floored = with(
        StoppingPolicy {
            radius_min: Some(1e-2),
            ..Default::default()
        },
        base.clone(),
    );
    assert!(iterations_to_collapse(&floored) + 10 < iterations_to_collapse(&base));
}

/// Plateau stops, isolated: an unreachable gradient tolerance and a loose multiplier leave only
/// the plateau rule to stop the fit. The relative form's bound is `1 + |objective|` times the
/// absolute one's, so it stops earlier; the historical form is each family's own.
#[test]
fn plateau_objective_form_changes_when_each_family_stops() {
    // The Newton-type fits' objective falls off quadratically, so its absolute and relative
    // bounds only separate at a looser tolerance.
    let plateau = |optimizer: OptimizerKind, stopping: StoppingPolicy| FitConfig {
        max_iterations: 60,
        gradient_tolerance: 1e-12,
        objective_tolerance: if matches!(
            optimizer,
            OptimizerKind::Rtr | OptimizerKind::JointSimultaneous
        ) {
            5e-2
        } else {
            1e-3
        },
        plateau_gradient_multiplier: 1e15,
        stopping,
        ..FitConfig::default()
    };
    let form = |plateau_objective| StoppingPolicy {
        plateau_objective,
        plateau_step_gate: PlateauStepGate::Disabled,
        ..Default::default()
    };
    let iterations = |optimizer, stopping: StoppingPolicy| {
        let stopping = match optimizer {
            // Only a trust-region fitter has a step gate to remove.
            OptimizerKind::Rtr => stopping,
            _ => StoppingPolicy {
                plateau_step_gate: PlateauStepGate::Historical,
                ..stopping
            },
        };
        run(optimizer, &plateau(optimizer, stopping))
            .iterations
            .len()
    };
    for (optimizer, historical) in [
        (OptimizerKind::Rtr, PlateauObjective::Absolute),
        (OptimizerKind::JointSimultaneous, PlateauObjective::Relative),
        (OptimizerKind::NaturalGradient, PlateauObjective::Relative),
        (OptimizerKind::Bfgs, PlateauObjective::Relative),
        (OptimizerKind::Rbfgs, PlateauObjective::Relative),
    ] {
        if optimizer == OptimizerKind::JointSimultaneous {
            // No step gate here either.
            let joint = |f| {
                let stopping = StoppingPolicy {
                    plateau_objective: f,
                    ..Default::default()
                };
                run(optimizer, &plateau(optimizer, stopping))
                    .iterations
                    .len()
            };
            let (abs, rel) = (
                joint(PlateauObjective::Absolute),
                joint(PlateauObjective::Relative),
            );
            assert!(rel < abs, "{optimizer:?}: relative {rel} vs absolute {abs}");
            assert_eq!(joint(PlateauObjective::Historical), joint(historical));
            continue;
        }
        let abs = iterations(optimizer, form(PlateauObjective::Absolute));
        let rel = iterations(optimizer, form(PlateauObjective::Relative));
        assert!(rel < abs, "{optimizer:?}: relative {rel} vs absolute {abs}");
        assert_eq!(
            iterations(optimizer, form(PlateauObjective::Historical)),
            iterations(optimizer, form(historical)),
            "{optimizer:?}: historical is not its own family's form"
        );
    }
}

/// The trust-region step gate decides when, and on which rule, a fit with an unreachable gradient
/// tolerance stops: early on the plateau without it, on the plateau at the optimum's last small
/// step with the historical gate, and on the gradient tolerance when no step passes it.
#[test]
fn plateau_step_gate_changes_when_a_trust_region_fit_stops() {
    let config = |gate| FitConfig {
        max_iterations: 60,
        gradient_tolerance: 1e-12,
        objective_tolerance: 1e-3,
        plateau_gradient_multiplier: 1e15,
        stopping: StoppingPolicy {
            plateau_step_gate: gate,
            ..Default::default()
        },
        ..FitConfig::default()
    };
    let result = |gate| run(OptimizerKind::Rtr, &config(gate));
    let historical = result(PlateauStepGate::Historical);
    let disabled = result(PlateauStepGate::Disabled);
    let loose = result(PlateauStepGate::Below(1.0));
    let never = result(PlateauStepGate::Below(0.0));
    let last = |fit: &FitResult| fit.iterations.last().unwrap().clone();
    // Without the gate the loose objective tolerance stops the fit early, far from the optimum.
    assert!(disabled.converged && loose.converged);
    assert_eq!(disabled.iterations.len(), loose.iterations.len());
    // The historical gate lets the plateau stop the fit only on a step under `1e-5`: at the
    // optimum, the step the fit takes once its base is evaluated afresh (issue #34; against the
    // warm-started base every trial there was refused, and the fit ran to the iteration cap).
    assert!(historical.converged && historical.iterations.len() > disabled.iterations.len());
    let stop = last(&historical);
    assert!(stop.rejection_reason.is_none() && stop.step > 0.0 && stop.step < 1e-5);
    // A gate below every step never lets the plateau stop the fit: it ends on the gradient
    // tolerance instead, on a refused trial.
    assert!(never.converged);
    let stop = last(&never);
    assert!(stop.rejection_reason.is_some() && stop.gradient_norm < 1e-12);
}

#[test]
fn armijo_rules_change_the_line_search_of_every_line_search_optimizer() {
    let base = FitConfig {
        max_iterations: 60,
        initial_step: 100.0,
        ..FitConfig::default()
    };
    for optimizer in [
        OptimizerKind::NaturalGradient,
        OptimizerKind::Bfgs,
        OptimizerKind::Rbfgs,
    ] {
        let default = run(optimizer, &base);
        let declared = |stopping| run(optimizer, &with(stopping, base.clone()));
        // One trial cannot get from an initial step of 100 to an acceptable one.
        let one_trial = declared(StoppingPolicy {
            armijo_max_trials: Some(1),
            ..Default::default()
        });
        assert_eq!(one_trial.iterations.len(), 1, "{optimizer:?}");
        assert!(!one_trial.converged);
        // A gentler backtrack factor runs out of its 20 or 25 trials above an acceptable step.
        let gentle = declared(StoppingPolicy {
            armijo_backtrack: Some(0.9),
            ..Default::default()
        });
        assert_eq!(gentle.iterations.len(), 1, "{optimizer:?}");
        // A stricter sufficient decrease accepts different steps than the historical constant.
        let strict = declared(StoppingPolicy {
            armijo_c1: Some(0.9),
            ..Default::default()
        });
        let steps = |r: &FitResult| r.iterations.iter().map(|i| i.step).collect::<Vec<_>>();
        assert_ne!(steps(&strict), steps(&default), "{optimizer:?}");
        assert!(default.iterations.len() > 1);
    }
}

#[test]
fn a_knob_the_optimizer_never_reads_is_rejected_by_every_entry_point() {
    let config = |stopping| FitConfig {
        max_iterations: 2,
        stopping,
        ..FitConfig::default()
    };
    let armijo = StoppingPolicy {
        armijo_c1: Some(0.1),
        ..Default::default()
    };
    let trust_region = StoppingPolicy {
        acceptance_ratio: Some(0.1),
        ..Default::default()
    };
    let population = truth_population();
    let initial = perturbed_initial_model();
    let policy = RuntimePolicy::default();
    for optimizer in [OptimizerKind::Rtr, OptimizerKind::JointSimultaneous] {
        let error = fit_with_optimizer(
            optimizer,
            &initial,
            &population,
            &policy,
            &config(armijo.clone()),
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("armijo_c1") && error.contains("#263"),
            "{error}"
        );
    }
    for optimizer in [
        OptimizerKind::NaturalGradient,
        OptimizerKind::Fisher,
        OptimizerKind::Euclidean,
        OptimizerKind::Bfgs,
        OptimizerKind::Lbfgs,
        OptimizerKind::Rbfgs,
    ] {
        let error = fit_with_optimizer(
            optimizer,
            &initial,
            &population,
            &policy,
            &config(trust_region.clone()),
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("acceptance_ratio") && error.contains("#263"),
            "{error}"
        );
        // The fitter's own entry point rejects it too, not just the dispatcher.
    }
    let direct = fit_bfgs(
        &initial,
        &population,
        &policy,
        &config(trust_region.clone()),
    );
    assert!(direct.is_err());
    let direct = fit_rtr(&initial, &population, &policy, &config(armijo));
    assert!(direct.is_err());
}

#[test]
fn a_result_states_a_declared_policy_and_omits_the_default() {
    let base = FitConfig {
        max_iterations: 3,
        ..FitConfig::default()
    };
    let default = run(OptimizerKind::Rtr, &base);
    assert_eq!(default.stopping_policy, None);
    let json = serde_json::to_value(&default).unwrap();
    assert!(json.get("stopping_policy").is_none());
    assert!(serde_json::to_value(&base)
        .unwrap()
        .get("stopping")
        .is_none());

    let stopping = StoppingPolicy {
        plateau_step_gate: PlateauStepGate::Disabled,
        ..Default::default()
    };
    let declared = run(OptimizerKind::Rtr, &with(stopping.clone(), base));
    assert_eq!(declared.stopping_policy, Some(stopping));
    let json = serde_json::to_value(&declared).unwrap();
    assert_eq!(json["stopping_policy"]["plateau_step_gate"], "disabled");
    assert_eq!(
        serde_json::from_value::<FitResult>(json)
            .unwrap()
            .stopping_policy,
        declared.stopping_policy
    );
}

//! Issue #276: the problem the three group fitters share counts every closure it evaluates, the
//! start and the trials it refuses included, and a trial that does not evaluate is not one.
//!
//! The closure here is scripted, so the count is exact: a real model cannot be made to refuse a
//! trial with a damped block on demand.

use super::support::*;
use crate::block_evaluations::{report, BlockEvaluation};
use crate::trust_region::{
    run_trust_region, ClosureDerivatives, LatentClosure, LatentClosureProblem,
};
use crate::*;
use mantra_engine::prior_whitened_curvature::BlockCurvature;
use mantra_model::ExecutableModelPlan;
use mantra_types::{MantraError, Result};
use std::cell::Cell;

#[derive(Clone)]
struct ScriptedClosure {
    objective: f64,
    blocks: Vec<BlockEvaluation>,
}

/// Evaluation `k` returns `script[k]`; `None` is an evaluation that fails.
struct Scripted {
    script: Vec<Option<ScriptedClosure>>,
    next: Cell<usize>,
    policy: mantra_model::RuntimePolicy,
}

impl LatentClosure for Scripted {
    type Cache = ();
    type Closure = ScriptedClosure;

    fn block_kind(&self) -> crate::BlockKind {
        crate::BlockKind::Group
    }
    // A scripted closure records no searches, so its fit compares no starts.
    fn unit_searches(_closure: &ScriptedClosure) -> Vec<crate::structured_two_start::UnitSearch> {
        Vec::new()
    }
    fn kept_cache(
        _warm: &ScriptedClosure,
        _cold: &ScriptedClosure,
        _kept: &std::collections::BTreeSet<(String, Option<String>)>,
    ) {
    }
    fn uniform_cache(_closure: &ScriptedClosure, _value: f64) {}

    fn evaluate(&self, _model: &ExecutableModelPlan, _cache: &()) -> Result<ScriptedClosure> {
        let index = self.next.get();
        self.next.set(index + 1);
        self.script[index]
            .clone()
            .ok_or_else(|| MantraError::Numerical("scripted evaluation failure".into()))
    }
    fn record_modes(_closure: &ScriptedClosure, _cache: &mut ()) {}
    fn objective(closure: &ScriptedClosure) -> f64 {
        closure.objective
    }
    fn model_at(&self, model: &ExecutableModelPlan, _point: &[f64]) -> Result<ExecutableModelPlan> {
        Ok(model.clone())
    }
    fn derivatives(&self, _closure: &ScriptedClosure) -> ClosureDerivatives {
        ClosureDerivatives {
            gradient: vec![1.0],
            hessian: vec![vec![1.0]],
            logdet_gradient: vec![0.0],
        }
    }
    fn block_curvatures(
        &self,
        _model: &ExecutableModelPlan,
        _closure: &ScriptedClosure,
    ) -> Vec<BlockCurvature> {
        Vec::new()
    }
    fn blocks(closure: &ScriptedClosure) -> Vec<BlockEvaluation> {
        closure.blocks.clone()
    }
    fn policy(&self) -> &mantra_model::RuntimePolicy {
        &self.policy
    }
    fn chart_units(
        &self,
        _model: &ExecutableModelPlan,
    ) -> Result<Vec<crate::chart_units::ChartUnit>> {
        Ok(crate::chart_units::unit_free(1))
    }
    fn expected_metric(
        &self,
        _model: &ExecutableModelPlan,
        _cache: &(),
        _config: &FitConfig,
    ) -> Result<Vec<Vec<f64>>> {
        Ok(vec![vec![1.0]])
    }
}

fn closure(objective: f64, g: (f64, bool), h: (f64, bool)) -> Option<ScriptedClosure> {
    let block = |name: &str, (damping, unconverged): (f64, bool)| BlockEvaluation {
        block: name.into(),
        damping,
        unconverged,
    };
    Some(ScriptedClosure {
        objective,
        blocks: vec![block("g", g), block("h", h)],
    })
}

#[test]
fn every_closure_the_fit_evaluates_is_counted_whether_or_not_its_trial_is_adopted() {
    const QUIET: (f64, bool) = (0.0, false);
    let structure = Scripted {
        script: vec![
            // The start: `g` damped.
            closure(10.0, (0.5, false), QUIET),
            // A trial with a worse objective, refused: `g` damped by more, `h` stopped short.
            closure(20.0, (2.0, false), (0.0, true)),
            // A trial that does not evaluate.
            None,
            // A trial with a better objective, adopted: nothing to say.
            closure(5.0, QUIET, QUIET),
        ],
        next: Cell::new(0),
        policy: Default::default(),
    };
    let mut problem = LatentClosureProblem::start(
        &structure,
        perturbed_initial_model(),
        vec![0.0],
        (),
        0.0,
        None,
        None,
    )
    .unwrap();
    let converged = run_trust_region(
        &mut problem,
        &FitConfig {
            max_iterations: 3,
            ..FitConfig::default()
        },
    )
    .unwrap()
    .converged;
    assert!(!converged);
    assert_eq!(structure.next.get(), 4, "the script ran to its end");
    let outcomes: Vec<Option<IterationRejectionReason>> = problem
        .trace
        .iter()
        .map(|entry| entry.rejection_reason)
        .collect();
    assert_eq!(
        outcomes,
        [
            Some(IterationRejectionReason::PoorModelAgreement),
            Some(IterationRejectionReason::CandidateEvaluationError),
            None
        ]
    );
    assert_eq!(problem.closure.objective, 5.0);

    let mut diagnostics = Vec::new();
    let record = report(
        &problem.evaluations,
        BlockKind::Group,
        2,
        &Scripted::blocks(&problem.closure),
        &mut diagnostics,
    )
    .unwrap();
    // Three closures evaluated, two blocks each. The start and the refused trial are both in
    // the count; the trial that failed is not an evaluation.
    assert_eq!(record.block_evaluations, 6);
    assert_eq!(record.damped_block_evaluations, 2);
    assert_eq!(record.largest_damping, 2.0);
    assert_eq!(record.unconverged_block_evaluations, 1);
    let named: Vec<(&str, usize, usize)> = record
        .blocks
        .iter()
        .map(|block| {
            (
                block.block.as_str(),
                block.damped_evaluations,
                block.unconverged_evaluations,
            )
        })
        .collect();
    assert_eq!(named, [("g", 2, 0), ("h", 0, 1)]);
    assert!(record.blocks.iter().all(
        |block| !block.damped_at_the_reported_point && !block.unconverged_at_the_reported_point
    ));
    assert_eq!(diagnostics.len(), 2);
}

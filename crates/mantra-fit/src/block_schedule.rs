//! The alternating update schedule of a marginal quasi-Newton fit (issue #177,
//! `docs/neural-networks.md`): the network weights and the other population parameters take turns,
//! each block by its own quasi-Newton state.
//!
//! It is a declared schedule, not another objective: every trial is scored by the fit's own
//! marginal objective with every conditional mode solved again, and the fit converges on the
//! gradient over all coordinates, exactly as the joint schedule does.

use crate::bfgs::QuasiNewton;
use mantra_model::networks::WeightSlot;
use mantra_model::ExecutableModelPlan;
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// Steps each block takes before the other one moves; the network block goes first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BlockSchedule {
    pub network_steps: usize,
    /// Steps over every other coordinate: fixed effects, residual scales and covariances.
    pub population_steps: usize,
}

impl BlockSchedule {
    pub fn label(&self) -> String {
        format!(
            "alternating(network {}, population {})",
            self.network_steps, self.population_steps
        )
    }
}

/// Whose turn it is, and each block's own state.
pub(crate) struct Turns {
    schedule: BlockSchedule,
    /// Whether each chart coordinate is a network weight.
    network: Vec<bool>,
    states: [QuasiNewton; 2],
    /// 0 for the network, 1 for the rest.
    active: usize,
    taken: usize,
    /// Consecutive blocks that found no step.
    stuck: usize,
}

impl Turns {
    pub(crate) fn new(
        schedule: BlockSchedule,
        plan: &ExecutableModelPlan,
        coordinates: usize,
        state: impl Fn() -> QuasiNewton,
    ) -> Result<Self> {
        if schedule.network_steps == 0 || schedule.population_steps == 0 {
            return Err(MantraError::Validation(
                "block_schedule: each block takes at least one step".into(),
            ));
        }
        let weights: BTreeSet<_> = plan
            .model
            .networks
            .iter()
            .flat_map(|network| &network.layers)
            .flat_map(|layer| layer.weights.iter().chain(&layer.bias))
            .filter_map(|slot| match slot {
                WeightSlot::Parameter(id) => Some(id.clone()),
                WeightSlot::Constant(_) => None,
            })
            .collect();
        let mut network: Vec<bool> = plan
            .free_fixed_parameter_ids()
            .iter()
            .map(|id| weights.contains(id))
            .collect();
        network.resize(coordinates, false);
        if !network.contains(&true) || !network.contains(&false) {
            return Err(MantraError::Unsupported(
                "block_schedule: alternating updates need estimated network weights and at least \
                 one other estimated coordinate; this plan has only one of the two blocks (issue \
                 #177)"
                    .into(),
            ));
        }
        Ok(Self {
            schedule,
            network,
            states: [state(), state()],
            active: 0,
            taken: 0,
            stuck: 0,
        })
    }

    /// `v` with the resting block's entries zero.
    fn masked(&self, v: &[f64]) -> Vec<f64> {
        v.iter()
            .zip(&self.network)
            .map(|(v, &network)| {
                if network == (self.active == 0) {
                    *v
                } else {
                    0.0
                }
            })
            .collect()
    }

    pub(crate) fn direction(&self, gradient: &[f64]) -> (Vec<f64>, f64) {
        self.states[self.active].direction(&self.masked(gradient))
    }

    /// Records an accepted step and passes the turn where the block has had its steps.
    pub(crate) fn accepted(&mut self, s: Vec<f64>, y: &[f64]) {
        let y = self.masked(y);
        self.states[self.active].update(s, y);
        self.stuck = 0;
        self.taken += 1;
        let steps = [self.schedule.network_steps, self.schedule.population_steps];
        if self.taken >= steps[self.active] {
            self.pass();
        }
    }

    /// Whether the other block may still find a step where this one found none.
    pub(crate) fn pass_when_stuck(&mut self) -> bool {
        self.stuck += 1;
        self.pass();
        self.stuck < 2
    }

    fn pass(&mut self) {
        self.active = 1 - self.active;
        self.taken = 0;
    }
}

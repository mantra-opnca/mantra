//! Issue #314's acceptance cohorts: one synthetic cohort per latent structure, each generated
//! under its own model with a plain RNG (the cohorts the structured fitters' recovery tests use,
//! every variance well inside its cone), and the start every fit of it begins from, away from the
//! truth in every block. `tests/structured_optimizers.rs`, `tests/global_search_structured.rs` and
//! `examples/structured_optimizers_study.rs` read the same cohorts.
//!
//! The including crate declares the three generators beside this module:
//!
//! ```ignore
//! #[path = "support/group_chain.rs"]
//! mod chain;
//! #[path = "support/group_hub_recovery.rs"]
//! mod group_hub;
//! #[path = "support/group_occasion_recovery_fixture.rs"]
//! mod group_occasion;
//! #[path = "support/structured_cohorts.rs"]
//! mod cohorts;
//! ```

#![allow(dead_code)]

use super::{chain, group_hub, group_occasion};
use mantra_data::SegmentedPopulation;
use mantra_fit::FitConfig;
use mantra_model::chart_coordinate::{ChartBlock, CoordinateTarget};
use mantra_model::{ExecutableModelPlan, RuntimePolicy, ScientificModel};

/// The objective two optima share, in nats: two orders of magnitude below a unit change of the
/// objective a likelihood-ratio comparison reads, and above what the plateau stop leaves (the line
/// searches stop on an objective change of `objective_tolerance` relative).
pub const OBJECTIVE_AGREEMENT: f64 = 1e-4;
/// The estimates two optima share, in chart units: a relative difference of 1% in a parameter, a
/// difference of 2% in a variance.
pub const CHART_AGREEMENT: f64 = 1e-2;

/// Mode searches tight enough that two fits' objectives are comparable to `OBJECTIVE_AGREEMENT`.
pub fn policy() -> RuntimePolicy {
    RuntimePolicy {
        eta_tolerance: 1e-9,
        eta_max_iterations: 100,
        ..RuntimePolicy::default()
    }
}

/// Every fit's budget and gradient test.
pub fn config() -> FitConfig {
    FitConfig {
        max_iterations: 600,
        gradient_tolerance: 1e-5,
        ..FitConfig::default()
    }
}

pub struct Case {
    pub name: &'static str,
    pub plan: ExecutableModelPlan,
    pub population: SegmentedPopulation,
    /// The chart block of the structure's own variance.
    pub variance: ChartBlock,
}

impl Case {
    /// The structure's own variance, as a request names it.
    pub fn variance_target(&self) -> CoordinateTarget {
        self.plan.chart_coordinates(&[self.variance])[0]
            .target
            .clone()
    }
}

/// The four structures, in the order a report lists them.
pub fn cases() -> Vec<Case> {
    use group_occasion as go;
    vec![
        Case {
            name: "occasion",
            plan: go::occasion_only_model(
                go::TRUE_CL * 1.4,
                go::TRUE_V * 0.8,
                go::TRUE_SIGMA_ADD * 1.5,
                go::TRUE_OMEGA_VAR * 2.0,
                go::TRUE_PI_VAR * 2.0,
            ),
            population: go::generate_population(31, 4, 5),
            variance: ChartBlock::Pi,
        },
        Case {
            name: "group",
            plan: group_hub::individual_group_plan(
                group_hub::INDIVIDUAL_TRUE_CL * 1.4,
                group_hub::INDIVIDUAL_TRUE_V * 0.8,
                group_hub::INDIVIDUAL_TRUE_SIGMA_ADD * 1.5,
                group_hub::INDIVIDUAL_TRUE_OMEGA_VARIANCE * 2.0,
                group_hub::INDIVIDUAL_TRUE_GROUP_VARIANCE * 2.0,
            ),
            population: group_hub::individual_cohort(17, 6, 5),
            variance: ChartBlock::GroupSigma { tier: 0 },
        },
        Case {
            name: "group_occasion",
            plan: go::group_occasion_model(
                go::TRUE_CL * 1.4,
                go::TRUE_V * 0.8,
                go::TRUE_SIGMA_ADD * 1.5,
                go::TRUE_OMEGA_VAR * 2.0,
                go::TRUE_PI_VAR * 2.0,
                go::TRUE_SIGMA_GROUP_VAR * 2.0,
            ),
            population: go::generate_population(31, 4, 5),
            variance: ChartBlock::GroupSigma { tier: 0 },
        },
        Case {
            name: "group_chain",
            plan: chain::group_chain_model(
                chain::TRUE_CL * 1.4,
                chain::TRUE_V * 0.8,
                chain::TRUE_SIGMA_ADD * 1.5,
                chain::TRUE_OMEGA_VAR * 2.0,
                chain::TRUE_SIGMA_SITE_VAR * 2.0,
                Some(chain::TRUE_SIGMA_STUDY_VAR * 2.0),
            )
            .compile()
            .unwrap(),
            population: chain::generate_population(7),
            variance: ChartBlock::GroupSigma { tier: 1 },
        },
    ]
}

/// Every free parameter of a fitted model in its chart: the log of a positive fixed or residual
/// parameter, and the log of every variance on a random-effect block's diagonal.
pub fn chart_estimates(model: &ScientificModel) -> Vec<(String, f64)> {
    let mut values = Vec::new();
    for parameter in &model.parameters {
        values.push((
            parameter.id.0.clone(),
            mantra_types::math::ln(parameter.value.abs()),
        ));
    }
    for block in &model.random_effects {
        let covariance = match &block.covariance_cholesky {
            Some(lower) => (0..lower.len())
                .map(|i| lower[i].iter().take(i + 1).map(|v| v * v).sum::<f64>())
                .collect::<Vec<f64>>(),
            None => (0..block.covariance.len())
                .map(|i| block.covariance[i][i])
                .collect(),
        };
        for (i, variance) in covariance.into_iter().enumerate() {
            values.push((
                format!("{}[{i}]", block.id.0),
                mantra_types::math::ln(variance),
            ));
        }
    }
    values
}

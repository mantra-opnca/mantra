//! The audit of a fit's Laplace blocks at its final point (issue #271).
//!
//! Every fitter's objective carries `0.5 ln|H|` per block, `H` the block's conditional Hessian at
//! its mode. As `H` goes singular that term falls without bound while the marginal likelihood it
//! approximates stays bounded, so an optimizer can follow one block into a ravine the marginal
//! does not have. The fit then ends unconverged with nothing in its report naming the block.
//!
//! The audit reads one number per block, the smallest eigenvalue of the prior-whitened
//! conditional Hessian (`mantra_engine::prior_whitened_curvature`): `1` where the data say
//! nothing about a direction, below `1` where the data term is not concave at the mode, `0` where
//! `H` is singular. Its reciprocal is the variance of the approximating Gaussian along that
//! direction in units of the prior's. It is a statement in the latent chart the approximation is
//! made in, and about the block's own prior; it needs no comparison population.
//!
//! One function, [`audit_blocks`], turns the blocks of any fitter into the typed finding every
//! fit result carries. The fitters differ only in how they list their blocks:
//!
//! | Fitter | Block | Lister |
//! |---|---|---|
//! | `fit_with_optimizer` (every optimizer, Laplace and adaptive quadrature) | subject, or subject and mixture class | `mantra_engine::prior_whitened_curvature::single_level_block_curvatures` |
//! | `fit_trust_region_occasion` | subject, `[eta; kappa; period]` | `mantra_engine::prior_whitened_curvature::occasion_block_curvatures` |
//! | `fit_trust_region_group` | group, `[kappa_g; eta..]` | `mantra_information::group_block_curvatures` |
//! | `fit_trust_region_group_occasion` | group, `[kappa_g; latent..]` | `mantra_information::group_occasion_block_curvatures` |
//! | `fit_trust_region_group_chain` | top-level unit, `[hub; eta..]` | `mantra_information::group_chain_block_curvatures` |
//!
//! A block that could not be audited is reported as such, by name and reason. A block the
//! evaluation failed stays in the denominator. Nothing is dropped.

use mantra_engine::prior_whitened_curvature::BlockCurvature;
use mantra_model::{ExecutableModelPlan, MarginalApproximation, RuntimePolicy};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// A block is flagged `nearly_singular` when the smallest eigenvalue of its prior-whitened
/// conditional Hessian is below this, unless the fit's own
/// [`crate::FitConfig::conditional_hessian_flag_below`] says otherwise.
///
/// 0.3 is a Laplace term off by about 0.6 nats: followed down a failing fit, a subject's term is
/// below the integral of its marginal by half the logarithm of this eigenvalue. Over the 853
/// fits of `validation/laplace_curvature` any value from 0.02 to 0.5 flags the same 16 fits, none
/// of which converged, and none of the 810 that did; the nearest converged fit is at 0.553.
pub const PRIOR_WHITENED_EIGENVALUE_FLAG_BELOW: f64 = 0.3;

pub use mantra_engine::prior_whitened_curvature::{BlockAuditVerdict, NotAuditedReason};

pub const STATISTIC: &str = "smallest eigenvalue of L^T H L, where H is the block's conditional \
Hessian at its reported mode (prior term included, undamped) and L L^T is the block-diagonal \
covariance of the block's Gaussian prior, in the latent chart the approximation is made in; \
random effects held at zero are left out of both. 1 where the data say nothing, below 1 where the \
data term is not concave at the mode, 0 where H is singular; its reciprocal is the variance of \
the approximating Gaussian along that direction in units of the prior's";

pub use mantra_information::BlockKind;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BlockFinding {
    /// Positive definite, with a prior-whitened eigenvalue below the threshold.
    NearlySingular,
    /// Not numerically positive definite. No evaluation returns a Laplace term for such a block
    /// (issue #276), so it is not a point a fit reports; a block listed in a fit in progress,
    /// or one whose Hessian lost its factor to rounding between the evaluation and the audit,
    /// can be.
    NotPositiveDefinite,
}

/// One component of a block's widest direction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DirectionComponent {
    pub coordinate: String,
    pub value: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FlaggedBlock {
    pub block: String,
    /// The mixture class, where the block is one class's term of a subject's marginal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub class: Option<String>,
    /// The posterior probability the subject belongs to that class.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub class_posterior_probability: Option<f64>,
    pub finding: BlockFinding,
    pub smallest_prior_whitened_eigenvalue: f64,
    /// `1 / smallest_prior_whitened_eigenvalue`: the approximating Gaussian's variance along its
    /// widest direction in units of the prior's. Absent where the eigenvalue is not positive.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variance_ratio_to_prior: Option<f64>,
    /// The latent displacement of one prior standard deviation along that direction.
    pub widest_direction: Vec<DirectionComponent>,
    /// `ln|H|` from an undamped factor of the audited matrix; absent where there is none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hessian_log_determinant: Option<f64>,
    /// `ln|H|` as the fit's evaluation reported it for this block.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reported_hessian_log_determinant: Option<f64>,
}

/// Which of a block's two conditional-mode searches the reported point keeps (issue #392).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ModeStart {
    /// The search from the mode the fit reached the point with.
    WarmStart,
    /// The search from the prior mean.
    PriorMean,
}

/// A block whose conditional-mode searches from its warm start and from the prior mean end at
/// joint objectives the evaluation resolves apart (issue #392): its conditional distribution has
/// more than one local mode, and its Laplace term depends on which one a search reaches. The
/// reported point keeps the lower.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StartDependentMode {
    pub block: String,
    /// The mixture class, where the block is one class's term of a subject's marginal (issue
    /// #400), or the segmentation, where it is one segmentation's term of a subject's segmented
    /// marginal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub class: Option<String>,
    pub kept: ModeStart,
    /// `-ln p(y | eta) - ln p(eta)` at the mode the warm search reached.
    pub warm_start_joint_objective: f64,
    /// The same at the mode the search from the prior mean reached.
    pub prior_mean_start_joint_objective: f64,
    /// The block's term of the objective at the warm mode.
    pub warm_start_term: f64,
    /// The block's term of the objective at the prior-mean mode.
    pub prior_mean_start_term: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct UnauditedBlock {
    pub block: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub class: Option<String>,
    pub reason: NotAuditedReason,
    pub detail: String,
}

/// The finding of a fit's audit. Present on a fit result only when a block was flagged or could
/// not be audited; absent means every evaluated block was audited and none was flagged.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ConditionalHessianAudit {
    /// What was measured, in full.
    pub statistic: String,
    /// The objective the fit minimised, under its own name.
    pub objective: String,
    /// Its nodes per dimension, for adaptive Gauss-Hermite quadrature. The audited Hessian is
    /// then the grid's anchor, the matrix the nodes are placed and scaled by.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nodes_per_dimension: Option<usize>,
    pub block_kind: BlockKind,
    /// A block is `nearly_singular` below this.
    pub flag_below: f64,
    /// Blocks the fit has, evaluated or not.
    pub total_blocks: usize,
    pub audited_blocks: usize,
    /// Subjects (or groups) the closing evaluation failed: in the denominator, with no mode to
    /// audit a Hessian at.
    pub blocks_without_evaluation: usize,
    /// Most nearly singular first.
    pub flagged: Vec<FlaggedBlock>,
    pub not_audited: Vec<UnauditedBlock>,
    /// Blocks whose two conditional-mode searches disagree at the reported point (issue #392);
    /// absent where every block's agree, or where the fitter does not compare two starts.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub start_dependent_modes: Vec<StartDependentMode>,
    pub message: String,
}

/// What a fit can be told to do about a flagged block.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Remedy {
    /// A `LaplaceContinuous` fit of a model adaptive quadrature accepts.
    AdaptiveQuadrature,
    /// An adaptive-quadrature fit, at this many nodes per dimension and this grid anchor.
    MoreNodes {
        nodes_per_dimension: usize,
        anchor: mantra_model::GridAnchor,
    },
    /// A `LaplaceContinuous` fit of a model or policy adaptive quadrature refuses, with why.
    QuadratureRefused { reason: String },
    /// A fitter with no adaptive-quadrature objective.
    NoQuadratureObjective { fitter: &'static str },
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct AuditContext {
    pub objective: String,
    pub nodes_per_dimension: Option<usize>,
    pub block_kind: BlockKind,
    pub blocks_without_evaluation: usize,
    pub remedy: Remedy,
    /// What the two-start evaluation of the reported point found (issue #392).
    pub start_dependent_modes: Vec<StartDependentMode>,
}

impl AuditContext {
    /// The blocks whose two conditional-mode searches disagree at the reported point.
    pub(crate) fn with_start_dependent_modes(mut self, modes: Vec<StartDependentMode>) -> Self {
        self.start_dependent_modes = modes;
        self
    }

    /// The context of a single-level fit: its declared objective, and the remedy that objective
    /// and this model admit.
    pub(crate) fn single_level(
        model: &ExecutableModelPlan,
        policy: &RuntimePolicy,
        approximation: MarginalApproximation,
        objective: &str,
        blocks_without_evaluation: usize,
    ) -> Self {
        // The expected-curvature term's mode and sensitivity are the exact conditional Hessian's
        // (issue #222), so its blocks are audited, and remedied, as the Laplace term's are.
        let grid = match approximation.kind() {
            mantra_model::ApproximationKind::Laplace
            | mantra_model::ApproximationKind::ExpectedCurvature => None,
            mantra_model::ApproximationKind::AdaptiveGaussHermite(spec) => Some(spec),
        };
        let nodes_per_dimension = grid.map(|spec| spec.nodes_per_dimension);
        let remedy = match grid {
            Some(spec) => Remedy::MoreNodes {
                nodes_per_dimension: spec.nodes_per_dimension,
                anchor: spec.anchor,
            },
            None => match mantra_engine::reject_adaptive_quadrature_scope(model, policy, "fit") {
                Ok(()) => Remedy::AdaptiveQuadrature,
                Err(error) => Remedy::QuadratureRefused {
                    reason: error.to_string(),
                },
            },
        };
        // A subject the evaluation failed has no class terms; it stays in the denominator as
        // every class it would have had.
        // A FREM cell table's caller counts each failed subject's allowed cells itself (issue
        // #302): a subject is never a block of a cell its observed categories rule out.
        let cell_table = model.frem().is_some_and(|block| block.categories.is_some());
        let (block_kind, blocks_without_evaluation) = match &model.population_mixture {
            Some(_) if cell_table => (BlockKind::SubjectMixtureClass, blocks_without_evaluation),
            Some(mixture) => (
                BlockKind::SubjectMixtureClass,
                blocks_without_evaluation * mixture.classes.len(),
            ),
            None => (BlockKind::Subject, blocks_without_evaluation),
        };
        Self {
            objective: objective.to_string(),
            nodes_per_dimension,
            block_kind,
            blocks_without_evaluation,
            remedy,
            start_dependent_modes: Vec::new(),
        }
    }

    /// The context of a segmented occasion fit (issue #293): its own objective, every block one
    /// segmentation's term of a subject's marginal, with no quadrature alternative.
    pub(crate) fn segmented(objective: &str, blocks_without_evaluation: usize) -> Self {
        Self {
            objective: objective.to_string(),
            nodes_per_dimension: None,
            block_kind: BlockKind::SubjectSegmentation,
            blocks_without_evaluation,
            remedy: Remedy::NoQuadratureObjective {
                fitter: "the segmented occasion fit",
            },
            start_dependent_modes: Vec::new(),
        }
    }

    /// The context of a structured fitter: `LaplaceContinuous`, with no quadrature alternative.
    pub(crate) fn structured(
        block_kind: BlockKind,
        fitter: &'static str,
        blocks_without_evaluation: usize,
    ) -> Self {
        Self {
            objective: mantra_model::LAPLACE_CONTINUOUS_NAME.to_string(),
            nodes_per_dimension: None,
            block_kind,
            blocks_without_evaluation,
            remedy: Remedy::NoQuadratureObjective { fitter },
            start_dependent_modes: Vec::new(),
        }
    }
}

fn direction(block: &BlockCurvature, values: &[f64]) -> Vec<DirectionComponent> {
    values
        .iter()
        .enumerate()
        .map(|(index, value)| DirectionComponent {
            coordinate: block
                .coordinate_labels
                .get(index)
                .cloned()
                .unwrap_or_else(|| format!("coordinate {index}")),
            value: *value,
        })
        .collect()
}

/// Whether the fit's grid is the prior-floored one (`docs/agq.md`, "The grid anchor").
fn floored(remedy: &Remedy) -> bool {
    matches!(
        remedy,
        Remedy::MoreNodes {
            anchor: mantra_model::GridAnchor::PriorFloored,
            ..
        }
    )
}

fn block_name(block: &str, class: Option<&str>) -> String {
    match class {
        Some(class) => format!("{block} (class {class})"),
        None => block.to_string(),
    }
}

/// The audit of a fit's blocks: every block whose prior-whitened conditional Hessian has an
/// eigenvalue below `flag_below`, every block whose Hessian is not positive definite, and every
/// block that could not be audited. `None` when there is nothing to report.
pub(crate) fn audit_blocks(
    blocks: &[BlockCurvature],
    context: &AuditContext,
    flag_below: f64,
) -> Option<ConditionalHessianAudit> {
    let mut flagged = Vec::new();
    let mut not_audited = Vec::new();
    let mut audited_blocks = 0;
    for block in blocks {
        let class = block.class.as_ref().map(|class| class.class.clone());
        let (finding, curvature) = match block.verdict(flag_below) {
            BlockAuditVerdict::NotAudited { reason, detail } => {
                not_audited.push(UnauditedBlock {
                    block: block.block.clone(),
                    class,
                    reason,
                    detail,
                });
                continue;
            }
            BlockAuditVerdict::Clear(_) => {
                audited_blocks += 1;
                continue;
            }
            BlockAuditVerdict::NotPositiveDefinite(curvature) => {
                (BlockFinding::NotPositiveDefinite, curvature)
            }
            BlockAuditVerdict::NearlySingular(curvature) => {
                (BlockFinding::NearlySingular, curvature)
            }
        };
        audited_blocks += 1;
        let smallest = curvature.curvature.smallest();
        flagged.push(FlaggedBlock {
            block: block.block.clone(),
            class,
            class_posterior_probability: block
                .class
                .as_ref()
                .and_then(|class| class.posterior_probability),
            finding,
            smallest_prior_whitened_eigenvalue: smallest,
            variance_ratio_to_prior: (smallest > 0.0).then(|| 1.0 / smallest),
            widest_direction: direction(block, &curvature.curvature.widest_direction),
            hessian_log_determinant: curvature.hessian_log_determinant,
            reported_hessian_log_determinant: block.reported_log_determinant,
        });
    }
    if flagged.is_empty() && not_audited.is_empty() && context.start_dependent_modes.is_empty() {
        return None;
    }
    flagged.sort_by(|left, right| {
        left.smallest_prior_whitened_eigenvalue
            .total_cmp(&right.smallest_prior_whitened_eigenvalue)
            .then_with(|| left.block.cmp(&right.block))
            .then_with(|| left.class.cmp(&right.class))
    });
    let total_blocks = blocks.len() + context.blocks_without_evaluation;
    let message = message(&flagged, &not_audited, total_blocks, context);
    Some(ConditionalHessianAudit {
        statistic: STATISTIC.to_string(),
        objective: context.objective.clone(),
        nodes_per_dimension: context.nodes_per_dimension,
        block_kind: context.block_kind,
        flag_below,
        total_blocks,
        audited_blocks,
        blocks_without_evaluation: context.blocks_without_evaluation,
        flagged,
        not_audited,
        start_dependent_modes: context.start_dependent_modes.clone(),
        message,
    })
}

pub(crate) use mantra_information::block_evaluations::{named, significant};

fn message(
    flagged: &[FlaggedBlock],
    not_audited: &[UnauditedBlock],
    total_blocks: usize,
    context: &AuditContext,
) -> String {
    let kind = context.block_kind;
    let objective = match context.nodes_per_dimension {
        Some(nodes) => format!("{} with {nodes} nodes per dimension", context.objective),
        None => context.objective.clone(),
    };
    let mut sentences = Vec::new();
    let singular: Vec<&FlaggedBlock> = flagged
        .iter()
        .filter(|block| block.finding == BlockFinding::NearlySingular)
        .collect();
    let indefinite: Vec<&FlaggedBlock> = flagged
        .iter()
        .filter(|block| block.finding == BlockFinding::NotPositiveDefinite)
        .collect();
    if !singular.is_empty() {
        sentences.push(format!(
            "{} of {total_blocks} {} {} a conditional Hessian that is nearly singular against \
             the random-effect prior at the fitted point: {}",
            singular.len(),
            kind.noun(total_blocks),
            if singular.len() == 1 { "has" } else { "have" },
            named(&singular, |block| format!(
                "{} (smallest prior-whitened eigenvalue {}: the approximating Gaussian has {} \
                 times the prior's variance along its widest direction)",
                block_name(&block.block, block.class.as_deref()),
                significant(block.smallest_prior_whitened_eigenvalue),
                significant(block.variance_ratio_to_prior.unwrap_or(f64::INFINITY))
            ))
        ));
    }
    if !indefinite.is_empty() {
        sentences.push(format!(
            "{} of {total_blocks} {} {} a conditional Hessian that is not positive definite at \
             the fitted point: {}",
            indefinite.len(),
            kind.noun(total_blocks),
            if indefinite.len() == 1 { "has" } else { "have" },
            named(&indefinite, |block| format!(
                "{} (smallest prior-whitened eigenvalue {})",
                block_name(&block.block, block.class.as_deref()),
                significant(block.smallest_prior_whitened_eigenvalue)
            ))
        ));
    }
    if !flagged.is_empty() {
        sentences.push(match context.nodes_per_dimension {
            None => format!(
                "{objective} adds half the log-determinant of that Hessian to the objective, a \
                 term that falls without bound as the Hessian goes singular while the marginal \
                 likelihood it approximates does not, so the objective and the estimates at this \
                 point are unreliable for {} and a fit may have followed {} here",
                if flagged.len() == 1 {
                    "that block"
                } else {
                    "those blocks"
                },
                if flagged.len() == 1 { "it" } else { "them" },
            ),
            Some(_) if floored(&context.remedy) => format!(
                "{objective} scales its nodes by that Hessian floored at the prior, so its grid \
                 is no wider than the prior along any direction, but the marginal may still be \
                 unresolved for {} at this node count",
                if flagged.len() == 1 {
                    "that block"
                } else {
                    "those blocks"
                },
            ),
            Some(_) => format!(
                "{objective} places and scales its nodes by that Hessian, so the grid is spread \
                 over a far wider region than the prior supports and the marginal may be \
                 unresolved for {} at this node count",
                if flagged.len() == 1 {
                    "that block"
                } else {
                    "those blocks"
                },
            ),
        });
        sentences.push(match &context.remedy {
            Remedy::AdaptiveQuadrature => "refit with `--agq-nodes N` \
                 (AdaptiveGaussHermiteContinuous, docs/agq.md) and compare; `mantra \
                 laplace-adequacy --agq-nodes N` measures what the grid changes for each subject"
                .to_string(),
            Remedy::MoreNodes {
                nodes_per_dimension,
                anchor: mantra_model::GridAnchor::ConditionalHessian,
            } => format!(
                "refit with a higher `--agq-nodes` than {nodes_per_dimension}, or with \
                 `--agq-anchor prior-floored` (a grid never wider than the prior, docs/agq.md \
                 \"The grid anchor\"), and compare"
            ),
            Remedy::MoreNodes {
                nodes_per_dimension,
                anchor: mantra_model::GridAnchor::PriorFloored,
            } => format!(
                "refit with a higher `--agq-nodes` than {nodes_per_dimension} and compare \
                 (docs/agq.md)"
            ),
            Remedy::QuadratureRefused { reason } => format!(
                "adaptive Gauss-Hermite quadrature is not available for this fit ({reason})"
            ),
            Remedy::NoQuadratureObjective { fitter } => {
                format!("{fitter} has no adaptive-quadrature objective to compare against")
            }
        });
    }
    let modes = &context.start_dependent_modes;
    if !modes.is_empty() {
        sentences.push(format!(
            "{} of {total_blocks} {} {} more than one conditional mode: the searches from the \
             warm start and from the prior mean end at different joint objectives, and the \
             reported point keeps the lower ({}), so {} Laplace term depends on which mode a \
             search reaches (issue #392)",
            modes.len(),
            kind.noun(total_blocks),
            if modes.len() == 1 { "has" } else { "have" },
            named(modes, |mode| format!(
                "{}: {} from the warm start, {} from the prior mean, kept the {}",
                match &mode.class {
                    Some(class) => format!("{} ({class})", mode.block),
                    None => mode.block.clone(),
                },
                significant(mode.warm_start_joint_objective),
                significant(mode.prior_mean_start_joint_objective),
                match mode.kept {
                    ModeStart::WarmStart => "warm start's",
                    ModeStart::PriorMean => "prior mean's",
                }
            )),
            if modes.len() == 1 {
                "its"
            } else {
                "each one's"
            },
        ));
    }
    if !not_audited.is_empty() {
        sentences.push(format!(
            "{} of {total_blocks} {} could not be audited: {}",
            not_audited.len(),
            kind.noun(total_blocks),
            named(not_audited, |block| format!(
                "{} ({})",
                block_name(&block.block, block.class.as_deref()),
                match block.reason {
                    NotAuditedReason::HessianRecomputeFailed =>
                        "its Hessian could not be recomputed at the reported mode",
                    NotAuditedReason::LogDeterminantMismatch =>
                        "the recomputed Hessian is not the one behind its reported term",
                }
            ))
        ));
    }
    sentences.join("; ")
}

/// Puts a finding where it goes: on the result, and among the fit's boundary diagnostics, which
/// is what every uncertainty report reads to decide whether the fit it was computed at is
/// qualified. A flagged block and a block that could not be audited both un-qualify it: the
/// objective the uncertainty describes has a term that is unreliable, or one nobody checked.
pub(crate) fn attach(
    audit: Option<ConditionalHessianAudit>,
    boundary_diagnostics: &mut Vec<String>,
) -> Option<ConditionalHessianAudit> {
    if let Some(audit) = &audit {
        boundary_diagnostics.push(audit.message.clone());
    }
    audit
}

/// The opt-in stop of a fit on its own audit (`StoppingPolicy::conditional_hessian_stop_below`):
/// what to put in the trace when the most nearly singular block of the current point is under
/// the declared eigenvalue, or not positive definite. `None` when the fit did not ask for the
/// stop or no block is under it. A block whose Hessian cannot be computed does not stop a fit;
/// the closing audit reports it.
///
/// Every fit loop calls this at the top of an iteration, before it spends a step: the start point
/// counts, and a fit that ends on its last accepted step is left to the closing audit.
pub(crate) fn stop_detail(
    config: &crate::FitConfig,
    blocks: impl FnOnce() -> Vec<BlockCurvature>,
) -> Option<String> {
    let threshold = config.stopping.conditional_hessian_stop_below?;
    let blocks = blocks();
    let (block, smallest) = blocks
        .iter()
        .filter_map(|block| Some((block, block.outcome.as_ref().ok()?)))
        .map(|(block, curvature)| {
            // A Hessian with no undamped factor is below any threshold.
            let smallest = match curvature.hessian_log_determinant {
                Some(_) => curvature.curvature.smallest(),
                None => curvature.curvature.smallest().min(0.0),
            };
            (block, smallest)
        })
        .min_by(|left, right| {
            left.1
                .total_cmp(&right.1)
                .then_with(|| left.0.block.cmp(&right.0.block))
        })?;
    (smallest < threshold || smallest <= 0.0).then(|| {
        format!(
            "{}: smallest prior-whitened eigenvalue of its conditional Hessian {}, under the \
             declared stop at {}",
            block_name(
                &block.block,
                block.class.as_ref().map(|class| class.class.as_str())
            ),
            significant(smallest),
            significant(threshold)
        )
    })
}

/// The trace entry of that stop: no step, the reason, and the block.
pub(crate) fn stop_entry(
    iteration: usize,
    objective: f64,
    gradient_norm: f64,
    trust_region_radius: Option<f64>,
    detail: String,
) -> crate::FitIteration {
    crate::FitIteration {
        iteration,
        objective,
        gradient_norm,
        step: 0.0,
        trust_region_radius,
        rejection_reason: Some(crate::IterationRejectionReason::ConditionalHessianNearlySingular),
        rejection_detail: Some(detail),
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_engine::prior_whitened_curvature::{
        BlockClass, ModeCurvature, PriorWhitenedCurvature,
    };

    fn block(
        name: &str,
        eigenvalues: &[f64],
        reported: f64,
        recomputed: Option<f64>,
    ) -> BlockCurvature {
        BlockCurvature {
            block: name.into(),
            class: None,
            reported_log_determinant: Some(reported),
            coordinate_labels: (0..eigenvalues.len()).map(|i| format!("ETA{i}")).collect(),
            outcome: Ok(ModeCurvature {
                curvature: PriorWhitenedCurvature {
                    eigenvalues: eigenvalues.to_vec(),
                    widest_direction: vec![0.5; eigenvalues.len()],
                },
                hessian_log_determinant: recomputed,
                coordinates: (0..eigenvalues.len()).collect(),
            }),
        }
    }

    fn context(remedy: Remedy, nodes: Option<usize>) -> AuditContext {
        AuditContext {
            objective: if nodes.is_some() {
                "AdaptiveGaussHermiteContinuous".into()
            } else {
                "LaplaceContinuous".into()
            },
            nodes_per_dimension: nodes,
            block_kind: BlockKind::Subject,
            blocks_without_evaluation: 0,
            remedy,
            start_dependent_modes: Vec::new(),
        }
    }

    #[test]
    fn healthy_blocks_report_nothing() {
        let blocks = [
            block("s1", &[1.2, 9.0], 3.0, Some(3.0)),
            block("s2", &[0.9, 4.0], 2.0, Some(2.0)),
        ];
        assert!(audit_blocks(&blocks, &context(Remedy::AdaptiveQuadrature, None), 0.1).is_none());
    }

    /// The flag is on the smallest eigenvalue, strictly below the threshold, and the flagged
    /// blocks come most nearly singular first.
    #[test]
    fn blocks_below_the_threshold_are_flagged_in_order() {
        let blocks = [
            block("s1", &[1.2, 9.0], 3.0, Some(3.0)),
            block("s2", &[0.05, 40.0], 2.0, Some(2.0)),
            block("s3", &[0.02, 2.0], 1.0, Some(1.0)),
            block("s4", &[0.1, 2.0], 1.0, Some(1.0)),
        ];
        let audit = audit_blocks(&blocks, &context(Remedy::AdaptiveQuadrature, None), 0.1).unwrap();
        let names: Vec<&str> = audit.flagged.iter().map(|b| b.block.as_str()).collect();
        assert_eq!(names, ["s3", "s2"]);
        assert_eq!(audit.flagged[0].finding, BlockFinding::NearlySingular);
        assert_eq!(audit.flagged[0].variance_ratio_to_prior, Some(50.0));
        assert_eq!(audit.flagged[0].widest_direction[1].coordinate, "ETA1");
        assert_eq!((audit.total_blocks, audit.audited_blocks), (4, 4));
        assert!(audit.not_audited.is_empty());
        assert!(audit.message.contains("2 of 4 subjects have"));
        assert!(audit.message.contains(
            "s3 (smallest prior-whitened eigenvalue 0.0200: the approximating Gaussian has 50.0 \
             times the prior's variance along its widest direction)"
        ));
        assert!(audit.message.contains("--agq-nodes N"));
        assert!(audit.message.starts_with("2 of 4"));
    }

    /// A Hessian with no undamped factor is the strongest finding whatever the threshold, and a
    /// reported log-determinant is not held against it.
    #[test]
    fn a_hessian_that_is_not_positive_definite_is_flagged_at_any_threshold() {
        let blocks = [
            block("g1", &[-0.3, 2.0], 5.0, None),
            block("g2", &[1e-17, 2.0], 5.0, None),
            block("g3", &[1.5, 2.0], 1.0, Some(1.0)),
        ];
        let audit = audit_blocks(
            &blocks,
            &AuditContext::structured(BlockKind::Group, "fit-group", 0),
            0.0,
        )
        .unwrap();
        assert_eq!(audit.flagged.len(), 2);
        assert!(audit
            .flagged
            .iter()
            .all(|block| block.finding == BlockFinding::NotPositiveDefinite));
        assert_eq!(audit.flagged[0].variance_ratio_to_prior, None);
        assert!(audit.message.contains("not positive definite"));
        assert!(audit.message.contains("2 of 3 groups"));
        assert!(!audit.message.contains("--agq-nodes"));
        assert!(audit
            .message
            .contains("fit-group has no adaptive-quadrature objective"));
    }

    /// Whether a Hessian is positive definite is its own Cholesky factor's to say. A block that
    /// has one is audited as positive definite even if an eigenvalue computed through its prior
    /// came out non-positive (a prior ill-conditioned enough can do that to a careless
    /// computation): it is nearly singular, not indefinite.
    #[test]
    fn a_hessian_with_a_factor_is_not_called_indefinite_on_an_eigenvalue_sign() {
        let blocks = [block("s1", &[-1.0, 2.0], 3.0, Some(3.0))];
        let audit = audit_blocks(&blocks, &context(Remedy::AdaptiveQuadrature, None), 0.3).unwrap();
        assert_eq!(audit.flagged[0].finding, BlockFinding::NearlySingular);
        assert_eq!(audit.flagged[0].variance_ratio_to_prior, None);
    }

    /// A positive definite Hessian whose log-determinant is not the reported one is another
    /// matrix: reported as not audited, never audited silently, even when it would be flagged.
    #[test]
    fn a_recomputed_hessian_that_is_not_the_reported_one_is_not_audited() {
        let blocks = [
            block("s1", &[0.01, 2.0], 3.0, Some(3.1)),
            block("s2", &[1.2, 2.0], 3.0, Some(3.0 + 1e-12)),
        ];
        let audit = audit_blocks(&blocks, &context(Remedy::AdaptiveQuadrature, None), 0.1).unwrap();
        assert!(audit.flagged.is_empty());
        assert_eq!(audit.audited_blocks, 1);
        assert_eq!(audit.not_audited.len(), 1);
        assert_eq!(audit.not_audited[0].block, "s1");
        assert_eq!(
            audit.not_audited[0].reason,
            NotAuditedReason::LogDeterminantMismatch
        );
        assert!(audit
            .message
            .contains("1 of 2 subjects could not be audited"));
        assert!(!audit.message.contains("--agq-nodes"));
    }

    /// A block whose Hessian could not be recomputed stays in the denominator and is named, as
    /// do blocks the evaluation failed.
    #[test]
    fn a_failed_recompute_and_failed_evaluations_stay_in_the_denominator() {
        let mut failed = block("s2", &[1.0], 0.0, None);
        failed.outcome = Err("ode solver failure".into());
        let blocks = [block("s1", &[1.2], 3.0, Some(3.0)), failed];
        let mut context = context(Remedy::AdaptiveQuadrature, None);
        context.blocks_without_evaluation = 3;
        let audit = audit_blocks(&blocks, &context, 0.1).unwrap();
        assert_eq!(
            (
                audit.total_blocks,
                audit.audited_blocks,
                audit.blocks_without_evaluation
            ),
            (5, 1, 3)
        );
        assert_eq!(
            audit.not_audited[0].reason,
            NotAuditedReason::HessianRecomputeFailed
        );
        assert_eq!(audit.not_audited[0].detail, "ode solver failure");
    }

    /// A mixture class is named with its posterior probability.
    #[test]
    fn a_mixture_class_is_named() {
        let mut flagged = block("s7", &[0.01, 3.0], 1.0, Some(1.0));
        flagged.class = Some(BlockClass {
            class: "slow".into(),
            posterior_probability: Some(0.25),
        });
        let audit =
            audit_blocks(&[flagged], &context(Remedy::AdaptiveQuadrature, None), 0.1).unwrap();
        assert_eq!(audit.flagged[0].class.as_deref(), Some("slow"));
        assert_eq!(audit.flagged[0].class_posterior_probability, Some(0.25));
        assert!(audit.message.contains("s7 (class slow)"));
    }

    /// The remedy names the objective the fit used and only an option that exists for it.
    #[test]
    fn the_remedy_matches_the_objective_and_the_model() {
        let blocks = [block("s1", &[0.01, 3.0], 1.0, Some(1.0))];
        let quadrature = audit_blocks(
            &blocks,
            &context(
                Remedy::MoreNodes {
                    nodes_per_dimension: 3,
                    anchor: mantra_model::GridAnchor::ConditionalHessian,
                },
                Some(3),
            ),
            0.1,
        )
        .unwrap();
        assert_eq!(quadrature.nodes_per_dimension, Some(3));
        assert!(quadrature
            .message
            .contains("AdaptiveGaussHermiteContinuous with 3 nodes per dimension"));
        assert!(quadrature.message.contains("a higher `--agq-nodes` than 3"));
        assert!(quadrature.message.contains("`--agq-anchor prior-floored`"));
        assert!(quadrature.message.contains("places and scales its nodes"));
        assert!(!quadrature.message.contains("adds half the log-determinant"));
        assert!(!quadrature.message.contains("Laplace"));

        // A floored grid is never wider than the prior; the audit does not say it is, and does not
        // offer the anchor it already has.
        let floored = audit_blocks(
            &blocks,
            &context(
                Remedy::MoreNodes {
                    nodes_per_dimension: 3,
                    anchor: mantra_model::GridAnchor::PriorFloored,
                },
                Some(3),
            ),
            0.1,
        )
        .unwrap();
        assert!(floored.message.contains("floored at the prior"));
        assert!(!floored.message.contains("far wider region"));
        assert!(!floored.message.contains("--agq-anchor"));
        assert!(floored.message.contains("a higher `--agq-nodes` than 3"));

        let refused = audit_blocks(
            &blocks,
            &context(
                Remedy::QuadratureRefused {
                    reason: "held-zero random-effect variances".into(),
                },
                None,
            ),
            0.1,
        )
        .unwrap();
        assert!(refused.message.contains("LaplaceContinuous adds half"));
        assert!(refused
            .message
            .contains("not available for this fit (held-zero random-effect variances)"));
        assert!(!refused.message.contains("refit with"));
    }

    /// More flagged blocks than the message names are all in the typed list.
    #[test]
    fn the_message_names_a_bounded_number_of_blocks() {
        let blocks: Vec<BlockCurvature> = (0..9)
            .map(|i| block(&format!("s{i}"), &[0.01 + 0.001 * i as f64], 1.0, Some(1.0)))
            .collect();
        let audit = audit_blocks(&blocks, &context(Remedy::AdaptiveQuadrature, None), 0.1).unwrap();
        assert_eq!(audit.flagged.len(), 9);
        assert!(audit.message.contains("s4 ("));
        assert!(!audit.message.contains("s5 ("));
        assert!(audit.message.contains("4 more"));
    }

    fn stopping_below(threshold: Option<f64>) -> crate::FitConfig {
        crate::FitConfig {
            stopping: crate::StoppingPolicy {
                conditional_hessian_stop_below: threshold,
                ..Default::default()
            },
            ..Default::default()
        }
    }

    /// The stop names the most nearly singular block, only when asked and only under the
    /// declared value; a fit that did not ask does not even list its blocks.
    #[test]
    fn the_stop_is_opt_in_and_names_the_most_nearly_singular_block() {
        let blocks = || {
            vec![
                block("s1", &[1.2, 9.0], 3.0, Some(3.0)),
                block("s2", &[0.05, 40.0], 2.0, Some(2.0)),
                block("s3", &[0.02, 2.0], 1.0, Some(1.0)),
            ]
        };
        assert_eq!(
            stop_detail(&stopping_below(None), || panic!("not asked")),
            None
        );
        assert_eq!(stop_detail(&stopping_below(Some(0.02)), blocks), None);
        assert_eq!(
            stop_detail(&stopping_below(Some(0.3)), blocks).as_deref(),
            Some(
                "s3: smallest prior-whitened eigenvalue of its conditional Hessian 0.0200, \
                 under the declared stop at 0.300"
            )
        );
        assert_eq!(stop_detail(&stopping_below(Some(0.3)), Vec::new), None);
    }

    /// A Hessian with no undamped factor stops a fit at any declared value, zero included; a
    /// block whose Hessian could not be computed does not, and is left to the closing audit.
    #[test]
    fn the_stop_takes_an_indefinite_hessian_and_leaves_a_failed_recompute() {
        let mut failed = block("s0", &[1e-9], 0.0, Some(0.0));
        failed.outcome = Err("ode solver failure".into());
        let healthy = block("s1", &[1.2], 3.0, Some(3.0));
        assert_eq!(
            stop_detail(&stopping_below(Some(0.3)), || vec![
                failed.clone(),
                healthy.clone()
            ]),
            None
        );
        let indefinite = block("g1", &[0.7, 2.0], 5.0, None);
        let detail = stop_detail(&stopping_below(Some(0.0)), || {
            vec![failed.clone(), healthy.clone(), indefinite]
        })
        .unwrap();
        assert!(detail.starts_with("g1: "), "{detail}");
    }

    #[test]
    fn numbers_in_the_message_carry_three_significant_digits() {
        for (value, text) in [
            (0.018037, "0.0180"),
            (55.443, "55.4"),
            (1.26, "1.26"),
            (1234.6, "1235"),
            (-0.3, "-0.300"),
            (1e-17, "1.00e-17"),
            (2.5e7, "2.50e7"),
        ] {
            assert_eq!(significant(value), text);
        }
    }

    #[test]
    fn the_finding_round_trips_and_omits_what_it_does_not_have() {
        let blocks = [block("s1", &[0.01, 3.0], 1.0, Some(1.0))];
        let audit = audit_blocks(&blocks, &context(Remedy::AdaptiveQuadrature, None), 0.1).unwrap();
        let json = serde_json::to_value(&audit).unwrap();
        assert!(json.get("nodes_per_dimension").is_none());
        assert!(json["flagged"][0].get("class").is_none());
        assert_eq!(json["block_kind"], "subject");
        assert_eq!(json["flagged"][0]["finding"], "nearly_singular");
        let back: ConditionalHessianAudit = serde_json::from_value(json).unwrap();
        assert_eq!(back, audit);
    }
}

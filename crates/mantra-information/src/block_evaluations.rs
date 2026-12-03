//! What a population evaluation says of its Laplace blocks, and the one wording every reader of
//! it reports through (issues #276, #283).
//!
//! An evaluation reads each block by a mode search and a factorization of the block's Hessian
//! where the search ends. Three things can happen to a block short of an exact evaluation at a
//! converged mode.
//!
//! - **Its Hessian has no Cholesky factor where the search ended.** The block then has no
//!   Laplace term and the evaluation fails by name (`mantra_engine`'s `no_laplace_term`). It is
//!   not an evaluation anything uses, and is not counted here.
//! - **Its search stopped before it converged**, at a point where the Hessian does have a
//!   factor. The evaluation returns a number: a Laplace term read away from the block's mode,
//!   biased by an amount nothing bounds.
//! - **Its elimination needed a shift.** A closure eliminates the latent vector with its own
//!   factor of a Hessian the engine has just factored as it stands; a shift there is rounding at
//!   a Hessian on the edge of having a factor (issue #143). It changes the closure's gradient and
//!   Hessian, never its objective, whose Laplace term is the unshifted factor's.
//!
//! One collector ([`BlockEvaluations`]) and one function ([`report`]) serve every reader. They
//! differ only in what an evaluation is and what it is used for ([`BlockReader`]):
//!
//! | Reader | Reads | Records |
//! |---|---|---|
//! | the four structured fitters | objective, gradient, Hessian | stopped-short searches, shifted eliminations |
//! | the Monte Carlo score information | each replicate's score | the same |
//! | uncertainty draws, SIR, explore, geometry | the objective only | stopped-short searches ([`BlockEvaluation::of_search`]) |
//!
//! A reader of the objective alone records only the mode search behind it: the shift an
//! elimination needed and the re-solves behind a log-determinant gradient do not enter the value
//! it reads. The single-level fitters report the same two facts by subject through their own
//! `finalize_result`, from the same phrases ([`REQUIRED_DAMPING`], [`REGULARIZED_NOT_EXACT`],
//! [`UNCONVERGED_SEARCH`]).

use crate::latent_elimination::BlockRegularization;
use mantra_types::math;
use mantra_types::{Diagnostic, Status};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// The phrases every block report and the single-level fitters' report share.
pub const REQUIRED_DAMPING: &str = "required damping to keep";
pub const REGULARIZED_NOT_EXACT: &str = "regularized rather than exact";
pub const UNCONVERGED_SEARCH: &str = "had at least one unconverged conditional-mode";

/// What one Laplace block of an evaluation is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BlockKind {
    /// One subject's random effects.
    Subject,
    /// One mixture class's term of one subject's marginal, under a `population_mixture`: each
    /// class has its own mode, its own Hessian and, where it overrides it, its own `Omega`.
    SubjectMixtureClass,
    /// One subject's `[eta; kappa; period]` latent vector.
    SubjectWithOccasions,
    /// One group's `[kappa_g; eta..]`.
    Group,
    /// One group's `[kappa_g; latent..]` over occasion-aware members.
    GroupWithOccasions,
    /// One top-level unit of a group chain, `[hub; eta..]`.
    GroupChainUnit,
    /// One segmentation's term of one subject's segmented marginal (issue #293): its own
    /// `[eta; kappa_0; ...]` latent vector, mode and Hessian.
    SubjectSegmentation,
}

impl BlockKind {
    pub fn noun(self, count: usize) -> &'static str {
        match (self, count == 1) {
            (Self::Subject | Self::SubjectWithOccasions, true) => "subject",
            (Self::Subject | Self::SubjectWithOccasions, false) => "subjects",
            (Self::SubjectMixtureClass, true) => "subject-class term",
            (Self::SubjectMixtureClass, false) => "subject-class terms",
            (Self::Group | Self::GroupWithOccasions, true) => "group",
            (Self::Group | Self::GroupWithOccasions, false) => "groups",
            (Self::GroupChainUnit, true) => "group-chain unit",
            (Self::GroupChainUnit, false) => "group-chain units",
            (Self::SubjectSegmentation, true) => "subject-segmentation term",
            (Self::SubjectSegmentation, false) => "subject-segmentation terms",
        }
    }
}

/// Three significant digits, in scientific notation outside `[1e-4, 1e6)`.
pub fn significant(value: f64) -> String {
    let magnitude = value.abs();
    if !value.is_finite() || magnitude == 0.0 {
        return format!("{value}");
    }
    if !(1e-4..1e6).contains(&magnitude) {
        return format!("{value:.2e}");
    }
    let decimals = (2 - math::log10(magnitude).floor() as i32).max(0) as usize;
    format!("{value:.decimals$}")
}

/// At most this many blocks are named in a sentence; the typed lists hold all of them.
const NAMED_IN_MESSAGE: usize = 5;

/// The first [`NAMED_IN_MESSAGE`] items by `name`, then how many more.
pub fn named<T>(items: &[T], name: impl Fn(&T) -> String) -> String {
    let mut names: Vec<String> = items.iter().take(NAMED_IN_MESSAGE).map(name).collect();
    if items.len() > NAMED_IN_MESSAGE {
        names.push(format!("{} more", items.len() - NAMED_IN_MESSAGE));
    }
    names.join(", ")
}

/// What one population evaluation says of one block.
#[derive(Debug, Clone, PartialEq)]
pub struct BlockEvaluation {
    pub block: String,
    /// The diagonal shift the factor a closure eliminated the block's latent vector with
    /// needed, in the basis where the block's priors are the identity; `0.0` where the factor
    /// was the Hessian's own, and for an evaluation that eliminates nothing.
    pub damping: f64,
    /// A mode search behind the block's terms stopped before it converged.
    pub unconverged: bool,
}

impl BlockEvaluation {
    /// A block of a closure: its mode search, the re-solves behind its log-determinant
    /// gradient, and the shift its elimination needed.
    pub fn of_closure(block: &str, converged: bool, regularization: &BlockRegularization) -> Self {
        Self {
            block: block.to_string(),
            damping: regularization.latent_hessian_damping,
            unconverged: !converged || regularization.logdet_gradient_unconverged > 0,
        }
    }

    /// A block read for its objective alone: the mode search behind its Laplace term, which is
    /// all of the evaluation that enters the value.
    pub fn of_search(block: &str, converged: bool) -> Self {
        Self {
            block: block.to_string(),
            damping: 0.0,
            unconverged: !converged,
        }
    }

    /// The same block with its searches' convergence left out of the count: an evaluation whose
    /// searches are capped by declaration (the occasion fitter's inexact-inner treatment), where
    /// stopping short is the treatment and the result's `optimizer` names the cap.
    pub fn with_declared_cap(mut self) -> Self {
        self.unconverged = false;
        self
    }

    /// Nothing to report of this block.
    pub fn is_quiet(&self) -> bool {
        self.damping == 0.0 && !self.unconverged
    }
}

/// A population objective and what its evaluation says of each block: what a reader of the
/// objective alone takes from an evaluation (issue #283).
#[derive(Debug, Clone, PartialEq)]
pub struct ObjectiveEvaluation {
    pub objective: f64,
    pub blocks: Vec<BlockEvaluation>,
}

impl ObjectiveEvaluation {
    /// The blocks whose mode search stopped short, by name, in evaluation order.
    pub fn unconverged_blocks(&self) -> Vec<String> {
        self.blocks
            .iter()
            .filter(|block| block.unconverged)
            .map(|block| block.block.clone())
            .collect()
    }

    /// Every block's search converged.
    pub fn is_quiet(&self) -> bool {
        self.blocks.iter().all(BlockEvaluation::is_quiet)
    }
}

/// The subjects of a single-level evaluation, read for its objective.
pub fn of_population_evaluation(
    evaluation: &mantra_engine::PopulationEvaluation,
) -> Vec<BlockEvaluation> {
    evaluation
        .subjects
        .iter()
        .map(|subject| BlockEvaluation::of_search(&subject.subject.0, subject.converged))
        .collect()
}

/// The subjects of an occasion-aware evaluation, read for its objective. A subject that failed
/// leaves the evaluation without a value, and is not a block of one.
pub fn of_occasion_evaluation(
    evaluation: &mantra_engine::occasion_population::OccasionPopulationEvaluation,
) -> Vec<BlockEvaluation> {
    evaluation
        .subjects
        .iter()
        .filter_map(|outcome| match outcome {
            mantra_engine::occasion_population::OccasionSubjectOutcome::Evaluated(subject) => Some(
                BlockEvaluation::of_search(&subject.subject.0, subject.converged),
            ),
            mantra_engine::occasion_population::OccasionSubjectOutcome::Failed(_) => None,
        })
        .collect()
}

/// The blocks of a closure population: all of what the closure computed, or what its objective
/// alone read.
macro_rules! closure_blocks {
    ($closure:ty, $blocks:ident, |$block:ident| $label:expr) => {
        impl $closure {
            /// What this evaluation says of each block: its mode search, the re-solves behind
            /// its log-determinant gradient, and the shift its elimination needed.
            pub fn block_evaluations(&self) -> Vec<BlockEvaluation> {
                self.$blocks
                    .iter()
                    .map(|$block| {
                        BlockEvaluation::of_closure(
                            $label,
                            $block.converged,
                            &$block.regularization,
                        )
                    })
                    .collect()
            }

            /// What this evaluation's objective says of each block: its mode search alone.
            pub fn objective_block_evaluations(&self) -> Vec<BlockEvaluation> {
                self.$blocks
                    .iter()
                    .map(|$block| BlockEvaluation::of_search($label, $block.converged))
                    .collect()
            }
        }
    };
}

closure_blocks!(crate::OccasionPopulationClosure, subjects, |block| &block
    .subject
    .0);
closure_blocks!(crate::GroupPopulationClosure, group_closures, |block| {
    &block.group_label
});
closure_blocks!(
    crate::GroupOccasionPopulationClosure,
    group_closures,
    |block| &block.group_label
);
closure_blocks!(crate::GroupChainPopulationClosure, unit_closures, |block| {
    &block.root_label
});

impl crate::population_conditional_nll_closure::PopulationLaplaceAdjointGradient {
    /// What this evaluation says of each subject: its mode search, and the shift its joint
    /// Hessian block needed.
    pub fn block_evaluations(&self) -> Vec<BlockEvaluation> {
        self.subjects
            .iter()
            .map(|subject| BlockEvaluation {
                block: subject.subject.0.clone(),
                damping: subject.eta_hessian_damping,
                unconverged: !subject.converged,
            })
            .collect()
    }
}

impl crate::mixture_information::PopulationMixtureClosure {
    /// What this evaluation says of each subject: whether any class's mode search stopped short,
    /// and the shift its Hessian needed.
    pub fn block_evaluations(&self) -> Vec<BlockEvaluation> {
        self.hessian
            .subjects
            .iter()
            .map(|subject| BlockEvaluation {
                block: subject.subject.0.clone(),
                damping: subject.damping,
                unconverged: self.unconverged_subjects.contains(&subject.subject),
            })
            .collect()
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
struct Tally {
    damped_evaluations: usize,
    largest_damping: f64,
    unconverged_evaluations: usize,
}

/// The collector: one per reader, fed after each population evaluation returns. It serializes
/// so that a checkpointed run carries what its evaluations said so far (issue #304).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct BlockEvaluations {
    block_evaluations: usize,
    /// The blocks with something to report, by name.
    blocks: BTreeMap<String, Tally>,
}

impl BlockEvaluations {
    /// One population evaluation's blocks.
    pub fn record(&mut self, evaluation: impl IntoIterator<Item = BlockEvaluation>) {
        for block in evaluation {
            self.block_evaluations += 1;
            if !block.is_quiet() {
                let tally = self.blocks.entry(block.block).or_default();
                if block.damping > 0.0 {
                    tally.damped_evaluations += 1;
                    tally.largest_damping = tally.largest_damping.max(block.damping);
                }
                tally.unconverged_evaluations += usize::from(block.unconverged);
            }
        }
    }

    /// One evaluation known only by how many blocks it had and which of them stopped short: what
    /// a reader that keeps the names alone, such as an exploration's point table, can record.
    pub fn record_unconverged(&mut self, blocks: usize, unconverged: &[String]) {
        self.block_evaluations += blocks;
        for block in unconverged {
            self.blocks
                .entry(block.clone())
                .or_default()
                .unconverged_evaluations += 1;
        }
    }

    /// A reader's record, as though its evaluations had been recorded here: what a caller that
    /// reads several records (a fit's Monte Carlo metric, assembled at many iterates) sums.
    pub fn merge_report(&mut self, record: &BlockEvaluationReport) {
        self.block_evaluations += record.block_evaluations;
        for block in &record.blocks {
            let tally = self.blocks.entry(block.block.clone()).or_default();
            tally.damped_evaluations += block.damped_evaluations;
            tally.largest_damping = tally.largest_damping.max(block.largest_damping);
            tally.unconverged_evaluations += block.unconverged_evaluations;
        }
    }

    /// Another collector's evaluations, as though they had been recorded here.
    pub fn merge(&mut self, other: &Self) {
        self.block_evaluations += other.block_evaluations;
        for (block, tally) in &other.blocks {
            let mine = self.blocks.entry(block.clone()).or_default();
            mine.damped_evaluations += tally.damped_evaluations;
            mine.largest_damping = mine.largest_damping.max(tally.largest_damping);
            mine.unconverged_evaluations += tally.unconverged_evaluations;
        }
    }

    /// No block recorded so far was damped or stopped short.
    pub fn is_quiet(&self) -> bool {
        self.blocks.is_empty()
    }
}

/// One block of a [`BlockEvaluationReport`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EvaluatedBlock {
    pub block: String,
    /// Evaluations in which a closure eliminated the block's latent vector through a shifted
    /// factor.
    #[serde(default, skip_serializing_if = "mantra_types::omit::none")]
    pub damped_evaluations: usize,
    /// The largest shift, in the basis where the block's priors are the identity: a multiple of
    /// the prior's own curvature.
    #[serde(default, skip_serializing_if = "mantra_types::omit::zero")]
    pub largest_damping: f64,
    /// Whether the block is still damped at the point the reader reports.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub damped_at_the_reported_point: bool,
    /// Evaluations in which a mode search behind the block's terms stopped short.
    #[serde(default, skip_serializing_if = "mantra_types::omit::none")]
    pub unconverged_evaluations: usize,
    /// Whether the block's mode search is still unconverged at the point the reader reports.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub unconverged_at_the_reported_point: bool,
}

/// What a reader's evaluations said of their blocks (issues #276, #283). Present only when a
/// block was damped or its search stopped short in an evaluation the reader used; absent means
/// none was, in any of them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BlockEvaluationReport {
    pub block_kind: BlockKind,
    /// Blocks the reader's population has.
    pub total_blocks: usize,
    /// Blocks evaluated, summed over every population evaluation whose value the reader used.
    /// For a fit: the start, every trial that evaluated (adopted or refused), and each closure
    /// the fitter takes apart from its objective.
    pub block_evaluations: usize,
    /// Of those, the ones in which a closure eliminated the block's latent vector through a
    /// shifted factor, so that its conditional gradient and Hessian are the shifted block's. (A
    /// block's Laplace term is never read from one: such an evaluation has no value.)
    pub damped_block_evaluations: usize,
    /// The largest shift, in the basis where the block's priors are the identity.
    #[serde(default, skip_serializing_if = "mantra_types::omit::zero")]
    pub largest_damping: f64,
    /// Of `block_evaluations`, the ones in which a mode search behind the block's terms (its
    /// own, or a re-solve behind its log-determinant gradient) stopped before it converged, at
    /// a point where the block's Hessian has a factor. A search capped by a fit's own declared
    /// treatment is not counted.
    pub unconverged_block_evaluations: usize,
    /// Every block either happened to, by name.
    pub blocks: Vec<EvaluatedBlock>,
    /// The sentences this record adds to the reader's diagnostics.
    pub messages: Vec<String>,
}

/// Who read the evaluations, which says what they were and what they were used for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockReader {
    /// A structured fit: the start, its trials and its closures.
    Fit,
    /// A draw-based uncertainty report: the fitted point and each draw.
    UncertaintyDraws,
    /// Sampling importance resampling: the fitted point and each candidate.
    SirCandidates,
    /// A surface exploration: the evaluation behind the anchor and behind each point.
    Exploration,
    /// A geometry analysis: the analysed point, its probes and its curvature evaluations.
    Geometry,
    /// A Monte Carlo score information: each simulated replicate's score.
    MonteCarloInformation,
    /// A score test (issue #85): the score and observed Hessian at the null point.
    ScoreTest,
    /// A population search (issue #306): the evaluation behind each candidate of the search.
    GlobalSearch,
}

impl BlockReader {
    /// When the blocks were evaluated, completing "had at least one unconverged
    /// conditional-mode search during ...".
    fn searched(self) -> &'static str {
        match self {
            Self::Fit => "an evaluation of the objective, gradient or Hessian while fitting",
            Self::UncertaintyDraws => {
                "an evaluation of the objective at the fitted point or an uncertainty draw"
            }
            Self::SirCandidates => {
                "an evaluation of the objective at the fitted point or a SIR candidate"
            }
            Self::Exploration => {
                "the evaluation of the objective behind the anchor or a point of this exploration"
            }
            Self::Geometry => "an evaluation of the objective in this geometry analysis",
            Self::MonteCarloInformation => {
                "an evaluation of a simulated replicate's score for the Monte Carlo information"
            }
            Self::ScoreTest => "the evaluation of the score and observed Hessian at the null point",
            Self::GlobalSearch => {
                "the evaluation of the objective behind a candidate of this search"
            }
        }
    }

    /// What may be inexact for it.
    fn unconverged_consequence(self) -> &'static str {
        match self {
            Self::Fit => {
                "objective values and step directions computed from those evaluations may be \
                 inexact"
            }
            Self::UncertaintyDraws => {
                "objective values and dOFV computed from those evaluations may be inexact"
            }
            Self::SirCandidates => {
                "objective values, dOFV and importance weights computed from those evaluations \
                 may be inexact"
            }
            Self::Exploration => "the values of those points may be inexact",
            Self::Geometry => {
                "objective values computed from those evaluations, and the probe and curvature \
                 results read from them, may be inexact"
            }
            Self::MonteCarloInformation => {
                "the scores computed from those evaluations, and the information averaged from \
                 them, may be inexact"
            }
            Self::ScoreTest => {
                "the score, the information and the statistics read from them may be inexact"
            }
            Self::GlobalSearch => {
                "the values of those candidates were not ranked; each is a failed candidate"
            }
        }
    }

    /// When an elimination was shifted, completing "required damping to keep the joint latent
    /// Hessian numerically positive definite ...".
    fn eliminated(self) -> &'static str {
        match self {
            Self::Fit => {
                "when a gradient/Hessian evaluation eliminated the latent vector while fitting"
            }
            Self::MonteCarloInformation => {
                "when a simulated replicate's score eliminated the latent vector for the Monte \
                 Carlo information"
            }
            Self::ScoreTest => {
                "when the score and observed Hessian at the null point eliminated the latent \
                 vector"
            }
            // An objective reader records no elimination; the wording is there for a record
            // merged from one that does.
            Self::UncertaintyDraws
            | Self::SirCandidates
            | Self::Exploration
            | Self::Geometry
            | Self::GlobalSearch => "when an evaluation eliminated the latent vector",
        }
    }

    /// What the shifted curvature fed.
    fn damped_target(self) -> &'static str {
        match self {
            Self::Fit => "to those steps",
            Self::MonteCarloInformation => "to those scores",
            Self::ScoreTest => "to the score test",
            Self::UncertaintyDraws
            | Self::SirCandidates
            | Self::Exploration
            | Self::Geometry
            | Self::GlobalSearch => "to those evaluations",
        }
    }

    /// The point the reader reports, where a block may still be so; `None` for a reader with no
    /// such point.
    fn reported_point(self) -> Option<&'static str> {
        match self {
            Self::Fit | Self::UncertaintyDraws | Self::SirCandidates => Some("the fitted point"),
            Self::Exploration => Some("the anchor"),
            Self::Geometry => Some("the analysed point"),
            Self::MonteCarloInformation => None,
            Self::ScoreTest => Some("the null point"),
            Self::GlobalSearch => Some("the reported point"),
        }
    }
}

fn times(count: usize) -> String {
    format!(
        "{count} {}",
        if count == 1 {
            "evaluation"
        } else {
            "evaluations"
        }
    )
}

/// Turns a reader's collector into its record and its sentences: nothing where no block was
/// damped or stopped short. `reported` is the population evaluation at the point the reader
/// reports, which says whether a block the record names is still so there.
pub fn report(
    evaluations: &BlockEvaluations,
    kind: BlockKind,
    total_blocks: usize,
    reported: &[BlockEvaluation],
    reader: BlockReader,
) -> Option<BlockEvaluationReport> {
    if evaluations.blocks.is_empty() {
        return None;
    }
    let at_the_reported_point = |block: &str, what: fn(&BlockEvaluation) -> bool| {
        reported
            .iter()
            .any(|evaluation| evaluation.block == block && what(evaluation))
    };
    let blocks: Vec<EvaluatedBlock> = evaluations
        .blocks
        .iter()
        .map(|(block, tally)| EvaluatedBlock {
            block: block.clone(),
            damped_evaluations: tally.damped_evaluations,
            largest_damping: tally.largest_damping,
            damped_at_the_reported_point: at_the_reported_point(block, |e| e.damping > 0.0),
            unconverged_evaluations: tally.unconverged_evaluations,
            unconverged_at_the_reported_point: at_the_reported_point(block, |e| e.unconverged),
        })
        .collect();
    let block_evaluations = evaluations.block_evaluations;
    let still = |count: usize, state: &str| match reader.reported_point() {
        Some(point) => match count {
            0 => format!("; none of them is {state} at {point}"),
            1 => format!("; 1 of them is {state} at {point} too"),
            n => format!("; {n} of them are {state} at {point} too"),
        },
        None => String::new(),
    };

    let mut messages = Vec::new();
    // Most damped first, then by name.
    let mut damped: Vec<&EvaluatedBlock> = blocks
        .iter()
        .filter(|block| block.damped_evaluations > 0)
        .collect();
    damped.sort_by(|a, b| {
        b.largest_damping
            .total_cmp(&a.largest_damping)
            .then_with(|| a.block.cmp(&b.block))
    });
    let damped_block_evaluations: usize = damped.iter().map(|b| b.damped_evaluations).sum();
    let largest_damping = damped
        .iter()
        .map(|block| block.largest_damping)
        .fold(0.0, f64::max);
    if !damped.is_empty() {
        messages.push(format!(
            "{} of {total_blocks} {} {REQUIRED_DAMPING} the joint latent Hessian numerically \
             positive definite {}: {}; {damped_block_evaluations} of {block_evaluations} block \
             evaluations in all; the curvature contribution of {} {} was \
             {REGULARIZED_NOT_EXACT}{}",
            damped.len(),
            kind.noun(total_blocks),
            reader.eliminated(),
            named(&damped, |block| format!(
                "{} ({}, largest damping {})",
                block.block,
                times(block.damped_evaluations),
                significant(block.largest_damping)
            )),
            if damped.len() == 1 {
                "that block"
            } else {
                "those blocks"
            },
            reader.damped_target(),
            still(
                damped
                    .iter()
                    .filter(|block| block.damped_at_the_reported_point)
                    .count(),
                "damped"
            ),
        ));
    }
    // Most often first, then by name.
    let mut unconverged: Vec<&EvaluatedBlock> = blocks
        .iter()
        .filter(|block| block.unconverged_evaluations > 0)
        .collect();
    unconverged.sort_by(|a, b| {
        b.unconverged_evaluations
            .cmp(&a.unconverged_evaluations)
            .then_with(|| a.block.cmp(&b.block))
    });
    let unconverged_block_evaluations: usize =
        unconverged.iter().map(|b| b.unconverged_evaluations).sum();
    if !unconverged.is_empty() {
        messages.push(format!(
            "{} of {total_blocks} {} {UNCONVERGED_SEARCH} search during {}: {}; \
             {unconverged_block_evaluations} of {block_evaluations} block evaluations in all; \
             {}{}",
            unconverged.len(),
            kind.noun(total_blocks),
            reader.searched(),
            named(&unconverged, |block| format!(
                "{} ({})",
                block.block,
                times(block.unconverged_evaluations)
            )),
            reader.unconverged_consequence(),
            still(
                unconverged
                    .iter()
                    .filter(|block| block.unconverged_at_the_reported_point)
                    .count(),
                "unconverged"
            ),
        ));
    }
    Some(BlockEvaluationReport {
        block_kind: kind,
        total_blocks,
        block_evaluations,
        damped_block_evaluations,
        largest_damping,
        unconverged_block_evaluations,
        blocks,
        messages,
    })
}

/// The record's sentences as typed diagnostics, for a reader that reports through
/// [`Diagnostic`]s: one warning per sentence, naming every block it covers.
pub fn diagnostics(report: &BlockEvaluationReport) -> Vec<Diagnostic> {
    let mut diagnostics = Vec::new();
    let mut messages = report.messages.iter();
    let blocks = |what: fn(&EvaluatedBlock) -> bool| {
        report
            .blocks
            .iter()
            .filter(|block| what(block))
            .map(|block| block.block.as_str())
            .collect::<Vec<_>>()
            .join(",")
    };
    // `report` writes the damping sentence first, and each only where it has a block.
    for (code, has, members) in [
        (
            "laplace_block_elimination_damped",
            report.damped_block_evaluations > 0,
            blocks(|block| block.damped_evaluations > 0),
        ),
        (
            "laplace_block_search_unconverged",
            report.unconverged_block_evaluations > 0,
            blocks(|block| block.unconverged_evaluations > 0),
        ),
    ] {
        if !has {
            continue;
        }
        let Some(message) = messages.next() else {
            break;
        };
        diagnostics.push(Diagnostic {
            code: code.into(),
            status: Status::Warning,
            message: message.clone(),
            context: [("blocks".to_string(), members)].into_iter().collect(),
        });
    }
    diagnostics
}

#[cfg(test)]
mod tests {
    use super::*;

    fn evaluation(block: &str, damping: f64, unconverged: bool) -> BlockEvaluation {
        BlockEvaluation {
            block: block.into(),
            damping,
            unconverged,
        }
    }

    /// A reader none of whose evaluations had anything to say reports nothing.
    #[test]
    fn a_quiet_reader_has_no_record() {
        let mut evaluations = BlockEvaluations::default();
        for _ in 0..7 {
            evaluations.record(["a", "b", "c"].map(|block| evaluation(block, 0.0, false)));
        }
        assert_eq!(evaluations.block_evaluations, 21);
        assert!(evaluations.is_quiet());
        for reader in READERS {
            assert_eq!(report(&evaluations, BlockKind::Group, 3, &[], reader), None);
        }
    }

    const READERS: [BlockReader; 7] = [
        BlockReader::Fit,
        BlockReader::UncertaintyDraws,
        BlockReader::SirCandidates,
        BlockReader::Exploration,
        BlockReader::Geometry,
        BlockReader::MonteCarloInformation,
        BlockReader::GlobalSearch,
    ];

    fn three_evaluations() -> (BlockEvaluations, [BlockEvaluation; 3]) {
        let mut evaluations = BlockEvaluations::default();
        // Start: `odd` damped and unconverged, `b` unconverged.
        evaluations.record([
            evaluation("a", 0.0, false),
            evaluation("b", 0.0, true),
            evaluation("odd", 0.7, true),
        ]);
        // A trial: `odd` damped by less, converged.
        evaluations.record([
            evaluation("a", 0.0, false),
            evaluation("b", 0.0, false),
            evaluation("odd", 0.3, false),
        ]);
        // The reported point: `b` unconverged again, nothing damped.
        let reported = [
            evaluation("a", 0.0, false),
            evaluation("b", 0.0, true),
            evaluation("odd", 0.0, false),
        ];
        evaluations.record(reported.clone());
        (evaluations, reported)
    }

    /// The record counts each block's evaluations, keeps the largest damping, says what is still
    /// so at the reported point, and words a fit's two sentences as the single-level fitters do.
    #[test]
    fn the_record_counts_by_block_and_says_what_is_left_at_the_reported_point() {
        let (evaluations, reported) = three_evaluations();
        let record = report(
            &evaluations,
            BlockKind::Group,
            3,
            &reported,
            BlockReader::Fit,
        )
        .unwrap();
        assert_eq!(record.block_kind, BlockKind::Group);
        assert_eq!(
            (
                record.total_blocks,
                record.block_evaluations,
                record.damped_block_evaluations,
                record.unconverged_block_evaluations,
                record.largest_damping
            ),
            (3, 9, 2, 3, 0.7)
        );
        assert_eq!(
            record.blocks,
            [
                EvaluatedBlock {
                    block: "b".into(),
                    damped_evaluations: 0,
                    largest_damping: 0.0,
                    damped_at_the_reported_point: false,
                    unconverged_evaluations: 2,
                    unconverged_at_the_reported_point: true,
                },
                EvaluatedBlock {
                    block: "odd".into(),
                    damped_evaluations: 2,
                    largest_damping: 0.7,
                    damped_at_the_reported_point: false,
                    unconverged_evaluations: 1,
                    unconverged_at_the_reported_point: false,
                },
            ]
        );
        assert_eq!(
            record.messages,
            [
                "1 of 3 groups required damping to keep the joint latent Hessian numerically \
                 positive definite when a gradient/Hessian evaluation eliminated the latent \
                 vector while fitting: odd (2 evaluations, largest damping 0.700); 2 of 9 block \
                 evaluations in all; the curvature contribution of that block to those steps \
                 was regularized rather than exact; none of them is damped at the fitted point",
                "2 of 3 groups had at least one unconverged conditional-mode search during an \
                 evaluation of the objective, gradient or Hessian while fitting: b (2 \
                 evaluations), odd (1 evaluation); 3 of 9 block evaluations in all; objective \
                 values and step directions computed from those evaluations may be inexact; 1 of \
                 them is unconverged at the fitted point too",
            ]
        );
        // A record with nothing damped writes no damping, and reads back.
        let json = serde_json::to_value(&record).unwrap();
        assert!(json["blocks"][0].get("largest_damping").is_none());
        assert!(json["blocks"][0].get("damped_evaluations").is_none());
        assert_eq!(json["blocks"][0]["unconverged_at_the_reported_point"], true);
        assert!(json["blocks"][1]
            .get("unconverged_at_the_reported_point")
            .is_none());
        assert_eq!(
            serde_json::from_value::<BlockEvaluationReport>(json).unwrap(),
            record
        );
    }

    /// Every reader counts the same record and words the same two sentences, naming what it
    /// read and the point it reports; the Monte Carlo information has no such point.
    #[test]
    fn each_reader_words_the_same_record_for_what_it_read() {
        let (evaluations, reported) = three_evaluations();
        let fit = report(
            &evaluations,
            BlockKind::Group,
            3,
            &reported,
            BlockReader::Fit,
        )
        .unwrap();
        for (reader, searched, point) in [
            (
                BlockReader::UncertaintyDraws,
                "during an evaluation of the objective at the fitted point or an uncertainty \
                 draw: b (2 evaluations), odd (1 evaluation); 3 of 9 block evaluations in all; \
                 objective values and dOFV computed from those evaluations may be inexact",
                Some("at the fitted point"),
            ),
            (
                BlockReader::SirCandidates,
                "during an evaluation of the objective at the fitted point or a SIR candidate:",
                Some("at the fitted point"),
            ),
            (
                BlockReader::Exploration,
                "during the evaluation of the objective behind the anchor or a point of this \
                 exploration:",
                Some("at the anchor"),
            ),
            (
                BlockReader::Geometry,
                "during an evaluation of the objective in this geometry analysis:",
                Some("at the analysed point"),
            ),
            (
                BlockReader::MonteCarloInformation,
                "during an evaluation of a simulated replicate's score for the Monte Carlo \
                 information:",
                None,
            ),
            (
                BlockReader::GlobalSearch,
                "during the evaluation of the objective behind a candidate of this search: b (2 \
                 evaluations), odd (1 evaluation); 3 of 9 block evaluations in all; the values \
                 of those candidates were not ranked; each is a failed candidate",
                Some("at the reported point"),
            ),
        ] {
            let record = report(&evaluations, BlockKind::Group, 3, &reported, reader).unwrap();
            assert_eq!(
                (record.blocks.clone(), record.block_evaluations),
                (fit.blocks.clone(), fit.block_evaluations)
            );
            let [damped, unconverged] = &record.messages[..] else {
                panic!("{reader:?}: {:?}", record.messages)
            };
            assert!(
                damped.starts_with("1 of 3 groups required damping to keep the joint latent"),
                "{damped}"
            );
            assert!(
                unconverged.starts_with(
                    "2 of 3 groups had at least one unconverged conditional-mode search"
                ),
                "{unconverged}"
            );
            assert!(unconverged.contains(searched), "{reader:?}: {unconverged}");
            match point {
                Some(point) => {
                    assert!(
                        unconverged.ends_with(&format!("1 of them is unconverged {point} too")),
                        "{unconverged}"
                    );
                    assert!(damped.ends_with(&format!("none of them is damped {point}")));
                }
                None => {
                    assert!(unconverged.ends_with("may be inexact"), "{unconverged}");
                    assert!(
                        damped.ends_with("regularized rather than exact"),
                        "{damped}"
                    );
                }
            }
        }
    }

    /// At most five blocks are named in a sentence; the record lists all of them.
    #[test]
    fn a_sentence_names_five_blocks_and_counts_the_rest() {
        let mut evaluations = BlockEvaluations::default();
        evaluations.record((0..8).map(|i| evaluation(&format!("g{i}"), 1.0 + i as f64, false)));
        let record = report(
            &evaluations,
            BlockKind::GroupChainUnit,
            8,
            &[],
            BlockReader::Fit,
        )
        .unwrap();
        assert_eq!(record.blocks.len(), 8);
        assert_eq!(record.messages.len(), 1);
        let sentence = &record.messages[0];
        assert!(sentence.starts_with("8 of 8 group-chain units required damping"));
        // Most damped first.
        assert!(sentence.contains(
            "g7 (1 evaluation, largest damping 8.00), g6 (1 evaluation, largest damping \
             7.00), g5 (1 evaluation, largest damping 6.00), g4 (1 evaluation, largest damping \
             5.00), g3 (1 evaluation, largest damping 4.00), 3 more;"
        ));
        assert!(sentence.contains("the curvature contribution of those blocks"));
    }

    /// A closure block is unconverged when its own search or any re-solve behind its
    /// log-determinant gradient stopped short, and its damping is its elimination's; an
    /// evaluation whose cap is declared counts the damping and not the stop; a block read for
    /// its objective counts its search alone.
    #[test]
    fn a_closure_block_is_read_from_its_search_and_its_regularization() {
        let regularization = BlockRegularization {
            latent_hessian_damping: 0.5,
            logdet_gradient_unconverged: 0,
        };
        let block = BlockEvaluation::of_closure("g", true, &regularization);
        assert_eq!(block, evaluation("g", 0.5, false));
        assert!(BlockEvaluation::of_closure("g", false, &regularization).unconverged);
        let resolved = BlockRegularization {
            logdet_gradient_unconverged: 3,
            ..BlockRegularization::default()
        };
        let stopped = BlockEvaluation::of_closure("g", true, &resolved);
        assert_eq!(stopped, evaluation("g", 0.0, true));
        assert_eq!(
            BlockEvaluation::of_closure("g", false, &regularization).with_declared_cap(),
            evaluation("g", 0.5, false)
        );
        assert_eq!(
            BlockEvaluation::of_search("g", false),
            evaluation("g", 0.0, true)
        );
        assert!(BlockEvaluation::of_search("g", true).is_quiet());
    }

    /// Two collectors merged count what one collector fed both would have.
    #[test]
    fn merged_collectors_count_as_one() {
        let (whole, _) = three_evaluations();
        let mut first = BlockEvaluations::default();
        first.record([
            evaluation("a", 0.0, false),
            evaluation("b", 0.0, true),
            evaluation("odd", 0.7, true),
        ]);
        let mut rest = BlockEvaluations::default();
        rest.record([
            evaluation("a", 0.0, false),
            evaluation("b", 0.0, false),
            evaluation("odd", 0.3, false),
        ]);
        rest.record([
            evaluation("a", 0.0, false),
            evaluation("b", 0.0, true),
            evaluation("odd", 0.0, false),
        ]);
        first.merge(&rest);
        assert_eq!(first, whole);
    }

    /// An evaluation recorded by its block count and the names that stopped short counts as the
    /// whole evaluation would; a record merged back in counts as its evaluations would.
    #[test]
    fn a_record_of_names_and_a_merged_report_count_as_their_evaluations() {
        let mut whole = BlockEvaluations::default();
        whole.record([evaluation("a", 0.0, true), evaluation("b", 0.0, false)]);
        whole.record([evaluation("a", 0.0, false), evaluation("b", 0.0, false)]);
        let mut named = BlockEvaluations::default();
        named.record_unconverged(2, &["a".to_string()]);
        named.record_unconverged(2, &[]);
        assert_eq!(named, whole);

        let (evaluations, reported) = three_evaluations();
        let record = report(
            &evaluations,
            BlockKind::Group,
            3,
            &reported,
            BlockReader::MonteCarloInformation,
        )
        .unwrap();
        let mut merged = BlockEvaluations::default();
        merged.merge_report(&record);
        merged.merge_report(&record);
        let mut twice = evaluations.clone();
        twice.merge(&evaluations);
        assert_eq!(merged, twice);
    }

    /// The diagnostics carry the sentences in order, each with the blocks it names.
    #[test]
    fn diagnostics_carry_each_sentence_and_its_blocks() {
        let (evaluations, reported) = three_evaluations();
        let record = report(
            &evaluations,
            BlockKind::Group,
            3,
            &reported,
            BlockReader::Geometry,
        )
        .unwrap();
        let diagnostics = diagnostics(&record);
        assert_eq!(
            diagnostics
                .iter()
                .map(|d| (d.code.as_str(), d.status, d.context["blocks"].as_str()))
                .collect::<Vec<_>>(),
            [
                ("laplace_block_elimination_damped", Status::Warning, "odd"),
                ("laplace_block_search_unconverged", Status::Warning, "b,odd"),
            ]
        );
        assert_eq!(
            diagnostics.iter().map(|d| &d.message).collect::<Vec<_>>(),
            record.messages.iter().collect::<Vec<_>>()
        );
        // Unconverged alone: one diagnostic, the right code.
        let mut evaluations = BlockEvaluations::default();
        evaluations.record([evaluation("s1", 0.0, true)]);
        let record = report(
            &evaluations,
            BlockKind::Subject,
            1,
            &[],
            BlockReader::UncertaintyDraws,
        )
        .unwrap();
        let diagnostics = super::diagnostics(&record);
        assert_eq!(diagnostics.len(), 1);
        assert_eq!(diagnostics[0].code, "laplace_block_search_unconverged");
    }

    #[test]
    fn numbers_in_a_sentence_carry_three_significant_digits() {
        assert_eq!(significant(0.7), "0.700");
        assert_eq!(significant(12.345), "12.3");
        assert_eq!(significant(1e-7), "1.00e-7");
    }
}

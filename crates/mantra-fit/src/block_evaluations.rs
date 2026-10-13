//! What a structured fit's population evaluations said of their Laplace blocks on the way to the
//! point it reports (issue #276).
//!
//! The occasion, group, group-occasion and group-chain fitters evaluate each block by a mode
//! search and a factorization of the block's Hessian where the search ends. Three things can
//! happen to a block short of an exact evaluation at a converged mode.
//!
//! - **Its Hessian has no Cholesky factor where the search ended.** The block then has no
//!   Laplace term, and no carrier returns one read from a shifted matrix
//!   (`mantra_engine`'s `no_laplace_term`): the evaluation fails by name. At the start that is
//!   the fit's error; at a trial it is a refused trial, with the block in the trace's
//!   `rejection_detail`. It is not an evaluation the fit used, and is not counted here.
//! - **Its search stopped before it converged**, at a point where the Hessian does have a
//!   factor. The evaluation returns a number and the fit uses it.
//! - **Its elimination needed a shift.** A closure eliminates the latent vector with its own
//!   factor of a Hessian the engine has just factored as it stands; a shift there is rounding
//!   at a Hessian on the edge of having a factor, the single-level closures' case (issue #143).
//!
//! The audit of issue #271 reads the point a fit reports. This is the record of the last two
//! over every evaluation before it: which blocks, in how many of the evaluations the fit used.
//!
//! Every evaluation whose value the fit used is counted, the trials it then refused on that
//! value included: a refused trial's objective is what refused it. A search step's own damping
//! is the search's device and is not counted; only the point a search ends at enters a result.
//!
//! One collector ([`BlockEvaluations`]) and one function ([`report`]) serve the four fitters.
//! They differ only in what an evaluation is:
//!
//! | Fitter | Block | Evaluations |
//! |---|---|---|
//! | `fit_trust_region_occasion_experimental` | subject, `[eta; kappa; period]` | the objective at the start and at every trial; the closure at the start and at every adopted point |
//! | `fit_trust_region_group_experimental` | group, `[kappa_g; eta..]` | the closure at the start and at every trial |
//! | `fit_trust_region_group_occasion_experimental` | group, `[kappa_g; latent..]` | the same |
//! | `fit_trust_region_group_chain_experimental` | top-level unit, `[hub; eta..]` | the same |
//!
//! The single-level fitters report the same two facts through `finalize_result`, by subject, and
//! the two reports share their wording ([`REQUIRED_DAMPING`], [`REGULARIZED_NOT_EXACT`],
//! [`UNCONVERGED_SEARCH`]).

use crate::conditional_hessian_audit::{named, significant, BlockKind};
use mantra_information::BlockRegularization;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// The wording both this report and the single-level one in `finalize_result` use.
pub(crate) const REQUIRED_DAMPING: &str = "required damping to keep";
pub(crate) const REGULARIZED_NOT_EXACT: &str = "regularized rather than exact";
pub(crate) const UNCONVERGED_SEARCH: &str = "had at least one unconverged conditional-mode";

/// What one population evaluation says of one block.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct BlockEvaluation {
    pub(crate) block: String,
    /// The diagonal shift the factor a closure eliminated the block's latent vector with
    /// needed, in the basis where the block's priors are the identity; `0.0` where the factor
    /// was the Hessian's own, and for an evaluation that eliminates nothing.
    pub(crate) damping: f64,
    /// A mode search behind the block's terms stopped before it converged.
    pub(crate) unconverged: bool,
}

impl BlockEvaluation {
    /// A block of a closure: its mode search, the re-solves behind its log-determinant
    /// gradient, and the shift its elimination needed.
    pub(crate) fn of_closure(
        block: &str,
        converged: bool,
        regularization: &BlockRegularization,
    ) -> Self {
        Self {
            block: block.to_string(),
            damping: regularization.latent_hessian_damping,
            unconverged: !converged || regularization.logdet_gradient_unconverged > 0,
        }
    }

    /// The same block with its searches' convergence left out of the count: an evaluation whose
    /// searches are capped by declaration (the occasion fitter's inexact-inner treatment), where
    /// stopping short is the treatment and the result's `optimizer` names the cap.
    pub(crate) fn with_declared_cap(mut self) -> Self {
        self.unconverged = false;
        self
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct Tally {
    damped_evaluations: usize,
    largest_damping: f64,
    unconverged_evaluations: usize,
}

/// The collector: one per fit, owned by the fit's problem and fed after each population
/// evaluation returns, on the thread that runs the fit.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct BlockEvaluations {
    block_evaluations: usize,
    /// The blocks with something to report, by name.
    blocks: BTreeMap<String, Tally>,
}

impl BlockEvaluations {
    /// One population evaluation's blocks.
    pub(crate) fn record(&mut self, evaluation: impl IntoIterator<Item = BlockEvaluation>) {
        for block in evaluation {
            self.block_evaluations += 1;
            if block.damping > 0.0 || block.unconverged {
                let tally = self.blocks.entry(block.block).or_default();
                if block.damping > 0.0 {
                    tally.damped_evaluations += 1;
                    tally.largest_damping = tally.largest_damping.max(block.damping);
                }
                tally.unconverged_evaluations += usize::from(block.unconverged);
            }
        }
    }
}

/// One block of a [`BlockEvaluationReport`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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
    /// Whether the block is still damped at the point the fit reports.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub damped_at_the_reported_point: bool,
    /// Evaluations in which a mode search behind the block's terms stopped short.
    #[serde(default, skip_serializing_if = "mantra_types::omit::none")]
    pub unconverged_evaluations: usize,
    /// Whether the block's mode search is still unconverged at the point the fit reports.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub unconverged_at_the_reported_point: bool,
}

/// What a structured fit's evaluations said of their blocks (issue #276). Present on a fit
/// result only when a block was damped or its search stopped short in an evaluation the fit
/// used; absent means none was, in any of them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BlockEvaluationReport {
    pub block_kind: BlockKind,
    /// Blocks the fit has.
    pub total_blocks: usize,
    /// Blocks evaluated, summed over every population evaluation whose value the fit used: the
    /// start, every trial that evaluated (adopted or refused), and each closure the fitter takes
    /// apart from its objective.
    pub block_evaluations: usize,
    /// Of those, the ones in which a closure eliminated the block's latent vector through a
    /// shifted factor, so that its conditional gradient and Hessian are the shifted block's. (A
    /// block's Laplace term is never read from one: such an evaluation has no value and is a
    /// refused trial.)
    pub damped_block_evaluations: usize,
    /// The largest shift, in the basis where the block's priors are the identity.
    #[serde(default, skip_serializing_if = "mantra_types::omit::zero")]
    pub largest_damping: f64,
    /// Of `block_evaluations`, the ones in which a mode search behind the block's terms (its
    /// own, or a re-solve behind its log-determinant gradient) stopped before it converged, at
    /// a point where the block's Hessian has a factor. A search capped by the fit's own declared
    /// treatment is not counted.
    pub unconverged_block_evaluations: usize,
    /// Every block either happened to, by name.
    pub blocks: Vec<EvaluatedBlock>,
    /// The sentences this record adds to the fit's boundary diagnostics.
    pub messages: Vec<String>,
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

/// Turns a fit's collector into its record and its boundary diagnostics: nothing where no block
/// was damped or stopped short. `reported` is the population evaluation at the point the fit
/// reports, which says whether a block the record names is still so there.
pub(crate) fn report(
    evaluations: &BlockEvaluations,
    kind: BlockKind,
    total_blocks: usize,
    reported: &[BlockEvaluation],
    boundary_diagnostics: &mut Vec<String>,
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
    let still = |count: usize, state: &str| match count {
        0 => format!("none of them is {state} at the fitted point"),
        1 => format!("1 of them is {state} at the fitted point too"),
        n => format!("{n} of them are {state} at the fitted point too"),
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
             positive definite when a gradient/Hessian evaluation eliminated the latent vector \
             while fitting: {}; {damped_block_evaluations} of {block_evaluations} block \
             evaluations in all; the curvature contribution of {} to those steps was \
             {REGULARIZED_NOT_EXACT}; {}",
            damped.len(),
            kind.noun(total_blocks),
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
            "{} of {total_blocks} {} {UNCONVERGED_SEARCH} search during an evaluation of the \
             objective, gradient or Hessian while fitting: {}; {unconverged_block_evaluations} \
             of {block_evaluations} block evaluations in all; objective values and step \
             directions computed from those evaluations may be inexact; {}",
            unconverged.len(),
            kind.noun(total_blocks),
            named(&unconverged, |block| format!(
                "{} ({})",
                block.block,
                times(block.unconverged_evaluations)
            )),
            still(
                unconverged
                    .iter()
                    .filter(|block| block.unconverged_at_the_reported_point)
                    .count(),
                "unconverged"
            ),
        ));
    }
    boundary_diagnostics.extend(messages.iter().cloned());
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

    /// A fit none of whose evaluations had anything to say reports nothing and adds nothing.
    #[test]
    fn a_quiet_fit_has_no_record_and_no_diagnostic() {
        let mut evaluations = BlockEvaluations::default();
        for _ in 0..7 {
            evaluations.record(["a", "b", "c"].map(|block| evaluation(block, 0.0, false)));
        }
        assert_eq!(evaluations.block_evaluations, 21);
        let mut diagnostics = vec!["already there".to_string()];
        assert_eq!(
            report(&evaluations, BlockKind::Group, 3, &[], &mut diagnostics),
            None
        );
        assert_eq!(diagnostics, ["already there"]);
    }

    /// The record counts each block's evaluations, keeps the largest damping, says what is still
    /// so at the reported point, and words its two sentences on the single-level ones.
    #[test]
    fn the_record_counts_by_block_and_says_what_is_left_at_the_reported_point() {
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

        let mut diagnostics = Vec::new();
        let record = report(
            &evaluations,
            BlockKind::Group,
            3,
            &reported,
            &mut diagnostics,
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
        assert_eq!(diagnostics, record.messages);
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

    /// At most five blocks are named in a sentence; the record lists all of them.
    #[test]
    fn a_sentence_names_five_blocks_and_counts_the_rest() {
        let mut evaluations = BlockEvaluations::default();
        evaluations.record((0..8).map(|i| evaluation(&format!("g{i}"), 1.0 + i as f64, false)));
        let mut diagnostics = Vec::new();
        let record = report(
            &evaluations,
            BlockKind::GroupChainUnit,
            8,
            &[],
            &mut diagnostics,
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
    /// evaluation whose cap is declared counts the damping and not the stop.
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
    }

    /// The two sentences are the single-level ones' wording, which `finalize_result` builds from
    /// the same three phrases.
    #[test]
    fn the_wording_is_shared_with_the_single_level_report() {
        let source = include_str!("finalize.rs");
        for phrase in [
            "REQUIRED_DAMPING",
            "REGULARIZED_NOT_EXACT",
            "UNCONVERGED_SEARCH",
        ] {
            assert!(source.contains(phrase), "finalize.rs does not use {phrase}");
        }
    }
}

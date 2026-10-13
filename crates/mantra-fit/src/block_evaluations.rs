//! What a structured fit's population evaluations said of their Laplace blocks on the way to the
//! point it reports (issue #276).
//!
//! The record, its collector and its wording are `mantra_information::block_evaluations`, shared
//! with every other reader of a Laplace evaluation (issue #283); this is the fitters' side of it.
//!
//! - A block whose Hessian has no Cholesky factor where its search ended has no Laplace term. At
//!   the start that is the fit's error; at a trial it is a refused trial, with the block in the
//!   trace's `rejection_detail`. It is not an evaluation the fit used, and is not counted.
//! - Every evaluation whose value the fit used is counted, the trials it then refused on that
//!   value included: a refused trial's objective is what refused it. A search step's own
//!   damping is the search's device and is not counted; only the point a search ends at enters
//!   a result.
//!
//! The fitters differ only in what an evaluation is:
//!
//! | Fitter | Block | Evaluations |
//! |---|---|---|
//! | `fit_trust_region_occasion_experimental` | subject, `[eta; kappa; period]` | the objective at the start and at every trial; the closure at the start and at every adopted point |
//! | `fit_trust_region_group_experimental` | group, `[kappa_g; eta..]` | the closure at the start and at every trial |
//! | `fit_trust_region_group_occasion_experimental` | group, `[kappa_g; latent..]` | the same |
//! | `fit_trust_region_group_chain_experimental` | top-level unit, `[hub; eta..]` | the same |
//!
//! The single-level fitters report the same two facts through `finalize_result`, by subject, from
//! the same phrases ([`REQUIRED_DAMPING`], [`REGULARIZED_NOT_EXACT`], [`UNCONVERGED_SEARCH`]).

use crate::conditional_hessian_audit::BlockKind;
pub(crate) use mantra_information::block_evaluations::{
    BlockEvaluation, BlockEvaluationReport, BlockEvaluations, BlockReader, REGULARIZED_NOT_EXACT,
    REQUIRED_DAMPING, UNCONVERGED_SEARCH,
};

/// Turns a fit's collector into its record, and adds the record's sentences to the fit's
/// boundary diagnostics: nothing where no block was damped or stopped short. `reported` is the
/// population evaluation at the point the fit reports.
pub(crate) fn report(
    evaluations: &BlockEvaluations,
    kind: BlockKind,
    total_blocks: usize,
    reported: &[BlockEvaluation],
    boundary_diagnostics: &mut Vec<String>,
) -> Option<BlockEvaluationReport> {
    let record = mantra_information::block_evaluations::report(
        evaluations,
        kind,
        total_blocks,
        reported,
        BlockReader::Fit,
    )?;
    boundary_diagnostics.extend(record.messages.iter().cloned());
    Some(record)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn evaluation(block: &str, unconverged: bool) -> BlockEvaluation {
        BlockEvaluation {
            block: block.into(),
            damping: 0.0,
            unconverged,
        }
    }

    /// A fit none of whose evaluations had anything to say reports nothing and adds nothing.
    #[test]
    fn a_quiet_fit_has_no_record_and_no_diagnostic() {
        let mut evaluations = BlockEvaluations::default();
        for _ in 0..7 {
            evaluations.record(["a", "b", "c"].map(|block| evaluation(block, false)));
        }
        let mut diagnostics = vec!["already there".to_string()];
        assert_eq!(
            report(&evaluations, BlockKind::Group, 3, &[], &mut diagnostics),
            None
        );
        assert_eq!(diagnostics, ["already there"]);
    }

    /// A fit's record adds its sentences, the fit's own wording, to the boundary diagnostics.
    #[test]
    fn a_fit_adds_its_record_to_its_boundary_diagnostics() {
        let mut evaluations = BlockEvaluations::default();
        evaluations.record([evaluation("a", false), evaluation("b", true)]);
        let mut diagnostics = vec!["already there".to_string()];
        let record = report(
            &evaluations,
            BlockKind::Group,
            2,
            &[evaluation("b", true)],
            &mut diagnostics,
        )
        .unwrap();
        assert_eq!(
            diagnostics,
            [
                "already there",
                "1 of 2 groups had at least one unconverged conditional-mode search during an \
                 evaluation of the objective, gradient or Hessian while fitting: b (1 \
                 evaluation); 1 of 2 block evaluations in all; objective values and step \
                 directions computed from those evaluations may be inexact; 1 of them is \
                 unconverged at the fitted point too",
            ]
        );
        assert_eq!(diagnostics[1..], record.messages);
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

//! Following a fit's support on a draw bank (`docs/postre.md` section 5b, "Following a fit").
//!
//! A structure with many coefficients moves subjects' locations far from the base fit, to where
//! the draws made at the base conditional modes no longer cover their posteriors: a trial point
//! at which a subject's effective sample size falls below the rule is refused, and the trust
//! region stops short of a stationary point. Here the fit is followed instead. Where it stops,
//! the subjects whose support its refused trials left, and those within a declared margin of the
//! rule there, are redrawn at their importance-weighted posteriors at that point (an IMP-like
//! proposal, each on its own keyed stream, all of a subject's draws reweighted against the
//! balance-heuristic mixture, so the estimate stays unbiased), and the fit continues from where
//! it stopped, up to a declared number of rounds. Every round is recorded; a fit that still has
//! no stationary point is a named failure.

use mantra_data::SegmentedPopulation;
use mantra_model::ScientificModel;
use mantra_types::{ReductionOrder, Result};

use crate::individual::{redraw_subjects, IndividualBank, RedrawRound};
use crate::methods::{fit_structure_traced, prepare_individual, RecycledFit};
use crate::request::PostreRequest;
use crate::BankInputs;

/// Subjects with an effective sample size below this multiple of the rule's minimum where a fit
/// stopped are redrawn with the ones that blocked it.
pub const FOLLOW_MARGIN: f64 = 4.0;

/// What following a structure's fit did.
pub struct Followed {
    /// The bank with every round's redraws.
    pub bank: IndividualBank,
    pub rounds: Vec<RedrawRound>,
    /// The structure's fit on that bank, or why it has none.
    pub fit: std::result::Result<RecycledFit, String>,
}

/// Fits `structure` on `bank`, redrawing where the fit leaves support, for up to `max_rounds`
/// rounds numbered from `first_round` (a subject's redraw streams are keyed by round).
#[allow(clippy::too_many_arguments)]
pub fn follow_fit(
    inputs: &BankInputs<'_>,
    bank: &IndividualBank,
    model: &ScientificModel,
    population: &SegmentedPopulation,
    request: &PostreRequest,
    structure: &[usize],
    order: ReductionOrder,
    max_iterations: usize,
    first_round: usize,
    max_rounds: usize,
) -> Result<Followed> {
    let mut bank = bank.clone();
    let mut rounds = Vec::new();
    let mut start: Option<Vec<f64>> = None;
    loop {
        let prepared = prepare_individual(&bank, model, population, request, "follow", order)?;
        let objective = crate::individual::IndividualObjective::new(
            &bank,
            &prepared.dictionary,
            structure,
            order,
        );
        let from = start
            .clone()
            .unwrap_or_else(|| prepared.start(structure, None, structure));
        let stall = match fit_structure_traced(&objective, &from, max_iterations, Some(&prepared)) {
            Ok(fit) => {
                return Ok(Followed {
                    bank,
                    rounds,
                    fit: Ok(fit),
                })
            }
            Err(stall) => stall,
        };
        let give_up = |why: String, bank: IndividualBank, rounds: Vec<RedrawRound>| Followed {
            bank,
            rounds,
            fit: Err(why),
        };
        let Some(at) = stall.at.clone() else {
            return Ok(give_up(stall.why, bank, rounds));
        };
        if rounds.len() == max_rounds {
            return Ok(give_up(
                format!("{} after {max_rounds} redraw round(s)", stall.why),
                bank,
                rounds,
            ));
        }
        // The subjects that blocked a trial, and those near the rule where the fit stopped.
        let floor = FOLLOW_MARGIN * objective.rule.minimum_effective_sample_size;
        let mut chosen: std::collections::BTreeSet<usize> = stall.blocked.iter().copied().collect();
        for (i, (ess, _)) in objective.diagnostics(&at).into_iter().enumerate() {
            if ess < floor {
                chosen.insert(i);
            }
        }
        if chosen.is_empty() {
            return Ok(give_up(stall.why, bank, rounds));
        }
        let chosen: Vec<usize> = chosen.into_iter().collect();
        let tails = objective.posterior_of(&at, &chosen);
        let round = first_round + rounds.len();
        let next = redraw_subjects(inputs, &bank, &tails, round)?;
        rounds.push(RedrawRound {
            round,
            subjects: tails.iter().map(|tail| tail.subject.clone()).collect(),
            bank_digest: next.digest.clone().unwrap_or_default(),
        });
        bank = next;
        start = Some(at);
    }
}

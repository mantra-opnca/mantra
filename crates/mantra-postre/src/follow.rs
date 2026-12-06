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
    let mut continued = false;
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
            // Out of iterations with every subject well inside support: the same bank, from
            // where the fit stopped, once.
            if stall.budget && !continued {
                continued = true;
                start = Some(at);
                continue;
            }
            return Ok(give_up(stall.why, bank, rounds));
        }
        continued = false;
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

/// Runs a method on a draw bank through its redraw rounds: after each run, the subjects the
/// method reports (above the Pareto threshold at a fit, or whose support a fit left) are redrawn
/// at their posteriors there and the method runs again on the redrawn bank, for up to `rounds`
/// rounds. With `follow_full`, the full model's fit is followed on each round's bank first (for
/// up to that many rounds of its own) and starts the method's own full-model fit: a redraw
/// changes what the draws cover, so a fit followed on an earlier bank is not a fit of this one.
/// `run` gets the prepared bank and every round so far, and returns the subjects to redraw with
/// its report.
#[allow(clippy::too_many_arguments)]
pub fn with_redraws<R>(
    inputs: &BankInputs<'_>,
    bank: IndividualBank,
    model: &ScientificModel,
    population: &SegmentedPopulation,
    request: &PostreRequest,
    command: &str,
    order: ReductionOrder,
    rounds: usize,
    follow_full: Option<(usize, usize)>,
    mut run: impl FnMut(
        &crate::methods::Prepared,
        &[RedrawRound],
    ) -> Result<(Vec<crate::individual::TailSubject>, R)>,
) -> Result<(R, IndividualBank, Vec<RedrawRound>)> {
    let mut bank = bank;
    let mut redraws: Vec<RedrawRound> = Vec::new();
    for round in 0..=rounds {
        let mut full_start = None;
        if let Some((follow_rounds, max_iterations)) = follow_full {
            let full = prepare_individual(&bank, model, population, request, command, order)?
                .dictionary
                .full();
            let followed = follow_fit(
                inputs,
                &bank,
                model,
                population,
                request,
                &full,
                order,
                max_iterations,
                redraws.len() + 1,
                follow_rounds,
            )?;
            bank = followed.bank;
            redraws.extend(followed.rounds);
            // A full model with no fit is refused by the method that reads it, by name.
            full_start = followed.fit.ok().map(|fit| {
                let mut x = fit.coefficients;
                x.extend(fit.shared.iter().map(|value| value.value));
                x
            });
        }
        let mut prepared = prepare_individual(&bank, model, population, request, command, order)?;
        prepared.full_start = full_start;
        let (tails, report) = run(&prepared, &redraws)?;
        if tails.is_empty() || round == rounds {
            return Ok((report, bank, redraws));
        }
        let number = redraws.len() + 1;
        bank = redraw_subjects(inputs, &bank, &tails, number)?;
        let mut subjects: Vec<String> = Vec::new();
        for tail in &tails {
            if !subjects.contains(&tail.subject) {
                subjects.push(tail.subject.clone());
            }
        }
        redraws.push(RedrawRound {
            round: number,
            subjects,
            bank_digest: bank.digest.clone().unwrap_or_default(),
        });
    }
    unreachable!("the last round returns")
}

/// The redraw rounds of [`with_redraws`] for a method that prepares the bank itself (`prepare`:
/// its own dictionary over each round's bank) and follows no full model.
pub fn with_redraws_over<R>(
    inputs: &BankInputs<'_>,
    bank: IndividualBank,
    rounds: usize,
    prepare: impl Fn(&IndividualBank) -> Result<crate::methods::Prepared>,
    mut run: impl FnMut(
        &crate::methods::Prepared,
        &[RedrawRound],
    ) -> Result<(Vec<crate::individual::TailSubject>, R)>,
) -> Result<(R, IndividualBank, Vec<RedrawRound>)> {
    let mut bank = bank;
    let mut redraws: Vec<RedrawRound> = Vec::new();
    for round in 0..=rounds {
        let prepared = prepare(&bank)?;
        let (tails, report) = run(&prepared, &redraws)?;
        if tails.is_empty() || round == rounds {
            return Ok((report, bank, redraws));
        }
        let number = redraws.len() + 1;
        bank = redraw_subjects(inputs, &bank, &tails, number)?;
        let mut subjects: Vec<String> = Vec::new();
        for tail in &tails {
            if !subjects.contains(&tail.subject) {
                subjects.push(tail.subject.clone());
            }
        }
        redraws.push(RedrawRound {
            round: number,
            subjects,
            bank_digest: bank.digest.clone().unwrap_or_default(),
        });
    }
    unreachable!("the last round returns")
}

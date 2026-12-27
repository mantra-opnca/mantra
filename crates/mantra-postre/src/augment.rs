//! The augmentation loop (`docs/postre.md` sections 5 and 6; Gate 1, issue #318): where a
//! reference's subject locations leave the surfaces' support, the bank is extended there, the
//! surfaces refitted and the selection rerun, up to a declared number of rounds.
//!
//! Each round's points are keyed Sobol' points over the box that holds every subject's location
//! under the reference's draws (its support exits where no draw stayed inside), widened by a
//! declared margin; they are
//! appended to the bank (its earlier points unchanged), so the loop is the bank's own declared
//! augmentation. A round is taken only while the reference left support; the rounds, their exits
//! and the points they added are reported.

use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::bank::{build_bank, BankInputs, PointRole, SurfaceBank};
use crate::candidates::Dictionary;
use crate::reference::Reference;
use crate::request::{Augmentation, PostreRequest};
use crate::select::{reference_on, run_selection, run_selection_with, SelectionReport};

/// The augmentation loop of a PostRe request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AugmentationLoop {
    pub max_rounds: usize,
    pub points_per_round: usize,
    /// The box is widened on each side by this fraction of its width.
    pub margin: f64,
}

/// One round of the loop.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AugmentationRound {
    pub round: usize,
    /// The reference's support exits that triggered the round.
    pub support_exits: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub divergences: Option<usize>,
    pub points_added: usize,
    /// The bank the round's selection ran on.
    pub bank_digest: String,
}

impl AugmentationLoop {
    pub fn validate(&self) -> Result<()> {
        if self.points_per_round == 0 || !(self.margin.is_finite() && self.margin >= 0.0) {
            return Err(MantraError::Validation(
                "an augmentation loop adds at least one point a round, with a nonnegative margin"
                    .into(),
            ));
        }
        Ok(())
    }
}

/// The round's points: keyed Sobol' points over the widened box of the reference's subject
/// locations (draws and exits).
pub fn augmentation_points(
    bank: &SurfaceBank,
    dictionary: &Dictionary,
    reference: &Reference,
    rule: &AugmentationLoop,
    round: usize,
) -> Result<Vec<Vec<f64>>> {
    let anchor: Vec<f64> = bank.axes.iter().map(|axis| axis.base).collect();
    let d = anchor.len();
    let columns = dictionary.columns(&dictionary.full());
    let mut lower = vec![f64::INFINITY; d];
    let mut upper = vec![f64::NEG_INFINITY; d];
    // The box holds the draws' locations, those kept and those dropped for leaving support: where
    // the reference's mass is. An exit that is not a draw marks where a trajectory or a trial
    // went, often a divergent one far past the mass, so exits set the box only when there is no
    // draw at all.
    let draws: Vec<&Vec<f64>> = reference
        .draws
        .iter()
        .chain(&reference.draws_outside)
        .collect();
    let from_exits = draws.is_empty();
    let sources: Vec<&Vec<f64>> = if from_exits {
        reference.exit_coefficients.iter().collect()
    } else {
        draws
    };
    for beta in sources {
        if beta.len() != columns.len() {
            continue;
        }
        for i in 0..bank.subjects.len() {
            // Every node of a subject averaged over nodes.
            for (_, _, z) in dictionary.locations(&anchor, &columns, beta, i) {
                for a in 0..d {
                    lower[a] = lower[a].min(z[a]);
                    upper[a] = upper[a].max(z[a]);
                }
            }
        }
    }
    if lower.iter().any(|v| !v.is_finite()) {
        return Ok(Vec::new());
    }
    for a in 0..d {
        // A degenerate axis is widened by its design scale.
        let width = (upper[a] - lower[a]).max(bank.scaling[a][a]);
        lower[a] -= rule.margin * width;
        upper[a] += rule.margin * width;
    }
    if from_exits {
        // Exits alone are refused trials, which may lie anywhere past the boundary: the round then
        // grows the bank's training hull by at most its own width on each side.
        for a in 0..d {
            let (lo, hi) = bank
                .points
                .iter()
                .filter(|point| point.role != PointRole::Diagnostic)
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), point| {
                    (lo.min(point.coordinates[a]), hi.max(point.coordinates[a]))
                });
            let width = (hi - lo).max(bank.scaling[a][a]);
            lower[a] = lower[a].max(lo - width);
            upper[a] = upper[a].min(hi + width);
            if lower[a] >= upper[a] {
                // The exits lie past one side only: the strip beyond that side.
                (lower[a], upper[a]) = if lower[a] >= hi {
                    (hi, hi + width)
                } else {
                    (lo - width, lo)
                };
            }
        }
    }
    // The bank's own sequence, on a key no design scramble uses.
    let units = crate::bank::unit_points(
        bank.design.sequence(),
        d,
        bank.seed,
        10_000 + round as u64,
        rule.points_per_round,
    )?;
    Ok(units
        .into_iter()
        .map(|u| {
            (0..d)
                .map(|a| lower[a] + u[a] * (upper[a] - lower[a]))
                .collect()
        })
        .collect())
}

/// Selects on `bank`, extending it while the reference leaves support; returns the report (its
/// `augmentation` rounds filled) and the bank the last selection ran on.
pub fn select_with_augmentation(
    inputs: &BankInputs<'_>,
    bank: SurfaceBank,
    request: &PostreRequest,
    order: mantra_types::ReductionOrder,
    threads: Option<usize>,
) -> Result<(SelectionReport, SurfaceBank)> {
    let model = inputs.fit.model();
    let mut bank = bank;
    let Some(rule) = &request.augmentation_loop else {
        let report = run_selection(&bank, model, inputs.population, request, order, threads)?;
        return Ok((report, bank));
    };
    rule.validate()?;
    let mut rounds = Vec::new();
    let (mut dictionary, mut reference) =
        reference_on(&bank, model, inputs.population, request, order, threads)?;
    for round in 1..=rule.max_rounds {
        if reference.support_exits == 0 {
            break;
        }
        let points = augmentation_points(&bank, &dictionary, &reference, rule, round)?;
        if points.is_empty() {
            break;
        }
        let mut extended = request.clone();
        extended.bank.augmentation = Some(Augmentation {
            scrambles: 0,
            points: points.clone(),
        });
        let next = build_bank(
            &BankInputs {
                parent: Some(&bank),
                ..*inputs
            },
            &extended,
        )?;
        rounds.push(AugmentationRound {
            round,
            support_exits: reference.support_exits,
            divergences: reference.divergences,
            points_added: points.len(),
            bank_digest: next.digest.clone().unwrap_or_default(),
        });
        bank = next;
        (dictionary, reference) =
            reference_on(&bank, model, inputs.population, request, order, threads)?;
    }
    let mut report = run_selection_with(
        &bank,
        model,
        inputs.population,
        request,
        order,
        threads,
        Some(reference),
    )?;
    report.augmentation = rounds;
    Ok((report, bank))
}

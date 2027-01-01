//! The subject-level sections of a plan with an occasion-, period- or group-level random effect
//! (issue #512).
//!
//! A unit is what has one joint conditional mode: a subject with its occasions' effects, or a whole
//! group with its members'. The unit's records are linearized together in the unit's whole latent
//! vector, `V = J Psi J' + Sigma` with `Psi` the prior covariance of every effect in it.

use std::collections::BTreeMap;

use mantra_data::SubjectEvents;
use mantra_model::ExecutableModelPlan;
use mantra_types::{MantraError, Result};

use super::joined::{Request, SubjectSections};
use super::npde;
use super::residuals::{
    linearize, residual_records, LatentPriorLaw, ObservedRecords, RecordPrediction, SubjectNpde,
    UnavailableNotes,
};
use super::single_level::{
    individual_parameters, individual_shrinkage, measured, transformed_etas,
};
use super::SubjectDiagnostic;
use crate::geometric::is_knot;
use crate::group_chain_execution::group_chain_prior_blocks;
use crate::group_membership::{GroupChainUnit, GroupMembership, UnitHub};
use crate::group_occasion_execution::{group_occasion_prior_blocks, MemberSchedule};
use crate::hidden_markov_decoding::decode_predictions;
use crate::occasion_execution::{
    simulate_subject_occasion_aware_with_joint_sensitivities_and_group,
    simulate_subject_occasion_aware_with_period_and_group,
};
use crate::prior_whitening::PriorWhitening;
use crate::simulate::{
    group_effects_of, simulate_subject_occasion_aware_stochastic_with_group,
    simulate_subject_stochastic_with_group, subject_group_effects, SimulatedRecord,
    SimulationConfig, GROUP_STREAM,
};
use crate::Prediction;

/// One evaluated unit: its members in evaluation order, and its mode and posterior variances over
/// `[group effects; member 1; ..; member m]`, each member `[eta; kappa by occasion; period]`.
pub(super) struct Unit<'a> {
    /// The group, where the plan has one.
    pub group: Option<&'a str>,
    pub members: Vec<&'a SubjectEvents>,
    /// One per member, for a plan with an occasion-level effect; else empty.
    pub schedules: Vec<MemberSchedule>,
    pub mode: &'a [f64],
    pub posterior_variance: &'a [f64],
    /// Where the group effects of each tier are, for a plan with several.
    pub tiers: Option<Tiers<'a>>,
}

/// The groups of a unit of nested tiers: the unit's `[group effects]` hold each group of each tier
/// once, and a member reads those of its own path.
#[derive(Clone, Copy)]
pub(super) struct Tiers<'a> {
    pub layout: &'a GroupChainUnit,
    pub membership: &'a GroupMembership,
}

/// One member's records predicted at one latent point.
struct MemberPredictions {
    predictions: Vec<Prediction>,
    /// `d prediction / d [group; the member's own]`, in the unit's latent coordinates.
    jacobian: Vec<Vec<f64>>,
}

impl Unit<'_> {
    fn group_width(&self, model: &ExecutableModelPlan) -> usize {
        self.tiers
            .map_or(model.group_dimension(), |tiers| tiers.layout.hub_dimension)
    }

    /// Where a member's group effects are in the unit's latent vector.
    fn group_places(&self, model: &ExecutableModelPlan, member: usize) -> Vec<usize> {
        let Some(Tiers { layout, membership }) = self.tiers else {
            return (0..model.group_dimension()).collect();
        };
        let path = &membership.subject_group_path[&self.members[member].subject];
        model
            .group_chain
            .iter()
            .zip(path)
            .enumerate()
            .flat_map(|(tier, (block, label))| {
                let start = layout.offsets[&(tier, label.clone())];
                start..start + block.group_effect_ids.len()
            })
            .collect()
    }

    fn group_effects(&self, model: &ExecutableModelPlan, member: usize) -> Vec<f64> {
        self.group_places(model, member)
            .into_iter()
            .map(|place| self.mode[place])
            .collect()
    }

    /// Each member's place in the unit's latent vector.
    fn ranges(&self, model: &ExecutableModelPlan) -> Vec<std::ops::Range<usize>> {
        let mut start = self.group_width(model);
        (0..self.members.len())
            .map(|member| {
                let width = match self.schedules.get(member) {
                    Some(schedule) => {
                        crate::group_occasion_execution::member_latent_width(model, schedule)
                    }
                    None => model.eta_dimension(),
                };
                let range = start..start + width;
                start = range.end;
                range
            })
            .collect()
    }

    fn prior(&self, model: &ExecutableModelPlan) -> Result<LatentPriorLaw> {
        let blocks = match (self.tiers, self.schedules.is_empty()) {
            (Some(tiers), true) => {
                group_chain_prior_blocks(model, tiers.layout, self.members.len())?
            }
            (None, true) => crate::group_execution::group_prior_blocks(model, self.members.len())?,
            (tiers, false) => {
                let hub = match tiers {
                    Some(tiers) => {
                        UnitHub::of_unit(model, tiers.layout, tiers.membership, &self.members)?
                    }
                    None => UnitHub::single_tier(model, self.members.len()),
                };
                group_occasion_prior_blocks(model, &hub, &self.schedules)?
            }
        };
        let dimension = self.mode.len();
        let mut covariance = vec![vec![0.0; dimension]; dimension];
        for block in &blocks {
            let lower = &block.covariance_lower;
            for i in 0..lower.len() {
                for j in 0..lower.len() {
                    covariance[block.offset + i][block.offset + j] =
                        (0..=i.min(j)).map(|k| lower[i][k] * lower[j][k]).sum();
                }
            }
        }
        Ok(LatentPriorLaw {
            covariance,
            whitening: PriorWhitening::new(blocks, dimension)?,
        })
    }

    fn at_prior(
        &self,
        model: &ExecutableModelPlan,
        member: usize,
        width: usize,
        request: &Request<'_>,
    ) -> Result<Vec<Prediction>> {
        let solver = request.policy.generic_ode_solver;
        let (own, group) = (vec![0.0; width], vec![0.0; model.group_dimension()]);
        let subject = self.members[member];
        match self.schedules.get(member) {
            Some((occasions, periods)) => simulate_subject_occasion_aware_with_period_and_group(
                model,
                subject,
                occasions,
                periods.as_ref(),
                &own,
                &group,
                solver,
            ),
            None => crate::simulate_subject_with_group(model, subject, &own, &group, solver),
        }
    }

    fn at_mode(
        &self,
        model: &ExecutableModelPlan,
        member: usize,
        range: &std::ops::Range<usize>,
        request: &Request<'_>,
    ) -> Result<MemberPredictions> {
        let solver = request.policy.generic_ode_solver;
        let places = self.group_places(model, member);
        let (own, group) = (
            &self.mode[range.clone()],
            &self.group_effects(model, member),
        );
        let subject = self.members[member];
        let rows: Vec<(Prediction, Vec<f64>, Vec<f64>)> = match self.schedules.get(member) {
            Some((occasions, periods)) => {
                simulate_subject_occasion_aware_with_joint_sensitivities_and_group(
                    model,
                    subject,
                    occasions,
                    periods.as_ref(),
                    own,
                    group,
                    solver,
                )?
                .into_iter()
                .map(|row| (row.prediction, row.latent_gradient, row.group_gradient))
                .collect()
            }
            None => {
                let fixed = model.fixed_parameter_ids.len();
                crate::simulate_subject_with_joint_second_order_sensitivities_with_group(
                    model, subject, own, group, solver,
                )?
                .into_iter()
                .map(|row| {
                    let (own, group) = row.gradient[fixed..].split_at(range.len());
                    (row.prediction, own.to_vec(), group.to_vec())
                })
                .collect()
            }
        };
        let (predictions, jacobian) = rows
            .into_iter()
            .map(|(prediction, own, group)| {
                let mut row = vec![0.0; self.mode.len()];
                for (place, value) in places.iter().zip(group) {
                    row[*place] = value;
                }
                row[range.clone()].copy_from_slice(&own);
                (prediction, row)
            })
            .unzip();
        Ok(MemberPredictions {
            predictions,
            jacobian,
        })
    }

    /// One replicate of a member's records, every effect of its unit drawn on the simulator's own
    /// streams: two members of a group share the group's draw.
    fn simulate(
        &self,
        model: &ExecutableModelPlan,
        member: usize,
        replicate: usize,
        config: &SimulationConfig,
    ) -> Result<Vec<SimulatedRecord>> {
        let subject = self.members[member];
        let group = match (self.tiers, self.group) {
            (Some(tiers), _) => {
                subject_group_effects(model, tiers.membership, &subject.subject, replicate, config)?
            }
            (None, Some(label)) => {
                group_effects_of(model, 0, label, GROUP_STREAM, replicate, config)?
            }
            (None, None) => Vec::new(),
        };
        match self.schedules.get(member) {
            Some((occasions, periods)) => {
                Ok(simulate_subject_occasion_aware_stochastic_with_group(
                    model,
                    subject,
                    occasions,
                    periods.as_ref(),
                    replicate,
                    config,
                    &group,
                )?
                .records)
            }
            None => {
                simulate_subject_stochastic_with_group(model, subject, replicate, config, &group)
            }
        }
    }

    /// Every member's sections at the unit's mode, in member order.
    pub(super) fn sections(
        &self,
        model: &ExecutableModelPlan,
        request: &Request<'_>,
    ) -> Result<Vec<SubjectSections>> {
        let ranges = self.ranges(model);
        if ranges.last().map_or(0, |range| range.end) != self.mode.len() {
            return Err(MantraError::Validation(format!(
                "a joint mode of {} coordinates does not fit its {} members' effects",
                self.mode.len(),
                self.members.len()
            )));
        }
        let q = model.eta_dimension();
        let plans = self
            .members
            .iter()
            .map(|subject| {
                Ok(crate::covariates::bind_subject_covariates(model, subject)?
                    .unwrap_or_else(|| model.clone()))
            })
            .collect::<Result<Vec<_>>>()?;
        let at_mode = (0..self.members.len())
            .map(|member| self.at_mode(model, member, &ranges[member], request))
            .collect::<Result<Vec<_>>>()?;

        let mut notes: Vec<UnavailableNotes> = Vec::new();
        let mut records = Vec::with_capacity(self.members.len());
        let mut observed = Vec::with_capacity(self.members.len());
        for (member, (bound, at_mode)) in plans.iter().zip(&at_mode).enumerate() {
            let own = &self.mode[ranges[member].clone()];
            let at_prior = self.at_prior(model, member, own.len(), request)?;
            let group = self.group_effects(model, member);
            let rows = self.rows(bound, member, own, &group, at_prior, at_mode, request)?;
            let mut said = UnavailableNotes::default();
            observed.push(ObservedRecords::of(&rows, &mut said));
            records.push(rows);
            notes.push(said);
        }
        let linearized = linearize(&observed, self.mode, &self.prior(model)?)?;
        let simulation = npde::simulation(
            request.config,
            request.seed,
            request.policy.generic_ode_solver,
        );

        let mut out = Vec::with_capacity(self.members.len());
        for (member, ((mut linearized, mut notes), bound)) in
            linearized.into_iter().zip(notes).zip(&plans).enumerate()
        {
            let subject = self.members[member];
            let start = ranges[member].start;
            let eta = &self.mode[start..start + q];
            let posterior_variances = self.posterior_variance[start..start + q].to_vec();
            if !request.available.every_record_is_scored_alone() {
                linearized.forget_information();
            }
            let npde = if request.config.npde_replicates > 0 {
                npde::subject_npde(
                    model,
                    &subject.subject,
                    &observed[member],
                    request.config.npde_replicates,
                    request.seed,
                    |replicate| self.simulate(model, member, replicate, &simulation),
                )?
            } else {
                SubjectNpde::default()
            };
            let residuals = residual_records(
                bound,
                &subject.subject,
                &records[member],
                &linearized,
                &npde,
                request.seed,
                &mut notes,
            )?;
            let predictions = &at_mode[member].predictions;
            let prior_variances: Vec<f64> = (0..q).map(|k| bound.omega[k][k]).collect();
            out.push(SubjectSections {
                diagnostic: SubjectDiagnostic {
                    subject: subject.subject.clone(),
                    eta: eta.to_vec(),
                    eta_standard_errors: posterior_variances.iter().map(|v| v.sqrt()).collect(),
                    // Under occasions a parameter has a value in each of them, and none of its own.
                    individual_parameters: if self.schedules.is_empty() {
                        individual_parameters(
                            bound,
                            subject,
                            eta,
                            &self.group_effects(model, member),
                        )?
                    } else {
                        Vec::new()
                    },
                    individual_shrinkage_percent: individual_shrinkage(
                        &prior_variances,
                        &posterior_variances,
                    ),
                    information_distance: linearized.information_distance,
                    mean_leverage: linearized.mean_leverage(),
                    transformed_etas: transformed_etas(bound, eta)?,
                },
                posterior_variances,
                residuals,
                notes,
                decodings: if request.available.hidden_chain {
                    decode_predictions(bound, subject, predictions, eta, request.seed)?
                } else {
                    Vec::new()
                },
                measured: measured(bound, subject, request, || predictions.clone())?,
                innovations: Vec::new(),
                frem: None,
            });
        }
        Ok(out)
    }

    /// A member's records with their law at the prior mean and at the mode.
    #[allow(clippy::too_many_arguments)]
    fn rows<'p>(
        &self,
        bound: &'p ExecutableModelPlan,
        member: usize,
        own: &[f64],
        group: &[f64],
        at_prior: Vec<Prediction>,
        at_mode: &MemberPredictions,
        request: &Request<'_>,
    ) -> Result<Vec<RecordPrediction<'p>>> {
        let q = bound.eta_dimension();
        // A schedule's groups are by a record's position among the subject's events.
        let position: BTreeMap<usize, usize> = self.members[member]
            .events
            .iter()
            .enumerate()
            .map(|(position, event)| (event.source_row, position))
            .collect();
        at_prior
            .into_iter()
            .zip(at_mode.predictions.iter().zip(&at_mode.jacobian))
            .filter(|(_, (at_mode, _))| !is_knot(at_mode.source_row))
            .map(|(at_prior, (at_mode, jacobian))| {
                let endpoint = at_mode.endpoint;
                let residual_at_mode = match self.schedules.get(member) {
                    Some((occasions, periods)) => {
                        let place = position[&at_mode.source_row];
                        let (kappa, period) =
                            own[q..].split_at(bound.kappa_dimension() * occasions.group_count());
                        bound.resolved_endpoint_residual_occasion_aware(
                            endpoint,
                            &own[..q],
                            group,
                            kappa,
                            occasions.record_group[place],
                            period,
                            periods.as_ref().map(|p| p.record_period_group[place]),
                        )?
                    }
                    None => bound.resolved_endpoint_residual(endpoint, own, group)?,
                };
                Ok(RecordPrediction {
                    scored_alone: request.available.scored_alone[endpoint],
                    at_prior: Some(at_prior),
                    residual_at_prior: std::borrow::Cow::Borrowed(
                        bound.endpoint_residual(endpoint),
                    ),
                    residual_at_mode,
                    at_mode: at_mode.clone(),
                    jacobian: jacobian.clone(),
                })
            })
            .collect()
    }
}

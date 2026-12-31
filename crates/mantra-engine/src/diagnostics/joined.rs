//! The sections every plan's report is built from: one subject's at its conditional mode, and
//! several subjects' joined.

use std::collections::BTreeMap;

use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{Result, SubjectId};

use super::availability::{unavailable_sections, Availability};
use super::residuals::{SubjectResiduals, UnavailableNotes, RESIDUAL_DEFINITIONS};
use super::scored_together::{
    GEOMETRIC_CONDITIONING, HIDDEN_CHAIN_CONDITIONING, INNOVATION_CONDITIONING,
};
use super::{
    frem, shrinkage, DiagnosticsConfig, DiagnosticsProvenance, EpsilonShrinkage, EtaShrinkage,
    EvaluationFailures, FremDiagnostics, FremSubjectDiagnostic, GeometricDistanceDiagnostics,
    HiddenChainDiagnostics, InnovationDiagnostics, IovLumpedGroupDiagnostic, MixtureDiagnostics,
    PopulationDiagnostics, ResidualRecord, SubjectDiagnostic, SubjectEvaluationFailure,
    SubjectInnovation, DIAGNOSTICS_REPORT_SCHEMA,
};
use crate::geometric::{declared_geometry, MeasuredRecords};
use crate::hidden_markov_decoding::{assemble_decodings, SubjectDecoding};

/// One subject's part of the report, at its conditional mode in one plan: the model's, or a
/// class's.
#[derive(Clone)]
pub(super) struct SubjectSections {
    pub diagnostic: SubjectDiagnostic,
    pub posterior_variances: Vec<f64>,
    pub residuals: SubjectResiduals,
    pub notes: UnavailableNotes,
    pub decodings: Vec<(usize, SubjectDecoding)>,
    pub measured: Vec<(usize, MeasuredRecords)>,
    pub innovations: Vec<SubjectInnovation>,
    pub frem: Option<FremSubjectDiagnostic>,
}

/// What every subject of one report shares.
pub(super) struct Request<'a> {
    pub policy: &'a RuntimePolicy,
    pub config: &'a DiagnosticsConfig,
    pub seed: u64,
    pub available: Availability,
}

/// The sections of several subjects under one plan, joined in the order given.
pub(super) struct Joined {
    pub eta_shrinkage: Vec<EtaShrinkage>,
    pub epsilon_shrinkage: EpsilonShrinkage,
    pub subjects: Vec<SubjectDiagnostic>,
    pub residuals: Vec<ResidualRecord>,
    pub notes: UnavailableNotes,
    pub hidden_chains: Option<HiddenChainDiagnostics>,
    pub geometric_distance: Vec<GeometricDistanceDiagnostics>,
    pub innovations: Option<InnovationDiagnostics>,
    pub frem: Option<FremDiagnostics>,
}

impl Joined {
    /// `weights` weighs each subject in the shrinkages; without them each counts once.
    pub(super) fn of(
        model: &ExecutableModelPlan,
        sections: Vec<SubjectSections>,
        weights: Option<Vec<f64>>,
        run_shash: bool,
        request: &Request<'_>,
    ) -> Result<Self> {
        let mut subjects = Vec::with_capacity(sections.len());
        let mut residuals = SubjectResiduals::default();
        let mut iwres_weights = weights.is_some().then(Vec::new);
        let mut etas = Vec::with_capacity(sections.len());
        let mut posterior_variances = Vec::with_capacity(sections.len());
        let mut notes = UnavailableNotes::default();
        let mut decodings = Vec::new();
        let mut measured: BTreeMap<usize, MeasuredRecords> = BTreeMap::new();
        let mut innovations = Vec::new();
        let mut frem_subjects = Vec::new();
        for (index, subject) in sections.into_iter().enumerate() {
            etas.push(subject.diagnostic.eta.clone());
            subjects.push(subject.diagnostic);
            posterior_variances.push(subject.posterior_variances);
            if let (Some(all), Some(weights)) = (&mut iwres_weights, &weights) {
                all.extend(vec![weights[index]; subject.residuals.iwres.len()]);
            }
            residuals.append(subject.residuals);
            notes.append(subject.notes);
            decodings.extend(subject.decodings);
            for (endpoint, records) in subject.measured {
                measured.entry(endpoint).or_default().append(records);
            }
            innovations.extend(subject.innovations);
            frem_subjects.extend(subject.frem);
        }
        let hidden_chains = request.available.hidden_chain.then(|| {
            let (endpoints, chains) = assemble_decodings(model, decodings);
            HiddenChainDiagnostics {
                conditioning: HIDDEN_CHAIN_CONDITIONING.into(),
                seed: request.seed,
                endpoints,
                chains,
            }
        });
        let geometric_distance = measured
            .into_iter()
            .map(|(endpoint, measured)| {
                let geometry = declared_geometry(model, endpoint)?.expect("a geometric endpoint");
                Ok(GeometricDistanceDiagnostics {
                    endpoint: model.endpoints[endpoint].id.clone(),
                    conditioning: GEOMETRIC_CONDITIONING.into(),
                    time_scale: geometry.scales.time,
                    response_scale: geometry.scales.response,
                    interval_start: geometry.start,
                    interval_end: geometry.end,
                    dispersion: geometry.dispersion.expect("the law's own dispersion"),
                    counts: measured.counts,
                    records: measured.records,
                    failures: measured.failures,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let innovations = crate::sde_kalman::applies(model).then(|| {
            let standardized: Vec<f64> = innovations.iter().map(|r| r.standardized).collect();
            let (mean, variance) = shrinkage::mean_and_variance(&standardized, None);
            let several = standardized.len() > 1;
            InnovationDiagnostics {
                conditioning: INNOVATION_CONDITIONING.into(),
                scored_records: standardized.len(),
                standardized_mean: several.then_some(mean),
                standardized_sd: several.then(|| variance.sqrt()),
                records: innovations,
            }
        });
        let weights = weights.as_deref();
        Ok(Self {
            eta_shrinkage: shrinkage::eta_shrinkage(
                model,
                &etas,
                &posterior_variances,
                weights,
                run_shash,
            ),
            epsilon_shrinkage: shrinkage::epsilon_shrinkage(
                model,
                &residuals.iwres,
                iwres_weights.as_deref(),
                &residuals.npde,
            ),
            subjects,
            residuals: residuals.records,
            notes,
            hidden_chains,
            geometric_distance,
            innovations,
            frem: model.frem().is_some().then(|| FremDiagnostics {
                conditioning: frem::CONDITIONING.into(),
                subjects: frem_subjects,
            }),
        })
    }

    /// The report of `model` from its joined sections and `beside` them.
    pub(super) fn into_report(
        self,
        model: &ExecutableModelPlan,
        model_hash: &str,
        request: &Request<'_>,
        beside: Beside,
    ) -> PopulationDiagnostics {
        let npde_requested = request.config.npde_replicates > 0;
        let crate::effect_variability::ParameterVariabilities {
            reported: variability,
            unavailable: unavailable_variability,
        } = crate::effect_variability::extract_parameter_variabilities(model);
        // Every per-subject call reaches an `iov_lumped` model through its own dispatch, and its
        // group etas are ordinary members of the eta vector (issue #183): this only names which of
        // them share one declaration.
        let iov_lumped_groups = model
            .iov_lumped
            .iter()
            .map(|decl| IovLumpedGroupDiagnostic {
                declaration: decl.id.0.clone(),
                parameter: decl.parameter.0.clone(),
                rule: decl.rule.clone(),
                max_groups: decl.max_groups,
                group_eta_names: decl
                    .eta_indices
                    .iter()
                    .map(|&index| model.eta_ids[index].0.clone())
                    .collect(),
            })
            .collect();
        PopulationDiagnostics {
            schema_version: DIAGNOSTICS_REPORT_SCHEMA.into(),
            model_id: model.model.id.0.clone(),
            model_hash: model_hash.into(),
            unavailable_sections: unavailable_sections(
                model,
                &request.available,
                beside.ambiguous_class,
                self.epsilon_shrinkage.observation_count,
                npde_requested,
            ),
            eta_shrinkage: self.eta_shrinkage,
            epsilon_shrinkage: self.epsilon_shrinkage,
            subjects: self.subjects,
            residuals: self.residuals,
            provenance: DiagnosticsProvenance {
                cwres_linearization: request.available.cwres_linearization(model),
                npde_replicates: npde_requested.then_some(request.config.npde_replicates),
                npde_seed: npde_requested.then_some(request.seed),
                shrinkage_definition: SHRINKAGE_DEFINITION.into(),
                geometry_metric: geometry_metric(model),
                residual_definitions: Some(RESIDUAL_DEFINITIONS.into()),
            },
            unavailable_residuals: self.notes.into_report(model),
            variability,
            unavailable_variability,
            evaluation_failures: EvaluationFailures::of(beside.total_subjects, beside.failures),
            hidden_chains: self.hidden_chains,
            geometric_distance: self.geometric_distance,
            innovations: self.innovations,
            frem: self.frem,
            mixture: beside.mixture,
            kappa_shrinkage: beside.kappa_shrinkage,
            kappa_group_shrinkage: beside.kappa_group_shrinkage,
            group_tier_shrinkage: beside.group_tier_shrinkage,
            eta_level_diagnostics_computed: true,
            iov_lumped_groups,
            latent_effects: crate::latent_effect_scales(model),
            model_events: None,
            zero_variance_exclusion: None,
        }
    }
}

/// What a report holds beside its subjects' joined sections.
#[derive(Default)]
pub(super) struct Beside {
    /// Every subject of the population, the failed ones included.
    pub total_subjects: usize,
    pub failures: Vec<SubjectEvaluationFailure>,
    /// Whether some subject may belong to more than one class.
    pub ambiguous_class: bool,
    pub mixture: Option<MixtureDiagnostics>,
    pub kappa_shrinkage: Option<crate::occasion_diagnostics::OccasionPopulationDiagnostics>,
    pub kappa_group_shrinkage: Option<crate::group_diagnostics::GroupPopulationDiagnostics>,
    pub group_tier_shrinkage: Vec<super::GroupTierShrinkage>,
}

/// Splits each unit's sections, in unit order, into those computed and the failures of this
/// report's own computation: an error, or a counted failure of every subject in `unit` where the
/// policy captures failures.
pub(super) fn settle<T>(
    outcomes: Vec<Result<T>>,
    unit: impl Fn(usize) -> (Option<String>, Vec<SubjectId>),
    policy: &RuntimePolicy,
    failures: &mut Vec<SubjectEvaluationFailure>,
) -> Result<Vec<T>> {
    let mut settled = Vec::with_capacity(outcomes.len());
    for (index, outcome) in outcomes.into_iter().enumerate() {
        match outcome {
            Ok(value) => settled.push(value),
            Err(error) if policy.capture_subject_failures => {
                let (group, subjects) = unit(index);
                failures.extend(
                    subjects
                        .into_iter()
                        .map(|subject| SubjectEvaluationFailure {
                            subject,
                            group: group.clone(),
                            stage: None,
                            reason: error.to_string(),
                        }),
                );
            }
            Err(error) => return Err(error),
        }
    }
    Ok(settled)
}

const SHRINKAGE_DEFINITION: &str = "sd_shrinkage = 1 - SD(EBE)/omega; var_shrinkage = 1 - Var(EBE)/omega^2; epsilon_shrinkage = 1 - SD(IWRES)";

const GEOMETRY_METRIC: &str = "d_info^2 = eta_hat^T (J^T Sigma^{-1} J) eta_hat; leverage = diag(J (J^T Sigma^{-1} J + Omega^{-1})^{-1} J^T Sigma^{-1})";

/// The definition of `information_distance` and `mean_leverage`, and of `eta_hat` in it.
fn geometry_metric(model: &ExecutableModelPlan) -> String {
    let unit = match (
        model.occasion_block.is_some(),
        !model.group_chain.is_empty(),
    ) {
        (false, false) => return GEOMETRY_METRIC.into(),
        (true, false) => "the subject's effects and its occasions' together",
        (false, true) => "the effects of the subject's group and of every member together",
        (true, true) => {
            "the effects of the subject's group, of every member and of their occasions together"
        }
    };
    format!(
        "{GEOMETRY_METRIC}; eta_hat and Omega are {unit}, and a subject's Sigma^{{-1}} is over its \
         own records"
    )
}

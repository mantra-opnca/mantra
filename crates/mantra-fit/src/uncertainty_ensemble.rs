//! A provider-neutral population-parameter uncertainty ensemble (issue #237).
//!
//! An uncertainty report of any supported provider and latent structure, read as what a
//! downstream analysis consumes: one complete executable plan per draw, with the fixed effects,
//! every covariance tier and the residual parameters of that draw applied to the fit's own plan
//! (its held parameters re-applied), and the provider's own provenance, qualification and
//! denominators carried along without being read. A consumer (`mantra-evidence`'s MIE kernel, a
//! design evaluator) uses the common semantics here and never branches on the provider.
//!
//! - **Draws are kept, never replaced.** A draw the provider could not evaluate, or whose
//!   coordinates do not make a plan, is a failed member in its place. The provider's own counts
//!   are carried beside the members' (SIR's candidate counts included).
//! - **Weights are uniform.** Every supported provider's draws are equally weighted: geometric
//!   draws by construction, SIR's by its resampling. A provider whose draws carry weights would add
//!   a [`DrawWeights`] variant and every consumer would have to say how it reads it; none is read
//!   silently as uniform.
//! - **The target is declared.** Geometric and SIR draws approximate the frequentist sampling
//!   distribution of the estimator; neither is a posterior sample, and a posterior sample (a
//!   `StagePayload::PosteriorSample`) is not read here.
//! - **The chart is the provider's.** A single-level report's draws are in the theta order of the
//!   single-level field (`[fixed; residual; omega; frem; pi; rho; mixture weights]`), an occasion,
//!   group or group-with-occasion report's in the joint chart (`[fixed; omega; pi; rho;
//!   residual]`), a group-chain report's in its field's layout; each is applied by the function
//!   its provider read it with.

use mantra_data::SegmentedPopulation;
use mantra_model::{ExecutableModelPlan, ModelPackage};
use mantra_types::{MantraError, Result, Status};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::any_fit::AnyFitResult;
use crate::sir::AnySirReport;
use crate::uncertainty::{DrawCounts, UncertaintyDraw, UncertaintyDrawRequest};
use crate::LatentStructure;

/// How an ensemble's draws are weighted in every empirical summary of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DrawWeights {
    /// Every usable draw has the same weight.
    Uniform,
}

/// What an ensemble's draws approximate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum StatisticalTarget {
    /// The sampling distribution of the estimator, by a local (geometric) approximation at the
    /// fitted point: a frequentist quantity, not a posterior.
    LocalFrequentistApproximation,
    /// The same frequentist target refined by sampling importance resampling of a proposal by
    /// the likelihood ratio: not a posterior.
    ImportanceResampledFrequentist,
}

/// What a consumer of an ensemble records about where its draws came from: the provider's own
/// identifiers and metadata, kept verbatim and never read by the consumer's algorithm.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EnsembleProvenance {
    /// `geometry` or `sir`.
    pub provider: String,
    pub report_schema_version: String,
    pub statistical_target: StatisticalTarget,
    pub draw_construction: String,
    #[schemars(with = "String")]
    pub latent_structure: LatentStructure,
    pub chart: String,
    pub weights: DrawWeights,
    /// The provider's own counts over its draws.
    pub counts: DrawCounts,
    /// SIR's counts over its proposal candidates (requested, evaluated, failed, ...), verbatim.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_counts: Option<serde_json::Value>,
    pub qualified: bool,
    pub accepted_unqualified: bool,
    /// The provider's qualification record, verbatim. For SIR it is the resample's record with
    /// SIR's stopping record added as `sir_stopping`, which holds the one condition of SIR's
    /// qualification the resample's record does not: the final proposal was not under-dispersed.
    pub qualification: serde_json::Value,
    /// The provider's metric and provenance records, verbatim.
    pub provider_metadata: serde_json::Value,
    pub source_model_hash: String,
    pub fitted_model_hash: String,
    /// The provider's draw stream (`seed` and construction), verbatim.
    pub draw_request: serde_json::Value,
    /// The natural parameters every member's `natural_values` lists, in order.
    pub parameters: Vec<String>,
}

/// One draw of an ensemble: the complete plan of that draw, or why there is none.
#[derive(Debug, Clone)]
pub struct EnsembleMember {
    /// The draw's index in the provider's report.
    pub source_draw: usize,
    /// The draw's natural values (in [`EnsembleProvenance::parameters`]' order), where it has
    /// any.
    pub natural_values: Option<Vec<f64>>,
    pub plan: std::result::Result<ExecutableModelPlan, String>,
}

/// A provider-neutral uncertainty ensemble: one member per provider draw, in the provider's
/// order.
#[derive(Debug, Clone)]
pub struct UncertaintyEnsemble {
    pub provenance: EnsembleProvenance,
    pub members: Vec<EnsembleMember>,
}

/// Where an ensemble's draws come from.
#[derive(Debug, Clone, Copy)]
pub enum UncertaintySource<'a> {
    /// The uncertainty report the fit itself recorded (`mantra fit`'s default step).
    Recorded,
    /// A SIR report (`mantra sir`), whose embedded report holds its resample.
    Sir(&'a AnySirReport),
}

/// The fields every structure's uncertainty report shares, as one ensemble reads them.
trait EnsembleReport {
    fn schema_version(&self) -> &str;
    fn source_model_hash(&self) -> &str;
    fn fitted_model_hash(&self) -> &str;
    fn draw_request(&self) -> Option<&UncertaintyDrawRequest>;
    fn counts(&self) -> &DrawCounts;
    fn draws(&self) -> &[UncertaintyDraw];
    fn qualified(&self) -> bool;
    fn parameter_names(&self) -> Vec<String>;
    fn provider_name(&self) -> String;
    fn construction(&self) -> String;
    fn chart(&self) -> String;
    fn qualification_json(&self) -> Result<serde_json::Value>;
    fn metadata_json(&self) -> Result<serde_json::Value>;
}

macro_rules! ensemble_report {
    ($report:ty) => {
        impl EnsembleReport for $report {
            fn schema_version(&self) -> &str {
                &self.schema_version
            }
            fn source_model_hash(&self) -> &str {
                &self.source_model_hash
            }
            fn fitted_model_hash(&self) -> &str {
                &self.fitted_model_hash
            }
            fn draw_request(&self) -> Option<&UncertaintyDrawRequest> {
                self.request.draws.as_ref()
            }
            fn counts(&self) -> &DrawCounts {
                &self.counts
            }
            fn draws(&self) -> &[UncertaintyDraw] {
                &self.draws
            }
            fn qualified(&self) -> bool {
                self.qualification.qualified
            }
            fn parameter_names(&self) -> Vec<String> {
                self.parameters
                    .iter()
                    .map(|descriptor| descriptor.parameter.clone())
                    .collect()
            }
            fn provider_name(&self) -> String {
                provider_name(self.provenance.provider)
            }
            fn construction(&self) -> String {
                self.provenance
                    .draw_construction
                    .map_or_else(|| "none".into(), construction_name)
            }
            fn chart(&self) -> String {
                self.provenance.chart.clone()
            }
            fn qualification_json(&self) -> Result<serde_json::Value> {
                to_json(&self.qualification)
            }
            fn metadata_json(&self) -> Result<serde_json::Value> {
                Ok(serde_json::json!({
                    "metric": to_json(&self.metric)?,
                    "provenance": to_json(&self.provenance)?,
                }))
            }
        }
    };
}

ensemble_report!(crate::uncertainty::ParameterUncertaintyReport);
ensemble_report!(crate::occasion_uncertainty::OccasionParameterUncertaintyReport);
ensemble_report!(crate::group_uncertainty::GroupParameterUncertaintyReport);
ensemble_report!(crate::group_chain_uncertainty::GroupChainParameterUncertaintyReport);
ensemble_report!(crate::group_occasion_uncertainty::GroupOccasionParameterUncertaintyReport);

fn to_json<T: Serialize>(value: &T) -> Result<serde_json::Value> {
    serde_json::to_value(value).map_err(|error| MantraError::Serialization(error.to_string()))
}

fn provider_name(provider: crate::uncertainty::UncertaintyProvider) -> String {
    match provider {
        crate::uncertainty::UncertaintyProvider::Geometry => "geometry".into(),
        crate::uncertainty::UncertaintyProvider::Sir => "sir".into(),
    }
}

fn construction_name(construction: crate::uncertainty::DrawConstruction) -> String {
    match construction {
        crate::uncertainty::DrawConstruction::Affine => "affine".into(),
        crate::uncertainty::DrawConstruction::ConnectionAware => "connection_aware".into(),
        crate::uncertainty::DrawConstruction::SamplingImportanceResampling => {
            "sampling_importance_resampling".into()
        }
    }
}

impl UncertaintyEnsemble {
    /// The ensemble of `fit`'s uncertainty from `source`, against `package` (the package the fit
    /// was run on) and `population` (its data, which the fitted plan is bound against). Refused
    /// by name: a report of another model or fit, a covariance-only report, a report of another
    /// latent structure, and an unqualified report without `allow_unqualified`.
    pub fn from_fit(
        package: &ModelPackage,
        fit: &AnyFitResult,
        population: &SegmentedPopulation,
        source: UncertaintySource<'_>,
        allow_unqualified: bool,
    ) -> Result<Self> {
        let structure = fit.latent_structure();
        type Sourced<'r> = (
            &'r dyn EnsembleReport,
            Option<serde_json::Value>,
            Option<serde_json::Value>,
        );
        let (report, candidate_counts, sir_stopping): Sourced<'_> = match source {
            UncertaintySource::Recorded => (recorded_report(fit)?, None, None),
            // SIR's resample is an ordinary report of the structure SIR ran on.
            UncertaintySource::Sir(AnySirReport::SingleLevel(sir)) => {
                require_structure(structure, LatentStructure::SingleLevel)?;
                (
                    &sir.uncertainty,
                    Some(to_json(&sir.candidate_counts)?),
                    Some(to_json(&sir.stopping)?),
                )
            }
            UncertaintySource::Sir(AnySirReport::Occasion(sir)) => {
                require_structure(structure, LatentStructure::Occasion)?;
                (
                    &sir.uncertainty,
                    Some(to_json(&sir.candidate_counts)?),
                    Some(to_json(&sir.stopping)?),
                )
            }
        };
        let source_model_hash = package.semantic_hash()?;
        if report.source_model_hash() != source_model_hash {
            return Err(MantraError::Validation(
                "the uncertainty report is not of the supplied model package (its source model \
                 hash differs)"
                    .into(),
            ));
        }
        let mut fitted_package = package.clone();
        fitted_package.scientific_model = fit.model().clone();
        let fitted_model_hash = fitted_package.semantic_hash()?;
        if report.fitted_model_hash() != fitted_model_hash {
            return Err(MantraError::Validation(
                "the uncertainty report is not of the supplied fit (its fitted model hash \
                 differs)"
                    .into(),
            ));
        }
        let qualified = report.qualified();
        if !qualified && !allow_unqualified {
            return Err(MantraError::Validation(
                "the uncertainty report is unqualified; an ensemble of it needs the explicit \
                 opt-in (allow_unqualified), which is then recorded"
                    .into(),
            ));
        }
        let draw_request = report.draw_request().ok_or_else(|| {
            MantraError::Validation(
                "the uncertainty report holds a covariance only; an ensemble needs its draws"
                    .into(),
            )
        })?;
        if report.draws().is_empty() {
            return Err(MantraError::Validation(
                "the uncertainty report has no draw records".into(),
            ));
        }
        let provider = report.provider_name();
        let statistical_target = match provider.as_str() {
            "sir" => StatisticalTarget::ImportanceResampledFrequentist,
            _ => StatisticalTarget::LocalFrequentistApproximation,
        };
        let base = crate::uncertainty::compile_with_held(&fitted_package, fit.held(), population)?;
        let parameters = report.parameter_names();
        let members = report
            .draws()
            .iter()
            .map(|draw| EnsembleMember {
                source_draw: draw.draw,
                natural_values: draw.natural_values.clone(),
                plan: match (&draw.status, &draw.coordinates) {
                    (Status::Ok, Some(coordinates)) => {
                        apply_draw(structure, &base, coordinates).map_err(|e| e.to_string())
                    }
                    _ => Err(draw
                        .error
                        .clone()
                        .unwrap_or_else(|| "the provider reported this draw as failed".into())),
                },
            })
            .collect();
        let mut qualification = report.qualification_json()?;
        if let (Some(stopping), serde_json::Value::Object(record)) =
            (sir_stopping, &mut qualification)
        {
            record.insert("sir_stopping".into(), stopping);
        }
        Ok(Self {
            provenance: EnsembleProvenance {
                provider,
                report_schema_version: report.schema_version().into(),
                statistical_target,
                draw_construction: report.construction(),
                latent_structure: structure,
                chart: report.chart(),
                weights: DrawWeights::Uniform,
                counts: report.counts().clone(),
                candidate_counts,
                qualified,
                accepted_unqualified: !qualified && allow_unqualified,
                qualification,
                provider_metadata: report.metadata_json()?,
                source_model_hash,
                fitted_model_hash,
                draw_request: to_json(draw_request)?,
                parameters,
            },
            members,
        })
    }

    /// The number of members with a usable plan.
    pub fn usable(&self) -> usize {
        self.members
            .iter()
            .filter(|member| member.plan.is_ok())
            .count()
    }
}

fn require_structure(fit: LatentStructure, report: LatentStructure) -> Result<()> {
    if fit != report {
        return Err(MantraError::Validation(format!(
            "the SIR report is of a fit of {} plans, the fit of {} plans",
            report.name(),
            fit.name()
        )));
    }
    Ok(())
}

/// The report `fit` recorded for its own structure.
fn recorded_report(fit: &AnyFitResult) -> Result<&dyn EnsembleReport> {
    let missing = || {
        MantraError::Validation(format!(
            "the fit records no uncertainty report{}",
            fit.uncertainty_unavailable()
                .map(|reason| format!(" ({reason})"))
                .unwrap_or_default()
        ))
    };
    Ok(match fit {
        AnyFitResult::SingleLevel(result) => {
            let report = result.uncertainty.as_ref().ok_or_else(missing)?;
            report.refuse_conditional_on_network_weights("an uncertainty ensemble")?;
            report
        }
        AnyFitResult::Occasion(result) => result.uncertainty.as_ref().ok_or_else(missing)?,
        AnyFitResult::Group(result) => result.uncertainty.as_ref().ok_or_else(missing)?,
        AnyFitResult::GroupChain(result) => result.uncertainty.as_ref().ok_or_else(missing)?,
        AnyFitResult::GroupOccasion(result) => result.uncertainty.as_ref().ok_or_else(missing)?,
        AnyFitResult::SegmentedOccasion(_) => {
            return Err(MantraError::Unsupported(
                "a segmented occasion-level fit (issue #293) has no uncertainty ensemble: its \
                 covariance is its objective's observed Hessian, which no draw-to-plan view reads"
                    .into(),
            ))
        }
    })
}

/// The outer parameter-draw axis of a derived-metrics request from an uncertainty report of any
/// latent structure (issue #512): the report's own schema says which. A single-level report is
/// read by [`crate::parameter_draws_from_uncertainty_report`] unchanged. A structured one is held
/// to the same rules, and each draw is applied by the chart its provider drew it in.
///
/// Refused by name: a report of another package or latent structure, one with no draws, an
/// unqualified one without `allow_unqualified`, and draws whose coordinates are not those of the
/// plan `held` gives (a structured report does not record what its fit held).
pub fn parameter_draws_from_any_uncertainty_report(
    package: &ModelPackage,
    population: &SegmentedPopulation,
    report: &[u8],
    held: Option<&mantra_model::held::HeldParameterRequest>,
    allow_unqualified: bool,
) -> Result<mantra_engine::derived_metrics::ParameterDraws> {
    use mantra_engine::derived_metrics::{ParameterDraw, ParameterDraws};
    #[derive(Deserialize)]
    struct Versioned {
        schema_version: String,
    }
    fn read<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> Result<T> {
        serde_json::from_slice(bytes).map_err(|error| {
            MantraError::Serialization(format!("parameter uncertainty report: {error}"))
        })
    }
    let (structure, report): (LatentStructure, Box<dyn EnsembleReport>) = match read::<Versioned>(
        report,
    )?
    .schema_version
    .as_str()
    {
        crate::occasion_uncertainty::OCCASION_PARAMETER_UNCERTAINTY_REPORT_SCHEMA => (
            LatentStructure::Occasion,
            Box::new(read::<
                crate::occasion_uncertainty::OccasionParameterUncertaintyReport,
            >(report)?),
        ),
        crate::group_uncertainty::GROUP_PARAMETER_UNCERTAINTY_REPORT_SCHEMA => (
            LatentStructure::Group,
            Box::new(read::<
                crate::group_uncertainty::GroupParameterUncertaintyReport,
            >(report)?),
        ),
        crate::group_chain_uncertainty::GROUP_CHAIN_PARAMETER_UNCERTAINTY_REPORT_SCHEMA => (
            LatentStructure::GroupChain,
            Box::new(read::<
                crate::group_chain_uncertainty::GroupChainParameterUncertaintyReport,
            >(report)?),
        ),
        crate::group_occasion_uncertainty::GROUP_OCCASION_PARAMETER_UNCERTAINTY_REPORT_SCHEMA => (
            LatentStructure::GroupOccasion,
            Box::new(read::<
                crate::group_occasion_uncertainty::GroupOccasionParameterUncertaintyReport,
            >(report)?),
        ),
        _ => {
            return crate::parameter_draws_from_uncertainty_report(
                package,
                population,
                &read(report)?,
                held,
                allow_unqualified,
            )
        }
    };
    if report.source_model_hash() != package.semantic_hash()? {
        return Err(MantraError::Validation(
            "parameter uncertainty report does not match the supplied model package".into(),
        ));
    }
    let qualified = report.qualified();
    if !qualified && !allow_unqualified {
        return Err(MantraError::Validation(
            "parameter uncertainty report is unqualified; explicit caller opt-in is required"
                .into(),
        ));
    }
    if report.draw_request().is_none() || report.draws().is_empty() {
        return Err(MantraError::Validation(
            "parameter uncertainty report contains covariance only; derived metrics need draws"
                .into(),
        ));
    }
    let base = crate::uncertainty::compile_with_held(package, held, population)?;
    let of_plan = mantra_engine::latent_structure(&base, "derived metrics")?;
    if of_plan != structure {
        return Err(MantraError::Validation(format!(
            "the uncertainty report is of a fit of {} plans, the model of {} plans",
            structure.name(),
            of_plan.name()
        )));
    }
    let draws: Vec<ParameterDraw> = report
        .draws()
        .iter()
        .map(|draw| ParameterDraw {
            source_draw: draw.draw,
            model: match (&draw.status, &draw.coordinates) {
                (Status::Ok, Some(coordinates)) => {
                    apply_draw(structure, &base, coordinates).map_err(|e| e.to_string())
                }
                _ => Err(draw
                    .error
                    .clone()
                    .unwrap_or_else(|| "the provider reported this draw as failed".into())),
            },
        })
        .collect();
    let source = std::collections::BTreeMap::from([
        (
            "report_schema_version".to_string(),
            report.schema_version().to_string(),
        ),
        ("provider".to_string(), report.provider_name()),
        ("draw_construction".to_string(), report.construction()),
        ("qualified".to_string(), qualified.to_string()),
        ("accepted_unqualified".to_string(), (!qualified).to_string()),
        (
            "source_model_hash".to_string(),
            report.source_model_hash().to_string(),
        ),
        (
            "fitted_model_hash".to_string(),
            report.fitted_model_hash().to_string(),
        ),
    ]);
    Ok(ParameterDraws { draws, source })
}

/// One draw's coordinates applied to the fitted plan by the chart its structure's provider read
/// them in.
pub(crate) fn apply_draw(
    structure: LatentStructure,
    base: &ExecutableModelPlan,
    coordinates: &[f64],
) -> Result<ExecutableModelPlan> {
    match structure {
        LatentStructure::SegmentedOccasion => Err(MantraError::Unsupported(
            "a segmented occasion-level fit (issue #293) has no uncertainty ensemble".into(),
        )),
        LatentStructure::SingleLevel => {
            let expected = crate::geometric_uncertainty::coordinates_of(base)?.len();
            if coordinates.len() != expected {
                return Err(MantraError::Validation(format!(
                    "uncertainty draw coordinate dimension mismatch: expected {expected}, got {}",
                    coordinates.len()
                )));
            }
            crate::geometric_uncertainty::apply_coordinates_of(base, coordinates)
        }
        LatentStructure::Occasion | LatentStructure::Group | LatentStructure::GroupOccasion => {
            let template = crate::read_coordinates(base)?;
            let expected = template.to_vec().len();
            if coordinates.len() != expected {
                return Err(MantraError::Validation(format!(
                    "{} uncertainty draw coordinate dimension mismatch: expected {expected}, got {}",
                    match structure {
                        LatentStructure::Occasion => "occasion",
                        LatentStructure::Group => "group",
                        // This arm reads the joint chart of these three only.
                        LatentStructure::GroupOccasion
                        | LatentStructure::SingleLevel
                        | LatentStructure::GroupChain
                        | LatentStructure::SegmentedOccasion => "group+occasion",
                    },
                    coordinates.len()
                )));
            }
            crate::apply_coordinates(base, &template.with_vec(coordinates))
        }
        LatentStructure::GroupChain => {
            crate::geometric_uncertainty_group_chain::apply_group_chain_coordinates(
                base,
                coordinates,
            )
        }
    }
}

/// The joint chart point `[fixed; omega; pi; rho; residual]` a plan reads (the occasion, group and
/// group-with-occasion providers' draw coordinates): what a check that a member is its draw reads
/// back.
pub fn joint_chart_coordinates(plan: &ExecutableModelPlan) -> Result<Vec<f64>> {
    Ok(crate::read_coordinates(plan)?.to_vec())
}

//! The provenance of a prior made from an earlier fit by `mantra prior from-fit`
//! (`docs/population-priors.md` section 9). The conversion itself is `mantra-project`'s; this is
//! the record it writes into the document, so a fit reading the document carries it.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PriorConversionRecord {
    /// The source run bundle's manifest SHA-256, when converted from a bundle directory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_manifest_sha256: Option<String>,
    /// The source project attempt, when converted from a project.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_attempt: Option<String>,
    /// SHA-256 of the source fit's `estimates.json`.
    pub estimates_sha256: String,
    /// SHA-256 of the source's `parameter-uncertainty.json`.
    pub uncertainty_sha256: String,
    /// SHA-256 of the source's events file; a fit whose events hash equals it is refused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_events_sha256: Option<String>,
    pub source_model_hash: String,
    pub source_engine_version: String,
    pub source_converged: bool,
    pub uncertainty_qualified: bool,
    /// `--allow-unqualified`: an unqualified or ridged source accepted by the caller.
    pub allow_unqualified: bool,
    pub metric_operator: String,
    pub metric_outcome: String,
    pub effective_relative_ridge: f64,
    pub mapping: Vec<ParameterMapping>,
    /// `chart` (`gaussian_in_declared_chart`) or `natural` (`natural_delta_method`, lossy).
    pub transport: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub precision_multiplier: Option<f64>,
    /// The caller's declaration: `none`, `disjoint_subjects` or `unknown`.
    pub data_overlap: String,
    /// The source was prior-informed and its local posterior was declared the new prior.
    pub source_posterior_as_prior: bool,
    /// Digests of the priors already contained in this one; a fit may not declare them again.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ancestral_prior_digests: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub covariance_units: Vec<CovarianceUnitConversion>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParameterMapping {
    pub source: String,
    pub target: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CovarianceUnitConversion {
    pub source_effects: Vec<String>,
    pub target_effects: Vec<String>,
    /// How the source estimate is read: `nwpri` or `mode`.
    pub center_as: String,
    /// The caller's degrees of freedom.
    pub df: f64,
    /// Karlsson's `2 (omega / SE)^2` per diagonal, for reference only; never applied.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub karlsson_reference_df: Vec<f64>,
}

use super::document::{
    InverseWishartInput, PopulationPriorDocument, PopulationPriorFactor, PriorMeasure,
    PriorSupport, POPULATION_PRIOR_SCHEMA,
};
use crate::{FitResult, MatrixSummary, ParameterUncertaintyReport};
use mantra_model::{residual_chart_domain, ExecutableModelPlan, ParameterDomain, ParameterRole};
use mantra_types::{MantraError, Result};

/// How a fit's covariance is carried into the prior (`docs/population-priors.md` section 9).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PriorTransport {
    /// `gaussian_in_declared_chart`: the report's coordinate covariance, a chart-measure
    /// Gaussian; every mapped parameter's chart must be the source's.
    Chart,
    /// `natural_delta_method`: the delta-method natural covariance, a natural-measure Gaussian;
    /// a lossy re-expression (a Gaussian in one chart is not one in another).
    Natural,
}

/// How an estimated covariance is read as an inverse-Wishart's matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CovarianceCenter {
    Nwpri,
    Mode,
}

/// The caller's declaration of how the source's data relate to the destination's.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DataOverlap {
    None,
    DisjointSubjects,
    Unknown,
}

impl DataOverlap {
    fn label(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::DisjointSubjects => "disjoint_subjects",
            Self::Unknown => "unknown",
        }
    }
}

/// One covariance unit carried from the source's estimate.
#[derive(Debug, Clone, PartialEq)]
pub struct CovarianceUnitRequest {
    pub source_effects: Vec<String>,
    pub target_effects: Vec<String>,
    pub df: f64,
}

/// What a caller declares to turn a fit into a prior.
#[derive(Debug, Clone, PartialEq)]
pub struct PriorConversionRequest {
    pub mapping: Vec<ParameterMapping>,
    pub covariance_units: Vec<CovarianceUnitRequest>,
    pub center: CovarianceCenter,
    pub transport: PriorTransport,
    pub data_overlap: DataOverlap,
    pub precision_multiplier: Option<f64>,
    pub allow_unqualified: bool,
    pub source_posterior_as_prior: bool,
}

/// The source of a conversion: the fit, its uncertainty report and what identifies them.
pub struct ConversionSource<'a> {
    pub fit: &'a FitResult,
    pub report: &'a ParameterUncertaintyReport,
    pub estimates_sha256: String,
    pub uncertainty_sha256: String,
    pub manifest_sha256: Option<String>,
    pub attempt: Option<String>,
    pub events_sha256: Option<String>,
    pub engine_version: String,
}

fn refused(message: String) -> MantraError {
    MantraError::Validation(format!("prior from a fit: {message}"))
}

fn index_of(summary: &MatrixSummary, name: &str) -> Result<usize> {
    summary
        .parameters
        .iter()
        .position(|p| p == name)
        .ok_or_else(|| {
            refused(format!(
                "the uncertainty report has no coordinate `{name}` (a held parameter or a `same` \
                 replica has none of its own)"
            ))
        })
}

/// The source parameter's coordinate label in the report and its chart's domain.
fn source_chart(fit: &FitResult, id: &str) -> Result<(String, ParameterDomain, f64)> {
    let parameter = fit
        .model
        .parameters
        .iter()
        .find(|p| p.id.0 == id)
        .ok_or_else(|| refused(format!("the source fit has no parameter `{id}`")))?;
    // A residual relation's auxiliary (issue #98) is on its own domain's chart.
    let auxiliary = fit.model.parameter_relations.iter().any(|relation| {
        relation.block.is_none()
            && relation.auxiliary.as_ref().is_some_and(|a| a.0 == id)
            && fit
                .model
                .parameters
                .iter()
                .any(|p| p.role == ParameterRole::Residual && relation.source.contains(&p.id))
    });
    let chart = if parameter.role == ParameterRole::Residual && !auxiliary {
        residual_chart_domain(parameter.domain)
    } else {
        parameter.domain
    };
    Ok((chart.coordinate_label(id), chart, parameter.value))
}

fn target_chart(plan: &ExecutableModelPlan, id: &str) -> Result<ParameterDomain> {
    let parameter = plan
        .model
        .parameters
        .iter()
        .find(|p| p.id.0 == id)
        .ok_or_else(|| refused(format!("the destination model has no parameter `{id}`")))?;
    Ok(if parameter.role == ParameterRole::Residual {
        plan.residual_coordinate_domain(&parameter.id)
    } else {
        parameter.domain
    })
}

/// A resolved, inspectable prior from an earlier fit (`docs/population-priors.md` section 9),
/// checked against the destination plan it will be read with.
pub fn prior_from_fit(
    source: &ConversionSource<'_>,
    request: &PriorConversionRequest,
    target: &ExecutableModelPlan,
) -> Result<PopulationPriorDocument> {
    let fit = source.fit;
    let report = source.report;
    report.refuse_conditional_on_network_weights("prior from-fit")?;
    if !fit.converged {
        return Err(refused(
            "the source fit did not converge; its point is not an estimate a prior can be \
             centred on"
                .into(),
        ));
    }
    if request.mapping.is_empty() && request.covariance_units.is_empty() {
        return Err(refused(
            "declare at least one `--map SOURCE=TARGET` or covariance unit: matching parameters by \
             name is not a mapping"
                .into(),
        ));
    }
    let mut ancestral = Vec::new();
    // The covariance read: the posterior's local one for a prior-informed source, declared so.
    let (coordinate, natural, qualified, outcome, ridge) = match &fit.population_prior {
        Some(record) => {
            if !request.source_posterior_as_prior {
                return Err(refused(format!(
                    "the source fit was already under the population prior sha256:{}; its \
                     estimate contains that prior. Declare `--source-posterior-as-prior` to take \
                     its local posterior as the new prior (the ancestral prior is then recorded and \
                     may not be declared again)",
                    record.digest
                )));
            }
            let posterior = report.posterior_local.as_ref().ok_or_else(|| {
                refused("the prior-informed source's report has no posterior_local".into())
            })?;
            ancestral.push(record.digest.clone());
            if let Some(provenance) = &record.declaration.provenance {
                ancestral.extend(provenance.ancestral_prior_digests.iter().cloned());
            }
            (
                &posterior.coordinate_matrix_summary,
                &posterior.natural_matrix_summary,
                posterior.qualified(),
                format!("{:?}", posterior.metric_spectrum.outcome),
                posterior.effective_relative_ridge,
            )
        }
        None => {
            if request.source_posterior_as_prior {
                return Err(refused(
                    "--source-posterior-as-prior: the source fit has no population prior".into(),
                ));
            }
            (
                &report.coordinate_matrix_summary,
                &report.natural_matrix_summary,
                report.qualification.qualified,
                format!("{:?}", report.qualification.metric),
                report.provenance.effective_relative_ridge,
            )
        }
    };
    if (!qualified || ridge > 0.0) && !request.allow_unqualified {
        return Err(refused(format!(
            "the source's uncertainty is unqualified (metric {outcome}, relative ridge {ridge}): \
             its covariance is not the curvature of its objective. Declare `--allow-unqualified` \
             to accept it (recorded)"
        )));
    }
    let mut factors = Vec::new();
    if !request.mapping.is_empty() {
        let summary = match request.transport {
            PriorTransport::Chart => coordinate,
            PriorTransport::Natural => natural,
        };
        let covariance = summary.covariance.as_ref().ok_or_else(|| {
            refused(
                "the uncertainty report has no covariance: a point estimate alone is not a \
                     prior (it would be infinitely informative)"
                    .into(),
            )
        })?;
        let mut indices = Vec::new();
        let mut mean = Vec::new();
        let mut charts = Vec::new();
        let mut bounded = false;
        for map in &request.mapping {
            let (label, chart, value) = source_chart(fit, &map.source)?;
            let target = target_chart(target, &map.target)?;
            match request.transport {
                PriorTransport::Chart => {
                    if target.chart_name() != chart.chart_name() {
                        return Err(refused(format!(
                            "`{}` is on the `{}` chart in the source and `{}` is on `{}` in the \
                             destination; chart transport needs one chart (declare `--transport \
                             natural` for the lossy delta-method re-expression)",
                            map.source,
                            chart.chart_name(),
                            map.target,
                            target.chart_name()
                        )));
                    }
                    indices.push(index_of(summary, &label)?);
                    mean.push(chart.to_coordinate(value)?);
                    charts.push(target.chart_name().to_string());
                }
                PriorTransport::Natural => {
                    indices.push(index_of(summary, &map.source)?);
                    mean.push(value);
                    bounded |= !matches!(target, ParameterDomain::Real);
                }
            }
        }
        // The marginal covariance: the submatrix of the covariance, never of the precision.
        let block: Vec<Vec<f64>> = indices
            .iter()
            .map(|&i| indices.iter().map(|&j| covariance[i][j]).collect())
            .collect();
        let parameters: Vec<String> = request.mapping.iter().map(|m| m.target.clone()).collect();
        factors.push(match request.transport {
            PriorTransport::Chart => PopulationPriorFactor::MultivariateNormal {
                parameters,
                measure: PriorMeasure::Chart,
                charts: Some(charts),
                mean,
                covariance: Some(block),
                precision: None,
                precision_multiplier: request.precision_multiplier,
                support: None,
            },
            PriorTransport::Natural => PopulationPriorFactor::MultivariateNormal {
                parameters,
                measure: PriorMeasure::Natural,
                charts: None,
                mean,
                covariance: Some(block),
                precision: None,
                precision_multiplier: request.precision_multiplier,
                support: bounded.then_some(PriorSupport::TruncateToParameterDomain),
            },
        });
    }
    let mut units = Vec::new();
    for unit in &request.covariance_units {
        if unit.source_effects.len() != unit.target_effects.len() || unit.source_effects.is_empty()
        {
            return Err(refused(
                "a covariance unit maps as many source effects as destination effects".into(),
            ));
        }
        let effect_index = |id: &str| -> Result<(usize, usize)> {
            for (b, block) in fit.model.random_effects.iter().enumerate() {
                if let Some(i) = block.effects.iter().position(|e| e.0 == id) {
                    return Ok((b, i));
                }
            }
            Err(refused(format!(
                "the source fit has no random effect `{id}`"
            )))
        };
        let positions: Vec<(usize, usize)> = unit
            .source_effects
            .iter()
            .map(|e| effect_index(e))
            .collect::<Result<_>>()?;
        if positions.iter().any(|(b, _)| *b != positions[0].0) {
            return Err(refused(
                "a covariance unit's source effects are in one random-effect block".into(),
            ));
        }
        let block = &fit.model.random_effects[positions[0].0];
        let matrix: Vec<Vec<f64>> = positions
            .iter()
            .map(|(_, i)| {
                positions
                    .iter()
                    .map(|(_, j)| block.covariance[*i][*j])
                    .collect()
            })
            .collect();
        // Karlsson's reference: 2 (omega / SE(omega))^2 per diagonal, never applied.
        let karlsson = unit
            .source_effects
            .iter()
            .zip(&matrix)
            .enumerate()
            .filter_map(|(k, (effect, row))| {
                let name = format!("omega_variance[{effect}]");
                let i = natural.parameters.iter().position(|p| *p == name)?;
                let variance = natural.covariance.as_ref()?[i][i];
                (variance > 0.0).then(|| 2.0 * row[k] * row[k] / variance)
            })
            .collect();
        let input = match request.center {
            CovarianceCenter::Nwpri => InverseWishartInput::Nwpri {
                omega_p: matrix,
                df: unit.df,
            },
            CovarianceCenter::Mode => InverseWishartInput::Mode {
                matrix,
                df: unit.df,
            },
        };
        factors.push(PopulationPriorFactor::InverseWishart {
            block: None,
            effects: unit.target_effects.clone(),
            input,
        });
        units.push(CovarianceUnitConversion {
            source_effects: unit.source_effects.clone(),
            target_effects: unit.target_effects.clone(),
            center_as: match request.center {
                CovarianceCenter::Nwpri => "nwpri".into(),
                CovarianceCenter::Mode => "mode".into(),
            },
            df: unit.df,
            karlsson_reference_df: karlsson,
        });
    }
    let document = PopulationPriorDocument {
        schema_version: POPULATION_PRIOR_SCHEMA.into(),
        description: Some(format!(
            "made by `mantra prior from-fit` from the fit with estimates sha256 {}",
            source.estimates_sha256
        )),
        factors,
        provenance: Some(PriorConversionRecord {
            source_manifest_sha256: source.manifest_sha256.clone(),
            source_attempt: source.attempt.clone(),
            estimates_sha256: source.estimates_sha256.clone(),
            uncertainty_sha256: source.uncertainty_sha256.clone(),
            source_events_sha256: source.events_sha256.clone(),
            source_model_hash: report.source_model_hash.clone(),
            source_engine_version: source.engine_version.clone(),
            source_converged: fit.converged,
            uncertainty_qualified: qualified,
            allow_unqualified: request.allow_unqualified,
            metric_operator: format!("{:?}", report.request.metric_operator),
            metric_outcome: outcome,
            effective_relative_ridge: ridge,
            mapping: request.mapping.clone(),
            transport: match request.transport {
                PriorTransport::Chart => "chart".into(),
                PriorTransport::Natural => "natural".into(),
            },
            precision_multiplier: request.precision_multiplier,
            data_overlap: request.data_overlap.label().into(),
            source_posterior_as_prior: request.source_posterior_as_prior,
            ancestral_prior_digests: ancestral,
            covariance_units: units,
        }),
        policy: None,
    };
    // What the destination will read: every refusal of a fit's resolution, now.
    super::ResolvedPopulationPrior::resolve(&document, target)?;
    Ok(document)
}

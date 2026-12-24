//! Covariate effects (issue #380): the labelled contrasts a covariate analysis reports, from
//! whichever report holds them, as one row type the forest, the ridgeline, the combined
//! forest-ridgeline and the effect profile are drawn from.
//!
//! A row is one contrast of one parameter: a continuous covariate moved from its reference to a
//! value, or a categorical covariate's level against its reference level, on a declared scale
//! (the shift on the parameter's chart, null 0, or the ratio to the reference, null 1). It names
//! its estimand (a FREM effect conditional on the covariate alone is not the one adjusted for the
//! others, and neither is a conditional model's coefficient contrast), its method and objective,
//! and its interval's source and qualification. Rows of different estimands are different series:
//! they sit on the same row of the figure only where covariate, value, reference and scale are
//! the same, and nothing is rescaled to make them so. A row whose source has intervals alone is
//! drawn as an estimate and named as having no distribution, never given an implied one.

use crate::forest::{forest, ForestRequest, ForestRow, ForestView, RowDensity};
use crate::stat::StatError;
use crate::{
    builder, Column, DataTable, EmptyPanels, Facet, FacetScales, FacetVariable, Figure, Geom,
    GroupLayout, IntervalDefinition, Layer, Mapping, Qualification, ReferenceLine, Scale,
    SeriesRole, Transform,
};
use mantra_frem::report::{FremEstimate, FremParameterLink, FremReport};
use mantra_frem::{FremContrastDraws, FremDrawQuantityKind, FremDrawScale};
use mantra_postre::full_model::FullModelReport;
use mantra_postre::reference::Reference;

/// The scale a contrast is drawn on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EffectScale {
    /// The shift on the parameter's chart (a difference): null 0.
    Shift,
    /// The ratio of the parameter to its value at the reference: null 1.
    Ratio,
}

impl EffectScale {
    pub fn null(self) -> f64 {
        match self {
            Self::Shift => 0.0,
            Self::Ratio => 1.0,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Shift => "shift",
            Self::Ratio => "ratio",
        }
    }
}

/// What is contrasted with what.
#[derive(Debug, Clone, PartialEq)]
pub enum EffectContrast {
    /// A continuous covariate at `value` against `reference`, in `unit`.
    Value {
        value: f64,
        reference: f64,
        unit: String,
    },
    /// A categorical covariate's `level` against `against`.
    Level { level: String, against: String },
    /// A coefficient per unit of its term, not a contrast between two covariate values.
    Coefficient { label: String },
}

/// The quantity a row estimates. Two rows are comparable only under the same estimand.
#[derive(Debug, Clone, PartialEq)]
pub enum Estimand {
    /// FREM: the effect conditional on `subset` (the covariate alone: its marginal effect; with
    /// others: adjusted for them). `all` where the subset is every covariate of the model: each
    /// mutually adjusted.
    FremConditional { subset: Vec<String>, all: bool },
    /// FREM: a categorical level contrast, adjusted for the continuous covariates named.
    FremLevel { adjusted_for: Vec<String> },
    /// FREM: an ordinal covariate's level contrast through its latent coordinate.
    FremOrdinal,
    /// FREM: a continuous covariate's effect not adjusted for the categorical covariates.
    FremUnadjusted,
    /// A conditional covariate model with every candidate group in it.
    FullModel,
    /// A coefficient of a reference fit.
    ReferenceCoefficient,
}

impl Estimand {
    /// What the estimand is conditional on, as the tail of a note.
    fn conditioning(&self) -> String {
        match self {
            Self::FremConditional { subset, all: true } => format!(
                "; each effect conditional on {} together",
                subset.join(", ")
            ),
            Self::FremConditional { subset, .. } if subset.len() > 1 => {
                format!("; conditional on {} together", subset.join(", "))
            }
            Self::FremConditional { .. } => "; conditional on the covariate alone".into(),
            Self::FremLevel { adjusted_for } if adjusted_for.is_empty() => {
                "; a level contrast unadjusted for the continuous covariates".into()
            }
            Self::FremLevel { .. } => String::new(),
            Self::FremOrdinal => "; not adjusted for any other covariate".into(),
            Self::FremUnadjusted => "; a mixture over the categorical cells".into(),
            Self::FullModel => "; every candidate group in the model at once".into(),
            Self::ReferenceCoefficient => "; a coefficient per unit of its term".into(),
        }
    }

    /// The series name: what a reader must know before comparing two rows.
    fn label(&self, covariate: &str) -> String {
        match self {
            Self::FremConditional { subset, all } => {
                let others: Vec<&str> = subset
                    .iter()
                    .map(String::as_str)
                    .filter(|name| *name != covariate)
                    .collect();
                if others.is_empty() {
                    "FREM marginal".into()
                } else if *all {
                    "FREM mutually adjusted".into()
                } else {
                    format!("FREM adjusted for {}", others.join(", "))
                }
            }
            Self::FremLevel { adjusted_for } if adjusted_for.is_empty() => "FREM marginal".into(),
            Self::FremLevel { adjusted_for } => {
                format!("FREM adjusted for {}", adjusted_for.join(", "))
            }
            Self::FremOrdinal => "FREM through the latent".into(),
            Self::FremUnadjusted => "FREM unadjusted for the categorical covariates".into(),
            Self::FullModel => "full model".into(),
            Self::ReferenceCoefficient => "reference coefficients".into(),
        }
    }
}

/// The draws behind a row, with what they are draws of.
#[derive(Debug, Clone, PartialEq)]
pub struct EffectDraws {
    pub values: Vec<f64>,
    pub description: String,
}

/// One labelled contrast.
#[derive(Debug, Clone, PartialEq)]
pub struct EffectRow {
    /// The individual parameter (or, where the source names none, the random effect).
    pub parameter: String,
    pub covariate: String,
    pub contrast: EffectContrast,
    pub estimand: Estimand,
    pub scale: EffectScale,
    /// The method and the objective it estimated under, as its report names them.
    pub method: String,
    pub objective: Option<String>,
    pub estimate: f64,
    pub interval: Option<(f64, f64)>,
    pub definition: IntervalDefinition,
    pub draws: Option<EffectDraws>,
}

/// An estimate, its interval where it has one, and what the interval is.
type Estimated = (f64, Option<(f64, f64)>, IntervalDefinition);
/// A point of an effect profile: its order, the covariate's value, the effect and its interval.
type CurvePoint = (usize, f64, f64, Option<(f64, f64)>);

fn number(value: f64) -> String {
    let text = format!("{value:.4}");
    let text = text.trim_end_matches('0').trim_end_matches('.');
    if text.is_empty() || text == "-" {
        "0".into()
    } else {
        text.into()
    }
}

impl EffectRow {
    /// The row's name on the figure: covariate, value and reference, so two rows share one only
    /// where all three are the same.
    pub fn item(&self) -> String {
        match &self.contrast {
            EffectContrast::Value {
                value,
                reference,
                unit,
            } => format!(
                "{} {} vs {} {unit}",
                self.covariate,
                number(*value),
                number(*reference)
            )
            .trim_end()
            .to_string(),
            EffectContrast::Level { level, against } => {
                format!("{} {level} vs {against}", self.covariate)
            }
            EffectContrast::Coefficient { label } => label.clone(),
        }
    }

    /// The row's series: its method's estimand.
    pub fn series(&self) -> String {
        self.estimand.label(&self.covariate)
    }
}

/// Which of a FREM estimate's two uncertainties an interval is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FremInterval {
    /// The delta-method standard error, as a Wald interval at the requested level (on the shift;
    /// a ratio's is its exponential).
    Delta,
    /// The report's draw quantiles, at its lowest and highest probability.
    Draws,
    /// The draw quantiles where the report has them, the delta method otherwise.
    Auto,
}

/// How a FREM report's contrasts are read.
#[derive(Debug, Clone, PartialEq)]
pub struct FremEffectsRequest {
    pub scale: EffectScale,
    pub interval: FremInterval,
    /// The level of a delta-method interval.
    pub level: f64,
}

fn z_of(level: f64) -> f64 {
    mantra_engine::diagnostics::refined_standard_normal_quantile(0.5 + 0.5 * level)
}

struct FremUncertainty<'a> {
    report: &'a FremReport,
    draws: Option<&'a FremContrastDraws>,
    request: &'a FremEffectsRequest,
}

impl FremUncertainty<'_> {
    fn qualification(&self) -> Qualification {
        match &self.report.uncertainty {
            Some(u) if u.qualified => Qualification::Qualified,
            Some(u) => Qualification::Unqualified {
                reason: format!(
                    "the fit's uncertainty report is not qualified (status {})",
                    serde_json::to_value(u.status)
                        .ok()
                        .and_then(|v| v.as_str().map(str::to_string))
                        .unwrap_or_default()
                ),
            },
            None => Qualification::NotStated,
        }
    }

    /// The estimate and interval of a quantity from its shift and, where the report has one,
    /// its ratio.
    fn interval(
        &self,
        shift: &FremEstimate,
        ratio: Option<&FremEstimate>,
        log_link: bool,
    ) -> Option<Estimated> {
        let scale = self.request.scale;
        if scale == EffectScale::Ratio && !log_link {
            return None;
        }
        let exp = mantra_types::math::exp;
        let to_scale = |v: f64| match scale {
            EffectScale::Shift => v,
            EffectScale::Ratio => exp(v),
        };
        let estimate = to_scale(shift.estimate);
        let uncertainty = self.report.uncertainty.as_ref();
        let quantiles = match (scale, ratio) {
            (EffectScale::Ratio, Some(ratio)) => ratio.draw_quantiles.clone(),
            // No ratio quantiles in the report (an adjusted level contrast): the shift's, taken
            // through the exponential.
            (EffectScale::Ratio, None) => shift
                .draw_quantiles
                .as_ref()
                .map(|q| q.iter().map(|v| exp(*v)).collect()),
            (EffectScale::Shift, _) => shift.draw_quantiles.clone(),
        };
        let probabilities = uncertainty.map(|u| u.quantile_probabilities.as_slice());
        let from_draws = match (&quantiles, probabilities) {
            (Some(q), Some(p)) if q.len() >= 2 && q.len() == p.len() => {
                let (low, high) = (p[0], p[p.len() - 1]);
                let u = uncertainty.expect("probabilities come with the uncertainty");
                Some((
                    (q[0], q[q.len() - 1]),
                    IntervalDefinition {
                        description: format!(
                            "{}th to {}th percentile over {} draws of the fit's uncertainty report{}",
                            number(100.0 * low),
                            number(100.0 * high),
                            u.draws,
                            if u.failed_draws > 0 {
                                format!(" ({} failed draws left out)", u.failed_draws)
                            } else {
                                String::new()
                            }
                        ),
                        source: Some("uncertainty draws".into()),
                        level: Some(high - low),
                        scale: Some(scale.name().into()),
                        qualification: self.qualification(),
                    },
                ))
            }
            _ => None,
        };
        let from_delta = shift.standard_error.map(|se| {
            let z = z_of(self.request.level);
            (
                (
                    to_scale(shift.estimate - z * se),
                    to_scale(shift.estimate + z * se),
                ),
                IntervalDefinition {
                    description: format!(
                        "{}% Wald interval, delta method on the fitted point's coordinate covariance{}",
                        number(100.0 * self.request.level),
                        if scale == EffectScale::Ratio {
                            ", formed on the shift and exponentiated"
                        } else {
                            ""
                        }
                    ),
                    source: Some("delta method".into()),
                    level: Some(self.request.level),
                    scale: Some("shift".into()),
                    qualification: self.qualification(),
                },
            )
        });
        let chosen = match self.request.interval {
            FremInterval::Delta => from_delta,
            FremInterval::Draws => from_draws,
            FremInterval::Auto => from_draws.or(from_delta),
        };
        Some(match chosen {
            Some((interval, definition)) => (estimate, Some(interval), definition),
            None => (
                estimate,
                None,
                IntervalDefinition {
                    source: Some("none".into()),
                    ..IntervalDefinition::described(
                        "no interval: the report has no uncertainty of this kind",
                    )
                },
            ),
        })
    }

    /// The retained draws of one quantity, on the requested scale.
    #[allow(clippy::too_many_arguments)]
    fn draws_of(
        &self,
        kind: FremDrawQuantityKind,
        effect: &str,
        covariate: &str,
        subset: &[String],
        value: Option<f64>,
        level: Option<&str>,
        against: Option<&str>,
    ) -> Option<EffectDraws> {
        let draws = self.draws?;
        let column = |scale: FremDrawScale| {
            draws.header.quantities.iter().position(|q| {
                q.kind == kind
                    && q.effect == effect
                    && q.covariate == covariate
                    && q.subset == subset
                    && q.value == value
                    && q.level.as_deref() == level
                    && q.against.as_deref() == against
                    && q.scale == scale
            })
        };
        let exp = mantra_types::math::exp;
        // The ratio's own column where the artifact has one; else the shift's through the
        // exponential, the same map the report's ratio is.
        let (index, through_exp) = match self.request.scale {
            EffectScale::Shift => (column(FremDrawScale::Shift)?, false),
            EffectScale::Ratio => match column(FremDrawScale::Ratio) {
                Some(index) => (index, false),
                None => (column(FremDrawScale::Shift)?, true),
            },
        };
        let values: Vec<f64> = draws
            .draws
            .iter()
            .filter_map(|d| d.values.as_ref().map(|v| v[index]))
            .map(|v| if through_exp { exp(v) } else { v })
            .collect();
        let failed = draws.draws.len() - values.len();
        Some(EffectDraws {
            description: format!(
                "{} draws of the fit's uncertainty report{}",
                values.len(),
                if failed > 0 {
                    format!(" ({failed} failed draws left out)")
                } else {
                    String::new()
                }
            ),
            values,
        })
    }
}

/// The parameter a FREM effect acts on, and whether through a log link.
fn frem_parameter(link: &FremParameterLink, effect: &str) -> (String, bool) {
    match link {
        FremParameterLink::Log { individual, .. } => (individual.clone(), true),
        FremParameterLink::Identity { individual, .. } => (individual.clone(), false),
        FremParameterLink::Unrecognized => (effect.to_string(), false),
    }
}

/// A FREM report's contrasts as rows, with what could not be one. `draws` is the report's
/// retained artifact, checked against the report's record of it.
pub fn frem_rows(
    report: &FremReport,
    draws: Option<&FremContrastDraws>,
    request: &FremEffectsRequest,
) -> Result<(Vec<EffectRow>, Vec<String>), String> {
    if let Some(draws) = draws {
        let record = report.contrast_draws.as_ref().ok_or_else(|| {
            "the FREM report names no contrast draws: these are not its own".to_string()
        })?;
        draws.verify(record).map_err(|e| e.to_string())?;
    }
    let uncertainty = FremUncertainty {
        report,
        draws,
        request,
    };
    let method = "FREM".to_string();
    let objective = Some("LaplaceContinuous joint observed-data likelihood p(y, c)".to_string());
    let mut rows = Vec::new();
    let mut no_ratio: Vec<String> = Vec::new();
    let mut skip_ratio = |parameter: &str| {
        if !no_ratio.iter().any(|p| p == parameter) {
            no_ratio.push(parameter.to_string());
        }
    };
    let covariate_of = |name: &str| report.covariates.iter().find(|c| c.covariate == name);
    // The links, by effect, as the first subset states them.
    let links: Vec<(String, FremParameterLink)> = report
        .subsets
        .first()
        .map(|s| {
            s.effects
                .iter()
                .map(|e| (e.effect.clone(), e.link.clone()))
                .collect()
        })
        .unwrap_or_default();
    let link_of = |effect: &str| {
        links
            .iter()
            .find(|(name, _)| name == effect)
            .map(|(_, link)| link.clone())
            .unwrap_or(FremParameterLink::Unrecognized)
    };
    let mut seen: Vec<&Vec<String>> = Vec::new();
    for subset in &report.subsets {
        // A requested subset that repeats one already reported is the same estimand.
        if seen.contains(&&subset.subset) {
            continue;
        }
        seen.push(&subset.subset);
        for effect in &subset.effects {
            let (parameter, log_link) = frem_parameter(&effect.link, &effect.effect);
            for contrast in &effect.contrasts {
                let Some(covariate) = covariate_of(&contrast.covariate) else {
                    continue;
                };
                let Some((estimate, interval, definition)) =
                    uncertainty.interval(&contrast.shift, contrast.ratio.as_ref(), log_link)
                else {
                    skip_ratio(&parameter);
                    continue;
                };
                rows.push(EffectRow {
                    parameter: parameter.clone(),
                    covariate: contrast.covariate.clone(),
                    contrast: EffectContrast::Value {
                        value: contrast.value,
                        reference: covariate.transform.reference(),
                        unit: covariate.unit.clone(),
                    },
                    estimand: Estimand::FremConditional {
                        all: subset.subset.len() > 1
                            && subset.subset.len() == report.covariates.len(),
                        subset: subset.subset.clone(),
                    },
                    scale: request.scale,
                    method: method.clone(),
                    objective: objective.clone(),
                    estimate,
                    interval,
                    definition,
                    draws: uncertainty.draws_of(
                        FremDrawQuantityKind::Contrast,
                        &effect.effect,
                        &contrast.covariate,
                        &subset.subset,
                        Some(contrast.value),
                        None,
                        None,
                    ),
                });
            }
        }
    }
    if let Some(categorical) = &report.categorical {
        for covariate in &categorical.covariates {
            // A level against the reference level; pairs of other levels are not contrasts
            // against the reference.
            for contrast in covariate
                .contrasts
                .iter()
                .filter(|c| c.against == covariate.reference)
            {
                for effect in &contrast.effects {
                    let (parameter, log_link) =
                        frem_parameter(&link_of(&effect.effect), &effect.effect);
                    let unadjusted =
                        std::iter::once((Vec::new(), &effect.shift, effect.ratio.as_ref()));
                    let adjusted = effect
                        .adjusted
                        .iter()
                        .map(|a| (a.subset.clone(), &a.shift, None));
                    for (subset, shift, ratio) in unadjusted.chain(adjusted) {
                        let Some((estimate, interval, definition)) =
                            uncertainty.interval(shift, ratio, log_link)
                        else {
                            skip_ratio(&parameter);
                            continue;
                        };
                        rows.push(EffectRow {
                            parameter: parameter.clone(),
                            covariate: covariate.covariate.clone(),
                            contrast: EffectContrast::Level {
                                level: contrast.level.clone(),
                                against: contrast.against.clone(),
                            },
                            draws: uncertainty.draws_of(
                                FremDrawQuantityKind::LevelContrast,
                                &effect.effect,
                                &covariate.covariate,
                                &subset,
                                None,
                                Some(&contrast.level),
                                Some(&contrast.against),
                            ),
                            estimand: Estimand::FremLevel {
                                adjusted_for: subset,
                            },
                            scale: request.scale,
                            method: method.clone(),
                            objective: objective.clone(),
                            estimate,
                            interval,
                            definition,
                        });
                    }
                }
            }
        }
        for ordinal in &categorical.ordinal {
            for contrast in &ordinal.contrasts {
                for effect in &contrast.effects {
                    let (parameter, log_link) =
                        frem_parameter(&link_of(&effect.effect), &effect.effect);
                    let Some((estimate, interval, definition)) =
                        uncertainty.interval(&effect.shift, effect.ratio.as_ref(), log_link)
                    else {
                        skip_ratio(&parameter);
                        continue;
                    };
                    rows.push(EffectRow {
                        parameter,
                        covariate: ordinal.covariate.clone(),
                        contrast: EffectContrast::Level {
                            level: contrast.level.clone(),
                            against: contrast.against.clone(),
                        },
                        estimand: Estimand::FremOrdinal,
                        scale: request.scale,
                        method: method.clone(),
                        objective: objective.clone(),
                        estimate,
                        interval,
                        definition,
                        draws: uncertainty.draws_of(
                            FremDrawQuantityKind::OrdinalContrast,
                            &effect.effect,
                            &ordinal.covariate,
                            &[],
                            None,
                            Some(&contrast.level),
                            Some(&contrast.against),
                        ),
                    });
                }
            }
        }
        for effect in &categorical.unadjusted_effects {
            let Some(covariate) = covariate_of(&effect.covariate) else {
                continue;
            };
            let (parameter, log_link) = frem_parameter(&link_of(&effect.effect), &effect.effect);
            let Some((estimate, interval, definition)) =
                uncertainty.interval(&effect.shift, None, log_link)
            else {
                skip_ratio(&parameter);
                continue;
            };
            rows.push(EffectRow {
                parameter,
                covariate: effect.covariate.clone(),
                contrast: EffectContrast::Value {
                    value: effect.value,
                    reference: covariate.transform.reference(),
                    unit: covariate.unit.clone(),
                },
                estimand: Estimand::FremUnadjusted,
                scale: request.scale,
                method: method.clone(),
                objective: objective.clone(),
                estimate,
                interval,
                definition,
                draws: uncertainty.draws_of(
                    FremDrawQuantityKind::UnadjustedContrast,
                    &effect.effect,
                    &effect.covariate,
                    &[],
                    Some(effect.value),
                    None,
                    None,
                ),
            });
        }
    }
    let mut notes = Vec::new();
    // A parameter the joint block does not reach: every contrast is the null exactly, with no
    // spread. Named once, and left out of the rows.
    let mut unreached: Vec<String> = Vec::new();
    for row in &rows {
        if unreached.contains(&row.parameter) {
            continue;
        }
        let exact = |r: &EffectRow| {
            r.estimate == r.scale.null() && r.interval.is_none_or(|(low, high)| low == high)
        };
        if rows
            .iter()
            .filter(|r| r.parameter == row.parameter)
            .all(exact)
        {
            unreached.push(row.parameter.clone());
        }
    }
    if !unreached.is_empty() {
        rows.retain(|r| !unreached.contains(&r.parameter));
        notes.push(format!(
            "not drawn (no covariate reaches it in this model: every contrast is the null exactly): {}",
            unreached.join(", ")
        ));
    }
    if !no_ratio.is_empty() {
        notes.push(format!(
            "no ratio (the report recognizes no log link): {}",
            no_ratio.join(", ")
        ));
    }
    if let Some(u) = &report.uncertainty {
        if u.failed_draws > 0 {
            notes.push(format!(
                "FREM: {} of {} uncertainty draws failed and are in no quantile or distribution",
                u.failed_draws,
                u.draws + u.failed_draws
            ));
        }
    } else {
        notes.push("FREM: no uncertainty report, so no interval".into());
    }
    Ok((rows, notes))
}

/// A PostRe full model's contrasts as rows (`mantra.postre-full-model/v1alpha1`).
pub fn full_model_rows(
    report: &FullModelReport,
    scale: EffectScale,
) -> (Vec<EffectRow>, Vec<String>) {
    let mut rows = Vec::new();
    let mut no_ratio = Vec::new();
    let definition = IntervalDefinition {
        description: format!(
            "{}% Wald interval from the recycled objective's Hessian at the full model's fit",
            number(100.0 * report.request.level)
        ),
        source: Some("mantra postre full-model".into()),
        level: Some(report.request.level),
        scale: Some("shift".into()),
        qualification: Qualification::Unqualified {
            reason: "a research estimate: it carries neither the held parameters' uncertainty nor the importance estimate's Monte Carlo error".into(),
        },
    };
    for group in &report.groups {
        for contrast in &group.contrasts {
            let kind = match (&contrast.level, contrast.value, &group.reference_level) {
                (Some(level), _, Some(against)) => EffectContrast::Level {
                    level: level.clone(),
                    against: against.clone(),
                },
                (None, Some(value), _) => EffectContrast::Value {
                    value,
                    reference: group.reference.unwrap_or(f64::NAN),
                    unit: group.unit.clone().unwrap_or_default(),
                },
                _ => EffectContrast::Coefficient {
                    label: format!("{} at {}", group.group, contrast.at),
                },
            };
            let (estimate, interval) = match scale {
                EffectScale::Shift => (
                    contrast.shift.estimate,
                    (contrast.shift.lower, contrast.shift.upper),
                ),
                EffectScale::Ratio => match contrast.ratio {
                    Some([estimate, lower, upper]) => (estimate, (lower, upper)),
                    None => {
                        if !no_ratio.contains(&group.group) {
                            no_ratio.push(group.group.clone());
                        }
                        continue;
                    }
                },
            };
            rows.push(EffectRow {
                parameter: group.individual_parameter.clone(),
                covariate: group.covariate.clone(),
                contrast: kind,
                estimand: Estimand::FullModel,
                scale,
                method: "PostRe full model".into(),
                objective: Some(report.objective.clone()),
                estimate,
                interval: Some(interval),
                definition: definition.clone(),
                draws: None,
            });
        }
    }
    let mut notes = Vec::new();
    if !no_ratio.is_empty() {
        notes.push(format!(
            "no ratio (not a log chart): {}",
            no_ratio.join(", ")
        ));
    }
    (rows, notes)
}

fn quantile(values: &[f64], p: f64) -> Option<f64> {
    mantra_types::quantile::quantile(values, p, mantra_types::quantile::QuantileType::Type7).0
}

/// A PostRe reference fit's coefficients with their draws (`mantra postre select`): each a
/// coefficient per unit of its term, never a contrast between two covariate values.
pub fn reference_rows(reference: &Reference, level: f64) -> Vec<EffectRow> {
    let qualification = if reference.qualified {
        Qualification::Qualified
    } else {
        Qualification::Unqualified {
            reason: if reference.unqualified_because.is_empty() {
                "the reference is not qualified".into()
            } else {
                reference.unqualified_because.join("; ")
            },
        }
    };
    let (low, high) = (0.5 - 0.5 * level, 0.5 + 0.5 * level);
    reference
        .labels
        .iter()
        .enumerate()
        .map(|(k, label)| {
            let values: Vec<f64> = reference
                .draws
                .iter()
                .filter_map(|draw| draw.get(k).copied())
                .collect();
            let interval = quantile(&values, low).zip(quantile(&values, high));
            let (parameter, covariate) = match label.split_once('~') {
                Some((parameter, rest)) => (
                    parameter.to_string(),
                    rest.split(':').next().unwrap_or(rest).to_string(),
                ),
                None => ("coefficients".to_string(), label.clone()),
            };
            EffectRow {
                parameter,
                covariate,
                contrast: EffectContrast::Coefficient {
                    label: label.clone(),
                },
                estimand: Estimand::ReferenceCoefficient,
                scale: EffectScale::Shift,
                method: "PostRe reference".into(),
                objective: Some(reference.objective.clone()),
                estimate: reference.point.get(k).copied().unwrap_or(f64::NAN),
                interval,
                definition: IntervalDefinition {
                    description: format!(
                        "central {}% of {} reference draws (Hyndman-Fan type 7)",
                        number(100.0 * level),
                        values.len()
                    ),
                    source: Some("reference draws".into()),
                    level: Some(level),
                    scale: Some("shift".into()),
                    qualification: qualification.clone(),
                },
                draws: (!values.is_empty()).then(|| EffectDraws {
                    description: format!(
                        "{} draws of the PostRe reference{}",
                        values.len(),
                        if reference.draws_out_of_support > 0 {
                            format!(
                                " ({} left support and were dropped)",
                                reference.draws_out_of_support
                            )
                        } else {
                            String::new()
                        }
                    ),
                    values,
                }),
            }
        })
        .collect()
}

/// What an effects figure draws.
#[derive(Debug, Clone, PartialEq)]
pub struct EffectsRequest {
    pub scale: EffectScale,
    pub view: ForestView,
}

fn value_scale(scale: EffectScale) -> Scale {
    match scale {
        EffectScale::Shift => Scale::continuous("shift on the parameter's chart"),
        EffectScale::Ratio => {
            Scale::continuous("ratio to the reference").with_transform(Transform::Log10)
        }
    }
}

/// Names the forest's own `panel` facet variable for what its panels are.
fn label_panels(figure: &mut Figure, label: &str) {
    let rename = |variable: &mut FacetVariable| {
        if variable.column == "panel" {
            variable.label = label.to_string();
        }
    };
    match &mut figure.facet {
        Some(Facet::Grid { rows, cols, .. }) => {
            rows.iter_mut().chain(cols.iter_mut()).for_each(rename);
        }
        Some(Facet::Wrap { variables, .. }) => variables.iter_mut().for_each(rename),
        None => {}
    }
}

/// What each series is, once: its method, objective and what it is conditional on. Each
/// layer's interval is named by the layer itself.
fn series_notes(rows: &[&EffectRow]) -> Vec<String> {
    let mut notes: Vec<String> = Vec::new();
    for row in rows {
        let note = format!(
            "{}: {}{}{}",
            row.series(),
            row.method,
            row.objective
                .as_ref()
                .map(|o| format!(" under {o}"))
                .unwrap_or_default(),
            row.estimand.conditioning()
        );
        if !notes.contains(&note) {
            notes.push(note);
        }
    }
    notes
}

/// The forest, the ridgeline or the two side by side, of the rows on the request's scale: a
/// row per contrast, a series per estimand, a panel per parameter where there are several, the
/// null line of the scale. Rows on another scale are named and left out.
pub fn effects_figure(
    title: &str,
    rows: &[EffectRow],
    request: &EffectsRequest,
    notes: &[String],
) -> Result<Figure, String> {
    let (kept, other): (Vec<&EffectRow>, Vec<&EffectRow>) =
        rows.iter().partition(|r| r.scale == request.scale);
    if kept.is_empty() {
        return Err(format!(
            "insufficient inputs: no effect on the {} scale",
            request.scale.name()
        ));
    }
    let mut parameters: Vec<&str> = Vec::new();
    for row in &kept {
        if !parameters.contains(&row.parameter.as_str()) {
            parameters.push(&row.parameter);
        }
    }
    let panelled = parameters.len() > 1;
    let forest_rows: Vec<ForestRow> = kept
        .iter()
        .map(|row| ForestRow {
            item: row.item(),
            series: row.series(),
            panel: panelled.then(|| row.parameter.clone()),
            estimate: row.estimate,
            interval: row.interval,
            definition: row.definition.clone(),
            density: row.draws.as_ref().map(|d| RowDensity::Draws {
                values: d.values.clone(),
                description: d.description.clone(),
            }),
        })
        .collect();
    let mut forest_request = ForestRequest::new(value_scale(request.scale));
    forest_request.layout = GroupLayout::Overlay;
    forest_request.reference = Some(request.scale.null());
    forest_request.view = request.view;
    let mut figure =
        forest(title, &forest_rows, &forest_request).map_err(|StatError(message)| message)?;
    builder::stamp(&mut figure, "covariate-effects");
    label_panels(&mut figure, "parameter");
    if !panelled {
        figure.notes.push(format!("parameter: {}", parameters[0]));
    }
    figure.notes.extend(series_notes(&kept));
    figure.notes.push(format!(
        "null: {} ({})",
        number(request.scale.null()),
        match request.scale {
            EffectScale::Shift => "a difference on the parameter's chart",
            EffectScale::Ratio => "a ratio to the value at the reference",
        }
    ));
    if !other.is_empty() {
        figure.notes.push(format!(
            "{} rows are on another scale and are not drawn",
            other.len()
        ));
    }
    figure.notes.extend(notes.iter().cloned());
    Ok(figure)
}

/// The effect of one continuous covariate over a grid of its values: a line per estimand with
/// its interval, a panel per parameter, the reference marked and the observed range of the
/// covariate shaded with its count (`support`: every observed baseline value).
pub fn profile_figure(
    title: &str,
    rows: &[EffectRow],
    covariate: &str,
    scale: EffectScale,
    support: &[f64],
    notes: &[String],
) -> Result<Figure, String> {
    struct Point<'a> {
        value: f64,
        row: &'a EffectRow,
    }
    let mut reference = None;
    let mut unit = String::new();
    let mut points: Vec<Point> = Vec::new();
    for row in rows
        .iter()
        .filter(|r| r.covariate == covariate && r.scale == scale)
    {
        if let EffectContrast::Value {
            value,
            reference: r,
            unit: u,
        } = &row.contrast
        {
            if reference.is_some_and(|known: f64| known != *r) {
                return Err(format!(
                    "the contrasts of {covariate} are against different references: a profile takes one"
                ));
            }
            reference = Some(*r);
            unit = u.clone();
            points.push(Point { value: *value, row });
        }
    }
    let mut grid: Vec<f64> = points.iter().map(|p| p.value).collect();
    grid.sort_by(f64::total_cmp);
    grid.dedup();
    let Some(reference) = reference.filter(|_| grid.len() >= 3) else {
        return Err(format!(
            "insufficient inputs: a profile of {covariate} needs its contrasts at three values or more on the {} scale (the report request's `contrasts`), and the source has {}",
            scale.name(),
            grid.len()
        ));
    };
    let mut parameters: Vec<String> = Vec::new();
    let mut series: Vec<String> = Vec::new();
    for p in &points {
        if !parameters.contains(&p.row.parameter) {
            parameters.push(p.row.parameter.clone());
        }
        if !series.contains(&p.row.series()) {
            series.push(p.row.series());
        }
    }
    let x = Scale::Continuous {
        label: covariate.to_string(),
        unit: (!unit.is_empty()).then(|| unit.clone()),
        transform: Transform::Linear,
        limits: None,
        breaks: None,
        reverse: false,
        numbers: None,
    };
    let mut figure = Figure::new(title, x, value_scale(scale));
    builder::stamp(&mut figure, "covariate-effects");
    let finite: Vec<f64> = support.iter().copied().filter(|v| v.is_finite()).collect();
    if let (Some(low), Some(high)) = (
        finite.iter().copied().reduce(f64::min),
        finite.iter().copied().reduce(f64::max),
    ) {
        figure.push_reference(
            "observed range",
            ReferenceLine::VerticalBand {
                from: low,
                to: high,
            },
        );
        figure.notes.push(format!(
            "shaded: the observed range of {covariate}, {} to {} {unit} ({} subjects with a value)",
            number(low),
            number(high),
            finite.len()
        ));
    } else {
        figure.notes.push(format!(
            "no observed value of {covariate} was given: data support is not shown"
        ));
    }
    figure.push_reference("null", ReferenceLine::Horizontal { y: scale.null() });
    figure.push_reference("reference", ReferenceLine::Vertical { x: reference });
    for (k, name) in series.iter().enumerate() {
        let mine: Vec<&Point> = points.iter().filter(|p| &p.row.series() == name).collect();
        // (parameter, value, effect, interval): the report's contrasts and, between them, the
        // reference itself, where the effect is the null exactly (`h(reference) = 0`).
        let mut curve: Vec<CurvePoint> = mine
            .iter()
            .map(|p| {
                let parameter = parameters
                    .iter()
                    .position(|name| *name == p.row.parameter)
                    .expect("a parameter of the points");
                (parameter, p.value, p.row.estimate, p.row.interval)
            })
            .collect();
        for parameter in 0..parameters.len() {
            let has_interval = curve.iter().any(|c| c.0 == parameter && c.3.is_some());
            if curve.iter().any(|c| c.0 == parameter) {
                let null = scale.null();
                curve.push((
                    parameter,
                    reference,
                    null,
                    has_interval.then_some((null, null)),
                ));
            }
        }
        curve.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
        let table = format!("profile{k}");
        figure.tables.push(
            DataTable::new(&table)
                .with(Column::finite("value", curve.iter().map(|c| c.1)))
                .with(Column::finite("effect", curve.iter().map(|c| c.2)))
                .with(Column::number(
                    "lower",
                    curve.iter().map(|c| c.3.map(|i| i.0)).collect(),
                ))
                .with(Column::number(
                    "upper",
                    curve.iter().map(|c| c.3.map(|i| i.1)).collect(),
                ))
                .with(Column::category(
                    "parameter",
                    parameters.clone(),
                    curve.iter().map(|c| Some(c.0 as u32)).collect(),
                )),
        );
        if mine.iter().any(|p| p.row.interval.is_some()) {
            let mut band = Layer::new(format!("band{k}"), name, SeriesRole::Estimate, Geom::Ribbon);
            band.table = Some(table.clone());
            band.mapping = Mapping {
                x: Some("value".into()),
                ymin: Some("lower".into()),
                ymax: Some("upper".into()),
                group: Some("parameter".into()),
                ..Mapping::default()
            };
            band.interval = Some(mine[0].row.definition.clone());
            band.attached_to = Some(format!("line{k}"));
            band.in_legend = false;
            figure.layers.push(band);
        }
        let mut line = Layer::new(format!("line{k}"), name, SeriesRole::Estimate, Geom::Line);
        line.table = Some(table);
        line.mapping = Mapping {
            x: Some("value".into()),
            y: Some("effect".into()),
            group: Some("parameter".into()),
            ..Mapping::default()
        };
        figure.layers.push(line);
    }
    if parameters.len() > 1 {
        figure.facet = Some(Facet::Wrap {
            variables: vec![FacetVariable {
                column: "parameter".into(),
                label: "parameter".into(),
                levels: parameters.clone(),
            }],
            columns: 2,
            scales: FacetScales::Fixed,
            empty: EmptyPanels::Show,
        });
    } else {
        figure.notes.push(format!("parameter: {}", parameters[0]));
    }
    let kept: Vec<&EffectRow> = points.iter().map(|p| p.row).collect();
    figure.notes.extend(series_notes(&kept));
    figure.notes.push(format!(
        "reference: {covariate} = {} {unit}, where every effect is {} by definition (a point of each curve)",
        number(reference),
        number(scale.null())
    ));
    figure.notes.extend(notes.iter().cloned());
    Ok(figure)
}

/// What a FREM variability figure shows of each parameter and conditioning subset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Variability {
    /// `1 - V_S / Omega`: the share of the random effect's variance the subset explains.
    FractionExplained,
    /// `V_S`: the variance remaining given the subset.
    RemainingVariance,
}

/// A FREM report's remaining variability (issue #380): for each response effect and each
/// conditioning subset, the fraction of its variance the subset explains, or the variance that
/// remains, with the report's interval.
pub fn frem_variability_figure(
    title: &str,
    report: &FremReport,
    what: Variability,
    request: &FremEffectsRequest,
) -> Result<Figure, String> {
    // A variance or a fraction has no ratio scale: its interval is read on its own.
    let own = FremEffectsRequest {
        scale: EffectScale::Shift,
        ..request.clone()
    };
    let uncertainty = FremUncertainty {
        report,
        draws: None,
        request: &own,
    };
    let mut rows = Vec::new();
    let mut seen: Vec<&Vec<String>> = Vec::new();
    for subset in &report.subsets {
        if seen.contains(&&subset.subset) {
            continue;
        }
        seen.push(&subset.subset);
        let item = if subset.subset.is_empty() {
            "no covariate".to_string()
        } else {
            subset.subset.join(", ")
        };
        for effect in &subset.effects {
            let (parameter, _) = frem_parameter(&effect.link, &effect.effect);
            let quantity = match what {
                Variability::FractionExplained => &effect.fraction_explained,
                Variability::RemainingVariance => &effect.remaining_variance,
            };
            let (estimate, interval, definition) = uncertainty
                .interval(quantity, None, false)
                .expect("the shift scale has every quantity");
            rows.push(ForestRow {
                item: item.clone(),
                series: "FREM".into(),
                panel: Some(parameter),
                estimate,
                interval,
                definition,
                density: None,
            });
        }
    }
    if rows.is_empty() {
        return Err("insufficient inputs: the FREM report has no subset".into());
    }
    let value = match what {
        Variability::FractionExplained => {
            Scale::continuous("fraction of the random effect's variance explained")
        }
        Variability::RemainingVariance => {
            Scale::continuous("remaining variance of the random effect")
        }
    };
    let mut forest_request = ForestRequest::new(value);
    forest_request.reference = (what == Variability::FractionExplained).then_some(0.0);
    let mut figure = forest(title, &rows, &forest_request).map_err(|StatError(message)| message)?;
    builder::stamp(&mut figure, "frem-variability");
    label_panels(&mut figure, "parameter");
    // One series: the panels name the parameters, and a legend would repeat nothing new.
    for layer in &mut figure.layers {
        layer.in_legend = false;
    }
    figure.notes.push(
        "rows: the covariates conditioned on together; each number is conditional on exactly those"
            .into(),
    );
    figure.notes.push(match what {
        Variability::FractionExplained => {
            "fraction explained: 1 - V_S / Omega, of the random effect's variance on its own scale"
                .into()
        }
        Variability::RemainingVariance => {
            "remaining variance: V_S, the random effect's variance given the subset".into()
        }
    });
    if let Some(u) = &report.uncertainty {
        if u.failed_draws > 0 {
            figure.notes.push(format!(
                "{} of {} uncertainty draws failed and are in no quantile",
                u.failed_draws,
                u.draws + u.failed_draws
            ));
        }
    } else {
        figure
            .notes
            .push("no uncertainty report, so no interval".into());
    }
    Ok(figure)
}

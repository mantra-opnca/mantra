//! Predictive checks of a FREM model (issue #405, `docs/vpc.md`, "FREM models"). A FREM plan's
//! response records are compared as any plan's, but only against a simulation that says which
//! experiment it ran (`mantra frem simulate`): the response model given each subject's recorded
//! covariates (`conditional_on_recorded_covariates`), or the joint model, in which each replicate
//! draws the covariates with the effects. In the joint experiment the drawn covariates are
//! checked as their own variables: each continuous covariate's quantiles over subjects, each
//! ordinal or categorical covariate's level proportions, observed against the replicates'.

use mantra_data::SegmentedPopulation;
use mantra_engine::frem::{FremSimulationExperiment, SimulatedFremCell, SimulatedFremCovariate};
use mantra_model::ExecutableModelPlan;
use mantra_types::quantile::QuantileType;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::vpc::{quantile_of, sorted};

/// What a FREM simulation adds to a check's sources: its experiment and, for the joint one, the
/// covariates and cells it drew.
#[derive(Debug, Clone, Copy)]
pub struct FremContext<'a> {
    pub experiment: FremSimulationExperiment,
    pub covariates: &'a [SimulatedFremCovariate],
    pub cells: &'a [SimulatedFremCell],
}

/// The quantiles a FREM covariate is compared at where the check's request declares none of its
/// own (a categorical, Kaplan-Meier or derived-metric check).
pub const DEFAULT_COVARIATE_QUANTILES: [f64; 3] = [0.05, 0.5, 0.95];

/// One quantile over subjects of a FREM covariate: observed, and the replicates' median and
/// interval of the same quantile.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CovariateQuantile {
    pub probability: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub simulated_median: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub simulated_lower: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub simulated_upper: Option<f64>,
}

/// A continuous FREM covariate's quantiles over subjects, in the model's declared unit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ContinuousCovariateCheck {
    pub covariate: String,
    pub unit: String,
    /// Subjects with a recorded value; those without one are missing, never imputed.
    pub observed_subjects: usize,
    pub missing_subjects: usize,
    pub quantiles: Vec<CovariateQuantile>,
}

/// One level's share of subjects: observed (of the subjects with a recorded level), and the
/// replicates' median and interval.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LevelShare {
    pub level: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub simulated_median: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub simulated_lower: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub simulated_upper: Option<f64>,
}

/// An ordinal or categorical FREM covariate's level shares.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LevelCovariateCheck {
    pub covariate: String,
    pub observed_subjects: usize,
    pub missing_subjects: usize,
    pub levels: Vec<LevelShare>,
}

/// What a check of a FREM model says of its experiment and, in the joint experiment, of the
/// covariates the replicates drew.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FremCheck {
    pub experiment: FremSimulationExperiment,
    pub experiment_description: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub continuous: Vec<ContinuousCovariateCheck>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub levels: Vec<LevelCovariateCheck>,
}

/// The covariates a FREM plan models jointly: every continuous and ordinal coordinate's, and
/// every categorical covariate of its cell table.
pub fn modelled_covariates(plan: &ExecutableModelPlan) -> Vec<String> {
    let Some(block) = plan.frem() else {
        return Vec::new();
    };
    let mut out: Vec<String> = block
        .covariates
        .iter()
        .map(|c| c.covariate.0.clone())
        .collect();
    if let Some(categories) = &block.categories {
        out.extend(categories.covariates.iter().map(|c| c.covariate.0.clone()));
    }
    out
}

/// In the joint experiment each replicate draws the modelled covariates, so a stratum or a
/// selection on one read from the recorded values would put a replicate's subjects where their
/// drawn covariates do not: refused by name, with the experiment that keeps them.
pub fn refuse_drawn_covariates<'a>(
    plan: &ExecutableModelPlan,
    frem: &FremContext<'_>,
    read: impl IntoIterator<Item = (&'a str, &'static str)>,
) -> Result<(), String> {
    if frem.experiment != FremSimulationExperiment::Joint {
        return Ok(());
    }
    let modelled = modelled_covariates(plan);
    for (covariate, by) in read {
        if modelled.iter().any(|m| m == covariate) {
            return Err(format!(
                "{by} reads `{covariate}`, which the joint FREM experiment draws in each replicate: \
                 a subject's recorded value would place its replicates where their drawn values do \
                 not. Check the response by the conditional experiment \
                 (`frem simulate --experiment conditional`), which keeps the recorded covariates, \
                 and the covariate itself by this check's `frem` section"
            ));
        }
    }
    Ok(())
}

fn interval_of(values: Vec<f64>, kind: QuantileType, interval: f64) -> [Option<f64>; 3] {
    let lower_p = (1.0 - interval) / 2.0;
    let s = sorted(values);
    [
        quantile_of(&s, 0.5, kind),
        quantile_of(&s, lower_p, kind),
        quantile_of(&s, 1.0 - lower_p, kind),
    ]
}

/// The FREM section of a check: the experiment, and in the joint experiment each modelled
/// covariate observed (each subject's recorded baseline value, in the declared unit) against the
/// replicates' drawn values. `replicates` is the simulation's count; a replicate in which a
/// subject drew nothing (a failed subject simulation) has that subject out of its denominator.
pub fn frem_check(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    frem: &FremContext<'_>,
    replicates: usize,
    quantiles: &[f64],
    kind: QuantileType,
    interval: f64,
) -> Result<FremCheck, String> {
    let block = plan
        .frem()
        .ok_or("a FREM simulation was given for a model with no FREM covariate block")?;
    let mut check = FremCheck {
        experiment: frem.experiment,
        experiment_description: frem.experiment.description().into(),
        continuous: Vec::new(),
        levels: Vec::new(),
    };
    if frem.experiment != FremSimulationExperiment::Joint {
        return Ok(check);
    }
    for covariate in &block.covariates {
        let name = &covariate.covariate.0;
        let drawn: Vec<&SimulatedFremCovariate> = frem
            .covariates
            .iter()
            .filter(|c| c.covariate.0 == *name)
            .collect();
        if let Some(ordinal) = &covariate.ordinal {
            let mut observed = Vec::new();
            for subject in &population.subjects {
                let levels =
                    mantra_engine::covariates::resolve_subject_categorical_covariates(subject);
                if let Some((_, level)) = levels.iter().find(|(k, _)| k.0 == *name) {
                    observed.push(level.to_string());
                }
            }
            let per_replicate: Vec<Vec<String>> = (0..replicates)
                .map(|k| {
                    drawn
                        .iter()
                        .filter(|c| c.replicate == k)
                        .filter_map(|c| c.level.clone())
                        .collect()
                })
                .collect();
            check.levels.push(level_check(
                name,
                &ordinal.levels,
                &observed,
                population.subjects.len(),
                &per_replicate,
                kind,
                interval,
            ));
            continue;
        }
        let scale = covariate.recorded_scale.ok_or_else(|| {
            format!(
                "the FREM covariate `{name}` has no recorded scale: the plan was not checked \
                 against the events' declarations"
            )
        })?;
        let mut observed = Vec::new();
        for subject in &population.subjects {
            let values = mantra_engine::covariates::resolve_subject_covariates(subject);
            if let Some((_, v)) = values.iter().find(|(k, _)| k.0 == *name) {
                observed.push(scale * v);
            }
        }
        let observed_sorted = sorted(observed.clone());
        let mut per_quantile: Vec<Vec<f64>> = vec![Vec::new(); quantiles.len()];
        for k in 0..replicates {
            let values = sorted(
                drawn
                    .iter()
                    .filter(|c| c.replicate == k)
                    .map(|c| c.value)
                    .collect(),
            );
            for (i, p) in quantiles.iter().enumerate() {
                if let Some(v) = quantile_of(&values, *p, kind) {
                    per_quantile[i].push(v);
                }
            }
        }
        check.continuous.push(ContinuousCovariateCheck {
            covariate: name.clone(),
            unit: covariate.unit.symbol.clone(),
            observed_subjects: observed.len(),
            missing_subjects: population.subjects.len() - observed.len(),
            quantiles: quantiles
                .iter()
                .zip(per_quantile)
                .map(|(p, values)| {
                    let [median, lower, upper] = interval_of(values, kind, interval);
                    CovariateQuantile {
                        probability: *p,
                        observed: quantile_of(&observed_sorted, *p, kind),
                        simulated_median: median,
                        simulated_lower: lower,
                        simulated_upper: upper,
                    }
                })
                .collect(),
        });
    }
    if let Some(categories) = &block.categories {
        for covariate in &categories.covariates {
            let name = &covariate.covariate.0;
            let mut observed = Vec::new();
            for subject in &population.subjects {
                let levels =
                    mantra_engine::covariates::resolve_subject_categorical_covariates(subject);
                if let Some((_, level)) = levels.iter().find(|(k, _)| k.0 == *name) {
                    observed.push(level.to_string());
                }
            }
            let per_replicate: Vec<Vec<String>> = (0..replicates)
                .map(|k| {
                    frem.cells
                        .iter()
                        .filter(|c| c.replicate == k)
                        .filter_map(|c| c.levels.get(name).cloned())
                        .collect()
                })
                .collect();
            check.levels.push(level_check(
                name,
                &covariate.levels,
                &observed,
                population.subjects.len(),
                &per_replicate,
                kind,
                interval,
            ));
        }
    }
    Ok(check)
}

fn level_check(
    name: &str,
    levels: &[String],
    observed: &[String],
    subjects: usize,
    per_replicate: &[Vec<String>],
    kind: QuantileType,
    interval: f64,
) -> LevelCovariateCheck {
    let share = |values: &[String], level: &str| -> Option<f64> {
        (!values.is_empty())
            .then(|| values.iter().filter(|v| *v == level).count() as f64 / values.len() as f64)
    };
    LevelCovariateCheck {
        covariate: name.to_string(),
        observed_subjects: observed.len(),
        missing_subjects: subjects - observed.len(),
        levels: levels
            .iter()
            .map(|level| {
                let simulated: Vec<f64> = per_replicate
                    .iter()
                    .filter_map(|values| share(values, level))
                    .collect();
                let [median, lower, upper] = interval_of(simulated, kind, interval);
                LevelShare {
                    level: level.clone(),
                    observed: share(observed, level),
                    simulated_median: median,
                    simulated_lower: lower,
                    simulated_upper: upper,
                }
            })
            .collect(),
    }
}

/// Every stratum or selection covariate a request reads, with what reads it.
pub(crate) fn read_covariates<'a>(
    stratify: Option<&'a crate::vpc::Stratify>,
    selection: Option<&'a crate::selection::RecordSelection>,
) -> Vec<(&'a str, &'static str)> {
    let mut out: Vec<(&str, &'static str)> = Vec::new();
    if let Some(s) = stratify {
        out.push((s.covariate.as_str(), "the stratification"));
    }
    if let Some(sel) = selection {
        for c in &sel.covariates {
            out.push((c.covariate(), "the record selection"));
        }
    }
    out
}

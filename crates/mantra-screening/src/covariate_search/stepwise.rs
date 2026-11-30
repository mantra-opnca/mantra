//! Stepwise covariate selection over a [`StructureFitter`]: forward addition then backward
//! elimination by the change in `2 x` the backend's objective at declared chi-square thresholds
//! (forward at 0.05, backward at 0.01 by default: 3.84 and 6.63 for one degree of freedom). A
//! structure whose fit fails is a named failure and is never chosen. Candidates are fitted through
//! `mantra_exec::map_outer` and read in canonical order, so an outcome is the same at every
//! thread count.

use std::collections::BTreeMap;

use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::dictionary::Structure;
use super::fitter::{StructureFit, StructureFitter};

/// Stepwise selection over a structure fitter (`mantra postre stepwise` on a bank).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StepwiseRequest {
    /// A group is added where the decrease is above the chi-square quantile at `1 - alpha` on
    /// the degrees of freedom it adds.
    #[serde(default = "default_forward_alpha")]
    pub forward_alpha: f64,
    /// A group is removed where the increase is below the chi-square quantile at `1 - alpha`.
    #[serde(default = "default_backward_alpha")]
    pub backward_alpha: f64,
    /// The trust region's iteration budget per structure fit.
    #[serde(default = "default_fit_iterations")]
    pub max_iterations: usize,
}

fn default_forward_alpha() -> f64 {
    0.05
}

fn default_backward_alpha() -> f64 {
    0.01
}

fn default_fit_iterations() -> usize {
    200
}

impl StepwiseRequest {
    pub fn validate(&self) -> Result<()> {
        for (name, alpha) in [
            ("forward_alpha", self.forward_alpha),
            ("backward_alpha", self.backward_alpha),
        ] {
            if !(alpha > 0.0 && alpha < 1.0) {
                return Err(MantraError::Validation(format!(
                    "a stepwise {name} lies in (0, 1), not {alpha}"
                )));
            }
        }
        if self.max_iterations == 0 {
            return Err(MantraError::Validation(
                "a stepwise fit needs at least one iteration".into(),
            ));
        }
        Ok(())
    }
}

/// One structure a step tried.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StepwiseCandidate {
    /// The group added or removed, with its form (`CL_i~WT:linear`).
    pub change: String,
    pub structure: String,
    /// The decrease (forward) or increase (backward) in `2 x` the backend's objective.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_ofv: Option<f64>,
    pub df: usize,
    pub threshold: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<String>,
    /// The structure's fit: its coefficients, every nuisance coordinate and, on a draw bank, its
    /// Pareto check.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit: Option<StructureFit>,
}

/// One step: the structure it started from, everything it tried and what it chose.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StepwiseStep {
    /// `forward` or `backward`.
    pub phase: String,
    pub from: String,
    pub candidates: Vec<StepwiseCandidate>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chosen: Option<String>,
}

/// What a stepwise search did: its steps, where it ended and every structure it fitted.
#[derive(Debug, Clone)]
pub struct StepwiseOutcome {
    pub steps: Vec<StepwiseStep>,
    /// The structure the steps ended at.
    pub current: Structure,
    /// Why there is no selection (the starting structure has no fit).
    pub failure: Option<String>,
    /// Every distinct structure fitted, in canonical order.
    pub fits: BTreeMap<Structure, std::result::Result<StructureFit, String>>,
}

impl StepwiseOutcome {
    /// The selected structure's fit; none where the search failed.
    pub fn fit(&self) -> Option<&StructureFit> {
        match &self.failure {
            Some(_) => None,
            None => self.fits[&self.current].as_ref().ok(),
        }
    }

    pub fn failed_fits(&self) -> usize {
        self.fits.values().filter(|fit| fit.is_err()).count()
    }
}

/// Forward then backward selection on the fitter's objective.
pub fn stepwise(
    fitter: &dyn StructureFitter,
    request: &StepwiseRequest,
    threads: Option<usize>,
) -> Result<StepwiseOutcome> {
    request.validate()?;
    let dictionary = fitter.dictionary();
    let mut cache: BTreeMap<Structure, std::result::Result<StructureFit, String>> = BTreeMap::new();
    // Fits the structures not yet fitted, each from `from`'s fit, in parallel.
    let fit_all = |from: &[usize],
                   from_fit: Option<&StructureFit>,
                   structures: &[Structure],
                   cache: &mut BTreeMap<Structure, std::result::Result<StructureFit, String>>|
     -> Result<()> {
        let todo: Vec<&Structure> = structures
            .iter()
            .filter(|s| !cache.contains_key(*s))
            .collect();
        let fits =
            mantra_exec::map_outer(mantra_exec::Axis::Candidate, threads, todo.len(), |k| {
                fitter.fit(
                    todo[k],
                    from_fit.map(|fit| (from, fit)),
                    request.max_iterations,
                )
            })?;
        for (structure, fit) in todo.into_iter().zip(fits) {
            cache.insert(structure.clone(), fit);
        }
        Ok(())
    };
    let mut current = dictionary.forced_only();
    fit_all(&current, None, std::slice::from_ref(&current), &mut cache)?;
    let mut steps = Vec::new();
    let label = |structure: &[usize]| dictionary.label(structure);
    let change = |g: usize, level: usize| {
        format!(
            "{}:{}",
            dictionary.groups[g].id,
            dictionary.groups[g].forms[level - 1].label
        )
    };
    let width = |structure: &[usize]| dictionary.columns(structure).len();
    let failure = match &cache[&current] {
        Err(why) => Some(format!("the starting structure has no fit: {why}")),
        Ok(_) => None,
    };
    if failure.is_none() {
        // Forward.
        loop {
            let at = cache[&current]
                .clone()
                .expect("the current structure has a fit");
            let mut tried = Vec::new();
            for (g, group) in dictionary.groups.iter().enumerate() {
                if current[g] != 0 {
                    continue;
                }
                for level in 1..=group.forms.len() {
                    let mut next = current.clone();
                    next[g] = level;
                    if dictionary.admissible(&next) {
                        tried.push((g, level, next));
                    }
                }
            }
            if tried.is_empty() {
                break;
            }
            let structures: Vec<Structure> = tried.iter().map(|t| t.2.clone()).collect();
            fit_all(&current, Some(&at), &structures, &mut cache)?;
            let mut candidates = Vec::new();
            let mut best: Option<(f64, usize)> = None;
            for (k, (g, level, next)) in tried.iter().enumerate() {
                let df = width(next) - width(&current);
                let threshold =
                    mantra_model::chi_square::quantile(1.0 - request.forward_alpha, df)?;
                let (delta, failure) = match &cache[next] {
                    Ok(fit) => (Some(2.0 * (at.value - fit.value)), None),
                    Err(why) => (None, Some(why.clone())),
                };
                let fit = cache[next].as_ref().ok().cloned();
                if let Some(delta) = delta {
                    if delta > threshold && best.is_none_or(|(b, _)| delta > b) {
                        best = Some((delta, k));
                    }
                }
                candidates.push(StepwiseCandidate {
                    change: change(*g, *level),
                    structure: label(next),
                    delta_ofv: delta,
                    df,
                    threshold,
                    failure,
                    fit,
                });
            }
            let chosen = best.map(|(_, k)| tried[k].clone());
            steps.push(StepwiseStep {
                phase: "forward".into(),
                from: label(&current),
                candidates,
                chosen: chosen.as_ref().map(|(g, level, _)| change(*g, *level)),
            });
            match chosen {
                Some((_, _, next)) => current = next,
                None => break,
            }
        }
        // Backward.
        loop {
            let at = cache[&current]
                .clone()
                .expect("the current structure has a fit");
            let tried: Vec<(usize, Structure)> = dictionary
                .groups
                .iter()
                .enumerate()
                .filter(|(g, group)| current[*g] != 0 && !group.forced)
                .map(|(g, _)| {
                    let mut next = current.clone();
                    next[g] = 0;
                    (g, next)
                })
                .collect();
            if tried.is_empty() {
                break;
            }
            let structures: Vec<Structure> = tried.iter().map(|t| t.1.clone()).collect();
            fit_all(&current, Some(&at), &structures, &mut cache)?;
            let mut candidates = Vec::new();
            let mut best: Option<(f64, usize)> = None;
            for (k, (g, next)) in tried.iter().enumerate() {
                let df = width(&current) - width(next);
                let threshold =
                    mantra_model::chi_square::quantile(1.0 - request.backward_alpha, df)?;
                let (delta, failure) = match &cache[next] {
                    Ok(fit) => (Some(2.0 * (fit.value - at.value)), None),
                    Err(why) => (None, Some(why.clone())),
                };
                let fit = cache[next].as_ref().ok().cloned();
                if let Some(delta) = delta {
                    if delta < threshold && best.is_none_or(|(b, _)| delta < b) {
                        best = Some((delta, k));
                    }
                }
                candidates.push(StepwiseCandidate {
                    change: change(*g, current[*g]),
                    structure: label(next),
                    delta_ofv: delta,
                    df,
                    threshold,
                    failure,
                    fit,
                });
            }
            let chosen = best.map(|(_, k)| tried[k].clone());
            steps.push(StepwiseStep {
                phase: "backward".into(),
                from: label(&current),
                candidates,
                chosen: chosen.as_ref().map(|(g, _)| change(*g, current[*g])),
            });
            match chosen {
                Some((_, next)) => current = next,
                None => break,
            }
        }
    }
    Ok(StepwiseOutcome {
        steps,
        current,
        failure,
        fits: cache,
    })
}

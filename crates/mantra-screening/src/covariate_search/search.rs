//! The sample-based covariate searches over a [`StructureFitter`] (`docs/covariate-search.md`):
//! COSSAC-like and SAMBA-like selection, which rank or choose candidates from samples of the
//! subjects' individual parameters at the current model's fit and so fit far fewer structures
//! than a stepwise search. They follow the published algorithms as MANTRA reads them; neither is
//! Monolix's implementation, and no compatibility with it is claimed.
//!
//! **COSSAC-like** (Ayral, Si Abdallah, Magnard and Chauvin, CPT Pharmacometrics Syst Pharmacol
//! 2021;10:318–329). At the current model's fit, `replicates` samples of each subject's
//! individual parameters are drawn and averaged.
//! - *Forward:* each group not in the model is tested by the regression of its parameter's mean
//!   random effect on the group's columns (the Pearson test for one continuous column, the
//!   one-way analysis of variance for a categorical covariate's contrasts). The groups with
//!   `p < forward_p` (0.3) are fitted in order of increasing `p`, and the first whose decrease in
//!   twice the objective is above the chi-square quantile at `1 - forward_alpha` (0.05) is added.
//! - *Backward:* each group in the model is tested by its columns' partial test in the
//!   regression of the mean individual parameter on every included group of that parameter. The
//!   groups with `p > backward_p` (0.01) are removed in order of decreasing `p`, and the first
//!   whose increase is below the quantile at `1 - backward_alpha` (0.01) stays out.
//! - The first iteration starts backward, each later one with the direction the last accepted
//!   step did not take; the search stops when a forward and a backward pass in a row accept
//!   nothing. A structure fitted once is never fitted again, and the search never returns to a
//!   model it has stood at: a group added at the forward threshold and removed at the stricter
//!   backward one is not added again (the paper's "all candidates tested" stop, read so that the
//!   alternation cannot cycle).
//!
//! **SAMBA-like** (Prague and Lavielle, CPT Pharmacometrics Syst Pharmacol 2022;11:161–172), its
//! covariate component. At the current model's fit, samples are drawn and averaged; for each
//! parameter the groups of the Gaussian linear model of its mean individual parameter are chosen
//! to minimize `N ln(RSS / N) + pen k`, `pen = ln N` (`bic`) or `2` (`aic`), over every subset
//! below `exhaustive_below` groups and by adding and removing one group at a time from there on;
//! the parameters' choices make the next model, which is fitted, until a model repeats. The
//! paper's correlation and error model components are not searched.
//!
//! Both read each group at its simplest form. Every draw is on a stream keyed by the request's
//! seed, the iteration and the subject, structures are fitted through `mantra_exec::map_outer`
//! and read in canonical order, so a report is the same at every thread count.

use std::collections::BTreeMap;

use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::dictionary::{Dictionary, Structure};
use super::fitter::{
    ConditionalSamples, RedrawRound, SampleKey, StructureFit, StructureFitter, TailSubject,
};
use super::statistics::{added_columns_test, gaussian_criterion, least_squares};
use super::stepwise::StepwiseCandidate;

pub const COVARIATE_SEARCH_SCHEMA: &str = "mantra.covariate-search/v1alpha1";

/// COSSAC-like selection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CossacRequest {
    pub seed: u64,
    /// A group enters the forward queue where its test's p-value is below this.
    #[serde(default = "default_forward_p")]
    pub forward_p: f64,
    /// A group enters the backward queue where its test's p-value is above this.
    #[serde(default = "default_backward_p")]
    pub backward_p: f64,
    #[serde(default = "default_forward_alpha")]
    pub forward_alpha: f64,
    #[serde(default = "default_backward_alpha")]
    pub backward_alpha: f64,
    /// Samples per subject, averaged (the paper's main text gives no number; 10 is MANTRA's).
    #[serde(default = "default_cossac_replicates")]
    pub replicates: usize,
    /// The optimizer's iteration budget per structure fit.
    #[serde(default = "default_fit_iterations")]
    pub max_iterations: usize,
}

/// The penalty per coefficient of SAMBA's linear models.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SambaCriterion {
    /// `ln N`.
    #[default]
    Bic,
    /// `2`.
    Aic,
}

/// SAMBA-like selection (the covariate component).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SambaRequest {
    pub seed: u64,
    #[serde(default)]
    pub criterion: SambaCriterion,
    /// Samples per subject, averaged (one in the paper's base case).
    #[serde(default = "default_samba_replicates")]
    pub replicates: usize,
    /// Every subset is scored for a parameter with fewer candidate groups than this (the paper's
    /// R implementation: 11); one group at a time is added or removed from there on.
    #[serde(default = "default_exhaustive_below")]
    pub exhaustive_below: usize,
    /// The models the iteration may fit before it is stopped as not settled.
    #[serde(default = "default_max_models")]
    pub max_models: usize,
    #[serde(default = "default_fit_iterations")]
    pub max_iterations: usize,
}

/// A sample-based search's request, by method.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "method", rename_all = "snake_case")]
pub enum SearchRequest {
    CossacLike(CossacRequest),
    SambaLike(SambaRequest),
}

fn default_forward_p() -> f64 {
    0.3
}
fn default_backward_p() -> f64 {
    0.01
}
fn default_forward_alpha() -> f64 {
    0.05
}
fn default_backward_alpha() -> f64 {
    0.01
}
fn default_cossac_replicates() -> usize {
    10
}
fn default_samba_replicates() -> usize {
    1
}
fn default_exhaustive_below() -> usize {
    11
}
fn default_max_models() -> usize {
    20
}
fn default_fit_iterations() -> usize {
    200
}

impl SearchRequest {
    pub fn method(&self) -> &'static str {
        match self {
            SearchRequest::CossacLike(_) => "cossac_like",
            SearchRequest::SambaLike(_) => "samba_like",
        }
    }

    pub fn validate(&self) -> Result<()> {
        let probability = |name: &str, value: f64| {
            if value > 0.0 && value < 1.0 {
                Ok(())
            } else {
                Err(MantraError::Validation(format!(
                    "a search's {name} lies in (0, 1), not {value}"
                )))
            }
        };
        let (replicates, iterations) = match self {
            SearchRequest::CossacLike(r) => {
                probability("forward_p", r.forward_p)?;
                probability("backward_p", r.backward_p)?;
                probability("forward_alpha", r.forward_alpha)?;
                probability("backward_alpha", r.backward_alpha)?;
                (r.replicates, r.max_iterations)
            }
            SearchRequest::SambaLike(r) => {
                if r.max_models == 0 {
                    return Err(MantraError::Validation(
                        "a SAMBA-like search fits at least one model".into(),
                    ));
                }
                (r.replicates, r.max_iterations)
            }
        };
        if replicates == 0 || iterations == 0 {
            return Err(MantraError::Validation(
                "a search needs at least one replicate and one fit iteration".into(),
            ));
        }
        Ok(())
    }
}

/// One group's test on the samples.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SearchTest {
    pub group: String,
    /// The F statistic and its degrees of freedom; none where the regression has no fit (a
    /// collinear or constant column).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub statistic: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub df: Option<(usize, usize)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p_value: Option<f64>,
    /// Whether the test put the group in the step's queue.
    pub queued: bool,
}

/// One parameter's choice in a SAMBA-like selection step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParameterChoice {
    pub individual_parameter: String,
    pub groups: Vec<String>,
    pub criterion: f64,
    /// The linear models scored, and whether every subset was.
    pub models: usize,
    pub exhaustive: bool,
}

/// One step of a search.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SearchStep {
    pub iteration: usize,
    /// `forward`, `backward` (COSSAC-like) or `selection` (SAMBA-like).
    pub phase: String,
    pub from: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tests: Vec<SearchTest>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub choices: Vec<ParameterChoice>,
    /// The structures the step fitted, in the order it tried them.
    pub candidates: Vec<StepwiseCandidate>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chosen: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CovariateSearchReport {
    pub schema_version: String,
    pub method: String,
    /// The backend's objective.
    pub objective: String,
    pub request: SearchRequest,
    pub steps: Vec<SearchStep>,
    /// Why the search ended.
    pub stop: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_structure: Option<Structure>,
    pub selected_groups: Vec<String>,
    pub coefficient_labels: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit: Option<StructureFit>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<String>,
    /// Distinct structures fitted, and how many of them have no fit.
    pub fits: usize,
    pub failed_fits: usize,
    pub dictionary: Dictionary,
    /// A bank backend's digest, the subjects above its Pareto threshold at any fit, and the
    /// redraw rounds run before this report.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bank_digest: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tails: Vec<TailSubject>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub redraws: Vec<RedrawRound>,
    pub note: String,
}

const NOTE: &str = "Candidates are ranked or chosen from samples of the subjects' individual \
                    parameters at each model's fit; each change in the objective is the backend's, \
                    and no selected structure carries a post-selection p-value. A group is read at \
                    its simplest form.";

type Fits = BTreeMap<Structure, std::result::Result<StructureFit, String>>;

/// A group's simplest form's columns, one slice per function.
fn group_columns(dictionary: &Dictionary, g: usize) -> Vec<Vec<f64>> {
    let form = &dictionary.groups[g].forms[0];
    let width = form.coefficients.len();
    (0..width)
        .map(|function| form.columns.iter().map(|row| row[function]).collect())
        .collect()
}

fn slices(columns: &[Vec<f64>]) -> Vec<&[f64]> {
    columns.iter().map(|column| column.as_slice()).collect()
}

struct Search<'a> {
    fitter: &'a dyn StructureFitter,
    dictionary: &'a Dictionary,
    fits: Fits,
    max_iterations: usize,
    threads: Option<usize>,
}

impl Search<'_> {
    /// The structure's fit (fitted once), started from `from`'s.
    fn fit(&mut self, structure: &Structure, from: Option<&Structure>) -> Result<()> {
        if self.fits.contains_key(structure) {
            return Ok(());
        }
        let start = from.and_then(|from| {
            self.fits
                .get(from)
                .and_then(|fit| fit.as_ref().ok())
                .map(|fit| (from, fit))
        });
        let fitter = self.fitter;
        let budget = self.max_iterations;
        // One task: a single fit still runs under the request's threads.
        let mut fitted =
            mantra_exec::map_outer(mantra_exec::Axis::Candidate, self.threads, 1, |_| {
                fitter.fit(structure, start.map(|(s, f)| (s.as_slice(), f)), budget)
            })?;
        self.fits.insert(structure.clone(), fitted.remove(0));
        Ok(())
    }

    fn value(&self, structure: &Structure) -> std::result::Result<&StructureFit, String> {
        self.fits[structure].as_ref().map_err(Clone::clone)
    }

    fn samples(
        &self,
        structure: &Structure,
        replicates: usize,
        key: SampleKey,
    ) -> Result<ConditionalSamples> {
        let fit = self.value(structure).map_err(MantraError::Numerical)?;
        self.fitter
            .conditional_samples(structure, fit, replicates, key)
            .map_err(MantraError::Validation)
    }

    fn candidate(
        &self,
        change: String,
        from: &Structure,
        to: &Structure,
        sign: f64,
        alpha: f64,
    ) -> Result<(StepwiseCandidate, bool)> {
        let width = |s: &Structure| self.dictionary.columns(s).len();
        let df = width(from).abs_diff(width(to));
        let threshold = mantra_model::chi_square::quantile(1.0 - alpha, df.max(1))?;
        let at = self.value(from).map_err(MantraError::Numerical)?.value;
        let (delta, failure, fit) = match self.value(to) {
            Ok(fit) => (Some(sign * 2.0 * (at - fit.value)), None, Some(fit.clone())),
            Err(why) => (None, Some(why), None),
        };
        // Forward (`sign` +1): the decrease is above the threshold. Backward (-1): the increase
        // is below it.
        let accepted = delta.is_some_and(|delta| {
            if sign > 0.0 {
                delta > threshold
            } else {
                delta < threshold
            }
        });
        Ok((
            StepwiseCandidate {
                change,
                structure: self.dictionary.label(to),
                delta_ofv: delta,
                df,
                threshold,
                failure,
                fit,
            },
            accepted,
        ))
    }

    fn report(
        self,
        request: &SearchRequest,
        steps: Vec<SearchStep>,
        current: Structure,
        stop: String,
        failure: Option<String>,
    ) -> CovariateSearchReport {
        let selected = failure.is_none();
        let fit = selected
            .then(|| self.fits[&current].as_ref().ok().cloned())
            .flatten();
        let tails = self
            .fits
            .values()
            .filter_map(|fit| fit.as_ref().ok())
            .filter_map(|fit| fit.pareto.as_ref())
            .flat_map(|check| check.over.iter().cloned())
            .collect();
        CovariateSearchReport {
            schema_version: COVARIATE_SEARCH_SCHEMA.into(),
            method: request.method().into(),
            objective: self.fitter.objective_name().into(),
            request: request.clone(),
            steps,
            stop,
            selected: selected.then(|| self.dictionary.label(&current)),
            selected_structure: selected.then(|| current.clone()),
            selected_groups: if selected {
                self.dictionary.present_groups(&current)
            } else {
                Vec::new()
            },
            coefficient_labels: self
                .dictionary
                .coefficient_labels(&self.dictionary.columns(&current)),
            fit,
            failure,
            fits: self.fits.len(),
            failed_fits: self.fits.values().filter(|fit| fit.is_err()).count(),
            dictionary: self.dictionary.clone(),
            bank_digest: None,
            tails,
            redraws: Vec::new(),
            note: NOTE.into(),
        }
    }
}

/// Runs the request's search on the fitter.
pub fn search(
    fitter: &dyn StructureFitter,
    request: &SearchRequest,
    threads: Option<usize>,
) -> Result<CovariateSearchReport> {
    request.validate()?;
    let dictionary = fitter.dictionary();
    let max_iterations = match request {
        SearchRequest::CossacLike(r) => r.max_iterations,
        SearchRequest::SambaLike(r) => r.max_iterations,
    };
    let mut search = Search {
        fitter,
        dictionary,
        fits: BTreeMap::new(),
        max_iterations,
        threads,
    };
    let base = dictionary.forced_only();
    search.fit(&base, None)?;
    if let Err(why) = search.value(&base) {
        let failure = format!("the starting structure has no fit: {why}");
        return Ok(search.report(request, Vec::new(), base, "no start".into(), Some(failure)));
    }
    match request {
        SearchRequest::CossacLike(settings) => cossac_like(search, request, settings, base),
        SearchRequest::SambaLike(settings) => samba_like(search, request, settings, base),
    }
}

fn cossac_like(
    mut search: Search<'_>,
    request: &SearchRequest,
    settings: &CossacRequest,
    base: Structure,
) -> Result<CovariateSearchReport> {
    let dictionary = search.dictionary;
    let mut current = base;
    let mut steps = Vec::new();
    // The first iteration starts backward (nothing to remove from the base).
    let mut backward = true;
    let mut idle = 0;
    let mut iteration = 0;
    // The models the search has stood at. It never returns to one: a group added at the forward
    // threshold and removed at the stricter backward one would otherwise be added again, forever.
    let mut visited = std::collections::BTreeSet::from([current.clone()]);
    while idle < 2 {
        iteration += 1;
        let key = SampleKey {
            seed: settings.seed,
            iteration,
        };
        let samples = search.samples(&current, settings.replicates, key)?;
        let mut tests = Vec::new();
        // (p, group) of the queue.
        let mut queue: Vec<(f64, usize)> = Vec::new();
        for (g, group) in dictionary.groups.iter().enumerate() {
            let present = current[g] != 0;
            if present != backward || (backward && group.forced) {
                continue;
            }
            let columns = group_columns(dictionary, g);
            let test = if backward {
                // The group's columns beside every other included group of its parameter.
                let held: Vec<Vec<f64>> = dictionary
                    .groups
                    .iter()
                    .enumerate()
                    .filter(|(o, other)| *o != g && current[*o] != 0 && other.axis == group.axis)
                    .flat_map(|(o, _)| group_columns(dictionary, o))
                    .collect();
                added_columns_test(
                    &samples.mean_parameter(group.axis),
                    &slices(&held),
                    &slices(&columns),
                )
            } else {
                added_columns_test(&samples.mean_effect(group.axis), &[], &slices(&columns))
            };
            let queued = test.is_some_and(|t| {
                if backward {
                    t.p_value > settings.backward_p
                } else {
                    t.p_value < settings.forward_p
                }
            });
            if let (true, Some(t)) = (queued, test) {
                queue.push((t.p_value, g));
            }
            tests.push(SearchTest {
                group: group.id.clone(),
                statistic: test.map(|t| t.statistic),
                df: test.map(|t| t.df),
                p_value: test.map(|t| t.p_value),
                queued,
            });
        }
        // Forward: the smallest p first. Backward: the largest. Ties keep group order.
        queue.sort_by(|a, b| {
            let by_p = a.0.total_cmp(&b.0);
            (if backward { by_p.reverse() } else { by_p }).then(a.1.cmp(&b.1))
        });
        let mut candidates = Vec::new();
        let mut chosen = None;
        for (_, g) in queue {
            let mut next = current.clone();
            next[g] = usize::from(!backward);
            let change = format!(
                "{}:{}",
                dictionary.groups[g].id, dictionary.groups[g].forms[0].label
            );
            if visited.contains(&next) {
                candidates.push(StepwiseCandidate {
                    change,
                    structure: dictionary.label(&next),
                    delta_ofv: None,
                    df: dictionary.groups[g].forms[0].coefficients.len(),
                    threshold: f64::NAN,
                    failure: Some("not tested: the search already left this model".into()),
                    fit: None,
                });
                continue;
            }
            search.fit(&next, Some(&current))?;
            let (candidate, accepted) = search.candidate(
                change.clone(),
                &current,
                &next,
                if backward { -1.0 } else { 1.0 },
                if backward {
                    settings.backward_alpha
                } else {
                    settings.forward_alpha
                },
            )?;
            candidates.push(candidate);
            if accepted {
                chosen = Some((change, next));
                break;
            }
        }
        steps.push(SearchStep {
            iteration,
            phase: if backward { "backward" } else { "forward" }.into(),
            from: dictionary.label(&current),
            tests,
            choices: Vec::new(),
            candidates,
            chosen: chosen.as_ref().map(|(change, _)| change.clone()),
        });
        match chosen {
            Some((_, next)) => {
                visited.insert(next.clone());
                current = next;
                idle = 0;
            }
            None => idle += 1,
        }
        backward = !backward;
    }
    let stop = "a forward and a backward pass accepted nothing".to_string();
    Ok(search.report(request, steps, current, stop, None))
}

/// The groups of one parameter chosen for `y` by the penalized Gaussian criterion.
fn choose_groups(
    dictionary: &Dictionary,
    y: &[f64],
    groups: &[usize],
    forced: &[usize],
    start: &[usize],
    penalty: f64,
    exhaustive_below: usize,
) -> Option<(Vec<usize>, f64, usize, bool)> {
    let columns: BTreeMap<usize, Vec<Vec<f64>>> = groups
        .iter()
        .chain(forced)
        .map(|&g| (g, group_columns(dictionary, g)))
        .collect();
    let score = |chosen: &[usize]| -> Option<f64> {
        let held: Vec<&[f64]> = forced
            .iter()
            .chain(chosen)
            .flat_map(|g| columns[g].iter().map(|column| column.as_slice()))
            .collect();
        let fit = least_squares(y, &held)?;
        Some(gaussian_criterion(&fit, y.len(), held.len(), penalty))
    };
    let mut models = 0;
    if groups.len() < exhaustive_below {
        // Every subset, in the order of its bits; the first of equal criteria is kept.
        let mut best: Option<(Vec<usize>, f64)> = None;
        for mask in 0..(1_usize << groups.len()) {
            let chosen: Vec<usize> = groups
                .iter()
                .enumerate()
                .filter(|(k, _)| mask >> k & 1 == 1)
                .map(|(_, &g)| g)
                .collect();
            models += 1;
            if let Some(value) = score(&chosen) {
                if best.as_ref().is_none_or(|(_, b)| value < *b) {
                    best = Some((chosen, value));
                }
            }
        }
        return best.map(|(chosen, value)| (chosen, value, models, true));
    }
    // One group added or removed at a time, the best change first, from the current model's.
    let mut chosen: Vec<usize> = start
        .iter()
        .copied()
        .filter(|g| groups.contains(g))
        .collect();
    let mut value = score(&chosen).or_else(|| {
        chosen.clear();
        score(&chosen)
    })?;
    models += 1;
    loop {
        let mut best: Option<(Vec<usize>, f64)> = None;
        for &g in groups {
            let mut trial = chosen.clone();
            match trial.iter().position(|&c| c == g) {
                Some(k) => {
                    trial.remove(k);
                }
                None => {
                    trial.push(g);
                    trial.sort_unstable();
                }
            }
            models += 1;
            if let Some(v) = score(&trial) {
                if v < value && best.as_ref().is_none_or(|(_, b)| v < *b) {
                    best = Some((trial, v));
                }
            }
        }
        match best {
            Some((trial, v)) => {
                chosen = trial;
                value = v;
            }
            None => return Some((chosen, value, models, false)),
        }
    }
}

fn samba_like(
    mut search: Search<'_>,
    request: &SearchRequest,
    settings: &SambaRequest,
    base: Structure,
) -> Result<CovariateSearchReport> {
    let dictionary = search.dictionary;
    let subjects = dictionary
        .groups
        .first()
        .map_or(0, |group| group.forms[0].columns.len());
    let penalty = match settings.criterion {
        SambaCriterion::Bic => mantra_types::math::ln(subjects.max(1) as f64),
        SambaCriterion::Aic => 2.0,
    };
    let axes: std::collections::BTreeSet<usize> =
        dictionary.groups.iter().map(|group| group.axis).collect();
    let mut current = base;
    let mut seen = vec![current.clone()];
    let mut steps = Vec::new();
    let mut iteration = 0;
    let (stop, failure) = loop {
        iteration += 1;
        let key = SampleKey {
            seed: settings.seed,
            iteration,
        };
        let samples = search.samples(&current, settings.replicates, key)?;
        let mut next = dictionary.forced_only();
        let mut choices = Vec::new();
        for &axis in &axes {
            let on_axis = |forced: bool| -> Vec<usize> {
                dictionary
                    .groups
                    .iter()
                    .enumerate()
                    .filter(|(_, group)| group.axis == axis && group.forced == forced)
                    .map(|(g, _)| g)
                    .collect()
            };
            let (free, forced) = (on_axis(false), on_axis(true));
            let present: Vec<usize> = free.iter().copied().filter(|&g| current[g] != 0).collect();
            let y = samples.mean_parameter(axis);
            let Some((chosen, criterion, models, exhaustive)) = choose_groups(
                dictionary,
                &y,
                &free,
                &forced,
                &present,
                penalty,
                settings.exhaustive_below,
            ) else {
                return Err(MantraError::Numerical(format!(
                    "no linear model of `{}` has a fit",
                    dictionary.groups[free.first().copied().unwrap_or(forced[0])]
                        .individual_parameter
                )));
            };
            for &g in &chosen {
                next[g] = 1;
            }
            choices.push(ParameterChoice {
                individual_parameter: dictionary.groups
                    [free.first().copied().unwrap_or_else(|| forced[0])]
                .individual_parameter
                .clone(),
                groups: chosen
                    .iter()
                    .map(|&g| dictionary.groups[g].id.clone())
                    .collect(),
                criterion,
                models,
                exhaustive,
            });
        }
        let from = dictionary.label(&current);
        if next == current {
            steps.push(SearchStep {
                iteration,
                phase: "selection".into(),
                from,
                tests: Vec::new(),
                choices,
                candidates: Vec::new(),
                chosen: None,
            });
            break (
                "the selection returned the model it started from".to_string(),
                None,
            );
        }
        search.fit(&next, Some(&current))?;
        let (candidate, _) =
            search.candidate(dictionary.label(&next), &current, &next, 1.0, 0.5)?;
        let failed = candidate.failure.clone();
        steps.push(SearchStep {
            iteration,
            phase: "selection".into(),
            from,
            tests: Vec::new(),
            choices,
            candidates: vec![candidate],
            chosen: failed.is_none().then(|| dictionary.label(&next)),
        });
        if let Some(why) = failed {
            break (
                "the selected model has no fit".to_string(),
                Some(format!("`{}` has no fit: {why}", dictionary.label(&next))),
            );
        }
        if seen.contains(&next) {
            current = next;
            break ("the selection returned an earlier model".to_string(), None);
        }
        seen.push(next.clone());
        current = next;
        if seen.len() > settings.max_models {
            break (
                format!("not settled after {} models", settings.max_models),
                None,
            );
        }
    };
    Ok(search.report(request, steps, current, stop, failure))
}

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
//! **The conventional methods** (issue #365: `cossac`, `samba`, `covsamba`) are the same two
//! procedures with the published settings, meant for an exact backend (refits under
//! `LaplaceContinuous`, or SAEM fits scored by importance sampling), whose samples are Markov
//! chains at each fit:
//! - `cossac` takes Monolix's replicate rule (Ayral et al., Appendix S1:
//!   `min(10, max(500 / subjects, 5000 / observations))`), considers at most the first 10
//!   candidates of a pass, starts every fit from the base fit's values with the coefficients at
//!   zero, reads one set of samples per model (a pass that accepts nothing does not redraw), and,
//!   once the search over the parameters with random effects has ended, selects stepwise among
//!   the groups of the parameters without one (the paper's rule: no correlation exists to rank
//!   them by).
//! - `samba` is the paper's covariate step with one realization per subject; `covsamba` is the
//!   same step with Monolix's replicate rule. "covSAMBA" has no published description: the
//!   reading (Monolix's SAMBA applied to the covariate model alone) is inferred from Monolix's
//!   documentation and stated as such in every report. Neither chooses groups for a parameter
//!   without a random effect.
//!
//! Both read each group at its simplest form. Every draw is on a stream keyed by the request's
//! seed, the iteration and the subject, structures are fitted through `mantra_exec::map_outer`
//! and read in canonical order, so a report is the same at every thread count.

use std::collections::BTreeMap;

use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::conditional::SamplerSummary;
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

/// A named rule for the samples per subject.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ReplicateRule {
    /// `min(10, max(500 / subjects, 5000 / observations))`, rounded up (Ayral et al. 2021,
    /// Appendix S1; the rounding is MANTRA's, the appendix gives none).
    Monolix,
}

/// The samples per subject of a conventional method: a number, or a named rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum Replicates {
    Count(usize),
    Rule(ReplicateRule),
}

impl Replicates {
    fn resolve(self, subjects: usize, observations: Option<usize>) -> Result<usize> {
        match self {
            Replicates::Count(count) => Ok(count),
            Replicates::Rule(ReplicateRule::Monolix) => {
                let observations = observations.ok_or_else(|| {
                    MantraError::Validation(
                        "the `monolix` replicate rule reads the number of observations, which \
                         this backend does not report: give `replicates` as a number"
                            .into(),
                    )
                })?;
                let ideal = (500.0 / subjects.max(1) as f64)
                    .max(5000.0 / observations.max(1) as f64)
                    .ceil();
                Ok((ideal as usize).clamp(1, 10))
            }
        }
    }
}

/// Where a structure's fit starts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum StartValues {
    /// The base fit's values, every coefficient at zero (Ayral et al. 2021, Appendix S1).
    #[default]
    Base,
    /// The coefficients of the model the candidate was made from, a new one at zero.
    Carried,
}

/// What a conventional COSSAC does with the groups of a parameter that has no random effect.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum WithoutVariability {
    /// Stepwise selection among them once the sample-based search has ended (the paper's rule),
    /// at the request's two likelihood thresholds.
    #[default]
    Stepwise,
    /// They are never tested.
    Skip,
}

/// COSSAC with the published settings (issue #365).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ConventionalCossacRequest {
    pub seed: u64,
    #[serde(default = "default_forward_p")]
    pub forward_p: f64,
    #[serde(default = "default_backward_p")]
    pub backward_p: f64,
    #[serde(default = "default_forward_alpha")]
    pub forward_alpha: f64,
    #[serde(default = "default_backward_alpha")]
    pub backward_alpha: f64,
    #[serde(default = "monolix_replicates")]
    pub replicates: Replicates,
    /// The candidates of a pass that are fitted, in the order of their tests (10, fixed in
    /// Monolix).
    #[serde(default = "default_candidates_per_pass")]
    pub candidates_per_pass: usize,
    #[serde(default)]
    pub start: StartValues,
    #[serde(default)]
    pub without_variability: WithoutVariability,
    #[serde(default = "default_fit_iterations")]
    pub max_iterations: usize,
}

/// SAMBA's covariate step with the published settings (issue #365); `covsamba` reads the same
/// request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ConventionalSambaRequest {
    pub seed: u64,
    #[serde(default)]
    pub criterion: SambaCriterion,
    /// Samples per subject, averaged: one under `samba` (the paper's base case), the `monolix`
    /// rule under `covsamba`, where absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replicates: Option<Replicates>,
    #[serde(default = "default_exhaustive_below")]
    pub exhaustive_below: usize,
    #[serde(default = "default_max_models")]
    pub max_models: usize,
    #[serde(default)]
    pub start: StartValues,
    #[serde(default = "default_fit_iterations")]
    pub max_iterations: usize,
}

/// A sample-based search's request, by method.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "method", rename_all = "snake_case")]
pub enum SearchRequest {
    CossacLike(CossacRequest),
    SambaLike(SambaRequest),
    Cossac(ConventionalCossacRequest),
    Samba(ConventionalSambaRequest),
    Covsamba(ConventionalSambaRequest),
}

fn monolix_replicates() -> Replicates {
    Replicates::Rule(ReplicateRule::Monolix)
}
fn default_candidates_per_pass() -> usize {
    10
}

/// What a COSSAC pass reads, whichever request named it.
struct CossacSettings {
    seed: u64,
    forward_p: f64,
    backward_p: f64,
    forward_alpha: f64,
    backward_alpha: f64,
    replicates: usize,
    candidates_per_pass: Option<usize>,
    /// One set of samples per model: a pass that accepts nothing does not redraw.
    samples_per_model: bool,
    without_variability: WithoutVariability,
}

struct SambaSettings {
    seed: u64,
    criterion: SambaCriterion,
    replicates: usize,
    exhaustive_below: usize,
    max_models: usize,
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
            SearchRequest::Cossac(_) => "cossac",
            SearchRequest::Samba(_) => "samba",
            SearchRequest::Covsamba(_) => "covsamba",
        }
    }

    fn max_iterations(&self) -> usize {
        match self {
            SearchRequest::CossacLike(r) => r.max_iterations,
            SearchRequest::SambaLike(r) => r.max_iterations,
            SearchRequest::Cossac(r) => r.max_iterations,
            SearchRequest::Samba(r) | SearchRequest::Covsamba(r) => r.max_iterations,
        }
    }

    fn start(&self) -> StartValues {
        match self {
            SearchRequest::CossacLike(_) | SearchRequest::SambaLike(_) => StartValues::Carried,
            SearchRequest::Cossac(r) => r.start,
            SearchRequest::Samba(r) | SearchRequest::Covsamba(r) => r.start,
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
        let models = |max_models: usize| {
            if max_models == 0 {
                return Err(MantraError::Validation(
                    "a SAMBA-like search fits at least one model".into(),
                ));
            }
            Ok(())
        };
        let count = |replicates: Option<Replicates>| match replicates {
            Some(Replicates::Count(count)) => count,
            Some(Replicates::Rule(_)) | None => 1,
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
                models(r.max_models)?;
                (r.replicates, r.max_iterations)
            }
            SearchRequest::Cossac(r) => {
                probability("forward_p", r.forward_p)?;
                probability("backward_p", r.backward_p)?;
                probability("forward_alpha", r.forward_alpha)?;
                probability("backward_alpha", r.backward_alpha)?;
                if r.candidates_per_pass == 0 {
                    return Err(MantraError::Validation(
                        "a COSSAC pass fits at least one candidate".into(),
                    ));
                }
                (count(Some(r.replicates)), r.max_iterations)
            }
            SearchRequest::Samba(r) | SearchRequest::Covsamba(r) => {
                models(r.max_models)?;
                (count(r.replicates), r.max_iterations)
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
    /// An exact backend's chains, one entry per set of samples drawn: what each kernel proposed
    /// and every proposal that failed numerically (counted, never a draw).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub samplers: Vec<SamplerSummary>,
    pub note: String,
}

const NOTE: &str = "Candidates are ranked or chosen from samples of the subjects' individual \
                    parameters at each model's fit; each change in the objective is the backend's, \
                    and no selected structure carries a post-selection p-value. A group is read at \
                    its simplest form.";

const CONVENTIONAL: &str = " The settings are the published ones as MANTRA reads them (Ayral et \
                            al. 2021 with its Appendix S1; Prague and Lavielle 2022); the \
                            estimator is the backend's, named in `objective`, and no agreement \
                            with Monolix is claimed.";

const COVSAMBA: &str = " `covsamba` has no published description: it is read as SAMBA's \
                        covariate step alone with Monolix's replicate rule, an inference from \
                        Monolix's documentation.";

const SAMPLED_OBJECTIVE: &str = " Each objective is a Monte Carlo estimate; a candidate's \
                                 `delta_standard_error` is the standard error of its change, \
                                 which the decision does not read.";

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
    start: StartValues,
    samplers: Vec<SamplerSummary>,
}

impl Search<'_> {
    /// The structure's fit (fitted once), started from `from`'s.
    fn fit(&mut self, structure: &Structure, from: Option<&Structure>) -> Result<()> {
        if self.fits.contains_key(structure) {
            return Ok(());
        }
        let start = from
            .filter(|_| self.start == StartValues::Carried)
            .and_then(|from| {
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

    /// Fits every structure not yet fitted, each from `from`'s fit, in parallel.
    fn fit_all(&mut self, structures: &[Structure], from: &Structure) -> Result<()> {
        let missing: Vec<&Structure> = structures
            .iter()
            .filter(|structure| !self.fits.contains_key(*structure))
            .collect();
        let start = (self.start == StartValues::Carried)
            .then_some(from)
            .and_then(|from| {
                self.fits
                    .get(from)
                    .and_then(|fit| fit.as_ref().ok())
                    .map(|fit| (from, fit))
            });
        let fitter = self.fitter;
        let budget = self.max_iterations;
        let fitted = mantra_exec::map_outer(
            mantra_exec::Axis::Candidate,
            self.threads,
            missing.len(),
            |k| fitter.fit(missing[k], start.map(|(s, f)| (s.as_slice(), f)), budget),
        )?;
        let fitted: Vec<(Structure, _)> = missing.into_iter().cloned().zip(fitted).collect();
        self.fits.extend(fitted);
        Ok(())
    }

    fn samples(
        &mut self,
        structure: &Structure,
        replicates: usize,
        key: SampleKey,
    ) -> Result<ConditionalSamples> {
        let fit = self.value(structure).map_err(MantraError::Numerical)?;
        let samples = self
            .fitter
            .conditional_samples(structure, fit, replicates, key)
            .map_err(MantraError::Validation)?;
        self.samplers.extend(samples.sampler.clone());
        Ok(samples)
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
        let at_error = self.value(from).ok().and_then(|f| f.value_standard_error);
        let at = self.value(from).map_err(MantraError::Numerical)?.value;
        let (delta, failure, fit) = match self.value(to) {
            Ok(fit) => (Some(sign * 2.0 * (at - fit.value)), None, Some(fit.clone())),
            Err(why) => (None, Some(why), None),
        };
        // Two independent estimates: the change's standard error is twice the root of the sum
        // of their squared errors.
        let delta_standard_error = match (at_error, fit.as_ref().map(|f| f.value_standard_error)) {
            (Some(a), Some(Some(b))) => Some(2.0 * (a * a + b * b).sqrt()),
            _ => None,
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
                delta_standard_error,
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
        let sampled = self.fits.values().any(|fit| {
            fit.as_ref()
                .is_ok_and(|fit| fit.value_standard_error.is_some())
        });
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
            samplers: self.samplers,
            note: {
                let mut note = NOTE.to_string();
                match request {
                    SearchRequest::CossacLike(_) | SearchRequest::SambaLike(_) => {}
                    SearchRequest::Cossac(_) | SearchRequest::Samba(_) => {
                        note.push_str(CONVENTIONAL);
                    }
                    SearchRequest::Covsamba(_) => {
                        note.push_str(CONVENTIONAL);
                        note.push_str(COVSAMBA);
                    }
                }
                if sampled {
                    note.push_str(SAMPLED_OBJECTIVE);
                }
                note
            },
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
    let mut search = Search {
        fitter,
        dictionary,
        fits: BTreeMap::new(),
        max_iterations: request.max_iterations(),
        threads,
        start: request.start(),
        samplers: Vec::new(),
    };
    let base = dictionary.forced_only();
    search.fit(&base, None)?;
    if let Err(why) = search.value(&base) {
        let failure = format!("the starting structure has no fit: {why}");
        return Ok(search.report(request, Vec::new(), base, "no start".into(), Some(failure)));
    }
    let subjects = dictionary
        .groups
        .first()
        .map_or(0, |group| group.forms[0].columns.len());
    let observations = fitter.observations();
    match request {
        SearchRequest::CossacLike(r) => {
            let settings = CossacSettings {
                seed: r.seed,
                forward_p: r.forward_p,
                backward_p: r.backward_p,
                forward_alpha: r.forward_alpha,
                backward_alpha: r.backward_alpha,
                replicates: r.replicates,
                candidates_per_pass: None,
                samples_per_model: false,
                without_variability: WithoutVariability::Skip,
            };
            cossac_like(search, request, &settings, base)
        }
        SearchRequest::Cossac(r) => {
            let settings = CossacSettings {
                seed: r.seed,
                forward_p: r.forward_p,
                backward_p: r.backward_p,
                forward_alpha: r.forward_alpha,
                backward_alpha: r.backward_alpha,
                replicates: r.replicates.resolve(subjects, observations)?,
                candidates_per_pass: Some(r.candidates_per_pass),
                samples_per_model: true,
                without_variability: r.without_variability,
            };
            cossac_like(search, request, &settings, base)
        }
        SearchRequest::SambaLike(r) => {
            let settings = SambaSettings {
                seed: r.seed,
                criterion: r.criterion,
                replicates: r.replicates,
                exhaustive_below: r.exhaustive_below,
                max_models: r.max_models,
            };
            samba_like(search, request, &settings, base)
        }
        SearchRequest::Samba(r) | SearchRequest::Covsamba(r) => {
            let default = match request {
                SearchRequest::Covsamba(_) => monolix_replicates(),
                _ => Replicates::Count(1),
            };
            let settings = SambaSettings {
                seed: r.seed,
                criterion: r.criterion,
                replicates: r
                    .replicates
                    .unwrap_or(default)
                    .resolve(subjects, observations)?,
                exhaustive_below: r.exhaustive_below,
                max_models: r.max_models,
            };
            samba_like(search, request, &settings, base)
        }
    }
}

fn cossac_like(
    mut search: Search<'_>,
    request: &SearchRequest,
    settings: &CossacSettings,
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
    // The samples of a pass that accepted nothing, and which axes have no random effect.
    let mut drawn: Option<(Structure, ConditionalSamples)> = None;
    let mut fixed: Vec<bool> = Vec::new();
    while idle < 2 {
        iteration += 1;
        let key = SampleKey {
            seed: settings.seed,
            iteration,
        };
        let samples = match drawn.take() {
            Some((at, samples)) if settings.samples_per_model && at == current => samples,
            _ => search.samples(&current, settings.replicates, key)?,
        };
        fixed = (0..dictionary
            .groups
            .iter()
            .map(|g| g.axis + 1)
            .max()
            .unwrap_or(0))
            .map(|axis| samples.is_fixed(axis))
            .collect();
        let mut tests = Vec::new();
        // (p, group) of the queue.
        let mut queue: Vec<(f64, usize)> = Vec::new();
        for (g, group) in dictionary.groups.iter().enumerate() {
            let present = current[g] != 0;
            if present != backward || (backward && group.forced) {
                continue;
            }
            if samples.is_fixed(group.axis) {
                // No random effect, so no correlation to rank the group by.
                tests.push(SearchTest {
                    group: group.id.clone(),
                    statistic: None,
                    df: None,
                    p_value: None,
                    queued: false,
                });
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
        let fitted_at_most = settings.candidates_per_pass.unwrap_or(usize::MAX);
        for (_, g) in queue.into_iter().take(fitted_at_most) {
            let mut next = current.clone();
            next[g] = usize::from(!backward);
            let change = format!(
                "{}:{}",
                dictionary.groups[g].id, dictionary.groups[g].forms[0].label
            );
            if visited.contains(&next) {
                candidates.push(StepwiseCandidate {
                    delta_standard_error: None,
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
            None => {
                idle += 1;
                drawn = Some((current.clone(), samples));
            }
        }
        backward = !backward;
    }
    let mut stop = "a forward and a backward pass accepted nothing".to_string();
    let without_variability: Vec<usize> = dictionary
        .groups
        .iter()
        .enumerate()
        .filter(|(_, group)| !group.forced && fixed.get(group.axis).copied().unwrap_or(false))
        .map(|(g, _)| g)
        .collect();
    if settings.without_variability == WithoutVariability::Stepwise
        && !without_variability.is_empty()
    {
        current = stepwise_over(
            &mut search,
            &without_variability,
            current,
            settings,
            &mut steps,
            iteration,
        )?;
        stop.push_str(
            "; the groups of parameters without a random effect were then selected stepwise",
        );
    }
    Ok(search.report(request, steps, current, stop, None))
}

/// Forward then backward selection among `groups` from `current` on the backend's objective:
/// each forward step fits every absent group and adds the one with the largest decrease above
/// its threshold, each backward step removes the one with the smallest increase below its own.
fn stepwise_over(
    search: &mut Search<'_>,
    groups: &[usize],
    mut current: Structure,
    settings: &CossacSettings,
    steps: &mut Vec<SearchStep>,
    mut iteration: usize,
) -> Result<Structure> {
    let dictionary = search.dictionary;
    for backward in [false, true] {
        loop {
            iteration += 1;
            let moves: Vec<(usize, Structure)> = groups
                .iter()
                .filter(|&&g| (current[g] != 0) == backward)
                .map(|&g| {
                    let mut next = current.clone();
                    next[g] = usize::from(!backward);
                    (g, next)
                })
                .collect();
            if moves.is_empty() {
                break;
            }
            let structures: Vec<Structure> = moves.iter().map(|(_, next)| next.clone()).collect();
            search.fit_all(&structures, &current)?;
            let mut candidates = Vec::new();
            // (delta, change, structure) of the best accepted move.
            let mut best: Option<(f64, String, Structure)> = None;
            for (g, next) in moves {
                let change = format!(
                    "{}:{}",
                    dictionary.groups[g].id, dictionary.groups[g].forms[0].label
                );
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
                if let (true, Some(delta)) = (accepted, candidate.delta_ofv) {
                    // Forward: the largest decrease. Backward: the smallest increase.
                    let better =
                        best.as_ref().is_none_or(
                            |(b, _, _)| {
                                if backward {
                                    delta < *b
                                } else {
                                    delta > *b
                                }
                            },
                        );
                    if better {
                        best = Some((delta, change, next));
                    }
                }
                candidates.push(candidate);
            }
            steps.push(SearchStep {
                iteration,
                phase: if backward {
                    "backward_without_variability"
                } else {
                    "forward_without_variability"
                }
                .into(),
                from: dictionary.label(&current),
                tests: Vec::new(),
                choices: Vec::new(),
                candidates,
                chosen: best.as_ref().map(|(_, change, _)| change.clone()),
            });
            match best {
                Some((_, _, next)) => current = next,
                None => break,
            }
        }
    }
    Ok(current)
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
    settings: &SambaSettings,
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
            if samples.is_fixed(axis) {
                // No random effect: nothing is chosen for the parameter, whose groups stay.
                for (g, group) in dictionary.groups.iter().enumerate() {
                    if group.axis == axis {
                        next[g] = current[g];
                    }
                }
                continue;
            }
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

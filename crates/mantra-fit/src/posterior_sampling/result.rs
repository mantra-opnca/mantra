//! What a posterior-sampling stage reports (issue #304, `docs/posterior-sampling.md`).

use mantra_engine::chain_diagnostics::{
    ess_bulk, ess_tail, mcse_mean, mcse_quantile, mcse_sd, rank_normalized_r_hat,
};
use mantra_model::{labels_of, ChartCoordinate, ScientificModel};
use mantra_types::quantile::{quantile_sorted, QuantileType};
use mantra_types::{MantraError, Result, SubjectId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::gibbs::{GibbsCounts, GibbsFailure};
use super::nuts::ChainSummary;
use super::policy::{OutputModel, PosteriorSamplingPolicy, StartPolicy};
use super::target::PotentialParts;
use crate::population_prior::PopulationPriorDocument;

/// The draws artifact's schema.
pub const POSTERIOR_DRAWS_SCHEMA: &str = "mantra.posterior-draws/v1alpha1";

/// One quantity's retained draws, chain by chain, summarized (Vehtari et al. 2021). Every
/// diagnostic is `None` where it is undefined (a constant chain, too few draws).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PosteriorSummary {
    pub name: String,
    pub mean: f64,
    pub sd: f64,
    pub mcse_mean: Option<f64>,
    pub mcse_sd: Option<f64>,
    pub q05: f64,
    pub q50: f64,
    pub q95: f64,
    pub mcse_q05: Option<f64>,
    pub mcse_q50: Option<f64>,
    pub mcse_q95: Option<f64>,
    /// Rank-normalized split R-hat, the larger of the bulk's and the folded draws'.
    pub r_hat: Option<f64>,
    pub ess_bulk: Option<f64>,
    pub ess_tail: Option<f64>,
    /// Retained draws over every chain.
    pub draws: usize,
}

impl PosteriorSummary {
    /// `chains`' draws summarized; quantiles are Hyndman and Fan's type 7 over the pooled draws.
    pub fn of(name: impl Into<String>, chains: &[Vec<f64>]) -> Result<Self> {
        let mut all: Vec<f64> = chains.iter().flatten().copied().collect();
        if all.len() < 2 {
            return Err(MantraError::Validation(
                "a posterior summary needs at least two draws".into(),
            ));
        }
        all.sort_by(f64::total_cmp);
        let n = all.len() as f64;
        let mean = all.iter().sum::<f64>() / n;
        let sd = (all.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
        let quantile = |p: f64| {
            quantile_sorted(&all, p, QuantileType::Type7)
                .ok_or_else(|| MantraError::Validation(format!("no {p} quantile of the draws")))
        };
        Ok(Self {
            name: name.into(),
            mean,
            sd,
            mcse_mean: mcse_mean(chains),
            mcse_sd: mcse_sd(chains),
            q05: quantile(0.05)?,
            q50: quantile(0.5)?,
            q95: quantile(0.95)?,
            mcse_q05: mcse_quantile(chains, 0.05),
            mcse_q50: mcse_quantile(chains, 0.5),
            mcse_q95: mcse_quantile(chains, 0.95),
            r_hat: rank_normalized_r_hat(chains),
            ess_bulk: ess_bulk(chains),
            ess_tail: ess_tail(chains),
            draws: all.len(),
        })
    }
}

/// A natural-scale parameter's draws summarized: computed from the draws mapped one by one, so a
/// mean is the mean of the natural values, never the chart mean mapped.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NaturalSummary {
    pub kind: crate::geometric_uncertainty::NaturalParameterKind,
    pub chart: String,
    pub summary: PosteriorSummary,
}

/// A walked coordinate's adapted scale.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WalkScale {
    pub coordinate: String,
    pub scale: f64,
}

/// What one chain did, by sampler; warm-up and sampling apart.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kernel", rename_all = "snake_case", deny_unknown_fields)]
pub enum ChainReport {
    Nuts {
        chain: usize,
        warmup: ChainSummary,
        sampling: ChainSummary,
        /// The step size and inverse metric diagonal the warm-up ended with.
        step_size: f64,
        inverse_metric: Vec<f64>,
        /// Evaluations the step-size heuristic could not make, by reason.
        heuristic_failures: Vec<String>,
    },
    MetropolisGibbs {
        chain: usize,
        warmup: Box<GibbsCounts>,
        sampling: Box<GibbsCounts>,
        walk_scales: Vec<WalkScale>,
        /// The first failure of each block and subject after warm-up.
        failures: Vec<GibbsFailure>,
        /// The same in warm-up.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        warmup_failures: Vec<GibbsFailure>,
    },
}

/// The run's totals over every chain.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SampleCounts {
    pub chains: usize,
    /// Per chain.
    pub warmup: usize,
    /// Per chain.
    pub draws: usize,
    /// Divergent transitions after warm-up (NUTS).
    pub divergences: usize,
    pub warmup_divergences: usize,
    /// Transitions a numerically failed gradient ended after warm-up (NUTS).
    pub failed_transitions: usize,
    /// The same in warm-up, the step-size heuristic not included: reported, never unqualifying.
    pub warmup_failed_transitions: usize,
    /// Proposals a numerically failed evaluation rejected after warm-up (Metropolis-within-Gibbs).
    pub failed_proposals: usize,
    /// The same in warm-up: reported, never unqualifying.
    pub warmup_failed_proposals: usize,
    /// Transitions that reached the largest tree depth after warm-up (NUTS).
    pub saturations: usize,
    /// `gradient` (NUTS: every subject's term and gradient per leapfrog step) or `value`
    /// (Metropolis-within-Gibbs: one subject per subject proposal, every subject per population
    /// walk and per move of Omega or the mu-referenced coefficients).
    pub cost_kind: String,
    pub warmup_subject_passes: u64,
    pub sampling_subject_passes: u64,
}

/// Whether the run met its declared rule, and every reason it did not.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Qualification {
    pub qualified: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reasons: Vec<String>,
}

/// Where the chains started.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StartRecord {
    pub policy: StartPolicy,
    /// Subjects the package evaluation had no conditional mode for, started at the prior mean.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub subjects_at_prior_mean: Vec<SubjectId>,
    /// Prior draws rejected by a truncation or a domain (`prior` starts).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub prior_rejections: usize,
}

fn is_zero(value: &usize) -> bool {
    *value == 0
}

/// The declared population prior the posterior is under: its declaration and digest. Unlike a MAP
/// fit's record, it names no minimized objective.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SamplingPriorRecord {
    pub schema_version: String,
    /// The canonical SHA-256 of `declaration`.
    pub digest: String,
    pub declaration: PopulationPriorDocument,
}

/// One retained draw: its population chart coordinates (in `parameters`' order), the parts of the
/// potential there, and, where retained, every subject's random effects `eta`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PosteriorDraw {
    pub chain: usize,
    /// The draw's index among its chain's retained draws.
    pub draw: usize,
    pub population: Vec<f64>,
    /// The hyperparameters of the prior's hierarchical factors at the draw, each on its log scale
    /// (issue #379); absent without one.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub auxiliary: Vec<f64>,
    /// The posterior's negative log density at the draw, by part: the potential, never a log density.
    pub potential: PotentialParts,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eta: Option<Vec<Vec<f64>>>,
}

/// The draws artifact's first line.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DrawsHeader {
    pub schema_version: String,
    pub objective: String,
    pub optimizer: String,
    /// The population chart coordinates each draw's `population` lists.
    pub parameters: Vec<String>,
    /// The hyperparameters each draw's `auxiliary` lists (issue #379); absent without a
    /// hierarchical prior factor.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub auxiliary: Vec<String>,
    /// The random effects each subject's `eta` lists, where they are retained.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub effects: Vec<String>,
    /// The subjects each draw's `eta` lists, in order, where they are retained.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub subjects: Vec<SubjectId>,
}

#[derive(Serialize)]
struct DrawsHeaderLine<'a> {
    stream_header: &'a DrawsHeader,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DrawsHeaderRead {
    stream_header: DrawsHeader,
}

/// Where the draws are, and their digest: the SHA-256 of the artifact's bytes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DrawsArtifactRecord {
    pub filename: String,
    pub header: DrawsHeader,
    /// Draw lines after the header.
    pub rows: usize,
    pub sha256: String,
}

/// The draws as NDJSON: the header line, then one draw per line.
pub fn draws_ndjson(header: &DrawsHeader, draws: &[PosteriorDraw]) -> Result<String> {
    let encode = |value: serde_json::Result<String>| {
        value.map_err(|error| MantraError::Validation(error.to_string()))
    };
    let mut text = encode(serde_json::to_string(&DrawsHeaderLine {
        stream_header: header,
    }))?;
    text.push('\n');
    for draw in draws {
        text.push_str(&encode(serde_json::to_string(draw))?);
        text.push('\n');
    }
    Ok(text)
}

pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::Digest;
    sha2::Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// A posterior-sampling stage's result. A sample is never `converged`: its `qualification` says
/// whether it met the declared rule.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PosteriorSampleResult {
    pub objective_name: String,
    pub optimizer: String,
    /// The state the sampler steps in.
    pub state: String,
    /// The rules the run read, every kernel setting filled in.
    pub rules: PosteriorSamplingPolicy,
    /// The model `output_model` names: the start, or a declared posterior summary.
    #[schemars(with = "serde_json::Value")]
    pub model: ScientificModel,
    pub output_model: OutputModel,
    /// The population chart coordinates, in the closures' theta order.
    pub parameters: Vec<String>,
    pub coordinates: Vec<PosteriorSummary>,
    /// The hyperparameters of the prior's hierarchical factors (issue #379: a regularized
    /// horseshoe's `ln tau`, `ln lambda_g` and `ln c^2`, a Bayesian group LASSO's `ln tau_g^2` and
    /// `ln lambda^2`), sampled with the population and held to the same qualification rule;
    /// absent without one.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub auxiliary: Vec<PosteriorSummary>,
    pub natural: Vec<NaturalSummary>,
    /// The potential's parts over the retained draws (`likelihood`, `latent`, `prior`,
    /// `jacobian`, `total`).
    pub potential: Vec<PosteriorSummary>,
    pub chains: Vec<ChainReport>,
    pub counts: SampleCounts,
    pub qualification: Qualification,
    pub start: StartRecord,
    pub total_subjects: usize,
    /// The posterior mean of the observation term, `E[sum_i obs_i]` (half the posterior mean
    /// deviance up to a constant): what a stage header reports as this stage's objective. It
    /// compares with no other stage's.
    pub posterior_mean_observation_term: f64,
    pub boundary_diagnostics: Vec<String>,
    pub draws_artifact: DrawsArtifactRecord,
    /// The retained draws, as the artifact lists them. A writer that records the artifact takes
    /// them out (`take_draws_ndjson`); a result read back from one has none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draws: Option<Vec<PosteriorDraw>>,
    pub population_prior: SamplingPriorRecord,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held: Option<mantra_model::held::HeldParameterRequest>,
    /// What the runtime policy's request for lanes amounted to over the run's gradients (issue
    /// #362). Omitted when no lanes were asked for, so a run's result is unchanged; lanes change
    /// how an engine pass is computed and never a draw.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lanes: Option<crate::result::LaneUse>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution: Option<mantra_types::ExecutionProvenance>,
    /// Where random effects are held at zero (issue #494), that the sampler ran on the model
    /// without them: `model` and the retained draws are in the package's own form.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held_zero_form: Option<String>,
    /// Where the plan has occasion effects (issue #494), the single-level form the sampler ran
    /// on. The population coordinates and `model` are the package's own; retained effects are
    /// named one per occasion.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub single_level_form: Option<String>,
}

impl PosteriorSampleResult {
    /// What each of `parameters` is, in their order: the coordinates of the sample's own model,
    /// without those the run held.
    pub fn chart_coordinates(&self) -> Result<Vec<ChartCoordinate>> {
        let plan = self.model.compile()?;
        let all = plan.chart_coordinates(&plan.theta_blocks());
        if labels_of(&all) == self.parameters {
            return Ok(all);
        }
        let mut rest = all.into_iter();
        let kept: Vec<ChartCoordinate> = self
            .parameters
            .iter()
            .filter_map(|name| rest.find(|coordinate| coordinate.label == *name))
            .collect();
        if labels_of(&kept) == self.parameters {
            return Ok(kept);
        }
        Err(MantraError::Validation(
            "the sample's coordinates are not those of the model it carries".into(),
        ))
    }

    /// Takes the draws out and returns the artifact's bytes, checked against the recorded digest;
    /// `None` where the draws were already taken.
    pub fn take_draws_ndjson(&mut self) -> Result<Option<String>> {
        let Some(draws) = self.draws.take() else {
            return Ok(None);
        };
        let text = draws_ndjson(&self.draws_artifact.header, &draws)?;
        if sha256_hex(text.as_bytes()) != self.draws_artifact.sha256 {
            return Err(MantraError::Validation(
                "the posterior draws no longer match their recorded digest".into(),
            ));
        }
        Ok(Some(text))
    }

    /// The retained draws, checked against the recorded digest: the result's own, or else those
    /// of `artifact`, the draws artifact's text. Draws in neither are refused by name.
    pub fn verified_draws(&self, artifact: Option<&str>) -> Result<Vec<PosteriorDraw>> {
        let record = &self.draws_artifact;
        if let Some(draws) = &self.draws {
            let text = draws_ndjson(&record.header, draws)?;
            if sha256_hex(text.as_bytes()) != record.sha256 {
                return Err(MantraError::Validation(
                    "the posterior draws in the result do not match their recorded digest".into(),
                ));
            }
            return Ok(draws.clone());
        }
        let Some(text) = artifact else {
            return Err(MantraError::Validation(format!(
                "the posterior sample's draws were moved to their artifact ({}); read it beside \
                 the result",
                record.filename
            )));
        };
        let digest = sha256_hex(text.as_bytes());
        if digest != record.sha256 {
            return Err(MantraError::Validation(format!(
                "the posterior draws artifact has SHA-256 {digest}, and the sample records {}: \
                 these are not its draws",
                record.sha256
            )));
        }
        let parse = |line: &str, what: &str| {
            MantraError::Validation(format!("the posterior draws artifact's {what}: {line}"))
        };
        let mut lines = text.lines();
        let header: DrawsHeaderRead = serde_json::from_str(lines.next().unwrap_or_default())
            .map_err(|e| parse(&e.to_string(), "header line"))?;
        if header.stream_header != record.header {
            return Err(MantraError::Validation(
                "the posterior draws artifact's header is not the one the sample records".into(),
            ));
        }
        let draws = lines
            .map(|line| {
                serde_json::from_str::<PosteriorDraw>(line)
                    .map_err(|e| parse(&e.to_string(), "draw line"))
            })
            .collect::<Result<Vec<_>>>()?;
        if draws.len() != record.rows {
            return Err(MantraError::Validation(format!(
                "the posterior draws artifact lists {} draws, and the sample records {}",
                draws.len(),
                record.rows
            )));
        }
        Ok(draws)
    }

    /// Whether the run met its declared qualification rule.
    pub fn qualified(&self) -> bool {
        self.qualification.qualified
    }
}

//! The amortized stage's encoder (issue #55, `docs/variational.md`): one subject's records to the
//! parameters of its Gaussian posterior, by a compact attention network.
//!
//! The layers follow Baaz, Sjöberg and Jirstrand's (2026) encoder: a two-layer embedding of each
//! token, sinusoidal positions, post-normalized self-attention layers, attention pooling with
//! learned queries, and a head for the mean and one for the covariance. It departs from it in its
//! activation (`x / (1 + exp(-x))` throughout, for SELU and ReLU), in having no dropout, and in
//! writing the covariance by the declared posterior family's own parameters, which need no ridge.

use super::encoder_tape::{Id, Tape};
use super::{Amortization, ObservationInput, PosteriorFamily};
use mantra_data::{EventKind, SubjectEvents};
use mantra_engine::observation_moments::{observation_moments, ObservationVariance};
use mantra_engine::{simulate_subject_predictions, KeyedRng, PredictionRecordState};
use mantra_model::{ExecutableModelPlan, GenericOdeSolverPolicy, ResidualError};
use mantra_types::{math, MantraError, Result, SemanticId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// The schema of a saved encoder's binding: bumped when the inputs an encoder reads change
/// meaning, so that an older artifact is refused by name rather than read under new inputs.
pub const ENCODER_BINDING_SCHEMA: &str = "mantra.amortized-encoder-binding/v1alpha1";

/// The run id of the weights' initial draws.
const INITIAL_RUN: &str = "variational/encoder/v1";

/// The encoder's sizes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EncoderShape {
    /// The width of a token inside the attention layers, a multiple of `heads`.
    pub width: usize,
    /// The hidden width of the embedding and of the two output heads.
    pub hidden: usize,
    pub heads: usize,
    pub layers: usize,
}

impl Default for EncoderShape {
    /// The article's smaller networks (about 33,000 weights).
    fn default() -> Self {
        Self {
            width: 32,
            hidden: 24,
            heads: 4,
            layers: 2,
        }
    }
}

/// How the encoder's inputs were scaled, fixed from the training subjects.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EncoderScales {
    /// The largest absolute token time.
    pub time: f64,
    /// Per endpoint: the mean absolute value under `raw`, the root mean square of the difference
    /// under `typical_difference`, one under `typical_ratio`.
    pub observation: Vec<f64>,
    /// The largest dose amount; one where doses are not read.
    pub dose: f64,
    /// Per declared covariate, its mean and standard deviation over the training subjects.
    pub covariates: Vec<(f64, f64)>,
}

/// What a saved encoder was trained against (issue #488): read again, a mismatch on any entry is
/// refused by name. The model hash is of the package's structure with its estimates blanked, so a
/// fitted package of the same structure binds and a different structure does not.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EncoderBinding {
    pub schema: String,
    /// `scientific_model_semantic_hash` of the model with every parameter at zero and every
    /// covariance the identity: its structure, not its estimates.
    pub model_semantic_hash: String,
    /// The endpoints, in the plan's order: the token's endpoint columns.
    pub endpoints: Vec<String>,
    /// The random effects, in the plan's order: the latent vector's ordering.
    pub effects: Vec<String>,
    /// SHA-256 of the canonical JSON of `scales`.
    pub scales_digest: String,
    /// Where the scales came from: `training_subjects`, or `unit` for a standardized input.
    pub scales_source: String,
}

/// The semantic hash of `model` with every estimate blanked: each parameter at zero and each
/// covariance the identity. A fitted package of the structure the encoder was trained beside
/// hashes the same; another structure, another set of effects or endpoints does not.
fn structural_hash(model: &mantra_model::ScientificModel) -> Result<String> {
    let mut blank = model.clone();
    for parameter in &mut blank.parameters {
        parameter.value = 0.0;
    }
    for block in &mut blank.random_effects {
        let n = block.effects.len();
        block.covariance = (0..n)
            .map(|i| (0..n).map(|j| f64::from(i == j)).collect())
            .collect();
        block.covariance_cholesky = None;
    }
    mantra_model::scientific_model_semantic_hash(&blank)
}

/// A trained encoder: with the package it was trained beside, a posterior for any subject.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AmortizedEncoder {
    pub shape: EncoderShape,
    pub family: PosteriorFamily,
    /// The latent dimension.
    pub latent: usize,
    pub observation_input: ObservationInput,
    pub reads_doses: bool,
    pub covariates: Vec<String>,
    pub scales: EncoderScales,
    /// The population chart coordinates the typical predictions of the inputs are taken at: those
    /// at the end of the pretraining, frozen there.
    pub reference_coordinates: Vec<f64>,
    pub weights: Vec<f64>,
    /// The package, endpoints, effects and scales it is bound to (issue #488).
    pub binding: EncoderBinding,
}

/// One subject as the encoder reads it.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct EncoderInput {
    /// Tokens by rows.
    tokens: Vec<f64>,
    count: usize,
    covariates: Vec<f64>,
}

/// One token before scaling.
struct Token {
    time: f64,
    value: f64,
    typical: f64,
    endpoint: usize,
    dose: bool,
    censored: bool,
    /// The record's standardized or whitened residual under a standardized input; `None` under
    /// a legacy one and on a dose.
    residual: Option<f64>,
    source_row: usize,
}

/// `subject`'s reported and censored records, and its doses where they are read, in time order.
/// Missing and excluded records are not tokens: they hold no value to read. Under a standardized
/// input each record also carries its residual ([`standardized_residuals`]).
fn tokens(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    latent: usize,
    solver: GenericOdeSolverPolicy,
    reads_doses: bool,
    input: ObservationInput,
) -> Result<Vec<Token>> {
    let refuse = |what: &str| {
        Err(MantraError::Unsupported(format!(
            "variational.amortization: subject {}: {what}",
            subject.subject.0
        )))
    };
    let mut found = Vec::new();
    let rows = simulate_subject_predictions(plan, subject, &vec![0.0; latent], solver)?;
    for row in &rows {
        let limit = row.lloq.or(row.uloq);
        let (value, censored) = match row.record_state {
            PredictionRecordState::Observed => match row.observation {
                Some(value) => (value, false),
                None => return refuse("an observed record without a value"),
            },
            PredictionRecordState::Censored => match limit {
                Some(limit) => (limit, true),
                None => return refuse("a censored record without a limit"),
            },
            PredictionRecordState::Aggregate => {
                return refuse("an aggregate record, which the encoder has no token for")
            }
            PredictionRecordState::Missing | PredictionRecordState::Excluded => continue,
        };
        if censored && input.is_standardized() {
            return refuse(&format!(
                "row {} is censored, and `{}` has no residual for a censored record; declare \
                 `typical_difference`",
                row.source_row,
                input.name()
            ));
        }
        found.push(Token {
            time: row.time,
            value,
            typical: row.prediction,
            endpoint: row.endpoint,
            dose: false,
            censored,
            residual: None,
            source_row: row.source_row,
        });
    }
    if input.is_standardized() {
        let residuals = standardized_residuals(plan, subject, &rows, solver, input)?;
        for token in &mut found {
            token.residual = Some(residuals[&token.source_row]);
        }
    }
    if reads_doses {
        for record in &subject.events {
            if let EventKind::Dose { amount, .. } = &record.event {
                let Some(amount) = amount else {
                    return refuse(
                        "a dose whose amount is not on its record, which the encoder cannot read; \
                         declare `reads_doses: false`",
                    );
                };
                found.push(Token {
                    time: record.time,
                    value: *amount,
                    typical: 0.0,
                    endpoint: 0,
                    dose: true,
                    censored: false,
                    residual: None,
                    source_row: record.source_row,
                });
            }
        }
        // A dose is read before a record of the same time.
        found.sort_by(|a, b| a.time.total_cmp(&b.time).then(b.dose.cmp(&a.dose)));
    }
    if found.is_empty() {
        return refuse("no record holds a value, so the encoder has nothing to read");
    }
    Ok(found)
}

/// A record's observed value and typical mean on its law's scale: the log of both for a
/// log-normal residual, refused where either is not positive there.
fn on_law_scale(
    residual: &ResidualError,
    y: f64,
    typical: f64,
    subject: &SubjectEvents,
    row: usize,
) -> Result<(f64, f64, bool)> {
    if let ResidualError::LogNormal { .. } = residual {
        if !(y > 0.0 && typical > 0.0 && y.is_finite() && typical.is_finite()) {
            return Err(MantraError::Numerical(format!(
                "variational.amortization: subject {}, row {row}: a log-normal record's value \
                 ({y}) and typical prediction ({typical}) must both be positive to take their logs",
                subject.subject.0
            )));
        }
        return Ok((math::ln(y), math::ln(typical), true));
    }
    Ok((y, typical, false))
}

/// Each observed row's residual by source row (issue #488). `typical_standardized` divides each
/// record's residual at the typical prediction by its law's standard deviation there, from the
/// one observation-moment reader; `population_whitened` solves `L r = y - mu` with `L L^T` the
/// subject's first-order marginal covariance, in record order. Nothing is clipped or floored.
fn standardized_residuals(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    rows: &[mantra_engine::Prediction],
    solver: GenericOdeSolverPolicy,
    input: ObservationInput,
) -> Result<std::collections::BTreeMap<usize, f64>> {
    let who = &subject.subject.0;
    let mut out = std::collections::BTreeMap::new();
    match input {
        ObservationInput::TypicalStandardized => {
            for row in rows {
                if row.record_state != PredictionRecordState::Observed {
                    continue;
                }
                let y = row.observation.expect("checked by `tokens`");
                let residual = plan.endpoint_residual(row.endpoint);
                let (value, mean, variance) = match residual {
                    ResidualError::LogNormal { sigma_log } => {
                        let (y, mu, _) =
                            on_law_scale(residual, y, row.prediction, subject, row.source_row)?;
                        (y, mu, sigma_log * sigma_log)
                    }
                    _ => {
                        let moments =
                            observation_moments(residual, row.prediction, &row.likelihood_record());
                        let variance = match moments.variance {
                            ObservationVariance::Exact(v) => v,
                            ObservationVariance::Working { reason, .. } => {
                                return Err(MantraError::Unsupported(format!(
                                    "variational.amortization: subject {who}, row {}: the law's \
                                     variance is not available ({reason}), and `typical_standardized` \
                                     reads no working weight in its place; declare \
                                     `typical_difference`",
                                    row.source_row
                                )))
                            }
                        };
                        (y, moments.mean, variance)
                    }
                };
                if !(variance > 0.0 && variance.is_finite() && mean.is_finite()) {
                    return Err(MantraError::Numerical(format!(
                        "variational.amortization: subject {who}, row {}: the law's variance at \
                         the typical prediction is {variance} (mean {mean}), so the record has no \
                         standardized residual",
                        row.source_row
                    )));
                }
                out.insert(row.source_row, (value - mean) / variance.sqrt());
            }
        }
        ObservationInput::PopulationWhitened => {
            let components = mantra_information::first_order_law_components(plan, subject, solver)
                .map_err(|e| {
                    MantraError::Unsupported(format!(
                        "variational.amortization: subject {who}: `population_whitened` reads \
                             the first-order marginal law, which has no term here ({e})"
                    ))
                })?;
            let lower = mantra_model::cholesky(&components.covariance()).map_err(|e| {
                MantraError::Numerical(format!(
                    "variational.amortized: subject {who}: the first-order marginal covariance has \
                     no Cholesky factor ({e}); the records are not whitened"
                ))
            })?;
            let observed: std::collections::BTreeMap<usize, f64> = rows
                .iter()
                .filter(|r| r.record_state == PredictionRecordState::Observed)
                .map(|r| (r.source_row, r.observation.expect("checked by `tokens`")))
                .collect();
            let n = components.keys.len();
            let mut difference = Vec::with_capacity(n);
            for (i, &(row, endpoint)) in components.keys.iter().enumerate() {
                let y = observed[&row];
                let y = if components.log_scale[i] {
                    on_law_scale(plan.endpoint_residual(endpoint), y, 1.0, subject, row)?.0
                } else {
                    y
                };
                difference.push(y - components.mean[i]);
            }
            // Forward substitution, in record order: `r_i` reads the records before it alone.
            let mut whitened = vec![0.0; n];
            for i in 0..n {
                let mut value = difference[i];
                for j in 0..i {
                    value -= lower[i][j] * whitened[j];
                }
                whitened[i] = value / lower[i][i];
            }
            for (&(row, _), value) in components.keys.iter().zip(whitened) {
                out.insert(row, value);
            }
        }
        ObservationInput::Raw
        | ObservationInput::TypicalRatio
        | ObservationInput::TypicalDifference => {}
    }
    Ok(out)
}

fn covariate_values(subject: &SubjectEvents, names: &[String]) -> Result<Vec<f64>> {
    let resolved = mantra_engine::covariates::resolve_subject_covariates(subject);
    names
        .iter()
        .map(|name| {
            resolved
                .get(&SemanticId(name.clone()))
                .copied()
                .ok_or_else(|| {
                    MantraError::Validation(format!(
                        "variational.amortization.covariates: subject {} has no numeric value of \
                         `{name}`",
                        subject.subject.0
                    ))
                })
        })
        .collect()
}

/// How a block of weights starts.
enum Start {
    /// Uniform on `+-bound`.
    Uniform(f64),
    Normal,
    Values(Vec<f64>),
}

struct Block {
    rows: usize,
    columns: usize,
    start: Start,
}

/// The share of a usual start the two output layers take, so that every subject's posterior starts
/// near the declared one.
const OUTPUT_START: f64 = 0.01;

impl AmortizedEncoder {
    /// An untrained encoder for `subjects`, its typical predictions taken at `plan`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        request: &Amortization,
        family: PosteriorFamily,
        latent: usize,
        seed: u64,
        plan: &ExecutableModelPlan,
        reference_coordinates: Vec<f64>,
        subjects: &[SubjectEvents],
        solver: GenericOdeSolverPolicy,
    ) -> Result<Self> {
        let reads_doses = request.reads_doses;
        let input = request.observation_input;
        let all: Vec<Vec<Token>> =
            mantra_exec::try_map(mantra_exec::Axis::Subject, subjects, |s| {
                tokens(plan, s, latent, solver, reads_doses, input)
            })?;
        let every = || all.iter().flatten();
        let positive = |v: f64| if v > 0.0 { v } else { 1.0 };
        let observation = (0..plan.endpoints.len())
            .map(|endpoint| {
                let of_endpoint = every().filter(|t| !t.dose && t.endpoint == endpoint);
                let count = of_endpoint.clone().count().max(1) as f64;
                positive(match request.observation_input {
                    ObservationInput::Raw => {
                        of_endpoint.map(|t| t.value.abs()).sum::<f64>() / count
                    }
                    ObservationInput::TypicalDifference => (of_endpoint
                        .map(|t| (t.value - t.typical) * (t.value - t.typical))
                        .sum::<f64>()
                        / count)
                        .sqrt(),
                    ObservationInput::TypicalRatio
                    | ObservationInput::TypicalStandardized
                    | ObservationInput::PopulationWhitened => 1.0,
                })
            })
            .collect();
        let columns: Vec<Vec<f64>> = subjects
            .iter()
            .map(|s| covariate_values(s, &request.covariates))
            .collect::<Result<_>>()?;
        let n = subjects.len() as f64;
        let covariates = (0..request.covariates.len())
            .map(|c| {
                let mean = columns.iter().map(|row| row[c]).sum::<f64>() / n;
                let variance = columns
                    .iter()
                    .map(|row| (row[c] - mean) * (row[c] - mean))
                    .sum::<f64>()
                    / n;
                (mean, positive(variance.sqrt()))
            })
            .collect();
        let mut encoder = Self {
            shape: request.encoder,
            family,
            latent,
            observation_input: request.observation_input,
            reads_doses,
            covariates: request.covariates.clone(),
            scales: EncoderScales {
                time: positive(every().map(|t| t.time.abs()).fold(0.0, f64::max)),
                observation,
                dose: positive(
                    every()
                        .filter(|t| t.dose)
                        .map(|t| t.value.abs())
                        .fold(0.0, f64::max),
                ),
                covariates,
            },
            reference_coordinates,
            weights: Vec::new(),
            binding: EncoderBinding {
                schema: ENCODER_BINDING_SCHEMA.into(),
                model_semantic_hash: String::new(),
                endpoints: Vec::new(),
                effects: Vec::new(),
                scales_digest: String::new(),
                scales_source: String::new(),
            },
        };
        encoder.binding = encoder.binding_to(plan)?;
        let sd = request.initial_sd;
        let covariance: Vec<Vec<f64>> = (0..latent)
            .map(|i| {
                (0..latent)
                    .map(|j| if i == j { sd * sd } else { 0.0 })
                    .collect()
            })
            .collect();
        let start = family.from_gaussian(&vec![0.0; latent], &covariance)?;
        for (index, block) in encoder.blocks(&start).into_iter().enumerate() {
            let mut rng = KeyedRng::new(seed, Some(INITIAL_RUN), index, "", "weights");
            let count = block.rows * block.columns;
            match block.start {
                Start::Uniform(bound) => encoder
                    .weights
                    .extend((0..count).map(|_| bound * (2.0 * rng.sample_uniform() - 1.0))),
                Start::Normal => encoder
                    .weights
                    .extend(rng.sample_standard_normal_vector(count)),
                Start::Values(values) => encoder.weights.extend(values),
            }
        }
        Ok(encoder)
    }

    /// The binding of this encoder's scales and inputs to `reference`, the plan at its reference
    /// coordinates.
    fn binding_to(&self, reference: &ExecutableModelPlan) -> Result<EncoderBinding> {
        let scales = serde_json_canonicalizer::to_vec(&self.scales)
            .map_err(|e| MantraError::Serialization(e.to_string()))?;
        Ok(EncoderBinding {
            schema: ENCODER_BINDING_SCHEMA.into(),
            model_semantic_hash: structural_hash(&reference.model)?,
            endpoints: reference
                .model
                .endpoints
                .iter()
                .map(|e| e.id.0.clone())
                .collect(),
            effects: reference.eta_ids.iter().map(|id| id.0.clone()).collect(),
            scales_digest: format!("{:x}", Sha256::digest(scales)),
            scales_source: if self.observation_input.is_standardized() {
                "unit".into()
            } else {
                "training_subjects".into()
            },
        })
    }

    /// Checks a declared encoder against the request and the plan it is to be read under,
    /// `reference` being that plan at the encoder's own reference coordinates. Every mismatch is
    /// refused by name (issue #488).
    pub(super) fn check(
        &self,
        request: &Amortization,
        family: PosteriorFamily,
        latent: usize,
        reference: &ExecutableModelPlan,
        coordinates: usize,
    ) -> Result<()> {
        let refuse = |what: String| {
            Err(MantraError::Validation(format!(
                "variational.amortization.start: {what}"
            )))
        };
        let expected: usize = self
            .blocks(&vec![0.0; self.family.parameters(self.latent)])
            .iter()
            .map(|b| b.rows * b.columns)
            .sum();
        let endpoints = reference.endpoints.len();
        if self.shape != request.encoder {
            return refuse("the encoder's shape is not the request's".into());
        }
        if self.family != family {
            return refuse(format!(
                "the encoder gives {} posteriors and the request asks for {}",
                self.family.name(),
                family.name()
            ));
        }
        if self.latent != latent {
            return refuse(format!(
                "the encoder was trained for {} latent coordinates and the plan has {latent}",
                self.latent
            ));
        }
        if self.observation_input != request.observation_input
            || self.reads_doses != request.reads_doses
            || self.covariates != request.covariates
        {
            return refuse(
                "the encoder's declared inputs (observation_input, reads_doses, covariates) are \
                 not the request's"
                    .into(),
            );
        }
        if self.scales.observation.len() != endpoints
            || self.scales.covariates.len() != self.covariates.len()
            || self.reference_coordinates.len() != coordinates
        {
            return refuse(
                "the encoder's endpoints, covariate scales or reference coordinates are not the \
                 plan's"
                    .into(),
            );
        }
        if self.weights.len() != expected || self.weights.iter().any(|w| !w.is_finite()) {
            return refuse(format!(
                "the encoder holds {} weights, not the {expected} its shape needs, or one is not \
                 finite",
                self.weights.len()
            ));
        }
        let binding = self.binding_to(reference)?;
        if self.binding.schema != binding.schema {
            return refuse(format!(
                "the encoder's binding schema is `{}` and this build reads `{}`; retrain it",
                self.binding.schema, binding.schema
            ));
        }
        if self.binding.model_semantic_hash != binding.model_semantic_hash {
            return refuse(
                "the encoder was trained beside another model: the semantic hash of the package's \
                 structure (estimates blanked) is not this plan's"
                    .into(),
            );
        }
        if self.binding.endpoints != binding.endpoints {
            return refuse(format!(
                "the encoder's endpoints {:?} are not the plan's {:?}",
                self.binding.endpoints, binding.endpoints
            ));
        }
        if self.binding.effects != binding.effects {
            return refuse(format!(
                "the encoder's latent ordering {:?} is not the plan's {:?}",
                self.binding.effects, binding.effects
            ));
        }
        if self.binding.scales_digest != binding.scales_digest {
            return refuse(
                "the encoder's scales have changed since it was saved (their digest is not the \
                 binding's)"
                    .into(),
            );
        }
        if self.binding.scales_source != binding.scales_source {
            return refuse(format!(
                "the encoder's scales came from `{}`, which `{}` does not read",
                self.binding.scales_source,
                self.observation_input.name()
            ));
        }
        Ok(())
    }

    fn token_columns(&self) -> usize {
        let endpoints = self.scales.observation.len();
        4 + if endpoints > 1 { endpoints } else { 0 }
    }

    /// Every block of weights in the order [`Self::forward`] reads them; `start` is the posterior
    /// every subject starts near.
    fn blocks(&self, start: &[f64]) -> Vec<Block> {
        let EncoderShape {
            width,
            hidden,
            heads,
            layers,
        } = self.shape;
        let mut blocks = Vec::new();
        let mut add = |rows: usize, columns: usize, start: Start| {
            blocks.push(Block {
                rows,
                columns,
                start,
            });
        };
        let zero = |n: usize| Start::Values(vec![0.0; n]);
        let one = |n: usize| Start::Values(vec![1.0; n]);
        let usual = |rows: usize| Start::Uniform(1.0 / (rows as f64).sqrt());
        let columns = self.token_columns();
        add(columns, hidden, usual(columns));
        add(1, hidden, zero(hidden));
        add(hidden, width, usual(hidden));
        add(1, width, zero(width));
        let head = width / heads;
        for _ in 0..layers {
            for _ in 0..heads {
                for _ in 0..3 {
                    add(width, head, usual(width));
                    add(1, head, zero(head));
                }
                add(head, width, usual(width));
            }
            add(1, width, zero(width));
            add(1, width, one(width));
            add(1, width, zero(width));
            add(width, 4 * width, usual(width));
            add(1, 4 * width, zero(4 * width));
            add(4 * width, width, usual(4 * width));
            add(1, width, zero(width));
            add(1, width, one(width));
            add(1, width, zero(width));
        }
        add(heads, width, Start::Normal);
        let pooled = heads * width;
        add(1, pooled, one(pooled));
        add(1, pooled, zero(pooled));
        let (mean, rest) = start.split_at(self.latent);
        for output in [mean, rest] {
            add(pooled, hidden, usual(pooled));
            if !self.covariates.is_empty() {
                add(self.covariates.len(), hidden, usual(self.covariates.len()));
            }
            add(1, hidden, zero(hidden));
            add(
                hidden,
                output.len(),
                Start::Uniform(OUTPUT_START / (hidden as f64).sqrt()),
            );
            add(1, output.len(), Start::Values(output.to_vec()));
        }
        blocks
    }

    /// `subject` as the encoder reads it, `plan` at the reference coordinates.
    pub(super) fn input(
        &self,
        plan: &ExecutableModelPlan,
        subject: &SubjectEvents,
        solver: GenericOdeSolverPolicy,
    ) -> Result<EncoderInput> {
        let found = tokens(
            plan,
            subject,
            self.latent,
            solver,
            self.reads_doses,
            self.observation_input,
        )?;
        let endpoints = self.scales.observation.len();
        let mut values = Vec::with_capacity(found.len() * self.token_columns());
        for token in &found {
            let value = if token.dose {
                token.value / self.scales.dose
            } else {
                let scale = self.scales.observation[token.endpoint];
                match self.observation_input {
                    ObservationInput::Raw => token.value / scale,
                    ObservationInput::TypicalDifference => (token.value - token.typical) / scale,
                    ObservationInput::TypicalRatio => {
                        let ratio = token.value / token.typical;
                        if !ratio.is_finite() {
                            return Err(MantraError::Numerical(format!(
                                "variational.amortization: subject {}, time {}: `typical_ratio` \
                                 divides by the typical prediction, which is {} there; declare \
                                 `typical_difference`",
                                subject.subject.0, token.time, token.typical
                            )));
                        }
                        ratio
                    }
                    ObservationInput::TypicalStandardized
                    | ObservationInput::PopulationWhitened => {
                        token
                            .residual
                            .expect("a standardized token carries its residual")
                            / scale
                    }
                }
            };
            values.extend([
                token.time / self.scales.time,
                value,
                f64::from(token.dose),
                f64::from(token.censored),
            ]);
            if endpoints > 1 {
                values
                    .extend((0..endpoints).map(|e| f64::from(!token.dose && e == token.endpoint)));
            }
        }
        let covariates = covariate_values(subject, &self.covariates)?
            .into_iter()
            .zip(&self.scales.covariates)
            .map(|(value, (mean, sd))| (value - mean) / sd)
            .collect();
        Ok(EncoderInput {
            tokens: values,
            count: found.len(),
            covariates,
        })
    }

    /// The network on a tape, and its two outputs: the posterior's mean and its other parameters.
    fn forward(&self, input: &EncoderInput) -> (Tape, [Id; 2]) {
        let EncoderShape {
            width,
            hidden,
            heads,
            layers,
        } = self.shape;
        let mut tape = Tape::default();
        let mut offset = 0;
        let mut next = |tape: &mut Tape, rows: usize, columns: usize| {
            let id = tape.weights(rows, columns, &self.weights, offset);
            offset += rows * columns;
            id
        };
        // `x W + b`.
        let mut x = tape.input(input.count, self.token_columns(), input.tokens.clone());
        let w = next(&mut tape, self.token_columns(), hidden);
        let b = next(&mut tape, 1, hidden);
        x = tape.product(x, w);
        x = tape.plus_row(x, b);
        x = tape.silu(x);
        let w = next(&mut tape, hidden, width);
        let b = next(&mut tape, 1, width);
        x = tape.product(x, w);
        x = tape.plus_row(x, b);
        let positions = tape.input(input.count, width, positions(input.count, width));
        x = tape.sum(x, positions);
        let head = width / heads;
        for _ in 0..layers {
            let mut attended: Option<Id> = None;
            for _ in 0..heads {
                let [query, key, value] = [(); 3].map(|()| {
                    let w = next(&mut tape, width, head);
                    let b = next(&mut tape, 1, head);
                    let y = tape.product(x, w);
                    tape.plus_row(y, b)
                });
                let scores = tape.product_transposed(query, key);
                let scores = tape.scale(scores, 1.0 / (head as f64).sqrt());
                let shares = tape.softmax_rows(scores);
                let mixed = tape.product(shares, value);
                let w = next(&mut tape, head, width);
                let out = tape.product(mixed, w);
                attended = Some(match attended {
                    Some(sum) => tape.sum(sum, out),
                    None => out,
                });
            }
            let b = next(&mut tape, 1, width);
            let attended = tape.plus_row(attended.expect("at least one head"), b);
            x = tape.sum(x, attended);
            let (gain, shift) = (next(&mut tape, 1, width), next(&mut tape, 1, width));
            x = tape.standardize_rows(x);
            x = tape.times_row(x, gain);
            x = tape.plus_row(x, shift);
            let w = next(&mut tape, width, 4 * width);
            let b = next(&mut tape, 1, 4 * width);
            let y = tape.product(x, w);
            let y = tape.plus_row(y, b);
            let y = tape.silu(y);
            let w = next(&mut tape, 4 * width, width);
            let b = next(&mut tape, 1, width);
            let y = tape.product(y, w);
            let y = tape.plus_row(y, b);
            x = tape.sum(x, y);
            let (gain, shift) = (next(&mut tape, 1, width), next(&mut tape, 1, width));
            x = tape.standardize_rows(x);
            x = tape.times_row(x, gain);
            x = tape.plus_row(x, shift);
        }
        let pooled = heads * width;
        let queries = next(&mut tape, heads, width);
        let scores = tape.product_transposed(queries, x);
        let scores = tape.scale(scores, 1.0 / (width as f64).sqrt());
        let shares = tape.softmax_rows(scores);
        let summary = tape.product(shares, x);
        let summary = tape.flatten(summary);
        let summary = tape.standardize_rows(summary);
        let (gain, shift) = (next(&mut tape, 1, pooled), next(&mut tape, 1, pooled));
        let summary = tape.times_row(summary, gain);
        let summary = tape.plus_row(summary, shift);
        let k = self.latent;
        let outputs = [k, self.family.parameters(k) - k].map(|size| {
            let w = next(&mut tape, pooled, hidden);
            let mut y = tape.product(summary, w);
            if !input.covariates.is_empty() {
                let count = input.covariates.len();
                let covariates = tape.input(1, count, input.covariates.clone());
                let w = next(&mut tape, count, hidden);
                let own = tape.product(covariates, w);
                y = tape.sum(y, own);
            }
            let b = next(&mut tape, 1, hidden);
            y = tape.plus_row(y, b);
            y = tape.silu(y);
            let w = next(&mut tape, hidden, size);
            let b = next(&mut tape, 1, size);
            y = tape.product(y, w);
            tape.plus_row(y, b)
        });
        debug_assert_eq!(offset, self.weights.len());
        (tape, outputs)
    }

    /// The posterior's parameters.
    pub(super) fn posterior(&self, input: &EncoderInput) -> Vec<f64> {
        let (tape, [mean, rest]) = self.forward(input);
        [tape.value(mean), tape.value(rest)].concat()
    }

    /// The posterior's parameters, `term`'s result there, and the weights' gradient, given the
    /// gradient over the posterior's parameters `term` returns.
    pub(super) fn with_gradient<R>(
        &self,
        input: &EncoderInput,
        term: impl FnOnce(&[f64]) -> Result<(R, Vec<f64>)>,
    ) -> Result<(R, Vec<f64>)> {
        let (tape, [mean, rest]) = self.forward(input);
        let posterior = [tape.value(mean), tape.value(rest)].concat();
        let (result, by_posterior) = term(&posterior)?;
        let mut gradient = vec![0.0; self.weights.len()];
        tape.pull_back(mean, &by_posterior[..self.latent], &mut gradient);
        tape.pull_back(rest, &by_posterior[self.latent..], &mut gradient);
        Ok((result, gradient))
    }
}

/// Sinusoidal positions by token index.
fn positions(count: usize, width: usize) -> Vec<f64> {
    (0..count)
        .flat_map(|t| {
            (0..width).map(move |j| {
                let rate = math::exp(-math::ln(10_000.0) * (j - j % 2) as f64 / width as f64);
                let angle = t as f64 * rate;
                if j % 2 == 0 {
                    math::sin(angle)
                } else {
                    math::cos(angle)
                }
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encoder(shape: EncoderShape, covariates: usize, endpoints: usize) -> AmortizedEncoder {
        let mut encoder = AmortizedEncoder {
            shape,
            family: PosteriorFamily::Structured,
            latent: 3,
            observation_input: ObservationInput::Raw,
            reads_doses: false,
            covariates: (0..covariates).map(|c| format!("x{c}")).collect(),
            scales: EncoderScales {
                time: 1.0,
                observation: vec![1.0; endpoints],
                dose: 1.0,
                covariates: vec![(0.0, 1.0); covariates],
            },
            reference_coordinates: Vec::new(),
            weights: Vec::new(),
            binding: EncoderBinding {
                schema: ENCODER_BINDING_SCHEMA.into(),
                model_semantic_hash: String::new(),
                endpoints: Vec::new(),
                effects: Vec::new(),
                scales_digest: String::new(),
                scales_source: "unit".into(),
            },
        };
        let count: usize = encoder
            .blocks(&[0.0; 9])
            .iter()
            .map(|b| b.rows * b.columns)
            .sum();
        let mut rng = KeyedRng::new(3, None, 0, "", "test");
        encoder.weights = (0..count)
            .map(|_| 0.3 * rng.sample_standard_normal())
            .collect();
        encoder
    }

    /// Every weight's gradient against a central difference of the network's own value: a wrong
    /// adjoint of any operation, or a block read out of order, moves one of them.
    #[test]
    fn the_weights_gradient_is_the_difference_of_the_network() {
        let shape = EncoderShape {
            width: 4,
            hidden: 3,
            heads: 2,
            layers: 2,
        };
        let mut encoder = encoder(shape, 1, 2);
        let mut rng = KeyedRng::new(4, None, 0, "", "test");
        let input = EncoderInput {
            tokens: (0..5 * encoder.token_columns())
                .map(|_| rng.sample_standard_normal())
                .collect(),
            count: 5,
            covariates: vec![0.7],
        };
        let seed: Vec<f64> = (0..9).map(|_| rng.sample_standard_normal()).collect();
        let (_, gradient) = encoder
            .with_gradient(&input, |_| Ok(((), seed.clone())))
            .unwrap();
        let value = |encoder: &AmortizedEncoder| -> f64 {
            encoder
                .posterior(&input)
                .iter()
                .zip(&seed)
                .map(|(p, s)| p * s)
                .sum()
        };
        for (at, found) in gradient.iter().enumerate() {
            let own = encoder.weights[at];
            let h = 1e-5;
            encoder.weights[at] = own + h;
            let up = value(&encoder);
            encoder.weights[at] = own - h;
            let down = value(&encoder);
            encoder.weights[at] = own;
            let expected = (up - down) / (2.0 * h);
            assert!(
                (found - expected).abs() < 1e-7 * (1.0 + expected.abs()),
                "weight {at}: {found} against {expected}"
            );
        }
        assert!(gradient.iter().filter(|g| **g != 0.0).count() > gradient.len() * 9 / 10);
    }

    /// One subject of the linear-Gaussian fixture: the standardized token is the residual over
    /// the additive sigma, and the whitened tokens are `L^-1 (y - mu)` with `L L^T = X Omega X^T +
    /// sigma^2 I`, in record order; a reader that divided by the prior's inverse, dropped the
    /// cross term or read the records out of order would miss one of them.
    #[test]
    #[allow(clippy::needless_range_loop)]
    fn standardized_and_whitened_tokens_are_the_law_s_own() {
        use mantra_data::{compile_event_document, load_event_document};
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let plan = mantra_model::load_model_package(
            &std::fs::read(root.join("validation/design_information/fixtures/lmm.model.json"))
                .unwrap(),
        )
        .unwrap()
        .package
        .compile()
        .unwrap();
        let (times, values) = ([0.5, 2.0, 8.0], [10.9, 11.6, 15.2]);
        let records: Vec<_> = times
            .iter()
            .zip(&values)
            .enumerate()
            .map(|(row, (t, y))| {
                serde_json::json!({"subject": "s0", "time": t, "order": null, "source_row": row,
                    "kind": "observation", "value": y})
            })
            .collect();
        let document = serde_json::json!({"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records});
        let events = load_event_document(&serde_json::to_vec(&document).unwrap()).unwrap();
        let population = compile_event_document(&events.document).unwrap();
        let subject = &population.subjects[0];
        let solver = GenericOdeSolverPolicy::default();
        let (a, b, sigma, omega) = (10.0, 0.5, 0.3, [[1.0, 0.05], [0.05, 0.04]]);
        let mu: Vec<f64> = times.iter().map(|t| a + b * t).collect();

        let standardized = tokens(
            &plan,
            subject,
            2,
            solver,
            false,
            ObservationInput::TypicalStandardized,
        )
        .unwrap();
        for (token, (y, m)) in standardized.iter().zip(values.iter().zip(&mu)) {
            assert!((token.residual.unwrap() - (y - m) / sigma).abs() < 1e-9);
        }

        let whitened = tokens(
            &plan,
            subject,
            2,
            solver,
            false,
            ObservationInput::PopulationWhitened,
        )
        .unwrap();
        let x: Vec<[f64; 2]> = times.iter().map(|&t| [1.0, t]).collect();
        let mut v = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                for p in 0..2 {
                    for q in 0..2 {
                        v[i][j] += x[i][p] * omega[p][q] * x[j][q];
                    }
                }
                if i == j {
                    v[i][j] += sigma * sigma;
                }
            }
        }
        let mut l = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..=i {
                let mut sum = v[i][j];
                for k in 0..j {
                    sum -= l[i][k] * l[j][k];
                }
                l[i][j] = if i == j { sum.sqrt() } else { sum / l[j][j] };
            }
        }
        let mut expected = [0.0; 3];
        for i in 0..3 {
            let mut value = values[i] - mu[i];
            for j in 0..i {
                value -= l[i][j] * expected[j];
            }
            expected[i] = value / l[i][i];
        }
        for (token, want) in whitened.iter().zip(expected) {
            assert!(
                (token.residual.unwrap() - want).abs() < 1e-8,
                "{} against {want}",
                token.residual.unwrap()
            );
        }
        // The two differ: the whitening reads the prior through the records before each one.
        assert!((whitened[2].residual.unwrap() - standardized[2].residual.unwrap()).abs() > 0.1);
    }

    #[test]
    fn the_default_shape_is_the_articles_smaller_network() {
        let count = encoder(EncoderShape::default(), 0, 1).weights.len();
        assert!((30_000..36_000).contains(&count), "{count}");
    }
}

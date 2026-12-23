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
use mantra_engine::{simulate_subject_predictions, KeyedRng, PredictionRecordState};
use mantra_model::{ExecutableModelPlan, GenericOdeSolverPolicy};
use mantra_types::{math, MantraError, Result, SemanticId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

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
}

/// `subject`'s reported and censored records, and its doses where they are read, in time order.
/// Missing and excluded records are not tokens: they hold no value to read.
fn tokens(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    latent: usize,
    solver: GenericOdeSolverPolicy,
    reads_doses: bool,
) -> Result<Vec<Token>> {
    let refuse = |what: &str| {
        Err(MantraError::Unsupported(format!(
            "variational.amortization: subject {}: {what}",
            subject.subject.0
        )))
    };
    let mut found = Vec::new();
    for row in simulate_subject_predictions(plan, subject, &vec![0.0; latent], solver)? {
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
        found.push(Token {
            time: row.time,
            value,
            typical: row.prediction,
            endpoint: row.endpoint,
            dose: false,
            censored,
        });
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
        let all: Vec<Vec<Token>> =
            mantra_exec::try_map(mantra_exec::Axis::Subject, subjects, |s| {
                tokens(plan, s, latent, solver, reads_doses)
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
                    ObservationInput::TypicalRatio => 1.0,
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
        };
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

    /// Checks a declared encoder against the request and plan it is to be read under.
    pub(super) fn check(
        &self,
        request: &Amortization,
        family: PosteriorFamily,
        latent: usize,
        endpoints: usize,
        coordinates: usize,
    ) -> Result<()> {
        let expected: usize = self
            .blocks(&vec![0.0; self.family.parameters(self.latent)])
            .iter()
            .map(|b| b.rows * b.columns)
            .sum();
        let same = self.shape == request.encoder
            && self.family == family
            && self.latent == latent
            && self.observation_input == request.observation_input
            && self.reads_doses == request.reads_doses
            && self.covariates == request.covariates
            && self.scales.observation.len() == endpoints
            && self.scales.covariates.len() == self.covariates.len()
            && self.reference_coordinates.len() == coordinates
            && self.weights.len() == expected
            && self.weights.iter().all(|w| w.is_finite());
        if same {
            return Ok(());
        }
        Err(MantraError::Validation(
            "variational.amortization.start: the encoder's shape, posterior family, latent \
             dimension, declared inputs, endpoints or number of weights is not this request's and \
             plan's"
                .into(),
        ))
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
        let found = tokens(plan, subject, self.latent, solver, self.reads_doses)?;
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

    #[test]
    fn the_default_shape_is_the_articles_smaller_network() {
        let count = encoder(EncoderShape::default(), 0, 1).weights.len();
        assert!((30_000..36_000).contains(&count), "{count}");
    }
}

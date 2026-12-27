//! `mantra qsp posterior` (issue #450, `docs/qsp.md` "The posterior of a calibration"): draws from
//! `DeterministicMechanisticPosterior`, the calibrated parameters' posterior under
//! `DeterministicMechanisticLikelihood` across a protocol's calibration experiments and a declared
//! prior.
//!
//! The model has no random effect, so the state is the population coordinates alone. The sampler is
//! `mantra-fit`'s `nuts` on the same target code as a population model's
//! ([`sample_fixed_effects_posterior`]), at a latent dimension of zero; the law keeps a name of its
//! own, because its unit is the experiment and it is never the posterior of a population.
//!
//! An experiment that cannot be evaluated has no likelihood. The transition that met it is ended
//! and counted, and after warm-up it unqualifies the sample; a density over fewer experiments than
//! the protocol's is never formed.

use crate::compile::{compile, CompilationReport, Compiled};
use crate::equilibrium::EquilibriumCertificate;
use crate::fit::{equilibria_at, refuse_captured_failures, REDUCTION_UNIT};
use crate::measurements::QspMeasurements;
use crate::protocol::{QspProtocol, Split};
use crate::request::{
    Dependence, FailurePolicy, InputDigests, ObjectiveDeclaration, QspCalibrationRequest,
    CALIBRATION_REQUEST_SCHEMA,
};
use mantra_fit::deterministic_calibration::{
    DETERMINISTIC_MECHANISTIC_LIKELIHOOD_NAME, DETERMINISTIC_MECHANISTIC_POSTERIOR_NAME,
};
use mantra_fit::population_prior::PopulationPriorDocument;
use mantra_fit::posterior_sampling::{
    sample_fixed_effects_posterior, PosteriorSampleResult, PosteriorSamplingPolicy,
};
use mantra_model::held::HeldParameterRequest;
use mantra_model::{ModelPackage, RuntimePolicy};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const QSP_POSTERIOR_REQUEST_SCHEMA: &str = "mantra.qsp-posterior-request/v1alpha1";
pub const QSP_POSTERIOR_RESULT_SCHEMA: &str = "mantra.qsp-posterior-result/v1alpha1";

/// The posterior's formula, as the result states it.
pub const DETERMINISTIC_MECHANISTIC_POSTERIOR_FORMULA: &str =
    "p(theta | y) proportional to prior(theta) * exp(-L(theta)), L the sum over calibration \
     experiments e, their replicates and their scored records i of -log p(y_ei | h_ei(theta)) \
     under endpoint i's declared residual law; the model deterministic given theta";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct QspPosteriorRequest {
    /// Always [`QSP_POSTERIOR_REQUEST_SCHEMA`].
    pub schema_version: String,
    /// The SHA-256 of the exact input files the request was written for, checked when given.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digests: Option<InputDigests>,
    /// The parameters held at the package's values: not sampled, and given no prior.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held: Option<HeldParameterRequest>,
    pub dependence: Dependence,
    /// `refuse_trial`: a point at which an experiment fails has no density. The transition that
    /// met it is ended and counted, and the sample is unqualified by one after warm-up.
    pub failure_policy: FailurePolicy,
    /// The prior, a factor for every coordinate sampled (`docs/population-priors.md`).
    pub prior: PopulationPriorDocument,
    /// The sampling rules (`docs/posterior-sampling.md`); every field has a default. Only `nuts`
    /// samples this posterior.
    #[serde(default)]
    pub sampling: PosteriorSamplingPolicy,
}

impl QspPosteriorRequest {
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != QSP_POSTERIOR_REQUEST_SCHEMA {
            return Err(MantraError::Validation(format!(
                "unsupported QSP posterior request schema {} (expected \
                 {QSP_POSTERIOR_REQUEST_SCHEMA})",
                self.schema_version
            )));
        }
        self.prior.validate()
    }

    /// The calibration whose likelihood this posterior is under, as the compile path reads one.
    fn calibration(&self) -> QspCalibrationRequest {
        QspCalibrationRequest {
            schema_version: CALIBRATION_REQUEST_SCHEMA.into(),
            digests: self.digests.clone(),
            objective: ObjectiveDeclaration::DeterministicMechanisticLikelihood,
            held: self.held.clone(),
            dependence: self.dependence,
            failure_policy: self.failure_policy,
            optimizer: "nuts".into(),
            max_iterations: None,
            predicted_decrease_tolerance: None,
            trust_region_step: Default::default(),
            global_search: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct QspPosteriorResult {
    pub schema_version: String,
    pub header: PosteriorHeader,
    /// The compiled inputs; its `request` digest is this posterior request's.
    pub compilation: CompilationReport,
    /// The sample: summaries, chains, counts, qualification, and the draws or their artifact.
    pub sample: PosteriorSampleResult,
    /// Each equilibrated experiment's residual test at the coordinates' posterior medians: one
    /// point, not every draw.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub equilibria_at_posterior_median: Vec<EquilibriumCertificate>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PosteriorHeader {
    /// The law sampled: never the posterior of a population, never an ABC posterior.
    pub objective_name: String,
    pub formula: String,
    /// The likelihood the posterior is under.
    pub likelihood: String,
    pub reduction_unit: String,
    pub sampler: String,
    pub protocol: String,
}

/// Samples the posterior of `protocol`'s calibration under `request`.
pub fn run(
    package: &ModelPackage,
    protocol: &QspProtocol,
    measurements: &QspMeasurements,
    request: &QspPosteriorRequest,
    policy: &RuntimePolicy,
) -> Result<QspPosteriorResult> {
    refuse_captured_failures(policy)?;
    request.validate()?;
    let mut compiled = compile(
        package,
        protocol,
        Some(measurements),
        Some(&request.calibration()),
    )?;
    compiled.report.digests.request = Some(crate::compile::digest_of(request)?);
    let calibration = compiled.split(Split::Calibration);
    if calibration.subjects.is_empty() {
        return Err(MantraError::Validation(format!(
            "protocol {} has no calibration experiment with a measurement to condition on",
            protocol.id
        )));
    }
    let sample = sample_fixed_effects_posterior(
        DETERMINISTIC_MECHANISTIC_POSTERIOR_NAME,
        &compiled.plan,
        &calibration,
        policy,
        &request.prior,
        &request.sampling,
    )?;
    let medians: Vec<f64> = sample.coordinates.iter().map(|c| c.q50).collect();
    let at = mantra_fit::geometric_uncertainty::apply_coordinates_of(&compiled.plan, &medians)?;
    let equilibria_at_posterior_median = equilibria_at(&compiled, &at, protocol, policy)?;
    let Compiled { report, .. } = compiled;
    Ok(QspPosteriorResult {
        schema_version: QSP_POSTERIOR_RESULT_SCHEMA.into(),
        header: PosteriorHeader {
            objective_name: DETERMINISTIC_MECHANISTIC_POSTERIOR_NAME.into(),
            formula: DETERMINISTIC_MECHANISTIC_POSTERIOR_FORMULA.into(),
            likelihood: DETERMINISTIC_MECHANISTIC_LIKELIHOOD_NAME.into(),
            reduction_unit: REDUCTION_UNIT.into(),
            sampler: sample.optimizer.clone(),
            protocol: protocol.id.clone(),
        },
        compilation: report,
        sample,
        equilibria_at_posterior_median,
    })
}

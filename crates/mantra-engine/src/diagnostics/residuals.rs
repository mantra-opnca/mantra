//! The residuals of observed records: the vertical ones against the prediction at the prior mean and
//! at the conditional mode, the linearized joint one, and the generalized ones of the endpoint's
//! law.

use std::borrow::Cow;

use mantra_model::{ExecutableModelPlan, ResidualError};
use mantra_types::{math, Result, SemanticId, SubjectId};

use super::normal_scores::standard_normal_quantile;
use super::whitening::compute_cwres_vector;
use super::{ResidualRecord, UnavailableResidual};
use crate::observation_law::{ObservationLaw, Support};
use crate::observation_moments::ObservationVariance;
use crate::prior_whitening::PriorWhitening;
use crate::rng::KeyedRng;
use crate::{cholesky, normal_cdf, solve_cholesky, Prediction, PredictionRecordState};

/// Declared definitions of the generalized residuals (issue #67), carried in report provenance.
pub(super) const RESIDUAL_DEFINITIONS: &str = "wres/iwres = (y - E[Y]) / sqrt(Var[Y]) with Var[Y] the exact variance of the endpoint's law (enumerated for discrete laws, integrated for continuous ones), not the inverse Fisher weight; \
dev_res = sign(y - IPRED) sqrt(2 [ell(y | y) - ell(y | IPRED)]) with ell(y | y) the log-likelihood of the member of the family whose mean is y (the point mass at y on the edge of a discrete support) and every residual parameter held at its fitted value; \
geodesic_residual = sign(y - IPRED) sqrt(2 KL(p_y || p_IPRED)) with p_y that same mean-matched member; \
for a Gaussian error kind both equal (y - IPRED) / sd (a log-normal one on the log scale); \
discrete endpoints: pit = [F(y-), F(y)] given the EBEs, rpit = u ~ U(F(y-), F(y)) (keyed by subject and source row), rpit_normal = Phi^{-1}(u); \
npde on a discrete endpoint uses randomized ranks (u ~ U over the ties) on the raw simulated values, with no cross-record Gaussian decorrelation";

/// Residuals that could not be produced, keyed by endpoint and residual name.
#[derive(Clone, Default)]
pub(super) struct UnavailableNotes {
    entries: std::collections::BTreeMap<(usize, String), (String, usize)>,
}

impl UnavailableNotes {
    pub(super) fn note(&mut self, endpoint: usize, residual: &str, reason: String) {
        self.entries
            .entry((endpoint, residual.to_string()))
            .and_modify(|(_, count)| *count += 1)
            .or_insert((reason, 1));
    }

    /// Adds a later unit's notes: the first reason given for a residual stands, and the counts add.
    pub(super) fn append(&mut self, later: Self) {
        for (key, (reason, count)) in later.entries {
            self.entries
                .entry(key)
                .and_modify(|(_, total)| *total += count)
                .or_insert((reason, count));
        }
    }

    pub(super) fn into_report(self, model: &ExecutableModelPlan) -> Vec<UnavailableResidual> {
        self.entries
            .into_iter()
            .map(
                |((endpoint, residual), (reason, affected_records))| UnavailableResidual {
                    endpoint: endpoint_name(model, endpoint),
                    residual,
                    reason,
                    affected_records,
                },
            )
            .collect()
    }
}

/// An endpoint's id, which a report states only where the model has several.
pub(super) fn endpoint_name(model: &ExecutableModelPlan, endpoint: usize) -> Option<SemanticId> {
    (model.endpoint_count() > 1).then(|| model.endpoints[endpoint].id.clone())
}

/// Why a record at zero residual variance has no weighted residual (issue #312).
const ZERO_VARIANCE_NOTE: &str = "zero_residual_variance: the record's residual variance is zero \
at this prediction, so it has no weighted residual (issue #312)";

/// The variance of `Y | pred` for a record, from the one observation-moment reader
/// ([`crate::observation_moments::observation_moments`], issue #488). Library, mixed, lag and
/// user-defined likelihoods use the exact law's variance: the inverse Fisher weight is the variance
/// only where the prediction binds a location parameter (a gamma bound by its rate is not one). The
/// fallback is reported, not silent.
fn record_variance(
    residual: &ResidualError,
    pred: f64,
    record: &mantra_model::LikelihoodRecord<'_>,
    endpoint: usize,
    notes: &mut UnavailableNotes,
) -> f64 {
    match crate::observation_moments::observation_moments(residual, pred, record).variance {
        ObservationVariance::Exact(v) => v,
        ObservationVariance::Working { value, reason } => {
            notes.note(
                endpoint,
                "variance",
                format!("fell back to the inverse Fisher weight: {reason}"),
            );
            value
        }
    }
}

/// The generalized residuals of one observed record.
#[derive(Default)]
struct GeneralizedResiduals {
    dev_res: Option<f64>,
    geodesic: Option<f64>,
    pit: Option<(f64, f64, f64, f64)>,
}

#[allow(clippy::too_many_arguments)]
fn generalized_residuals(
    residual: &ResidualError,
    ipred_raw: f64,
    ipred: f64,
    y: f64,
    record: &mantra_model::LikelihoodRecord<'_>,
    endpoint: usize,
    keyed: (u64, &SubjectId, usize),
    notes: &mut UnavailableNotes,
) -> GeneralizedResiduals {
    let mut out = GeneralizedResiduals::default();
    let sign = if y >= ipred { 1.0 } else { -1.0 };
    match residual {
        ResidualError::Custom(custom) => {
            if matches!(
                custom.family,
                mantra_model::LikelihoodFamily::HiddenMarkovLikelihood
                    | mantra_model::LikelihoodFamily::HiddenMarkovMember
                    | mantra_model::LikelihoodFamily::GeometricDistance
            ) || custom.aggregate.is_some()
            {
                return out;
            }
            let law = ObservationLaw::at_record(residual, ipred_raw, record);
            match law.unit_deviance(y) {
                Ok(d) => out.dev_res = Some(sign * d.sqrt()),
                Err(reason) => notes.note(endpoint, "dev_res", reason),
            }
            match law.twice_kl(y) {
                Ok(d) => out.geodesic = Some(sign * d.sqrt()),
                Err(reason) => notes.note(endpoint, "geodesic_residual", reason),
            }
            let support = law.support();
            if let Err(reason) = &support {
                notes.note(endpoint, "pit", reason.clone());
            }
            if support == Ok(Support::Discrete) {
                match law.pit_interval(y) {
                    Ok((lower, upper)) => {
                        let mut rng = KeyedRng::new(
                            keyed.0,
                            None,
                            0,
                            &keyed.1 .0,
                            &format!("pit:{}", keyed.2),
                        );
                        let u = lower + rng.sample_uniform() * (upper - lower);
                        out.pit = Some((lower, upper, u, standard_normal_quantile(u)));
                    }
                    Err(reason) => notes.note(endpoint, "pit", reason),
                }
            }
        }
        ResidualError::LogNormal { sigma_log } => {
            if y > 0.0 && ipred > 0.0 && *sigma_log > 0.0 {
                let z = (math::ln(y) - math::ln(ipred)) / sigma_log;
                out.dev_res = Some(z);
                out.geodesic = Some(z);
            } else {
                notes.note(
                    endpoint,
                    "dev_res",
                    "log-normal residual needs y > 0 and IPRED > 0".into(),
                );
            }
        }
        gaussian => {
            let sd = gaussian.variance_for_record(ipred_raw, record).sqrt();
            if sd > 0.0 {
                let z = (y - ipred) / sd;
                out.dev_res = Some(z);
                out.geodesic = Some(z);
            }
        }
    }
    out
}

/// One record predicted twice: with the random effects at their prior mean, and at the conditional
/// mode, there with the prediction's derivative in the unit's latent vector.
pub(super) struct RecordPrediction<'a> {
    /// Whether the record's endpoint scores it by itself given the effects. One scored with its
    /// subject has no prediction to take a residual against, and its row holds its state alone.
    pub scored_alone: bool,
    /// `None` where the effects' prior has no mean to predict at.
    pub at_prior: Option<Prediction>,
    pub at_mode: Prediction,
    pub jacobian: Vec<f64>,
    pub residual_at_prior: Cow<'a, ResidualError>,
    pub residual_at_mode: Cow<'a, ResidualError>,
}

/// What the linearized residuals read of one subject's observed records, in record order.
#[derive(Default)]
pub(super) struct ObservedRecords {
    /// The place of each among the subject's predictions, and its endpoint's.
    pub indices: Vec<(usize, usize)>,
    pub values: Vec<f64>,
    pub source_rows: Vec<usize>,
    pub discrete: Vec<bool>,
    expected: Vec<f64>,
    jacobian: Vec<Vec<f64>>,
    variances: Vec<f64>,
}

impl ObservedRecords {
    pub(super) fn of(records: &[RecordPrediction<'_>], notes: &mut UnavailableNotes) -> Self {
        let mut observed = Self::default();
        for (index, row) in records.iter().enumerate() {
            let prediction = &row.at_mode;
            if !row.scored_alone || prediction.record_state != PredictionRecordState::Observed {
                continue;
            }
            let Some(y) = prediction.observation else {
                continue;
            };
            let raw = prediction.prediction;
            let residual = &*row.residual_at_mode;
            let record = prediction.likelihood_record();
            let slope = residual.expected_observation_derivative_for_record(raw, &record);
            observed.indices.push((index, prediction.endpoint));
            observed.values.push(y);
            observed.source_rows.push(prediction.source_row);
            observed
                .expected
                .push(residual.expected_observation_for_record(raw, &record));
            observed
                .jacobian
                .push(row.jacobian.iter().map(|&d| d * slope).collect());
            observed.variances.push(record_variance(
                residual,
                raw,
                &record,
                prediction.endpoint,
                notes,
            ));
            observed.discrete.push(
                matches!(residual, ResidualError::Custom(_))
                    && match ObservationLaw::at_record(residual, raw, &record).support() {
                        Ok(support) => support == Support::Discrete,
                        // An ambiguous support (issue #415) is named, never guessed.
                        Err(reason) => {
                            notes.note(prediction.endpoint, "npde", reason);
                            false
                        }
                    },
            );
        }
        observed
    }
}

/// The Gaussian prior of a unit's latent vector: a subject's effects, or a whole group's.
pub(super) struct LatentPriorLaw {
    pub covariance: Vec<Vec<f64>>,
    pub whitening: PriorWhitening,
}

/// The first-order law of a unit's observed records about its conditional mode, one entry per
/// member subject.
pub(super) struct LinearizedMember {
    /// `IPRED - J mode`, what CWRES is centred on (issue #439).
    conditional_prediction: Vec<f64>,
    cwres: std::result::Result<Vec<f64>, String>,
    leverages: Vec<f64>,
    /// `None` where the member has no observed record or the unit no effect.
    pub information_distance: Option<f64>,
}

impl LinearizedMember {
    /// The member of a unit whose effects have no Gaussian prior to linearize against.
    pub(super) fn unavailable(reason: &str) -> Self {
        Self {
            conditional_prediction: Vec::new(),
            cwres: Err(reason.into()),
            leverages: Vec::new(),
            information_distance: None,
        }
    }

    /// Drops what is read from the information of every record of the subject, for a subject some
    /// of whose records are not in `ObservedRecords`.
    pub(super) fn forget_information(&mut self) {
        self.leverages.clear();
        self.information_distance = None;
    }

    pub(super) fn mean_leverage(&self) -> Option<f64> {
        (!self.leverages.is_empty())
            .then(|| self.leverages.iter().sum::<f64>() / (self.leverages.len() as f64))
    }
}

/// `J^T Sigma^{-1} J` of `records` over the unit's latent vector.
fn add_information(records: &ObservedRecords, information: &mut [Vec<f64>]) {
    for (row, variance) in records.jacobian.iter().zip(&records.variances) {
        let precision = 1.0 / variance;
        for (cells, left) in information.iter_mut().zip(row) {
            for (cell, right) in cells.iter_mut().zip(row) {
                *cell += left * right * precision;
            }
        }
    }
}

/// Linearizes the unit whose members' observed records are `members`, at `mode`.
///
/// CWRES whitens every record of the unit together, in member and then record order: records of
/// two subjects of one group are correlated through the group's effects.
pub(super) fn linearize(
    members: &[ObservedRecords],
    mode: &[f64],
    prior: &LatentPriorLaw,
) -> Result<Vec<LinearizedMember>> {
    let q = mode.len();
    fn joined<T: Clone>(
        members: &[ObservedRecords],
        part: impl Fn(&ObservedRecords) -> &Vec<T>,
    ) -> Vec<T> {
        members
            .iter()
            .flat_map(|m| part(m).iter().cloned())
            .collect()
    }
    // A V that cannot be factored leaves the unit's records without a CWRES, counted and named in
    // `unavailable_residuals`.
    let cwres = compute_cwres_vector(
        &joined(members, |m| &m.values),
        &joined(members, |m| &m.expected),
        &joined(members, |m| &m.jacobian),
        mode,
        &prior.covariance,
        &joined(members, |m| &m.variances),
    )
    .map_err(|error| error.to_string());

    // Tangent leverage: h_jj = J_j (I + Omega^{-1})^{-1} J_j^T / v_j, taken in the basis
    // `eta = L z` where `Omega = L L^T` is the identity (issue #280): with `W = I + L^T I L` it is
    // `(L^T J_j)^T W^-1 (L^T J_j) / v_j`, and no `Omega^-1` is formed.
    let mut information = vec![vec![0.0; q]; q];
    for member in members {
        add_information(member, &mut information);
    }
    let mut whitened_precision = prior.whitening.curvature(&information);
    for (k, row) in whitened_precision.iter_mut().enumerate() {
        row[k] += 1.0;
    }
    let precision_lower = cholesky(&whitened_precision)?;

    let mut start = 0;
    members
        .iter()
        .map(|member| {
            let range = start..start + member.values.len();
            start = range.end;
            let mut own_information = vec![vec![0.0; q]; q];
            add_information(member, &mut own_information);
            let mut squared = 0.0;
            for k in 0..q {
                for l in 0..q {
                    squared += mode[k] * own_information[k][l] * mode[l];
                }
            }
            let leverages = member
                .jacobian
                .iter()
                .zip(&member.variances)
                .map(|(row, variance)| {
                    let tangent = prior.whitening.covector(row);
                    let h: f64 = tangent
                        .iter()
                        .zip(solve_cholesky(&precision_lower, &tangent)?)
                        .map(|(a, b)| a * b)
                        .sum();
                    Ok((h * (1.0 / variance)).clamp(0.0, 1.0))
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(LinearizedMember {
                conditional_prediction: member
                    .expected
                    .iter()
                    .zip(&member.jacobian)
                    .map(|(expected, row)| {
                        expected - row.iter().zip(mode).map(|(a, b)| a * b).sum::<f64>()
                    })
                    .collect(),
                cwres: cwres
                    .as_ref()
                    .map(|values| values[range].to_vec())
                    .map_err(Clone::clone),
                leverages,
                information_distance: (q > 0 && !member.values.is_empty())
                    .then(|| squared.max(0.0).sqrt()),
            })
        })
        .collect()
}

/// A subject's NPDE: one value per observed record, or none where NPDE was not asked for, and why
/// some have no value.
#[derive(Default)]
pub(super) struct SubjectNpde {
    pub values: Vec<Option<f64>>,
    pub unavailable: Option<String>,
}

/// A subject's rows of the report, and what the population's spreads read of them.
#[derive(Clone, Default)]
pub(super) struct SubjectResiduals {
    pub records: Vec<ResidualRecord>,
    /// `(endpoint, IWRES)`.
    pub iwres: Vec<(usize, f64)>,
    pub npde: Vec<f64>,
}

impl SubjectResiduals {
    pub(super) fn append(&mut self, later: Self) {
        self.records.extend(later.records);
        self.iwres.extend(later.iwres);
        self.npde.extend(later.npde);
    }

    /// The rows of the same records where the subject's class is not known: their data, and
    /// `npde`, which is taken over the classes and is given for `observed`.
    pub(super) fn without_class(
        &self,
        observed: &ObservedRecords,
        npde: SubjectNpde,
    ) -> (Self, Option<String>) {
        let mut out = Self {
            records: self
                .records
                .iter()
                .map(ResidualRecord::data_alone)
                .collect(),
            ..Default::default()
        };
        for (&(index, _), value) in observed.indices.iter().zip(npde.values) {
            let row = &mut out.records[index];
            row.npde = value;
            row.pde = value.map(normal_cdf);
            out.npde.extend(value);
        }
        (out, npde.unavailable)
    }
}

impl ResidualRecord {
    /// A record's row with its data and no prediction or residual.
    pub(super) fn of_data(model: &ExecutableModelPlan, prediction: &Prediction) -> Self {
        let censored = prediction.record_state == PredictionRecordState::Censored;
        Self {
            subject: prediction.subject.clone(),
            time: prediction.time,
            source_row: prediction.source_row,
            endpoint: endpoint_name(model, prediction.endpoint),
            record_state: prediction.record_state,
            observation: prediction.observation,
            pred: None,
            ipred: None,
            res: None,
            ires: None,
            wres: None,
            iwres: None,
            cwres: None,
            cpred: None,
            lloq: censored.then_some(prediction.lloq).flatten(),
            uloq: censored.then_some(prediction.uloq).flatten(),
            pde: None,
            npde: None,
            geometric_leverage: None,
            geodesic_residual: None,
            dev_res: None,
            pit_lower: None,
            pit_upper: None,
            rpit: None,
            rpit_normal: None,
        }
    }

    /// The row's data without its predictions and residuals.
    fn data_alone(&self) -> Self {
        Self {
            subject: self.subject.clone(),
            time: self.time,
            source_row: self.source_row,
            endpoint: self.endpoint.clone(),
            record_state: self.record_state,
            observation: self.observation,
            lloq: self.lloq,
            uloq: self.uloq,
            pred: None,
            ipred: None,
            res: None,
            ires: None,
            wres: None,
            iwres: None,
            cwres: None,
            cpred: None,
            pde: None,
            npde: None,
            geometric_leverage: None,
            geodesic_residual: None,
            dev_res: None,
            pit_lower: None,
            pit_upper: None,
            rpit: None,
            rpit_normal: None,
        }
    }
}

/// Writes one row per record of `subject`, with every residual its state and law define.
pub(super) fn residual_records(
    model: &ExecutableModelPlan,
    subject: &SubjectId,
    records: &[RecordPrediction<'_>],
    linearized: &LinearizedMember,
    npde: &SubjectNpde,
    seed: u64,
    notes: &mut UnavailableNotes,
) -> Result<SubjectResiduals> {
    let mut out = SubjectResiduals::default();
    let mut observed = 0;
    for row in records {
        let prediction = &row.at_mode;
        let endpoint = prediction.endpoint;
        let mut record = ResidualRecord::of_data(model, prediction);
        if !row.scored_alone {
            out.records.push(record);
            continue;
        }
        let mode_record = prediction.likelihood_record();
        let ipred = row
            .residual_at_mode
            .expected_observation_for_record(prediction.prediction, &mode_record);
        record.ipred = Some(ipred);
        // PRED with the record's standard deviation there.
        let at_prior = row.at_prior.as_ref().map(|at_prior| {
            let prior_record = at_prior.likelihood_record();
            let pred = row
                .residual_at_prior
                .expected_observation_for_record(at_prior.prediction, &prior_record);
            (at_prior, prior_record, pred)
        });
        record.pred = at_prior.as_ref().map(|&(.., pred)| pred);
        let observation = prediction
            .observation
            .filter(|_| prediction.record_state == PredictionRecordState::Observed);
        if let Some(y) = observation {
            let place = observed;
            observed += 1;
            record.ires = Some(y - ipred);
            record.cpred = linearized.conditional_prediction.get(place).copied();
            match &at_prior {
                Some((at_prior, prior_record, pred)) => {
                    record.res = Some(y - pred);
                    let sd = record_variance(
                        &row.residual_at_prior,
                        at_prior.prediction,
                        prior_record,
                        endpoint,
                        notes,
                    )
                    .sqrt();
                    // A record at zero residual variance has no weighted residual (issue #312); it
                    // is reported unavailable by name, never scored as zero.
                    if sd != 0.0 {
                        record.wres = Some((y - pred) / sd);
                    } else {
                        notes.note(endpoint, "wres", ZERO_VARIANCE_NOTE.to_string());
                    }
                }
                None => {
                    if let Err(reason) = &linearized.cwres {
                        for residual in ["pred", "res", "wres", "cpred", "geometric_leverage"] {
                            notes.note(endpoint, residual, reason.clone());
                        }
                    }
                }
            }
            let sd_at_mode = record_variance(
                &row.residual_at_mode,
                prediction.prediction,
                &mode_record,
                endpoint,
                notes,
            )
            .sqrt();
            if sd_at_mode != 0.0 {
                let iwres = (y - ipred) / sd_at_mode;
                record.iwres = Some(iwres);
                out.iwres.push((endpoint, iwres));
            } else {
                notes.note(endpoint, "iwres", ZERO_VARIANCE_NOTE.to_string());
            }
            match &linearized.cwres {
                Ok(values) => record.cwres = values.get(place).copied(),
                Err(reason) => notes.note(endpoint, "cwres", reason.clone()),
            }
            record.npde = npde.values.get(place).copied().flatten();
            record.pde = record.npde.map(normal_cdf);
            match (record.npde, &npde.unavailable) {
                (Some(value), _) => out.npde.push(value),
                (None, Some(reason)) => notes.note(endpoint, "npde", reason.clone()),
                (None, None) => {}
            }
            record.geometric_leverage = linearized.leverages.get(place).copied();
            let general = generalized_residuals(
                &row.residual_at_mode,
                prediction.prediction,
                ipred,
                y,
                &mode_record,
                endpoint,
                (seed, subject, prediction.source_row),
                notes,
            );
            record.geodesic_residual = general.geodesic;
            record.dev_res = general.dev_res;
            if let Some((lower, upper, rpit, normal)) = general.pit {
                record.pit_lower = Some(lower);
                record.pit_upper = Some(upper);
                record.rpit = Some(rpit);
                record.rpit_normal = Some(normal);
            }
        }
        out.records.push(record);
    }
    Ok(out)
}

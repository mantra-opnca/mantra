//! The mesh refinement check of a spatial field (issue #22, PDE slice 1;
//! `docs/differential-pde.md`).
//!
//! A spatial field's mesh is part of the law its package states, so its spatial error is part of
//! every prediction: at 64 cells it can dwarf the solver's time tolerance. This check measures it.
//! It solves the package's typical subject (every random effect zero, the package's own values)
//! at the declared cell count `N` and at `2N` and `4N`, and reports for each record a Richardson
//! bound on the error of the declared mesh,
//!
//! ```text
//! bound = |u_N - u_4N| * 16 / 15,
//! ```
//!
//! the error a second-order scheme leaves at `N` when `u_4N` carries a sixteenth of it, set against
//! the record's residual standard deviation at `u_N`. It reports the observed order
//! `log2(|u_N - u_2N| / |u_2N - u_4N|)` beside it: a point value's error oscillates under doubling,
//! so the bound uses the widest pair, never two neighbours. A record is within the declared
//! tolerance when `bound <= sd_fraction * sd`.
//!
//! The check is an analysis: it never changes the package, and its result says nothing about any
//! other parameter value.

use std::collections::BTreeMap;

use mantra_data::SubjectEvents;
use mantra_model::spatial_fields::MAX_CELLS;
use mantra_model::{ExecutableModelPlan, GenericOdeSolverPolicy, ResidualError};
use mantra_types::{math, MantraError, Result};
use serde::{Deserialize, Serialize};

/// The schema of a [`RefinementReport`].
pub const SPATIAL_REFINEMENT_SCHEMA: &str = "mantra.spatial-refinement/v1alpha1";

/// One record's refinement.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RefinementRecord {
    pub subject: String,
    pub source_row: usize,
    pub endpoint: String,
    pub time: f64,
    /// The sensor code the record selects (`None` for a table with one sensor and no selector).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sensor_code: Option<f64>,
    /// The prediction at `N`, `2N` and `4N` cells.
    pub predictions: [f64; 3],
    /// `|u_N - u_4N| * 16 / 15`.
    pub bound: f64,
    /// `log2(|u_N - u_2N| / |u_2N - u_4N|)`; `None` when either difference is zero.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed_order: Option<f64>,
    /// The residual standard deviation at `u_N`.
    pub residual_sd: f64,
    /// `bound / residual_sd`.
    pub ratio: f64,
    pub within: bool,
}

/// The refinement check's report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RefinementReport {
    pub schema_version: String,
    pub field: String,
    /// `N`, `2N` and `4N`.
    pub cells: [usize; 3],
    pub sd_fraction: f64,
    /// The largest `bound / residual_sd` over the records.
    pub max_ratio: f64,
    /// True when every record is within `sd_fraction` of its residual standard deviation.
    pub within: bool,
    pub records: Vec<RefinementRecord>,
}

fn gaussian_sd(residual: &ResidualError, prediction: f64, endpoint: &str) -> Result<f64> {
    match residual {
        ResidualError::Additive { .. }
        | ResidualError::Proportional { .. }
        | ResidualError::Combined { .. }
        | ResidualError::Power { .. }
        | ResidualError::CombinedSd { .. } => Ok(residual.variance(prediction, None).sqrt()),
        ResidualError::LogNormal { .. } | ResidualError::Custom(_) => {
            Err(MantraError::Unsupported(format!(
                "the refinement check sets its bound against a Gaussian residual standard \
deviation on the prediction's scale; endpoint `{endpoint}`'s residual law has none (issue #22)"
            )))
        }
    }
}

/// Predictions keyed by `(subject, source_row, endpoint)`.
fn predictions(
    plan: &ExecutableModelPlan,
    subjects: &[SubjectEvents],
    policy: GenericOdeSolverPolicy,
) -> Result<BTreeMap<(usize, usize, usize), f64>> {
    let eta = vec![0.0; plan.eta_dimension()];
    let mut out = BTreeMap::new();
    for (index, subject) in subjects.iter().enumerate() {
        for prediction in crate::simulate_subject(plan, subject, &eta, policy)? {
            out.insert(
                (index, prediction.source_row, prediction.endpoint),
                prediction.prediction,
            );
        }
    }
    Ok(out)
}

/// Runs the refinement check of `plan`'s spatial field over `subjects` (see the module
/// documentation), with `policy` for every solve.
pub fn spatial_refinement_check(
    plan: &ExecutableModelPlan,
    subjects: &[SubjectEvents],
    policy: GenericOdeSolverPolicy,
    sd_fraction: f64,
) -> Result<RefinementReport> {
    if !(sd_fraction.is_finite() && sd_fraction > 0.0) {
        return Err(MantraError::Validation(format!(
            "the refinement check's residual-SD fraction must be positive, not {sd_fraction}"
        )));
    }
    let [field] = plan.model.spatial_fields.as_slice() else {
        return Err(MantraError::Validation(
            "the refinement check needs a model with one spatial field (issue #22)".into(),
        ));
    };
    let cells = field.cells()?;
    if 4 * cells > MAX_CELLS {
        return Err(MantraError::Unsupported(format!(
            "spatial field `{}` declares {cells} cells, so the refinement check would solve {} \
cells, above the {MAX_CELLS} a field may have (issue #22)",
            field.id.0,
            4 * cells
        )));
    }
    let meshes = [cells, 2 * cells, 4 * cells];
    let mut solved = Vec::with_capacity(3);
    for (k, &count) in meshes.iter().enumerate() {
        if k == 0 {
            solved.push(predictions(plan, subjects, policy)?);
            continue;
        }
        let mut model = plan.model.clone();
        model.spatial_fields[0] = field.with_cells(count);
        let refined = model.compile()?;
        solved.push(predictions(&refined, subjects, policy)?);
    }
    let mut records = Vec::new();
    for (&(subject, source_row, endpoint), &coarse) in &solved[0] {
        let read = |k: usize| -> Result<f64> {
            solved[k]
                .get(&(subject, source_row, endpoint))
                .copied()
                .ok_or_else(|| {
                    MantraError::Validation(format!(
                        "the record at source row {source_row} has no prediction at {} cells",
                        meshes[k]
                    ))
                })
        };
        let (middle, fine) = (read(1)?, read(2)?);
        let endpoint_id = plan.endpoints[endpoint].id.0.clone();
        let residual_sd = gaussian_sd(plan.endpoint_residual(endpoint), coarse, &endpoint_id)?;
        let bound = (coarse - fine).abs() * 16.0 / 15.0;
        let (near, far) = ((coarse - middle).abs(), (middle - fine).abs());
        let observed_order = (near > 0.0 && far > 0.0).then(|| math::log2(near / far));
        let ratio = bound / residual_sd;
        let events = &subjects[subject];
        let sensor_code = plan
            .spatial_field_of_endpoint(endpoint)
            .and_then(|compiled| compiled.selector.as_ref())
            .and_then(|selector| {
                events
                    .events
                    .iter()
                    .find(|record| record.source_row == source_row)
                    .and_then(|record| record.record_values.get(&selector.0))
                    .and_then(mantra_data::RecordValue::number)
            });
        records.push(RefinementRecord {
            subject: events.subject.0.clone(),
            source_row,
            endpoint: endpoint_id,
            time: events
                .events
                .iter()
                .find(|record| record.source_row == source_row)
                .map_or(f64::NAN, |record| record.time),
            sensor_code,
            predictions: [coarse, middle, fine],
            bound,
            observed_order,
            residual_sd,
            ratio,
            within: ratio <= sd_fraction,
        });
    }
    let max_ratio = records.iter().map(|r| r.ratio).fold(0.0, f64::max);
    Ok(RefinementReport {
        schema_version: SPATIAL_REFINEMENT_SCHEMA.into(),
        field: field.id.0.clone(),
        cells: meshes,
        sd_fraction,
        max_ratio,
        within: records.iter().all(|r| r.within),
        records,
    })
}

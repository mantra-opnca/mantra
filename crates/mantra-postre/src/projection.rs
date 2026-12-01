//! Projection, search and selection (`docs/postre.md` section 7).
//!
//! Each reference draw's subject locations `z_R,i` are projected onto a reduced structure `S` by
//! the local surface-curvature loss `L(S) = 1/2 sum_i (z_S,i - z_R,i)' W_i (z_S,i - z_R,i)`, `W_i`
//! the full surface Hessian at `z_R,i` with every eigenvalue floored at a declared fraction of the
//! subject's largest (each floored eigenvalue counted), minimized over whole groups by weighted
//! least squares. The bank holds likelihoods of observed outcomes, so this is not an exact
//! predictive KL projection, and it is not called one; projecting the point summary alone is
//! `point_projection` and cannot satisfy a rule stated over draws.
//!
//! Adequacy is checked apart: a subject-fold held-out recycled score (each held-out subject's
//! surface at its own mapped location under the structure fitted on the training subjects, with
//! the surfaces' width and ridge tuned on the training subjects only), and the largest change of
//! any subject's location from the reference's, against declared tolerances.

use std::collections::BTreeSet;

use mantra_model::{cholesky, eigen::symmetric_eigen};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::candidates::{Dictionary, Structure};
use crate::objective::Recycled;
use crate::reference::Reference;
use crate::surface::Surfaces;

/// The projection and selection section of a PostRe request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SelectionRequest {
    /// Eigenvalues of `W_i` below this fraction of the subject's largest are floored to it.
    #[serde(default = "default_floor")]
    pub curvature_floor: f64,
    /// Search exhaustively up to this many structures; a grouped beam beyond.
    #[serde(default = "default_exhaustive")]
    pub exhaustive_limit: usize,
    #[serde(default = "default_beam")]
    pub beam_width: usize,
    /// A structure is adequate where its projection loss `L(S)`, in nats of the negative
    /// log-likelihood (the curvature is the surfaces'), is at most `loss_tolerance` in at least
    /// `probability` of the draws. An absolute loss, never one relative to the base structure's:
    /// a relative loss is scale free and cannot tell a reference of noise from one of signal.
    pub loss_tolerance: f64,
    pub probability: f64,
    /// How the tolerance grows with what a structure drops (Gate 1, issue #318).
    #[serde(default)]
    pub tolerance_rule: ToleranceRule,
    /// Subject folds for the held-out recycled score.
    #[serde(default = "default_folds")]
    pub folds: usize,
    pub fold_seed: u64,
    /// The held-out score's margin: a structure is predictively adequate where its held-out score
    /// is within `max(se_d, cv_tolerance)` nats of the reference's, `se_d` the standard error of
    /// their paired, subject-by-subject difference.
    pub cv_tolerance: f64,
    /// The prior scale of the coefficients a fold fit gives each structure. The reference is
    /// refitted in each fold under its own prior instead (`SelectionInputs::reference_fold_scale`).
    pub fold_prior_scale: f64,
    /// The largest change of any subject's location from the reference's, per axis (chart
    /// units); none where empty.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub effect_tolerance: Vec<f64>,
    /// Covariates whose design columns correlate at least this much (absolute) are reported as a
    /// near-equivalence set.
    #[serde(default = "default_correlation")]
    pub equivalence_correlation: f64,
    /// Project onto the reference only where it predicts better than the base structure: its
    /// held-out score below the base's by more than `max(se_d, cv_tolerance)`, `se_d` their paired
    /// difference's standard error. Where it does not, the base structure is selected (issue
    /// #318: on PMX-CovEval's null scenario a reference that predicted 18 nats worse than the base
    /// still failed the base by projection, and selection followed its noise).
    #[serde(default = "default_reference_gate")]
    pub reference_gate: bool,
}

/// The projection tolerance of a structure.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ToleranceRule {
    /// `loss_tolerance` nats for every structure.
    #[default]
    Absolute,
    /// `loss_tolerance + 1/2 chi-square_d(quantile)` nats, `d` the coefficients the structure
    /// drops from the full reference: a draw of an unshrunk reference costs about
    /// `1/2 chi-square_1` nats per null coefficient dropped, whatever the data's information,
    /// and this rule allows for it. Declared for the Gaussian reference (arm G); a shrinking
    /// reference (arm H) needs none.
    ChiSquareScaled { quantile: f64 },
}

impl ToleranceRule {
    /// The tolerance of a structure dropping `dropped` coefficients.
    pub fn tolerance(&self, base: f64, dropped: usize) -> Result<f64> {
        Ok(match self {
            Self::Absolute => base,
            Self::ChiSquareScaled { quantile } => {
                if dropped == 0 {
                    base
                } else {
                    base + 0.5 * mantra_model::chi_square::quantile(*quantile, dropped)?
                }
            }
        })
    }
}

fn default_floor() -> f64 {
    1e-6
}
fn default_exhaustive() -> usize {
    256
}
fn default_beam() -> usize {
    8
}
fn default_folds() -> usize {
    5
}
fn default_correlation() -> f64 {
    0.9
}

fn default_reference_gate() -> bool {
    true
}

impl SelectionRequest {
    pub fn validate(&self) -> Result<()> {
        let bad = |m: &str| Err(MantraError::Validation(m.into()));
        if !(self.curvature_floor > 0.0 && self.curvature_floor < 1.0) {
            return bad("the curvature floor is a fraction in (0, 1)");
        }
        if !(self.loss_tolerance.is_finite() && self.loss_tolerance > 0.0) {
            return bad("the loss tolerance is a positive number of nats");
        }
        if let ToleranceRule::ChiSquareScaled { quantile } = self.tolerance_rule {
            if !(quantile > 0.0 && quantile < 1.0) {
                return bad("a chi-square-scaled tolerance's quantile is in (0, 1)");
            }
        }
        if !(self.probability > 0.0 && self.probability <= 1.0) {
            return bad("the probability is in (0, 1]");
        }
        if self.folds < 2 || self.beam_width == 0 || self.exhaustive_limit == 0 {
            return bad("at least two folds, a beam of one and an exhaustive limit of one");
        }
        if !(self.cv_tolerance >= 0.0 && self.fold_prior_scale > 0.0) {
            return bad("the held-out tolerance is nonnegative and the fold prior scale positive");
        }
        Ok(())
    }
}

/// `W_i` at `z`, made positive semidefinite: `(matrix, eigenvalues floored)`.
fn curvature(
    surfaces: &Surfaces,
    i: usize,
    z: &[f64],
    floor: f64,
) -> Option<(Vec<Vec<f64>>, usize)> {
    let jet = surfaces.jet(i, z)?;
    let system = symmetric_eigen(&jet.hessian).ok()?;
    let largest = system.values.iter().copied().fold(0.0_f64, f64::max);
    let level = if largest > 0.0 {
        floor * largest
    } else {
        floor
    };
    let mut floored = 0;
    let values: Vec<f64> = system
        .values
        .iter()
        .map(|v| {
            if *v < level {
                floored += 1;
                level
            } else {
                *v
            }
        })
        .collect();
    let d = values.len();
    let matrix = (0..d)
        .map(|a| {
            (0..d)
                .map(|b| {
                    (0..d)
                        .map(|k| system.vectors[k][a] * values[k] * system.vectors[k][b])
                        .sum()
                })
                .collect()
        })
        .collect();
    Some((matrix, floored))
}

/// One draw's subject displacements `d_i = z_R,i - z_0` and curvatures, one row per subject or,
/// for a subject averaged over nodes, one per node with the node's posterior weight at the draw
/// (the loss is then the subject's expected loss over its nodes).
struct DrawGeometry {
    /// `(subject, node, weight)` per row.
    rows: Vec<(usize, Option<usize>, f64)>,
    displacement: Vec<Vec<f64>>,
    curvature: Vec<Vec<Vec<f64>>>,
    floored: usize,
    base_loss: f64,
}

fn draw_geometry(
    dictionary: &Dictionary,
    surfaces: &Surfaces,
    anchor: &[f64],
    full: &Structure,
    beta: &[f64],
    floor: f64,
) -> Option<DrawGeometry> {
    let columns = dictionary.columns(full);
    let mut rows = Vec::new();
    let mut displacement = Vec::new();
    let mut curvatures = Vec::new();
    let mut floored = 0;
    let mut base_loss = 0.0;
    for i in 0..surfaces.len() {
        let locations = dictionary.locations(anchor, &columns, beta, i);
        let posterior: Vec<f64> = if locations.len() == 1 {
            vec![1.0]
        } else {
            let weights: Vec<f64> = locations.iter().map(|l| l.0).collect();
            let values: Vec<f64> = locations
                .iter()
                .map(|(_, _, z)| surfaces.value(i, z))
                .collect::<Option<Vec<f64>>>()?;
            crate::missing::marginal_value(&weights, &values).1
        };
        for ((_, node, z), pi) in locations.into_iter().zip(posterior) {
            let (w, count) = curvature(surfaces, i, &z, floor)?;
            floored += count;
            let d: Vec<f64> = z.iter().zip(anchor).map(|(a, b)| a - b).collect();
            if node.is_some() {
                base_loss += pi * 0.5 * quadratic(&w, &d);
            } else {
                base_loss += 0.5 * quadratic(&w, &d);
            }
            rows.push((i, node, pi));
            displacement.push(d);
            curvatures.push(w);
        }
    }
    Some(DrawGeometry {
        rows,
        displacement,
        curvature: curvatures,
        floored,
        base_loss,
    })
}

fn quadratic(w: &[Vec<f64>], d: &[f64]) -> f64 {
    (0..d.len())
        .map(|a| (0..d.len()).map(|b| d[a] * w[a][b] * d[b]).sum::<f64>())
        .sum()
}

/// The projection of one draw onto `structure`: `(coefficients, loss)`, `None` where the normal
/// equations are singular.
fn project(
    dictionary: &Dictionary,
    geometry: &DrawGeometry,
    structure: &Structure,
) -> Option<(Vec<f64>, f64)> {
    let columns = dictionary.columns(structure);
    let p = columns.len();
    if p == 0 {
        return Some((Vec::new(), geometry.base_loss));
    }
    let mut normal = vec![vec![0.0; p]; p];
    let mut rhs = vec![0.0; p];
    for (&(i, node, pi), (d, w)) in geometry
        .rows
        .iter()
        .zip(geometry.displacement.iter().zip(&geometry.curvature))
    {
        let design: Vec<f64> = columns
            .iter()
            .map(|c| dictionary.value(c, i, node))
            .collect();
        // A node row carries its posterior weight; a whole subject's row is unweighted (the
        // arithmetic of a bank with no missing value is unchanged).
        let scale = if node.is_some() { pi } else { 1.0 };
        for a in 0..p {
            let (axis_a, xa) = (columns[a].axis, design[a]);
            let r = xa * (0..d.len()).map(|e| w[axis_a][e] * d[e]).sum::<f64>();
            rhs[a] += if node.is_some() { scale * r } else { r };
            for b in 0..p {
                let n = xa * w[axis_a][columns[b].axis] * design[b];
                normal[a][b] += if node.is_some() { scale * n } else { n };
            }
        }
    }
    let lower = cholesky(&normal).ok()?;
    let beta = mantra_engine::solve_cholesky(&lower, &rhs).ok()?;
    let mut loss = 0.0;
    for (&(i, node, pi), (d, w)) in geometry
        .rows
        .iter()
        .zip(geometry.displacement.iter().zip(&geometry.curvature))
    {
        let mut residual = d.iter().map(|v| -v).collect::<Vec<f64>>();
        for (c, b) in columns.iter().zip(&beta) {
            residual[c.axis] += b * dictionary.value(c, i, node);
        }
        if node.is_some() {
            loss += pi * 0.5 * quadratic(w, &residual);
        } else {
            loss += 0.5 * quadratic(w, &residual);
        }
    }
    Some((beta, loss))
}

/// One structure's projection over the draws and its adequacy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StructureRecord {
    pub structure: Vec<usize>,
    pub label: String,
    pub coefficients: usize,
    /// How the search reached it: `exhaustive`, `beam`, `base`, `full`.
    pub visited_by: String,
    /// Mean relative projection loss `L(S) / L(base)` over the draws it could be projected for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_relative_loss: Option<f64>,
    /// Mean projection loss `L(S)` over the draws, in nats.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_loss: Option<f64>,
    /// The fraction of every draw whose loss is within the tolerance (a draw it could not be
    /// projected for counts against it).
    pub probability_within_tolerance: f64,
    pub failed_draws: usize,
    /// The structure's tolerance under the declared rule, in nats.
    pub loss_tolerance: f64,
    /// The point summary's projection (`point_projection`) coefficients and relative loss.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub point_coefficients: Vec<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub point_relative_loss: Option<f64>,
    /// The held-out recycled score: the held-out subjects' summed surface values, in nats.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held_out_score: Option<f64>,
    /// The standard error of the score itself, `sqrt(n) * sd` over the subjects: mostly how much
    /// subjects differ from each other, so never the yardstick for comparing two structures.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held_out_se: Option<f64>,
    /// The standard error of the paired difference from the best predictive structure's score,
    /// subject by subject (`sqrt(n) * sd(d_i)`): the margin a tie is judged by.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held_out_difference_se: Option<f64>,
    /// Each subject's held-out score, in subject order (not serialized).
    #[serde(skip)]
    pub held_out_by_subject: Vec<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub held_out_failures: Vec<String>,
    /// The largest change of a subject's location from the reference's point, per axis.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub effect_change: Vec<f64>,
    pub adequate: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub inadequate_because: Vec<String>,
}

/// What a selection reports.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Selection {
    pub method: String,
    pub search: String,
    pub structures: Vec<StructureRecord>,
    /// The smallest adequate structure (fewest coefficients, then lowest mean loss); none when no
    /// structure is adequate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_predictive: Option<usize>,
    pub full_reference: usize,
    /// The selection's ties: the other adequate structures with as many coefficients as the
    /// selected one.
    pub near_equivalent: Vec<usize>,
    /// The reference's held-out score, the yardstick of predictive adequacy.
    #[serde(default)]
    pub reference_held_out: ReferenceHeldOut,
    /// Whether the reference predicts better than the base structure, which projection onto it
    /// presumes; absent where the request declares no gate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_gate: Option<ReferenceGate>,
    /// Groups whose design columns correlate at or above the declared threshold.
    pub near_equivalence_sets: Vec<Vec<String>>,
    pub floored_eigenvalues: usize,
    /// Data-derived term choices (a reference from the median, quantile knots) are made on every
    /// subject, outside the folds; named here.
    pub fold_leakage: Vec<String>,
    pub note: String,
}

/// The reference gate: the base structure's held-out score against the fold-refitted
/// reference's, by their paired difference.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReferenceGate {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_score: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_score: Option<f64>,
    /// `max(se_d, cv_tolerance)`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub margin: Option<f64>,
    /// The reference's held-out score is below the base's by more than the margin. Where it is
    /// not (or a score is missing), the base structure is selected.
    pub passed: bool,
}

/// The reference refitted on each fold's training subjects (the full structure under the
/// reference's own Gaussian prior scale), scored on the held-out subjects.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReferenceHeldOut {
    pub prior_scale: f64,
    #[serde(default)]
    pub starts: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub score: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub se: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failures: Vec<String>,
}

fn levels(dictionary: &Dictionary) -> Vec<usize> {
    dictionary
        .groups
        .iter()
        .map(|g| g.forms.len() + 1)
        .collect()
}

fn count(dictionary: &Dictionary) -> usize {
    levels(dictionary).iter().product()
}

fn all_structures(dictionary: &Dictionary) -> Vec<Structure> {
    let levels = levels(dictionary);
    let mut out = Vec::new();
    let mut current = vec![0; levels.len()];
    loop {
        if dictionary.admissible(&current) {
            out.push(current.clone());
        }
        let mut k = 0;
        loop {
            if k == levels.len() {
                return out;
            }
            current[k] += 1;
            if current[k] < levels[k] {
                break;
            }
            current[k] = 0;
            k += 1;
        }
    }
}

/// Inputs every projection reads.
pub struct SelectionInputs<'a> {
    pub dictionary: &'a Dictionary,
    pub surfaces: &'a Surfaces,
    pub anchor: &'a [f64],
    pub reference: &'a Reference,
    /// Per fold, the surfaces tuned on that fold's training subjects.
    pub fold_surfaces: &'a [Surfaces],
    pub folds: &'a [Vec<usize>],
    pub support: &'a crate::surface::Support,
    pub fold_supports: &'a [crate::surface::Support],
    pub order: mantra_types::ReductionOrder,
    pub threads: Option<usize>,
    pub fold_leakage: Vec<String>,
    /// The prior scale and keyed extra starts the reference is refitted with in each fold: a
    /// Gaussian reference's own, the selection's `fold_prior_scale` and no extra start for a
    /// horseshoe one.
    pub reference_fold_scale: f64,
    pub reference_fold_starts: usize,
}

fn held_out(
    inputs: &SelectionInputs<'_>,
    structure: &Structure,
    request: &SelectionRequest,
    scale: f64,
    starts: usize,
) -> (Option<f64>, Option<f64>, Vec<f64>, Vec<String>) {
    use crate::reference::{fit_reference, ReferenceArm, ReferenceRequest};
    let mut per_subject = Vec::new();
    let mut by_subject = vec![f64::NAN; inputs.surfaces.len()];
    let mut failures = Vec::new();
    let n = inputs.surfaces.len();
    for (fold, held) in inputs.folds.iter().enumerate() {
        let surfaces = &inputs.fold_surfaces[fold];
        let support = &inputs.fold_supports[fold];
        let training: Vec<usize> = (0..n).filter(|i| !held.contains(i)).collect();
        let columns = inputs.dictionary.columns(structure);
        let beta = if columns.is_empty() {
            Vec::new()
        } else {
            let recycled = Recycled::new(
                inputs.dictionary,
                surfaces,
                support,
                inputs.anchor,
                structure,
                inputs.order,
            )
            .over(training);
            let fit = fit_reference(
                &recycled,
                vec![String::new(); columns.len()],
                &ReferenceRequest {
                    arm: ReferenceArm::GaussianMap {
                        scale,
                        starts,
                        max_iterations: 200,
                    },
                    seed: request.fold_seed,
                    draws: 0,
                    coefficient_scale: inputs.reference.coefficient_scale,
                },
                Some(1),
            );
            match fit {
                Ok(fit) if fit.point_kind == "best_mode" => fit.point,
                Ok(fit) => {
                    let reasons: Vec<String> = fit
                        .starts
                        .iter()
                        .map(|start| match &start.failure {
                            Some(failure) => failure.clone(),
                            None => format!("{} after {}", start.reason, start.iterations),
                        })
                        .collect();
                    failures.push(format!(
                        "fold {fold}: the structure's fit did not converge ({})",
                        reasons.join("; ")
                    ));
                    continue;
                }
                Err(error) => {
                    failures.push(format!("fold {fold}: {error}"));
                    continue;
                }
            }
        };
        for &i in held {
            match held_out_value(
                inputs.dictionary,
                surfaces,
                support,
                inputs.anchor,
                &columns,
                &beta,
                i,
            ) {
                Some(value) => {
                    per_subject.push(value);
                    by_subject[i] = value;
                }
                None => failures.push(format!("fold {fold}: subject {i} outside support")),
            }
        }
    }
    if !failures.is_empty() || per_subject.is_empty() {
        return (None, None, Vec::new(), failures);
    }
    let total: f64 = per_subject.iter().sum();
    let mean = total / per_subject.len() as f64;
    let variance = per_subject.iter().map(|v| (v - mean).powi(2)).sum::<f64>()
        / (per_subject.len() as f64 - 1.0).max(1.0);
    let se = (per_subject.len() as f64 * variance).sqrt();
    (Some(total), Some(se), by_subject, failures)
}

/// A held-out subject's recycled score: its surface value at its own mapped location, or, for a
/// subject averaged over nodes, `-ln sum_q w_q exp(-nll(z_q))`; `None` where a location is not
/// qualified by the support certificate.
pub fn held_out_value(
    dictionary: &Dictionary,
    surfaces: &Surfaces,
    support: &crate::surface::Support,
    anchor: &[f64],
    columns: &[crate::candidates::Column],
    beta: &[f64],
    i: usize,
) -> Option<f64> {
    let locations = dictionary.locations(anchor, columns, beta, i);
    let mut weights = Vec::with_capacity(locations.len());
    let mut values = Vec::with_capacity(locations.len());
    for (weight, _, z) in &locations {
        if support.certify(surfaces, i, z).verdict != crate::surface::SupportVerdict::Qualified {
            return None;
        }
        weights.push(*weight);
        values.push(surfaces.value(i, z)?);
    }
    if values.len() == 1 {
        return Some(values[0]);
    }
    Some(crate::missing::marginal_value(&weights, &values).0)
}

/// The standard error of the summed paired difference `sum_i (a_i - b_i)`, `sqrt(n) * sd(d_i)`,
/// over the subjects both scored.
pub(crate) fn paired_difference_se(a: &[f64], b: &[f64]) -> Option<f64> {
    let d: Vec<f64> = a
        .iter()
        .zip(b)
        .filter(|(x, y)| x.is_finite() && y.is_finite())
        .map(|(x, y)| x - y)
        .collect();
    if d.is_empty() {
        return None;
    }
    let n = d.len() as f64;
    let mean = d.iter().sum::<f64>() / n;
    let variance = d.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
    Some((n * variance).sqrt())
}

fn record(
    inputs: &SelectionInputs<'_>,
    geometries: &[Option<DrawGeometry>],
    point: &Option<DrawGeometry>,
    structure: &Structure,
    visited_by: &str,
    request: &SelectionRequest,
) -> StructureRecord {
    let dictionary = inputs.dictionary;
    let dropped =
        dictionary.columns(&dictionary.full()).len() - dictionary.columns(structure).len();
    let tolerance = request
        .tolerance_rule
        .tolerance(request.loss_tolerance, dropped)
        .unwrap_or(request.loss_tolerance);
    let mut losses = Vec::new();
    let mut absolute = Vec::new();
    let mut within = 0usize;
    let mut failed = 0usize;
    for geometry in geometries {
        let projected = geometry.as_ref().and_then(|g| {
            project(dictionary, g, structure)
                .map(|(_, loss)| (loss, loss / g.base_loss.max(f64::MIN_POSITIVE)))
        });
        match projected {
            Some((loss, relative)) => {
                if loss <= tolerance {
                    within += 1;
                }
                absolute.push(loss);
                losses.push(relative);
            }
            None => failed += 1,
        }
    }
    let total = geometries.len().max(1);
    let (point_coefficients, point_relative_loss) = match point.as_ref().and_then(|g| {
        project(dictionary, g, structure).map(|(b, l)| (b, l / g.base_loss.max(f64::MIN_POSITIVE)))
    }) {
        Some((b, l)) => (b, Some(l)),
        None => (Vec::new(), None),
    };
    // The largest change of any subject's location from the reference point's.
    let full = dictionary.full();
    let full_columns = dictionary.columns(&full);
    let columns = dictionary.columns(structure);
    let mut effect_change = vec![0.0; inputs.anchor.len()];
    if point_relative_loss.is_some() {
        for i in 0..inputs.surfaces.len() {
            // Over the subject's nodes where it has them.
            for (_, node) in dictionary.nodes_for(&full_columns, i) {
                let zr = dictionary.location_at(
                    inputs.anchor,
                    &full_columns,
                    &inputs.reference.point,
                    i,
                    node,
                );
                let zs =
                    dictionary.location_at(inputs.anchor, &columns, &point_coefficients, i, node);
                for a in 0..zr.len() {
                    effect_change[a] = f64::max(effect_change[a], (zr[a] - zs[a]).abs());
                }
            }
        }
    }
    let (held_out_score, held_out_se, held_out_by_subject, held_out_failures) =
        held_out(inputs, structure, request, request.fold_prior_scale, 0);
    StructureRecord {
        structure: structure.clone(),
        label: dictionary.label(structure),
        coefficients: columns.len(),
        visited_by: visited_by.into(),
        mean_loss: (!absolute.is_empty())
            .then(|| absolute.iter().sum::<f64>() / absolute.len() as f64),
        mean_relative_loss: (!losses.is_empty())
            .then(|| losses.iter().sum::<f64>() / losses.len() as f64),
        probability_within_tolerance: within as f64 / total as f64,
        failed_draws: failed,
        loss_tolerance: tolerance,
        point_coefficients,
        point_relative_loss,
        held_out_score,
        held_out_se,
        held_out_difference_se: None,
        held_out_by_subject,
        held_out_failures,
        effect_change,
        adequate: false,
        inadequate_because: Vec::new(),
    }
}

/// Projects the reference's draws onto the dictionary's structures, searches and selects.
pub fn select(inputs: &SelectionInputs<'_>, request: &SelectionRequest) -> Result<Selection> {
    request.validate()?;
    let dictionary = inputs.dictionary;
    if inputs.reference.draws.is_empty() {
        let reference = inputs.reference;
        let starts: Vec<String> = reference
            .starts
            .iter()
            .map(|s| match &s.failure {
                Some(failure) => format!("start {}: {failure}", s.start),
                None => format!(
                    "start {}: {} after {} iterations",
                    s.start, s.reason, s.iterations
                ),
            })
            .collect();
        return Err(MantraError::Validation(format!(
            "the reference has no draws; a projection is stated over draws (unqualified because \
             {:?}; {} support exits, {} draws out of support; {})",
            reference.unqualified_because,
            reference.support_exits,
            reference.draws_out_of_support,
            starts.join(", ")
        )));
    }
    let full = dictionary.full();
    let geometries: Vec<Option<DrawGeometry>> = mantra_exec::map_outer(
        mantra_exec::Axis::Draw,
        inputs.threads,
        inputs.reference.draws.len(),
        |d| {
            draw_geometry(
                dictionary,
                inputs.surfaces,
                inputs.anchor,
                &full,
                &inputs.reference.draws[d],
                request.curvature_floor,
            )
        },
    )?;
    let point = draw_geometry(
        dictionary,
        inputs.surfaces,
        inputs.anchor,
        &full,
        &inputs.reference.point,
        request.curvature_floor,
    );
    let floored = geometries.iter().flatten().map(|g| g.floored).sum();
    let evaluate = |structures: &[(Structure, &str)]| -> Result<Vec<StructureRecord>> {
        mantra_exec::map_outer(
            mantra_exec::Axis::Candidate,
            inputs.threads,
            structures.len(),
            |k| {
                record(
                    inputs,
                    &geometries,
                    &point,
                    &structures[k].0,
                    structures[k].1,
                    request,
                )
            },
        )
    };
    let (search, mut records) = if count(dictionary) <= request.exhaustive_limit {
        let structures: Vec<(Structure, &str)> = all_structures(dictionary)
            .into_iter()
            .map(|s| (s, "exhaustive"))
            .collect();
        ("exhaustive".to_string(), evaluate(&structures)?)
    } else {
        // Deterministic grouped beam: from the forced-only structure, each round tries every
        // single-group level change of every kept structure, keeps the `beam_width` lowest mean
        // losses (ties in structure order), and stops when no kept structure changes.
        let mut seen: BTreeSet<Structure> = BTreeSet::new();
        let mut records: Vec<StructureRecord> = Vec::new();
        let mut frontier = vec![dictionary.forced_only()];
        let levels = levels(dictionary);
        let mut rounds = 0;
        loop {
            rounds += 1;
            let mut proposals: Vec<(Structure, &str)> = Vec::new();
            for base in &frontier {
                for g in 0..levels.len() {
                    for level in 0..levels[g] {
                        let mut candidate = base.clone();
                        candidate[g] = level;
                        if dictionary.admissible(&candidate) && seen.insert(candidate.clone()) {
                            proposals.push((candidate, "beam"));
                        }
                    }
                }
            }
            if proposals.is_empty() {
                break;
            }
            records.extend(evaluate(&proposals)?);
            let mut ranked: Vec<&StructureRecord> = records.iter().collect();
            ranked.sort_by(|a, b| {
                a.mean_loss
                    .unwrap_or(f64::INFINITY)
                    .total_cmp(&b.mean_loss.unwrap_or(f64::INFINITY))
                    .then(a.structure.cmp(&b.structure))
            });
            let next: Vec<Structure> = ranked
                .iter()
                .take(request.beam_width)
                .map(|r| r.structure.clone())
                .collect();
            if next == frontier || rounds > levels.len() * 4 {
                break;
            }
            frontier = next;
        }
        for (structure, label) in [
            (dictionary.full(), "full"),
            (dictionary.forced_only(), "base"),
        ] {
            if seen.insert(structure.clone()) {
                records.extend(evaluate(&[(structure, label)])?);
            }
        }
        records.sort_by(|a, b| a.structure.cmp(&b.structure));
        (
            format!("grouped_beam(width {})", request.beam_width),
            records,
        )
    };
    // Adequacy.
    let best_predictive = records
        .iter()
        .enumerate()
        .filter_map(|(k, r)| r.held_out_score.map(|s| (k, s)))
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(k, _)| k);
    // Predictive adequacy is judged against the reference refitted in each fold, by the paired,
    // subject-by-subject difference of the held-out scores (projpred's rule). Two structures'
    // scores on the same subjects share the subjects' own spread, which a score's own standard
    // error is mostly made of: on PMX-CovEval's 83 subjects it was about 250 nats and every
    // scored structure fell within one of the best (issue #318). The best of thousands of noisy
    // scores is an optimistic yardstick, so it is never the reference.
    let (reference_score, reference_se, reference_by_subject, reference_failures) = held_out(
        inputs,
        &full,
        request,
        inputs.reference_fold_scale,
        inputs.reference_fold_starts,
    );
    let reference_held_out = ReferenceHeldOut {
        prior_scale: inputs.reference_fold_scale,
        starts: inputs.reference_fold_starts,
        score: reference_score,
        se: reference_se,
        failures: reference_failures,
    };
    for record in records.iter_mut() {
        record.held_out_difference_se =
            paired_difference_se(&record.held_out_by_subject, &reference_by_subject);
        let margin = record
            .held_out_difference_se
            .map(|se| f64::max(se, request.cv_tolerance));
        let mut because = Vec::new();
        if record.probability_within_tolerance < request.probability {
            because.push(format!(
                "projection loss within {} nats in {:.3} of the draws, below {}",
                record.loss_tolerance, record.probability_within_tolerance, request.probability
            ));
        }
        match (record.held_out_score, reference_score, margin) {
            (Some(score), Some(reference), Some(margin)) => {
                if score > reference + margin {
                    because.push(format!(
                        "held-out score {score:.3} is more than {margin:.3} (the paired \
                         difference's standard error, or the declared tolerance) above the \
                         reference's {reference:.3}"
                    ));
                }
            }
            (None, _, _) => because.push("no held-out score".into()),
            _ => because.push("the reference has no held-out score".into()),
        }
        if !request.effect_tolerance.is_empty() {
            for (a, (change, tolerance)) in record
                .effect_change
                .iter()
                .zip(&request.effect_tolerance)
                .enumerate()
            {
                if change > tolerance {
                    because.push(format!(
                        "axis {a}: a subject's location moves {change:.3} from the reference's, \
                         beyond {tolerance}"
                    ));
                }
            }
        }
        record.adequate = because.is_empty();
        record.inadequate_because = because;
    }
    let base = dictionary.forced_only();
    let base_index = records.iter().position(|r| r.structure == base);
    let reference_gate = request.reference_gate.then(|| {
        let record = base_index.map(|k| &records[k]);
        let base_score = record.and_then(|r| r.held_out_score);
        let margin = record
            .and_then(|r| r.held_out_difference_se)
            .map(|se| f64::max(se, request.cv_tolerance));
        let passed = match (base_score, reference_score, margin) {
            (Some(base), Some(reference), Some(margin)) => reference < base - margin,
            _ => false,
        };
        ReferenceGate {
            base_score,
            reference_score,
            margin,
            passed,
        }
    });
    let selected = if reference_gate.as_ref().is_some_and(|gate| !gate.passed) {
        base_index
    } else {
        records
            .iter()
            .enumerate()
            .filter(|(_, r)| r.adequate)
            .min_by(|a, b| {
                a.1.coefficients.cmp(&b.1.coefficients).then(
                    a.1.mean_loss
                        .unwrap_or(f64::INFINITY)
                        .total_cmp(&b.1.mean_loss.unwrap_or(f64::INFINITY)),
                )
            })
            .map(|(k, _)| k)
    };
    let gated = reference_gate.as_ref().is_some_and(|gate| !gate.passed);
    let full_reference = records
        .iter()
        .position(|r| r.structure == full)
        .expect("the full structure is evaluated");
    let near_equivalent: Vec<usize> = selected
        .filter(|_| !gated)
        .map(|chosen| {
            records
                .iter()
                .enumerate()
                .filter(|(k, r)| {
                    *k != chosen && r.adequate && r.coefficients == records[chosen].coefficients
                })
                .map(|(k, _)| k)
                .collect()
        })
        .unwrap_or_default();
    // Near-equivalence sets by design-column correlation (each group's first column).
    let mut sets: Vec<Vec<String>> = Vec::new();
    let groups = &dictionary.groups;
    for a in 0..groups.len() {
        for b in a + 1..groups.len() {
            if groups[a].axis != groups[b].axis {
                continue;
            }
            // Over the subjects that have both covariates.
            let both: Vec<usize> = (0..groups[a].forms[0].columns.len())
                .filter(|&i| dictionary.observed(a, i) && dictionary.observed(b, i))
                .collect();
            let x: Vec<f64> = both
                .iter()
                .map(|&i| groups[a].forms[0].columns[i][0])
                .collect();
            let y: Vec<f64> = both
                .iter()
                .map(|&i| groups[b].forms[0].columns[i][0])
                .collect();
            if correlation(&x, &y).is_some_and(|r| r.abs() >= request.equivalence_correlation) {
                match sets
                    .iter_mut()
                    .find(|s| s.contains(&groups[a].id) || s.contains(&groups[b].id))
                {
                    Some(set) => {
                        for id in [&groups[a].id, &groups[b].id] {
                            if !set.contains(id) {
                                set.push(id.clone());
                            }
                        }
                    }
                    None => sets.push(vec![groups[a].id.clone(), groups[b].id.clone()]),
                }
            }
        }
    }
    Ok(Selection {
        method: "drawwise_projection(local_surface_curvature_loss)".into(),
        search,
        structures: records,
        selected,
        best_predictive,
        full_reference,
        near_equivalent,
        reference_held_out,
        reference_gate,
        near_equivalence_sets: sets,
        floored_eigenvalues: floored,
        fold_leakage: inputs.fold_leakage.clone(),
        note: "The projection loss reads likelihood surfaces of observed outcomes: it is not an \
               exact predictive KL projection. No structure carries a post-selection p-value; \
               the recycled objective holds Omega and Sigma at the base fit."
            .into(),
    })
}

fn correlation(x: &[f64], y: &[f64]) -> Option<f64> {
    let n = x.len() as f64;
    let mx = x.iter().sum::<f64>() / n;
    let my = y.iter().sum::<f64>() / n;
    let sxy: f64 = x.iter().zip(y).map(|(a, b)| (a - mx) * (b - my)).sum();
    let sxx: f64 = x.iter().map(|a| (a - mx).powi(2)).sum();
    let syy: f64 = y.iter().map(|b| (b - my).powi(2)).sum();
    (sxx > 0.0 && syy > 0.0).then(|| sxy / (sxx * syy).sqrt())
}

#[cfg(test)]
mod tests {
    use super::ToleranceRule;

    #[test]
    fn a_chi_square_scaled_tolerance_adds_half_the_quantile_of_what_is_dropped() {
        let rule = ToleranceRule::ChiSquareScaled { quantile: 0.95 };
        assert_eq!(rule.tolerance(2.0, 0).unwrap(), 2.0);
        assert!(
            (rule.tolerance(2.0, 1).unwrap() - (2.0 + 0.5 * 3.841_458_820_694_124)).abs() < 1e-9
        );
        assert!((rule.tolerance(0.0, 2).unwrap() - 0.5 * 5.991_464_547_107_979).abs() < 1e-9);
        assert_eq!(ToleranceRule::Absolute.tolerance(2.0, 3).unwrap(), 2.0);
    }
}

#[cfg(test)]
mod paired_difference {
    use super::paired_difference_se;

    /// Subjects whose scores differ by hundreds of nats, and a structure one nat worse on every
    /// subject: its own score's standard error is the subjects' spread, the paired difference's
    /// is zero, so the 83-nat gap in the sum is decisive and never a tie.
    #[test]
    fn a_tie_is_judged_by_the_paired_difference_not_the_subjects_spread() {
        let best: Vec<f64> = (0..83).map(|i| 100.0 * ((i * 37 % 83) as f64)).collect();
        let worse: Vec<f64> = best.iter().map(|v| v + 1.0).collect();
        let unpaired = {
            let n = best.len() as f64;
            let mean = best.iter().sum::<f64>() / n;
            (n * best.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt()
        };
        let gap: f64 = worse.iter().sum::<f64>() - best.iter().sum::<f64>();
        assert!(gap < unpaired, "the unpaired rule would call it a tie");
        assert!(paired_difference_se(&worse, &best).unwrap() < 1e-9);
        // A subject neither scored is left out, and a single difference has no spread.
        let mut missing = worse.clone();
        missing[3] = f64::NAN;
        assert!(paired_difference_se(&missing, &best).unwrap() < 1e-9);
        assert_eq!(paired_difference_se(&[], &[]), None);
    }
}

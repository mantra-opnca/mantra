//! Whether a longitudinal FREM trajectory's two pathways are identifiable apart (issue #212,
//! Stage 2; `docs/frem.md`): a trajectory that declares both a structural dependence (the response
//! reads the trajectory state through `structural_parameters`) and a covariance-mediated
//! association (`associated_effects`, free Omega cells between the trajectory's effects and the
//! response's) explains the same response-covariate covariation twice, and the data may not tell
//! the two apart. The textbook case is a trajectory with no time course: with `q_i = a + b_i` and a
//! response `m + eta_i + gamma q_i`, the response depends on `u_i = eta_i + gamma b_i` only, and
//! `gamma` trades against `Cov(eta, b)` along an exact null direction.
//!
//! The check reads one named operator, the Laplace expected score information
//! ([`crate::laplace_expected_score_information`]: each virtual subject's exact score, simulated on
//! the data's own design, outer-multiplied and averaged), at a stated point. A null of the model is
//! a direction along which every subject's marginal law is unchanged, so every virtual subject's
//! score is orthogonal to it whatever was simulated: it shows as rounding, never as Monte Carlo
//! error. For each overlapping trajectory, the tested coordinates are its structural parameters'
//! chart coordinates and the strict-lower Omega log-Cholesky coordinates between its effects and
//! its associated effects; every other coordinate is profiled out (the efficient information, a
//! Schur complement, `efficient_information.rs`). The statistic is the smallest eigenvalue of that
//! efficient information scaled to unit diagonal, an efficiency in `[0, 1]`: one where the
//! pathways are informed independently, zero where some combination of them is not informed at
//! all. Below `1e-10`, the repository's null cutoff, the pathways are not identifiable apart.

use mantra_data::SegmentedPopulation;
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{MantraError, SemanticId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::efficient_information::efficient_information;
use crate::laplace_expected::{laplace_expected_score_information, LaplaceDraws};

/// The relative eigenvalue below which the pathways are a null: the repository's null cutoff.
pub const PATHWAY_OVERLAP_NULL_BELOW: f64 = 1e-10;

/// What the check found for one trajectory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PathwayOverlapOutcome {
    /// The efficient information over the pathways' coordinates has full numerical rank.
    Separable,
    /// It has a null: the structural and covariance pathways are not identifiable apart.
    Null,
    /// The operator or the profiling could not be formed; `reason` says why.
    Indeterminate,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TrajectoryPathwayOverlap {
    pub covariate: SemanticId,
    /// The structural parameters' chart coordinates tested.
    pub structural_coordinates: Vec<String>,
    /// The Omega log-Cholesky coordinates between the trajectory's effects and its associated
    /// effects tested.
    pub association_coordinates: Vec<String>,
    pub outcome: PathwayOverlapOutcome,
    /// The smallest eigenvalue of the efficient information scaled to unit diagonal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relative_eigenvalue: Option<f64>,
    /// Its eigenvector in the scaled coordinates, in `structural_coordinates` then
    /// `association_coordinates` order: the combination least informed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub least_informed_direction: Vec<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PathwayOverlapCheck {
    /// Always `laplace_expected_score_information`.
    pub operator: String,
    /// Where the operator was evaluated (`the fit's starting point`).
    pub point: String,
    pub virtual_subjects: usize,
    pub seed: u64,
    /// Virtual subjects that failed and are not in the average.
    pub failed_virtual_subjects: usize,
    pub null_below: f64,
    pub trajectories: Vec<TrajectoryPathwayOverlap>,
}

impl PathwayOverlapCheck {
    /// The trajectories whose pathways are a null.
    pub fn nulls(&self) -> impl Iterator<Item = &TrajectoryPathwayOverlap> {
        self.trajectories
            .iter()
            .filter(|t| t.outcome == PathwayOverlapOutcome::Null)
    }
}

/// The tested coordinates of one trajectory: (structural indices, their labels, association
/// indices, their labels) in the closure's theta order.
fn tested_coordinates(
    model: &ExecutableModelPlan,
    trajectory: &mantra_model::frem_trajectory::CompiledFremTrajectory,
) -> (Vec<usize>, Vec<String>, Vec<usize>, Vec<String>) {
    let free_fixed = model.free_fixed_parameter_ids();
    let fixed_labels = model.free_fixed_coordinate_labels();
    let mut structural = Vec::new();
    let mut structural_labels = Vec::new();
    for parameter in &trajectory.structural_parameters {
        if let Some(position) = free_fixed.iter().position(|id| id == parameter) {
            structural.push(position);
            structural_labels.push(fixed_labels[position].clone());
        }
    }
    let offset = free_fixed.len() + model.free_residual_coordinate_labels().len();
    let mut association = Vec::new();
    let mut association_labels = Vec::new();
    for (position, (a, b)) in model
        .omega_free_coordinate_entries()
        .into_iter()
        .enumerate()
    {
        let crosses = |x: usize, y: usize| {
            trajectory.effects.contains(&x) && trajectory.associated_effects.contains(&y)
        };
        if a != b && (crosses(a, b) || crosses(b, a)) {
            association.push(offset + position);
            association_labels.push(format!("omega_log_cholesky_{a}_{b}"));
        }
    }
    (
        structural,
        structural_labels,
        association,
        association_labels,
    )
}

/// The smallest eigenvalue of `matrix` scaled to unit diagonal, with its eigenvector; zero with
/// the unit vector of a coordinate whose own diagonal entry is not positive.
fn relative_smallest_eigenpair(matrix: &[Vec<f64>]) -> (f64, Vec<f64>) {
    let n = matrix.len();
    if let Some(k) = (0..n).find(|&k| matrix[k][k].is_nan() || matrix[k][k] <= 0.0) {
        let mut direction = vec![0.0; n];
        direction[k] = 1.0;
        return (0.0, direction);
    }
    let scale: Vec<f64> = (0..n).map(|k| matrix[k][k].sqrt()).collect();
    let scaled: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| matrix[i][j] / (scale[i] * scale[j]))
                .collect()
        })
        .collect();
    let Ok(decomposition) = mantra_manifolds::symmetric_eigen(&scaled) else {
        return (f64::NAN, Vec::new());
    };
    let (index, value) = decomposition
        .values
        .iter()
        .copied()
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .expect("a nonempty matrix");
    (value, decomposition.vectors[index].clone())
}

/// The check of every overlapping trajectory of `model` on `population`'s design (see the module
/// documentation); `None` where the model has none.
pub fn pathway_overlap(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    draws: &LaplaceDraws,
    point: &str,
    policy: &RuntimePolicy,
) -> Option<PathwayOverlapCheck> {
    let overlapping: Vec<_> = model
        .frem_trajectories()
        .iter()
        .filter(|trajectory| trajectory.overlapping())
        .collect();
    if overlapping.is_empty() {
        return None;
    }
    let indeterminate = |trajectory: &mantra_model::frem_trajectory::CompiledFremTrajectory,
                         reason: String| {
        let (_, structural_coordinates, _, association_coordinates) =
            tested_coordinates(model, trajectory);
        TrajectoryPathwayOverlap {
            covariate: trajectory.covariate.clone(),
            structural_coordinates,
            association_coordinates,
            outcome: PathwayOverlapOutcome::Indeterminate,
            relative_eigenvalue: None,
            least_informed_direction: Vec::new(),
            reason: Some(reason),
        }
    };
    // No draw is failed for its conditional Hessian's conditioning (`0`): a null shows in every
    // draw's score, and a near-fold draw's is still a score.
    let (information, failed) =
        match laplace_expected_score_information(model, population, draws, 0.0, policy) {
            Ok(information) => {
                let failed = information.failures.len();
                match information.score {
                    Some(score) => (Ok(score), failed),
                    None => (
                        Err(MantraError::Numerical(format!(
                            "{failed} virtual subject(s) failed, and the average leaves none out"
                        ))),
                        failed,
                    ),
                }
            }
            Err(error) => (Err(error), 0),
        };
    let trajectories = overlapping
        .into_iter()
        .map(|trajectory| {
            let full = match &information {
                Ok(full) => full,
                Err(error) => {
                    return indeterminate(
                        trajectory,
                        format!("the expected score information could not be formed: {error}"),
                    )
                }
            };
            let (structural, structural_coordinates, association, association_coordinates) =
                tested_coordinates(model, trajectory);
            if structural.is_empty() || association.is_empty() {
                return indeterminate(
                    trajectory,
                    "a pathway has no free coordinate (every structural parameter or every \
                     association cell is held), so there is nothing to tell apart"
                        .into(),
                );
            }
            let tested: Vec<usize> = structural.iter().chain(&association).copied().collect();
            match efficient_information(full, &tested) {
                Ok(efficient) => {
                    let (value, direction) = relative_smallest_eigenpair(&efficient.schur);
                    if !value.is_finite() {
                        return indeterminate(
                            trajectory,
                            "the efficient information's eigenvalues did not converge".into(),
                        );
                    }
                    TrajectoryPathwayOverlap {
                        covariate: trajectory.covariate.clone(),
                        structural_coordinates,
                        association_coordinates,
                        outcome: if value < PATHWAY_OVERLAP_NULL_BELOW {
                            PathwayOverlapOutcome::Null
                        } else {
                            PathwayOverlapOutcome::Separable
                        },
                        relative_eigenvalue: Some(value),
                        least_informed_direction: direction,
                        reason: None,
                    }
                }
                Err(error) => indeterminate(
                    trajectory,
                    format!(
                        "the coordinates profiled out are not informed by themselves ({error}): \
                         a null outside the pathways leaves the overlap undecided"
                    ),
                ),
            }
        })
        .collect();
    Some(PathwayOverlapCheck {
        operator: "laplace_expected_score_information".into(),
        point: point.into(),
        virtual_subjects: draws.virtual_subjects,
        seed: draws.seed,
        failed_virtual_subjects: failed,
        null_below: PATHWAY_OVERLAP_NULL_BELOW,
        trajectories,
    })
}

/// The refusal of a fit whose check found a null, naming every such trajectory.
pub fn pathway_overlap_refusal(check: &PathwayOverlapCheck) -> Option<MantraError> {
    let nulls: Vec<String> = check
        .nulls()
        .map(|t| {
            format!(
                "{} (relative eigenvalue {:.3e} over {} and {})",
                t.covariate.0,
                t.relative_eigenvalue.unwrap_or(0.0),
                t.structural_coordinates.join(", "),
                t.association_coordinates.join(", ")
            )
        })
        .collect();
    (!nulls.is_empty()).then(|| {
        MantraError::Validation(format!(
            "pathway_overlap: the structural and covariance pathways of trajectory {} are not \
             identifiable apart on this design under {} at {} (issue #212): some combination of \
             the structural coefficient and the trajectory-response covariance leaves every \
             subject's law unchanged. Hold the structural coefficient or remove the \
             association (`associated_effects`), or give the trajectory a time course the \
             response's records sample",
            nulls.join("; "),
            check.operator,
            check.point
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_data::{compile_event_document, load_event_document};

    const EVENTS: &[u8] = include_bytes!(
        "../../../validation/frem/longitudinal/fixtures/linear_trajectory.events.json"
    );

    fn population() -> SegmentedPopulation {
        compile_event_document(&load_event_document(EVENTS).unwrap().document).unwrap()
    }

    fn check(model: &[u8]) -> Option<PathwayOverlapCheck> {
        let plan = mantra_model::load_model_package(model)
            .unwrap()
            .package
            .compile()
            .unwrap();
        pathway_overlap(
            &plan,
            &population(),
            &LaplaceDraws {
                virtual_subjects: 8,
                seed: 11,
                run_id: None,
            },
            "the test point",
            &RuntimePolicy::default(),
        )
    }

    /// A trajectory with no time course: the response reads `u = eta + G b0` only, so `G` trades
    /// against `Cov(eta, b0)` along an exact null of every subject's law.
    #[test]
    fn a_flat_trajectory_s_pathways_are_a_null_and_refused_by_name() {
        let check = check(include_bytes!(
            "../../../validation/frem/longitudinal/fixtures/flat_trajectory.model.json"
        ))
        .unwrap();
        let trajectory = &check.trajectories[0];
        assert_eq!(trajectory.outcome, PathwayOverlapOutcome::Null, "{check:?}");
        assert_eq!(trajectory.structural_coordinates, ["G"]);
        assert_eq!(
            trajectory.association_coordinates,
            ["omega_log_cholesky_1_0"]
        );
        assert!(trajectory.relative_eigenvalue.unwrap() < 1e-12);
        let refusal = pathway_overlap_refusal(&check).unwrap().to_string();
        assert!(refusal.contains("pathway_overlap"), "{refusal}");
        assert!(refusal.contains("WT"), "{refusal}");
    }

    /// With a random slope the trajectory moves within a subject, and the response's records
    /// sample it: `G` is informed by the within-subject co-movement, apart from the covariance.
    #[test]
    fn a_trajectory_with_a_time_course_has_separable_pathways() {
        let check = check(include_bytes!(
            "../../../validation/frem/longitudinal/fixtures/linear_trajectory.model.json"
        ))
        .unwrap();
        let trajectory = &check.trajectories[0];
        assert_eq!(
            trajectory.outcome,
            PathwayOverlapOutcome::Separable,
            "{check:?}"
        );
        assert_eq!(
            trajectory.association_coordinates,
            ["omega_log_cholesky_1_0", "omega_log_cholesky_2_0"]
        );
        assert!(trajectory.relative_eigenvalue.unwrap() > 1e-4, "{check:?}");
        assert!(pathway_overlap_refusal(&check).is_none());
    }

    #[test]
    fn a_model_without_overlapping_pathways_has_no_check() {
        let mut model: serde_json::Value = serde_json::from_slice(include_bytes!(
            "../../../validation/frem/longitudinal/fixtures/linear_trajectory.model.json"
        ))
        .unwrap();
        // Without the association, the trajectory's effects are independent of the response's.
        let trajectory = &mut model["scientific_model"]["frem"]["trajectories"][0];
        trajectory["associated_effects"] = serde_json::json!([]);
        model["scientific_model"]["random_effects"][0]["covariance"] =
            serde_json::json!([[0.09, 0.0, 0.0], [0.0, 0.16, -0.004], [0.0, -0.004, 0.0009]]);
        model["scientific_model"]["random_effects"][0]["structure"] = serde_json::json!({
            "kind": "block_diagonal",
            "blocks": [["ETA_Y"], ["ETA_B0", "ETA_B1"]]
        });
        assert!(check(&serde_json::to_vec(&model).unwrap()).is_none());
    }
}

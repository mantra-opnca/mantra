//! `structural_marginalization`: the second Stage 2 occasion-level latent-treatment strategy for
//! issue #52 (inter-occasion variability). Unlike `joint_laplace`
//! (`crate::occasion_execution::evaluate_subject_occasion_aware_laplace`), which searches a
//! subject's whole `[eta; kappa_group_0; ...; kappa_group_{K-1}]` latent vector, this module
//! analytically drops the trailing block of `StructurallyNonInformative` occasion groups (see
//! `crate::occasions::OccasionInformativeness`) before ever running the search.
//!
//! This is provably exact, not an approximation: a `StructurallyNonInformative` group's kappa
//! never appears in any likelihood term (by definition of the classification), so `joint_laplace`
//! run unmodified on the full latent vector already converges those coordinates to exactly zero,
//! and their net contribution to `laplace_nll` is exactly zero — a three-way cancellation between
//! the prior's own normalizing term, the mode-Hessian's logdet, and the dimension-count constant
//! (see `validation/iov/STRATEGIES.md` for the full derivation). `structural_marginalization`'s
//! only value-add over `joint_laplace` is *not doing that unneeded work*: it truncates the
//! subject down to a strictly smaller latent width `q + K'r` (`K' <= K`) before delegating to the
//! same, unmodified `evaluate_subject_occasion_aware_laplace` — so `laplace_nll` matches
//! `joint_laplace`'s to near machine precision, while the Newton search itself runs over fewer
//! dimensions.

use mantra_data::SubjectEvents;
use mantra_model::{ExecutableModelPlan, OccasionRule};
use mantra_types::Result;

use crate::occasion_execution::evaluate_subject_occasion_aware_laplace;
use crate::occasions::{
    find_marginalizable_boundary, truncate_for_marginalization, SubjectOccasionSchedule,
};

/// The `structural_marginalization` strategy's outcome for one subject (issue #52 Stage 2):
/// mirrors `OccasionAwareLaplaceResult`, but additionally reports which groups were marginalized
/// rather than estimated and at what latent width the search actually ran.
#[derive(Debug, Clone)]
pub struct StructuralMarginalizationResult {
    /// Full width `[eta; kappa_group_0; ...; kappa_group_{K-1}]`: marginalized groups' kappa
    /// slots are exactly `0.0` (their prior mean) — not "estimated and happened to converge to
    /// zero".
    pub mode: Vec<f64>,
    /// Original group indices whose kappa was analytically marginalized rather than estimated.
    /// Empty when no group qualified.
    pub marginalized_groups: Vec<usize>,
    pub marginalized_group_labels: Vec<String>,
    /// `q + K'r`: the latent width the Newton search actually ran over.
    pub reduced_latent_dimension: usize,
    /// `q + Kr`: the full occasion-aware latent width, for comparison.
    pub full_latent_dimension: usize,
    /// Conditional NLL of the *reduced* problem only — not directly comparable to
    /// `joint_laplace`'s full-width `conditional_nll`, which carries each marginalized group's
    /// own prior normalizing term that the reduced problem does not.
    pub conditional_nll: f64,
    /// Equal to `joint_laplace`'s `laplace_nll` on the same (untruncated) subject to near
    /// machine precision — see this module's doc comment for why.
    pub laplace_nll: f64,
    /// The diagonal shift the factorization behind `laplace_nll` needed, as
    /// `OccasionAwareLaplaceResult::hessian_damping` reports it for the problem the search ran
    /// on; `0.0` where that Hessian has a factor (issue #276).
    pub hessian_damping: f64,
    pub iterations: usize,
    pub converged: bool,
    pub gradient_norm: f64,
}

/// Runs `structural_marginalization` for one subject (issue #52 Stage 2): finds the subject's
/// marginalizable trailing block via `find_marginalizable_boundary`, and when one exists,
/// truncates the subject/schedule to the informative prefix before delegating to
/// `evaluate_subject_occasion_aware_laplace` — otherwise (no marginalizable group present)
/// delegates directly, so this function's result is always well-defined and reduces exactly to
/// plain `joint_laplace` when there is nothing to marginalize.
///
/// `rule` is required in addition to `schedule` because `SubjectOccasionSchedule` does not
/// retain the rule that produced it, and rebuilding the truncated schedule needs it
/// (`crate::occasions::truncate_for_marginalization`).
pub fn evaluate_subject_occasion_aware_structural_marginalization(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    rule: &OccasionRule,
    schedule: &SubjectOccasionSchedule,
    tolerance: f64,
    max_iterations: usize,
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<StructuralMarginalizationResult> {
    let q = model.eta_dimension();
    let r = model.kappa_dimension();
    let full_latent_dimension = q + r * schedule.group_count();

    let Some(boundary) = find_marginalizable_boundary(schedule)? else {
        let full = evaluate_subject_occasion_aware_laplace(
            model,
            subject,
            schedule,
            tolerance,
            max_iterations,
            generic_ode_solver,
        )?;
        return Ok(StructuralMarginalizationResult {
            mode: full.mode,
            marginalized_groups: Vec::new(),
            marginalized_group_labels: Vec::new(),
            reduced_latent_dimension: full_latent_dimension,
            full_latent_dimension,
            conditional_nll: full.conditional_nll,
            laplace_nll: full.laplace_nll,
            hessian_damping: full.hessian_damping,
            iterations: full.iterations,
            converged: full.converged,
            gradient_norm: full.gradient_norm,
        });
    };

    let marginalized_group_labels = boundary
        .marginalized_groups
        .iter()
        .map(|&group| schedule.groups[group].label.clone())
        .collect();
    let (truncated_subject, truncated_schedule) =
        truncate_for_marginalization(subject, rule, &boundary)?;
    let reduced = evaluate_subject_occasion_aware_laplace(
        model,
        &truncated_subject,
        &truncated_schedule,
        tolerance,
        max_iterations,
        generic_ode_solver,
    )?;
    let reduced_latent_dimension = q + r * truncated_schedule.group_count();
    let mut mode = reduced.mode;
    mode.resize(full_latent_dimension, 0.0);
    Ok(StructuralMarginalizationResult {
        mode,
        marginalized_groups: boundary.marginalized_groups,
        marginalized_group_labels,
        reduced_latent_dimension,
        full_latent_dimension,
        conditional_nll: reduced.conditional_nll,
        laplace_nll: reduced.laplace_nll,
        hessian_damping: reduced.hessian_damping,
        iterations: reduced.iterations,
        converged: reduced.converged,
        gradient_norm: reduced.gradient_norm,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::occasion_execution::{
        evaluate_subject_occasion_aware_laplace, simulate_subject_occasion_aware,
    };
    use crate::occasions::{build_subject_schedule, OccasionInformativeness};
    use mantra_data::{DoseAdministration, EventKind, EventRecord};
    use mantra_model::{load_model_package, OccasionSharing, OccasionTrigger, PreBoundaryPolicy};
    use mantra_types::SubjectId;
    use std::collections::BTreeMap;

    /// One eta, one occasion-level kappa, IV bolus — the exact 2-random-effect shape
    /// `reference_marginal_loglik_2d` is designed for, matching
    /// `occasion_execution::tests::single_eta_single_kappa_iv_plan`.
    fn single_eta_single_kappa_iv_plan(omega: f64, pi: f64) -> ExecutableModelPlan {
        let package = serde_json::json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": "iv-one-eta-one-kappa-marginalization",
                "parameters": [
                    {"id": "CL", "value": 4.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                    {"id": "V", "value": 20.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                    {"id": "SIGMA_PROP", "value": 0.1, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
                ],
                "random_effects": [
                    {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[omega * omega]]},
                    {
                        "id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[pi * pi]],
                        "level": {"occasion": {
                            "trigger": {"kind": "dose"},
                            "sharing": {"mode": "independent"},
                            "before_first_boundary": "own_occasion"
                        }}
                    }
                ],
                "individual_parameters": [
                    {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                        {"op": "fixed", "id": "CL"},
                        {"op": "exp", "arg": {"op": "add", "args": [
                            {"op": "random_effect", "id": "ETA_CL"},
                            {"op": "random_effect", "id": "KAPPA_CL"}
                        ]}}
                    ]}},
                    {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
                ],
                "components": [
                    {"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus", "clearance": "CL_i", "volume": "V_i"}
                ],
                "endpoints": [
                    {"id": "DV", "component": "PK", "prediction": "central_concentration", "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}}
                ]
            },
            "data_bindings": [],
            "capability_requirements": [],
            "extensions": {}
        });
        load_model_package(&serde_json::to_vec(&package).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap()
    }

    fn independent_dose_rule() -> OccasionRule {
        OccasionRule {
            trigger: OccasionTrigger::Dose {
                every_nth: None,
                administration_change: false,
                tag_change: None,
            },
            sharing: OccasionSharing::Independent,
            before_first_boundary: PreBoundaryPolicy::OwnOccasion,
            missing_value: None,
        }
    }

    fn dose(time: f64, source_row: usize) -> EventRecord {
        EventRecord {
            endpoint: None,
            subject: SubjectId("s1".into()),
            time,
            order: None,
            source_row,
            event: EventKind::Dose {
                administration: DoseAdministration::Iv,
                amount: Some(100.0),
                rate: None,
                duration: None,
                lag: None,
                bioavailability: None,
                tags: BTreeMap::new(),
            },
        }
    }

    fn observation(time: f64, source_row: usize, value: f64) -> EventRecord {
        EventRecord {
            endpoint: None,
            subject: SubjectId("s1".into()),
            time,
            order: None,
            source_row,
            event: EventKind::Observation { value },
        }
    }

    /// One dosed-and-sampled occasion followed by `trailing_doses` dosed-but-never-sampled
    /// occasions — the latter always classify `StructurallyNonInformative`.
    fn subject_with_trailing_unobserved_occasions(
        observations: usize,
        trailing_doses: usize,
    ) -> SubjectEvents {
        let mut row = 0;
        let mut events = vec![dose(0.0, row)];
        row += 1;
        for i in 1..=observations {
            let time = i as f64 * 9.0 / observations as f64;
            events.push(observation(time, row, 5.0 * (-0.2 * time).exp()));
            row += 1;
        }
        for occasion in 0..trailing_doses {
            events.push(dose(48.0 * (occasion as f64 + 1.0), row));
            row += 1;
        }
        SubjectEvents {
            subject: SubjectId("s1".into()),
            events,
        }
    }

    #[test]
    fn agrees_with_an_independent_quadrature_oracle_when_the_second_occasion_is_marginalized() {
        let (omega, pi) = (0.2, 0.15);
        let plan = single_eta_single_kappa_iv_plan(omega, pi);
        let rule = independent_dose_rule();
        let subject = subject_with_trailing_unobserved_occasions(11, 1);
        let schedule = build_subject_schedule(&rule, &subject).unwrap();
        assert_eq!(schedule.group_count(), 2);
        assert_eq!(
            schedule.groups[1].informativeness,
            OccasionInformativeness::StructurallyNonInformative
        );

        let result = evaluate_subject_occasion_aware_structural_marginalization(
            &plan,
            &subject,
            &rule,
            &schedule,
            1e-8,
            50,
            Default::default(),
        )
        .unwrap();
        assert!(result.converged, "{result:?}");
        assert_eq!(result.marginalized_groups, vec![1]);
        assert_eq!(result.reduced_latent_dimension, 2);
        assert_eq!(result.full_latent_dimension, 3);

        // The true problem really is 2D (eta, kappa_0) once kappa_1 integrates out trivially —
        // build the oracle directly over the truncated (informative-only) view.
        let boundary = find_marginalizable_boundary(&schedule).unwrap().unwrap();
        let (truncated_subject, truncated_schedule) =
            truncate_for_marginalization(&subject, &rule, &boundary).unwrap();
        let data_nll = |eta: f64, kappa: f64| -> f64 {
            let latent = [eta, kappa];
            let predictions = simulate_subject_occasion_aware(
                &plan,
                &truncated_subject,
                &truncated_schedule,
                &latent,
                Default::default(),
            )
            .unwrap();
            predictions
                .iter()
                .filter_map(|prediction| {
                    crate::record_nll_derivatives(
                        prediction,
                        plan.endpoint_residual(prediction.endpoint),
                    )
                    .unwrap()
                    .map(|(nll, _, _)| nll)
                })
                .sum()
        };
        let omega_chol = [[omega, 0.0], [0.0, pi]];
        let reference_log_likelihood =
            mantra_reference::marginal_likelihood::reference_marginal_loglik_2d(
                data_nll, omega_chol, 8.0, 200,
            );
        let reference_nll = -reference_log_likelihood;
        let relative_error = (result.laplace_nll - reference_nll).abs() / reference_nll.abs();
        assert!(
            relative_error < 0.01,
            "laplace_nll={}, reference_nll={reference_nll}, relative_error={relative_error}",
            result.laplace_nll
        );
    }

    #[test]
    fn matches_joint_laplace_on_the_full_untruncated_problem() {
        let (omega, pi) = (0.2, 0.15);
        let plan = single_eta_single_kappa_iv_plan(omega, pi);
        let rule = independent_dose_rule();
        let subject = subject_with_trailing_unobserved_occasions(11, 1);
        let schedule = build_subject_schedule(&rule, &subject).unwrap();

        let marginalized = evaluate_subject_occasion_aware_structural_marginalization(
            &plan,
            &subject,
            &rule,
            &schedule,
            1e-8,
            50,
            Default::default(),
        )
        .unwrap();
        let joint = evaluate_subject_occasion_aware_laplace(
            &plan,
            &subject,
            &schedule,
            1e-8,
            50,
            Default::default(),
        )
        .unwrap();
        assert!(joint.converged, "{joint:?}");
        let relative_error =
            (marginalized.laplace_nll - joint.laplace_nll).abs() / joint.laplace_nll.abs();
        assert!(
            relative_error < 1e-8,
            "structural_marginalization laplace_nll={}, joint_laplace laplace_nll={}, relative_error={relative_error}",
            marginalized.laplace_nll,
            joint.laplace_nll
        );
    }

    #[test]
    fn marginalizes_multiple_trailing_groups_and_still_matches_joint_laplace() {
        let (omega, pi) = (0.15, 0.2);
        let plan = single_eta_single_kappa_iv_plan(omega, pi);
        let rule = independent_dose_rule();
        let subject = subject_with_trailing_unobserved_occasions(7, 2);
        let schedule = build_subject_schedule(&rule, &subject).unwrap();
        assert_eq!(schedule.group_count(), 3);

        let marginalized = evaluate_subject_occasion_aware_structural_marginalization(
            &plan,
            &subject,
            &rule,
            &schedule,
            1e-8,
            50,
            Default::default(),
        )
        .unwrap();
        assert_eq!(marginalized.marginalized_groups, vec![1, 2]);
        assert_eq!(marginalized.reduced_latent_dimension, 2);
        assert_eq!(marginalized.full_latent_dimension, 4);
        assert_eq!(marginalized.mode.len(), 4);
        assert_eq!(marginalized.mode[2], 0.0);
        assert_eq!(marginalized.mode[3], 0.0);

        let joint = evaluate_subject_occasion_aware_laplace(
            &plan,
            &subject,
            &schedule,
            1e-8,
            50,
            Default::default(),
        )
        .unwrap();
        let relative_error =
            (marginalized.laplace_nll - joint.laplace_nll).abs() / joint.laplace_nll.abs();
        assert!(
            relative_error < 1e-8,
            "structural={}, joint={}, relative_error={relative_error}",
            marginalized.laplace_nll,
            joint.laplace_nll
        );
    }

    #[test]
    fn survivors_predictions_are_bit_for_bit_identical_between_full_and_truncated_views() {
        let (omega, pi) = (0.15, 0.2);
        let plan = single_eta_single_kappa_iv_plan(omega, pi);
        let rule = independent_dose_rule();
        let subject = subject_with_trailing_unobserved_occasions(7, 2);
        let schedule = build_subject_schedule(&rule, &subject).unwrap();
        let boundary = find_marginalizable_boundary(&schedule).unwrap().unwrap();
        let (truncated_subject, truncated_schedule) =
            truncate_for_marginalization(&subject, &rule, &boundary).unwrap();

        let full_latent = [0.05, 0.1, -0.1, 0.2];
        let full_predictions = simulate_subject_occasion_aware(
            &plan,
            &subject,
            &schedule,
            &full_latent,
            Default::default(),
        )
        .unwrap();
        let truncated_latent = [0.05, 0.1];
        let truncated_predictions = simulate_subject_occasion_aware(
            &plan,
            &truncated_subject,
            &truncated_schedule,
            &truncated_latent,
            Default::default(),
        )
        .unwrap();
        assert_eq!(truncated_predictions.len(), full_predictions.len());
        for (truncated, full) in truncated_predictions.iter().zip(&full_predictions) {
            assert_eq!(truncated.source_row, full.source_row);
            assert_eq!(
                truncated.prediction, full.prediction,
                "record {} must match bit-for-bit",
                truncated.source_row
            );
        }
    }

    #[test]
    fn no_op_when_every_group_is_directly_observed() {
        let (omega, pi) = (0.2, 0.15);
        let plan = single_eta_single_kappa_iv_plan(omega, pi);
        let rule = independent_dose_rule();
        // Both occasions observed: nothing to marginalize.
        let mut subject = subject_with_trailing_unobserved_occasions(4, 0);
        subject.events.push(dose(48.0, 100));
        subject.events.push(observation(49.0, 101, 1.0));
        let schedule = build_subject_schedule(&rule, &subject).unwrap();
        assert_eq!(schedule.group_count(), 2);
        assert!(schedule
            .groups
            .iter()
            .all(|group| group.informativeness == OccasionInformativeness::DirectlyObserved));

        let marginalized = evaluate_subject_occasion_aware_structural_marginalization(
            &plan,
            &subject,
            &rule,
            &schedule,
            1e-8,
            50,
            Default::default(),
        )
        .unwrap();
        let joint = evaluate_subject_occasion_aware_laplace(
            &plan,
            &subject,
            &schedule,
            1e-8,
            50,
            Default::default(),
        )
        .unwrap();
        assert!(marginalized.marginalized_groups.is_empty());
        assert_eq!(
            marginalized.reduced_latent_dimension,
            marginalized.full_latent_dimension
        );
        assert_eq!(marginalized.mode, joint.mode);
        assert_eq!(marginalized.laplace_nll, joint.laplace_nll);
        assert_eq!(marginalized.conditional_nll, joint.conditional_nll);
    }

    #[test]
    fn every_group_marginalized_when_the_subject_has_no_included_observations_at_all() {
        let (omega, pi) = (0.2, 0.15);
        let plan = single_eta_single_kappa_iv_plan(omega, pi);
        let rule = independent_dose_rule();
        let subject = subject_with_trailing_unobserved_occasions(0, 1);
        let schedule = build_subject_schedule(&rule, &subject).unwrap();
        assert_eq!(schedule.group_count(), 2);
        assert!(schedule
            .groups
            .iter()
            .all(|group| group.informativeness
                == OccasionInformativeness::StructurallyNonInformative));

        let result = evaluate_subject_occasion_aware_structural_marginalization(
            &plan,
            &subject,
            &rule,
            &schedule,
            1e-8,
            50,
            Default::default(),
        )
        .unwrap();
        assert_eq!(result.marginalized_groups, vec![0, 1]);
        assert_eq!(result.reduced_latent_dimension, 1);
        assert_eq!(result.full_latent_dimension, 3);
        assert_eq!(result.mode, vec![0.0, 0.0, 0.0]);
    }
}

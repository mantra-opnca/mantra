//! Shrinkage and empirical Bayes diagnostics for occasion-level kappa random effects under IOV
//! (issue #52 Stage 3, research toward Decision Gate 2).
//!
//! Every quantity here is read off data `evaluate_population_occasion_aware` already produced —
//! [`crate::occasion_population::OccasionSubjectEvaluation`]'s `mode`, `posterior_variance`, and
//! `kappa_coordinate_provenance` (issue #52 Stage 3's substrate, `crate::occasion_execution`,
//! `crate::block_elimination`, `crate::shrink_to_prior_mean`, `crate::composed_latent_treatment`).
//! There is no re-evaluation and no derivative with respect to `Π` here.
//!
//! `validation/iov/SHRINKAGE.md` names five candidate diagnostics for this stage: pooled,
//! per-index, posterior-variance, stratified, geometry-first. Only **posterior-variance** — the
//! direct occasion-level analogue of `crate::diagnostics::SubjectDiagnostic.individual_shrinkage_percent`
//! — is implemented here; the other four are separate landings toward Decision Gate 2.
//!
//! The one thing every candidate must get right, and the reason [`KappaCoordinateProvenance`] is
//! consulted at every step below rather than only at the edges: a
//! [`KappaCoordinateProvenance::Pinned`] coordinate's "posterior variance" is its *conditional
//! prior* variance (screening never evaluated data curvature there), and a
//! [`KappaCoordinateProvenance::Marginalized`] one has no posterior variance at all (it was never
//! part of any evaluated problem). Averaging either into the same population number as a freely
//! [`KappaCoordinateProvenance::Estimated`] coordinate would silently overstate how much the model
//! actually learned about that kappa dimension — the population-level rollup below keeps all three
//! counts and means separate rather than collapsing them into one shrinkage percentage.

use crate::occasion_execution::KappaCoordinateProvenance;
use crate::occasion_population::{OccasionPopulationEvaluation, OccasionSubjectOutcome};
use crate::occasions::{build_subject_schedule, OccasionInformativeness};
use mantra_data::SegmentedPopulation;
use mantra_model::ExecutableModelPlan;
use mantra_types::{MantraError, Result, SubjectId};

/// Which of Stage 3's five named candidates ([`validation/iov/SHRINKAGE.md`]) a report was
/// computed under. A report always states this explicitly rather than letting a caller assume
/// "the" shrinkage number — the same "state the expectation/treatment explicitly" requirement this
/// repo already applies to any FIM-adjacent quantity. Only [`Self::PosteriorVariance`] is
/// implemented so far; `Pooled`, `PerIndex`, `Stratified`, and `GeometryFirst` are separate
/// landings, added to this enum only once implemented (an unimplemented variant that silently
/// no-ops or panics would be worse than not having the variant at all).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KappaShrinkageCandidate {
    PosteriorVariance,
}

/// One occasion group's kappa diagnostic for one subject.
#[derive(Debug, Clone, PartialEq)]
pub struct OccasionSubjectKappaDiagnostic {
    pub subject: SubjectId,
    /// The group's index within this subject's own schedule (`OccasionGroup::index`), matching the
    /// latent-vector layout `crate::occasions::kappa_slot_map` uses.
    pub group: usize,
    pub label: String,
    pub informativeness: OccasionInformativeness,
    /// `kappa_ids.len()` values, in model order.
    pub kappa: Vec<f64>,
    /// One per kappa dimension, same order as `kappa`. `None` only for a
    /// [`KappaCoordinateProvenance::Marginalized`] coordinate — no posterior variance is fabricated
    /// for it. A [`KappaCoordinateProvenance::Pinned`] coordinate reports its conditional prior
    /// variance here, not a data-informed posterior; consult `provenance` to tell them apart.
    pub kappa_posterior_variance: Vec<Option<f64>>,
    pub provenance: Vec<KappaCoordinateProvenance>,
}

/// Population- and dimension-level rollup of the posterior-variance candidate for one kappa
/// dimension `l`. `mean_individual_shrinkage_percent` is `(1 - mean(posterior_variance)/Π_ll) *
/// 100` over [`KappaCoordinateProvenance::Estimated`] coordinates only — the exact analogue of
/// `crate::diagnostics::EtaShrinkage::mean_individual_shrinkage_percent`. Pinned coordinates get
/// their own separate mean (`pinned_mean_shrinkage_percent`), never folded into the same average:
/// a pinned coordinate's variance is a property of the prior and the identified coordinates alone,
/// not of what this subject's data said about `l`, so mixing the two would make the estimated
/// number's meaning depend on how much screening a policy happened to do.
#[derive(Debug, Clone, PartialEq)]
pub struct KappaShrinkage {
    pub name: String,
    /// `Π_ll`, the occasion-level population variance for this kappa dimension.
    pub population_variance: f64,
    pub estimated_count: usize,
    pub mean_individual_shrinkage_percent: f64,
    pub pinned_count: usize,
    /// `None` when no coordinate of this dimension was pinned anywhere in the population.
    pub pinned_mean_shrinkage_percent: Option<f64>,
    pub marginalized_count: usize,
}

/// Total kappa-coordinate counts by provenance, across every subject and dimension.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ProvenanceSummary {
    pub estimated: usize,
    pub pinned: usize,
    pub marginalized: usize,
}

/// The full occasion-level shrinkage/EBE report for one candidate (issue #52 Stage 3).
#[derive(Debug, Clone, PartialEq)]
pub struct OccasionPopulationDiagnostics {
    pub model_hash: String,
    pub candidate: KappaShrinkageCandidate,
    /// One entry per kappa dimension, in `occasion_block.kappa_ids` order.
    pub kappa_shrinkage: Vec<KappaShrinkage>,
    /// One entry per (subject, occasion group) that was actually evaluated; a failed subject
    /// contributes nothing here (its outcome carries the failure separately in `evaluation`).
    pub subjects: Vec<OccasionSubjectKappaDiagnostic>,
    pub provenance_summary: ProvenanceSummary,
}

/// Computes the occasion-level kappa shrinkage/EBE report for one candidate from an already-run
/// [`OccasionPopulationEvaluation`] (issue #52 Stage 3). Errs when the plan has no occasion-level
/// block, or when `population`'s subject count does not match `evaluation`'s — the two must come
/// from the same run, since this reads `evaluation`'s per-subject `mode`/`posterior_variance` back
/// against `population`'s own subject records purely to recover each group's structural label and
/// informativeness (`crate::occasions::build_subject_schedule`, deterministic from the timeline
/// alone, so this never re-derives anything the evaluation itself decided).
pub fn compute_occasion_population_diagnostics(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    model_hash: &str,
    evaluation: &OccasionPopulationEvaluation,
    candidate: KappaShrinkageCandidate,
) -> Result<OccasionPopulationDiagnostics> {
    match candidate {
        KappaShrinkageCandidate::PosteriorVariance => {}
    }

    let occasion_block = model.occasion_block.as_ref().ok_or_else(|| {
        MantraError::Validation(
            "compute_occasion_population_diagnostics needs an occasion-level block".into(),
        )
    })?;
    let eta_dim = model.eta_ids.len();
    let kappa_dim = occasion_block.kappa_ids.len();
    let rule = &occasion_block.rule;

    let mut ordered: Vec<_> = population.subjects.iter().collect();
    ordered.sort_by(|left, right| left.subject.cmp(&right.subject));
    if ordered.len() != evaluation.subjects.len() {
        return Err(MantraError::Validation(format!(
            "compute_occasion_population_diagnostics: population has {} subjects but evaluation \
has {} — they must come from the same evaluate_population_occasion_aware run",
            ordered.len(),
            evaluation.subjects.len()
        )));
    }

    let mut subjects = Vec::new();
    let mut estimated_variances: Vec<Vec<f64>> = vec![Vec::new(); kappa_dim];
    let mut pinned_variances: Vec<Vec<f64>> = vec![Vec::new(); kappa_dim];
    let mut marginalized_counts = vec![0usize; kappa_dim];
    let mut summary = ProvenanceSummary::default();

    for (subject_events, outcome) in ordered.iter().zip(&evaluation.subjects) {
        let OccasionSubjectOutcome::Evaluated(subject_eval) = outcome else {
            continue;
        };
        let schedule = build_subject_schedule(rule, subject_events)?;
        for group in &schedule.groups {
            let mut kappa = vec![0.0; kappa_dim];
            let mut kappa_posterior_variance = vec![None; kappa_dim];
            let mut provenance = Vec::with_capacity(kappa_dim);
            for l in 0..kappa_dim {
                let index = eta_dim + group.index * kappa_dim + l;
                kappa[l] = subject_eval.mode.get(index).copied().unwrap_or(f64::NAN);
                let entry_provenance = subject_eval
                    .kappa_coordinate_provenance
                    .get(index)
                    .copied()
                    .unwrap_or(KappaCoordinateProvenance::Marginalized);
                match entry_provenance {
                    KappaCoordinateProvenance::Estimated => {
                        let variance = subject_eval.posterior_variance[index];
                        kappa_posterior_variance[l] = Some(variance);
                        estimated_variances[l].push(variance);
                        summary.estimated += 1;
                    }
                    KappaCoordinateProvenance::Pinned {
                        conditional_prior_variance,
                    } => {
                        kappa_posterior_variance[l] = Some(conditional_prior_variance);
                        pinned_variances[l].push(conditional_prior_variance);
                        summary.pinned += 1;
                    }
                    KappaCoordinateProvenance::Marginalized => {
                        marginalized_counts[l] += 1;
                        summary.marginalized += 1;
                    }
                }
                provenance.push(entry_provenance);
            }
            subjects.push(OccasionSubjectKappaDiagnostic {
                subject: subject_events.subject.clone(),
                group: group.index,
                label: group.label.clone(),
                informativeness: group.informativeness,
                kappa,
                kappa_posterior_variance,
                provenance,
            });
        }
    }

    let mut kappa_shrinkage = Vec::with_capacity(kappa_dim);
    for (l, kappa_id) in occasion_block.kappa_ids.iter().enumerate() {
        let population_variance = occasion_block.pi[l][l];
        let estimated = &estimated_variances[l];
        let mean_individual_shrinkage_percent = if population_variance > 0.0
            && !estimated.is_empty()
        {
            let mean_posterior_variance = estimated.iter().sum::<f64>() / estimated.len() as f64;
            (1.0 - mean_posterior_variance / population_variance) * 100.0
        } else {
            0.0
        };
        let pinned = &pinned_variances[l];
        let pinned_mean_shrinkage_percent = if population_variance > 0.0 && !pinned.is_empty() {
            let mean_pinned_variance = pinned.iter().sum::<f64>() / pinned.len() as f64;
            Some((1.0 - mean_pinned_variance / population_variance) * 100.0)
        } else {
            None
        };
        kappa_shrinkage.push(KappaShrinkage {
            name: kappa_id.0.clone(),
            population_variance,
            estimated_count: estimated.len(),
            mean_individual_shrinkage_percent,
            pinned_count: pinned.len(),
            pinned_mean_shrinkage_percent,
            marginalized_count: marginalized_counts[l],
        });
    }

    Ok(OccasionPopulationDiagnostics {
        model_hash: model_hash.to_string(),
        candidate,
        kappa_shrinkage,
        subjects,
        provenance_summary: summary,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iov_test_support::subject_from;
    use crate::occasion_population::{
        evaluate_population_occasion_aware, OccasionPopulationSettings, OccasionPopulationTreatment,
    };
    use mantra_data::SubjectEvents;
    use mantra_model::{load_model_package, GenericOdeSolverPolicy};
    use serde_json::json;

    /// One-compartment IV model, `CL_i = CL * exp(ETA_CL [+ KAPPA])` when `coupled` (kappa shares
    /// eta's own parameter), else `V_i = V * exp(KAPPA)` (kappa on a parameter eta never touches) —
    /// the same coupled/decoupled placement contrast issue #52 Stage 2's RQ3 uses
    /// (`iov_variance_component_evidence.rs`'s `Placement::{SameParameter,DifferentParameter}`),
    /// built directly here (rather than imported, since that module is a binary example) following
    /// `crate::iov_test_support::iv_iov_plan`'s verified schema.
    fn iv_plan(coupled: bool, omega: f64, pi: f64) -> ExecutableModelPlan {
        let cl_i = if coupled {
            json!({"op": "multiply", "args": [
                {"op": "fixed", "id": "CL"},
                {"op": "exp", "arg": {"op": "add", "args": [
                    {"op": "random_effect", "id": "ETA_CL"},
                    {"op": "random_effect", "id": "KAPPA"}
                ]}}
            ]})
        } else {
            json!({"op": "multiply", "args": [
                {"op": "fixed", "id": "CL"},
                {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}
            ]})
        };
        let v_i = if coupled {
            json!({"op": "fixed", "id": "V"})
        } else {
            json!({"op": "multiply", "args": [
                {"op": "fixed", "id": "V"},
                {"op": "exp", "arg": {"op": "random_effect", "id": "KAPPA"}}
            ]})
        };
        let package = json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": "occasion-diagnostics-test-iv",
                "parameters": [
                    {"id": "CL", "value": 4.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                    {"id": "V", "value": 20.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                    {"id": "SIGMA", "value": 0.1, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
                ],
                "random_effects": [
                    {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[omega * omega]]},
                    {
                        "id": "IOV", "effects": ["KAPPA"], "covariance": [[pi * pi]],
                        "level": {"occasion": {
                            "trigger": {"kind": "dose"},
                            "sharing": {"mode": "independent"},
                            "before_first_boundary": "own_occasion"
                        }}
                    }
                ],
                "individual_parameters": [
                    {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": cl_i},
                    {"id": "V_i", "unit": {"symbol": "L"}, "expression": v_i}
                ],
                "components": [
                    {"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                     "clearance": "CL_i", "volume": "V_i"}
                ],
                "endpoints": [
                    {"id": "DV", "component": "PK", "prediction": "central_concentration",
                     "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA"}}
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

    /// Four richly-sampled every-dose IV occasions, every occasion directly observed.
    fn rich_subject() -> SubjectEvents {
        let mut records = Vec::new();
        for occasion in 0..4 {
            let start = 12.0 * occasion as f64;
            records.push((start, Some(100.0)));
            records.extend((1..=4).map(|i| (start + 2.0 * i as f64, None)));
        }
        subject_from(&records, 1.0)
    }

    fn population(subjects: Vec<SubjectEvents>) -> SegmentedPopulation {
        SegmentedPopulation {
            total_records: subjects.iter().map(|s| s.events.len()).sum(),
            subjects,
            declarations: Default::default(),
        }
    }

    fn renamed(mut subject: SubjectEvents, name: &str) -> SubjectEvents {
        subject.subject = mantra_types::SubjectId(name.into());
        for record in &mut subject.events {
            record.subject = subject.subject.clone();
        }
        subject
    }

    fn evaluate_joint(
        model: &ExecutableModelPlan,
        pop: &SegmentedPopulation,
    ) -> OccasionPopulationEvaluation {
        evaluate_population_occasion_aware(
            model,
            pop,
            &OccasionPopulationSettings {
                treatment: OccasionPopulationTreatment::JointLaplace,
                tolerance: 1e-6,
                max_iterations: 100,
                generic_ode_solver: GenericOdeSolverPolicy::default(),
                population_carry_over_budget: None,
            },
        )
        .unwrap()
    }

    /// Issue #52 Stage 3: on a coupled (kappa-on-CL) design, posterior-variance shrinkage should be
    /// meaningfully lower (more information retained about kappa) than on the same subject with
    /// kappa decoupled from eta's own parameter (kappa-on-V, while eta stays on CL) — the subject's
    /// clearance-driven concentration profile lets a coupled kappa borrow information CL's own
    /// posterior curvature carries, which a decoupled kappa cannot. Uses `joint_laplace`
    /// (`OccasionPopulationTreatment::JointLaplace`) so every coordinate is
    /// [`KappaCoordinateProvenance::Estimated`] and the comparison isolates the coupling effect
    /// from screening/marginalization.
    #[test]
    fn posterior_variance_shrinkage_differs_between_coupled_and_decoupled_placement() {
        let coupled_model = iv_plan(true, 0.3, 0.3);
        let decoupled_model = iv_plan(false, 0.3, 0.3);
        let pop = population(vec![rich_subject()]);

        let coupled_eval = evaluate_joint(&coupled_model, &pop);
        let decoupled_eval = evaluate_joint(&decoupled_model, &pop);
        let coupled_report = compute_occasion_population_diagnostics(
            &coupled_model,
            &pop,
            "coupled",
            &coupled_eval,
            KappaShrinkageCandidate::PosteriorVariance,
        )
        .unwrap();
        let decoupled_report = compute_occasion_population_diagnostics(
            &decoupled_model,
            &pop,
            "decoupled",
            &decoupled_eval,
            KappaShrinkageCandidate::PosteriorVariance,
        )
        .unwrap();

        assert_eq!(coupled_report.provenance_summary.pinned, 0);
        assert_eq!(coupled_report.provenance_summary.marginalized, 0);
        assert_eq!(coupled_report.provenance_summary.estimated, 4);
        assert_eq!(decoupled_report.provenance_summary.estimated, 4);

        let coupled_shrinkage = coupled_report.kappa_shrinkage[0].mean_individual_shrinkage_percent;
        let decoupled_shrinkage =
            decoupled_report.kappa_shrinkage[0].mean_individual_shrinkage_percent;
        assert!(
            coupled_shrinkage < decoupled_shrinkage - 1.0,
            "kappa-on-CL should shrink less (retain more information) than kappa-on-V, since it \
shares eta's own posterior curvature: coupled {coupled_shrinkage} vs decoupled {decoupled_shrinkage}"
        );
    }

    /// A subject dosed-and-sampled once, then dosed twice more with no further observations,
    /// marginalizes the trailing two occasion groups (issue #52 Stage 2's
    /// `structural_marginalization`, `crate::occasions::OccasionInformativeness::StructurallyNonInformative`)
    /// under the composed treatment. Those coordinates must report `kappa_posterior_variance:
    /// None`, never a fabricated 0/100, and must be counted under `marginalized`, not `estimated`.
    #[test]
    fn marginalized_groups_report_no_posterior_variance() {
        use crate::composed_latent_treatment::ComposedLatentTreatmentPolicy;

        let model = iv_plan(true, 0.3, 0.3);
        let subject = subject_from(
            &[
                (0.0, Some(100.0)),
                (1.0, None),
                (4.0, None),
                (8.0, None),
                (48.0, Some(100.0)),
                (96.0, Some(100.0)),
            ],
            1.0,
        );
        let pop = population(vec![subject]);
        let evaluation = evaluate_population_occasion_aware(
            &model,
            &pop,
            &OccasionPopulationSettings {
                treatment: OccasionPopulationTreatment::Composed(
                    ComposedLatentTreatmentPolicy::production(),
                ),
                tolerance: 1e-6,
                max_iterations: 100,
                generic_ode_solver: GenericOdeSolverPolicy::default(),
                population_carry_over_budget: None,
            },
        )
        .unwrap();
        let report = compute_occasion_population_diagnostics(
            &model,
            &pop,
            "marginalized",
            &evaluation,
            KappaShrinkageCandidate::PosteriorVariance,
        )
        .unwrap();

        assert!(
            report.provenance_summary.marginalized > 0,
            "this design should marginalize the trailing unsampled occasions"
        );
        let marginalized_entries: Vec<_> = report
            .subjects
            .iter()
            .filter(|entry| {
                entry
                    .provenance
                    .iter()
                    .any(|p| matches!(p, KappaCoordinateProvenance::Marginalized))
            })
            .collect();
        assert!(!marginalized_entries.is_empty());
        for entry in marginalized_entries {
            for (variance, provenance) in
                entry.kappa_posterior_variance.iter().zip(&entry.provenance)
            {
                if matches!(provenance, KappaCoordinateProvenance::Marginalized) {
                    assert!(
                        variance.is_none(),
                        "a marginalized coordinate must report no posterior variance, got {variance:?}"
                    );
                }
            }
        }
    }

    /// A population/evaluation subject-count mismatch is a caller error (mixing two different
    /// runs), not a silently wrong report.
    #[test]
    fn mismatched_population_and_evaluation_is_rejected() {
        let model = iv_plan(true, 0.3, 0.3);
        let one_subject = population(vec![renamed(rich_subject(), "s1")]);
        let two_subjects = population(vec![
            renamed(rich_subject(), "s1"),
            renamed(rich_subject(), "s2"),
        ]);
        let evaluation = evaluate_joint(&model, &two_subjects);
        let result = compute_occasion_population_diagnostics(
            &model,
            &one_subject,
            "mismatch",
            &evaluation,
            KappaShrinkageCandidate::PosteriorVariance,
        );
        assert!(result.is_err());
    }
}

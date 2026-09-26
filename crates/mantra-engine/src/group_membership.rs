//! Cross-subject group-membership resolution (issue #81 axis 1): resolving *which subjects share
//! a group-level random effect's draw*, against a real population. `ExecutableModelPlan::
//! group_chain` only carries the compiled block structure (effect ids, covariance, covariate/
//! parent topology) — it says nothing about which subjects belong to which group. That is a
//! per-population, per-subject question, resolved here the same way `covariates::
//! resolve_subject_categorical_covariates` resolves an ordinary declared categorical covariate
//! (reused, not reinvented — issues #219/#220's own "which group is this subject in" mechanism),
//! plus the genuinely new part: validating a chain's cross-subject consistency (every subject
//! sharing a child-tier label must resolve the same parent-tier label — a site can't belong to two
//! different studies depending on which subject you ask) and that every subject resolves every
//! declared tier at all. An unresolved group key is a hard reject, never a silent singleton group
//! — matching the "declared, never inferred" idiom issues #60/#206 established. A group of size
//! one (e.g. a trial with a single arm) is legal: the natural limiting case, identical in effect to
//! no grouping for that subject.

use std::collections::{BTreeMap, BTreeSet};

use mantra_data::{
    DeclaredValueType, EventDeclarations, MissingnessDeclaration, SegmentedPopulation,
};
use mantra_model::{ExecutableModelPlan, SemanticId};
use mantra_types::{MantraError, Result, SubjectId};

use crate::covariates::resolve_subject_categorical_covariates;

/// Resolved group membership for a compiled `group_chain` against a real population (issue #81
/// axis 1). Empty for every model without a group-level block, the same "provable no-op" shape
/// `ExecutableModelPlan::group_chain` itself follows.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct GroupMembership {
    /// One resolved label per tier, index-aligned with `plan.group_chain` (most-specific tier
    /// first, in that field's own declaration order — not necessarily parent-before-child), for
    /// every subject in the population.
    pub subject_group_path: BTreeMap<SubjectId, Vec<String>>,
    /// Distinct resolved labels seen for each tier, in first-seen order (stable, not sorted) —
    /// index-aligned with `plan.group_chain`.
    pub tier_labels: Vec<Vec<String>>,
}

/// Resolves `plan.group_chain` against `population`, validating every tier's covariate is a
/// declared, time-invariant categorical covariate with forbidden missingness, that every subject
/// resolves every tier, and that the chain's cross-subject topology is consistent. Returns
/// `Ok(GroupMembership::default())` when the plan declares no group-level block.
pub fn resolve_group_membership(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
) -> Result<GroupMembership> {
    if plan.group_chain.is_empty() {
        return Ok(GroupMembership::default());
    }
    for tier in &plan.group_chain {
        validate_group_covariate_declaration(&tier.covariate, &population.declarations)?;
    }

    let mut subject_group_path: BTreeMap<SubjectId, Vec<String>> = BTreeMap::new();
    let mut tier_labels: Vec<Vec<String>> = vec![Vec::new(); plan.group_chain.len()];
    let mut tier_label_seen: Vec<BTreeSet<String>> = vec![BTreeSet::new(); plan.group_chain.len()];
    // parent_by_child[tier index][this tier's resolved label] = the resolved parent-tier label
    // every subject sharing that label must agree on.
    let mut parent_by_child: Vec<BTreeMap<String, String>> =
        vec![BTreeMap::new(); plan.group_chain.len()];

    for subject in &population.subjects {
        let resolved = resolve_subject_categorical_covariates(subject);
        let mut path = Vec::with_capacity(plan.group_chain.len());
        for (index, tier) in plan.group_chain.iter().enumerate() {
            let Some(label) = resolved.get(&tier.covariate) else {
                return Err(MantraError::Validation(format!(
                    "subject {} has no resolved value for group-level random effect covariate \
                     '{}' (issue #81 axis 1): every subject must resolve every declared group \
                     tier, with no silent singleton-group fallback",
                    subject.subject.0, tier.covariate.0
                )));
            };
            if tier_label_seen[index].insert(label.clone()) {
                tier_labels[index].push(label.clone());
            }
            path.push(label.clone());
        }
        for (index, tier) in plan.group_chain.iter().enumerate() {
            let Some(parent_covariate) = &tier.parent else {
                continue;
            };
            let parent_index = plan
                .group_chain
                .iter()
                .position(|candidate| &candidate.covariate == parent_covariate)
                .expect("group_blocks() validated every parent reference resolves to a declared group block");
            let child_label = path[index].clone();
            let parent_label = path[parent_index].clone();
            match parent_by_child[index].entry(child_label.clone()) {
                std::collections::btree_map::Entry::Vacant(entry) => {
                    entry.insert(parent_label);
                }
                std::collections::btree_map::Entry::Occupied(entry) => {
                    if *entry.get() != parent_label {
                        return Err(MantraError::Validation(format!(
                            "group-level random effect chain is inconsistent (issue #81 axis 1): \
                             covariate '{}' value '{}' resolves to parent covariate '{}' value \
                             '{}' for subject {}, but to '{}' for another subject sharing the \
                             same '{}' value",
                            tier.covariate.0,
                            child_label,
                            parent_covariate.0,
                            parent_label,
                            subject.subject.0,
                            entry.get(),
                            tier.covariate.0
                        )));
                    }
                }
            }
        }
        subject_group_path.insert(subject.subject.clone(), path);
    }

    Ok(GroupMembership {
        subject_group_path,
        tier_labels,
    })
}

/// Rejects, by name, a group-bearing plan with more than one declared tier or any `parent`
/// reference (issue #81 axis 1 phase 4b-ii+). No production population-objective/information/fit
/// entry point has evidence above a single (non-chained) group tier yet: the profiled two-level
/// Laplace estimator phase 4a/4a-ii validated is exactly two levels deep (subject `eta` under one
/// shared group `kappa_g`), and nothing has characterized a third level's own bias behavior. A
/// no-op when `plan.group_chain` is empty or already exactly one unparented tier.
pub fn require_single_group_tier(plan: &ExecutableModelPlan, entry_point: &str) -> Result<()> {
    if plan.group_chain.len() > 1 || plan.group_chain.iter().any(|tier| tier.parent.is_some()) {
        return Err(MantraError::Unsupported(format!(
            "{entry_point} does not support a chained (multi-tier or parented) group-level \
             random-effect block (issue #81 axis 1 phase 4b-ii+): only a single, unparented group \
             tier is supported"
        )));
    }
    Ok(())
}

/// A group-level tier's covariate must be a declared, time-invariant categorical covariate with
/// forbidden missingness (issues #219/#220's own precedent): a group key must fully resolve for
/// every subject and cannot itself vary within a subject's own record — a series-backed
/// (time-varying) categorical covariate is rejected by name, since group membership must be
/// subject-constant.
fn validate_group_covariate_declaration(
    covariate: &SemanticId,
    declarations: &EventDeclarations,
) -> Result<()> {
    let name = covariate.0.as_str();
    match declarations.covariate(name) {
        Some(declaration) => {
            if !matches!(declaration.value, DeclaredValueType::Categorical { .. }) {
                return Err(MantraError::Validation(format!(
                    "group-level random effect covariate '{name}' is declared but is not \
                     categorical"
                )));
            }
            if declaration.missingness != MissingnessDeclaration::Forbidden {
                return Err(MantraError::Validation(format!(
                    "group-level random effect covariate '{name}' is declared with \
                     non-forbidden missingness; a group key must fully resolve for every \
                     subject (issue #81 axis 1)"
                )));
            }
            Ok(())
        }
        None => {
            if declarations.series(name).is_some() {
                return Err(MantraError::Unsupported(format!(
                    "group-level random effect covariate '{name}' is declared as a time-varying \
                     series; group membership must be subject-constant (issue #81 axis 1)"
                )));
            }
            Err(MantraError::Validation(format!(
                "group-level random effect covariate '{name}' is read by a group-level \
                 random-effect block but the event document declares no such covariate"
            )))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_data::{
        CovariateDeclaration, EventKind, EventRecord, SeriesDeclaration, SeriesValue, SubjectEvents,
    };
    use mantra_model::{
        CompiledGroupTier, Endpoint, Expression, IndividualParameter, ObservationLikelihood,
        ParameterDomain, ParameterRole, PopulationParameter, PredictionSource, RandomEffectBlock,
        RandomEffectLevel, ScientificModel, StructuralComponent, Unit,
    };

    fn record(subject: &str, source_row: usize, covariate: &str, level: &str) -> EventRecord {
        EventRecord {
            endpoint: None,
            subject: SubjectId(subject.into()),
            time: 0.0,
            order: None,
            source_row,
            event: EventKind::CovariateValue {
                covariate: covariate.into(),
                value: Some(SeriesValue::Level(level.into())),
                missing: None,
            },
        }
    }

    fn categorical_declaration(id: &str, levels: &[&str]) -> CovariateDeclaration {
        CovariateDeclaration {
            id: id.into(),
            value: DeclaredValueType::Categorical {
                levels: levels.iter().map(|level| (*level).into()).collect(),
            },
            missingness: MissingnessDeclaration::Forbidden,
        }
    }

    /// A minimal compiled plan carrying one group-level block on covariate `SITE`, unused by any
    /// individual parameter (mirroring `mantra_model`'s own synthetic group-block test fixtures) —
    /// real enough to exercise `resolve_group_membership` against a genuine `ExecutableModelPlan`.
    fn plan_with_group_chain(tiers: &[(&str, Option<&str>)]) -> ExecutableModelPlan {
        let random_effects = std::iter::once(RandomEffectBlock {
            id: SemanticId("IIV".into()),
            effects: vec![SemanticId("ETA_CL".into())],
            covariance: vec![vec![0.09]],
            level: RandomEffectLevel::Subject,
            same: Vec::new(),
        })
        .chain(tiers.iter().map(|(covariate, parent)| RandomEffectBlock {
            id: SemanticId(format!("IOG_{covariate}")),
            effects: vec![SemanticId(format!("KAPPA_{covariate}"))],
            covariance: vec![vec![0.01]],
            level: RandomEffectLevel::Group {
                covariate: SemanticId((*covariate).into()),
                parent: parent.map(|id| SemanticId(id.into())),
            },
            same: Vec::new(),
        }))
        .collect();
        let model = ScientificModel {
            id: SemanticId("group-membership-test".into()),
            parameters: vec![PopulationParameter {
                id: SemanticId("CL".into()),
                value: 4.0,
                unit: Unit::new("L/h").unwrap(),
                domain: ParameterDomain::Positive,
                role: ParameterRole::Structural,
            }],
            random_effects,
            individual_parameters: vec![IndividualParameter {
                id: SemanticId("CL_i".into()),
                unit: Unit::new("L/h").unwrap(),
                expression: Expression::Multiply {
                    args: vec![
                        Expression::Fixed {
                            id: SemanticId("CL".into()),
                        },
                        Expression::Exp {
                            arg: Box::new(Expression::RandomEffect {
                                id: SemanticId("ETA_CL".into()),
                            }),
                        },
                    ],
                },
            }],
            components: vec![StructuralComponent::OneCompartmentLinear {
                id: SemanticId("PK".into()),
                administration: mantra_model::AdministrationRoute::IvBolus,
                clearance: SemanticId("CL_i".into()),
                volume: SemanticId("CL_i".into()),
                absorption_rate: None,
                initial_state: BTreeMap::new(),
            }],
            endpoints: vec![Endpoint {
                id: SemanticId("DV".into()),
                component: SemanticId("PK".into()),
                prediction: PredictionSource::CentralConcentration,
                likelihood: ObservationLikelihood::AdditiveNormal {
                    sigma_add: SemanticId("SIGMA".into()),
                },
            }],
            covariates: Vec::new(),
            iov_lumped: Vec::new(),
            random_effect_transforms: Vec::new(),
            residual_effects: Vec::new(),
            dose_values: None,
            population_mixture: None,
            gauss_hermite_cohort: None,
        };
        // SIGMA is read by the endpoint but not declared as a parameter above deliberately would
        // fail compile(); declare it too.
        let mut model = model;
        model.parameters.push(PopulationParameter {
            id: SemanticId("SIGMA".into()),
            value: 1.0,
            unit: Unit::new("mg/L").unwrap(),
            domain: ParameterDomain::Nonnegative,
            role: ParameterRole::Residual,
        });
        model.compile().unwrap()
    }

    fn population_with_covariates(
        subjects: &[(&str, &[(&str, &str)])],
        declared_covariates: &[&str],
    ) -> SegmentedPopulation {
        let subjects_vec = subjects
            .iter()
            .map(|(subject, covariates)| SubjectEvents {
                subject: SubjectId((*subject).into()),
                events: covariates
                    .iter()
                    .enumerate()
                    .map(|(row, (covariate, level))| record(subject, row, covariate, level))
                    .collect(),
            })
            .collect();
        let declarations = EventDeclarations {
            covariates: declared_covariates
                .iter()
                .map(|id| categorical_declaration(id, &["S1", "S2", "T1", "T2"]))
                .collect(),
            ..EventDeclarations::default()
        };
        SegmentedPopulation {
            subjects: subjects_vec,
            total_records: subjects.iter().map(|(_, c)| c.len()).sum(),
            declarations,
        }
    }

    #[test]
    fn empty_group_chain_resolves_trivially() {
        let plan = plan_with_group_chain(&[]);
        assert!(plan.group_chain.is_empty());
        let population = population_with_covariates(&[("s1", &[])], &[]);
        let membership = resolve_group_membership(&plan, &population).unwrap();
        assert_eq!(membership, GroupMembership::default());
    }

    #[test]
    fn two_tier_chain_resolves_correctly_for_a_consistent_population() {
        // SITE's parent is STUDY (a site belongs to exactly one study; several sites may share a
        // study) -- s3 has a different SITE from s1/s2 but the same STUDY, which is legal: only
        // "same SITE implies same STUDY" is enforced, never the reverse.
        let plan = plan_with_group_chain(&[("SITE", Some("STUDY")), ("STUDY", None)]);
        let population = population_with_covariates(
            &[
                ("s1", &[("SITE", "S1"), ("STUDY", "T1")]),
                ("s2", &[("SITE", "S1"), ("STUDY", "T1")]),
                ("s3", &[("SITE", "S2"), ("STUDY", "T1")]),
            ],
            &["SITE", "STUDY"],
        );
        let membership = resolve_group_membership(&plan, &population).unwrap();
        assert_eq!(
            membership.subject_group_path[&SubjectId("s1".into())],
            vec!["S1".to_string(), "T1".to_string()]
        );
        assert_eq!(
            membership.subject_group_path[&SubjectId("s3".into())],
            vec!["S2".to_string(), "T1".to_string()]
        );
        assert_eq!(membership.tier_labels[0], vec!["S1", "S2"]);
        assert_eq!(membership.tier_labels[1], vec!["T1"]);
    }

    #[test]
    fn a_subject_missing_the_covariate_is_rejected_by_name() {
        let plan = plan_with_group_chain(&[("SITE", None)]);
        let population = population_with_covariates(&[("s1", &[])], &["SITE"]);
        let error = resolve_group_membership(&plan, &population).unwrap_err();
        assert!(
            error.to_string().contains("no resolved value") && error.to_string().contains("SITE"),
            "{error}"
        );
    }

    #[test]
    fn a_series_backed_covariate_reference_is_rejected_by_name() {
        let plan = plan_with_group_chain(&[("SITE", None)]);
        let mut population = population_with_covariates(&[("s1", &[])], &[]);
        population.declarations.series = vec![SeriesDeclaration {
            id: "SITE".into(),
            value: DeclaredValueType::Categorical {
                levels: vec!["S1".into()],
            },
            missingness: MissingnessDeclaration::Forbidden,
        }];
        let error = resolve_group_membership(&plan, &population).unwrap_err();
        assert!(error.to_string().contains("time-varying series"), "{error}");
    }

    #[test]
    fn an_undeclared_covariate_is_rejected_by_name() {
        let plan = plan_with_group_chain(&[("SITE", None)]);
        let population = population_with_covariates(&[("s1", &[])], &[]);
        let error = resolve_group_membership(&plan, &population).unwrap_err();
        assert!(
            error.to_string().contains("declares no such covariate"),
            "{error}"
        );
    }

    #[test]
    fn an_inconsistent_chain_is_rejected_by_name() {
        // Same SITE (S1) but a different STUDY across subjects -- a site can't belong to two
        // different studies depending on which subject you ask.
        let plan = plan_with_group_chain(&[("SITE", Some("STUDY")), ("STUDY", None)]);
        let population = population_with_covariates(
            &[
                ("s1", &[("SITE", "S1"), ("STUDY", "T1")]),
                ("s2", &[("SITE", "S1"), ("STUDY", "T2")]),
            ],
            &["SITE", "STUDY"],
        );
        let error = resolve_group_membership(&plan, &population).unwrap_err();
        assert!(error.to_string().contains("inconsistent"), "{error}");
    }

    #[test]
    fn a_size_one_group_is_legal() {
        let plan = plan_with_group_chain(&[("SITE", None)]);
        let population = population_with_covariates(&[("s1", &[("SITE", "S1")])], &["SITE"]);
        let membership = resolve_group_membership(&plan, &population).unwrap();
        assert_eq!(membership.tier_labels[0], vec!["S1"]);
    }

    #[test]
    fn require_single_group_tier_passes_for_no_group_and_one_unparented_tier() {
        require_single_group_tier(&plan_with_group_chain(&[]), "test").unwrap();
        require_single_group_tier(&plan_with_group_chain(&[("SITE", None)]), "test").unwrap();
    }

    #[test]
    fn require_single_group_tier_rejects_a_chained_model_by_name() {
        let plan = plan_with_group_chain(&[("SITE", Some("STUDY")), ("STUDY", None)]);
        let error = require_single_group_tier(&plan, "some_entry_point").unwrap_err();
        assert!(error.to_string().contains("some_entry_point"), "{error}");
        assert!(error.to_string().contains("chained"), "{error}");
    }

    #[test]
    fn compiled_group_tier_fields_survive_compilation() {
        let plan = plan_with_group_chain(&[("SITE", None)]);
        assert_eq!(
            plan.group_chain,
            vec![CompiledGroupTier {
                group_effect_ids: vec![SemanticId("KAPPA_SITE".into())],
                sigma_group: vec![vec![0.01]],
                covariate: SemanticId("SITE".into()),
                parent: None,
            }]
        );
    }
}

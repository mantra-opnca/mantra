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
///
/// Superseded by [`require_connected_group_tree`] at every entry point issue #81 axis 1 item D1
/// promotes to genuine multi-tier support: the item D1/RQ6 decision-gate sweep found the 3-tier
/// profiled estimator's middle-tier bias does *not* shrink with more studies the way the
/// single-tier case's own bias did (`validation/nested_random_effects/README.md`'s RQ6 extension),
/// but the user chose to proceed with a documented caveat rather than hold at depth 1. Kept here,
/// still called by the handful of entry points item D1 does not yet reach (a chained/multi-tier
/// combination with occasion/period, and the group+occasion "item C" modules, both still
/// single-tier-scoped extensions of their own).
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

/// Rejects, by name, a group-bearing plan whose `group_chain` is not a single tree rooted at
/// exactly one unparented tier (issue #81 axis 1 item D1 production support). `group_blocks()`
/// already validates each declared block's parent resolves and the chain is acyclic, but it does
/// *not* rule out a **forest** — two or more independent, unrelated root tiers (e.g. an
/// unparented `STUDY` block and a wholly separate unparented `REGION` block with no relation to
/// it). A forest is a *crossed*, not nested, random-effects design: a subject can combine root-tree
/// memberships in arbitrary crossed ways (subject in `STUDY_A`/`REGION_X`, another in
/// `STUDY_A`/`REGION_Y`), so the population no longer partitions into independent top-level units
/// the way a single tree does — a fundamentally different (and much harder) elimination problem,
/// out of scope here and rejected by name rather than silently mishandled. A no-op when
/// `plan.group_chain` is empty.
///
/// Depth and branching within one tree are both unrestricted (the compiled plan and
/// `resolve_group_membership` are already depth/branching-general) — only the *evidence* is
/// narrower than what this guard allows structurally: item D1/RQ6 characterizes a single linear
/// chain (subject -> site -> study) up to 3 tiers. A branching tree (one tier with more than one
/// child) or a chain deeper than 3 tiers compiles and executes, but its own bias behavior is
/// uncharacterized — see `validation/nested_random_effects/README.md`'s "Known limitations".
pub fn require_connected_group_tree(plan: &ExecutableModelPlan, entry_point: &str) -> Result<()> {
    let roots = plan
        .group_chain
        .iter()
        .filter(|tier| tier.parent.is_none())
        .count();
    if roots > 1 {
        return Err(MantraError::Unsupported(format!(
            "{entry_point} does not support a group-level random-effect forest (issue #81 axis 1 \
             item D1): {roots} unparented group tiers were declared, but only a single tree \
             (one root tier, every other tier reachable from it by parent references) is \
             supported — a forest is a crossed, not nested, random-effects design"
        )));
    }
    Ok(())
}

/// The root tier's index in `plan.group_chain` (the unique unparented tier a validated
/// [`require_connected_group_tree`] plan has) — `None` for an empty `group_chain`.
pub fn group_chain_root_tier(plan: &ExecutableModelPlan) -> Option<usize> {
    plan.group_chain
        .iter()
        .position(|tier| tier.parent.is_none())
}

/// One connected top-level unit of a (possibly multi-tier) `group_chain` (issue #81 axis 1 item
/// D1): every subject sharing the same root-tier label, plus the "hub layout" needed to assemble
/// their joint conditional-mode Hessian — one contiguous slot per *distinct instance* of every
/// tier reachable within this unit (not one slot per *tier*: a study with 4 sites needs 4 site-tier
/// slots, one root-tier slot). A single, unparented tier degenerates to exactly one instance slot
/// per unit (today's shape), bit-for-bit.
#[derive(Debug, Clone, PartialEq)]
pub struct GroupChainUnit {
    pub root_label: String,
    pub subject_ids: Vec<SubjectId>,
    /// `(tier_index, label) -> hub offset`, one entry per distinct `(tier, label)` pair any member
    /// subject of this unit resolves to, each occupying `plan.group_chain[tier_index].group_effect_
    /// ids.len()` contiguous hub coordinates starting at that offset. Deterministically ordered by
    /// `(tier_index, label)` (a `BTreeMap`), not by first-seen order — internal to this layout, so
    /// any deterministic order is fine as long as gather/scatter agree, which keying off the same
    /// map guarantees.
    pub offsets: BTreeMap<(usize, String), usize>,
    /// Total hub width: `Σ` over every distinct `(tier, label)` pair above of that tier's own
    /// `group_effect_ids.len()`.
    pub hub_dimension: usize,
}

impl GroupChainUnit {
    /// This unit's own hub offset for `(tier_index, label)` — every subject in this unit is
    /// guaranteed (by `resolve_group_membership`'s own parent-consistency validation) to resolve
    /// only labels this unit's layout already contains, so callers may `.expect()` this.
    pub fn offset(&self, tier_index: usize, label: &str) -> Option<usize> {
        self.offsets.get(&(tier_index, label.to_string())).copied()
    }
}

/// The group effects of one top-level unit, and where each member's own are among them (issue
/// #512): the unit's hub holds the effects of every `(tier, group)` its members belong to once, and
/// a member reads those of its own path, in the plan's tier order. With one tier the hub is the
/// group's own effects and every member reads all of them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnitHub {
    /// How many coordinates the hub has.
    pub dimension: usize,
    /// `(offset in the hub, tier)` of every group in the hub, by offset.
    pub groups: Vec<(usize, usize)>,
    /// Per member, the hub coordinate of each of its `group_dimension()` group effects.
    places: Vec<Vec<usize>>,
}

impl UnitHub {
    /// The hub of a plan with one group tier, or with none, shared by `members` subjects.
    pub fn single_tier(plan: &ExecutableModelPlan, members: usize) -> Self {
        let dimension = plan.group_dimension();
        Self {
            dimension,
            groups: if dimension > 0 {
                vec![(0, 0)]
            } else {
                Vec::new()
            },
            places: vec![(0..dimension).collect(); members],
        }
    }

    /// The hub of `unit`, for its `members` in the order its joint mode holds them.
    pub fn of_unit(
        plan: &ExecutableModelPlan,
        unit: &GroupChainUnit,
        membership: &GroupMembership,
        members: &[&mantra_data::SubjectEvents],
    ) -> Result<Self> {
        let mut groups: Vec<(usize, usize)> = unit
            .offsets
            .iter()
            .map(|((tier, _), offset)| (*offset, *tier))
            .collect();
        groups.sort_unstable();
        let places = members
            .iter()
            .map(|member| {
                let path = membership
                    .subject_group_path
                    .get(&member.subject)
                    .ok_or_else(|| {
                        MantraError::Validation(format!(
                            "subject {} has no resolved group path",
                            member.subject.0
                        ))
                    })?;
                let mut places = Vec::with_capacity(plan.group_dimension());
                for (tier, (block, label)) in plan.group_chain.iter().zip(path).enumerate() {
                    let start = unit.offset(tier, label).ok_or_else(|| {
                        MantraError::Validation(format!(
                            "subject {} belongs to group '{label}', which unit '{}' does not hold",
                            member.subject.0, unit.root_label
                        ))
                    })?;
                    places.extend(start..start + block.group_effect_ids.len());
                }
                Ok(places)
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            dimension: unit.hub_dimension,
            groups,
            places,
        })
    }

    /// The hub coordinate of each of a member's group effects.
    pub fn places(&self, member: usize) -> &[usize] {
        &self.places[member]
    }

    /// A member's own group effects, read from a latent vector that starts with the hub.
    pub fn effects_of(&self, member: usize, latent: &[f64]) -> Vec<f64> {
        self.places[member].iter().map(|at| latent[*at]).collect()
    }

    /// The tier whose group starts at `offset`.
    pub(crate) fn tier_at(&self, offset: usize) -> usize {
        self.groups
            .iter()
            .find(|(at, _)| *at == offset)
            .expect("a hub's prior blocks start where its groups do")
            .1
    }
}

/// Partitions a validated (single-tree) `group_chain`'s membership into one [`GroupChainUnit`] per
/// distinct root-tier label, each carrying the hub layout its own joint mode search needs. Requires
/// [`require_connected_group_tree`] to have already accepted `plan` — panics (via the root-index
/// `expect`) otherwise, since an unvalidated forest has no single well-defined root.
pub fn group_chain_units(
    plan: &ExecutableModelPlan,
    membership: &GroupMembership,
) -> Vec<GroupChainUnit> {
    if plan.group_chain.is_empty() {
        return Vec::new();
    }
    let root_tier = group_chain_root_tier(plan)
        .expect("require_connected_group_tree validated exactly one root tier");
    let mut by_root: BTreeMap<String, Vec<SubjectId>> = BTreeMap::new();
    for (subject, path) in &membership.subject_group_path {
        by_root
            .entry(path[root_tier].clone())
            .or_default()
            .push(subject.clone());
    }
    by_root
        .into_iter()
        .map(|(root_label, subject_ids)| {
            let mut offsets: BTreeMap<(usize, String), usize> = BTreeMap::new();
            let mut hub_dimension = 0;
            for subject in &subject_ids {
                let path = &membership.subject_group_path[subject];
                for (tier_index, label) in path.iter().enumerate() {
                    offsets
                        .entry((tier_index, label.clone()))
                        .or_insert_with(|| {
                            let offset = hub_dimension;
                            hub_dimension += plan.group_chain[tier_index].group_effect_ids.len();
                            offset
                        });
                }
            }
            GroupChainUnit {
                root_label,
                subject_ids,
                offsets,
                hub_dimension,
            }
        })
        .collect()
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
            record_values: Default::default(),
            nominal_time: None,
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
            covariance_cholesky: None,
            structure: None,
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
            covariance_cholesky: None,
            structure: None,
        }))
        .collect();
        let model = ScientificModel {
            unit_definitions: None,
            parameter_relations: Vec::new(),
            model_events: Vec::new(),
            model_event_registers: Vec::new(),
            hidden_markov_chains: Vec::new(),
            networks: Vec::new(),
            spatial_fields: Vec::new(),
            id: SemanticId("group-membership-test".into()),
            parameters: vec![
                PopulationParameter {
                    id: SemanticId("CL".into()),
                    value: 4.0,
                    unit: Unit::new("L/h").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("V".into()),
                    value: 20.0,
                    unit: Unit::new("L").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
            ],
            random_effects,
            individual_parameters: vec![
                IndividualParameter {
                    id: SemanticId("V_i".into()),
                    unit: Unit::new("L").unwrap(),
                    expression: Expression::Fixed {
                        id: SemanticId("V".into()),
                    },
                },
                IndividualParameter {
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
                },
            ],
            components: vec![StructuralComponent::OneCompartmentLinear {
                id: SemanticId("PK".into()),
                administration: Some(mantra_model::AdministrationRoute::IvBolus),
                routes: None,
                clearance: SemanticId("CL_i".into()),
                volume: SemanticId("V_i".into()),
                absorption_rate: None,
                initial_state: BTreeMap::new(),
            }],
            endpoints: vec![Endpoint {
                unit: None,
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
            bounded_variability: Vec::new(),
            frem: None,
            processed_values: Vec::new(),
            dose_values: None,
            population_mixture: None,
            gauss_hermite_cohort: None,
            interface: None,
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

    #[test]
    fn require_connected_group_tree_passes_for_a_single_tree_of_any_depth() {
        require_connected_group_tree(&plan_with_group_chain(&[]), "test").unwrap();
        require_connected_group_tree(&plan_with_group_chain(&[("SITE", None)]), "test").unwrap();
        require_connected_group_tree(
            &plan_with_group_chain(&[("SITE", Some("STUDY")), ("STUDY", None)]),
            "test",
        )
        .unwrap();
    }

    #[test]
    fn require_connected_group_tree_rejects_a_forest_by_name() {
        // Two unrelated root tiers (STUDY and REGION, neither naming the other as parent) is a
        // crossed, not nested, design -- rejected regardless of SITE nesting under STUDY.
        let plan =
            plan_with_group_chain(&[("SITE", Some("STUDY")), ("STUDY", None), ("REGION", None)]);
        let error = require_connected_group_tree(&plan, "some_entry_point").unwrap_err();
        assert!(error.to_string().contains("some_entry_point"), "{error}");
        assert!(error.to_string().contains("forest"), "{error}");
    }

    #[test]
    fn group_chain_root_tier_finds_the_unparented_tier_regardless_of_declaration_order() {
        let plan = plan_with_group_chain(&[("SITE", Some("STUDY")), ("STUDY", None)]);
        assert_eq!(group_chain_root_tier(&plan), Some(1));
        assert_eq!(group_chain_root_tier(&plan_with_group_chain(&[])), None);
    }

    #[test]
    fn group_chain_units_partitions_by_root_label_and_lays_out_every_distinct_instance() {
        // Same population as `two_tier_chain_resolves_correctly_for_a_consistent_population`: s1
        // and s2 share SITE=S1/STUDY=T1, s3 has a different site (S2) but the same study (T1) --
        // all three subjects belong to one unit (root label T1), which must lay out *two* distinct
        // SITE instances (S1, S2) plus one STUDY instance (T1), three hub slots total.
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
        let units = group_chain_units(&plan, &membership);
        assert_eq!(units.len(), 1, "every subject shares STUDY=T1");
        let unit = &units[0];
        assert_eq!(unit.root_label, "T1");
        let mut subject_ids: Vec<String> = unit.subject_ids.iter().map(|id| id.0.clone()).collect();
        subject_ids.sort();
        assert_eq!(subject_ids, vec!["s1", "s2", "s3"]);
        assert_eq!(unit.hub_dimension, 3, "2 SITE instances + 1 STUDY instance");
        assert_eq!(unit.offsets.len(), 3);
        let mut offsets: Vec<usize> = [
            unit.offset(0, "S1").expect("S1 must be laid out"),
            unit.offset(0, "S2").expect("S2 must be laid out"),
            unit.offset(1, "T1").expect("T1 must be laid out"),
        ]
        .to_vec();
        offsets.sort_unstable();
        assert_eq!(
            offsets,
            vec![0, 1, 2],
            "three width-1 slots, no gaps or overlap"
        );
        assert_eq!(unit.offset(0, "S3"), None, "no subject resolves SITE=S3");
    }

    #[test]
    fn group_chain_units_splits_disjoint_root_labels_into_separate_units() {
        let plan = plan_with_group_chain(&[("SITE", Some("STUDY")), ("STUDY", None)]);
        let population = population_with_covariates(
            &[
                ("s1", &[("SITE", "S1"), ("STUDY", "T1")]),
                ("s2", &[("SITE", "S2"), ("STUDY", "T2")]),
            ],
            &["SITE", "STUDY"],
        );
        let membership = resolve_group_membership(&plan, &population).unwrap();
        let mut units = group_chain_units(&plan, &membership);
        units.sort_by(|a, b| a.root_label.cmp(&b.root_label));
        assert_eq!(units.len(), 2);
        assert_eq!(units[0].root_label, "T1");
        assert_eq!(units[0].subject_ids, vec![SubjectId("s1".into())]);
        assert_eq!(units[1].root_label, "T2");
        assert_eq!(units[1].subject_ids, vec![SubjectId("s2".into())]);
    }

    #[test]
    fn group_chain_units_is_empty_for_a_model_with_no_group_block() {
        let plan = plan_with_group_chain(&[]);
        let population = population_with_covariates(&[("s1", &[])], &[]);
        let membership = resolve_group_membership(&plan, &population).unwrap();
        assert!(group_chain_units(&plan, &membership).is_empty());
    }
}

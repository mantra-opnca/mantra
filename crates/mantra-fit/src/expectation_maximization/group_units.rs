//! A plan with group-level effects as the single-level plan the stages run on (issue #494).
//!
//! The subjects of a group share its effect, so given the population parameters the independent
//! units of the likelihood are the root groups. Each is made one subject whose latent vector holds
//! every effect any of its records reads,
//!
//! ```text
//! u = [eta_1; ..; eta_m; kappa_11; ..; kappa_mG; period effects; tier effects, one copy an instance],
//! ```
//!
//! `m`, `G` and each tier's number of instances the largest of any group. Every block is drawn once
//! and repeated as `same` replicas, so the plan's free coordinates are the package's own, in its
//! order: `Omega`, `Pi`, `Rho`, then each tier's covariance. A group with fewer members, occasions or
//! instances has copies no record reads, whose conditional law is their prior, exactly as a subject
//! with fewer occasions has (`occasion_replicas`).
//!
//! What a group's records are given `u` is the sum over its members, each scored on its own records
//! and covariates by the package's own model with the group's effects among the subject's
//! (`mantra_engine::subject_unit`). The unit plan's own expressions are therefore never evaluated.
//! They keep one thing a stage reads from them, which population parameter the root effect is
//! added to: shifting that parameter against the root effect leaves every member where it was,
//! which is true of no other effect here, so every other effect is written out of them.
//!
//! The two plans must be one model, and that is checked before any work: every group's records are
//! scored by the engine's own group evaluator and by the unit at latent vectors that tell the
//! members, occasions and instances apart, and a difference refuses the plan by name.

use std::collections::{BTreeMap, BTreeSet};

use mantra_data::{EventKind, EventRecord, SegmentedPopulation, SeriesValue, SubjectEvents};
use mantra_engine::group_membership::{
    group_chain_root_tier, group_chain_units, resolve_group_membership, GroupChainUnit,
    GroupMembership, UnitHub,
};
use mantra_engine::subject_unit::{LevelDraws, UnitForm};
use mantra_engine::LatentStructure;
use mantra_exec::Axis;
use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
use mantra_model::{
    CovarianceReplicationGroup, CovarianceStructure, ExecutableModelPlan, RandomEffectBlock,
    RandomEffectLevel, RuntimePolicy, ScientificModel, SemanticId,
};
use mantra_types::{MantraError, Result, SubjectId};
use serde_json::{json, Value};

use super::occasion_replicas::{agreement, groups_of, probe, spread, stacked, OccasionReplicas};

/// Where each effect is in a unit's latent vector.
struct Layout {
    /// The subject block's effects, and the members of the largest group.
    subject: usize,
    members: usize,
    /// The occasion block's effects, and the occasions of any one member at most.
    occasion: usize,
    occasions: usize,
    /// The period block's effects, and the periods of any one member at most.
    period: usize,
    periods: usize,
    /// Each tier's effects, and its instances in one group at most.
    tiers: Vec<(usize, usize)>,
}

impl Layout {
    fn eta(&self, member: usize) -> usize {
        member * self.subject
    }

    fn kappa(&self, member: usize, occasion: usize) -> usize {
        self.members * self.subject + (member * self.occasions + occasion) * self.occasion
    }

    fn rho(&self, member: usize, period: usize) -> usize {
        self.kappa(self.members, 0) + (member * self.periods + period) * self.period
    }

    /// Where the tiers before `tier` end.
    fn tiers_before(&self, tier: usize) -> usize {
        let before = self.tiers[..tier].iter().map(|(n, copies)| n * copies);
        self.rho(self.members, 0) + before.sum::<usize>()
    }

    fn tier(&self, tier: usize, instance: usize) -> usize {
        self.tiers_before(tier) + instance * self.tiers[tier].0
    }

    fn dimension(&self) -> usize {
        self.tiers_before(self.tiers.len())
    }
}

/// A group plan and its population, each root group one subject.
pub(crate) struct GroupUnits {
    pub(crate) plan: ExecutableModelPlan,
    pub(crate) population: SegmentedPopulation,
    layout: Layout,
    source: ExecutableModelPlan,
}

/// The first copy keeps the package's own id, so a request that names an effect finds it.
fn copy_of(id: &SemanticId, what: &str, copy: usize) -> SemanticId {
    if copy == 0 {
        id.clone()
    } else {
        SemanticId(format!("{}__{what}_{}", id.0, copy + 1))
    }
}

/// Copy `copy` of a member's effect of a level nested in it (`what`).
fn nested_copy(id: &SemanticId, member: usize, what: &str, copy: usize) -> SemanticId {
    SemanticId(format!(
        "{}__member_{}__{what}_{}",
        id.0,
        member + 1,
        copy + 1
    ))
}

fn position(
    model: &ScientificModel,
    what: &str,
    at: impl Fn(&RandomEffectLevel) -> bool,
) -> Result<usize> {
    model
        .random_effects
        .iter()
        .position(|block| at(&block.level))
        .ok_or_else(|| {
            MantraError::Unsupported(format!(
                "a group-level plan without {what} has no single-level form"
            ))
        })
}

fn subject_block(model: &ScientificModel) -> Result<usize> {
    position(model, "subject-level effects", |level| {
        matches!(level, RandomEffectLevel::Subject)
    })
}

fn occasion_block(model: &ScientificModel) -> Result<usize> {
    position(model, "its occasion block", |level| {
        matches!(level, RandomEffectLevel::Occasion(_))
    })
}

fn period_block(model: &ScientificModel) -> Result<usize> {
    position(model, "its period block", |level| {
        matches!(level, RandomEffectLevel::Period(_))
    })
}

fn tier_block(model: &ScientificModel, covariate: &SemanticId) -> Result<usize> {
    position(
        model,
        "its group block",
        |level| matches!(level, RandomEffectLevel::Group { covariate: of, .. } if of == covariate),
    )
}

/// One block of the model with its copies: the ids each copy has, and the covariance factor they
/// share.
struct Copies<'a> {
    block: &'a RandomEffectBlock,
    lower: &'a [Vec<f64>],
    ids: Vec<Vec<SemanticId>>,
}

impl Copies<'_> {
    /// `effects` of the block, as copy `copy` names them.
    fn named(&self, effects: &[SemanticId], copy: usize) -> Vec<SemanticId> {
        effects
            .iter()
            .filter_map(|id| self.block.effects.iter().position(|e| e == id))
            .map(|i| self.ids[copy][i].clone())
            .collect()
    }

    /// The replication that makes every copy the first one's. A block with replicas of its own
    /// (a lumped occasion block) repeats each source with them.
    fn replication(&self) -> Result<Vec<CovarianceReplicationGroup>> {
        let copies = self.ids.len();
        let mut tied = BTreeSet::new();
        let mut groups = Vec::new();
        for own in &self.block.same {
            tied.extend(
                own.source
                    .iter()
                    .chain(own.replicas.iter().flatten())
                    .cloned(),
            );
            let mut replicas = Vec::new();
            for copy in 0..copies {
                if copy > 0 {
                    replicas.push(self.named(&own.source, copy));
                }
                replicas.extend(own.replicas.iter().map(|r| self.named(r, copy)));
            }
            groups.push(CovarianceReplicationGroup {
                source: self.named(&own.source, 0),
                replicas,
            });
        }
        let free: Vec<SemanticId> = (self.block.effects.iter())
            .filter(|id| !tied.contains(*id))
            .cloned()
            .collect();
        let mixed = |group: &Vec<SemanticId>| {
            group.iter().any(|id| tied.contains(id)) && group.iter().any(|id| free.contains(id))
        };
        if copies > 1 && groups_of(self.block).iter().any(mixed) {
            return Err(MantraError::Unsupported(format!(
                "a group-level plan whose random-effect block {} repeats effects that are \
                 correlated with others has no single-level form: a replica is uncorrelated with \
                 every other effect. Declare the repeated effects a block of their own in its \
                 covariance structure",
                self.block.id.0
            )));
        }
        if copies > 1 && !free.is_empty() {
            groups.push(CovarianceReplicationGroup {
                source: self.named(&free, 0),
                replicas: (1..copies).map(|copy| self.named(&free, copy)).collect(),
            });
        }
        Ok(groups)
    }
}

/// `plan`'s model with the subject block holding every copy `layout` has, and no group block.
/// Occasions go with them where the layout has any, and keep their own block otherwise.
fn merged(plan: &ExecutableModelPlan, layout: &Layout) -> Result<ScientificModel> {
    let mut model = plan.model.clone();
    let mut copies = vec![Copies {
        block: &plan.model.random_effects[subject_block(&plan.model)?],
        lower: plan.omega_lower()?,
        ids: Vec::new(),
    }];
    copies[0].ids = (0..layout.members)
        .map(|j| {
            (copies[0].block.effects.iter())
                .map(|id| copy_of(id, "member", j))
                .collect()
        })
        .collect();
    let mut nested = |at: usize, what: &str, groups: usize, lower| {
        let block = &plan.model.random_effects[at];
        let ids = (0..layout.members)
            .flat_map(|j| (0..groups).map(move |g| (j, g)))
            .map(|(j, g)| {
                (block.effects.iter())
                    .map(|id| nested_copy(id, j, what, g))
                    .collect()
            })
            .collect();
        copies.push(Copies { block, lower, ids });
    };
    if layout.occasions > 0 {
        let at = occasion_block(&plan.model)?;
        nested(at, "occasion", layout.occasions, plan.pi_lower()?);
    }
    if layout.periods > 0 {
        let at = period_block(&plan.model)?;
        nested(at, "period", layout.periods, plan.rho_lower()?);
    }
    for (tier, compiled) in plan.group_chain.iter().enumerate() {
        let block = &plan.model.random_effects[tier_block(&plan.model, &compiled.covariate)?];
        let ids = (0..layout.tiers[tier].1)
            .map(|i| {
                (block.effects.iter())
                    .map(|id| copy_of(id, &compiled.covariate.0, i))
                    .collect()
            })
            .collect();
        copies.push(Copies {
            block,
            lower: plan.sigma_group_lower(tier)?,
            ids,
        });
    }

    let mut factors: Vec<&[Vec<f64>]> = Vec::new();
    let (mut effects, mut structure, mut same) = (Vec::new(), Vec::new(), Vec::new());
    for part in &copies {
        for (copy, ids) in part.ids.iter().enumerate() {
            factors.push(part.lower);
            effects.extend(ids.iter().cloned());
            structure.extend(groups_of(part.block).iter().map(|g| part.named(g, copy)));
        }
        same.extend(part.replication()?);
    }
    let lower = stacked(&factors);
    let subject = subject_block(&model)?;
    let block = &mut model.random_effects[subject];
    block.effects = effects;
    block.covariance = mantra_model::covariance_from_lower(&lower);
    block.covariance_cholesky = Some(lower);
    block.structure = Some(CovarianceStructure::BlockDiagonal { blocks: structure });
    block.same = same;
    model.random_effects.retain(|block| match block.level {
        RandomEffectLevel::Group { .. } => false,
        RandomEffectLevel::Occasion(_) | RandomEffectLevel::Period(_) => layout.occasions == 0,
        _ => true,
    });
    Ok(model)
}

/// Every read of a random effect outside `kept` written as zero.
fn without_effects(value: &mut Value, kept: &BTreeSet<SemanticId>) {
    let effect = match (value.get("op"), value.get("id").and_then(Value::as_str)) {
        (Some(op), Some(id)) if op == "random_effect" || op == "transformed_random_effect" => {
            Some(SemanticId(id.to_string()))
        }
        _ => None,
    };
    if effect.is_some_and(|id| !kept.contains(&id)) {
        *value = json!({"op": "constant", "value": 0.0});
        return;
    }
    match value {
        Value::Array(items) => items.iter_mut().for_each(|v| without_effects(v, kept)),
        Value::Object(map) => map.values_mut().for_each(|v| without_effects(v, kept)),
        _ => {}
    }
}

/// The unit plan's model: `merged`, its expressions reading the root tier's effects alone.
fn unit_model(plan: &ExecutableModelPlan, layout: &Layout, root: usize) -> Result<ScientificModel> {
    let mut model = merged(plan, layout)?;
    // An effect a declaration below reads is no shift of one population parameter.
    let elsewhere: BTreeSet<&SemanticId> = (model.random_effect_transforms.iter())
        .map(|t| &t.effect)
        .chain(model.residual_effects.iter().map(|b| &b.effect))
        .collect();
    let kept: BTreeSet<SemanticId> = (plan.group_chain[root].group_effect_ids.iter())
        .filter(|id| !elsewhere.contains(id))
        .cloned()
        .collect();
    model.iov_lumped.clear();
    model.random_effect_transforms.clear();
    model.residual_effects.clear();
    // One names subject and occasion effects only.
    model.bounded_variability.clear();
    let mut value = serde_json::to_value(&model)
        .map_err(|e| MantraError::Validation(format!("a group model as JSON: {e}")))?;
    without_effects(&mut value, &kept);
    serde_json::from_value(value)
        .map_err(|e| MantraError::Validation(format!("a unit's model: {e}")))
}

/// `model` compiled with the held parameters `request` has, bound to the population's
/// declarations.
fn compiled(
    model: &ScientificModel,
    held: Vec<HeldTarget>,
    population: &SegmentedPopulation,
) -> Result<ExecutableModelPlan> {
    let mut plan = model.compile()?;
    if !held.is_empty() {
        let held = resolve_held_parameters(&plan.model, &HeldParameterRequest::new(held))?;
        plan = plan.with_held_parameters(&held)?;
    }
    mantra_engine::covariates::bind_series_backed_covariates(plan, &population.declarations)
}

/// Each `(tier, label)` of a group with its place among the tier's instances there.
fn instances(unit: &GroupChainUnit) -> BTreeMap<(usize, &str), usize> {
    let mut next: BTreeMap<usize, usize> = BTreeMap::new();
    (unit.offsets.keys())
        .map(|(tier, label)| {
            let at = next.entry(*tier).or_default();
            *at += 1;
            ((*tier, label.as_str()), *at - 1)
        })
        .collect()
}

impl GroupUnits {
    /// `plan` and `population` with each root group one subject, or `None` where the plan has no
    /// group-level effects.
    pub(crate) fn of(
        plan: &ExecutableModelPlan,
        population: &SegmentedPopulation,
        policy: &RuntimePolicy,
        what: &str,
    ) -> Result<Option<Self>> {
        match mantra_engine::latent_structure(plan, what)? {
            LatentStructure::Group
            | LatentStructure::GroupChain
            | LatentStructure::GroupOccasion => {}
            LatentStructure::SingleLevel
            | LatentStructure::Occasion
            | LatentStructure::SegmentedOccasion => return Ok(None),
        }
        let refuse = |why: &str| {
            Err(MantraError::Unsupported(format!(
                "{what}: this group-level plan has no single-level form: {why}"
            )))
        };
        if plan.frem().is_some() {
            return refuse("its covariates are part of each subject's joint block");
        }
        if !plan.free_omega_cell_reads().is_empty() {
            return refuse("an expression reads a cell of its fitted covariance");
        }
        let held = plan.held_parameter_request().map_or(Vec::new(), |r| r.held);
        let subject = &plan.model.random_effects[subject_block(&plan.model)?].id;
        if held.iter().any(|target| match target {
            HeldTarget::Parameter { .. } => false,
            HeldTarget::RandomEffectGroup { block, .. }
            | HeldTarget::CovarianceCell { block, .. }
            | HeldTarget::CorrelationCell { block, .. } => block != subject,
        }) {
            return refuse("a held occasion or group covariance is not carried to its replicas");
        }

        let membership = resolve_group_membership(plan, population)?;
        let groups = group_chain_units(plan, &membership);
        let Some(root) = group_chain_root_tier(plan).filter(|_| !groups.is_empty()) else {
            return refuse("the population has no group");
        };

        // Every member's model: the group's effects among the subject's own.
        let member = Layout {
            subject: plan.eta_dimension(),
            members: 1,
            occasion: plan.kappa_dimension(),
            occasions: 0,
            period: plan.period_dimension(),
            periods: 0,
            tiers: (plan.group_chain.iter())
                .map(|tier| (tier.group_effect_ids.len(), 1))
                .collect(),
        };
        let shared = (held.iter())
            .filter(|target| matches!(target, HeldTarget::Parameter { .. }))
            .cloned()
            .collect();
        let own = compiled(&merged(plan, &member)?, shared, population)?;
        let by_occasion = OccasionReplicas::of(&own, population, policy, what)?;
        let (own, members, occasions, periods) = match by_occasion {
            Some(form) => (form.plan, form.population, form.groups, form.periods),
            None => (own, population.clone(), 0, 0),
        };

        let instances: Vec<_> = groups.iter().map(instances).collect();
        let most = |tier: usize| {
            (instances.iter())
                .map(|of| of.keys().filter(|(t, _)| *t == tier).count())
                .max()
                .unwrap_or(0)
        };
        let layout = Layout {
            members: groups
                .iter()
                .map(|g| g.subject_ids.len())
                .max()
                .unwrap_or(0),
            occasions,
            periods,
            tiers: (member.tiers.iter().enumerate())
                .map(|(tier, (n, _))| (*n, most(tier)))
                .collect(),
            ..member
        };

        let records: BTreeMap<&SubjectId, &SubjectEvents> =
            members.subjects.iter().map(|s| (&s.subject, s)).collect();
        let covariate = &plan.group_chain[root].covariate.0;
        let mut units = Vec::with_capacity(groups.len());
        let mut subjects = Vec::with_capacity(groups.len());
        for (group, instances) in groups.iter().zip(&instances) {
            let mut name = SubjectId(format!("{covariate} {}", group.root_label));
            while records.contains_key(&name) {
                name.0.push_str(" (group)");
            }
            // The group's own record comes first: which group it is. A list with the records of
            // several subjects is one no kernel runs (`mantra_engine::prepared`).
            let mut events =
                Vec::from_iter(records[&group.subject_ids[0]].events.first().map(|first| {
                    EventRecord {
                        subject: name.clone(),
                        event: EventKind::CovariateValue {
                            covariate: covariate.clone(),
                            value: Some(SeriesValue::Level(group.root_label.clone())),
                            missing: None,
                        },
                        record_values: Default::default(),
                        nominal_time: None,
                        endpoint: None,
                        ..first.clone()
                    }
                }));
            let mut placed = Vec::with_capacity(group.subject_ids.len());
            for (j, id) in group.subject_ids.iter().enumerate() {
                let path = &membership.subject_group_path[id];
                let mut starts = vec![(layout.eta(j), layout.subject)];
                for (tier, label) in path.iter().enumerate() {
                    let instance = instances[&(tier, label.as_str())];
                    starts.push((layout.tier(tier, instance), layout.tiers[tier].0));
                }
                // The occasion form's copies follow the subject's effects, the tiers' among them.
                starts.extend((0..occasions).map(|g| (layout.kappa(j, g), layout.occasion)));
                starts.extend((0..periods).map(|p| (layout.rho(j, p), layout.period)));
                let places = starts.into_iter().flat_map(|(at, n)| at..at + n).collect();
                events.extend(records[id].events.iter().cloned());
                placed.push((records[id].clone(), places));
            }
            subjects.push(SubjectEvents {
                subject: name.clone(),
                events,
            });
            units.push((name, placed));
        }

        let mut levels = vec![LevelDraws {
            level: "subject".into(),
            draws: population.subjects.len(),
            coordinates: plan.omega_coordinate_dimension(),
        }];
        if plan.occasion_block.is_some() {
            let schedules = mantra_exec::try_map(Axis::Subject, &population.subjects, |s| {
                mantra_engine::occasions::build_subject_schedules_with_period(plan, s)
            })?;
            levels.push(LevelDraws {
                level: "occasion".into(),
                draws: schedules.iter().map(|(s, _)| s.group_count()).sum(),
                coordinates: plan.pi_coordinate_dimension(),
            });
            if plan.period_block.is_some() {
                let periods = schedules.iter().filter_map(|(_, p)| p.as_ref());
                levels.push(LevelDraws {
                    level: "period".into(),
                    draws: periods.map(|p| p.group_count()).sum(),
                    coordinates: plan.rho_coordinate_dimension(),
                });
            }
        }
        for (tier, compiled) in plan.group_chain.iter().enumerate() {
            levels.push(LevelDraws {
                level: compiled.covariate.0.clone(),
                draws: membership.tier_labels[tier].len(),
                coordinates: plan.group_coordinate_dimension(tier),
            });
        }

        let form = UnitForm::new(own, units, layout.dimension(), levels)?;
        let unit = compiled(&unit_model(plan, &layout, root)?, held, population)?;
        let found = Self {
            plan: form.bound_to(unit)?,
            population: SegmentedPopulation {
                total_records: subjects.iter().map(|s| s.events.len()).sum(),
                subjects,
                ..members.clone()
            },
            layout,
            source: plan.clone(),
        };
        found.check(&groups, &instances, &membership, population, policy, what)?;
        Ok(Some(found))
    }

    /// Scores every group's records by the engine's group evaluator and as a unit.
    fn check(
        &self,
        groups: &[GroupChainUnit],
        instances: &[BTreeMap<(usize, &str), usize>],
        membership: &GroupMembership,
        population: &SegmentedPopulation,
        policy: &RuntimePolicy,
        what: &str,
    ) -> Result<()> {
        let solver = policy.generic_ode_solver;
        let agreement = agreement(&self.source, &self.plan);
        let spread = spread(self.plan.omega_lower()?);
        let records: BTreeMap<&SubjectId, &SubjectEvents> = population
            .subjects
            .iter()
            .map(|s| (&s.subject, s))
            .collect();
        let indices: Vec<usize> = (0..groups.len()).collect();
        mantra_exec::try_map(Axis::Group, &indices, |&at| -> Result<()> {
            let (group, unit) = (&groups[at], &self.population.subjects[at]);
            let members: Vec<&SubjectEvents> =
                group.subject_ids.iter().map(|id| records[id]).collect();
            let schedules = if self.source.occasion_block.is_some() {
                (members.iter())
                    .map(|member| {
                        mantra_engine::occasions::build_subject_schedules_with_period(
                            &self.source,
                            member,
                        )
                    })
                    .collect::<Result<Vec<_>>>()?
            } else {
                Vec::new()
            };
            for scale in [0.0, 1.0] {
                let latent = probe(&spread, scale);
                let part = |start: usize, n: usize| latent[start..start + n].iter().copied();
                let mut point = vec![0.0; group.hub_dimension];
                for ((tier, label), &offset) in &group.offsets {
                    let n = self.layout.tiers[*tier].0;
                    let instance = instances[at][&(*tier, label.as_str())];
                    for (i, value) in part(self.layout.tier(*tier, instance), n).enumerate() {
                        point[offset + i] = value;
                    }
                }
                for j in 0..members.len() {
                    point.extend(part(self.layout.eta(j), self.layout.subject));
                    let own = schedules.get(j).map_or(0, |(s, _)| s.group_count());
                    for g in 0..own {
                        point.extend(part(self.layout.kappa(j, g), self.layout.occasion));
                    }
                    let periods = schedules.get(j).and_then(|(_, periods)| periods.as_ref());
                    for p in 0..periods.map_or(0, |periods| periods.group_count()) {
                        point.extend(part(self.layout.rho(j, p), self.layout.period));
                    }
                }
                let source = &self.source;
                let by_group = if source.occasion_block.is_some() {
                    let hub = UnitHub::of_unit(source, group, membership, &members)?;
                    mantra_engine::group_occasion_execution::group_occasion_full_joint_observation_term(
                        source, &hub, &members, &schedules, &point, solver,
                    )?
                } else if source.group_chain.len() > 1 {
                    mantra_engine::group_chain_execution::group_chain_full_joint_observation_term(
                        source, group, &membership.subject_group_path, &members, &point, solver,
                    )?
                } else {
                    mantra_engine::group_execution::group_full_joint_observation_term(
                        source, &members, &point, solver,
                    )?
                }
                .0;
                let as_unit =
                    mantra_engine::observation_nll_at_eta(&self.plan, unit, &latent, solver)?;
                let apart = (by_group - as_unit).abs();
                if apart.is_nan() || apart > agreement * by_group.abs().max(1.0) {
                    return Err(MantraError::Unsupported(format!(
                        "{what}: this group-level plan has no single-level form: the records of \
                         {} score {by_group} by the group evaluator and {as_unit} member by member",
                        unit.subject.0
                    )));
                }
            }
            Ok(())
        })?;
        Ok(())
    }

    /// A fitted unit model in the package's own form.
    pub(crate) fn restored(&self, fitted: &ScientificModel) -> Result<ScientificModel> {
        let mut model = self.source.model.clone();
        for parameter in &mut model.parameters {
            if let Some(found) = fitted.parameters.iter().find(|p| p.id == parameter.id) {
                parameter.value = found.value;
            }
        }
        let block = (fitted.random_effects.first())
            .filter(|block| block.effects.len() == self.layout.dimension())
            .ok_or_else(|| {
                MantraError::Validation(
                    "a fitted model of other random effects than its unit plan".into(),
                )
            })?;
        let lower = match &block.covariance_cholesky {
            Some(lower) => lower.clone(),
            None => mantra_model::cholesky(&block.covariance)?,
        };
        let mut parts = vec![(subject_block(&model)?, 0, self.layout.subject)];
        if self.layout.occasions > 0 {
            let at = self.layout.kappa(0, 0);
            parts.push((occasion_block(&model)?, at, self.layout.occasion));
        }
        if self.layout.periods > 0 {
            let at = self.layout.rho(0, 0);
            parts.push((period_block(&model)?, at, self.layout.period));
        }
        for (tier, compiled) in self.source.group_chain.iter().enumerate() {
            let at = self.layout.tier(tier, 0);
            let block = tier_block(&model, &compiled.covariate)?;
            parts.push((block, at, self.layout.tiers[tier].0));
        }
        for (block, start, n) in parts {
            let factor: Vec<Vec<f64>> = (start..start + n)
                .map(|i| lower[i][start..start + n].to_vec())
                .collect();
            let block = &mut model.random_effects[block];
            block.covariance = mantra_model::covariance_from_lower(&factor);
            block.covariance_cholesky = Some(factor);
        }
        Ok(self.source.with_model_values(model)?.model.clone())
    }

    /// The form in one sentence, after what was done in it.
    fn describe(&self) -> String {
        format!(
            "the plan's single-level form, each group one unit whose effects are its members' and \
             its own ({} units, {} members at most, {} effects)",
            self.population.subjects.len(),
            self.layout.members,
            self.layout.dimension()
        )
    }

    /// `OccasionReplicas::sampling_note`, for groups.
    pub(crate) fn sampling_note(&self) -> String {
        format!(
            "the posterior was sampled on {}: retained effects are named by member, and the \
             effects a smaller group does not have are drawn from their prior",
            self.describe()
        )
    }

    /// `OccasionReplicas::note`, for groups.
    pub(crate) fn note(&self) -> String {
        format!(
            "the stage ran on {}: its subjects are the groups, its effects are named by member, \
             and the effects a smaller group does not have follow their prior alone",
            self.describe()
        )
    }
}

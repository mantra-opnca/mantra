// Matrices here are indexed by row and column together, as in `moving_basis.rs`.
#![allow(clippy::needless_range_loop)]

//! Construction of a FREM package from a base model and declared covariates (issue #212).
//!
//! The base model's single subject-level block becomes the joint block: its response effects as
//! they are, then one Gaussian coordinate per covariate, with the covariates' sample covariance
//! as their block and zero covariance with the response effects, so the fit starts at the base
//! model's response covariance and estimates the association. Each covariate's mean starts at
//! its coordinate's sample mean. The edit is the authoring vocabulary's (`AddParameter` for each
//! mean, one recorded RFC 6902 patch for the block and the `frem` section), so its diff is
//! reviewable and the result is compiled before it is returned.

use std::collections::{BTreeMap, BTreeSet};

use mantra_authoring::{apply_operations, Gate, ModelDiff, TransformOperation};
use mantra_data::{DeclaredValueType, EventKind, SegmentedPopulation, SeriesValue};
use mantra_model::frem::{FremCovariate, FremDeclaration, FremTransform};
use mantra_model::held::{HeldParameterRequest, HeldTarget};
use mantra_model::{
    cholesky, covariance_from_lower, load_model_package, CovarianceStructure, ParameterDomain,
    ParameterRole, SemanticId,
};
use mantra_types::{MantraError, Result, Unit};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::request::FremConstructionRequest;

pub const FREM_CONSTRUCTION_RECORD_SCHEMA: &str = "mantra.frem-construction-record/v1alpha1";

/// Fewer subjects than this observing a pair of covariates together leaves their covariance
/// weakly determined; the record says so.
const SPARSE_PAIR: usize = 5;

/// What a construction read from the data and wrote.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FremConstructionRecord {
    pub schema_version: String,
    pub request: FremConstructionRequest,
    pub base_semantic_hash: String,
    pub frem_semantic_hash: String,
    /// The subject block the covariate rows were added to.
    pub block: String,
    /// The response effects the covariates are associated with.
    pub targets: Vec<String>,
    pub covariates: Vec<FremCovariateRecord>,
    /// Each missingness pattern (the covariates observed) and its subject count.
    pub patterns: Vec<FremPatternRecord>,
    /// `co_observed[k][l]`: the subjects observing covariates `k` and `l` together.
    pub co_observed: Vec<Vec<usize>>,
    /// The covariates' block of the initial joint covariance: their coordinates' pairwise
    /// sample covariance.
    pub initial_covariance: Vec<Vec<f64>>,
    pub diagnostics: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FremCovariateRecord {
    pub covariate: String,
    pub effect: String,
    pub mean: String,
    pub transform: FremTransform,
    /// The unit the model reads the covariate and its reference in.
    pub unit: String,
    /// The unit the events record it in.
    pub recorded_unit: String,
    pub observed: usize,
    /// The subjects carrying each declared missing state.
    pub missing: BTreeMap<String, usize>,
    pub coordinate_mean: f64,
    pub coordinate_standard_deviation: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FremPatternRecord {
    pub observed: Vec<String>,
    pub subjects: usize,
}

pub const FREM_CONSTRUCTION_REPORT_SCHEMA: &str = "mantra.frem-construction-report/v1alpha1";

/// What `mantra frem construct` prints: where it wrote the package and the held request, the
/// package's diff from the base, and the record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FremConstructionReport {
    pub schema_version: String,
    pub package: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held_request: Option<String>,
    pub diff: ModelDiff,
    pub record: FremConstructionRecord,
}

/// The emitted package, its diff from the base, the held request where the request holds
/// anything, and the record.
#[derive(Debug, Clone)]
pub struct FremConstruction {
    pub package: Vec<u8>,
    pub diff: ModelDiff,
    pub held_request: Option<HeldParameterRequest>,
    pub record: FremConstructionRecord,
}

fn refuse(message: String) -> MantraError {
    MantraError::Validation(message)
}

/// One covariate as the data have it: coordinates by subject, `None` where missing.
struct CovariateData {
    coordinates: Vec<Option<f64>>,
    missing: BTreeMap<String, usize>,
    recorded_unit: String,
    unit: String,
}

fn covariate_data(
    population: &SegmentedPopulation,
    name: &str,
    transform: FremTransform,
    unit: Option<&str>,
) -> Result<CovariateData> {
    if population.declarations.series(name).is_some() {
        return Err(refuse(format!(
            "covariate {name} is a time-varying series; a baseline FREM covariate is a \
             time-invariant `covariates` declaration"
        )));
    }
    let declaration = population.declarations.covariate(name).ok_or_else(|| {
        refuse(format!(
            "covariate {name} is not declared by the event document"
        ))
    })?;
    let DeclaredValueType::Numeric {
        unit: recorded_unit,
        ..
    } = &declaration.value
    else {
        return Err(refuse(format!(
            "covariate {name} is not numeric: a FREM covariate has a Gaussian coordinate (a \
             categorical covariate needs its own distribution, which issue #212 leaves out)"
        )));
    };
    let unit = unit.unwrap_or(recorded_unit).to_string();
    let (recorded, declared) = (
        Unit {
            symbol: recorded_unit.clone(),
        }
        .signature()?,
        Unit {
            symbol: unit.clone(),
        }
        .signature()?,
    );
    if recorded.dimension() != declared.dimension() {
        return Err(refuse(format!(
            "covariate {name} is recorded in {recorded_unit}, not a unit of {unit}'s dimension"
        )));
    }
    let scale = recorded.scale() / declared.scale();
    let mut coordinates = Vec::with_capacity(population.subjects.len());
    let mut missing = BTreeMap::new();
    for subject in &population.subjects {
        let record = subject
            .events
            .iter()
            .find_map(|record| match &record.event {
                EventKind::CovariateValue {
                    covariate,
                    value,
                    missing,
                } if covariate == name => Some((value.clone(), missing.clone())),
                _ => None,
            });
        match record {
            Some((Some(SeriesValue::Number(value)), None)) => {
                coordinates.push(Some(transform.coordinate(scale * value)?));
            }
            Some((None, Some(state))) => {
                *missing.entry(state).or_default() += 1;
                coordinates.push(None);
            }
            _ => {
                return Err(refuse(format!(
                    "subject {} has no numeric value or declared missing state for covariate \
                     {name}",
                    subject.subject.0
                )))
            }
        }
    }
    Ok(CovariateData {
        coordinates,
        missing,
        recorded_unit: recorded_unit.clone(),
        unit,
    })
}

/// The FREM construction (see the module documentation).
pub fn construct(
    base_bytes: &[u8],
    population: &SegmentedPopulation,
    request: &FremConstructionRequest,
) -> Result<FremConstruction> {
    request.validate()?;
    let base = load_model_package(base_bytes)?.package;
    if base.scientific_model.frem.is_some() {
        return Err(refuse(
            "the base model already declares a `frem` section".into(),
        ));
    }
    let base_hash = base.semantic_hash()?;
    base.compile()?;
    let model = &base.scientific_model;
    let (block_index, block) = model
        .random_effects
        .iter()
        .enumerate()
        .find(|(_, block)| block.level.is_subject())
        .ok_or_else(|| refuse("the base model has no subject-level random-effect block".into()))?;
    let q = block.effects.len();
    let response = |id: &str| block.effects.iter().position(|effect| effect.0 == id);

    // Targets: whole groups of the base structure.
    let targets: Vec<usize> = match &request.targets {
        None => (0..q).collect(),
        Some(ids) => ids
            .iter()
            .map(|id| {
                response(id).ok_or_else(|| {
                    refuse(format!(
                        "target {id} is not a random effect of block {}",
                        block.id.0
                    ))
                })
            })
            .collect::<Result<_>>()?,
    };
    let target_set: BTreeSet<usize> = targets.iter().copied().collect();
    let groups: Vec<Vec<usize>> = match &block.structure {
        Some(CovarianceStructure::BlockDiagonal { blocks }) => blocks
            .iter()
            .map(|group| group.iter().filter_map(|id| response(&id.0)).collect())
            .collect(),
        None => vec![(0..q).collect()],
    };
    let mut kept_groups = Vec::new();
    let mut target_group: Vec<usize> = Vec::new();
    for group in &groups {
        let inside = group.iter().filter(|i| target_set.contains(i)).count();
        if inside == group.len() {
            target_group.extend(group);
        } else if inside == 0 {
            kept_groups.push(group.clone());
        } else if block.structure.is_none()
            && group.iter().all(|&i| {
                target_set.contains(&i) || target_set.iter().all(|&t| block.covariance[i][t] == 0.0)
            })
        {
            // An unstructured block whose targets do not covary with the rest: the rest is one
            // group of its own.
            target_group.extend(group.iter().filter(|i| target_set.contains(i)));
            kept_groups.push(
                group
                    .iter()
                    .copied()
                    .filter(|i| !target_set.contains(i))
                    .collect(),
            );
        } else {
            return Err(refuse(format!(
                "the targets cut a group of correlated random effects ({}): the covariates' \
                 covariance with a group's effects is estimated for the whole group or for none \
                 of it, so name every effect of the group or none (docs/frem.md)",
                group
                    .iter()
                    .map(|&i| block.effects[i].0.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            )));
        }
    }

    // The covariates as the data have them.
    let k = request.covariates.len();
    let data: Vec<CovariateData> = request
        .covariates
        .iter()
        .map(|c| covariate_data(population, &c.covariate, c.transform, c.unit.as_deref()))
        .collect::<Result<_>>()?;
    let n_subjects = population.subjects.len();
    let mut diagnostics = Vec::new();
    let mut means = Vec::with_capacity(k);
    for (c, d) in request.covariates.iter().zip(&data) {
        let observed: Vec<f64> = d.coordinates.iter().flatten().copied().collect();
        if observed.len() < 2 {
            return Err(refuse(format!(
                "covariate {} is observed in {} subject(s); its distribution cannot be \
                 estimated",
                c.covariate,
                observed.len()
            )));
        }
        means.push(observed.iter().sum::<f64>() / observed.len() as f64);
    }
    let mut co_observed = vec![vec![0usize; k]; k];
    let mut covariance = vec![vec![0.0; k]; k];
    for a in 0..k {
        for b in 0..=a {
            let pairs: Vec<(f64, f64)> = (0..n_subjects)
                .filter_map(|s| Some((data[a].coordinates[s]?, data[b].coordinates[s]?)))
                .collect();
            co_observed[a][b] = pairs.len();
            co_observed[b][a] = pairs.len();
            if pairs.len() < 2 {
                return Err(refuse(format!(
                    "covariates {} and {} are observed together in {} subject(s): their \
                     covariance has no data, and the joint block is not repaired by an \
                     assumption",
                    request.covariates[a].covariate,
                    request.covariates[b].covariate,
                    pairs.len()
                )));
            }
            if a != b && pairs.len() < SPARSE_PAIR {
                diagnostics.push(format!(
                    "covariates {} and {} are observed together in only {} subjects; their \
                     covariance is weakly determined",
                    request.covariates[a].covariate,
                    request.covariates[b].covariate,
                    pairs.len()
                ));
            }
            let value = pairs
                .iter()
                .map(|(x, y)| (x - means[a]) * (y - means[b]))
                .sum::<f64>()
                / (pairs.len() - 1) as f64;
            covariance[a][b] = value;
            covariance[b][a] = value;
        }
        if covariance[a][a].is_nan() || covariance[a][a] <= 0.0 {
            return Err(refuse(format!(
                "covariate {} is constant over the subjects that record it: it has no Gaussian \
                 coordinate to model",
                request.covariates[a].covariate
            )));
        }
    }
    let covariate_lower = cholesky(&covariance).map_err(|_| {
        refuse(
            "the covariates' sample covariance is not positive definite: a covariate is a \
             combination of the others (duplicated, or determined by them on the subjects \
             that record them), which the joint block refuses rather than repairs"
                .into(),
        )
    })?;
    for a in 0..k {
        for b in 0..a {
            let correlation = covariance[a][b] / (covariance[a][a] * covariance[b][b]).sqrt();
            if correlation.abs() > 0.95 {
                diagnostics.push(format!(
                    "covariates {} and {} are correlated {correlation:.3}: allowed, and their \
                     mutually adjusted effects are poorly separated",
                    request.covariates[a].covariate, request.covariates[b].covariate
                ));
            }
        }
    }

    // The joint block: response factor as declared, the covariates' factor, zero between.
    let response_lower = match &block.covariance_cholesky {
        Some(lower) => lower.clone(),
        None => cholesky(&block.covariance)?,
    };
    let n = q + k;
    let mut joint = vec![vec![0.0; n]; n];
    for i in 0..q {
        joint[i][..q].copy_from_slice(&response_lower[i][..q]);
    }
    for a in 0..k {
        joint[q + a][q..q + k].copy_from_slice(&covariate_lower[a]);
    }
    let mut joint_covariance = covariance_from_lower(&joint);
    for i in 0..q {
        joint_covariance[i][..q].copy_from_slice(&block.covariance[i][..q]);
    }
    let effect_ids: Vec<String> = request.covariates.iter().map(|c| c.effect_id()).collect();
    let mut effects: Vec<String> = block.effects.iter().map(|e| e.0.clone()).collect();
    effects.extend(effect_ids.iter().cloned());
    let structure = if kept_groups.is_empty() {
        None
    } else {
        let mut blocks: Vec<Vec<String>> = kept_groups
            .iter()
            .map(|group| group.iter().map(|&i| block.effects[i].0.clone()).collect())
            .collect();
        let mut merged: Vec<String> = target_group
            .iter()
            .map(|&i| block.effects[i].0.clone())
            .collect();
        merged.extend(effect_ids.iter().cloned());
        blocks.push(merged);
        Some(json!({"kind": "block_diagonal", "blocks": blocks}))
    };
    let mut new_block = json!({
        "id": block.id.0,
        "effects": effects,
        "covariance": joint_covariance,
        "covariance_cholesky": joint,
    });
    if let Some(structure) = structure {
        new_block["structure"] = structure;
    }
    let frem = FremDeclaration {
        trajectories: Vec::new(),
        covariates: request
            .covariates
            .iter()
            .zip(&data)
            .map(|(c, d)| FremCovariate {
                effect: SemanticId(c.effect_id()),
                covariate: SemanticId(c.covariate.clone()),
                transform: c.transform,
                unit: Unit {
                    symbol: d.unit.clone(),
                },
                mean: SemanticId(c.mean_id()),
            })
            .collect(),
    };
    let mut operations: Vec<TransformOperation> = request
        .covariates
        .iter()
        .zip(&data)
        .zip(&means)
        .map(|((c, d), mean)| TransformOperation::AddParameter {
            id: c.mean_id(),
            value: *mean,
            unit: match c.transform {
                FremTransform::Log { .. } => "1".into(),
                FremTransform::Identity { .. } => d.unit.clone(),
            },
            domain: ParameterDomain::Real,
            role: ParameterRole::CovariateMean,
        })
        .collect();
    operations.push(TransformOperation::JsonPatch {
        patch: vec![
            json!({"op": "replace", "path": format!("/scientific_model/random_effects/{block_index}"),
                   "value": new_block}),
            json!({"op": "add", "path": "/scientific_model/frem",
                   "value": serde_json::to_value(&frem).map_err(|e| MantraError::Serialization(e.to_string()))?}),
        ],
    });
    let transformed = apply_operations(base_bytes, &operations, Gate::Compile)
        .map_err(|error| refuse(format!("the FREM package does not compile: {error}")))?;

    let mut held = Vec::new();
    if request.hold_response_covariance {
        held.push(HeldTarget::RandomEffectGroup {
            block: block.id.clone(),
            effects: block.effects.clone(),
        });
    }
    if request.hold_means {
        held.extend(request.covariates.iter().map(|c| HeldTarget::Parameter {
            id: SemanticId(c.mean_id()),
        }));
    }
    let mut patterns: BTreeMap<Vec<String>, usize> = BTreeMap::new();
    for s in 0..n_subjects {
        let observed: Vec<String> = request
            .covariates
            .iter()
            .zip(&data)
            .filter(|(_, d)| d.coordinates[s].is_some())
            .map(|(c, _)| c.covariate.clone())
            .collect();
        *patterns.entry(observed).or_default() += 1;
    }
    let record = FremConstructionRecord {
        schema_version: FREM_CONSTRUCTION_RECORD_SCHEMA.into(),
        request: request.clone(),
        base_semantic_hash: base_hash,
        frem_semantic_hash: transformed.semantic_hash.clone().unwrap_or_default(),
        block: block.id.0.clone(),
        targets: targets
            .iter()
            .map(|&i| block.effects[i].0.clone())
            .collect(),
        covariates: request
            .covariates
            .iter()
            .zip(&data)
            .enumerate()
            .map(|(a, (c, d))| FremCovariateRecord {
                covariate: c.covariate.clone(),
                effect: c.effect_id(),
                mean: c.mean_id(),
                transform: c.transform,
                unit: d.unit.clone(),
                recorded_unit: d.recorded_unit.clone(),
                observed: d.coordinates.iter().flatten().count(),
                missing: d.missing.clone(),
                coordinate_mean: means[a],
                coordinate_standard_deviation: covariance[a][a].sqrt(),
            })
            .collect(),
        patterns: patterns
            .into_iter()
            .map(|(observed, subjects)| FremPatternRecord { observed, subjects })
            .collect(),
        co_observed,
        initial_covariance: covariance,
        diagnostics,
    };
    Ok(FremConstruction {
        package: transformed.bytes,
        diff: transformed.diff,
        held_request: (!held.is_empty()).then(|| HeldParameterRequest::new(held)),
        record,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::request::{FremCovariateRequest, FREM_CONSTRUCTION_REQUEST_SCHEMA};
    use mantra_data::{compile_event_document, load_event_document};

    const BASE: &str = include_str!("../../../fixtures/one_compartment_oral.model.json");
    const EVENTS: &str =
        include_str!("../../../fixtures/frem/one_compartment_oral_frem.events.json");

    fn population() -> SegmentedPopulation {
        compile_event_document(&load_event_document(EVENTS.as_bytes()).unwrap().document).unwrap()
    }

    fn request(targets: Option<Vec<&str>>) -> FremConstructionRequest {
        FremConstructionRequest {
            schema_version: FREM_CONSTRUCTION_REQUEST_SCHEMA.into(),
            covariates: vec![
                FremCovariateRequest {
                    covariate: "WT".into(),
                    transform: FremTransform::Log { reference: 70.0 },
                    unit: None,
                    effect: None,
                    mean: None,
                },
                FremCovariateRequest {
                    covariate: "AGE".into(),
                    transform: FremTransform::Identity { reference: 40.0 },
                    unit: None,
                    effect: None,
                    mean: None,
                },
            ],
            targets: targets.map(|t| t.into_iter().map(String::from).collect()),
            hold_response_covariance: true,
            hold_means: false,
        }
    }

    #[test]
    fn a_construction_compiles_to_the_joint_block_and_records_what_the_data_held() {
        let built = construct(
            BASE.as_bytes(),
            &population(),
            &request(Some(vec!["ETA_CL", "ETA_V"])),
        )
        .unwrap();
        let plan = load_model_package(&built.package)
            .unwrap()
            .package
            .compile()
            .unwrap();
        let block = plan.frem().unwrap();
        assert_eq!(block.response_dimension, 3);
        // ETA_KA is a group of its own: the covariate rows have a structural zero there.
        assert!(!block.factor_entries.contains(&(3, 2)));
        assert_eq!(block.rows[0][..3], [0.0, 0.0, 0.0]);
        // The base response covariance is the plan's Omega to the bit.
        let base = load_model_package(BASE.as_bytes()).unwrap().package;
        assert_eq!(
            plan.omega,
            base.scientific_model.random_effects[0].covariance
        );
        let record = &built.record;
        assert_eq!(record.targets, vec!["ETA_CL", "ETA_V"]);
        assert_eq!(record.covariates[0].observed, 4);
        assert_eq!(record.covariates[0].missing["not_recorded"], 2);
        assert_eq!(record.patterns.iter().map(|p| p.subjects).sum::<usize>(), 6);
        assert_eq!(record.co_observed[0][1], 3);
        assert!((block.means[0] - record.covariates[0].coordinate_mean).abs() == 0.0);
        let held = built.held_request.unwrap();
        assert_eq!(held.held.len(), 1);
        assert!(!built.diff.changes.is_empty());
    }

    #[test]
    fn targets_that_cut_a_correlated_group_and_degenerate_covariates_are_refused() {
        let cut = construct(
            BASE.as_bytes(),
            &population(),
            &request(Some(vec!["ETA_CL"])),
        )
        .unwrap_err()
        .to_string();
        assert!(cut.contains("cut a group"), "{cut}");
        // A covariate with one observed value.
        let mut events: serde_json::Value = serde_json::from_str(EVENTS).unwrap();
        for record in events["records"].as_array_mut().unwrap() {
            if record["covariate"] == "AGE" && record["subject"] != "S01" {
                record.as_object_mut().unwrap().remove("value");
                record["missing"] = json!("not_recorded");
            }
        }
        let population = compile_event_document(
            &load_event_document(&serde_json::to_vec(&events).unwrap())
                .unwrap()
                .document,
        )
        .unwrap();
        let sparse = construct(BASE.as_bytes(), &population, &request(None))
            .unwrap_err()
            .to_string();
        assert!(sparse.contains("observed in 1 subject"), "{sparse}");
    }
}

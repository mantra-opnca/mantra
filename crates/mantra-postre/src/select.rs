//! `mantra postre select`: the dictionary, the surfaces, the reference, the subject folds, the
//! projection and the selection, in one report (`mantra.postre-selection/v1alpha1`).

use mantra_data::SegmentedPopulation;
use mantra_engine::KeyedRng;
use mantra_model::ScientificModel;
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::candidates::{dictionary, Dictionary};
use crate::objective::Recycled;
use crate::projection::{select, Selection, SelectionInputs};
use crate::reference::{fit_reference, Reference};
use crate::request::PostreRequest;
use crate::surface::{tuned_surfaces, Support, SurfaceKind, SurfaceRequest};
use crate::{bank::SurfaceBank, MATURITY, SURFACE_RECYCLED_OBJECTIVE};

pub const POSTRE_SELECTION_SCHEMA: &str = "mantra.postre-selection/v1alpha1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SelectionReport {
    pub schema_version: String,
    pub maturity: String,
    pub bank_digest: String,
    pub objective: String,
    pub surface: SurfaceKind,
    pub dictionary: Dictionary,
    pub reference: Reference,
    /// Subject folds (bank subject indices).
    pub folds: Vec<Vec<usize>>,
    pub selection: Selection,
    pub limitations: Vec<String>,
    /// The augmentation loop's rounds, when the request declares one.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub augmentation: Vec<crate::augment::AugmentationRound>,
}

/// Keyed subject folds: a seeded permutation dealt round robin.
pub fn subject_folds(subjects: usize, folds: usize, seed: u64) -> Vec<Vec<usize>> {
    let mut rng = KeyedRng::new(seed, Some("postre-folds"), 0, "subjects", "permutation");
    let mut order: Vec<usize> = (0..subjects).collect();
    for k in (1..order.len()).rev() {
        let j = (rng.sample_uniform() * (k + 1) as f64) as usize;
        order.swap(k, j.min(k));
    }
    let mut out = vec![Vec::new(); folds];
    for (position, subject) in order.into_iter().enumerate() {
        out[position % folds].push(subject);
    }
    for fold in &mut out {
        fold.sort_unstable();
    }
    out
}

/// Runs the selection on a checked bank.
pub fn run_selection(
    bank: &SurfaceBank,
    model: &ScientificModel,
    population: &SegmentedPopulation,
    request: &PostreRequest,
    order: mantra_types::ReductionOrder,
    threads: Option<usize>,
) -> Result<SelectionReport> {
    run_selection_with(bank, model, population, request, order, threads, None)
}

/// The dictionary and the reference fit on a bank: the selection's first half.
pub fn reference_on(
    bank: &SurfaceBank,
    model: &ScientificModel,
    population: &SegmentedPopulation,
    request: &PostreRequest,
    order: mantra_types::ReductionOrder,
    threads: Option<usize>,
) -> Result<(Dictionary, Reference)> {
    request.validate()?;
    let missing = |section: &str| {
        MantraError::Validation(format!(
            "`mantra postre select` needs the request's `{section}` section"
        ))
    };
    let candidates = request
        .candidates
        .as_ref()
        .ok_or_else(|| missing("candidates"))?;
    let reference_request = request
        .reference
        .as_ref()
        .ok_or_else(|| missing("reference"))?;
    let surface_request = surface_request_of(request)?;
    let dictionary = dictionary(bank, model, population, candidates)?;
    if dictionary.groups.is_empty() {
        return Err(MantraError::Validation(format!(
            "no candidate group joined the dictionary: {:?}",
            dictionary.refused
        )));
    }
    let surfaces = tuned_surfaces(
        bank,
        surface_request.primary,
        &surface_request,
        None,
        threads,
    )?;
    let support = Support::of(bank, &surfaces, &surface_request.support)?;
    let anchor: Vec<f64> = bank.axes.iter().map(|axis| axis.base).collect();
    let full = dictionary.full();
    let recycled = Recycled::new(&dictionary, &surfaces, &support, &anchor, &full, order);
    let reference = fit_reference(
        &recycled,
        reference_labels(&dictionary),
        reference_request,
        threads,
    )?;
    Ok((dictionary, reference))
}

fn surface_request_of(request: &PostreRequest) -> Result<SurfaceRequest> {
    match &request.surface {
        Some(surface) => Ok(surface.clone()),
        None => serde_json::from_value(serde_json::json!({}))
            .map_err(|e| MantraError::Serialization(e.to_string())),
    }
}

fn reference_labels(dictionary: &Dictionary) -> Vec<String> {
    dictionary
        .columns(&dictionary.full())
        .iter()
        .map(|c| {
            let group = &dictionary.groups[c.group];
            format!(
                "{}:{}",
                group.id, group.forms[c.form].coefficients[c.function]
            )
        })
        .collect()
}

/// [`run_selection`], reading `reference` where one was already fitted on this bank.
pub fn run_selection_with(
    bank: &SurfaceBank,
    model: &ScientificModel,
    population: &SegmentedPopulation,
    request: &PostreRequest,
    order: mantra_types::ReductionOrder,
    threads: Option<usize>,
    reference: Option<Reference>,
) -> Result<SelectionReport> {
    request.validate()?;
    let missing = |section: &str| {
        MantraError::Validation(format!(
            "`mantra postre select` needs the request's `{section}` section"
        ))
    };
    let candidates = request
        .candidates
        .as_ref()
        .ok_or_else(|| missing("candidates"))?;
    let reference_request = request
        .reference
        .as_ref()
        .ok_or_else(|| missing("reference"))?;
    let selection_request = request
        .selection
        .as_ref()
        .ok_or_else(|| missing("selection"))?;
    let surface_request: SurfaceRequest = match &request.surface {
        Some(surface) => surface.clone(),
        None => serde_json::from_value(serde_json::json!({}))
            .map_err(|e| MantraError::Serialization(e.to_string()))?,
    };
    let digest = bank
        .digest
        .clone()
        .ok_or_else(|| MantraError::Validation("the bank has no digest".into()))?;
    if digest != crate::bank::bank_digest(bank)? {
        return Err(MantraError::Validation(
            "the bank's digest does not match its content (`mantra postre check`)".into(),
        ));
    }
    let dictionary = dictionary(bank, model, population, candidates)?;
    if dictionary.groups.is_empty() {
        return Err(MantraError::Validation(format!(
            "no candidate group joined the dictionary: {:?}",
            dictionary.refused
        )));
    }
    let kind = surface_request.primary;
    let surfaces = tuned_surfaces(bank, kind, &surface_request, None, threads)?;
    let support = Support::of(bank, &surfaces, &surface_request.support)?;
    let anchor: Vec<f64> = bank.axes.iter().map(|axis| axis.base).collect();
    let full = dictionary.full();
    let recycled = Recycled::new(&dictionary, &surfaces, &support, &anchor, &full, order);
    let reference = match reference {
        Some(reference) => reference,
        None => fit_reference(
            &recycled,
            reference_labels(&dictionary),
            reference_request,
            threads,
        )?,
    };
    let folds = subject_folds(
        bank.subjects.len(),
        selection_request.folds,
        selection_request.fold_seed,
    );
    let mut fold_surfaces = Vec::new();
    let mut fold_supports = Vec::new();
    for held in &folds {
        let training: Vec<usize> = (0..bank.subjects.len())
            .filter(|i| !held.contains(i))
            .collect();
        let surfaces = tuned_surfaces(bank, kind, &surface_request, Some(&training), threads)?;
        fold_supports.push(Support::of(bank, &surfaces, &surface_request.support)?);
        fold_surfaces.push(surfaces);
    }
    let mut leakage = Vec::new();
    for spec in &candidates.groups {
        for form in &spec.forms {
            use mantra_screening::covariate_score::request::{FormSpec, KnotSpec};
            let derived = match form {
                FormSpec::Linear { reference }
                | FormSpec::FractionalPolynomial { reference, .. } => reference.is_none(),
                FormSpec::RestrictedCubicSpline { knots, reference } => {
                    reference.is_none() || matches!(knots, KnotSpec::Quantiles { .. })
                }
                FormSpec::TreatmentContrasts { reference_level } => reference_level.is_none(),
            };
            if derived {
                leakage.push(format!(
                    "{}~{}: a reference or knots taken from every subject's values",
                    spec.individual_parameter, spec.covariate
                ));
            }
        }
    }
    let selection = select(
        &SelectionInputs {
            dictionary: &dictionary,
            surfaces: &surfaces,
            anchor: &anchor,
            reference: &reference,
            fold_surfaces: &fold_surfaces,
            folds: &folds,
            support: &support,
            fold_supports: &fold_supports,
            order,
            threads,
            fold_leakage: leakage,
            reference_fold_scale: match reference_request.arm {
                crate::reference::ReferenceArm::GaussianMap { scale, .. } => scale,
                _ => selection_request.fold_prior_scale,
            },
            reference_fold_starts: match reference_request.arm {
                crate::reference::ReferenceArm::GaussianMap { starts, .. } => starts,
                _ => 0,
            },
        },
        selection_request,
    )?;
    Ok(SelectionReport {
        schema_version: POSTRE_SELECTION_SCHEMA.into(),
        maturity: MATURITY.into(),
        bank_digest: digest,
        objective: SURFACE_RECYCLED_OBJECTIVE.into(),
        surface: kind,
        dictionary,
        reference,
        folds,
        selection,
        limitations: bank.limitations.clone(),
        augmentation: Vec::new(),
    })
}

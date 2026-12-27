//! Exporting a PostRe structure for a direct Bayesian fit (issue #379,
//! `docs/bayesian-covariate-search.md`): the structure's model package, a population prior of a
//! declared shrinkage family over that structure's coefficient groups (the groups, units and
//! hyperparameters a bank reference reads), an optional held request for the nuisance
//! coordinates a bank holds, and a record of where each came from.
//!
//! Only the structure and the starting values transfer. No recycled posterior is written as a
//! prior: the exported prior is the declared one, and the direct fit reads the original records.

use mantra_data::canonical_hash;
use mantra_fit::population_prior::{
    CoefficientGroup, PopulationPriorDocument, PopulationPriorFactor, PriorMeasure,
    ShrinkageFamily, POPULATION_PRIOR_SCHEMA,
};
use mantra_fit::FitResult;
use mantra_model::held::{HeldParameterRequest, HeldTarget};
use mantra_model::{ModelPackage, ParameterRole};
use mantra_types::{MantraError, Result, SemanticId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::candidates::Dictionary;
use crate::individual::IndividualBank;
use crate::objective::structure_package;
use crate::reference::CoefficientScale;
use crate::MATURITY;

pub const POSTRE_EXPORT_SCHEMA: &str = "mantra.postre-export/v1alpha1";

/// What the direct fit does with the coordinates that are not candidate coefficients.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ExportNuisance {
    /// Every parameter of the package is sampled; no held request is written.
    Free,
    /// What a draw bank holds is held: every structural and residual parameter that is not one
    /// of the bank's locations. The locations and Omega are sampled, as the bank samples them.
    HeldAsBank,
    /// As `held_as_bank`, and every subject-level random-effect block is held at the base fit's
    /// covariance too: the coefficients and the locations alone are sampled.
    HeldWithOmega,
}

/// The request's `export` section: the prior the direct fit reads and what it holds. Nothing
/// is defaulted but the coefficients' unit, which is a bank reference's own default.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExportRequest {
    pub prior: ShrinkageFamily,
    pub nuisance: ExportNuisance,
    #[serde(default)]
    pub coefficient_scale: CoefficientScale,
}

/// Where the exported structure came from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExportSource {
    /// `full_dictionary`, or the schema of the report that selected the structure.
    pub kind: String,
    /// The canonical SHA-256 of that report; none for the full dictionary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub report_digest: Option<String>,
}

/// The record of an export (`mantra.postre-export/v1alpha1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExportRecord {
    pub schema_version: String,
    pub maturity: String,
    pub bank_digest: String,
    /// Present where no bank was read: the structure was built from the fit and the request
    /// alone (`individual::structure_only_bank`), `bank_digest` is that structure's, and this
    /// says so with what a bank would have refused the base fit for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub no_bank: Option<String>,
    /// The fingerprint of the population the bank was built on: the training subjects.
    pub population_fingerprint: String,
    /// The canonical SHA-256 of the base fit the bank read.
    pub base_fit_digest: String,
    pub source: ExportSource,
    /// The structure: each dictionary group's form (0: absent).
    pub structure: Vec<usize>,
    pub structure_label: String,
    pub groups: Vec<CoefficientGroup>,
    /// Each coefficient's unit `u`: the prior reads `u beta`.
    pub units: Vec<ExportCoefficient>,
    pub prior: ShrinkageFamily,
    pub nuisance: ExportNuisance,
    /// What is sampled and what is held, and how that differs from the bank's own reference.
    pub nuisance_statement: Vec<String>,
    /// The semantic hash of the exported package and the digests of the documents beside it.
    pub package_semantic_hash: String,
    pub prior_digest: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held_digest: Option<String>,
    pub transfers: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExportCoefficient {
    pub parameter: String,
    pub label: String,
    pub unit: f64,
    /// The value written into the package: the direct fit's start.
    pub start: f64,
}

/// An export: three documents and their record.
#[derive(Debug, Clone)]
pub struct Export {
    pub package: ModelPackage,
    pub prior: PopulationPriorDocument,
    pub held: Option<HeldParameterRequest>,
    pub record: ExportRecord,
}

pub struct ExportInputs<'a> {
    pub package: &'a ModelPackage,
    pub fit: &'a FitResult,
    pub bank: &'a IndividualBank,
    pub dictionary: &'a Dictionary,
    pub structure: &'a [usize],
    /// The structure's coefficients, in column order; none starts every one at zero.
    pub coefficients: Option<&'a [f64]>,
    pub prior: ShrinkageFamily,
    pub coefficient_scale: CoefficientScale,
    pub nuisance: ExportNuisance,
    pub source: ExportSource,
}

const TRANSFERS: &str = "the structure and the starting values only: the prior is the declared \
                         one, and no posterior of the recycled objective is written as a prior";

pub fn export(inputs: &ExportInputs<'_>) -> Result<Export> {
    let refuse = |message: String| Err(MantraError::Validation(message));
    let dictionary = inputs.dictionary;
    if inputs.structure.len() != dictionary.groups.len() {
        return refuse(format!(
            "the structure names {} group(s) and the dictionary has {}",
            inputs.structure.len(),
            dictionary.groups.len()
        ));
    }
    for (group, &level) in dictionary.groups.iter().zip(inputs.structure) {
        if level > group.forms.len() {
            return refuse(format!(
                "group `{}` has {} form(s); the structure names form {level}",
                group.id,
                group.forms.len()
            ));
        }
    }
    let columns = dictionary.columns(inputs.structure);
    if columns.is_empty() {
        return refuse(
            "the structure carries no candidate coefficient: there is nothing for a shrinkage \
             prior to act on"
                .into(),
        );
    }
    let start = match inputs.coefficients {
        Some(values) if values.len() != columns.len() => {
            return refuse(format!(
                "the structure has {} coefficient(s) and {} start(s) were given",
                columns.len(),
                values.len()
            ))
        }
        Some(values) => values.to_vec(),
        None => vec![0.0; columns.len()],
    };
    let package = structure_package(
        inputs.package,
        &inputs.fit.model,
        dictionary,
        inputs.structure,
        &start,
    )?;
    let labels = dictionary.coefficient_labels(&columns);
    let units = inputs.coefficient_scale.units_of(dictionary, &columns)?;
    let ids: Vec<String> = columns
        .iter()
        .map(|c| dictionary.groups[c.group].forms[c.form].coefficients[c.function].clone())
        .collect();
    let mut groups: Vec<CoefficientGroup> = Vec::new();
    let mut seen: Vec<usize> = Vec::new();
    for (column, id) in columns.iter().zip(&ids) {
        match seen.iter().position(|g| *g == column.group) {
            Some(k) => groups[k].parameters.push(id.clone()),
            None => {
                seen.push(column.group);
                groups.push(CoefficientGroup {
                    id: dictionary.groups[column.group].id.clone(),
                    parameters: vec![id.clone()],
                    weight: None,
                });
            }
        }
    }
    let unit_map: std::collections::BTreeMap<String, f64> = ids
        .iter()
        .cloned()
        .zip(units.iter().copied())
        .filter(|(_, unit)| *unit != 1.0)
        .collect();
    let mut factors = vec![match inputs.prior {
        ShrinkageFamily::RegularizedHorseshoe {
            global,
            local,
            slab,
        } => PopulationPriorFactor::RegularizedHorseshoe {
            groups: groups.clone(),
            units: unit_map,
            global,
            local,
            slab,
        },
        ShrinkageFamily::BayesianGroupLasso { rate } => PopulationPriorFactor::BayesianGroupLasso {
            groups: groups.clone(),
            units: unit_map,
            rate,
        },
    }];

    // The nuisance coordinates: what is sampled takes an explicit flat factor, what is held is
    // named in the held request.
    let model = &package.scientific_model;
    let locations: Vec<&str> = inputs
        .bank
        .axes
        .iter()
        .map(|axis| axis.population.as_str())
        .collect();
    let is_coefficient = |id: &str| ids.iter().any(|c| c == id);
    let mut sampled: Vec<String> = Vec::new();
    let mut held: Vec<HeldTarget> = Vec::new();
    for parameter in &model.parameters {
        let id = parameter.id.0.as_str();
        if is_coefficient(id)
            || !matches!(
                parameter.role,
                ParameterRole::Structural | ParameterRole::Residual
            )
        {
            continue;
        }
        if inputs.nuisance == ExportNuisance::Free || locations.contains(&id) {
            sampled.push(id.to_string());
        } else {
            held.push(HeldTarget::Parameter {
                id: SemanticId(id.to_string()),
            });
        }
    }
    if !sampled.is_empty() {
        factors.push(PopulationPriorFactor::Flat {
            parameters: sampled.clone(),
            effects: Vec::new(),
            measure: PriorMeasure::Chart,
        });
    }
    let mut statement = vec![format!(
        "sampled under an explicit flat factor on their chart coordinates, as a bank reference \
         samples its locations: {}",
        sampled.join(", ")
    )];
    for block in &model.random_effects {
        // A block-diagonal block is several covariance units: one factor, or held group, each.
        let units: Vec<Vec<SemanticId>> = match &block.structure {
            Some(mantra_model::CovarianceStructure::BlockDiagonal { blocks }) => blocks.clone(),
            _ => vec![block.effects.clone()],
        };
        for unit in units {
            if inputs.nuisance == ExportNuisance::HeldWithOmega {
                held.push(HeldTarget::RandomEffectGroup {
                    block: block.id.clone(),
                    effects: unit,
                });
            } else {
                factors.push(PopulationPriorFactor::Flat {
                    parameters: Vec::new(),
                    effects: unit.iter().map(|e| e.0.clone()).collect(),
                    measure: PriorMeasure::Natural,
                });
            }
        }
    }
    statement.push(match inputs.nuisance {
        ExportNuisance::HeldWithOmega => {
            "every random-effect covariance is held at the base fit's; a bank reference samples \
             Omega, so it matches this fit only as its `omega_scale` tends to zero"
                .into()
        }
        _ => "every random-effect covariance is sampled under a flat factor on its entries; a \
              bank reference's Omega is instead under no prior or a Gaussian of `omega_scale` on \
              its log-Cholesky coordinates about the base fit's, a law this vocabulary has no \
              factor for (a flat law on that chart gives an improper posterior), so the two \
              differ in Omega's prior"
            .into(),
    });
    if !held.is_empty() {
        statement.push(match inputs.nuisance {
            ExportNuisance::Free => unreachable!("a free export holds nothing"),
            _ => "every other structural and residual parameter is held at the base fit's, as \
                  the bank's draws hold them"
                .into(),
        });
    } else if inputs.nuisance == ExportNuisance::Free {
        statement.push(
            "nothing is held: residual parameters and every structural parameter are sampled, \
             where a bank holds what its draws were made under"
                .into(),
        );
    }
    let prior = PopulationPriorDocument {
        schema_version: POPULATION_PRIOR_SCHEMA.into(),
        description: Some(format!(
            "exported by mantra postre export for structure `{}`",
            dictionary.label(inputs.structure)
        )),
        factors,
        provenance: None,
        policy: None,
    };
    prior.validate()?;
    let held = (!held.is_empty()).then(|| HeldParameterRequest::new(held));
    let record = ExportRecord {
        schema_version: POSTRE_EXPORT_SCHEMA.into(),
        maturity: MATURITY.into(),
        bank_digest: inputs.bank.digest.clone().unwrap_or_default(),
        no_bank: inputs
            .bank
            .is_structure_only()
            .then(|| inputs.bank.limitations[0].clone()),
        population_fingerprint: inputs.bank.pins.population_fingerprint.clone(),
        base_fit_digest: inputs.bank.pins.fit_digest.clone(),
        source: inputs.source.clone(),
        structure: inputs.structure.to_vec(),
        structure_label: dictionary.label(inputs.structure),
        groups,
        units: ids
            .iter()
            .zip(&labels)
            .zip(units.iter().zip(&start))
            .map(|((parameter, label), (&unit, &start))| ExportCoefficient {
                parameter: parameter.clone(),
                label: label.clone(),
                unit,
                start,
            })
            .collect(),
        prior: inputs.prior,
        nuisance: inputs.nuisance,
        nuisance_statement: statement,
        package_semantic_hash: mantra_model::scientific_model_semantic_hash(
            &package.scientific_model,
        )?,
        prior_digest: prior.digest()?,
        held_digest: held.as_ref().map(canonical_hash).transpose()?,
        transfers: TRANSFERS.into(),
    };
    Ok(Export {
        package,
        prior,
        held,
        record,
    })
}

//! `mantra.pbpk-compound/v1alpha1`: what is known about a drug (issue #342). Every quantity has a
//! unit and a stated physical basis (plasma or blood, bound or unbound, parent or metabolite, an
//! assay's matrix) so the compiler can refuse a mismatch by name instead of guessing one.

use crate::quantity::{fraction, Quantity};
use crate::refuse;
use mantra_types::Result;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub const COMPOUND_SCHEMA: &str = "mantra.pbpk-compound/v1alpha1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PbpkCompound {
    pub schema_version: String,
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Where the values come from; required and non-blank.
    pub provenance: String,
    /// The molar mass (e.g. `g/mol`), which relates a mass amount to a molar one and a parent
    /// amount to a metabolite's.
    pub molar_mass: Quantity,
    #[serde(flatten)]
    pub disposition: Disposition,
    /// How the compound is absorbed after an extravascular (oral) dose; absent, the compiled
    /// model accepts no extravascular dose.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub absorption: Option<Absorption>,
    /// Metabolites formed by the hepatic clearance, each with its own disposition.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub metabolites: Vec<Metabolite>,
    /// What this compound does to an enzyme when it is the perpetrator of an interaction.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub perpetrator: Option<Perpetrator>,
}

/// The disposition properties a compound and each of its metabolites declare.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Disposition {
    /// The unbound fraction in plasma, in (0, 1].
    pub fraction_unbound_plasma: f64,
    /// The blood-to-plasma concentration ratio, positive.
    pub blood_to_plasma_ratio: f64,
    /// `log P` (and `log D` at pH 7.4 for the adipose), read by the predictors.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lipophilicity: Option<Lipophilicity>,
    /// The ionization class and `pKa`, read by the Rodgers-Rowland predictor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ionization: Option<Ionization>,
    /// Tissue partition coefficients: supplied, or by a named predictor.
    pub partition: PartitionSpec,
    /// The hepatic clearance; absent, no hepatic elimination.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hepatic_clearance: Option<HepaticClearance>,
    /// The renal clearance; absent, no renal elimination.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub renal_clearance: Option<RenalClearance>,
    /// Permeability-surface area products by organ (e.g. `L/h`), required for each organ the
    /// model declares permeability-limited.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub permeability: BTreeMap<String, Quantity>,
    /// The enzyme turnover a perpetrator acts on (the victim's declaration).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enzyme: Option<EnzymeTurnover>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Lipophilicity {
    pub log_p: f64,
    /// `log D` at pH 7.4; the Poulin-Theil predictor reads it for the adipose.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_d_74: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Ionization {
    pub class: IonizationClass,
    /// Required for every class but `neutral`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pka: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum IonizationClass {
    Neutral,
    Acid,
    /// A base with `pKa` below 7, treated by Rodgers and Rowland (2006) with the acids and
    /// neutrals.
    WeakBase,
    /// A base with `pKa` of 7 or above, treated by Rodgers and Rowland (2005).
    StrongBase,
}

/// Tissue partition coefficients.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum PartitionSpec {
    /// Coefficients given by organ, on a stated basis.
    Supplied {
        basis: PartitionBasis,
        coefficients: BTreeMap<String, f64>,
    },
    /// Poulin and Theil (2002): tissue-to-plasma coefficients from tissue and plasma lipid and
    /// water fractions, `log P` (the adipose from `log D` at 7.4) and the unbound fraction.
    PoulinTheil,
    /// Rodgers and Rowland (2005, 2006): tissue-to-plasma coefficients from tissue water,
    /// lipid and phospholipid fractions, ionization at the intracellular and plasma pH and the
    /// binding to acidic phospholipids (bases) or plasma proteins (acids, neutrals).
    RodgersRowland,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PartitionBasis {
    /// Total tissue concentration over total plasma concentration (`Kp`).
    TissueToPlasma,
    /// Total tissue concentration over total blood concentration (`Kb = Kp / BP`).
    TissueToBlood,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum HepaticClearance {
    /// An unbound intrinsic clearance (e.g. `L/h`), acting on the unbound plasma concentration
    /// leaving the liver (the well-stirred model).
    IntrinsicUnbound { clearance: Quantity },
    /// An in-vitro intrinsic clearance scaled to the liver: microsomal (`uL/min/mg` protein,
    /// scaled by microsomal protein per gram of liver and the liver mass) or hepatocyte
    /// (`uL/min/10*6` cells, scaled by hepatocellularity and the liver mass), each divided by the
    /// unbound fraction in the incubation.
    InVitro {
        assay: InVitroAssay,
        /// The unbound fraction in the incubation, in (0, 1].
        fraction_unbound_incubation: f64,
        /// Where the assay comes from; required and non-blank.
        provenance: String,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum InVitroAssay {
    Microsomes { clearance: Quantity },
    Hepatocytes { clearance: Quantity },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RenalClearance {
    /// Filtration of the unbound plasma concentration at the glomerular filtration rate.
    #[serde(default)]
    pub glomerular_filtration: bool,
    /// Saturable tubular secretion of the unbound concentration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub secretion: Option<SaturableSecretion>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SaturableSecretion {
    /// The maximal rate (e.g. `mg/h`).
    pub vmax: Quantity,
    /// The unbound plasma concentration at half the maximal rate (e.g. `mg/L`).
    pub km: Quantity,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Absorption {
    /// The first-order absorption rate constant (e.g. `1/h`) from the lumen into the gut tissue.
    pub rate: Quantity,
    /// With a single depot: the fraction absorbed, in (0, 1]; the rest leaves the lumen to the
    /// feces at the same rate. Refused with `transit`, where the absorbed fraction is what the
    /// transit chain gives.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fraction_absorbed: Option<f64>,
    /// A compartmental absorption and transit chain (Yu and Amidon, 1999): a stomach emptying
    /// into `segments` serial segments, each absorbing at `rate` and passing on at
    /// `transit_rate`; the last passes to the feces.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transit: Option<CompartmentalTransit>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CompartmentalTransit {
    pub segments: usize,
    /// The transit rate constant between segments (e.g. `1/h`).
    pub transit_rate: Quantity,
    /// The gastric emptying rate constant (e.g. `1/h`).
    pub gastric_emptying: Quantity,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Metabolite {
    pub id: String,
    pub molar_mass: Quantity,
    /// The fraction of the parent's hepatic elimination that forms this metabolite, in (0, 1];
    /// the fractions of every metabolite sum to at most one.
    pub fraction_formed: f64,
    #[serde(flatten)]
    pub disposition: Disposition,
}

/// What a perpetrator does to the victim's enzyme. Each mechanism reads the perpetrator's unbound
/// liver concentration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Perpetrator {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reversible_inhibition: Option<ReversibleInhibition>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mechanism_based_inactivation: Option<MechanismBasedInactivation>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub induction: Option<Induction>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReversibleInhibition {
    /// The unbound inhibition constant (e.g. `mg/L`).
    pub ki: Quantity,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MechanismBasedInactivation {
    /// The maximal inactivation rate constant (e.g. `1/h`).
    pub kinact: Quantity,
    /// The unbound concentration at half the maximal inactivation rate (e.g. `mg/L`).
    pub ki_app: Quantity,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Induction {
    /// The maximal fold increase of enzyme synthesis over baseline (dimensionless, nonnegative).
    pub emax: f64,
    /// The unbound concentration at half the maximal induction (e.g. `mg/L`).
    pub ec50: Quantity,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EnzymeTurnover {
    pub id: String,
    /// The enzyme's degradation rate constant (e.g. `1/h`); synthesis at baseline balances it.
    pub kdeg: Quantity,
}

impl PbpkCompound {
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != COMPOUND_SCHEMA {
            return Err(refuse(format!(
                "compound `{}`: schema_version `{}` is not `{COMPOUND_SCHEMA}`",
                self.id, self.schema_version
            )));
        }
        check_id(&self.id, "compound")?;
        if self.provenance.trim().is_empty() {
            return Err(refuse(format!(
                "compound `{}`: provenance is blank",
                self.id
            )));
        }
        let what = format!("compound `{}`", self.id);
        self.molar_mass
            .positive_in_unit("g/mol", &format!("{what} molar_mass"))?;
        self.disposition.validate(&what)?;
        if let Some(absorption) = &self.absorption {
            absorption.validate(&what)?;
        }
        let mut ids = BTreeSet::new();
        let mut formed = 0.0;
        for metabolite in &self.metabolites {
            check_id(&metabolite.id, &format!("{what} metabolite"))?;
            if metabolite.id == self.id || !ids.insert(metabolite.id.clone()) {
                return Err(refuse(format!(
                    "{what}: metabolite id `{}` is not distinct",
                    metabolite.id
                )));
            }
            let m = format!("{what} metabolite `{}`", metabolite.id);
            metabolite
                .molar_mass
                .positive_in_unit("g/mol", &format!("{m} molar_mass"))?;
            fraction(
                metabolite.fraction_formed,
                &format!("{m} fraction_formed"),
                false,
                true,
            )?;
            formed += metabolite.fraction_formed;
            metabolite.disposition.validate(&m)?;
            if metabolite.disposition.enzyme.is_some() {
                return Err(refuse(format!(
                    "{m}: a metabolite declares no enzyme turnover"
                )));
            }
        }
        if formed > 1.0 + 1e-12 {
            return Err(refuse(format!(
                "{what}: the metabolites' fractions formed sum to {formed}, above one"
            )));
        }
        if !self.metabolites.is_empty() && self.disposition.hepatic_clearance.is_none() {
            return Err(refuse(format!(
                "{what}: metabolites are formed by the hepatic clearance, and none is declared"
            )));
        }
        if let Some(perpetrator) = &self.perpetrator {
            perpetrator.validate(&what)?;
        }
        Ok(())
    }

    pub fn metabolite(&self, id: &str) -> Option<&Metabolite> {
        self.metabolites.iter().find(|m| m.id == id)
    }
}

pub(crate) fn check_id(id: &str, what: &str) -> Result<()> {
    if id.trim().is_empty() {
        return Err(refuse(format!("{what}: id is blank")));
    }
    if !id.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        return Err(refuse(format!(
            "{what}: id `{id}` must be ASCII letters, digits and underscores (it names compiled \
             states and parameters)"
        )));
    }
    Ok(())
}

impl Disposition {
    pub fn validate(&self, what: &str) -> Result<()> {
        fraction(
            self.fraction_unbound_plasma,
            &format!("{what} fraction_unbound_plasma"),
            false,
            true,
        )?;
        if !(self.blood_to_plasma_ratio.is_finite() && self.blood_to_plasma_ratio > 0.0) {
            return Err(refuse(format!(
                "{what} blood_to_plasma_ratio: {} is not positive",
                self.blood_to_plasma_ratio
            )));
        }
        if let Some(l) = &self.lipophilicity {
            if !l.log_p.is_finite() || l.log_d_74.is_some_and(|d| !d.is_finite()) {
                return Err(refuse(format!(
                    "{what} lipophilicity: a value is not finite"
                )));
            }
        }
        if let Some(ionization) = &self.ionization {
            match (ionization.class, ionization.pka) {
                (IonizationClass::Neutral, Some(_)) => {
                    return Err(refuse(format!(
                        "{what} ionization: a neutral compound declares no pKa"
                    )))
                }
                (IonizationClass::Neutral, None) => {}
                (class, None) => {
                    return Err(refuse(format!(
                        "{what} ionization: class `{class:?}` needs a pKa"
                    )))
                }
                (class, Some(pka)) => {
                    if !pka.is_finite() {
                        return Err(refuse(format!("{what} ionization: pKa is not finite")));
                    }
                    let strong = pka >= 7.0;
                    if class == IonizationClass::StrongBase && !strong {
                        return Err(refuse(format!(
                            "{what} ionization: a strong_base has pKa of 7 or above, found {pka}"
                        )));
                    }
                    if class == IonizationClass::WeakBase && strong {
                        return Err(refuse(format!(
                            "{what} ionization: a weak_base has pKa below 7, found {pka}"
                        )));
                    }
                }
            }
        }
        match &self.partition {
            PartitionSpec::Supplied { coefficients, .. } => {
                if coefficients.is_empty() {
                    return Err(refuse(format!("{what} partition: no coefficient supplied")));
                }
                for (organ, value) in coefficients {
                    if !(value.is_finite() && *value > 0.0) {
                        return Err(refuse(format!(
                            "{what} partition coefficient of `{organ}`: {value} is not positive"
                        )));
                    }
                }
            }
            PartitionSpec::PoulinTheil => {
                if self.lipophilicity.is_none() {
                    return Err(refuse(format!(
                        "{what} partition: the Poulin-Theil predictor reads log P, and no \
                         lipophilicity is declared"
                    )));
                }
            }
            PartitionSpec::RodgersRowland => {
                if self.lipophilicity.is_none() || self.ionization.is_none() {
                    return Err(refuse(format!(
                        "{what} partition: the Rodgers-Rowland predictor reads log P and the \
                         ionization class and pKa; declare both"
                    )));
                }
            }
        }
        if let Some(hepatic) = &self.hepatic_clearance {
            match hepatic {
                HepaticClearance::IntrinsicUnbound { clearance } => {
                    clearance.positive_in_unit("L/h", &format!("{what} hepatic clearance"))?;
                }
                HepaticClearance::InVitro {
                    assay,
                    fraction_unbound_incubation,
                    provenance,
                } => {
                    fraction(
                        *fraction_unbound_incubation,
                        &format!("{what} fraction_unbound_incubation"),
                        false,
                        true,
                    )?;
                    if provenance.trim().is_empty() {
                        return Err(refuse(format!(
                            "{what} in-vitro clearance: provenance is blank"
                        )));
                    }
                    match assay {
                        InVitroAssay::Microsomes { clearance } => {
                            clearance.positive_in_unit(
                                "uL/min/mg",
                                &format!("{what} microsomal clearance"),
                            )?;
                        }
                        InVitroAssay::Hepatocytes { clearance } => {
                            clearance.positive_in_unit(
                                "uL/min/10*6",
                                &format!("{what} hepatocyte clearance"),
                            )?;
                        }
                    }
                }
            }
        }
        if let Some(renal) = &self.renal_clearance {
            if !renal.glomerular_filtration && renal.secretion.is_none() {
                return Err(refuse(format!(
                    "{what} renal_clearance declares neither filtration nor secretion"
                )));
            }
            if let Some(secretion) = &renal.secretion {
                secretion
                    .vmax
                    .positive_in_unit("mg/h", &format!("{what} secretion vmax"))?;
                secretion
                    .km
                    .positive_in_unit("mg/L", &format!("{what} secretion km"))?;
            }
        }
        for (organ, ps) in &self.permeability {
            ps.positive_in_unit("L/h", &format!("{what} permeability of `{organ}`"))?;
        }
        if let Some(enzyme) = &self.enzyme {
            check_id(&enzyme.id, &format!("{what} enzyme"))?;
            enzyme
                .kdeg
                .positive_in_unit("1/h", &format!("{what} enzyme `{}` kdeg", enzyme.id))?;
        }
        Ok(())
    }
}

impl Absorption {
    fn validate(&self, what: &str) -> Result<()> {
        self.rate
            .positive_in_unit("1/h", &format!("{what} absorption rate"))?;
        match (&self.transit, self.fraction_absorbed) {
            (None, None) => {
                return Err(refuse(format!(
                    "{what} absorption: a single depot needs fraction_absorbed"
                )))
            }
            (None, Some(fa)) => {
                fraction(fa, &format!("{what} fraction_absorbed"), false, true)?;
            }
            (Some(_), Some(_)) => {
                return Err(refuse(format!(
                    "{what} absorption: fraction_absorbed is refused with a transit chain, whose \
                     absorbed fraction is what the chain gives"
                )))
            }
            (Some(transit), None) => {
                if transit.segments == 0 {
                    return Err(refuse(format!(
                        "{what} absorption transit: at least one segment"
                    )));
                }
                transit
                    .transit_rate
                    .positive_in_unit("1/h", &format!("{what} transit_rate"))?;
                transit
                    .gastric_emptying
                    .positive_in_unit("1/h", &format!("{what} gastric_emptying"))?;
            }
        }
        Ok(())
    }
}

impl Perpetrator {
    fn validate(&self, what: &str) -> Result<()> {
        if self.reversible_inhibition.is_none()
            && self.mechanism_based_inactivation.is_none()
            && self.induction.is_none()
        {
            return Err(refuse(format!("{what} perpetrator declares no mechanism")));
        }
        if let Some(r) = &self.reversible_inhibition {
            r.ki.positive_in_unit("mg/L", &format!("{what} reversible_inhibition ki"))?;
        }
        if let Some(m) = &self.mechanism_based_inactivation {
            m.kinact
                .positive_in_unit("1/h", &format!("{what} inactivation kinact"))?;
            m.ki_app
                .positive_in_unit("mg/L", &format!("{what} inactivation ki_app"))?;
        }
        if let Some(i) = &self.induction {
            if !(i.emax.is_finite() && i.emax >= 0.0) {
                return Err(refuse(format!(
                    "{what} induction emax: {} is not a nonnegative number",
                    i.emax
                )));
            }
            i.ec50
                .positive_in_unit("mg/L", &format!("{what} induction ec50"))?;
        }
        Ok(())
    }
}

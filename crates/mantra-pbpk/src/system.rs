//! `mantra.pbpk-system/v1alpha1`: the physiology a PBPK model is built on (issue #342). Every
//! organ has a volume, a blood flow and a declared place in the circulation; every number carries
//! its unit and the document carries its provenance. There is no implicit "standard human": a
//! system is a document the modeler supplies, and the compiler refuses one whose flows do not
//! balance.

use crate::quantity::{fraction, Quantity};
use crate::refuse;
use mantra_types::Result;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

pub const SYSTEM_SCHEMA: &str = "mantra.pbpk-system/v1alpha1";

/// The relative tolerance within which the organ flows must sum to the cardiac output.
pub const FLOW_BALANCE_TOLERANCE: f64 = 1e-6;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PbpkSystem {
    pub schema_version: String,
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Where the numbers come from: a citation, a database and its version, or a statement that
    /// they are illustrative. Required and non-blank; a system is never a reference human by
    /// default.
    pub provenance: String,
    /// The body weight the organ volumes and flows belong to (a mass, e.g. `kg`).
    pub body_weight: Quantity,
    /// The cardiac output as blood flow (e.g. `L/h`): the lung's flow, and what the organ flows
    /// must sum to.
    pub cardiac_output: Quantity,
    /// The hematocrit, a fraction in (0, 1); read by the Rodgers-Rowland predictor.
    pub hematocrit: f64,
    /// The glomerular filtration rate (e.g. `L/h`), required by a compound that declares renal
    /// filtration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub glomerular_filtration_rate: Option<Quantity>,
    /// The liver's mass (e.g. `g`), required by in-vitro to in-vivo scaling of a hepatic
    /// clearance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub liver_mass: Option<Quantity>,
    /// Microsomal protein per gram of liver (e.g. `mg/g`), required to scale a microsomal assay.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub microsomal_protein_per_gram_liver: Option<Quantity>,
    /// Hepatocytes per gram of liver, as a count in millions per gram (`10*6/g`), required to
    /// scale a hepatocyte assay.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hepatocellularity: Option<Quantity>,
    /// The plasma's composition, read by the partition predictors.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plasma: Option<FluidComposition>,
    /// The blood cells' composition, read by the Rodgers-Rowland predictor for bases.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blood_cells: Option<TissueComposition>,
    /// The organs and blood pools. Exactly one `arterial_blood`, one `venous_blood` and one
    /// `lung`; at least one other organ.
    pub organs: Vec<Organ>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Organ {
    pub id: String,
    pub kind: OrganKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// The organ's volume (e.g. `L`): the whole tissue, blood in the vascular space included.
    pub volume: Quantity,
    /// The organ's blood flow (e.g. `L/h`). For the liver it is the hepatic arterial flow: the
    /// portal flow is the gut's and spleen's. Not declared for the blood pools and the lung,
    /// whose flow is the cardiac output.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blood_flow: Option<Quantity>,
    /// The vascular fraction of the volume, in (0, 1), required for a permeability-limited
    /// (two-space) tissue model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vascular_fraction: Option<f64>,
    /// The tissue's composition, read by the partition predictors.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub composition: Option<TissueComposition>,
}

/// Where an organ sits in the circulation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum OrganKind {
    ArterialBlood,
    VenousBlood,
    /// Receives the whole venous return and feeds the arterial pool.
    Lung,
    /// Receives its arterial flow and the portal outflow of the gut and spleen; the hepatic
    /// elimination site.
    Liver,
    /// The renal elimination site.
    Kidney,
    /// Drains into the liver (portal); the absorption site.
    Gut,
    /// Drains into the liver (portal).
    Spleen,
    /// A perfused tissue that drains into the venous pool; the Poulin-Theil predictor reads
    /// `log D` for it.
    Adipose,
    /// Any other perfused tissue that drains into the venous pool.
    Tissue,
}

impl OrganKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::ArterialBlood => "arterial_blood",
            Self::VenousBlood => "venous_blood",
            Self::Lung => "lung",
            Self::Liver => "liver",
            Self::Kidney => "kidney",
            Self::Gut => "gut",
            Self::Spleen => "spleen",
            Self::Adipose => "adipose",
            Self::Tissue => "tissue",
        }
    }

    /// A pool the blood flows through rather than a tissue with its own flow.
    pub fn is_blood_or_lung(self) -> bool {
        matches!(self, Self::ArterialBlood | Self::VenousBlood | Self::Lung)
    }

    /// Drains into the liver through the portal vein.
    pub fn is_portal(self) -> bool {
        matches!(self, Self::Gut | Self::Spleen)
    }
}

/// A tissue's composition for the partition predictors (fractions of the tissue volume unless
/// stated).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TissueComposition {
    /// Total water (Poulin-Theil).
    pub water: f64,
    /// Extracellular water (Rodgers-Rowland).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extracellular_water: Option<f64>,
    /// Intracellular water (Rodgers-Rowland).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intracellular_water: Option<f64>,
    pub neutral_lipids: f64,
    pub neutral_phospholipids: f64,
    /// Acidic phospholipids as a concentration in the tissue (e.g. `mg/g`; Rodgers-Rowland,
    /// bases).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub acidic_phospholipids: Option<Quantity>,
    /// The tissue-to-plasma albumin ratio (Rodgers-Rowland, acids and neutrals).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub albumin_ratio: Option<f64>,
    /// The tissue-to-plasma lipoprotein ratio (Rodgers-Rowland, neutrals and weak bases).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lipoprotein_ratio: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FluidComposition {
    pub water: f64,
    pub neutral_lipids: f64,
    pub neutral_phospholipids: f64,
}

/// A system's flows resolved to one unit: what the compiler and the flow audit read.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ResolvedFlows {
    /// The unit every flow below is in.
    pub unit: String,
    pub cardiac_output: f64,
    /// Each flowing organ's own blood flow (the liver's arterial), by id.
    pub organ_flows: Vec<(String, f64)>,
    /// The sum of the organ flows.
    pub organ_flow_total: f64,
    /// `(sum - cardiac_output) / cardiac_output`.
    pub relative_imbalance: f64,
    /// The liver's total outflow: arterial plus every portal organ's flow.
    pub liver_outflow: Option<f64>,
}

impl PbpkSystem {
    /// Self-checks: schema, provenance, unique ids, one of each blood pool and the lung, units,
    /// fractions, and the flow balance. Each refusal names what it refuses.
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != SYSTEM_SCHEMA {
            return Err(refuse(format!(
                "system `{}`: schema_version `{}` is not `{SYSTEM_SCHEMA}`",
                self.id, self.schema_version
            )));
        }
        if self.id.trim().is_empty() {
            return Err(refuse("system: id is blank"));
        }
        if self.provenance.trim().is_empty() {
            return Err(refuse(format!(
                "system `{}`: provenance is blank; state where the physiology comes from (a \
                 citation, a database and version, or that the values are illustrative)",
                self.id
            )));
        }
        self.body_weight
            .positive_in_unit("kg", &format!("system `{}` body_weight", self.id))?;
        fraction(
            self.hematocrit,
            &format!("system `{}` hematocrit", self.id),
            false,
            false,
        )?;
        if let Some(gfr) = &self.glomerular_filtration_rate {
            gfr.positive_in_unit(
                "L/h",
                &format!("system `{}` glomerular_filtration_rate", self.id),
            )?;
        }
        if let Some(mass) = &self.liver_mass {
            mass.positive_in_unit("g", &format!("system `{}` liver_mass", self.id))?;
        }
        if let Some(mppgl) = &self.microsomal_protein_per_gram_liver {
            mppgl.positive_in_unit(
                "mg/g",
                &format!("system `{}` microsomal_protein_per_gram_liver", self.id),
            )?;
        }
        if let Some(hpgl) = &self.hepatocellularity {
            hpgl.positive_in_unit("10*6/g", &format!("system `{}` hepatocellularity", self.id))?;
        }
        if let Some(plasma) = &self.plasma {
            for (name, value) in [
                ("water", plasma.water),
                ("neutral_lipids", plasma.neutral_lipids),
                ("neutral_phospholipids", plasma.neutral_phospholipids),
            ] {
                fraction(
                    value,
                    &format!("system `{}` plasma.{name}", self.id),
                    true,
                    true,
                )?;
            }
        }
        if let Some(cells) = &self.blood_cells {
            cells.validate(&format!("system `{}` blood_cells", self.id))?;
        }
        let mut ids = BTreeSet::new();
        let mut kinds: Vec<OrganKind> = Vec::new();
        for organ in &self.organs {
            if organ.id.trim().is_empty() {
                return Err(refuse(format!(
                    "system `{}`: an organ id is blank",
                    self.id
                )));
            }
            if !organ
                .id
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_')
            {
                return Err(refuse(format!(
                    "system `{}`: organ id `{}` must be ASCII letters, digits and underscores (it \
                     names compiled states and parameters)",
                    self.id, organ.id
                )));
            }
            if !ids.insert(organ.id.clone()) {
                return Err(refuse(format!(
                    "system `{}`: organ id `{}` is declared twice",
                    self.id, organ.id
                )));
            }
            let what = format!("system `{}` organ `{}`", self.id, organ.id);
            organ
                .volume
                .positive_in_unit("L", &format!("{what} volume"))?;
            match (&organ.blood_flow, organ.kind.is_blood_or_lung()) {
                (Some(flow), false) => {
                    flow.positive_in_unit("L/h", &format!("{what} blood_flow"))?;
                }
                (None, false) => {
                    return Err(refuse(format!(
                        "{what} ({}) declares no blood_flow",
                        organ.kind.name()
                    )))
                }
                (Some(_), true) => {
                    return Err(refuse(format!(
                        "{what} ({}) declares a blood_flow; a blood pool's and the lung's flow is \
                         the cardiac output",
                        organ.kind.name()
                    )))
                }
                (None, true) => {}
            }
            if let Some(f) = organ.vascular_fraction {
                fraction(f, &format!("{what} vascular_fraction"), false, false)?;
            }
            if let Some(composition) = &organ.composition {
                composition.validate(&format!("{what} composition"))?;
            }
            kinds.push(organ.kind);
        }
        for (kind, label) in [
            (OrganKind::ArterialBlood, "arterial_blood"),
            (OrganKind::VenousBlood, "venous_blood"),
            (OrganKind::Lung, "lung"),
        ] {
            let count = kinds.iter().filter(|k| **k == kind).count();
            if count != 1 {
                return Err(refuse(format!(
                    "system `{}`: exactly one organ of kind `{label}` is required, found {count}",
                    self.id
                )));
            }
        }
        for (kind, label) in [
            (OrganKind::Liver, "liver"),
            (OrganKind::Kidney, "kidney"),
            (OrganKind::Gut, "gut"),
            (OrganKind::Spleen, "spleen"),
        ] {
            let count = kinds.iter().filter(|k| **k == kind).count();
            if count > 1 {
                return Err(refuse(format!(
                    "system `{}`: at most one organ of kind `{label}`, found {count}",
                    self.id
                )));
            }
        }
        if kinds.iter().any(|k| k.is_portal()) && !kinds.contains(&OrganKind::Liver) {
            return Err(refuse(format!(
                "system `{}`: a portal organ (gut or spleen) drains into the liver, and no liver \
                 is declared",
                self.id
            )));
        }
        if !kinds.iter().any(|k| !k.is_blood_or_lung()) {
            return Err(refuse(format!(
                "system `{}`: at least one perfused organ besides the blood pools and the lung is \
                 required",
                self.id
            )));
        }
        let flows = self.resolved_flows()?;
        if flows.relative_imbalance.abs() > FLOW_BALANCE_TOLERANCE {
            return Err(refuse(format!(
                "system `{}`: the organ blood flows sum to {} {} but the cardiac output is {} {} \
                 (relative imbalance {:.3e}, tolerance {FLOW_BALANCE_TOLERANCE:.0e}); the \
                 circulation must close (add or adjust an organ, or a `rest` tissue)",
                self.id,
                flows.organ_flow_total,
                flows.unit,
                flows.cardiac_output,
                flows.unit,
                flows.relative_imbalance
            )));
        }
        Ok(())
    }

    /// The flows in `L/h`, and their balance against the cardiac output.
    pub fn resolved_flows(&self) -> Result<ResolvedFlows> {
        let cardiac_output = self
            .cardiac_output
            .positive_in_unit("L/h", &format!("system `{}` cardiac_output", self.id))?;
        let mut organ_flows = Vec::new();
        let mut portal = 0.0;
        let mut hepatic_arterial = None;
        for organ in &self.organs {
            let Some(flow) = &organ.blood_flow else {
                continue;
            };
            let value = flow.positive_in_unit(
                "L/h",
                &format!("system `{}` organ `{}` blood_flow", self.id, organ.id),
            )?;
            organ_flows.push((organ.id.clone(), value));
            if organ.kind.is_portal() {
                portal += value;
            }
            if organ.kind == OrganKind::Liver {
                hepatic_arterial = Some(value);
            }
        }
        let organ_flow_total: f64 = organ_flows.iter().map(|(_, f)| f).sum();
        Ok(ResolvedFlows {
            unit: "L/h".into(),
            cardiac_output,
            organ_flows,
            organ_flow_total,
            relative_imbalance: (organ_flow_total - cardiac_output) / cardiac_output,
            liver_outflow: hepatic_arterial.map(|q| q + portal),
        })
    }

    pub fn organ(&self, id: &str) -> Option<&Organ> {
        self.organs.iter().find(|o| o.id == id)
    }

    pub fn organ_of_kind(&self, kind: OrganKind) -> Option<&Organ> {
        self.organs.iter().find(|o| o.kind == kind)
    }
}

impl TissueComposition {
    fn validate(&self, what: &str) -> Result<()> {
        fraction(self.water, &format!("{what}.water"), true, true)?;
        fraction(
            self.neutral_lipids,
            &format!("{what}.neutral_lipids"),
            true,
            true,
        )?;
        fraction(
            self.neutral_phospholipids,
            &format!("{what}.neutral_phospholipids"),
            true,
            true,
        )?;
        if let Some(f) = self.extracellular_water {
            fraction(f, &format!("{what}.extracellular_water"), true, true)?;
        }
        if let Some(f) = self.intracellular_water {
            fraction(f, &format!("{what}.intracellular_water"), true, true)?;
        }
        if let (Some(e), Some(i)) = (self.extracellular_water, self.intracellular_water) {
            if e + i > self.water + 1e-9 {
                return Err(refuse(format!(
                    "{what}: extracellular ({e}) plus intracellular ({i}) water exceeds the total \
                     water ({})",
                    self.water
                )));
            }
        }
        if let Some(ap) = &self.acidic_phospholipids {
            ap.nonnegative_in_unit("mg/g", &format!("{what}.acidic_phospholipids"))?;
        }
        for (name, value) in [
            ("albumin_ratio", self.albumin_ratio),
            ("lipoprotein_ratio", self.lipoprotein_ratio),
        ] {
            if let Some(v) = value {
                if !(v.is_finite() && v >= 0.0) {
                    return Err(refuse(format!(
                        "{what}.{name}: {v} is not a nonnegative number"
                    )));
                }
            }
        }
        Ok(())
    }
}

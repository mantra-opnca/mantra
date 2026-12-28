//! `mantra.pbpk-model/v1alpha1`: how a system and a compound are assembled into a model (issue
//! #342): which organs, which tissue submodel each takes, which dose routes, what is observed
//! and in which matrix, and the declared interaction. The compiler turns it into an ordinary
//! model package.

use crate::compound::check_id;
use crate::quantity::Quantity;
use crate::refuse;
use mantra_types::Result;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub const MODEL_SCHEMA: &str = "mantra.pbpk-model/v1alpha1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PbpkModel {
    pub schema_version: String,
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// The id of the `mantra.pbpk-system` document the model is built on.
    pub system: String,
    /// The id of the `mantra.pbpk-compound` document whose disposition the model describes.
    pub compound: String,
    pub units: ModelUnits,
    /// Which of the system's organs the model holds.
    #[serde(default)]
    pub template: Template,
    /// The tissue submodel of each organ; an organ not named is perfusion-limited.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub tissues: BTreeMap<String, TissueModel>,
    pub dosing: Dosing,
    /// What is observed, each a compiled endpoint.
    pub observations: Vec<Observation>,
    /// Scaling of volumes, flows and clearances with body weight from a declared reference; the
    /// compiled model then has a `BW` parameter a population may draw.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allometry: Option<Allometry>,
    /// A perpetrator's effect on a declared enzyme, read from a covariate carrying the
    /// perpetrator's unbound liver concentration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interaction: Option<Interaction>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ModelUnits {
    /// The unit of every state amount and dose (e.g. `mg`).
    pub amount: String,
    /// The unit of time (e.g. `h`).
    pub time: String,
    /// The unit of every volume (e.g. `L`); concentrations are `amount/volume`.
    pub volume: String,
}

impl ModelUnits {
    pub fn concentration(&self) -> String {
        format!("{}/{}", self.amount, self.volume)
    }

    pub fn flow(&self) -> String {
        format!("{}/{}", self.volume, self.time)
    }

    pub fn rate_constant(&self) -> String {
        format!("1/{}", self.time)
    }

    pub fn amount_rate(&self) -> String {
        format!("{}/{}", self.amount, self.time)
    }
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Template {
    /// Every organ of the system.
    #[default]
    WholeBody,
    /// The named organs only (the blood pools and the lung always); their flows must still close
    /// the circulation, or the template is refused by name.
    Organs { include: Vec<String> },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TissueModel {
    /// One well-stirred space in equilibrium with the blood leaving it.
    PerfusionLimited,
    /// A vascular and a tissue space exchanging across a declared permeability-surface area
    /// product; refused for the liver, kidney, gut, spleen and lung in this slice.
    PermeabilityLimited,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Dosing {
    /// Accept intravenous doses (bolus and infusion) into the venous blood.
    #[serde(default)]
    pub intravenous: bool,
    /// Accept extravascular doses into the compound's declared absorption site.
    #[serde(default)]
    pub extravascular: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Observation {
    pub id: String,
    pub analyte: Analyte,
    pub matrix: Matrix,
    pub error: ResidualError,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Analyte {
    Parent,
    Metabolite { id: String },
}

/// What an observation measures. A concentration matrix is a concentration; `urine`, `feces` and
/// `metabolized` are cumulative amounts in a sink.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Matrix {
    VenousBlood,
    VenousPlasma,
    VenousPlasmaUnbound,
    ArterialBlood,
    ArterialPlasma,
    /// The total tissue concentration of an organ.
    Tissue {
        organ: String,
    },
    /// The unbound concentration in an organ's tissue water, in equilibrium with the unbound
    /// plasma concentration leaving it.
    TissueUnbound {
        organ: String,
    },
    Urine,
    Feces,
    /// The amount eliminated by the hepatic clearance into no modelled metabolite.
    Metabolized,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ResidualError {
    Proportional { sigma_prop: f64 },
    Additive { sigma_add: f64 },
    Combined { sigma_add: f64, sigma_prop: f64 },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Allometry {
    /// The body weight the system's volumes and flows belong to (a mass).
    pub reference_body_weight: Quantity,
    /// Exponent of organ volumes (and GFR's volume-like part) in `BW / reference`.
    pub volume_exponent: f64,
    /// Exponent of blood flows and the cardiac output.
    pub flow_exponent: f64,
    /// Exponent of intrinsic clearances, the GFR, secretion capacity and permeability products.
    pub clearance_exponent: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Interaction {
    /// The id of the perpetrator's `mantra.pbpk-compound` document, whose `perpetrator`
    /// mechanisms are compiled.
    pub perpetrator: String,
    /// The victim's enzyme the mechanisms act on (the compound's `enzyme.id`).
    pub enzyme: String,
    /// The covariate the compiled model reads the perpetrator's unbound liver concentration from,
    /// in the model's concentration unit; a trial writes it as a step series (held forward from
    /// each point at the protocol's `series_step`) from the perpetrator's own simulation.
    pub concentration_covariate: String,
}

impl PbpkModel {
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != MODEL_SCHEMA {
            return Err(refuse(format!(
                "model `{}`: schema_version `{}` is not `{MODEL_SCHEMA}`",
                self.id, self.schema_version
            )));
        }
        check_id(&self.id, "model")?;
        let what = format!("model `{}`", self.id);
        for (name, unit, expect) in [
            ("amount", &self.units.amount, "mg"),
            ("time", &self.units.time, "h"),
            ("volume", &self.units.volume, "L"),
        ] {
            Quantity::new(1.0, unit.clone()).in_unit(expect, &format!("{what} units.{name}"))?;
        }
        if !self.dosing.intravenous && !self.dosing.extravascular {
            return Err(refuse(format!("{what}: dosing accepts no route")));
        }
        if self.observations.is_empty() {
            return Err(refuse(format!("{what}: at least one observation")));
        }
        let mut ids = BTreeSet::new();
        for observation in &self.observations {
            check_id(&observation.id, &format!("{what} observation"))?;
            if !ids.insert(observation.id.clone()) {
                return Err(refuse(format!(
                    "{what}: observation id `{}` is declared twice",
                    observation.id
                )));
            }
            let o = format!("{what} observation `{}`", observation.id);
            match &observation.error {
                ResidualError::Proportional { sigma_prop } => {
                    positive(*sigma_prop, &o, "sigma_prop")?
                }
                ResidualError::Additive { sigma_add } => positive(*sigma_add, &o, "sigma_add")?,
                ResidualError::Combined {
                    sigma_add,
                    sigma_prop,
                } => {
                    positive(*sigma_add, &o, "sigma_add")?;
                    positive(*sigma_prop, &o, "sigma_prop")?;
                }
            }
        }
        if let Some(allometry) = &self.allometry {
            allometry
                .reference_body_weight
                .positive_in_unit("kg", &format!("{what} allometry.reference_body_weight"))?;
            for (name, e) in [
                ("volume_exponent", allometry.volume_exponent),
                ("flow_exponent", allometry.flow_exponent),
                ("clearance_exponent", allometry.clearance_exponent),
            ] {
                if !e.is_finite() {
                    return Err(refuse(format!("{what} allometry.{name} is not finite")));
                }
            }
        }
        if let Some(interaction) = &self.interaction {
            check_id(
                &interaction.perpetrator,
                &format!("{what} interaction.perpetrator"),
            )?;
            check_id(&interaction.enzyme, &format!("{what} interaction.enzyme"))?;
            check_id(
                &interaction.concentration_covariate,
                &format!("{what} interaction.concentration_covariate"),
            )?;
        }
        if let Template::Organs { include } = &self.template {
            if include.is_empty() {
                return Err(refuse(format!("{what}: template includes no organ")));
            }
        }
        Ok(())
    }

    pub fn observation(&self, id: &str) -> Option<&Observation> {
        self.observations.iter().find(|o| o.id == id)
    }
}

fn positive(value: f64, what: &str, name: &str) -> Result<()> {
    if !(value.is_finite() && value > 0.0) {
        return Err(refuse(format!("{what} {name}: {value} is not positive")));
    }
    Ok(())
}

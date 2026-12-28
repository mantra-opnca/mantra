//! The PBPK compiler (issue #342): a system, a model and its compounds to one ordinary
//! `mantra.model-package/v1alpha5` with a single `generic_ode` component. Every blood flow,
//! transfer, clearance, absorption step, metabolite formation and sink is a declared reaction with
//! signed stoichiometry, and the `derivatives` are written from the reactions, so the package's
//! own compiler proves `derivatives == N v`, the flux traces are per reaction, and the mass ledger
//! reads the sinks as states. Sinks (urine, feces, unmodelled metabolism) are explicit states, so
//! the compiled system is closed apart from its doses.
//!
//! The source map is a `TranslationCertificate` with one entry per construct and a construct map
//! in `extensions.pbpk`, outside the semantic hash.

use crate::compound::{Disposition, HepaticClearance, InVitroAssay, PbpkCompound};
use crate::model::{Analyte, Matrix, PbpkModel, ResidualError, Template, TissueModel};
use crate::partition::{partitions, Partitions};
use crate::quantity::Quantity;
use crate::refuse;
use crate::system::{Organ, OrganKind, PbpkSystem};
use crate::{digest_of, sha256_hex};
use mantra_interop::{TranslationCertificate, TranslationClass, TranslationEntry};
use mantra_model::reactions::{derivative_from_reactions, Reaction, ReactionBasis, ReactionRate};
use mantra_model::{
    routes::{CompartmentRouteDeclaration, GenericOdeExtravascularRoute},
    Endpoint, ExecutableModelPlan, Expression, GenericOdeDosing, IndividualParameter,
    InitialValueSource, ModelPackage, ObservationLikelihood, OutputPort, ParameterDomain,
    ParameterRole, PopulationParameter, PredictionSource, StructuralComponent,
    MODEL_PACKAGE_SCHEMA,
};
use mantra_types::{Result, SemanticId, Unit};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// The component id of every compiled PBPK package.
pub const COMPONENT_ID: &str = "pbpk";
/// The key of the construct map in the package's `extensions`.
pub const EXTENSION_KEY: &str = "pbpk";
/// The schema of the certificate file `pbpk compile --certificate` writes.
pub const CERTIFICATE_SCHEMA: &str = "mantra.pbpk-certificate/v1alpha1";
/// The microlitres-per-minute to litres-per-hour factor of in-vitro clearance scaling.
const MICROLITRE_PER_MINUTE_TO_LITRE_PER_HOUR: f64 = 60.0 / 1_000_000.0;

/// What `compile` returns: the package, its plan, the certificate and the construct map.
#[derive(Debug, Clone)]
pub struct Compiled {
    pub package: ModelPackage,
    pub plan: ExecutableModelPlan,
    pub certificate: TranslationCertificate,
    pub construct_map: ConstructMap,
}

/// The same, written beside the package (`pbpk compile --certificate`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CompiledPbpk {
    pub schema_version: String,
    #[schemars(with = "serde_json::Value")]
    pub certificate: TranslationCertificate,
    pub construct_map: ConstructMap,
}

impl CompiledPbpk {
    pub fn new(certificate: TranslationCertificate, construct_map: ConstructMap) -> Self {
        Self {
            schema_version: CERTIFICATE_SCHEMA.into(),
            certificate,
            construct_map,
        }
    }
}

/// Where each compiled state, parameter, reaction and output came from.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
pub struct ConstructMap {
    pub source: SourceDigests,
    pub constructs: Vec<Construct>,
    /// Each compound's states, in parent-equivalent mass: what the mass ledger sums.
    pub mass_ledger: Vec<MassLedgerEntry>,
    /// The observation each endpoint compiles to.
    pub endpoints: Vec<EndpointMap>,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
pub struct SourceDigests {
    pub system: Digested,
    pub model: Digested,
    pub compounds: Vec<Digested>,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
pub struct Digested {
    pub id: String,
    pub sha256: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Construct {
    /// `organ:liver`, `absorption:transit`, `partition:rodgers_rowland_2005`, ...
    pub construct: String,
    pub kind: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub states: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub parameters: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reactions: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub outputs: Vec<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub inputs: BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MassLedgerEntry {
    pub compound: String,
    /// The compound's body states (blood, tissues, lumen), each worth one unit of its own mass.
    pub body_states: Vec<String>,
    /// The sink states and what each holds.
    pub sinks: Vec<(String, String)>,
    /// Metabolite states and the parent-equivalent weight of each (parent molar mass over the
    /// metabolite's).
    pub metabolite_states: Vec<(String, f64)>,
    /// The output that sums all of it: equal to the cumulative dose when mass is conserved.
    pub balance_output: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct EndpointMap {
    pub observation: String,
    pub endpoint: String,
    pub output: String,
    pub analyte: String,
    pub matrix: String,
    pub unit: String,
}

// ---- expression helpers -------------------------------------------------------------------

fn sid(id: &str) -> SemanticId {
    SemanticId(id.to_string())
}
fn fixed(id: &str) -> Expression {
    Expression::Fixed { id: sid(id) }
}
fn individual(id: &str) -> Expression {
    Expression::Individual { id: sid(id) }
}
fn state(id: &str) -> Expression {
    Expression::State { id: sid(id) }
}
fn covariate(id: &str) -> Expression {
    Expression::Covariate { id: sid(id) }
}
fn constant(value: f64) -> Expression {
    Expression::Constant { value }
}
fn mul(args: Vec<Expression>) -> Expression {
    Expression::Multiply { args }
}
fn div(numerator: Expression, denominator: Expression) -> Expression {
    Expression::Divide {
        numerator: Box::new(numerator),
        denominator: Box::new(denominator),
    }
}
fn add(args: Vec<Expression>) -> Expression {
    Expression::Add { args }
}
fn sub(left: Expression, right: Expression) -> Expression {
    Expression::Subtract {
        left: Box::new(left),
        right: Box::new(right),
    }
}
fn pow(base: Expression, exponent: f64) -> Expression {
    Expression::Pow {
        base: Box::new(base),
        exponent: Box::new(constant(exponent)),
    }
}

/// The organs a model holds, in the system's order.
fn model_organs<'a>(system: &'a PbpkSystem, model: &PbpkModel) -> Result<Vec<&'a Organ>> {
    match &model.template {
        Template::WholeBody => Ok(system.organs.iter().collect()),
        Template::Organs { include } => {
            let mut organs = Vec::new();
            for organ in &system.organs {
                if organ.kind.is_blood_or_lung() || include.contains(&organ.id) {
                    organs.push(organ);
                }
            }
            for id in include {
                if system.organ(id).is_none() {
                    return Err(refuse(format!(
                        "model `{}`: template includes organ `{id}`, which system `{}` does not \
                         declare",
                        model.id, system.id
                    )));
                }
            }
            let flows = system.resolved_flows()?;
            let included: f64 = flows
                .organ_flows
                .iter()
                .filter(|(id, _)| include.contains(id))
                .map(|(_, q)| q)
                .sum();
            let imbalance = (included - flows.cardiac_output) / flows.cardiac_output;
            if imbalance.abs() > crate::system::FLOW_BALANCE_TOLERANCE {
                return Err(refuse(format!(
                    "model `{}`: the included organs' blood flows sum to {included} {} but the \
                     cardiac output is {} {} (relative imbalance {imbalance:.3e}); a reduced \
                     template must still close the circulation, so declare a lumped `rest` \
                     tissue in the system and include it",
                    model.id, flows.unit, flows.cardiac_output, flows.unit
                )));
            }
            Ok(organs)
        }
    }
}

/// The compiler's working state.
struct Builder<'a> {
    system: &'a PbpkSystem,
    model: &'a PbpkModel,
    units: Units,
    parameters: Vec<PopulationParameter>,
    individual_parameters: Vec<IndividualParameter>,
    /// Ids that are individual (allometrically scaled) rather than population parameters.
    scaled: BTreeSet<String>,
    states: Vec<String>,
    state_units: BTreeMap<String, String>,
    initial: BTreeMap<String, f64>,
    reactions: Vec<Reaction>,
    outputs: Vec<OutputPort>,
    endpoints: Vec<Endpoint>,
    covariates: Vec<String>,
    certificate: Vec<TranslationEntry>,
    constructs: Vec<Construct>,
    ledger: Vec<MassLedgerEntry>,
    endpoint_map: Vec<EndpointMap>,
    /// Each compound's hepatic elimination flux and the liver state it leaves, split into
    /// metabolites and a sink once every body exists.
    hepatic_flux: BTreeMap<String, (String, Expression)>,
    /// Sink states created after a body was built, by compound.
    sinks_of: BTreeMap<String, Vec<(String, String)>>,
}

#[derive(Clone)]
struct Units {
    amount: String,
    volume: String,
    concentration: String,
    flow: String,
    rate: String,
    amount_rate: String,
}

/// A compound body's state names, as the reactions read them.
struct Body {
    arterial: String,
    venous: String,
    lung: String,
    /// Organ id to its state (perfusion-limited) or `(vascular, tissue)` states.
    organs: BTreeMap<String, OrganStates>,
    liver: Option<String>,
    kidney: Option<String>,
    gut: Option<String>,
    body_states: Vec<String>,
    sinks: Vec<(String, String)>,
}

#[derive(Clone)]
enum OrganStates {
    Perfusion(String),
    Permeability { vascular: String, tissue: String },
}

impl<'a> Builder<'a> {
    fn param(&mut self, id: &str, value: f64, unit: &str, domain: ParameterDomain) -> Result<()> {
        if self.parameters.iter().any(|p| p.id.0 == id) {
            return Err(refuse(format!(
                "compiler: parameter `{id}` would be declared twice; an organ, compound or \
                 observation id collides with another"
            )));
        }
        self.parameters.push(PopulationParameter {
            id: sid(id),
            value,
            unit: Unit::new(unit)?,
            domain,
            role: ParameterRole::Structural,
        });
        Ok(())
    }

    fn positive(&mut self, id: &str, value: f64, unit: &str) -> Result<()> {
        self.param(id, value, unit, ParameterDomain::Positive)
    }

    /// A quantity that scales allometrically where the model declares it: the reference value
    /// is a parameter `<id>_REF` and `<id>` an individual parameter; otherwise `<id>` is the
    /// parameter. Returns the expression that reads it.
    fn scaled(
        &mut self,
        id: &str,
        value: f64,
        unit: &str,
        exponent: Option<f64>,
    ) -> Result<Expression> {
        match (exponent, &self.model.allometry) {
            (Some(e), Some(_)) if e != 0.0 => {
                let reference = format!("{id}_REF");
                self.positive(&reference, value, unit)?;
                self.individual_parameters.push(IndividualParameter {
                    id: sid(id),
                    unit: Unit::new(unit)?,
                    expression: mul(vec![
                        fixed(&reference),
                        pow(div(fixed("BW"), fixed("BW_REF")), e),
                    ]),
                });
                self.scaled.insert(id.to_string());
                Ok(individual(id))
            }
            _ => {
                self.positive(id, value, unit)?;
                Ok(fixed(id))
            }
        }
    }

    fn read(&self, id: &str) -> Expression {
        if self.scaled.contains(id) {
            individual(id)
        } else {
            fixed(id)
        }
    }

    fn state(&mut self, id: &str, unit: &str) -> Result<String> {
        if self.states.iter().any(|s| s == id) {
            return Err(refuse(format!(
                "compiler: state `{id}` would be declared twice; an organ or compound id collides \
                 with another"
            )));
        }
        self.states.push(id.to_string());
        self.state_units.insert(id.to_string(), unit.to_string());
        Ok(id.to_string())
    }

    fn reaction(&mut self, id: &str, stoichiometry: &[(&str, f64)], rate: Expression) -> String {
        self.reactions.push(Reaction {
            id: sid(id),
            stoichiometry: stoichiometry.iter().map(|(s, n)| (sid(s), *n)).collect(),
            rate: ReactionRate::Expression { expression: rate },
            basis: ReactionBasis::Amount,
        });
        id.to_string()
    }

    fn output(&mut self, id: &str, unit: &str, expression: Expression) -> Result<String> {
        if self.outputs.iter().any(|o| o.id.0 == id) {
            return Err(refuse(format!(
                "compiler: output `{id}` would be declared twice"
            )));
        }
        self.outputs.push(OutputPort {
            id: sid(id),
            unit: Some(Unit::new(unit)?),
            expression,
        });
        Ok(id.to_string())
    }

    fn certify(
        &mut self,
        construct: &str,
        class: TranslationClass,
        explanation: impl Into<String>,
    ) {
        self.certificate.push(TranslationEntry {
            construct: construct.to_string(),
            class,
            explanation: explanation.into(),
        });
    }

    fn construct(&mut self, construct: Construct) {
        self.constructs.push(construct);
    }

    // ---- physiology --------------------------------------------------------------------------

    fn physiology(&mut self, organs: &[&Organ]) -> Result<()> {
        let flows = self.system.resolved_flows()?;
        let (ve, qe, ce) = match &self.model.allometry {
            Some(a) => (
                Some(a.volume_exponent),
                Some(a.flow_exponent),
                Some(a.clearance_exponent),
            ),
            None => (None, None, None),
        };
        if let Some(allometry) = &self.model.allometry {
            let reference = allometry
                .reference_body_weight
                .positive_in_unit("kg", "allometry.reference_body_weight")?;
            let bw = self
                .system
                .body_weight
                .positive_in_unit("kg", "system body_weight")?;
            self.positive("BW", bw, "kg")?;
            self.positive("BW_REF", reference, "kg")?;
            self.certify(
                "allometry",
                TranslationClass::Exact,
                format!(
                    "volumes scale as (BW/BW_REF)^{}, flows as (BW/BW_REF)^{}, clearances and \
                     permeabilities as (BW/BW_REF)^{}; BW starts at the system's {bw} kg",
                    allometry.volume_exponent,
                    allometry.flow_exponent,
                    allometry.clearance_exponent
                ),
            );
            self.construct(Construct {
                construct: "allometry".into(),
                kind: "allometric_scaling".into(),
                states: vec![],
                parameters: vec!["BW".into(), "BW_REF".into()],
                reactions: vec![],
                outputs: vec![],
                inputs: BTreeMap::from([
                    (
                        "volume_exponent".to_string(),
                        serde_json::json!(allometry.volume_exponent),
                    ),
                    (
                        "flow_exponent".to_string(),
                        serde_json::json!(allometry.flow_exponent),
                    ),
                    (
                        "clearance_exponent".to_string(),
                        serde_json::json!(allometry.clearance_exponent),
                    ),
                ]),
            });
        }
        let flow_unit = self.units.flow.clone();
        let volume_unit = self.units.volume.clone();
        let co =
            Quantity::new(flows.cardiac_output, "L/h").in_unit(&flow_unit, "cardiac_output")?;
        self.scaled("CO", co, &flow_unit, qe)?;
        for organ in organs {
            let what = format!("organ `{}`", organ.id);
            let volume = organ
                .volume
                .positive_in_unit(&volume_unit, &format!("{what} volume"))?;
            let permeability_limited = matches!(
                self.model.tissues.get(&organ.id),
                Some(TissueModel::PermeabilityLimited)
            );
            let mut parameters = Vec::new();
            if permeability_limited {
                if organ.kind != OrganKind::Tissue && organ.kind != OrganKind::Adipose {
                    return Err(refuse(format!(
                        "model `{}`: organ `{}` ({}) is declared permeability-limited; this slice \
                         compiles the two-space model for perfused tissues that drain into the \
                         venous pool only (not the liver, kidney, gut, spleen, lung or blood)",
                        self.model.id,
                        organ.id,
                        organ.kind.name()
                    )));
                }
                let f = organ.vascular_fraction.ok_or_else(|| {
                    refuse(format!(
                        "model `{}`: organ `{}` is permeability-limited, and the system declares \
                         no vascular_fraction for it",
                        self.model.id, organ.id
                    ))
                })?;
                self.scaled(&format!("V_{}_VAS", organ.id), volume * f, &volume_unit, ve)?;
                self.scaled(
                    &format!("V_{}_TIS", organ.id),
                    volume * (1.0 - f),
                    &volume_unit,
                    ve,
                )?;
                parameters.push(format!("V_{}_VAS", organ.id));
                parameters.push(format!("V_{}_TIS", organ.id));
            } else {
                self.scaled(&format!("V_{}", organ.id), volume, &volume_unit, ve)?;
                parameters.push(format!("V_{}", organ.id));
            }
            if let Some(flow) = &organ.blood_flow {
                let q = flow.positive_in_unit(&flow_unit, &format!("{what} blood_flow"))?;
                self.scaled(&format!("Q_{}", organ.id), q, &flow_unit, qe)?;
                parameters.push(format!("Q_{}", organ.id));
            }
            self.construct(Construct {
                construct: format!("organ:{}", organ.id),
                kind: format!(
                    "{}:{}",
                    organ.kind.name(),
                    if permeability_limited {
                        "permeability_limited"
                    } else if organ.kind.is_blood_or_lung() {
                        "pool"
                    } else {
                        "perfusion_limited"
                    }
                ),
                states: vec![],
                parameters,
                reactions: vec![],
                outputs: vec![],
                inputs: BTreeMap::new(),
            });
        }
        if let Some(gfr) = &self.system.glomerular_filtration_rate {
            let value = gfr.positive_in_unit(&flow_unit, "glomerular_filtration_rate")?;
            self.scaled("GFR", value, &flow_unit, ce)?;
        }
        Ok(())
    }

    // ---- one compound's body -----------------------------------------------------------------

    /// Builds a compound's (or metabolite's) states, flows and clearances. `formed_into` is the
    /// parent's hepatic flux split this body receives, for a metabolite.
    #[allow(clippy::too_many_arguments)]
    fn body(
        &mut self,
        id: &str,
        disposition: &Disposition,
        organs: &[&Organ],
        partitions: &Partitions,
        interaction: Option<&InteractionTerms>,
        is_parent: bool,
    ) -> Result<Body> {
        let amount = self.units.amount.clone();
        let conc = self.units.concentration.clone();
        let flow_unit = self.units.flow.clone();
        let ce = self.model.allometry.as_ref().map(|a| a.clearance_exponent);
        let p = |suffix: &str| format!("{id}_{suffix}");
        self.param(
            &p("FU"),
            disposition.fraction_unbound_plasma,
            "1",
            ParameterDomain::Bounded {
                lower: 0.0,
                upper: 1.0,
            },
        )?;
        self.positive(&p("BP"), disposition.blood_to_plasma_ratio, "1")?;
        let fu = fixed(&p("FU"));
        let bp = fixed(&p("BP"));

        let arterial = self
            .system
            .organ_of_kind(OrganKind::ArterialBlood)
            .expect("validated");
        let venous = self
            .system
            .organ_of_kind(OrganKind::VenousBlood)
            .expect("validated");
        let lung = self
            .system
            .organ_of_kind(OrganKind::Lung)
            .expect("validated");
        let mut body = Body {
            arterial: self.state(&format!("A_{id}_{}", arterial.id), &amount)?,
            venous: self.state(&format!("A_{id}_{}", venous.id), &amount)?,
            lung: self.state(&format!("A_{id}_{}", lung.id), &amount)?,
            organs: BTreeMap::new(),
            liver: None,
            kidney: None,
            gut: None,
            body_states: Vec::new(),
            sinks: Vec::new(),
        };
        body.body_states.extend([
            body.arterial.clone(),
            body.venous.clone(),
            body.lung.clone(),
        ]);
        let c_art = div(
            state(&body.arterial),
            self.read(&format!("V_{}", arterial.id)),
        );
        let c_ven = div(state(&body.venous), self.read(&format!("V_{}", venous.id)));

        // The lung: the whole venous return, out at its equilibrium blood concentration.
        let kp_lung = partitions.tissue_to_plasma[&lung.id];
        self.positive(&p(&format!("KP_{}", lung.id)), kp_lung, "1")?;
        let lung_out = self.outflow(&body.lung, &lung.id, id, &bp);
        let r1 = self.reaction(
            &format!("{id}_{}_to_{}", venous.id, lung.id),
            &[(&body.venous, -1.0), (&body.lung, 1.0)],
            mul(vec![self.read("CO"), c_ven.clone()]),
        );
        let r2 = self.reaction(
            &format!("{id}_{}_to_{}", lung.id, arterial.id),
            &[(&body.lung, -1.0), (&body.arterial, 1.0)],
            mul(vec![self.read("CO"), lung_out]),
        );
        self.construct(Construct {
            construct: format!("{id}:organ:{}", lung.id),
            kind: "lung:perfusion_limited".into(),
            states: vec![body.lung.clone()],
            parameters: vec![p(&format!("KP_{}", lung.id))],
            reactions: vec![r1, r2],
            outputs: vec![],
            inputs: BTreeMap::new(),
        });

        // Perfused organs.
        let mut portal_inflows: Vec<(String, Expression)> = Vec::new();
        let mut liver_state = None;
        let mut liver_organ: Option<&Organ> = None;
        for organ in organs {
            if organ.kind.is_blood_or_lung() {
                continue;
            }
            let kp = partitions.tissue_to_plasma[&organ.id];
            self.positive(&p(&format!("KP_{}", organ.id)), kp, "1")?;
            let q = self.read(&format!("Q_{}", organ.id));
            let permeability_limited = matches!(
                self.model.tissues.get(&organ.id),
                Some(TissueModel::PermeabilityLimited)
            );
            let mut reactions = Vec::new();
            let mut parameters = vec![p(&format!("KP_{}", organ.id))];
            let mut inputs = BTreeMap::new();
            inputs.insert(
                "partition_method".into(),
                serde_json::json!(partitions.method),
            );
            inputs.insert("tissue_to_plasma".into(), serde_json::json!(kp));
            if permeability_limited {
                let ps = disposition.permeability.get(&organ.id).ok_or_else(|| {
                    refuse(format!(
                        "compound `{id}`: organ `{}` is permeability-limited, and no \
                         permeability-surface area product is declared for it",
                        organ.id
                    ))
                })?;
                let ps = ps.positive_in_unit(
                    &flow_unit,
                    &format!("compound `{id}` permeability of `{}`", organ.id),
                )?;
                let ps_id = p(&format!("PS_{}", organ.id));
                let ps_expr = self.scaled(&ps_id, ps, &flow_unit, ce)?;
                parameters.push(ps_id);
                let vascular = self.state(&format!("A_{id}_{}_vas", organ.id), &amount)?;
                let tissue = self.state(&format!("A_{id}_{}_tis", organ.id), &amount)?;
                let c_vas = div(state(&vascular), self.read(&format!("V_{}_VAS", organ.id)));
                let c_tis_blood = div(
                    mul(vec![state(&tissue), bp.clone()]),
                    mul(vec![
                        self.read(&format!("V_{}_TIS", organ.id)),
                        fixed(&p(&format!("KP_{}", organ.id))),
                    ]),
                );
                reactions.push(self.reaction(
                    &format!("{id}_{}_to_{}_vas", arterial.id, organ.id),
                    &[(&body.arterial, -1.0), (&vascular, 1.0)],
                    mul(vec![q.clone(), c_art.clone()]),
                ));
                reactions.push(self.reaction(
                    &format!("{id}_{}_vas_to_{}", organ.id, venous.id),
                    &[(&vascular, -1.0), (&body.venous, 1.0)],
                    mul(vec![q.clone(), c_vas.clone()]),
                ));
                reactions.push(self.reaction(
                    &format!("{id}_{}_exchange", organ.id),
                    &[(&vascular, -1.0), (&tissue, 1.0)],
                    mul(vec![ps_expr, sub(c_vas, c_tis_blood)]),
                ));
                body.body_states.extend([vascular.clone(), tissue.clone()]);
                body.organs.insert(
                    organ.id.clone(),
                    OrganStates::Permeability {
                        vascular: vascular.clone(),
                        tissue: tissue.clone(),
                    },
                );
                self.certify(
                    &format!("{id}:organ:{}", organ.id),
                    TranslationClass::Exact,
                    "two-space tissue: a vascular space fed by the arterial blood and drained to \
                     the venous pool, exchanging with a tissue space at PS times the difference \
                     between the vascular blood concentration and the tissue's equilibrium blood \
                     concentration A_tis BP / (V_tis Kp); as PS grows it tends to the \
                     perfusion-limited organ of volume V_vas + V_tis with Kp_eff = (V_vas + Kp \
                     V_tis / BP) BP / V",
                );
                self.construct(Construct {
                    construct: format!("{id}:organ:{}", organ.id),
                    kind: format!("{}:permeability_limited", organ.kind.name()),
                    states: vec![vascular, tissue],
                    parameters,
                    reactions,
                    outputs: vec![],
                    inputs,
                });
                continue;
            }
            let organ_state = self.state(&format!("A_{id}_{}", organ.id), &amount)?;
            let outflow = self.outflow(&organ_state, &organ.id, id, &bp);
            reactions.push(self.reaction(
                &format!("{id}_{}_to_{}", arterial.id, organ.id),
                &[(&body.arterial, -1.0), (&organ_state, 1.0)],
                mul(vec![q.clone(), c_art.clone()]),
            ));
            match organ.kind {
                OrganKind::Liver => {
                    liver_state = Some(organ_state.clone());
                    liver_organ = Some(organ);
                }
                kind if kind.is_portal() => {
                    let liver = self
                        .system
                        .organ_of_kind(OrganKind::Liver)
                        .expect("validated: a portal organ has a liver");
                    if !organs.iter().any(|o| o.kind == OrganKind::Liver) {
                        return Err(refuse(format!(
                            "model `{}`: organ `{}` drains into the liver `{}`, which the \
                             template leaves out",
                            self.model.id, organ.id, liver.id
                        )));
                    }
                    portal_inflows.push((organ.id.clone(), mul(vec![q.clone(), outflow.clone()])));
                    // The outflow reaction is written when the liver's state exists.
                }
                _ => {
                    reactions.push(self.reaction(
                        &format!("{id}_{}_to_{}", organ.id, venous.id),
                        &[(&organ_state, -1.0), (&body.venous, 1.0)],
                        mul(vec![q.clone(), outflow.clone()]),
                    ));
                }
            }
            if organ.kind == OrganKind::Kidney {
                body.kidney = Some(organ_state.clone());
            }
            if organ.kind == OrganKind::Gut {
                body.gut = Some(organ_state.clone());
            }
            body.body_states.push(organ_state.clone());
            body.organs.insert(
                organ.id.clone(),
                OrganStates::Perfusion(organ_state.clone()),
            );
            self.certify(
                &format!("{id}:organ:{}", organ.id),
                TranslationClass::Exact,
                format!(
                    "flow-limited well-stirred {}: inflow Q C_arterial, outflow Q A BP / (V Kp) \
                     (tissue in equilibrium with the blood leaving it)",
                    organ.kind.name()
                ),
            );
            self.construct(Construct {
                construct: format!("{id}:organ:{}", organ.id),
                kind: format!("{}:perfusion_limited", organ.kind.name()),
                states: vec![organ_state],
                parameters,
                reactions,
                outputs: vec![],
                inputs,
            });
        }

        // The liver: portal inflows, outflow at the total hepatic flow, and the well-stirred
        // elimination.
        if let (Some(liver), Some(organ)) = (&liver_state, liver_organ) {
            body.liver = Some(liver.clone());
            let mut reactions = Vec::new();
            let mut total_flow = vec![self.read(&format!("Q_{}", organ.id))];
            for (portal, inflow) in &portal_inflows {
                let portal_state = match &body.organs[portal] {
                    OrganStates::Perfusion(s) => s.clone(),
                    OrganStates::Permeability { .. } => {
                        unreachable!("portal organs are perfusion-limited")
                    }
                };
                reactions.push(self.reaction(
                    &format!("{id}_{portal}_to_{}", organ.id),
                    &[(&portal_state, -1.0), (liver, 1.0)],
                    inflow.clone(),
                ));
                total_flow.push(self.read(&format!("Q_{portal}")));
            }
            let liver_out = self.outflow(liver, &organ.id, id, &bp);
            let total = if total_flow.len() == 1 {
                total_flow.remove(0)
            } else {
                add(total_flow)
            };
            reactions.push(self.reaction(
                &format!("{id}_{}_to_{}", organ.id, venous.id),
                &[(liver, -1.0), (&body.venous, 1.0)],
                mul(vec![total, liver_out]),
            ));
            self.certify(
                &format!("{id}:liver"),
                TranslationClass::Exact,
                "well-stirred liver (Pang and Rowland, 1977): hepatic arterial and portal inflows, \
                 outflow at their sum, elimination CLint_u fu_p C_out/BP, the unbound plasma \
                 concentration in equilibrium with the blood leaving the liver",
            );
            self.construct(Construct {
                construct: format!("{id}:liver"),
                kind: "well_stirred_liver".into(),
                states: vec![liver.clone()],
                parameters: vec![],
                reactions,
                outputs: vec![],
                inputs: BTreeMap::from([(
                    "portal_inflows".to_string(),
                    serde_json::json!(portal_inflows.iter().map(|(o, _)| o).collect::<Vec<_>>()),
                )]),
            });
        } else if disposition.hepatic_clearance.is_some() {
            return Err(refuse(format!(
                "compound `{id}` declares a hepatic clearance, and the model holds no liver"
            )));
        }

        // Hepatic clearance.
        if let (Some(hepatic), Some(liver)) = (&disposition.hepatic_clearance, &body.liver) {
            let liver_organ = liver_organ.expect("liver state has its organ");
            let (clint, inputs, explanation) = self.intrinsic_clearance(id, hepatic)?;
            let clint_id = p("CLINT");
            let clint_expr = self.scaled(&clint_id, clint, &flow_unit, ce)?;
            let unbound = div(
                mul(vec![fu.clone(), state(liver)]),
                mul(vec![
                    self.read(&format!("V_{}", liver_organ.id)),
                    fixed(&p(&format!("KP_{}", liver_organ.id))),
                ]),
            );
            let mut effective = clint_expr;
            let mut parameters = vec![clint_id];
            if let (Some(terms), true) = (interaction, is_parent) {
                effective = mul(vec![effective, terms.activity.clone()]);
                if let Some(inhibition) = &terms.reversible {
                    effective = div(effective, inhibition.clone());
                }
                parameters.extend(terms.parameters.iter().cloned());
            }
            let flux = mul(vec![effective, unbound]);
            self.certify(
                &format!("{id}:hepatic_clearance"),
                TranslationClass::Exact,
                explanation,
            );
            self.construct(Construct {
                construct: format!("{id}:hepatic_clearance"),
                kind: match hepatic {
                    HepaticClearance::IntrinsicUnbound { .. } => "intrinsic_unbound".into(),
                    HepaticClearance::InVitro { assay, .. } => match assay {
                        InVitroAssay::Microsomes { .. } => "ivive:microsomes".into(),
                        InVitroAssay::Hepatocytes { .. } => "ivive:hepatocytes".into(),
                    },
                },
                states: vec![],
                parameters,
                reactions: vec![],
                outputs: vec![],
                inputs,
            });
            self.hepatic_flux
                .insert(id.to_string(), (liver.clone(), flux));
        }

        // Renal clearance.
        if let Some(renal) = &disposition.renal_clearance {
            let kidney_state = body.kidney.clone().ok_or_else(|| {
                refuse(format!(
                    "compound `{id}` declares a renal clearance, and the model holds no kidney"
                ))
            })?;
            let kidney = self
                .system
                .organ_of_kind(OrganKind::Kidney)
                .expect("kidney state has its organ");
            let urine = self.state(&format!("A_{id}_urine"), &amount)?;
            body.sinks.push((urine.clone(), "urine".into()));
            let unbound = div(
                mul(vec![fu.clone(), state(&kidney_state)]),
                mul(vec![
                    self.read(&format!("V_{}", kidney.id)),
                    fixed(&p(&format!("KP_{}", kidney.id))),
                ]),
            );
            let mut reactions = Vec::new();
            let mut parameters = Vec::new();
            if renal.glomerular_filtration {
                if self.system.glomerular_filtration_rate.is_none() {
                    return Err(refuse(format!(
                        "compound `{id}` declares glomerular filtration, and system `{}` declares \
                         no glomerular_filtration_rate",
                        self.system.id
                    )));
                }
                reactions.push(self.reaction(
                    &format!("{id}_glomerular_filtration"),
                    &[(&kidney_state, -1.0), (&urine, 1.0)],
                    mul(vec![self.read("GFR"), unbound.clone()]),
                ));
                parameters.push("GFR".into());
            }
            if let Some(secretion) = &renal.secretion {
                let vmax = secretion.vmax.positive_in_unit(
                    &self.units.amount_rate.clone(),
                    &format!("compound `{id}` secretion vmax"),
                )?;
                let km = secretion
                    .km
                    .positive_in_unit(&conc, &format!("compound `{id}` secretion km"))?;
                let vmax_id = p("VMAX_SEC");
                let km_id = p("KM_SEC");
                let amount_rate = self.units.amount_rate.clone();
                let vmax_expr = self.scaled(&vmax_id, vmax, &amount_rate, ce)?;
                self.positive(&km_id, km, &conc)?;
                reactions.push(self.reaction(
                    &format!("{id}_tubular_secretion"),
                    &[(&kidney_state, -1.0), (&urine, 1.0)],
                    div(
                        mul(vec![vmax_expr, unbound.clone()]),
                        add(vec![fixed(&km_id), unbound.clone()]),
                    ),
                ));
                parameters.extend([vmax_id, km_id]);
            }
            self.certify(
                &format!("{id}:renal_clearance"),
                TranslationClass::Exact,
                "renal elimination into an explicit urine sink: filtration GFR fu_p C_out/BP and \
                 saturable secretion Vmax Cu / (Km + Cu) of the unbound plasma concentration in \
                 equilibrium with the blood leaving the kidney",
            );
            self.construct(Construct {
                construct: format!("{id}:renal_clearance"),
                kind: "renal:filtration_and_secretion".into(),
                states: vec![urine],
                parameters,
                reactions,
                outputs: vec![],
                inputs: BTreeMap::from([(
                    "glomerular_filtration".to_string(),
                    serde_json::json!(renal.glomerular_filtration),
                )]),
            });
        }

        // Standard outputs.
        let mut outputs = Vec::new();
        outputs.push(self.output(&format!("C_{id}_arterial_blood"), &conc, c_art.clone())?);
        outputs.push(self.output(&format!("C_{id}_venous_blood"), &conc, c_ven.clone())?);
        outputs.push(self.output(
            &format!("C_{id}_arterial_plasma"),
            &conc,
            div(c_art.clone(), bp.clone()),
        )?);
        outputs.push(self.output(
            &format!("C_{id}_venous_plasma"),
            &conc,
            div(c_ven.clone(), bp.clone()),
        )?);
        outputs.push(self.output(
            &format!("C_{id}_venous_plasma_unbound"),
            &conc,
            mul(vec![fu.clone(), div(c_ven.clone(), bp.clone())]),
        )?);
        for organ in organs {
            if organ.kind.is_blood_or_lung() {
                continue;
            }
            let (total, volume) = match &body.organs[&organ.id] {
                OrganStates::Perfusion(s) => (state(s), self.read(&format!("V_{}", organ.id))),
                OrganStates::Permeability { vascular, tissue } => (
                    add(vec![state(vascular), state(tissue)]),
                    add(vec![
                        self.read(&format!("V_{}_VAS", organ.id)),
                        self.read(&format!("V_{}_TIS", organ.id)),
                    ]),
                ),
            };
            outputs.push(self.output(
                &format!("C_{id}_{}", organ.id),
                &conc,
                div(total, volume),
            )?);
            let unbound_source = match &body.organs[&organ.id] {
                OrganStates::Perfusion(s) => (state(s), self.read(&format!("V_{}", organ.id))),
                OrganStates::Permeability { tissue, .. } => {
                    (state(tissue), self.read(&format!("V_{}_TIS", organ.id)))
                }
            };
            outputs.push(self.output(
                &format!("C_{id}_{}_unbound", organ.id),
                &conc,
                div(
                    mul(vec![fu.clone(), unbound_source.0]),
                    mul(vec![
                        unbound_source.1,
                        fixed(&p(&format!("KP_{}", organ.id))),
                    ]),
                ),
            )?);
        }
        let lung_total = div(state(&body.lung), self.read(&format!("V_{}", lung.id)));
        outputs.push(self.output(&format!("C_{id}_{}", lung.id), &conc, lung_total)?);
        self.construct(Construct {
            construct: format!("{id}:outputs"),
            kind: "concentration_outputs".into(),
            states: vec![],
            parameters: vec![],
            reactions: vec![],
            outputs,
            inputs: BTreeMap::new(),
        });
        Ok(body)
    }

    /// The blood concentration leaving a perfusion-limited organ: `A BP / (V Kp)`.
    fn outflow(
        &self,
        organ_state: &str,
        organ: &str,
        compound: &str,
        bp: &Expression,
    ) -> Expression {
        div(
            mul(vec![state(organ_state), bp.clone()]),
            mul(vec![
                self.read(&format!("V_{organ}")),
                fixed(&format!("{compound}_KP_{organ}")),
            ]),
        )
    }

    /// The intrinsic clearance in the model's flow unit, with the scaling inputs and the
    /// certificate's explanation.
    fn intrinsic_clearance(
        &self,
        id: &str,
        hepatic: &HepaticClearance,
    ) -> Result<(f64, BTreeMap<String, serde_json::Value>, String)> {
        let flow_unit = &self.units.flow;
        match hepatic {
            HepaticClearance::IntrinsicUnbound { clearance } => {
                let value = clearance
                    .positive_in_unit(flow_unit, &format!("compound `{id}` hepatic clearance"))?;
                Ok((
                    value,
                    BTreeMap::from([("intrinsic_unbound".to_string(), serde_json::json!(value))]),
                    "well-stirred elimination at the declared unbound intrinsic clearance".into(),
                ))
            }
            HepaticClearance::InVitro {
                assay,
                fraction_unbound_incubation,
                provenance,
            } => {
                let liver_mass = self
                    .system
                    .liver_mass
                    .as_ref()
                    .ok_or_else(|| {
                        refuse(format!(
                            "compound `{id}`: in-vitro scaling reads the liver mass, and system \
                             `{}` declares none",
                            self.system.id
                        ))
                    })?
                    .positive_in_unit("g", "system liver_mass")?;
                let (per_gram, assay_value, assay_name) = match assay {
                    InVitroAssay::Microsomes { clearance } => {
                        let mppgl = self
                            .system
                            .microsomal_protein_per_gram_liver
                            .as_ref()
                            .ok_or_else(|| {
                                refuse(format!(
                                    "compound `{id}`: a microsomal assay is scaled by microsomal \
                                     protein per gram of liver, and system `{}` declares none",
                                    self.system.id
                                ))
                            })?
                            .positive_in_unit("mg/g", "system microsomal_protein_per_gram_liver")?;
                        (
                            mppgl,
                            clearance.positive_in_unit(
                                "uL/min/mg",
                                &format!("compound `{id}` microsomal clearance"),
                            )?,
                            "microsomes",
                        )
                    }
                    InVitroAssay::Hepatocytes { clearance } => {
                        let hpgl = self
                            .system
                            .hepatocellularity
                            .as_ref()
                            .ok_or_else(|| {
                                refuse(format!(
                                    "compound `{id}`: a hepatocyte assay is scaled by \
                                     hepatocellularity, and system `{}` declares none",
                                    self.system.id
                                ))
                            })?
                            .positive_in_unit("10*6/g", "system hepatocellularity")?;
                        (
                            hpgl,
                            clearance.positive_in_unit(
                                "uL/min/10*6",
                                &format!("compound `{id}` hepatocyte clearance"),
                            )?,
                            "hepatocytes",
                        )
                    }
                };
                let litres_per_hour =
                    assay_value * per_gram * liver_mass * MICROLITRE_PER_MINUTE_TO_LITRE_PER_HOUR
                        / fraction_unbound_incubation;
                let value =
                    Quantity::new(litres_per_hour, "L/h").in_unit(flow_unit, "scaled clearance")?;
                let inputs = BTreeMap::from([
                    ("assay".to_string(), serde_json::json!(assay_name)),
                    (
                        "assay_clearance".to_string(),
                        serde_json::json!(assay_value),
                    ),
                    (
                        "scaling_per_gram_liver".to_string(),
                        serde_json::json!(per_gram),
                    ),
                    ("liver_mass_g".to_string(), serde_json::json!(liver_mass)),
                    (
                        "fraction_unbound_incubation".to_string(),
                        serde_json::json!(fraction_unbound_incubation),
                    ),
                    ("provenance".to_string(), serde_json::json!(provenance)),
                    (
                        "scaled_intrinsic_clearance".to_string(),
                        serde_json::json!(value),
                    ),
                ]);
                Ok((
                    value,
                    inputs,
                    format!(
                        "in-vitro {assay_name} clearance scaled to the liver: assay x scaling \
                         factor per gram x liver mass x 60/1e6 / fu_incubation = {value} {flow_unit}"
                    ),
                ))
            }
        }
    }
}

/// The interaction's compiled terms, read by the victim's hepatic clearance.
struct InteractionTerms {
    /// The enzyme activity state (1 at baseline).
    activity: Expression,
    /// `1 + I / Ki` where reversible inhibition is declared.
    reversible: Option<Expression>,
    parameters: Vec<String>,
}

/// Compiles `model` over `system` and `compounds` (the model's compound, and the perpetrator
/// where an interaction is declared) into a model package, with its certificate and construct
/// map.
pub fn compile(
    system: &PbpkSystem,
    model: &PbpkModel,
    compounds: &[PbpkCompound],
) -> Result<Compiled> {
    system.validate()?;
    model.validate()?;
    for compound in compounds {
        compound.validate()?;
    }
    if model.system != system.id {
        return Err(refuse(format!(
            "model `{}` is built on system `{}`, not on `{}`",
            model.id, model.system, system.id
        )));
    }
    let compound =
        compounds
            .iter()
            .find(|c| c.id == model.compound)
            .ok_or_else(|| {
                refuse(format!(
                "model `{}` describes compound `{}`, which is not among the compounds given ({})",
                model.id,
                model.compound,
                compounds.iter().map(|c| c.id.as_str()).collect::<Vec<_>>().join(", ")
            ))
            })?;
    let organs = model_organs(system, model)?;
    let perfused: Vec<&Organ> = organs
        .iter()
        .copied()
        .filter(|o| !matches!(o.kind, OrganKind::ArterialBlood | OrganKind::VenousBlood))
        .collect();
    for organ in model.tissues.keys() {
        if !organs.iter().any(|o| &o.id == organ) {
            return Err(refuse(format!(
                "model `{}`: tissues names organ `{organ}`, which the template does not hold",
                model.id
            )));
        }
    }
    let units = Units {
        amount: model.units.amount.clone(),
        volume: model.units.volume.clone(),
        concentration: model.units.concentration(),
        flow: model.units.flow(),
        rate: model.units.rate_constant(),
        amount_rate: model.units.amount_rate(),
    };
    let mut builder = Builder {
        system,
        model,
        units,
        parameters: Vec::new(),
        individual_parameters: Vec::new(),
        scaled: BTreeSet::new(),
        states: Vec::new(),
        state_units: BTreeMap::new(),
        initial: BTreeMap::new(),
        reactions: Vec::new(),
        outputs: Vec::new(),
        endpoints: Vec::new(),
        covariates: Vec::new(),
        certificate: Vec::new(),
        constructs: Vec::new(),
        ledger: Vec::new(),
        endpoint_map: Vec::new(),
        hepatic_flux: BTreeMap::new(),
        sinks_of: BTreeMap::new(),
    };
    builder.physiology(&organs)?;

    // The interaction, compiled before the victim's clearance reads it.
    let interaction = match &model.interaction {
        None => None,
        Some(declared) => Some(builder.interaction(declared, compound, compounds)?),
    };

    // The parent's partition and body.
    let parent_partitions = partitions(
        system,
        &compound.disposition,
        &perfused,
        &format!("compound `{}`", compound.id),
    )?;
    builder.partition_construct(&compound.id, &parent_partitions);
    let parent = builder.body(
        &compound.id,
        &compound.disposition,
        &organs,
        &parent_partitions,
        interaction.as_ref(),
        true,
    )?;

    // Absorption.
    let depot = builder.absorption(compound, &parent)?;

    // Metabolites: each a body of its own, fed by the parent's hepatic flux.
    let mut metabolite_bodies = Vec::new();
    for metabolite in &compound.metabolites {
        let mp = partitions(
            system,
            &metabolite.disposition,
            &perfused,
            &format!("metabolite `{}`", metabolite.id),
        )?;
        builder.partition_construct(&metabolite.id, &mp);
        let body = builder.body(
            &metabolite.id,
            &metabolite.disposition,
            &organs,
            &mp,
            None,
            false,
        )?;
        metabolite_bodies.push((metabolite, body));
    }
    builder.split_hepatic_flux(compound, &parent, &metabolite_bodies)?;
    builder.mass_balance(compound, &parent, depot.as_deref(), &metabolite_bodies)?;

    // Endpoints.
    builder.endpoints(compound, &parent, &metabolite_bodies)?;

    // The package.
    let derivatives: Vec<Expression> = builder
        .states
        .iter()
        .map(|s| derivative_from_reactions(&sid(s), &builder.reactions))
        .collect();
    let compartments: Vec<SemanticId> = builder.states.iter().map(|s| sid(s)).collect();
    let state_units: BTreeMap<SemanticId, Unit> = builder
        .state_units
        .iter()
        .map(|(s, u)| Unit::new(u.as_str()).map(|u| (sid(s), u)))
        .collect::<Result<_>>()?;
    let initial_state: BTreeMap<SemanticId, InitialValueSource> = builder
        .initial
        .iter()
        .map(|(s, v)| (sid(s), InitialValueSource::Literal { value: *v }))
        .collect();
    let dosing = builder.dosing(compound, &parent, depot.as_deref())?;
    let component = StructuralComponent::GenericOde {
        id: sid(COMPONENT_ID),
        compartments,
        derivatives,
        dosing,
        initial_state,
        state_units,
        reactions: builder.reactions.clone(),
        assignments: Vec::new(),
        history: BTreeMap::new(),
        algebraic: Vec::new(),
        process_noise: None,
    };
    let mut scientific_model = serde_json::json!({
        "id": model.id,
        "parameters": builder.parameters,
        "random_effects": [],
        "individual_parameters": builder.individual_parameters,
        "components": [component],
        "endpoints": builder.endpoints,
        "interface": {"outputs": builder.outputs},
    });
    if !builder.covariates.is_empty() {
        scientific_model["covariates"] = serde_json::json!(builder
            .covariates
            .iter()
            .map(|c| serde_json::json!({"id": c, "imputation": "step_forward"}))
            .collect::<Vec<_>>());
        // The interface's input ports declare the covariates' units, which the unit audit reads.
        scientific_model["interface"]["inputs"] = serde_json::json!(builder
            .covariates
            .iter()
            .map(|c| serde_json::json!({"id": c, "covariate": c, "unit": {"symbol": builder.units.concentration}}))
            .collect::<Vec<_>>());
    }
    let source = SourceDigests {
        system: Digested {
            id: system.id.clone(),
            sha256: digest_of(system)?,
        },
        model: Digested {
            id: model.id.clone(),
            sha256: digest_of(model)?,
        },
        compounds: compounds
            .iter()
            .map(|c| {
                Ok(Digested {
                    id: c.id.clone(),
                    sha256: digest_of(c)?,
                })
            })
            .collect::<Result<_>>()?,
    };
    let source_hash = sha256_hex(
        format!(
            "{}\n{}\n{}",
            source.system.sha256,
            source.model.sha256,
            source
                .compounds
                .iter()
                .map(|c| c.sha256.as_str())
                .collect::<Vec<_>>()
                .join("\n")
        )
        .as_bytes(),
    );
    let mut package: ModelPackage = serde_json::from_value(serde_json::json!({
        "schema_version": MODEL_PACKAGE_SCHEMA,
        "scientific_model": scientific_model,
        "data_bindings": [],
        "capability_requirements": ["pk.generic_ode"],
        "extensions": {},
    }))
    .map_err(|e| {
        refuse(format!(
            "compiler: the assembled package does not read: {e}"
        ))
    })?;
    let plan = package.compile()?;
    if !plan.unit_report.unverified.is_empty() {
        return Err(refuse(format!(
            "compiler: the package's units are not all verified: {}",
            plan.unit_report.unverified.join(", ")
        )));
    }
    match &plan.kernel {
        mantra_model::CompiledComponent::GenericOde(ode) if ode.reactions.is_some() => {}
        _ => {
            return Err(refuse(
                "compiler: the plan carries no verified reaction declaration",
            ))
        }
    }
    let destination_hash = package.semantic_hash()?;
    let certificate = TranslationCertificate {
        adapter: "mantra-pbpk".into(),
        adapter_version: env!("CARGO_PKG_VERSION").into(),
        source_hash,
        destination_hash: Some(destination_hash),
        entries: builder.certificate.clone(),
        lossy_approved: false,
    };
    let construct_map = ConstructMap {
        source,
        constructs: builder.constructs.clone(),
        mass_ledger: builder.ledger.clone(),
        endpoints: builder.endpoint_map.clone(),
    };
    package.extensions.insert(
        EXTENSION_KEY.into(),
        serde_json::to_value(CompiledPbpk::new(
            certificate.clone(),
            construct_map.clone(),
        ))
        .map_err(|e| refuse(e.to_string()))?,
    );
    // The extension is outside the semantic hash: the plan is the package's.
    debug_assert_eq!(
        package.semantic_hash()?,
        certificate.destination_hash.clone().unwrap()
    );
    Ok(Compiled {
        package,
        plan,
        certificate,
        construct_map,
    })
}

impl<'a> Builder<'a> {
    fn partition_construct(&mut self, id: &str, partitions: &Partitions) {
        let mut inputs = partitions.inputs.clone();
        inputs.insert(
            "tissue_to_plasma".into(),
            serde_json::json!(partitions.tissue_to_plasma),
        );
        if !partitions.unused.is_empty() {
            inputs.insert("unused".into(), serde_json::json!(partitions.unused));
        }
        self.certify(
            &format!("{id}:partition"),
            TranslationClass::Exact,
            format!(
                "tissue-to-plasma partition coefficients by `{}`, each a parameter the plan holds",
                partitions.method
            ),
        );
        self.construct(Construct {
            construct: format!("{id}:partition"),
            kind: format!("partition:{}", partitions.method),
            states: vec![],
            parameters: partitions
                .tissue_to_plasma
                .keys()
                .map(|o| format!("{id}_KP_{o}"))
                .collect(),
            reactions: vec![],
            outputs: vec![],
            inputs,
        });
    }

    /// The interaction's enzyme state and terms.
    fn interaction(
        &mut self,
        declared: &crate::model::Interaction,
        victim: &PbpkCompound,
        compounds: &[PbpkCompound],
    ) -> Result<InteractionTerms> {
        let perpetrator = compounds
            .iter()
            .find(|c| c.id == declared.perpetrator)
            .ok_or_else(|| {
                refuse(format!(
                    "model `{}`: interaction names perpetrator `{}`, which is not among the \
                     compounds given",
                    self.model.id, declared.perpetrator
                ))
            })?;
        let mechanisms = perpetrator.perpetrator.as_ref().ok_or_else(|| {
            refuse(format!(
                "model `{}`: perpetrator `{}` declares no `perpetrator` mechanisms",
                self.model.id, perpetrator.id
            ))
        })?;
        let enzyme = victim.disposition.enzyme.as_ref().ok_or_else(|| {
            refuse(format!(
                "model `{}`: the interaction acts on enzyme `{}`, and compound `{}` declares no \
                 enzyme turnover",
                self.model.id, declared.enzyme, victim.id
            ))
        })?;
        if enzyme.id != declared.enzyme {
            return Err(refuse(format!(
                "model `{}`: the interaction names enzyme `{}`, and compound `{}` declares `{}`",
                self.model.id, declared.enzyme, victim.id, enzyme.id
            )));
        }
        if victim.disposition.hepatic_clearance.is_none() {
            return Err(refuse(format!(
                "model `{}`: an interaction acts on the hepatic clearance, and compound `{}` \
                 declares none",
                self.model.id, victim.id
            )));
        }
        let conc = self.units.concentration.clone();
        let rate_unit = self.units.rate.clone();
        let pid = perpetrator.id.clone();
        let eid = enzyme.id.clone();
        let covariate_id = declared.concentration_covariate.clone();
        self.covariates.push(covariate_id.clone());
        let i = covariate(&covariate_id);
        let activity_state = self.state(&format!("E_{eid}"), "1")?;
        self.initial.insert(activity_state.clone(), 1.0);
        let kdeg_id = format!("{eid}_KDEG");
        let kdeg = enzyme.kdeg.positive_in_unit(&rate_unit, "enzyme kdeg")?;
        self.positive(&kdeg_id, kdeg, &rate_unit)?;
        let mut parameters = vec![kdeg_id.clone()];
        let mut reactions = Vec::new();
        let mut mechanisms_named = Vec::new();
        // Synthesis: kdeg (1 + Emax I / (EC50 + I)); degradation: kdeg E.
        let mut synthesis = fixed(&kdeg_id);
        if let Some(induction) = &mechanisms.induction {
            let emax_id = format!("{pid}_EMAX");
            let ec50_id = format!("{pid}_EC50");
            self.param(&emax_id, induction.emax, "1", ParameterDomain::Nonnegative)?;
            self.positive(
                &ec50_id,
                induction.ec50.positive_in_unit(&conc, "induction ec50")?,
                &conc,
            )?;
            synthesis = mul(vec![
                fixed(&kdeg_id),
                add(vec![
                    constant(1.0),
                    div(
                        mul(vec![fixed(&emax_id), i.clone()]),
                        add(vec![fixed(&ec50_id), i.clone()]),
                    ),
                ]),
            ]);
            parameters.extend([emax_id, ec50_id]);
            mechanisms_named.push("induction");
        }
        reactions.push(self.reaction(
            &format!("{eid}_synthesis"),
            &[(&activity_state, 1.0)],
            synthesis,
        ));
        reactions.push(self.reaction(
            &format!("{eid}_degradation"),
            &[(&activity_state, -1.0)],
            mul(vec![fixed(&kdeg_id), state(&activity_state)]),
        ));
        if let Some(mbi) = &mechanisms.mechanism_based_inactivation {
            let kinact_id = format!("{pid}_KINACT");
            let kiapp_id = format!("{pid}_KIAPP");
            self.positive(
                &kinact_id,
                mbi.kinact.positive_in_unit(&rate_unit, "kinact")?,
                &rate_unit,
            )?;
            self.positive(
                &kiapp_id,
                mbi.ki_app.positive_in_unit(&conc, "ki_app")?,
                &conc,
            )?;
            reactions.push(self.reaction(
                &format!("{eid}_inactivation_by_{pid}"),
                &[(&activity_state, -1.0)],
                mul(vec![
                    div(
                        mul(vec![fixed(&kinact_id), i.clone()]),
                        add(vec![fixed(&kiapp_id), i.clone()]),
                    ),
                    state(&activity_state),
                ]),
            ));
            parameters.extend([kinact_id, kiapp_id]);
            mechanisms_named.push("mechanism_based_inactivation");
        }
        let reversible = match &mechanisms.reversible_inhibition {
            Some(inhibition) => {
                let ki_id = format!("{pid}_KI");
                self.positive(&ki_id, inhibition.ki.positive_in_unit(&conc, "ki")?, &conc)?;
                parameters.push(ki_id.clone());
                mechanisms_named.push("reversible_inhibition");
                Some(add(vec![constant(1.0), div(i.clone(), fixed(&ki_id))]))
            }
            None => None,
        };
        self.certify(
            &format!("interaction:{pid}:{eid}"),
            TranslationClass::Exact,
            format!(
                "enzyme `{eid}` as a relative activity state (1 at baseline) with synthesis kdeg \
                 (1 + Emax I/(EC50 + I)), degradation kdeg E and inactivation kinact I/(KI + I) E; \
                 the victim's intrinsic clearance is multiplied by E and divided by 1 + I/Ki; I is \
                 the covariate `{covariate_id}` (the perpetrator's unbound liver concentration in \
                 {conc}), a step series held forward from each declared point at the trial's \
                 declared step; mechanisms: {}",
                mechanisms_named.join(", ")
            ),
        );
        self.construct(Construct {
            construct: format!("interaction:{pid}:{eid}"),
            kind: "enzyme_turnover_interaction".into(),
            states: vec![activity_state.clone()],
            parameters: parameters.clone(),
            reactions,
            outputs: vec![],
            inputs: BTreeMap::from([
                ("perpetrator".to_string(), serde_json::json!(pid)),
                ("covariate".to_string(), serde_json::json!(covariate_id)),
                (
                    "mechanisms".to_string(),
                    serde_json::json!(mechanisms_named),
                ),
            ]),
        });
        Ok(InteractionTerms {
            activity: state(&activity_state),
            reversible,
            parameters,
        })
    }

    /// Absorption states and reactions; returns the depot state doses land in.
    fn absorption(&mut self, compound: &PbpkCompound, parent: &Body) -> Result<Option<String>> {
        let Some(absorption) = &compound.absorption else {
            if self.model.dosing.extravascular {
                return Err(refuse(format!(
                    "model `{}` accepts extravascular doses, and compound `{}` declares no \
                     absorption",
                    self.model.id, compound.id
                )));
            }
            return Ok(None);
        };
        if !self.model.dosing.extravascular {
            self.certify(
                &format!("{}:absorption", compound.id),
                TranslationClass::Exact,
                "the compound's absorption is declared but the model accepts no extravascular \
                 dose: no lumen state is compiled",
            );
            return Ok(None);
        }
        let gut = parent.gut.clone().ok_or_else(|| {
            refuse(format!(
                "model `{}` accepts extravascular doses, and the template holds no gut to absorb \
                 into",
                self.model.id
            ))
        })?;
        let id = compound.id.clone();
        let amount = self.units.amount.clone();
        let rate_unit = self.units.rate.clone();
        let ka_id = format!("{id}_KA");
        self.positive(
            &ka_id,
            absorption
                .rate
                .positive_in_unit(&rate_unit, "absorption rate")?,
            &rate_unit,
        )?;
        let feces = self.state(&format!("A_{id}_feces"), &amount)?;
        let mut parameters = vec![ka_id.clone()];
        let mut reactions = Vec::new();
        let mut states = vec![feces.clone()];
        let depot;
        match &absorption.transit {
            None => {
                let fa = absorption
                    .fraction_absorbed
                    .expect("validated: a depot has fa");
                let fa_id = format!("{id}_FA");
                self.param(
                    &fa_id,
                    fa,
                    "1",
                    ParameterDomain::Bounded {
                        lower: 0.0,
                        upper: 1.0,
                    },
                )?;
                parameters.push(fa_id.clone());
                let lumen = self.state(&format!("A_{id}_gut_lumen"), &amount)?;
                reactions.push(self.reaction(
                    &format!("{id}_absorption"),
                    &[(&lumen, -1.0), (&gut, 1.0)],
                    mul(vec![fixed(&ka_id), fixed(&fa_id), state(&lumen)]),
                ));
                reactions.push(self.reaction(
                    &format!("{id}_unabsorbed_to_feces"),
                    &[(&lumen, -1.0), (&feces, 1.0)],
                    mul(vec![
                        fixed(&ka_id),
                        sub(constant(1.0), fixed(&fa_id)),
                        state(&lumen),
                    ]),
                ));
                states.push(lumen.clone());
                depot = lumen;
                self.certify(
                    &format!("{id}:absorption"),
                    TranslationClass::Exact,
                    "single depot: first-order absorption ka fa A_lumen into the gut tissue and a \
                     parallel first-order loss ka (1 - fa) A_lumen to an explicit feces sink, so the \
                     fraction absorbed is fa exactly",
                );
            }
            Some(transit) => {
                let kt_id = format!("{id}_KT");
                let kge_id = format!("{id}_KGE");
                self.positive(
                    &kt_id,
                    transit
                        .transit_rate
                        .positive_in_unit(&rate_unit, "transit_rate")?,
                    &rate_unit,
                )?;
                self.positive(
                    &kge_id,
                    transit
                        .gastric_emptying
                        .positive_in_unit(&rate_unit, "gastric_emptying")?,
                    &rate_unit,
                )?;
                parameters.extend([kt_id.clone(), kge_id.clone()]);
                let stomach = self.state(&format!("A_{id}_stomach"), &amount)?;
                states.push(stomach.clone());
                let mut segments = Vec::new();
                for k in 1..=transit.segments {
                    segments.push(self.state(&format!("A_{id}_cat_{k}"), &amount)?);
                }
                reactions.push(self.reaction(
                    &format!("{id}_gastric_emptying"),
                    &[(&stomach, -1.0), (&segments[0], 1.0)],
                    mul(vec![fixed(&kge_id), state(&stomach)]),
                ));
                for (k, segment) in segments.iter().enumerate() {
                    reactions.push(self.reaction(
                        &format!("{id}_absorption_cat_{}", k + 1),
                        &[(segment, -1.0), (&gut, 1.0)],
                        mul(vec![fixed(&ka_id), state(segment)]),
                    ));
                    let next: &str = segments.get(k + 1).unwrap_or(&feces);
                    reactions.push(self.reaction(
                        &format!("{id}_transit_cat_{}", k + 1),
                        &[(segment, -1.0), (next, 1.0)],
                        mul(vec![fixed(&kt_id), state(segment)]),
                    ));
                }
                states.extend(segments.iter().cloned());
                depot = stomach;
                self.certify(
                    &format!("{id}:absorption"),
                    TranslationClass::Exact,
                    format!(
                        "compartmental absorption and transit (Yu and Amidon, 1999): a stomach \
                         emptying at kge into {} serial segments, each absorbing into the gut \
                         tissue at ka and passing on at kt, the last to an explicit feces sink; \
                         the fraction absorbed is 1 - (kt / (ka + kt))^n",
                        transit.segments
                    ),
                );
            }
        }
        self.construct(Construct {
            construct: format!("{id}:absorption"),
            kind: if absorption.transit.is_some() {
                "absorption:compartmental_transit".into()
            } else {
                "absorption:first_order_depot".into()
            },
            states,
            parameters,
            reactions,
            outputs: vec![],
            inputs: BTreeMap::new(),
        });
        Ok(Some(depot))
    }

    /// The parent's hepatic flux into its metabolites' livers and an unmodelled-metabolism sink.
    fn split_hepatic_flux(
        &mut self,
        compound: &PbpkCompound,
        parent: &Body,
        metabolites: &[(&crate::compound::Metabolite, Body)],
    ) -> Result<()> {
        let amount = self.units.amount.clone();
        // Metabolites' own hepatic fluxes go to their own sinks.
        for (metabolite, body) in metabolites {
            if let Some((liver, flux)) = self.hepatic_flux.remove(&metabolite.id) {
                let sink = self.state(&format!("A_{}_metabolized", metabolite.id), &amount)?;
                let r = self.reaction(
                    &format!("{}_hepatic_elimination", metabolite.id),
                    &[(&liver, -1.0), (&sink, 1.0)],
                    flux,
                );
                self.sinks_of
                    .entry(metabolite.id.clone())
                    .or_default()
                    .push((sink.clone(), "metabolized".into()));
                self.construct(Construct {
                    construct: format!("{}:hepatic_sink", metabolite.id),
                    kind: "sink:metabolized".into(),
                    states: vec![sink],
                    parameters: vec![],
                    reactions: vec![r],
                    outputs: vec![],
                    inputs: BTreeMap::new(),
                });
            }
            let _ = body;
        }
        let Some((liver, flux)) = self.hepatic_flux.remove(&compound.id) else {
            let _ = parent;
            return Ok(());
        };
        let parent_mass = compound
            .molar_mass
            .positive_in_unit("g/mol", "molar_mass")?;
        let mut formed = 0.0;
        let mut reactions = Vec::new();
        let mut states = Vec::new();
        let mut parameters = Vec::new();
        for (metabolite, body) in metabolites {
            let metabolite_liver = body.liver.clone().ok_or_else(|| {
                refuse(format!(
                    "metabolite `{}` is formed in the liver, which the template leaves out",
                    metabolite.id
                ))
            })?;
            let fm_id = format!("{}_FM_{}", compound.id, metabolite.id);
            self.param(
                &fm_id,
                metabolite.fraction_formed,
                "1",
                ParameterDomain::Bounded {
                    lower: 0.0,
                    upper: 1.0,
                },
            )?;
            parameters.push(fm_id.clone());
            let ratio = metabolite
                .molar_mass
                .positive_in_unit("g/mol", "metabolite molar_mass")?
                / parent_mass;
            reactions.push(self.reaction(
                &format!("{}_hepatic_to_{}", compound.id, metabolite.id),
                &[(&liver, -1.0), (&metabolite_liver, ratio)],
                mul(vec![fixed(&fm_id), flux.clone()]),
            ));
            formed += metabolite.fraction_formed;
            self.certify(
                &format!("{}:metabolite:{}", compound.id, metabolite.id),
                TranslationClass::Exact,
                format!(
                    "fraction {} of the parent's hepatic flux forms the metabolite in the liver, \
                     {ratio:.6} units of metabolite mass per unit of parent mass (the molar mass \
                     ratio); the metabolite has its own body, partitions and clearances",
                    metabolite.fraction_formed
                ),
            );
        }
        if formed < 1.0 - 1e-12 {
            let sink = self.state(&format!("A_{}_metabolized", compound.id), &amount)?;
            let rate = if metabolites.is_empty() {
                flux
            } else {
                mul(vec![constant(1.0 - formed), flux])
            };
            reactions.push(self.reaction(
                &format!("{}_hepatic_elimination", compound.id),
                &[(&liver, -1.0), (&sink, 1.0)],
                rate,
            ));
            states.push(sink.clone());
            self.sinks_of
                .entry(compound.id.clone())
                .or_default()
                .push((sink, "metabolized".into()));
        }
        self.construct(Construct {
            construct: format!("{}:hepatic_sink", compound.id),
            kind: "sink:metabolized".into(),
            states,
            parameters,
            reactions,
            outputs: vec![],
            inputs: BTreeMap::from([(
                "fraction_to_metabolites".to_string(),
                serde_json::json!(formed),
            )]),
        });
        Ok(())
    }

    /// The mass-balance outputs: each compound's body and sinks in parent-equivalent mass.
    fn mass_balance(
        &mut self,
        compound: &PbpkCompound,
        parent: &Body,
        depot_states: Option<&str>,
        metabolites: &[(&crate::compound::Metabolite, Body)],
    ) -> Result<()> {
        let amount = self.units.amount.clone();
        let parent_mass = compound
            .molar_mass
            .positive_in_unit("g/mol", "molar_mass")?;
        let mut body_states = parent.body_states.clone();
        // The absorption construct's states (lumen, stomach, segments) are body states too.
        for construct in &self.constructs {
            if construct.construct == format!("{}:absorption", compound.id) {
                body_states.extend(construct.states.iter().cloned());
            }
        }
        let _ = depot_states;
        let mut sinks = parent.sinks.clone();
        sinks.extend(self.sinks_of.get(&compound.id).cloned().unwrap_or_default());
        let mut terms: Vec<Expression> = body_states.iter().map(|s| state(s)).collect();
        terms.extend(sinks.iter().map(|(s, _)| state(s)));
        let mut metabolite_states = Vec::new();
        for (metabolite, body) in metabolites {
            let ratio = metabolite
                .molar_mass
                .positive_in_unit("g/mol", "metabolite molar_mass")?
                / parent_mass;
            let weight = 1.0 / ratio;
            let mut states = body.body_states.clone();
            states.extend(body.sinks.iter().map(|(s, _)| s.clone()));
            states.extend(
                self.sinks_of
                    .get(&metabolite.id)
                    .cloned()
                    .unwrap_or_default()
                    .into_iter()
                    .map(|(s, _)| s),
            );
            for s in &states {
                terms.push(mul(vec![constant(weight), state(s)]));
                metabolite_states.push((s.clone(), weight));
            }
            // The metabolite's own total, in its own mass.
            let total = add(body.body_states.iter().map(|s| state(s)).collect());
            self.output(&format!("A_{}_body_total", metabolite.id), &amount, total)?;
        }
        let body_total = add(body_states.iter().map(|s| state(s)).collect());
        self.output(
            &format!("A_{}_body_total", compound.id),
            &amount,
            body_total,
        )?;
        let balance = self.output(
            &format!("{}_mass_balance", compound.id),
            &amount,
            add(terms),
        )?;
        self.ledger.push(MassLedgerEntry {
            compound: compound.id.clone(),
            body_states,
            sinks,
            metabolite_states,
            balance_output: balance.clone(),
        });
        self.certify(
            &format!("{}:mass_balance", compound.id),
            TranslationClass::Exact,
            "the sum of every body state, every sink and every metabolite state in parent mass \
             equivalents; equal to the cumulative dose along every solution, which the audit checks",
        );
        self.construct(Construct {
            construct: format!("{}:mass_balance", compound.id),
            kind: "mass_balance".into(),
            states: vec![],
            parameters: vec![],
            reactions: vec![],
            outputs: vec![balance, format!("A_{}_body_total", compound.id)],
            inputs: BTreeMap::new(),
        });
        Ok(())
    }

    fn endpoints(
        &mut self,
        compound: &PbpkCompound,
        parent: &Body,
        metabolites: &[(&crate::compound::Metabolite, Body)],
    ) -> Result<()> {
        let conc = self.units.concentration.clone();
        let amount = self.units.amount.clone();
        for observation in &self.model.observations.clone() {
            let (analyte, body): (String, &Body) = match &observation.analyte {
                Analyte::Parent => (compound.id.clone(), parent),
                Analyte::Metabolite { id } => {
                    let found = metabolites.iter().find(|(m, _)| &m.id == id).ok_or_else(|| {
                        refuse(format!(
                            "observation `{}` is of metabolite `{id}`, which compound `{}` does not \
                             declare",
                            observation.id, compound.id
                        ))
                    })?;
                    (id.clone(), &found.1)
                }
            };
            let (output, unit, matrix) = match &observation.matrix {
                Matrix::VenousBlood => (
                    format!("C_{analyte}_venous_blood"),
                    conc.clone(),
                    "venous_blood",
                ),
                Matrix::VenousPlasma => (
                    format!("C_{analyte}_venous_plasma"),
                    conc.clone(),
                    "venous_plasma",
                ),
                Matrix::VenousPlasmaUnbound => (
                    format!("C_{analyte}_venous_plasma_unbound"),
                    conc.clone(),
                    "venous_plasma_unbound",
                ),
                Matrix::ArterialBlood => (
                    format!("C_{analyte}_arterial_blood"),
                    conc.clone(),
                    "arterial_blood",
                ),
                Matrix::ArterialPlasma => (
                    format!("C_{analyte}_arterial_plasma"),
                    conc.clone(),
                    "arterial_plasma",
                ),
                Matrix::Tissue { organ } => {
                    self.check_organ_output(&analyte, organ, &observation.id)?;
                    (format!("C_{analyte}_{organ}"), conc.clone(), "tissue")
                }
                Matrix::TissueUnbound { organ } => {
                    self.check_organ_output(&analyte, organ, &observation.id)?;
                    (
                        format!("C_{analyte}_{organ}_unbound"),
                        conc.clone(),
                        "tissue_unbound",
                    )
                }
                Matrix::Urine | Matrix::Feces | Matrix::Metabolized => {
                    let label = match &observation.matrix {
                        Matrix::Urine => "urine",
                        Matrix::Feces => "feces",
                        _ => "metabolized",
                    };
                    let state_id = format!("A_{analyte}_{label}");
                    if !self.states.contains(&state_id) {
                        return Err(refuse(format!(
                            "observation `{}` is the {label} amount of `{analyte}`, and the model \
                             compiles no {label} sink for it (declare the clearance or route that \
                             feeds it)",
                            observation.id
                        )));
                    }
                    let output_id = format!("A_{analyte}_{label}_amount");
                    if !self.outputs.iter().any(|o| o.id.0 == output_id) {
                        self.output(&output_id, &amount, state(&state_id))?;
                    }
                    (output_id, amount.clone(), label)
                }
            };
            let _ = body;
            let likelihood = match &observation.error {
                ResidualError::Proportional { sigma_prop } => {
                    let id = format!("SIGMA_PROP_{}", observation.id);
                    self.residual(&id, *sigma_prop, "1")?;
                    ObservationLikelihood::ProportionalNormal {
                        sigma_prop: sid(&id),
                    }
                }
                ResidualError::Additive { sigma_add } => {
                    let id = format!("SIGMA_ADD_{}", observation.id);
                    self.residual(&id, *sigma_add, &unit)?;
                    ObservationLikelihood::AdditiveNormal {
                        sigma_add: sid(&id),
                    }
                }
                ResidualError::Combined {
                    sigma_add,
                    sigma_prop,
                } => {
                    let add_id = format!("SIGMA_ADD_{}", observation.id);
                    let prop_id = format!("SIGMA_PROP_{}", observation.id);
                    self.residual(&add_id, *sigma_add, &unit)?;
                    self.residual(&prop_id, *sigma_prop, "1")?;
                    ObservationLikelihood::CombinedNormal {
                        sigma_add: sid(&add_id),
                        sigma_prop: sid(&prop_id),
                    }
                }
            };
            self.endpoints.push(Endpoint {
                id: sid(&observation.id),
                component: sid(COMPONENT_ID),
                prediction: PredictionSource::Output { id: sid(&output) },
                likelihood,
                unit: Some(Unit::new(unit.as_str())?),
            });
            self.endpoint_map.push(EndpointMap {
                observation: observation.id.clone(),
                endpoint: observation.id.clone(),
                output,
                analyte,
                matrix: matrix.into(),
                unit,
            });
        }
        Ok(())
    }

    fn check_organ_output(&self, analyte: &str, organ: &str, observation: &str) -> Result<()> {
        let id = format!("C_{analyte}_{organ}");
        if !self.outputs.iter().any(|o| o.id.0 == id) {
            return Err(refuse(format!(
                "observation `{observation}` reads organ `{organ}` of `{analyte}`, which the model \
                 does not hold"
            )));
        }
        Ok(())
    }

    fn residual(&mut self, id: &str, value: f64, unit: &str) -> Result<()> {
        self.parameters.push(PopulationParameter {
            id: sid(id),
            value,
            unit: Unit::new(unit)?,
            domain: ParameterDomain::Positive,
            role: ParameterRole::Residual,
        });
        Ok(())
    }

    fn dosing(
        &mut self,
        compound: &PbpkCompound,
        parent: &Body,
        depot: Option<&str>,
    ) -> Result<GenericOdeDosing> {
        let iv = self
            .model
            .dosing
            .intravenous
            .then(|| CompartmentRouteDeclaration {
                compartment: sid(&parent.venous),
                dose_values: None,
                shapes: None,
            });
        let extravascular = match (self.model.dosing.extravascular, depot) {
            (true, Some(depot)) => Some(GenericOdeExtravascularRoute::Direct {
                compartment: sid(depot),
                dose_values: None,
                shapes: None,
            }),
            (true, None) => {
                return Err(refuse(format!(
                    "model `{}` accepts extravascular doses, and compound `{}` compiles no depot",
                    self.model.id, compound.id
                )))
            }
            (false, _) => None,
        };
        self.certify(
            "dosing",
            TranslationClass::Exact,
            format!(
                "intravenous doses (bolus or finite-duration) land in `{}`{}; a route not \
                 declared is refused by the plan's route table",
                parent.venous,
                match depot {
                    Some(d) if self.model.dosing.extravascular =>
                        format!(", extravascular doses in `{d}`"),
                    _ => String::new(),
                }
            ),
        );
        Ok(GenericOdeDosing::Routes { iv, extravascular })
    }
}

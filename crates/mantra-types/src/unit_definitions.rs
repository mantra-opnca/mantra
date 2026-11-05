//! Declared unit definitions (`mantra.unit-definitions/v1alpha1`, issue #240,
//! `docs/unit-definitions.md`): the compound data a unit code cannot carry.
//!
//! A document declares substances (an id, optionally a molar mass, optionally the reference of a
//! potency scale) and potency equivalences (`1 mg hydromorphone = 4 mg morphine`). Under it an
//! annotation that names a declared substance is a base dimension of the unit's signature
//! ([`UnitSignature::substances`]), so `mg{morphine}` and `mg{hydromorphone}` never add, and
//! [`ResolvedUnitDefinitions::conversion`] gives the factor between two units that differ by a
//! molar mass, an equivalence or both. Every other annotation keeps UCUM's meaning (none) and is
//! reported as ignored.
//!
//! Definitions are fixed constants, never estimated (issue #240's Q1): an estimated relative
//! potency is an ordinary model parameter with a substance-ratio unit. Nothing here converts a
//! value on its own: a binding profile declares a factor and this module checks it, a model reads
//! one through its `conversion_factor` leaf.

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::units::{annotated_atoms, engine, Quantity, UnitDimension, UnitSignature};
use crate::{MantraError, Result, Unit};

/// The schema id of a unit-definitions document.
pub const UNIT_DEFINITIONS_SCHEMA: &str = "mantra.unit-definitions/v1alpha1";

/// Substances and potency equivalences a unit code cannot carry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct UnitDefinitions {
    /// Always [`UNIT_DEFINITIONS_SCHEMA`].
    pub schema_version: String,
    /// Free text for a reader; never interpreted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// The declared substances; an annotation naming one of these ids is a substance.
    pub substances: Vec<SubstanceDefinition>,
    /// Potency equivalences, each from a substance to a declared reference substance.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub equivalences: Vec<PotencyEquivalence>,
}

/// One declared substance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubstanceDefinition {
    /// The annotation text that names it (`morphine` in `mg{morphine}`): ASCII letters, digits,
    /// `_`, `-` and `.`, case-sensitive.
    pub id: String,
    /// Its molar mass, a mass per amount of substance (`g/mol`). Without one, no conversion
    /// crosses mass and amount of substance for this substance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub molar_mass: Option<MolarMass>,
    /// Whether equivalences may convert to it (the reference of a potency scale: morphine for
    /// morphine milligram equivalents).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub reference: bool,
    /// Where the value came from; never interpreted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
}

/// A molar mass: a positive value in a unit of mass per amount of substance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MolarMass {
    pub value: f64,
    pub unit: Unit,
}

/// `1 [basis] of substance = factor [basis] of reference`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PotencyEquivalence {
    /// The substance converted from.
    pub substance: String,
    /// The reference substance converted to; it must be declared `reference: true`.
    pub reference: String,
    /// How much of the reference one unit of the substance is worth; positive and finite.
    pub factor: f64,
    /// Whether the factor relates masses or amounts of substance. Never defaulted: the two differ
    /// by the ratio of the molar masses.
    pub basis: EquivalenceBasis,
    /// Where the value came from; never interpreted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
}

/// What an equivalence factor relates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum EquivalenceBasis {
    /// Mass to mass (`mg` to `mg`): opioid conversion tables are written this way.
    Mass,
    /// Amount of substance to amount of substance (`mol` to `mol`).
    Amount,
}

impl EquivalenceBasis {
    fn state(self) -> SubstanceState {
        match self {
            Self::Mass => SubstanceState::Mass,
            Self::Amount => SubstanceState::Amount,
        }
    }
}

/// Whether a substance-annotated atom is a mass or an amount of substance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SubstanceState {
    Mass,
    Amount,
}

/// How a conversion was obtained.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ConversionBasis {
    /// The two units differ by scale only; the unit codes imply the factor.
    Ucum,
    /// A declared molar mass crosses mass and amount of substance.
    MolarMass,
    /// A declared potency equivalence, in its own basis.
    Equivalence,
    /// An equivalence and at least one molar mass.
    EquivalenceAndMolarMass,
}

/// One declared constant a conversion used.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ConversionStep {
    /// A mass of the substance to its amount of substance, or the reverse, raised to `exponent`.
    MolarMass {
        substance: String,
        from: SubstanceState,
        to: SubstanceState,
        /// The molar mass in g/mol.
        grams_per_mole: f64,
        exponent: i8,
    },
    /// The substance to its reference (or the reverse, `inverse`), raised to `exponent`.
    Equivalence {
        substance: String,
        reference: String,
        factor: f64,
        basis: EquivalenceBasis,
        inverse: bool,
        exponent: i8,
    },
}

/// The factor between two units and the declared constants behind it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Conversion {
    /// `x [from] = factor * x [to]`.
    pub factor: f64,
    pub basis: ConversionBasis,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub steps: Vec<ConversionStep>,
}

/// A unit read under definitions: its signature (with substances) and what was not interpreted.
#[derive(Debug, Clone, PartialEq)]
pub struct UnitReading {
    pub signature: UnitSignature,
    /// Annotations that name no declared substance, kept as UCUM reads them (as nothing).
    pub ignored_annotations: Vec<String>,
    /// The state of each declared substance's atoms; `None` where the unit mixes mass and amount
    /// atoms of one substance (a molar mass of it, for instance).
    pub states: BTreeMap<String, Option<SubstanceState>>,
}

#[derive(Debug, Clone, PartialEq)]
struct ResolvedSubstance {
    /// Molar mass as a quantity with a mass-per-amount signature.
    molar_mass: Option<Quantity>,
    reference: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct ResolvedEquivalence {
    factor: f64,
    basis: EquivalenceBasis,
}

/// A validated definitions document, ready to read units and give conversions. The empty set
/// ([`ResolvedUnitDefinitions::none`]) reads every unit exactly as the plain engine does.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedUnitDefinitions {
    document: Option<UnitDefinitions>,
    digest: Option<String>,
    substances: BTreeMap<String, ResolvedSubstance>,
    equivalences: BTreeMap<(String, String), ResolvedEquivalence>,
}

fn invalid(message: impl Into<String>) -> MantraError {
    MantraError::Validation(format!("unit definitions: {}", message.into()))
}

fn valid_id(id: &str) -> bool {
    !id.is_empty()
        && id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
}

fn same_value(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-12 * a.abs().max(b.abs())
}

impl UnitDefinitions {
    /// The canonical (JCS) SHA-256 of the document, lowercase hex.
    pub fn digest(&self) -> Result<String> {
        let value =
            serde_json::to_value(self).map_err(|e| MantraError::Serialization(e.to_string()))?;
        let bytes = serde_json_canonicalizer::to_vec(&value)
            .map_err(|e| MantraError::Serialization(e.to_string()))?;
        Ok(format!("{:x}", Sha256::digest(&bytes)))
    }

    /// Validate the document and resolve it for reading units.
    pub fn resolve(&self) -> Result<ResolvedUnitDefinitions> {
        if self.schema_version != UNIT_DEFINITIONS_SCHEMA {
            return Err(invalid(format!(
                "schema_version `{}` is not `{UNIT_DEFINITIONS_SCHEMA}`",
                self.schema_version
            )));
        }
        let molar_mass_dimension = engine()
            .signature("g/mol")
            .map_err(|e| invalid(e.to_string()))?
            .dimension();
        let mut substances = BTreeMap::new();
        for s in &self.substances {
            if !valid_id(&s.id) {
                return Err(invalid(format!(
                    "substance id `{}` must be ASCII letters, digits, `_`, `-` or `.`",
                    s.id
                )));
            }
            let molar_mass = match &s.molar_mass {
                None => None,
                Some(m) => {
                    let signature = engine()
                        .signature(&m.unit.symbol)
                        .map_err(|e| invalid(format!("substance `{}` molar mass: {e}", s.id)))?;
                    if signature.dimension() != molar_mass_dimension {
                        return Err(invalid(format!(
                            "substance `{}` molar mass is in `{}` ({}), which is not a mass per \
                             amount of substance (`g/mol`)",
                            s.id,
                            m.unit.symbol,
                            signature.dimension()
                        )));
                    }
                    if !(m.value.is_finite() && m.value > 0.0) {
                        return Err(invalid(format!(
                            "substance `{}` molar mass {} is not positive and finite",
                            s.id, m.value
                        )));
                    }
                    Some(Quantity::new(m.value, signature))
                }
            };
            let entry = ResolvedSubstance {
                molar_mass,
                reference: s.reference,
            };
            if substances.insert(s.id.clone(), entry).is_some() {
                return Err(invalid(format!("substance `{}` is declared twice", s.id)));
            }
        }
        let mut equivalences = BTreeMap::new();
        for q in &self.equivalences {
            let Some(from) = substances.get(&q.substance) else {
                return Err(invalid(format!(
                    "equivalence from `{}`: no such substance is declared",
                    q.substance
                )));
            };
            let Some(to) = substances.get(&q.reference) else {
                return Err(invalid(format!(
                    "equivalence `{}` -> `{}`: no such reference substance is declared",
                    q.substance, q.reference
                )));
            };
            if !to.reference {
                return Err(invalid(format!(
                    "equivalence `{}` -> `{}`: `{}` is not declared `reference: true`",
                    q.substance, q.reference, q.reference
                )));
            }
            if from.reference || q.substance == q.reference {
                return Err(invalid(format!(
                    "equivalence `{}` -> `{}`: a reference substance is converted from by \
                     inverting another substance's equivalence, never declared as a source",
                    q.substance, q.reference
                )));
            }
            if !(q.factor.is_finite() && q.factor > 0.0) {
                return Err(invalid(format!(
                    "equivalence `{}` -> `{}`: factor {} is not positive and finite",
                    q.substance, q.reference, q.factor
                )));
            }
            let key = (q.substance.clone(), q.reference.clone());
            let resolved = ResolvedEquivalence {
                factor: q.factor,
                basis: q.basis,
            };
            if equivalences.insert(key, resolved).is_some() {
                return Err(invalid(format!(
                    "equivalence `{}` -> `{}` is declared twice",
                    q.substance, q.reference
                )));
            }
        }
        Ok(ResolvedUnitDefinitions {
            document: Some(self.clone()),
            digest: Some(self.digest()?),
            substances,
            equivalences,
        })
    }
}

impl ResolvedUnitDefinitions {
    /// No definitions: every annotation is ignored, as UCUM reads it.
    pub fn none() -> Self {
        Self {
            document: None,
            digest: None,
            substances: BTreeMap::new(),
            equivalences: BTreeMap::new(),
        }
    }

    /// Resolve an optional document; `None` is [`Self::none`].
    pub fn from_optional(document: Option<&UnitDefinitions>) -> Result<Self> {
        document.map_or_else(|| Ok(Self::none()), UnitDefinitions::resolve)
    }

    pub fn is_empty(&self) -> bool {
        self.substances.is_empty()
    }

    pub fn document(&self) -> Option<&UnitDefinitions> {
        self.document.as_ref()
    }

    pub fn digest(&self) -> Option<&str> {
        self.digest.as_deref()
    }

    /// The declared substance ids.
    pub fn substance_ids(&self) -> impl Iterator<Item = &str> {
        self.substances.keys().map(String::as_str)
    }

    /// The union of two sets; a substance or equivalence both declare must be declared alike.
    pub fn merge(&self, other: &Self) -> Result<Self> {
        match (&self.document, &other.document) {
            (None, _) => return Ok(other.clone()),
            (_, None) => return Ok(self.clone()),
            _ => {}
        }
        let (Some(a), Some(b)) = (&self.document, &other.document) else {
            unreachable!("both documents are present")
        };
        if self.digest == other.digest {
            return Ok(self.clone());
        }
        let mut substances: BTreeMap<String, SubstanceDefinition> = BTreeMap::new();
        for s in a.substances.iter().chain(&b.substances) {
            match substances.get(&s.id) {
                None => {
                    substances.insert(s.id.clone(), s.clone());
                }
                Some(prior) => {
                    let mine = &self.substances[&s.id];
                    let theirs = &other.substances[&s.id];
                    let same_mass = match (&mine.molar_mass, &theirs.molar_mass) {
                        (None, None) => true,
                        (Some(x), Some(y)) => x
                            .to(y.unit())
                            .is_ok_and(|x| same_value(x.value(), y.value())),
                        _ => false,
                    };
                    if !same_mass || mine.reference != theirs.reference {
                        return Err(invalid(format!(
                            "substance `{}` is declared differently by the two definitions in \
                             scope (molar mass {} vs {}, reference {} vs {})",
                            s.id,
                            describe_mass(prior),
                            describe_mass(s),
                            mine.reference,
                            theirs.reference
                        )));
                    }
                }
            }
        }
        let mut equivalences: BTreeMap<(String, String), PotencyEquivalence> = BTreeMap::new();
        for q in a.equivalences.iter().chain(&b.equivalences) {
            let key = (q.substance.clone(), q.reference.clone());
            match equivalences.get(&key) {
                None => {
                    equivalences.insert(key, q.clone());
                }
                Some(prior) => {
                    if prior.basis != q.basis || !same_value(prior.factor, q.factor) {
                        return Err(invalid(format!(
                            "equivalence `{}` -> `{}` is declared differently by the two \
                             definitions in scope ({} on a {:?} basis vs {} on a {:?} basis)",
                            q.substance, q.reference, prior.factor, prior.basis, q.factor, q.basis
                        )));
                    }
                }
            }
        }
        UnitDefinitions {
            schema_version: UNIT_DEFINITIONS_SCHEMA.to_string(),
            description: None,
            substances: substances.into_values().collect(),
            equivalences: equivalences.into_values().collect(),
        }
        .resolve()
    }

    /// Read a unit code: its signature with the declared substances it carries.
    ///
    /// A declared annotation must follow a mass or amount-of-substance atom (`umol{creatinine}/L`,
    /// not `umol/L{creatinine}`, which would read as per litre of creatinine), and its exponent is
    /// that atom's, with the sign of its position.
    pub fn read(&self, symbol: &str) -> Result<UnitReading> {
        let base = engine()
            .signature(symbol)
            .map_err(|e| MantraError::Validation(e.to_string()))?;
        let mut substances: BTreeMap<String, i8> = BTreeMap::new();
        let mut states: BTreeMap<String, Option<SubstanceState>> = BTreeMap::new();
        let mut ignored = Vec::new();
        let atoms = annotated_atoms(symbol).map_err(|e| MantraError::Validation(e.to_string()))?;
        for atom in atoms {
            if !self.substances.contains_key(&atom.annotation) {
                ignored.push(atom.annotation);
                continue;
            }
            let (state, exponent) = substance_atom(symbol, &atom.atom, &atom.annotation)?;
            let signed = exponent
                .checked_mul(atom.sign)
                .ok_or_else(|| invalid(format!("unit `{symbol}`: exponent overflow")))?;
            // A substance's mass and its amount are two base dimensions, so a molar mass
            // `g{morphine}/mol{morphine}` keeps its substance and never applies to another.
            let entry = substances
                .entry(substance_key(&atom.annotation, state))
                .or_insert(0);
            *entry = entry
                .checked_add(signed)
                .ok_or_else(|| invalid(format!("unit `{symbol}`: exponent overflow")))?;
        }
        substances.retain(|_, e| *e != 0);
        for key in substances.keys() {
            let (id, state) = split_substance_key(key);
            states
                .entry(id.to_string())
                .and_modify(|s| {
                    if *s != Some(state) {
                        *s = None;
                    }
                })
                .or_insert(Some(state));
        }
        Ok(UnitReading {
            signature: base.with_substances(substances),
            ignored_annotations: ignored,
            states,
        })
    }

    /// The signature of a unit code under these definitions.
    pub fn signature(&self, symbol: &str) -> Result<UnitSignature> {
        Ok(self.read(symbol)?.signature)
    }

    /// The factor `f` with `x [from] = f * x [to]`, and the declared constants it used.
    ///
    /// Units of one kind convert by their scales. Otherwise each side may carry one declared
    /// substance, with the same exponent; the conversion takes at most one equivalence (between a
    /// substance and its reference, either way) and a molar mass on either side of it. Two
    /// non-reference substances never convert into each other.
    pub fn conversion(&self, from: &str, to: &str) -> Result<Conversion> {
        let f = self.read(from)?;
        let t = self.read(to)?;
        if f.signature.is_commensurable(&t.signature) {
            let factor = f
                .signature
                .factor_to(&t.signature)
                .map_err(|e| MantraError::Validation(e.to_string()))?;
            return Ok(Conversion {
                factor,
                basis: ConversionBasis::Ucum,
                steps: Vec::new(),
            });
        }
        let refuse = |why: String| {
            MantraError::Validation(format!(
                "no conversion from `{from}` ({}) to `{to}` ({}): {why}",
                f.signature.kind_label(),
                t.signature.kind_label()
            ))
        };
        let single = |r: &UnitReading, code: &str| -> Result<Option<(String, i8)>> {
            let mut ids = r.states.keys();
            match (ids.next(), ids.next()) {
                (None, _) => Ok(None),
                (Some(id), None) => {
                    let exponent = r
                        .signature
                        .substances()
                        .iter()
                        .find(|(key, _)| split_substance_key(key).0 == id)
                        .map_or(0, |(_, e)| *e);
                    Ok(Some((id.clone(), exponent)))
                }
                _ => Err(refuse(format!(
                    "`{code}` carries more than one substance; a conversion moves one"
                ))),
            }
        };
        let (Some((x, ex)), Some((y, ey))) = (single(&f, from)?, single(&t, to)?) else {
            let declared: Vec<&str> = self.substance_ids().collect();
            return Err(refuse(if declared.is_empty() {
                "the units differ in dimension and no unit definitions are in scope".to_string()
            } else {
                format!(
                    "a conversion neither adds nor removes a substance; write the substance on \
                     both sides (declared: {})",
                    declared.join(", ")
                )
            }));
        };
        if ex != ey {
            return Err(refuse(format!(
                "`{x}` has exponent {ex} but `{y}` has {ey}"
            )));
        }
        let state_of = |r: &UnitReading, id: &str, code: &str| -> Result<SubstanceState> {
            r.states.get(id).copied().flatten().ok_or_else(|| {
                refuse(format!(
                    "`{code}` mixes mass and amount-of-substance atoms of `{id}`"
                ))
            })
        };
        let mut state = state_of(&f, &x, from)?;
        let target_state = state_of(&t, &y, to)?;
        let mut q = Quantity::new(1.0, f.signature.without_substances());
        let mut steps = Vec::new();
        let mut current = x.clone();
        if x != y {
            let (factor, basis, substance, reference, inverse) =
                if let Some(e) = self.equivalences.get(&(x.clone(), y.clone())) {
                    (e.factor, e.basis, x.clone(), y.clone(), false)
                } else if let Some(e) = self.equivalences.get(&(y.clone(), x.clone())) {
                    (1.0 / e.factor, e.basis, y.clone(), x.clone(), true)
                } else {
                    return Err(refuse(format!(
                        "no equivalence is declared between `{x}` and `{y}`; an equivalence is \
                         between a substance and its reference, and two substances never \
                         convert through a shared reference"
                    )));
                };
            q = self.change_state(q, &x, state, basis.state(), ex, &mut steps, &refuse)?;
            state = basis.state();
            q = Quantity::new(q.value() * factor.powi(ex.into()), q.unit().clone());
            steps.push(ConversionStep::Equivalence {
                substance,
                reference,
                factor: if inverse { 1.0 / factor } else { factor },
                basis,
                inverse,
                exponent: ex,
            });
            current = y.clone();
        }
        q = self.change_state(q, &current, state, target_state, ex, &mut steps, &refuse)?;
        let factor = q
            .to(&t.signature.without_substances())
            .map_err(|e| refuse(e.to_string()))?
            .value();
        let has_mass = steps
            .iter()
            .any(|s| matches!(s, ConversionStep::MolarMass { .. }));
        let has_equivalence = steps
            .iter()
            .any(|s| matches!(s, ConversionStep::Equivalence { .. }));
        let basis = match (has_equivalence, has_mass) {
            (true, true) => ConversionBasis::EquivalenceAndMolarMass,
            (true, false) => ConversionBasis::Equivalence,
            (false, true) => ConversionBasis::MolarMass,
            (false, false) => ConversionBasis::Ucum,
        };
        Ok(Conversion {
            factor,
            basis,
            steps,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn change_state(
        &self,
        q: Quantity,
        substance: &str,
        from: SubstanceState,
        to: SubstanceState,
        exponent: i8,
        steps: &mut Vec<ConversionStep>,
        refuse: &dyn Fn(String) -> MantraError,
    ) -> Result<Quantity> {
        if from == to {
            return Ok(q);
        }
        let Some(mass) = self
            .substances
            .get(substance)
            .and_then(|s| s.molar_mass.clone())
        else {
            return Err(refuse(format!(
                "crossing mass and amount of substance needs the molar mass of `{substance}`, \
                 which is not declared"
            )));
        };
        let power = mass.powi(exponent).map_err(|e| refuse(e.to_string()))?;
        let moved = match (from, to) {
            (SubstanceState::Mass, SubstanceState::Amount) => q.div(&power),
            _ => q.mul(&power),
        }
        .map_err(|e| refuse(e.to_string()))?;
        let grams_per_mole = mass
            .to(&engine()
                .signature("g/mol")
                .map_err(|e| refuse(e.to_string()))?)
            .map_err(|e| refuse(e.to_string()))?
            .value();
        steps.push(ConversionStep::MolarMass {
            substance: substance.to_string(),
            from,
            to,
            grams_per_mole,
            exponent,
        });
        Ok(moved)
    }
}

fn describe_mass(s: &SubstanceDefinition) -> String {
    s.molar_mass.as_ref().map_or_else(
        || "none".to_string(),
        |m| format!("{} {}", m.value, m.unit.symbol),
    )
}

/// The state and exponent of the atom a declared annotation follows; refused unless it is a pure
/// mass or a pure amount of substance.
/// The base dimension of a substance in one state: `morphine:mass`, `morphine:amount`. A `:`
/// never occurs in a substance id.
fn substance_key(id: &str, state: SubstanceState) -> String {
    match state {
        SubstanceState::Mass => format!("{id}:mass"),
        SubstanceState::Amount => format!("{id}:amount"),
    }
}

fn split_substance_key(key: &str) -> (&str, SubstanceState) {
    match key.rsplit_once(':') {
        Some((id, "amount")) => (id, SubstanceState::Amount),
        Some((id, _)) => (id, SubstanceState::Mass),
        None => (key, SubstanceState::Mass),
    }
}

fn substance_atom(symbol: &str, atom: &str, id: &str) -> Result<(SubstanceState, i8)> {
    let refuse = |what: String| {
        invalid(format!(
            "unit `{symbol}`: the substance annotation `{{{id}}}` {what}; attach it to the mass or \
             amount atom it describes (`mg{{{id}}}/L`, `umol{{{id}}}/L`)"
        ))
    };
    if atom.is_empty() {
        return Err(refuse("follows no unit".to_string()));
    }
    let dimension = engine()
        .signature(atom)
        .map_err(|e| {
            refuse(format!(
                "follows `{atom}`, which does not parse alone ({e})"
            ))
        })?
        .dimension();
    let mass = engine()
        .signature("g")
        .map_err(|e| invalid(e.to_string()))?
        .dimension();
    let amount = engine()
        .signature("mol")
        .map_err(|e| invalid(e.to_string()))?
        .dimension();
    for (state, unit) in [
        (SubstanceState::Mass, mass),
        (SubstanceState::Amount, amount),
    ] {
        for k in [1i8, 2, 3, -1, -2, -3] {
            if unit
                .checked_powi(k)
                .is_ok_and(|d: UnitDimension| d == dimension)
            {
                return Ok((state, k));
            }
        }
    }
    Err(refuse(format!(
        "follows `{atom}` ({dimension}), which is neither a mass nor an amount of substance"
    )))
}

#[cfg(test)]
#[path = "unit_definitions_tests.rs"]
mod tests;

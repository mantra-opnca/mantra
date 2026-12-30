//! PEtab v2 import (issue #329, slice 3, `docs/exchange.md`): a PEtab v2 problem read into the
//! four artifacts of a QSP calibration (`docs/qsp.md`): a model package, a protocol, a measurement
//! set and a calibration request, with one translation certificate.
//!
//! **How it is read.** The problem's one SBML model goes through the SBML import ([`crate::sbml`])
//! after the problem's own model-side declarations are written into the document: each observable
//! (one per distinct set of observable-placeholder overrides) an assignment rule of a new parameter
//! `petab_obs_<endpoint>`, each condition's state target value an initial assignment of a new
//! constant `petab_<condition>__<state>`, and each parameter-table entry the model does not declare
//! a constant parameter. So every symbol is read as the SBML import reads it. Then:
//!
//! - a constant parameter or compartment a condition targets becomes a covariate the protocol's
//!   conditions set (its model reads `covariate` where they read `fixed`);
//! - a species a condition targets becomes a declared state assignment of the component, applied by
//!   a reset at its period's start;
//! - a period at `-inf` becomes an equilibrated start found by `auto` (Newton, then
//!   pseudo-transient continuation), under the period's condition as the `pre_condition` where its
//!   covariate values differ from the next period's;
//! - each endpoint's likelihood is the PEtab noise distribution's full density as a `custom`
//!   likelihood, its noise formula reading residual parameters and per-record values (numeric
//!   noise-placeholder overrides);
//! - the parameter table gives the held set, each estimated parameter's domain and start, and the
//!   conventional trust region's box over the bounded ones (`rtr`); the objective is
//!   `DeterministicMechanisticLikelihood`, PEtab's `L_ML`.
//!
//! **Refused by name.** PEtab v1 and any other major version; a required extension; several
//! models, or one in a language but SBML; a file given by URL; a mapping-table alias; a later
//! period changing a covariate's value; a state target in a pre-equilibration period; a target
//! value reading a species or `time`; a steady-state measurement (`inf`) where the last period is
//! not at `-inf`; a symbol no table or the model declares.
//!
//! **Lossy, accepted with `allow_lossy`.** Priors (the objective is the likelihood, never the
//! posterior), name and annotation columns, columns PEtab does not define, an optional extension,
//! and an observable with placeholders that no measurement overrides.
//!
//! **Declared by the import.** The protocol's context of use, the equilibration's tolerances, a
//! start for an estimated parameter without a nominal value, and the scale of an unbounded
//! real-valued estimated coordinate.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::path::{Path, PathBuf};

use mantra_data::RecordValue;
use mantra_interop::{TranslationCertificate, TranslationClass, TranslationEntry};
use mantra_qsp::{QspCalibrationRequest, QspMeasurements, QspProtocol};
use roxmltree::{Document, Node};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};

use crate::petab_math::{self, Ast};
use crate::sbml::{import_sbml, SbmlImportRequest};

/// The adapter name a certificate carries.
pub const PETAB_ADAPTER: &str = "mantra.petab-import";

/// The equilibration settings the import declares where the caller gives none: the scaled
/// residual `max |dx/dt| / (|x| + floor)` at most `1e-8` per time unit with a floor of `1e-8`
/// (AMICI's steady-state test, `|dx/dt| <= 1e-16 + 1e-8 |x|`), and at most 100 steps.
pub const DEFAULT_RESIDUAL_TOLERANCE: f64 = 1e-8;
pub const DEFAULT_ABSOLUTE_FLOOR: f64 = 1e-8;
pub const DEFAULT_MAX_ITERATIONS: usize = 100;

const MATHML_NS: &str = "http://www.w3.org/1998/Math/MathML";
const LN_2PI: f64 = 1.837_877_066_409_345_5;
const LN_2: f64 = std::f64::consts::LN_2;

/// What the caller declares that a PEtab problem does not hold.
#[derive(Debug, Clone)]
pub struct PetabImportRequest {
    /// The UCUM unit of the model's time, where the SBML model's own `timeUnits` does not map.
    pub time_unit: Option<String>,
    /// Whether lossy entries are accepted.
    pub allow_lossy: bool,
    /// The equilibration of a `-inf` period: see [`DEFAULT_RESIDUAL_TOLERANCE`].
    pub residual_tolerance: f64,
    pub absolute_floor: f64,
    pub max_iterations: usize,
}

impl Default for PetabImportRequest {
    fn default() -> Self {
        Self {
            time_unit: None,
            allow_lossy: false,
            residual_tolerance: DEFAULT_RESIDUAL_TOLERANCE,
            absolute_floor: DEFAULT_ABSOLUTE_FLOOR,
            max_iterations: DEFAULT_MAX_ITERATIONS,
        }
    }
}

/// An import: the four artifacts, the certificate and what the import declared.
#[derive(Debug, Clone)]
pub struct PetabImport {
    pub package: Value,
    pub protocol: QspProtocol,
    pub measurements: QspMeasurements,
    pub request: QspCalibrationRequest,
    pub certificate: TranslationCertificate,
    /// What the import added that the problem does not hold.
    pub declared: Vec<String>,
    /// The problem's `format_version`, as written.
    pub format_version: String,
}

#[derive(Default)]
struct Ledger {
    entries: Vec<TranslationEntry>,
}

impl Ledger {
    fn add(
        &mut self,
        construct: impl Into<String>,
        class: TranslationClass,
        why: impl Into<String>,
    ) {
        self.entries.push(TranslationEntry {
            construct: construct.into(),
            class,
            explanation: why.into(),
        });
    }
}

// ---------------------------------------------------------------------------------------------
// The problem file and its tables.

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ProblemFile {
    #[allow(dead_code)]
    format_version: serde_norway::Value,
    #[serde(default)]
    id: Option<String>,
    parameter_files: Vec<String>,
    model_files: BTreeMap<String, ModelFile>,
    measurement_files: Vec<String>,
    observable_files: Vec<String>,
    #[serde(default)]
    condition_files: Vec<String>,
    #[serde(default)]
    experiment_files: Vec<String>,
    #[serde(default)]
    mapping_files: Vec<String>,
    #[serde(default)]
    extensions: BTreeMap<String, Extension>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ModelFile {
    location: String,
    language: String,
}

#[derive(Deserialize)]
struct Extension {
    required: bool,
}

/// The problem's `format_version` and its major version.
fn format_version(text: &str) -> Result<String, String> {
    let value: serde_norway::Value =
        serde_norway::from_str(text).map_err(|e| format!("the problem file is not YAML: {e}"))?;
    let version = match value.get("format_version") {
        Some(serde_norway::Value::String(s)) => s.clone(),
        Some(serde_norway::Value::Number(n)) => n.to_string(),
        Some(_) => {
            return Err("the problem's format_version is neither a string nor a number".into())
        }
        None => return Err("the problem file has no format_version".into()),
    };
    let release = version
        .split_once('!')
        .map_or(version.as_str(), |(_, rest)| rest);
    let major = release.split('.').next().unwrap_or("").trim();
    match major {
        "2" => Ok(version),
        "1" => Err(format!(
            "PEtab format_version {version} is version 1, which is not read: only PEtab v2 \
             problems are imported (petab's `petab_upgrade` converts a v1 problem)"
        )),
        _ => Err(format!(
            "PEtab format_version {version} is not read: only version 2"
        )),
    }
}

struct Table {
    name: &'static str,
    rows: Vec<BTreeMap<String, String>>,
}

impl Table {
    fn cell<'a>(row: &'a BTreeMap<String, String>, column: &str) -> &'a str {
        row.get(column).map(String::as_str).unwrap_or("")
    }
}

struct Sources {
    directory: PathBuf,
    files: Vec<(String, Vec<u8>)>,
}

impl Sources {
    fn read(&mut self, name: &str) -> Result<Vec<u8>, String> {
        if name.contains("://") {
            return Err(format!(
                "the file `{name}` is given by URL, which is not fetched: download it and name \
                 the local file"
            ));
        }
        let path = self.directory.join(name);
        let bytes = std::fs::read(&path).map_err(|e| format!("reading {}: {e}", path.display()))?;
        self.files.push((name.to_string(), bytes.clone()));
        Ok(bytes)
    }

    fn hash(&self) -> String {
        let mut hasher = Sha256::new();
        for (name, bytes) in &self.files {
            hasher.update(name.as_bytes());
            hasher.update([0u8]);
            hasher.update((bytes.len() as u64).to_le_bytes());
            hasher.update(bytes);
        }
        format!("sha256:{:x}", hasher.finalize())
    }
}

/// Columns PEtab defines that carry only a label.
const LABEL_COLUMNS: [&str; 3] = ["observableName", "parameterName", "name"];

#[allow(clippy::too_many_arguments)]
fn read_table(
    sources: &mut Sources,
    files: &[String],
    name: &'static str,
    required: &[&str],
    optional: &[&str],
    ledger: &mut Ledger,
) -> Result<Table, String> {
    let mut rows = Vec::new();
    let mut reported = BTreeSet::new();
    for file in files {
        let bytes = sources.read(file)?;
        let mut reader = csv::ReaderBuilder::new()
            .delimiter(b'\t')
            .has_headers(true)
            .flexible(false)
            .from_reader(bytes.as_slice());
        let headers: Vec<String> = reader
            .headers()
            .map_err(|e| format!("the {name} table {file}: {e}"))?
            .iter()
            .map(|h| h.trim().to_string())
            .collect();
        for column in required {
            if !headers.iter().any(|h| h == column) {
                return Err(format!(
                    "the {name} table {file} has no `{column}` column, which PEtab v2 requires"
                ));
            }
        }
        for header in &headers {
            if required.contains(&header.as_str()) || reported.contains(header) {
                continue;
            }
            if LABEL_COLUMNS.contains(&header.as_str()) {
                reported.insert(header.clone());
                ledger.add(
                    format!("{name} table column `{header}`"),
                    TranslationClass::Lossy,
                    "a label only; it is not carried",
                );
            } else if !optional.contains(&header.as_str()) {
                reported.insert(header.clone());
                ledger.add(
                    format!("{name} table column `{header}`"),
                    TranslationClass::Lossy,
                    "a column PEtab v2 does not define; it is not read",
                );
            }
        }
        for record in reader.records() {
            let record = record.map_err(|e| format!("the {name} table {file}: {e}"))?;
            let row: BTreeMap<String, String> = headers
                .iter()
                .cloned()
                .zip(record.iter().map(|c| c.trim().to_string()))
                .collect();
            if row.values().all(String::is_empty) {
                continue;
            }
            rows.push(row);
        }
    }
    Ok(Table { name, rows })
}

/// A PEtab number: decimal, or `inf`/`-inf` where `infinite` allows it.
fn number(text: &str, what: &str, infinite: bool) -> Result<f64, String> {
    let value = match text {
        "inf" => f64::INFINITY,
        "-inf" => f64::NEG_INFINITY,
        _ => text
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite())
            .ok_or_else(|| format!("{what}: `{text}` is not a finite number"))?,
    };
    if value.is_infinite() && !infinite {
        return Err(format!("{what}: `{text}` must be finite"));
    }
    Ok(value)
}

fn petab_id(text: &str, what: &str) -> Result<String, String> {
    let mut chars = text.chars();
    let valid = chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_');
    if valid {
        Ok(text.to_string())
    } else {
        Err(format!("{what}: `{text}` is not a PEtab identifier"))
    }
}

// ---------------------------------------------------------------------------------------------
// The parameter table.

#[derive(Debug, Clone)]
struct Parameter {
    lower: f64,
    upper: f64,
    nominal: Option<f64>,
    estimate: bool,
}

fn parameters(table: &Table, ledger: &mut Ledger) -> Result<BTreeMap<String, Parameter>, String> {
    let mut out = BTreeMap::new();
    let mut priors = Vec::new();
    for row in &table.rows {
        let id = petab_id(Table::cell(row, "parameterId"), "parameter table")?;
        let what = format!("parameter {id}");
        let estimate = match Table::cell(row, "estimate") {
            "true" => true,
            "false" => false,
            other => {
                return Err(format!(
                    "{what}: estimate `{other}` is neither `true` nor `false`"
                ))
            }
        };
        let bound = |column: &str, default: f64| -> Result<f64, String> {
            match Table::cell(row, column) {
                "" if !estimate => Ok(default),
                "" => Err(format!("{what} is estimated and has no {column}")),
                text => number(text, &format!("{what}'s {column}"), true),
            }
        };
        let lower = bound("lowerBound", f64::NEG_INFINITY)?;
        let upper = bound("upperBound", f64::INFINITY)?;
        // The bounds of a parameter the problem holds bound nothing.
        if estimate && lower >= upper {
            return Err(format!(
                "{what}: lowerBound {lower} is not below upperBound {upper}"
            ));
        }
        let nominal = match Table::cell(row, "nominalValue") {
            "" if estimate => None,
            "" => return Err(format!("{what} is not estimated and has no nominalValue")),
            text => Some(number(text, &format!("{what}'s nominalValue"), false)?),
        };
        let prior = Table::cell(row, "priorDistribution");
        if !prior.is_empty() && estimate {
            priors.push(format!("{id} ({prior})"));
        }
        if out
            .insert(
                id.clone(),
                Parameter {
                    lower,
                    upper,
                    nominal,
                    estimate,
                },
            )
            .is_some()
        {
            return Err(format!("{what} is listed twice in the parameter table"));
        }
    }
    if !priors.is_empty() {
        ledger.add(
            "parameter table priors",
            TranslationClass::Lossy,
            format!(
                "priors on {}: the objective is PEtab's L_ML, the likelihood; no prior enters it",
                priors.join(", ")
            ),
        );
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// Observables and measurements.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Distribution {
    Normal,
    LogNormal,
    Laplace,
    LogLaplace,
}

impl Distribution {
    fn parse(text: &str, what: &str) -> Result<Self, String> {
        Ok(match text {
            "" | "normal" => Self::Normal,
            "log-normal" => Self::LogNormal,
            "laplace" => Self::Laplace,
            "log-laplace" => Self::LogLaplace,
            other => {
                return Err(format!(
                    "{what}: noiseDistribution `{other}` is not one of PEtab v2's normal, \
                     log-normal, laplace, log-laplace"
                ))
            }
        })
    }

    fn name(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::LogNormal => "log-normal",
            Self::Laplace => "laplace",
            Self::LogLaplace => "log-laplace",
        }
    }

    fn on_log_scale(self) -> bool {
        matches!(self, Self::LogNormal | Self::LogLaplace)
    }
}

struct Observable {
    id: String,
    formula: Ast,
    noise: Ast,
    distribution: Distribution,
    observable_placeholders: Vec<String>,
    noise_placeholders: Vec<String>,
}

fn id_list(text: &str, what: &str) -> Result<Vec<String>, String> {
    if text.is_empty() {
        return Ok(Vec::new());
    }
    text.split(';')
        .map(|part| petab_id(part.trim(), what))
        .collect()
}

fn observables(table: &Table) -> Result<Vec<Observable>, String> {
    let mut out: Vec<Observable> = Vec::new();
    for row in &table.rows {
        let id = petab_id(Table::cell(row, "observableId"), "observable table")?;
        let what = format!("observable {id}");
        if out.iter().any(|o| o.id == id) {
            return Err(format!("{what} is listed twice"));
        }
        let formula = petab_math::parse(Table::cell(row, "observableFormula"))
            .map_err(|e| format!("{what}'s observableFormula: {e}"))?;
        let noise = petab_math::parse(Table::cell(row, "noiseFormula"))
            .map_err(|e| format!("{what}'s noiseFormula: {e}"))?;
        out.push(Observable {
            distribution: Distribution::parse(Table::cell(row, "noiseDistribution"), &what)?,
            observable_placeholders: id_list(
                Table::cell(row, "observablePlaceholders"),
                &format!("{what}'s observablePlaceholders"),
            )?,
            noise_placeholders: id_list(
                Table::cell(row, "noisePlaceholders"),
                &format!("{what}'s noisePlaceholders"),
            )?,
            id,
            formula,
            noise,
        });
    }
    let ids: BTreeSet<&str> = out.iter().map(|o| o.id.as_str()).collect();
    for observable in &out {
        for symbol in observable.formula.symbol_set() {
            if ids.contains(symbol.as_str()) {
                return Err(format!(
                    "observable {}'s formula reads the observable {symbol}, which PEtab v2 \
                     forbids",
                    observable.id
                ));
            }
        }
        for symbol in observable.noise.symbol_set() {
            if ids.contains(symbol.as_str()) && symbol != observable.id {
                return Err(format!(
                    "observable {}'s noise formula reads another observable, {symbol}",
                    observable.id
                ));
            }
        }
    }
    Ok(out)
}

/// A measurement-specific placeholder value.
#[derive(Debug, Clone, PartialEq)]
enum Override {
    Number(f64),
    Parameter(String),
}

impl Override {
    fn key(&self) -> String {
        match self {
            Self::Number(v) => format!("n:{v:?}"),
            Self::Parameter(p) => format!("p:{p}"),
        }
    }

    fn ast(&self) -> Ast {
        match self {
            Self::Number(v) => Ast::Number(*v),
            Self::Parameter(p) => Ast::Symbol(p.clone()),
        }
    }
}

struct Measurement {
    observable: usize,
    experiment: Option<String>,
    value: f64,
    time: f64,
    observable_overrides: Vec<Override>,
    noise_overrides: Vec<Override>,
}

fn overrides(
    text: &str,
    expected: usize,
    what: &str,
    parameters: &BTreeMap<String, Parameter>,
) -> Result<Vec<Override>, String> {
    let parts: Vec<&str> = if text.is_empty() {
        Vec::new()
    } else {
        text.split(';').map(str::trim).collect()
    };
    if parts.len() != expected {
        return Err(format!(
            "{what}: {} value(s) for {expected} placeholder(s)",
            parts.len()
        ));
    }
    parts
        .into_iter()
        .map(|part| match number(part, what, true) {
            Ok(v) => Ok(Override::Number(v)),
            Err(_) if parameters.contains_key(part) => Ok(Override::Parameter(part.to_string())),
            Err(_) => Err(format!(
                "{what}: `{part}` is neither a number nor a parameter of the parameter table"
            )),
        })
        .collect()
}

fn measurements(
    table: &Table,
    observables: &[Observable],
    parameters: &BTreeMap<String, Parameter>,
    model_id: &str,
) -> Result<Vec<Measurement>, String> {
    let mut out = Vec::new();
    for (index, row) in table.rows.iter().enumerate() {
        let what = format!("measurement row {}", index + 1);
        let observable_id = Table::cell(row, "observableId");
        let observable = observables
            .iter()
            .position(|o| o.id == observable_id)
            .ok_or_else(|| format!("{what}: the observable `{observable_id}` is not declared"))?;
        let o = &observables[observable];
        match Table::cell(row, "modelId") {
            "" => {}
            id if id == model_id => {}
            other => {
                return Err(format!(
                    "{what}: modelId `{other}` is not the problem's model"
                ))
            }
        }
        let experiment = match Table::cell(row, "experimentId") {
            "" => None,
            id => Some(petab_id(id, &what)?),
        };
        let time = match Table::cell(row, "time") {
            "inf" => f64::INFINITY,
            text => number(text, &format!("{what}'s time"), false)?,
        };
        let value = number(
            Table::cell(row, "measurement"),
            &format!("{what}'s measurement"),
            false,
        )?;
        if o.distribution.on_log_scale() && value <= 0.0 {
            return Err(format!(
                "{what}: the measurement {value} of {observable_id} is not positive, which its \
                 {} noise requires",
                o.distribution.name()
            ));
        }
        out.push(Measurement {
            observable,
            experiment,
            value,
            time,
            observable_overrides: overrides(
                Table::cell(row, "observableParameters"),
                o.observable_placeholders.len(),
                &format!("{what}'s observableParameters"),
                parameters,
            )?,
            noise_overrides: overrides(
                Table::cell(row, "noiseParameters"),
                o.noise_placeholders.len(),
                &format!("{what}'s noiseParameters"),
                parameters,
            )?,
        });
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// Conditions and experiments.

/// A condition's changes, by target, in file order.
type Changes = Vec<(String, Ast)>;

fn conditions(table: Option<&Table>) -> Result<BTreeMap<String, Changes>, String> {
    let mut out: BTreeMap<String, Changes> = BTreeMap::new();
    let Some(table) = table else {
        return Ok(out);
    };
    for row in &table.rows {
        let id = petab_id(Table::cell(row, "conditionId"), "condition table")?;
        let target = petab_id(
            Table::cell(row, "targetId"),
            &format!("condition {id}'s targetId"),
        )?;
        let value = petab_math::parse(Table::cell(row, "targetValue"))
            .map_err(|e| format!("condition {id}'s value for {target}: {e}"))?;
        let changes = out.entry(id.clone()).or_default();
        if changes.iter().any(|(t, _)| *t == target) {
            return Err(format!("condition {id} sets {target} twice"));
        }
        changes.push((target, value));
    }
    Ok(out)
}

/// One period of an experiment: its start and the conditions applied there.
#[derive(Debug, Clone)]
struct Period {
    start: f64,
    conditions: Vec<String>,
}

fn experiments(
    table: Option<&Table>,
    conditions: &BTreeMap<String, Changes>,
) -> Result<BTreeMap<String, Vec<Period>>, String> {
    let mut out: BTreeMap<String, Vec<Period>> = BTreeMap::new();
    let Some(table) = table else {
        return Ok(out);
    };
    for row in &table.rows {
        let id = petab_id(Table::cell(row, "experimentId"), "experiment table")?;
        let what = format!("experiment {id}");
        let start = number(Table::cell(row, "time"), &format!("{what}'s time"), true)?;
        if start == f64::INFINITY {
            return Err(format!("{what}: a period cannot start at inf"));
        }
        let condition = Table::cell(row, "conditionId");
        if !condition.is_empty() && !conditions.contains_key(condition) {
            return Err(format!(
                "{what}: the condition `{condition}` is not declared"
            ));
        }
        let periods = out.entry(id).or_default();
        match periods.iter_mut().find(|p| p.start == start) {
            Some(period) => {
                if !condition.is_empty() {
                    period.conditions.push(condition.to_string());
                }
            }
            None => periods.push(Period {
                start,
                conditions: if condition.is_empty() {
                    Vec::new()
                } else {
                    vec![condition.to_string()]
                },
            }),
        }
    }
    for (id, periods) in out.iter_mut() {
        periods.sort_by(|a, b| a.start.total_cmp(&b.start));
        for period in periods.iter_mut() {
            period.conditions.sort();
            period.conditions.dedup();
            let mut targets = BTreeSet::new();
            for condition in &period.conditions {
                for (target, _) in &conditions[condition] {
                    if !targets.insert(target.clone()) {
                        return Err(format!(
                            "experiment {id}: two conditions applied at {} both set {target}, \
                             which PEtab v2 forbids",
                            period.start
                        ));
                    }
                }
            }
        }
    }
    Ok(out)
}

/// The id of a period's combined conditions.
fn combined_id(conditions: &[String]) -> String {
    if conditions.is_empty() {
        "petab_model_values".into()
    } else {
        conditions.join("__")
    }
}

// ---------------------------------------------------------------------------------------------
// The SBML document: what it declares and where the import writes into it.

struct Species {
    compartment: String,
    concentration: bool,
}

struct SbmlFacts {
    species: BTreeMap<String, Species>,
    /// Constant parameters and compartments, with their declared value or size.
    constants: BTreeMap<String, Option<f64>>,
    /// Parameters, species and compartments a rule sets: algebraic entities.
    rule_targets: BTreeSet<String>,
    /// The variables of rate rules: states (a compartment among them changes size).
    rate_rules: BTreeSet<String>,
    compartments: BTreeSet<String>,
    /// Each parameter element's place in the document.
    parameter_elements: BTreeMap<String, Range<usize>>,
    /// Every id the document declares.
    ids: BTreeSet<String>,
    /// Every name the document's math reads.
    math_symbols: BTreeSet<String>,
    initial_assignments: BTreeMap<String, Range<usize>>,
    /// What each initial assignment's math reads, and each assignment rule's.
    initial_reads: BTreeMap<String, BTreeSet<String>>,
    rule_reads: BTreeMap<String, BTreeSet<String>>,
    lists: BTreeMap<&'static str, Range<usize>>,
    events: Vec<ModelEvent>,
    first_model_child: usize,
}

/// An event of the model, as far as what a period does at its instant bears on it.
struct ModelEvent {
    id: String,
    /// From the start of its element to its first child.
    head: Range<usize>,
    priority: bool,
    /// Whether its trigger reads the time, and the number it turns true at where it is a comparison
    /// of the time with one.
    timed: bool,
    instant: Option<f64>,
    /// Whether its values are read where it is triggered.
    at_trigger: bool,
    /// What is read where it is triggered whatever it declares, its trigger and delay.
    trigger_reads: BTreeSet<String>,
    delayed: bool,
    value_reads: BTreeSet<String>,
    targets: BTreeSet<String>,
}

/// Stands among what a rule reads for the time, which no id of a document can.
const TIME: &str = "<time>";

fn sbml_facts(text: &str) -> Result<SbmlFacts, String> {
    let document =
        Document::parse(text).map_err(|e| format!("the SBML model does not parse: {e}"))?;
    let model = document
        .root_element()
        .children()
        .find(|n| n.is_element() && n.tag_name().name() == "model")
        .ok_or_else(|| "the SBML document has no <model>".to_string())?;
    if text[model.range()].starts_with("<sbml:") || text[model.range()].contains("</sbml:") {
        return Err("a namespace-prefixed SBML document is not edited by the PEtab import".into());
    }
    let elements = |node: Node<'_, '_>, list: &str, item: &str| -> Vec<(String, Range<usize>)> {
        node.children()
            .filter(|n| n.is_element() && n.tag_name().name() == list)
            .flat_map(|l| {
                l.children()
                    .filter(|n| n.is_element() && n.tag_name().name() == item)
                    .map(|n| {
                        (
                            n.attribute("id")
                                .or(n.attribute("variable"))
                                .or(n.attribute("symbol"))
                                .unwrap_or("")
                                .to_string(),
                            n.range(),
                        )
                    })
                    .collect::<Vec<_>>()
            })
            .collect()
    };
    let item = |list: &str, name: &str| -> Vec<Node<'_, '_>> {
        model
            .children()
            .filter(|n| n.is_element() && n.tag_name().name() == list)
            .flat_map(|l| {
                l.children()
                    .filter(|n| n.is_element() && n.tag_name().name() == name)
            })
            .collect()
    };
    let value = |node: Node<'_, '_>, attribute: &str| -> Option<f64> {
        node.attribute(attribute)
            .and_then(|v| v.trim().parse().ok())
    };
    let mut species = BTreeMap::new();
    for node in item("listOfSpecies", "species") {
        let id = node.attribute("id").unwrap_or("").to_string();
        species.insert(
            id,
            Species {
                compartment: node.attribute("compartment").unwrap_or("").to_string(),
                concentration: !matches!(
                    node.attribute("hasOnlySubstanceUnits"),
                    Some("true" | "1")
                ),
            },
        );
    }
    let mut rule_targets = BTreeSet::new();
    let mut rate_rules = BTreeSet::new();
    for kind in ["assignmentRule", "rateRule", "algebraicRule"] {
        for (target, _) in elements(model, "listOfRules", kind) {
            if kind == "rateRule" {
                rate_rules.insert(target.clone());
            }
            rule_targets.insert(target);
        }
    }
    // A symbol declared `constant="false"` is a constant all the same where no rule sets it; an
    // algebraic rule names none, so beside one only a declared constant is.
    let algebraic = !item("listOfRules", "algebraicRule").is_empty();
    let is_constant = |node: Node<'_, '_>| {
        let id = node.attribute("id").unwrap_or("");
        !rule_targets.contains(id)
            && !(algebraic && matches!(node.attribute("constant"), Some("false" | "0")))
    };
    let mut constants = BTreeMap::new();
    let mut parameter_elements = BTreeMap::new();
    for node in item("listOfParameters", "parameter") {
        parameter_elements.insert(node.attribute("id").unwrap_or("").to_string(), node.range());
        if is_constant(node) {
            constants.insert(
                node.attribute("id").unwrap_or("").to_string(),
                value(node, "value"),
            );
        }
    }
    let mut compartments = BTreeSet::new();
    for node in item("listOfCompartments", "compartment") {
        compartments.insert(node.attribute("id").unwrap_or("").to_string());
        if is_constant(node) {
            constants.insert(
                node.attribute("id").unwrap_or("").to_string(),
                value(node, "size"),
            );
        }
    }
    let ids: BTreeSet<String> = document
        .descendants()
        .filter_map(|n| n.attribute("id").map(str::to_string))
        .collect();
    let math_symbols: BTreeSet<String> = document
        .descendants()
        .filter(|n| n.is_element() && n.tag_name().name() == "ci")
        .filter_map(|n| n.text().map(|t| t.trim().to_string()))
        .collect();
    let is_time = |n: &Node<'_, '_>| {
        n.tag_name().name() == "csymbol"
            && n.attribute("definitionURL")
                .is_some_and(|url| url.ends_with("/time"))
    };
    let reads = |node: Node<'_, '_>| -> BTreeSet<String> {
        node.descendants()
            .filter(|n| n.is_element())
            .filter_map(|n| match n.tag_name().name() {
                "ci" => n.text().map(|t| t.trim().to_string()),
                _ => is_time(&n).then(|| TIME.to_string()),
            })
            .collect()
    };
    let reads_of = |list: &str, name: &str, key: &str| -> BTreeMap<String, BTreeSet<String>> {
        item(list, name)
            .into_iter()
            .map(|n| (n.attribute(key).unwrap_or("").to_string(), reads(n)))
            .collect()
    };
    let initial_reads = reads_of("listOfInitialAssignments", "initialAssignment", "symbol");
    let rule_reads = reads_of("listOfRules", "assignmentRule", "variable");
    let initial_assignments = elements(model, "listOfInitialAssignments", "initialAssignment")
        .into_iter()
        .collect();
    let mut lists = BTreeMap::new();
    for list in [
        "listOfParameters",
        "listOfRules",
        "listOfInitialAssignments",
        "listOfEvents",
    ] {
        if let Some(node) = model
            .children()
            .find(|n| n.is_element() && n.tag_name().name() == list)
        {
            lists.insert(list, node.range());
        }
    }
    let events = item("listOfEvents", "event")
        .into_iter()
        .filter_map(|event| {
            let first = event.children().find(|n| n.is_element())?.range().start;
            let part = |name: &str| {
                event
                    .children()
                    .find(|n| n.is_element() && n.tag_name().name() == name)
            };
            let part_reads = |name: &str| part(name).map(reads).unwrap_or_default();
            // `time >= number` or `time > number`, alone.
            let comparison: Vec<Node<'_, '_>> = part("trigger")
                .and_then(|n| n.descendants().find(|n| n.tag_name().name() == "apply"))
                .map(|n| n.children().filter(Node::is_element).collect())
                .unwrap_or_default();
            let instant = match comparison.as_slice() {
                [op, time, number]
                    if matches!(op.tag_name().name(), "geq" | "gt")
                        && is_time(time)
                        && number.tag_name().name() == "cn"
                        && number.children().count() == 1 =>
                {
                    number.text().and_then(|t| t.trim().parse().ok())
                }
                _ => None,
            };
            Some(ModelEvent {
                id: event.attribute("id").unwrap_or("").to_string(),
                head: event.range().start..first,
                priority: part("priority").is_some(),
                timed: false,
                instant,
                at_trigger: !matches!(
                    event.attribute("useValuesFromTriggerTime"),
                    Some("false" | "0")
                ),
                trigger_reads: &part_reads("trigger") | &part_reads("delay"),
                delayed: part("delay").is_some(),
                value_reads: part_reads("listOfEventAssignments"),
                targets: event
                    .descendants()
                    .filter_map(|n| n.attribute("variable").map(str::to_string))
                    .collect(),
            })
        })
        .collect();
    let first_model_child = model
        .children()
        .find(|n| n.is_element())
        .map(|n| n.range().start)
        .ok_or_else(|| "the SBML model is empty".to_string())?;
    let mut facts = SbmlFacts {
        species,
        constants,
        rule_targets,
        rate_rules,
        compartments,
        parameter_elements,
        ids,
        math_symbols,
        initial_assignments,
        initial_reads,
        rule_reads,
        lists,
        events,
        first_model_child,
    };
    let time = BTreeSet::from([TIME.to_string()]);
    let timed: Vec<bool> = facts
        .events
        .iter()
        .map(|event| facts.reached(&event.trigger_reads, &time).is_some())
        .collect();
    for (event, timed) in facts.events.iter_mut().zip(timed) {
        event.timed = timed;
        // A concentration is read, and given, in the size of its compartment.
        for id in event.value_reads.clone().iter().chain(&event.targets) {
            if let Some(species) = facts.species.get(id).filter(|s| s.concentration) {
                event.value_reads.insert(species.compartment.clone());
            }
        }
    }
    Ok(facts)
}

impl SbmlFacts {
    /// A symbol of `changed` that `symbols` read, themselves or through the model's rules and
    /// initial assignments.
    fn reached(&self, symbols: &BTreeSet<String>, changed: &BTreeSet<String>) -> Option<String> {
        let mut seen: BTreeSet<&String> = symbols.iter().collect();
        let mut pending: Vec<&String> = symbols.iter().collect();
        while let Some(symbol) = pending.pop() {
            if changed.contains(symbol) {
                return Some(symbol.clone());
            }
            for map in [&self.initial_reads, &self.rule_reads] {
                for read in map.get(symbol).into_iter().flatten() {
                    if seen.insert(read) {
                        pending.push(read);
                    }
                }
            }
        }
        None
    }

    /// The constant an initial assignment computes from a symbol of `changed`, with that symbol.
    fn initially_reading(&self, changed: &BTreeSet<String>) -> Option<(String, String)> {
        self.initial_reads
            .iter()
            .filter(|(id, _)| !self.species.contains_key(*id) && !self.rate_rules.contains(*id))
            .find_map(|(id, reads)| Some((id.clone(), self.reached(reads, changed)?)))
    }
}

/// Writes the problem's declarations into the document: new elements at the end of each list (a
/// list the document lacks is added before the model's first element), removed initial
/// assignments taken out.
fn edited_sbml(
    text: &str,
    facts: &SbmlFacts,
    additions: &BTreeMap<&'static str, String>,
    removed: &[Range<usize>],
) -> String {
    let mut edits: Vec<(Range<usize>, String)> =
        removed.iter().map(|r| (r.clone(), String::new())).collect();
    let mut prepend = String::new();
    for (list, xml) in additions {
        if xml.is_empty() {
            continue;
        }
        match facts.lists.get(list) {
            Some(range) if text[range.clone()].trim_end().ends_with("/>") => {
                edits.push((range.clone(), format!("<{list}>{xml}</{list}>")));
            }
            Some(range) => {
                let close = text[range.clone()]
                    .rfind("</")
                    .map(|i| range.start + i)
                    .unwrap_or(range.end);
                edits.push((close..close, xml.clone()));
            }
            None => prepend.push_str(&format!("<{list}>{xml}</{list}>")),
        }
    }
    if !prepend.is_empty() {
        edits.push((facts.first_model_child..facts.first_model_child, prepend));
    }
    edits.sort_by_key(|e| std::cmp::Reverse(e.0.start));
    let mut out = text.to_string();
    for (range, replacement) in edits {
        out.replace_range(range, &replacement);
    }
    out
}

/// The later periods written into the model as SBML events (issue #479).
struct PeriodEvents {
    /// The document with the events and what they need.
    text: String,
    /// The parameter-table entries the events read that the model does not declare.
    reads: BTreeSet<String>,
}

/// Writes a period that a protocol cannot state (one that changes a parameter after the start, or
/// gives a value that reads the state) as an SBML event of its experiment, and takes it out of
/// `experiments`; `None` where there is none. In a model with events every later period is one, so
/// that no reset stands beside a trigger.
///
/// Where several experiments share the model, an event's trigger reads a covariate that is 1 in its
/// own experiment alone. A parameter an event changes starts at `petab_first_<id>` where a condition
/// sets its first value.
///
/// A period differs from an event of SBML in two ways (PEtab v2, "Reinitialization semantics"). It is
/// applied before any event of the model at its instant, so its event takes the largest priority. And
/// a period that changes a compartment's size keeps the concentration of every species given as one,
/// where an event keeps the amount, so its event gives each of them its value again in the new size.
/// What an event of the model due at that instant reads where it is triggered would be the state
/// before the period: see [`after_the_period`].
fn periods_as_events(
    text: &str,
    facts: &SbmlFacts,
    parameters: &BTreeMap<String, Parameter>,
    conditions: &mut BTreeMap<String, Changes>,
    experiments: &mut BTreeMap<String, Vec<Period>>,
    used: &BTreeSet<String>,
) -> Result<Option<PeriodEvents>, String> {
    let states: BTreeSet<String> = facts
        .species
        .keys()
        .chain(&facts.rate_rules)
        .cloned()
        .collect();
    let changes_of = |period: &Period| -> Vec<(String, Ast)> {
        period
            .conditions
            .iter()
            .flat_map(|condition| conditions[condition].iter().cloned())
            .collect()
    };
    // Which periods a protocol cannot state.
    let mut unstated: BTreeSet<(String, usize)> = BTreeSet::new();
    let mut later: BTreeSet<(String, usize)> = BTreeSet::new();
    for (experiment, periods) in experiments.iter().filter(|(id, _)| used.contains(*id)) {
        let mut in_force: BTreeMap<String, Ast> = BTreeMap::new();
        let first = usize::from(periods.first().is_some_and(|p| p.start.is_infinite()));
        for (index, period) in periods.iter().enumerate() {
            if index > first {
                later.insert((experiment.clone(), index));
            }
            for (target, value) in changes_of(period) {
                let reads_state = facts.reached(&value.symbol_set(), &states).is_some();
                let moves = !states.contains(&target)
                    && index > first
                    && *in_force.get(&target).unwrap_or(&Ast::Number(
                        facts
                            .constants
                            .get(&target)
                            .copied()
                            .flatten()
                            .unwrap_or(f64::NAN),
                    )) != value;
                if period.start.is_finite() && (reads_state || moves) {
                    unstated.insert((experiment.clone(), index));
                }
                in_force.insert(target, value);
            }
        }
    }
    if unstated.is_empty() && !facts.lists.contains_key("listOfEvents") {
        return Ok(None);
    }
    if let Some((id, _)) = experiments
        .iter()
        .find(|(id, periods)| used.contains(*id) && periods[0].start.is_infinite())
    {
        return Err(match unstated.iter().next() {
            Some((other, index)) => format!(
                "experiment {other}'s period at {} changes a parameter or reads the state, which \
                 makes it an event of the model, and experiment {id} starts from an \
                 equilibration: an event beside an equilibration is not read",
                experiments[other][*index].start
            ),
            None => format!(
                "the model has events and experiment {id} starts from an equilibration: an event \
                 beside an equilibration is not read"
            ),
        });
    }
    unstated.extend(later);
    if unstated.is_empty() {
        return Ok(None);
    }

    let mut given: BTreeSet<String> = BTreeSet::new();
    let mut starts: Vec<f64> = Vec::new();
    for (experiment, index) in &unstated {
        let period = &experiments[experiment][*index];
        given.extend(changes_of(period).into_iter().map(|(target, _)| target));
        starts.push(period.start);
    }

    let mut additions: BTreeMap<&'static str, String> = BTreeMap::new();
    let mut parameters_xml = String::new();
    let mut events_xml = String::new();
    let mut reads = BTreeSet::new();
    let mut moved: BTreeSet<String> = BTreeSet::new();
    let mut gated: BTreeSet<String> = BTreeSet::new();
    let claim = |id: &str| match facts.ids.contains(id) || parameters.contains_key(id) {
        true => Err(format!(
            "the import's id `{id}` is already used in the model; rename the model's"
        )),
        false => Ok(()),
    };
    let gate_of = |experiment: &str| format!("petab_in_{experiment}");
    for (experiment, index) in &unstated {
        let period = &experiments[experiment][*index];
        let what = format!("experiment {experiment}'s period at {}", period.start);
        let mut assignments = String::new();
        let mut changes = changes_of(period);
        // The sizes the period changes, and the concentrations it keeps by saying nothing of them.
        let resized: BTreeMap<String, Ast> = changes
            .iter()
            .filter(|(target, _)| facts.compartments.contains(target))
            .cloned()
            .collect();
        for (id, species) in &facts.species {
            if species.concentration
                && resized.contains_key(&species.compartment)
                && !(facts.rule_targets.contains(id) && !facts.rate_rules.contains(id))
                && changes.iter().all(|(target, _)| target != id)
            {
                changes.push((id.clone(), Ast::Symbol(id.clone())));
            }
        }
        for (target, value) in changes {
            if parameters.contains_key(&target) {
                return Err(format!(
                    "{what} sets {target}, which is listed in the parameter table: PEtab v2 \
                     forbids it"
                ));
            }
            if !states.contains(&target) {
                if !facts.constants.contains_key(&target) {
                    return Err(format!(
                        "{what} sets {target}, which is neither a species nor a constant parameter \
                         or compartment of the model"
                    ));
                }
                moved.insert(target.clone());
            }
            for symbol in value.symbol_set() {
                if symbol == "time" {
                    return Err(format!(
                        "{what} gives {target} a value that reads `time`, which is not read in a \
                         target value"
                    ));
                }
                if !facts.ids.contains(&symbol) {
                    if !parameters.contains_key(&symbol) {
                        return Err(format!(
                            "{what} gives {target} a value that reads `{symbol}`, which neither \
                             the model nor the parameter table declares"
                        ));
                    }
                    reads.insert(symbol);
                }
            }
            let mathml = |value: &Ast| {
                petab_math::mathml(value).map_err(|e| format!("{what}, the value of {target}: {e}"))
            };
            let mut math = mathml(&value)?;
            // An event reads a concentration it gives in the size before it.
            if let Some(species) = facts.species.get(&target).filter(|s| s.concentration) {
                if let Some(size) = resized.get(&species.compartment) {
                    math = format!(
                        "<apply><divide/><apply><times/>{math}{}</apply><ci>{}</ci></apply>",
                        mathml(size)?,
                        species.compartment
                    );
                }
            }
            assignments.push_str(&format!(
                "<eventAssignment variable=\"{target}\">{}</eventAssignment>",
                math_element(&math)
            ));
        }
        if assignments.is_empty() {
            continue;
        }
        let mut trigger = format!(
            "<apply><geq/><csymbol encoding=\"text\" \
             definitionURL=\"http://www.sbml.org/sbml/symbols/time\">time</csymbol>\
             <cn>{:?}</cn></apply>",
            period.start
        );
        if used.len() > 1 {
            let gate = gate_of(experiment);
            trigger = format!(
                "<apply><and/>{trigger}<apply><geq/><ci>{gate}</ci><cn>0.5</cn></apply></apply>"
            );
            gated.insert(experiment.clone());
        }
        let id = format!("petab_{experiment}_period_{}", index + 1);
        claim(&id)?;
        // At the start of its experiment it is given there; later it waits for its time.
        events_xml.push_str(&format!(
            "<event id=\"{id}\" useValuesFromTriggerTime=\"false\">\
             <trigger initialValue=\"{}\" persistent=\"true\">{}</trigger>\
             <priority>{}</priority><listOfEventAssignments>{assignments}</listOfEventAssignments></event>",
            *index > 0,
            math_element(&trigger),
            math_element(&format!("<cn>{:?}</cn>", f64::MAX)),
        ));
    }
    // Where no event of the model declares a priority, a common one leaves their order among
    // themselves as open as it was. Where some do, the others' order is SBML's to leave open, and
    // one due with a period is refused by the solve.
    let mut text = text.to_string();
    let zero = if facts.events.iter().all(|event| !event.priority) {
        format!("<priority>{}</priority>", math_element("<cn>0</cn>"))
    } else {
        String::new()
    };
    for (index, event) in facts.events.iter().enumerate().rev() {
        let mut head = text[event.head.clone()].to_string();
        if after_the_period(facts, index, &given, &starts)? {
            head = head
                .replace("useValuesFromTriggerTime=\"true\"", "")
                .replacen("<event", "<event useValuesFromTriggerTime=\"false\"", 1);
        }
        text.replace_range(event.head.clone(), &(head + &zero));
    }
    let facts = &sbml_facts(&text)?;

    // What is left for the protocol to state: the periods and the conditions they name.
    for (experiment, periods) in experiments.iter_mut() {
        let mut index = 0;
        periods.retain_mut(|period| {
            let event = unstated.contains(&(experiment.clone(), index));
            index += 1;
            if event {
                period.conditions.clear();
            }
            !event || index == 1
        });
    }
    let named: BTreeSet<&String> = experiments
        .iter()
        .filter(|(id, _)| used.contains(*id))
        .flat_map(|(_, periods)| periods.iter().flat_map(|period| &period.conditions))
        .collect();
    conditions.retain(|id, _| named.contains(id));

    // A parameter an event changes is not the covariate its first value may be.
    let mut initial_xml = String::new();
    let mut started: BTreeSet<String> = BTreeSet::new();
    for (condition, changes) in conditions.iter_mut() {
        for (target, value) in changes.iter_mut() {
            if let Some(symbol) = facts.reached(&value.symbol_set(), &moved) {
                return Err(format!(
                    "condition {condition}'s value for {target} reads {symbol}, which a later \
                     period changes: not read"
                ));
            }
            if moved.contains(target) {
                if facts.initial_assignments.contains_key(target) {
                    return Err(format!(
                        "condition {condition} sets {target}, which has an initial assignment in \
                         the model and which a later period changes: not read"
                    ));
                }
                started.insert(target.clone());
                *target = format!("petab_first_{target}");
            }
        }
    }
    for target in &started {
        let first = format!("petab_first_{target}");
        claim(&first)?;
        let value = facts.constants[target].map_or(String::new(), |v| format!(" value=\"{v:?}\""));
        parameters_xml.push_str(&format!(
            "<parameter id=\"{first}\"{value} constant=\"true\"/>"
        ));
        initial_xml.push_str(&format!(
            "<initialAssignment symbol=\"{target}\">{}</initialAssignment>",
            math_element(&format!("<ci>{first}</ci>"))
        ));
    }
    for experiment in &gated {
        let gate = gate_of(experiment);
        claim(&gate)?;
        if conditions.contains_key(&gate) {
            return Err(format!(
                "the import's condition id `{gate}` is already used; rename the condition"
            ));
        }
        parameters_xml.push_str(&format!(
            "<parameter id=\"{gate}\" value=\"0\" constant=\"true\"/>"
        ));
        conditions.insert(gate.clone(), vec![(gate.clone(), Ast::Number(1.0))]);
        experiments.get_mut(experiment).expect("a gated experiment")[0]
            .conditions
            .push(gate);
    }
    additions.insert("listOfParameters", parameters_xml);
    additions.insert("listOfInitialAssignments", initial_xml);
    additions.insert("listOfEvents", events_xml);
    Ok(Some(PeriodEvents {
        text: edited_sbml(&text, facts, &additions, &[]),
        reads,
    }))
}

/// Whether the model's event `index` must read its values where it is applied, and no longer where
/// it is triggered, to read the state after a period at its instant (PEtab v2: "the model state used
/// for the evaluation of trigger functions or the execution of any event assignments" is the one
/// after the period). The two differ only by what is applied between them. So where nothing but a
/// period can change what the event reads, reading it at the application is exact; an event it
/// would be another event for is refused. An event whose trigger reads no time, or that is due at no
/// period's start, is triggered by the state after it as it is.
fn after_the_period(
    facts: &SbmlFacts,
    index: usize,
    given: &BTreeSet<String>,
    starts: &[f64],
) -> Result<bool, String> {
    let event = &facts.events[index];
    if !event.timed || event.instant.is_some_and(|at| !starts.contains(&at)) {
        return Ok(false);
    }
    let refused = |symbol: String| {
        Err(format!(
            "event `{}` may be triggered where a later period starts, and reads {symbol}, which \
             the period changes, as it was before: PEtab reads it after the period, which is not \
             held",
            event.id
        ))
    };
    if let Some(symbol) = facts.reached(&event.trigger_reads, given) {
        return refused(symbol);
    }
    let Some(symbol) = facts
        .reached(&event.value_reads, given)
        .filter(|_| event.at_trigger)
    else {
        return Ok(false);
    };
    let others: BTreeSet<String> = facts
        .events
        .iter()
        .enumerate()
        .filter(|(other, _)| *other != index)
        .flat_map(|(_, other)| other.targets.iter().cloned())
        .collect();
    if event.delayed || facts.reached(&event.value_reads, &others).is_some() {
        return refused(symbol);
    }
    Ok(true)
}

/// Stands in a noise expression for a symbol of the model until the model is imported.
const MODEL_SYMBOL: &str = "petab_model_symbol";

/// The state added to a model that declares none.
const CLOCK_STATE: &str = "petab_constant_state";

/// A parameter element with its `value` and `constant` attributes replaced by `attributes`.
fn rewritten_parameter(element: &str, attributes: &str) -> String {
    let mut rewritten = element.to_string();
    for attribute in ["value", "constant"] {
        if let Some(found) = attribute_range(&rewritten, attribute) {
            rewritten.replace_range(found, "");
        }
    }
    let open = rewritten.find("<parameter").expect("a parameter element") + "<parameter".len();
    rewritten.insert_str(open, attributes);
    rewritten
}

/// The byte range of ` attribute="..."` in an element's text.
fn attribute_range(element: &str, attribute: &str) -> Option<Range<usize>> {
    let mut from = 0;
    while let Some(at) = element[from..].find(attribute) {
        let start = from + at;
        let before = element[..start].chars().last();
        let rest = &element[start + attribute.len()..];
        let trimmed = rest.trim_start();
        if before.is_some_and(char::is_whitespace) && trimmed.starts_with('=') {
            let after_eq = trimmed[1..].trim_start();
            let quote = after_eq.chars().next()?;
            let value_start = element.len() - after_eq.len() + 1;
            let close = element[value_start..].find(quote)? + value_start;
            return Some(start - 1..close + 1);
        }
        from = start + attribute.len();
    }
    None
}

fn math_element(content: &str) -> String {
    format!("<math xmlns=\"{MATHML_NS}\">{content}</math>")
}

// ---------------------------------------------------------------------------------------------
// The package after the SBML import.

fn walk_mut(value: &mut Value, visit: &mut dyn FnMut(&mut Map<String, Value>)) {
    match value {
        Value::Object(map) => {
            visit(map);
            for child in map.values_mut() {
                walk_mut(child, visit);
            }
        }
        Value::Array(items) => {
            for item in items {
                walk_mut(item, visit);
            }
        }
        _ => {}
    }
}

fn reads_prediction(value: &Value) -> bool {
    match value {
        Value::Object(map) => {
            map.get("op").and_then(Value::as_str) == Some("prediction")
                || map.values().any(reads_prediction)
        }
        Value::Array(items) => items.iter().any(reads_prediction),
        _ => false,
    }
}

fn constant(value: f64) -> Value {
    json!({"op": "constant", "value": value})
}

/// The PEtab noise distribution's negative log density of the record, `sigma` the noise formula.
/// The Fisher weight is written where it is the prediction's information: `sigma` reads neither
/// the prediction nor a structural parameter (`structural`), which a weight may not read.
fn likelihood(
    distribution: Distribution,
    sigma: Value,
    residuals: &[String],
    structural: bool,
) -> Value {
    let y = json!({"op": "observation"});
    let m = json!({"op": "prediction"});
    let (y_scale, m_scale) = if distribution.on_log_scale() {
        (
            json!({"op": "log", "arg": y}),
            json!({"op": "log", "arg": m}),
        )
    } else {
        (y.clone(), m.clone())
    };
    let residual = json!({"op": "divide",
        "numerator": {"op": "subtract", "left": y_scale, "right": m_scale},
        "denominator": sigma.clone()});
    let (normaliser, kernel) = match distribution {
        Distribution::Normal | Distribution::LogNormal => (
            0.5 * LN_2PI,
            json!({"op": "multiply", "args": [constant(0.5), residual.clone(), residual]}),
        ),
        Distribution::Laplace | Distribution::LogLaplace => {
            (LN_2, json!({"op": "abs", "arg": residual}))
        }
    };
    let mut terms = vec![
        constant(normaliser),
        json!({"op": "log", "arg": sigma}),
        kernel,
    ];
    if distribution.on_log_scale() {
        terms.push(json!({"op": "log", "arg": y}));
    }
    let mut out = json!({
        "kind": "custom",
        "parameters": residuals,
        "observed_nll": {"op": "add", "args": terms},
        "support": "continuous"
    });
    if !reads_prediction(&sigma) && !structural {
        // The Fisher information of the prediction: 1/sigma^2 on the linear scale, divided by
        // the prediction squared on the log scale (normal and Laplace alike).
        let variance = json!({"op": "pow", "base": sigma, "exponent": constant(2.0)});
        let denominator = if distribution.on_log_scale() {
            json!({"op": "multiply", "args": [variance, {"op": "pow", "base": m, "exponent": constant(2.0)}]})
        } else {
            variance
        };
        out["fisher_weight"] =
            json!({"op": "divide", "numerator": constant(1.0), "denominator": denominator});
    }
    out
}

/// An estimated parameter's domain, its box on its chart (label, `[low, high]`) and the unit of
/// an unbounded real coordinate.
struct Estimation {
    domain: Value,
    bound: Option<(String, [f64; 2])>,
    scale: Option<(String, f64)>,
}

fn estimation(id: &str, p: &Parameter, start: f64) -> Result<Estimation, String> {
    let (lower, upper) = (p.lower, p.upper);
    let interior = |what: &str| {
        if start > lower && start < upper {
            Ok(())
        } else {
            Err(format!(
                "parameter {id}'s start {start} is not strictly inside its bounds [{lower}, \
                 {upper}]: the {what} chart cannot hold a point on a bound"
            ))
        }
    };
    // A boxed coordinate may start on its box's side or outside it: the box is the fit's, and its
    // trust region says whether it can start there. A bound the domain itself holds cannot be
    // reached.
    Ok(if lower > 0.0 {
        if upper.is_finite() {
            if start <= 0.0 {
                return Err(format!(
                    "parameter {id}'s start {start} is not positive, which its bounds [{lower}, \
                     {upper}] and the log chart need"
                ));
            }
            Estimation {
                domain: json!("positive"),
                bound: Some((
                    format!("log_{id}"),
                    [mantra_types::math::ln(lower), mantra_types::math::ln(upper)],
                )),
                scale: None,
            }
        } else {
            interior("shifted log")?;
            Estimation {
                domain: json!({"greater_than": {"lower": lower}}),
                bound: None,
                scale: None,
            }
        }
    } else if lower == 0.0 && upper.is_infinite() {
        interior("log")?;
        Estimation {
            domain: json!("positive"),
            bound: None,
            scale: None,
        }
    } else if lower.is_finite() && upper.is_finite() {
        Estimation {
            domain: json!("real"),
            bound: Some((id.to_string(), [lower, upper])),
            scale: Some((id.to_string(), 1.0)),
        }
    } else if lower.is_finite() {
        interior("shifted log")?;
        Estimation {
            domain: json!({"greater_than": {"lower": lower}}),
            bound: None,
            scale: None,
        }
    } else if upper.is_finite() {
        interior("reflected log")?;
        Estimation {
            domain: json!({"less_than": {"upper": upper}}),
            bound: None,
            scale: None,
        }
    } else {
        Estimation {
            domain: json!("real"),
            bound: None,
            scale: Some((id.to_string(), 1.0)),
        }
    })
}

/// The start of an estimated parameter: its nominal value, its model value, or one the import
/// declares inside its bounds.
fn start_of(
    id: &str,
    p: &Parameter,
    model: Option<f64>,
    declared: &mut Vec<String>,
) -> Result<f64, String> {
    if let Some(v) = p.nominal.or(model) {
        return Ok(v);
    }
    let start = if p.lower > 0.0 && p.upper.is_finite() {
        (p.lower * p.upper).sqrt()
    } else if p.lower.is_finite() && p.upper.is_finite() {
        0.5 * (p.lower + p.upper)
    } else {
        return Err(format!(
            "parameter {id} is estimated and has neither a nominalValue nor a model value to \
             start from"
        ));
    };
    declared.push(format!(
        "start of {id}: {start} (the middle of its bounds on its chart; the problem gives none)"
    ));
    Ok(start)
}

// ---------------------------------------------------------------------------------------------
// The import.

/// Reads the PEtab v2 problem `problem` (its YAML file).
pub fn import_petab(problem: &Path, request: &PetabImportRequest) -> Result<PetabImport, String> {
    let directory = problem
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    let mut sources = Sources {
        directory,
        files: Vec::new(),
    };
    let yaml_bytes =
        std::fs::read(problem).map_err(|e| format!("reading {}: {e}", problem.display()))?;
    let yaml = String::from_utf8(yaml_bytes.clone())
        .map_err(|_| "the problem file is not UTF-8".to_string())?;
    sources.files.push((
        problem
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default(),
        yaml_bytes,
    ));
    let version = format_version(&yaml)?;
    let file: ProblemFile =
        serde_norway::from_str(&yaml).map_err(|e| format!("the PEtab v2 problem file: {e}"))?;
    let mut ledger = Ledger::default();
    let mut declared = Vec::new();
    ledger.add(
        format!("PEtab format_version {version}"),
        TranslationClass::Exact,
        "the problem's declared format version",
    );
    for (name, extension) in &file.extensions {
        if extension.required {
            return Err(format!(
                "the problem requires the PEtab extension `{name}`, which is not read"
            ));
        }
        ledger.add(
            format!("extension {name}"),
            TranslationClass::Lossy,
            "an extension the problem marks not required; it is not read",
        );
    }
    if file.model_files.len() != 1 {
        return Err(format!(
            "the problem declares {} models; the import reads exactly one",
            file.model_files.len()
        ));
    }
    let (model_id, model_file) = file.model_files.iter().next().expect("one model");
    if model_file.language != "sbml" {
        return Err(format!(
            "the model {model_id} is in `{}`; only `sbml` is read",
            model_file.language
        ));
    }
    let mut sbml_text = String::from_utf8(sources.read(&model_file.location)?)
        .map_err(|_| format!("the model {} is not UTF-8", model_file.location))?;

    // Tables.
    let parameter_table = read_table(
        &mut sources,
        &file.parameter_files,
        "parameter",
        &["parameterId", "estimate"],
        &[
            "lowerBound",
            "upperBound",
            "nominalValue",
            "priorDistribution",
            "priorParameters",
        ],
        &mut ledger,
    )?;
    let observable_table = read_table(
        &mut sources,
        &file.observable_files,
        "observable",
        &["observableId", "observableFormula", "noiseFormula"],
        &[
            "noiseDistribution",
            "observablePlaceholders",
            "noisePlaceholders",
        ],
        &mut ledger,
    )?;
    let measurement_table = read_table(
        &mut sources,
        &file.measurement_files,
        "measurement",
        &["observableId", "experimentId", "measurement", "time"],
        &["observableParameters", "noiseParameters", "modelId"],
        &mut ledger,
    )?;
    let condition_table = if file.condition_files.is_empty() {
        None
    } else {
        Some(read_table(
            &mut sources,
            &file.condition_files,
            "condition",
            &["conditionId", "targetId", "targetValue"],
            &[],
            &mut ledger,
        )?)
    };
    let experiment_table = if file.experiment_files.is_empty() {
        None
    } else {
        Some(read_table(
            &mut sources,
            &file.experiment_files,
            "experiment",
            &["experimentId", "time", "conditionId"],
            &[],
            &mut ledger,
        )?)
    };
    if !file.mapping_files.is_empty() {
        let mapping = read_table(
            &mut sources,
            &file.mapping_files,
            "mapping",
            &["petabEntityId", "modelEntityId"],
            &[],
            &mut ledger,
        )?;
        for row in &mapping.rows {
            let petab = Table::cell(row, "petabEntityId");
            let model = Table::cell(row, "modelEntityId");
            if !model.is_empty() && model != petab {
                return Err(format!(
                    "the mapping table aliases `{model}` as `{petab}`; aliases (a model entity \
                     with no PEtab identifier, such as an SBML local parameter) are not read"
                ));
            }
        }
        if !mapping.rows.is_empty() {
            ledger.add(
                format!("{} table", mapping.name),
                TranslationClass::Lossy,
                "annotation rows only; they are not carried",
            );
        }
    }

    let parameters = parameters(&parameter_table, &mut ledger)?;
    let observables = observables(&observable_table)?;
    let measured = measurements(&measurement_table, &observables, &parameters, model_id)?;
    let mut conditions = conditions(condition_table.as_ref())?;
    let mut experiments = experiments(experiment_table.as_ref(), &conditions)?;
    for m in &measured {
        if let Some(e) = &m.experiment {
            if !experiments.contains_key(e) {
                return Err(format!(
                    "a measurement names the experiment `{e}`, which is not declared"
                ));
            }
        }
    }
    const MODEL_AS_IS: &str = "petab_model";
    if measured.iter().any(|m| m.experiment.is_none()) {
        if experiments.contains_key(MODEL_AS_IS) {
            return Err(format!(
                "the experiment id `{MODEL_AS_IS}` is the import's name for measurements with no \
                 experiment; rename it"
            ));
        }
        experiments.insert(
            MODEL_AS_IS.into(),
            vec![Period {
                start: 0.0,
                conditions: Vec::new(),
            }],
        );
    }

    // A steady state that one period reaches from its start is the period's equilibrium.
    let mut settled = Vec::new();
    for (id, periods) in &mut experiments {
        let mut times = measured
            .iter()
            .filter(|m| m.experiment.as_deref().unwrap_or(MODEL_AS_IS) == id.as_str())
            .map(|m| m.time)
            .peekable();
        if let [period] = periods.as_mut_slice() {
            if period.start.is_finite() && times.peek().is_some() && times.all(f64::is_infinite) {
                period.start = f64::NEG_INFINITY;
                settled.push(id.clone());
            }
        }
    }
    if !settled.is_empty() {
        ledger.add(
            "steady-state measurements",
            TranslationClass::EquivalentRewrite,
            format!(
                "every measurement of {} is at time inf after one period from a finite start: the \
                 steady state that period runs to, read as an equilibrated start",
                settled.join(", ")
            ),
        );
    }

    // The model's symbols and each target's kind.
    let mut facts = sbml_facts(&sbml_text)?;
    let used: BTreeSet<String> = measured
        .iter()
        .map(|m| m.experiment.clone().unwrap_or(MODEL_AS_IS.into()))
        .collect();
    for (condition, changes) in &conditions {
        let ruled = changes.iter().find(|(target, _)| {
            facts.rule_targets.contains(target) && !facts.rate_rules.contains(target)
        });
        if let Some((target, _)) = ruled {
            return Err(format!(
                "condition {condition}'s target {target} is set by a rule of the model: an \
                 algebraic entity cannot be changed"
            ));
        }
        let unknown = changes.iter().find(|(target, _)| {
            !facts.species.contains_key(target)
                && !facts.rate_rules.contains(target)
                && !facts.constants.contains_key(target)
        });
        if let Some((target, _)) = unknown {
            return Err(format!(
                "condition {condition}'s target {target} is neither a species nor a constant \
                 parameter or compartment of the model"
            ));
        }
    }
    let mut event_reads = BTreeSet::new();
    if let Some(events) = periods_as_events(
        &sbml_text,
        &facts,
        &parameters,
        &mut conditions,
        &mut experiments,
        &used,
    )? {
        ledger.add(
            "later periods",
            TranslationClass::EquivalentRewrite,
            "a period that changes a parameter after the start, or gives a value that reads the \
             state, is an event of the model at the period's time, in its own experiment alone; \
             beside events every later period is one",
        );
        sbml_text = events.text;
        facts = sbml_facts(&sbml_text)?;
        event_reads = events.reads;
    }
    let (facts, conditions, experiments) = (facts, conditions, experiments);
    let settles = experiments
        .iter()
        .any(|(id, periods)| used.contains(id) && periods[0].start.is_infinite());
    if settles && sbml_text.contains("sbml/symbols/time") {
        ledger.add(
            "time in a pre-equilibration",
            TranslationClass::Exact,
            "the time of a period at -inf runs on from the model's start until the state settles, \
             so its equilibrium is the one after every switch in time; dynamics that read the \
             time in any other way are refused",
        );
    }
    let is_model_symbol = |s: &str| facts.ids.contains(s);
    let mut covariate_targets: BTreeSet<String> = BTreeSet::new();
    let mut state_targets: BTreeSet<String> = BTreeSet::new();
    for (condition, changes) in &conditions {
        for (target, value) in changes {
            let what = format!("condition {condition}'s target {target}");
            if parameters.contains_key(target) {
                return Err(format!(
                    "{what} is listed in the parameter table, which PEtab v2 forbids"
                ));
            }
            if facts.rate_rules.contains(target) && facts.compartments.contains(target) {
                return Err(format!(
                    "{what} is a compartment a rate rule changes: a varying compartment is not \
                     read"
                ));
            }
            if value.symbol_set().contains("time") {
                return Err(format!(
                    "{what}'s value reads `time`, which is not read in a target value"
                ));
            }
            if facts.species.contains_key(target) || facts.rate_rules.contains(target) {
                state_targets.insert(target.clone());
            } else if facts.constants.contains_key(target) {
                covariate_targets.insert(target.clone());
            } else {
                return Err(format!(
                    "{what} is neither a species nor a constant parameter or compartment of the \
                     model"
                ));
            }
        }
    }

    // A parameter target whose value under some condition reads an estimated parameter, or whose
    // value in the model is an initial assignment, is selected: the model computes it as `sum_k petab_select_<target>__<k> * e_k` over its
    // distinct values (e_0 its model value), the selectors covariates the conditions set to 0 or 1.
    let model_value_of = |target: &str| format!("petab_model_{target}");
    let mut selected: BTreeMap<String, Vec<Ast>> = BTreeMap::new();
    for target in &covariate_targets {
        let values: Vec<&Ast> = conditions
            .values()
            .flat_map(|changes| changes.iter().filter(|(t, _)| t == target).map(|(_, v)| v))
            .collect();
        let estimated = values.iter().any(|v| {
            v.symbol_set()
                .iter()
                .any(|s| parameters.get(s).is_some_and(|p| p.estimate))
        });
        let assigned = facts.initial_assignments.contains_key(target);
        if !estimated && !assigned {
            continue;
        }
        if assigned && facts.compartments.contains(target) {
            return Err(format!(
                "a condition sets the compartment {target}, which has an initial assignment in the \
                 model: a compartment's size is a number"
            ));
        }
        if facts.compartments.contains(target) {
            return Err(format!(
                "a condition sets the compartment {target} to a value that reads an estimated \
                 parameter: a compartment's size is a number"
            ));
        }
        // The model's own value: the initial assignment moves to a parameter of its own.
        let default = if assigned {
            Ast::Symbol(model_value_of(target))
        } else {
            Ast::Number(facts.constants[target].ok_or_else(|| {
                format!(
                    "the model gives {target} no value, so a condition that does not set it has \
                     none"
                )
            })?)
        };
        let mut distinct = vec![default];
        for value in values {
            for symbol in value.symbol_set() {
                if facts.species.contains_key(&symbol) || facts.rate_rules.contains(&symbol) {
                    return Err(format!(
                        "the value of {target} reads the species {symbol}: a value that reads the \
                         state is not read"
                    ));
                }
                if covariate_targets.contains(&symbol) {
                    return Err(format!(
                        "the value of {target} reads {symbol}, which a condition also sets: a \
                         selected value reads parameters and numbers"
                    ));
                }
                if !is_model_symbol(&symbol) && !parameters.contains_key(&symbol) {
                    return Err(format!(
                        "the value of {target} reads `{symbol}`, which neither the model nor the \
                         parameter table declares"
                    ));
                }
            }
            if !distinct.contains(value) {
                distinct.push(value.clone());
            }
        }
        selected.insert(target.clone(), distinct);
    }
    let selector = |target: &str, k: usize| format!("petab_select_{target}__{k}");
    // A value of 0 needs no term, so it has no selector.
    let selecting = |distinct: &[Ast]| -> Vec<usize> {
        (0..distinct.len())
            .filter(|&k| distinct[k] != Ast::Number(0.0))
            .collect()
    };
    let mut selector_of: BTreeMap<String, String> = BTreeMap::new();
    for (target, values) in &selected {
        covariate_targets.remove(target);
        for k in selecting(values) {
            selector_of.insert(selector(target, k), target.clone());
        }
    }

    // The value of a covariate target under a set of conditions.
    let default_of = |target: &str| -> Result<f64, String> {
        facts.constants[target].ok_or_else(|| {
            format!(
                "the model gives {target} no value, so a condition that does not set it has none"
            )
        })
    };
    let fold = |value: &Ast, what: &str| -> Result<f64, String> {
        petab_math::evaluate(value, &|symbol| match parameters.get(symbol) {
            Some(p) if !p.estimate => Ok(p.nominal.expect("a held parameter has a nominal value")),
            Some(_) => Err(format!(
                "{what} reads the estimated parameter {symbol}; a covariate's value is a number"
            )),
            None => facts
                .constants
                .get(symbol)
                .copied()
                .flatten()
                .filter(|_| !covariate_targets.contains(symbol))
                .ok_or_else(|| format!("{what} reads {symbol}, which has no constant value")),
        })
    };
    let covariates_under = |period: &[String]| -> Result<BTreeMap<String, f64>, String> {
        let mut values = BTreeMap::new();
        for target in &covariate_targets {
            values.insert(target.clone(), default_of(target)?);
        }
        for condition in period {
            for (target, value) in &conditions[condition] {
                if covariate_targets.contains(target) {
                    let v = fold(
                        value,
                        &format!("condition {condition}'s value for {target}"),
                    )?;
                    values.insert(target.clone(), v);
                }
            }
        }
        for (target, distinct) in &selected {
            let mut chosen = 0;
            for condition in period {
                for (t, value) in &conditions[condition] {
                    if t == target {
                        chosen = distinct
                            .iter()
                            .position(|d| d == value)
                            .expect("each value is among the distinct values");
                    }
                }
            }
            for k in selecting(distinct) {
                values.insert(selector(target, k), if k == chosen { 1.0 } else { 0.0 });
            }
        }
        Ok(values)
    };

    // Endpoints: one per observable and distinct set of placeholder overrides.
    struct Endpoint {
        id: String,
        observable: usize,
        formula: Ast,
        noise: Ast,
        /// Noise placeholders carried as record values: `(placeholder, record value id)`.
        record_values: Vec<(String, String)>,
    }
    let mut endpoints: Vec<Endpoint> = Vec::new();
    let mut endpoint_of_row: Vec<usize> = vec![usize::MAX; measured.len()];
    for (index, observable) in observables.iter().enumerate() {
        let rows: Vec<usize> = (0..measured.len())
            .filter(|&r| measured[r].observable == index)
            .collect();
        let numeric_noise = !observable.noise_placeholders.is_empty()
            && rows.iter().all(|&r| {
                measured[r]
                    .noise_overrides
                    .iter()
                    .all(|o| matches!(o, Override::Number(_)))
            });
        let record_values: Vec<(String, String)> = if numeric_noise {
            observable
                .noise_placeholders
                .iter()
                .map(|p| (p.clone(), format!("petab_noise_{p}")))
                .collect()
        } else {
            Vec::new()
        };
        let mut variants: Vec<(Vec<String>, Vec<Override>, Vec<Override>)> = Vec::new();
        let mut variant_of_row = BTreeMap::new();
        for &r in &rows {
            let m = &measured[r];
            let mut key: Vec<String> = m.observable_overrides.iter().map(Override::key).collect();
            key.push("|".into());
            if !numeric_noise {
                key.extend(m.noise_overrides.iter().map(Override::key));
            }
            let at = match variants.iter().position(|(k, ..)| *k == key) {
                Some(at) => at,
                None => {
                    variants.push((
                        key,
                        m.observable_overrides.clone(),
                        if numeric_noise {
                            Vec::new()
                        } else {
                            m.noise_overrides.clone()
                        },
                    ));
                    variants.len() - 1
                }
            };
            variant_of_row.insert(r, at);
        }
        if rows.is_empty() {
            if observable.observable_placeholders.is_empty()
                && observable.noise_placeholders.is_empty()
            {
                variants.push((Vec::new(), Vec::new(), Vec::new()));
            } else {
                ledger.add(
                    format!("observable {}", observable.id),
                    TranslationClass::Lossy,
                    "no measurement gives its placeholders values; it is not imported",
                );
                continue;
            }
        }
        let split = variants.len() > 1;
        if split {
            ledger.add(
                format!("observable {}", observable.id),
                TranslationClass::EquivalentRewrite,
                format!(
                    "its measurements give {} distinct sets of placeholder values; each is an \
                     endpoint `{}__<k>` with the values written into its formulas",
                    variants.len(),
                    observable.id
                ),
            );
        }
        for (k, (_, observable_values, noise_values)) in variants.iter().enumerate() {
            let id = if split {
                format!("{}__{}", observable.id, k + 1)
            } else {
                observable.id.clone()
            };
            let substitute_observable = |s: &str| {
                observable
                    .observable_placeholders
                    .iter()
                    .position(|p| p == s)
                    .map(|i| observable_values[i].ast())
            };
            let substitute_noise = |s: &str| {
                observable
                    .noise_placeholders
                    .iter()
                    .position(|p| p == s)
                    .and_then(|i| noise_values.get(i).map(Override::ast))
            };
            endpoints.push(Endpoint {
                id,
                observable: index,
                formula: observable.formula.substitute(&substitute_observable),
                // A noise formula may read the placeholders of both (PEtab v2, `noiseFormula`).
                noise: observable.noise.substitute(&|s: &str| {
                    substitute_observable(s).or_else(|| substitute_noise(s))
                }),
                record_values: record_values.clone(),
            });
            let endpoint = endpoints.len() - 1;
            for (&r, &v) in &variant_of_row {
                if v == k {
                    endpoint_of_row[r] = endpoint;
                }
            }
        }
    }
    let endpoint_ids: BTreeSet<&str> = endpoints.iter().map(|e| e.id.as_str()).collect();
    if endpoint_ids.len() != endpoints.len() {
        return Err("two endpoints share an id: rename the observables".into());
    }

    // Which parameter-table entries the model side reads and which the noise reads.
    let mut model_side: BTreeSet<String> = event_reads;
    // Model parameters an observable formula reads: read, even where no model expression is.
    let mut observable_reads: BTreeSet<String> = BTreeSet::new();
    for endpoint in &endpoints {
        for symbol in endpoint.formula.symbol_set() {
            if symbol == "time" {
                continue;
            }
            if is_model_symbol(&symbol) {
                observable_reads.insert(symbol);
                continue;
            }
            if parameters.contains_key(&symbol) {
                model_side.insert(symbol);
            } else {
                return Err(format!(
                    "observable {}'s formula reads `{symbol}`, which neither the model nor the \
                     parameter table declares",
                    observables[endpoint.observable].id
                ));
            }
        }
    }
    for changes in conditions.values() {
        for (target, value) in changes {
            if !state_targets.contains(target) {
                continue;
            }
            for symbol in value.symbol_set() {
                if facts.species.contains_key(&symbol) || facts.rate_rules.contains(&symbol) {
                    return Err(format!(
                        "the target value of {target} reads the species {symbol}: a value that \
                         reads the state is not read"
                    ));
                }
                if !is_model_symbol(&symbol) {
                    if parameters.contains_key(&symbol) {
                        model_side.insert(symbol);
                    } else {
                        return Err(format!(
                            "the target value of {target} reads `{symbol}`, which neither the \
                             model nor the parameter table declares"
                        ));
                    }
                }
            }
        }
    }
    for distinct in selected.values() {
        for value in distinct {
            for symbol in value.symbol_set() {
                if parameters.contains_key(&symbol) && !is_model_symbol(&symbol) {
                    model_side.insert(symbol);
                }
            }
        }
    }
    let mut residuals: BTreeSet<String> = BTreeSet::new();
    // The model's symbols a noise formula reads, as the model's expressions read them.
    let mut noise_reads: BTreeSet<String> = BTreeSet::new();
    let mut noise_expressions: Vec<Value> = Vec::new();
    for endpoint in &endpoints {
        let observable = &observables[endpoint.observable];
        let resolve = |symbol: &str| -> Result<Value, String> {
            if symbol == observable.id {
                return Ok(json!({"op": "prediction"}));
            }
            if let Some((_, rv)) = endpoint.record_values.iter().find(|(p, _)| p == symbol) {
                return Ok(json!({"op": "record_value", "id": rv}));
            }
            if model_side.contains(symbol) || is_model_symbol(symbol) {
                return Ok(json!({"op": MODEL_SYMBOL, "id": symbol}));
            }
            if parameters.contains_key(symbol) {
                return Ok(json!({"op": "fixed", "id": symbol}));
            }
            Err(format!("`{symbol}` is declared by no table"))
        };
        let expression = petab_math::expression(&endpoint.noise, &resolve)
            .map_err(|e| format!("observable {}'s noise formula: {e}", observable.id))?;
        for symbol in endpoint.noise.symbol_set() {
            let placeholder = endpoint.record_values.iter().any(|(p, _)| *p == symbol);
            if symbol == observable.id || placeholder {
                continue;
            }
            if model_side.contains(&symbol) || is_model_symbol(&symbol) {
                noise_reads.insert(symbol);
            } else if parameters.contains_key(&symbol) {
                residuals.insert(symbol);
            }
        }
        noise_expressions.push(expression);
    }
    // A noise parameter several endpoints read is a structural parameter their likelihoods read
    // through `fixed` (a residual parameter belongs to one endpoint).
    let shared: BTreeSet<String> = residuals
        .iter()
        .filter(|id| {
            endpoints
                .iter()
                .filter(|e| e.noise.symbol_set().contains(*id))
                .count()
                > 1
        })
        .cloned()
        .collect();
    if !shared.is_empty() {
        ledger.add(
            "shared noise parameters",
            TranslationClass::EquivalentRewrite,
            format!(
                "{} read by several endpoints' noise: structural parameters the likelihoods read \
                 through `fixed`, since a residual parameter belongs to one endpoint",
                shared.iter().cloned().collect::<Vec<_>>().join(", ")
            ),
        );
    }
    let mut unread: BTreeSet<String> = BTreeSet::new();
    let mut held_unread = Vec::new();
    for id in parameters.keys() {
        if !is_model_symbol(id) && !model_side.contains(id) && !residuals.contains(id) {
            if !parameters[id].estimate {
                held_unread.push(id.clone());
                continue;
            }
            return Err(format!(
                "parameter {id} is neither a model parameter nor read by the problem's tables"
            ));
        }
        if facts.species.contains_key(id) || facts.rule_targets.contains(id) {
            return Err(format!(
                "parameter {id} is a species or set by a rule, not a constant parameter"
            ));
        }
        let read = facts.math_symbols.contains(id)
            || observable_reads.contains(id)
            || noise_reads.contains(id)
            || model_side.contains(id)
            || residuals.contains(id)
            || conditions
                .values()
                .flatten()
                .any(|(_, value)| value.symbol_set().contains(id));
        if parameters[id].estimate && !read {
            unread.insert(id.clone());
            ledger.add(
                format!("parameter {id}"),
                TranslationClass::Lossy,
                "estimated and read by nothing: no model expression, observable, noise formula or \
                 condition reads it, so only a prior could inform it; it is not imported",
            );
        }
    }

    if !held_unread.is_empty() {
        ledger.add(
            "held parameters read by nothing",
            TranslationClass::Exact,
            format!(
                "{}: not estimated and read by no expression that is left; not imported",
                held_unread.join(", ")
            ),
        );
    }

    // Experiments: periods to protocol experiments.
    let mut protocol_conditions: BTreeMap<String, BTreeMap<String, f64>> = BTreeMap::new();
    let mut assignments: BTreeMap<String, BTreeMap<String, String>> = BTreeMap::new();
    let mut state_values: BTreeMap<String, (String, String)> = BTreeMap::new();
    let mut protocol_experiments = Vec::new();
    let mut row_times: Vec<f64> = vec![f64::NAN; measured.len()];
    let mut row_orders: Vec<Option<i32>> = vec![None; measured.len()];
    let used_experiments: BTreeSet<&str> = measured
        .iter()
        .map(|m| m.experiment.as_deref().unwrap_or(MODEL_AS_IS))
        .collect();
    let state_assignment = |period: &Period,
                            assignments: &mut BTreeMap<String, BTreeMap<String, String>>,
                            state_values: &mut BTreeMap<String, (String, String)>|
     -> Option<String> {
        let mut values = BTreeMap::new();
        for condition in &period.conditions {
            for (target, _) in &conditions[condition] {
                if state_targets.contains(target) {
                    let parameter = format!("petab_{condition}__{target}");
                    state_values.insert(parameter.clone(), (condition.clone(), target.clone()));
                    values.insert(target.clone(), parameter);
                }
            }
        }
        if values.is_empty() {
            return None;
        }
        let id = combined_id(&period.conditions);
        assignments.insert(id.clone(), values);
        Some(id)
    };
    for (id, periods) in &experiments {
        if !used_experiments.contains(id.as_str()) {
            ledger.add(
                format!("experiment {id}"),
                TranslationClass::Exact,
                "no measurement names it; it is not imported",
            );
            continue;
        }
        let what = format!("experiment {id}");
        if periods.iter().skip(1).any(|p| p.start == f64::NEG_INFINITY) {
            return Err(format!("{what} has two periods at -inf"));
        }
        let pre = periods.first().filter(|p| p.start == f64::NEG_INFINITY);
        let rest: Vec<&Period> = periods
            .iter()
            .filter(|p| p.start > f64::NEG_INFINITY)
            .collect();
        let (main, start) = match (pre, rest.first()) {
            (_, Some(first)) => (*first, first.start),
            (Some(pre), None) => (pre, 0.0),
            (None, None) => return Err(format!("{what} has no period")),
        };
        let main_id = match pre.filter(|_| !rest.is_empty()) {
            // Named by both where the values kept are not the period's own.
            Some(pre)
                if covariates_under(&main.conditions)?
                    != covariates_under(
                        &[pre.conditions.clone(), main.conditions.clone()].concat(),
                    )? =>
            {
                combined_id(&[pre.conditions.clone(), main.conditions.clone()].concat())
            }
            _ => combined_id(&main.conditions),
        };
        // A later period keeps what it does not change, so the first period after an
        // equilibration keeps the values that one set (PEtab v2, "Reinitialization semantics").
        let kept = pre.filter(|_| !rest.is_empty());
        let main_values = covariates_under(
            &kept
                .into_iter()
                .chain([main])
                .flat_map(|p| p.conditions.iter().cloned())
                .collect::<Vec<_>>(),
        )?;
        protocol_conditions.insert(main_id.clone(), main_values.clone());
        let mut initial = json!({"policy": "declared"});
        let mut interventions: Vec<Value> = Vec::new();
        let mut action_order: BTreeMap<u64, i32> = BTreeMap::new();
        if let Some(pre) = pre {
            initial = json!({
                "policy": "equilibrated", "method": "auto",
                "residual_tolerance": request.residual_tolerance,
                "absolute_floor": request.absolute_floor,
                "max_iterations": request.max_iterations,
            });
            if !rest.is_empty() {
                let pre_values = covariates_under(&pre.conditions)?;
                if pre_values != main_values {
                    let changed: BTreeSet<String> = pre_values
                        .iter()
                        .filter(|(t, v)| main_values[*t] != **v)
                        .map(|(t, _)| selector_of.get(t).unwrap_or(t).clone())
                        .collect();
                    if let Some((id, symbol)) = facts.initially_reading(&changed) {
                        return Err(format!(
                            "{what}: the model computes {id} from {symbol} by an initial \
                             assignment, evaluated once, and {symbol} changes after the \
                             equilibration: a value kept from the first period is not read"
                        ));
                    }
                    for (target, value) in main
                        .conditions
                        .iter()
                        .flat_map(|c| &conditions[c])
                        .filter(|(t, _)| state_targets.contains(t))
                    {
                        if let Some(symbol) = facts.reached(&value.symbol_set(), &changed) {
                            return Err(format!(
                                "{what}: the value of {target} at {} reads {symbol}, which the same \
                                 period changes: its value before the change is not read",
                                main.start
                            ));
                        }
                    }
                    let pre_id = combined_id(&pre.conditions);
                    protocol_conditions.insert(pre_id.clone(), pre_values);
                    initial["pre_condition"] = json!(pre_id);
                }
            }
            // A species the period sets is the equilibration's starting state.
            if let Some(assignment) = state_assignment(pre, &mut assignments, &mut state_values) {
                initial["assignment"] = json!(assignment);
            }
        }
        let assignment_at_start = if rest.is_empty() {
            None
        } else {
            state_assignment(main, &mut assignments, &mut state_values)
        };
        // A state start executes first at its time, so it takes no order; an output there reads
        // the state before the reset, a measured row after it.
        if start != 0.0 {
            interventions.push(json!({"time": start, "action": {"kind": "state_start"}}));
        }
        if let Some(assignment) = assignment_at_start {
            interventions.push(json!({"time": start, "order": 1,
                "action": {"kind": "reset", "assignment": assignment}}));
            action_order.insert(start.to_bits(), 1);
        }
        for period in rest.iter().skip(1) {
            let values = covariates_under(&period.conditions)?;
            for (target, value) in &values {
                let named = selector_of.get(target).unwrap_or(target);
                let changed = period
                    .conditions
                    .iter()
                    .any(|c| conditions[c].iter().any(|(t, _)| t == named));
                if changed && *value != main_values[target] {
                    return Err(format!(
                        "{what}'s period at {} changes {named}: a QSP condition is one set of \
                         covariate values, so a later change of a parameter is not read",
                        period.start
                    ));
                }
            }
            if let Some(assignment) = state_assignment(period, &mut assignments, &mut state_values)
            {
                interventions.push(json!({"time": period.start, "order": 0,
                    "action": {"kind": "reset", "assignment": assignment}}));
                action_order.insert(period.start.to_bits(), 0);
            }
        }
        // Rows and outputs.
        let mut outputs: BTreeMap<String, BTreeSet<u64>> = BTreeMap::new();
        for (r, m) in measured.iter().enumerate() {
            if m.experiment.as_deref().unwrap_or(MODEL_AS_IS) != id {
                continue;
            }
            let time = if m.time.is_infinite() {
                if pre.is_some() && rest.is_empty() {
                    start
                } else {
                    return Err(format!(
                        "{what}: a steady-state measurement (time inf) needs one period and no \
                         measurement at a finite time; a steady state after later periods, or \
                         beside a time course, is not read"
                    ));
                }
            } else {
                m.time
            };
            if time < start {
                return Err(format!(
                    "{what}: a measurement at {time} precedes the experiment's start at {start}"
                ));
            }
            row_times[r] = time;
            // A record at an action's time follows it, each record with an order of its own.
            if let Some(last) = action_order.get_mut(&time.to_bits()) {
                *last += 1;
                row_orders[r] = Some(*last);
            }
            outputs
                .entry(endpoints[endpoint_of_row[r]].id.clone())
                .or_default()
                .insert(time.to_bits());
        }
        let outputs: Vec<Value> = outputs
            .into_iter()
            .map(|(endpoint, times)| {
                let mut times: Vec<f64> = times.into_iter().map(f64::from_bits).collect();
                times.sort_by(f64::total_cmp);
                json!({"endpoint": endpoint, "times": times})
            })
            .collect();
        let mut experiment = json!({
            "id": id, "condition": main_id, "split": "calibration",
            "initial_state": initial, "outputs": outputs,
        });
        if !interventions.is_empty() {
            experiment["interventions"] = Value::Array(interventions);
        }
        protocol_experiments.push(experiment);
    }
    if !conditions.is_empty() {
        ledger.add(
            "condition and experiment tables",
            TranslationClass::EquivalentRewrite,
            format!(
                "{} parameter target(s) as covariates set by the protocol's conditions; {} \
                 species target(s) as declared state assignments applied by a reset at their \
                 period's start; a period at -inf as an equilibrated start (`auto`), its own \
                 condition the pre-condition where its values differ and its species targets an \
                 assignment applied before the root is found",
                covariate_targets.len(),
                state_targets.len()
            ),
        );
    }
    for (target, distinct) in &selected {
        ledger.add(
            format!("condition-specific values of {target}"),
            TranslationClass::EquivalentRewrite,
            format!(
                "values that read estimated parameters: {target} is computed by an assignment rule \
                 as the sum over its {} distinct values (its model value first) of each times a \
                 selector covariate the conditions set to 1 or 0, a value of 0 with none ({})",
                distinct.len(),
                selecting(distinct)
                    .into_iter()
                    .map(|k| selector(target, k))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        );
    }

    covariate_targets.extend(selector_of.keys().cloned());

    // Write the problem's model-side declarations into the SBML document.
    let mut additions: BTreeMap<&'static str, String> = BTreeMap::new();
    let mut new_ids: BTreeSet<String> = BTreeSet::new();
    let mut claim = |id: &str| -> Result<(), String> {
        if facts.ids.contains(id) || !new_ids.insert(id.to_string()) {
            return Err(format!(
                "the import's id `{id}` is already used in the model; rename the model's"
            ));
        }
        Ok(())
    };
    let mut parameters_xml = String::new();
    let mut rules_xml = String::new();
    let mut initial_xml = String::new();
    let mut starts: BTreeMap<String, f64> = BTreeMap::new();
    for (id, p) in &parameters {
        let model_value = facts.constants.get(id).copied().flatten();
        let value = if p.estimate {
            start_of(id, p, model_value, &mut declared)?
        } else {
            p.nominal.expect("held parameters have a nominal value")
        };
        starts.insert(id.clone(), value);
    }
    for id in &model_side {
        claim(id)?;
        parameters_xml.push_str(&format!(
            "<parameter id=\"{id}\" value=\"{:?}\" constant=\"true\"/>",
            starts[id]
        ));
    }
    for endpoint in &endpoints {
        let id = format!("petab_obs_{}", endpoint.id);
        claim(&id)?;
        parameters_xml.push_str(&format!("<parameter id=\"{id}\" constant=\"false\"/>"));
        let math = petab_math::mathml(&endpoint.formula).map_err(|e| {
            format!(
                "observable {}'s formula: {e}",
                observables[endpoint.observable].id
            )
        })?;
        rules_xml.push_str(&format!(
            "<assignmentRule variable=\"{id}\">{}</assignmentRule>",
            math_element(&math)
        ));
    }
    for (parameter, (condition, target)) in &state_values {
        claim(parameter)?;
        let value = &conditions[condition]
            .iter()
            .find(|(t, _)| t == target)
            .expect("a recorded target")
            .1;
        let mut math = petab_math::mathml(value)
            .map_err(|e| format!("condition {condition}'s value for {target}: {e}"))?;
        if let Some(species) = facts.species.get(target).filter(|s| s.concentration) {
            math = format!(
                "<apply><times/>{math}<ci>{}</ci></apply>",
                species.compartment
            );
        }
        parameters_xml.push_str(&format!(
            "<parameter id=\"{parameter}\" constant=\"true\"/>"
        ));
        initial_xml.push_str(&format!(
            "<initialAssignment symbol=\"{parameter}\">{}</initialAssignment>",
            math_element(&math)
        ));
    }
    let mut removed = Vec::new();
    for (target, distinct) in &selected {
        if let Some(range) = facts.initial_assignments.get(target) {
            let own = model_value_of(target);
            claim(&own)?;
            parameters_xml.push_str(&format!("<parameter id=\"{own}\" constant=\"true\"/>"));
            let mut moved = sbml_text[range.clone()].to_string();
            let symbol = attribute_range(&moved, "symbol")
                .ok_or_else(|| format!("the initial assignment of {target} names no symbol"))?;
            moved.replace_range(symbol, &format!(" symbol=\"{own}\""));
            initial_xml.push_str(&moved);
        }
        let range = facts
            .parameter_elements
            .get(target)
            .ok_or_else(|| format!("{target} is not a parameter element of the model"))?;
        removed.push(range.clone());
        parameters_xml.push_str(&rewritten_parameter(
            &sbml_text[range.clone()],
            " constant=\"false\"",
        ));
        let mut terms = String::new();
        for k in selecting(distinct) {
            let value = &distinct[k];
            let id = selector(target, k);
            claim(&id)?;
            parameters_xml.push_str(&format!(
                "<parameter id=\"{id}\" value=\"{}\" constant=\"true\"/>",
                if k == 0 { 1 } else { 0 }
            ));
            let math = petab_math::mathml(value)
                .map_err(|e| format!("a condition's value for {target}: {e}"))?;
            terms.push_str(&format!("<apply><times/><ci>{id}</ci>{math}</apply>"));
        }
        rules_xml.push_str(&format!(
            "<assignmentRule variable=\"{target}\">{}</assignmentRule>",
            math_element(&if selecting(distinct).len() == 1 {
                terms
            } else {
                format!("<apply><plus/>{terms}</apply>")
            })
        ));
    }
    if facts.species.is_empty() && facts.rate_rules.is_empty() {
        // A model with no state: the solve needs one, so a state that never moves is added.
        claim(CLOCK_STATE)?;
        parameters_xml.push_str(&format!(
            "<parameter id=\"{CLOCK_STATE}\" value=\"0\" constant=\"false\"/>"
        ));
        rules_xml.push_str(&format!(
            "<rateRule variable=\"{CLOCK_STATE}\">{}</rateRule>",
            math_element("<cn>0</cn>")
        ));
        declared.push(format!(
            "the model has no state: a state {CLOCK_STATE} with rate 0 is added so it can be \
             solved; nothing reads it"
        ));
    }
    additions.insert("listOfParameters", parameters_xml);
    additions.insert("listOfRules", rules_xml);
    additions.insert("listOfInitialAssignments", initial_xml);
    for id in parameters
        .keys()
        .chain(covariate_targets.iter())
        .chain(selected.keys())
    {
        if let Some(range) = facts.initial_assignments.get(id) {
            if selected.contains_key(id) {
                removed.push(range.clone());
                ledger.add(
                    format!("initial assignment of {id}"),
                    TranslationClass::EquivalentRewrite,
                    format!(
                        "computes {}, which {id} is under every condition that does not set it",
                        model_value_of(id)
                    ),
                );
                continue;
            }
            if facts.constants.get(id).copied().flatten().is_none() && !parameters.contains_key(id)
            {
                return Err(format!(
                    "{id} is set by an initial assignment the problem replaces and has no value \
                     of its own in the model"
                ));
            }
            removed.push(range.clone());
            if let (Some(element), Some(start)) = (facts.parameter_elements.get(id), starts.get(id))
            {
                if facts.constants.get(id).copied().flatten().is_none() {
                    removed.push(element.clone());
                    additions
                        .get_mut("listOfParameters")
                        .expect("the parameter additions")
                        .push_str(&rewritten_parameter(
                            &sbml_text[element.clone()],
                            &format!(" value=\"{start:?}\" constant=\"true\""),
                        ));
                }
            }
            ledger.add(
                format!("initial assignment of {id}"),
                TranslationClass::Exact,
                "replaced by the problem's value, as PEtab's pre-initialization does",
            );
        }
    }
    let edited = edited_sbml(&sbml_text, &facts, &additions, &removed);
    let sbml = import_sbml(
        &edited,
        &SbmlImportRequest {
            observe: endpoints
                .iter()
                .map(|e| format!("petab_obs_{}", e.id))
                .collect(),
            translate: noise_reads.clone(),
            time_unit: request.time_unit.clone(),
            dose_compartment: None,
            // Its lossy entries join the certificate and are refused below with the rest.
            allow_lossy: true,
            // A parameter a condition sets is data, read as a covariate where SBML reads it.
            covariates: covariate_targets
                .iter()
                .filter(|id| !facts.compartments.contains(*id))
                .cloned()
                .collect(),
        },
    )
    .map_err(|e| format!("the SBML model {}: {e}", model_file.location))?;
    if sbml.reads_initial_time {
        for (id, periods) in &experiments {
            let start = periods.iter().map(|p| p.start).find(|s| s.is_finite());
            if used_experiments.contains(id.as_str()) && start.is_some_and(|s| s != 0.0) {
                return Err(format!(
                    "an initial value of the model reads the time, and experiment {id} starts at \
                     {} and not at 0: not read",
                    start.unwrap_or_default()
                ));
            }
        }
    }
    for entry in &sbml.certificate.entries {
        ledger.entries.push(TranslationEntry {
            construct: format!("SBML: {}", entry.construct),
            class: entry.class,
            explanation: entry.explanation.clone(),
        });
    }
    let time_unit = sbml.time_unit.clone().ok_or_else(|| {
        "the model's time has no unit: give the time unit (the problem's times are in it)"
            .to_string()
    })?;
    for line in &sbml.declared {
        if !line.starts_with("endpoint ") {
            declared.push(line.clone());
        }
    }

    // The package: endpoints, residuals, covariates, assignments, values and domains.
    let mut package = sbml.package;
    let model = &mut package["scientific_model"];
    let mut sd_parameters = BTreeSet::new();
    let mut new_endpoints = Vec::new();
    for (endpoint, noise) in endpoints.iter().zip(&noise_expressions) {
        let source = format!("petab_obs_{}", endpoint.id);
        let mut imported = model["endpoints"]
            .as_array()
            .and_then(|all| all.iter().find(|e| e["id"] == source.as_str()))
            .cloned()
            .ok_or_else(|| format!("the SBML import wrote no endpoint {source}"))?;
        if let Some(sd) = imported["likelihood"]["sigma_add"].as_str() {
            sd_parameters.insert(sd.to_string());
        }
        let symbols = endpoint.noise.symbol_set();
        let reads: Vec<String> = symbols
            .iter()
            .filter(|s| residuals.contains(*s) && !shared.contains(*s))
            .cloned()
            .collect();
        let reads_shared = symbols
            .iter()
            .any(|s| shared.contains(s) || noise_reads.contains(s));
        let mut noise = noise.clone();
        walk_mut(&mut noise, &mut |node| {
            if node.get("op").and_then(Value::as_str) == Some(MODEL_SYMBOL) {
                let id = node["id"].as_str().unwrap_or_default();
                if let Some(Value::Object(read)) = sbml.translated.get(id) {
                    *node = read.clone();
                }
            }
        });
        imported["id"] = json!(endpoint.id);
        imported["likelihood"] = likelihood(
            observables[endpoint.observable].distribution,
            noise,
            &reads,
            reads_shared,
        );
        new_endpoints.push(imported);
    }
    model["endpoints"] = Value::Array(new_endpoints);
    let parameter_list = model["parameters"]
        .as_array_mut()
        .ok_or("the imported package has no parameters")?;
    let mut covariate_units = sbml.covariate_units.clone();
    parameter_list.retain(|p| {
        let id = p["id"].as_str().unwrap_or("");
        if covariate_targets.contains(id) {
            covariate_units.insert(
                id.to_string(),
                p["unit"]["symbol"].as_str().unwrap_or("1").to_string(),
            );
            return false;
        }
        !sd_parameters.contains(id) && !unread.contains(id)
    });
    for id in &residuals {
        let role = if shared.contains(id) {
            "structural"
        } else {
            "residual"
        };
        parameter_list.push(
            json!({"id": id, "value": starts[id], "unit": {"symbol": "1"},
                                   "domain": "positive", "role": role}),
        );
    }
    let mut bounds = Vec::new();
    let mut scales = Vec::new();
    let mut estimated = BTreeSet::new();
    for entry in parameter_list.iter_mut() {
        let id = entry["id"].as_str().unwrap_or("").to_string();
        let Some(p) = parameters.get(&id) else {
            continue;
        };
        entry["value"] = json!(starts[&id]);
        if p.estimate {
            let e = estimation(&id, p, starts[&id])?;
            if !(p.lower..=p.upper).contains(&starts[&id]) {
                declared.push(format!(
                    "the start of {id}, {}, lies outside its bounds [{}, {}]: it is the point the \
                     problem states, and a fit refuses it until it is moved inside",
                    starts[&id], p.lower, p.upper
                ));
            } else if e.bound.is_some() && (starts[&id] == p.lower || starts[&id] == p.upper) {
                declared.push(format!(
                    "the start of {id}, {}, lies on its bound: the conventional trust region \
                     steps from inside its box, so move it inward before a fit",
                    starts[&id]
                ));
            }
            entry["domain"] = e.domain;
            if let Some((label, scale)) = &e.scale {
                declared.push(format!(
                    "the unit of the real coordinate {label}: {scale}, the parameter's own scale \
                     (the conventional trust region steps a coordinate with no unit of its own \
                     in a declared one)"
                ));
            }
            match (e.bound, e.scale) {
                (Some((label, range)), scale) => {
                    let mut entry = json!({"label": label, "range": {"absolute": range}});
                    if let Some((_, scale)) = scale {
                        entry["scale"] = json!(scale);
                    }
                    bounds.push(entry);
                }
                (None, Some((label, scale))) => {
                    scales.push(json!({"label": label, "scale": scale}));
                }
                (None, None) => {}
            }
            estimated.insert(id);
        } else if entry["role"] == "residual" {
            entry["domain"] = json!("positive");
        }
    }
    let held: Vec<Value> = parameter_list
        .iter()
        .filter_map(|p| p["id"].as_str())
        .filter(|id| !estimated.contains(*id))
        .map(|id| json!({"kind": "parameter", "id": id}))
        .collect();
    walk_mut(model, &mut |node| {
        if node.get("op").and_then(Value::as_str) == Some("fixed")
            && node
                .get("id")
                .and_then(Value::as_str)
                .is_some_and(|id| covariate_targets.contains(id))
        {
            node.insert("op".into(), json!("covariate"));
        }
    });
    if !assignments.is_empty() {
        let list: Vec<Value> = assignments
            .iter()
            .map(|(id, values)| {
                let values: Map<String, Value> = values
                    .iter()
                    .map(|(state, parameter)| {
                        (
                            state.clone(),
                            json!({"source": "individual", "id": parameter}),
                        )
                    })
                    .collect();
                json!({"id": id, "values": values})
            })
            .collect();
        let component = model["components"]
            .get_mut(0)
            .ok_or("the imported package has no component")?;
        component["assignments"] = Value::Array(list);
    }
    // What no part of the package reads has no effect, whatever a condition sets it to.
    let mut read = BTreeSet::new();
    walk_mut(model, &mut |node| {
        if node.get("op").and_then(Value::as_str) == Some("covariate") {
            read.extend(node.get("id").and_then(Value::as_str).map(str::to_string));
        }
    });
    let without_effect: Vec<String> = covariate_targets
        .iter()
        .filter(|id| !read.contains(*id))
        .cloned()
        .collect();
    if !without_effect.is_empty() {
        ledger.add(
            "condition targets without effect",
            TranslationClass::Exact,
            format!(
                "{}: set by conditions and read by nothing an observable, a noise formula or the \
                 dynamics reach: not a covariate",
                without_effect.join(", ")
            ),
        );
        for id in &without_effect {
            covariate_targets.remove(id);
            for values in protocol_conditions.values_mut() {
                values.remove(id);
            }
        }
    }

    // The protocol, measurements and request.
    let protocol_id = file.id.clone().unwrap_or_else(|| {
        problem
            .file_stem()
            .map(|s| {
                s.to_string_lossy().replace(
                    |c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '-',
                    "_",
                )
            })
            .unwrap_or_else(|| "petab".into())
    });
    declared.push(format!(
        "context of use: \"Reproduce the PEtab problem {protocol_id}\", the observables as its \
         intended outputs (provenance, never a claim of credibility)"
    ));
    if protocol_experiments
        .iter()
        .any(|e| e["initial_state"]["policy"] == "equilibrated")
    {
        declared.push(format!(
            "equilibration of each -inf period: auto, residual tolerance {:e}, absolute floor \
             {:e}, at most {} steps (PEtab prescribes no criterion)",
            request.residual_tolerance, request.absolute_floor, request.max_iterations
        ));
    }
    let covariates: Vec<Value> = covariate_targets
        .iter()
        .map(|id| {
            json!({"id": id, "value": {"type": "numeric", "unit": covariate_units.get(id).cloned().unwrap_or_else(|| "1".into())},
                   "missingness": {"policy": "forbidden"}})
        })
        .collect();
    let condition_list: Vec<Value> = protocol_conditions
        .iter()
        .map(|(id, values)| json!({"id": id, "values": values}))
        .collect();
    let protocol_value = json!({
        "schema_version": mantra_qsp::PROTOCOL_SCHEMA,
        "id": protocol_id,
        "context_of_use": {
            "question": format!("Reproduce the PEtab problem {protocol_id}"),
            "intended_outputs": observables.iter().map(|o| o.id.clone()).collect::<Vec<_>>(),
        },
        "units": {"time": time_unit, "amount": "1", "concentration": "1"},
        "covariates": covariates,
        "conditions": condition_list,
        "experiments": protocol_experiments,
    });
    let mut record_value_declarations = Vec::new();
    for endpoint in &endpoints {
        for (_, rv) in &endpoint.record_values {
            match record_value_declarations
                .iter_mut()
                .find(|d: &&mut Value| d["id"] == rv.as_str())
            {
                Some(d) => d["endpoints"]
                    .as_array_mut()
                    .expect("array")
                    .push(json!(endpoint.id)),
                None => record_value_declarations.push(json!({
                    "id": rv, "value": {"type": "numeric", "unit": "1"},
                    "missingness": {"policy": "forbidden"}, "endpoints": [endpoint.id]})),
            }
        }
    }
    let mut rows = Vec::new();
    for (r, m) in measured.iter().enumerate() {
        let endpoint = &endpoints[endpoint_of_row[r]];
        let mut row = json!({
            "experiment": m.experiment.as_deref().unwrap_or(MODEL_AS_IS),
            "endpoint": endpoint.id,
            "time": row_times[r],
            "record": {"kind": "observation", "value": m.value},
        });
        if let Some(order) = row_orders[r] {
            row["order"] = json!(order);
        }
        if !endpoint.record_values.is_empty() {
            let observable = &observables[endpoint.observable];
            let mut values = Map::new();
            for (placeholder, rv) in &endpoint.record_values {
                let i = observable
                    .noise_placeholders
                    .iter()
                    .position(|p| p == placeholder)
                    .expect("a placeholder");
                let Override::Number(v) = m.noise_overrides[i] else {
                    unreachable!("record values are numeric overrides")
                };
                values.insert(
                    rv.clone(),
                    serde_json::to_value(RecordValue::Number(v)).map_err(|e| e.to_string())?,
                );
            }
            row["record_values"] = Value::Object(values);
        }
        rows.push(row);
    }
    let mut measurements_value = json!({
        "schema_version": mantra_qsp::MEASUREMENTS_SCHEMA,
        "protocol": protocol_id,
        "rows": rows,
    });
    if !record_value_declarations.is_empty() {
        measurements_value["record_values"] = Value::Array(record_value_declarations);
    }
    let mut request_value = json!({
        "schema_version": mantra_qsp::CALIBRATION_REQUEST_SCHEMA,
        "objective": {"kind": "deterministic_mechanistic_likelihood"},
        "dependence": "independent_records",
        "failure_policy": "refuse_trial",
        "optimizer": "rtr",
    });
    if !held.is_empty() {
        request_value["held"] = json!({
            "schema_version": mantra_model::held::HELD_PARAMETER_REQUEST_SCHEMA,
            "held": held,
        });
    }
    if !bounds.is_empty() {
        let mut step = json!({"kind": "conventional", "bounds": bounds});
        if !scales.is_empty() {
            step["scales"] = Value::Array(scales);
        }
        request_value["trust_region_step"] = step;
    }
    ledger.add(
        "parameter table",
        TranslationClass::EquivalentRewrite,
        format!(
            "{} estimated parameter(s) on their bounds' charts, the bounded ones boxed by the \
             conventional trust region (`rtr`); every other parameter held at its value",
            estimated.len()
        ),
    );
    ledger.add(
        "observable table",
        TranslationClass::Exact,
        "each noise distribution's full negative log density (PEtab's L_ML terms), its noise \
         formula as written",
    );

    let protocol: QspProtocol = serde_json::from_value(protocol_value)
        .map_err(|e| format!("the imported protocol does not read: {e}"))?;
    let measurements: QspMeasurements = serde_json::from_value(measurements_value)
        .map_err(|e| format!("the imported measurements do not read: {e}"))?;
    let calibration: QspCalibrationRequest = serde_json::from_value(request_value)
        .map_err(|e| format!("the imported request does not read: {e}"))?;
    let lossy: Vec<&str> = ledger
        .entries
        .iter()
        .filter(|e| matches!(e.class, TranslationClass::Lossy))
        .map(|e| e.construct.as_str())
        .collect();
    if !lossy.is_empty() && !request.allow_lossy {
        return Err(format!(
            "the import is lossy ({}); accept it with allow_lossy",
            lossy.join("; ")
        ));
    }
    let destination_hash = format!(
        "sha256:{:x}",
        Sha256::digest(serde_json::to_vec(&package).map_err(|e| e.to_string())?)
    );
    Ok(PetabImport {
        package,
        protocol,
        measurements,
        request: calibration,
        certificate: TranslationCertificate {
            adapter: PETAB_ADAPTER.into(),
            adapter_version: env!("CARGO_PKG_VERSION").into(),
            source_hash: sources.hash(),
            destination_hash: Some(destination_hash),
            entries: ledger.entries,
            lossy_approved: request.allow_lossy,
        },
        declared,
        format_version: version,
    })
}

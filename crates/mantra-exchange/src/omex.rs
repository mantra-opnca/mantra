//! COMBINE/OMEX export of a QSP protocol's simulations (issue #329, slice 3, `docs/exchange.md`):
//! a model package and a `mantra.qsp-protocol/v1alpha1` written as one COMBINE archive holding
//! the SBML Level 3 Version 2 model (`sbml_export.rs`), a SED-ML Level 1 Version 5 document of the
//! tasks SED-ML can state, MANTRA's own inputs and a provenance record.
//!
//! **What is written.** Each experiment is a SED-ML model: `model.xml` with a change setting each
//! covariate its condition sets (SBML holds them as constant parameters). An experiment that
//! starts from its declared state is a `uniformTimeCourse` from its state start, over the
//! coarsest uniform grid holding every declared output time (its decimal digits read exactly),
//! with a report of time and each requested endpoint: an output port's assignment-rule parameter
//! or a state's species. An experiment that starts at an equilibrium (Newton or `auto`) is a
//! `steadyState` under its pre-condition's values, with a report of every state at the root.
//!
//! **Only truthful KiSAO terms** (checked against KiSAO at [`KISAO_COMMIT`]): the algorithm is the
//! term for the method MANTRA's value-only solve runs (BDF the generic backward differentiation
//! formula, never CVODE; Rodas4 a Rosenbrock method; the explicit pairs embedded Runge-Kutta
//! methods; `auto` and a closed-form matrix exponential the generic ODE solver term), with the
//! relative and absolute tolerances. A steady state names a Newton-type method (`newton`) or the
//! general steady-state method (`auto`) and its iteration limit; MANTRA's root test (a scaled
//! residual) has no KiSAO term and is stated in the provenance only.
//!
//! **What is not written, each a lossy entry by name.** A dose or reset (SED-ML Level 1 Version 5
//! has no dose, and a state change needs a repeated task this export does not write), an
//! `integrate` equilibration or one from a declared assignment, and the time course after an
//! equilibrated start (chaining a steady state into a time course needs a repeated task). A
//! categorical covariate the model reads, or a protocol with nothing left to write, is refused.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use mantra_data::declared_values::{DeclaredValueType, SeriesValue};
use mantra_interop::{TranslationCertificate, TranslationClass, TranslationEntry};
use mantra_model::{
    CompilationNoticeCode, GenericOdeBackendChoice, GenericOdeSolverMethod, GenericOdeSolverPolicy,
    ModelPackage, PredictionSource,
};
use mantra_qsp::protocol::{
    Action, EquilibrationMethod, Experiment, InitialStatePolicy, QspProtocol,
};
use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::sbml_export::{export_sbml, SbmlExportRequest};

/// The adapter name an OMEX export certificate carries.
pub const OMEX_EXPORT_ADAPTER: &str = "mantra.omex-export";
/// The provenance record's schema.
pub const OMEX_PROVENANCE_SCHEMA: &str = "mantra.omex-provenance/v1alpha1";
/// SED-ML Level 1 Version 5.
pub const SEDML_NAMESPACE: &str = "http://sed-ml.org/sed-ml/level1/version5";
/// The KiSAO commit every term written here was checked against.
pub const KISAO_COMMIT: &str = "f0417f87fa1b64e49047b05ed75f22f9578205ae";
/// The most steps a time course's uniform grid may take.
pub const MAX_GRID_STEPS: u64 = 100_000;

const SBML_LANGUAGE: &str = "urn:sedml:language:sbml.level-3.version-2";
const SBML_NAMESPACE: &str = "http://www.sbml.org/sbml/level3/version2/core";
const MODEL_FILE: &str = "model.xml";
const SEDML_FILE: &str = "simulation.sedml";
const PACKAGE_FILE: &str = "mantra/model.json";
const PROTOCOL_FILE: &str = "mantra/protocol.json";
const PROVENANCE_FILE: &str = "mantra/provenance.json";

/// What the caller declares.
#[derive(Debug, Clone, Default)]
pub struct OmexExportRequest {
    /// Accept the lossy entries (the SBML export's, and every experiment or task not written).
    pub allow_lossy: bool,
    /// The solver policy MANTRA's own simulation of the protocol runs under.
    pub solver: GenericOdeSolverPolicy,
    /// Digests of the inputs the package's values came from (a fit, its request and
    /// measurements), recorded in the provenance as given.
    pub inputs: BTreeMap<String, String>,
}

/// An export: the archive, its certificate and its provenance.
#[derive(Debug, Clone)]
pub struct OmexExport {
    pub archive: Vec<u8>,
    pub certificate: TranslationCertificate,
    pub provenance: OmexProvenance,
}

/// The provenance record inside the archive (`mantra/provenance.json`).
#[derive(Debug, Clone, Serialize)]
pub struct OmexProvenance {
    pub schema_version: String,
    pub mantra_version: String,
    pub sedml: [u32; 2],
    pub sbml: [u32; 2],
    pub kisao_commit: String,
    /// SHA-256 of each file of the archive but this record and the manifest.
    pub files: BTreeMap<String, String>,
    /// The digests the caller declared.
    pub inputs: BTreeMap<String, String>,
    pub solver: SolverStatement,
    pub experiments: Vec<ExperimentRecord>,
    /// The translation's entries: the SBML export's and this export's.
    pub entries: Vec<TranslationEntry>,
}

/// What MANTRA's simulation ran and what the SED-ML states.
#[derive(Debug, Clone, Serialize)]
pub struct SolverStatement {
    /// MANTRA's value-only method.
    pub method: String,
    /// `integrator` or `matrix_exponential` (a component proved affine in its state).
    pub backend: String,
    pub kisao: String,
    pub kisao_name: String,
    pub relative_tolerance: f64,
    pub absolute_tolerance: f64,
}

/// One experiment: what was written, or why not.
#[derive(Debug, Clone, Serialize)]
pub struct ExperimentRecord {
    pub experiment: String,
    pub condition: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub time_course: Option<TimeCourseRecord>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub steady_state: Option<SteadyStateRecord>,
    /// What of the experiment is not written, each with its reason.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub not_written: Vec<String>,
}

/// A written time course and where each declared output is in its report.
#[derive(Debug, Clone, Serialize)]
pub struct TimeCourseRecord {
    pub task: String,
    pub report: String,
    pub initial_time: f64,
    pub output_start_time: f64,
    pub output_end_time: f64,
    pub number_of_steps: u64,
    pub outputs: Vec<OutputRecord>,
}

/// An endpoint's data set and its declared times' rows (grid indices) in the report.
#[derive(Debug, Clone, Serialize)]
pub struct OutputRecord {
    pub endpoint: String,
    pub data_set: String,
    /// `[time, row]` pairs: the report's row `row` (from 0, the output start) is the time.
    pub rows: Vec<(f64, u64)>,
}

/// A written steady state.
#[derive(Debug, Clone, Serialize)]
pub struct SteadyStateRecord {
    pub task: String,
    pub report: String,
    /// The condition whose values it runs under (the pre-condition where one is declared).
    pub condition: String,
    pub method: String,
    pub kisao: String,
    /// MANTRA's root test, which no KiSAO term states.
    pub residual_tolerance: f64,
    pub absolute_floor: f64,
    /// `[state, data set]` pairs.
    pub states: Vec<(String, String)>,
}

fn kisao(solver: &GenericOdeSolverPolicy, exponential: bool) -> (&'static str, &'static str) {
    if exponential {
        return ("KISAO:0000694", "ODE solver");
    }
    match solver.value_only {
        GenericOdeSolverMethod::Bdf => ("KISAO:0000288", "backward differentiation formula"),
        GenericOdeSolverMethod::Rodas4
        | GenericOdeSolverMethod::Rodas4Jet
        | GenericOdeSolverMethod::Rodas4StaticBdf => ("KISAO:0000033", "Rosenbrock method"),
        GenericOdeSolverMethod::Tsit45
        | GenericOdeSolverMethod::Tsit45Jet
        | GenericOdeSolverMethod::Vern7Jet => ("KISAO:0000302", "embedded Runge-Kutta method"),
        GenericOdeSolverMethod::Esdirk34 => ("KISAO:0000064", "Runge-Kutta based method"),
        GenericOdeSolverMethod::Auto => ("KISAO:0000694", "ODE solver"),
    }
}

fn method_name(method: GenericOdeSolverMethod) -> String {
    serde_json::to_value(method)
        .ok()
        .and_then(|v| v.as_str().map(str::to_string))
        .unwrap_or_else(|| format!("{method:?}"))
}

/// An SId from `text`: other characters written `_`, a leading `_` where it starts otherwise.
fn sid_of(text: &str) -> String {
    let mut id: String = text
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if !id.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_') {
        id.insert(0, '_');
    }
    id
}

fn escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// A time's decimal form: `mantissa * 10^-scale`, exact for the shortest representation.
fn decimal(time: f64) -> Option<(i128, u32)> {
    let text = format!("{time:?}");
    let (digits, exponent) = match text.split_once(['e', 'E']) {
        Some((d, e)) => (d.to_string(), e.parse::<i32>().ok()?),
        None => (text, 0),
    };
    let (whole, fraction) = digits.split_once('.').unwrap_or((&digits, ""));
    let fraction = fraction.trim_end_matches('0');
    let mantissa: i128 = format!("{whole}{fraction}").parse().ok()?;
    let scale = i32::try_from(fraction.len()).ok()? - exponent;
    if scale >= 0 {
        Some((mantissa, u32::try_from(scale).ok()?))
    } else {
        let factor = 10i128.checked_pow(u32::try_from(-scale).ok()?)?;
        Some((mantissa.checked_mul(factor)?, 0))
    }
}

fn gcd(a: i128, b: i128) -> i128 {
    if b == 0 {
        a.abs()
    } else {
        gcd(b, a % b)
    }
}

/// The coarsest uniform grid from `start` holding every time: its steps and each time's row.
fn grid(start: f64, times: &[f64]) -> Result<(u64, Vec<u64>), String> {
    let mut points = vec![decimal(start).ok_or("a time with no decimal form")?];
    for &t in times {
        points.push(decimal(t).ok_or_else(|| format!("the time {t} has no decimal form"))?);
    }
    let scale = points.iter().map(|p| p.1).max().unwrap_or(0);
    let scaled: Vec<i128> = points
        .iter()
        .map(|&(m, s)| {
            10i128
                .checked_pow(scale - s)
                .and_then(|f| m.checked_mul(f))
                .ok_or_else(|| "the output times' decimal digits overflow".to_string())
        })
        .collect::<Result<_, _>>()?;
    let offsets: Vec<i128> = scaled[1..].iter().map(|t| t - scaled[0]).collect();
    let step = offsets.iter().fold(0, |g, &d| gcd(g, d));
    if step == 0 {
        return Err("every output time is the output start".into());
    }
    let rows: Vec<u64> = offsets
        .iter()
        .map(|d| u64::try_from(d / step).unwrap_or(u64::MAX))
        .collect();
    let steps = rows.iter().copied().max().unwrap_or(0);
    if steps > MAX_GRID_STEPS {
        return Err(format!(
            "the output times share no uniform grid of at most {MAX_GRID_STEPS} steps (the \
             coarsest takes {steps})"
        ));
    }
    Ok((steps, rows))
}

/// Write `package` and `protocol` as a COMBINE archive.
pub fn export_omex(
    package: &ModelPackage,
    protocol: &QspProtocol,
    request: &OmexExportRequest,
) -> Result<OmexExport, String> {
    protocol.validate().map_err(|e| e.to_string())?;
    let plan = package.compile().map_err(|e| e.to_string())?;
    let exponential = request.solver.backend != GenericOdeBackendChoice::Integrator
        && plan
            .compilation_notices()
            .iter()
            .any(|n| n.code == CompilationNoticeCode::ProvedAffineMatrixExponentialBackend);
    let mut entries: Vec<TranslationEntry> = Vec::new();

    // Covariates: each condition's values, numbers only, the first condition's as SBML's.
    let categorical: BTreeSet<&str> = protocol
        .covariates
        .iter()
        .filter(|c| matches!(c.value, DeclaredValueType::Categorical { .. }))
        .map(|c| c.id.as_str())
        .collect();
    let read: BTreeSet<String> = plan.covariate_ids().into_iter().map(|id| id.0).collect();
    if let Some(id) = read.iter().find(|id| categorical.contains(id.as_str())) {
        return Err(format!(
            "the model reads the categorical covariate `{id}`, and SBML holds numbers"
        ));
    }
    let mut defaults: BTreeMap<String, f64> = BTreeMap::new();
    let mut values: BTreeMap<String, BTreeMap<String, f64>> = BTreeMap::new();
    for condition in &protocol.conditions {
        let mut numeric = BTreeMap::new();
        for (id, value) in &condition.values {
            if !read.contains(id) {
                continue;
            }
            let SeriesValue::Number(v) = value else {
                return Err(format!(
                    "condition {}'s value of `{id}` is a level, and SBML holds numbers",
                    condition.id
                ));
            };
            defaults.entry(id.clone()).or_insert(*v);
            numeric.insert(id.clone(), *v);
        }
        values.insert(condition.id.clone(), numeric);
    }

    let package_json = serde_json::to_value(package).map_err(|e| e.to_string())?;
    let sbml = export_sbml(
        &package_json,
        &SbmlExportRequest {
            // Its lossy entries join this certificate and are refused below with the rest.
            allow_lossy: true,
            covariates: defaults.clone(),
        },
    )?;
    entries.extend(sbml.certificate.entries.iter().cloned());
    let mut lossy = |construct: String, explanation: String| {
        entries.push(TranslationEntry {
            construct,
            class: TranslationClass::Lossy,
            explanation,
        });
    };

    let endpoint_target = |endpoint: &str| -> Result<String, String> {
        let declared = package
            .scientific_model
            .endpoints
            .iter()
            .find(|e| e.id.0 == endpoint)
            .ok_or_else(|| format!("the protocol requests the undeclared endpoint {endpoint}"))?;
        Ok(match &declared.prediction {
            PredictionSource::Output { id } => format!(
                "/sbml:sbml/sbml:model/sbml:listOfParameters/sbml:parameter[@id='{}']",
                id.0
            ),
            PredictionSource::Compartment { id } => format!(
                "/sbml:sbml/sbml:model/sbml:listOfSpecies/sbml:species[@id='{}']",
                sbml.species
                    .get(&id.0)
                    .cloned()
                    .unwrap_or_else(|| id.0.clone())
            ),
            PredictionSource::CentralConcentration => {
                return Err(format!(
                    "endpoint {endpoint} predicts a central concentration, which only a \
                     closed-form kernel has"
                ))
            }
        })
    };

    let (kisao_id, kisao_name) = kisao(&request.solver, exponential);
    let tolerances = request.solver.tolerances;
    let mut models = String::new();
    let mut simulations = String::new();
    let mut tasks = String::new();
    let mut generators = String::new();
    let mut outputs = String::new();
    let mut records: Vec<ExperimentRecord> = Vec::new();
    let model_entry = |id: &str, name: &str, condition: &str, models: &mut String| {
        let _ = write!(
            models,
            "<model id=\"{id}\" name=\"{}\" language=\"{SBML_LANGUAGE}\" source=\"{MODEL_FILE}\">",
            escape(name)
        );
        let changes = &values[condition];
        if !changes.is_empty() {
            models.push_str("<listOfChanges>");
            for (covariate, value) in changes {
                let _ = write!(
                    models,
                    "<changeAttribute target=\"/sbml:sbml/sbml:model/sbml:listOfParameters/\
                     sbml:parameter[@id='{covariate}']/@value\" newValue=\"{value:?}\"/>"
                );
            }
            models.push_str("</listOfChanges>");
        }
        models.push_str("</model>\n");
    };
    let generator = |id: &str, name: &str, variable: &str, task: &str, generators: &mut String| {
        let _ = writeln!(
            generators,
            "<dataGenerator id=\"{id}\" name=\"{}\"><listOfVariables><variable id=\"{id}_v\" \
             {variable} taskReference=\"{task}\"/></listOfVariables><math \
             xmlns=\"http://www.w3.org/1998/Math/MathML\"><ci>{id}_v</ci></math></dataGenerator>",
            escape(name)
        );
    };

    for (index, experiment) in protocol.experiments.iter().enumerate() {
        let eid = format!("e{index}_{}", sid_of(&experiment.id));
        let mut record = ExperimentRecord {
            experiment: experiment.id.clone(),
            condition: experiment.condition.clone(),
            time_course: None,
            steady_state: None,
            not_written: Vec::new(),
        };
        let mut omit = |what: String, record: &mut ExperimentRecord| {
            lossy(format!("experiment {}", experiment.id), what.clone());
            record.not_written.push(what);
        };
        if let Some(intervention) = experiment
            .interventions
            .iter()
            .find(|i| matches!(i.action, Action::Dose { .. } | Action::Reset { .. }))
        {
            let what = match intervention.action {
                Action::Dose { .. } => "a dose",
                _ => "a reset",
            };
            omit(
                format!(
                    "{what} at {}: SED-ML Level 1 Version 5 states no dose, and a state change \
                     needs a repeated task this export does not write, so the experiment is not \
                     written",
                    intervention.time
                ),
                &mut record,
            );
            records.push(record);
            continue;
        }
        match &experiment.initial_state {
            InitialStatePolicy::Declared => {
                let course = time_course(
                    experiment,
                    &eid,
                    &endpoint_target,
                    (kisao_id, tolerances.rtol, tolerances.atol),
                    &mut simulations,
                    &mut tasks,
                    &mut outputs,
                    &mut generators,
                    &generator,
                );
                match course {
                    Ok(course) => {
                        model_entry(
                            &format!("{eid}_model"),
                            &format!(
                                "experiment {} under condition {}",
                                experiment.id, experiment.condition
                            ),
                            &experiment.condition,
                            &mut models,
                        );
                        record.time_course = Some(course);
                    }
                    Err(why) => omit(
                        format!("its time course is not written: {why}"),
                        &mut record,
                    ),
                }
            }
            InitialStatePolicy::Equilibrated(equilibration) => {
                let method = match equilibration.method {
                    EquilibrationMethod::Newton => Some(("newton", "KISAO:0000408")),
                    EquilibrationMethod::Auto => Some(("auto", "KISAO:0000630")),
                    EquilibrationMethod::Integrate => None,
                };
                match (method, &equilibration.assignment) {
                    (None, _) => omit(
                        "its start is the end of an integration of declared length, which a \
                         steady state is not; nothing of it is written"
                            .into(),
                        &mut record,
                    ),
                    (Some(_), Some(assignment)) => omit(
                        format!(
                            "it equilibrates from the state assignment {assignment}, which a \
                             SED-ML model change does not state; nothing of it is written"
                        ),
                        &mut record,
                    ),
                    (Some((name, term)), None) => {
                        let condition = equilibration
                            .pre_condition
                            .clone()
                            .unwrap_or_else(|| experiment.condition.clone());
                        let task = format!("{eid}_steady_task");
                        let simulation = format!("{eid}_steady");
                        let report = format!("{eid}_steady_report");
                        model_entry(
                            &format!("{eid}_steady_model"),
                            &format!(
                                "experiment {}'s equilibrium under condition {condition}",
                                experiment.id
                            ),
                            &condition,
                            &mut models,
                        );
                        let iterations = equilibration
                            .max_iterations
                            .map(|n| {
                                format!(
                                    "<listOfAlgorithmParameters><algorithmParameter \
                                     kisaoID=\"KISAO:0000486\" value=\"{n}\"/></listOfAlgorithmParameters>"
                                )
                            })
                            .unwrap_or_default();
                        let _ = writeln!(
                            simulations,
                            "<steadyState id=\"{simulation}\"><algorithm kisaoID=\"{term}\">\
                             {iterations}</algorithm></steadyState>"
                        );
                        let _ = writeln!(
                            tasks,
                            "<task id=\"{task}\" modelReference=\"{eid}_steady_model\" \
                             simulationReference=\"{simulation}\"/>"
                        );
                        let mut states = Vec::new();
                        let mut sets = String::new();
                        for (k, (state, species)) in sbml.species.iter().enumerate() {
                            let id = format!("{eid}_root{k}");
                            generator(
                                &id,
                                state,
                                &format!(
                                    "target=\"/sbml:sbml/sbml:model/sbml:listOfSpecies/\
                                     sbml:species[@id='{species}']\""
                                ),
                                &task,
                                &mut generators,
                            );
                            let set = format!("{id}_set");
                            let _ = write!(
                                sets,
                                "<dataSet id=\"{set}\" label=\"{}\" dataReference=\"{id}\"/>",
                                escape(state)
                            );
                            states.push((state.clone(), set));
                        }
                        let _ = writeln!(
                            outputs,
                            "<report id=\"{report}\" name=\"{}\"><listOfDataSets>{sets}\
                             </listOfDataSets></report>",
                            escape(&format!("{} equilibrium", experiment.id))
                        );
                        record.steady_state = Some(SteadyStateRecord {
                            task,
                            report,
                            condition,
                            method: name.into(),
                            kisao: term.into(),
                            residual_tolerance: equilibration.residual_tolerance,
                            absolute_floor: equilibration.absolute_floor,
                            states,
                        });
                        omit(
                            "its time course from the equilibrium is not written: chaining a \
                             steady state into a time course needs a repeated task this export \
                             does not write"
                                .into(),
                            &mut record,
                        );
                    }
                }
            }
        }
        records.push(record);
    }
    if records
        .iter()
        .all(|r| r.time_course.is_none() && r.steady_state.is_none())
    {
        return Err("no experiment of the protocol has a task SED-ML states here".into());
    }
    let lossy_entries: Vec<&TranslationEntry> = entries
        .iter()
        .filter(|e| matches!(e.class, TranslationClass::Lossy))
        .collect();
    if !lossy_entries.is_empty() && !request.allow_lossy {
        return Err(format!(
            "the export is lossy ({}); pass --allow-lossy to accept it",
            lossy_entries
                .iter()
                .map(|e| format!("{}: {}", e.construct, e.explanation))
                .collect::<Vec<_>>()
                .join("; ")
        ));
    }

    let mut sedml = format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<sedML xmlns=\"{SEDML_NAMESPACE}\" \
         xmlns:sbml=\"{SBML_NAMESPACE}\" level=\"1\" version=\"5\">\n"
    );
    for (list, body) in [
        ("listOfModels", &models),
        ("listOfSimulations", &simulations),
        ("listOfTasks", &tasks),
        ("listOfDataGenerators", &generators),
        ("listOfOutputs", &outputs),
    ] {
        let _ = writeln!(sedml, "<{list}>\n{body}</{list}>");
    }
    sedml.push_str("</sedML>\n");

    let package_bytes = serde_json::to_vec_pretty(&package_json).map_err(|e| e.to_string())?;
    let protocol_bytes = serde_json::to_vec_pretty(protocol).map_err(|e| e.to_string())?;
    let mut files: Vec<(&str, Vec<u8>)> = vec![
        (MODEL_FILE, sbml.document.into_bytes()),
        (SEDML_FILE, sedml.into_bytes()),
        (PACKAGE_FILE, package_bytes.clone()),
        (PROTOCOL_FILE, protocol_bytes),
    ];
    let provenance = OmexProvenance {
        schema_version: OMEX_PROVENANCE_SCHEMA.into(),
        mantra_version: env!("CARGO_PKG_VERSION").into(),
        sedml: [1, 5],
        sbml: [3, 2],
        kisao_commit: KISAO_COMMIT.into(),
        files: files
            .iter()
            .map(|(name, bytes)| ((*name).to_string(), sha256(bytes)))
            .collect(),
        inputs: request.inputs.clone(),
        solver: SolverStatement {
            method: method_name(request.solver.value_only),
            backend: if exponential {
                "matrix_exponential"
            } else {
                "integrator"
            }
            .into(),
            kisao: kisao_id.into(),
            kisao_name: kisao_name.into(),
            relative_tolerance: tolerances.rtol,
            absolute_tolerance: tolerances.atol,
        },
        experiments: records,
        entries: entries.clone(),
    };
    files.push((
        PROVENANCE_FILE,
        serde_json::to_vec_pretty(&provenance).map_err(|e| e.to_string())?,
    ));
    let manifest = manifest(&files);
    let mut members: Vec<(&str, &[u8])> = vec![("manifest.xml", manifest.as_bytes())];
    members.extend(files.iter().map(|(name, bytes)| (*name, bytes.as_slice())));
    let archive = stored_zip(&members)?;
    Ok(OmexExport {
        certificate: TranslationCertificate {
            adapter: OMEX_EXPORT_ADAPTER.into(),
            adapter_version: env!("CARGO_PKG_VERSION").into(),
            source_hash: format!("sha256:{}", sha256(&package_bytes)),
            destination_hash: Some(format!("sha256:{}", sha256(&archive))),
            entries,
            lossy_approved: request.allow_lossy,
        },
        archive,
        provenance,
    })
}

/// One experiment's time course: its simulation, task, data generators and report.
#[allow(clippy::too_many_arguments)]
fn time_course(
    experiment: &Experiment,
    eid: &str,
    endpoint_target: &dyn Fn(&str) -> Result<String, String>,
    (term, rtol, atol): (&str, f64, f64),
    simulations: &mut String,
    tasks: &mut String,
    outputs: &mut String,
    generators: &mut String,
    generator: &dyn Fn(&str, &str, &str, &str, &mut String),
) -> Result<TimeCourseRecord, String> {
    let start = experiment
        .interventions
        .iter()
        .find(|i| matches!(i.action, Action::StateStart))
        .map_or(0.0, |i| i.time);
    let mut times: Vec<f64> = experiment
        .outputs
        .iter()
        .flat_map(|o| o.times.iter().copied())
        .collect();
    times.sort_by(f64::total_cmp);
    times.dedup();
    let (Some(&first), Some(&last)) = (times.first(), times.last()) else {
        return Err("it declares no output time".into());
    };
    // A grid must take a step: a single output time is reached from the state start.
    let output_start = if first == last { start } else { first };
    let (steps, _) = grid(output_start, &times)?;
    let targets: Vec<String> = experiment
        .outputs
        .iter()
        .map(|o| endpoint_target(&o.endpoint))
        .collect::<Result<_, _>>()?;
    let task = format!("{eid}_task");
    let simulation = format!("{eid}_course");
    let report = format!("{eid}_report");
    let _ = writeln!(
        simulations,
        "<uniformTimeCourse id=\"{simulation}\" initialTime=\"{start:?}\" \
         outputStartTime=\"{output_start:?}\" outputEndTime=\"{last:?}\" \
         numberOfSteps=\"{steps}\"><algorithm kisaoID=\"{term}\"><listOfAlgorithmParameters>\
         <algorithmParameter kisaoID=\"KISAO:0000209\" value=\"{rtol:?}\"/><algorithmParameter \
         kisaoID=\"KISAO:0000211\" value=\"{atol:?}\"/></listOfAlgorithmParameters></algorithm>\
         </uniformTimeCourse>"
    );
    let _ = writeln!(
        tasks,
        "<task id=\"{task}\" modelReference=\"{eid}_model\" simulationReference=\"{simulation}\"/>"
    );
    let time_id = format!("{eid}_time");
    generator(
        &time_id,
        "time",
        "symbol=\"urn:sedml:symbol:time\"",
        &task,
        generators,
    );
    let mut sets =
        format!("<dataSet id=\"{time_id}_set\" label=\"time\" dataReference=\"{time_id}\"/>");
    let mut records = Vec::new();
    for (k, (output, target)) in experiment.outputs.iter().zip(&targets).enumerate() {
        let id = format!("{eid}_y{k}");
        generator(
            &id,
            &output.endpoint,
            &format!("target=\"{target}\""),
            &task,
            generators,
        );
        let set = format!("{id}_set");
        let _ = write!(
            sets,
            "<dataSet id=\"{set}\" label=\"{}\" dataReference=\"{id}\"/>",
            escape(&output.endpoint)
        );
        let (_, rows) = grid(output_start, &output.times)?;
        records.push(OutputRecord {
            endpoint: output.endpoint.clone(),
            data_set: set,
            rows: output.times.iter().copied().zip(rows).collect(),
        });
    }
    let _ = writeln!(
        outputs,
        "<report id=\"{report}\" name=\"{}\"><listOfDataSets>{sets}</listOfDataSets></report>",
        escape(&experiment.id)
    );
    Ok(TimeCourseRecord {
        task,
        report,
        initial_time: start,
        output_start_time: output_start,
        output_end_time: last,
        number_of_steps: steps,
        outputs: records,
    })
}

fn manifest(files: &[(&str, Vec<u8>)]) -> String {
    let mut text = String::from(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<omexManifest \
         xmlns=\"http://identifiers.org/combine.specifications/omex-manifest\">\n<content \
         location=\".\" format=\"http://identifiers.org/combine.specifications/omex\"/>\n<content \
         location=\"./manifest.xml\" \
         format=\"http://identifiers.org/combine.specifications/omex-manifest\"/>\n",
    );
    for (name, _) in files {
        let (format, master) = match *name {
            MODEL_FILE => (
                "http://identifiers.org/combine.specifications/sbml.level-3.version-2",
                "",
            ),
            SEDML_FILE => (
                "http://identifiers.org/combine.specifications/sed-ml.level-1.version-5",
                " master=\"true\"",
            ),
            _ => ("http://purl.org/NET/mediatypes/application/json", ""),
        };
        let _ = writeln!(
            text,
            "<content location=\"./{name}\" format=\"{format}\"{master}/>"
        );
    }
    text.push_str("</omexManifest>\n");
    text
}

/// A ZIP archive of stored (uncompressed) members with fixed timestamps, so the same members
/// give the same bytes.
fn stored_zip(members: &[(&str, &[u8])]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut central = Vec::new();
    // 1980-01-01 00:00, the earliest DOS date.
    let (time, date) = (0u16, 0x0021u16);
    let small = |n: usize| u32::try_from(n).map_err(|_| "an archive member past 4 GiB".to_string());
    for (name, bytes) in members {
        let offset = small(out.len())?;
        let crc = crc32fast::hash(bytes);
        let size = small(bytes.len())?;
        let name_len = u16::try_from(name.len()).map_err(|_| "a member name too long")?;
        let header = |signature: u32, central_entry: bool| {
            let mut h = Vec::new();
            h.extend_from_slice(&signature.to_le_bytes());
            if central_entry {
                h.extend_from_slice(&20u16.to_le_bytes());
            }
            h.extend_from_slice(&20u16.to_le_bytes());
            h.extend_from_slice(&0x0800u16.to_le_bytes());
            h.extend_from_slice(&0u16.to_le_bytes());
            h.extend_from_slice(&time.to_le_bytes());
            h.extend_from_slice(&date.to_le_bytes());
            h.extend_from_slice(&crc.to_le_bytes());
            h.extend_from_slice(&size.to_le_bytes());
            h.extend_from_slice(&size.to_le_bytes());
            h.extend_from_slice(&name_len.to_le_bytes());
            h.extend_from_slice(&0u16.to_le_bytes());
            h
        };
        out.extend(header(0x0403_4b50, false));
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(bytes);
        let mut entry = header(0x0201_4b50, true);
        entry.extend_from_slice(&0u16.to_le_bytes()); // comment
        entry.extend_from_slice(&0u16.to_le_bytes()); // disk
        entry.extend_from_slice(&0u16.to_le_bytes()); // internal attributes
        entry.extend_from_slice(&0u32.to_le_bytes()); // external attributes
        entry.extend_from_slice(&offset.to_le_bytes());
        entry.extend_from_slice(name.as_bytes());
        central.extend(entry);
    }
    let directory_offset = small(out.len())?;
    let directory_size = small(central.len())?;
    let count = u16::try_from(members.len()).map_err(|_| "too many archive members")?;
    out.extend(central);
    out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&directory_size.to_le_bytes());
    out.extend_from_slice(&directory_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_grid_is_the_coarsest_holding_every_decimal_time() {
        let (steps, rows) = grid(0.25, &[0.25, 0.5, 1.0, 48.0]).unwrap();
        assert_eq!((steps, rows), (191, vec![0, 1, 3, 191]));
        let (steps, rows) = grid(0.0, &[0.1, 0.3]).unwrap();
        assert_eq!((steps, rows), (3, vec![1, 3]));
        assert_eq!(decimal(1.5e-3), Some((15, 4)));
        assert_eq!(decimal(2e3), Some((2000, 0)));
        assert!(grid(0.0, &[1.0, 1e9 + 1e-3])
            .unwrap_err()
            .contains("no uniform grid of at most"));
    }
}

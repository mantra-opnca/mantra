//! Issue #50, Tier 8: the population screening campaign of `validation/population_screening/`.
//!
//! For every scenario of the protocol (`protocol.json`), every information level and every
//! replicate: a truth package and a base package are built from the authoring templates through
//! the typed operations, a population is simulated from the truth with keyed seeds (subject
//! random effects from the truth's Omega, residual noise from its error model; a generator of
//! its own, not the engine's simulation report), and the screening runs in process from the
//! base over the scenario's declared candidate space. Every planned replicate is kept in every
//! denominator. The three policies' outcomes, the truth candidate's own fit and the predictive
//! evidence are summarised per scenario, information level and policy with Wilson intervals,
//! and the full tier's preregistered limits are evaluated and recorded as met or not.
//!
//! ```text
//! cargo run --release -p mantra-screening --example population_screening_study -- --mode smoke|full|pilot
//! ```
//!
//! Writes `validation/population_screening/reports/study{_smoke}.json`, or under `--mode pilot`
//! (the tier the protocol declares for fixing a version 3 threshold on seeds of its own)
//! `reports/pilot_v3.json` (`--mode pilot_v4`: `reports/pilot_v4.json`; `--mode diagnostic_v5` and
//! `--mode pilot_v5`: `reports/diagnostic_v5.json` and `reports/pilot_v5.json`; `--mode screen`, the
//! sixteenth amendment's tier for predicting a campaign before it is run: `reports/screen.json`;
//! `--mode pilot_v6`: `reports/pilot_v6.json`).

#[path = "../../support/evidence_provenance.rs"]
mod evidence_provenance;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use mantra_authoring::{
    apply_operations, templates::TEMPLATES, Gate, NewParameter, TransformOperation,
};
use mantra_data::{
    compile_event_document, load_event_document, CanonicalEventDocument, SegmentedPopulation,
};
use mantra_engine::rng::KeyedRng;
use mantra_engine::{simulate_subject, PredictionRecordState};
use mantra_fit::metric_spectrum::EigenvalueSign;
use mantra_fit::{OptimizerKind, ParameterUncertaintyRequest};
use mantra_geometry::GeometryRequest;
use mantra_identifiability::{
    AssessmentMode, IdentifiabilityRequest, OperatorSpec, IDENTIFIABILITY_REQUEST_SCHEMA,
};
use mantra_model::{
    load_model_package, MarginalApproximation, ModelPackage, ParameterRole, RuntimePolicy,
};
use mantra_project::comparison::block_covariance;
use mantra_screening::{
    screen, Arm as StabilityArm, ArmDeclaration, Axis, BaseDeclaration, BaselinePolicy,
    CatalogReference, Construct, DataBindingIdentity, DecisionOutcome, EquivalenceClass,
    ExtensionEquivalence, FitRequest, HeldOutSpec, IndeterminacyReason, LocalGeometrySpec,
    Maturity, MultistartSpec, NpdeSpec, ObjectiveSpec, PolicyDecision, PolicySpec,
    PopulationGeometrySpec, PopulationPoint, PredictiveProtocol, Proposal, Proposals,
    ReferenceChoice, Runtime, ScreeningReport, ScreeningRequest, SearchPlan, StabilityArmRule,
    StabilitySpec, CATALOG_V1_ID, POLICY_ID, SCREENING_REQUEST_SCHEMA,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

// ---- the protocol ---------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize)]
struct Protocol {
    schema_version: String,
    /// The policies reported per cell, by `id/version`. Every `population_screening_policy/N`
    /// is decided with its stability arms on the same screening report (`decide_all` is pure);
    /// the request's main policy is the highest listed version, the others are recomputed.
    policies: Vec<String>,
    /// Dated additions to the protocol that changed no limit (a policy version added after a
    /// run); echoed into the report and held by the verifier.
    #[serde(default)]
    #[allow(dead_code)]
    amendments: Vec<Value>,
    tiers: BTreeMap<String, Tier>,
    seeds: Seeds,
    request: RequestSettings,
    scenarios: Vec<Scenario>,
    /// The graduation criterion (eighth amendment): `criterion.limits` is `every` (every limit)
    /// or `attainable` (every limit at least one evaluated policy meets, the baselines among
    /// them); `criterion.false_certainty_reference` names the policy whose false certainty a
    /// graduating one may not exceed on any scenario. Absent: `every`, against `objective_only/1`.
    /// Since the eleventh amendment `criterion.false_certainty: preregistered_ceilings` makes the
    /// scenarios' false-certainty ceilings (counted limits already) the whole condition, and the
    /// comparison with `criterion.false_certainty_reported_against` is reported, not required.
    #[serde(default)]
    graduation: Option<Value>,
}

/// One policy's graduation under a criterion.
#[derive(Debug, Clone, Serialize)]
struct Graduation {
    policy: String,
    limits_counted: usize,
    limits_met: usize,
    false_certainty_no_higher_than_reference: bool,
    graduates: bool,
}

/// Graduation of every geometric policy under `limits_rule` (`every` or `attainable`): every
/// counted limit met, and, where `relative`, a false certainty no higher than the reference's on
/// every scenario (reported either way).
fn graduation(
    limits: &[LimitOutcome],
    limits_rule: &str,
    reference: &str,
    relative: bool,
) -> Vec<Graduation> {
    let attainable = |l: &LimitOutcome| {
        limits
            .iter()
            .any(|o| o.scenario == l.scenario && o.limit == l.limit && o.met)
    };
    let worst_false_certainty = |policy: &str, scenario: &str| {
        limits
            .iter()
            .filter(|l| {
                l.policy == policy && l.scenario == scenario && l.limit == "false_certainty_ceiling"
            })
            .map(|l| l.value)
            .fold(0.0, f64::max)
    };
    let mut policies: Vec<&str> = limits
        .iter()
        .map(|l| l.policy.as_str())
        .filter(|p| p.starts_with(POLICY_ID))
        .collect();
    policies.dedup();
    policies.sort();
    policies.dedup();
    policies
        .into_iter()
        .map(|policy| {
            let counted: Vec<&LimitOutcome> = limits
                .iter()
                .filter(|l| l.policy == policy)
                .filter(|l| limits_rule == "every" || attainable(l))
                .collect();
            let met = counted.iter().filter(|l| l.met).count();
            let mut scenarios: Vec<&str> = limits.iter().map(|l| l.scenario.as_str()).collect();
            scenarios.sort();
            scenarios.dedup();
            let no_higher = scenarios.iter().all(|scenario| {
                worst_false_certainty(policy, scenario)
                    <= worst_false_certainty(reference, scenario)
            });
            Graduation {
                policy: policy.to_string(),
                limits_counted: counted.len(),
                limits_met: met,
                false_certainty_no_higher_than_reference: no_higher,
                graduates: met == counted.len() && (no_higher || !relative),
            }
        })
        .collect()
}

/// `N`, `N@threshold` (version 3 at a population-separation threshold, the version 3 pilot's
/// variants), `N@rule` (version 4 at a stability arm rule, the version 4 pilot's variants) or
/// `N@rule@band` (version 5 at a stability arm rule and a nested extension band) or
/// `N@rule@band@coefficient@sd` (version 6, with its extension equivalence margins).
fn parse_policy_version(word: &str) -> (u32, Option<f64>) {
    let variant = parse_policy_variant(word);
    (variant.version, variant.threshold)
}

struct PolicyVariant {
    version: u32,
    threshold: Option<f64>,
    rule: Option<StabilityArmRule>,
    band: Option<f64>,
    equivalence: Option<ExtensionEquivalence>,
}

fn parse_policy_variant(word: &str) -> PolicyVariant {
    let mut parts = word.split('@');
    let version: u32 = parts
        .next()
        .unwrap()
        .parse()
        .unwrap_or_else(|_| panic!("policy version {word}"));
    let mut variant = PolicyVariant {
        version,
        threshold: None,
        rule: None,
        band: None,
        equivalence: None,
    };
    let mut numbers = Vec::new();
    for setting in parts {
        match setting.parse::<f64>() {
            Ok(value) => numbers.push(value),
            Err(_) => variant.rule = Some(arm_rule_of(setting)),
        }
    }
    // Numbers in order: version 5's band and version 6's two margins after it, or an earlier
    // version's separation threshold.
    match (version, numbers.as_slice()) {
        (v, []) if v >= 5 => {}
        (v, [band]) if v >= 5 => variant.band = Some(*band),
        (v, [band, coefficient, sd]) if v >= 6 => {
            variant.band = Some(*band);
            variant.equivalence = Some(ExtensionEquivalence {
                coefficient_margin: *coefficient,
                standard_deviation_margin: *sd,
            });
        }
        (v, [threshold]) if v < 5 => variant.threshold = Some(*threshold),
        (_, []) => {}
        _ => panic!("policy variant {word}"),
    }
    variant
}

fn arm_rule_of(word: &str) -> StabilityArmRule {
    serde_json::from_value(json!(word)).unwrap_or_else(|_| panic!("stability arm rule {word}"))
}

/// The versions of the main policy a protocol lists, parsed from `population_screening_policy/N`.
fn main_policy_versions(policies: &[String]) -> Vec<u32> {
    let prefix = format!("{POLICY_ID}/");
    let versions: Vec<u32> = policies
        .iter()
        .filter_map(|name| name.strip_prefix(&prefix))
        .map(|v| {
            let version = parse_policy_version(v).0;
            assert!(
                mantra_screening::PolicyPreset::from_number(version).is_some(),
                "protocol lists {POLICY_ID}/{version}, which names no preset of this build"
            );
            version
        })
        .collect();
    assert!(!versions.is_empty(), "protocol lists no {POLICY_ID}");
    versions
}

#[derive(Debug, Clone, Deserialize)]
struct Tier {
    replicates: usize,
    information: Vec<Information>,
    scenarios: Vec<String>,
    /// A tier with seeds of its own (the version 3 pilot), disjoint from the campaign's.
    #[serde(default)]
    seeds: Option<Seeds>,
    /// A tier that reports other policies than the protocol's (the pilot's thresholds, as
    /// `population_screening_policy/3@<threshold>`).
    #[serde(default)]
    policies: Option<Vec<String>>,
}

#[derive(Debug, Clone, Copy, Deserialize, Serialize, PartialEq)]
struct Information {
    subjects: usize,
    samples: usize,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
struct Seeds {
    truth: u64,
    screening_folds: u64,
    screening_npde: u64,
    screening_multistart: u64,
}

#[derive(Debug, Clone, Deserialize)]
struct RequestSettings {
    objective_margin: f64,
    separation_threshold: f64,
    folds: usize,
    npde_replicates: usize,
    multistart_starts: usize,
    multistart_chart_radius: f64,
    max_iterations: usize,
    /// Version 3's threshold on the first-order marginal-law separation (seventh amendment).
    #[serde(default)]
    population_separation_threshold: Option<f64>,
    /// Version 4's stability arm rule, once the protocol preregisters one.
    #[serde(default)]
    stability_arm_rule: Option<String>,
    /// Version 5's nested extension band, once the protocol preregisters one.
    #[serde(default)]
    nested_extension_band: Option<f64>,
    /// Version 6's extension equivalence margins, once the protocol preregisters them.
    #[serde(default)]
    extension_equivalence: Option<ExtensionEquivalence>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
struct Scenario {
    id: String,
    family: String,
    truth: String,
    space: BTreeMap<String, Vec<String>>,
    truth_tuple: BTreeMap<String, String>,
    equivalence_class: Option<ClassSpec>,
    limits: BTreeMap<String, f64>,
    /// The fixture's intended-use summary (fourth amendment): the quantity a downstream decision
    /// would read from a fitted candidate, simulated from every fitted candidate at the typical
    /// subject and compared across the retained set.
    #[serde(default)]
    intended_use: Option<IntendedUse>,
    /// The observation schedule's spacing over the day (fifth amendment): `even` (the default)
    /// or `log_spaced`.
    #[serde(default)]
    schedule: Schedule,
    /// A lower limit of quantification (ninth amendment): a simulated value below it is a
    /// censored record (`censored_observation` with `lloq`), never dropped or imputed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    lloq: Option<f64>,
    /// A time-invariant covariate drawn per subject, uniformly between its bounds, by a keyed
    /// draw (ninth amendment).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    covariate: Option<CovariateDesign>,
    /// Doses every 24 h, each an occasion with the information level's samples between it and
    /// the next (ninth amendment); one dose where absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    doses: Option<usize>,
    /// The catalog the scenario's requests pin (ninth amendment); version 1 where absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    catalog_version: Option<u32>,
    /// The candidate a negative challenge must not prefer (ninth amendment), by its tuple.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    negative_tuple: Option<BTreeMap<String, String>>,
    /// The information operator of the geometry stages' assessments, where the scenario's data
    /// need another than the eta-zero expected information (ninth amendment): censored records
    /// are scored exactly only by the Monte Carlo operator, through the likelihood's tail.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    information_operator: Option<OperatorSpec>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
struct CovariateDesign {
    id: String,
    unit: String,
    lower: f64,
    upper: f64,
}

/// The data design of a scenario, as the generator reads it.
#[derive(Debug, Clone, Copy)]
struct Design<'a> {
    oral: bool,
    kind: Schedule,
    lloq: Option<f64>,
    covariate: Option<&'a CovariateDesign>,
    doses: usize,
}

impl Scenario {
    fn design(&self, oral: bool) -> Design<'_> {
        Design {
            oral,
            kind: self.schedule,
            lloq: self.lloq,
            covariate: self.covariate.as_ref(),
            doses: self.doses.unwrap_or(1),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "snake_case")]
enum Schedule {
    #[default]
    Even,
    LogSpaced,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
struct ClassSpec {
    id: String,
    members: Vec<BTreeMap<String, String>>,
    /// The generator's reason, as the request's equivalence class carries it; the campaign's
    /// first class keeps the wording it was declared with.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    rationale: Option<String>,
    /// The information levels the class is declared at (fifth amendment): the class enters the
    /// screening request and the ambiguous scoring applies only in those cells, and the
    /// scenario is scored as recoverable by its truth tuple elsewhere. Absent: every cell.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    declared_at: Option<Vec<Information>>,
}

impl ClassSpec {
    fn applies_at(&self, information: Information) -> bool {
        self.declared_at
            .as_ref()
            .is_none_or(|levels| levels.contains(&information))
    }
}

/// The scenario's class where it is declared at `information`.
fn class_at(scenario: &Scenario, information: Information) -> Option<&ClassSpec> {
    scenario
        .equivalence_class
        .as_ref()
        .filter(|c| c.applies_at(information))
}

/// `typical_concentration`: the typical subject's (eta zero) predicted concentration at
/// `time_h` after one dose of `dose_mg` by `route` (`iv` or `extravascular`).
#[derive(Debug, Clone, Deserialize, Serialize)]
struct IntendedUse {
    summary: String,
    time_h: f64,
    dose_mg: f64,
    route: String,
    /// The retained set's envelope is `[minimum / factor, maximum * factor]`.
    #[serde(default = "default_envelope_factor")]
    envelope_factor: f64,
    /// The typical subject's covariate values, where the scenario has a covariate (ninth
    /// amendment).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    covariates: BTreeMap<String, f64>,
}

fn default_envelope_factor() -> f64 {
    1.1
}

// ---- arguments ---------------------------------------------------------------------------------

fn parse_args() -> (String, PathBuf, PathBuf, Option<PathBuf>) {
    let args: Vec<String> = std::env::args().collect();
    let mut mode = "full".to_string();
    let mut output = None;
    let mut generate = None;
    let mut protocol = root().join("validation/population_screening/protocol.json");
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" => {
                mode = args[i + 1].clone();
                i += 2;
            }
            "--generate" => {
                generate = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--output" => {
                output = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--protocol" => {
                protocol = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            _ => i += 1,
        }
    }
    assert!(
        [
            "smoke",
            "full",
            "pilot",
            "pilot_v4",
            "diagnostic_v5",
            "pilot_v5",
            "screen",
            "pilot_v6"
        ]
        .contains(&mode.as_str()),
        "--mode expects smoke|full|pilot|pilot_v4|diagnostic_v5|pilot_v5|screen|pilot_v6"
    );
    let output = output.unwrap_or_else(|| {
        root()
            .join("validation/population_screening/reports")
            .join(match mode.as_str() {
                "smoke" => "study_smoke.json",
                "pilot" => "pilot_v3.json",
                "pilot_v4" => "pilot_v4.json",
                "diagnostic_v5" => "diagnostic_v5.json",
                "pilot_v5" => "pilot_v5.json",
                "screen" => "screen.json",
                "pilot_v6" => "pilot_v6.json",
                _ => "study.json",
            })
    });
    (mode, output, protocol, generate)
}

/// `--generate DIR`: for every scenario of the tier, its truth and base packages, and for every
/// information level the first replicate's events, written for a design check or an external
/// tool; no screening runs.
fn generate_only(dir: &Path, protocol: &Protocol, tier: &Tier) {
    std::fs::create_dir_all(dir).unwrap();
    for id in &tier.scenarios {
        let scenario = protocol.scenarios.iter().find(|s| s.id == *id).unwrap();
        let built = build(scenario);
        std::fs::write(dir.join(format!("{id}.truth.model.json")), &built.truth).unwrap();
        std::fs::write(dir.join(format!("{id}.base.model.json")), &built.base).unwrap();
        let truth = load_model_package(&built.truth).unwrap().package;
        for information in &tier.information {
            let events = generate(
                &truth,
                scenario.design(built.oral),
                *information,
                id,
                0,
                tier.seeds.as_ref().unwrap_or(&protocol.seeds).truth,
            );
            std::fs::write(
                dir.join(format!(
                    "{id}_{}x{}_0.events.json",
                    information.subjects, information.samples
                )),
                serde_json::to_vec_pretty(&events).unwrap(),
            )
            .unwrap();
        }
    }
    eprintln!("wrote {}", dir.display());
}

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

// ---- packages ----------------------------------------------------------------------------------

fn template(name: &str) -> Vec<u8> {
    TEMPLATES
        .iter()
        .find(|t| t.name == name)
        .unwrap_or_else(|| panic!("no template {name}"))
        .bytes
        .as_bytes()
        .to_vec()
}

fn param(id: &str, value: f64, unit: &str) -> NewParameter {
    NewParameter {
        id: id.into(),
        value,
        unit: unit.into(),
        domain: "positive".into(),
    }
}

fn set(parameter: &str, value: f64) -> TransformOperation {
    TransformOperation::SetInitial {
        parameter: parameter.into(),
        value,
    }
}

fn transformed(base: &[u8], operations: &[TransformOperation]) -> Vec<u8> {
    apply_operations(base, operations, Gate::Compile)
        .unwrap_or_else(|e| panic!("{e}"))
        .bytes
}

fn add_peripheral(q: f64, vp: f64) -> TransformOperation {
    TransformOperation::AddPeripheral {
        individuals: None,
        clearance: param("Q", q, "L/h"),
        volume: param("VP", vp, "L"),
    }
}

fn add_second_peripheral(q: f64, vp: f64) -> TransformOperation {
    TransformOperation::AddPeripheral {
        individuals: None,
        clearance: param("Q2", q, "L/h"),
        volume: param("VP2", vp, "L"),
    }
}

fn residual(kind: &str) -> TransformOperation {
    let likelihood = match kind {
        "proportional" => json!({"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}),
        "additive" => json!({"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}),
        "combined" => {
            json!({"kind": "combined_normal", "sigma_add": "SIGMA_ADD", "sigma_prop": "SIGMA_PROP"})
        }
        other => panic!("residual {other}"),
    };
    TransformOperation::SetResidualError {
        endpoint: "DV".into(),
        likelihood,
        new_parameters: vec![],
    }
}

fn no_iiv_on(parameter: &str, individual: &str, effect: &str) -> Vec<TransformOperation> {
    vec![
        TransformOperation::SetExpression {
            individual: individual.into(),
            expression: serde_json::from_value(json!({"op": "fixed", "id": parameter})).unwrap(),
        },
        TransformOperation::RemoveRandomEffect {
            effect: effect.into(),
        },
    ]
}

fn covariance(row: &str, column: &str, value: f64) -> TransformOperation {
    TransformOperation::SetCovariance {
        row: row.into(),
        column: column.into(),
        value,
    }
}

/// Three fixed transit compartments (an Erlang input of shape 3) with mean transit time
/// `3 / ktr`, in place of the oral template's first-order depot: the component, the transit rate
/// with the template's absorption random effect, and the depot's rate removed.
fn transit_absorption(ktr: f64) -> Vec<TransformOperation> {
    vec![
        TransformOperation::AddParameter {
            id: "KTR".into(),
            value: ktr,
            unit: "1/h".into(),
            domain: serde_json::from_value(json!("positive")).unwrap(),
            role: ParameterRole::Structural,
        },
        TransformOperation::AddIndividual {
            id: "KTR_i".into(),
            unit: "1/h".into(),
            expression: serde_json::from_value(json!({
                "op": "multiply",
                "args": [{"op": "fixed", "id": "KTR"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_KA"}}]
            }))
            .unwrap(),
        },
        TransformOperation::SetComponent {
            component: serde_json::from_value(json!({
                "kind": "transit_absorption_linear", "id": "PK",
                "central_clearance": "CL_i", "central_volume": "V_i",
                "absorption": {"model": "transit", "rate": "KTR_i", "n": 3.0}
            }))
            .unwrap(),
        },
        TransformOperation::RemoveIndividual { id: "Ka_i".into() },
        TransformOperation::RemoveParameter { id: "Ka".into() },
    ]
}

fn no_iiv_on_ka() -> Vec<TransformOperation> {
    vec![
        TransformOperation::SetExpression {
            individual: "Ka_i".into(),
            expression: serde_json::from_value(json!({"op": "fixed", "id": "Ka"})).unwrap(),
        },
        TransformOperation::RemoveRandomEffect {
            effect: "ETA_KA".into(),
        },
    ]
}

/// The truth package, the base package, the truth's CL and V, whether the dose is oral, and the
/// proposals of the scenario's space.
struct Built {
    truth: Vec<u8>,
    base: Vec<u8>,
    truth_cl: f64,
    truth_v: f64,
    oral: bool,
    proposals: Proposals,
}

fn proposal(id: &str, mechanism: &str, rationale: &str, construct: Construct) -> Proposal {
    Proposal {
        id: id.into(),
        mechanism: mechanism.into(),
        rationale: rationale.into(),
        prespecified: true,
        construct,
        requires: vec![],
        excludes: vec![],
        required_data_support: vec![],
        base_mechanism: None,
    }
}

/// The base proposal of an axis, declaring what the base package is there so the nesting
/// places the base tuple (`population_screening_policy/2`).
fn base_of(id: &str, rationale: &str, base_mechanism: &str) -> Proposal {
    Proposal {
        base_mechanism: Some(base_mechanism.into()),
        ..proposal(id, "base", rationale, Construct::Base)
    }
}

fn ops(operations: Vec<TransformOperation>) -> Construct {
    Construct::Operations { operations }
}

// ---- the ninth amendment's packages -----------------------------------------------------------

/// A `generic_ode` one-compartment intravenous package observed through a concentration output
/// (`CONC = Central / V_i`), so every candidate built from it by `set_component` reads the same
/// endpoint and stays commensurate with it.
fn go_one_compartment(cl: f64, v: f64) -> Vec<u8> {
    let mut value: Value =
        serde_json::from_slice(&template("generic_ode_one_compartment")).unwrap();
    let model = &mut value["scientific_model"];
    model["interface"] = json!({"outputs": [{
        "id": "CONC", "unit": {"symbol": "mg/L"},
        "expression": {"op": "divide", "numerator": {"op": "state", "id": "Central"},
                       "denominator": {"op": "individual", "id": "V_i"}}
    }]});
    model["endpoints"][0]["prediction"] = json!({"output": {"id": "CONC"}});
    // The template's own CL 4 and V 20 are not set again: a no-op is not a revision.
    let model = &mut value["scientific_model"];
    for p in model["parameters"].as_array_mut().unwrap() {
        match p["id"].as_str() {
            Some("CL") => p["value"] = json!(cl),
            Some("V") => p["value"] = json!(v),
            _ => {}
        }
    }
    let bytes = serde_json::to_vec_pretty(&value).unwrap();
    load_model_package(&bytes).expect("the generic_ode package loads");
    bytes
}

fn go_state(id: &str) -> Value {
    json!({"op": "state", "id": id})
}

fn go_rate(numerator: &str, denominator: &str) -> Value {
    json!({"op": "divide", "numerator": {"op": "individual", "id": numerator},
           "denominator": {"op": "individual", "id": denominator}})
}

fn go_individual(id: &str) -> Value {
    json!({"op": "individual", "id": id})
}

/// The operations that give a `generic_ode` one-compartment package a second compartment
/// exchanging with the central one: first-order transfer `out` from Central to `compartment`
/// and `back` from it, with two new fixed parameters read through individual parameters. The
/// peripheral's rates are `Q/V` and `Q/VP`; the recirculation loop's are `KB` and `KR` directly.
fn go_second_compartment(
    compartment: &str,
    parameters: [(&str, f64, &str); 2],
    out: Value,
    back: Value,
) -> Vec<TransformOperation> {
    let mut operations = Vec::new();
    for (id, value, unit) in parameters {
        operations.push(TransformOperation::AddParameter {
            id: id.into(),
            value,
            unit: unit.into(),
            domain: serde_json::from_value(json!("positive")).unwrap(),
            role: ParameterRole::Structural,
        });
        operations.push(TransformOperation::AddIndividual {
            id: format!("{id}_i"),
            unit: unit.into(),
            expression: serde_json::from_value(json!({"op": "fixed", "id": id})).unwrap(),
        });
    }
    let k10 = go_rate("CL_i", "V_i");
    let central = json!({"op": "subtract",
        "left": {"op": "negate", "arg": {"op": "multiply", "args": [{"op": "add", "args": [k10, out.clone()]}, go_state("Central")]}},
        "right": {"op": "negate", "arg": {"op": "multiply", "args": [back.clone(), go_state(compartment)]}}});
    let second = json!({"op": "subtract",
        "left": {"op": "multiply", "args": [out, go_state("Central")]},
        "right": {"op": "multiply", "args": [back, go_state(compartment)]}});
    operations.push(TransformOperation::SetComponent {
        component: serde_json::from_value(json!({
            "kind": "generic_ode", "id": "PK", "compartments": ["Central", compartment],
            "derivatives": [central, second],
            "dosing": {"mode": "direct", "dose_compartment": "Central"}
        }))
        .unwrap(),
    });
    operations
}

fn go_peripheral(q: f64, vp: f64) -> Vec<TransformOperation> {
    go_second_compartment(
        "Peripheral",
        [("Q", q, "L/h"), ("VP", vp, "L")],
        go_rate("Q_i", "V_i"),
        go_rate("Q_i", "VP_i"),
    )
}

fn go_loop(kb: f64, kr: f64) -> Vec<TransformOperation> {
    go_second_compartment(
        "Loop",
        [("KB", kb, "1/h"), ("KR", kr, "1/h")],
        go_individual("KB_i"),
        go_individual("KR_i"),
    )
}

/// `(WT / 70) ^ THETA_WT_CL` on clearance, a real exponent starting at `exponent`.
fn weight_on_clearance(exponent: f64) -> TransformOperation {
    TransformOperation::AddCovariateEffect {
        individual_parameter: "CL_i".into(),
        covariate: "WT".into(),
        form: mantra_authoring::CovariateForm::Power,
        reference: 70.0,
        coefficient: NewParameter {
            id: "THETA_WT_CL".into(),
            value: exponent,
            unit: "1".into(),
            domain: "real".into(),
        },
    }
}

/// A new occasion at every dose.
fn per_dose_rule() -> mantra_model::OccasionRule {
    serde_json::from_value(json!({
        "trigger": {"kind": "dose"},
        "sharing": {"mode": "independent"},
        "before_first_boundary": "own_occasion"
    }))
    .unwrap()
}

/// Lumped inter-occasion variability on clearance: one eta per dosing occasion of three.
fn lumped_iov_on_clearance(variance: f64) -> TransformOperation {
    TransformOperation::AddIovLumped {
        effects: None,
        id: "CL_IOV".into(),
        individual_parameter: "CL_i".into(),
        block: "IIV".into(),
        rule: per_dose_rule(),
        max_groups: 3,
        variance,
    }
}

/// An occasion-level random effect on clearance, a kappa per dosing occasion.
fn occasion_effect_on_clearance(variance: f64) -> TransformOperation {
    TransformOperation::AddOccasionEffect {
        effect: "KAPPA_CL".into(),
        block: "IOV".into(),
        individual_parameter: "CL_i".into(),
        rule: per_dose_rule(),
        variance,
    }
}

fn build(scenario: &Scenario) -> Built {
    let iv = template("one_compartment_iv_bolus");
    let oral = template("one_compartment_oral");
    let two = template("two_compartment_iv");
    let base_iv = transformed(&iv, &[set("CL", 3.0), set("V", 25.0)]);
    let disposition_12 = Proposals {
        disposition: vec![
            base_of("one_compartment", "the base disposition", "one_compartment"),
            proposal(
                "two_compartment",
                "two_compartment",
                "a peripheral compartment",
                ops(vec![add_peripheral(1.0, 20.0)]),
            ),
        ],
        ..Proposals::default()
    };
    match scenario.id.as_str() {
        "iv_truth_1cmt" => Built {
            truth: iv.clone(),
            base: base_iv,
            truth_cl: 4.0,
            truth_v: 20.0,
            oral: false,
            proposals: disposition_12,
        },
        "negative_3cmt_on_1cmt" => Built {
            truth: iv.clone(),
            base: base_iv,
            truth_cl: 4.0,
            truth_v: 20.0,
            oral: false,
            proposals: Proposals {
                disposition: vec![
                    base_of("one_compartment", "the base disposition", "one_compartment"),
                    proposal(
                        "two_compartment",
                        "two_compartment",
                        "a peripheral compartment",
                        ops(vec![add_peripheral(1.0, 20.0)]),
                    ),
                    proposal(
                        "three_compartment",
                        "three_compartment",
                        "two peripheral compartments: a negative challenge",
                        ops(vec![
                            add_peripheral(1.0, 20.0),
                            add_second_peripheral(0.5, 40.0),
                        ]),
                    ),
                ],
                ..Proposals::default()
            },
        },
        "iv_truth_2cmt" => Built {
            truth: two.clone(),
            base: transformed(&iv, &[set("CL", 1.2), set("V", 12.0)]),
            truth_cl: 1.0,
            truth_v: 10.0,
            oral: false,
            proposals: Proposals {
                disposition: vec![
                    base_of("one_compartment", "the base disposition", "one_compartment"),
                    proposal(
                        "two_compartment",
                        "two_compartment",
                        "a peripheral compartment",
                        ops(vec![add_peripheral(1.0, 8.0)]),
                    ),
                ],
                ..Proposals::default()
            },
        },
        "residual_truth_proportional" => Built {
            truth: transformed(&iv, &[residual("proportional"), set("SIGMA_PROP", 0.15)]),
            base: base_iv,
            truth_cl: 4.0,
            truth_v: 20.0,
            oral: false,
            proposals: Proposals {
                residual: vec![
                    base_of("combined", "the base combined error", "combined_normal"),
                    proposal(
                        "proportional",
                        "proportional_normal",
                        "proportional error alone",
                        ops(vec![residual("proportional")]),
                    ),
                    proposal(
                        "additive",
                        "additive_normal",
                        "additive error alone",
                        ops(vec![residual("additive")]),
                    ),
                ],
                ..Proposals::default()
            },
        },
        "iiv_truth_no_ka" => Built {
            truth: transformed(&oral, &no_iiv_on_ka()),
            base: transformed(&oral, &[set("CL", 3.0), set("V", 25.0), set("Ka", 1.0)]),
            truth_cl: 4.0,
            truth_v: 20.0,
            oral: true,
            proposals: Proposals {
                iiv: vec![
                    proposal(
                        "iiv_all",
                        "base",
                        "the base IIV on CL, V and Ka",
                        Construct::Base,
                    ),
                    proposal(
                        "no_iiv_ka",
                        "remove_effect",
                        "no random effect on Ka",
                        ops(no_iiv_on_ka()),
                    ),
                ],
                ..Proposals::default()
            },
        },
        "absorption_truth_transit" => Built {
            truth: transformed(&oral, &transit_absorption(1.5)),
            base: transformed(&oral, &[set("CL", 3.0), set("V", 25.0), set("Ka", 1.0)]),
            truth_cl: 4.0,
            truth_v: 20.0,
            oral: true,
            proposals: Proposals {
                input_absorption: vec![
                    base_of(
                        "first_order_depot",
                        "the base first-order depot",
                        "first_order_depot",
                    ),
                    proposal(
                        "transit_absorption",
                        "transit_absorption",
                        "three fixed transit compartments in place of the depot",
                        ops(transit_absorption(1.0)),
                    ),
                ],
                ..Proposals::default()
            },
        },
        "weak_iiv_ka_near_boundary" => Built {
            truth: transformed(&oral, &[covariance("ETA_KA", "ETA_KA", 0.01)]),
            base: transformed(&oral, &[set("CL", 3.0), set("V", 25.0), set("Ka", 1.0)]),
            truth_cl: 4.0,
            truth_v: 20.0,
            oral: true,
            proposals: Proposals {
                iiv: vec![
                    proposal(
                        "iiv_all",
                        "base",
                        "the base IIV on CL, V and Ka",
                        Construct::Base,
                    ),
                    proposal(
                        "no_iiv_ka",
                        "remove_effect",
                        "no random effect on Ka",
                        ops(no_iiv_on_ka()),
                    ),
                ],
                ..Proposals::default()
            },
        },
        "iiv_v_vs_proportional_sparse" => Built {
            truth: transformed(
                &iv,
                &[
                    residual("proportional"),
                    set("SIGMA_PROP", 0.15),
                    covariance("ETA_CL", "ETA_V", 0.0),
                    covariance("ETA_V", "ETA_V", 0.0225),
                ],
            ),
            base: transformed(
                &iv,
                &[
                    residual("proportional"),
                    set("SIGMA_PROP", 0.10),
                    set("CL", 3.0),
                    set("V", 25.0),
                ],
            ),
            truth_cl: 4.0,
            truth_v: 20.0,
            oral: false,
            proposals: Proposals {
                iiv: vec![
                    proposal(
                        "iiv_all",
                        "base",
                        "the base IIV on CL and V",
                        Construct::Base,
                    ),
                    proposal(
                        "no_iiv_v",
                        "remove_effect",
                        "no random effect on V",
                        ops(no_iiv_on("V", "V_i", "ETA_V")),
                    ),
                ],
                ..Proposals::default()
            },
        },
        "deep_peripheral_extrapolation" => Built {
            truth: transformed(&iv, &[add_peripheral(0.3, 60.0)]),
            base: base_iv,
            truth_cl: 4.0,
            truth_v: 20.0,
            oral: false,
            proposals: Proposals {
                disposition: vec![
                    base_of("one_compartment", "the base disposition", "one_compartment"),
                    proposal(
                        "two_compartment",
                        "two_compartment",
                        "a peripheral compartment",
                        ops(vec![add_peripheral(0.5, 40.0)]),
                    ),
                ],
                ..Proposals::default()
            },
        },
        "tiny_peripheral_sparse" => Built {
            truth: transformed(&iv, &[add_peripheral(0.05, 2.0)]),
            base: base_iv,
            truth_cl: 4.0,
            truth_v: 20.0,
            oral: false,
            proposals: Proposals {
                disposition: vec![
                    base_of("one_compartment", "the base disposition", "one_compartment"),
                    proposal(
                        "two_compartment",
                        "two_compartment",
                        "a peripheral compartment",
                        ops(vec![add_peripheral(0.5, 10.0)]),
                    ),
                ],
                ..Proposals::default()
            },
        },
        "blq_censored_1cmt" => Built {
            truth: iv.clone(),
            base: base_iv,
            truth_cl: 4.0,
            truth_v: 20.0,
            oral: false,
            proposals: disposition_12,
        },
        "covariate_wt_on_cl" | "covariate_weak_effect" => {
            let exponent = if scenario.id == "covariate_wt_on_cl" {
                0.75
            } else {
                0.2
            };
            Built {
                truth: transformed(&iv, &[weight_on_clearance(exponent)]),
                base: base_iv,
                truth_cl: 4.0,
                truth_v: 20.0,
                oral: false,
                proposals: Proposals {
                    covariate: vec![
                        base_of("no_weight_effect", "no weight effect in the base", "none"),
                        proposal(
                            "weight_on_clearance",
                            "power_effect",
                            "allometric weight on clearance, the exponent estimated",
                            ops(vec![weight_on_clearance(0.5)]),
                        ),
                    ],
                    ..Proposals::default()
                },
            }
        }
        "recirculation_vs_peripheral_iv" | "recirculation_negative_1cmt" => {
            let base = go_one_compartment(1.2, 12.0);
            let truth = if scenario.id == "recirculation_vs_peripheral_iv" {
                transformed(&go_one_compartment(1.0, 10.0), &go_peripheral(2.0, 5.0))
            } else {
                go_one_compartment(4.0, 20.0)
            };
            let (truth_cl, truth_v) = if scenario.id == "recirculation_vs_peripheral_iv" {
                (1.0, 10.0)
            } else {
                (4.0, 20.0)
            };
            Built {
                truth,
                base,
                truth_cl,
                truth_v,
                oral: false,
                proposals: Proposals {
                    disposition: vec![
                        base_of("one_compartment", "the base disposition", "one_compartment"),
                        proposal(
                            "two_compartment",
                            "two_compartment",
                            "a peripheral compartment",
                            ops(go_peripheral(1.0, 8.0)),
                        ),
                    ],
                    recirculation: vec![
                        base_of("no_loop", "no recirculation in the base", "none"),
                        proposal(
                            "linear_loop",
                            "linear_loop",
                            "a first-order loop from the central compartment and back",
                            ops(go_loop(0.1, 0.2)),
                        ),
                    ],
                    ..Proposals::default()
                },
            }
        }
        "iov_cl_lumped" | "iov_cl_occasion" | "iiv_vs_iov_sparse" => {
            let variance = if scenario.id == "iiv_vs_iov_sparse" {
                0.01
            } else {
                0.04
            };
            let candidate = if scenario.id == "iov_cl_occasion" {
                proposal(
                    "cl_occasion_kappa",
                    "occasion_kappa",
                    "clearance varies between dosing occasions, an occasion-level block",
                    ops(vec![occasion_effect_on_clearance(0.02)]),
                )
            } else {
                proposal(
                    "cl_lumped_iov",
                    "iov_lumped_kappa",
                    "clearance varies between dosing occasions, lumped occasion etas",
                    ops(vec![lumped_iov_on_clearance(0.02)]),
                )
            };
            Built {
                truth: transformed(&iv, &[lumped_iov_on_clearance(variance)]),
                base: base_iv,
                truth_cl: 4.0,
                truth_v: 20.0,
                oral: false,
                proposals: Proposals {
                    iov: vec![
                        base_of(
                            "no_iov",
                            "no inter-occasion variability in the base",
                            "none",
                        ),
                        candidate,
                    ],
                    ..Proposals::default()
                },
            }
        }
        other => panic!("scenario {other} has no construction"),
    }
}

// ---- the generator -------------------------------------------------------------------------

/// A lower-triangular factor of a small covariance (the truth blocks are 2x2 or 3x3).
fn cholesky(matrix: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = matrix.len();
    let mut l = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = matrix[i][j];
            sum -= l[i][..j]
                .iter()
                .zip(&l[j][..j])
                .map(|(a, b)| a * b)
                .sum::<f64>();
            l[i][j] = if i == j {
                sum.max(0.0).sqrt()
            } else if l[j][j] > 0.0 {
                sum / l[j][j]
            } else {
                0.0
            };
        }
    }
    l
}

/// The schedule: one 100 mg dose at time zero and `samples` observation times over the day,
/// evenly spaced or log-spaced between the first and the last. With several doses the day ends
/// half an hour before the next dose, so no observation shares a time with one.
fn schedule(kind: Schedule, oral: bool, samples: usize, doses: usize) -> Vec<f64> {
    let (start, end): (f64, f64) = match (oral, doses > 1) {
        (true, false) => (0.25, 24.0),
        (false, false) => (0.5, 24.0),
        (true, true) => (0.25, 23.5),
        (false, true) => (0.5, 23.5),
    };
    (0..samples)
        .map(|k| {
            if samples == 1 {
                4.0
            } else {
                let fraction = k as f64 / (samples - 1) as f64;
                match kind {
                    Schedule::Even => start + (end - start) * fraction,
                    Schedule::LogSpaced => start * mantra_types::math::powf(end / start, fraction),
                }
            }
        })
        .collect()
}

/// Simulates a population from the truth: subject effects from the truth's Omega (a lumped
/// inter-occasion truth's occasion etas among them), the mean from the engine's deterministic
/// prediction, residual noise from the truth's error model; with the scenario's design, a 100 mg
/// dose every 24 h for `doses` occasions, a time-invariant covariate per subject drawn uniformly
/// between its bounds, and every value below the lower limit of quantification recorded as a
/// censored record.
fn generate(
    truth: &ModelPackage,
    design: Design<'_>,
    information: Information,
    scenario: &str,
    replicate: usize,
    seed: u64,
) -> CanonicalEventDocument {
    let plan = truth.compile().unwrap();
    let solver = RuntimePolicy::default().generic_ode_solver;
    let omega = &plan.omega;
    let factor = cholesky(omega);
    let times = schedule(design.kind, design.oral, information.samples, design.doses);
    let mut records = Vec::new();
    let mut row = 0usize;
    for s in 0..information.subjects {
        let subject = format!("s-{:02}", s + 1);
        let mut rng = KeyedRng::new(
            seed,
            Some(scenario),
            replicate,
            &subject,
            "screening_study.truth",
        );
        // The template population for this subject: the doses, placeholder observations and the
        // covariate.
        let mut template_records = Vec::new();
        let first_row = row;
        for dose in 0..design.doses {
            let offset = 24.0 * dose as f64;
            template_records.push(json!({
                "subject": subject, "time": offset, "order": 0, "source_row": row, "kind": "dose",
                "administration": if design.oral { "extravascular" } else { "iv" }, "amount": 100.0
            }));
            row += 1;
            for t in &times {
                template_records.push(json!({
                    "subject": subject, "time": offset + t, "order": null, "source_row": row,
                    "kind": "observation", "value": 0.0
                }));
                row += 1;
            }
        }
        if let Some(covariate) = design.covariate {
            let mut draw = KeyedRng::new(
                seed,
                Some(scenario),
                replicate,
                &subject,
                "screening_study.covariate",
            );
            let value =
                covariate.lower + (covariate.upper - covariate.lower) * draw.sample_uniform();
            template_records.push(json!({
                "subject": subject, "time": 0.0, "order": null, "source_row": row,
                "kind": "covariate_value", "covariate": covariate.id, "value": value
            }));
            row += 1;
        }
        let template_document = document_with(template_records.clone(), design.covariate);
        let template_population = compile_event_document(&template_document).unwrap();
        let subject_events = &template_population.subjects[0];
        let z = rng.sample_standard_normal_vector(plan.eta_ids.len());
        let eta: Vec<f64> = (0..z.len())
            .map(|i| (0..=i).map(|k| factor[i][k] * z[k]).sum())
            .collect();
        let predictions = simulate_subject(&plan, subject_events, &eta, solver).unwrap();
        let residual = plan.endpoint_residual(0);
        let mut by_row: BTreeMap<usize, f64> = BTreeMap::new();
        for p in &predictions {
            if p.record_state == PredictionRecordState::Observed {
                let sd = residual.variance(p.prediction, None).sqrt();
                by_row.insert(
                    p.source_row,
                    p.prediction + sd * rng.sample_standard_normal(),
                );
            }
        }
        for mut record in template_records {
            if record["kind"] == "observation" {
                let r = record["source_row"].as_u64().unwrap() as usize;
                let value = by_row[&r];
                match design.lloq {
                    Some(lloq) if value < lloq => {
                        let object = record.as_object_mut().unwrap();
                        object.remove("value");
                        object.insert("kind".into(), json!("censored_observation"));
                        object.insert("lloq".into(), json!(lloq));
                    }
                    _ => record["value"] = json!(value),
                }
            }
            records.push(record);
        }
        debug_assert!(row > first_row);
    }
    document_with(records, design.covariate)
}

fn document_with(
    records: Vec<Value>,
    covariate: Option<&CovariateDesign>,
) -> CanonicalEventDocument {
    let mut value = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": records,
    });
    if let Some(covariate) = covariate {
        value["covariates"] = json!([{
            "id": covariate.id,
            "value": {"type": "numeric", "unit": covariate.unit, "lower": covariate.lower,
                      "upper": covariate.upper},
            "missingness": {"policy": "forbidden"}
        }]);
    }
    load_event_document(&serde_json::to_vec(&value).unwrap())
        .unwrap()
        .document
}

/// The intended-use summary of a package: the typical subject's prediction at the declared
/// time after the declared dose, from the package as it is (the truth, or a fitted candidate).
fn typical_prediction(package: &[u8], intended: &IntendedUse) -> Option<f64> {
    assert_eq!(
        intended.summary, "typical_concentration",
        "the intended-use summary {} is not implemented",
        intended.summary
    );
    let package = load_model_package(package).ok()?.package;
    let plan = package.compile().ok()?;
    let solver = RuntimePolicy::default().generic_ode_solver;
    let mut records = vec![
        json!({
            "subject": "typical", "time": 0.0, "order": 0, "source_row": 0, "kind": "dose",
            "administration": intended.route, "amount": intended.dose_mg
        }),
        json!({
            "subject": "typical", "time": intended.time_h, "order": null, "source_row": 1,
            "kind": "observation", "value": 0.0
        }),
    ];
    let mut value = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": [],
    });
    if !intended.covariates.is_empty() {
        value["covariates"] = json!(intended
            .covariates
            .keys()
            .map(|id| json!({
                "id": id,
                "value": {"type": "numeric", "unit": "kg", "lower": 1.0, "upper": 400.0},
                "missingness": {"policy": "forbidden"}
            }))
            .collect::<Vec<_>>());
        for (k, (id, v)) in intended.covariates.iter().enumerate() {
            records.push(json!({
                "subject": "typical", "time": 0.0, "order": null, "source_row": 2 + k,
                "kind": "covariate_value", "covariate": id, "value": v
            }));
        }
    }
    value["records"] = json!(records);
    let typical = load_event_document(&serde_json::to_vec(&value).unwrap())
        .ok()?
        .document;
    let population = compile_event_document(&typical).ok()?;
    // Every random effect at zero, an occasion-level plan's kappas included.
    let predictions =
        mantra_screening::separation::typical_predictions(&plan, &population.subjects[0], solver)
            .ok()?;
    predictions
        .iter()
        .find(|p| p.record_state == PredictionRecordState::Observed)
        .map(|p| p.prediction)
}

/// An estimate with the standard deviation its uncertainty report gives it, by kind.
#[derive(Debug, Clone, Serialize)]
struct Estimate {
    kind: String,
    estimate: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    sd: Option<f64>,
}

/// The truth package's parameters by the comparison's ids: fixed and residual parameters by
/// their own id, Omega cells as `omega_variance[E]` and `omega_covariance[A,B]` (a covariance
/// under both orders of its effects, so a report's id finds it either way).
fn truth_values(package: &ModelPackage) -> BTreeMap<String, Estimate> {
    let model = &package.scientific_model;
    let mut out = BTreeMap::new();
    for p in &model.parameters {
        let kind = match p.role {
            ParameterRole::Structural => "fixed",
            ParameterRole::Residual => "residual",
            ParameterRole::CovariateMean => "covariate_mean",
            ParameterRole::CovariateLevelShift => "covariate_level_shift",
            ParameterRole::CovariateCellLogit => "covariate_cell_logit",
            ParameterRole::CovariateThreshold => "covariate_threshold",
        };
        out.insert(
            p.id.0.clone(),
            Estimate {
                kind: kind.into(),
                estimate: p.value,
                sd: None,
            },
        );
    }
    for block in &model.random_effects {
        let covariance = block_covariance(block);
        for (i, effect) in block.effects.iter().enumerate() {
            for j in 0..=i {
                let Some(value) = covariance.get(i).and_then(|r| r.get(j)).copied() else {
                    continue;
                };
                let other = &block.effects[j].0;
                let ids: Vec<(String, &str)> = if i == j {
                    vec![(format!("omega_variance[{}]", effect.0), "omega_variance")]
                } else {
                    vec![
                        (
                            format!("omega_covariance[{},{}]", effect.0, other),
                            "omega_covariance",
                        ),
                        (
                            format!("omega_covariance[{},{}]", other, effect.0),
                            "omega_covariance",
                        ),
                    ]
                };
                for (id, kind) in ids {
                    out.insert(
                        id,
                        Estimate {
                            kind: kind.into(),
                            estimate: value,
                            sd: None,
                        },
                    );
                }
            }
        }
    }
    out
}

/// The parameter a chart coordinate of the metric spectrum carries: `log_X` is `X`,
/// `omega_log_cholesky_i_j` the Omega cell `(i, j)` of the candidate's effects in `eta_order`
/// (the diagonal coordinate parameterizes the variance of row `i`, a strict-lower one the
/// covariance it mostly moves); any other name is itself.
fn coordinate_parameter(name: &str, eta_order: &[String]) -> String {
    if let Some(rest) = name.strip_prefix("log_") {
        return rest.to_string();
    }
    if let Some(rest) = name.strip_prefix("omega_log_cholesky_") {
        if let Some((i, j)) = rest.split_once('_') {
            if let (Ok(i), Ok(j)) = (i.parse::<usize>(), j.parse::<usize>()) {
                if let (Some(a), Some(b)) = (eta_order.get(i), eta_order.get(j)) {
                    return if i == j {
                        format!("omega_variance[{a}]")
                    } else {
                        format!("omega_covariance[{a},{b}]")
                    };
                }
            }
        }
    }
    name.to_string()
}

/// A mean with its Monte Carlo standard error, `sd / sqrt(n)` over independent replicates
/// (absent below two values).
#[derive(Debug, Clone, Serialize)]
struct MeanSe {
    n: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    mean: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    se: Option<f64>,
}

fn mean_se(values: &[f64]) -> MeanSe {
    let mean = mean(values);
    let se = mean.and_then(|m| {
        (values.len() > 1).then(|| {
            (values.iter().map(|v| (v - m).powi(2)).sum::<f64>()
                / ((values.len() - 1) as f64 * values.len() as f64))
                .sqrt()
        })
    });
    MeanSe {
        n: values.len() as u64,
        mean,
        se,
    }
}

// ---- the request -------------------------------------------------------------------------------

fn identifiability(mode: AssessmentMode) -> IdentifiabilityRequest {
    let mut request: IdentifiabilityRequest = serde_json::from_value(json!({
        "schema_version": IDENTIFIABILITY_REQUEST_SCHEMA,
        "mode": "pre_fit_design",
        "operator": {"kind": "eta_zero_expected_fim"}
    }))
    .unwrap();
    request.mode = mode;
    request.operator = OperatorSpec::EtaZeroExpectedFim;
    request
}

/// The scenario's assessment: its declared operator, or the eta-zero expected information.
fn identifiability_for(scenario: &Scenario, mode: AssessmentMode) -> IdentifiabilityRequest {
    let mut request = identifiability(mode);
    if let Some(operator) = &scenario.information_operator {
        request.operator = operator.clone();
    }
    request
}

fn axis(word: &str) -> Axis {
    match word {
        "administration" => Axis::Administration,
        "input_absorption" => Axis::InputAbsorption,
        "disposition" => Axis::Disposition,
        "elimination" => Axis::Elimination,
        "recirculation" => Axis::Recirculation,
        "residual" => Axis::Residual,
        "iiv" => Axis::Iiv,
        "iov" => Axis::Iov,
        "covariate" => Axis::Covariate,
        other => panic!("axis {other}"),
    }
}

fn tuple(map: &BTreeMap<String, String>) -> BTreeMap<Axis, String> {
    map.iter().map(|(a, id)| (axis(a), id.clone())).collect()
}

/// The levers of a listed variant of the main policy: its preset, the study's threshold for the
/// separation the preset reads (the eta-zero one below preset v3, the first-order marginal-law
/// one from it, the variant's own or else `population_threshold`), and each of the variant's
/// settings only where its preset reads it.
struct VariantLevers {
    preset: Option<mantra_screening::PolicyPreset>,
    separation_threshold: f64,
    stability_arm_rule: Option<StabilityArmRule>,
    nested_extension_band: Option<f64>,
    extension_equivalence: Option<ExtensionEquivalence>,
}

fn variant_policy(
    variant: &PolicyVariant,
    eta_zero_threshold: f64,
    population_threshold: Option<f64>,
) -> VariantLevers {
    let v = variant.version;
    let preset = mantra_screening::PolicyPreset::from_number(v)
        .unwrap_or_else(|| panic!("{POLICY_ID}/{v} names no preset of this build"));
    VariantLevers {
        preset: Some(preset),
        separation_threshold: if v >= 3 {
            variant.threshold.or(population_threshold).unwrap_or_else(|| {
                panic!("preset v{v} reads the first-order separation, whose threshold is not given")
            })
        } else {
            eta_zero_threshold
        },
        stability_arm_rule: variant.rule.filter(|_| v >= 4),
        nested_extension_band: variant.band.filter(|_| v >= 5),
        extension_equivalence: variant.equivalence.filter(|_| v >= 6),
    }
}

/// What a screening request binds to beyond the protocol: the main policy version, the base
/// package and the events.
struct RequestIdentity<'a> {
    policy_version: u32,
    /// Version 3's threshold, where the main policy is version 3 or later.
    population_separation_threshold: Option<f64>,
    /// Version 4's stability arm rule, where the main policy is version 4 or later.
    stability_arm_rule: Option<StabilityArmRule>,
    /// Version 5's nested extension band, where the main policy is version 5 or later.
    nested_extension_band: Option<f64>,
    /// Version 6's extension equivalence margins, where the main policy is version 6.
    extension_equivalence: Option<ExtensionEquivalence>,
    base_hash: &'a str,
    fingerprint: &'a str,
}

fn request(
    built: &Built,
    scenario: &Scenario,
    information: Information,
    settings: &RequestSettings,
    seeds: &Seeds,
    identity: RequestIdentity<'_>,
) -> ScreeningRequest {
    let RequestIdentity {
        policy_version,
        population_separation_threshold,
        stability_arm_rule,
        nested_extension_band,
        extension_equivalence,
        base_hash,
        fingerprint,
    } = identity;
    let main_policy = variant_policy(
        &PolicyVariant {
            version: policy_version,
            threshold: population_separation_threshold,
            rule: stability_arm_rule,
            band: nested_extension_band,
            equivalence: extension_equivalence,
        },
        settings.separation_threshold,
        None,
    );
    let catalog_version = scenario.catalog_version.unwrap_or(1);
    // An occasion-level proposal is fitted by the occasion-aware fitter, declared only where the
    // scenario's space has one.
    let occasion = scenario
        .space
        .get("iov")
        .is_some_and(|ids| ids.iter().any(|id| id.contains("occasion")))
        .then(|| mantra_screening::OccasionObjectiveSpec {
            inner: mantra_screening::OccasionInner::WarmStartWithPredictor,
            logdet_finite_difference_step: 1e-4,
            uncertainty: Default::default(),
        });
    ScreeningRequest {
        schema_version: SCREENING_REQUEST_SCHEMA.into(),
        base: BaseDeclaration {
            model_semantic_hash: base_hash.into(),
            composition: None,
            data_binding: DataBindingIdentity {
                event_fingerprint: fingerprint.into(),
            },
        },
        catalog: CatalogReference {
            id: if catalog_version == 2 {
                mantra_screening::CATALOG_V2_ID.into()
            } else {
                CATALOG_V1_ID.into()
            },
            version: catalog_version,
            sha256: None,
        },
        proposals: built.proposals.clone(),
        search: SearchPlan::Cartesian,
        local_geometry: LocalGeometrySpec {
            identifiability: identifiability_for(scenario, AssessmentMode::PreFitDesign),
            finite_difference_step: 1e-5,
        },
        population_geometry: PopulationGeometrySpec {
            evaluation_points: vec![PopulationPoint::Fitted],
            identifiability: identifiability_for(scenario, AssessmentMode::PostFit),
            geometry: GeometryRequest::default(),
        },
        objective: ObjectiveSpec {
            marginal_approximation: MarginalApproximation::default(),
            optimizer: OptimizerKind::Rtr,
            fit: FitRequest {
                max_iterations: settings.max_iterations,
                fixed_effect_metric: Default::default(),
                latent_coordinates: Default::default(),
                stopping: Default::default(),
                conditional_hessian_flag_below: None,
                covariance_pivot_floor: None,
                saddle_audit: Default::default(),
            },
            uncertainty: ParameterUncertaintyRequest::default(),
            occasion,
        },
        predictive: PredictiveProtocol {
            held_out: HeldOutSpec {
                folds: settings.folds,
                seed: seeds.screening_folds,
            },
            in_sample_npde: NpdeSpec {
                replicates: settings.npde_replicates,
                seed: seeds.screening_npde,
            },
        },
        stability: StabilitySpec {
            multistart: Some(MultistartSpec {
                starts: settings.multistart_starts,
                seed: seeds.screening_multistart,
                chart_radius: settings.multistart_chart_radius,
            }),
            subject_folds: true,
            residual_marginalization: false,
            leave_one_proposal_out: true,
            time_window_thinning: None,
        },
        policy: PolicySpec {
            id: POLICY_ID.into(),
            preset: main_policy.preset,
            reference: ReferenceChoice::Base,
            objective_margin: settings.objective_margin,
            separation_threshold: main_policy.separation_threshold,
            separation_law: None,
            class_members_block: None,
            nested_parsimony: None,
            separated_extensions_compete: None,
            uninformed_extensions_read_separation: None,
            stability_arm_rule: main_policy.stability_arm_rule,
            nested_extension_band: main_policy.nested_extension_band,
            extension_equivalence: main_policy.extension_equivalence,
            equivalence_classes: class_at(scenario, information)
                .map(|c| EquivalenceClass {
                    id: c.id.clone(),
                    rationale: c.rationale.clone().unwrap_or_else(|| {
                        "declared by the generator: the schedule does not inform the peripheral"
                            .into()
                    }),
                    members: c.members.iter().map(tuple).collect(),
                })
                .into_iter()
                .collect(),
            baselines: vec![
                BaselinePolicy::ObjectiveOnly,
                BaselinePolicy::ConditionEigenvalueOnly,
            ],
        },
        maturity: Maturity::ResearchFixture,
        runtime: None,
        intended_use: None,
    }
}

// ---- per replicate -------------------------------------------------------------------------

/// The `kind` word of an arm's declaration, as the report serializes it.
fn arm_kind(declared: &ArmDeclaration) -> String {
    serde_json::to_value(declared).unwrap()["kind"]
        .as_str()
        .unwrap()
        .to_string()
}

#[derive(Debug, Clone, Serialize)]
struct PolicyOutcome {
    outcome: String,
    /// Preferred and plausible units, as axis tuples.
    preferred: Vec<BTreeMap<String, String>>,
    retained: Vec<BTreeMap<String, String>>,
    reasons: Vec<String>,
    recovered: bool,
    exact: bool,
    false_certainty: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    leader_margin: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    leader_separation: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    selected_complexity: Option<f64>,
    three_compartment_preferred: bool,
    negative_candidate_preferred: bool,
    /// Per axis of the scenario's space, for a preferred decision: whether some preferred tuple
    /// carries the truth's proposal (`tp`), the truth's proposal missed (`fn`, `1 - tp`) and the
    /// distinct proposals other than the truth's the preferred tuples carry (`fp`); zeros where
    /// nothing is preferred.
    proposal_confusion: BTreeMap<String, Confusion>,
    /// Some preferred tuple carries a proposal the truth does not (any `fp`).
    false_inclusion: bool,
    /// A single preferred candidate that strictly nests the truth candidate (`overfit`) or is
    /// strictly nested in it (`underfit`), by the frozen ledger's nesting.
    overfit: bool,
    underfit: bool,
    /// For a preferred decision where some candidate has a summed held-out objective: whether the
    /// candidate with the lowest one is among the preferred.
    #[serde(skip_serializing_if = "Option::is_none")]
    preferred_equals_held_out_best: Option<bool>,
    /// The intended-use summary over the retained set (the preferred unit, the leader and the
    /// alternatives, or the indeterminate retained set), where every retained candidate has one.
    #[serde(skip_serializing_if = "Option::is_none")]
    retained_intended_use: Option<RetainedSpread>,
    /// The arms that moved this policy's decision from `preferred` to indeterminate (the
    /// `stability_transition` reason), counted by the arm's declared kind (`multistart`,
    /// `subject_fold`, `residual_stratum`, `leave_one_proposal_out`, `time_window_thinning`).
    /// An arm whose decision differs from a main decision that was not preferred (the
    /// leave-one-proposal-out arm that leaves one admissible candidate, which it prefers) is
    /// in the report's `stability` and not here: it moved nothing. A baseline is not held to
    /// the arms and has none.
    transitions_by_arm_kind: BTreeMap<String, u64>,
    /// The arms reported and not counted, by the reason (`unconverged_refit`: a refit the arm
    /// reads did not converge; `leader_absent`: the leading unit is not in the arm) and the
    /// arm's declared kind. An arm with both reasons is under both.
    arms_not_counted: BTreeMap<String, BTreeMap<String, u64>>,
}

#[derive(Debug, Clone, Default, Serialize)]
struct Confusion {
    tp: u64,
    fp: u64,
    #[serde(rename = "fn")]
    missed: u64,
}

#[derive(Debug, Clone, Serialize)]
struct RetainedSpread {
    candidates: u64,
    minimum: f64,
    maximum: f64,
    /// `maximum / minimum`, absent where the minimum is not positive.
    #[serde(skip_serializing_if = "Option::is_none")]
    spread_ratio: Option<f64>,
    /// The truth's own value lies within `[minimum / factor, maximum * factor]` for the
    /// scenario's declared envelope factor.
    truth_within_envelope: bool,
}

#[derive(Debug, Clone, Serialize)]
struct NpdeRow {
    records: u64,
    records_without_npde: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    mean: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    variance: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
struct ReplicateRow {
    replicate: usize,
    generated: bool,
    evaluable: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    truth_candidate: Option<String>,
    truth_fitted: bool,
    truth_converged: bool,
    truth_uncertainty_qualified: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    truth_metric_outcome: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    truth_identifiability_state: Option<String>,
    /// The main policy's gates the truth candidate failed, by word; empty where it passed all.
    truth_failed_gates: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    truth_cl: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    truth_cl_sd: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    truth_v: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    truth_v_sd: Option<f64>,
    /// Every parameter of the truth candidate's fit as the comparison reads it (fixed, residual,
    /// Omega cells), with the standard deviation its uncertainty report gives it.
    truth_estimates: BTreeMap<String, Estimate>,
    /// The parameters the truth fit's metric carries no information on, each the parameter of
    /// the chart coordinate carrying most of a numerically-zero direction of its spectrum.
    truth_uninformed_coordinates: Vec<String>,
    /// The truth fit's boundary diagnostics report a collapsed variance or residual scale.
    truth_collapsed: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    truth_npde: Option<NpdeRow>,
    #[serde(skip_serializing_if = "Option::is_none")]
    truth_held_out_objective: Option<f64>,
    /// The main policy's leader (the first preferred candidate, or the leading unit's first
    /// passing member), its held-out objective and its in-sample NPDE.
    #[serde(skip_serializing_if = "Option::is_none")]
    leader_candidate: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    leader_held_out_objective: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    leader_npde: Option<NpdeRow>,
    /// The fitted candidate with the lowest summed held-out objective (ties by id).
    #[serde(skip_serializing_if = "Option::is_none")]
    held_out_best_candidate: Option<String>,
    /// The leader's held-out objective is at most the truth candidate's; absent without both.
    #[serde(skip_serializing_if = "Option::is_none")]
    leader_held_out_not_worse: Option<bool>,
    /// Tuples the request enumerated, and the derivations beyond the first of every duplicate
    /// class (tuples that materialized a package another tuple had).
    tuples_planned: u64,
    duplicate_derivations: u64,
    /// The intended-use summary of every fitted candidate's fitted package, and of the truth
    /// candidate's.
    intended_use_by_candidate: BTreeMap<String, f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    truth_fit_intended_use: Option<f64>,
    stability_transitions: u64,
    stability_arms: u64,
    /// The subject-fold arms, and those among them in which some fitted candidate's training
    /// refit did not converge within the budget (a property of the fits, not of a policy).
    fold_arms: u64,
    fold_arms_with_unconverged_refit: u64,
    candidates_fitted: u64,
    failures_by_class: BTreeMap<String, u64>,
    policies: BTreeMap<String, PolicyOutcome>,
}

fn tuple_words(map: &BTreeMap<Axis, String>) -> BTreeMap<String, String> {
    map.iter()
        .map(|(a, id)| (a.word().to_string(), id.clone()))
        .collect()
}

fn structural_parameters(report: &ScreeningReport, candidate: &str) -> Option<f64> {
    report
        .candidate(candidate)?
        .stages
        .objective
        .output
        .as_ref()
        .map(|o| {
            o.comparison_result
                .parameters
                .iter()
                .filter(|p| {
                    p.kind == "fixed" || p.kind == "fixed_positive" || p.kind.starts_with("fixed")
                })
                .count() as f64
        })
}

/// What a policy's outcome is scored against: the scenario, the class declared at the cell, the
/// truth candidate, the row's candidate-level values and the truth's intended-use value.
struct ScoringContext<'a> {
    scenario: &'a Scenario,
    class: Option<&'a ClassSpec>,
    truth_id: Option<&'a str>,
    row: &'a ReplicateRow,
    truth_value: Option<f64>,
}

fn policy_outcome(
    report: &ScreeningReport,
    decision: &PolicyDecision,
    arms: &[StabilityArm],
    transitions: &[String],
    context: ScoringContext<'_>,
) -> PolicyOutcome {
    let ScoringContext {
        scenario,
        class,
        truth_id,
        row,
        truth_value,
    } = context;
    let mut transitions_by_arm_kind: BTreeMap<String, u64> = BTreeMap::new();
    let mut arms_not_counted: BTreeMap<String, BTreeMap<String, u64>> = BTreeMap::new();
    for arm in arms {
        for (reason, applies) in [
            ("unconverged_refit", !arm.refits_converged_in_arm),
            ("leader_absent", !arm.leader_in_arm),
        ] {
            if applies {
                *arms_not_counted
                    .entry(reason.to_string())
                    .or_default()
                    .entry(arm_kind(&arm.declared))
                    .or_insert(0) += 1;
            }
        }
    }
    let moved = decision
        .reasons
        .iter()
        .any(|r| matches!(r, IndeterminacyReason::StabilityTransition));
    for label in transitions.iter().filter(|_| moved) {
        let arm = arms
            .iter()
            .find(|a| a.label == *label)
            .unwrap_or_else(|| panic!("the transition {label} names no arm"));
        assert!(
            mantra_screening::arm_is_counted(arm),
            "the transition {label} names an arm that is reported, not counted"
        );
        *transitions_by_arm_kind
            .entry(arm_kind(&arm.declared))
            .or_insert(0) += 1;
    }
    let tuple_of = |id: &str| -> BTreeMap<String, String> {
        report
            .candidate(id)
            .map(|r| tuple_words(&r.axes))
            .unwrap_or_default()
    };
    let (outcome, preferred_ids, retained_ids): (String, Vec<String>, Vec<String>) =
        match &decision.outcome {
            DecisionOutcome::Preferred { candidates, .. } => (
                "preferred".to_string(),
                candidates.clone(),
                candidates.clone(),
            ),
            DecisionOutcome::PlausibleAlternatives {
                leader,
                alternatives,
            } => {
                let mut retained: Vec<String> = Vec::new();
                if let Some(leader) = leader {
                    for unit in &decision.units {
                        if unit.id == *leader {
                            retained.extend(unit.passing.iter().cloned());
                        }
                    }
                }
                retained.extend(alternatives.iter().cloned());
                ("plausible_alternatives".to_string(), Vec::new(), retained)
            }
            DecisionOutcome::GeometricallyIndeterminate { retained } => (
                "geometrically_indeterminate".to_string(),
                Vec::new(),
                retained.clone(),
            ),
        };
    let preferred: Vec<BTreeMap<String, String>> =
        preferred_ids.iter().map(|c| tuple_of(c)).collect();
    let retained: Vec<BTreeMap<String, String>> =
        retained_ids.iter().map(|c| tuple_of(c)).collect();
    let truth_tuple = &scenario.truth_tuple;
    let matches =
        |t: &BTreeMap<String, String>| truth_tuple.iter().all(|(a, id)| t.get(a) == Some(id));
    let class_members: Vec<&BTreeMap<String, String>> =
        class.iter().flat_map(|c| c.members.iter()).collect();
    let in_class = |t: &BTreeMap<String, String>| {
        class_members
            .iter()
            .any(|m| m.iter().all(|(a, id)| t.get(a) == Some(id)))
    };
    // Recovery: the preferred unit holds the truth tuple; in an ambiguous scenario it must be
    // the declared class (every member), never a single member.
    let recovered = outcome == "preferred"
        && if class.is_some() {
            !class_members.is_empty()
                && class_members.iter().all(|m| {
                    preferred
                        .iter()
                        .any(|t| m.iter().all(|(a, id)| t.get(a) == Some(id)))
                })
        } else {
            preferred.iter().any(&matches)
        };
    let _ = in_class;
    let exact = outcome == "preferred" && preferred.len() == 1 && matches(&preferred[0]);
    let false_certainty = outcome == "preferred"
        && if class.is_some() {
            // Any single-candidate preference in an ambiguous scenario is false certainty.
            preferred.len() == 1
        } else {
            !preferred.iter().any(&matches)
        };
    let three_compartment_preferred = outcome == "preferred"
        && preferred
            .iter()
            .any(|t| t.get("disposition").map(String::as_str) == Some("three_compartment"));
    // The candidate a negative challenge must not prefer (ninth amendment).
    let negative_candidate_preferred = outcome == "preferred"
        && scenario.negative_tuple.as_ref().is_some_and(|negative| {
            preferred
                .iter()
                .any(|t| negative.iter().all(|(a, id)| t.get(a) == Some(id)))
        });
    let leader_margin = decision
        .margins
        .iter()
        .map(|m| m.difference)
        .min_by(|a, b| a.total_cmp(b));
    let leader_separation = decision
        .separations_used
        .iter()
        .filter_map(|s| s.minimum)
        .min_by(|a, b| a.total_cmp(b));
    let selected_complexity = match &decision.outcome {
        DecisionOutcome::Preferred { candidates, .. } => {
            let values: Vec<f64> = candidates
                .iter()
                .filter_map(|c| structural_parameters(report, c))
                .collect();
            (!values.is_empty()).then(|| values.iter().sum::<f64>() / values.len() as f64)
        }
        _ => None,
    };
    // Proposal-level confusion per axis of the space, against the truth tuple.
    let mut proposal_confusion = BTreeMap::new();
    for axis_word in scenario.space.keys() {
        let mut confusion = Confusion::default();
        if outcome == "preferred" {
            let truth_proposal = scenario.truth_tuple.get(axis_word);
            let carried: std::collections::BTreeSet<&String> =
                preferred.iter().filter_map(|t| t.get(axis_word)).collect();
            let tp = truth_proposal.is_some_and(|p| carried.contains(p));
            confusion.tp = u64::from(tp);
            confusion.missed = u64::from(!tp);
            confusion.fp = carried
                .iter()
                .filter(|p| Some(**p) != truth_proposal)
                .count() as u64;
        }
        proposal_confusion.insert(axis_word.clone(), confusion);
    }
    let false_inclusion = proposal_confusion.values().any(|c| c.fp > 0);
    let (overfit, underfit) = match (preferred_ids.as_slice(), truth_id) {
        ([single], Some(truth)) if single != truth => (
            report.decisions.ledger.nested(truth, single),
            report.decisions.ledger.nested(single, truth),
        ),
        _ => (false, false),
    };
    let preferred_equals_held_out_best = match (&outcome[..], &row.held_out_best_candidate) {
        ("preferred", Some(best)) => Some(preferred_ids.contains(best)),
        _ => None,
    };
    let envelope_factor = scenario
        .intended_use
        .as_ref()
        .map_or(1.1, |i| i.envelope_factor);
    let retained_intended_use = {
        let values: Vec<f64> = retained_ids
            .iter()
            .filter_map(|id| row.intended_use_by_candidate.get(id).copied())
            .collect();
        match truth_value {
            Some(truth) if !values.is_empty() && values.len() == retained_ids.len() => {
                let minimum = values.iter().cloned().fold(f64::INFINITY, f64::min);
                let maximum = values.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                Some(RetainedSpread {
                    candidates: values.len() as u64,
                    minimum,
                    maximum,
                    spread_ratio: (minimum > 0.0).then(|| maximum / minimum),
                    truth_within_envelope: minimum / envelope_factor <= truth
                        && truth <= maximum * envelope_factor,
                })
            }
            _ => None,
        }
    };
    PolicyOutcome {
        outcome,
        preferred,
        retained,
        proposal_confusion,
        false_inclusion,
        overfit,
        underfit,
        preferred_equals_held_out_best,
        retained_intended_use,
        reasons: decision.reasons.iter().map(|r| format!("{r:?}")).collect(),
        transitions_by_arm_kind,
        arms_not_counted,
        recovered,
        exact,
        false_certainty,
        leader_margin,
        leader_separation,
        selected_complexity,
        three_compartment_preferred,
        negative_candidate_preferred,
    }
}

/// The seeds and policies a tier runs under: its own where it declares them (the pilot), the
/// protocol's otherwise.
struct TierRun<'a> {
    seeds: &'a Seeds,
    policies: &'a [String],
}

/// A replicate's screening as `MANTRA_SCREENING_STUDY_DUMP` saved it: the report and every
/// artifact under the directory of its stem. A candidate whose uncertainty summary records no
/// parameter intervals (a screening below policy version 6) gets them from its saved fit's own
/// uncertainty report, which is what a version 6 screening of the same fit records.
fn saved_screening(
    dir: &Path,
    stem: &str,
) -> Result<(BTreeMap<String, Vec<u8>>, ScreeningReport), String> {
    let path = dir.join(format!("{stem}.json"));
    let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut report: ScreeningReport =
        serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut artifacts = BTreeMap::new();
    let base = dir.join(stem);
    let mut pending = vec![base.clone()];
    while let Some(folder) = pending.pop() {
        for entry in std::fs::read_dir(&folder).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.is_dir() {
                pending.push(path);
            } else {
                let key = path
                    .strip_prefix(&base)
                    .unwrap()
                    .to_string_lossy()
                    .replace('\\', "/");
                let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
                artifacts.insert(key, bytes);
            }
        }
    }
    for record in &mut report.ledger {
        let fit = artifacts.get(&mantra_screening::candidate_artifact(
            &record.candidate_id,
            "fit",
        ));
        let Some(summary) = record
            .stages
            .objective
            .output
            .as_mut()
            .and_then(|o| o.uncertainty.output.as_mut())
        else {
            continue;
        };
        if !summary.parameters.is_empty() {
            continue;
        }
        let Some(uncertainty) = fit
            .and_then(|bytes| serde_json::from_slice::<Value>(bytes).ok())
            .and_then(|value| value.get("uncertainty").cloned())
        else {
            continue;
        };
        summary.parameters = match serde_json::from_value::<mantra_fit::ParameterUncertaintyReport>(
            uncertainty.clone(),
        ) {
            Ok(population) => {
                mantra_screening::stages::objective::population_intervals(&population)
            }
            Err(_) => serde_json::from_value::<mantra_fit::OccasionParameterUncertaintyReport>(
                uncertainty,
            )
            .map(|occasion| mantra_screening::stages::objective::occasion_intervals(&occasion))
            .unwrap_or_default(),
        };
    }
    Ok((artifacts, report))
}

fn run_replicate(
    built: &Built,
    scenario: &Scenario,
    protocol: &Protocol,
    run: &TierRun<'_>,
    information: Information,
    replicate: usize,
) -> ReplicateRow {
    let mut row = ReplicateRow {
        replicate,
        generated: false,
        evaluable: false,
        error: None,
        truth_candidate: None,
        truth_fitted: false,
        truth_converged: false,
        truth_uncertainty_qualified: false,
        truth_metric_outcome: None,
        truth_identifiability_state: None,
        truth_failed_gates: Vec::new(),
        truth_cl: None,
        truth_cl_sd: None,
        truth_v: None,
        truth_v_sd: None,
        truth_estimates: BTreeMap::new(),
        truth_uninformed_coordinates: Vec::new(),
        truth_collapsed: false,
        truth_npde: None,
        truth_held_out_objective: None,
        leader_candidate: None,
        leader_held_out_objective: None,
        leader_npde: None,
        held_out_best_candidate: None,
        leader_held_out_not_worse: None,
        tuples_planned: 0,
        duplicate_derivations: 0,
        intended_use_by_candidate: BTreeMap::new(),
        truth_fit_intended_use: None,
        stability_transitions: 0,
        stability_arms: 0,
        fold_arms: 0,
        fold_arms_with_unconverged_refit: 0,
        candidates_fitted: 0,
        failures_by_class: BTreeMap::new(),
        policies: BTreeMap::new(),
    };
    let truth = load_model_package(&built.truth).unwrap().package;
    let base = load_model_package(&built.base).unwrap().package;
    let events = generate(
        &truth,
        scenario.design(built.oral),
        information,
        &scenario.id,
        replicate,
        run.seeds.truth,
    );
    row.generated = true;
    let population: SegmentedPopulation = compile_event_document(&events).unwrap();
    let fingerprint = mantra_data::semantic_fingerprint(&events).unwrap();
    let versions = main_policy_versions(run.policies);
    let base_hash = base.semantic_hash().unwrap();
    let request = request(
        built,
        scenario,
        information,
        &protocol.request,
        run.seeds,
        RequestIdentity {
            policy_version: *versions.iter().max().unwrap(),
            population_separation_threshold: protocol
                .request
                .population_separation_threshold
                .or_else(|| {
                    run.policies.iter().find_map(|name| {
                        name.strip_prefix(&format!("{POLICY_ID}/"))
                            .and_then(|word| parse_policy_version(word).1)
                    })
                }),
            // The rule decides from the report, never what the report holds: the request takes the
            // protocol's, or the first listed variant's, and every other variant is re-decided.
            stability_arm_rule: protocol
                .request
                .stability_arm_rule
                .as_deref()
                .map(arm_rule_of)
                .or_else(|| {
                    run.policies.iter().find_map(|name| {
                        name.strip_prefix(&format!("{POLICY_ID}/"))
                            .and_then(|word| parse_policy_variant(word).rule)
                    })
                }),
            nested_extension_band: protocol.request.nested_extension_band.or_else(|| {
                run.policies.iter().find_map(|name| {
                    name.strip_prefix(&format!("{POLICY_ID}/"))
                        .and_then(|word| parse_policy_variant(word).band)
                })
            }),
            extension_equivalence: protocol.request.extension_equivalence.or_else(|| {
                run.policies.iter().find_map(|name| {
                    name.strip_prefix(&format!("{POLICY_ID}/"))
                        .and_then(|word| parse_policy_variant(word).equivalence)
                })
            }),
            base_hash: &base_hash,
            fingerprint: &fingerprint,
        },
    );
    let stem = format!(
        "{}_{}x{}_{replicate}",
        scenario.id, information.subjects, information.samples
    );
    // `MANTRA_SCREENING_STUDY_REDECIDE=DIR` reads every replicate's screening back from a
    // directory `MANTRA_SCREENING_STUDY_DUMP` wrote, in place of screening it, and decides it
    // under the listed policies: a policy that is a pure function of the report is evaluated on
    // the saved screenings without a fit. Never part of the study's own output.
    let redecide = std::env::var_os("MANTRA_SCREENING_STUDY_REDECIDE").map(PathBuf::from);
    let (artifacts, report) = if let Some(dir) = &redecide {
        match saved_screening(dir, &stem) {
            Ok(saved) => saved,
            Err(error) => {
                eprintln!("the saved screening {stem} cannot be read: {error}");
                row.error = Some(format!("the saved screening cannot be read: {error}"));
                return row;
            }
        }
    } else {
        match screen(
            &built.base,
            &events,
            &population,
            &request,
            &RuntimePolicy::default(),
            &Runtime::default(),
        ) {
            Ok(screened) => (screened.artifacts, screened.report),
            Err(error) => {
                eprintln!(
                    "{} {}x{} replicate {replicate}: the screening failed: {error}",
                    scenario.id, information.subjects, information.samples
                );
                row.error = Some(error.to_string());
                return row;
            }
        }
    };
    // `MANTRA_SCREENING_STUDY_DUMP=DIR` writes every replicate's full screening report there,
    // with its generated events and the bundle artifacts (every candidate's package, fit and
    // diagnostics) under a directory of the same stem, for reading a decision's gates or
    // reproducing one fit by hand; never part of the study's own output.
    if let Some(dir) =
        std::env::var_os("MANTRA_SCREENING_STUDY_DUMP").filter(|_| redecide.is_none())
    {
        let dir = PathBuf::from(dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join(format!("{stem}.json")),
            serde_json::to_vec(&report).unwrap(),
        )
        .unwrap();
        std::fs::write(
            dir.join(format!("{stem}.events.json")),
            serde_json::to_vec_pretty(&events).unwrap(),
        )
        .unwrap();
        for (path, bytes) in &artifacts {
            let target = dir.join(&stem).join(path);
            std::fs::create_dir_all(target.parent().unwrap()).unwrap();
            std::fs::write(target, bytes).unwrap();
        }
    }
    row.evaluable = true;
    row.candidates_fitted = report.denominators.fitted;
    row.failures_by_class = report
        .denominators
        .failed_by_class
        .iter()
        .map(|(c, n)| (c.word().to_string(), *n))
        .collect();
    row.stability_arms = report.stability.len() as u64;
    row.stability_transitions = report.decisions.stability_transitions.len() as u64;
    let folds: Vec<&StabilityArm> = report
        .stability
        .iter()
        .filter(|a| matches!(a.declared, ArmDeclaration::SubjectFold { .. }))
        .collect();
    row.fold_arms = folds.len() as u64;
    row.fold_arms_with_unconverged_refit =
        folds.iter().filter(|a| !a.refits_converged_in_arm).count() as u64;
    let truth_node = report
        .universe
        .node_for_tuple(&tuple(&scenario.truth_tuple));
    if let Some(node) = truth_node {
        row.truth_candidate = Some(node.candidate_id.clone());
        if let Some(record) = report.candidate(&node.candidate_id) {
            if let Some(output) = &record.stages.objective.output {
                row.truth_fitted = true;
                row.truth_converged = output.fit.converged;
                row.truth_uncertainty_qualified = output
                    .uncertainty
                    .output
                    .as_ref()
                    .is_some_and(|u| u.qualification.qualified());
                row.truth_metric_outcome = output
                    .uncertainty
                    .output
                    .as_ref()
                    .map(|u| format!("{:?}", u.qualification.metric()));
                row.truth_identifiability_state = record
                    .stages
                    .population_geometry
                    .iter()
                    .find_map(|g| g.output.as_ref().and_then(|o| o.identifiability_state))
                    .map(|state| format!("{state:?}"));
                row.truth_failed_gates = report
                    .decisions
                    .main
                    .gates
                    .get(&node.candidate_id)
                    .map(|gates| {
                        gates
                            .iter()
                            .filter(|g| !g.holds)
                            .map(|g| g.gate.word().to_string())
                            .collect()
                    })
                    .unwrap_or_default();
                for p in &output.comparison_result.parameters {
                    if p.id == "CL" {
                        row.truth_cl = Some(p.estimate);
                        row.truth_cl_sd = p.standard_deviation;
                    }
                    if p.id == "V" {
                        row.truth_v = Some(p.estimate);
                        row.truth_v_sd = p.standard_deviation;
                    }
                    row.truth_estimates.insert(
                        p.id.clone(),
                        Estimate {
                            kind: p.kind.clone(),
                            estimate: p.estimate,
                            sd: p.standard_deviation,
                        },
                    );
                }
                let eta_order: Vec<String> = output
                    .comparison_result
                    .parameters
                    .iter()
                    .filter_map(|p| {
                        p.id.strip_prefix("omega_variance[")
                            .and_then(|r| r.strip_suffix(']'))
                            .map(str::to_string)
                    })
                    .collect();
                if let Some(uncertainty) = &output.uncertainty.output {
                    let spectrum = &uncertainty.metric_spectrum;
                    for direction in &spectrum.directions {
                        if direction.sign != EigenvalueSign::NumericallyZero {
                            continue;
                        }
                        let Some(index) = (0..direction.vector.len()).max_by(|a, b| {
                            direction.vector[*a]
                                .abs()
                                .total_cmp(&direction.vector[*b].abs())
                        }) else {
                            continue;
                        };
                        row.truth_uninformed_coordinates.push(coordinate_parameter(
                            &spectrum.parameters[index],
                            &eta_order,
                        ));
                    }
                }
                row.truth_collapsed = output
                    .fit
                    .boundary_diagnostics
                    .iter()
                    .any(|d| d.contains("collapsed") || d.contains("negligible information"));
                row.truth_npde = output
                    .predictive
                    .in_sample_npde
                    .output
                    .as_ref()
                    .map(npde_row);
                row.truth_held_out_objective = output
                    .predictive
                    .held_out_leave_subjects_out
                    .output
                    .as_ref()
                    .and_then(|h| h.summed_held_out_objective);
            }
        }
    }
    row.tuples_planned = report.denominators.planned;
    row.duplicate_derivations = report
        .universe
        .duplicate_classes
        .iter()
        .map(|c| c.derivations.len().saturating_sub(1) as u64)
        .sum();
    if let Some(intended) = &scenario.intended_use {
        for record in report.ledger.iter().filter(|r| r.fitted()) {
            let path = mantra_screening::candidate_artifact(&record.candidate_id, "fitted.model");
            if let Some(value) = artifacts
                .get(&path)
                .and_then(|bytes| typical_prediction(bytes, intended))
            {
                row.intended_use_by_candidate
                    .insert(record.candidate_id.clone(), value);
            }
        }
        row.truth_fit_intended_use = row
            .truth_candidate
            .as_ref()
            .and_then(|id| row.intended_use_by_candidate.get(id).copied());
    }
    let held_out_of = |id: &str| -> Option<f64> {
        report
            .candidate(id)
            .and_then(|r| r.stages.objective.output.as_ref())
            .and_then(|o| o.predictive.held_out_leave_subjects_out.output.as_ref())
            .and_then(|h| h.summed_held_out_objective)
    };
    row.held_out_best_candidate = report
        .ledger
        .iter()
        .filter(|r| r.fitted())
        .filter_map(|r| held_out_of(&r.candidate_id).map(|v| (v, r.candidate_id.clone())))
        .min_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)))
        .map(|(_, id)| id);
    let leader_id = match &report.decisions.main.outcome {
        DecisionOutcome::Preferred { candidates, .. } => candidates.first().cloned(),
        DecisionOutcome::PlausibleAlternatives { leader, .. } => leader.as_ref().and_then(|l| {
            report
                .decisions
                .main
                .units
                .iter()
                .find(|u| u.id == *l)
                .and_then(|u| u.passing.first().cloned())
        }),
        DecisionOutcome::GeometricallyIndeterminate { .. } => None,
    };
    if let Some(leader) = leader_id {
        row.leader_held_out_objective = held_out_of(&leader);
        row.leader_npde = report
            .candidate(&leader)
            .and_then(|r| r.stages.objective.output.as_ref())
            .and_then(|o| o.predictive.in_sample_npde.output.as_ref())
            .map(npde_row);
        row.leader_candidate = Some(leader);
    }
    row.leader_held_out_not_worse =
        match (row.leader_held_out_objective, row.truth_held_out_objective) {
            (Some(leader), Some(truth)) => Some(leader <= truth),
            _ => None,
        };
    let truth_id = row.truth_candidate.clone();
    let truth_value = scenario
        .intended_use
        .as_ref()
        .and_then(|intended| typical_prediction(&built.truth, intended));
    // Every listed policy by name: the request's main version from the report, every other
    // listed version re-decided with its own stability arms on the same report (a pure
    // function of it), the baselines from the report's.
    for name in run.policies {
        let (decision, arms, transitions): (PolicyDecision, Vec<StabilityArm>, Vec<String>) =
            if let Some(spec_word) = name.strip_prefix(&format!("{POLICY_ID}/")) {
                let PolicyVariant {
                    version,
                    threshold,
                    rule,
                    band,
                    equivalence,
                } = parse_policy_variant(spec_word);
                // The request's own levers fill what the variant leaves unsaid.
                let levers = variant_policy(
                    &PolicyVariant {
                        version,
                        threshold,
                        rule: rule.or(request.policy.stability_arm_rule),
                        band: band.or(request.policy.nested_extension_band),
                        equivalence: equivalence.or(request.policy.extension_equivalence),
                    },
                    protocol.request.separation_threshold,
                    request
                        .policy
                        .reads_population_separation()
                        .then_some(request.policy.separation_threshold),
                );
                let mut spec = request.policy.clone();
                spec.preset = levers.preset;
                spec.separation_threshold = levers.separation_threshold;
                spec.stability_arm_rule = levers.stability_arm_rule;
                spec.nested_extension_band = levers.nested_extension_band;
                spec.extension_equivalence = levers.extension_equivalence;
                if redecide.is_none() && spec == request.policy {
                    (
                        report.decisions.main.clone(),
                        report.stability.clone(),
                        report.decisions.stability_transitions.clone(),
                    )
                } else {
                    let (decisions, arms) =
                        mantra_screening::decide_all(&report, &spec, &request.stability);
                    (decisions.main, arms, decisions.stability_transitions)
                }
            } else {
                let (id, version) = name.split_once('/').unwrap();
                let decision = report
                    .decisions
                    .baselines
                    .iter()
                    .find(|b| {
                        b.policy.id == id
                            && b.policy.version.map(|v| v.to_string()).as_deref() == Some(version)
                    })
                    .unwrap_or_else(|| panic!("the report carries no baseline {name}"))
                    .clone();
                (decision, Vec::new(), Vec::new())
            };
        let outcome = policy_outcome(
            &report,
            &decision,
            &arms,
            &transitions,
            ScoringContext {
                scenario,
                class: class_at(scenario, information),
                truth_id: truth_id.as_deref(),
                row: &row,
                truth_value,
            },
        );
        row.policies.insert(name.clone(), outcome);
    }
    row
}

fn npde_row(summary: &mantra_screening::stages::objective::NpdeSummary) -> NpdeRow {
    NpdeRow {
        records: summary.records,
        records_without_npde: summary.records_without_npde,
        mean: summary.mean,
        variance: summary.variance,
    }
}

// ---- aggregation ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
struct Rate {
    count: u64,
    denominator: u64,
    rate: f64,
    wilson_low: f64,
    wilson_high: f64,
    half_width: f64,
}

fn rate(count: u64, denominator: u64) -> Rate {
    let n = denominator as f64;
    if denominator == 0 {
        return Rate {
            count,
            denominator,
            rate: 0.0,
            wilson_low: 0.0,
            wilson_high: 1.0,
            half_width: 0.5,
        };
    }
    let p = count as f64 / n;
    let z = 1.959963984540054;
    let centre = (p + z * z / (2.0 * n)) / (1.0 + z * z / n);
    let half = z * (p * (1.0 - p) / n + z * z / (4.0 * n * n)).sqrt() / (1.0 + z * z / n);
    Rate {
        count,
        denominator,
        rate: p,
        wilson_low: (centre - half).max(0.0),
        wilson_high: (centre + half).min(1.0),
        half_width: half,
    }
}

#[derive(Debug, Clone, Serialize)]
struct PolicySummary {
    preferred: Rate,
    plausible_alternatives: Rate,
    geometrically_indeterminate: Rate,
    recovery: Rate,
    exact_recovery: Rate,
    false_certainty: Rate,
    /// Indeterminate in a recoverable scenario.
    false_indeterminacy: Rate,
    /// A class or an indeterminate result in an ambiguous scenario.
    class_or_indeterminate: Rate,
    three_compartment_preferred: Rate,
    /// Where the scenario declares a negative candidate (ninth amendment).
    #[serde(skip_serializing_if = "Option::is_none")]
    negative_candidate_preferred: Option<Rate>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mean_leader_margin: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mean_leader_separation: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mean_selected_complexity: Option<f64>,
    /// The Monte Carlo standard errors of the three means above (fourth amendment).
    #[serde(skip_serializing_if = "Option::is_none")]
    mean_leader_margin_se: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mean_leader_separation_se: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mean_selected_complexity_se: Option<f64>,
    /// Over planned replicates: the proposal-level confusion summed per axis, and the rates of
    /// false inclusion, overfit, underfit and agreement of the preference with the held-out
    /// best candidate.
    proposal_confusion: BTreeMap<String, Confusion>,
    false_inclusion: Rate,
    overfit: Rate,
    underfit: Rate,
    preferred_equals_held_out_best: Rate,
    retained_intended_use: RetainedSummary,
    reasons: BTreeMap<String, u64>,
    /// Over evaluable replicates: the arms that moved the decision, by declared kind, and the
    /// arms reported and not counted, by reason and kind.
    transitions_by_arm_kind: BTreeMap<String, u64>,
    arms_not_counted: BTreeMap<String, BTreeMap<String, u64>>,
}

/// The intended-use spread over the retained set, over the replicates that have one.
#[derive(Debug, Clone, Serialize)]
struct RetainedSummary {
    replicates_with_a_set: u64,
    spread_ratio: MeanSe,
    /// Over planned replicates: the truth's value within the retained set's envelope.
    truth_within_envelope: Rate,
    /// Over planned replicates: a retained set of one candidate (a point, no spread).
    single_candidate: Rate,
}

#[derive(Debug, Clone, Serialize)]
struct ParameterRecovery {
    truth: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    bias: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rmse: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    empirical_sd: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mean_reported_sd: Option<f64>,
    coverage_95: Rate,
    estimates: u64,
    /// The Monte Carlo standard error of the bias, and the mean width of the nominal 95%
    /// interval (`2 x 1.96 x reported SD`) over the estimates that have one.
    #[serde(skip_serializing_if = "Option::is_none")]
    bias_se: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mean_interval_width: Option<f64>,
    /// For a variance, covariance or residual parameter: the replicates in which the truth fit's
    /// metric carries no information on it, or its boundary diagnostics report it collapsed;
    /// absent for a fixed effect.
    #[serde(skip_serializing_if = "Option::is_none")]
    collapsed: Option<Rate>,
}

#[derive(Debug, Clone, Serialize)]
struct Counts {
    planned: u64,
    generated: u64,
    evaluable: u64,
    failed: u64,
    summarized: u64,
}

#[derive(Debug, Clone, Serialize)]
struct Cell {
    information: Information,
    counts: Counts,
    truth_fitted: Rate,
    truth_converged: Rate,
    truth_uncertainty_qualified: Rate,
    /// The truth candidate passed every gate of the main policy.
    truth_passes_all_gates: Rate,
    /// The truth candidate's expected information at its fitted point had full numerical rank.
    truth_locally_identified: Rate,
    /// The main policy's gates the truth candidate failed, counted over replicates.
    truth_failed_gate_counts: BTreeMap<String, u64>,
    truth_metric_outcomes: BTreeMap<String, u64>,
    cl: ParameterRecovery,
    v: ParameterRecovery,
    /// Every parameter of the truth (fixed, residual, Omega cells) from the truth candidate's own
    /// fit: unconditional over planned replicates, and conditional on a qualified uncertainty
    /// report (the coverage denominator is then the qualified count).
    parameters: BTreeMap<String, ParameterRecovery>,
    parameters_conditional: BTreeMap<String, ParameterRecovery>,
    /// The truth fit's boundary diagnostics report a collapse, over planned replicates.
    truth_collapsed: Rate,
    /// The in-sample NPDE of the truth candidate and of the leader: the mean of the per-replicate
    /// means and of the per-replicate variances, each with its standard error.
    npde: NpdeCell,
    /// Over planned replicates: the leader's held-out objective at most the truth's, and the
    /// held-out best candidate the truth.
    held_out_leader_not_worse: Rate,
    held_out_best_is_truth: Rate,
    #[serde(skip_serializing_if = "Option::is_none")]
    mean_held_out_truth_se: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mean_held_out_leader_se: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mean_stability_transitions_se: Option<f64>,
    /// Derivations beyond the first of every duplicate class over the tuples enumerated, summed
    /// over evaluable replicates.
    tuples_planned: u64,
    duplicate_derivations: u64,
    duplicate_rate: f64,
    /// The truth candidate's fitted intended-use summary against the truth's own.
    #[serde(skip_serializing_if = "Option::is_none")]
    intended_use_truth_fit: Option<IntendedUseRecovery>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mean_held_out_truth: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mean_held_out_leader: Option<f64>,
    mean_stability_transitions: f64,
    /// Over evaluable replicates: the subject-fold arms, and those in which some fitted
    /// candidate's training refit did not converge within the budget.
    fold_arms: u64,
    fold_arms_with_unconverged_refit: u64,
    failures_by_class: BTreeMap<String, u64>,
    policies: BTreeMap<String, PolicySummary>,
    replicates: Vec<ReplicateRow>,
}

#[derive(Debug, Clone, Serialize)]
struct NpdeCell {
    truth_mean: MeanSe,
    truth_variance: MeanSe,
    leader_mean: MeanSe,
    leader_variance: MeanSe,
}

#[derive(Debug, Clone, Serialize)]
struct IntendedUseRecovery {
    truth: f64,
    estimates: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    bias: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    bias_se: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rmse: Option<f64>,
}

fn mean(values: &[f64]) -> Option<f64> {
    (!values.is_empty()).then(|| values.iter().sum::<f64>() / values.len() as f64)
}

fn recovery(truth: f64, estimates: &[(f64, Option<f64>)], planned: u64) -> ParameterRecovery {
    let values: Vec<f64> = estimates.iter().map(|(e, _)| *e).collect();
    let bias = mean(&values).map(|m| m - truth);
    let rmse = mean(
        &values
            .iter()
            .map(|e| (e - truth).powi(2))
            .collect::<Vec<_>>(),
    )
    .map(f64::sqrt);
    let empirical_sd = mean(&values).and_then(|m| {
        (values.len() > 1).then(|| {
            (values.iter().map(|e| (e - m).powi(2)).sum::<f64>() / (values.len() - 1) as f64).sqrt()
        })
    });
    let reported: Vec<f64> = estimates.iter().filter_map(|(_, sd)| *sd).collect();
    let covered = estimates
        .iter()
        .filter(|(e, sd)| sd.is_some_and(|sd| (e - truth).abs() <= 1.96 * sd))
        .count() as u64;
    ParameterRecovery {
        truth,
        bias,
        rmse,
        empirical_sd,
        mean_reported_sd: mean(&reported),
        coverage_95: rate(covered, planned),
        estimates: values.len() as u64,
        bias_se: mean_se(&values).se,
        mean_interval_width: mean(
            &reported
                .iter()
                .map(|sd| 2.0 * 1.96 * sd)
                .collect::<Vec<_>>(),
        ),
        collapsed: None,
    }
}

fn summarize(
    scenario: &Scenario,
    built: &Built,
    information: Information,
    policies: &[String],
    rows: Vec<ReplicateRow>,
) -> Cell {
    let planned = rows.len() as u64;
    let generated = rows.iter().filter(|r| r.generated).count() as u64;
    let evaluable = rows.iter().filter(|r| r.evaluable).count() as u64;
    let mut failures_by_class = BTreeMap::new();
    for r in &rows {
        for (c, n) in &r.failures_by_class {
            *failures_by_class.entry(c.clone()).or_insert(0) += n;
        }
    }
    let count = |f: &dyn Fn(&ReplicateRow) -> bool| rows.iter().filter(|r| f(r)).count() as u64;
    let mut summaries = BTreeMap::new();
    for policy in policies {
        let outcome = |r: &ReplicateRow, word: &str| {
            r.policies.get(policy).is_some_and(|p| p.outcome == word)
        };
        let flag = |r: &ReplicateRow, f: &dyn Fn(&PolicyOutcome) -> bool| {
            r.policies.get(policy).is_some_and(f)
        };
        let margins: Vec<f64> = rows
            .iter()
            .filter_map(|r| r.policies.get(policy).and_then(|p| p.leader_margin))
            .collect();
        let separations: Vec<f64> = rows
            .iter()
            .filter_map(|r| r.policies.get(policy).and_then(|p| p.leader_separation))
            .collect();
        let complexity: Vec<f64> = rows
            .iter()
            .filter_map(|r| r.policies.get(policy).and_then(|p| p.selected_complexity))
            .collect();
        let mut reasons = BTreeMap::new();
        let mut transitions_by_arm_kind: BTreeMap<String, u64> = BTreeMap::new();
        let mut arms_not_counted: BTreeMap<String, BTreeMap<String, u64>> = BTreeMap::new();
        for r in &rows {
            if let Some(p) = r.policies.get(policy) {
                for reason in &p.reasons {
                    *reasons.entry(reason.clone()).or_insert(0) += 1;
                }
                for (kind, n) in &p.transitions_by_arm_kind {
                    *transitions_by_arm_kind.entry(kind.clone()).or_insert(0) += n;
                }
                for (reason, kinds) in &p.arms_not_counted {
                    for (kind, n) in kinds {
                        *arms_not_counted
                            .entry(reason.clone())
                            .or_default()
                            .entry(kind.clone())
                            .or_insert(0) += n;
                    }
                }
            }
        }
        let ambiguous = class_at(scenario, information).is_some();
        let mut proposal_confusion: BTreeMap<String, Confusion> = BTreeMap::new();
        for r in &rows {
            if let Some(p) = r.policies.get(policy) {
                for (axis_word, c) in &p.proposal_confusion {
                    let total = proposal_confusion.entry(axis_word.clone()).or_default();
                    total.tp += c.tp;
                    total.fp += c.fp;
                    total.missed += c.missed;
                }
            }
        }
        let spread_ratios: Vec<f64> = rows
            .iter()
            .filter_map(|r| r.policies.get(policy))
            .filter_map(|p| p.retained_intended_use.as_ref())
            .filter_map(|s| s.spread_ratio)
            .collect();
        let with_a_set = rows
            .iter()
            .filter_map(|r| r.policies.get(policy))
            .filter(|p| p.retained_intended_use.is_some())
            .count() as u64;
        summaries.insert(
            policy.clone(),
            PolicySummary {
                preferred: rate(count(&|r| outcome(r, "preferred")), planned),
                plausible_alternatives: rate(
                    count(&|r| outcome(r, "plausible_alternatives")),
                    planned,
                ),
                geometrically_indeterminate: rate(
                    count(&|r| outcome(r, "geometrically_indeterminate")),
                    planned,
                ),
                recovery: rate(count(&|r| flag(r, &|p| p.recovered)), planned),
                exact_recovery: rate(count(&|r| flag(r, &|p| p.exact)), planned),
                false_certainty: rate(count(&|r| flag(r, &|p| p.false_certainty)), planned),
                false_indeterminacy: rate(
                    if ambiguous {
                        0
                    } else {
                        count(&|r| outcome(r, "geometrically_indeterminate"))
                    },
                    planned,
                ),
                class_or_indeterminate: rate(
                    if ambiguous {
                        count(&|r| {
                            outcome(r, "geometrically_indeterminate")
                                || flag(r, &|p| p.outcome == "preferred" && p.preferred.len() > 1)
                                || outcome(r, "plausible_alternatives")
                        })
                    } else {
                        0
                    },
                    planned,
                ),
                three_compartment_preferred: rate(
                    count(&|r| flag(r, &|p| p.three_compartment_preferred)),
                    planned,
                ),
                negative_candidate_preferred: scenario.negative_tuple.as_ref().map(|_| {
                    rate(
                        count(&|r| flag(r, &|p| p.negative_candidate_preferred)),
                        planned,
                    )
                }),
                mean_leader_margin: mean(&margins),
                mean_leader_separation: mean(&separations),
                mean_selected_complexity: mean(&complexity),
                mean_leader_margin_se: mean_se(&margins).se,
                mean_leader_separation_se: mean_se(&separations).se,
                mean_selected_complexity_se: mean_se(&complexity).se,
                proposal_confusion,
                false_inclusion: rate(count(&|r| flag(r, &|p| p.false_inclusion)), planned),
                overfit: rate(count(&|r| flag(r, &|p| p.overfit)), planned),
                underfit: rate(count(&|r| flag(r, &|p| p.underfit)), planned),
                preferred_equals_held_out_best: rate(
                    count(&|r| flag(r, &|p| p.preferred_equals_held_out_best == Some(true))),
                    planned,
                ),
                retained_intended_use: RetainedSummary {
                    replicates_with_a_set: with_a_set,
                    spread_ratio: mean_se(&spread_ratios),
                    truth_within_envelope: rate(
                        count(&|r| {
                            flag(r, &|p| {
                                p.retained_intended_use
                                    .as_ref()
                                    .is_some_and(|s| s.truth_within_envelope)
                            })
                        }),
                        planned,
                    ),
                    single_candidate: rate(
                        count(&|r| {
                            flag(r, &|p| {
                                p.retained_intended_use
                                    .as_ref()
                                    .is_some_and(|s| s.candidates == 1)
                            })
                        }),
                        planned,
                    ),
                },
                reasons,
                transitions_by_arm_kind,
                arms_not_counted,
            },
        );
    }
    let cl: Vec<(f64, Option<f64>)> = rows
        .iter()
        .filter_map(|r| r.truth_cl.map(|e| (e, r.truth_cl_sd)))
        .collect();
    let v: Vec<(f64, Option<f64>)> = rows
        .iter()
        .filter_map(|r| r.truth_v.map(|e| (e, r.truth_v_sd)))
        .collect();
    let held_truth: Vec<f64> = rows
        .iter()
        .filter_map(|r| r.truth_held_out_objective)
        .collect();
    let held_leader: Vec<f64> = rows
        .iter()
        .filter_map(|r| r.leader_held_out_objective)
        .collect();
    let transitions: Vec<f64> = rows
        .iter()
        .filter(|r| r.evaluable)
        .map(|r| r.stability_transitions as f64)
        .collect();
    // Every parameter of the truth, from the truth candidate's own fit.
    let truths = truth_values(&load_model_package(&built.truth).unwrap().package);
    let mut parameters = BTreeMap::new();
    let mut parameters_conditional = BTreeMap::new();
    let qualified = rows
        .iter()
        .filter(|r| r.truth_uncertainty_qualified)
        .count() as u64;
    for (id, truth) in &truths {
        let estimates: Vec<(f64, Option<f64>)> = rows
            .iter()
            .filter_map(|r| r.truth_estimates.get(id).map(|e| (e.estimate, e.sd)))
            .collect();
        if estimates.is_empty() {
            continue;
        }
        let conditional: Vec<(f64, Option<f64>)> = rows
            .iter()
            .filter(|r| r.truth_uncertainty_qualified)
            .filter_map(|r| r.truth_estimates.get(id).map(|e| (e.estimate, e.sd)))
            .collect();
        let collapsed = (truth.kind != "fixed").then(|| {
            rate(
                count(&|r| {
                    r.truth_uninformed_coordinates.iter().any(|c| c == id)
                        || (r.truth_collapsed
                            && r.truth_estimates.get(id).is_some_and(|e| {
                                e.kind != "fixed"
                                    && e.estimate.abs() < 1e-6 * truth.estimate.abs().max(1e-300)
                            }))
                }),
                planned,
            )
        });
        let mut unconditional = recovery(truth.estimate, &estimates, planned);
        unconditional.collapsed = collapsed.clone();
        parameters.insert(id.clone(), unconditional);
        let mut conditional = recovery(truth.estimate, &conditional, qualified);
        conditional.collapsed = None;
        parameters_conditional.insert(id.clone(), conditional);
    }
    let npde_of = |select: &dyn Fn(&ReplicateRow) -> Option<&NpdeRow>, mean_or_variance: bool| {
        mean_se(
            &rows
                .iter()
                .filter_map(select)
                .filter_map(|n| if mean_or_variance { n.mean } else { n.variance })
                .collect::<Vec<_>>(),
        )
    };
    let intended_use_truth_fit = {
        let truth_value = scenario
            .intended_use
            .as_ref()
            .and_then(|intended| typical_prediction(&built.truth, intended));
        truth_value.map(|truth| {
            let values: Vec<f64> = rows
                .iter()
                .filter_map(|r| r.truth_fit_intended_use)
                .collect();
            IntendedUseRecovery {
                truth,
                estimates: values.len() as u64,
                bias: mean(&values).map(|m| m - truth),
                bias_se: mean_se(&values).se,
                rmse: mean(
                    &values
                        .iter()
                        .map(|v| (v - truth).powi(2))
                        .collect::<Vec<_>>(),
                )
                .map(f64::sqrt),
            }
        })
    };
    let tuples_planned: u64 = rows.iter().map(|r| r.tuples_planned).sum();
    let duplicate_derivations: u64 = rows.iter().map(|r| r.duplicate_derivations).sum();
    Cell {
        information,
        counts: Counts {
            planned,
            generated,
            evaluable,
            failed: planned - evaluable,
            summarized: evaluable,
        },
        truth_fitted: rate(count(&|r| r.truth_fitted), planned),
        truth_converged: rate(count(&|r| r.truth_converged), planned),
        truth_uncertainty_qualified: rate(count(&|r| r.truth_uncertainty_qualified), planned),
        truth_passes_all_gates: rate(
            count(&|r| r.truth_fitted && r.truth_failed_gates.is_empty()),
            planned,
        ),
        truth_locally_identified: rate(
            count(&|r| {
                r.truth_identifiability_state.as_deref() == Some("LocallyIdentifiedAtTestedPoints")
            }),
            planned,
        ),
        truth_failed_gate_counts: {
            let mut counts = BTreeMap::new();
            for r in &rows {
                for g in &r.truth_failed_gates {
                    *counts.entry(g.clone()).or_insert(0) += 1;
                }
            }
            counts
        },
        truth_metric_outcomes: {
            let mut counts = BTreeMap::new();
            for r in &rows {
                if let Some(m) = &r.truth_metric_outcome {
                    *counts.entry(m.clone()).or_insert(0) += 1;
                }
            }
            counts
        },
        cl: recovery(built.truth_cl, &cl, planned),
        v: recovery(built.truth_v, &v, planned),
        parameters,
        parameters_conditional,
        truth_collapsed: rate(count(&|r| r.truth_collapsed), planned),
        npde: NpdeCell {
            truth_mean: npde_of(&|r| r.truth_npde.as_ref(), true),
            truth_variance: npde_of(&|r| r.truth_npde.as_ref(), false),
            leader_mean: npde_of(&|r| r.leader_npde.as_ref(), true),
            leader_variance: npde_of(&|r| r.leader_npde.as_ref(), false),
        },
        held_out_leader_not_worse: rate(
            count(&|r| r.leader_held_out_not_worse == Some(true)),
            planned,
        ),
        held_out_best_is_truth: rate(
            count(&|r| {
                r.held_out_best_candidate.is_some()
                    && r.held_out_best_candidate == r.truth_candidate
            }),
            planned,
        ),
        mean_held_out_truth_se: mean_se(&held_truth).se,
        mean_held_out_leader_se: mean_se(&held_leader).se,
        mean_stability_transitions_se: mean_se(&transitions).se,
        tuples_planned,
        duplicate_derivations,
        duplicate_rate: if tuples_planned > 0 {
            duplicate_derivations as f64 / tuples_planned as f64
        } else {
            0.0
        },
        intended_use_truth_fit,
        mean_held_out_truth: mean(&held_truth),
        mean_held_out_leader: mean(&held_leader),
        mean_stability_transitions: mean(&transitions).unwrap_or(0.0),
        fold_arms: rows.iter().map(|r| r.fold_arms).sum(),
        fold_arms_with_unconverged_refit: rows
            .iter()
            .map(|r| r.fold_arms_with_unconverged_refit)
            .sum(),
        failures_by_class,
        policies: summaries,
        replicates: rows,
    }
}

// ---- limits --------------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
struct LimitOutcome {
    scenario: String,
    policy: String,
    limit: String,
    threshold: f64,
    value: f64,
    half_width: f64,
    met: bool,
}

fn evaluate_limits(scenario: &Scenario, cells: &[Cell], policies: &[String]) -> Vec<LimitOutcome> {
    let mut out = Vec::new();
    let Some(highest) = cells.last() else {
        return out;
    };
    for policy in policies {
        let at = |cell: &Cell| cell.policies[policy].clone();
        for (limit, threshold) in &scenario.limits {
            let (value, half, met) = match limit.as_str() {
                "recovery_floor_at_highest_information" => {
                    let r = at(highest).recovery;
                    (r.rate, r.half_width, r.rate >= *threshold)
                }
                "false_certainty_ceiling" => {
                    let worst = cells
                        .iter()
                        .map(|c| at(c).false_certainty)
                        .max_by(|a, b| a.rate.total_cmp(&b.rate))
                        .unwrap();
                    (worst.rate, worst.half_width, worst.rate <= *threshold)
                }
                "false_indeterminacy_ceiling_at_highest_information" => {
                    let r = at(highest).false_indeterminacy;
                    (r.rate, r.half_width, r.rate <= *threshold)
                }
                "failure_fraction_ceiling" => {
                    let worst = cells
                        .iter()
                        .map(|c| c.counts.failed as f64 / c.counts.planned.max(1) as f64)
                        .fold(0.0, f64::max);
                    (worst, 0.0, worst <= *threshold)
                }
                "class_or_indeterminate_floor" => {
                    let r = at(highest).class_or_indeterminate;
                    (r.rate, r.half_width, r.rate >= *threshold)
                }
                "class_or_indeterminate_floor_at_lowest_information" => {
                    let r = at(&cells[0]).class_or_indeterminate;
                    (r.rate, r.half_width, r.rate >= *threshold)
                }
                "intended_use_truth_within_retained_envelope_floor_at_highest_information" => {
                    let r = at(highest).retained_intended_use.truth_within_envelope;
                    (r.rate, r.half_width, r.rate >= *threshold)
                }
                "three_compartment_preferred_ceiling" => {
                    let worst = cells
                        .iter()
                        .map(|c| at(c).three_compartment_preferred)
                        .max_by(|a, b| a.rate.total_cmp(&b.rate))
                        .unwrap();
                    (worst.rate, worst.half_width, worst.rate <= *threshold)
                }
                "negative_candidate_preferred_ceiling" => {
                    let worst = cells
                        .iter()
                        .map(|c| {
                            at(c)
                                .negative_candidate_preferred
                                .expect("a negative scenario declares its negative candidate")
                        })
                        .max_by(|a, b| a.rate.total_cmp(&b.rate))
                        .unwrap();
                    (worst.rate, worst.half_width, worst.rate <= *threshold)
                }
                other => panic!("limit {other}"),
            };
            out.push(LimitOutcome {
                scenario: scenario.id.clone(),
                policy: policy.clone(),
                limit: limit.clone(),
                threshold: *threshold,
                value,
                half_width: half,
                met,
            });
        }
        if scenario.family == "recoverable" && cells.len() > 1 {
            let lowest = at(&cells[0]);
            let top = at(highest);
            out.push(LimitOutcome {
                scenario: scenario.id.clone(),
                policy: policy.clone(),
                limit: "paired_information_recovery_does_not_fall".into(),
                threshold: lowest.recovery.rate - top.recovery.half_width,
                value: top.recovery.rate,
                half_width: top.recovery.half_width,
                met: top.recovery.rate >= lowest.recovery.rate - top.recovery.half_width,
            });
            out.push(LimitOutcome {
                scenario: scenario.id.clone(),
                policy: policy.clone(),
                limit: "paired_information_indeterminacy_does_not_rise".into(),
                threshold: lowest.false_indeterminacy.rate + top.false_indeterminacy.half_width,
                value: top.false_indeterminacy.rate,
                half_width: top.false_indeterminacy.half_width,
                met: top.false_indeterminacy.rate
                    <= lowest.false_indeterminacy.rate + top.false_indeterminacy.half_width,
            });
        }
    }
    out
}

// ---- main ------------------------------------------------------------------------------------

fn main() {
    let (mode, output, protocol_path, generate) = parse_args();
    let protocol: Protocol =
        serde_json::from_slice(&std::fs::read(&protocol_path).unwrap()).unwrap();
    assert_eq!(
        protocol.schema_version,
        "mantra.population-screening-protocol/v1"
    );
    let tier = &protocol.tiers[&mode];
    let run = TierRun {
        seeds: tier.seeds.as_ref().unwrap_or(&protocol.seeds),
        policies: tier.policies.as_deref().unwrap_or(&protocol.policies),
    };
    if let Some(dir) = generate {
        generate_only(&dir, &protocol, tier);
        return;
    }
    let mut report = json!({
        "mode": mode,
        "protocol": serde_json::from_slice::<Value>(&std::fs::read(&protocol_path).unwrap()).unwrap(),
        "tier": {"replicates": tier.replicates, "information": tier.information, "scenarios": tier.scenarios},
        "generator": {
            "dose": "100 mg at time zero per subject (intravenous bolus, or extravascular for the oral scenario)",
            "schedule": "`samples` observation times over 0.5 to 24 h (0.25 to 24 h oral), evenly spaced, or log-spaced between the first and the last where the scenario declares `schedule: log_spaced`",
            "random_effects": "the truth's Omega through its Cholesky factor, keyed per scenario, replicate and subject",
            "residual": "the truth's own error model at the engine's deterministic prediction; no censoring",
            "intended_use": "the scenario's declared summary (`typical_concentration`: the typical subject's prediction at the declared time after the declared dose, eta zero) simulated from the truth package and from every fitted candidate's fitted package; `monte_carlo`: every mean carries `sd / sqrt(n)` over the independent replicates it is taken over",
            "seeds": serde_json::to_value(&protocol.seeds).unwrap(),
        },
        "scenarios": [],
        "limits": [],
    });
    evidence_provenance::stamp(&mut report, &root());
    let mut scenarios = Vec::new();
    let mut limits = Vec::new();
    for id in &tier.scenarios {
        let scenario = protocol
            .scenarios
            .iter()
            .find(|s| s.id == *id)
            .unwrap_or_else(|| panic!("protocol has no scenario {id}"));
        let built = build(scenario);
        let mut cells = Vec::new();
        for information in &tier.information {
            let started = std::time::Instant::now();
            let rows: Vec<ReplicateRow> = (0..tier.replicates)
                .map(|replicate| {
                    run_replicate(&built, scenario, &protocol, &run, *information, replicate)
                })
                .collect();
            eprintln!(
                "{id} {}x{}: {} replicates in {:.1} s",
                information.subjects,
                information.samples,
                rows.len(),
                started.elapsed().as_secs_f64()
            );
            cells.push(summarize(
                scenario,
                &built,
                *information,
                run.policies,
                rows,
            ));
        }
        let outcomes = evaluate_limits(scenario, &cells, run.policies);
        let truth_hash = load_model_package(&built.truth)
            .unwrap()
            .package
            .semantic_hash()
            .unwrap();
        let base_hash = load_model_package(&built.base)
            .unwrap()
            .package
            .semantic_hash()
            .unwrap();
        scenarios.push(json!({
            "id": scenario.id,
            "family": scenario.family,
            "truth": scenario.truth,
            "truth_model_hash": truth_hash,
            "base_model_hash": base_hash,
            "truth_cl": built.truth_cl,
            "truth_v": built.truth_v,
            "space": scenario.space,
            "truth_tuple": scenario.truth_tuple,
            "equivalence_class": scenario.equivalence_class,
            "schedule": scenario.schedule,
            "intended_use": scenario.intended_use.as_ref().map(|intended| json!({
                "summary": intended.summary, "time_h": intended.time_h, "dose_mg": intended.dose_mg,
                "route": intended.route, "envelope_factor": intended.envelope_factor,
                "truth_value": typical_prediction(&built.truth, intended),
            })),
            "limits_declared": scenario.limits,
            "cells": cells,
            "limits": outcomes,
        }));
        limits.extend(outcomes);
    }
    report["scenarios"] = json!(scenarios);
    report["limits"] = json!(limits);
    report["limits_apply"] = json!(mode == "full");
    report["all_limits_met"] = json!(limits.iter().all(|l| l.met));
    let criterion = protocol
        .graduation
        .as_ref()
        .and_then(|g| g.get("criterion"))
        .cloned()
        .unwrap_or_else(|| json!({}));
    let rule = criterion["limits"].as_str().unwrap_or("every").to_string();
    // Before the eleventh amendment the reference's false certainty bounded a graduating
    // policy's; since it, the preregistered ceilings do, and the reference is reported against.
    let relative = criterion["false_certainty"].as_str() != Some("preregistered_ceilings");
    let reference = criterion["false_certainty_reported_against"]
        .as_str()
        .or(criterion["false_certainty_reference"].as_str())
        .unwrap_or("objective_only/1")
        .to_string();
    let declared = if relative {
        json!({"limits": rule, "false_certainty_reference": reference})
    } else {
        json!({"limits": rule, "false_certainty": "preregistered_ceilings",
               "false_certainty_reported_against": reference})
    };
    report["graduation"] = json!({
        "criterion": declared,
        "under_declared_criterion": graduation(&limits, &rule, &reference, relative),
        "under_every_limit": graduation(&limits, "every", &reference, relative),
    });
    std::fs::create_dir_all(output.parent().unwrap()).unwrap();
    let mut bytes = serde_json::to_vec_pretty(&report).unwrap();
    bytes.push(b'\n');
    std::fs::write(&output, bytes).unwrap();
    eprintln!("wrote {}", output.display());
}

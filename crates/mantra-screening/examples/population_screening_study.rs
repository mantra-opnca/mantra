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
//! cargo run --release -p mantra-screening --example population_screening_study -- --mode smoke|full
//! ```
//!
//! Writes `validation/population_screening/reports/study{_smoke}.json`.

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
use mantra_fit::{OptimizerKind, ParameterUncertaintyRequest};
use mantra_geometry::GeometryRequest;
use mantra_identifiability::{
    AssessmentMode, IdentifiabilityRequest, OperatorSpec, IDENTIFIABILITY_REQUEST_SCHEMA,
};
use mantra_model::{load_model_package, MarginalApproximation, ModelPackage, RuntimePolicy};
use mantra_screening::{
    screen, Arm as StabilityArm, ArmDeclaration, Axis, BaseDeclaration, BaselinePolicy,
    CatalogReference, Construct, DataBindingIdentity, DecisionOutcome, EquivalenceClass,
    FitRequest, HeldOutSpec, IndeterminacyReason, LocalGeometrySpec, Maturity, MultistartSpec,
    NpdeSpec, ObjectiveSpec, PolicyDecision, PolicySpec, PopulationGeometrySpec, PopulationPoint,
    PredictiveProtocol, Proposal, Proposals, ReferenceChoice, Runtime, ScreeningReport,
    ScreeningRequest, SearchPlan, StabilitySpec, CATALOG_V1_ID, POLICY_ID, POLICY_VERSIONS,
    SCREENING_REQUEST_SCHEMA,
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
}

/// The versions of the main policy a protocol lists, parsed from `population_screening_policy/N`.
fn main_policy_versions(policies: &[String]) -> Vec<u32> {
    let prefix = format!("{POLICY_ID}/");
    let versions: Vec<u32> = policies
        .iter()
        .filter_map(|name| name.strip_prefix(&prefix))
        .map(|v| {
            let version: u32 = v.parse().unwrap_or_else(|_| panic!("policy version {v}"));
            assert!(
                POLICY_VERSIONS.contains(&version),
                "protocol lists {POLICY_ID}/{version}, which this build does not implement"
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
}

#[derive(Debug, Clone, Deserialize, Serialize)]
struct ClassSpec {
    id: String,
    members: Vec<BTreeMap<String, String>>,
}

// ---- arguments ---------------------------------------------------------------------------------

fn parse_args() -> (String, PathBuf, PathBuf) {
    let args: Vec<String> = std::env::args().collect();
    let mut mode = "full".to_string();
    let mut output = None;
    let mut protocol = root().join("validation/population_screening/protocol.json");
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" => {
                mode = args[i + 1].clone();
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
        mode == "smoke" || mode == "full",
        "--mode expects smoke|full"
    );
    let output = output.unwrap_or_else(|| {
        root()
            .join("validation/population_screening/reports")
            .join(if mode == "smoke" {
                "study_smoke.json"
            } else {
                "study.json"
            })
    });
    (mode, output, protocol)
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
        clearance: param("Q", q, "L/h"),
        volume: param("VP", vp, "L"),
    }
}

fn add_second_peripheral(q: f64, vp: f64) -> TransformOperation {
    TransformOperation::AddPeripheral {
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

/// The schedule: one 100 mg dose at time zero and `samples` observation times over the day.
fn schedule(oral: bool, samples: usize) -> Vec<f64> {
    let (start, end) = if oral { (0.25, 24.0) } else { (0.5, 24.0) };
    (0..samples)
        .map(|k| {
            if samples == 1 {
                4.0
            } else {
                start + (end - start) * k as f64 / (samples - 1) as f64
            }
        })
        .collect()
}

/// Simulates a population from the truth: subject effects from the truth's Omega, the mean from
/// the engine's deterministic prediction, residual noise from the truth's error model.
fn generate(
    truth: &ModelPackage,
    oral: bool,
    information: Information,
    scenario: &str,
    replicate: usize,
    seed: u64,
) -> CanonicalEventDocument {
    let plan = truth.compile().unwrap();
    let solver = RuntimePolicy::default().generic_ode_solver;
    let omega = &plan.omega;
    let factor = cholesky(omega);
    let times = schedule(oral, information.samples);
    let mut records = Vec::new();
    let mut row = 0usize;
    for s in 0..information.subjects {
        let subject = format!("s-{:02}", s + 1);
        // The template population for this subject: the dose and placeholder observations.
        let mut template_records = vec![json!({
            "subject": subject, "time": 0.0, "order": 0, "source_row": row, "kind": "dose",
            "administration": if oral { "extravascular" } else { "iv" }, "amount": 100.0
        })];
        for (k, t) in times.iter().enumerate() {
            template_records.push(json!({
                "subject": subject, "time": t, "order": null, "source_row": row + 1 + k,
                "kind": "observation", "value": 0.0
            }));
        }
        let template_document = document(template_records.clone());
        let template_population = compile_event_document(&template_document).unwrap();
        let subject_events = &template_population.subjects[0];
        let mut rng = KeyedRng::new(
            seed,
            Some(scenario),
            replicate,
            &subject,
            "screening_study.truth",
        );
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
                record["value"] = json!(by_row[&r]);
            }
            records.push(record);
        }
        row += 1 + times.len();
    }
    document(records)
}

fn document(records: Vec<Value>) -> CanonicalEventDocument {
    let value = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": records,
    });
    load_event_document(&serde_json::to_vec(&value).unwrap())
        .unwrap()
        .document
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
        other => panic!("axis {other}"),
    }
}

fn tuple(map: &BTreeMap<String, String>) -> BTreeMap<Axis, String> {
    map.iter().map(|(a, id)| (axis(a), id.clone())).collect()
}

fn request(
    built: &Built,
    scenario: &Scenario,
    settings: &RequestSettings,
    seeds: &Seeds,
    policy_version: u32,
    base_hash: &str,
    fingerprint: &str,
) -> ScreeningRequest {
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
            id: CATALOG_V1_ID.into(),
            version: 1,
            sha256: None,
        },
        proposals: built.proposals.clone(),
        search: SearchPlan::Cartesian,
        local_geometry: LocalGeometrySpec {
            identifiability: identifiability(AssessmentMode::PreFitDesign),
            finite_difference_step: 1e-5,
        },
        population_geometry: PopulationGeometrySpec {
            evaluation_points: vec![PopulationPoint::Fitted],
            identifiability: identifiability(AssessmentMode::PostFit),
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
            },
            uncertainty: ParameterUncertaintyRequest::default(),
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
            version: policy_version,
            reference: ReferenceChoice::Base,
            objective_margin: settings.objective_margin,
            separation_threshold: settings.separation_threshold,
            equivalence_classes: scenario
                .equivalence_class
                .iter()
                .map(|c| EquivalenceClass {
                    id: c.id.clone(),
                    rationale:
                        "declared by the generator: the schedule does not inform the peripheral"
                            .into(),
                    members: c.members.iter().map(tuple).collect(),
                })
                .collect(),
            baselines: vec![
                BaselinePolicy::ObjectiveOnly,
                BaselinePolicy::ConditionEigenvalueOnly,
            ],
        },
        maturity: Maturity::ResearchFixture,
        runtime: None,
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

/// Whether some fitted candidate's training refit on fold `fold` did not converge within the
/// budget.
fn fold_refit_unconverged(report: &ScreeningReport, fold: u64) -> bool {
    report.ledger.iter().any(|record| {
        record
            .stages
            .objective
            .output
            .as_ref()
            .and_then(|o| o.predictive.held_out_leave_subjects_out.output.as_ref())
            .is_some_and(|h| {
                h.folds
                    .iter()
                    .any(|f| f.fold == fold && f.training_fit_converged == Some(false))
            })
    })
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
    /// The arms that moved this policy's decision from `preferred` to indeterminate (the
    /// `stability_transition` reason), counted by the arm's declared kind (`multistart`,
    /// `subject_fold`, `residual_stratum`, `leave_one_proposal_out`, `time_window_thinning`).
    /// An arm whose decision differs from a main decision that was not preferred (the
    /// leave-one-proposal-out arm that leaves one admissible candidate, which it prefers) is
    /// in the report's `stability` and not here: it moved nothing. A baseline is not held to
    /// the arms and has none.
    transitions_by_arm_kind: BTreeMap<String, u64>,
    /// The subject-fold arms among those in which some fitted candidate's training refit did
    /// not converge within the budget: the arm's decision then reads an unconverged candidate
    /// where the main decision read a converged one, or the reverse.
    fold_transitions_with_unconverged_refit: u64,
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
    #[serde(skip_serializing_if = "Option::is_none")]
    truth_held_out_objective: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    leader_held_out_objective: Option<f64>,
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

fn policy_outcome(
    report: &ScreeningReport,
    decision: &PolicyDecision,
    arms: &[StabilityArm],
    transitions: &[String],
    scenario: &Scenario,
    truth_id: Option<&str>,
) -> PolicyOutcome {
    let mut transitions_by_arm_kind: BTreeMap<String, u64> = BTreeMap::new();
    let mut fold_transitions_with_unconverged_refit = 0;
    let moved = decision
        .reasons
        .iter()
        .any(|r| matches!(r, IndeterminacyReason::StabilityTransition));
    for label in transitions.iter().filter(|_| moved) {
        let arm = arms
            .iter()
            .find(|a| a.label == *label)
            .unwrap_or_else(|| panic!("the transition {label} names no arm"));
        *transitions_by_arm_kind
            .entry(arm_kind(&arm.declared))
            .or_insert(0) += 1;
        if let ArmDeclaration::SubjectFold { fold, .. } = &arm.declared {
            if fold_refit_unconverged(report, *fold) {
                fold_transitions_with_unconverged_refit += 1;
            }
        }
    }
    let tuple_of = |id: &str| -> BTreeMap<String, String> {
        report
            .candidate(id)
            .map(|r| tuple_words(&r.axes))
            .unwrap_or_default()
    };
    let (outcome, preferred, retained) = match &decision.outcome {
        DecisionOutcome::Preferred { candidates, .. } => (
            "preferred".to_string(),
            candidates.iter().map(|c| tuple_of(c)).collect::<Vec<_>>(),
            candidates.iter().map(|c| tuple_of(c)).collect::<Vec<_>>(),
        ),
        DecisionOutcome::PlausibleAlternatives {
            leader,
            alternatives,
        } => {
            let mut retained: Vec<BTreeMap<String, String>> = Vec::new();
            if let Some(leader) = leader {
                for unit in &decision.units {
                    if unit.id == *leader {
                        retained.extend(unit.passing.iter().map(|c| tuple_of(c)));
                    }
                }
            }
            retained.extend(alternatives.iter().map(|c| tuple_of(c)));
            ("plausible_alternatives".to_string(), Vec::new(), retained)
        }
        DecisionOutcome::GeometricallyIndeterminate { retained } => (
            "geometrically_indeterminate".to_string(),
            Vec::new(),
            retained.iter().map(|c| tuple_of(c)).collect(),
        ),
    };
    let truth_tuple = &scenario.truth_tuple;
    let matches =
        |t: &BTreeMap<String, String>| truth_tuple.iter().all(|(a, id)| t.get(a) == Some(id));
    let class_members: Vec<&BTreeMap<String, String>> = scenario
        .equivalence_class
        .iter()
        .flat_map(|c| c.members.iter())
        .collect();
    let in_class = |t: &BTreeMap<String, String>| {
        class_members
            .iter()
            .any(|m| m.iter().all(|(a, id)| t.get(a) == Some(id)))
    };
    // Recovery: the preferred unit holds the truth tuple; in an ambiguous scenario it must be
    // the declared class (every member), never a single member.
    let recovered = outcome == "preferred"
        && if scenario.equivalence_class.is_some() {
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
        && if scenario.equivalence_class.is_some() {
            // Any single-candidate preference in an ambiguous scenario is false certainty.
            preferred.len() == 1
        } else {
            !preferred.iter().any(&matches)
        };
    let three_compartment_preferred = outcome == "preferred"
        && preferred
            .iter()
            .any(|t| t.get("disposition").map(String::as_str) == Some("three_compartment"));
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
    let _ = truth_id;
    PolicyOutcome {
        outcome,
        preferred,
        retained,
        reasons: decision.reasons.iter().map(|r| format!("{r:?}")).collect(),
        transitions_by_arm_kind,
        fold_transitions_with_unconverged_refit,
        recovered,
        exact,
        false_certainty,
        leader_margin,
        leader_separation,
        selected_complexity,
        three_compartment_preferred,
    }
}

fn run_replicate(
    built: &Built,
    scenario: &Scenario,
    protocol: &Protocol,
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
        truth_held_out_objective: None,
        leader_held_out_objective: None,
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
        built.oral,
        information,
        &scenario.id,
        replicate,
        protocol.seeds.truth,
    );
    row.generated = true;
    let population: SegmentedPopulation = compile_event_document(&events).unwrap();
    let fingerprint = mantra_data::semantic_fingerprint(&events).unwrap();
    let versions = main_policy_versions(&protocol.policies);
    let request = request(
        built,
        scenario,
        &protocol.request,
        &protocol.seeds,
        *versions.iter().max().unwrap(),
        &base.semantic_hash().unwrap(),
        &fingerprint,
    );
    let screened = match screen(
        &built.base,
        &events,
        &population,
        &request,
        &RuntimePolicy::default(),
        &Runtime::default(),
    ) {
        Ok(screened) => screened,
        Err(error) => {
            row.error = Some(error.to_string());
            return row;
        }
    };
    let report = screened.report;
    // `MANTRA_SCREENING_STUDY_DUMP=DIR` writes every replicate's full screening report there,
    // with its generated events and the bundle artifacts (every candidate's package, fit and
    // diagnostics) under a directory of the same stem, for reading a decision's gates or
    // reproducing one fit by hand; never part of the study's own output.
    if let Some(dir) = std::env::var_os("MANTRA_SCREENING_STUDY_DUMP") {
        let dir = PathBuf::from(dir);
        std::fs::create_dir_all(&dir).unwrap();
        let stem = format!(
            "{}_{}x{}_{replicate}",
            scenario.id, information.subjects, information.samples
        );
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
        for (path, bytes) in &screened.artifacts {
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
    let folds: Vec<u64> = report
        .stability
        .iter()
        .filter_map(|a| match &a.declared {
            ArmDeclaration::SubjectFold { fold, .. } => Some(*fold),
            _ => None,
        })
        .collect();
    row.fold_arms = folds.len() as u64;
    row.fold_arms_with_unconverged_refit = folds
        .iter()
        .filter(|fold| fold_refit_unconverged(&report, **fold))
        .count() as u64;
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
                    .is_some_and(|u| u.qualification.qualified);
                row.truth_metric_outcome = output
                    .uncertainty
                    .output
                    .as_ref()
                    .map(|u| format!("{:?}", u.qualification.metric));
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
                }
                row.truth_held_out_objective = output
                    .predictive
                    .held_out_leave_subjects_out
                    .output
                    .as_ref()
                    .and_then(|h| h.summed_held_out_objective);
            }
        }
    }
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
        row.leader_held_out_objective = report
            .candidate(&leader)
            .and_then(|r| r.stages.objective.output.as_ref())
            .and_then(|o| o.predictive.held_out_leave_subjects_out.output.as_ref())
            .and_then(|h| h.summed_held_out_objective);
    }
    let truth_id = row.truth_candidate.clone();
    // Every listed policy by name: the request's main version from the report, every other
    // listed version re-decided with its own stability arms on the same report (a pure
    // function of it), the baselines from the report's.
    for name in &protocol.policies {
        let (decision, arms, transitions): (PolicyDecision, Vec<StabilityArm>, Vec<String>) =
            if let Some(version) = name.strip_prefix(&format!("{POLICY_ID}/")) {
                let version: u32 = version.parse().unwrap();
                if version == request.policy.version {
                    (
                        report.decisions.main.clone(),
                        report.stability.clone(),
                        report.decisions.stability_transitions.clone(),
                    )
                } else {
                    let mut spec = request.policy.clone();
                    spec.version = version;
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
                    .find(|b| b.policy.id == id && b.policy.version.to_string() == version)
                    .unwrap_or_else(|| panic!("the report carries no baseline {name}"))
                    .clone();
                (decision, Vec::new(), Vec::new())
            };
        row.policies.insert(
            name.clone(),
            policy_outcome(
                &report,
                &decision,
                &arms,
                &transitions,
                scenario,
                truth_id.as_deref(),
            ),
        );
    }
    row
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
    #[serde(skip_serializing_if = "Option::is_none")]
    mean_leader_margin: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mean_leader_separation: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mean_selected_complexity: Option<f64>,
    reasons: BTreeMap<String, u64>,
    /// Over evaluable replicates: the arms that moved the decision, by declared kind, and the
    /// subject-fold arms among them in which a training refit did not converge.
    transitions_by_arm_kind: BTreeMap<String, u64>,
    fold_transitions_with_unconverged_refit: u64,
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
        let mut fold_transitions_with_unconverged_refit = 0;
        for r in &rows {
            if let Some(p) = r.policies.get(policy) {
                for reason in &p.reasons {
                    *reasons.entry(reason.clone()).or_insert(0) += 1;
                }
                for (kind, n) in &p.transitions_by_arm_kind {
                    *transitions_by_arm_kind.entry(kind.clone()).or_insert(0) += n;
                }
                fold_transitions_with_unconverged_refit +=
                    p.fold_transitions_with_unconverged_refit;
            }
        }
        let ambiguous = scenario.equivalence_class.is_some();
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
                mean_leader_margin: mean(&margins),
                mean_leader_separation: mean(&separations),
                mean_selected_complexity: mean(&complexity),
                reasons,
                transitions_by_arm_kind,
                fold_transitions_with_unconverged_refit,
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
                "three_compartment_preferred_ceiling" => {
                    let worst = cells
                        .iter()
                        .map(|c| at(c).three_compartment_preferred)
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
    let (mode, output, protocol_path) = parse_args();
    let protocol: Protocol =
        serde_json::from_slice(&std::fs::read(&protocol_path).unwrap()).unwrap();
    assert_eq!(
        protocol.schema_version,
        "mantra.population-screening-protocol/v1"
    );
    let tier = &protocol.tiers[&mode];
    let mut report = json!({
        "mode": mode,
        "protocol": serde_json::from_slice::<Value>(&std::fs::read(&protocol_path).unwrap()).unwrap(),
        "tier": {"replicates": tier.replicates, "information": tier.information, "scenarios": tier.scenarios},
        "generator": {
            "dose": "100 mg at time zero per subject (intravenous bolus, or extravascular for the oral scenario)",
            "schedule": "`samples` observation times spread evenly over 0.5 to 24 h (0.25 to 24 h oral)",
            "random_effects": "the truth's Omega through its Cholesky factor, keyed per scenario, replicate and subject",
            "residual": "the truth's own error model at the engine's deterministic prediction; no censoring",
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
                    run_replicate(&built, scenario, &protocol, *information, replicate)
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
                &protocol.policies,
                rows,
            ));
        }
        let outcomes = evaluate_limits(scenario, &cells, &protocol.policies);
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
    std::fs::create_dir_all(output.parent().unwrap()).unwrap();
    let mut bytes = serde_json::to_vec_pretty(&report).unwrap();
    bytes.push(b'\n');
    std::fs::write(&output, bytes).unwrap();
    eprintln!("wrote {}", output.display());
}

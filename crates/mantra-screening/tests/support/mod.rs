//! Shared helpers of the screening tests: the repository fixtures and a small request over them.

#![allow(dead_code)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use mantra_authoring::{NewParameter, TransformOperation};
use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::{OptimizerKind, ParameterUncertaintyRequest};
use mantra_geometry::GeometryRequest;
use mantra_identifiability::{
    AssessmentMode, IdentifiabilityRequest, OperatorSpec, IDENTIFIABILITY_REQUEST_SCHEMA,
};
use mantra_model::MarginalApproximation;
use mantra_screening::{
    Axis, BaseDeclaration, BaselinePolicy, CatalogReference, Constraint, Construct,
    DataBindingIdentity, FitRequest, HeldOutSpec, LocalGeometrySpec, Maturity, MultistartSpec,
    NpdeSpec, ObjectiveSpec, PolicySpec, PopulationGeometrySpec, PopulationPoint,
    PredictiveProtocol, Proposal, Proposals, ReferenceChoice, ScreeningRequest, SearchPlan,
    StabilitySpec, CATALOG_V1_ID, POLICY_ID, SCREENING_REQUEST_SCHEMA,
};

pub fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

/// The base of the small request: the basic validation layer's initial one-compartment oral
/// model over its eight-subject population (the fixtures `mantra fit` is documented on).
pub const BASE_MODEL: &str = "validation/basic/fixtures/simple_initial.model.json";
pub const BASE_EVENTS: &str = "validation/basic/fixtures/simple_population.events.json";

pub fn base_model_bytes() -> Vec<u8> {
    std::fs::read(root().join(BASE_MODEL)).unwrap()
}

pub fn base_model_hash() -> String {
    mantra_model::load_model_package(&base_model_bytes())
        .unwrap()
        .package
        .semantic_hash()
        .unwrap()
}

pub fn base_events() -> (String, SegmentedPopulation) {
    let bytes = std::fs::read(root().join(BASE_EVENTS)).unwrap();
    let loaded = load_event_document(&bytes).unwrap();
    let fingerprint = mantra_data::semantic_fingerprint(&loaded.document).unwrap();
    (
        fingerprint,
        compile_event_document(&loaded.document).unwrap(),
    )
}

pub fn param(id: &str, value: f64, unit: &str) -> NewParameter {
    NewParameter {
        id: id.into(),
        value,
        unit: unit.into(),
        domain: "positive".into(),
    }
}

pub fn base_proposal(id: &str, rationale: &str) -> Proposal {
    Proposal {
        id: id.into(),
        mechanism: "base".into(),
        rationale: rationale.into(),
        prespecified: true,
        construct: Construct::Base,
        requires: vec![],
        excludes: vec![],
        required_data_support: vec![],
        base_mechanism: None,
    }
}

/// A base proposal that declares what the base package is on its axis (`base_mechanism`), so
/// the nesting places the base tuple.
pub fn base_proposal_of(id: &str, rationale: &str, mechanism: &str) -> Proposal {
    Proposal {
        base_mechanism: Some(mechanism.into()),
        ..base_proposal(id, rationale)
    }
}

pub fn operations_proposal(
    id: &str,
    mechanism: &str,
    rationale: &str,
    operations: Vec<TransformOperation>,
) -> Proposal {
    Proposal {
        id: id.into(),
        mechanism: mechanism.into(),
        rationale: rationale.into(),
        prespecified: true,
        construct: Construct::Operations { operations },
        requires: vec![],
        excludes: vec![],
        required_data_support: vec![],
        base_mechanism: None,
    }
}

pub fn two_compartment() -> Proposal {
    operations_proposal(
        "two_compartment",
        "two_compartment",
        "a peripheral compartment the sparse schedule may or may not support",
        vec![TransformOperation::AddPeripheral {
            individuals: None,
            clearance: param("Q", 2.0, "L/h"),
            volume: param("VP", 40.0, "L"),
        }],
    )
}

pub fn proportional_residual() -> Proposal {
    operations_proposal(
        "proportional",
        "proportional_normal",
        "proportional error without the additive floor",
        vec![TransformOperation::SetResidualError {
            endpoint: "DV".into(),
            likelihood: serde_json::json!({"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}),
            new_parameters: vec![],
        }],
    )
}

pub fn fixed_ka() -> Expression {
    serde_json::from_value(serde_json::json!({"op": "fixed", "id": "Ka"})).unwrap()
}

pub use mantra_model::Expression;

pub fn no_iiv_on_ka() -> Proposal {
    operations_proposal(
        "no_iiv_ka",
        "remove_effect",
        "absorption variability may not be supported by the schedule",
        vec![
            TransformOperation::SetExpression {
                individual: "Ka_i".into(),
                expression: fixed_ka(),
            },
            TransformOperation::RemoveRandomEffect {
                effect: "ETA_KA".into(),
            },
        ],
    )
}

pub fn pre_fit_identifiability() -> IdentifiabilityRequest {
    IdentifiabilityRequest {
        schema_version: IDENTIFIABILITY_REQUEST_SCHEMA.into(),
        mode: AssessmentMode::PreFitDesign,
        operator: OperatorSpec::EtaZeroExpectedFim,
        ..serde_json::from_value(serde_json::json!({
            "schema_version": IDENTIFIABILITY_REQUEST_SCHEMA,
            "mode": "pre_fit_design",
            "operator": {"kind": "eta_zero_expected_fim"}
        }))
        .unwrap()
    }
}

pub fn post_fit_identifiability() -> IdentifiabilityRequest {
    let mut request = pre_fit_identifiability();
    request.mode = AssessmentMode::PostFit;
    request
}

/// The small request: disposition x residual x IIV, eight tuples, every one compiling.
pub fn small_request() -> ScreeningRequest {
    let (event_fingerprint, _) = base_events();
    ScreeningRequest {
        schema_version: SCREENING_REQUEST_SCHEMA.into(),
        base: BaseDeclaration {
            model_semantic_hash: base_model_hash(),
            composition: None,
            data_binding: DataBindingIdentity { event_fingerprint },
        },
        catalog: CatalogReference {
            id: CATALOG_V1_ID.into(),
            version: 1,
            sha256: None,
        },
        proposals: Proposals {
            disposition: vec![
                base_proposal_of("one_compartment", "the base disposition", "one_compartment"),
                two_compartment(),
            ],
            residual: vec![
                base_proposal_of("combined", "the base combined error", "combined_normal"),
                proportional_residual(),
            ],
            iiv: vec![base_proposal("iiv_all", "the base IIV"), no_iiv_on_ka()],
            ..Proposals::default()
        },
        search: SearchPlan::Cartesian,
        local_geometry: LocalGeometrySpec {
            identifiability: pre_fit_identifiability(),
            finite_difference_step: 1e-5,
        },
        population_geometry: PopulationGeometrySpec {
            evaluation_points: vec![PopulationPoint::Fitted],
            identifiability: post_fit_identifiability(),
            geometry: GeometryRequest::default(),
        },
        objective: ObjectiveSpec {
            marginal_approximation: MarginalApproximation::default(),
            optimizer: OptimizerKind::Rtr,
            fit: FitRequest {
                max_iterations: 60,
                fixed_effect_metric: Default::default(),
                latent_coordinates: Default::default(),
                stopping: Default::default(),
                conditional_hessian_flag_below: None,
                covariance_pivot_floor: None,
                saddle_audit: Default::default(),
            },
            uncertainty: ParameterUncertaintyRequest::default(),
            occasion: None,
        },
        predictive: PredictiveProtocol {
            // Four folds: six training subjects, at least the six free Omega coordinates.
            held_out: HeldOutSpec { folds: 4, seed: 11 },
            in_sample_npde: NpdeSpec {
                replicates: 50,
                seed: 12,
            },
        },
        stability: StabilitySpec {
            multistart: Some(MultistartSpec {
                starts: 2,
                seed: 13,
                chart_radius: 0.3,
            }),
            subject_folds: true,
            residual_marginalization: true,
            leave_one_proposal_out: true,
            time_window_thinning: None,
        },
        policy: PolicySpec {
            id: POLICY_ID.into(),
            preset: Some(mantra_screening::PolicyPreset::V1),
            reference: ReferenceChoice::Base,
            objective_margin: 3.84,
            separation_threshold: 4.0,
            separation_law: None,
            class_members_block: None,
            nested_parsimony: None,
            separated_extensions_compete: None,
            uninformed_extensions_read_separation: None,
            stability_arm_rule: None,
            nested_extension_band: None,
            extension_equivalence: None,
            equivalence_classes: vec![],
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

pub fn mechanism_constraint(axis: Axis, any_of: &[&str]) -> Constraint {
    Constraint::Mechanism {
        axis,
        any_of: any_of.iter().map(|s| s.to_string()).collect(),
    }
}

pub fn tuple(pairs: &[(Axis, &str)]) -> BTreeMap<Axis, String> {
    pairs.iter().map(|(a, id)| (*a, id.to_string())).collect()
}

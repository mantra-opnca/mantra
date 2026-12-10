//! The screening request's refusals (issue #50), each named by its own message: a request that
//! declares something the screening cannot honour is refused before anything is enumerated, and
//! the refusal says which field and why. Also the catalog's own consistency refusals and the
//! stable words of the failure taxonomy.

mod support;

use std::collections::BTreeMap;
use std::num::NonZeroUsize;

use mantra_identifiability::OperatorSpec;
use mantra_model::composition::document::ModelComposition;
use mantra_model::{MarginalApproximation, ModelPackage};
use mantra_screening::{
    Axis, BaselinePolicy, Catalog, CompatibilityRule, Construct, EquivalenceClass, FailureClass,
    IntendedUseDeclaration, IntendedUseSummary, MultistartSpec, OccasionInner,
    OccasionObjectiveSpec, Proposal, RuleKind, ScreeningRequest, SearchPlan, Stage, ThinningSpec,
    BASE_MECHANISM, CATALOG_V1_ID, SCREENING_CATALOG_SCHEMA,
};
use mantra_types::MantraError;
use support::*;

type Mutation = Box<dyn Fn(&mut ScreeningRequest)>;
type CatalogMutation = Box<dyn Fn(&mut Catalog)>;

/// Every mutation is refused with a message containing its expected text, and the unmutated
/// request validates, so the refusal is the mutation's and not the helper's.
fn assert_refusals(cases: Vec<(&str, Mutation)>) {
    let catalog = Catalog::v1();
    small_request()
        .validate(&catalog)
        .expect("the small request validates");
    for (expected, mutate) in cases {
        let mut request = small_request();
        mutate(&mut request);
        let error = request
            .validate(&catalog)
            .expect_err(&format!("expected a refusal containing '{expected}'"));
        assert!(
            matches!(error, MantraError::Validation(_)),
            "'{expected}' is not a validation error: {error:?}"
        );
        let message = error.to_string();
        assert!(
            message.contains(expected),
            "expected '{expected}', got: {message}"
        );
    }
}

fn intended_use() -> IntendedUseDeclaration {
    IntendedUseDeclaration {
        summary: IntendedUseSummary::TypicalPrediction,
        time: 4.0,
        dose: 100.0,
        route: mantra_data::DoseAdministration::Extravascular,
        practical_equivalence_ratio: 1.25,
        rationale: "the trough a dosing decision reads".into(),
    }
}

fn occasion(step: f64) -> OccasionObjectiveSpec {
    OccasionObjectiveSpec {
        inner: OccasionInner::WarmStart,
        logdet_finite_difference_step: step,
        uncertainty: Default::default(),
    }
}

#[test]
fn a_request_of_another_schema_is_refused_by_its_version() {
    assert_refusals(vec![(
        "schema_version must be mantra.screening-request/v1alpha1, got mantra.screening-request/v0",
        Box::new(|r| r.schema_version = "mantra.screening-request/v0".into()),
    )]);
}

#[test]
fn an_intended_use_that_cannot_be_read_is_refused_field_by_field() {
    assert_refusals(vec![
        (
            "intended_use.time must be finite and positive, got 0",
            Box::new(|r| {
                r.intended_use = Some(IntendedUseDeclaration {
                    time: 0.0,
                    ..intended_use()
                })
            }),
        ),
        (
            "intended_use.time must be finite and positive, got inf",
            Box::new(|r| {
                r.intended_use = Some(IntendedUseDeclaration {
                    time: f64::INFINITY,
                    ..intended_use()
                })
            }),
        ),
        (
            "intended_use.dose must be finite and positive, got -1",
            Box::new(|r| {
                r.intended_use = Some(IntendedUseDeclaration {
                    dose: -1.0,
                    ..intended_use()
                })
            }),
        ),
        (
            "intended_use.practical_equivalence_ratio must be finite and at least 1, got 0.5",
            Box::new(|r| {
                r.intended_use = Some(IntendedUseDeclaration {
                    practical_equivalence_ratio: 0.5,
                    ..intended_use()
                })
            }),
        ),
        (
            "intended_use.rationale must say why this is the intended use",
            Box::new(|r| {
                r.intended_use = Some(IntendedUseDeclaration {
                    rationale: "   ".into(),
                    ..intended_use()
                })
            }),
        ),
    ]);
    // A ratio of exactly one is the strictest equivalence, not a refusal.
    let mut request = small_request();
    request.intended_use = Some(IntendedUseDeclaration {
        practical_equivalence_ratio: 1.0,
        ..intended_use()
    });
    request.validate(&Catalog::v1()).unwrap();
}

#[test]
fn an_occasion_fitter_declaration_is_refused_where_it_could_not_run() {
    assert_refusals(vec![
        (
            "objective.occasion.logdet_finite_difference_step must be finite and positive",
            Box::new(|r| r.objective.occasion = Some(occasion(0.0))),
        ),
        (
            "objective.occasion.logdet_finite_difference_step must be finite and positive",
            Box::new(|r| r.objective.occasion = Some(occasion(f64::NAN))),
        ),
        (
            "objective.occasion fits under LaplaceContinuous only",
            Box::new(|r| {
                r.objective.occasion = Some(occasion(1e-4));
                r.objective.marginal_approximation =
                    MarginalApproximation::AdaptiveGaussHermiteContinuous {
                        nodes_per_dimension: NonZeroUsize::new(3).unwrap(),
                        grid_factor: Default::default(),
                        anchor: mantra_model::GridAnchor::default(),
                    };
            }),
        ),
        (
            "unsupported occasion parameter uncertainty request schema nope",
            Box::new(|r| {
                let mut spec = occasion(1e-4);
                spec.uncertainty.schema_version = "nope".into();
                r.objective.occasion = Some(spec);
            }),
        ),
    ]);
    let mut request = small_request();
    request.objective.occasion = Some(occasion(1e-4));
    request.validate(&Catalog::v1()).unwrap();
}

#[test]
fn each_occasion_inner_treatment_configures_the_fitter_it_names() {
    use mantra_fit::occasion_fit::OccasionInnerTreatment as T;
    for (inner, expected) in [
        (OccasionInner::ColdStart, T::ColdStart),
        (OccasionInner::WarmStart, T::WarmStart),
        (
            OccasionInner::WarmStartWithPredictor,
            T::WarmStartWithPredictor,
        ),
    ] {
        let spec = OccasionObjectiveSpec {
            inner,
            ..occasion(2.5e-4)
        };
        let fit = mantra_fit::FitConfig {
            max_iterations: 17,
            ..Default::default()
        };
        let config = spec.config(fit);
        assert_eq!(config.inner, expected);
        assert_eq!(config.fit.max_iterations, 17);
        assert!(
            matches!(
                config.logdet_gradient,
                mantra_information::LogdetGradientCandidate::LinearizedModeCentralFiniteDifference {
                    step
                } if step == 2.5e-4
            ),
            "{:?}",
            config.logdet_gradient
        );
    }
}

#[test]
fn a_base_mechanism_declaration_is_refused_off_the_base_construct_or_naming_no_mechanism() {
    assert_refusals(vec![
        (
            "proposal two_compartment declares base_mechanism one_compartment but is not the base \
             construct",
            Box::new(|r| {
                r.proposals.disposition[1].base_mechanism = Some("one_compartment".into())
            }),
        ),
        (
            "proposal one_compartment declares base_mechanism base, which is not a mechanism of \
             axis disposition other than base",
            Box::new(|r| r.proposals.disposition[0].base_mechanism = Some(BASE_MECHANISM.into())),
        ),
        (
            "proposal one_compartment declares base_mechanism four_compartment, which is not a \
             mechanism of axis disposition other than base",
            Box::new(|r| {
                r.proposals.disposition[0].base_mechanism = Some("four_compartment".into())
            }),
        ),
    ]);
}

#[test]
fn a_construct_that_contradicts_its_mechanism_is_refused() {
    assert_refusals(vec![
        (
            "proposal combined is the base construct but names mechanism combined_normal",
            Box::new(|r| r.proposals.residual[0].mechanism = "combined_normal".into()),
        ),
        (
            "proposal proportional names the base mechanism but carries operations",
            Box::new(|r| r.proposals.residual[1].mechanism = BASE_MECHANISM.into()),
        ),
        (
            "proposal proportional carries no operation",
            Box::new(|r| {
                r.proposals.residual[1].construct = Construct::Operations { operations: vec![] }
            }),
        ),
    ]);
}

#[test]
fn an_axis_with_two_base_constructs_is_refused() {
    assert_refusals(vec![(
        "axis iiv declares the base construct 2 times",
        Box::new(|r| {
            r.proposals
                .iiv
                .push(base_proposal("iiv_again", "the base IIV, twice"))
        }),
    )]);
}

#[test]
fn a_constraint_on_an_undeclared_proposal_or_mechanism_is_refused() {
    assert_refusals(vec![
        (
            "proposal two_compartment constrains on proposal ghost, which is not declared",
            Box::new(|r| {
                r.proposals.disposition[1]
                    .requires
                    .push(mantra_screening::Constraint::Proposal { id: "ghost".into() })
            }),
        ),
        (
            "proposal two_compartment constrains on no mechanism of axis administration",
            Box::new(|r| {
                r.proposals.disposition[1]
                    .excludes
                    .push(mechanism_constraint(Axis::Administration, &[]))
            }),
        ),
        (
            "proposal proportional constrains on mechanism ghost_depot of axis input_absorption, \
             which the catalog does not list",
            Box::new(|r| {
                r.proposals.residual[1].requires.push(mechanism_constraint(
                    Axis::InputAbsorption,
                    &["first_order_depot", "ghost_depot"],
                ))
            }),
        ),
    ]);
    // A constraint on a declared proposal and on listed mechanisms validates.
    let mut request = small_request();
    request.proposals.disposition[1]
        .requires
        .push(mantra_screening::Constraint::Proposal {
            id: "proportional".into(),
        });
    request.proposals.disposition[1]
        .excludes
        .push(mechanism_constraint(Axis::Administration, &["iv_only"]));
    request.validate(&Catalog::v1()).unwrap();
}

#[test]
fn the_search_and_geometry_settings_are_refused_out_of_their_domain() {
    assert_refusals(vec![
        (
            "search.beam must be positive",
            Box::new(|r| {
                r.search = SearchPlan::Bounded {
                    max_candidates: 8,
                    beam: Some(0),
                }
            }),
        ),
        (
            "local_geometry.finite_difference_step must be positive and finite",
            Box::new(|r| r.local_geometry.finite_difference_step = 0.0),
        ),
        (
            "local_geometry.finite_difference_step must be positive and finite",
            Box::new(|r| r.local_geometry.finite_difference_step = f64::INFINITY),
        ),
        (
            "population_geometry.identifiability.operator must be an expected-information operator",
            Box::new(|r| {
                r.population_geometry.identifiability.operator =
                    OperatorSpec::OmegaExpectedInformation
            }),
        ),
    ]);
    // The other expected-information operators are admitted.
    for operator in [
        OperatorSpec::LatentZeroExpectedFim,
        OperatorSpec::EtaZeroExpectedFim,
    ] {
        let mut request = small_request();
        request.population_geometry.identifiability.operator = operator;
        request.validate(&Catalog::v1()).unwrap();
    }
}

#[test]
fn the_fit_predictive_and_stability_budgets_are_refused_at_zero() {
    let multistart = |starts: usize, chart_radius: f64| {
        Some(MultistartSpec {
            starts,
            seed: 13,
            chart_radius,
        })
    };
    assert_refusals(vec![
        (
            "objective.fit.max_iterations must be positive",
            Box::new(|r| r.objective.fit.max_iterations = 0),
        ),
        (
            "predictive.in_sample_npde.replicates must be positive",
            Box::new(|r| r.predictive.in_sample_npde.replicates = 0),
        ),
        (
            "stability.multistart.starts must be positive",
            Box::new(move |r| r.stability.multistart = multistart(0, 0.3)),
        ),
        (
            "stability.multistart.chart_radius must be positive and finite",
            Box::new(move |r| r.stability.multistart = multistart(2, 0.0)),
        ),
        (
            "stability.multistart.chart_radius must be positive and finite",
            Box::new(move |r| r.stability.multistart = multistart(2, f64::NAN)),
        ),
        (
            "stability.time_window_thinning.keep_every must be at least 2",
            Box::new(|r| {
                r.stability.time_window_thinning = Some(ThinningSpec {
                    keep_every: 1,
                    seed: 3,
                })
            }),
        ),
    ]);
    let mut request = small_request();
    request.stability.time_window_thinning = Some(ThinningSpec {
        keep_every: 2,
        seed: 3,
    });
    request.validate(&Catalog::v1()).unwrap();
}

#[test]
fn a_separation_threshold_out_of_its_domain_is_refused() {
    assert_refusals(vec![
        (
            "policy.separation_threshold must be finite and not negative",
            Box::new(|r| r.policy.separation_threshold = -0.5),
        ),
        (
            "policy.separation_threshold must be finite and not negative",
            Box::new(|r| r.policy.separation_threshold = f64::NAN),
        ),
        (
            "policy.objective_margin must be finite and not negative",
            Box::new(|r| r.policy.objective_margin = f64::INFINITY),
        ),
    ]);
    // Zero is a declared threshold, not a missing one.
    let mut request = small_request();
    request.policy.separation_threshold = 0.0;
    request.policy.objective_margin = 0.0;
    request.validate(&Catalog::v1()).unwrap();
}

fn class(id: &str, members: &[&[(Axis, &str)]]) -> EquivalenceClass {
    EquivalenceClass {
        id: id.into(),
        rationale: "indistinguishable on this schedule".into(),
        members: members.iter().map(|m| tuple(m)).collect(),
    }
}

#[test]
fn an_equivalence_class_is_refused_twice_singly_or_naming_an_undeclared_proposal() {
    let residuals = || {
        class(
            "residuals",
            &[
                &[(Axis::Residual, "combined")],
                &[(Axis::Residual, "proportional")],
            ],
        )
    };
    assert_refusals(vec![
        (
            "equivalence class residuals is declared twice",
            Box::new(move |r| r.policy.equivalence_classes = vec![residuals(), residuals()]),
        ),
        (
            "equivalence class lonely names fewer than two members",
            Box::new(|r| {
                r.policy.equivalence_classes =
                    vec![class("lonely", &[&[(Axis::Residual, "combined")]])]
            }),
        ),
        (
            "equivalence class wrong_axis names proposal proportional on axis disposition, which \
             is not declared there",
            Box::new(|r| {
                r.policy.equivalence_classes = vec![class(
                    "wrong_axis",
                    &[
                        &[(Axis::Residual, "combined")],
                        &[(Axis::Disposition, "proportional")],
                    ],
                )]
            }),
        ),
    ]);
    let mut request = small_request();
    request.policy.equivalence_classes = vec![residuals()];
    request.validate(&Catalog::v1()).unwrap();
}

#[test]
fn a_baseline_named_twice_is_refused() {
    assert_refusals(vec![(
        "baseline ObjectiveOnly is named twice",
        Box::new(|r| r.policy.baselines.push(BaselinePolicy::ObjectiveOnly)),
    )]);
}

#[test]
fn a_proposal_is_found_by_id_on_whichever_axis_declares_it() {
    let request = small_request();
    let (axis, proposal) = request.proposal("proportional").unwrap();
    assert_eq!(axis, Axis::Residual);
    assert_eq!(proposal.mechanism, "proportional_normal");
    let (axis, _) = request.proposal("no_iiv_ka").unwrap();
    assert_eq!(axis, Axis::Iiv);
    assert!(request.proposal("ghost").is_none());
}

// ---- compositions ------------------------------------------------------------------------------

const COMPOSITION: &str = "validation/model_composition/fixtures/pkpd_effect_emax.composition.json";
const PK_CHILD: &str = "validation/model_composition/fixtures/pk_oral_concentration.model.json";
const PD_CHILD: &str = "validation/model_composition/fixtures/pd_effect_emax.model.json";

fn package_at(path: &str) -> ModelPackage {
    mantra_model::load_model_package(&std::fs::read(root().join(path)).unwrap())
        .unwrap()
        .package
}

fn composition_document() -> ModelComposition {
    serde_json::from_slice(&std::fs::read(root().join(COMPOSITION)).unwrap()).unwrap()
}

fn composition_children() -> BTreeMap<String, ModelPackage> {
    BTreeMap::from([
        ("pk".to_string(), package_at(PK_CHILD)),
        ("pd".to_string(), package_at(PD_CHILD)),
    ])
}

fn composition_proposal(id: &str, children: BTreeMap<String, ModelPackage>) -> Proposal {
    Proposal {
        id: id.into(),
        mechanism: "two_compartment".into(),
        rationale: "a PK/PD composition replacing the structural component".into(),
        prespecified: true,
        construct: Construct::Composition {
            document: composition_document(),
            children,
        },
        requires: vec![],
        excludes: vec![],
        required_data_support: vec![],
        base_mechanism: None,
    }
}

/// The small request with its disposition axis the base and one composition.
fn composition_request(children: BTreeMap<String, ModelPackage>) -> ScreeningRequest {
    let mut request = small_request();
    request.proposals.disposition = vec![
        base_proposal_of("one_compartment", "the base disposition", "one_compartment"),
        composition_proposal("pkpd", children),
    ];
    request.proposals.residual.clear();
    request.proposals.iiv.clear();
    request
}

#[test]
fn a_composition_proposal_is_refused_off_disposition_without_its_children_or_twice() {
    let catalog = Catalog::v1();
    composition_request(composition_children())
        .validate(&catalog)
        .expect("a composition with its pinned children validates");

    let cases: Vec<(&str, ScreeningRequest)> = vec![
        ("proposal pkpd is a composition on axis residual", {
            let mut r = small_request();
            let mut proposal = composition_proposal("pkpd", composition_children());
            proposal.mechanism = "combined_normal".into();
            r.proposals.residual.push(proposal);
            r
        }),
        ("proposal pkpd carries no package for child pd", {
            let mut children = composition_children();
            children.remove("pd");
            composition_request(children)
        }),
        ("proposal pkpd child pd hashes to", {
            let mut children = composition_children();
            children.insert("pd".into(), package_at(PK_CHILD));
            composition_request(children)
        }),
        (
            "proposal pkpd names the base mechanism with a non-base construct",
            {
                let mut r = composition_request(composition_children());
                r.proposals.disposition[1].mechanism = BASE_MECHANISM.into();
                r
            },
        ),
        ("more than one composition proposal", {
            let mut r = composition_request(composition_children());
            r.proposals
                .disposition
                .push(composition_proposal("pkpd_again", composition_children()));
            r
        }),
    ];
    for (expected, request) in cases {
        let message = request.validate(&catalog).unwrap_err().to_string();
        assert!(
            message.contains(expected),
            "expected '{expected}', got: {message}"
        );
    }
    // The pinned hash is named in the mismatch refusal.
    let mut children = composition_children();
    children.insert("pd".into(), package_at(PK_CHILD));
    let pinned = composition_document()
        .children
        .iter()
        .find(|c| c.namespace == "pd")
        .unwrap()
        .semantic_hash
        .clone();
    let message = composition_request(children)
        .validate(&catalog)
        .unwrap_err()
        .to_string();
    assert!(
        message.ends_with(&format!("the composition pins {pinned}")),
        "{message}"
    );
}

// ---- the catalog's own consistency -------------------------------------------------------------

fn axis_of(catalog: &mut Catalog, axis: Axis) -> &mut mantra_screening::CatalogAxis {
    catalog.axes.iter_mut().find(|a| a.axis == axis).unwrap()
}

#[test]
fn an_inconsistent_catalog_is_refused_by_name() {
    let cases: Vec<(&str, CatalogMutation)> = vec![
        (
            "screening catalog schema_version must be mantra.screening-catalog/v1alpha1, got \
             mantra.screening-catalog/v0",
            Box::new(|c| c.schema_version = "mantra.screening-catalog/v0".into()),
        ),
        (
            "screening catalog lists axis residual twice",
            Box::new(|c| {
                let residual = axis_of(c, Axis::Residual).clone();
                c.axes.push(residual);
            }),
        ),
        (
            "screening catalog axis elimination lists mechanism linear twice",
            Box::new(|c| {
                let axis = axis_of(c, Axis::Elimination);
                let linear = axis
                    .mechanisms
                    .iter()
                    .find(|m| m.id == "linear")
                    .unwrap()
                    .clone();
                axis.mechanisms.push(linear);
            }),
        ),
        (
            "screening catalog axis iiv: the base mechanism allows no operation",
            Box::new(|c| {
                let axis = axis_of(c, Axis::Iiv);
                let base = axis
                    .mechanisms
                    .iter_mut()
                    .find(|m| m.id == BASE_MECHANISM)
                    .unwrap();
                base.operations_allowed.push("set_initial".into());
            }),
        ),
        (
            "screening catalog axis iov lists no base mechanism",
            Box::new(|c| axis_of(c, Axis::Iov).mechanisms.clear()),
        ),
        (
            "screening catalog rule for michaelis_menten on elimination names no target mechanism",
            Box::new(|c| {
                c.rules.push(CompatibilityRule {
                    mechanism: "michaelis_menten".into(),
                    axis: Axis::Elimination,
                    kind: RuleKind::Requires,
                    target_axis: Axis::Disposition,
                    any_of: vec![],
                    rationale: String::new(),
                })
            }),
        ),
        (
            "screening catalog rule for michaelis_menten on elimination names mechanism \
             four_compartment on axis disposition, which the catalog does not list",
            Box::new(|c| {
                c.rules.push(CompatibilityRule {
                    mechanism: "michaelis_menten".into(),
                    axis: Axis::Elimination,
                    kind: RuleKind::Requires,
                    target_axis: Axis::Disposition,
                    any_of: vec!["one_compartment".into(), "four_compartment".into()],
                    rationale: String::new(),
                })
            }),
        ),
    ];
    Catalog::v1().validate().unwrap();
    for (expected, mutate) in cases {
        let mut catalog = Catalog::v1();
        mutate(&mut catalog);
        let message = catalog.validate().unwrap_err().to_string();
        assert!(
            message.contains(expected),
            "expected '{expected}', got: {message}"
        );
    }
    assert_eq!(SCREENING_CATALOG_SCHEMA, Catalog::v1().schema_version);
}

#[test]
fn the_embedded_v1_bytes_are_the_shipped_catalog_and_hash_to_its_stamp() {
    let v1 = Catalog::v1();
    assert_eq!(Catalog::v1_bytes(), v1.bytes());
    let parsed: Catalog = serde_json::from_slice(Catalog::v1_bytes()).unwrap();
    assert_eq!(parsed, v1);
    assert_eq!(parsed.id, CATALOG_V1_ID);
    assert_eq!(Catalog::v1_sha256(), v1.sha256());
    // A catalog under an id this build does not ship has no embedded bytes, so it never hashes
    // to a shipped catalog's stamp.
    let mut renamed = Catalog::v1();
    renamed.id = "mantra.screening-catalog/unshipped".into();
    assert!(renamed.bytes().is_empty());
    assert_ne!(renamed.sha256(), v1.sha256());
}

// ---- the failure taxonomy's stable words -------------------------------------------------------

#[test]
fn every_failure_class_and_stage_word_is_its_serialized_name() {
    for class in FailureClass::ALL {
        assert_eq!(
            serde_json::to_value(class).unwrap(),
            serde_json::json!(class.word()),
            "{class:?}"
        );
    }
    let words: std::collections::BTreeSet<&str> =
        FailureClass::ALL.iter().map(|c| c.word()).collect();
    assert_eq!(
        words.len(),
        FailureClass::ALL.len(),
        "the words are distinct"
    );
    for stage in [
        Stage::Feasibility,
        Stage::LocalGeometry,
        Stage::PopulationGeometry,
        Stage::Objective,
        Stage::Stability,
        Stage::Policy,
    ] {
        assert_eq!(
            serde_json::to_value(stage).unwrap(),
            serde_json::json!(stage.word()),
            "{stage:?}"
        );
    }
}

#[test]
fn a_fit_error_is_classed_by_what_failed() {
    let cases = [
        (
            MantraError::Numerical("singular".into()),
            FailureClass::ConditionalModeOrObjectiveEvaluation,
        ),
        (
            MantraError::Validation("bad start".into()),
            FailureClass::Initialization,
        ),
        (
            MantraError::Unsupported("no such treatment".into()),
            FailureClass::Initialization,
        ),
        (
            MantraError::Serialization("odd".into()),
            FailureClass::OptimizationNonconvergence,
        ),
        (
            MantraError::Io("disk".into()),
            FailureClass::OptimizationNonconvergence,
        ),
    ];
    for (error, expected) in cases {
        assert_eq!(FailureClass::of_fit_error(&error), expected, "{error:?}");
    }
}

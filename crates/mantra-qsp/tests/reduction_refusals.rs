//! The reduction's refusals and partial outcomes (issue #445, `docs/model-reduction.md`), on the
//! closed-form decay `y = A exp(-K t) / V` of `tests/reduction.rs`: every number of a request or a
//! limit is declared well or refused by name; a request naming what the protocol does not hold, a
//! model with random effects and a request holding every parameter are refused; the trace's
//! budgets and rules end a branch by name; and a limit applied to the wrong trace, to a branch
//! with no boundary, or with a child that does not match its declaration is refused or reported
//! as an invalid candidate, never accepted.

use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use mantra_qsp::protocol::QspProtocol;
use mantra_qsp::reduction::limit::{Limit, QualificationStatus, RowStatus};
use mantra_qsp::reduction::trace::{BranchOutcome, BranchSign};
use mantra_qsp::reduction::{
    apply_limit, trace, LimitDeclaration, ReductionInputs, ReductionRequest, ReductionTrace,
};
use serde_json::{json, Value};

fn decay_model(extra_factor: bool) -> Value {
    let mut parameters = vec![
        json!({"id": "A", "value": 2.0, "unit": {"symbol": "nmol"}, "domain": "positive", "role": "structural"}),
        json!({"id": "K", "value": 0.02, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"}),
        json!({"id": "V", "value": 1.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"}),
        json!({"id": "SIGMA", "value": 0.1, "unit": {"symbol": "nmol/L"}, "domain": "positive", "role": "residual"}),
    ];
    let mut initial = json!({"op": "fixed", "id": "A"});
    if extra_factor {
        parameters.push(json!({"id": "B", "value": 1.0, "unit": {"symbol": "1"}, "domain": "positive", "role": "structural"}));
        initial = json!({"op": "multiply", "args": [{"op": "fixed", "id": "A"}, {"op": "fixed", "id": "B"}]});
    }
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "decay",
            "parameters": parameters,
            "random_effects": [],
            "individual_parameters": [
                {"id": "X0_i", "unit": {"symbol": "nmol"}, "expression": initial}
            ],
            "components": [{
                "kind": "generic_ode",
                "id": "D",
                "compartments": ["X"],
                "state_units": {"X": {"symbol": "nmol"}},
                "derivatives": [
                    {"op": "negate", "arg": {"op": "multiply", "args": [
                        {"op": "fixed", "id": "K"}, {"op": "state", "id": "X"}]}}
                ],
                "initial_state": {"X": {"source": "individual", "id": "X0_i"}},
                "dosing": {"mode": "direct", "dose_compartment": "X"}
            }],
            "interface": {"outputs": [{"id": "Y", "expression": {"op": "divide",
                "numerator": {"op": "state", "id": "X"}, "denominator": {"op": "fixed", "id": "V"}}}]},
            "endpoints": [{"id": "Y", "component": "D", "unit": {"symbol": "nmol/L"},
                "prediction": {"output": {"id": "Y"}},
                "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA"}}]
        },
        "data_bindings": [],
        "extensions": {},
        "capability_requirements": []
    })
}

/// The decay's limit `K -> 0` written by hand as a constant model, `y = A / V`.
fn constant_model() -> Value {
    let mut model = decay_model(false);
    let parameters = model["scientific_model"]["parameters"]
        .as_array_mut()
        .unwrap();
    parameters.retain(|p| p["id"] != "K");
    model["scientific_model"]["components"][0]["derivatives"] =
        json!([{"op": "constant", "value": 0.0}]);
    model
}

fn package(value: &Value) -> ModelPackage {
    load_model_package(&serde_json::to_vec(value).unwrap())
        .unwrap()
        .package
}

fn protocol() -> QspProtocol {
    protocol_with(json!([]))
}

fn protocol_with(design_interventions: Value) -> QspProtocol {
    serde_json::from_value(json!({
        "schema_version": "mantra.qsp-protocol/v1alpha1",
        "id": "decay-reduction",
        "context_of_use": {
            "question": "Does the decay matter over the design window?",
            "intended_outputs": ["Y"]
        },
        "units": {"time": "h", "amount": "nmol", "concentration": "nmol/L"},
        "conditions": [{"id": "baseline", "values": {}}],
        "experiments": [
            {"id": "design", "condition": "baseline", "split": "calibration",
             "initial_state": {"policy": "declared"}, "interventions": design_interventions,
             "outputs": []},
            {"id": "late", "condition": "baseline", "split": "validation",
             "initial_state": {"policy": "declared"}, "interventions": [], "outputs": []}
        ]
    }))
    .unwrap()
}

fn request_value(held: &[&str]) -> Value {
    let held: Vec<Value> = held
        .iter()
        .map(|id| json!({"kind": "parameter", "id": id}))
        .collect();
    let qois: Vec<Value> = [1.0, 2.0, 4.0]
        .iter()
        .map(|t| json!({"experiment": "design", "endpoint": "Y", "time": t, "scale": 0.1}))
        .collect();
    json!({
        "schema_version": "mantra.reduction-request/v1alpha1",
        "held": {"schema_version": "mantra.held-parameter-request/v1alpha1", "held": held},
        "qois": qois,
        "validation": [{"experiment": "late", "endpoint": "Y", "time": 6.0, "scale": 0.1,
                        "tolerance": 0.2, "protected": true}],
        "trace": {
            "rank_tolerance": 1e-8, "eigengap": 0.9, "max_time": 50.0, "initial_step": 0.01,
            "relative_tolerance": 1e-8, "absolute_tolerance": 1e-10, "max_steps": 4000,
            "min_step": 1e-12, "box_radius": 30.0,
            "boundary": {"singular_value_decline": 1e-3, "separation": 1e-2, "window": 5,
                         "plateau_tolerance": 1e-3, "loading_stability": 0.99},
            "refinement_factor": 10.0, "loading_agreement": 0.99
        },
        "calibration": {"optimizer": "rtr", "max_iterations": 100},
        "gates": {"max_scaled_error": 5.0, "approach_tolerance": 1e-2}
    })
}

fn request() -> ReductionRequest {
    serde_json::from_value(request_value(&["V"])).unwrap()
}

/// The request with one edit applied to its JSON.
fn edited(edit: impl Fn(&mut Value)) -> ReductionRequest {
    let mut value = request_value(&["V"]);
    edit(&mut value);
    serde_json::from_value(value).unwrap()
}

fn inputs() -> ReductionInputs {
    ReductionInputs {
        model_sha256: "m".into(),
        protocol_sha256: "p".into(),
        request_sha256: "r".into(),
        runtime_policy_sha256: "rp".into(),
    }
}

fn policy() -> RuntimePolicy {
    let mut policy = RuntimePolicy {
        num_threads: Some(1),
        ..RuntimePolicy::default()
    };
    policy.generic_ode_solver.tolerances.rtol = 1e-10;
    policy.generic_ode_solver.tolerances.atol = 1e-12;
    policy
}

fn limit_value(trace_sha: &str, sign: BranchSign) -> Value {
    json!({
        "schema_version": "mantra.reduction-limit/v1alpha1",
        "trace_sha256": trace_sha,
        "branch": sign,
        "description": "K -> 0 with A finite: y = A / V",
        "limit": {"kind": "rewrite", "substitutions": [{"parameter": "K", "value": 0.0}]},
        "approach": {"parameters": [{"parameter": "K", "direction": "vanishing"}],
                     "factors": [10.0, 100.0, 1000.0]}
    })
}

fn limit(trace_sha: &str, sign: BranchSign) -> LimitDeclaration {
    serde_json::from_value(limit_value(trace_sha, sign)).unwrap()
}

fn traced(parent: &ModelPackage, request: &ReductionRequest) -> ReductionTrace {
    trace(parent, &protocol(), request, inputs(), &policy()).unwrap()
}

/// The sign of the branch that reached a boundary.
fn boundary_sign(trace: &ReductionTrace) -> BranchSign {
    trace
        .branches
        .iter()
        .find(|b| b.outcome == BranchOutcome::BoundaryCandidate)
        .expect("a boundary branch")
        .sign
}

fn apply(
    parent: &ModelPackage,
    request: &ReductionRequest,
    trace: &ReductionTrace,
    declaration: &LimitDeclaration,
    supplied: Option<&ModelPackage>,
) -> mantra_types::Result<mantra_qsp::reduction::limit::LimitOutcome> {
    apply_limit(
        parent,
        &protocol(),
        request,
        trace,
        "d",
        declaration,
        supplied,
        inputs(),
        &policy(),
    )
}

#[test]
fn a_request_number_that_is_not_declared_well_is_refused_by_name() {
    let refused = |edit: &dyn Fn(&mut Value), needle: &str| {
        let error = edited(edit).validate().unwrap_err().to_string();
        assert!(error.contains(needle), "{needle}: {error}");
    };
    assert!(request().validate().is_ok());
    refused(
        &|v| v["schema_version"] = json!("mantra.reduction-request/v0"),
        "unsupported reduction request schema",
    );
    refused(&|v| v["qois"] = json!([]), "at least one design QoI");
    refused(
        &|v| v["qois"][1]["scale"] = json!(0.0),
        "design QoI 1 needs a finite time",
    );
    refused(
        &|v| v["validation"][0]["tolerance"] = json!(-1.0),
        "validation QoI 0 needs",
    );
    for field in ["rank_tolerance", "eigengap", "loading_agreement"] {
        refused(
            &|v| v["trace"][field] = json!(1.0),
            "each a fraction strictly between 0 and 1",
        );
    }
    refused(
        &|v| v["trace"]["boundary"]["separation"] = json!(0.0),
        "each a fraction strictly between 0 and 1",
    );
    refused(
        &|v| v["trace"]["box_radius"] = json!(0.0),
        "the refinement factor above one",
    );
    refused(
        &|v| v["trace"]["boundary"]["window"] = json!(0),
        "the window at least one point",
    );
    refused(
        &|v| v["trace"]["refinement_factor"] = json!(1.0),
        "the refinement factor above one",
    );
    refused(
        &|v| v["gates"]["approach_tolerance"] = json!(0.0),
        "the gates' scaled error and approach tolerance are positive",
    );
    refused(
        &|v| v["held"]["schema_version"] = json!("mantra.held-parameter-request/v0"),
        "held",
    );
}

#[test]
fn a_limit_declaration_that_is_not_declared_well_is_refused_by_name() {
    let refused = |edit: &dyn Fn(&mut Value), needle: &str| {
        let mut value = limit_value("d", BranchSign::Plus);
        edit(&mut value);
        let declaration: LimitDeclaration = serde_json::from_value(value).unwrap();
        let error = declaration.validate().unwrap_err().to_string();
        assert!(error.contains(needle), "{needle}: {error}");
    };
    assert!(limit("d", BranchSign::Plus).validate().is_ok());
    refused(
        &|v| v["schema_version"] = json!("mantra.reduction-limit/v0"),
        "unsupported reduction limit schema",
    );
    refused(
        &|v| v["approach"]["factors"] = json!([]),
        "at least one parameter and one factor",
    );
    refused(
        &|v| v["approach"]["parameters"] = json!([]),
        "at least one parameter and one factor",
    );
    refused(
        &|v| v["approach"]["factors"] = json!([10.0, 10.0]),
        "finite, above one and increasing",
    );
    refused(
        &|v| v["approach"]["factors"] = json!([0.5, 10.0]),
        "finite, above one and increasing",
    );
    refused(
        &|v| v["limit"]["substitutions"] = json!([]),
        "at least one parameter, each by a finite value",
    );
    // JSON holds no infinity: the map's power is made infinite on the parsed declaration.
    let mut value = limit_value("d", BranchSign::Plus);
    value["limit"] = json!({"kind": "supplied",
        "map": [{"parameter": "K", "coefficient": 1.0, "powers": {"A": 1.0}}]});
    let mut declaration: LimitDeclaration = serde_json::from_value(value).unwrap();
    let Limit::Supplied { map, .. } = &mut declaration.limit else {
        unreachable!("a supplied limit")
    };
    map[0].powers.insert("A".into(), f64::INFINITY);
    let error = declaration.validate().unwrap_err().to_string();
    assert!(
        error.contains("coefficient and powers are finite"),
        "{error}"
    );
}

#[test]
fn what_the_protocol_or_model_does_not_hold_is_refused_before_any_trace() {
    let parent = package(&decay_model(false));
    let refused = |model: &ModelPackage, protocol: &QspProtocol, request: &ReductionRequest| {
        trace(model, protocol, request, inputs(), &policy())
            .unwrap_err()
            .to_string()
    };
    let unknown = edited(|v| v["qois"][0]["experiment"] = json!("washout"));
    let error = refused(&parent, &protocol(), &unknown);
    assert!(
        error.contains("names experiment washout, which the protocol does not declare"),
        "{error}"
    );
    let misplaced = edited(|v| v["validation"][0]["experiment"] = json!("design"));
    let error = refused(&parent, &protocol(), &misplaced);
    assert!(error.contains("is on a calibration experiment"), "{error}");
    let all_held: ReductionRequest =
        serde_json::from_value(request_value(&["A", "K", "V"])).unwrap();
    let error = refused(&parent, &protocol(), &all_held);
    assert!(error.contains("every parameter is held"), "{error}");
    // A QoI at a dose's own time reads one side of the dose or the other: refused, not chosen.
    let dosed = protocol_with(json!([{"time": 2.0, "order": 1,
        "action": {"kind": "dose", "administration": "iv", "amount": 1.0}}]));
    let error = refused(&parent, &dosed, &request());
    assert!(
        error.contains("shares its time with an intervention"),
        "{error}"
    );
    // A population model: the reduction traces one deterministic prediction map.
    let population = load_model_package(
        &std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap(),
    )
    .unwrap()
    .package;
    let error = refused(&population, &protocol(), &request());
    assert!(error.contains("declares random effects"), "{error}");
}

#[test]
fn a_branch_ends_by_name_on_each_declared_budget_and_rule() {
    let parent = package(&decay_model(false));
    let outcome = |request: &ReductionRequest| {
        trace(&parent, &protocol(), request, inputs(), &policy())
            .unwrap()
            .branches
    };
    // An eigengap no anchor meets: the weakest direction is not resolved from the next.
    for branch in outcome(&edited(|v| v["trace"]["eigengap"] = json!(1e-12))) {
        assert_eq!(branch.outcome, BranchOutcome::UnresolvedDirection);
        assert!(
            branch.detail.contains("above the declared eigengap"),
            "{}",
            branch.detail
        );
        assert!(branch.points.is_empty());
    }
    // A box too small for the boundary: the branch along which K falls leaves it first.
    let boxed = outcome(&edited(|v| v["trace"]["box_radius"] = json!(0.05)));
    assert!(boxed
        .iter()
        .all(|b| b.outcome != BranchOutcome::BoundaryCandidate));
    let hit = boxed
        .iter()
        .find(|b| b.outcome == BranchOutcome::ParameterBoxHit)
        .expect("a branch that hit the box");
    assert!(
        hit.detail.contains("left the box of 0.05 chart units"),
        "{}",
        hit.detail
    );
    // A step budget spent before the boundary.
    let short = outcome(&edited(|v| v["trace"]["max_steps"] = json!(2)));
    let spent = short
        .iter()
        .find(|b| b.outcome == BranchOutcome::NoBoundaryWithinBudget)
        .expect("a branch out of steps");
    assert!(
        spent.detail.contains("the step budget 2 was reached"),
        "{}",
        spent.detail
    );
}

#[test]
fn a_limit_on_the_wrong_trace_or_branch_or_with_a_mismatched_child_is_refused() {
    let parent = package(&decay_model(false));
    let request = request();
    let traced = traced(&parent, &request);
    let sign = boundary_sign(&traced);

    let mut other = inputs();
    other.model_sha256 = "another model".into();
    let error = apply_limit(
        &parent,
        &protocol(),
        &request,
        &traced,
        "d",
        &limit("d", sign),
        None,
        other,
        &policy(),
    )
    .err()
    .unwrap()
    .to_string();
    assert!(error.contains("made from other inputs"), "{error}");

    let child = package(&constant_model());
    let error = apply(&parent, &request, &traced, &limit("d", sign), Some(&child))
        .err()
        .unwrap()
        .to_string();
    assert!(error.contains("a supplied package is refused"), "{error}");

    // The approach moves a held parameter: no free coordinate to scale.
    let mut held = limit_value("d", sign);
    held["approach"]["parameters"] = json!([{"parameter": "V", "direction": "diverging"}]);
    let held: LimitDeclaration = serde_json::from_value(held).unwrap();
    let error = apply(&parent, &request, &traced, &held, None)
        .err()
        .unwrap()
        .to_string();
    assert!(
        error.contains("not a free coordinate of the parent"),
        "{error}"
    );

    // An aliased pair's branches end at a rank-deficient anchor: no boundary to interpret.
    let aliased = package(&decay_model(true));
    let rank_deficient = traced_aliased(&aliased, &request);
    let error = apply(
        &aliased,
        &request,
        &rank_deficient,
        &limit("d", BranchSign::Plus),
        None,
    )
    .err()
    .unwrap()
    .to_string();
    assert!(error.contains("not at a boundary candidate"), "{error}");
}

fn traced_aliased(parent: &ModelPackage, request: &ReductionRequest) -> ReductionTrace {
    let traced = traced(parent, request);
    assert!(traced
        .branches
        .iter()
        .all(|b| b.outcome == BranchOutcome::RankDeficientAnchor));
    traced
}

/// A decay whose rates `K` and `KS` enter sums and differences: substituting both by zero folds
/// every sum, difference, product and negation they enter, and the child compiles.
fn folding_model() -> Value {
    let mut model = decay_model(false);
    let fixed = |id: &str| json!({"op": "fixed", "id": id});
    let state = json!({"op": "state", "id": "X"});
    let sm = &mut model["scientific_model"];
    sm["parameters"].as_array_mut().unwrap().push(json!(
        {"id": "KS", "value": 0.01, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"}));
    let kx = |id: &str| json!({"op": "multiply", "args": [fixed(id), state.clone()]});
    sm["components"][0]["derivatives"] = json!([{"op": "add", "args": [
        {"op": "negate", "arg": kx("K")},
        {"op": "negate", "arg": kx("KS")},
        {"op": "subtract", "left": kx("K"), "right": kx("KS")}
    ]}]);
    let x_over_v = json!({"op": "divide", "numerator": state.clone(), "denominator": fixed("V")});
    // `rate * X / V / other`, in the units of `X / V`: zero where `rate` is substituted by zero.
    let ratio = |rate: &str, other: &str| {
        json!({"op": "divide",
               "numerator": {"op": "multiply", "args": [fixed(rate), x_over_v.clone()]},
               "denominator": fixed(other)})
    };
    // X0 = A + K A / KS: one term of the sum is left.
    sm["individual_parameters"][0]["expression"] = json!({"op": "add", "args": [
        fixed("A"),
        {"op": "divide", "numerator": {"op": "multiply", "args": [fixed("K"), fixed("A")]},
         "denominator": fixed("KS")}]});
    // Y = (X/V - K X/V/KS) + K X/V/KS + X/V: the difference keeps its left side, the sum two terms;
    // W = KS X/V/K - X/V: the difference is its right side negated.
    sm["interface"]["outputs"] = json!([
        {"id": "Y", "expression": {"op": "add", "args": [
            {"op": "subtract", "left": x_over_v.clone(), "right": ratio("K", "KS")},
            ratio("K", "KS"),
            x_over_v.clone()]}},
        {"id": "W", "expression": {"op": "subtract", "left": ratio("KS", "K"),
                                   "right": x_over_v}}
    ]);
    model
}

#[test]
fn a_rewrite_folds_what_its_zeros_reach_and_counts_the_child_s_coordinates() {
    let decay = package(&decay_model(false));
    let request = request();
    let mut traced = traced(&decay, &request);
    let sign = boundary_sign(&traced);
    // The same boundary read against the folding parent (the trace's model named as it).
    let parent = package(&folding_model());
    traced.model_semantic_hash = parent.semantic_hash().unwrap();
    let mut declaration = limit_value("d", sign);
    declaration["limit"]["substitutions"] =
        json!([{"parameter": "K", "value": 0.0}, {"parameter": "KS", "value": 0.0}]);
    let declaration: LimitDeclaration = serde_json::from_value(declaration).unwrap();
    let outcome = apply(&parent, &request, &traced, &declaration, None).unwrap();
    let candidate = &outcome.report.candidate;
    assert!(!candidate.valid);
    // Two rates removed where an MBAM step removes one combination.
    assert_eq!(candidate.parent.free_parameters, 3);
    assert_eq!(candidate.child.as_ref().unwrap().free_parameters, 1);
    assert!(
        candidate.refusals[0].contains("the child has 1 free coordinates and the parent 3"),
        "{:?}",
        candidate.refusals
    );
    assert_eq!(
        outcome.report.qualification.status,
        QualificationStatus::Rejected
    );
    assert!(outcome.report.approach.is_none() && outcome.report.calibration.is_none());
    assert!(outcome
        .report
        .validation
        .rows
        .iter()
        .all(|r| r.status == RowStatus::NotEvaluated));
    assert!(outcome.child.is_none());
}

#[test]
fn a_supplied_child_that_does_not_match_its_declaration_is_an_invalid_candidate() {
    let parent = package(&decay_model(false));
    let request = request();
    let traced = traced(&parent, &request);
    let sign = boundary_sign(&traced);
    let supplied = |map: Value, objects: Value| -> LimitDeclaration {
        let mut value = limit_value("d", sign);
        value["limit"] = json!({"kind": "supplied", "map": map, "objects": objects});
        serde_json::from_value(value).unwrap()
    };
    let refusals = |declaration: &LimitDeclaration, child: &Value| {
        let outcome = apply(
            &parent,
            &request,
            &traced,
            declaration,
            Some(&package(child)),
        )
        .unwrap();
        assert!(!outcome.report.candidate.valid);
        assert_eq!(
            outcome.report.qualification.status,
            QualificationStatus::Rejected
        );
        assert!(outcome.child.is_none());
        outcome.report.candidate.refusals
    };
    // A structural child parameter neither the parent's nor mapped has no start.
    let mut extra = constant_model();
    extra["scientific_model"]["parameters"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id": "KZ", "value": 1.0, "unit": {"symbol": "1/h"},
                     "domain": "positive", "role": "structural"}));
    let found = refusals(&supplied(json!([]), json!([])), &extra);
    assert!(
        found[0].contains("child parameter KZ is neither a parent parameter nor mapped"),
        "{found:?}"
    );
    // A map and object map naming what neither side declares.
    let found = refusals(
        &supplied(
            json!([{"parameter": "KM", "coefficient": 1.0, "powers": {"K": 1.0}}]),
            json!([{"kind": "state", "parent": "Q", "child": "X"},
                   {"kind": "state", "parent": "X", "child": "Z"}]),
        ),
        &constant_model(),
    );
    for needle in [
        "names State Q, which the parent does not declare",
        "sends State X to Z, which the child does not declare",
        "the parameter map starts KM, which the child does not declare",
    ] {
        assert!(
            found.iter().any(|r| r.contains(needle)),
            "{needle}: {found:?}"
        );
    }
    // A child without the design QoIs' endpoint cannot predict them.
    let mut renamed = constant_model();
    renamed["scientific_model"]["endpoints"][0]["id"] = json!("Z");
    let found = refusals(&supplied(json!([]), json!([])), &renamed);
    assert!(
        found[0].contains("the child cannot predict the design QoIs"),
        "{found:?}"
    );
    // A map reading a parent parameter the parent does not declare.
    let found = refusals(
        &supplied(
            json!([{"parameter": "A", "coefficient": 1.0, "powers": {"QQ": 1.0}}]),
            json!([]),
        ),
        &constant_model(),
    );
    assert!(
        found[0].contains("reads parent parameter QQ, which the parent does not declare"),
        "{found:?}"
    );
}

#[test]
fn a_child_with_no_validation_qoi_is_exploratory_and_never_accepted() {
    let parent = package(&decay_model(false));
    let request = edited(|v| v["validation"] = json!([]));
    let traced = traced(&parent, &request);
    let sign = boundary_sign(&traced);
    let outcome = apply(&parent, &request, &traced, &limit("d", sign), None).unwrap();
    let report = &outcome.report;
    assert!(report.candidate.valid, "{:?}", report.candidate.refusals);
    assert!(report.calibration.as_ref().unwrap().converged);
    assert_eq!(
        report.qualification.status,
        QualificationStatus::Exploratory
    );
    assert_eq!(
        report.qualification.reasons,
        ["no validation QoI was declared: the child is exploratory"]
    );
    assert_eq!(report.validation.requested, 0);
    assert!(
        outcome.child.is_none(),
        "only an accepted child is returned"
    );
}

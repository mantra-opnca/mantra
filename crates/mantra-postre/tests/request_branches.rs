//! The PostRe request's refusals (issue #318): every rule `PostreRequest::validate` and
//! `SharedAxes::validate` state is refused in its own words, naming the value it read, and a
//! request that breaks none of them is accepted. No bank is built here.

use mantra_postre::request::{BankDesign, PointSequence, PostreRequest};
use serde_json::{json, Value};

fn covariance_design() -> Value {
    json!({"kind": "sobol_covariance", "points_per_scramble": 8, "scrambles": 2,
           "diagnostic_scrambles": 1, "inflation": 2.0})
}

fn document(bank: Value) -> Value {
    json!({"schema_version": "mantra.postre-request/v1alpha1", "bank": bank})
}

fn parse(document: Value) -> PostreRequest {
    serde_json::from_value(document).unwrap()
}

/// The refusal of a request that parses and must not validate.
fn refusal(document: Value) -> String {
    parse(document).validate().unwrap_err().to_string()
}

fn bank_with(design: Value) -> Value {
    json!({"axes": ["CL", "V"], "design": design, "seed": 1})
}

#[test]
fn a_request_of_another_schema_or_a_design_with_no_points_is_refused_by_name() {
    assert!(parse(document(bank_with(covariance_design())))
        .validate()
        .is_ok());
    let mut other = document(bank_with(covariance_design()));
    other["schema_version"] = json!("mantra.postre-request/v0");
    let why = refusal(other);
    assert!(
        why.contains(
            "a PostRe request is mantra.postre-request/v1alpha1, not mantra.postre-request/v0"
        ),
        "{why}"
    );
    let mut none = covariance_design();
    none["points_per_scramble"] = json!(0);
    assert!(refusal(document(bank_with(none))).contains("at least one point per scramble"));
    // A draw design's points are its draws.
    let why = refusal(document(bank_with(
        json!({"kind": "importance_draws", "draws": 0}),
    )));
    assert!(why.contains("at least one point per scramble"), "{why}");
    let mut none = covariance_design();
    none["scrambles"] = json!(0);
    assert!(refusal(document(bank_with(none))).contains("at least one training scramble"));
    // The draw settings' own rule is the importance sampler's.
    let why = refusal(document(bank_with(
        json!({"kind": "importance_draws", "draws": 1}),
    )));
    assert!(why.contains("at least two draws per subject"), "{why}");
}

#[test]
fn each_designs_own_numbers_are_checked() {
    for inflation in [0.0, -1.5] {
        let mut design = covariance_design();
        design["inflation"] = json!(inflation);
        let why = refusal(document(bank_with(design)));
        assert!(
            why.contains(&format!(
                "the design's inflation must be positive, not {inflation}"
            )),
            "{why}"
        );
    }
    let boxed = |lower: Value, upper: Value| {
        json!({"kind": "sobol_box", "points_per_scramble": 8, "scrambles": 2,
               "diagnostic_scrambles": 0, "lower": lower, "upper": upper})
    };
    assert!(
        parse(document(bank_with(boxed(json!([0, 0]), json!([1, 1])))))
            .validate()
            .is_ok()
    );
    for (lower, upper) in [
        (json!([0.0]), json!([1.0, 1.0])),
        (json!([0.0, 0.0]), json!([1.0, 1.0, 1.0])),
    ] {
        let why = refusal(document(bank_with(boxed(lower, upper))));
        assert!(
            why.contains("one lower and one upper limit per axis"),
            "{why}"
        );
    }
    // An empty box (equal limits) and a reversed one are both refused.
    for upper in [json!([1.0, 0.0]), json!([1.0, -2.0])] {
        let why = refusal(document(bank_with(boxed(json!([0.0, 0.0]), upper))));
        assert!(
            why.contains("limits must be finite with lower < upper"),
            "{why}"
        );
    }
    let mode_box = |margin: f64, widths: Value| {
        json!({"kind": "sobol_mode_box", "points_per_scramble": 8, "scrambles": 2,
               "diagnostic_scrambles": 0, "margin": margin, "fixed_axis_half_widths": widths})
    };
    assert!(parse(document(bank_with(mode_box(0.0, json!({"V": 0.5})))))
        .validate()
        .is_ok());
    let why = refusal(document(bank_with(mode_box(-0.25, json!({})))));
    assert!(
        why.contains("margin must be finite and non-negative, not -0.25"),
        "{why}"
    );
    let why = refusal(document(bank_with(mode_box(0.1, json!({"Q": 0.5})))));
    assert!(
        why.contains("a half-width for `Q`, which is not a bank axis"),
        "{why}"
    );
    let why = refusal(document(bank_with(mode_box(0.1, json!({"V": 0.0})))));
    assert!(
        why.contains("half-width for `V` must be positive, not 0"),
        "{why}"
    );
}

#[test]
fn shared_axes_are_checked_field_by_field() {
    let shared = |shared: Value| {
        let mut bank = bank_with(covariance_design());
        bank["shared"] = shared;
        document(bank)
    };
    let all = json!({"kind": "all"});
    assert!(parse(shared(json!({"coordinates": all})))
        .validate()
        .is_ok());
    // The defaults a request may leave out.
    let parsed = parse(shared(json!({"coordinates": all})));
    let defaults = parsed.bank.shared.as_ref().unwrap();
    assert_eq!(defaults.standard_errors, 4.0);
    assert_eq!(defaults.explained_variance, 0.9);
    let why = refusal(shared(json!({"coordinates": all, "standard_errors": 0.0})));
    assert!(
        why.contains("standard-error multiple must be positive, not 0"),
        "{why}"
    );
    // A share of one would take the variance to zero: the interval is half open.
    for share in [1.0, -0.1] {
        let why = refusal(shared(
            json!({"coordinates": all, "explained_variance": share}),
        ));
        assert!(
            why.contains(&format!("share is in [0, 1), not {share}")),
            "{why}"
        );
    }
    assert!(parse(shared(
        json!({"coordinates": all, "explained_variance": 0.0})
    ))
    .validate()
    .is_ok());
    let why = refusal(shared(
        json!({"coordinates": all, "limits": [{"target": {"kind": "parameter", "id": "Q"}, "range": {"chart": [1.0, 1.0]}}]}),
    ));
    assert!(
        why.contains("the shared axis Q's limits must be finite with lower < upper"),
        "{why}"
    );
    let named = |ids: &[&str]| {
        let targets = ids.iter().map(|id| json!({"kind": "parameter", "id": id}));
        json!({"coordinates": {"kind": "named", "targets": targets.collect::<Vec<_>>()}})
    };
    let why = refusal(shared(named(&[])));
    assert!(why.contains("name at least one coordinate"), "{why}");
    let why = refusal(shared(named(&["Q", "Ka", "Q"])));
    assert!(why.contains("shared axis Q is named twice"), "{why}");
    assert!(parse(shared(named(&["Q", "Ka"]))).validate().is_ok());
}

#[test]
fn an_augmentation_tolerances_and_the_audit_threshold_are_checked() {
    let with = |field: &str, value: Value| {
        let mut bank = bank_with(covariance_design());
        bank[field] = value;
        document(bank)
    };
    let why = refusal(with("augmentation", json!({})));
    assert!(
        why.contains("an augmentation adds scrambles or points"),
        "{why}"
    );
    assert!(parse(with("augmentation", json!({"points": [[0.1, 0.2]]})))
        .validate()
        .is_ok());
    // One coordinate per axis: a point of another length is refused where no shared axis could
    // account for it, and left to the plan where one could.
    let why = refusal(with("augmentation", json!({"points": [[0.1, 0.2, 0.3]]})));
    assert!(
        why.contains("one finite chart coordinate per axis"),
        "{why}"
    );
    let mut bank = bank_with(covariance_design());
    bank["augmentation"] = json!({"points": [[0.1, 0.2, 0.3]]});
    bank["shared"] = json!({"coordinates": {"kind": "all"}});
    assert!(parse(document(bank)).validate().is_ok());
    // A coordinate that is not finite cannot be written in JSON; it is refused all the same.
    let mut request = parse(with("augmentation", json!({"points": [[0.1, 0.2]]})));
    request.bank.augmentation.as_mut().unwrap().points[0][1] = f64::INFINITY;
    let why = request.validate().unwrap_err().to_string();
    assert!(
        why.contains("one finite chart coordinate per axis"),
        "{why}"
    );
    let why = refusal(with(
        "tolerances",
        json!({"anchor_abs": -1e-6, "reconciliation_rel": 1e-12}),
    ));
    assert!(why.contains("bank tolerances are nonnegative"), "{why}");
    let why = refusal(with("conditional_hessian_flag_below", json!(-0.3)));
    assert!(
        why.contains("the conditional-Hessian threshold is nonnegative and finite"),
        "{why}"
    );
}

#[test]
fn a_design_reports_its_rounds_points_and_sequence() {
    let draws = parse(document(bank_with(
        json!({"kind": "importance_draws", "draws": 50}),
    )));
    assert!(draws.bank.is_individual());
    // The defaults: one redraw round, eight follow rounds, neither written back.
    assert_eq!(draws.bank.redraw_rounds(), 1);
    assert_eq!(draws.bank.follow_rounds(), 8);
    let written = serde_json::to_value(&draws).unwrap();
    assert!(written["bank"]["design"].get("redraw_rounds").is_none());
    assert!(written["bank"]["design"].get("follow_rounds").is_none());
    let declared = parse(document(bank_with(
        json!({"kind": "importance_draws", "draws": 50,
               "redraw_rounds": 3, "follow_rounds": 0}),
    )));
    assert_eq!(declared.bank.redraw_rounds(), 3);
    assert_eq!(declared.bank.follow_rounds(), 0);
    let written = serde_json::to_value(&declared).unwrap();
    assert_eq!(written["bank"]["design"]["redraw_rounds"], json!(3));
    assert_eq!(written["bank"]["design"]["follow_rounds"], json!(0));
    // A draw bank is one scramble of its draws, and has no sequence of its own.
    assert_eq!(declared.bank.design.points_per_scramble(), 50);
    assert_eq!(declared.bank.design.scrambles(), (1, 0));
    assert_eq!(declared.bank.design.sequence(), PointSequence::Sobol);
    // Any other design has no rounds.
    let surface = parse(document(bank_with(covariance_design())));
    assert!(!surface.bank.is_individual());
    assert_eq!(surface.bank.redraw_rounds(), 0);
    assert_eq!(surface.bank.follow_rounds(), 0);
    assert_eq!(surface.bank.design.scrambles(), (2, 1));
    assert!(matches!(
        surface.bank.design,
        BankDesign::SobolCovariance { .. }
    ));
    // Two axes have a six-term trend; 2 * 8 + 1 points carry it, 1 * 4 + 1 do not.
    assert!(surface.bank.check_trend().is_ok());
    let mut few = covariance_design();
    few["points_per_scramble"] = json!(4);
    few["scrambles"] = json!(1);
    let why = parse(document(bank_with(few)))
        .bank
        .check_trend()
        .unwrap_err()
        .to_string();
    assert!(
        why.contains("over 2 axes has 6 terms, and the design gives 5 training points"),
        "{why}"
    );
}

#[test]
fn a_projpred_section_is_validated_with_the_request() {
    let with = |projpred: Value| {
        let mut request = document(bank_with(json!({"kind": "importance_draws", "draws": 50})));
        request["projpred"] = projpred;
        request
    };
    let section = json!({"reference": {"kind": "gaussian", "scale": 2.0}, "seed": 1,
                         "fold_seed": 2});
    assert!(parse(with(section.clone())).validate().is_ok());
    let mut one_fold = section;
    one_fold["folds"] = json!(1);
    let why = refusal(with(one_fold));
    assert!(why.contains("at least two subject folds"), "{why}");
}

/// Each number a projection predictive request declares is refused where it could not be read.
#[test]
fn each_projpred_number_is_checked_in_its_own_words() {
    let refusal = |edit: Value| {
        let mut request = json!({"reference": {"kind": "gaussian", "scale": 1.0}, "seed": 1,
                                 "fold_seed": 1});
        for (key, value) in edit.as_object().unwrap() {
            request[key] = value.clone();
        }
        let request: mantra_postre::projpred::ProjpredRequest =
            serde_json::from_value(request).unwrap();
        request.validate().unwrap_err().to_string()
    };
    for (edit, wording) in [
        (
            json!({"draws": 0}),
            "at least one reference, search and prediction draw",
        ),
        (
            json!({"search_draws": 0}),
            "at least one reference, search and prediction draw",
        ),
        (
            json!({"prediction_draws": 0}),
            "at least one reference, search and prediction draw",
        ),
        (
            json!({"se_multiplier": -1.0}),
            "multiplier is a nonnegative number",
        ),
        (json!({"max_iterations": 0}), "at least one iteration"),
        (
            json!({"omega_scale": 0.0}),
            "Omega's prior scale is positive",
        ),
        (
            json!({"reference": {"kind": "ard", "initial_scale": 0.0}}),
            "a positive initial scale and at least one round",
        ),
        (
            json!({"reference": {"kind": "ard", "max_rounds": 0}}),
            "a positive initial scale and at least one round",
        ),
        (
            json!({"reference": {"kind": "cv_gaussian", "scales": []}}),
            "at least one positive scale",
        ),
        (
            json!({"reference": {"kind": "cv_gaussian", "scales": [1.0, -1.0]}}),
            "at least one positive scale",
        ),
        (
            json!({"reference": {"kind": "horseshoe", "global_scale": 0.1, "slab_scale": 1.0,
                                 "chains": 0}}),
            "positive scales, a chain and a draw per chain",
        ),
    ] {
        let why = refusal(edit.clone());
        assert!(why.contains(wording), "{edit}: {why}");
    }
}

/// An older request's map of labels to chart limits opens as the list it means, so that each label
/// is refused where it is resolved, with what to write in its place.
#[test]
fn limits_written_by_label_open_as_a_list_of_labels() {
    let shared = |limits: Value| {
        let mut bank = bank_with(covariance_design());
        bank["shared"] = json!({"coordinates": {"kind": "all"}, "limits": limits});
        parse(document(bank)).bank.shared.unwrap().limits
    };
    let by_label = shared(json!({"log_Ka": [-1.0, 2.0]}));
    assert_eq!(
        serde_json::to_value(&by_label).unwrap(),
        json!([{"target": "log_Ka", "range": {"chart": [-1.0, 2.0]}}])
    );
    let target = json!({"kind": "parameter", "id": "Ka"});
    let listed = shared(json!([{"target": target, "range": {"chart": [-1.0, 2.0]}}]));
    assert_eq!(listed[0].range, by_label[0].range);
    assert_ne!(listed[0].target, by_label[0].target);
}

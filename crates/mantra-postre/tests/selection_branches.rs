//! Refusals and edge paths of the subject surfaces, the reference, the projection, the selection
//! and the augmentation loop (issue #318, `docs/postre.md` sections 6 to 8): requests out of
//! range, a bank with too few training points or scrambles to tune a surface on, a subject with
//! no surface, a reference with nothing to fit or no convex continuation, the selection's
//! declared effect tolerance, near-equivalence sets and beam search, and augmentation rounds
//! that have nowhere to go.

#![allow(clippy::needless_range_loop)]

mod support;

use std::sync::OnceLock;

use mantra_model::RuntimePolicy;
use mantra_postre::aalasso::LassoWeights;
use mantra_postre::augment::{augmentation_points, select_with_augmentation, AugmentationLoop};
use mantra_postre::full_model::FullModelRequest;
use mantra_postre::methods::{prepare, Prepared};
use mantra_postre::objective::Recycled;
use mantra_postre::projection::{SelectionRequest, ToleranceRule};
use mantra_postre::reference::{
    fit_reference, CoefficientScale, ReferenceArm, ReferenceRequest, SupportCertification,
};
use mantra_postre::request::PostreRequest;
use mantra_postre::select::{reference_on, run_selection};
use mantra_postre::surface::{
    fit_surfaces, tuned_surfaces, ErrorSummary, Geometry, Support, SupportRule, SupportVerdict,
    SurfaceKind, SurfaceRequest,
};
use mantra_postre::{bank_digest, BankInputs, PointRole, RowFailure, SurfaceBank};
use serde_json::json;
use support::{base, build, covariates, request, signal, two_axis_bank, BETA_WT};

const ORDER: mantra_types::ReductionOrder = mantra_types::ReductionOrder::OrderedLeftFold;

fn design(points: usize, scrambles: usize) -> PostreRequest {
    request(json!({
        "axes": ["CL", "V"],
        "design": {"kind": "sobol_covariance", "points_per_scramble": points,
                   "scrambles": scrambles, "diagnostic_scrambles": 1, "inflation": 3.0},
        "seed": 318
    }))
}

fn surface_request() -> SurfaceRequest {
    serde_json::from_value(json!({})).unwrap()
}

fn redigested(mut bank: SurfaceBank) -> SurfaceBank {
    bank.digest = Some(bank_digest(&bank).unwrap());
    bank
}

#[test]
fn a_surface_request_out_of_range_is_refused_by_name() {
    let refusal = |edit: &dyn Fn(&mut SurfaceRequest)| {
        let mut request = surface_request();
        edit(&mut request);
        request.validate().unwrap_err().to_string()
    };
    surface_request().validate().unwrap();
    assert!(refusal(&|r| r.primary = SurfaceKind::LocalQuadratic)
        .contains("a comparator surface is not the primary one"));
    assert!(refusal(&|r| r.width_multiples.clear())
        .contains("a radial surface needs at least one width and one ridge"));
    assert!(refusal(&|r| r.ridges.clear())
        .contains("a radial surface needs at least one width and one ridge"));
    assert!(refusal(&|r| r.bandwidth_multiples.clear())
        .contains("a local quadratic needs at least one bandwidth"));
    for edit in [
        (&|r: &mut SurfaceRequest| r.ridges[0] = 0.0) as &dyn Fn(&mut SurfaceRequest),
        &|r| r.width_multiples[0] = f64::INFINITY,
        &|r| r.bandwidth_multiples[0] = -1.0,
    ] {
        assert!(refusal(edit).contains("widths, ridges and bandwidths are positive and finite"));
    }
    for edit in [
        (&|r: &mut SurfaceRequest| r.support.region_quantile = 0.0) as &dyn Fn(&mut SurfaceRequest),
        &|r| r.support.region_quantile = 1.5,
        &|r| r.support.nearest_distance_multiple = f64::NAN,
        &|r| r.support.local_error_max = 0.0,
        &|r| r.support.local_points = 0,
    ] {
        assert!(refusal(edit)
            .contains("the support rule's quantile is in (0, 1] and its limits are positive"));
    }
    assert_eq!(ErrorSummary::of(&[]), None);
}

#[test]
fn a_bank_with_too_few_scrambles_or_points_has_no_tuned_surface() {
    // One training scramble: leave-one-scramble-out has nothing to train on.
    let one = build(&design(8, 1), None, None);
    let (report, surfaces) = fit_surfaces(&one, &surface_request(), Some(1)).unwrap();
    assert!(surfaces.is_none());
    for fit in std::iter::once(&report.primary).chain(&report.comparators) {
        assert_eq!(fit.chosen, None);
        assert_eq!(
            fit.failure.as_deref(),
            Some("no tuning candidate could be scored")
        );
        assert!(!fit.tuning.is_empty());
        for row in &fit.tuning {
            assert_eq!(row.rmse, None);
            assert_eq!(
                row.failure.as_deref(),
                Some("leave-one-scramble-out needs two training scrambles")
            );
        }
        assert_eq!(fit.subjects_with_surface, 0);
    }
    let error = tuned_surfaces(
        &one,
        SurfaceKind::SharedRadial,
        &surface_request(),
        None,
        Some(1),
    )
    .map(|_| ())
    .expect_err("a refusal")
    .to_string();
    assert!(
        error.contains(
            "no tuning candidate of the surface could be scored: 8 subjects have every training \
             row usable"
        ) && error.contains("leave-one-scramble-out needs two training scrambles"),
        "{error}"
    );
    // Two scrambles of three points: seven training points fit the six-term trend, the four a
    // fold leaves do not.
    let few = build(&design(3, 2), None, None);
    let (report, surfaces) = fit_surfaces(&few, &surface_request(), Some(1)).unwrap();
    assert!(surfaces.is_none());
    for row in &report.primary.tuning {
        assert_eq!(
            row.failure.as_deref(),
            Some(
                "validation error: a radial surface over 2 axes needs at least 6 training \
                 points, not 4"
            )
        );
    }
    assert_eq!(report.comparators[0].kind, SurfaceKind::LocalQuadratic);
    for row in &report.comparators[0].tuning {
        assert_eq!(
            row.failure.as_deref(),
            Some(
                "validation error: a local quadratic over 2 axes needs at least 6 training points"
            )
        );
    }
    // A scaling with a zero pivot whitens nothing.
    let mut singular = few.clone();
    singular.scaling[1][1] = 0.0;
    let error = Geometry::of(&singular)
        .map(|_| ())
        .expect_err("a refusal")
        .to_string();
    assert!(error.contains("the bank's scaling is singular"), "{error}");
}

#[test]
fn a_subject_with_too_few_usable_rows_has_no_surface_and_is_never_in_support() {
    let mut bank = build(&design(16, 3), None, None);
    // Subject 7 fails at every training point but four; subject 6 at one diagnostic point.
    let training: Vec<usize> = bank
        .points
        .iter()
        .filter(|p| p.role != PointRole::Diagnostic)
        .map(|p| p.design_id)
        .collect();
    let diagnostic = bank
        .points
        .iter()
        .find(|p| p.role == PointRole::Diagnostic)
        .unwrap()
        .design_id;
    for &id in &training[4..] {
        fail(&mut bank, id, 7);
    }
    fail(&mut bank, diagnostic, 6);
    let bank = redigested(bank);
    let request = surface_request();
    let (report, surfaces) = fit_surfaces(&bank, &request, Some(1)).unwrap();
    let surfaces = surfaces.unwrap();
    assert!(!surfaces.is_empty());
    assert_eq!(surfaces.len(), 8);
    assert!(surfaces.has(6) && !surfaces.has(7));
    assert_eq!(report.primary.subjects_with_surface, 7);
    // Subject 7 alone lacks a training row; subject 6's rows are all there.
    assert_eq!(report.primary.subjects_fitted_alone, 1);
    let anchor: Vec<f64> = bank.axes.iter().map(|a| a.base).collect();
    assert_eq!(surfaces.value(7, &anchor), None);
    assert!(surfaces.jet(7, &anchor).is_none());
    assert!(surfaces.trend_hessian(7).is_none());
    let support = Support::of(&bank, &surfaces, &SupportRule::default()).unwrap();
    let record = support.certify(&surfaces, 7, &anchor);
    assert_eq!(record.verdict, SupportVerdict::RefitRequired);
    assert!(
        record
            .reasons
            .iter()
            .any(|r| r == "the subject has no surface"),
        "{:?}",
        record.reasons
    );
    assert_eq!(
        support.certify(&surfaces, 0, &anchor).verdict,
        SupportVerdict::Qualified
    );
    // The recycled objective and its continuation sum the subjects that have a surface.
    let base = base();
    let prepared = prepare(
        &bank,
        &base.fit.model,
        &base.population,
        &selection_request(plain_selection(), None),
        "select",
        ORDER,
        Some(1),
    )
    .unwrap();
    let structure = vec![1, 0, 0];
    let recycled = prepared.recycled(&structure);
    let x = [0.01];
    assert!(recycled.subject_term(&x, 7).is_none());
    assert_eq!(recycled.held_out(&x, 7), None);
    let all = recycled.evaluate_unchecked(&x);
    let terms: Vec<_> = (0..7)
        .map(|i| recycled.subject_term(&x, i).unwrap())
        .collect();
    let value: f64 = terms.iter().map(|t| t.value).sum();
    assert!((all.value - value).abs() < 1e-9 * value.abs().max(1.0));
    let others = prepared.recycled(&structure).over((0..7).collect());
    assert_eq!(all, others.evaluate_unchecked(&x));
    assert_eq!(
        recycled.continuation_hessian(),
        others.continuation_hessian()
    );
    // Checked, the same point is outside support for that one subject.
    let exit = recycled.evaluate(&x).unwrap_err();
    assert_eq!((exit.first_subject, exit.refit_required), (7, 1));
}

fn fail(bank: &mut SurfaceBank, id: usize, subject: usize) {
    let point = &mut bank.points[id];
    point.nll[subject] = None;
    point.population_objective = None;
    point.failures.push(RowFailure {
        subject,
        reason: "declared failed".into(),
    });
}

// ---------------------------------------------------------------------------------------------
// The selection on the quadratic bank
// ---------------------------------------------------------------------------------------------

fn selection_request(
    selection: serde_json::Value,
    augmentation_loop: Option<serde_json::Value>,
) -> PostreRequest {
    let mut value = json!({
        "schema_version": "mantra.postre-request/v1alpha1",
        "bank": {"axes": ["CL", "V"],
                 "design": {"kind": "sobol_covariance", "points_per_scramble": 32, "scrambles": 3,
                            "diagnostic_scrambles": 1, "inflation": 4.0},
                 "seed": 318},
        "surface": {"support": {"local_error_max": 1.0, "nearest_distance_multiple": 4.0}},
        "candidates": {"groups": [
            {"individual_parameter": "CL_i", "covariate": "WT", "entry": "multiplicative",
             "chart": {"kind": "log"}, "forms": [{"kind": "linear", "reference": 70.0}]},
            {"individual_parameter": "CL_i", "covariate": "AGE", "entry": "multiplicative",
             "chart": {"kind": "log"}, "forms": [{"kind": "linear"}]},
            {"individual_parameter": "V_i", "covariate": "WT", "entry": "multiplicative",
             "chart": {"kind": "log"}, "forms": [{"kind": "linear", "reference": 70.0}]}
        ]},
        "reference": {"arm": {"kind": "gaussian_map", "scale": 0.5, "starts": 1}, "seed": 5,
                      "draws": 60},
        "selection": selection
    });
    if let Some(rule) = augmentation_loop {
        value["augmentation_loop"] = rule;
    }
    serde_json::from_value(value).unwrap()
}

fn plain_selection() -> serde_json::Value {
    json!({"loss_tolerance": 2.0, "probability": 0.8, "folds": 4, "fold_seed": 9,
           "cv_tolerance": 1.0, "fold_prior_scale": 0.5})
}

fn bank() -> &'static SurfaceBank {
    static BANK: OnceLock<SurfaceBank> = OnceLock::new();
    BANK.get_or_init(|| signal(&two_axis_bank()))
}

fn prepared() -> &'static Prepared {
    static PREPARED: OnceLock<Prepared> = OnceLock::new();
    PREPARED.get_or_init(|| {
        let base = base();
        prepare(
            bank(),
            &base.fit.model,
            &base.population,
            &selection_request(plain_selection(), None),
            "select",
            ORDER,
            Some(1),
        )
        .unwrap()
    })
}

#[test]
fn a_selection_request_out_of_range_is_refused_by_name() {
    let refusal = |extra: serde_json::Value| {
        let mut value = plain_selection();
        for (key, v) in extra.as_object().unwrap() {
            value[key] = v.clone();
        }
        serde_json::from_value::<SelectionRequest>(value)
            .unwrap()
            .validate()
            .unwrap_err()
            .to_string()
    };
    assert!(refusal(json!({"curvature_floor": 1.0}))
        .contains("the curvature floor is a fraction in (0, 1)"));
    assert!(refusal(json!({"loss_tolerance": 0.0}))
        .contains("the loss tolerance is a positive number of nats"));
    assert!(
        refusal(json!({"tolerance_rule": {"kind": "chi_square_scaled", "quantile": 1.0}}))
            .contains("a chi-square-scaled tolerance's quantile is in (0, 1)")
    );
    assert!(refusal(json!({"probability": 0.0})).contains("the probability is in (0, 1]"));
    for extra in [
        json!({"folds": 1}),
        json!({"beam_width": 0}),
        json!({"exhaustive_limit": 0}),
    ] {
        assert!(refusal(extra).contains("at least two folds, a beam of one"));
    }
    for extra in [
        json!({"cv_tolerance": -1.0}),
        json!({"fold_prior_scale": 0.0}),
    ] {
        assert!(refusal(extra).contains("the held-out tolerance is nonnegative"));
    }
    // The chi-square-scaled tolerance adds half the quantile of the dropped coefficients' law:
    // 3.841458820694124 at 0.95 on one degree of freedom, 5.991464547107979 on two.
    let rule = ToleranceRule::ChiSquareScaled { quantile: 0.95 };
    assert_eq!(rule.tolerance(2.0, 0).unwrap(), 2.0);
    assert!((rule.tolerance(2.0, 1).unwrap() - (2.0 + 0.5 * 3.841_458_820_694_124)).abs() < 1e-8);
    assert!((rule.tolerance(2.0, 2).unwrap() - (2.0 + 0.5 * 5.991_464_547_107_979)).abs() < 1e-8);
    assert_eq!(ToleranceRule::Absolute.tolerance(2.0, 3).unwrap(), 2.0);
}

#[test]
fn a_selection_without_its_sections_or_a_checked_bank_is_refused_by_name() {
    let base = base();
    let complete = selection_request(plain_selection(), None);
    let run = |bank: &SurfaceBank, request: &PostreRequest| {
        run_selection(
            bank,
            &base.fit.model,
            &base.population,
            request,
            ORDER,
            Some(1),
        )
        .map(|_| ())
        .expect_err("a refusal")
        .to_string()
    };
    let first_half = |request: &PostreRequest| {
        reference_on(
            bank(),
            &base.fit.model,
            &base.population,
            request,
            ORDER,
            Some(1),
        )
        .map(|_| ())
        .expect_err("a refusal")
        .to_string()
    };
    let needs =
        |section: &str| format!("`mantra postre select` needs the request's `{section}` section");
    let mut request = complete.clone();
    request.selection = None;
    assert!(run(bank(), &request).contains(&needs("selection")));
    request.reference = None;
    assert!(run(bank(), &request).contains(&needs("reference")));
    assert!(first_half(&request).contains(&needs("reference")));
    request.candidates = None;
    assert!(run(bank(), &request).contains(&needs("candidates")));
    assert!(first_half(&request).contains(&needs("candidates")));
    let mut undigested = bank().clone();
    undigested.digest = None;
    assert!(run(&undigested, &complete).contains("the bank has no digest"));
    let mut edited = bank().clone();
    edited.points[3].nll[2] = Some(1.0);
    assert!(run(&edited, &complete).contains("the bank's digest does not match its content"));
    let mut off_axis = complete.clone();
    off_axis.candidates.as_mut().unwrap().groups.truncate(1);
    off_axis.candidates.as_mut().unwrap().groups[0].individual_parameter = "Ka_i".into();
    for error in [run(bank(), &off_axis), first_half(&off_axis)] {
        assert!(
            error.contains("no candidate group joined the dictionary")
                && error.contains("parameter_not_a_bank_axis"),
            "{error}"
        );
    }
}

#[test]
fn a_declared_effect_tolerance_and_correlation_are_read_by_the_selection() {
    let base = base();
    let mut selection = plain_selection();
    selection["effect_tolerance"] = json!([1e-9, 1e-9]);
    selection["equivalence_correlation"] = json!(0.0);
    selection["exhaustive_limit"] = json!(1);
    selection["beam_width"] = json!(1);
    selection["tolerance_rule"] = json!({"kind": "chi_square_scaled", "quantile": 0.95});
    let request = selection_request(selection, None);
    let report = run_selection(
        bank(),
        &base.fit.model,
        &base.population,
        &request,
        ORDER,
        Some(1),
    )
    .unwrap();
    let selection = &report.selection;
    // A form with no declared reference takes it from every subject's values: named as leakage.
    assert_eq!(
        selection.fold_leakage,
        vec!["CL_i~AGE: a reference or knots taken from every subject's values".to_string()]
    );
    // At a correlation of zero every pair of groups on one axis is a near-equivalence set: the
    // two on `CL`, never the one on `V`.
    assert_eq!(
        selection.near_equivalence_sets,
        vec![vec!["CL_i~WT".to_string(), "CL_i~AGE".to_string()]]
    );
    // Past the exhaustive limit the search is a beam; its records are each structure once, in
    // structure order, the full and the base among them.
    let visited: Vec<&Vec<usize>> = selection.structures.iter().map(|r| &r.structure).collect();
    assert!(visited.windows(2).all(|w| w[0] < w[1]), "{visited:?}");
    assert!(visited.len() <= 8);
    let full = &selection.structures[selection.full_reference];
    assert_eq!(full.structure, vec![1, 1, 1]);
    let base_record = selection
        .structures
        .iter()
        .find(|r| r.structure == [0, 0, 0])
        .expect("the base structure");
    // The tolerance grows with what a structure drops: none for the full one, three for the base.
    assert_eq!(full.loss_tolerance, 2.0);
    assert!(
        (base_record.loss_tolerance - (2.0 + 0.5 * 7.814_727_903_251_179)).abs() < 1e-8,
        "{}",
        base_record.loss_tolerance
    );
    // The base structure moves a subject's `CL` by the weight effect it drops, far beyond 1e-9.
    assert!(!base_record.adequate);
    assert!(
        base_record
            .inadequate_because
            .iter()
            .any(|why| why.starts_with("axis 0: a subject's location moves")
                && why.ends_with("beyond 0.000000001")),
        "{:?}",
        base_record.inadequate_because
    );
    let largest = (0..8)
        .map(|i| (BETA_WT * mantra_types::math::ln(covariates(i).0 / 70.0)).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        (base_record.effect_change[0] - largest).abs() < 0.05,
        "{:?} against {largest}",
        base_record.effect_change
    );
    assert!(full.effect_change.iter().all(|c| *c < 1e-9));
}

#[test]
fn a_reference_with_nothing_to_fit_or_no_unit_is_refused() {
    let prepared = prepared();
    let dictionary = &prepared.dictionary;
    let surfaces = prepared.surfaces.as_ref().unwrap();
    let support = prepared.support.as_ref().unwrap();
    let none = vec![0, 0, 0];
    let empty = Recycled::new(
        dictionary,
        surfaces,
        support,
        &prepared.anchor,
        &none,
        ORDER,
    );
    let request: ReferenceRequest = serde_json::from_value(json!({
        "arm": {"kind": "gaussian_map", "scale": 0.5}, "seed": 5
    }))
    .unwrap();
    assert_eq!(request.draws, 400);
    assert!(matches!(
        request.arm,
        ReferenceArm::GaussianMap {
            starts: 4,
            max_iterations: 200,
            ..
        }
    ));
    let error = fit_reference(&empty, Vec::new(), &request, Some(1))
        .map(|_| ())
        .expect_err("a refusal")
        .to_string();
    assert!(
        error.contains("the dictionary has no coefficient to fit"),
        "{error}"
    );
    // Arm H's undeclared settings.
    let horseshoe: ReferenceArm = serde_json::from_value(json!({
        "kind": "horseshoe", "global_scale": 0.1, "slab_scale": 1.0
    }))
    .unwrap();
    match horseshoe {
        ReferenceArm::Horseshoe {
            chains,
            warmup,
            samples_per_chain,
            nuts,
            support,
            ..
        } => {
            assert_eq!((chains, warmup, samples_per_chain), (4, 1000, 1000));
            assert_eq!(nuts.target_acceptance, 0.99);
            assert_eq!(support, SupportCertification::Draws);
        }
        other => panic!("{other:?}"),
    }
    // A prior per column standard deviation: the sample standard deviation of the column, and no
    // unit where the column has no spread.
    let full = dictionary.full();
    let columns = dictionary.columns(&full);
    assert_eq!(
        CoefficientScale::PerUnit
            .units_of(dictionary, &columns)
            .unwrap(),
        vec![1.0; 3]
    );
    let units = CoefficientScale::PerColumnSd
        .units_of(dictionary, &columns)
        .unwrap();
    let x: Vec<f64> = dictionary.groups[0].forms[0]
        .columns
        .iter()
        .map(|c| c[0])
        .collect();
    let mean = x.iter().sum::<f64>() / 8.0;
    let sd = (x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / 7.0).sqrt();
    assert!((units[0] - sd).abs() < 1e-12, "{} against {sd}", units[0]);
    assert_eq!(units[0], units[2]);
    let mut flat = dictionary.clone();
    for subject in &mut flat.groups[1].forms[0].columns {
        subject[0] = 0.25;
    }
    let error = CoefficientScale::PerColumnSd
        .units_of(&flat, &columns)
        .map(|_| ())
        .expect_err("a refusal")
        .to_string();
    assert!(
        error.contains("CL_i~AGE: the column") && error.contains("has no spread over the subjects"),
        "{error}"
    );
}

#[test]
fn arm_h_is_refused_on_draws_where_the_continuation_is_not_convex() {
    // Every subject term concave in `CL`: the surfaces' quadratic continuation is unbounded
    // below, so chains certified on their draws alone would leave for infinity.
    let mut concave = two_axis_bank();
    let anchor: Vec<f64> = concave.axes.iter().map(|a| a.base).collect();
    for point in &mut concave.points {
        point.failures.clear();
        point.stopped_short.clear();
        let z = point.coordinates.clone();
        for value in &mut point.nll {
            *value = Some(-200.0 * (z[0] - anchor[0]).powi(2) + 20.0 * (z[1] - anchor[1]).powi(2));
        }
    }
    let concave = redigested(concave);
    let base = base();
    let mut request = selection_request(plain_selection(), None);
    request.reference = Some(
        serde_json::from_value(json!({
            "arm": {"kind": "horseshoe", "global_scale": 0.1, "slab_scale": 1.0,
                    "chains": 1, "warmup": 5, "samples_per_chain": 5},
            "seed": 5, "draws": 5
        }))
        .unwrap(),
    );
    let error = reference_on(
        &concave,
        &base.fit.model,
        &base.population,
        &request,
        ORDER,
        Some(1),
    )
    .map(|_| ())
    .expect_err("a refusal")
    .to_string();
    assert!(
        error.contains(
            "the surfaces' continuation outside support is not convex in the coefficients"
        ) && error.contains("declare `support: trajectory`"),
        "{error}"
    );
}

#[test]
fn an_augmentation_loop_with_nowhere_to_go_adds_nothing() {
    let rule =
        |value: serde_json::Value| serde_json::from_value::<AugmentationLoop>(value).unwrap();
    for bad in [
        json!({"max_rounds": 2, "points_per_round": 0, "margin": 0.25}),
        json!({"max_rounds": 2, "points_per_round": 8, "margin": -0.5}),
    ] {
        let error = rule(bad).validate().unwrap_err().to_string();
        assert!(
            error.contains("an augmentation loop adds at least one point a round"),
            "{error}"
        );
    }
    let base = base();
    let policy = RuntimePolicy::default();
    let inputs = BankInputs {
        package: &base.package,
        fit: (&base.fit).into(),
        population: &base.population,
        policy: &policy,
        parent: None,
    };
    // No loop declared: the selection on the bank as it is.
    let plain = selection_request(plain_selection(), None);
    let direct = run_selection(
        bank(),
        &base.fit.model,
        &base.population,
        &plain,
        ORDER,
        Some(1),
    )
    .unwrap();
    let (report, same) =
        select_with_augmentation(&inputs, bank().clone(), &plain, ORDER, Some(1)).unwrap();
    assert_eq!(
        serde_json::to_string(&report).unwrap(),
        serde_json::to_string(&direct).unwrap()
    );
    assert_eq!(same.digest, bank().digest);
    // A loop of no rounds: the reference is fitted once and the selection reads it.
    assert!(direct.reference.support_exits > 0);
    let looped = selection_request(
        plain_selection(),
        Some(json!({"max_rounds": 0, "points_per_round": 8, "margin": 0.25})),
    );
    let (report, same) =
        select_with_augmentation(&inputs, bank().clone(), &looped, ORDER, Some(1)).unwrap();
    assert!(report.augmentation.is_empty());
    assert_eq!(same.digest, bank().digest);
    assert_eq!(report.selection, direct.selection);

    // A reference whose draws are not of this dictionary places no point.
    let rule = rule(json!({"max_rounds": 3, "points_per_round": 8, "margin": 0.25}));
    let mut reference = direct.reference.clone();
    reference.draws = vec![vec![0.0; 7]];
    reference.draws_outside.clear();
    let points = augmentation_points(bank(), &direct.dictionary, &reference, &rule, 1).unwrap();
    assert!(points.is_empty());
    // Refused trials past one side of the bank only: the round is the strip beyond that side,
    // one training width deep.
    let mut dictionary = direct.dictionary.clone();
    for subject in &mut dictionary.groups[0].forms[0].columns {
        subject[0] = 1.0;
    }
    reference.draws.clear();
    reference.exit_coefficients = vec![vec![40.0, 0.0, 0.0]];
    let points = augmentation_points(bank(), &dictionary, &reference, &rule, 1).unwrap();
    assert_eq!(points.len(), 8);
    let coordinates = |a: usize| {
        bank()
            .points
            .iter()
            .filter(|p| p.role != PointRole::Diagnostic)
            .map(move |p| p.coordinates[a])
    };
    let hi = coordinates(0).fold(f64::NEG_INFINITY, f64::max);
    let lo = coordinates(0).fold(f64::INFINITY, f64::min);
    let width = (hi - lo).max(bank().scaling[0][0]);
    for point in &points {
        assert!(
            point[0] >= hi && point[0] <= hi + width,
            "{} past {hi}",
            point[0]
        );
    }
    // The same key gives the same round.
    assert_eq!(
        points,
        augmentation_points(bank(), &dictionary, &reference, &rule, 1).unwrap()
    );
    assert_ne!(
        points,
        augmentation_points(bank(), &dictionary, &reference, &rule, 2).unwrap()
    );
}

#[test]
fn a_full_model_request_out_of_range_and_the_exact_methods_names() {
    let refusal = |value: serde_json::Value| {
        serde_json::from_value::<FullModelRequest>(value)
            .unwrap()
            .validate()
            .unwrap_err()
            .to_string()
    };
    let defaults: FullModelRequest = serde_json::from_value(json!({})).unwrap();
    defaults.validate().unwrap();
    assert_eq!(
        (defaults.level, defaults.contrast_quantiles.clone()),
        (0.95, vec![0.05, 0.95])
    );
    assert!(refusal(json!({"level": 1.0})).contains("a level lies in (0, 1), not 1"));
    assert!(refusal(json!({"contrast_quantiles": [0.5, 1.5]}))
        .contains("a contrast quantile lies in [0, 1]"));
    assert!(
        refusal(json!({"clinical_relevance": {"lower": 1.25, "upper": 0.8}}))
            .contains("a clinical relevance band has 0 < lower < upper, not [1.25, 0.8]")
    );
    assert!(refusal(json!({"max_iterations": 0}))
        .contains("the full model's fit needs at least one iteration"));
    assert_eq!(LassoWeights::GroupSize.method(), "draw LASSO");
    assert_eq!(LassoWeights::GroupSize.method_on(true), "exact LASSO");
    assert_eq!(LassoWeights::Adaptive.method_on(true), "exact ALASSO");
    assert_eq!(
        LassoWeights::AdaptiveAdjusted.method_on(true),
        "exact AALASSO"
    );
    assert_eq!(LassoWeights::AdaptiveAdjusted.method(), "draw AALASSO");
}

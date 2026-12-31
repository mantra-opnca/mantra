//! The bank methods' refusals and failure paths (issue #318, `docs/postre.md` section 7), on the
//! bank whose subject terms are exact quadratics carrying `CL` by weight: what a LASSO request
//! and a bank must be before anything is fitted, a structure with nothing to fit, an anchor
//! outside support, a forced group in the LASSO, a search that needs individual parameters, and
//! the recycled objective's shared axes and continuation against their closed forms.

mod support;

use std::sync::OnceLock;

use mantra_model::RuntimePolicy;
use mantra_postre::individual::{build_individual_bank, IndividualBank};
use mantra_postre::methods::{
    fit_structure, fit_structure_traced, lasso, prepare, prepare_individual, stepwise,
    LassoRequest, Prepared, StructureFitter,
};
use mantra_postre::objective::{admissible, BankObjective, Recycled};
use mantra_postre::request::PostreRequest;
use mantra_postre::{BankInputs, SurfaceBank};
use serde_json::json;
use support::{base, covariates, signal, two_axis_bank, BETA_WT};

const ORDER: mantra_types::ReductionOrder = mantra_types::ReductionOrder::OrderedLeftFold;

fn request_with(candidates: serde_json::Value) -> PostreRequest {
    serde_json::from_value(json!({
        "schema_version": "mantra.postre-request/v1alpha1",
        "bank": {"axes": ["CL", "V"], "design": {"kind": "sobol_box", "points_per_scramble": 1,
                 "scrambles": 1, "diagnostic_scrambles": 0, "lower": [0, 0], "upper": [1, 1]},
                 "seed": 1},
        "surface": {"support": {"local_error_max": 1.0, "nearest_distance_multiple": 4.0}},
        "candidates": candidates,
        "stepwise": {},
        "lasso": {"fold_seed": 3, "lambdas": 6, "folds": 4}
    }))
    .unwrap()
}

fn groups() -> serde_json::Value {
    json!([
        {"individual_parameter": "CL_i", "covariate": "WT", "entry": "multiplicative",
         "chart": {"kind": "log"}, "forms": [{"kind": "linear", "reference": 70.0}]},
        {"individual_parameter": "CL_i", "covariate": "AGE", "entry": "multiplicative",
         "chart": {"kind": "log"}, "forms": [{"kind": "linear", "reference": 40.0}]},
        {"individual_parameter": "V_i", "covariate": "WT", "entry": "multiplicative",
         "chart": {"kind": "log"}, "forms": [{"kind": "linear", "reference": 70.0}]}
    ])
}

fn request() -> PostreRequest {
    request_with(json!({"groups": groups()}))
}

fn bank() -> &'static SurfaceBank {
    static BANK: OnceLock<SurfaceBank> = OnceLock::new();
    BANK.get_or_init(|| signal(&two_axis_bank()))
}

fn prepare_under(request: &PostreRequest) -> Prepared {
    let base = base();
    prepare(
        bank(),
        &base.fit.model,
        &base.population,
        request,
        "lasso",
        ORDER,
        Some(1),
    )
    .unwrap()
}

fn prepared() -> &'static Prepared {
    static PREPARED: OnceLock<Prepared> = OnceLock::new();
    PREPARED.get_or_init(|| prepare_under(&request()))
}

/// The weight column of `CL_i~WT` and each subject's shift of its `CL` optimum from the anchor.
fn weight_column() -> (Vec<f64>, Vec<f64>) {
    let dictionary = &prepared().dictionary;
    let g = dictionary
        .groups
        .iter()
        .position(|g| g.id == "CL_i~WT")
        .unwrap();
    let x: Vec<f64> = dictionary.groups[g].forms[0]
        .columns
        .iter()
        .map(|c| c[0])
        .collect();
    let r = (0..x.len())
        .map(|i| BETA_WT * mantra_types::math::ln(covariates(i).0 / 70.0))
        .collect();
    (x, r)
}

#[test]
fn a_lasso_request_out_of_range_is_refused_by_name() {
    let refusal = |extra: serde_json::Value| {
        let mut value = json!({"fold_seed": 3});
        for (key, v) in extra.as_object().unwrap() {
            value[key] = v.clone();
        }
        serde_json::from_value::<LassoRequest>(value)
            .unwrap()
            .validate()
            .unwrap_err()
            .to_string()
    };
    assert!(refusal(json!({"min_ratio": 1.0})).contains("min_ratio lies in (0, 1), not 1"));
    assert!(refusal(json!({"min_ratio": 0.0})).contains("min_ratio lies in (0, 1), not 0"));
    assert!(refusal(json!({"max_iterations": 0})).contains("needs at least one iteration"));
    for grid in [
        json!({"kind": "adaptive", "patience": 0}),
        json!({"kind": "adaptive", "min_eps": 0.0}),
        json!({"kind": "adaptive", "max_penalties": 29}),
    ] {
        let error = refusal(json!({"grid": grid}));
        assert!(
            error.contains("an adaptive LASSO grid needs a positive patience and min_eps"),
            "{error}"
        );
    }
    // The defaults (30 penalties, an adaptive budget of 40) are a valid request.
    serde_json::from_value::<LassoRequest>(json!({"fold_seed": 3, "grid": {"kind": "adaptive"}}))
        .unwrap()
        .validate()
        .unwrap();
}

#[test]
fn a_bank_no_method_can_read_is_refused_before_any_surface_is_fitted() {
    let base = base();
    let refusal = |bank: &SurfaceBank, request: &PostreRequest| {
        prepare(
            bank,
            &base.fit.model,
            &base.population,
            request,
            "lasso",
            ORDER,
            Some(1),
        )
        .map(|_| ())
        .expect_err("a refusal")
        .to_string()
    };
    let mut bare = request();
    bare.candidates = None;
    let error = refusal(bank(), &bare);
    assert!(
        error.contains("`mantra postre lasso` needs the request's `candidates` section"),
        "{error}"
    );
    let mut undigested = bank().clone();
    undigested.digest = None;
    assert!(refusal(&undigested, &request()).contains("the bank has no digest"));
    let mut edited = bank().clone();
    edited.points[5].nll[0] = Some(0.0);
    let error = refusal(&edited, &request());
    assert!(
        error.contains("the bank's digest does not match its content (`mantra postre check`)"),
        "{error}"
    );
    // A group on a parameter that is no axis of the bank joins no dictionary.
    let off_axis = request_with(json!({"groups": [
        {"individual_parameter": "Ka_i", "covariate": "WT", "entry": "multiplicative",
         "chart": {"kind": "log"}, "forms": [{"kind": "linear", "reference": 70.0}]}
    ]}));
    let error = refusal(bank(), &off_axis);
    assert!(
        error.contains("no candidate group joined the dictionary")
            && error.contains("parameter_not_a_bank_axis"),
        "{error}"
    );
}

fn draw_request(candidates: Option<serde_json::Value>) -> PostreRequest {
    let mut value = json!({
        "schema_version": "mantra.postre-request/v1alpha1",
        "bank": {"axes": ["CL", "V", "Ka"],
                 "design": {"kind": "importance_draws", "draws": 64},
                 "seed": 318}
    });
    if let Some(candidates) = candidates {
        value["candidates"] = candidates;
    }
    serde_json::from_value(value).unwrap()
}

fn draw_bank() -> &'static IndividualBank {
    static BANK: OnceLock<IndividualBank> = OnceLock::new();
    BANK.get_or_init(|| {
        let base = base();
        build_individual_bank(
            &BankInputs {
                package: &base.package,
                fit: (&base.fit).into(),
                population: &base.population,
                policy: &RuntimePolicy::default(),
                parent: None,
            },
            &draw_request(None),
        )
        .unwrap()
    })
}

#[test]
fn a_draw_bank_no_method_can_read_is_refused_by_name() {
    let base = base();
    let refusal = |bank: &IndividualBank, request: &PostreRequest| {
        prepare_individual(
            bank,
            &base.fit.model,
            &base.population,
            request,
            "stepwise",
            ORDER,
        )
        .map(|_| ())
        .expect_err("a refusal")
        .to_string()
    };
    let error = refusal(draw_bank(), &draw_request(None));
    assert!(
        error.contains("`mantra postre stepwise` needs the request's `candidates` section"),
        "{error}"
    );
    let with_wt = draw_request(Some(json!({"groups": groups()})));
    let mut edited = draw_bank().clone();
    edited.seed += 1;
    let error = refusal(&edited, &with_wt);
    assert!(
        error.contains("the draw bank's digest does not match its content"),
        "{error}"
    );
    let unknown = draw_request(Some(json!({"groups": [
        {"individual_parameter": "Q_i", "covariate": "WT", "entry": "multiplicative",
         "chart": {"kind": "log"}, "forms": [{"kind": "linear", "reference": 70.0}]}
    ]})));
    let error = refusal(draw_bank(), &unknown);
    assert!(
        error.contains("no candidate group joined the dictionary")
            && error.contains("the model has no individual parameter `Q_i`"),
        "{error}"
    );
    // The same bank and a group on one of its axes is read: every location and Omega's free
    // coordinates are free beside the coefficients, and the objective is the draws' own.
    let prepared = prepare_individual(
        draw_bank(),
        &base.fit.model,
        &base.population,
        &with_wt,
        "stepwise",
        ORDER,
    )
    .unwrap();
    assert_eq!(
        prepared.objective_name(),
        "ImportanceRecycledMarginalContinuous"
    );
    assert_eq!(prepared.shared.len(), prepared.axes.len());
    assert!(prepared.surfaces.is_none());
}

#[test]
fn a_structure_with_nothing_to_fit_is_its_value_at_the_anchor() {
    let prepared = prepared();
    let none = vec![0, 0, 0];
    let recycled = Recycled::new(
        &prepared.dictionary,
        prepared.surfaces.as_ref().unwrap(),
        prepared.support.as_ref().unwrap(),
        &prepared.anchor,
        &none,
        ORDER,
    );
    assert_eq!((recycled.dimension(), recycled.coefficients()), (0, 0));
    let fit = fit_structure(&recycled, &[], 10, None).unwrap();
    assert_eq!(fit.stop, "no coefficient");
    assert!(fit.coefficients.is_empty() && fit.shared.is_empty());
    assert!(fit.pareto.is_none());
    // Each subject's term at the anchor is `200 r_i^2 + i`.
    let (_, r) = weight_column();
    let expected: f64 = r
        .iter()
        .enumerate()
        .map(|(i, r)| 200.0 * r * r + i as f64)
        .sum();
    assert!(
        (fit.value - expected).abs() < 1e-6 * expected,
        "{} against {expected}",
        fit.value
    );
    // An anchor no surface covers: every subject is outside support, and no fit is returned.
    let far = vec![prepared.anchor[0] + 50.0, prepared.anchor[1] - 50.0];
    let outside = Recycled::new(
        &prepared.dictionary,
        prepared.surfaces.as_ref().unwrap(),
        prepared.support.as_ref().unwrap(),
        &far,
        &none,
        ORDER,
    );
    let exit = outside.support_at(&[]).unwrap();
    assert_eq!(exit.first_subject, 0);
    // Fifty chart units from every design point is past what more points nearby would mend.
    assert_eq!((exit.augmentation_required, exit.refit_required), (0, 8));
    let stall = fit_structure_traced(&outside, &[], 10, None).unwrap_err();
    assert_eq!(
        stall.why,
        format!(
            "the anchor leaves support ({} subject(s) need augmentation, {} a refit)",
            exit.augmentation_required, exit.refit_required
        )
    );
    assert!(stall.at.is_none() && stall.blocked.is_empty() && !stall.budget);
    // A marginal objective has no draws whose tails could have stalled a step.
    let dynamic: &dyn BankObjective = &outside;
    assert!(dynamic.stalled_tails(&[], &[]).is_empty());
    assert_eq!(dynamic.stationarity_tolerance(), 1e-6);
}

#[test]
fn a_shared_axis_moves_every_subject_and_the_continuation_is_the_quadratics_own() {
    let prepared = prepared();
    let (x, r) = weight_column();
    // `V` as a shared axis of the base structure: the one free coordinate.
    let none = vec![0, 0, 0];
    let shared = prepared.recycled(&none).with_shared(vec![1]);
    assert_eq!((shared.dimension(), shared.coefficients()), (1, 0));
    let v = prepared.anchor[1] + 0.05;
    assert_eq!(shared.shared_at(&[v]), vec![(1, v)]);
    assert_eq!(shared.origin(&[v]), vec![prepared.anchor[0], v]);
    let at = shared.evaluate(&[v]).unwrap();
    // Every subject's `V` optimum is the anchor: `sum_i 200 r_i^2 + 20 (0.05)^2 + i`.
    let expected: f64 = r
        .iter()
        .enumerate()
        .map(|(i, r)| 200.0 * r * r + 20.0 * 0.05 * 0.05 + i as f64)
        .sum();
    assert!((at.value - expected).abs() < 1e-6 * expected);
    assert!((at.gradient[0] - 8.0 * 40.0 * 0.05).abs() < 1e-4);
    assert!((at.hessian[0][0] - 8.0 * 40.0).abs() < 1e-3);
    // The quadratic continuation over `CL~WT` alone is `400 sum x^2`, and with `V~WT` beside it
    // the two axes do not mix.
    let wt = vec![1, 0, 0];
    let continuation = prepared.recycled(&wt).continuation_hessian();
    let sxx: f64 = x.iter().map(|v| v * v).sum();
    assert!(
        (continuation[0][0] - 400.0 * sxx).abs() < 1e-6 * 400.0 * sxx,
        "{continuation:?}"
    );
    let both = prepared.recycled(&[1, 0, 1]).continuation_hessian();
    assert!((both[1][1] - 40.0 * sxx).abs() < 1e-6 * 40.0 * sxx);
    assert!(both[0][1].abs() < 1e-6 * 40.0 * sxx);
}

#[test]
fn a_sample_based_search_is_refused_on_a_marginal_bank() {
    let prepared = prepared();
    let fitter: &dyn StructureFitter = prepared;
    assert_eq!(fitter.objective_name(), "SurfaceRecycledLaplaceContinuous");
    assert_eq!(fitter.dictionary().groups.len(), 3);
    let wt = vec![1, 0, 0];
    let fit = fitter.fit(&wt, None, 50).unwrap();
    let (x, r) = weight_column();
    let slope =
        x.iter().zip(&r).map(|(a, b)| a * b).sum::<f64>() / x.iter().map(|a| a * a).sum::<f64>();
    assert!((fit.coefficients[0] - slope).abs() < 1e-4);
    // Carried to a larger structure, the fit starts the new column at zero.
    let larger = vec![1, 1, 0];
    assert_eq!(
        prepared.start(&wt, Some(&fit), &larger),
        vec![fit.coefficients[0], 0.0]
    );
    let error = fitter
        .conditional_samples(
            &wt,
            &fit,
            4,
            mantra_screening::covariate_search::fitter::SampleKey {
                seed: 1,
                iteration: 0,
            },
        )
        .map(|_| ())
        .expect_err("a refusal");
    assert!(
        error.contains("a marginal bank's SurfaceRecycledLaplaceContinuous holds each subject's")
            && error.contains("the sample-based searches run on a draw bank"),
        "{error}"
    );
}

/// The quadratic bank with each subject's `CL` optimum moved off the weight line by `noise[i]`,
/// so a small penalty fits covariates to what no covariate explains.
const NOISE: [f64; 8] = [0.11, -0.07, 0.02, -0.12, 0.09, -0.01, 0.06, -0.08];

fn noisy_bank() -> &'static SurfaceBank {
    static BANK: OnceLock<SurfaceBank> = OnceLock::new();
    BANK.get_or_init(noisy)
}

fn noisy() -> SurfaceBank {
    let mut bank = two_axis_bank();
    let anchor: Vec<f64> = bank.axes.iter().map(|axis| axis.base).collect();
    for point in &mut bank.points {
        point.failures.clear();
        point.stopped_short.clear();
        let z = point.coordinates.clone();
        for (i, value) in point.nll.iter_mut().enumerate() {
            let m = anchor[0] + BETA_WT * mantra_types::math::ln(covariates(i).0 / 70.0) + NOISE[i];
            *value = Some(
                0.5 * (400.0 * (z[0] - m).powi(2) + 40.0 * (z[1] - anchor[1]).powi(2)) + i as f64,
            );
        }
    }
    bank.digest = Some(mantra_postre::bank_digest(&bank).unwrap());
    bank
}

#[test]
fn a_forced_group_is_unpenalized_at_every_penalty() {
    let forced = request_with(json!({"groups": groups(), "forced": ["CL_i~WT"]}));
    let base = base();
    let bank = noisy_bank();
    let prepared = prepare(
        bank,
        &base.fit.model,
        &base.population,
        &forced,
        "lasso",
        ORDER,
        Some(1),
    )
    .unwrap();
    let dictionary = &prepared.dictionary;
    assert!(admissible(dictionary, &vec![1, 0, 0]));
    assert!(!admissible(dictionary, &vec![0, 1, 1]));
    let report = lasso(bank, &prepared, forced.lasso.as_ref().unwrap(), Some(1)).unwrap();
    assert!(report.failure.is_none(), "{:?}", report.failure);
    assert_eq!(report.unpenalized, vec!["CL_i~WT".to_string()]);
    // At the largest penalty only the forced group is in, at its unpenalized least-squares fit:
    // the slope of each subject's `CL` optimum on the weight column.
    let first = report.path[0].point.as_ref().unwrap();
    assert_eq!(first.active_groups, vec!["CL_i~WT".to_string()]);
    assert_eq!(first.penalty, 0.0);
    let (x, r) = weight_column();
    let slope = x
        .iter()
        .zip(r.iter().zip(&NOISE))
        .map(|(a, (b, e))| a * (b + e))
        .sum::<f64>()
        / x.iter().map(|a| a * a).sum::<f64>();
    assert!(
        (first.coefficients[0] - slope).abs() < 1e-4,
        "{} against {slope}",
        first.coefficients[0]
    );
    // The path starts where the penalized groups' gradient at that fit is `lambda w_g`: the
    // larger of `|400 sum x_AGE (b x - m)| / unit` and the `V` group's, which is zero here.
    let age = dictionary
        .groups
        .iter()
        .position(|g| g.id == "CL_i~AGE")
        .unwrap();
    let gradient: f64 = dictionary.groups[age].forms[0]
        .columns
        .iter()
        .zip(x.iter().zip(r.iter().zip(&NOISE)))
        .map(|(c, (x, (r, e)))| 400.0 * c[0] * (slope * x - (r + e)))
        .sum();
    let lambda_max = gradient.abs() / report.units[1];
    assert!(
        (report.lambda_max - lambda_max).abs() < 1e-4 * lambda_max,
        "{} against {lambda_max}",
        report.lambda_max
    );
    for entry in &report.path {
        assert!(entry
            .point
            .as_ref()
            .unwrap()
            .active_groups
            .contains(&"CL_i~WT".to_string()));
    }
    assert!(report.selected_groups.contains(&"CL_i~WT".to_string()));
    // ALASSO weighs the penalized groups by its first LASSO's solution, `1 / |unit beta|` for a
    // one-column group and none where that solution left the group out; the forced group has
    // no weight to record.
    let mut adaptive = forced.lasso.clone().unwrap();
    adaptive.weights = mantra_postre::aalasso::LassoWeights::Adaptive;
    let alasso = lasso(bank, &prepared, &adaptive, Some(1)).unwrap();
    let record = alasso.aalasso.as_ref().expect("ALASSO records its weights");
    assert_eq!(record.method, "draw ALASSO");
    assert_eq!(
        record
            .groups
            .iter()
            .map(|g| g.group.as_str())
            .collect::<Vec<_>>(),
        ["CL_i~AGE", "V_i~WT"]
    );
    for (weight, k) in record.groups.iter().zip([1, 2]) {
        let strength = (alasso.units[k] * record.initial_coefficients[k]).abs();
        match weight.weight {
            Some(w) => assert!((w * strength - 1.0).abs() < 1e-12, "{w} at {strength}"),
            None => assert_eq!(strength, 0.0),
        }
        assert_eq!((weight.df, weight.wald), (1, None));
    }
    assert!(alasso.selected_groups.contains(&"CL_i~WT".to_string()));
    // Stepwise starts from the forced group and never tests its removal.
    let steps = stepwise(&prepared, forced.stepwise.as_ref().unwrap(), Some(1)).unwrap();
    assert!(steps.selected_groups.contains(&"CL_i~WT".to_string()));
    for step in &steps.steps {
        assert!(step
            .candidates
            .iter()
            .all(|c| !c.change.contains("CL_i~WT")));
    }
}

#[test]
fn a_method_whose_base_structure_has_no_fit_reports_the_failure_and_selects_nothing() {
    let mut prepared = prepare_under(&request());
    prepared.anchor = vec![prepared.anchor[0] + 50.0, prepared.anchor[1]];
    let request = request();
    let report = stepwise(&prepared, request.stepwise.as_ref().unwrap(), Some(1)).unwrap();
    let failure = report.failure.as_deref().expect("a failure");
    assert_eq!(
        failure,
        "the starting structure has no fit: the anchor leaves support (0 subject(s) need \
         augmentation, 8 a refit)"
    );
    assert_eq!(report.selected, None);
    assert_eq!(report.selected_structure, None);
    assert!(report.selected_groups.is_empty());
    assert!(report.fit.is_none());
    assert!(report.failed_fits >= 1);
    let error = lasso(bank(), &prepared, request.lasso.as_ref().unwrap(), Some(1))
        .map(|_| ())
        .expect_err("a refusal")
        .to_string();
    assert!(
        error.contains("the forced groups have no fit: the start leaves support"),
        "{error}"
    );
}

#[test]
fn an_adaptive_grid_leaves_the_coarse_grid_once_the_score_rises() {
    let bank = noisy_bank();
    let base = base();
    let prepared = prepare(
        bank,
        &base.fit.model,
        &base.population,
        &request(),
        "lasso",
        ORDER,
        Some(1),
    )
    .unwrap();
    let adaptive: LassoRequest = serde_json::from_value(json!({
        "fold_seed": 3, "lambdas": 8, "folds": 4, "rule": "min",
        "grid": {"kind": "adaptive", "patience": 1, "min_eps": 0.4, "max_penalties": 12}
    }))
    .unwrap();
    let report = lasso(bank, &prepared, &adaptive, Some(1)).unwrap();
    assert!(report.failure.is_none(), "{:?}", report.failure);
    let record = report.grid.as_ref().unwrap();
    // With a patience of one the walk down the coarse grid ends at the first rise, short of its
    // eight penalties, and the small-penalty end is never solved.
    assert_eq!(record.coarse_stop, "score_rose");
    assert!(record.coarse < 8, "{record:?}");
    let ratio = mantra_types::math::powf(1e-3, 1.0 / 7.0);
    let coarse: Vec<f64> = (0..record.coarse)
        .map(|k| report.lambda_max * mantra_types::math::powf(ratio, k as f64))
        .collect();
    let score = |lambda: f64| {
        report
            .path
            .iter()
            .find(|e| (e.lambda / lambda - 1.0).abs() < 1e-9)
            .and_then(|e| e.held_out_score)
            .unwrap_or_else(|| panic!("no score at {lambda}"))
    };
    let walked: Vec<f64> = coarse.iter().map(|l| score(*l)).collect();
    let last = walked.len() - 1;
    assert!(walked[..last].windows(2).all(|w| w[1] < w[0]), "{walked:?}");
    assert!(walked[last] >= walked[last - 1], "{walked:?}");
    let smallest = report
        .path
        .iter()
        .map(|e| e.lambda)
        .fold(f64::INFINITY, f64::min);
    assert!(smallest >= coarse[last] * (1.0 - 1e-9));
    // One refinement cycle at half the coarse spacing either side of the best coarse penalty,
    // then the spacing halves below the declared minimum.
    assert_eq!(record.stop, "eps_below_minimum");
    assert_eq!(record.cycles.len(), 1);
    let cycle = &record.cycles[0];
    let eps = -0.5 * mantra_types::math::ln(1e-3) / 7.0;
    assert!((cycle.eps - eps).abs() < 1e-12);
    let best = coarse[last - 1];
    let expected = [
        best * mantra_types::math::exp(eps),
        best * mantra_types::math::exp(-eps),
    ];
    assert_eq!(cycle.added.len(), 2);
    for (added, expected) in cycle.added.iter().zip(expected) {
        assert!((added / expected - 1.0).abs() < 1e-12);
    }
    assert_eq!(report.lambda_min, cycle.best);
    assert_eq!(report.path.len(), record.coarse + 2);
}

/// A value on an axis of a bank written before its axes carried their parameters' domains is
/// given on the chart alone, and says why there is no natural one.
#[test]
fn an_axis_without_its_domain_gives_no_natural_value() {
    let mut axes = bank().axes.clone();
    let known = mantra_postre::methods::shared_values(&axes, &[0], &[0.5]);
    assert!(known[0].natural_unavailable.is_none());
    (axes[0].target, axes[0].law) = (None, None);
    let lost = mantra_postre::methods::shared_values(&axes, &[0], &[0.5]);
    let why = lost[0].natural_unavailable.as_deref().unwrap();
    assert!(why.contains("build it again"), "{why}");
    assert_ne!(
        serde_json::to_value(&known[0]).unwrap(),
        serde_json::to_value(&lost[0]).unwrap()
    );
}

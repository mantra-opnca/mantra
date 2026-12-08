//! Classical selection methods on the bank (issue #318, `docs/postre.md` section 7), on the bank
//! whose subject terms are exact quadratics carrying one covariate map (`CL` by weight):
//! recycled stepwise selection and the recycled group LASSO keep that group, their fits are what
//! closed forms and optimality conditions say they are, and their reports are the same at one
//! and eight threads.

mod support;

use mantra_postre::methods::{lasso, prepare, stepwise, Prepared};
use mantra_postre::objective::Recycled;
use mantra_postre::request::PostreRequest;
use serde_json::json;
use support::{base, signal, two_axis_bank};

fn request() -> PostreRequest {
    serde_json::from_value(json!({
        "schema_version": "mantra.postre-request/v1alpha1",
        "bank": {"axes": ["CL", "V"], "design": {"kind": "sobol_box", "points_per_scramble": 1,
                 "scrambles": 1, "diagnostic_scrambles": 0, "lower": [0, 0], "upper": [1, 1]},
                 "seed": 1},
        "surface": {"support": {"local_error_max": 1.0, "nearest_distance_multiple": 4.0}},
        "candidates": {"groups": [
            {"individual_parameter": "CL_i", "covariate": "WT", "entry": "multiplicative",
             "chart": {"kind": "log"}, "forms": [{"kind": "linear", "reference": 70.0}]},
            {"individual_parameter": "CL_i", "covariate": "AGE", "entry": "multiplicative",
             "chart": {"kind": "log"}, "forms": [{"kind": "linear", "reference": 40.0}]},
            {"individual_parameter": "V_i", "covariate": "WT", "entry": "multiplicative",
             "chart": {"kind": "log"}, "forms": [{"kind": "linear", "reference": 70.0}]}
        ]},
        "stepwise": {},
        "lasso": {"fold_seed": 3, "lambdas": 12, "folds": 4}
    }))
    .unwrap()
}

fn prepare_on(threads: Option<usize>) -> (mantra_postre::SurfaceBank, Prepared) {
    let bank = signal(&two_axis_bank());
    let base = base();
    let prepared = prepare(
        &bank,
        &base.fit.model,
        &base.population,
        &request(),
        "stepwise",
        mantra_types::ReductionOrder::OrderedLeftFold,
        threads,
    )
    .unwrap();
    (bank, prepared)
}

#[test]
fn recycled_stepwise_keeps_the_declared_group_at_its_closed_form_fit() {
    let (_, prepared) = prepare_on(Some(1));
    let request = request();
    let report = stepwise(&prepared, request.stepwise.as_ref().unwrap(), Some(1)).unwrap();
    assert_eq!(
        report.selected_groups,
        vec!["CL_i~WT".to_string()],
        "{report:#?}"
    );
    assert_eq!(report.failed_fits, 0);
    let first = &report.steps[0];
    assert_eq!(first.phase, "forward");
    assert_eq!(first.chosen.as_deref(), Some("CL_i~WT:linear"));
    // Every subject term is `h/2 (z - m_i)^2` on the CL axis: the fit of `CL~WT` alone is the
    // least-squares slope of `m_i - anchor` on the column, and the decrease it buys is
    // `h (sum x r)^2 / sum x^2`, both in closed form.
    let dictionary = &prepared.dictionary;
    let wt = dictionary
        .groups
        .iter()
        .position(|g| g.id == "CL_i~WT")
        .unwrap();
    let x: Vec<f64> = dictionary.groups[wt].forms[0]
        .columns
        .iter()
        .map(|c| c[0])
        .collect();
    // `m_i - anchor` on the CL axis.
    let r: Vec<f64> = (0..x.len())
        .map(|i| support::BETA_WT * mantra_types::math::ln(support::covariates(i).0 / 70.0))
        .collect();
    let sxx: f64 = x.iter().map(|v| v * v).sum();
    let sxr: f64 = x.iter().zip(&r).map(|(a, b)| a * b).sum();
    let slope = sxr / sxx;
    let fit = report.fit.as_ref().unwrap();
    assert!(
        (fit.coefficients[0] - slope).abs() < 1e-4 * slope.abs().max(1.0),
        "{} vs {slope}",
        fit.coefficients[0]
    );
    let added = first
        .candidates
        .iter()
        .find(|c| c.change == "CL_i~WT:linear")
        .unwrap();
    let expected = 400.0 * sxr * sxr / sxx;
    assert!(
        (added.delta_ofv.unwrap() - expected).abs() < 1e-4 * expected,
        "{:?} vs {expected}",
        added.delta_ofv
    );
    assert!((added.threshold - 3.841_458_820_694_124).abs() < 1e-9);
    // The same report at eight threads.
    let (_, prepared8) = prepare_on(Some(8));
    let eight = stepwise(&prepared8, request.stepwise.as_ref().unwrap(), Some(8)).unwrap();
    assert_eq!(
        serde_json::to_string(&report).unwrap(),
        serde_json::to_string(&eight).unwrap()
    );
}

#[test]
fn the_recycled_lasso_meets_its_optimality_conditions_and_keeps_the_declared_group() {
    let (bank, prepared) = prepare_on(Some(1));
    let request = request();
    let report = lasso(&bank, &prepared, request.lasso.as_ref().unwrap(), Some(1)).unwrap();
    assert!(report.failure.is_none(), "{:?}", report.failure);
    assert!(report.selected_groups.contains(&"CL_i~WT".to_string()));
    // At the largest penalty no group is in; at the smallest every one is.
    let first = report.path[0].point.as_ref().unwrap();
    assert!(first.active_groups.is_empty(), "{first:?}");
    // Each penalty's solution satisfies the group LASSO's conditions in standardized
    // coordinates: an inactive group's gradient within `lambda w_g`, an active one's equal to
    // `-lambda w_g gamma_g / |gamma_g|`.
    let full = prepared.dictionary.full();
    let recycled = Recycled::new(
        &prepared.dictionary,
        prepared.surfaces.as_ref().unwrap(),
        prepared.support.as_ref().unwrap(),
        &prepared.anchor,
        &full,
        prepared.order,
    );
    for entry in &report.path {
        let point = entry.point.as_ref().expect("every penalty has a fit");
        let at = recycled.evaluate(&point.coefficients).unwrap();
        for (k, unit) in report.units.iter().enumerate() {
            // Every group here has one column, so w_g = 1.
            let g = at.gradient[k] / unit;
            let gamma = point.coefficients[k] * unit;
            if gamma == 0.0 {
                assert!(
                    g.abs() <= entry.lambda * (1.0 + 1e-6),
                    "{k}: {g} > {}",
                    entry.lambda
                );
            } else {
                let residual = g + entry.lambda * gamma.signum();
                assert!(
                    residual.abs() <= 1e-5 * entry.lambda.max(1.0),
                    "{k} at {}: {residual}",
                    entry.lambda
                );
            }
        }
    }
    let (bank8, prepared8) = prepare_on(Some(8));
    let eight = lasso(&bank8, &prepared8, request.lasso.as_ref().unwrap(), Some(8)).unwrap();
    assert_eq!(
        serde_json::to_string(&report).unwrap(),
        serde_json::to_string(&eight).unwrap()
    );
}

/// Draw AALASSO's weights and solutions on the quadratic bank, where both are closed forms: the
/// full model's coefficients on an axis are least squares, their covariance is `(h X'X)^-1`, and
/// a one-column group's weight is `SE / |b|`. The path then meets the group LASSO's conditions
/// with those weights in place of one, and the group LASSO's own report does not move.
#[test]
fn aalasso_weighs_each_group_by_its_full_model_standard_error_over_its_estimate() {
    let (bank, prepared) = prepare_on(Some(1));
    let request = request();
    let plain = request.lasso.clone().unwrap();
    let mut adjusted = plain.clone();
    adjusted.weights = mantra_postre::aalasso::LassoWeights::AdaptiveAdjusted;
    // Undeclared, AALASSO takes the one-SE penalty, as the group LASSO does.
    adjusted.rule = None;
    let undeclared = lasso(&bank, &prepared, &adjusted, Some(1)).unwrap();
    assert_eq!(undeclared.rule, mantra_postre::methods::LambdaRule::OneSe);
    assert!(undeclared.lambda_chosen >= undeclared.lambda_min);
    // PsN's procedure, declared: the minimizing penalty.
    adjusted.rule = Some(mantra_postre::methods::LambdaRule::Min);
    let report = lasso(&bank, &prepared, &adjusted, Some(1)).unwrap();
    assert!(report.failure.is_none(), "{:?}", report.failure);
    let record = report
        .aalasso
        .as_ref()
        .expect("AALASSO records its weights");
    assert_eq!(record.method, "draw AALASSO");
    assert_eq!(report.rule, mantra_postre::methods::LambdaRule::Min);
    assert_eq!(report.lambda_chosen, report.lambda_min);
    // CL axis: columns WT and AGE, curvature 400; V axis: column WT, curvature 40.
    let dictionary = &prepared.dictionary;
    let column = |id: &str| -> Vec<f64> {
        let g = dictionary.groups.iter().position(|g| g.id == id).unwrap();
        dictionary.groups[g].forms[0]
            .columns
            .iter()
            .map(|c| c[0])
            .collect()
    };
    let (wt, age) = (column("CL_i~WT"), column("CL_i~AGE"));
    let r: Vec<f64> = (0..wt.len())
        .map(|i| support::BETA_WT * mantra_types::math::ln(support::covariates(i).0 / 70.0))
        .collect();
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let (a, b, c) = (dot(&wt, &wt), dot(&wt, &age), dot(&age, &age));
    let det = a * c - b * b;
    let (xr, yr) = (dot(&wt, &r), dot(&age, &r));
    let estimates = [(c * xr - b * yr) / det, (a * yr - b * xr) / det];
    let errors = [(c / det / 400.0).sqrt(), (a / det / 400.0).sqrt()];
    for (k, id) in ["CL_i~WT", "CL_i~AGE"].iter().enumerate() {
        let group = record.groups.iter().find(|g| &g.group == id).unwrap();
        // The bank carries no age effect: its estimate is rounding, and so is its weight.
        if k == 0 {
            let expected = errors[k] / estimates[k].abs();
            let weight = group.weight.unwrap();
            assert!(
                (weight - expected).abs() < 1e-5 * expected,
                "{id}: {weight} against {expected}"
            );
        }
        assert!((record.standard_errors[k] - errors[k]).abs() < 1e-6 * errors[k]);
    }
    // The true group is penalized least, by orders of magnitude.
    let weight = |id: &str| {
        let group = record.groups.iter().find(|g| g.group == id).unwrap();
        group.weight.unwrap()
    };
    assert!(weight("CL_i~WT") * 10.0 < weight("CL_i~AGE"));
    assert!(weight("CL_i~WT") * 10.0 < weight("V_i~WT"));
    assert_eq!(report.selected_groups, vec!["CL_i~WT".to_string()]);
    // The conditions under the weights, in standardized coordinates.
    let full = dictionary.full();
    let recycled = Recycled::new(
        dictionary,
        prepared.surfaces.as_ref().unwrap(),
        prepared.support.as_ref().unwrap(),
        &prepared.anchor,
        &full,
        prepared.order,
    );
    for entry in &report.path {
        let point = entry.point.as_ref().expect("every penalty has a fit");
        let at = recycled.evaluate(&point.coefficients).unwrap();
        for (k, unit) in report.units.iter().enumerate() {
            let bound = entry.lambda * record.groups[k].weight.unwrap();
            let g = at.gradient[k] / unit;
            let gamma = point.coefficients[k] * unit;
            if gamma == 0.0 {
                assert!(g.abs() <= bound * (1.0 + 1e-6), "{k}: {g} > {bound}");
            } else {
                let residual = g + bound * gamma.signum();
                assert!(residual.abs() <= 1e-5 * bound.max(1.0), "{k}: {residual}");
            }
        }
    }
    // The same report at eight threads; and the group LASSO's report carries nothing of this.
    let (bank8, prepared8) = prepare_on(Some(8));
    let eight = lasso(&bank8, &prepared8, &adjusted, Some(8)).unwrap();
    assert_eq!(
        serde_json::to_string(&report).unwrap(),
        serde_json::to_string(&eight).unwrap()
    );
    let group_lasso =
        serde_json::to_value(lasso(&bank, &prepared, &plain, Some(1)).unwrap()).unwrap();
    assert!(group_lasso.get("aalasso").is_none());
    assert!(group_lasso["request"].get("weights").is_none());
    // ALASSO reads its first LASSO's solution: a group that LASSO kept is weighted by one over
    // its standardized coefficient there, and a group it left out stays out at every penalty.
    let mut adaptive = plain.clone();
    adaptive.weights = mantra_postre::aalasso::LassoWeights::Adaptive;
    let alasso = lasso(&bank, &prepared, &adaptive, Some(1)).unwrap();
    let first = lasso(&bank, &prepared, &plain, Some(1)).unwrap();
    let chosen = first
        .path
        .iter()
        .find(|entry| Some(entry.lambda) == first.lambda_chosen)
        .and_then(|entry| entry.point.as_ref())
        .unwrap();
    let alasso_record = alasso.aalasso.as_ref().unwrap();
    assert_eq!(alasso_record.method, "draw ALASSO");
    assert_eq!(alasso_record.initial_lambda, first.lambda_chosen);
    for (k, group) in alasso_record.groups.iter().enumerate() {
        let gamma = alasso.units[k] * chosen.coefficients[k];
        match group.weight {
            Some(weight) => assert!((weight - 1.0 / gamma.abs()).abs() < 1e-9 / gamma.abs()),
            None => {
                assert_eq!(gamma, 0.0);
                for entry in &alasso.path {
                    assert_eq!(entry.point.as_ref().unwrap().coefficients[k], 0.0);
                }
            }
        }
    }
    assert!(alasso_record.groups.iter().any(|g| g.weight.is_none()));
    // PsN's cutoff: a group active at the chosen penalty with every standardized coefficient at
    // or below it is listed and not selected; the group LASSO applies none unless told to.
    let mut cut = plain.clone();
    cut.rule = Some(mantra_postre::methods::LambdaRule::Min);
    let uncut = lasso(&bank, &prepared, &cut, Some(1)).unwrap();
    assert!(uncut.below_cutoff.is_empty());
    let point = uncut
        .path
        .iter()
        .find(|entry| Some(entry.lambda) == uncut.lambda_chosen)
        .and_then(|entry| entry.point.as_ref())
        .unwrap();
    let largest = point
        .coefficients
        .iter()
        .zip(&uncut.units)
        .map(|(c, u)| (c * u).abs())
        .fold(0.0_f64, f64::max);
    cut.coefficient_cutoff = Some(0.5 * largest);
    let with_cutoff = lasso(&bank, &prepared, &cut, Some(1)).unwrap();
    for (k, label) in with_cutoff.coefficient_labels.iter().enumerate() {
        let group = label.split(':').next().unwrap().to_string();
        let size = (point.coefficients[k] * uncut.units[k]).abs();
        assert_eq!(
            with_cutoff.below_cutoff.contains(&group),
            size > 0.0 && size <= 0.5 * largest,
            "{label}: {size}"
        );
        assert_eq!(
            with_cutoff.selected_groups.contains(&group),
            size > 0.5 * largest
        );
    }
    assert_eq!(with_cutoff.path, uncut.path);
    assert_eq!(alasso.selected_groups, vec!["CL_i~WT".to_string()]);
}

/// SCM+ on the bank (the shared driver's adaptive scope reduction and stages): the groups that
/// show no promise at the first forward step are stashed and not fitted again until their retest,
/// the selection is the stepwise one, and without the retest fewer structures are fitted.
#[test]
fn scm_plus_stashes_unpromising_groups_and_retests_them_before_the_backward_phase() {
    let (_, prepared) = prepare_on(Some(1));
    let plain: mantra_postre::methods::StepwiseRequest = serde_json::from_value(json!({})).unwrap();
    let with = |plus: serde_json::Value| -> mantra_postre::methods::StepwiseRequest {
        serde_json::from_value(json!({"scm_plus": plus})).unwrap()
    };
    let scm = stepwise(&prepared, &plain, Some(1)).unwrap();
    let plus = stepwise(&prepared, &with(json!({})), Some(1)).unwrap();
    assert_eq!(plus.selected_groups, scm.selected_groups);
    // Step 1 adds CL~WT and stashes the two groups whose p-value is above the forward alpha.
    let first = &plus.steps[0];
    assert_eq!(first.chosen.as_deref(), Some("CL_i~WT:linear"));
    assert_eq!(
        first.stashed,
        vec!["CL_i~AGE".to_string(), "V_i~WT".to_string()]
    );
    // Nothing is left in scope, so the next forward step is the retest of both.
    let second = &plus.steps[1];
    assert_eq!(second.phase, "forward_retest");
    assert_eq!(second.candidates.len(), 2);
    assert!(second.chosen.is_none() && second.stashed.is_empty());
    assert_eq!(plus.steps.last().unwrap().phase, "backward");
    // Without the retest the stashed groups are never fitted on top of CL~WT.
    let fast = stepwise(&prepared, &with(json!({"retest": false})), Some(1)).unwrap();
    assert_eq!(fast.selected_groups, scm.selected_groups);
    assert_eq!(
        fast.fits + 2,
        scm.fits,
        "{} against {}",
        fast.fits,
        scm.fits
    );
    assert!(fast.steps.iter().all(|step| step.phase != "forward_retest"));
    // A reduction after a step the search never reaches stashes nothing: the plain search.
    let loose = stepwise(
        &prepared,
        &with(json!({"reduce_after": {"steps": [5]}})),
        Some(1),
    )
    .unwrap();
    assert!(loose.steps.iter().all(|step| step.stashed.is_empty()));
    assert_eq!(loose.fits, scm.fits);
    // Stages: only the first stage's group is tried until it adds nothing.
    let staged = stepwise(&prepared, &with(json!({"stages": [["V_i~WT"]]})), Some(1)).unwrap();
    assert_eq!(staged.steps[0].candidates.len(), 1);
    assert_eq!(staged.steps[0].candidates[0].change, "V_i~WT:linear");
    assert!(staged.steps[0].chosen.is_none());
    assert_eq!(staged.steps[1].chosen.as_deref(), Some("CL_i~WT:linear"));
    assert_eq!(staged.selected_groups, scm.selected_groups);
    assert!(stepwise(&prepared, &with(json!({"stages": [["V_i~BMI"]]})), Some(1)).is_err());
    // The plain search's report carries nothing of SCM+, and SCM+ is thread-invariant.
    let value = serde_json::to_value(&scm).unwrap();
    assert!(value["request"].get("scm_plus").is_none());
    assert!(value["steps"][0].get("stashed").is_none());
    let (_, prepared8) = prepare_on(Some(8));
    let eight = stepwise(&prepared8, &with(json!({})), Some(8)).unwrap();
    assert_eq!(
        serde_json::to_string(&plus).unwrap(),
        serde_json::to_string(&eight).unwrap()
    );
}

/// The full model on the quadratic bank, where every number is a closed form: the coefficients
/// on an axis are least squares with covariance `(h X'X)^-1`, a group's Wald statistic is
/// `b^2 / var(b)`, and a contrast is the coefficient times the term's function at the quantile.
#[test]
fn the_full_model_reports_effect_sizes_with_the_objectives_own_uncertainty() {
    use mantra_postre::full_model::{full_model, FullModelRequest};
    use mantra_postre::methods::fit_structure;
    let (_, prepared) = prepare_on(Some(1));
    let base = base();
    let settings: FullModelRequest = serde_json::from_value(json!({
        "level": 0.9, "clinical_relevance": {"lower": 0.8, "upper": 1.25}
    }))
    .unwrap();
    let full = prepared.dictionary.full();
    let start = prepared.start(&full, None, &full);
    let fit = fit_structure(
        prepared.objective(&full).as_ref(),
        &start,
        200,
        Some(&prepared),
    )
    .unwrap();
    let report = full_model(&prepared, &base.population, &settings, fit).unwrap();
    assert_eq!(report.groups.len(), 3);
    let column = |id: &str| -> Vec<f64> {
        let g = prepared
            .dictionary
            .groups
            .iter()
            .position(|g| g.id == id)
            .unwrap();
        prepared.dictionary.groups[g].forms[0]
            .columns
            .iter()
            .map(|c| c[0])
            .collect()
    };
    let (wt, age) = (column("CL_i~WT"), column("CL_i~AGE"));
    let r: Vec<f64> = (0..wt.len())
        .map(|i| support::BETA_WT * mantra_types::math::ln(support::covariates(i).0 / 70.0))
        .collect();
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let (a, b, c) = (dot(&wt, &wt), dot(&wt, &age), dot(&age, &age));
    let det = a * c - b * b;
    let estimate = (c * dot(&wt, &r) - b * dot(&age, &r)) / det;
    let variance = c / det / 400.0;
    let group = &report.groups[0];
    assert_eq!(group.group, "CL_i~WT");
    // What the contrasts are of and against (issue #380).
    assert_eq!(
        (
            group.individual_parameter.as_str(),
            group.covariate.as_str()
        ),
        ("CL_i", "WT")
    );
    assert_eq!(group.chart, "log");
    assert_eq!(group.reference, Some(70.0));
    assert!(group.reference_level.is_none());
    assert!(group.unit.is_some());
    assert!(group.contrasts.iter().all(|c| c.level.is_none()));
    let coefficient = &group.coefficients[0].interval;
    assert!((coefficient.estimate - estimate).abs() < 1e-5 * estimate.abs());
    assert!((coefficient.standard_error - variance.sqrt()).abs() < 1e-6 * variance.sqrt());
    // A 90% interval: 1.6448536269514722 standard errors either side.
    let z = 1.644_853_626_951_472_2;
    assert!((coefficient.upper - (estimate + z * variance.sqrt())).abs() < 1e-5 * estimate.abs());
    assert!((group.wald - estimate * estimate / variance).abs() < 1e-4 * group.wald);
    assert!(group.p_value < 1e-6);
    // The contrasts at the weights' 5th and 95th percentiles (type 7), as ratios on the log chart.
    let mut weights: Vec<f64> = (0..wt.len()).map(|i| support::covariates(i).0).collect();
    weights.sort_by(f64::total_cmp);
    let quantile = |p: f64| {
        let h = p * (weights.len() - 1) as f64;
        let low = h.floor() as usize;
        weights[low] + (h - low as f64) * (weights[(low + 1).min(weights.len() - 1)] - weights[low])
    };
    for (contrast, p) in group.contrasts.iter().zip([0.05, 0.95]) {
        let value = quantile(p);
        assert!((contrast.value.unwrap() - value).abs() < 1e-9);
        let shift = estimate * mantra_types::math::ln(value / 70.0);
        assert!((contrast.shift.estimate - shift).abs() < 1e-5 * shift.abs());
        let ratio = contrast.ratio.unwrap();
        assert!((ratio[0] - mantra_types::math::exp(shift)).abs() < 1e-5);
        assert!(ratio[1] < ratio[0] && ratio[0] < ratio[2]);
    }
    // At the 95th percentile the ratio is 1.43, outside [0.8, 1.25]; at the 5th it is 0.84,
    // inside. The null groups are not relevant.
    assert_eq!(
        group.contrasts[0].relevance.as_deref(),
        Some("not_relevant")
    );
    assert_eq!(group.contrasts[1].relevance.as_deref(), Some("relevant"));
    assert_eq!(report.relevant_groups, Some(vec!["CL_i~WT".to_string()]));
    assert!(report.groups[1..]
        .iter()
        .flat_map(|g| &g.contrasts)
        .all(|c| c.relevance.as_deref() == Some("not_relevant")));
    // No band, no verdict and no selection.
    let plain: FullModelRequest = serde_json::from_value(json!({})).unwrap();
    let again = full_model(&prepared, &base.population, &plain, report.fit.clone()).unwrap();
    assert!(again.relevant_groups.is_none());
    assert!(again.groups[0].contrasts[0].relevance.is_none());
    assert!(
        serde_json::from_value::<FullModelRequest>(json!({"level": 1.5}))
            .unwrap()
            .validate()
            .is_err()
    );
}

/// The exact backend (`crate::exact`): the production objective of the full structure's package,
/// so the LASSO's own code runs as the conventional fit-and-refit method. Its gradient and
/// Hessian are the derivatives of its value, a subject subset's objective is the sum of its
/// subjects' terms, and at the base fit with no coefficient it is the base fit's objective.
#[test]
fn the_exact_backend_is_the_production_objective_with_its_own_derivatives() {
    use mantra_postre::methods::with_exact_backend;
    let (_, prepared) = prepare_on(Some(1));
    let base = base();
    let policy = mantra_model::RuntimePolicy::default();
    let prepared = with_exact_backend(
        prepared,
        &base.package,
        &base.fit,
        &base.population,
        &policy,
    )
    .unwrap();
    assert_eq!(prepared.objective_name(), "LaplaceContinuous");
    let full = prepared.dictionary.full();
    let objective = prepared.objective(&full);
    let start = prepared.start(&full, None, &full);
    // Three coefficients, then every free parameter of the base model.
    assert_eq!(objective.coefficients(), 3);
    assert!(objective.dimension() > 3 + 2);
    let at_base = objective.evaluate(&start).unwrap();
    assert!(
        (at_base.value - base.fit.objective).abs() < 1e-8,
        "{}",
        at_base.value
    );
    // Away from the base fit on every coordinate.
    let mut x = start.clone();
    for (k, value) in x.iter_mut().enumerate() {
        *value += 0.02 * ((k % 3) as f64 - 1.0) + 0.01;
    }
    // An objective follows its own iteration: each evaluation's mode searches start from the
    // last evaluated point's modes. A difference quotient needs every point searched from the
    // same seeds (the modes are solved to a tolerance, which a quotient over 1e-5 magnifies), so
    // each point is read from an objective of its own.
    let fresh = |x: &[f64]| prepared.objective(&full).evaluate(x).unwrap();
    let at = fresh(&x);
    let h = 1e-5;
    for j in 0..x.len() {
        let (mut plus, mut minus) = (x.clone(), x.clone());
        plus[j] += h;
        minus[j] -= h;
        let (a, b) = (fresh(&plus), fresh(&minus));
        let slope = (a.value - b.value) / (2.0 * h);
        assert!(
            (at.gradient[j] - slope).abs() < 1e-5 * (1.0 + slope.abs()),
            "gradient {j}: {} against {slope}",
            at.gradient[j]
        );
        for k in 0..x.len() {
            let curve = (a.gradient[k] - b.gradient[k]) / (2.0 * h);
            assert!(
                (at.hessian[k][j] - curve).abs() < 1e-4 * (1.0 + curve.abs()),
                "hessian ({k}, {j}): {} against {curve}",
                at.hessian[k][j]
            );
        }
    }
    // A fold's objective and the held-out terms partition the whole.
    let training = prepared.objective_over(&full, Some(vec![0, 1, 2, 3, 4]));
    let held: f64 = (5..8).map(|i| objective.held_out(&x, i).unwrap()).sum();
    assert!((training.value(&x).unwrap() + held - at.value).abs() < 1e-9);
}

/// The adaptive grid (NPAG's, on `ln lambda`): the coarse grid is left once the held-out score
/// has risen `patience` times, the grid is then refined either side of its best penalty with a
/// spacing that halves whenever the best does not move, and it stops by name. Its best penalty is
/// at least as good as the fixed grid's on the same coarse points, from fewer solved penalties
/// than a fixed grid of its final resolution would take.
#[test]
fn the_adaptive_grid_refines_around_the_best_penalty_and_stops_by_name() {
    use mantra_postre::methods::{LambdaRule, LassoGrid, LassoRequest};
    let (bank, prepared) = prepare_on(Some(1));
    let fixed: LassoRequest =
        serde_json::from_value(json!({"fold_seed": 3, "lambdas": 6, "folds": 4, "rule": "min"}))
            .unwrap();
    let on_fixed = lasso(&bank, &prepared, &fixed, Some(1)).unwrap();
    assert!(on_fixed.grid.is_none());
    assert!(serde_json::to_value(&on_fixed).unwrap()["request"]
        .get("grid")
        .is_none());
    let mut adaptive = fixed.clone();
    adaptive.grid = serde_json::from_value(json!({"kind": "adaptive"})).unwrap();
    assert!(matches!(
        adaptive.grid,
        LassoGrid::Adaptive { patience: 2, .. }
    ));
    let report = lasso(&bank, &prepared, &adaptive, Some(1)).unwrap();
    assert!(report.failure.is_none(), "{:?}", report.failure);
    assert_eq!(report.rule, LambdaRule::Min);
    let record = report.grid.as_ref().expect("the adaptive grid's record");
    eprintln!("{record:#?}");
    assert_eq!(record.stop, "eps_below_minimum");
    assert!(record.coarse <= 6);
    // The penalties are in descending order, each once, and the coarse ones are the fixed grid's.
    let lambdas: Vec<f64> = report.path.iter().map(|e| e.lambda).collect();
    assert!(lambdas.windows(2).all(|w| w[0] > w[1]));
    for entry in report
        .path
        .iter()
        .filter(|e| on_fixed.path.iter().any(|f| f.lambda == e.lambda))
    {
        let same = on_fixed
            .path
            .iter()
            .find(|f| f.lambda == entry.lambda)
            .unwrap();
        assert_eq!(entry.held_out_score, same.held_out_score);
        assert_eq!(entry.point, same.point);
    }
    // Every cycle adds penalties at its spacing from the best penalty before it, and the spacing
    // only halves.
    let coarse_spacing = -mantra_types::math::ln(1e-3) / 5.0;
    let mut eps = 0.5 * coarse_spacing;
    for cycle in &record.cycles {
        assert!((cycle.eps - eps).abs() < 1e-12 || (cycle.eps - 0.5 * eps).abs() < 1e-12);
        eps = cycle.eps;
    }
    assert!(eps < 2.0 * 0.05);
    // The refined best is no worse than the best of the coarse penalties it solved.
    let score = |lambda: f64| {
        report
            .path
            .iter()
            .find(|e| e.lambda == lambda)
            .and_then(|e| e.held_out_score)
            .unwrap()
    };
    let coarse_best = on_fixed
        .path
        .iter()
        .filter(|f| lambdas.contains(&f.lambda))
        .filter_map(|f| f.held_out_score)
        .fold(f64::INFINITY, f64::min);
    assert!(score(report.lambda_min.unwrap()) <= coarse_best);
    assert!(report.selected_groups.contains(&"CL_i~WT".to_string()));
    // A budget stops it by name; and the report is the same at eight threads.
    adaptive.grid =
        serde_json::from_value(json!({"kind": "adaptive", "max_penalties": 7})).unwrap();
    let budgeted = lasso(&bank, &prepared, &adaptive, Some(1)).unwrap();
    assert_eq!(budgeted.grid.as_ref().unwrap().stop, "budget");
    assert!(budgeted.path.len() <= 7);
    let (bank8, prepared8) = prepare_on(Some(8));
    let eight = lasso(&bank8, &prepared8, &adaptive, Some(8)).unwrap();
    assert_eq!(
        serde_json::to_string(&budgeted).unwrap(),
        serde_json::to_string(&eight).unwrap()
    );
}

//! The shared covariate search layer (`mantra-screening`'s `covariate_search`, issues #318 and
//! #365): one stepwise driver over two backends, the draw bank's recycled fits and exact
//! `LaplaceContinuous` refits. Each candidate's change in the objective on the bank is the exact
//! refit's within the importance estimand's distance from Laplace, and both end at one structure.

mod support;

use mantra_model::RuntimePolicy;
use mantra_postre::individual::build_individual_bank;
use mantra_postre::methods::prepare_individual;
use mantra_postre::request::PostreRequest;
use mantra_postre::BankInputs;
use mantra_screening::covariate_search::direct::DirectFitter;
use mantra_screening::covariate_search::fitter::StructureFitter;
use mantra_screening::covariate_search::stepwise::{stepwise, StepwiseRequest};
use serde_json::json;
use support::base;

fn request() -> PostreRequest {
    serde_json::from_value(json!({
        "schema_version": "mantra.postre-request/v1alpha1",
        "bank": {"axes": ["CL", "V", "Ka"],
                 "design": {"kind": "importance_draws", "draws": 2000},
                 "seed": 318},
        "candidates": {"groups": [
            {"individual_parameter": "CL_i", "covariate": "WT", "entry": "multiplicative",
             "chart": {"kind": "log"}, "forms": [{"kind": "linear", "reference": 70.0}]},
            {"individual_parameter": "V_i", "covariate": "AGE", "entry": "multiplicative",
             "chart": {"kind": "log"}, "forms": [{"kind": "linear", "reference": 40.0}]}
        ]}
    }))
    .unwrap()
}

#[test]
fn one_stepwise_driver_runs_on_the_bank_and_on_exact_refits() {
    let base = base();
    let policy = RuntimePolicy::default();
    let bank = build_individual_bank(
        &BankInputs {
            package: &base.package,
            fit: &base.fit,
            population: &base.population,
            policy: &policy,
            parent: None,
        },
        &request(),
    )
    .unwrap();
    let prepared = prepare_individual(
        &bank,
        &base.fit.model,
        &base.population,
        &request(),
        "stepwise",
        mantra_types::ReductionOrder::OrderedLeftFold,
    )
    .unwrap();
    let direct = DirectFitter {
        base: &base.package,
        fit: &base.fit,
        population: &base.population,
        policy: &policy,
        dictionary: &prepared.dictionary,
    };
    assert_eq!(direct.objective_name(), "LaplaceContinuous");
    let settings: StepwiseRequest = serde_json::from_value(json!({})).unwrap();
    let on_bank = stepwise(&prepared, &settings, None).unwrap();
    let exact = stepwise(&direct, &settings, None).unwrap();
    assert!(on_bank.failure.is_none() && exact.failure.is_none());
    // The exact backend's base structure is the base fit.
    let base_structure = prepared.dictionary.forced_only();
    let refit = exact.fits[&base_structure].as_ref().unwrap();
    assert!(
        (refit.value - base.fit.objective).abs() < 1e-6,
        "{}",
        refit.value
    );
    // Each first-step candidate's change agrees between the backends.
    let first = |outcome: &mantra_screening::covariate_search::stepwise::StepwiseOutcome| {
        outcome.steps[0]
            .candidates
            .iter()
            .map(|c| (c.change.clone(), c.delta_ofv.unwrap()))
            .collect::<Vec<_>>()
    };
    let (recycled, refitted) = (first(&on_bank), first(&exact));
    assert_eq!(recycled.len(), 2);
    for ((change, a), (other, b)) in recycled.iter().zip(&refitted) {
        assert_eq!(change, other);
        eprintln!("{change}: bank {a:.4}, exact {b:.4}");
        assert!((a - b).abs() < 0.5, "{change}: {a} against {b}");
        assert!(
            *b >= -1e-6,
            "{change}: an added term cannot raise the exact optimum ({b})"
        );
    }
    assert_eq!(on_bank.current, exact.current);
    // A fit started from another structure's carries its coefficients.
    let with_wt = vec![1, 0];
    let from = exact.fits[&with_wt].as_ref().unwrap();
    let both = direct.fit(&[1, 1], Some((&with_wt, from)), 200).unwrap();
    assert!(both.value <= from.value + 1e-6);
    assert_eq!(both.coefficients.len(), 2);
}

/// A population whose weights carry most of each subject's clearance effect at the base fit, so
/// the draw bank holds a covariate signal; age is unrelated.
fn signal_population() -> (mantra_data::SegmentedPopulation, Vec<f64>) {
    let base = base();
    let mut subjects: Vec<_> = base.fit.population_evaluation.subjects.iter().collect();
    subjects.sort_by(|a, b| a.subject.cmp(&b.subject));
    let eta: Vec<f64> = subjects.iter().map(|s| s.eta[0]).collect();
    // Most of the effect, not all of it: a weight that carried it whole would leave clearance
    // no variance to estimate.
    let other = [0.9, -0.6, 0.2, -1.0, 0.7, -0.3, 1.0, -0.8];
    let spread = (eta.iter().map(|e| e * e).sum::<f64>() / eta.len() as f64).sqrt();
    let weights: Vec<f64> = eta
        .iter()
        .enumerate()
        .map(|(i, e)| {
            (70.0 * mantra_types::math::exp(0.5 * e + 0.5 * spread * other[i % 8]))
                .clamp(31.0, 149.0)
        })
        .collect();
    // Ages orthogonal to the weights' column, so nothing but sampling noise relates them to
    // clearance.
    let column: Vec<f64> = weights
        .iter()
        .map(|w| mantra_types::math::ln(w / 70.0))
        .collect();
    let n = column.len() as f64;
    let centre = |v: &[f64]| -> Vec<f64> {
        let mean = v.iter().sum::<f64>() / n;
        v.iter().map(|x| x - mean).collect()
    };
    let (x, mut z) = (
        centre(&column),
        centre(&[0.3, 1.0, -0.9, 0.1, -0.5, 0.8, -0.2, -0.6]),
    );
    let slope =
        x.iter().zip(&z).map(|(a, b)| a * b).sum::<f64>() / x.iter().map(|a| a * a).sum::<f64>();
    for (zi, xi) in z.iter_mut().zip(&x) {
        *zi -= slope * xi;
    }
    let ages: Vec<f64> = z.iter().map(|zi| 40.0 + 10.0 * zi).collect();
    let values = weights.clone();
    let population = support::population_with(&move |i| (values[i], ages[i]));
    (population, weights)
}

fn signal_request(search: serde_json::Value) -> PostreRequest {
    signal_request_over(search, true)
}

/// The request over clearance's two groups, with volume's two beside them where `volume`.
fn signal_request_over(search: serde_json::Value, volume: bool) -> PostreRequest {
    let group = |parameter: &str, covariate: &str, reference: f64| {
        json!({"individual_parameter": parameter, "covariate": covariate,
               "entry": "multiplicative", "chart": {"kind": "log"},
               "forms": [{"kind": "linear", "reference": reference}]})
    };
    let mut groups = vec![group("CL_i", "WT", 70.0), group("CL_i", "AGE", 40.0)];
    if volume {
        groups.extend([group("V_i", "WT", 70.0), group("V_i", "AGE", 40.0)]);
    }
    serde_json::from_value(json!({
        "schema_version": "mantra.postre-request/v1alpha1",
        "bank": {"axes": ["CL", "V", "Ka"],
                 "design": {"kind": "importance_draws", "draws": 2000},
                 "seed": 318},
        "candidates": {"groups": groups},
        "stepwise": {},
        "search": search
    }))
    .unwrap()
}

fn signal_prepared(
    request: &PostreRequest,
    threads: Option<usize>,
) -> mantra_postre::methods::Prepared {
    let base = base();
    let (population, _) = signal_population();
    let policy = RuntimePolicy {
        num_threads: threads,
        ..RuntimePolicy::default()
    };
    let bank = build_individual_bank(
        &BankInputs {
            package: &base.package,
            fit: &base.fit,
            population: &population,
            policy: &policy,
            parent: None,
        },
        request,
    )
    .unwrap();
    prepare_individual(
        &bank,
        &base.fit.model,
        &population,
        request,
        "search",
        mantra_types::ReductionOrder::OrderedLeftFold,
    )
    .unwrap()
}

/// COSSAC-like selection on the draw bank: its forward tests are the Pearson tests of each
/// parameter's mean sampled random effect against the covariate (recomputed here from the
/// samples), the queue runs from the smallest p-value, the group the weights were built to carry
/// is added by the same change in the objective the stepwise search finds, and far fewer
/// structures are fitted.
#[test]
fn cossac_like_ranks_by_tests_on_conditional_samples_and_confirms_on_the_bank() {
    use mantra_screening::covariate_search::fitter::SampleKey;
    use mantra_screening::covariate_search::search::search;
    let request = signal_request(json!({"method": "cossac_like", "seed": 11}));
    let prepared = signal_prepared(&request, Some(1));
    let report = search(&prepared, request.search.as_ref().unwrap(), Some(1)).unwrap();
    assert!(report.failure.is_none());
    assert_eq!(report.method, "cossac_like");
    assert_eq!(report.objective, "ImportanceRecycledMarginalContinuous");
    assert_eq!(
        report.selected_groups,
        vec!["CL_i~WT".to_string()],
        "{report:#?}"
    );
    // Iteration 1 is the backward pass on the base (nothing to test); iteration 2 the forward.
    assert_eq!(report.steps[0].phase, "backward");
    assert!(report.steps[0].tests.is_empty());
    let forward = &report.steps[1];
    assert_eq!(forward.phase, "forward");
    assert_eq!(forward.chosen.as_deref(), Some("CL_i~WT:linear"));
    // The tests, recomputed: Pearson's r of the mean sampled effect with the column.
    let base_structure = prepared.dictionary.forced_only();
    let base_fit = prepared.fit(&base_structure, None, 200).unwrap();
    let samples = prepared
        .conditional_samples(
            &base_structure,
            &base_fit,
            10,
            SampleKey {
                seed: 11,
                iteration: 2,
            },
        )
        .unwrap();
    for (g, test) in forward.tests.iter().enumerate() {
        let group = &prepared.dictionary.groups[g];
        assert_eq!(test.group, group.id);
        let x: Vec<f64> = group.forms[0].columns.iter().map(|row| row[0]).collect();
        let y = samples.mean_effect(group.axis);
        let n = x.len() as f64;
        let (mx, my) = (x.iter().sum::<f64>() / n, y.iter().sum::<f64>() / n);
        let sxy: f64 = x.iter().zip(&y).map(|(a, b)| (a - mx) * (b - my)).sum();
        let sxx: f64 = x.iter().map(|a| (a - mx).powi(2)).sum();
        let syy: f64 = y.iter().map(|b| (b - my).powi(2)).sum();
        let r2 = sxy * sxy / (sxx * syy);
        let f = r2 * (n - 2.0) / (1.0 - r2);
        assert!(
            (test.statistic.unwrap() - f).abs() < 1e-8 * (1.0 + f),
            "{}",
            group.id
        );
        assert_eq!(test.queued, test.p_value.unwrap() < 0.3);
    }
    let weight_test = &forward.tests[0];
    assert!(weight_test.p_value.unwrap() < 0.01, "{weight_test:?}");
    // The queue's first candidate has the smallest p-value, and its change is the stepwise one.
    let smallest = forward
        .tests
        .iter()
        .filter(|t| t.queued)
        .min_by(|a, b| a.p_value.unwrap().total_cmp(&b.p_value.unwrap()))
        .unwrap();
    assert!(forward.candidates[0].change.starts_with(&smallest.group));
    let steps =
        mantra_postre::methods::stepwise(&prepared, request.stepwise.as_ref().unwrap(), Some(1))
            .unwrap();
    assert_eq!(steps.selected_groups, report.selected_groups);
    let added = steps.steps[0]
        .candidates
        .iter()
        .find(|c| c.change == "CL_i~WT:linear")
        .unwrap();
    let confirmed = &forward.candidates[0];
    assert!((added.delta_ofv.unwrap() - confirmed.delta_ofv.unwrap()).abs() < 1e-8);
    assert!(
        report.fits < steps.fits,
        "{} against {}",
        report.fits,
        steps.fits
    );
    assert_eq!(
        report.stop,
        "a forward and a backward pass accepted nothing"
    );
    // The same report at eight threads.
    let eight = search(
        &signal_prepared(&request, Some(8)),
        request.search.as_ref().unwrap(),
        Some(8),
    )
    .unwrap();
    assert_eq!(
        serde_json::to_string(&report).unwrap(),
        serde_json::to_string(&eight).unwrap()
    );
}

/// The bank's conditional samples are draws of each subject's posterior at the fit: on one key
/// they repeat, on another they differ, and over many replicates their mean is the
/// importance-weighted posterior mean the bank reports for a redraw.
#[test]
fn conditional_samples_are_keyed_draws_of_each_subjects_posterior() {
    use mantra_screening::covariate_search::fitter::SampleKey;
    let request = signal_request(json!({"method": "cossac_like", "seed": 11}));
    let prepared = signal_prepared(&request, None);
    let structure = prepared.dictionary.forced_only();
    let fit = prepared.fit(&structure, None, 200).unwrap();
    let key = SampleKey {
        seed: 5,
        iteration: 1,
    };
    let draw = |replicates, key| {
        prepared
            .conditional_samples(&structure, &fit, replicates, key)
            .unwrap()
    };
    assert_eq!(draw(3, key), draw(3, key));
    assert_ne!(
        draw(3, key),
        draw(
            3,
            SampleKey {
                seed: 5,
                iteration: 2
            }
        )
    );
    assert_ne!(
        draw(3, key),
        draw(
            3,
            SampleKey {
                seed: 6,
                iteration: 1
            }
        )
    );
    let many = draw(4000, key);
    let bank = prepared.individual.as_ref().unwrap();
    let objective = mantra_postre::individual::IndividualObjective::new(
        bank,
        &prepared.dictionary,
        &structure,
        prepared.order,
    );
    let mut x = fit.coefficients.clone();
    x.extend(fit.shared.iter().map(|v| v.value));
    let subjects: Vec<usize> = (0..bank.subjects.len()).collect();
    for (i, exact) in objective.posterior_of(&x, &subjects).iter().enumerate() {
        for axis in 0..3 {
            let mean = many.mean_parameter(axis)[i];
            let sd = exact.covariance[axis][axis].sqrt();
            assert!(
                (mean - exact.mean[axis]).abs() < 0.1 * sd,
                "subject {i} axis {axis}: {mean} against {}",
                exact.mean[axis]
            );
        }
    }
}

/// SAMBA-like selection on the draw bank (clearance's groups; eight subjects do not carry a
/// four-group model): each parameter's groups minimize the penalized
/// Gaussian criterion of its sampled individual parameters (recomputed here over every subset),
/// the chosen model is fitted on the bank, and the iteration stops when the selection repeats.
#[test]
fn samba_like_chooses_each_parameters_groups_by_its_linear_model_and_stops_when_it_repeats() {
    use mantra_screening::covariate_search::fitter::SampleKey;
    use mantra_screening::covariate_search::search::search;
    use mantra_screening::covariate_search::statistics::{gaussian_criterion, least_squares};
    let request = signal_request_over(
        json!({"method": "samba_like", "seed": 7, "replicates": 10}),
        false,
    );
    let (report, prepared) = search_with_redraws(&request, Some(1));
    assert!(report.failure.is_none(), "{:?}", report.failure);
    assert!(
        report.selected_groups.contains(&"CL_i~WT".to_string()),
        "{report:#?}"
    );
    let last = report.steps.last().unwrap();
    assert!(last.chosen.is_none() && last.candidates.is_empty());
    assert!(report.stop.starts_with("the selection returned"));
    // The first selection, recomputed for the clearance axis over all four subsets.
    let base_structure = prepared.dictionary.forced_only();
    let base_fit = prepared.fit(&base_structure, None, 200).unwrap();
    let samples = prepared
        .conditional_samples(
            &base_structure,
            &base_fit,
            10,
            SampleKey {
                seed: 7,
                iteration: 1,
            },
        )
        .unwrap();
    let y = samples.mean_parameter(0);
    let column = |g: usize| -> Vec<f64> {
        prepared.dictionary.groups[g].forms[0]
            .columns
            .iter()
            .map(|r| r[0])
            .collect()
    };
    let (wt, age) = (column(0), column(1));
    let penalty = mantra_types::math::ln(y.len() as f64);
    let mut best: Option<(Vec<&str>, f64)> = None;
    for (names, columns) in [
        (vec![], vec![]),
        (vec!["CL_i~WT"], vec![&wt[..]]),
        (vec!["CL_i~AGE"], vec![&age[..]]),
        (vec!["CL_i~WT", "CL_i~AGE"], vec![&wt[..], &age[..]]),
    ] {
        let fit = least_squares(&y, &columns).unwrap();
        let value = gaussian_criterion(&fit, y.len(), columns.len(), penalty);
        if best.as_ref().is_none_or(|(_, b)| value < *b) {
            best = Some((names, value));
        }
    }
    let (names, value) = best.unwrap();
    let choice = &report.steps[0].choices[0];
    assert_eq!(choice.individual_parameter, "CL_i");
    assert_eq!(choice.groups, names);
    assert!((choice.criterion - value).abs() < 1e-9);
    assert!(choice.exhaustive && choice.models == 4);
    // One group at a time from eleven candidates on: here forced by the threshold, same choice.
    let stepped = signal_request_over(
        json!({"method": "samba_like", "seed": 7, "replicates": 10, "exhaustive_below": 1}),
        false,
    );
    let by_steps = search(&prepared, stepped.search.as_ref().unwrap(), Some(1)).unwrap();
    assert_eq!(by_steps.steps[0].choices[0].groups, names);
    assert!(!by_steps.steps[0].choices[0].exhaustive);
    let (eight, _) = search_with_redraws(&request, Some(8));
    assert_eq!(
        serde_json::to_string(&report).unwrap(),
        serde_json::to_string(&eight).unwrap()
    );
}

/// The search through the bank's redraw rounds, as `mantra postre search` runs it: a structure
/// whose fit left a subject's support is fitted on the next round's bank.
fn search_with_redraws(
    request: &PostreRequest,
    threads: Option<usize>,
) -> (
    mantra_screening::covariate_search::search::CovariateSearchReport,
    mantra_postre::methods::Prepared,
) {
    let base = base();
    let (population, _) = signal_population();
    let policy = RuntimePolicy {
        num_threads: threads,
        ..RuntimePolicy::default()
    };
    let inputs = BankInputs {
        package: &base.package,
        fit: &base.fit,
        population: &population,
        policy: &policy,
        parent: None,
    };
    let bank = build_individual_bank(&inputs, request).unwrap();
    let (report, bank, rounds) = mantra_postre::follow::with_redraws(
        &inputs,
        bank,
        &base.fit.model,
        &population,
        request,
        "search",
        mantra_types::ReductionOrder::OrderedLeftFold,
        4,
        None,
        |prepared, redraws| {
            let mut report = mantra_postre::methods::search(
                prepared,
                request.search.as_ref().unwrap(),
                threads,
            )?;
            report.redraws = redraws.to_vec();
            Ok((report.tails.clone(), report))
        },
    )
    .unwrap();
    // A structure's fit left support on the bank as drawn, and the rounds are in the report.
    assert!(!rounds.is_empty());
    assert_eq!(report.redraws, rounds);
    let prepared = prepare_individual(
        &bank,
        &base.fit.model,
        &population,
        request,
        "search",
        mantra_types::ReductionOrder::OrderedLeftFold,
    )
    .unwrap();
    (report, prepared)
}

/// The exact LASSO and exact AALASSO: the bank's LASSO code on the production objective. Beside
/// the draw LASSO on the same dictionary its path starts at nearly the same penalty (the two
/// objectives' gradients at the forced fit), every solution meets the group LASSO's conditions on
/// the production objective, and its reports name `LaplaceContinuous`.
#[test]
fn the_exact_lasso_is_the_bank_lassos_code_on_the_production_objective() {
    use mantra_postre::aalasso::LassoWeights;
    use mantra_postre::methods::{lasso, with_exact_backend, LassoRequest};
    let base = base();
    let policy = RuntimePolicy::default();
    let bank = build_individual_bank(
        &BankInputs {
            package: &base.package,
            fit: &base.fit,
            population: &base.population,
            policy: &policy,
            parent: None,
        },
        &request(),
    )
    .unwrap();
    let prepare = || {
        prepare_individual(
            &bank,
            &base.fit.model,
            &base.population,
            &request(),
            "lasso",
            mantra_types::ReductionOrder::OrderedLeftFold,
        )
        .unwrap()
    };
    let settings: LassoRequest =
        serde_json::from_value(json!({"fold_seed": 3, "lambdas": 6, "folds": 4, "rule": "min"}))
            .unwrap();
    let view = bank.dictionary_view();
    let draw = lasso(&view, &prepare(), &settings, Some(1)).unwrap();
    let exact = with_exact_backend(
        prepare(),
        &base.package,
        &base.fit,
        &base.population,
        &policy,
    )
    .unwrap();
    let report = lasso(&view, &exact, &settings, Some(1)).unwrap();
    assert!(report.failure.is_none(), "{:?}", report.failure);
    assert_eq!(report.objective, "LaplaceContinuous");
    assert_eq!(draw.objective, "ImportanceRecycledMarginalContinuous");
    eprintln!(
        "lambda_max: draw {:.4}, exact {:.4}; selected: draw {:?}, exact {:?}",
        draw.lambda_max, report.lambda_max, draw.selected_groups, report.selected_groups
    );
    assert!((draw.lambda_max / report.lambda_max - 1.0).abs() < 0.1);
    // The conditions on the production objective, in standardized coordinates (one column per
    // group, so every weight is one).
    let full = exact.dictionary.full();
    let objective = exact.objective(&full);
    for entry in &report.path {
        let point = entry.point.as_ref().expect("every penalty has a fit");
        let mut x = point.coefficients.clone();
        x.extend(point.shared.iter().map(|v| v.value));
        let at = objective.evaluate(&x).unwrap();
        for (k, unit) in report.units.iter().enumerate() {
            let g = at.gradient[k] / unit;
            let gamma = point.coefficients[k] * unit;
            if gamma == 0.0 {
                assert!(
                    g.abs() <= entry.lambda * (1.0 + 1e-5),
                    "{k}: {g} > {}",
                    entry.lambda
                );
            } else {
                let residual = g + entry.lambda * gamma.signum();
                assert!(
                    residual.abs() <= 1e-4 * entry.lambda.max(1.0),
                    "{k}: {residual}"
                );
            }
        }
        // The unpenalized coordinates are stationary.
        for g in &at.gradient[report.units.len()..] {
            assert!(g.abs() < 1e-3, "{g}");
        }
    }
    // The exact AALASSO: its weights are the full model's refit.
    let mut adjusted = settings.clone();
    adjusted.weights = LassoWeights::AdaptiveAdjusted;
    let aalasso = lasso(&view, &exact, &adjusted, Some(1)).unwrap();
    let record = aalasso.aalasso.as_ref().unwrap();
    assert_eq!(aalasso.objective, "LaplaceContinuous");
    assert!(record.full_fit.is_some() && record.groups.iter().all(|g| g.weight.is_some()));
}

/// The alternation cannot cycle: with a loose forward threshold and a backward one that removes
/// whatever was added, a group would be added and removed forever. The search never returns to a
/// model it has stood at, records the move it did not test, and stops.
#[test]
fn cossac_like_never_returns_to_a_model_it_has_left() {
    use mantra_screening::covariate_search::search::search;
    let request = signal_request_over(
        json!({"method": "cossac_like", "seed": 11, "forward_p": 0.99, "forward_alpha": 0.9,
               "backward_p": 1e-12, "backward_alpha": 1e-12}),
        false,
    );
    let prepared = signal_prepared(&request, Some(1));
    let report = search(&prepared, request.search.as_ref().unwrap(), Some(1)).unwrap();
    assert_eq!(
        report.stop,
        "a forward and a backward pass accepted nothing"
    );
    assert!(report.steps.len() < 12, "{} steps", report.steps.len());
    // A group was added, and the backward move back to the model it came from was refused by
    // name instead of taken.
    let chosen: Vec<&str> = report
        .steps
        .iter()
        .filter_map(|s| s.chosen.as_deref())
        .collect();
    assert!(!chosen.is_empty(), "{chosen:?}");
    assert!(report.steps.iter().flat_map(|s| &s.candidates).any(|c| {
        c.failure.as_deref() == Some("not tested: the search already left this model")
    }));
}

/// `mantra_fit::group_lasso::fit_group_lasso`, the library's single-penalty fit of the production
/// objective, is the exact LASSO path's solution at that penalty: the same solver on the same
/// objective, reached from the plan's own values instead of the path's warm start.
#[test]
fn the_librarys_group_lasso_is_the_exact_paths_solution_at_its_penalty() {
    use mantra_fit::group_lasso::{fit_group_lasso, GroupLassoRequest};
    use mantra_postre::methods::{lasso, with_exact_backend, LassoRequest};
    use mantra_postre::objective::structure_package;
    let base = base();
    let policy = RuntimePolicy::default();
    let bank = build_individual_bank(
        &BankInputs {
            package: &base.package,
            fit: &base.fit,
            population: &base.population,
            policy: &policy,
            parent: None,
        },
        &request(),
    )
    .unwrap();
    let prepared = prepare_individual(
        &bank,
        &base.fit.model,
        &base.population,
        &request(),
        "lasso",
        mantra_types::ReductionOrder::OrderedLeftFold,
    )
    .unwrap();
    let dictionary = prepared.dictionary.clone();
    let exact = with_exact_backend(
        prepared,
        &base.package,
        &base.fit,
        &base.population,
        &policy,
    )
    .unwrap();
    let settings: LassoRequest =
        serde_json::from_value(json!({"fold_seed": 3, "lambdas": 4, "folds": 2, "rule": "min"}))
            .unwrap();
    let path = lasso(&bank.dictionary_view(), &exact, &settings, Some(1)).unwrap();
    let entry = &path.path[2];
    let point = entry.point.as_ref().unwrap();
    // The same plan, the same groups and units, the path's third penalty.
    let full = dictionary.full();
    let columns = dictionary.columns(&full);
    let package = structure_package(
        &base.package,
        &base.fit,
        &dictionary,
        &full,
        &vec![0.0; columns.len()],
    )
    .unwrap();
    let plan = mantra_fit::uncertainty::compile_with_held(
        &package,
        base.fit.held.as_ref(),
        &base.population,
    )
    .unwrap();
    let ids: Vec<String> = columns
        .iter()
        .map(|c| dictionary.groups[c.group].forms[c.form].coefficients[c.function].clone())
        .collect();
    let library_request: GroupLassoRequest = serde_json::from_value(json!({
        "groups": ids.iter().map(|id| json!({"id": id, "parameters": [id]})).collect::<Vec<_>>(),
        "lambda": entry.lambda,
        "units": ids.iter().cloned().zip(path.units.iter().copied()).collect::<std::collections::BTreeMap<_, _>>(),
    }))
    .unwrap();
    let mut seeds = mantra_engine::SubjectModeCache::new();
    for subject in &base.fit.population_evaluation.subjects {
        seeds.record(subject.subject.clone(), subject.eta.clone());
    }
    let fitted =
        fit_group_lasso(&plan, &base.population, &policy, &library_request, seeds).unwrap();
    assert_eq!(fitted.objective, "lasso(LaplaceContinuous)");
    assert!((fitted.value + fitted.penalty - (point.value + point.penalty)).abs() < 1e-5);
    for (id, coefficient) in ids.iter().zip(&point.coefficients) {
        let k = fitted.labels.iter().position(|label| label == id).unwrap();
        assert!((fitted.coordinates[k] - coefficient).abs() < 1e-4, "{id}");
        // A group the path holds out is held out here too.
        assert_eq!(fitted.coordinates[k] == 0.0, *coefficient == 0.0, "{id}");
    }
    // A parameter that is no real-domain coordinate, or one in two groups, is refused by name.
    let refused = |value: serde_json::Value| {
        let request: GroupLassoRequest = serde_json::from_value(value).unwrap();
        fit_group_lasso(
            &plan,
            &base.population,
            &policy,
            &request,
            Default::default(),
        )
        .unwrap_err()
        .to_string()
    };
    assert!(
        refused(json!({"groups": [{"id": "g", "parameters": ["CL"]}], "lambda": 1.0}))
            .contains("not a free real-domain fixed effect")
    );
    assert!(
        refused(json!({"groups": [{"id": "a", "parameters": [ids[0]]},
                                      {"id": "b", "parameters": [ids[0]]}], "lambda": 1.0}))
        .contains("in two groups")
    );
}

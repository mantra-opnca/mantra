//! Projection predictive selection on a draw bank (`docs/postre.md` section 7c): the reference
//! arms, the forward path by the projection's divergence, the size by subject-fold
//! cross-validation against the reference, and the report's invariance to the thread count.

mod support;

use mantra_fit::posterior_sampling::nuts::Potential;
use mantra_model::RuntimePolicy;
use mantra_postre::individual::{build_individual_bank, IndividualObjective};
use mantra_postre::methods::{prepare_individual, Prepared};
use mantra_postre::projpred::{horseshoe_potential, projpred, ProjpredRequest};
use mantra_postre::request::PostreRequest;
use mantra_postre::BankInputs;
use serde_json::json;
use support::base;

fn request(draws: usize) -> PostreRequest {
    let group = |parameter: &str, covariate: &str, reference: f64| {
        json!({"individual_parameter": parameter, "covariate": covariate,
               "entry": "multiplicative", "chart": {"kind": "log"},
               "forms": [{"kind": "linear", "reference": reference}]})
    };
    serde_json::from_value(json!({
        "schema_version": "mantra.postre-request/v1alpha1",
        "bank": {"axes": ["CL", "V", "Ka"],
                 "design": {"kind": "importance_draws", "draws": draws},
                 "seed": 318},
        "candidates": {"groups": [group("CL_i", "WT", 70.0), group("V_i", "AGE", 40.0)]}
    }))
    .unwrap()
}

fn prepared(draws: usize, threads: Option<usize>) -> Prepared {
    let base = base();
    let population = base.population.clone();
    let policy = RuntimePolicy {
        num_threads: threads,
        ..RuntimePolicy::default()
    };
    let request = request(draws);
    let bank = build_individual_bank(
        &BankInputs {
            package: &base.package,
            fit: (&base.fit).into(),
            population: &population,
            policy: &policy,
            parent: None,
        },
        &request,
    )
    .unwrap();
    prepare_individual(
        &bank,
        &base.fit.model,
        &population,
        &request,
        "projpred",
        mantra_types::ReductionOrder::OrderedLeftFold,
    )
    .unwrap()
}

/// The selection through the bank's redraw rounds, as `mantra postre projpred` runs it: the full
/// model's fit is followed on each round's bank and starts the reference's.
fn run(
    draws: usize,
    settings: &ProjpredRequest,
    threads: Option<usize>,
) -> mantra_postre::projpred::ProjpredReport {
    let base = base();
    let (population, _) = support::signal_population();
    let policy = RuntimePolicy {
        num_threads: threads,
        ..RuntimePolicy::default()
    };
    let inputs = BankInputs {
        package: &base.package,
        fit: (&base.fit).into(),
        population: &population,
        policy: &policy,
        parent: None,
    };
    let request = request(draws);
    let bank = build_individual_bank(&inputs, &request).unwrap();
    let (report, _, _) = mantra_postre::follow::with_redraws(
        &inputs,
        bank,
        &base.fit.model,
        &population,
        &request,
        "projpred",
        mantra_types::ReductionOrder::OrderedLeftFold,
        request.bank.redraw_rounds(),
        Some((8, 500)),
        |prepared, redraws| {
            let mut report = projpred(prepared, settings, threads)?;
            report.redraws = redraws.to_vec();
            Ok((report.tails.clone(), report))
        },
    )
    .unwrap();
    report
}

fn settings(reference: serde_json::Value) -> ProjpredRequest {
    serde_json::from_value(json!({
        "reference": reference, "seed": 7, "fold_seed": 3, "folds": 4,
        "draws": 120, "search_draws": 12, "prediction_draws": 40
    }))
    .unwrap()
}

/// A Gaussian reference: the path adds the group the weights were built to carry first, the
/// divergence falls to zero at the full structure, whose projected draws are the reference's own
/// (so its held-out score is the reference's), and the report is the same at every thread count.
#[test]
#[ignore = "heavy: run with just check-heavy"]
fn the_path_follows_the_divergence_and_the_full_structure_is_the_reference() {
    let settings = settings(json!({"kind": "gaussian", "scale": 1.0}));
    let report = run(2000, &settings, Some(1));
    eprintln!("{}", serde_json::to_string_pretty(&report).unwrap());
    assert!(report.failures.is_empty(), "{:?}", report.failures);
    assert_eq!(report.objective, "ImportanceRecycledMarginalContinuous");
    assert_eq!(report.reference.objective, "draw_map(gaussian_group)");
    assert!(report.reference.qualified);
    assert_eq!(report.path.len(), 3);
    assert_eq!(report.path[0].label, "base");
    assert_eq!(report.path[1].added.as_deref(), Some("CL_i~WT"));
    assert_eq!(report.path[2].structure, vec![1, 1]);
    let divergence: Vec<f64> = report
        .path
        .iter()
        .map(|step| step.mean_divergence.unwrap())
        .collect();
    assert!(divergence[0] > divergence[1] && divergence[1] > divergence[2]);
    assert!(divergence[2] < 1e-8, "{divergence:?}");
    assert!(report.path[2].held_out_difference.unwrap().abs() < 1e-6);
    assert!(report.path.iter().all(|step| step.held_out_score.is_some()));
    // The selected size is the smallest within its paired standard error of the reference.
    let size = report.selected_size.unwrap();
    let gate = report.reference_gate.as_ref().unwrap();
    if gate.passed {
        for step in &report.path[..size] {
            assert!(step.held_out_difference.unwrap() > step.held_out_difference_se.unwrap());
        }
        let chosen = &report.path[size];
        assert!(chosen.held_out_difference.unwrap() <= chosen.held_out_difference_se.unwrap());
    } else {
        assert_eq!(size, 0);
    }
    assert_eq!(
        report.projected.len(),
        report.path[size].coefficients,
        "one projected coefficient per column of the selected structure"
    );
    let again = run(2000, &settings, Some(8));
    assert_eq!(
        serde_json::to_string(&report).unwrap(),
        serde_json::to_string(&again).unwrap()
    );
}

/// An ARD reference's scales satisfy the evidence's fixed point, and a cross-validated scale is
/// the grid's lowest held-out score.
#[test]
#[ignore = "heavy: run with just check-heavy"]
fn the_ard_and_cross_validated_references_set_their_scales_from_the_bank() {
    let report = run(2000, &settings(json!({"kind": "ard"})), None);
    eprintln!("{:#?}", report.reference);
    assert!(report.failures.is_empty(), "{:?}", report.failures);
    assert_eq!(report.reference.objective, "draw_map(ard_group)");
    // At the evidence's fixed point each group's scale is its standardized coefficient's size
    // over the root of how much of it the bank determines.
    for (g, group) in report.reference.group_scales.iter().enumerate() {
        let column: Vec<f64> = report.dictionary.groups[g].forms[0]
            .columns
            .iter()
            .map(|row| row[0])
            .collect();
        let n = column.len() as f64;
        let mean = column.iter().sum::<f64>() / n;
        let sd = (column.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
        let standardized = sd * report.reference.point[g];
        let (scale, determined) = (group.scale.unwrap(), group.determined.unwrap());
        assert!(determined > 0.0 && determined <= 1.0, "{group:?}");
        assert!(
            scale < 1.0,
            "the evidence narrows the initial scale: {group:?}"
        );
        assert!(
            (scale * scale * determined - standardized * standardized).abs()
                < 1e-3 * standardized * standardized,
            "{group:?}: standardized coefficient {standardized}"
        );
    }
    assert!(
        report.reference.qualified,
        "{:?}",
        report.reference.unqualified_because
    );
    assert!(report.reference.ard_rounds.unwrap() > 1);

    let report = run(
        2000,
        &settings(json!({"kind": "cv_gaussian", "scales": [0.01, 0.3, 3.0]})),
        None,
    );
    eprintln!("{:#?}", report.reference);
    assert!(report.failures.is_empty(), "{:?}", report.failures);
    let grid = &report.reference.scale_grid;
    assert_eq!(grid.len(), 3);
    let best = grid
        .iter()
        .min_by(|a, b| {
            a.held_out_score
                .unwrap()
                .total_cmp(&b.held_out_score.unwrap())
        })
        .unwrap();
    assert_eq!(report.reference.group_scales[0].scale, Some(best.scale));
    assert!(!report.fold_leakage.is_empty());
}

/// The horseshoe's potential, with its prior on the coordinates after the coefficients, has the
/// gradient of its value.
#[test]
fn the_horseshoe_potential_has_the_gradient_of_its_value() {
    let prepared = prepared(400, None);
    let bank = prepared.individual.as_ref().unwrap();
    let full = prepared.dictionary.full();
    let objective = IndividualObjective::new(
        bank,
        &prepared.dictionary,
        &full,
        mantra_types::ReductionOrder::OrderedLeftFold,
    );
    let nuisance = objective.dimension() - 2;
    let potential = horseshoe_potential(&objective, vec![0.4, 0.2], 0.5, 2.0)
        .with_nuisance_prior(vec![0.7; nuisance], objective.start()[2..].to_vec());
    let mut q = vec![0.3, -0.2];
    q.extend(
        objective.start()[2..]
            .iter()
            .enumerate()
            .map(|(k, v)| v + 0.01 * (k as f64 - 2.0)),
    );
    q.extend([-0.4, 0.2, -0.3]);
    assert_eq!(q.len(), potential.dimension());
    let (_, gradient) = potential.potential_with_gradient(&q).unwrap();
    for k in 0..q.len() {
        let h = 1e-5;
        let (mut up, mut down) = (q.clone(), q.clone());
        up[k] += h;
        down[k] -= h;
        let fd = (potential.potential_with_gradient(&up).unwrap().0
            - potential.potential_with_gradient(&down).unwrap().0)
            / (2.0 * h);
        assert!(
            (fd - gradient[k]).abs() < 1e-5 * (1.0 + fd.abs()),
            "coordinate {k}: {fd} against {}",
            gradient[k]
        );
    }
}

/// The horseshoe reference runs through the folds to a report.
#[test]
#[ignore = "heavy: run with just check-heavy"]
fn the_horseshoe_reference_samples_the_bank() {
    let report = run(
        400,
        &settings(
            json!({"kind": "horseshoe", "global_scale": 0.5, "slab_scale": 2.0,
                         "chains": 2, "warmup": 150, "samples_per_chain": 150}),
        ),
        None,
    );
    eprintln!("{:#?}", report.reference);
    eprintln!("{:?}", report.failures);
    assert_eq!(
        report.reference.objective,
        "draw_posterior(grouped_regularized_horseshoe)"
    );
    assert_eq!(report.reference.point_kind, "posterior_mean");
    assert_eq!(report.reference.diagnostics.len(), 2);
    assert!(report.reference.draws > 0);
}

#[test]
fn a_request_is_validated_and_a_marginal_bank_is_refused_by_name() {
    let bad: ProjpredRequest = serde_json::from_value(json!({
        "reference": {"kind": "gaussian", "scale": 0.0}, "seed": 1, "fold_seed": 1
    }))
    .unwrap();
    assert!(bad.validate().unwrap_err().to_string().contains("positive"));
    let no_scale: ProjpredRequest = serde_json::from_value(json!({
        "reference": {"kind": "gaussian", "scale": 1.0}, "seed": 1, "fold_seed": 1,
        "omega_scale": null
    }))
    .unwrap();
    assert_eq!(no_scale.omega_scale, None);
    assert!(no_scale.validate().is_ok());
    assert_eq!(settings(json!({"kind": "ard"})).omega_scale, Some(1.0));
    let one_fold: ProjpredRequest = serde_json::from_value(json!({
        "reference": {"kind": "gaussian", "scale": 1.0}, "seed": 1, "fold_seed": 1, "folds": 1
    }))
    .unwrap();
    assert!(one_fold
        .validate()
        .unwrap_err()
        .to_string()
        .contains("two subject folds"));
    let mut marginal = prepared(400, None);
    marginal.individual = None;
    let error = projpred(
        &marginal,
        &settings(json!({"kind": "gaussian", "scale": 1.0})),
        None,
    )
    .unwrap_err();
    assert!(error.to_string().contains("draw bank"), "{error}");
}

/// Settings small enough for every commit: the properties below hold at any size.
fn light(reference: serde_json::Value) -> ProjpredRequest {
    serde_json::from_value(json!({
        "reference": reference, "seed": 7, "fold_seed": 3, "folds": 4,
        "draws": 24, "search_draws": 6, "prediction_draws": 8
    }))
    .unwrap()
}

/// The properties of the path that do not depend on its size: it is nested from the base to the
/// full structure, the divergence falls along it to zero at the full structure (whose projection
/// is the reference itself, so its held-out score is the reference's), every step is scored on
/// the folds, and the report is the same at one thread and at eight.
#[test]
fn a_small_gaussian_path_is_nested_and_ends_at_the_reference() {
    let settings = light(json!({"kind": "gaussian", "scale": 1.0}));
    let report = run(300, &settings, Some(1));
    assert!(report.failures.is_empty(), "{:?}", report.failures);
    assert_eq!(report.objective, "ImportanceRecycledMarginalContinuous");
    assert_eq!(report.reference.objective, "draw_map(gaussian_group)");
    assert_eq!(report.reference.point_kind, "mode");
    assert_eq!(report.path.len(), 3);
    assert_eq!(report.path[0].structure, vec![0, 0]);
    assert_eq!(report.path[0].added, None);
    assert_eq!(report.path[1].structure.iter().sum::<usize>(), 1);
    assert_eq!(report.path[2].structure, vec![1, 1]);
    let divergence: Vec<f64> = report
        .path
        .iter()
        .map(|step| step.mean_divergence.unwrap())
        .collect();
    assert!(
        divergence[0] > divergence[1] && divergence[1] > divergence[2],
        "{divergence:?}"
    );
    assert!(divergence[2] < 1e-8, "{divergence:?}");
    assert!(report.path[2].held_out_difference.unwrap().abs() < 1e-6);
    assert!(report.path.iter().all(|step| step.held_out_score.is_some()));
    let size = report.selected_size.unwrap();
    assert_eq!(report.projected.len(), report.path[size].coefficients);
    let again = run(300, &settings, Some(8));
    assert_eq!(
        serde_json::to_string(&report).unwrap(),
        serde_json::to_string(&again).unwrap()
    );
}

/// The ARD arm reports one scale per group with the share of it the bank determines, and the
/// cross-validated arm takes the grid's best held-out scale for every group.
#[test]
fn small_ard_and_cross_validated_references_report_their_scales() {
    let report = run(300, &light(json!({"kind": "ard"})), None);
    assert!(report.failures.is_empty(), "{:?}", report.failures);
    assert_eq!(report.reference.objective, "draw_map(ard_group)");
    assert_eq!(report.reference.group_scales.len(), 2);
    for group in &report.reference.group_scales {
        let determined = group.determined.unwrap();
        assert!(determined > 0.0 && determined <= 1.0, "{group:?}");
        assert!(group.scale.unwrap() > 0.0);
    }
    assert!(report.reference.ard_rounds.unwrap() >= 1);
    assert_eq!(report.path.len(), 3);

    // One subject held out at a time: the eight subjects' draws then hold every training mode.
    let mut settings = light(json!({"kind": "cv_gaussian", "scales": [0.01, 0.3, 3.0]}));
    settings.folds = 8;
    let report = run(300, &settings, None);
    assert!(report.failures.is_empty(), "{:?}", report.failures);
    let grid = &report.reference.scale_grid;
    assert_eq!(
        grid.iter().map(|point| point.scale).collect::<Vec<_>>(),
        vec![0.01, 0.3, 3.0]
    );
    // A scale whose training mode leaves a held-out subject's draws has no score and says why;
    // the chosen scale is the best of those that have one.
    for point in grid {
        assert_eq!(point.held_out_score.is_none(), !point.failures.is_empty());
        for failure in &point.failures {
            assert!(
                failure.contains("has no term at the training mode"),
                "{failure}"
            );
        }
    }
    let best = grid
        .iter()
        .filter(|point| point.held_out_score.is_some())
        .min_by(|a, b| {
            a.held_out_score
                .unwrap()
                .total_cmp(&b.held_out_score.unwrap())
        })
        .unwrap();
    for group in &report.reference.group_scales {
        assert_eq!(group.scale, Some(best.scale));
    }
}

/// A short horseshoe reference: its point is the posterior mean of the kept draws, one
/// diagnostic record per group coefficient, and the path is projected from its draws.
#[test]
fn a_short_horseshoe_reference_reaches_a_report() {
    let mut settings = light(
        json!({"kind": "horseshoe", "global_scale": 0.5, "slab_scale": 2.0,
               "chains": 2, "warmup": 8, "samples_per_chain": 8}),
    );
    settings.folds = 2;
    let report = run(120, &settings, None);
    eprintln!("{:?}", report.failures);
    assert_eq!(
        report.reference.objective,
        "draw_posterior(grouped_regularized_horseshoe)"
    );
    assert_eq!(report.reference.point_kind, "posterior_mean");
    assert_eq!(report.reference.diagnostics.len(), 2);
    assert!(report.reference.draws > 0 && report.reference.draws <= 16);
    assert_eq!(report.path[0].label, "base");
}

/// The declared shrinkage families a sampled reference reads (issue #379).
fn shrinkage_families() -> Vec<serde_json::Value> {
    vec![
        json!({"kind": "regularized_horseshoe",
               "global": {"kind": "half_cauchy", "scale": 0.5},
               "local": {"kind": "half_cauchy", "scale": 1.0},
               "slab": {"kind": "student_t", "df": 3.0, "scale": 0.5}}),
        json!({"kind": "regularized_horseshoe",
               "global": {"kind": "half_normal", "scale": 0.5},
               "local": {"kind": "fixed", "value": 1.0},
               "slab": {"kind": "fixed", "scale": 2.0}}),
        json!({"kind": "bayesian_group_lasso",
               "rate": {"kind": "gamma", "shape": 2.0, "rate": 0.5}}),
        json!({"kind": "bayesian_group_lasso",
               "rate": {"kind": "prior",
                        "distribution": {"kind": "lognormal", "mu": 0.5, "sigma": 0.5}}}),
    ]
}

/// Fails under: a pull-back through the scales that drops a hyperparameter, or a hyperprior
/// without its Jacobian.
#[test]
fn a_declared_shrinkage_potential_has_the_gradient_of_its_value() {
    use mantra_postre::projpred::ShrinkagePotential;
    let prepared = prepared(400, None);
    let bank = prepared.individual.as_ref().unwrap();
    let full = prepared.dictionary.full();
    let objective = IndividualObjective::new(
        bank,
        &prepared.dictionary,
        &full,
        mantra_types::ReductionOrder::OrderedLeftFold,
    );
    let nuisance = objective.dimension() - 2;
    for family in shrinkage_families() {
        let potential = ShrinkagePotential::new(
            &objective,
            vec![0.4, 0.2],
            serde_json::from_value(family.clone()).unwrap(),
        )
        .unwrap()
        .with_nuisance_prior(vec![0.7; nuisance], objective.start()[2..].to_vec());
        let mut q = vec![0.3, -0.2];
        q.extend(
            objective.start()[2..]
                .iter()
                .enumerate()
                .map(|(k, v)| v + 0.01 * (k as f64 - 2.0)),
        );
        let auxiliary = potential.dimension() - q.len();
        q.extend((0..auxiliary).map(|j| -0.4 + 0.3 * j as f64));
        let (_, gradient) = potential.potential_with_gradient(&q).unwrap();
        for k in 0..q.len() {
            let h = 1e-5;
            let (mut up, mut down) = (q.clone(), q.clone());
            up[k] += h;
            down[k] -= h;
            let fd = (potential.potential_with_gradient(&up).unwrap().0
                - potential.potential_with_gradient(&down).unwrap().0)
                / (2.0 * h);
            assert!(
                (fd - gradient[k]).abs() < 1e-5 * (1.0 + fd.abs()),
                "{family}: coordinate {k}: {fd} against {}",
                gradient[k]
            );
        }
        // The state of an argument maps back to it.
        let x = potential.argument(&q).unwrap();
        let again = potential.state(&x, potential.auxiliary(&q)).unwrap();
        for (a, b) in again.iter().zip(&q) {
            assert!((a - b).abs() < 1e-12, "{family}");
        }
    }
}

/// The shared prior with half-Cauchy scales and a fixed slab is the existing horseshoe arm's
/// density: the two potentials differ by the half-Cauchys' normalizer alone, at every point.
///
/// Fails under: either implementation drifting from the other in a scale, a unit or a Jacobian.
#[test]
fn the_shared_prior_is_the_existing_horseshoe_up_to_its_normalizer() {
    use mantra_postre::projpred::ShrinkagePotential;
    let prepared = prepared(400, None);
    let bank = prepared.individual.as_ref().unwrap();
    let full = prepared.dictionary.full();
    let objective = IndividualObjective::new(
        bank,
        &prepared.dictionary,
        &full,
        mantra_types::ReductionOrder::OrderedLeftFold,
    );
    let existing = horseshoe_potential(&objective, vec![0.4, 0.2], 0.5, 2.0);
    let shared = ShrinkagePotential::new(
        &objective,
        vec![0.4, 0.2],
        serde_json::from_value(json!({"kind": "regularized_horseshoe",
            "global": {"kind": "half_cauchy", "scale": 0.5},
            "local": {"kind": "half_cauchy", "scale": 1.0},
            "slab": {"kind": "fixed", "scale": 2.0}}))
        .unwrap(),
    )
    .unwrap();
    assert_eq!(existing.dimension(), shared.dimension());
    // Three half-Cauchys: tau's with scale 0.5 and one per group with scale 1.
    let pi = std::f64::consts::PI;
    let normalizer =
        -mantra_types::math::ln(2.0 / (pi * 0.5)) - 2.0 * mantra_types::math::ln(2.0 / pi);
    for shift in [0.0, 0.02, -0.03] {
        let mut q = vec![0.3 + shift, -0.2 - shift];
        q.extend(
            objective.start()[2..]
                .iter()
                .enumerate()
                .map(|(k, v)| v + 0.01 * (k as f64 - 2.0)),
        );
        q.extend([-0.4 + shift, 0.2 - shift, -0.3 + 0.5 * shift]);
        let (a, da) = existing.potential_with_gradient(&q).unwrap();
        assert!(a.is_finite(), "a point the bank's draws cover");
        let (b, db) = shared.potential_with_gradient(&q).unwrap();
        assert!(
            (b - a - normalizer).abs() < 1e-10 * a.abs().max(1.0),
            "{b} against {a} + {normalizer}"
        );
        for (x, y) in da.iter().zip(&db) {
            assert!((x - y).abs() < 1e-9 * x.abs().max(1.0), "{x} against {y}");
        }
    }
}

/// A short reference under each declared family reaches a report that names the family,
/// summarizes its hyperparameters and each group's shrinkage, and says what the nuisance
/// coordinates were; and the report is the same at every thread count.
///
/// Fails under: hyperparameters left out of the record or the qualification, or a reference that
/// depends on the thread count.
#[test]
fn a_short_declared_shrinkage_reference_reaches_a_report() {
    for (family, hyperparameters) in shrinkage_families().into_iter().zip([4, 1, 3, 3]) {
        let name = family["kind"].as_str().unwrap().to_string();
        let mut settings = light(json!({"kind": "shrinkage", "prior": family,
               "chains": 2, "warmup": 8, "samples_per_chain": 8}));
        settings.folds = 2;
        settings.retain_reference_draws = true;
        let report = run(120, &settings, None);
        let reference = &report.reference;
        let retained = reference.retained.as_ref().unwrap();
        assert_eq!(retained.draws.len(), reference.draws);
        assert_eq!(retained.auxiliary.len(), reference.draws);
        assert_eq!(retained.hyperparameters.len(), hyperparameters);
        assert!(retained
            .draws
            .iter()
            .all(|x| x.len() == retained.labels.len()));
        // The point is the posterior mean of every draw, so the kept draws lie about it.
        assert!(retained
            .auxiliary
            .iter()
            .all(|a| a.len() == hyperparameters));
        assert_eq!(reference.objective, format!("draw_posterior({name})"));
        assert_eq!(reference.point_kind, "posterior_mean");
        assert_eq!(reference.diagnostics.len(), 2);
        assert_eq!(reference.hyperparameters.len(), hyperparameters, "{name}");
        assert_eq!(reference.shrinkage.len(), 2);
        for group in &reference.shrinkage {
            assert!(group.kappa_mean > 0.0 && group.kappa_mean < 1.0);
            assert!(group.scale_q05 <= group.scale_mean.max(group.scale_q95));
        }
        assert!(reference.nuisance.as_ref().unwrap().contains("residual"));
        // Sixteen draws cannot meet the rule: unqualified, and it says why.
        assert!(!reference.qualified);
        assert!(reference.draws > 0 && reference.draws <= 16);
        assert_eq!(report.path[0].label, "base");
        if hyperparameters == 4 {
            let one = serde_json::to_string(&run(120, &settings, Some(1))).unwrap();
            let eight = serde_json::to_string(&run(120, &settings, Some(8))).unwrap();
            assert_eq!(one, eight);
        }
        if hyperparameters == 1 {
            // `reference_only`: a reference of the same family on the same coefficients, and
            // nothing after it. (Its numbers are its own: the bank is redrawn only where this
            // reference's fit stalled, not where a fold's did.)
            settings.reference_only = true;
            let alone = run(120, &settings, None);
            assert_eq!(alone.reference.objective, report.reference.objective);
            assert_eq!(alone.reference.labels, report.reference.labels);
            assert_eq!(
                alone.reference.retained.as_ref().unwrap().draws.len(),
                alone.reference.draws
            );
            assert!(alone.path.is_empty() && alone.selected_size.is_none());
            assert!(alone.note.contains("reference_only"));
        }
    }
}

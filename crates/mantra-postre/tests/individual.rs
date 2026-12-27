//! The draw bank (issue #318, `docs/postre.md` section 5b): importance draws of each subject's
//! individual parameters with their exact observation terms, reweighted at any locations, Omega
//! and covariate map. The objective's gradient and Hessian are the derivatives of its value, the
//! base structure's fit on it lands at the base fit (the importance estimand's optimum, a short
//! way from the Laplace one), and the bank is the same at every thread count.

mod support;

use mantra_model::RuntimePolicy;
use mantra_postre::individual::{build_individual_bank, IndividualBank, IndividualObjective};
use mantra_postre::methods::{fit_structure, prepare_individual};
use mantra_postre::request::PostreRequest;
use mantra_postre::BankInputs;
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
             "chart": {"kind": "log"}, "forms": [{"kind": "linear", "reference": 70.0}]}
        ]}
    }))
    .unwrap()
}

fn bank(threads: Option<usize>) -> IndividualBank {
    let base = base();
    build_individual_bank(
        &BankInputs {
            package: &base.package,
            fit: (&base.fit).into(),
            population: &base.population,
            policy: &RuntimePolicy {
                num_threads: threads,
                ..RuntimePolicy::default()
            },
            parent: None,
        },
        &request(),
    )
    .unwrap()
}

fn prepared(bank: &IndividualBank) -> mantra_postre::methods::Prepared {
    let base = base();
    prepare_individual(
        bank,
        &base.fit.model,
        &base.population,
        &request(),
        "stepwise",
        mantra_types::ReductionOrder::OrderedLeftFold,
    )
    .unwrap()
}

#[test]
fn the_objectives_gradient_and_hessian_are_the_derivatives_of_its_value() {
    let bank = bank(None);
    assert!(bank.checks.passed, "{:#?}", bank.checks);
    eprintln!("{:#?}", bank.checks);
    // The importance estimate of the exact marginal is near the Laplace objective at the base fit.
    let difference = bank.checks.base_estimate.unwrap() - bank.checks.base_laplace;
    assert!(difference.abs() < 1.0, "{difference}");
    let prepared = prepared(&bank);
    let with_wt = vec![1];
    let objective = IndividualObjective::new(
        &bank,
        &prepared.dictionary,
        &with_wt,
        mantra_types::ReductionOrder::OrderedLeftFold,
    );
    let mut x = objective.start();
    // Away from the base fit on every coordinate, so no derivative is trivially zero.
    for (k, value) in x.iter_mut().enumerate() {
        *value += 0.02 * ((k % 3) as f64 - 1.0) + 0.01;
    }
    let at = objective.evaluate(&x).unwrap();
    let h = 1e-5;
    for j in 0..x.len() {
        let mut plus = x.clone();
        plus[j] += h;
        let mut minus = x.clone();
        minus[j] -= h;
        let a = objective.evaluate(&plus).unwrap();
        let b = objective.evaluate(&minus).unwrap();
        let slope = (a.value - b.value) / (2.0 * h);
        assert!(
            (at.gradient[j] - slope).abs() < 1e-6 * (1.0 + slope.abs()),
            "gradient {j}: {} against {slope}",
            at.gradient[j]
        );
        for k in 0..x.len() {
            let curve = (a.gradient[k] - b.gradient[k]) / (2.0 * h);
            assert!(
                (at.hessian[k][j] - curve).abs() < 1e-5 * (1.0 + curve.abs()),
                "hessian ({k}, {j}): {} against {curve}",
                at.hessian[k][j]
            );
        }
    }
}

#[test]
fn the_base_structures_fit_lands_at_the_base_fit() {
    let bank = bank(None);
    let prepared = prepared(&bank);
    let none = vec![0];
    let start = prepared.start(&none, None, &none);
    let fit = fit_structure(
        prepared.objective(&none).as_ref(),
        &start,
        200,
        Some(&prepared),
    )
    .unwrap();
    let summary = &base()
        .fit
        .uncertainty
        .as_ref()
        .unwrap()
        .coordinate_matrix_summary;
    for value in &fit.shared {
        let k = summary
            .parameters
            .iter()
            .position(|label| *label == value.coordinate)
            .unwrap();
        let se = summary.covariance.as_ref().unwrap()[k][k].sqrt();
        let shift = (value.value - value.base) / se;
        eprintln!("{}: {shift:.3} SE", value.coordinate);
        assert!(shift.abs() < 0.5, "{}: {shift} SE", value.coordinate);
    }
}

#[test]
fn the_bank_is_the_same_at_every_thread_count() {
    let one = serde_json::to_vec(&bank(Some(1)).subjects).unwrap();
    let eight = serde_json::to_vec(&bank(Some(8)).subjects).unwrap();
    assert_eq!(one, eight);
}

/// A redraw appends draws from a proposal at the subject's posterior and reweights every draw
/// of that subject against the mixture of its proposals. The estimate is unbiased either way, so
/// the objective moves only by Monte Carlo error (a wrong mixture density, such as the new
/// draws kept at their own proposal's `ln q`, moves it by the log of the share), while the
/// redrawn subject's effective sample size grows; and the redraw is the same at every thread
/// count.
#[test]
fn a_redraw_keeps_the_estimate_and_adds_coverage() {
    use mantra_postre::individual::redraw_subjects;
    let bank = bank(None);
    let prepared = prepared(&bank);
    let none = vec![0];
    let objective = IndividualObjective::new(
        &bank,
        &prepared.dictionary,
        &none,
        mantra_types::ReductionOrder::OrderedLeftFold,
    );
    let x = objective.start();
    let before = objective.evaluate(&x).unwrap().value;
    let check = objective.pareto_check(&x);
    // No subject is over the threshold at the base fit; take the two with the smallest effective
    // sample sizes and redraw them at their posteriors as if they were.
    let diagnostics = objective.diagnostics(&x);
    let mut order: Vec<usize> = (0..diagnostics.len()).collect();
    order.sort_by(|&a, &b| diagnostics[a].0.partial_cmp(&diagnostics[b].0).unwrap());
    assert!(check.over.is_empty(), "{check:#?}");
    let tails: Vec<_> = order[..2]
        .iter()
        .map(|&i| {
            // The moments come from the same weights the check reads.
            let mut probe = bank.clone();
            probe.checks.pareto_k_threshold = f64::NEG_INFINITY;
            let all = IndividualObjective::new(
                &probe,
                &prepared.dictionary,
                &none,
                mantra_types::ReductionOrder::OrderedLeftFold,
            )
            .pareto_check(&x);
            all.over.into_iter().find(|t| t.index == i).unwrap()
        })
        .collect();
    let redraw = |threads: Option<usize>| {
        let base = base();
        redraw_subjects(
            &BankInputs {
                package: &base.package,
                fit: (&base.fit).into(),
                population: &base.population,
                policy: &RuntimePolicy {
                    num_threads: threads,
                    ..RuntimePolicy::default()
                },
                parent: None,
            },
            &bank,
            &tails,
            1,
        )
        .unwrap()
    };
    let redrawn = redraw(Some(8));
    assert_eq!(
        serde_json::to_vec(&redrawn.subjects).unwrap(),
        serde_json::to_vec(&redraw(Some(1)).subjects).unwrap()
    );
    assert_ne!(redrawn.digest, bank.digest);
    let after_objective = IndividualObjective::new(
        &redrawn,
        &prepared.dictionary,
        &none,
        mantra_types::ReductionOrder::OrderedLeftFold,
    );
    let after = after_objective.evaluate(&x).unwrap().value;
    eprintln!("before {before}, after {after}");
    // Two subjects' Monte Carlo error at 2000 and 4000 draws with effective sample sizes in the
    // hundreds is a few hundredths of a nat; a wrong mixture weight is ln 2 per subject.
    assert!((after - before).abs() < 0.1, "{before} against {after}");
    let after_diagnostics = after_objective.diagnostics(&x);
    for &i in &order[..2] {
        assert_eq!(redrawn.subjects[i].draws.len(), 4000);
        assert!(
            after_diagnostics[i].0 > diagnostics[i].0,
            "subject {i}: {} against {}",
            after_diagnostics[i].0,
            diagnostics[i].0
        );
    }
}

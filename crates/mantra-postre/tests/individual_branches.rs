//! The draw bank's refusals and the paths its main tests do not take (issue #318,
//! `docs/postre.md` section 5b): what a draw bank and a redraw refuse by name; a failed draw
//! (its subject has no term, a refit) against a zero integrand (weight zero, kept in the
//! denominator); a subject whose covariate is marginalized over nodes; the weighted moments'
//! fallback; and the candidate's exact objective read at the bank's argument.

// Matrices are indexed by row and column, as their formulas are written.
#![allow(clippy::needless_range_loop)]

mod support;

use std::sync::OnceLock;

use mantra_data::{EventKind, MissingnessDeclaration, SegmentedPopulation, SeriesValue};
use mantra_model::RuntimePolicy;
use mantra_postre::individual::{
    build_individual_bank, exact_at, individual_bank_digest, redraw_subjects, DrawSupportRule,
    IndividualBank, IndividualObjective, TailSubject,
};
use mantra_postre::methods::{prepare_individual, Prepared};
use mantra_postre::request::PostreRequest;
use mantra_postre::BankInputs;
use mantra_types::math;
use serde_json::{json, Value};
use support::base;

const ORDER: mantra_types::ReductionOrder = mantra_types::ReductionOrder::OrderedLeftFold;
const DRAWS: usize = 200;

fn document(missing: Option<Value>) -> Value {
    let mut candidates = json!({"groups": [
        {"individual_parameter": "CL_i", "covariate": "WT", "entry": "multiplicative",
         "chart": {"kind": "log"}, "forms": [{"kind": "linear", "reference": 70.0}]},
        {"individual_parameter": "V_i", "covariate": "AGE", "entry": "multiplicative",
         "chart": {"kind": "log"}, "forms": [{"kind": "linear", "reference": 40.0}]}
    ]});
    if let Some(missing) = missing {
        candidates["missing"] = missing;
    }
    json!({
        "schema_version": "mantra.postre-request/v1alpha1",
        "bank": {"axes": ["CL", "V", "Ka"],
                 "design": {"kind": "importance_draws", "draws": DRAWS},
                 "seed": 318},
        "candidates": candidates
    })
}

fn request() -> PostreRequest {
    serde_json::from_value(document(None)).unwrap()
}

fn inputs<'a>(policy: &'a RuntimePolicy, population: &'a SegmentedPopulation) -> BankInputs<'a> {
    let base = base();
    BankInputs {
        package: &base.package,
        fit: (&base.fit).into(),
        population,
        policy,
        parent: None,
    }
}

/// One small draw bank of the simple population, built once.
fn bank() -> &'static IndividualBank {
    static BANK: OnceLock<IndividualBank> = OnceLock::new();
    BANK.get_or_init(|| {
        let policy = RuntimePolicy::default();
        build_individual_bank(&inputs(&policy, &base().population), &request()).unwrap()
    })
}

fn prepared() -> &'static Prepared {
    static PREPARED: OnceLock<Prepared> = OnceLock::new();
    PREPARED.get_or_init(|| {
        let base = base();
        prepare_individual(
            bank(),
            &base.fit.model,
            &base.population,
            &request(),
            "x",
            ORDER,
        )
        .unwrap()
    })
}

/// `-ln((1/K) sum_k exp(l_k - ln q_k) N(phi_k; mu, L L'))` of subject `i` at the base fit, by its
/// own arithmetic: a draw with no observation term adds nothing to the sum and stays in `K`.
fn base_term(bank: &IndividualBank, i: usize) -> f64 {
    let subject = &bank.subjects[i];
    let q = bank.effects.len();
    let lower = bank.omega.lower(q, &bank.omega.base);
    let log_determinant: f64 = (0..q).map(|a| math::ln(lower[a][a])).sum();
    let mut total = 0.0;
    for (k, phi) in subject.draws.iter().enumerate() {
        let Some(l) = subject.log_likelihood[k] else {
            continue;
        };
        // Forward substitution: `r = L^-1 (phi - mu)`.
        let mut r = vec![0.0; q];
        for a in 0..q {
            let sum: f64 = (0..a).map(|b| lower[a][b] * r[b]).sum();
            r[a] = (phi[a] - subject.location[a] - sum) / lower[a][a];
        }
        let quadratic: f64 = r.iter().map(|v| v * v).sum();
        let log_normal = -0.5 * quadratic
            - log_determinant
            - 0.5 * q as f64 * math::ln(2.0 * std::f64::consts::PI);
        total += math::exp(l - subject.log_proposal[k] + log_normal);
    }
    -math::ln(total / subject.draws.len() as f64)
}

#[test]
fn a_draw_bank_refuses_what_it_cannot_hold_by_name() {
    let base = base();
    let policy = RuntimePolicy::default();
    let refused = |edit: &dyn Fn(&mut Value)| {
        let mut document = document(None);
        edit(&mut document);
        let request: PostreRequest = serde_json::from_value(document).unwrap();
        build_individual_bank(&inputs(&policy, &base.population), &request)
            .unwrap_err()
            .to_string()
    };
    let why = refused(&|d| {
        d["bank"]["design"] = json!({"kind": "sobol_covariance", "points_per_scramble": 16,
                                     "scrambles": 2, "diagnostic_scrambles": 0, "inflation": 2.0});
    });
    assert!(
        why.contains("a draw bank needs an `importance_draws` design"),
        "{why}"
    );
    let why = refused(&|d| d["bank"]["augmentation"] = json!({"scrambles": 1}));
    assert!(
        why.contains("drawn whole; it takes no parent or augmentation"),
        "{why}"
    );
    let why = refused(&|d| d["bank"]["shared"] = json!({"coordinates": {"kind": "all"}}));
    assert!(why.contains("it has no shared axes"), "{why}");
    let why = refused(&|d| d["bank"]["axes"] = json!(["CL", "V", "CL"]));
    assert!(why.contains("bank axis `CL` is named twice"), "{why}");
    // Every effect's location is an axis: the one left out is named with the axes given.
    let why = refused(&|d| d["bank"]["axes"] = json!(["CL", "V"]));
    assert!(
        why.contains("needs every random effect's location as an axis; `ETA_KA` has none"),
        "{why}"
    );
    assert!(why.contains(r#"["CL", "V"]"#), "{why}");
    // A subject the base fit did not evaluate has no mode to draw at.
    let mut fit = base.fit.clone();
    let dropped = fit.population_evaluation.subjects.remove(2);
    let why = build_individual_bank(
        &BankInputs {
            package: &base.package,
            fit: (&fit).into(),
            population: &base.population,
            policy: &policy,
            parent: None,
        },
        &request(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        why.contains(&format!(
            "subject {} has no evaluation in the base fit",
            dropped.subject.0
        )),
        "{why}"
    );
}

/// The tail of subject `i` at the base fit, as a redraw is given it.
fn tail(bank: &IndividualBank, i: usize) -> TailSubject {
    let prepared = prepared();
    let objective = IndividualObjective::new(bank, &prepared.dictionary, &[0, 0], ORDER);
    objective
        .posterior_of(&objective.start(), &[i])
        .pop()
        .unwrap()
}

#[test]
fn a_redraw_refuses_a_round_a_fit_or_a_subject_that_is_not_the_banks() {
    let base = base();
    let bank = bank();
    let policy = RuntimePolicy::default();
    let inputs = inputs(&policy, &base.population);
    let first = tail(bank, 1);
    let refused = |bank: &IndividualBank, tails: &[TailSubject], round: usize| {
        redraw_subjects(&inputs, bank, tails, round)
            .unwrap_err()
            .to_string()
    };
    let why = refused(bank, std::slice::from_ref(&first), 0);
    assert!(
        why.contains("round 0 is the bank's first proposal"),
        "{why}"
    );
    let mut other = bank.clone();
    other.pins.fitted_package_semantic_hash = "sha256:another-fit".into();
    let why = refused(&other, std::slice::from_ref(&first), 1);
    assert!(
        why.contains("the fit given is not the fit the draw bank was drawn from"),
        "{why}"
    );
    // A tail names its subject and its place; either one wrong is refused.
    let mut misplaced = first.clone();
    misplaced.index = 2;
    let why = refused(bank, &[misplaced], 1);
    assert!(
        why.contains(&format!(
            "subject `{}` is not at index 2 of the draw bank",
            first.subject
        )),
        "{why}"
    );
    let mut beyond = first.clone();
    beyond.index = bank.subjects.len();
    assert!(refused(bank, &[beyond], 1).contains("is not at index 8 of the draw bank"));
    // A round's stream is a subject's once.
    let once = redraw_subjects(&inputs, bank, std::slice::from_ref(&first), 1).unwrap();
    let why = refused(&once, std::slice::from_ref(&first), 1);
    assert!(
        why.contains(&format!(
            "subject `{}` already has a redraw in round 1",
            first.subject
        )),
        "{why}"
    );
    // The next round appends to it: three proposals' draws, the first two rounds' kept.
    let twice = redraw_subjects(&inputs, &once, std::slice::from_ref(&first), 2).unwrap();
    assert_eq!(twice.subjects[1].draws.len(), 3 * DRAWS);
    assert_eq!(twice.subjects[1].draws[..2 * DRAWS], once.subjects[1].draws);
    assert_eq!(
        twice.subjects[1]
            .redraws
            .iter()
            .map(|r| r.round)
            .collect::<Vec<_>>(),
        vec![1, 2]
    );
    // A subject the population given does not hold cannot be evaluated at new draws.
    let mut fewer = base.population.clone();
    fewer.subjects.retain(|s| s.subject.0 != first.subject);
    let why = redraw_subjects(
        &self::inputs(&policy, &fewer),
        bank,
        std::slice::from_ref(&first),
        1,
    )
    .unwrap_err()
    .to_string();
    assert!(
        why.contains(&format!(
            "subject `{}` is not in the population",
            first.subject
        )),
        "{why}"
    );
    // A proposal covariance with no factor is the sampler's refusal, not a draw.
    let mut flat = first.clone();
    flat.covariance = vec![vec![1.0; 3]; 3];
    let why = refused(bank, &[flat], 1);
    assert!(
        why.contains("the proposal covariance has no Cholesky factor"),
        "{why}"
    );
}

/// A subject named twice is redrawn once, at the entry with the larger Pareto `k`; the digest
/// and the checks are the redrawn bank's own.
#[test]
fn a_subject_named_twice_is_redrawn_at_its_larger_pareto_k() {
    let base = base();
    let bank = bank();
    let policy = RuntimePolicy::default();
    let inputs = inputs(&policy, &base.population);
    let mut low = tail(bank, 4);
    low.pareto_k = 0.2;
    let mut high = low.clone();
    high.pareto_k = 0.9;
    for value in &mut high.mean {
        *value += 0.05;
    }
    for tails in [
        vec![low.clone(), high.clone()],
        vec![high.clone(), low.clone()],
    ] {
        let redrawn = redraw_subjects(&inputs, bank, &tails, 3).unwrap();
        let subject = &redrawn.subjects[4];
        assert_eq!(subject.redraws.len(), 1);
        assert_eq!(subject.redraws[0].round, 3);
        assert_eq!(subject.redraws[0].centre, high.mean);
        assert_eq!(subject.redraws[0].draws, DRAWS);
        assert_eq!(subject.draws.len(), 2 * DRAWS);
        // Every other subject is as it was.
        for i in (0..bank.subjects.len()).filter(|&i| i != 4) {
            assert_eq!(redrawn.subjects[i], bank.subjects[i]);
        }
        assert_eq!(
            redrawn.digest.clone().unwrap(),
            individual_bank_digest(&redrawn).unwrap()
        );
        assert_ne!(redrawn.digest, bank.digest);
        // The first proposal's draws keep their values and take the mixture's density: at an
        // old draw the mixture is at least half the first proposal's own.
        for k in 0..DRAWS {
            assert_eq!(subject.draws[k], bank.subjects[4].draws[k]);
            assert!(
                subject.log_proposal[k] >= bank.subjects[4].log_proposal[k] - math::ln(2.0) - 1e-12
            );
        }
        assert!(redrawn.checks.passed, "{:?}", redrawn.checks);
    }
}

/// A failed draw's weight is unknown: its subject has no term, which is a refit, never a draw
/// dropped from the denominator. A zero integrand is a weight of zero that stays in it.
#[test]
fn a_failed_draw_is_a_refit_and_a_zero_integrand_stays_in_the_denominator() {
    let base = base();
    let bank = bank();
    let prepared = prepared();
    let none = [0, 0];
    let clean = IndividualObjective::new(bank, &prepared.dictionary, &none, ORDER);
    let x = clean.start();
    let before = clean.evaluate(&x).unwrap().value;
    // The objective at the base fit is the sum of the subjects' terms, each by its own sum.
    let by_hand: f64 = (0..bank.subjects.len()).map(|i| base_term(bank, i)).sum();
    assert!((before - by_hand).abs() < 1e-9, "{before} {by_hand}");
    assert!((bank.checks.base_estimate.unwrap() - by_hand).abs() < 1e-9);

    // A zero integrand on subject 5's first three draws.
    let mut zeroed = bank.clone();
    for k in 0..3 {
        zeroed.subjects[5].log_likelihood[k] = None;
    }
    let objective = IndividualObjective::new(&zeroed, &prepared.dictionary, &none, ORDER);
    let after = objective.evaluate(&x).unwrap().value;
    let expected = before - base_term(bank, 5) + base_term(&zeroed, 5);
    assert!((after - expected).abs() < 1e-9, "{after} {expected}");
    assert!(after > before, "three draws' weight left the sum");
    // A subject's held-out score is its own term.
    let alone = IndividualObjective::new(&zeroed, &prepared.dictionary, &none, ORDER).over(vec![5]);
    assert_eq!(alone.subject_indices(), vec![5]);
    assert_eq!(
        objective.held_out(&x, 5).unwrap().to_bits(),
        alone.evaluate(&x).unwrap().value.to_bits()
    );

    // The same draws failed: no term for the subject, counted as a refit.
    let mut failed = zeroed.clone();
    failed.subjects[5].failed = vec![0, 1, 2];
    failed.subjects[5].first_failure = Some("the observation term is not a number".into());
    let objective = IndividualObjective::new(&failed, &prepared.dictionary, &none, ORDER);
    let exit = objective.evaluate(&x).unwrap_err();
    assert_eq!(
        (
            exit.augmentation_required,
            exit.refit_required,
            exit.first_subject
        ),
        (0, 1, 5)
    );
    assert!(objective.held_out(&x, 5).is_none());
    assert!(objective.held_out(&x, 4).is_some());
    // Beside a rule no subject's draws meet, the failed subject is still the refit.
    let mut strict = IndividualObjective::new(&failed, &prepared.dictionary, &none, ORDER);
    strict.rule = DrawSupportRule {
        minimum_effective_sample_size: DRAWS as f64 + 1.0,
    };
    let exit = strict.evaluate_gradient(&x).unwrap_err();
    assert_eq!(
        (
            exit.augmentation_required,
            exit.refit_required,
            exit.first_subject
        ),
        (7, 1, 0)
    );
    assert_eq!(strict.subject_indices(), (0..8).collect::<Vec<_>>());

    // The checks of a bank say the same: redrawing another subject recomputes them.
    let policy = RuntimePolicy::default();
    let inputs = inputs(&policy, &base.population);
    let redrawn = redraw_subjects(&inputs, &failed, &[tail(bank, 0)], 1).unwrap();
    let checks = &redrawn.checks;
    assert_eq!(checks.subjects_with_failed_draws, 1);
    assert_eq!(checks.zero_integrand_draws, 0);
    assert!(checks.base_estimate.is_none());
    assert!(!checks.passed);
    assert!(
        checks.problems[0].contains(
            "1 subject(s) have a draw whose evaluation failed; their weights are unknown"
        ),
        "{:?}",
        checks.problems
    );
    let redrawn = redraw_subjects(&inputs, &zeroed, &[tail(bank, 0)], 1).unwrap();
    assert_eq!(redrawn.checks.zero_integrand_draws, 3);
    assert_eq!(redrawn.checks.subjects_with_failed_draws, 0);
    assert!(redrawn.checks.base_estimate.is_some());
}

/// A subject whose weights fall on one draw has a weighted covariance of zero, which is no
/// proposal: its moments keep the first proposal's covariance about the new mean.
#[test]
fn weighted_moments_with_no_factor_keep_the_first_proposals_covariance() {
    let bank = bank();
    let prepared = prepared();
    let mut one = bank.clone();
    for k in 0..DRAWS {
        if k != 17 {
            one.subjects[3].log_likelihood[k] = None;
        }
    }
    let objective = IndividualObjective::new(&one, &prepared.dictionary, &[0, 0], ORDER);
    let x = objective.start();
    let tails = objective.posterior_of(&x, &[3, 6]);
    assert_eq!(tails[0].index, 3);
    assert_eq!(tails[0].subject, bank.subjects[3].subject);
    assert!((tails[0].effective_sample_size - 1.0).abs() < 1e-12);
    for a in 0..3 {
        assert!((tails[0].mean[a] - bank.subjects[3].draws[17][a]).abs() < 1e-12);
    }
    assert_eq!(tails[0].covariance, bank.subjects[3].covariance);
    // A subject with its weights spread has its own weighted covariance.
    assert_eq!(tails[1].index, 6);
    assert_ne!(tails[1].covariance, bank.subjects[6].covariance);
    assert!(mantra_model::cholesky(&tails[1].covariance).is_ok());
    assert!(tails[1].effective_sample_size > 20.0);
    // One draw's worth of coverage is below the rule: the subject needs augmentation.
    let exit = objective.evaluate(&x).unwrap_err();
    assert_eq!(
        (
            exit.augmentation_required,
            exit.refit_required,
            exit.first_subject
        ),
        (1, 0, 3)
    );
}

/// The simple population with the weights of subjects 0 and 7 missing, weight following age.
fn population_missing_weights() -> SegmentedPopulation {
    let ages = [20.0, 28.0, 35.0, 42.0, 50.0, 58.0, 66.0, 75.0];
    let jitter = [0.010, -0.008, 0.004, -0.006, 0.007, -0.003, 0.005, -0.009];
    let bank = bank();
    let mut population = base().population.clone();
    for subject in &mut population.subjects {
        let i = bank
            .subjects
            .iter()
            .position(|s| s.subject == subject.subject.0)
            .unwrap();
        for record in &mut subject.events {
            if let EventKind::CovariateValue {
                covariate,
                value,
                missing,
            } = &mut record.event
            {
                match covariate.as_str() {
                    "AGE" => *value = Some(SeriesValue::Number(ages[i])),
                    "WT" if i == 0 || i == 7 => {
                        *value = None;
                        *missing = Some("unknown".into());
                    }
                    "WT" => {
                        *value = Some(SeriesValue::Number(
                            70.0 * math::exp(0.012 * (ages[i] - 45.0) + jitter[i]),
                        ))
                    }
                    _ => {}
                }
            }
        }
    }
    for declaration in &mut population.declarations.covariates {
        if declaration.id == "WT" {
            declaration.missingness = MissingnessDeclaration::ExplicitStates {
                states: vec!["unknown".into()],
            };
        }
    }
    population
}

/// A subject with a missing covariate is averaged over its covariate nodes: the objective's
/// gradient and Hessian are still its value's derivatives, the subject's term moves with the
/// coefficient (which a term read at the reference value alone would not), and conditional
/// samples, which need one weight set, are refused naming the subject.
#[test]
fn a_marginalized_subjects_term_is_differentiated_through_its_nodes() {
    let base = base();
    let bank = bank();
    let population = population_missing_weights();
    let request: PostreRequest = serde_json::from_value(document(Some(
        json!({"rule": "marginalize", "transforms": {"WT": "log"}}),
    )))
    .unwrap();
    let prepared =
        prepare_individual(bank, &base.fit.model, &population, &request, "x", ORDER).unwrap();
    assert_eq!(
        prepared.dictionary.groups.len(),
        2,
        "{:?}",
        prepared.dictionary.refused
    );
    let weight_only = [1, 0];
    let objective = IndividualObjective::new(bank, &prepared.dictionary, &weight_only, ORDER);
    assert_eq!(objective.coefficients(), 1);
    assert_eq!(objective.dimension(), 1 + 3 + 6);
    let mut x = objective.start();
    for (k, value) in x.iter_mut().enumerate() {
        *value += 0.02 * ((k % 3) as f64 - 1.0) + 0.01;
    }
    x[0] = 0.6;
    let at = objective.evaluate(&x).unwrap();
    let h = 1e-5;
    for j in 0..x.len() {
        let (mut plus, mut minus) = (x.clone(), x.clone());
        plus[j] += h;
        minus[j] -= h;
        let (a, b) = (
            objective.evaluate(&plus).unwrap(),
            objective.evaluate(&minus).unwrap(),
        );
        let slope = (a.value - b.value) / (2.0 * h);
        assert!(
            (at.gradient[j] - slope).abs() < 2e-6 * (1.0 + slope.abs()),
            "gradient {j}: {} against {slope}",
            at.gradient[j]
        );
        for k in 0..x.len() {
            let curve = (a.gradient[k] - b.gradient[k]) / (2.0 * h);
            assert!(
                (at.hessian[k][j] - curve).abs() < 2e-5 * (1.0 + curve.abs()),
                "hessian ({k}, {j}): {} against {curve}",
                at.hessian[k][j]
            );
        }
    }
    // The value-only pass is the same sum.
    let (value, gradient) = objective.evaluate_gradient(&x).unwrap();
    assert_eq!(value.to_bits(), at.value.to_bits());
    assert_eq!(gradient, at.gradient);
    // A marginalized subject's term reads the coefficient through its nodes.
    let mut without = x.clone();
    without[0] = 0.0;
    for i in [0, 7] {
        let (with, flat) = (
            objective.held_out(&x, i).unwrap(),
            objective.held_out(&without, i).unwrap(),
        );
        assert!((with - flat).abs() > 1e-6, "subject {i}: {with} {flat}");
    }
    // Its tail is read at the node with the largest Pareto k, one entry per subject.
    let tails = objective.posterior_of(&x, &[0, 3]);
    assert_eq!(
        tails.iter().map(|t| t.index).collect::<Vec<_>>(),
        vec![0, 3]
    );
    let check = objective.pareto_check(&x);
    assert!(check.smallest_effective_sample_size.unwrap() >= 20.0);
    let key = mantra_screening::covariate_search::fitter::SampleKey {
        seed: 3,
        iteration: 0,
    };
    let why = objective.conditional_samples(&x, 4, key).unwrap_err();
    assert!(
        why.contains(&format!(
            "subject `{}` is averaged over covariate nodes",
            bank.subjects[0].subject
        )),
        "{why}"
    );
    // With no column reading the weight no subject is averaged, and samples are drawn: each a
    // banked draw of its subject.
    let age_only = IndividualObjective::new(bank, &prepared.dictionary, &[0, 1], ORDER);
    let samples = age_only
        .conditional_samples(&age_only.start(), 4, key)
        .unwrap();
    assert_eq!(samples.samples.len(), 8);
    for (i, drawn) in samples.samples.iter().enumerate() {
        assert_eq!(drawn.len(), 4);
        for sample in drawn {
            assert!(bank.subjects[i].draws.contains(sample));
        }
    }
}

/// The candidate's `LaplaceContinuous` at the bank's argument: at the base fit with no
/// coefficient it is the base fit's own objective, subject by subject, and it reads every
/// coordinate it is given.
#[test]
fn the_exact_objective_at_the_base_point_is_the_base_fits() {
    let base = base();
    let bank = bank();
    let prepared = prepared();
    let none = [0, 0];
    let objective = IndividualObjective::new(bank, &prepared.dictionary, &none, ORDER);
    assert_eq!(
        objective.nuisance_labels(),
        vec![
            "log_CL",
            "log_V",
            "log_Ka",
            "omega_log_cholesky_0_0",
            "omega_log_cholesky_1_0",
            "omega_log_cholesky_1_1",
            "omega_log_cholesky_2_0",
            "omega_log_cholesky_2_1",
            "omega_log_cholesky_2_2"
        ]
    );
    let policy = RuntimePolicy::default();
    let x = objective.start();
    let (total, terms) = exact_at(
        &base.package,
        &base.fit,
        &base.population,
        &policy,
        &objective,
        &none,
        &x,
    )
    .unwrap();
    let fitted = base.fit.population_evaluation.objective.unwrap();
    assert!(
        (total.unwrap() - fitted).abs() < 1e-6,
        "{total:?} against {fitted}"
    );
    assert!((total.unwrap() - bank.checks.base_laplace).abs() < 1e-6);
    assert_eq!(terms.len(), 8);
    for (term, subject) in terms.iter().zip(&bank.subjects) {
        assert!((term.unwrap() - subject.laplace_nll).abs() < 1e-6);
    }
    // A bank whose Omega coordinates do not say what they move cannot be read at another point.
    let mut older = bank.clone();
    older.omega.targets.clear();
    let unnamed = IndividualObjective::new(&older, &prepared.dictionary, &none, ORDER);
    let error = exact_at(
        &base.package,
        &base.fit,
        &base.population,
        &policy,
        &unnamed,
        &none,
        &x,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("build it again"), "{error}");
    // Away from the base fit's optimum on a location and a variance, with a weight effect.
    let weight = [1, 0];
    let objective = IndividualObjective::new(bank, &prepared.dictionary, &weight, ORDER);
    let mut moved = objective.start();
    moved[0] = 0.4;
    moved[1] += 0.2;
    moved[4] += 0.3;
    let (elsewhere, _) = exact_at(
        &base.package,
        &base.fit,
        &base.population,
        &policy,
        &objective,
        &weight,
        &moved,
    )
    .unwrap();
    assert!(
        elsewhere.unwrap() > fitted + 1e-3,
        "{elsewhere:?} against {fitted}"
    );
}

/// A draw whose evaluation fails is kept with no value and named: a proposal centred where the
/// individual parameters overflow fails every one of its draws, and the bank's checks count the
/// subject and give no estimate.
#[test]
fn draws_that_cannot_be_evaluated_are_kept_and_named() {
    let base = base();
    let bank = bank();
    let policy = RuntimePolicy::default();
    let mut far = tail(bank, 2);
    for value in &mut far.mean {
        *value += 800.0;
    }
    let redrawn = redraw_subjects(&inputs(&policy, &base.population), bank, &[far], 1).unwrap();
    let subject = &redrawn.subjects[2];
    assert_eq!(subject.draws.len(), 2 * DRAWS);
    assert_eq!(subject.failed, (DRAWS..2 * DRAWS).collect::<Vec<_>>());
    assert!(subject.log_likelihood[DRAWS..].iter().all(Option::is_none));
    assert_eq!(
        subject.log_likelihood[..DRAWS],
        bank.subjects[2].log_likelihood
    );
    let why = subject.first_failure.as_deref().unwrap();
    assert!(why.contains("non-finite value"), "{why}");
    assert!(subject.log_proposal.iter().all(|q| q.is_finite()));
    let checks = &redrawn.checks;
    assert_eq!(checks.subjects_with_failed_draws, 1);
    // A failed draw is not a zero integrand.
    assert_eq!(checks.zero_integrand_draws, 0);
    assert!(checks.base_estimate.is_none());
    assert_eq!(checks.base_laplace, bank.checks.base_laplace);
    assert!(!checks.passed);
}

/// The proposal is the base fit's conditional mode and covariance: a fit whose mode for a
/// subject is where its conditional Hessian has no factor is refused naming the subject, and
/// one whose mode is far from where the integrand lies gives a bank whose checks say so.
#[test]
fn a_base_fit_whose_modes_do_not_place_the_proposals_is_named() {
    let base = base();
    let policy = RuntimePolicy::default();
    let build = |eta: [f64; 3]| {
        let mut fit = base.fit.clone();
        fit.population_evaluation.subjects[0].eta = eta.to_vec();
        build_individual_bank(
            &BankInputs {
                package: &base.package,
                fit: (&fit).into(),
                population: &base.population,
                policy: &policy,
                parent: None,
            },
            &request(),
        )
    };
    let subject = &base.fit.population_evaluation.subjects[0].subject.0;
    let why = build([3.0, -3.0, 3.0]).unwrap_err().to_string();
    assert!(
        why.contains(&format!(
            "subject {subject}'s conditional Hessian at the base fit is not positive definite"
        )),
        "{why}"
    );
    let misplaced = build([0.0, 0.0, 10.0]).unwrap();
    let checks = &misplaced.checks;
    assert!(!checks.passed);
    assert!(checks.largest_pareto_k.unwrap() > checks.pareto_k_threshold);
    assert!(checks.smallest_effective_sample_size.unwrap() < 2.0);
    assert_eq!(checks.problems.len(), 1);
    assert!(
        checks.problems[0].contains("its proposal does not cover its integrand"),
        "{:?}",
        checks.problems
    );
    // Its estimate is still reported, far from the Laplace objective it is held against.
    assert!((checks.base_estimate.unwrap() - checks.base_laplace).abs() > 100.0);
}

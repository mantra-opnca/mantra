//! Where following a fit stops short (issue #318, `docs/postre.md` section 5b, "Following a
//! fit"): a fit with no point to continue from, a fit out of redraw rounds, a fit out of
//! iterations with every subject inside support (continued once on the same bank), and a
//! method's redraw rounds with the full model's fit followed first.

mod support;

use std::sync::OnceLock;

use mantra_model::RuntimePolicy;
use mantra_postre::follow::{follow_fit, with_redraws, Followed};
use mantra_postre::individual::{
    build_individual_bank, individual_bank_digest, IndividualBank, IndividualObjective, TailSubject,
};
use mantra_postre::methods::{fit_structure_traced, prepare_individual};
use mantra_postre::request::PostreRequest;
use mantra_postre::BankInputs;
use serde_json::json;
use support::base;

const ORDER: mantra_types::ReductionOrder = mantra_types::ReductionOrder::OrderedLeftFold;
const FULL: [usize; 3] = [1, 1, 1];
/// The absorption rate's weight effect alone: a short fit that leaves no subject's support.
const KA: [usize; 3] = [0, 0, 1];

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
        "candidates": {"groups": [
            group("CL_i", "WT", 70.0), group("V_i", "AGE", 40.0), group("Ka_i", "WT", 70.0)
        ]}
    }))
    .unwrap()
}

fn policy() -> &'static RuntimePolicy {
    static POLICY: OnceLock<RuntimePolicy> = OnceLock::new();
    POLICY.get_or_init(RuntimePolicy::default)
}

fn inputs() -> BankInputs<'static> {
    let base = base();
    BankInputs {
        package: &base.package,
        fit: (&base.fit).into(),
        population: &base.population,
        policy: policy(),
        parent: None,
    }
}

/// Few draws per subject: the full model's fit leaves what they cover.
fn sparse() -> &'static IndividualBank {
    static BANK: OnceLock<IndividualBank> = OnceLock::new();
    BANK.get_or_init(|| build_individual_bank(&inputs(), &request(40)).unwrap())
}

/// Many draws per subject: every subject stays well inside support near the base fit.
fn dense() -> &'static IndividualBank {
    static BANK: OnceLock<IndividualBank> = OnceLock::new();
    BANK.get_or_init(|| build_individual_bank(&inputs(), &request(2000)).unwrap())
}

fn follow(
    bank: &IndividualBank,
    draws: usize,
    structure: &[usize],
    max_iterations: usize,
    max_rounds: usize,
) -> Followed {
    let base = base();
    follow_fit(
        &inputs(),
        bank,
        &base.fit.model,
        &base.population,
        &request(draws),
        structure,
        ORDER,
        max_iterations,
        1,
        max_rounds,
    )
    .unwrap()
}

/// The full model's fit followed to its stationary point on the sparse bank, once.
fn followed() -> &'static Followed {
    static FOLLOWED: OnceLock<Followed> = OnceLock::new();
    FOLLOWED.get_or_init(|| follow(sparse(), 40, &FULL, 200, 8))
}

#[test]
fn a_fit_out_of_redraw_rounds_is_a_named_failure_with_its_rounds() {
    let complete = followed();
    assert!(complete.fit.is_ok());
    let needed = complete.rounds.len();
    assert!(needed >= 1, "the premise: the fit needs a redraw");
    // No round allowed: the bank as drawn, and the stall with the rounds it was given.
    let none = follow(sparse(), 40, &FULL, 200, 0);
    let why = none.fit.as_ref().unwrap_err();
    assert!(why.ends_with("after 0 redraw round(s)"), "{why}");
    assert!(none.rounds.is_empty());
    assert_eq!(none.bank.digest, sparse().digest);
    // One round short of what the fit needs: every allowed round is recorded, in order, each on
    // the bank the complete run saw (a round's draws depend on nothing after it).
    let short = follow(sparse(), 40, &FULL, 200, needed - 1);
    let why = short.fit.as_ref().unwrap_err();
    assert!(
        why.ends_with(&format!("after {} redraw round(s)", needed - 1)),
        "{why}"
    );
    assert_eq!(short.rounds.len(), needed - 1);
    assert_eq!(
        serde_json::to_value(&short.rounds).unwrap(),
        serde_json::to_value(&complete.rounds[..needed - 1]).unwrap()
    );
}

/// A bank with a failed draw has no value anywhere: the fit has no point to continue from, no
/// subject is redrawn, and the failure is the fit's own.
#[test]
fn a_fit_with_no_point_to_continue_from_is_not_followed() {
    let mut failed = sparse().clone();
    failed.subjects[2].failed = vec![0];
    failed.subjects[2].log_likelihood[0] = None;
    failed.subjects[2].first_failure = Some("the observation term is not a number".into());
    failed.digest = Some(individual_bank_digest(&failed).unwrap());
    let followed = follow(&failed, 40, &FULL, 200, 8);
    let why = followed.fit.as_ref().unwrap_err();
    assert!(!why.contains("redraw round"), "{why}");
    assert!(followed.rounds.is_empty());
    assert_eq!(followed.bank.digest, failed.digest);
    // It is what the plain fit says of the same bank.
    let base = base();
    let prepared = prepare_individual(
        &failed,
        &base.fit.model,
        &base.population,
        &request(40),
        "x",
        ORDER,
    )
    .unwrap();
    let objective = IndividualObjective::new(&failed, &prepared.dictionary, &FULL, ORDER);
    let start = prepared.start(&FULL, None, &FULL);
    let stall = fit_structure_traced(&objective, &start, 200, Some(&prepared)).unwrap_err();
    assert!(stall.at.is_none());
    assert_eq!(*why, stall.why);
}

/// Out of iterations with every subject well inside support there is nothing to redraw: the fit
/// continues from where it stopped on the same bank, once, and what it reports is that second
/// run's result.
#[test]
fn a_fit_out_of_iterations_inside_support_continues_once_on_the_same_bank() {
    let base = base();
    let bank = dense();
    let prepared = prepare_individual(
        bank,
        &base.fit.model,
        &base.population,
        &request(2000),
        "x",
        ORDER,
    )
    .unwrap();
    let objective = IndividualObjective::new(bank, &prepared.dictionary, &KA, ORDER);
    let start = prepared.start(&KA, None, &KA);
    let floor = mantra_postre::follow::FOLLOW_MARGIN * objective.rule.minimum_effective_sample_size;
    // With one iteration the second run is still short of a stationary point; with two it
    // reaches one.
    for (max_iterations, second_fits) in [(1, false), (2, true)] {
        // The two runs by hand: from the start, then from where the first stopped.
        let first =
            fit_structure_traced(&objective, &start, max_iterations, Some(&prepared)).unwrap_err();
        assert!(first.budget, "{}", first.why);
        assert!(first.why.contains("MaxIterations"), "{}", first.why);
        // The premise: no trial left support, and no subject is within the follow margin of the
        // rule where the fit stopped.
        assert!(first.blocked.is_empty());
        let at = first.at.clone().unwrap();
        assert!(objective
            .diagnostics(&at)
            .iter()
            .all(|(ess, _)| *ess >= floor));
        let second = fit_structure_traced(&objective, &at, max_iterations, Some(&prepared));
        assert_eq!(second.is_ok(), second_fits);
        let followed = follow(bank, 2000, &KA, max_iterations, 8);
        assert!(followed.rounds.is_empty());
        assert_eq!(followed.bank.digest, bank.digest);
        match (&followed.fit, &second) {
            (Ok(fit), Ok(by_hand)) => {
                assert_eq!(fit.value.to_bits(), by_hand.value.to_bits());
                assert_eq!(fit.coefficients, by_hand.coefficients);
                assert_eq!(fit.stop, by_hand.stop);
            }
            (Err(why), Err(stall)) => {
                // The second run's stall, not the first's, and no round was spent on it.
                assert_eq!(*why, stall.why);
                assert_ne!(*why, first.why);
                assert!(!why.contains("redraw round"), "{why}");
            }
            (fit, _) => panic!(
                "the followed fit is not the second run's: {:?}",
                fit.as_ref().err()
            ),
        }
    }
}

/// A method's redraw rounds: the subjects it reports are redrawn once each and the method runs
/// again on the redrawn bank, up to the rounds allowed; with nothing reported it runs once.
#[test]
fn a_method_runs_again_on_the_bank_its_tails_are_redrawn_into() {
    let base = base();
    let bank = dense();
    let prepared = prepare_individual(
        bank,
        &base.fit.model,
        &base.population,
        &request(2000),
        "x",
        ORDER,
    )
    .unwrap();
    let objective = IndividualObjective::new(bank, &prepared.dictionary, &[0, 0, 0], ORDER);
    let mut tails: Vec<TailSubject> = objective.posterior_of(&objective.start(), &[6, 1]);
    // A subject reported twice is one subject of the round.
    tails.push(tails[0].clone());
    let mut seen = Vec::new();
    let run = |rounds: usize, seen: &mut Vec<(String, usize, bool)>| {
        with_redraws(
            &inputs(),
            bank.clone(),
            &base.fit.model,
            &base.population,
            &request(2000),
            "stepwise",
            ORDER,
            rounds,
            None,
            |prepared, redraws| {
                seen.push((
                    prepared.digest.clone(),
                    redraws.len(),
                    prepared.full_start.is_some(),
                ));
                Ok((tails.clone(), seen.len()))
            },
        )
        .unwrap()
    };
    let (calls, out, redraws) = run(1, &mut seen);
    assert_eq!(calls, 2);
    assert_eq!(redraws.len(), 1);
    assert_eq!(redraws[0].round, 1);
    assert_eq!(
        redraws[0].subjects,
        vec![
            bank.subjects[6].subject.clone(),
            bank.subjects[1].subject.clone()
        ]
    );
    assert_eq!(redraws[0].bank_digest, out.digest.clone().unwrap());
    // The second run read the redrawn bank and the round behind it; no full fit was followed.
    assert_eq!(
        seen,
        vec![
            (bank.digest.clone().unwrap(), 0, false),
            (out.digest.clone().unwrap(), 1, false)
        ]
    );
    for i in 0..bank.subjects.len() {
        let expected = if i == 6 || i == 1 { 4000 } else { 2000 };
        assert_eq!(out.subjects[i].draws.len(), expected, "subject {i}");
    }
    // No round allowed: the tails are reported and nothing is redrawn.
    seen.clear();
    let (calls, out, redraws) = run(0, &mut seen);
    assert_eq!((calls, redraws.len()), (1, 0));
    assert_eq!(out.digest, bank.digest);
}

/// With the full model followed first, the method reads the followed bank, the follow's rounds
/// and the followed fit as its full-model start; a follow that finds no fit gives no start.
#[test]
fn a_method_starts_from_the_full_models_followed_fit() {
    let base = base();
    let complete = followed();
    let fit = complete.fit.as_ref().unwrap();
    let mut expected = fit.coefficients.clone();
    expected.extend(fit.shared.iter().map(|value| value.value));
    let run = |follow_rounds: usize| {
        let mut seen = None;
        let (_, bank, redraws) = with_redraws(
            &inputs(),
            sparse().clone(),
            &base.fit.model,
            &base.population,
            &request(40),
            "lasso",
            ORDER,
            3,
            Some((follow_rounds, 200)),
            |prepared, redraws| {
                seen = Some((
                    prepared.digest.clone(),
                    prepared.full_start.clone(),
                    redraws.to_vec(),
                ));
                Ok((Vec::new(), ()))
            },
        )
        .unwrap();
        (seen.unwrap(), bank, redraws)
    };
    let ((digest, full_start, during), bank, redraws) = run(8);
    assert_eq!(bank.digest, complete.bank.digest);
    assert_eq!(digest, complete.bank.digest.clone().unwrap());
    assert_eq!(
        serde_json::to_value(&redraws).unwrap(),
        serde_json::to_value(&complete.rounds).unwrap()
    );
    assert_eq!(during.len(), redraws.len());
    assert_eq!(full_start.unwrap(), expected);
    // No follow round: the full model has no fit on the bank as drawn, and the method is given
    // no start (it refuses a full model with no fit itself).
    let ((digest, full_start, during), bank, redraws) = run(0);
    assert!(full_start.is_none());
    assert!(during.is_empty() && redraws.is_empty());
    assert_eq!(bank.digest, sparse().digest);
    assert_eq!(digest, sparse().digest.clone().unwrap());
}

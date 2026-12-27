//! Following a fit's support on a draw bank (`docs/postre.md` section 5b): a structure whose fit
//! leaves the coverage of the draws made at the base modes is refused on the bank as drawn, and
//! is fitted once the subjects that blocked it are redrawn where the fit moved them. The followed
//! fit is the same at every thread count, and its rounds are recorded.

mod support;

use mantra_model::RuntimePolicy;
use mantra_postre::follow::follow_fit;
use mantra_postre::individual::{build_individual_bank, IndividualBank};
use mantra_postre::methods::{fit_structure, prepare_individual};
use mantra_postre::request::PostreRequest;
use mantra_postre::BankInputs;
use serde_json::json;
use support::base;

/// Few draws per subject, so a full model's fit soon leaves what they cover.
fn request() -> PostreRequest {
    let group = |parameter: &str, covariate: &str, reference: f64| {
        json!({"individual_parameter": parameter, "covariate": covariate,
               "entry": "multiplicative", "chart": {"kind": "log"},
               "forms": [{"kind": "linear", "reference": reference}]})
    };
    serde_json::from_value(json!({
        "schema_version": "mantra.postre-request/v1alpha1",
        "bank": {"axes": ["CL", "V", "Ka"],
                 "design": {"kind": "importance_draws", "draws": 40},
                 "seed": 318},
        "candidates": {"groups": [
            group("CL_i", "WT", 70.0), group("V_i", "AGE", 40.0), group("Ka_i", "WT", 70.0)
        ]}
    }))
    .unwrap()
}

fn followed(threads: Option<usize>) -> (IndividualBank, mantra_postre::follow::Followed) {
    let base = base();
    let policy = RuntimePolicy {
        num_threads: threads,
        ..RuntimePolicy::default()
    };
    let inputs = BankInputs {
        package: &base.package,
        fit: (&base.fit).into(),
        population: &base.population,
        policy: &policy,
        parent: None,
    };
    let bank = build_individual_bank(&inputs, &request()).unwrap();
    let full = vec![1; 3];
    let followed = follow_fit(
        &inputs,
        &bank,
        &base.fit.model,
        &base.population,
        &request(),
        &full,
        mantra_types::ReductionOrder::OrderedLeftFold,
        200,
        1,
        8,
    )
    .unwrap();
    (bank, followed)
}

#[test]
fn a_fit_that_leaves_support_is_followed_by_redraws_to_a_stationary_point() {
    let base = base();
    let (bank, followed) = followed(Some(1));
    let order = mantra_types::ReductionOrder::OrderedLeftFold;
    let full = vec![1; 3];
    // On the bank as drawn the full model has no fit.
    let prepared = prepare_individual(
        &bank,
        &base.fit.model,
        &base.population,
        &request(),
        "x",
        order,
    )
    .unwrap();
    let start = prepared.start(&full, None, &full);
    let unfollowed = fit_structure(
        prepared.objective(&full).as_ref(),
        &start,
        200,
        Some(&prepared),
    );
    eprintln!("unfollowed: {unfollowed:?}");
    eprintln!(
        "followed: {:?} rounds {:?}",
        followed.fit.as_ref().map(|f| f.value),
        followed
            .rounds
            .iter()
            .map(|r| r.subjects.len())
            .collect::<Vec<_>>()
    );
    assert!(
        unfollowed.is_err(),
        "the premise: the plain fit leaves support"
    );
    let fit = followed.fit.as_ref().expect("the followed fit");
    assert!(!followed.rounds.is_empty());
    // Rounds are numbered from the first given, each on a new bank.
    for (k, round) in followed.rounds.iter().enumerate() {
        assert_eq!(round.round, k + 1);
        assert!(!round.subjects.is_empty());
    }
    assert_eq!(
        followed.rounds.last().unwrap().bank_digest,
        followed.bank.digest.clone().unwrap()
    );
    // The fit is a fit of the followed bank: refitting there from its own start returns it.
    let prepared = prepare_individual(
        &followed.bank,
        &base.fit.model,
        &base.population,
        &request(),
        "x",
        order,
    )
    .unwrap();
    let mut x = fit.coefficients.clone();
    x.extend(fit.shared.iter().map(|v| v.value));
    let again =
        fit_structure(prepared.objective(&full).as_ref(), &x, 200, Some(&prepared)).unwrap();
    assert!(
        (again.value - fit.value).abs() < 1e-8,
        "{} {}",
        again.value,
        fit.value
    );
    // More coefficients cannot fit worse than the base structure on the same bank.
    let none = vec![0; 3];
    let base_start = prepared.start(&none, None, &none);
    let base_fit = fit_structure(
        prepared.objective(&none).as_ref(),
        &base_start,
        200,
        Some(&prepared),
    )
    .unwrap();
    assert!(fit.value < base_fit.value);
    // The same at eight threads.
    let (_, eight) = self::followed(Some(8));
    // (The digest covers a bank's content, not its recorded cost.)
    assert_eq!(followed.bank.digest, eight.bank.digest);
    assert_eq!(
        serde_json::to_string(&followed.rounds).unwrap(),
        serde_json::to_string(&eight.rounds).unwrap()
    );
    assert_eq!(
        serde_json::to_string(&followed.fit).unwrap(),
        serde_json::to_string(&eight.fit).unwrap()
    );
}

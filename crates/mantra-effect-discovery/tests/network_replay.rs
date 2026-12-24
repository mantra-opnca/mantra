//! The scripted replay of programmed networks (issue #447) over the committed script of
//! `validation/iwsp/fixtures/`: what each trial becomes and what it costs, that the journal is
//! read and never recomputed, that hidden subjects reach nothing seen before the choice, and that
//! every byte is the same at 1, 2 and 8 threads.

use std::path::{Path, PathBuf};

use mantra_data::{load_event_document, CanonicalEventDocument, EventKind};
use mantra_effect_discovery::{
    replay, AttemptStatus, NetworkProposals, ReplayInputs, ReplayOutcome, ReplayRequest,
};
use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn read(path: &str) -> Vec<u8> {
    std::fs::read(root().join(path)).unwrap_or_else(|e| panic!("{path}: {e}"))
}

struct Case {
    parent: ModelPackage,
    events: CanonicalEventDocument,
    request: ReplayRequest,
    proposals: NetworkProposals,
    policy: RuntimePolicy,
    journal: PathBuf,
    visible_only: bool,
}

fn case(name: &str) -> Case {
    let dir = std::env::temp_dir().join(format!("mantra-replay-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    Case {
        parent: load_model_package(&read("fixtures/one_compartment_oral.model.json"))
            .unwrap()
            .package,
        events: load_event_document(&read("fixtures/neural_covariate.events.json"))
            .unwrap()
            .document,
        request: serde_json::from_slice(&read("validation/iwsp/fixtures/replay.request.json"))
            .unwrap(),
        proposals: serde_json::from_slice(&read("validation/iwsp/fixtures/replay.proposals.json"))
            .unwrap(),
        policy: RuntimePolicy::default(),
        journal: dir.join("journal.ndjson"),
        visible_only: false,
    }
}

impl Case {
    fn run(&self) -> mantra_types::Result<ReplayOutcome> {
        replay(
            &ReplayInputs {
                parent: &self.parent,
                events: &self.events,
                policy: &self.policy,
                journal: &self.journal,
                visible_only: self.visible_only,
            },
            &self.request,
            &self.proposals,
        )
    }

    fn refused(&self, words: &str) {
        let error = self.run().err().expect(words).to_string();
        assert!(error.contains(words), "{error}\nwanted: {words}");
    }

    fn journal(&self) -> String {
        std::fs::read_to_string(&self.journal).unwrap()
    }

    /// Every observation of `subjects` times `factor`.
    fn scale(&mut self, subjects: &[String], factor: f64) {
        for record in &mut self.events.records {
            if subjects.contains(&record.subject.0) {
                if let EventKind::Observation { value } = &mut record.event {
                    *value *= factor;
                }
            }
        }
    }
}

fn bytes(outcome: &ReplayOutcome) -> String {
    serde_json::to_string(&outcome.report).unwrap()
}

#[test]
fn every_trial_is_spent_and_kept_with_its_reason() {
    let case = case("script");
    let outcome = case.run().unwrap();
    let report = &outcome.report;
    use AttemptStatus::*;
    let found: Vec<(&str, AttemptStatus)> = report
        .attempts
        .iter()
        .map(|a| (a.proposal.as_str(), a.status))
        .collect();
    assert_eq!(
        found,
        [
            ("rising", InsufficientGain),
            ("rising-again", Duplicate),
            ("falling", Accepted),
            ("sine", Rejected),
            ("stale", Rejected),
            ("wide", Rejected),
            ("unscaled", NotConverged),
            ("cliff", ScoringFailed),
            ("falling-more", Accepted),
        ],
        "{:#?}",
        report
            .attempts
            .iter()
            .map(|a| (&a.reason, a.gain))
            .collect::<Vec<_>>()
    );
    assert_eq!(report.not_attempted, ["late"]);
    let reason = |i: usize| report.attempts[i].reason.clone().unwrap();
    assert!(reason(1).contains("attempt 0 (`rising`)"), "{}", reason(1));
    assert!(reason(3).contains("unknown variant `sin`"), "{}", reason(3));
    assert!(reason(4).contains("the base is stale"), "{}", reason(4));
    assert!(reason(5).contains("over the limit 3"), "{}", reason(5));
    assert!(reason(6).contains("did not converge in"), "{}", reason(6));
    // Nothing is said to be better or worse on some of the subjects.
    for attempt in &report.attempts {
        let scored = matches!(attempt.status, Accepted | InsufficientGain);
        assert_eq!(attempt.gain.is_some(), scored, "{}", attempt.proposal);
    }
    assert_eq!(report.objective_name, "LaplaceContinuous");
    assert_eq!(report.score_estimand, "PlugInHeldOutDensity");

    // The chosen package holds the proposal's constants and moves only what the request frees.
    let index = report.choice.attempt.expect("a candidate qualifies");
    let selected = outcome.selected.as_ref().unwrap();
    let reloaded = load_model_package(&serde_json::to_vec(selected).unwrap())
        .unwrap()
        .package;
    reloaded.compile().unwrap();
    let edit = &case.proposals.proposals[index].edit;
    assert_eq!(
        serde_json::to_value(&reloaded.scientific_model.networks[0].layers[0].weights).unwrap(),
        edit["network"]["layers"][0]["weights"]
    );
    for (before, after) in case
        .parent
        .scientific_model
        .parameters
        .iter()
        .zip(&reloaded.scientific_model.parameters)
    {
        let free = case.request.fit.parameters.contains(&before.id.0);
        assert_eq!(before.id, after.id);
        assert_eq!(before.value != after.value, free, "{}", before.id.0);
    }
    let hidden = report.hidden.as_ref().unwrap();
    assert!(hidden.selected.is_some() && hidden.gain.is_some());
}

#[test]
fn an_interrupted_replay_goes_on_from_its_journal_and_spends_no_trial_twice() {
    let case = case("resume");
    let whole = case.run().unwrap();
    let journal = case.journal();
    // A finished journal is read, not run again.
    assert_eq!(bytes(&case.run().unwrap()), bytes(&whole));
    assert_eq!(case.journal(), journal);

    // Header, baseline, two attempts, and the third cut short.
    let lines: Vec<&str> = journal.lines().collect();
    let cut = format!("{}\n{}", lines[..4].join("\n"), &lines[4][..40]);
    std::fs::write(&case.journal, &cut).unwrap();
    assert_eq!(bytes(&case.run().unwrap()), bytes(&whole));
    assert_eq!(case.journal(), journal);

    // What the journal says of a finished attempt is what the resumed report says.
    let marked = journal.replace("attempt 0 (`rising`)", "attempt 0 (as recorded)");
    assert_ne!(marked, journal);
    std::fs::write(&case.journal, &marked).unwrap();
    let resumed = case.run().unwrap();
    assert!(resumed.report.attempts[1]
        .reason
        .as_ref()
        .unwrap()
        .contains("as recorded"));

    // A journal belongs to one request.
    let mut other = case;
    other.request.selection.minimum_gain = 0.6;
    other.refused("the outcomes of other inputs");
}

/// A script that grows one proposal at a time, each run stopping at the choice, ends in the bytes
/// of the script run whole; what is already spent may not be rewritten, dropped or reordered, and
/// nothing is tried once the hidden subjects were read.
#[test]
fn a_script_grows_until_the_hidden_subjects_are_read() {
    let whole = case("grown-whole");
    let expected = whole.run().unwrap();
    let script = whole.proposals.proposals.clone();
    let mut grown = case("grown");
    grown.visible_only = true;
    for count in 1..=script.len() {
        grown.proposals.proposals = script[..count].to_vec();
        let report = grown.run().unwrap().report;
        assert!(report.hidden.is_none());
        let tried = count.min(grown.request.trials);
        assert_eq!(report.attempts, expected.report.attempts[..tried]);
    }
    let open = grown.journal();
    assert!(!open.contains("sealed"));

    let spent = "a script may only grow";
    grown.proposals.proposals[1].hypothesis += ", again";
    grown.refused(spent);
    grown.proposals.proposals = script[..3].to_vec();
    grown.refused(spent);
    grown.proposals.proposals = script.clone();
    grown.proposals.proposals.swap(0, 2);
    grown.refused(spent);
    assert_eq!(grown.journal(), open);

    grown.proposals.proposals = script.clone();
    grown.visible_only = false;
    assert_eq!(bytes(&grown.run().unwrap()), bytes(&expected));
    assert_eq!(grown.journal(), whole.journal());

    let mut late = case("grown-late");
    late.proposals.proposals.truncate(2);
    late.run().unwrap();
    late.proposals.proposals = script;
    late.refused("sealed after 2 trials");
    late.visible_only = true;
    late.refused("sealed after 2 trials");
}

/// With nothing to estimate every model is scored at the values it declares: the density the
/// library gives that package itself, and no other value moves.
#[test]
fn a_fully_specified_control_scores_the_declared_values() {
    let mut case = case("control");
    case.request.fit.parameters.clear();
    case.request.fit.random_effect_blocks.clear();
    case.request.selection.minimum_gain = 0.0;
    case.proposals.proposals.truncate(3);
    let outcome = case.run().unwrap();
    let report = &outcome.report;
    let fit = report.baseline.fit.as_ref().unwrap();
    assert!(fit.converged && fit.estimates.is_empty());
    let mut events = case.events.clone();
    events
        .records
        .retain(|record| case.request.split.visible.contains(&record.subject.0));
    let visible = mantra_data::compile_event_document(&events).unwrap();
    let alone = mantra_fit::posterior_sampling::held_out_density(
        &case.parent.compile().unwrap(),
        &visible,
        &case.policy,
        mantra_fit::posterior_sampling::HeldOutParameters::Point,
        &case.request.scoring,
    )
    .unwrap();
    let scored = report.baseline.visible.as_ref().unwrap();
    assert_eq!(scored.log_predictive_density, alone.log_predictive_density);
    if let Some(selected) = &outcome.selected {
        for parameter in &case.parent.scientific_model.parameters {
            assert!(selected.scientific_model.parameters.contains(parameter));
        }
    }
    assert!(report.attempts.iter().any(|attempt| attempt.gain.is_some()));
}

#[test]
fn hidden_subjects_change_nothing_seen_before_the_choice() {
    let reference = case("hidden-reference");
    let expected = reference.run().unwrap().report;
    let mut hidden = case("hidden-moved");
    let subjects = hidden.request.split.hidden.clone();
    hidden.scale(&subjects, 1.5);
    let moved = hidden.run().unwrap().report;
    assert_eq!(moved.visible_trace_digest, expected.visible_trace_digest);
    assert_eq!(moved.attempts, expected.attempts);
    assert_eq!(moved.choice, expected.choice);
    assert_eq!(hidden.journal(), reference.journal());
    let (moved, before) = (moved.hidden.unwrap(), expected.hidden.as_ref().unwrap());
    assert_ne!(
        moved.baseline.log_predictive_density,
        before.baseline.log_predictive_density
    );
    assert_ne!(moved.event_fingerprint, before.event_fingerprint);

    // The visible subjects do change it: the comparison above can fail.
    let mut visible = case("visible-moved");
    let subjects = visible.request.split.visible.clone();
    visible.scale(&subjects, 1.05);
    assert_ne!(
        visible.run().unwrap().report.visible_trace_digest,
        expected.visible_trace_digest
    );
}

#[test]
fn a_replay_is_the_same_bytes_at_one_two_and_eight_threads() {
    let runs: Vec<(String, String)> = [1, 2, 8]
        .into_iter()
        .map(|threads| {
            let mut case = case(&format!("threads-{threads}"));
            case.policy.num_threads = Some(threads);
            (bytes(&case.run().unwrap()), case.journal())
        })
        .collect();
    assert_eq!(runs[0], runs[1]);
    assert_eq!(runs[0], runs[2]);
}

#[test]
fn with_no_eligible_candidate_the_baseline_is_kept_and_said_to_be() {
    let mut case = case("none");
    case.request.selection.minimum_gain = 1e6;
    case.request.trials = 2;
    let outcome = case.run().unwrap();
    let report = &outcome.report;
    assert_eq!(report.attempts[0].status, AttemptStatus::InsufficientGain);
    assert_eq!(report.choice.selected, None);
    assert!(report.choice.reason.contains("the baseline is retained"));
    let hidden = report.hidden.as_ref().unwrap();
    assert!(outcome.selected.is_none() && hidden.selected.is_none());
    assert!(hidden.baseline.log_predictive_density.is_some());
}

#[test]
fn a_request_that_does_not_fit_its_inputs_is_refused_before_any_trial() {
    let refuse = |name: &str, words: &str, change: &dyn Fn(&mut Case)| {
        let mut case = case(name);
        change(&mut case);
        case.refused(words);
        assert!(!case.journal.exists(), "{name} spent a trial");
    };
    refuse("overlap", "its parts are disjoint", &|c| {
        let shared = c.request.split.train[0].clone();
        c.request.split.hidden.push(shared);
    });
    refuse("absent", "which the events do not hold", &|c| {
        c.request.split.visible.push("s99".into());
    });
    refuse("left-out", "is in no part of the split", &|c| {
        c.request.split.hidden.pop();
    });
    refuse("empty", "`hidden` part has no subject", &|c| {
        c.request.split.hidden.clear();
    });
    refuse("parent", "the request was made for the parent", &|c| {
        c.request.parent_digest = "0".repeat(64);
    });
    refuse("parameter", "no parameter \"Q\" to estimate", &|c| {
        c.request.fit.parameters.push("Q".into());
    });
    refuse("block", "no random-effect block \"IOV\"", &|c| {
        c.request.fit.random_effect_blocks.push("IOV".into());
    });
    refuse("budget", "needs a call site, a trial", &|c| {
        c.request.trials = 0
    });
    refuse("gain", "minimum_gain is nonnegative", &|c| {
        c.request.selection.minimum_gain = -1.0;
    });
    refuse("schema", "the replay request declares schema", &|c| {
        c.request.schema_version = "mantra.network-replay-request/v0".into();
    });
    refuse("names", "two proposals are named", &|c| {
        c.proposals.proposals[1].id = "rising".into();
    });
}

#[test]
fn what_a_proposal_may_do_is_what_the_request_allows() {
    let reject = |name: &str, words: &str, change: &dyn Fn(&mut Case)| {
        let mut case = case(name);
        case.request.trials = 1;
        change(&mut case);
        let attempt = case.run().unwrap().report.attempts.remove(0);
        assert_eq!(attempt.status, AttemptStatus::Rejected, "{name}");
        let reason = attempt.reason.unwrap();
        assert!(reason.contains(words), "{reason}\nwanted: {words}");
    };
    reject(
        "site",
        "does not allow the individual parameter `CL_i`",
        &|c| {
            c.request.call_sites = serde_json::from_value(
                serde_json::json!([{"kind": "individual_parameter", "id": "V_i"}]),
            )
            .unwrap();
        },
    );
    reject("network", "the request allows `OTHER`", &|c| {
        c.request.network = "OTHER".into()
    });
    reject("slots", "nonzero slots, over the limit 0", &|c| {
        c.request.limits.nonzero_slots = 0;
    });
    reject("purpose", "has 0 stated purposes", &|c| {
        c.proposals.proposals[0].units.clear();
    });
    reject("extra-unit", "a unit the network does not have", &|c| {
        let mut extra = c.proposals.proposals[0].units[0].clone();
        extra.layer = 7;
        c.proposals.proposals[0].units.push(extra);
    });
}

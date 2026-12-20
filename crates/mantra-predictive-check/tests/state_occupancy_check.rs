//! The state-occupancy check of a hidden-Markov chain (issue #405, `docs/vpc.md`, "Hidden-Markov
//! states") run in process on the `hmm-fev1` example cut to a few subjects: the drawn-path shares
//! recounted here from the simulation's own drawn states, the decoded-replicate shares recomputed
//! here by decoding an event document rebuilt from each replicate's values, every refusal by name,
//! and the summary's own binning, exclusions and absent visits on hand-built visits.

mod support;

use mantra_data::SegmentedPopulation;
use mantra_engine::hidden_markov_decoding::{decode_subject, RecordDecoding, SubjectDecoding};
use mantra_engine::{SimulationErrorKind, SimulationFailure, SimulationReport};
use mantra_model::{RuntimePolicy, SemanticId};
use mantra_predictive_check::state_occupancy::{
    summarize, visits_of, DecodedState, OccupancyInputs, ReplicateVisit, StateOccupancyVpcRequest,
    Visit,
};
use mantra_predictive_check::{check_design, state_occupancy_vpc, DesignRequest, Reference};
use mantra_types::SubjectId;
use serde_json::{json, Value};
use support::{config, fitted, population_of, simulate, sources, type7, Fitted};

const HMM: &[u8] = include_bytes!("../../../examples/models/hmm-fev1/model.json");
const HMM_EVENTS: &[u8] = include_bytes!("../../../examples/models/hmm-fev1/events.json");
const ARM_SPLIT: &[u8] = include_bytes!("../../../examples/models/hmm-fev1-arm-split/model.json");
const SHARED: &[u8] =
    include_bytes!("../../../fixtures/hidden_markov_shared_chain_bivariate.model.json");
const FREM: &[u8] = include_bytes!("../../../fixtures/frem/one_compartment_oral_frem.model.json");

const EDGES: [f64; 4] = [0.0, 10.5, 20.5, 31.0];
const STATES: [&str; 2] = ["remission", "exacerbation"];

/// The example's events cut to its first `subjects` subjects.
fn hmm_events(subjects: usize) -> Value {
    let mut doc: Value = serde_json::from_slice(HMM_EVENTS).unwrap();
    let mut ids: Vec<String> = doc["records"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["subject"].as_str().unwrap().to_string())
        .collect();
    ids.sort();
    ids.dedup();
    ids.truncate(subjects);
    doc["records"]
        .as_array_mut()
        .unwrap()
        .retain(|r| ids.iter().any(|id| r["subject"] == json!(id)));
    doc
}

fn request(comparison: &str, decoding: &str, edges: &[f64]) -> StateOccupancyVpcRequest {
    serde_json::from_value(json!({
        "schema_version": "mantra.state-occupancy-vpc-request/v1alpha1",
        "comparison": comparison,
        "decoding": decoding,
        "x": {"kind": "time"},
        "binning": {"kind": "edges", "edges": edges, "closed": "left"},
        "quantile_type": "type7",
        "interval": 0.9,
        "minimum_visits": 1,
        "design_assumptions": "weekly visits as recorded",
        "failure_policy": "keep_in_denominator"
    }))
    .unwrap()
}

/// The bin of `t` under left-closed `EDGES` (the last bin closed on both sides).
fn bin(t: f64) -> Option<usize> {
    (0..EDGES.len() - 1).find(|&b| t >= EDGES[b] && (t < EDGES[b + 1] || b == EDGES.len() - 2))
}

struct Case {
    model: Fitted,
    events: Value,
    population: SegmentedPopulation,
    simulation: SimulationReport,
}

fn case(subjects: usize, replicates: usize) -> Case {
    let model = fitted(HMM);
    let events = hmm_events(subjects);
    let population = population_of(&events);
    let simulation = simulate(&model.plan, &population, config(replicates), &model.hash);
    Case {
        model,
        events,
        population,
        simulation,
    }
}

impl Case {
    fn sources(&self) -> mantra_predictive_check::VpcSources<'_> {
        sources(
            &self.model.plan,
            &self.model.hash,
            &self.population,
            &self.simulation,
        )
    }

    fn with_simulation<'a>(
        &'a self,
        simulation: &'a SimulationReport,
    ) -> mantra_predictive_check::VpcSources<'a> {
        sources(
            &self.model.plan,
            &self.model.hash,
            &self.population,
            simulation,
        )
    }
}

/// Each bin's share of each state over the visits of `population`, decoded here record by record
/// at each subject's conditional mode: summed smoothed probabilities, or Viterbi states counted.
fn decoded_shares(
    model: &Fitted,
    population: &SegmentedPopulation,
    viterbi: bool,
) -> (Vec<Vec<f64>>, Vec<usize>) {
    let policy = RuntimePolicy::default();
    let evaluation = mantra_engine::evaluate_population(&model.plan, population, &policy).unwrap();
    assert!(evaluation.failures.is_empty());
    let mut sums = vec![vec![0.0; 2]; EDGES.len() - 1];
    let mut counts = vec![0usize; EDGES.len() - 1];
    for subject in &evaluation.subjects {
        let events = population
            .subjects
            .iter()
            .find(|s| s.subject == subject.subject)
            .unwrap();
        let units = decode_subject(
            &model.plan,
            events,
            &subject.eta,
            policy.generic_ode_solver,
            0,
        )
        .unwrap();
        for record in &units[0].1.records {
            let b = bin(record.time).unwrap();
            counts[b] += 1;
            if viterbi {
                let at = STATES.iter().position(|s| *s == record.viterbi.0).unwrap();
                sums[b][at] += 1.0;
            } else {
                for (s, p) in record.smoothed.iter().enumerate() {
                    sums[b][s] += p;
                }
            }
        }
    }
    let shares = sums
        .into_iter()
        .zip(&counts)
        .map(|(row, n)| row.into_iter().map(|v| v / *n as f64).collect())
        .collect();
    (shares, counts)
}

fn close(a: Option<f64>, b: f64) -> bool {
    a.is_some_and(|a| (a - b).abs() <= 1e-9 * b.abs().max(1.0))
}

/// `drawn_paths`: each replicate's share is the share of its records' drawn states, counted here
/// from the simulation; the observed side is the Viterbi decoding of the records.
#[test]
fn drawn_paths_count_each_replicates_drawn_states_against_the_decoded_records() {
    let c = case(4, 4);
    let policy = RuntimePolicy::default();
    let summary = state_occupancy_vpc(
        c.sources(),
        &request("drawn_paths", "viterbi", &EDGES),
        &policy,
    )
    .unwrap();
    assert_eq!(summary.chain, "FEV1");
    assert_eq!(summary.members, vec!["FEV1".to_string()]);
    assert_eq!(summary.states, STATES.map(String::from).to_vec());
    assert_eq!(summary.replicates, 4);
    assert_eq!(summary.time_unit.as_deref(), Some("h"));
    assert_eq!(summary.sources["model_hash"], c.model.hash);
    assert!(summary.failed_replicate_subjects.is_empty());
    assert!(summary.notes[0].starts_with("comparison: drawn paths"));
    assert_eq!(
        summary.notes[1],
        "decoding: each visit's state on the most probable whole path (Viterbi), counted"
    );
    let (observed, counts) = decoded_shares(&c.model, &c.population, true);
    let mut drawn = vec![vec![vec![0.0; 2]; 3]; 4];
    let mut drawn_counts = vec![vec![0usize; 3]; 4];
    for r in &c.simulation.records {
        let b = bin(r.time).unwrap();
        let s = STATES
            .iter()
            .position(|s| *s == r.hidden_state.as_ref().unwrap().0)
            .unwrap();
        drawn[r.replicate][b][s] += 1.0;
        drawn_counts[r.replicate][b] += 1;
    }
    let bins = &summary.strata[0].bins;
    assert_eq!(bins.len(), 3);
    for (b, out) in bins.iter().enumerate() {
        assert_eq!(out.visits, counts[b]);
        assert_eq!(out.simulated_expected, 4 * counts[b]);
        assert_eq!(out.simulated_absent, 0);
        // Viterbi counts: whole numbers summing to the bin's visits.
        assert_eq!(out.decoded_occupancy.iter().sum::<f64>(), counts[b] as f64);
        for (s, share) in out.shares.iter().enumerate() {
            assert!(close(share.decoded, observed[b][s]), "{share:?}");
            let reps: Vec<f64> = (0..4)
                .map(|rep| drawn[rep][b][s] / drawn_counts[rep][b] as f64)
                .collect();
            assert!(close(share.median, type7(&reps, 0.5)), "{share:?}");
            assert!(close(share.lower, type7(&reps, 0.05)), "{share:?}");
            assert!(close(share.upper, type7(&reps, 0.95)), "{share:?}");
            assert_eq!(share.defined_replicates, 4);
        }
    }
}

/// The event document with each observation's value replaced by replicate `rep`'s draw.
fn replicate_events(c: &Case, rep: usize) -> Value {
    let mut doc = c.events.clone();
    for r in doc["records"].as_array_mut().unwrap() {
        if r["kind"] != "observation" {
            continue;
        }
        let drawn = c
            .simulation
            .records
            .iter()
            .find(|s| {
                s.replicate == rep
                    && s.subject.0 == r["subject"].as_str().unwrap()
                    && s.source_row as u64 == r["source_row"].as_u64().unwrap()
            })
            .unwrap();
        r["value"] = json!(drawn.simulated_observation.unwrap());
    }
    doc
}

/// `decoded_replicates`: each replicate's records decoded exactly as the observed ones, which this
/// test does from an event document rebuilt from the replicate's values.
#[test]
fn decoded_replicates_decode_each_replicate_as_the_observed_records_are() {
    let c = case(3, 3);
    let policy = RuntimePolicy::default();
    let summary = state_occupancy_vpc(
        c.sources(),
        &request("decoded_replicates", "smoothed", &EDGES),
        &policy,
    )
    .unwrap();
    assert_eq!(
        summary.notes[1],
        "decoding: each visit's smoothed state probabilities, summed over a bin's visits"
    );
    let (observed, counts) = decoded_shares(&c.model, &c.population, false);
    let replicate_shares: Vec<Vec<Vec<f64>>> = (0..3)
        .map(|rep| decoded_shares(&c.model, &population_of(&replicate_events(&c, rep)), false).0)
        .collect();
    for (b, out) in summary.strata[0].bins.iter().enumerate() {
        assert_eq!(out.visits, counts[b]);
        assert!((out.decoded_occupancy.iter().sum::<f64>() - counts[b] as f64).abs() < 1e-9);
        for (s, share) in out.shares.iter().enumerate() {
            assert!(close(share.decoded, observed[b][s]), "{share:?}");
            let reps: Vec<f64> = replicate_shares.iter().map(|r| r[b][s]).collect();
            assert!(close(share.median, type7(&reps, 0.5)), "{share:?} {reps:?}");
            assert!(close(share.lower, type7(&reps, 0.05)), "{share:?}");
            assert!(close(share.upper, type7(&reps, 0.95)), "{share:?}");
        }
    }
    // Against time after dose, a design with no dose leaves every visit out by name.
    let mut after_dose = request("decoded_replicates", "smoothed", &EDGES);
    after_dose.x = mantra_predictive_check::vpc::XVariable::TimeAfterDose;
    let summary = state_occupancy_vpc(c.sources(), &after_dose, &policy).unwrap();
    assert!(summary.strata.is_empty());
    assert_eq!(summary.excluded.len(), counts.iter().sum::<usize>());
    assert!(summary
        .excluded
        .iter()
        .all(|e| e.reason == "no dose at or before the visit (time after dose)"));
}

/// A replicate record with no value leaves its subject out of that replicate by name, counted
/// absent, or refuses the check under the refuse policy; a censored draw is carried into the
/// replicate's events as censored.
#[test]
fn a_replicate_subject_without_a_value_is_named_and_its_visits_counted_absent() {
    let c = case(2, 2);
    let policy = RuntimePolicy::default();
    let mut simulation = c.simulation.clone();
    // Replicate 1 of the first subject loses one record.
    let at = simulation
        .records
        .iter()
        .position(|r| r.replicate == 1 && r.subject.0 == "s01")
        .unwrap();
    let row = simulation.records[at].source_row;
    simulation.records.remove(at);
    let summary = state_occupancy_vpc(
        c.with_simulation(&simulation),
        &request("decoded_replicates", "smoothed", &EDGES),
        &policy,
    )
    .unwrap();
    assert_eq!(summary.failed_replicate_subjects.len(), 1);
    let failed = &summary.failed_replicate_subjects[0];
    assert_eq!((failed.replicate, failed.subject.as_str()), (1, "s01"));
    assert_eq!(
        failed.reason,
        format!("the replicate has no value of its row {row}")
    );
    // Every one of the subject's 30 visits is absent in that replicate, and only there.
    let absent: usize = summary.strata[0]
        .bins
        .iter()
        .map(|b| b.simulated_absent)
        .sum();
    assert_eq!(absent, 30);
    assert!(summary.notes.contains(&format!(
        "{absent} replicate visits absent (a failed simulation, mode search or decoding), left \
         out of their replicate's shares and counted"
    )));
    for b in &summary.strata[0].bins {
        // One replicate lost a subject's visits, the other kept them: both stay defined.
        assert_eq!(b.shares[0].defined_replicates, 2);
    }
    let mut refuse = request("decoded_replicates", "smoothed", &EDGES);
    refuse.failure_policy = mantra_predictive_check::vpc::FailurePolicy::Refuse;
    let error = state_occupancy_vpc(c.with_simulation(&simulation), &refuse, &policy).unwrap_err();
    assert!(
        error.ends_with("replicate visits are absent and the failure policy refuses the check"),
        "{error}"
    );
}

/// Drawn paths: a record with no drawn state or an undeclared one is refused by name; a grid
/// record and another endpoint's record are not the chain's visits; a failed subject simulation
/// is named and its visits counted absent.
#[test]
fn drawn_paths_refuse_a_record_without_a_declared_state_and_name_failed_simulations() {
    let c = case(2, 2);
    let policy = RuntimePolicy::default();
    let drawn = request("drawn_paths", "smoothed", &EDGES);
    let mut no_state = c.simulation.clone();
    no_state.records[3].hidden_state = None;
    let r = &no_state.records[3];
    assert_eq!(
        state_occupancy_vpc(c.with_simulation(&no_state), &drawn, &policy).unwrap_err(),
        format!(
            "the simulation's record of subject {} row {} in replicate {} carries no drawn state: \
             simulate the fitted model again (`mantra simulate --fit`)",
            r.subject.0, r.source_row, r.replicate
        )
    );
    let mut undeclared = c.simulation.clone();
    undeclared.records[0].hidden_state = Some(SemanticId("relapse".into()));
    assert_eq!(
        state_occupancy_vpc(c.with_simulation(&undeclared), &drawn, &policy).unwrap_err(),
        "the simulation drew a state `relapse` the chain does not declare"
    );
    // A grid record (even one with no drawn state) and a record of another endpoint are skipped;
    // the summary is the plain simulation's.
    let plain = state_occupancy_vpc(c.sources(), &drawn, &policy).unwrap();
    let mut extra = c.simulation.clone();
    let mut grid = extra.records[0].clone();
    grid.grid = true;
    grid.hidden_state = None;
    let mut elsewhere = extra.records[1].clone();
    elsewhere.endpoint = Some(SemanticId("PK".into()));
    elsewhere.hidden_state = None;
    extra.records.push(grid);
    extra.records.push(elsewhere);
    let with_extra = state_occupancy_vpc(c.with_simulation(&extra), &drawn, &policy).unwrap();
    assert_eq!(with_extra.strata, plain.strata);
    // A failed subject simulation: its records gone from replicate 0, named with the message.
    let mut failed = c.simulation.clone();
    failed
        .records
        .retain(|r| !(r.replicate == 0 && r.subject.0 == "s02"));
    failed.failures.push(SimulationFailure {
        replicate: 0,
        subject: SubjectId("s02".into()),
        error_kind: SimulationErrorKind::Other,
        message: "a test failure".into(),
        eta: None,
    });
    let summary = state_occupancy_vpc(c.with_simulation(&failed), &drawn, &policy).unwrap();
    assert_eq!(summary.failed_replicate_subjects.len(), 1);
    assert_eq!(
        summary.failed_replicate_subjects[0].reason,
        "its simulation failed: a test failure"
    );
    assert_eq!(
        summary.strata[0]
            .bins
            .iter()
            .map(|b| b.simulated_absent)
            .sum::<usize>(),
        30
    );
    assert!(summary
        .notes
        .iter()
        .any(|n| n
            == "1 subject-replicate simulations failed: subject s02 replicate 0 (a test failure)"));
}

/// Each refusal of the check, in the order the check makes them.
#[test]
fn the_check_refuses_what_it_cannot_decode_by_name() {
    let c = case(2, 2);
    let policy = RuntimePolicy::default();
    let good = request("drawn_paths", "viterbi", &EDGES);
    let mut bad = good.clone();
    bad.schema_version = "mantra.vpc-request/v1alpha1".into();
    bad.binning =
        serde_json::from_value(json!({"kind": "edges", "edges": [1.0, 1.0], "closed": "left"}))
            .unwrap();
    bad.interval = 1.0;
    bad.minimum_visits = 0;
    bad.design_assumptions = "  ".into();
    assert_eq!(
        state_occupancy_vpc(c.sources(), &bad, &policy).unwrap_err(),
        "the state-occupancy VPC request is invalid: schema_version: expected \
         mantra.state-occupancy-vpc-request/v1alpha1, found mantra.vpc-request/v1alpha1; \
         binning.edges: at least two strictly increasing edges; interval: 1 is not in (0, 1); \
         minimum_visits: at least one; design_assumptions: say what the simulations assume of \
         dosing, sampling and dropout"
    );
    let mut no_bins = good.clone();
    no_bins.binning = serde_json::from_value(json!({"kind": "equal_count", "bins": 0})).unwrap();
    assert_eq!(
        no_bins.problems(),
        vec!["binning.bins: at least one bin".to_string()]
    );
    let mut distinct = good.clone();
    distinct.binning =
        serde_json::from_value(json!({"kind": "distinct_x", "maximum": 40})).unwrap();
    assert!(distinct.problems().is_empty());

    let mut other_hash = c.sources();
    other_hash.model_hash = "sha256:another";
    assert_eq!(
        state_occupancy_vpc(other_hash, &good, &policy).unwrap_err(),
        format!(
            "the simulation is of the model with semantic hash {}, not the fitted model \
             (sha256:another): simulate the fitted model (`mantra simulate --fit`)",
            c.model.hash
        )
    );
    let mut with_reference = c.sources();
    with_reference.reference = Some(Reference {
        population: &c.population,
        simulation: None,
    });
    assert_eq!(
        state_occupancy_vpc(with_reference, &good, &policy).unwrap_err(),
        "a reference dataset corrects a continuous VPC only"
    );
    let frem = fitted(FREM);
    let mut frem_sources = c.sources();
    frem_sources.plan = &frem.plan;
    assert_eq!(
        state_occupancy_vpc(frem_sources, &good, &policy).unwrap_err(),
        "a state-occupancy check decodes a chain at the response effects' conditional mode; a \
         FREM model's decoding is not built"
    );
    let one = simulate(&c.model.plan, &c.population, config(1), &c.model.hash);
    assert_eq!(
        state_occupancy_vpc(c.with_simulation(&one), &good, &policy).unwrap_err(),
        "a VPC needs at least two simulated replicates (1 given)"
    );
    let continuous = fitted(support::CONTINUOUS);
    let mut no_chain = c.sources();
    no_chain.plan = &continuous.plan;
    assert_eq!(
        state_occupancy_vpc(no_chain, &good, &policy).unwrap_err(),
        "the model has no hidden-Markov chain: a state-occupancy check decodes one"
    );
    let mut unknown = good.clone();
    unknown.chain = Some("NOPE".into());
    assert_eq!(
        state_occupancy_vpc(c.sources(), &unknown, &policy).unwrap_err(),
        "`NOPE` is not a hidden-Markov chain of the model (FEV1): name an endpoint with its own \
         chain or a shared chain"
    );
    let mut named = good.clone();
    named.chain = Some("FEV1".into());
    assert_eq!(
        state_occupancy_vpc(c.sources(), &named, &policy)
            .unwrap()
            .chain,
        "FEV1"
    );
    // A population the plan cannot evaluate has no observed side to leave a subject out of.
    let mut renamed = c.events.clone();
    renamed["covariates"][0]["id"] = json!("ARM");
    for r in renamed["records"].as_array_mut().unwrap() {
        if r["kind"] == "covariate_value" {
            r["covariate"] = json!("ARM");
        }
    }
    let renamed = population_of(&renamed);
    let mut unreadable = c.sources();
    unreadable.population = &renamed;
    let error = state_occupancy_vpc(unreadable, &good, &policy).unwrap_err();
    assert!(
        error.starts_with(
            "subject s01's observed records cannot be decoded (the population evaluation failed: "
        ),
        "{error}"
    );
    assert!(
        error.ends_with(
            "); the observed side of a state-occupancy check has no denominator to leave a \
             subject out of"
        ),
        "{error}"
    );
}

/// `check_design` resolves the chain as the check does: refused on a plan with none, with two
/// undeclared, or with a FREM block; a named or only chain's members are the endpoints read.
#[test]
fn the_design_check_resolves_the_chain_the_check_reads() {
    let population = population_of(&hmm_events(2));
    let good = request("drawn_paths", "viterbi", &EDGES);
    let two = fitted(ARM_SPLIT);
    assert_eq!(
        check_design(&two.plan, &population, DesignRequest::StateOccupancy(&good)).unwrap_err(),
        "the model has 2 hidden-Markov chains (FEV1_PBO, FEV1_TRT): declare `chain`"
    );
    let mut named = good.clone();
    named.chain = Some("FEV1_TRT".into());
    assert_eq!(
        check_design(
            &two.plan,
            &population,
            DesignRequest::StateOccupancy(&named)
        )
        .unwrap(),
        vec!["FEV1_TRT".to_string()]
    );
    let shared = fitted(SHARED);
    assert_eq!(
        check_design(
            &shared.plan,
            &population,
            DesignRequest::StateOccupancy(&good)
        )
        .unwrap(),
        vec!["FEV1".to_string(), "PRO".to_string()]
    );
    let frem = fitted(FREM);
    assert_eq!(
        check_design(
            &frem.plan,
            &population,
            DesignRequest::StateOccupancy(&good)
        )
        .unwrap_err(),
        "a state-occupancy check decodes a chain at the response effects' conditional mode; a \
         FREM model's decoding is not built"
    );
    let mut invalid = good.clone();
    invalid.minimum_visits = 0;
    assert_eq!(
        check_design(
            &two.plan,
            &population,
            DesignRequest::StateOccupancy(&invalid)
        )
        .unwrap_err(),
        "the state-occupancy VPC request is invalid: minimum_visits: at least one"
    );
}

// --- The summary on hand-built visits ---------------------------------------------------------

fn visit(subject: &str, row: usize, time: f64, occupancy: [f64; 2]) -> Visit {
    Visit {
        subject: subject.into(),
        time,
        records: vec![(row, "E".into())],
        occupancy: occupancy.to_vec(),
    }
}

fn states() -> Vec<String> {
    vec!["a".into(), "b".into()]
}

/// Distinct-x bins, a visit outside declared edges, a visit with no x and an absent replicate
/// visit, each recounted here.
#[test]
fn the_summary_bins_excludes_and_counts_absent_replicate_visits_by_name() {
    let visits = vec![
        visit("s1", 1, 1.0, [1.0, 0.0]),
        visit("s1", 2, 2.0, [0.25, 0.75]),
        visit("s2", 3, 1.0, [0.5, 0.5]),
        visit("s2", 4, 9.0, [0.0, 1.0]),
    ];
    let x = vec![Some(1.0), Some(2.0), Some(1.0), None];
    let strata = vec!["all".to_string(); 4];
    let p = |v: [f64; 2]| ReplicateVisit::Present(v.to_vec());
    let replicate_visits = vec![
        vec![p([1.0, 0.0]), p([0.0, 1.0]), p([1.0, 0.0])],
        vec![p([0.0, 1.0]), ReplicateVisit::Absent, p([0.5, 0.5])],
        vec![p([0.0, 1.0]), p([0.0, 1.0]), p([1.0, 0.0])],
        vec![p([1.0, 0.0]); 3],
    ];
    let inputs = OccupancyInputs {
        visits: &visits,
        x: &x,
        strata: &strata,
        replicate_visits: &replicate_visits,
        replicates: 3,
    };
    let mut r = request("decoded_replicates", "smoothed", &EDGES);
    r.binning = serde_json::from_value(json!({"kind": "distinct_x", "maximum": 5})).unwrap();
    r.interval = 0.5;
    let s = summarize(&r, "E", vec!["E".into()], &states(), &inputs).unwrap();
    assert_eq!(s.excluded.len(), 1);
    assert_eq!(
        (
            s.excluded[0].subject.as_str(),
            s.excluded[0].source_row,
            s.excluded[0].reason.as_str()
        ),
        ("s2", 4, "no dose at or before the visit (time after dose)")
    );
    let bins = &s.strata[0].bins;
    assert_eq!(bins.len(), 2);
    // x = 1: visits 0 and 2.
    assert_eq!((bins[0].lower, bins[0].upper, bins[0].x), (1.0, 1.0, 1.0));
    assert_eq!(bins[0].visits, 2);
    assert_eq!(bins[0].decoded_occupancy, vec![1.5, 0.5]);
    assert_eq!(bins[0].simulated_absent, 0);
    // Replicate shares of state `a` at x = 1: (1 + 0)/2, (0 + 0)/2, (1 + 1)/2.
    let a: Vec<f64> = vec![0.5, 0.0, 1.0];
    assert!(close(bins[0].shares[0].median, type7(&a, 0.5)));
    assert!(close(bins[0].shares[0].lower, type7(&a, 0.25)));
    assert!(close(bins[0].shares[0].upper, type7(&a, 0.75)));
    // x = 2: visit 1, absent in replicate 1.
    assert_eq!(bins[1].visits, 1);
    assert_eq!(bins[1].simulated_expected, 3);
    assert_eq!(bins[1].simulated_absent, 1);
    assert_eq!(bins[1].shares[1].defined_replicates, 2);
    assert!(close(bins[1].shares[1].median, 0.75));
    assert_eq!(
        s.notes.last().unwrap(),
        "1 replicate visits absent (a failed simulation, mode search or decoding), left out of \
         their replicate's shares and counted"
    );
    // Under the refuse policy the absent visit refuses the check.
    r.failure_policy = mantra_predictive_check::vpc::FailurePolicy::Refuse;
    assert_eq!(
        summarize(&r, "E", vec!["E".into()], &states(), &inputs).unwrap_err(),
        "1 replicate visits are absent and the failure policy refuses the check"
    );
    // Declared edges that stop short of a visit leave it out by name; `minimum_visits` leaves a
    // thinner side undefined.
    let mut edges = request("decoded_replicates", "smoothed", &[0.0, 1.5]);
    edges.minimum_visits = 2;
    let s = summarize(&edges, "E", vec!["E".into()], &states(), &inputs).unwrap();
    let outside: Vec<_> = s
        .excluded
        .iter()
        .filter(|e| e.reason == "outside the declared bin edges")
        .map(|e| (e.subject.as_str(), e.source_row))
        .collect();
    assert_eq!(outside, vec![("s1", 2)]);
    assert_eq!(s.strata[0].bins.len(), 1);
    assert!(close(s.strata[0].bins[0].shares[0].decoded, 0.75));
    // Replicate 1 has two present visits in the bin; the others too.
    assert_eq!(s.strata[0].bins[0].shares[0].defined_replicates, 3);
    // No visit at all is refused by the chain's name; an invalid request before anything.
    let none = OccupancyInputs {
        visits: &[],
        x: &[],
        strata: &[],
        replicate_visits: &[],
        replicates: 3,
    };
    assert_eq!(
        summarize(&edges, "copd", vec![], &states(), &none).unwrap_err(),
        "the chain `copd` has no scored visit to check"
    );
    edges.interval = 0.0;
    assert_eq!(
        summarize(&edges, "copd", vec![], &states(), &none).unwrap_err(),
        "the state-occupancy VPC request is invalid: interval: 0 is not in (0, 1)"
    );
}

/// A Viterbi state the chain does not declare is refused by name; records at one time are one
/// visit.
#[test]
fn a_decoding_is_read_into_visits_and_an_undeclared_state_is_refused() {
    let record = |row: usize, time: f64, viterbi: &str, endpoint: Option<&str>| RecordDecoding {
        source_row: row,
        time,
        record_state: "observed".into(),
        observation: Some(1.0),
        prediction: 1.0,
        predicted: vec![0.5, 0.5],
        filtered: vec![0.5, 0.5],
        smoothed: vec![0.2, 0.8],
        viterbi: SemanticId(viterbi.into()),
        pseudo_residual: None,
        endpoint: endpoint.map(|e| SemanticId(e.into())),
    };
    let decoding = SubjectDecoding {
        subject: SubjectId("s1".into()),
        eta: vec![],
        negative_log_likelihood: 0.0,
        viterbi_log_probability: 0.0,
        expected_occupancy: vec![0.4, 1.6],
        records: vec![
            record(1, 1.0, "b", Some("X")),
            record(2, 1.0, "b", Some("Y")),
            record(3, 2.0, "a", None),
        ],
    };
    let visits = visits_of("s1", &decoding, &states(), DecodedState::Viterbi, "Z").unwrap();
    assert_eq!(visits.len(), 2);
    assert_eq!(
        visits[0].records,
        vec![(1, "X".to_string()), (2, "Y".to_string())]
    );
    assert_eq!(visits[0].occupancy, vec![0.0, 1.0]);
    assert_eq!(visits[1].records, vec![(3, "Z".to_string())]);
    assert_eq!(visits[1].occupancy, vec![1.0, 0.0]);
    let smoothed = visits_of("s1", &decoding, &states(), DecodedState::Smoothed, "Z").unwrap();
    assert_eq!(smoothed[1].occupancy, vec![0.2, 0.8]);
    let mut odd = decoding.clone();
    odd.records[2].viterbi = SemanticId("c".into());
    assert_eq!(
        visits_of("s1", &odd, &states(), DecodedState::Viterbi, "Z").unwrap_err(),
        "the decoding names a state `c` the chain does not declare"
    );
}

/// A censored observed record stays censored at its limit in each replicate's events, and a draw
/// censored above a limit, or at the limit a draw placed with its record, is carried in as a
/// right-censored record; a simulation record the design does not have, and bins the visits
/// cannot fill, are refused by name.
#[test]
fn censored_draws_are_carried_into_each_replicates_events() {
    let mut events = hmm_events(2);
    for r in events["records"].as_array_mut().unwrap() {
        if r["subject"] == "s01" && r["source_row"] == 1 {
            r["kind"] = json!("censored_observation");
            r["direction"] = json!("left");
            r["lloq"] = json!(5.0);
            r.as_object_mut().unwrap().remove("value");
        }
    }
    let model = fitted(HMM);
    let population = population_of(&events);
    let simulation = simulate(&model.plan, &population, config(3), &model.hash);
    let policy = RuntimePolicy::default();
    let request = request("decoded_replicates", "smoothed", &EDGES);
    let first_of = |simulation: &SimulationReport, rep: usize, subject: &str| {
        simulation
            .records
            .iter()
            .position(|r| r.replicate == rep && r.subject.0 == subject)
            .unwrap()
    };
    let mut drawn = simulation.clone();
    // The censored template drew below its limit in every replicate.
    let at = first_of(&drawn, 0, "s01");
    assert_eq!(
        mantra_predictive_check::records::simulated_value(&drawn.records[at]),
        mantra_predictive_check::records::SimulatedValue::Censored
    );
    let at = first_of(&drawn, 1, "s02");
    let t = drawn.records[at].time;
    drawn.records[at].record_state = mantra_engine::PredictionRecordState::Censored;
    drawn.records[at].simulated_observation = Some(t);
    drawn.records[at].uloq = Some(t);
    let at = first_of(&drawn, 2, "s02");
    drawn.records[at].record_state = mantra_engine::PredictionRecordState::Censored;
    drawn.records[at].simulated_observation = Some(9.0);
    drawn.records[at].uloq = Some(4.0);
    let absent = |s: &mantra_predictive_check::state_occupancy::StateOccupancyVpcSummary| {
        s.strata[0]
            .bins
            .iter()
            .map(|b| b.simulated_absent)
            .collect::<Vec<_>>()
    };
    let summary = state_occupancy_vpc(
        sources(&model.plan, &model.hash, &population, &drawn),
        &request,
        &policy,
    )
    .unwrap();
    // Replicates 0 and 1 (a draw below the record's own limit, a draw at the limit placed with
    // it) decode; replicate 2's draw above a limit its record does not declare has no censoring
    // limit, and the replicate's evaluation fails for every subject, each named.
    let failed: Vec<_> = summary
        .failed_replicate_subjects
        .iter()
        .map(|f| (f.replicate, f.subject.as_str()))
        .collect();
    assert_eq!(failed, vec![(2, "s01"), (2, "s02")]);
    for f in &summary.failed_replicate_subjects {
        assert!(
            f.reason.starts_with("the population evaluation failed: ")
                && f.reason
                    .contains("a censored record carries no censoring limit"),
            "{f:?}"
        );
    }
    assert_eq!(absent(&summary), vec![20, 20, 20]);
    // Capturing subject failures, the replicate keeps the subject it can evaluate.
    let capture = RuntimePolicy {
        capture_subject_failures: true,
        ..RuntimePolicy::default()
    };
    let summary = state_occupancy_vpc(
        sources(&model.plan, &model.hash, &population, &drawn),
        &request,
        &capture,
    )
    .unwrap();
    let failed: Vec<_> = summary
        .failed_replicate_subjects
        .iter()
        .map(|f| (f.replicate, f.subject.as_str()))
        .collect();
    assert_eq!(failed, vec![(2, "s02")]);
    assert!(
        summary.failed_replicate_subjects[0]
            .reason
            .starts_with("its conditional mode search failed: "),
        "{:?}",
        summary.failed_replicate_subjects
    );
    assert_eq!(absent(&summary), vec![10, 10, 10]);
    // A record the design does not have.
    let mut extra = simulation.clone();
    let mut stray = extra.records[0].clone();
    stray.source_row = 77_777;
    extra.records.push(stray);
    assert_eq!(
        state_occupancy_vpc(
            support::sources(&model.plan, &model.hash, &population, &extra),
            &request,
            &policy
        )
        .unwrap_err(),
        "the simulation has a record (subject s01, row 77777, endpoint FEV1) the observed design \
         does not: the simulation is not of these events"
    );
    let mut narrow = request.clone();
    narrow.binning = serde_json::from_value(json!({"kind": "distinct_x", "maximum": 2})).unwrap();
    assert_eq!(
        state_occupancy_vpc(
            support::sources(&model.plan, &model.hash, &population, &simulation),
            &narrow,
            &policy
        )
        .unwrap_err(),
        "30 distinct x values exceed the declared maximum of 2 bins: declare edges or \
         equal-count bins"
    );
}

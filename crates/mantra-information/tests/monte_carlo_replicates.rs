//! How a Monte Carlo replicate dataset is rebuilt from simulated records, record state by record
//! state, and the refusals of the Monte Carlo information entry points: no samples, or a plan
//! without the level an entry point integrates over, each refused by name.

use mantra_data::{compile_event_document, load_event_document, EventKind, SegmentedPopulation};
use mantra_engine::{PredictionRecordState, SimulatedRecord};
use mantra_information::{
    construct_replicate_population, monte_carlo_expected_fim,
    monte_carlo_group_chain_score_information, monte_carlo_group_occasion_score_information,
    monte_carlo_group_score_information, monte_carlo_occasion_score_information,
    monte_carlo_score_information, MonteCarloInformationConfig,
};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};

fn load(model: &[u8], events: &[u8]) -> (ExecutableModelPlan, SegmentedPopulation) {
    let plan = load_model_package(model)
        .unwrap()
        .package
        .compile()
        .unwrap();
    let events = load_event_document(events).unwrap();
    (plan, compile_event_document(&events.document).unwrap())
}

fn oral() -> (ExecutableModelPlan, SegmentedPopulation) {
    load(
        include_bytes!("../../../fixtures/one_compartment_oral.model.json"),
        include_bytes!("../../../fixtures/one_compartment_oral.events.json"),
    )
}

/// A simulated record of `subject`'s template row `row`, in `state`.
fn simulated(
    population: &SegmentedPopulation,
    subject: usize,
    row: usize,
    state: PredictionRecordState,
    value: Option<f64>,
    lloq: Option<f64>,
) -> SimulatedRecord {
    let template = population.subjects[subject]
        .events
        .iter()
        .find(|e| e.source_row == row)
        .unwrap();
    SimulatedRecord {
        cause: None,
        grid: false,
        replicate: 0,
        subject: template.subject.clone(),
        time: template.time,
        source_row: row,
        endpoint: None,
        prediction: 1.0,
        simulated_observation: value,
        record_state: state,
        lloq,
        uloq: None,
        hidden_state: None,
        eta: vec![0.0; 3],
        mixture_class: None,
    }
}

/// The rows of `subject` that carry an observation or a censored observation, in order.
fn observation_rows(population: &SegmentedPopulation, subject: usize) -> Vec<usize> {
    population.subjects[subject]
        .events
        .iter()
        .filter(|e| {
            matches!(
                e.event,
                EventKind::Observation { .. } | EventKind::CensoredObservation { .. }
            )
        })
        .map(|e| e.source_row)
        .collect()
}

/// A one-subject population of the template's first subject.
fn first_subject(population: &SegmentedPopulation) -> SegmentedPopulation {
    SegmentedPopulation {
        subjects: vec![population.subjects[0].clone()],
        total_records: population.subjects[0].events.len(),
        declarations: population.declarations.clone(),
    }
}

/// Every simulated state rebuilds its own event kind: an observed value replaces the template's,
/// a censored one keeps its limit, a missing record is a missing observation and an excluded one
/// an excluded observation with the reason it was retained; doses are carried through unchanged.
#[test]
fn each_simulated_state_rebuilds_its_own_record_kind() {
    let (plan, population) = oral();
    let template = first_subject(&population);
    let rows = observation_rows(&template, 0);
    assert!(rows.len() >= 4, "{rows:?}");
    let states = [
        (PredictionRecordState::Observed, Some(1.25), None),
        (PredictionRecordState::Missing, None, None),
        (PredictionRecordState::Excluded, None, None),
        (PredictionRecordState::Censored, None, Some(0.1)),
    ];
    let records: Vec<SimulatedRecord> = rows
        .iter()
        .enumerate()
        .map(|(i, &row)| {
            let (state, value, lloq) = states[i.min(3)];
            let (value, lloq) = if i > 3 {
                (Some(2.0 + i as f64), None)
            } else {
                (value, lloq)
            };
            let state = if i > 3 {
                PredictionRecordState::Observed
            } else {
                state
            };
            simulated(&template, 0, row, state, value, lloq)
        })
        .collect();
    let rebuilt = construct_replicate_population(&plan, &template, &records).unwrap();
    let event = |row: usize| {
        &rebuilt.subjects[0]
            .events
            .iter()
            .find(|e| e.source_row == row)
            .unwrap()
            .event
    };
    assert_eq!(event(rows[0]), &EventKind::Observation { value: 1.25 });
    assert_eq!(event(rows[1]), &EventKind::MissingObservation);
    match event(rows[2]) {
        EventKind::ExcludedObservation { value, reason } => {
            assert_eq!(*value, None);
            assert_eq!(reason, "retained simulated exclusion");
        }
        other => panic!("expected an excluded observation, got {other:?}"),
    }
    match event(rows[3]) {
        EventKind::CensoredObservation { lloq, uloq, .. } => {
            assert_eq!(*lloq, Some(0.1));
            assert_eq!(*uloq, None);
        }
        other => panic!("expected a censored observation, got {other:?}"),
    }
    for (i, &row) in rows.iter().enumerate().skip(4) {
        assert_eq!(
            event(row),
            &EventKind::Observation {
                value: 2.0 + i as f64
            }
        );
    }
    let doses = |p: &SegmentedPopulation| {
        p.subjects[0]
            .events
            .iter()
            .filter(|e| matches!(e.event, EventKind::Dose { .. }))
            .cloned()
            .collect::<Vec<_>>()
    };
    assert_eq!(doses(&rebuilt), doses(&template));
    assert_eq!(rebuilt.total_records, template.total_records);
}

/// What a replicate cannot be rebuilt from is refused by subject and row: a template observation
/// with no simulated record, an observed record without a value, a censored record without a
/// limit, and an aggregate state (issue #206).
#[test]
fn a_replicate_that_cannot_be_rebuilt_is_refused_by_subject_and_row() {
    let (plan, population) = oral();
    let template = first_subject(&population);
    let subject = template.subjects[0].subject.0.clone();
    let rows = observation_rows(&template, 0);
    let observed = |row: usize| {
        simulated(
            &template,
            0,
            row,
            PredictionRecordState::Observed,
            Some(1.0),
            None,
        )
    };
    let all_but = |skip: usize, replacement: Option<SimulatedRecord>| {
        rows.iter()
            .enumerate()
            .filter_map(|(i, &row)| {
                if i == skip {
                    replacement.clone()
                } else {
                    Some(observed(row))
                }
            })
            .collect::<Vec<_>>()
    };

    let error = construct_replicate_population(&plan, &template, &all_but(1, None))
        .unwrap_err()
        .to_string();
    assert!(
        error.contains(&format!(
            "missing simulated record for subject {subject} source row {}",
            rows[1]
        )),
        "{error}"
    );

    let no_value = simulated(
        &template,
        0,
        rows[2],
        PredictionRecordState::Observed,
        None,
        None,
    );
    let error = construct_replicate_population(&plan, &template, &all_but(2, Some(no_value)))
        .unwrap_err()
        .to_string();
    assert!(
        error.contains(&format!(
            "simulated observed record missing value for subject {subject} row {}",
            rows[2]
        )),
        "{error}"
    );

    let no_limit = simulated(
        &template,
        0,
        rows[0],
        PredictionRecordState::Censored,
        None,
        None,
    );
    let error = construct_replicate_population(&plan, &template, &all_but(0, Some(no_limit)))
        .unwrap_err()
        .to_string();
    assert!(
        error.contains(&format!(
            "simulated censored record carries no censoring limit for subject {subject} row {}",
            rows[0]
        )),
        "{error}"
    );

    let aggregate = simulated(
        &template,
        0,
        rows[0],
        PredictionRecordState::Aggregate,
        None,
        None,
    );
    let error = construct_replicate_population(&plan, &template, &all_but(0, Some(aggregate)))
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("cannot rebuild an aggregate (summary-statistic) record (issue #206)")
            && error.contains(&format!("row {}", rows[0])),
        "{error}"
    );
}

/// No Monte Carlo average exists over zero replicates: every entry point refuses `samples = 0`
/// by name, rather than returning an empty or zero matrix.
#[test]
fn zero_samples_are_refused_by_every_entry_point() {
    let policy = RuntimePolicy::default();
    let (plan, population) = oral();
    let error = monte_carlo_expected_fim(
        &plan,
        &population,
        &policy,
        &MonteCarloInformationConfig {
            samples: 0,
            seed: 1,
        },
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("Monte Carlo expected FIM requires at least 1 sample"),
        "{error}"
    );
    let error = monte_carlo_score_information(&plan, &population, &policy, 0, 1)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("Monte Carlo score information requires at least 1 sample"),
        "{error}"
    );

    let (iov, iov_population) = load(
        include_bytes!("../../../fixtures/one_compartment_oral_bounded_iov.model.json"),
        include_bytes!("../../../fixtures/one_compartment_oral_iov.events.json"),
    );
    assert!(iov.occasion_block.is_some());
    let error = monte_carlo_occasion_score_information(&iov, &iov_population, &policy, 0, 1)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("Monte Carlo score information requires at least 1 sample"),
        "{error}"
    );
    let error = monte_carlo_occasion_score_information(&plan, &population, &policy, 4, 1)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("monte_carlo_occasion_score_information needs an occasion-level block"),
        "{error}"
    );

    let (group_occasion, group_population) = load(
        include_bytes!("../../../fixtures/one_compartment_iv_bolus_group_iov.model.json"),
        include_bytes!("../../../fixtures/one_compartment_iv_bolus_group_iov.events.json"),
    );
    let group_only = load_model_package(include_bytes!(
        "../../../fixtures/one_compartment_iv_bolus_group_only.model.json"
    ))
    .unwrap()
    .package
    .compile()
    .unwrap();
    for (name, result) in [
        (
            "group",
            monte_carlo_group_score_information(&group_only, &group_population, &policy, 0, 1),
        ),
        (
            "group chain",
            monte_carlo_group_chain_score_information(
                &group_only,
                &group_population,
                &policy,
                0,
                1,
            ),
        ),
        (
            "group occasion",
            monte_carlo_group_occasion_score_information(
                &group_occasion,
                &group_population,
                &policy,
                0,
                1,
            ),
        ),
    ] {
        let error = result.unwrap_err().to_string();
        assert!(
            error.contains("Monte Carlo score information requires at least 1 sample"),
            "{name}: {error}"
        );
    }
}

//! Runtime-only trajectory probes (issue #64): injecting `EventKind::AnalysisProbe` records into
//! a subject's raw event stream and reading back the internal, never-serialized `TrajectoryPoint`s
//! a kernel's forward loop answers them with.

pub use mantra_data::AnalysisProbeSide;
use mantra_data::{execution_order, EventKind, EventRecord, SubjectEvents};
use mantra_types::SemanticId;

/// An internal-only trajectory sample: never a [`crate::Prediction`], never scored, never present
/// in a [`crate::simulate::SimulationReport`]. Produced by a kernel's forward loop when it answers
/// an `EventKind::AnalysisProbe` record.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct TrajectoryPoint {
    pub time: f64,
    /// Index into `ExecutableModelPlan::endpoints`.
    pub endpoint: usize,
    pub value: f64,
    /// The first-order gradient of `value` with respect to the decision coordinates of a
    /// decision-seeded plan (issue #66 stage 3); empty for every other plan.
    pub gradient: Vec<f64>,
    pub side: AnalysisProbeSide,
    /// The complete finite component state (compartment amounts, in
    /// `CompiledComponent::compartment_names` order) at this read, for the kernels whose state is
    /// exactly that; `None` for a kernel whose state includes an absorption dose history that no
    /// amount vector captures (transit absorption, absorption-model mammillary, transit-dosed
    /// `generic_ode`). Periodic-convergence certification compares this, never the endpoint alone.
    pub state: Option<Vec<f64>>,
    /// Every readable amount by name (`CompiledComponent::state_read_names`): the disposition
    /// compartments plus, for an absorption-history kernel, its absorption stages and their
    /// `unabsorbed` sum (issue #100). `None` where the kernel does not expose them.
    pub amounts: Option<std::collections::BTreeMap<String, f64>>,
    /// The linear system the kernel propagates at this read (issue #237), in `state`'s order:
    /// what an `integral_to_infinity` tail is certified from. `None` for a kernel that is not
    /// linear in its state or exposes no complete state.
    pub generator: Option<LinearGenerator>,
}

impl LinearGenerator {
    /// The one-compartment kernel's system in its probe state order `[central, depot]` (the depot
    /// only for an extravascular component): elimination `k`, absorption `ka` into central, an
    /// intravenous infusion `infusion` into central, and the concentration `central / v`.
    pub(crate) fn one_compartment(k: f64, ka: Option<f64>, v: f64, infusion: f64) -> Self {
        match ka {
            Some(ka) => Self {
                rates: vec![vec![-k, ka], vec![0.0, -ka]],
                inflow: vec![infusion, 0.0],
                output: vec![1.0 / v, 0.0],
                offset: 0.0,
            },
            None => Self {
                rates: vec![vec![-k]],
                inflow: vec![infusion],
                output: vec![1.0 / v],
                offset: 0.0,
            },
        }
    }
}

/// `dx/dt = A x + u`, `y = c' x + offset` (issue #237): the parameters in force at a probe of a
/// linear kernel, with `x` the probe's `state`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct LinearGenerator {
    /// `A`, indexed `[to][from]`.
    pub rates: Vec<Vec<f64>>,
    /// `u`: the constant inputs in force (infusions, a constant term).
    pub inflow: Vec<f64>,
    /// `c`: the endpoint's read-out of each state entry.
    pub output: Vec<f64>,
    /// The read-out at the zero state, zero for a read-out linear in the state.
    pub offset: f64,
}

/// Inserts one runtime-only `EventKind::AnalysisProbe { side }` record per requested probe time
/// into `subject`'s own raw (un-lowered) event stream, merged under the existing
/// [`mantra_data::execution_order`] total order — the exact analogue of
/// `mantra_engine::occasions::lower_for_execution`'s own `EventKind::OccasionSwitch` injection,
/// except probes are requested by the analysis layer rather than derived from an occasion
/// schedule.
///
/// `side` is encoded through `execution_order`'s own `order` tiebreak, not a new comparator:
/// `Before` gets `order = Some(i32::MIN)`, `After` gets `order = Some(i32::MAX)`, so a probe at
/// exactly a dose/reset/infusion boundary's own timestamp sorts strictly before/after every real
/// record at that timestamp regardless of the real record's own (typically small, explicit)
/// `order` value. Probe `source_row`s are assigned in a reserved range starting one past the
/// subject's own highest `source_row`, in probe-time order, so `execution_order`'s `source_row`
/// tiebreak among same-time/same-side probes is deterministic and collision-free with every real
/// record.
///
/// Every injected probe carries `endpoint` in its own `EventRecord.endpoint` field, exactly like
/// an `Observation` record — a kernel resolves it the same way, through
/// `ExecutableModelPlan::endpoint_index`, so a kernel with more than one structural readout (e.g.
/// `generic_ode`'s `endpoint_compartment`) answers a probe with the *same* per-endpoint accessor
/// an observation of that endpoint would use.
///
/// Injection happens on the *raw* scenario, before any kernel-internal dose lowering
/// (`mantra_data::lower_doses_for_execution` and friends): `AnalysisProbe` carries no state
/// action, so every existing lowering pass already passes it through unchanged alongside the
/// other observation-like record kinds it already forwards.
pub(crate) fn lower_probes_for_execution(
    subject: &SubjectEvents,
    endpoint: &SemanticId,
    probes: &[(f64, AnalysisProbeSide)],
) -> SubjectEvents {
    if probes.is_empty() {
        return subject.clone();
    }
    let next_source_row = subject
        .events
        .iter()
        .map(|record| record.source_row)
        .max()
        .map_or(0, |max| max + 1);
    let mut events = subject.events.clone();
    for (index, (time, side)) in probes.iter().enumerate() {
        let order = match side {
            AnalysisProbeSide::Before => i32::MIN,
            AnalysisProbeSide::After => i32::MAX,
        };
        events.push(EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            subject: subject.subject.clone(),
            time: *time,
            order: Some(order),
            source_row: next_source_row + index,
            endpoint: Some(endpoint.clone()),
            event: EventKind::AnalysisProbe { side: *side },
        });
    }
    events.sort_by(execution_order);
    SubjectEvents {
        subject: subject.subject.clone(),
        events,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_types::SubjectId;

    fn endpoint_id() -> SemanticId {
        SemanticId("CONC".into())
    }

    fn record(time: f64, order: Option<i32>, source_row: usize, event: EventKind) -> EventRecord {
        EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId("s1".into()),
            time,
            order,
            source_row,
            event,
        }
    }

    fn subject(events: Vec<EventRecord>) -> SubjectEvents {
        SubjectEvents {
            subject: SubjectId("s1".into()),
            events,
        }
    }

    #[test]
    fn empty_probes_leaves_the_subject_unchanged() {
        let original = subject(vec![record(
            0.0,
            None,
            0,
            EventKind::Observation { value: 1.0 },
        )]);
        let lowered = lower_probes_for_execution(&original, &endpoint_id(), &[]);
        assert_eq!(lowered, original);
    }

    #[test]
    fn before_side_sorts_ahead_of_a_coincident_real_record() {
        let original = subject(vec![record(
            1.0,
            None,
            0,
            EventKind::BolusDose { amount: 10.0 },
        )]);
        let lowered = lower_probes_for_execution(
            &original,
            &endpoint_id(),
            &[(1.0, AnalysisProbeSide::Before)],
        );
        assert_eq!(lowered.events.len(), 2);
        assert!(matches!(
            lowered.events[0].event,
            EventKind::AnalysisProbe {
                side: AnalysisProbeSide::Before
            }
        ));
        assert_eq!(lowered.events[0].endpoint, Some(endpoint_id()));
        assert!(matches!(
            lowered.events[1].event,
            EventKind::BolusDose { .. }
        ));
    }

    #[test]
    fn after_side_sorts_behind_a_coincident_real_record() {
        let original = subject(vec![record(
            1.0,
            None,
            0,
            EventKind::BolusDose { amount: 10.0 },
        )]);
        let lowered = lower_probes_for_execution(
            &original,
            &endpoint_id(),
            &[(1.0, AnalysisProbeSide::After)],
        );
        assert_eq!(lowered.events.len(), 2);
        assert!(matches!(
            lowered.events[0].event,
            EventKind::BolusDose { .. }
        ));
        assert!(matches!(
            lowered.events[1].event,
            EventKind::AnalysisProbe {
                side: AnalysisProbeSide::After
            }
        ));
    }

    #[test]
    fn probe_source_rows_never_collide_with_real_records() {
        let original = subject(vec![
            record(0.0, None, 5, EventKind::BolusDose { amount: 10.0 }),
            record(2.0, None, 9, EventKind::Observation { value: 1.0 }),
        ]);
        let lowered = lower_probes_for_execution(
            &original,
            &endpoint_id(),
            &[
                (0.5, AnalysisProbeSide::After),
                (1.5, AnalysisProbeSide::After),
            ],
        );
        let mut source_rows: Vec<usize> = lowered
            .events
            .iter()
            .map(|record| record.source_row)
            .collect();
        source_rows.sort_unstable();
        source_rows.dedup();
        assert_eq!(source_rows.len(), lowered.events.len());
        assert!(lowered
            .events
            .iter()
            .filter(|record| matches!(record.event, EventKind::AnalysisProbe { .. }))
            .all(|record| record.source_row > 9));
    }

    #[test]
    fn probes_are_ordered_by_time() {
        let original = subject(vec![]);
        let lowered = lower_probes_for_execution(
            &original,
            &endpoint_id(),
            &[
                (2.0, AnalysisProbeSide::After),
                (0.5, AnalysisProbeSide::After),
                (1.0, AnalysisProbeSide::After),
            ],
        );
        let times: Vec<f64> = lowered.events.iter().map(|record| record.time).collect();
        assert_eq!(times, vec![0.5, 1.0, 2.0]);
    }
}

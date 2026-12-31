//! Scoring a batch's records where its solves are (issue #480): one number back per item, and no
//! state.
//!
//! An item whose work is one [`crate::observation_nll_at_eta`] needs its states only to read each
//! record's prediction and to add the record's term. Both are recorded from the engine's own
//! source ([`OdeScoring`]): an output's expression through `mantra_model`'s `read_out`, a term
//! through `residual_law`. What does not change between items is a subject's table of
//! [`OdeRead`]s, in the engine's row order, each at a place of the subject's [`OdeSchedule`]. The
//! back end adds the terms in the table's order to the lane's sum, which starts at the terms of
//! the records before the first solve: the pass to that solve has read those already.
//!
//! The contract is the engine's bits or no answer. A plan, a subject or an item outside it keeps
//! the route of every other work (its states come back and the engine reads them), with the reason
//! counted in [`super::OdeBatchReport::unscored`]. No pass over the answers would notice a table
//! that is not the engine's, so the first item of each table is evaluated by the engine as well,
//! and a table whose two values differ is never used.

use std::collections::HashMap;
use std::sync::Arc;

use mantra_data::{EventKind, SubjectEvents};
use mantra_model::lanes::recorded::{record_all_arms, Recorded, ScalarProgram};
use mantra_model::lanes::{JetAlgebra, LaneMask, LaneScalar};
use mantra_model::read_out::ReadOutTape;
use mantra_model::residual_law::GaussianLaw;
use mantra_model::{CompiledComponent, CompiledEndpoint, ExecutableModelPlan, TapeIdentity};
use mantra_types::{CensoringDirection, SemanticId};

use super::{answers, OdeSchedule, MAX_ARMS};

/// Where a record reads the state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReadPlace {
    /// Before the lane's first solve.
    Start,
    /// The state a solve reports at this target (an index into [`OdeSchedule::times`]).
    Target(usize),
    /// The lane's state just before this operation of its schedule; their count is its end.
    Before(usize),
}

/// What a record adds to its lane's sum.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RecordNumber {
    /// Nothing: a missing or excluded record, whose prediction the engine forms all the same.
    /// Where it cannot, the item is an error.
    None,
    /// The term of this observation.
    Observed(f64),
    /// The term of an observation below this limit.
    Below(f64),
}

impl RecordNumber {
    /// Which of the three it is, and its number.
    pub fn parts(self) -> (i32, f64) {
        match self {
            Self::None => (0, 0.0),
            Self::Observed(number) => (1, number),
            Self::Below(limit) => (2, limit),
        }
    }
}

/// One record of a subject after its first solve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OdeRead {
    pub place: ReadPlace,
    pub endpoint: usize,
    pub number: RecordNumber,
}

/// A subject's records.
#[derive(Debug, Clone, Default, PartialEq)]
pub(super) struct Table {
    /// Those before the first solve: their endpoints and numbers.
    start: Vec<(usize, RecordNumber)>,
    reads: Arc<Vec<OdeRead>>,
}

/// How a prediction is read from the state.
#[derive(Debug, Clone)]
pub enum ReadOut {
    Compartment(usize),
    Output(Box<OutputRead>),
}

/// A declared output: one program per path met, from the lane's leaves of it and then the states.
#[derive(Debug, Clone)]
pub struct OutputRead {
    /// Its leaves' range among a lane's read-out leaves.
    pub first_leaf: usize,
    pub leaves: usize,
    /// The compartment of each state it reads.
    pub state_compartments: Vec<usize>,
    pub paths: Vec<ScalarProgram>,
    tape: ReadOutTape,
}

/// What a back end runs for every record of a batch.
#[derive(Debug, Clone)]
pub struct OdeScoring {
    /// Per endpoint: its read-out, its law and the law's [`LawTerms`].
    pub endpoints: Vec<(ReadOut, GaussianLaw, LawTerms)>,
    /// A lane's read-out leaves.
    pub leaves: usize,
}

/// The records of a batch's lanes, beside its [`super::OdeLanes`].
#[derive(Debug, Clone, Default)]
pub struct OdeRecords {
    pub tables: Vec<Arc<Vec<OdeRead>>>,
    /// Per lane, its table.
    pub table: Vec<usize>,
    /// Per lane in turn, its read-out leaves, then each endpoint's two scales.
    pub leaves: Vec<f64>,
    pub scales: Vec<f64>,
    /// Per lane, the sum its records are added to.
    pub sums: Vec<f64>,
}

/// How a lane ended at a back end that scores.
#[derive(Debug, Clone, PartialEq)]
pub enum LaneScore {
    Sum(f64),
    /// No arm of the right-hand side held at this state, in this operation.
    NoArm {
        state: Vec<f64>,
        operation: usize,
    },
    /// No path of this endpoint's output held at this state.
    NoRead {
        state: Vec<f64>,
        endpoint: usize,
    },
    Unfinished(&'static str),
}

/// What makes two plans' records one scoring.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Key(Vec<(Read, GaussianLaw)>);

#[derive(Debug, Clone, PartialEq)]
enum Read {
    Compartment(usize),
    Output(TapeIdentity),
}

/// A law's term of an observation and of one below a limit, each from the record's number, the
/// prediction and two scales, to the term and a one where the engine has none.
pub type LawTerms = [ScalarProgram; 2];

pub(crate) fn record_terms(law: GaussianLaw) -> Result<LawTerms, String> {
    Ok([record_term(law, false)?, record_term(law, true)?])
}

fn record_term(law: GaussianLaw, is_censored: bool) -> Result<ScalarProgram, String> {
    type Carrier = mantra_model::FirstOrderFixed<0, Recorded>;
    recorded(|numbers| {
        let carried = |at: usize| <Carrier as JetAlgebra>::from_value(numbers[at], 0);
        let (term, undefined) = if is_censored {
            law.censored_term(numbers[0], numbers[1], [numbers[2], numbers[3]])
        } else {
            let (term, undefined) = law.term(numbers[0], &carried(1), &[carried(2), carried(3)]);
            (term.value, undefined)
        };
        (vec![term], undefined)
    })
}

/// The terms as [`crate::record_nll_dual`] gives them to a pass back, on that pass's carrier: from
/// the numbers of [`LawTerms`] to the term, its derivatives in the prediction and in each scale,
/// and a one where the engine has none.
pub(crate) fn record_slopes(law: GaussianLaw) -> Result<LawTerms, String> {
    let censored = law.record_censored_slopes();
    Ok([
        observed_slopes(law)?,
        censored.map_err(|why| why.to_string())?,
    ])
}

fn observed_slopes(law: GaussianLaw) -> Result<ScalarProgram, String> {
    type Carrier = crate::HigherOrderDual<Recorded>;
    let width = 1 + law.scales();
    recorded(|numbers| {
        let seed = |index: usize| {
            let mut dual = <Carrier as JetAlgebra>::from_value(numbers[1 + index], width);
            dual.d1[index] = Recorded::splat(1.0);
            dual
        };
        let scales: Vec<Carrier> = (1..width).map(seed).collect();
        let (term, undefined) = law.term_by_factors(numbers[0], &seed(0), &scales);
        // The gate of every scoring path tests the variance as the value passes form it.
        let variance = law.variance(&seed(0), &scales).value;
        let zero = Recorded::splat(0.0);
        let slope = |at: usize| term.d1.get(at).copied().unwrap_or(zero);
        let outputs = vec![term.value, slope(0), slope(1), slope(2)];
        (outputs, undefined.or(variance.at_most(zero)))
    })
}

/// The program of `term`, from an observation, a prediction and two scales to its outputs, then a
/// one where they do not exist.
fn recorded(
    term: impl Fn(&[Recorded]) -> (Vec<Recorded>, <Recorded as LaneScalar>::Mask),
) -> Result<ScalarProgram, String> {
    record_all_arms(&[1.5, 1.25, 0.5, 0.25], |numbers| {
        let (mut outputs, undefined) = term(numbers);
        let (one, zero) = (Recorded::splat(1.0), Recorded::splat(0.0));
        outputs.push(Recorded::select(undefined, one, zero));
        outputs
    })
    .map(|(program, _)| program)
    .map_err(|why| why.to_string())
}

/// The law of `endpoint`'s records, or why a back end has none of them.
pub(crate) fn law(endpoint: &CompiledEndpoint) -> Result<GaussianLaw, String> {
    let of = GaussianLaw::of(&endpoint.residual).ok_or_else(|| {
        format!(
            "endpoint `{}`'s likelihood is not additive, proportional, combined or lognormal",
            endpoint.id.0
        )
    });
    of.map(|(law, _)| law)
}

/// `plan`'s key, or why its records are the engine's to score.
pub(super) fn key(plan: &ExecutableModelPlan) -> Result<Key, String> {
    if crate::subject_unit::of(plan).is_some() {
        return Err("each subject is a group whose members are scored one by one".into());
    }
    if !plan.residual_effect_bindings.is_empty() {
        return Err("a residual scale has a random effect".into());
    }
    if !plan.spatial_fields.is_empty() || plan.process_noise().is_some() {
        return Err("a prediction depends on more than the state at its record".into());
    }
    let endpoints = plan.endpoints.iter().map(|endpoint| {
        let law = law(endpoint)?;
        if !endpoint.state_reads.is_empty() {
            return Err(format!(
                "endpoint `{}`'s likelihood reads the state",
                endpoint.id.0
            ));
        }
        let read = match (endpoint.compartment_index, endpoint.output) {
            (Some(compartment), _) => Read::Compartment(compartment),
            (None, Some(output)) => {
                let tape = plan.read_out_tape(output).map_err(|why| why.to_string())?;
                Read::Output(tape.identity())
            }
            (None, None) => return Err("an endpoint has no read-out of its own".into()),
        };
        Ok((read, law))
    });
    Ok(Key(endpoints.collect::<Result<_, _>>()?))
}

/// The programs of `plan`'s records, no output's path recorded yet.
pub(super) fn scoring(plan: &ExecutableModelPlan) -> Result<OdeScoring, String> {
    let CompiledComponent::GenericOde(ode) = &plan.kernel else {
        return Err("the plan has no generic_ode component".into());
    };
    let mut leaves = 0;
    let mut endpoints = Vec::new();
    for endpoint in &plan.endpoints {
        let (law, _) = GaussianLaw::of(&endpoint.residual).ok_or("the likelihood has no law")?;
        let read = match (endpoint.compartment_index, endpoint.output) {
            (Some(compartment), _) => ReadOut::Compartment(compartment),
            (None, Some(output)) => {
                let tape = plan.read_out_tape(output).map_err(|why| why.to_string())?;
                let (fixed, random, states) = tape.leaf_ids();
                if fixed.iter().any(|id| {
                    *id == mantra_model::time_leaf_synthetic_id()
                        || mantra_model::clocks::is_clock_slot(id)
                }) {
                    return Err(format!(
                        "endpoint `{}`'s output reads the time",
                        endpoint.id.0
                    ));
                }
                let compartment =
                    |id: &SemanticId| ode.compartments.iter().position(|other| other == id);
                let state_compartments: Option<Vec<usize>> =
                    states.iter().map(compartment).collect();
                let first_leaf = leaves;
                leaves += fixed.len() + random.len();
                ReadOut::Output(Box::new(OutputRead {
                    first_leaf,
                    leaves: leaves - first_leaf,
                    state_compartments: state_compartments
                        .ok_or("an output reads a state that is no compartment")?,
                    paths: Vec::new(),
                    tape,
                }))
            }
            (None, None) => return Err("an endpoint has no read-out of its own".into()),
        };
        endpoints.push((read, law, record_terms(law)?));
    }
    Ok(OdeScoring { endpoints, leaves })
}

impl OdeScoring {
    /// The fixed and the random leaves of every output in turn, as a lane's leaves hold them.
    pub(super) fn leaf_ids(&self) -> impl Iterator<Item = (&[SemanticId], &[SemanticId])> {
        self.endpoints.iter().filter_map(|(read, _, _)| match read {
            ReadOut::Compartment(_) => None,
            ReadOut::Output(output) => {
                let (fixed, random, _) = output.tape.leaf_ids();
                Some((fixed, random))
            }
        })
    }

    /// Adds the path `endpoint`'s output takes at `state`, or finds one recorded since `known`
    /// (each output's count then) that answers there; `false` where there is neither.
    pub(super) fn record_path(
        &mut self,
        endpoint: usize,
        known: &[usize],
        leaves: &[f64],
        state: &[f64],
    ) -> bool {
        let ReadOut::Output(output) = &mut self.endpoints[endpoint].0 else {
            return false;
        };
        let leaves = &leaves[output.first_leaf..output.first_leaf + output.leaves];
        let state: Vec<f64> = output
            .state_compartments
            .iter()
            .map(|&at| state[at])
            .collect();
        let inputs = [leaves, &state[..]].concat();
        if output.paths[known[endpoint]..]
            .iter()
            .any(|path| answers(path, &inputs))
        {
            return true;
        }
        let (fixed, random) = leaves.split_at(output.tape.leaf_ids().0.len());
        match output.tape.record(fixed, random, &state) {
            // A recording that does not answer where it was made would be asked for forever.
            Ok((path, _)) if output.paths.len() < MAX_ARMS && answers(&path, &inputs) => {
                output.paths.push(path);
                true
            }
            _ => false,
        }
    }

    /// Each endpoint's count of recorded paths.
    pub(super) fn known(&self) -> Vec<usize> {
        self.endpoints
            .iter()
            .map(|(read, _, _)| match read {
                ReadOut::Compartment(_) => 0,
                ReadOut::Output(output) => output.paths.len(),
            })
            .collect()
    }
}

/// `subject`'s records at the places its schedule gave its rows, or why they are the engine's to
/// score. `rows` are the observation-like events of its execution stream in order, and `steps` the
/// covariates that step within its schedule.
pub(super) fn table(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    scoring: &OdeScoring,
    rows: &[(usize, ReadPlace)],
    steps: &[SemanticId],
) -> Result<Table, String> {
    if scoring
        .leaf_ids()
        .any(|(fixed, _)| fixed.iter().any(|id| steps.contains(id)))
    {
        return Err("an output reads a covariate that varies in time".into());
    }
    let lowered = crate::dose_events::events_for_execution(plan, subject)
        .map_err(|error| error.to_string())?;
    let (mut start, mut reads) = (Vec::new(), Vec::new());
    for &(event, place) in rows {
        let record = &lowered.events[event];
        let number = match &record.event {
            EventKind::Observation { value } => RecordNumber::Observed(*value),
            EventKind::MissingObservation | EventKind::ExcludedObservation { .. } => {
                RecordNumber::None
            }
            EventKind::CensoredObservation {
                direction: CensoringDirection::Left,
                lloq: Some(limit),
                uloq: None,
            } => RecordNumber::Below(*limit),
            // Which the engine refuses under these laws, by its own name.
            EventKind::CensoredObservation { .. } => {
                return Err("a record censored other than from the left".into())
            }
            EventKind::AggregateObservation { .. } => return Err("an aggregate record".into()),
            _ => return Err("a record that is no observation".into()),
        };
        let endpoint = plan
            .endpoint_index(record.endpoint.as_ref())
            .map_err(|error| error.to_string())?;
        if place == ReadPlace::Start {
            start.push((endpoint, number));
        } else if number != RecordNumber::None
            || matches!(scoring.endpoints[endpoint].0, ReadOut::Output(_))
        {
            // A compartment's own amount is read without a way to fail.
            reads.push(OdeRead {
                place,
                endpoint,
                number,
            });
        }
    }
    Ok(Table {
        start,
        reads: Arc::new(reads),
    })
}

impl Table {
    /// The sum of the records before the first solve at the predictions the pass gave them;
    /// `None` where they are not these records' or a term does not exist.
    pub(super) fn start_sum(
        &self,
        scoring: &OdeScoring,
        predictions: &[f64],
        scales: &[f64],
    ) -> Option<f64> {
        if predictions.len() != self.start.len() {
            return None;
        }
        let mut sum = 0.0;
        for (&(endpoint, number), &prediction) in self.start.iter().zip(predictions) {
            let scales = [scales[2 * endpoint], scales[2 * endpoint + 1]];
            let law = scoring.endpoints[endpoint].1;
            sum += match number {
                RecordNumber::None => continue,
                RecordNumber::Observed(value) => law.term_of_value(value, prediction, scales),
                RecordNumber::Below(limit) => match law.censored_term(limit, prediction, scales) {
                    (term, false) => term,
                    (_, true) => return None,
                },
            };
        }
        sum.is_finite().then_some(sum)
    }

    /// The records after the first solve.
    pub(super) fn reads(&self) -> &Arc<Vec<OdeRead>> {
        &self.reads
    }

    /// Everything it holds, by its bits, after `schedule`'s.
    pub(super) fn bits(&self, schedule: &OdeSchedule) -> Vec<u64> {
        let number = |number: RecordNumber| {
            let (kind, number) = number.parts();
            [kind as u64, number.to_bits()]
        };
        let mut bits = schedule.bits();
        bits.push(self.start.len() as u64);
        for &(endpoint, of) in &self.start {
            bits.push(endpoint as u64);
            bits.extend(number(of));
        }
        for read in self.reads.iter() {
            let (kind, at) = match read.place {
                ReadPlace::Start => (0, 0),
                ReadPlace::Target(at) => (1, at),
                ReadPlace::Before(at) => (2, at),
            };
            bits.extend([kind, at as u64, read.endpoint as u64]);
            bits.extend(number(read.number));
        }
        bits
    }
}

/// Each endpoint's two scales under `plan`; `None` for a law that has none.
pub(crate) fn scales(plan: &ExecutableModelPlan) -> Option<Vec<f64>> {
    let mut out = Vec::with_capacity(2 * plan.endpoints.len());
    for endpoint in &plan.endpoints {
        out.extend(GaussianLaw::of(&endpoint.residual)?.1);
    }
    Some(out)
}

/// One scoring of a right-hand side, and the tables held against the engine so far.
pub(super) struct Known {
    pub(super) key: Key,
    pub(super) scoring: Arc<OdeScoring>,
    /// Per table by [`Table::bits`], whether its first item had the engine's bits.
    pub(super) held: HashMap<Vec<u64>, bool>,
}

/// What a pass that is one observation term asked of [`super::score`].
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Call {
    pub(super) effects: Vec<f64>,
    pub(super) scales: Option<Vec<f64>>,
    /// The predictions of the records before the first solve.
    pub(super) start: Vec<f64>,
}

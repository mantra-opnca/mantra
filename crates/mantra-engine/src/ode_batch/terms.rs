//! Items that are each one observation term of a closed form, evaluated whole at a back end
//! (issue #480): what [`super::batched_terms`] does for a plan with no `generic_ode` component.
//!
//! An item's pass is run to its observation term and stopped there, which gives the random
//! effects the term is asked at. The back end ([`crate::value_batch`]) evaluates those terms whole,
//! and each pass is then run again with its term's number in hand. An item that asks for no term,
//! or for another subject's, or whose term the back end does not give, is the engine's own pass,
//! with the reason counted. The results are the passes' own either way.
//!
//! A subject's steps are kept for as long as plans of one body ask for them, and a list of steps
//! met before is the table it already has: the back end holds one set of tables until a new
//! subject joins it. A set of records is trusted only after its first number was the engine's.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

use mantra_data::SubjectEvents;
use mantra_model::ExecutableModelPlan;

use super::{under, Active, OdeBatchReport, Predicted, Scored, TermCapture, NOT_HELD};
use crate::value_batch::{ValueBatch, ValueLane, ValueRefusal, ValueStep, ValueTables};

/// The bodies whose subjects' steps are kept: a sampler's proposals are each a new body.
const BODIES_KEPT: usize = 8;

/// The steps a batch holds at most, over every subject: past it the tables start again.
const STEPS_HELD: usize = 1 << 24;

/// The subjects met under plans of one body.
struct Body {
    /// A plan of the body, which keeps the body's address its own.
    plan: ExecutableModelPlan,
    by_address: HashMap<usize, Vec<usize>>,
    /// Each subject met with the plan it was met under, and its place in the tables.
    subjects: Vec<(ExecutableModelPlan, SubjectEvents, usize)>,
}

#[derive(Default)]
struct Store {
    /// How many times the tables started again: a place is of one count.
    generation: u64,
    /// The place of each list of steps met, by its bits.
    places: HashMap<Vec<u64>, usize>,
    /// Per place, its steps or why it has none.
    found: Vec<std::result::Result<Vec<ValueStep>, ValueRefusal>>,
    steps: usize,
    /// Per place, whether its first number was the engine's, once one was held against it.
    held: Vec<Option<bool>>,
    tables: Option<Arc<ValueTables>>,
    bodies: VecDeque<Body>,
}

impl Store {
    fn place_of(&mut self, found: std::result::Result<Vec<ValueStep>, ValueRefusal>) -> usize {
        let bits = found.as_ref().ok().map(|steps| {
            let of = |step: &ValueStep| {
                [
                    step.interval.to_bits(),
                    step.inflow.to_bits(),
                    step.depot_inflow.to_bits(),
                    step.number.to_bits(),
                    step.action as u32 as u64,
                    step.endpoint as u32 as u64,
                ]
            };
            steps.iter().flat_map(of).collect::<Vec<u64>>()
        });
        if let Some(&place) = bits.as_ref().and_then(|bits| self.places.get(bits)) {
            return place;
        }
        self.steps += found.as_ref().map_or(0, Vec::len);
        self.found.push(found);
        self.held.push(None);
        self.tables = None;
        let place = self.found.len() - 1;
        if let Some(bits) = bits {
            self.places.insert(bits, place);
        }
        place
    }
}

/// What a batch reads of the tables for its items.
struct Placed {
    generation: u64,
    tables: Arc<ValueTables>,
    /// Per subject asked for, its place.
    places: Vec<usize>,
    /// Per subject asked for, [`Store::held`] of its place.
    held: Vec<Option<bool>>,
}

/// A plan's whole observation terms at one back end.
pub(super) struct TermBatch {
    values: ValueBatch,
    /// Whether an item is its subject's predictions, not its observation term.
    predictions: bool,
    store: Mutex<Store>,
}

enum Item<R> {
    /// The random effects the item's term is asked at.
    Term(Vec<f64>),
    Done(R, &'static str),
}

impl TermBatch {
    pub(super) fn new(values: ValueBatch, predictions: bool) -> Self {
        Self {
            values,
            predictions,
            store: Mutex::default(),
        }
    }

    pub(super) fn is_of(&self, plan: &ExecutableModelPlan) -> bool {
        self.values.is_of(plan)
    }

    /// The places of `asked` among the tables, their steps found where they are not kept.
    fn place(&self, asked: &[(&ExecutableModelPlan, &SubjectEvents)]) -> Placed {
        let mut store = self.store.lock().expect("the tables");
        let address = |subject: &SubjectEvents| std::ptr::from_ref(subject) as usize;
        let known = |store: &Store, plan: &ExecutableModelPlan, subject: &SubjectEvents| {
            let body = store
                .bodies
                .iter()
                .find(|body| body.plan.shares_body_with(plan))?;
            let met = body.by_address.get(&address(subject))?;
            met.iter()
                .map(|&at| &body.subjects[at])
                .find(|(under, kept, _)| under.binding == plan.binding && kept == subject)
                .map(|(_, _, place)| *place)
        };
        let mut places: Vec<Option<usize>> = asked
            .iter()
            .map(|(plan, subject)| known(&store, plan, subject))
            .collect();
        let missing: Vec<usize> = (0..asked.len())
            .filter(|&at| places[at].is_none())
            .collect();
        if !missing.is_empty() {
            let found = mantra_exec::map(mantra_exec::Axis::Subject, &missing, |&at| {
                let (plan, subject) = asked[at];
                self.values.steps(plan, subject)
            });
            let more: usize = found
                .iter()
                .map(|found| found.as_ref().map_or(0, Vec::len))
                .sum();
            if store.steps + more > STEPS_HELD && store.steps > 0 {
                *store = Store {
                    generation: store.generation + 1,
                    ..Store::default()
                };
                drop(store);
                // Every subject of the batch is found again, into tables that hold no other's.
                return self.place(asked);
            }
            for (&at, found) in missing.iter().zip(found) {
                let (plan, subject) = asked[at];
                let place = store.place_of(found);
                places[at] = Some(place);
                let body = match store
                    .bodies
                    .iter()
                    .position(|body| body.plan.shares_body_with(plan))
                {
                    Some(body) => body,
                    None => {
                        if store.bodies.len() == BODIES_KEPT {
                            store.bodies.pop_front();
                        }
                        store.bodies.push_back(Body {
                            plan: plan.clone(),
                            by_address: HashMap::new(),
                            subjects: Vec::new(),
                        });
                        store.bodies.len() - 1
                    }
                };
                let body = &mut store.bodies[body];
                body.subjects.push((plan.clone(), subject.clone(), place));
                let at = body.subjects.len() - 1;
                body.by_address
                    .entry(address(subject))
                    .or_default()
                    .push(at);
            }
        }
        let tables = match &store.tables {
            Some(tables) => Arc::clone(tables),
            None => {
                let tables = ValueTables::of(store.found.clone());
                store.tables = Some(Arc::clone(&tables));
                tables
            }
        };
        let places: Vec<usize> = places
            .into_iter()
            .map(|place| place.expect("every subject asked for is placed"))
            .collect();
        Placed {
            generation: store.generation,
            held: places.iter().map(|&place| store.held[place]).collect(),
            tables,
            places,
        }
    }

    /// `work` of every item, in order, as [`super::OdeBatch::evaluate`] gives it: the results are
    /// `work`'s own whatever the back end does.
    pub(super) fn evaluate<R: Send>(
        &self,
        subjects: &[(&ExecutableModelPlan, &SubjectEvents)],
        items: &[usize],
        work: impl Fn(usize) -> R + Sync + Send,
    ) -> (Vec<R>, OdeBatchReport) {
        let mut clock = std::time::Instant::now();
        let mut lap = || std::mem::replace(&mut clock, std::time::Instant::now()).elapsed();
        let mut split = mantra_exec::split::Lap::start();
        let width = self.values.effects();
        let indices: Vec<usize> = (0..items.len()).collect();
        let captured = mantra_exec::map(mantra_exec::Axis::Point, &indices, |&item| {
            let (plan, subject) = subjects[items[item]];
            let capture = TermCapture {
                plan: std::ptr::from_ref(plan) as usize,
                subject: std::ptr::from_ref(subject) as usize,
                effects: None,
                calls: 0,
            };
            let active = if self.predictions {
                Active::Predict(capture)
            } else {
                Active::Term(capture)
            };
            let (result, left) = under(active, || work(item));
            let Some(Active::Term(capture) | Active::Predict(capture)) = left else {
                unreachable!("the capture in force")
            };
            match capture.effects {
                Some(effects) if effects.len() == width => Item::Term(effects),
                Some(_) => Item::Done(work(item), "the term's effects are not the plan's"),
                None if capture.calls == 0 => {
                    Item::Done(result, "the item has no observation term")
                }
                None => Item::Done(result, "the item's term is of another plan or subject"),
            }
        });
        let captured_in = lap();
        split.end("terms: passes to the observation term");
        // The subjects with a term, each once, and every term's lane among them.
        let mut lane_of_subject: Vec<Option<u32>> = vec![None; subjects.len()];
        let mut asked = Vec::new();
        let (mut terms, mut lane, mut effects) = (Vec::new(), Vec::new(), Vec::new());
        for (item, found) in captured.iter().enumerate() {
            if let Item::Term(at) = found {
                let subject = items[item];
                let of = *lane_of_subject[subject].get_or_insert_with(|| {
                    asked.push(subject);
                    (asked.len() - 1) as u32
                });
                terms.push(item);
                lane.push(of);
                effects.extend_from_slice(at);
            }
        }
        // A simulation's plan is not yet bound to its subject's covariates, as a term's is.
        let bound: Vec<Option<ExecutableModelPlan>> = match self.predictions {
            false => Vec::new(),
            true => mantra_exec::map(mantra_exec::Axis::Subject, &asked, |&subject| {
                let (plan, subject) = subjects[subject];
                // A subject whose covariates do not bind is the engine's to report: its records
                // are then no table's, since the unbound plan is not the one it is simulated by.
                crate::covariates::bind_subject_covariates(plan, subject)
                    .ok()
                    .flatten()
            }),
        };
        let of_asked: Vec<_> = asked
            .iter()
            .enumerate()
            .map(|(at, &subject)| {
                let (plan, subject) = subjects[subject];
                (
                    bound.get(at).and_then(Option::as_ref).unwrap_or(plan),
                    subject,
                )
            })
            .collect();
        let placed = self.place(&of_asked);
        split.end("terms: tables");
        let lanes = of_asked.iter().zip(&placed.places);
        let lanes = lanes
            .map(|(&(plan, subject), &table)| ValueLane {
                plan,
                subject,
                table,
            })
            .collect();
        let lanes = self.values.lanes(&placed.tables, lanes);
        let (ends, _) = self.values.answers(&lanes, &lane, &effects);
        split.end("terms: the back end");
        let mut ends: Vec<std::result::Result<Vec<f64>, String>> = ends
            .into_iter()
            .map(|end| end.map_err(std::borrow::Cow::into_owned))
            .collect();
        // The first number of each place not yet held against the engine is the engine's too.
        let mut first: Vec<(usize, usize)> = Vec::new();
        let mut met = std::collections::HashSet::new();
        for (at, end) in ends.iter().enumerate() {
            let of = lane[at] as usize;
            if end.is_ok() && placed.held[of].is_none() && met.insert(placed.places[of]) {
                first.push((at, of));
            }
        }
        let same = mantra_exec::map(mantra_exec::Axis::Point, &first, |&(at, _)| {
            let value = ends[at].as_ref().expect("a first number");
            let bits = |numbers: &[f64]| numbers.iter().map(|n| n.to_bits()).collect::<Vec<_>>();
            if self.predictions {
                let (_, left) = under(Active::NotedPredictions(None), || work(terms[at]));
                return matches!(left, Some(Active::NotedPredictions(Some(noted)))
                    if bits(&noted) == bits(value));
            }
            let (_, left) = under(Active::Noted(None), || work(terms[at]));
            matches!(left, Some(Active::Noted(Some(noted))) if noted.to_bits() == value[0].to_bits())
        });
        let mut held = placed.held.clone();
        {
            let mut store = self.store.lock().expect("the tables");
            for (&(_, of), is_same) in first.iter().zip(same) {
                let mut now = is_same;
                if store.generation == placed.generation {
                    // Another batch may have held the same records meanwhile.
                    let kept = store.held[placed.places[of]].get_or_insert(true);
                    *kept &= is_same;
                    now = *kept;
                }
                for (other, held) in held.iter_mut().enumerate() {
                    if placed.places[other] == placed.places[of] {
                        *held = Some(now);
                    }
                }
            }
        }
        let checked = first.len();
        for (at, end) in ends.iter_mut().enumerate() {
            if end.is_ok() && held[lane[at] as usize] != Some(true) {
                *end = Err(NOT_HELD.into());
            }
        }
        split.end("terms: numbers held against the engine");
        let solved_in = lap();
        let mut ends = ends.into_iter();
        let passes: Vec<_> = captured
            .into_iter()
            .map(|found| {
                let end =
                    matches!(found, Item::Term(_)).then(|| ends.next().expect("a term's end"));
                Mutex::new(Some((found, end)))
            })
            .collect();
        let finished = mantra_exec::map(mantra_exec::Axis::Point, &indices, |&item| {
            let pass = passes[item].lock().expect("one pass an item").take();
            match pass.expect("one pass an item") {
                (Item::Done(result, why), _) => (result, Some(why.to_string())),
                (Item::Term(effects), Some(Ok(numbers))) if self.predictions => {
                    let predicted = Predicted {
                        effects,
                        numbers,
                        taken: false,
                        more: false,
                    };
                    let (result, left) = under(Active::Predicted(predicted), || work(item));
                    let whole = matches!(left, Some(Active::Predicted(predicted))
                        if predicted.taken && !predicted.more);
                    let why = "the item is more than its subject's predictions";
                    (result, (!whole).then(|| why.into()))
                }
                (Item::Term(effects), Some(Ok(value))) => {
                    let scored = Scored {
                        effects,
                        value: value[0],
                        taken: false,
                        more: false,
                    };
                    let (result, left) = under(Active::Scored(scored), || work(item));
                    let whole = matches!(left, Some(Active::Scored(scored))
                        if scored.taken && !scored.more);
                    let why = "the item is more than its first observation term";
                    (result, (!whole).then(|| why.into()))
                }
                (Item::Term(_), Some(Err(why))) => (work(item), Some(why)),
                (Item::Term(_), None) => unreachable!("a term has an end"),
            }
        });
        split.end("terms: passes over the answers");
        let mut report = OdeBatchReport {
            checked,
            ..OdeBatchReport::default()
        };
        let results = finished
            .into_iter()
            .map(|(result, why)| {
                match why {
                    None => {
                        report.solved += 1;
                        report.scored += 1;
                    }
                    Some(why) => *report.engine.entry(why).or_default() += 1,
                }
                result
            })
            .collect();
        report.seconds = [captured_in, solved_in, lap()].map(|time| time.as_secs_f64());
        (results, report)
    }
}

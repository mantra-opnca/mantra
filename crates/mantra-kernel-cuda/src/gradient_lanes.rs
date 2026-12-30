//! A gradient batch's lanes as the arrays `gradient_drive.h` reads (issue #484), and its answers as
//! the engine takes them. What runs the arrays is the caller's: the device, or in the tests the
//! host's C compiler.

use std::sync::atomic::{AtomicUsize, Ordering};

use mantra_engine::contracted_adjoint::batch::{
    Given, LaneSweep, RecordSums, SweepLanes, SweepOperation, SweepProblem,
};
use mantra_engine::ode_batch::records::OdeRecords;
use mantra_engine::ode_batch::LaneEnd;

use crate::ode_lanes::{self, pack_tables, why, LaneState, Op, Read, DONE, NO_ARM, NO_TERM};
use crate::sweep::Room;

/// `gradient_drive.h`'s `Back`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Back {
    before: f64,
    place: i32,
    start: i32,
}

/// `gradient_drive.h`'s `SweepState`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SweepState {
    kept: i32,
    run: i32,
    op: i32,
    step: i32,
    target: i32,
    flags: [u8; 4],
}

/// `turned` among [`SweepState`]'s flags.
const TURNED: usize = 2;

impl SweepState {
    /// Whether the lane's sweep back was asked for.
    fn is_back(&self) -> bool {
        self.flags[TURNED] != 0
    }
}

/// `gradient_drive.h`'s status of a lane whose steps did not fit.
pub(crate) const KEPT_FULL: i32 = 9;
/// Of a lane whose walk took another path than the recorded one.
const WALK: i32 = 10;

/// The arrays of a launch; a per-lane array is strided by the lane count.
pub struct Packed {
    pub lanes: usize,
    /// Their places in the batch.
    pub places: Vec<usize>,
    pub ops: Vec<Op>,
    pub backs: Vec<Back>,
    pub ranges: Vec<i32>,
    pub times: Vec<f64>,
    pub reads: Vec<i32>,
    pub schedule: Vec<i32>,
    pub states: Vec<LaneState>,
    pub sweeps: Vec<SweepState>,
    pub leaves: Vec<f64>,
    pub saved: Vec<f64>,
    pub amounts: Vec<f64>,
    pub laws: Laws,
    pub room: PerLane,
}

/// What the lanes score their own records with; empty where the host does.
#[derive(Default)]
pub struct Laws {
    pub reads: Vec<Read>,
    pub ranges: Vec<i32>,
    pub table: Vec<i32>,
    pub scales: Vec<f64>,
}

/// The numbers a lane has in each of the arrays the launch only writes first.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PerLane {
    pub compartments: usize,
    pub targets: usize,
    pub leaves: usize,
    pub amounts: usize,
    pub replaced: usize,
    pub runs: usize,
    /// The right-hand side's walk, and its accumulators.
    pub held: usize,
    pub back: usize,
    /// One kept step.
    pub step: usize,
    /// The likelihood's sum and the residual parameters'.
    pub sums: usize,
}

/// `rows` turned to columns of the lanes, each `width` long, missing numbers zero.
fn strided(rows: &[Vec<f64>], width: usize) -> Vec<f64> {
    mantra_exec::map_indexed(mantra_exec::Axis::Point, width, |i| {
        let of = rows.iter().map(|row| row.get(i).copied().unwrap_or(0.0));
        of.collect::<Vec<f64>>()
    })
    .concat()
}

/// `count` lanes in batches of as many as `fit` in the memory with room for so many steps each, from
/// the room `kept` holds. `run` answers a batch and names its lanes that outgrew their room. Only
/// those run again, together, with twice as much, until one alone would not fit. `kept` grows where
/// more than one lane in twenty (and more than a few) outgrew it, so that a long lane among short
/// ones costs its own reruns and leaves the next batch's room as it was.
pub fn in_batches<E>(
    count: usize,
    kept: &AtomicUsize,
    fit: impl Fn(usize) -> usize,
    mut run: impl FnMut(&[usize], usize) -> Result<(Vec<LaneSweep>, Vec<usize>), E>,
) -> Result<Vec<LaneSweep>, E> {
    let mut results: Vec<Option<LaneSweep>> = vec![None; count];
    let mut waiting: Vec<usize> = (0..count).collect();
    let mut capacity = kept.load(Ordering::Relaxed);
    while !waiting.is_empty() {
        let mut outgrown = Vec::new();
        for places in waiting.chunks(fit(capacity).max(1)) {
            let (swept, full) = run(places, capacity)?;
            for (&place, swept) in places.iter().zip(swept) {
                results[place] = Some(swept);
            }
            outgrown.extend(full);
        }
        capacity *= 2;
        if fit(capacity) == 0 {
            break;
        }
        if outgrown.len() * 20 > count.max(80) {
            kept.fetch_max(capacity, Ordering::Relaxed);
        }
        waiting = outgrown;
    }
    let answered = results.into_iter().map(|of| of.expect("every lane ran"));
    Ok(answered.collect())
}

/// The numbers one lane has on the device with room for `capacity` steps.
pub fn numbers_per_lane(room: &PerLane, capacity: usize) -> usize {
    let n = room.compartments;
    // Its leaves and their cotangents, `saved`, `z` and `last`, its amounts and theirs, and by
    // target the state, the prediction and its cotangent, with its record's slopes.
    2 * room.leaves
        + 5 * n
        + 2 * room.amounts
        + room.targets * (n + 5)
        + room.sums
        + room.replaced
        + room.runs
        + room.held
        + room.back
        + capacity * room.step
}

/// The lanes at `places`, on the threads of the current region; `records` where they score their own.
pub fn pack(
    problem: &SweepProblem,
    lanes: &SweepLanes,
    places: &[usize],
    records: Option<&OdeRecords>,
    room: Room,
) -> Packed {
    let n = problem.solve.compartments;
    let (mut ops, mut backs, mut ranges) = (Vec::new(), Vec::new(), Vec::new());
    let (mut times, mut reads) = (Vec::new(), Vec::new());
    let (mut replaced, mut runs, mut amounts, mut targets) = (0, 0, n, 0);
    for schedule in &lanes.schedules {
        let targets_here = schedule.times.len();
        let range = [
            ops.len(),
            schedule.operations.len(),
            times.len(),
            targets_here,
        ];
        ranges.extend(range.map(|at| at as i32));
        times.extend_from_slice(&schedule.times);
        targets = targets.max(schedule.times.len());
        reads.extend(
            schedule
                .reads
                .iter()
                .map(|read| read.map_or(-1, |endpoint| endpoint as i32)),
        );
        let (mut leaf_at, mut run_at, mut amount_at) = (0, 0, n);
        for operation in &schedule.operations {
            let next = |at: &mut usize| std::mem::replace(at, *at + 1) as i32;
            let (kind, at, count, value, back) = match *operation {
                SweepOperation::Solve {
                    first,
                    count,
                    at_start,
                } => {
                    let place = next(&mut run_at);
                    let start = at_start as i32;
                    (0, first, count, 0.0, (0.0, place, start))
                }
                SweepOperation::Jump {
                    compartment,
                    amount,
                } => (1, compartment, 0, amount, (0.0, 0, 0)),
                SweepOperation::Rate {
                    compartment,
                    rate,
                    before,
                } => (2, compartment, 0, rate, (before, 0, 0)),
                SweepOperation::Leaf { leaf, value } => {
                    (3, leaf, 0, value, (0.0, next(&mut leaf_at), 0))
                }
                SweepOperation::Reset { compartment } => {
                    (4, compartment, 0, 0.0, (0.0, next(&mut amount_at), 0))
                }
                SweepOperation::Read {
                    first,
                    count,
                    solved,
                } => (5, first, count, 0.0, (0.0, 0, i32::from(solved))),
            };
            ops.push(Op::new(kind, at, count, value));
            let (before, place, start) = back;
            backs.push(Back {
                before,
                place,
                start,
            });
        }
        replaced = replaced.max(leaf_at);
        runs = runs.max(run_at);
        amounts = amounts.max(amount_at);
    }
    let per_lane = PerLane {
        compartments: n,
        targets,
        leaves: problem.fixed + problem.random,
        amounts,
        replaced,
        runs,
        held: room.jets + room.numbers,
        back: room.jets,
        step: n + 2,
        sums: 1 + problem.residual,
    };
    let of = |rows: &[Vec<f64>]| -> Vec<Vec<f64>> {
        places.iter().map(|&place| rows[place].clone()).collect()
    };
    let columns = strided(&of(&lanes.amounts), amounts);
    let count = places.len();
    let laws = records.map_or_else(Laws::default, |records| {
        let (reads, ranges) = pack_tables(&records.tables);
        let width = 2 * problem.laws.as_ref().map_or(0, Vec::len);
        let rows = places
            .iter()
            .map(|&at| &records.scales[at * width..][..width]);
        let scales = rows.collect::<Vec<_>>().concat();
        Laws {
            reads,
            ranges,
            table: places.iter().map(|&at| records.table[at] as i32).collect(),
            scales: ode_lanes::strided(&scales, width, &(0..count)),
        }
    });
    let mut saved = columns[..n * count].to_vec();
    saved.resize(3 * n * count, 0.0);
    Packed {
        lanes: count,
        places: places.to_vec(),
        ops,
        backs,
        ranges,
        times,
        reads,
        schedule: places.iter().map(|&at| lanes.schedule[at] as i32).collect(),
        states: places
            .iter()
            .map(|&at| LaneState::at(lanes.schedules[lanes.schedule[at]].start))
            .collect(),
        sweeps: vec![SweepState::default(); count],
        leaves: strided(&of(&lanes.leaves), per_lane.leaves),
        saved,
        amounts: columns,
        laws,
        room: per_lane,
    }
}

/// `gradient_drive.h`'s `SweepArrays`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Arrays {
    ops: *const Op,
    backs: *const Back,
    ranges: *const i32,
    times: *const f64,
    reads: *const i32,
    schedule: *const i32,
    states: *mut LaneState,
    sweeps: *mut SweepState,
    steps: *mut i32,
    leaf: *mut f64,
    saved: *mut f64,
    z: *mut f64,
    last: *mut f64,
    held: *mut f64,
    back: *mut f64,
    reached: *mut f64,
    prediction: *mut f64,
    total: *mut f64,
    closed: *mut f64,
    replaced: *mut f64,
    kept: *mut f64,
    amounts: *const f64,
    given: *mut f64,
    scored: *mut f64,
    records: *const Read,
    record_ranges: *const i32,
    table: *const i32,
    scales: *const f64,
    partial: *mut f64,
    sums: *mut f64,
    lanes: i32,
    capacity: i32,
}

/// A launch's own arrays on the host.
pub struct Own {
    pub z: Vec<f64>,
    pub last: Vec<f64>,
    pub prediction: Vec<f64>,
    pub total: Vec<f64>,
    pub closed: Vec<f64>,
    pub given: Vec<f64>,
    pub scored: Vec<f64>,
    pub sums: Vec<f64>,
    partial: Vec<f64>,
    held: Vec<f64>,
    back: Vec<f64>,
    reached: Vec<f64>,
    replaced: Vec<f64>,
    kept: Vec<f64>,
    steps: Vec<i32>,
    capacity: usize,
}

impl Packed {
    /// The arrays a launch on the host fills, with room for `capacity` steps a lane.
    pub fn own(&self, capacity: usize) -> Own {
        let room = self.room;
        let of = |numbers: usize| vec![0.0; numbers * self.lanes];
        Own {
            z: of(room.compartments),
            last: of(room.compartments),
            prediction: of(room.targets),
            total: of(room.leaves),
            closed: of(room.amounts),
            given: of(room.targets),
            scored: of(room.targets),
            sums: of(room.sums),
            partial: of(2 * room.targets),
            held: of(room.held),
            back: of(room.back),
            reached: of(room.targets * room.compartments),
            replaced: of(room.replaced),
            kept: of(capacity * room.step),
            steps: vec![0; room.runs * self.lanes],
            capacity,
        }
    }

    pub fn arrays(&mut self, own: &mut Own) -> Arrays {
        Arrays {
            ops: self.ops.as_ptr(),
            backs: self.backs.as_ptr(),
            ranges: self.ranges.as_ptr(),
            times: self.times.as_ptr(),
            reads: self.reads.as_ptr(),
            schedule: self.schedule.as_ptr(),
            states: self.states.as_mut_ptr(),
            sweeps: self.sweeps.as_mut_ptr(),
            steps: own.steps.as_mut_ptr(),
            leaf: self.leaves.as_mut_ptr(),
            saved: self.saved.as_mut_ptr(),
            z: own.z.as_mut_ptr(),
            last: own.last.as_mut_ptr(),
            held: own.held.as_mut_ptr(),
            back: own.back.as_mut_ptr(),
            reached: own.reached.as_mut_ptr(),
            prediction: own.prediction.as_mut_ptr(),
            total: own.total.as_mut_ptr(),
            closed: own.closed.as_mut_ptr(),
            replaced: own.replaced.as_mut_ptr(),
            kept: own.kept.as_mut_ptr(),
            amounts: self.amounts.as_ptr(),
            given: own.given.as_mut_ptr(),
            scored: own.scored.as_mut_ptr(),
            records: self.laws.reads.as_ptr(),
            record_ranges: self.laws.ranges.as_ptr(),
            table: self.laws.table.as_ptr(),
            scales: self.laws.scales.as_ptr(),
            partial: own.partial.as_mut_ptr(),
            sums: own.sums.as_mut_ptr(),
            lanes: self.lanes as i32,
            capacity: own.capacity as i32,
        }
    }

    /// The lanes whose steps did not fit in the room for them, by their places in the batch.
    pub fn full(&self) -> Vec<usize> {
        let full = |(state, _): &(&LaneState, _)| state.status() == KEPT_FULL;
        let lanes = self.states.iter().zip(&self.places).filter(full);
        lanes.map(|(_, &place)| place).collect()
    }

    /// Whether a lane stopped at a state the caller has to be told.
    pub fn lacks_an_arm(&self) -> bool {
        self.states.iter().any(|state| state.status() == NO_ARM)
    }

    /// The predictions of the lanes the forward pass finished.
    pub fn predictions(&self, lanes: &SweepLanes, prediction: &[f64]) -> Vec<Option<Vec<f64>>> {
        let indices: Vec<usize> = (0..self.lanes).collect();
        mantra_exec::map(mantra_exec::Axis::Point, &indices, |&lane| {
            let targets = lanes.schedules[lanes.schedule[self.places[lane]]]
                .times
                .len();
            (self.states[lane].status() == DONE).then(|| {
                let of = (0..targets).map(|target| prediction[target * self.lanes + lane]);
                of.collect()
            })
        })
    }

    /// Sets the lanes that have cotangents at the start of the sweep back, and returns the arrays
    /// `given` and `scored`.
    pub fn turn(&mut self, lanes: &SweepLanes, given: &[Option<Given>]) -> (Vec<f64>, Vec<f64>) {
        for (lane, given) in given.iter().enumerate() {
            if given.is_none() {
                continue;
            }
            let schedule = &lanes.schedules[lanes.schedule[self.places[lane]]];
            let sweep = &mut self.sweeps[lane];
            sweep.run = sweep.kept;
            sweep.op = schedule.operations.len() as i32;
            sweep.flags[TURNED] = 1;
            self.states[lane].resume();
        }
        let column = |of: &dyn Fn(Option<f64>) -> f64| -> Vec<f64> {
            let targets = 0..self.room.targets;
            let of_target = |target: usize| {
                given.iter().map(move |given| {
                    let record = given.as_ref().and_then(|given| given.get(target).copied());
                    of(record.flatten())
                })
            };
            targets.flat_map(of_target).collect()
        };
        (
            column(&|record| record.unwrap_or(0.0)),
            column(&|record| f64::from(record.is_some())),
        )
    }

    /// `lane`, which stands at a reset the host has closed, goes on past `count` of them.
    pub fn pass_resets(&mut self, lane: usize, count: usize) {
        self.sweeps[lane].step = count as i32;
        self.states[lane].resume();
    }

    /// The lanes' answers from what the runs left; `sums` where the lanes scored their own records.
    pub fn unpack(
        &self,
        lanes: &SweepLanes,
        total: &[f64],
        closed: &[f64],
        sums: Option<&[f64]>,
    ) -> Vec<LaneSweep> {
        let indices: Vec<usize> = (0..self.lanes).collect();
        mantra_exec::map(mantra_exec::Axis::Point, &indices, |&lane| {
            let numbers = |of: &[f64], count: usize| -> Vec<f64> {
                (0..count).map(|at| of[at * self.lanes + lane]).collect()
            };
            let (mut leaves, mut amounts, mut records) = (Vec::new(), Vec::new(), None);
            let state = &self.states[lane];
            let end = match state.status() {
                DONE if self.sweeps[lane].is_back() => {
                    leaves = numbers(total, self.room.leaves);
                    amounts = numbers(closed, lanes.amounts[self.places[lane]].len());
                    records = sums.map(|sums| {
                        let sums = numbers(sums, self.room.sums);
                        RecordSums {
                            observation_nll: sums[0],
                            residual: sums[1..].to_vec(),
                        }
                    });
                    LaneEnd::Done
                }
                DONE | NO_TERM => {
                    LaneEnd::Unfinished("the records have no score at the predictions")
                }
                NO_ARM => LaneEnd::NoArm {
                    state: numbers(&self.saved, self.room.compartments),
                    operation: state.operation(),
                },
                KEPT_FULL => LaneEnd::Unfinished("more steps than are kept"),
                WALK => LaneEnd::Unfinished(
                    "the sweep's right-hand side or a read-out took another path",
                ),
                other => LaneEnd::Unfinished(why(other)),
            };
            LaneSweep {
                end,
                leaves,
                amounts,
                records,
            }
        })
    }
}

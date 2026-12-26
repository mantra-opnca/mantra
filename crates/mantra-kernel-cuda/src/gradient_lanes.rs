//! A gradient batch's lanes as the arrays `gradient_drive.h` reads (issue #484), and its answers as
//! the engine takes them. What runs the arrays is the caller's: the device, or in the tests the
//! host's C compiler.

use std::ops::Range;

use mantra_engine::contracted_adjoint::batch::{
    Given, LaneSweep, SweepLanes, SweepOperation, SweepProblem,
};
use mantra_engine::ode_batch::LaneEnd;

use crate::ode_lanes::{why, LaneState, Op, DONE, NO_ARM};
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

/// `gradient_drive.h`'s status of a lane whose steps did not fit.
const KEPT_FULL: i32 = 7;

/// The arrays of a launch; a per-lane array is strided by the lane count.
pub struct Packed {
    pub lanes: usize,
    /// The place of the first of them in the batch.
    first: usize,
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
    pub room: PerLane,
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
}

/// `rows` turned to columns of the lanes, each `width` long, missing numbers zero.
fn strided(rows: &[Vec<f64>], width: usize) -> Vec<f64> {
    mantra_exec::map_indexed(mantra_exec::Axis::Point, width, |i| {
        let of = rows.iter().map(|row| row.get(i).copied().unwrap_or(0.0));
        of.collect::<Vec<f64>>()
    })
    .concat()
}

/// The numbers one lane has on the device with room for `capacity` steps.
pub fn numbers_per_lane(room: &PerLane, capacity: usize) -> usize {
    let n = room.compartments;
    // Its leaves and their cotangents, `saved`, `z` and `last`, its amounts and theirs, and by
    // target the state, the prediction and its cotangent.
    2 * room.leaves
        + 5 * n
        + 2 * room.amounts
        + room.targets * (n + 3)
        + room.replaced
        + room.runs
        + room.held
        + room.back
        + capacity * room.step
}

/// The lanes in `range`, on the threads of the current region.
pub fn pack(problem: &SweepProblem, lanes: &SweepLanes, range: Range<usize>, room: Room) -> Packed {
    let n = problem.solve.compartments;
    let (mut ops, mut backs, mut ranges) = (Vec::new(), Vec::new(), Vec::new());
    let (mut times, mut reads) = (Vec::new(), Vec::new());
    let (mut replaced, mut runs, mut amounts, mut targets) = (0, 0, n, 0);
    for schedule in &lanes.schedules {
        ranges.extend([ops.len(), schedule.operations.len(), times.len()].map(|at| at as i32));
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
    };
    let columns = strided(&lanes.amounts[range.clone()], amounts);
    let count = range.len();
    let mut saved = columns[..n * count].to_vec();
    saved.resize(3 * n * count, 0.0);
    Packed {
        lanes: count,
        first: range.start,
        ops,
        backs,
        ranges,
        times,
        reads,
        schedule: lanes.schedule[range.clone()]
            .iter()
            .map(|&at| at as i32)
            .collect(),
        states: lanes.schedule[range.clone()]
            .iter()
            .map(|&at| LaneState::at(lanes.schedules[at].start))
            .collect(),
        sweeps: vec![SweepState::default(); count],
        leaves: strided(&lanes.leaves[range], per_lane.leaves),
        saved,
        amounts: columns,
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
    given: *const f64,
    scored: *const f64,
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
            held: of(room.held),
            back: of(room.back),
            reached: of(room.targets * room.compartments),
            replaced: of(room.replaced),
            kept: of(capacity * room.step),
            steps: vec![0; room.runs * self.lanes],
            capacity,
        }
    }

    pub fn arrays(&mut self, own: &mut Own, given: &[f64], scored: &[f64]) -> Arrays {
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
            given: given.as_ptr(),
            scored: scored.as_ptr(),
            lanes: self.lanes as i32,
            capacity: own.capacity as i32,
        }
    }

    /// Whether a lane's steps did not fit in the room for them.
    pub fn is_full(&self) -> bool {
        self.states.iter().any(|state| state.status() == KEPT_FULL)
    }

    /// The predictions of the lanes the forward pass finished.
    pub fn predictions(&self, lanes: &SweepLanes, prediction: &[f64]) -> Vec<Option<Vec<f64>>> {
        let indices: Vec<usize> = (0..self.lanes).collect();
        mantra_exec::map(mantra_exec::Axis::Point, &indices, |&lane| {
            let targets = lanes.schedules[lanes.schedule[self.first + lane]]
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
            let schedule = &lanes.schedules[lanes.schedule[self.first + lane]];
            let sweep = &mut self.sweeps[lane];
            sweep.run = sweep.kept;
            sweep.op = schedule.operations.len() as i32;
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

    /// The lanes' answers from what the runs left; `given` is what the sweep back was asked with.
    pub fn unpack(
        &self,
        lanes: &SweepLanes,
        given: &[Option<Given>],
        total: &[f64],
        closed: &[f64],
    ) -> Vec<LaneSweep> {
        let indices: Vec<usize> = (0..self.lanes).collect();
        mantra_exec::map(mantra_exec::Axis::Point, &indices, |&lane| {
            let numbers = |of: &[f64], count: usize| -> Vec<f64> {
                (0..count).map(|at| of[at * self.lanes + lane]).collect()
            };
            let (mut leaves, mut amounts) = (Vec::new(), Vec::new());
            let state = &self.states[lane];
            let end = match state.status() {
                DONE if given[lane].is_some() => {
                    leaves = numbers(total, self.room.leaves);
                    amounts = numbers(closed, lanes.amounts[self.first + lane].len());
                    LaneEnd::Done
                }
                DONE => LaneEnd::Unfinished("the records have no score at the predictions"),
                NO_ARM => LaneEnd::NoArm {
                    state: numbers(&self.saved, self.room.compartments),
                    operation: state.operation(),
                },
                KEPT_FULL => LaneEnd::Unfinished("more steps than are kept"),
                8 => LaneEnd::Unfinished(
                    "the sweep's right-hand side or a read-out took another path",
                ),
                other => LaneEnd::Unfinished(why(other)),
            };
            LaneSweep {
                end,
                leaves,
                amounts,
            }
        })
    }
}

//! A batch's lanes as the arrays `ode_drive.h` reads, and its answers as the engine takes them.
//! What runs the arrays is the caller's: the device, or in the tests the host's C compiler.

use mantra_engine::ode_batch::{LaneEnd, LaneStates, OdeBatchProblem, OdeLanes, OdeOperation};

/// `ode_drive.h`'s `Op`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Op {
    kind: i32,
    at: i32,
    count: i32,
    pad: i32,
    value: f64,
}

/// `ode_drive.h`'s `LaneState`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct LaneState {
    t: f64,
    h: f64,
    proposed: f64,
    op: i32,
    next_target: i32,
    accepted: i32,
    rejected: i32,
    rejects_left: i32,
    status: i32,
    flags: [u8; 4],
    pad: i32,
}

const RUNNING: i32 = 0;
const DONE: i32 = 1;
const NO_ARM: i32 = 2;

impl LaneState {
    pub fn is_running(&self) -> bool {
        self.status == RUNNING
    }
}

/// The arrays of `lanes.len()` lanes; a per-lane array is strided by the lane count.
pub struct Packed {
    pub lanes: usize,
    pub ops: Vec<Op>,
    /// Per schedule: its first operation, its operation count, its first time.
    pub ranges: Vec<i32>,
    pub times: Vec<f64>,
    pub schedule: Vec<i32>,
    pub leaves: Vec<f64>,
    pub states: Vec<LaneState>,
    pub saved: Vec<f64>,
    /// The numbers of the state array: every lane has the longest schedule's targets.
    pub out: usize,
}

/// The numbers a lane takes on the device, for the size of a batch.
pub fn numbers_per_lane(problem: &OdeBatchProblem, lanes: &OdeLanes) -> usize {
    let width = problem.compartments * problem.entries;
    problem.leaves + 2 * width + problem.compartments + longest(lanes) * width + 8
}

fn longest(lanes: &OdeLanes) -> usize {
    let times = lanes.schedules.iter().map(|schedule| schedule.times.len());
    times.max().unwrap_or(0)
}

/// The lanes of `range`.
pub fn pack(problem: &OdeBatchProblem, lanes: &OdeLanes, range: std::ops::Range<usize>) -> Packed {
    let count = range.len();
    let (leaves, width) = (problem.leaves, problem.compartments * problem.entries);
    let (mut ops, mut ranges, mut times) = (Vec::new(), Vec::new(), Vec::new());
    for schedule in &lanes.schedules {
        ranges.extend([ops.len(), schedule.operations.len(), times.len()].map(|at| at as i32));
        times.extend_from_slice(&schedule.times);
        ops.extend(schedule.operations.iter().map(|operation| {
            let (kind, at, count, value) = match *operation {
                OdeOperation::Solve { first, count } => (0, first, count, 0.0),
                OdeOperation::Jump {
                    compartment,
                    amount,
                } => (1, compartment, 0, amount),
                OdeOperation::Rate { compartment, rate } => (2, compartment, 0, rate),
            };
            Op {
                kind,
                at: at as i32,
                count: count as i32,
                pad: 0,
                value,
            }
        }));
    }
    let strided = |rows: &[f64], width: usize, out: &mut [f64]| {
        for (lane, at) in range.clone().enumerate() {
            for (i, value) in rows[at * width..(at + 1) * width].iter().enumerate() {
                out[i * count + lane] = *value;
            }
        }
    };
    let mut packed = Packed {
        lanes: count,
        ops,
        ranges,
        times,
        schedule: lanes.schedule[range.clone()]
            .iter()
            .map(|&at| at as i32)
            .collect(),
        leaves: vec![0.0; leaves * count],
        states: range
            .clone()
            .map(|at| LaneState {
                t: lanes.schedules[lanes.schedule[at]].start,
                ..Default::default()
            })
            .collect(),
        saved: vec![0.0; (2 * width + problem.compartments) * count],
        out: longest(lanes) * width * count,
    };
    strided(&lanes.leaves, leaves, &mut packed.leaves);
    strided(&lanes.starts, width, &mut packed.saved);
    packed
}

/// The lanes' ends and states from what a run left in `states`, `saved` and `out`.
pub fn unpack(
    problem: &OdeBatchProblem,
    lanes: &OdeLanes,
    range: std::ops::Range<usize>,
    states: &[LaneState],
    saved: &[f64],
    out: &[f64],
) -> Vec<LaneStates> {
    let count = range.len();
    let width = problem.compartments * problem.entries;
    let of = |rows: &[f64], from: usize, numbers: usize, lane: usize| -> Vec<f64> {
        (from..from + numbers)
            .map(|i| rows[i * count + lane])
            .collect()
    };
    range
        .enumerate()
        .map(|(lane, at)| {
            let targets = lanes.schedules[lanes.schedule[at]].times.len();
            let (end, states) = match states[lane].status {
                DONE => (LaneEnd::Done, of(out, 0, targets * width, lane)),
                NO_ARM => (LaneEnd::NoArm(of(saved, 0, width, lane)), Vec::new()),
                3 => (LaneEnd::Unfinished("the step budget"), Vec::new()),
                4 => (LaneEnd::Unfinished("the smallest step"), Vec::new()),
                5 => (LaneEnd::Unfinished("the rejected-step budget"), Vec::new()),
                6 => (
                    LaneEnd::Unfinished("a state that is not finite"),
                    Vec::new(),
                ),
                _ => (LaneEnd::Unfinished("the lane did not end"), Vec::new()),
            };
            LaneStates { end, states }
        })
        .collect()
}

//! A batch's lanes as the arrays `ode_drive.h` reads, and its answers as the engine takes them.
//! What runs the arrays is the caller's: the device, or in the tests the host's C compiler.

use std::sync::Arc;

use mantra_engine::ode_batch::records::{LaneScore, OdeRead, OdeRecords, OdeScoring, ReadPlace};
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
pub(crate) const DONE: i32 = 1;
pub(crate) const NO_ARM: i32 = 2;
const NO_READ: i32 = 7;
pub(crate) const NO_TERM: i32 = 8;

impl Op {
    pub(crate) fn new(kind: i32, at: usize, count: usize, value: f64) -> Self {
        Self {
            kind,
            at: at as i32,
            count: count as i32,
            pad: 0,
            value,
        }
    }
}

impl LaneState {
    pub(crate) fn at(start: f64) -> Self {
        Self {
            t: start,
            ..Default::default()
        }
    }

    pub(crate) fn status(&self) -> i32 {
        self.status
    }

    /// The operation the lane stands at.
    pub(crate) fn operation(&self) -> usize {
        self.op as usize
    }

    /// A finished lane runs again.
    pub(crate) fn resume(&mut self) {
        self.status = RUNNING;
    }

    pub fn is_running(&self) -> bool {
        self.status == RUNNING
    }

    /// Whether the lane ended where a path was missing: its saved state is then read.
    pub fn lacks_a_path(&self) -> bool {
        matches!(self.status, NO_ARM | NO_READ)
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
    numbers_per_scored_lane(problem) + longest(lanes) * width
}

/// [`numbers_per_lane`] of a lane whose states stay on the device, without its records' numbers.
pub fn numbers_per_scored_lane(problem: &OdeBatchProblem) -> usize {
    let width = problem.compartments * problem.entries;
    problem.leaves + 2 * width + problem.compartments + 10
}

fn longest(lanes: &OdeLanes) -> usize {
    let times = lanes.schedules.iter().map(|schedule| schedule.times.len());
    times.max().unwrap_or(0)
}

/// `rows` of `width` numbers a lane, turned to `width` columns of the lanes of `range`.
pub(crate) fn strided(rows: &[f64], width: usize, range: &std::ops::Range<usize>) -> Vec<f64> {
    mantra_exec::map_indexed(mantra_exec::Axis::Point, width, |i| {
        let of_range = range.clone().map(|at| rows[at * width + i]);
        of_range.collect::<Vec<f64>>()
    })
    .concat()
}

/// The lanes of `range`, on the threads of the current region.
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
                // The leaf's first number: a constant's derivatives stay the zeros they are.
                OdeOperation::Leaf { leaf, value } => (3, leaf * problem.entries, 0, value),
            };
            Op::new(kind, at, count, value)
        }));
    }
    let mut saved = strided(&lanes.starts, width, &range);
    saved.resize((2 * width + problem.compartments) * count, 0.0);
    Packed {
        lanes: count,
        ops,
        ranges,
        times,
        schedule: lanes.schedule[range.clone()]
            .iter()
            .map(|&at| at as i32)
            .collect(),
        leaves: strided(&lanes.leaves, leaves, &range),
        states: range
            .clone()
            .map(|at| LaneState::at(lanes.schedules[lanes.schedule[at]].start))
            .collect(),
        saved,
        out: longest(lanes) * width * count,
    }
}

/// Lanes read together: their numbers lie side by side in every row.
const BLOCK: usize = 64;

/// The lanes' ends and states from what a run left in `states`, `saved` and `out`, on the threads of
/// the current region.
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
    let numbers = |lane: usize| match states[lane].status {
        DONE => {
            lanes.schedules[lanes.schedule[range.start + lane]]
                .times
                .len()
                * width
        }
        NO_ARM => width,
        _ => 0,
    };
    let blocks: Vec<usize> = (0..count).step_by(BLOCK).collect();
    let found = mantra_exec::map(mantra_exec::Axis::Point, &blocks, |&from| {
        let block = from..(from + BLOCK).min(count);
        let kept: Vec<(usize, &[f64])> = block
            .clone()
            .map(|lane| {
                let of = if states[lane].status == DONE {
                    out
                } else {
                    saved
                };
                (numbers(lane), of)
            })
            .collect();
        let mut rows: Vec<Vec<f64>> = kept.iter().map(|k| Vec::with_capacity(k.0)).collect();
        for i in 0..kept.iter().map(|k| k.0).max().unwrap_or(0) {
            for ((row, (numbers, of)), lane) in rows.iter_mut().zip(&kept).zip(block.clone()) {
                if i < *numbers {
                    row.push(of[i * count + lane]);
                }
            }
        }
        let ended = rows.into_iter().zip(block).map(|(row, lane)| {
            let (end, states) = match states[lane].status {
                DONE => (LaneEnd::Done, row),
                NO_ARM => {
                    let operation = states[lane].op as usize;
                    let state = row;
                    (LaneEnd::NoArm { state, operation }, Vec::new())
                }
                other => (LaneEnd::Unfinished(why(other)), Vec::new()),
            };
            LaneStates { end, states }
        });
        ended.collect::<Vec<_>>()
    });
    found.into_iter().flatten().collect()
}

pub(crate) fn why(status: i32) -> &'static str {
    match status {
        3 => "the step budget",
        4 => "the smallest step",
        5 => "the rejected-step budget",
        6 => "a state that is not finite",
        NO_TERM => "a record's term does not exist",
        _ => "the lane did not end",
    }
}

/// `ode_drive.h`'s `Read`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Read {
    kind: i32,
    at: i32,
    endpoint: i32,
    scored: i32,
    number: f64,
}

/// The records of [`Packed`]'s lanes; a per-lane array is strided by the lane count.
pub struct PackedRecords {
    pub reads: Vec<Read>,
    /// Per table: its first record and its record count.
    pub ranges: Vec<i32>,
    pub table: Vec<i32>,
    pub leaves: Vec<f64>,
    pub scales: Vec<f64>,
    pub sums: Vec<f64>,
    /// Per lane, the record it is at.
    pub next: Vec<i32>,
}

/// The records of `tables` in turn, and each one's first record and record count.
pub(crate) fn pack_tables(tables: &[Arc<Vec<OdeRead>>]) -> (Vec<Read>, Vec<i32>) {
    let (mut reads, mut ranges) = (Vec::new(), Vec::new());
    for table in tables {
        ranges.extend([reads.len() as i32, table.len() as i32]);
        reads.extend(table.iter().map(|read| {
            let (kind, at) = match read.place {
                ReadPlace::Target(at) => (1, at),
                ReadPlace::Before(at) => (2, at),
                ReadPlace::Start => unreachable!("a table begins after the first solve"),
            };
            let (scored, number) = read.number.parts();
            Read {
                kind,
                at: at as i32,
                endpoint: read.endpoint as i32,
                scored,
                number,
            }
        }));
    }
    (reads, ranges)
}

/// The records of the lanes of `range`.
pub fn pack_records(
    scoring: &OdeScoring,
    records: &OdeRecords,
    range: std::ops::Range<usize>,
) -> PackedRecords {
    let (reads, ranges) = pack_tables(&records.tables);
    PackedRecords {
        reads,
        ranges,
        table: records.table[range.clone()]
            .iter()
            .map(|&at| at as i32)
            .collect(),
        leaves: strided(&records.leaves, scoring.leaves, &range),
        scales: strided(&records.scales, 2 * scoring.endpoints.len(), &range),
        sums: records.sums[range.clone()].to_vec(),
        next: vec![0; range.len()],
    }
}

/// The lanes' scores from what a run left; `saved` may be empty where no lane lacks a path.
pub fn unpack_scores(
    problem: &OdeBatchProblem,
    packed: &PackedRecords,
    states: &[LaneState],
    saved: &[f64],
    sums: &[f64],
    next: &[i32],
) -> Vec<LaneScore> {
    let (count, width) = (states.len(), problem.compartments * problem.entries);
    let state = |lane: usize| (0..width).map(|i| saved[i * count + lane]).collect();
    let score = |lane: usize| match states[lane].status {
        DONE => {
            let of = packed.table[lane] as usize;
            if next[lane] != packed.ranges[2 * of + 1] {
                return LaneScore::Unfinished("a record the lane did not reach");
            }
            LaneScore::Sum(sums[lane])
        }
        NO_ARM => LaneScore::NoArm {
            state: state(lane),
            operation: states[lane].op as usize,
        },
        NO_READ => {
            let at = packed.ranges[2 * packed.table[lane] as usize] + next[lane];
            LaneScore::NoRead {
                state: state(lane),
                endpoint: packed.reads[at as usize].endpoint as usize,
            }
        }
        other => LaneScore::Unfinished(why(other)),
    };
    (0..count).map(score).collect()
}

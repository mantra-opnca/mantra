//! The checkpointed adjoint's batches on a [`Device`] (issue #484): the forward pass, the records'
//! cotangents, and the sweep back. The steps a lane keeps never leave the card.

use std::sync::atomic::AtomicUsize;

use cudarc::driver::{CudaFunction, CudaSlice, DeviceRepr, PushKernelArg};
use mantra_engine::contracted_adjoint::batch::{
    LaneSweep, RecordCotangents, SweepLanes, SweepProblem,
};
use mantra_exec::split::Lap;

use crate::device::{failed, Device, DeviceError, NUMBERS_PER_BATCH};
use crate::emit::EmitRefusal;
use crate::gradient_lanes::{in_batches, numbers_per_lane, pack, Back, Packed, SweepState};
use crate::sweep::Room;

// SAFETY: both are `repr(C)` structs of numbers, whatever their bits.
unsafe impl DeviceRepr for Back {}
unsafe impl DeviceRepr for SweepState {}

/// The step attempts of one launch forward, and the steps of one back, each of which walks its
/// stages again and pulls through them.
const FORWARD: i32 = 64;
const BACK: i32 = 32;

/// What a launch does, as `gradient_drive.h`'s `run_lane` reads it.
#[derive(Clone, Copy)]
enum Mode {
    Forward = 0,
    Backward = 1,
    /// Both, the lanes scoring their own records between them.
    Whole = 2,
}

/// The kernel of `problem`.
pub(crate) fn source(problem: &SweepProblem) -> Result<(String, Room), EmitRefusal> {
    let (mut text, room) = crate::gradient::source(problem)?;
    text.push_str(
        "extern \"C\" __global__ void run(const Op *ops, const Back *backs, const int *ranges, \
         const double *times, const int *reads, const int *schedule, LaneState *states, \
         SweepState *sweeps, int *steps, double *leaf, double *saved, double *z, double *last, \
         double *held, double *back, double *reached, double *prediction, double *total, \
         double *closed, double *replaced, double *kept, const double *amounts, \
         double *given, double *scored, const Read *records, const int *record_ranges, \
         const int *table, const double *scales, double *partial, double *sums, int lanes, \
         int capacity, const int *active, int count, int mode, int forward, int back_steps) {\n\
         int at = blockIdx.x * blockDim.x + threadIdx.x;\n\
         SweepArrays a = {ops, backs, ranges, times, reads, schedule, states, sweeps, steps, leaf, \
         saved, z, last, held, back, reached, prediction, total, closed, replaced, kept, amounts, \
         given, scored, records, record_ranges, table, scales, partial, sums, lanes, capacity};\n\
         if (at < count) run_lane(&a, active[at], mode, forward, back_steps);\n}\n",
    );
    Ok((text, room))
}

/// A batch's arrays on the card.
struct Arrays {
    ops: CudaSlice<crate::ode_lanes::Op>,
    backs: CudaSlice<Back>,
    ranges: CudaSlice<i32>,
    times: CudaSlice<f64>,
    reads: CudaSlice<i32>,
    schedule: CudaSlice<i32>,
    states: CudaSlice<crate::ode_lanes::LaneState>,
    sweeps: CudaSlice<SweepState>,
    steps: CudaSlice<i32>,
    /// `leaf` to `kept`, in the kernel's order.
    numbers: Vec<CudaSlice<f64>>,
    amounts: CudaSlice<f64>,
    given: CudaSlice<f64>,
    scored: CudaSlice<f64>,
    records: CudaSlice<crate::ode_lanes::Read>,
    record_ranges: CudaSlice<i32>,
    table: CudaSlice<i32>,
    scales: CudaSlice<f64>,
    partial: CudaSlice<f64>,
    sums: CudaSlice<f64>,
    capacity: i32,
}

/// The places in [`Arrays::numbers`] the host reads or clears.
const SAVED: usize = 1;
const Z: usize = 2;
const LAST: usize = 3;
const PREDICTION: usize = 7;
const TOTAL: usize = 8;
const CLOSED: usize = 9;

impl Arrays {
    fn new(device: &Device, packed: &Packed, capacity: usize) -> Result<Self, DeviceError> {
        let (room, laws) = (packed.room, &packed.laws);
        // The lanes that score their own records.
        let of_laws = laws.table.len();
        let mut numbers = vec![device.up(&packed.leaves)?, device.up(&packed.saved)?];
        for width in [
            room.compartments,
            room.compartments,
            room.held,
            room.back,
            room.targets * room.compartments,
            room.targets,
            room.leaves,
            room.amounts,
            room.replaced,
            capacity * room.step,
        ] {
            numbers.push(device.zeros((width * packed.lanes).max(1))?);
        }
        Ok(Self {
            ops: device.up(&packed.ops)?,
            backs: device.up(&packed.backs)?,
            ranges: device.up(&packed.ranges)?,
            times: device.up(&packed.times)?,
            reads: device.up(&packed.reads)?,
            schedule: device.up(&packed.schedule)?,
            states: device.up(&packed.states)?,
            sweeps: device.up(&packed.sweeps)?,
            steps: device.zeros((room.runs * packed.lanes).max(1))?,
            numbers,
            amounts: device.up(&packed.amounts)?,
            given: device.zeros((of_laws * room.targets).max(1))?,
            scored: device.zeros((of_laws * room.targets).max(1))?,
            records: device.up(&laws.reads)?,
            record_ranges: device.up(&laws.ranges)?,
            table: device.up(&laws.table)?,
            scales: device.up(&laws.scales)?,
            partial: device.zeros((2 * of_laws * room.targets).max(1))?,
            sums: device.zeros((of_laws * room.sums).max(1))?,
            capacity: capacity as i32,
        })
    }

    /// Launches one pass until none of its lanes runs; the lanes' states are then `packed`'s.
    fn run(
        &mut self,
        device: &Device,
        kernel: &CudaFunction,
        packed: &mut Packed,
        mode: Mode,
        split: &mut Lap,
    ) -> Result<(), DeviceError> {
        let lanes = packed.lanes as i32;
        let [ran, launched] = match mode {
            Mode::Whole => [
                "device: kernel, gradient",
                "device: lanes launched, gradient",
            ],
            Mode::Forward => [
                "device: kernel, gradient forward",
                "device: lanes launched, gradient forward",
            ],
            Mode::Backward => [
                "device: kernel, gradient backward",
                "device: lanes launched, gradient backward",
            ],
        };
        let mode = mode as i32;
        let running = |packed: &Packed, lane: &i32| packed.states[*lane as usize].is_running();
        let mut active: Vec<i32> = (0..lanes).filter(|lane| running(packed, lane)).collect();
        while !active.is_empty() {
            let list = device.up(&active)?;
            device.lap(split, "device: running lanes up")?;
            let count = active.len() as i32;
            let mut launch = device.stream.launch_builder(kernel);
            launch
                .arg(&self.ops)
                .arg(&self.backs)
                .arg(&self.ranges)
                .arg(&self.times)
                .arg(&self.reads)
                .arg(&self.schedule)
                .arg(&mut self.states)
                .arg(&mut self.sweeps)
                .arg(&mut self.steps);
            for numbers in &mut self.numbers {
                launch.arg(numbers);
            }
            launch
                .arg(&self.amounts)
                .arg(&mut self.given)
                .arg(&mut self.scored)
                .arg(&self.records)
                .arg(&self.record_ranges)
                .arg(&self.table)
                .arg(&self.scales)
                .arg(&mut self.partial)
                .arg(&mut self.sums)
                .arg(&lanes)
                .arg(&self.capacity)
                .arg(&list)
                .arg(&count)
                .arg(&mode)
                .arg(&FORWARD)
                .arg(&BACK);
            // SAFETY: the kernel's parameters are these, and a lane writes only its own entries
            // of arrays sized by the room the source states.
            unsafe { launch.launch(device.over(active.len())) }
                .map_err(|error| failed("launching")(&error))?;
            device.lap(split, ran)?;
            split.count("device: launches", 1);
            split.count(launched, active.len());
            packed.states = device.down(&self.states)?;
            active.retain(|lane| running(packed, lane));
            split.end("device: lane states down");
        }
        packed.sweeps = device.down(&self.sweeps)?;
        if packed.lacks_an_arm() {
            packed.saved = device.down(&self.numbers[SAVED])?;
        }
        split.end("device: copy down");
        Ok(())
    }
}

/// The lanes' gradients. `kept` is the room for steps a lane starts with ([`in_batches`]).
pub(crate) fn sweep(
    device: &Device,
    kernel: &CudaFunction,
    (problem, room): (&SweepProblem, Room),
    lanes: &SweepLanes,
    records: &RecordCotangents<'_>,
    kept: &AtomicUsize,
) -> Result<Vec<LaneSweep>, DeviceError> {
    let per_lane = pack(problem, lanes, &[], None, room).room;
    let fit = |capacity| NUMBERS_PER_BATCH / numbers_per_lane(&per_lane, capacity);
    in_batches(lanes.schedule.len(), kept, fit, |places, capacity| {
        let mut split = Lap::start();
        let laws = match records {
            RecordCotangents::Laws(laws) => Some(*laws),
            RecordCotangents::Host(_) => None,
        };
        let mut packed = pack(problem, lanes, places, laws, room);
        split.end("device: pack");
        let mut arrays = Arrays::new(device, &packed, capacity)?;
        device.lap(&mut split, "device: copy up")?;
        match records {
            RecordCotangents::Laws(_) => {
                arrays.run(device, kernel, &mut packed, Mode::Whole, &mut split)?
            }
            RecordCotangents::Host(score) => {
                arrays.run(device, kernel, &mut packed, Mode::Forward, &mut split)?;
                let predictions =
                    packed.predictions(lanes, &device.down(&arrays.numbers[PREDICTION])?);
                let indices: Vec<usize> = (0..packed.lanes).collect();
                let given = mantra_exec::map(mantra_exec::Axis::Point, &indices, |&lane| {
                    score(places[lane], predictions[lane].as_ref()?)
                });
                let (cotangents, scored) = packed.turn(lanes, &given);
                arrays.given = device.up(&cotangents)?;
                arrays.scored = device.up(&scored)?;
                arrays.states = device.up(&packed.states)?;
                arrays.sweeps = device.up(&packed.sweeps)?;
                for cleared in [Z, LAST] {
                    arrays.numbers[cleared] = device.zeros(per_lane.compartments * packed.lanes)?;
                }
                device.lap(&mut split, "device: records on the host")?;
                arrays.run(device, kernel, &mut packed, Mode::Backward, &mut split)?;
            }
        }
        let total = device.down(&arrays.numbers[TOTAL])?;
        let closed = device.down(&arrays.numbers[CLOSED])?;
        let sums = laws.map(|_| device.down(&arrays.sums)).transpose()?;
        split.end("device: copy down");
        let swept = packed.unpack(lanes, &total, &closed, sums.as_deref());
        split.end("device: unpack");
        Ok((swept, packed.full()))
    })
}

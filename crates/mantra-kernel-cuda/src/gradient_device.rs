//! The checkpointed adjoint's batches on a [`Device`] (issue #484): the forward pass, the records'
//! cotangents, and the sweep back. The steps a lane keeps never leave the card.

use std::sync::atomic::{AtomicUsize, Ordering};

use cudarc::driver::{CudaFunction, CudaSlice, DeviceRepr, LaunchConfig, PushKernelArg};
use mantra_engine::contracted_adjoint::batch::{
    LaneSweep, RecordCotangents, SweepLanes, SweepProblem,
};

use crate::device::{failed, Device, DeviceError, NUMBERS_PER_BATCH};
use crate::emit::EmitRefusal;
use crate::gradient_lanes::{numbers_per_lane, pack, Back, Packed, SweepState};
use crate::sweep::Room;

// SAFETY: both are `repr(C)` structs of numbers, whatever their bits.
unsafe impl DeviceRepr for Back {}
unsafe impl DeviceRepr for SweepState {}

/// The step attempts of one launch forward, and the steps of one back, each of which walks its
/// stages again and pulls through them.
const FORWARD: i32 = 64;
const BACK: i32 = 32;

/// The kernel of `problem`: `backward` says which pass a launch is of.
pub(crate) fn source(problem: &SweepProblem) -> Result<(String, Room), EmitRefusal> {
    let (mut text, room) = crate::gradient::source(problem)?;
    text.push_str(
        "extern \"C\" __global__ void run(const Op *ops, const Back *backs, const int *ranges, \
         const double *times, const int *reads, const int *schedule, LaneState *states, \
         SweepState *sweeps, int *steps, double *leaf, double *saved, double *z, double *last, \
         double *held, double *back, double *reached, double *prediction, double *total, \
         double *closed, double *replaced, double *kept, const double *amounts, \
         const double *given, const double *scored, int lanes, int capacity, const int *active, \
         int count, int backward, int attempts) {\n\
         int at = blockIdx.x * blockDim.x + threadIdx.x;\n\
         SweepArrays a = {ops, backs, ranges, times, reads, schedule, states, sweeps, steps, leaf, \
         saved, z, last, held, back, reached, prediction, total, closed, replaced, kept, amounts, \
         given, scored, lanes, capacity};\n\
         if (at >= count) return;\n\
         if (backward) backward_lane(&a, active[at], attempts);\n\
         else forward_lane(&a, active[at], attempts);\n}\n",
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
    capacity: i32,
}

/// The places in [`Arrays::numbers`] the host reads or clears.
const Z: usize = 2;
const LAST: usize = 3;
const PREDICTION: usize = 7;
const TOTAL: usize = 8;
const CLOSED: usize = 9;

impl Arrays {
    fn new(device: &Device, packed: &Packed, capacity: usize) -> Result<Self, DeviceError> {
        let room = packed.room;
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
            given: device.up(&[])?,
            scored: device.up(&[])?,
            capacity: capacity as i32,
        })
    }

    /// Launches one pass until none of its lanes runs; the lanes' states are then `packed`'s.
    fn run(
        &mut self,
        device: &Device,
        kernel: &CudaFunction,
        packed: &mut Packed,
        backward: bool,
    ) -> Result<(), DeviceError> {
        let lanes = packed.lanes as i32;
        let (backward, attempts) = match backward {
            false => (0, FORWARD),
            true => (1, BACK),
        };
        let running = |packed: &Packed, lane: &i32| packed.states[*lane as usize].is_running();
        let mut active: Vec<i32> = (0..lanes).filter(|lane| running(packed, lane)).collect();
        while !active.is_empty() {
            let list = device.up(&active)?;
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
                .arg(&self.given)
                .arg(&self.scored)
                .arg(&lanes)
                .arg(&self.capacity)
                .arg(&list)
                .arg(&count)
                .arg(&backward)
                .arg(&attempts);
            // SAFETY: the kernel's parameters are these, and a lane writes only its own entries
            // of arrays sized by the room the source states.
            unsafe {
                launch.launch(LaunchConfig {
                    grid_dim: (active.len().div_ceil(64) as u32, 1, 1),
                    block_dim: (64, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(|error| failed("launching")(&error))?;
            packed.states = device.down(&self.states)?;
            active.retain(|lane| running(packed, lane));
        }
        packed.sweeps = device.down(&self.sweeps)?;
        Ok(())
    }
}

/// The lanes' gradients. `kept` is the room for steps the last batch needed: lanes that outgrow
/// theirs are run again from their start with twice as much, until one lane alone fills the batch.
pub(crate) fn sweep(
    device: &Device,
    kernel: &CudaFunction,
    (problem, room): (&SweepProblem, Room),
    lanes: &SweepLanes,
    records: &RecordCotangents<'_>,
    kept: &AtomicUsize,
) -> Result<Vec<LaneSweep>, DeviceError> {
    let count = lanes.schedule.len();
    let mut results = Vec::with_capacity(count);
    let per_lane = pack(problem, lanes, 0..0, room).room;
    while results.len() < count {
        let first = results.len();
        let capacity = kept.load(Ordering::Relaxed);
        let chunk = (NUMBERS_PER_BATCH / numbers_per_lane(&per_lane, capacity)).max(1);
        let range = first..(first + chunk).min(count);
        let mut packed = pack(problem, lanes, range, room);
        let mut arrays = Arrays::new(device, &packed, capacity)?;
        arrays.run(device, kernel, &mut packed, false)?;
        if packed.is_full() && numbers_per_lane(&per_lane, 2 * capacity) <= NUMBERS_PER_BATCH {
            kept.fetch_max(2 * capacity, Ordering::Relaxed);
            continue;
        }
        let RecordCotangents::Host(score) = records;
        let predictions = packed.predictions(lanes, &device.down(&arrays.numbers[PREDICTION])?);
        let places: Vec<usize> = (0..packed.lanes).collect();
        let given = mantra_exec::map(mantra_exec::Axis::Point, &places, |&lane| {
            score(first + lane, predictions[lane].as_ref()?)
        });
        let (cotangents, scored) = packed.turn(lanes, &given);
        arrays.given = device.up(&cotangents)?;
        arrays.scored = device.up(&scored)?;
        arrays.states = device.up(&packed.states)?;
        arrays.sweeps = device.up(&packed.sweeps)?;
        for cleared in [Z, LAST] {
            arrays.numbers[cleared] = device.zeros(per_lane.compartments * packed.lanes)?;
        }
        arrays.run(device, kernel, &mut packed, true)?;
        let total = device.down(&arrays.numbers[TOTAL])?;
        let closed = device.down(&arrays.numbers[CLOSED])?;
        results.extend(packed.unpack(lanes, &given, &total, &closed));
    }
    Ok(results)
}

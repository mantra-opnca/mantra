//! One recorded program over many points on a CUDA device.

use std::collections::HashMap;
use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use cudarc::driver::sys::CUdevice_attribute;
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, DeviceRepr, LaunchConfig, PushKernelArg,
    ValidAsZeroBits,
};
use cudarc::nvrtc::Ptx;
use mantra_engine::contracted_adjoint::batch::effects::{EffectsLanes, EffectsScore, EffectsSwept};
use mantra_engine::contracted_adjoint::batch::{
    LaneSweep, RecordCotangents, SweepLanes, SweepProblem,
};
use mantra_engine::ode_batch::records::{LaneScore, OdeRecords, OdeScoring};
use mantra_engine::ode_batch::{LaneStates, OdeBatchBackend, OdeBatchProblem, OdeLanes};
use mantra_exec::split::Lap;
use mantra_model::lanes::recorded::ScalarProgram;

use crate::emit::{function_source, EmitRefusal, MATH};
use crate::gradient_device;
use crate::ode_lanes::{
    numbers_per_lane, numbers_per_scored_lane, pack, pack_records, unpack, unpack_scores,
    LaneState, Op, Packed, PackedRecords, Read,
};

/// Why the device did not run something. No result is read after one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeviceError {
    /// No CUDA runtime or no device on this machine.
    Unavailable(String),
    /// The program has no device form.
    Refused(EmitRefusal),
    /// The device's compiler or driver failed.
    Failed(String),
}

impl std::fmt::Display for DeviceError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unavailable(why) => write!(formatter, "no CUDA device: {why}"),
            Self::Refused(why) => write!(formatter, "{why}"),
            Self::Failed(why) => write!(formatter, "the CUDA device failed: {why}"),
        }
    }
}

pub(crate) fn failed(what: &str) -> impl Fn(&dyn std::fmt::Debug) -> DeviceError + '_ {
    move |error| DeviceError::Failed(format!("{what}: {error:?}"))
}

/// A device and the stream its work runs on. A clone is the same device, stream and clock.
#[derive(Clone)]
pub struct Device {
    context: Arc<CudaContext>,
    pub(crate) stream: Arc<CudaStream>,
    compiler: &'static crate::nvrtc::Compiler,
    /// The processors a launch's blocks are shared among; a block runs on one of them.
    processors: usize,
    /// The time spent starting the device and compiling for it.
    started: Arc<Mutex<Duration>>,
}

/// A program compiled for a [`Device`].
pub struct DeviceProgram {
    function: CudaFunction,
    inputs: usize,
    outputs: usize,
}

/// A run over `points`: outputs stored output by output (`outputs[o * points + p]`), and whether
/// every guard held at each point. Outputs of a point whose guards did not hold are unspecified.
pub struct DeviceRun {
    pub outputs: Vec<f64>,
    pub held: Vec<i32>,
}

impl Device {
    /// The machine's first device. Loading the runtime is part of this call: a machine without
    /// one gets [`DeviceError::Unavailable`].
    /// This device once more, for a second back end of one run: the same context, stream and
    /// clock.
    pub fn shared(&self) -> Self {
        Self {
            context: Arc::clone(&self.context),
            stream: Arc::clone(&self.stream),
            compiler: self.compiler,
            processors: self.processors,
            started: Arc::clone(&self.started),
        }
    }

    pub fn open() -> Result<Self, DeviceError> {
        let start = Instant::now();
        // The loader panics where the library is absent; that is an answer here, not a defect.
        // SAFETY: asks the dynamic loader for the driver library and nothing else.
        if !unsafe { cudarc::driver::sys::is_culib_present() } {
            return Err(DeviceError::Unavailable(
                "the driver library is not installed".into(),
            ));
        }
        let compiler = crate::nvrtc::compiler().ok_or_else(|| {
            DeviceError::Unavailable(
                "the NVRTC library is not installed (it comes with the CUDA toolkit, 11.0 or later)"
                    .into(),
            )
        })?;
        let context =
            CudaContext::new(0).map_err(|error| DeviceError::Unavailable(format!("{error:?}")))?;
        let stream = context.default_stream();
        let processors = context
            .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
            .map_err(|error| failed("counting the processors")(&error))?;
        Ok(Self {
            processors: usize::try_from(processors).unwrap_or(1).max(1),
            context,
            stream,
            compiler,
            started: Arc::new(Mutex::new(start.elapsed())),
        })
    }

    /// A launch over `lanes` lanes, each a thread of its own that reads and writes its own entries:
    /// how they are put into blocks reaches the time alone.
    pub(crate) fn over(&self, lanes: usize) -> LaunchConfig {
        let block = lanes_per_block(lanes, self.processors);
        LaunchConfig {
            grid_dim: (lanes.div_ceil(block) as u32, 1, 1),
            block_dim: (block as u32, 1, 1),
            shared_mem_bytes: 0,
        }
    }

    pub fn name(&self) -> String {
        self.context.name().unwrap_or_else(|_| "unnamed".into())
    }

    pub fn compile(&self, program: &ScalarProgram) -> Result<DeviceProgram, DeviceError> {
        let body = function_source("program", program).map_err(DeviceError::Refused)?;
        let source = format!(
            "{MATH}\n{body}\nextern \"C\" __global__ void run(const double *in, double *out, int *held, int points) {{\n\
             int p = blockIdx.x * blockDim.x + threadIdx.x;\n\
             if (p < points) held[p] = program(in + p, points, out + p, points);\n}}\n"
        );
        Ok(DeviceProgram {
            function: self.load(source)?,
            inputs: program.inputs,
            outputs: program.outputs.len(),
        })
    }

    /// Makes the device the calling thread's.
    pub(crate) fn bind(&self) -> Result<(), DeviceError> {
        self.context
            .bind_to_thread()
            .map_err(|error| failed("binding")(&error))
    }

    /// A copy of `entries` on the device. A buffer of no entries is not a buffer: an unused
    /// one stands in.
    pub(crate) fn up<T: DeviceRepr>(&self, entries: &[T]) -> Result<CudaSlice<T>, DeviceError> {
        if entries.is_empty() {
            // SAFETY: nothing reads an entry of an empty array.
            return unsafe { self.stream.alloc::<T>(1) }
                .map_err(|error| failed("allocating")(&error));
        }
        self.stream
            .clone_htod(entries)
            .map_err(|error| failed("copying inputs")(&error))
    }

    pub(crate) fn zeros<T: DeviceRepr + ValidAsZeroBits>(
        &self,
        count: usize,
    ) -> Result<CudaSlice<T>, DeviceError> {
        self.stream
            .alloc_zeros::<T>(count)
            .map_err(|error| failed("allocating")(&error))
    }

    pub(crate) fn down<T: DeviceRepr>(&self, held: &CudaSlice<T>) -> Result<Vec<T>, DeviceError> {
        self.stream
            .clone_dtoh(held)
            .map_err(|error| failed("copying outputs")(&error))
    }

    /// Ends `part` of the split in force, if any, when the device has done what was asked of it.
    pub(crate) fn lap(&self, split: &mut Lap, part: &'static str) -> Result<(), DeviceError> {
        if split.is_on() {
            let waited = self.stream.synchronize();
            waited.map_err(|error| failed("waiting")(&error))?;
            split.end(part);
        }
        Ok(())
    }

    /// The kernel `run` of `source`.
    pub(crate) fn load(&self, source: String) -> Result<CudaFunction, DeviceError> {
        let start = Instant::now();
        // A fused multiply-add rounds once where the engine rounds twice.
        let ptx = self
            .compiler
            .compile(&source, &["--fmad=false"])
            .map_err(|why| DeviceError::Failed(format!("compiling: {why}")))?;
        let module = self
            .context
            .load_module(Ptx::from_src(ptx))
            .map_err(|error| failed("loading")(&error))?;
        let function = module
            .load_function("run")
            .map_err(|error| failed("loading")(&error));
        *self.started.lock().expect("the device's clock") += start.elapsed();
        function
    }

    /// Runs `program` at `points` points; input `i` of point `p` is `inputs[i * points + p]`.
    pub fn run(
        &self,
        program: &DeviceProgram,
        inputs: &[f64],
        points: usize,
    ) -> Result<DeviceRun, DeviceError> {
        assert_eq!(
            inputs.len(),
            program.inputs * points,
            "the program's inputs"
        );
        let count = i32::try_from(points)
            .map_err(|_| DeviceError::Failed(format!("{points} points in one run")))?;
        if points == 0 {
            return Ok(DeviceRun {
                outputs: Vec::new(),
                held: Vec::new(),
            });
        }
        let stream = &self.stream;
        // A buffer of no numbers is not a buffer: one unused number stands in.
        let up = stream
            .clone_htod(if inputs.is_empty() {
                &[0.0][..]
            } else {
                inputs
            })
            .map_err(|error| failed("copying inputs")(&error))?;
        let mut out = stream
            .alloc_zeros::<f64>((program.outputs * points).max(1))
            .map_err(|error| failed("allocating")(&error))?;
        let mut held = stream
            .alloc_zeros::<i32>(points)
            .map_err(|error| failed("allocating")(&error))?;
        let mut launch = stream.launch_builder(&program.function);
        launch.arg(&up).arg(&mut out).arg(&mut held).arg(&count);
        // SAFETY: the kernel's four parameters are these, and it writes only below `points`
        // times each array's width, which is what was allocated.
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (points.div_ceil(128) as u32, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|error| failed("launching")(&error))?;
        let mut outputs = stream
            .clone_dtoh(&out)
            .map_err(|error| failed("copying outputs")(&error))?;
        outputs.truncate(program.outputs * points);
        Ok(DeviceRun {
            outputs,
            held: stream
                .clone_dtoh(&held)
                .map_err(|error| failed("copying outputs")(&error))?,
        })
    }
}

// SAFETY: both are `repr(C)` structs of numbers, laid out as `ode_drive.h` declares them.
unsafe impl DeviceRepr for Op {}
unsafe impl DeviceRepr for LaneState {}
// SAFETY: as those, in `records.h`.
unsafe impl DeviceRepr for Read {}

/// The most lanes in one block.
const LANES_PER_BLOCK: usize = 64;

/// The lanes of one block: as few as give every processor a block, since a small batch in full
/// blocks would share the double-precision units of one or two processors, and never more than
/// [`LANES_PER_BLOCK`].
fn lanes_per_block(lanes: usize, processors: usize) -> usize {
    lanes.div_ceil(processors).clamp(1, LANES_PER_BLOCK)
}

/// The step attempts of one launch: a device that also draws the display stops a kernel that
/// holds it for seconds.
const ATTEMPTS_PER_LAUNCH: i32 = 64;
/// The numbers one batch holds on the device at most (2 GiB of them).
pub(crate) const NUMBERS_PER_BATCH: usize = 1 << 28;

/// The room for steps a gradient batch starts with.
const FIRST_KEPT: usize = 256;

/// What a run leaves of `Packed`'s lane states and saved numbers, and its results: the state array,
/// or the lanes' sums and the record each is at.
type Ended = (Vec<LaneState>, Vec<f64>, Vec<f64>, Vec<i32>);

/// The engine's batched `generic_ode` solves on a [`Device`]. A problem's kernel is compiled once
/// and kept under its own text.
pub struct DeviceOdeSolver {
    device: Device,
    kernels: Mutex<HashMap<String, CudaFunction>>,
    /// The steps a lane of a gradient batch had room for when they last all fitted.
    kept: AtomicUsize,
    /// The contracted adjoint over the random effects, from its first batch on.
    effects: std::sync::OnceLock<crate::effects_device::DeviceEffects>,
}

impl DeviceOdeSolver {
    pub fn new(device: Device) -> Self {
        Self {
            device,
            kernels: Mutex::default(),
            kept: AtomicUsize::new(FIRST_KEPT),
            effects: std::sync::OnceLock::new(),
        }
    }

    /// The kernel of `problem`'s solves, with the records scored under `scoring`.
    fn kernel(
        &self,
        problem: &OdeBatchProblem,
        scoring: Option<&OdeScoring>,
    ) -> Result<CudaFunction, DeviceError> {
        let source = match scoring {
            None => crate::ode::source(problem),
            Some(scoring) => crate::ode::score_source(problem, scoring),
        };
        let mut source = source.map_err(DeviceError::Refused)?;
        let (results, call) = match scoring {
            None => (
                "double *out",
                "solve_lane(active[at], states, ops, ranges, times, schedule, leaf, saved, out, \
                 stride, attempts)",
            ),
            Some(_) => (
                "const Read *reads, const int *read_ranges, const int *table, \
                 const double *read_leaf, const double *scales, double *sums, int *next",
                "score_lane(active[at], states, ops, ranges, times, schedule, leaf, saved, reads, \
                 read_ranges, table, read_leaf, scales, sums, next, stride, attempts)",
            ),
        };
        source.push_str(&format!(
            "extern \"C\" __global__ void run(LaneState *states, const Op *ops, const int *ranges, \
             const double *times, const int *schedule, double *leaf, double *saved, {results}, \
             int stride, const int *active, int count, int attempts) {{\n\
             int at = blockIdx.x * blockDim.x + threadIdx.x;\n\
             if (at < count) {call};\n}}\n"
        ));
        self.compiled(source)
    }

    /// The kernel `run` of `source`, compiled where it has not been.
    fn compiled(&self, source: String) -> Result<CudaFunction, DeviceError> {
        let mut kernels = self.kernels.lock().expect("the kernels");
        if let Some(kernel) = kernels.get(&source) {
            return Ok(kernel.clone());
        }
        let kernel = self.device.load(source.clone())?;
        kernels.insert(source, kernel.clone());
        Ok(kernel)
    }

    fn run(
        &self,
        kernel: &CudaFunction,
        packed: &Packed,
        records: Option<&PackedRecords>,
        [ran, launched]: [&'static str; 2],
        split: &mut Lap,
    ) -> Result<Ended, DeviceError> {
        let stream = &self.device.stream;
        let up = |numbers: &[f64]| {
            stream
                .clone_htod(if numbers.is_empty() {
                    &[0.0][..]
                } else {
                    numbers
                })
                .map_err(|error| failed("copying inputs")(&error))
        };
        let whole = |numbers: &[i32]| {
            stream
                .clone_htod(numbers)
                .map_err(|error| failed("copying inputs")(&error))
        };
        let ops = if packed.ops.is_empty() {
            stream.clone_htod(&[Op::default()][..])
        } else {
            stream.clone_htod(&packed.ops)
        }
        .map_err(|error| failed("copying inputs")(&error))?;
        let mut states = stream
            .clone_htod(&packed.states)
            .map_err(|error| failed("copying inputs")(&error))?;
        let (ranges, schedule) = (whole(&packed.ranges)?, whole(&packed.schedule)?);
        let (times, leaves) = (up(&packed.times)?, up(&packed.leaves)?);
        let mut saved = up(&packed.saved)?;
        let mut scored = match records {
            None => None,
            Some(records) => Some((
                self.device.up(&records.reads)?,
                self.device.up(&records.ranges)?,
                self.device.up(&records.table)?,
                self.device.up(&records.leaves)?,
                self.device.up(&records.scales)?,
                self.device.up(&records.sums)?,
                self.device.up(&records.next)?,
            )),
        };
        self.device.lap(split, "device: copy up")?;
        if let Some(records) = records {
            split.count(
                "device: bytes up",
                size_of_val(&records.reads[..])
                    + size_of_val(&records.ranges[..])
                    + size_of_val(&records.table[..])
                    + size_of_val(&records.leaves[..])
                    + size_of_val(&records.scales[..])
                    + size_of_val(&records.sums[..])
                    + size_of_val(&records.next[..]),
            );
        }
        split.count(
            "device: bytes up",
            size_of_val(&packed.ops[..])
                + size_of_val(&packed.states[..])
                + size_of_val(&packed.ranges[..])
                + size_of_val(&packed.schedule[..])
                + size_of_val(&packed.times[..])
                + size_of_val(&packed.leaves[..])
                + size_of_val(&packed.saved[..]),
        );
        let mut out = stream
            .alloc_zeros::<f64>(if records.is_some() {
                1
            } else {
                packed.out.max(1)
            })
            .map_err(|error| failed("allocating")(&error))?;
        self.device.lap(split, "device: allocate and zero")?;
        let stride = packed.lanes as i32;
        let mut active: Vec<i32> = (0..stride).collect();
        let mut ended = packed.states.clone();
        split.end("device: lanes to run");
        while !active.is_empty() {
            let list = whole(&active)?;
            self.device.lap(split, "device: running lanes up")?;
            split.count("device: bytes up", size_of_val(&active[..]));
            let count = active.len() as i32;
            let mut launch = stream.launch_builder(kernel);
            launch
                .arg(&mut states)
                .arg(&ops)
                .arg(&ranges)
                .arg(&times)
                .arg(&schedule)
                .arg(&leaves)
                .arg(&mut saved);
            match &mut scored {
                None => launch.arg(&mut out),
                Some((reads, ranges, table, leaves, scales, sums, next)) => launch
                    .arg(reads)
                    .arg(ranges)
                    .arg(table)
                    .arg(leaves)
                    .arg(scales)
                    .arg(sums)
                    .arg(next),
            };
            launch
                .arg(&stride)
                .arg(&list)
                .arg(&count)
                .arg(&ATTEMPTS_PER_LAUNCH);
            // SAFETY: the kernel's parameters are these, and a lane writes only its own entries
            // of the arrays `pack` sized.
            unsafe { launch.launch(self.device.over(active.len())) }
                .map_err(|error| failed("launching")(&error))?;
            self.device.lap(split, ran)?;
            split.count("device: launches", 1);
            split.count(launched, active.len());
            ended = stream
                .clone_dtoh(&states)
                .map_err(|error| failed("copying outputs")(&error))?;
            active.retain(|&lane| ended[lane as usize].is_running());
            split.end("device: lane states down");
            split.count("device: bytes down", size_of_val(&ended[..]));
        }
        // A lane's saved state is read where it lacked a path, and beside the states' array.
        let lacking = ended.iter().any(LaneState::lacks_a_path);
        let saved = if records.is_none() || lacking {
            self.device.down(&saved)?
        } else {
            Vec::new()
        };
        let (out, next) = match &scored {
            None => (self.device.down(&out)?, Vec::new()),
            Some((.., sums, next)) => (self.device.down(sums)?, self.device.down(next)?),
        };
        split.end("device: copy down");
        split.count(
            "device: bytes down",
            size_of_val(&saved[..]) + size_of_val(&out[..]) + size_of_val(&next[..]),
        );
        Ok((ended, saved, out, next))
    }

    /// Runs every lane in turns the device holds; `take` reads what each turn left.
    fn run_all<T>(
        &self,
        problem: &OdeBatchProblem,
        lanes: &OdeLanes,
        scoring: Option<(&OdeScoring, &OdeRecords)>,
        take: impl Fn(std::ops::Range<usize>, Option<&PackedRecords>, Ended) -> Vec<T>,
    ) -> Result<Vec<T>, DeviceError> {
        self.device.bind()?;
        let mut split = Lap::start();
        let kernel = self.kernel(problem, scoring.map(|(scoring, _)| scoring))?;
        // The first of a problem compiles, which `start_seconds` also counts.
        split.end("device: source and kernel");
        // A pass of values and one of derivatives cost differently by far, so each has its parts.
        let parts = match (scoring, problem.entries) {
            (Some(_), _) => ["device: kernel, scored", "device: lanes launched, scored"],
            (None, 1) => ["device: kernel, values", "device: lanes launched, values"],
            (None, _) => [
                "device: kernel, derivatives",
                "device: lanes launched, derivatives",
            ],
        };
        let count = lanes.schedule.len();
        let numbers = match scoring {
            None => numbers_per_lane(problem, lanes),
            Some((scoring, _)) => {
                numbers_per_scored_lane(problem) + scoring.leaves + 2 * scoring.endpoints.len()
            }
        };
        let chunk = (NUMBERS_PER_BATCH / numbers).max(1);
        let mut results = Vec::with_capacity(count);
        for from in (0..count).step_by(chunk) {
            let range = from..(from + chunk).min(count);
            let packed = pack(problem, lanes, range.clone());
            let records =
                scoring.map(|(scoring, records)| pack_records(scoring, records, range.clone()));
            split.end("device: pack");
            let ended = self.run(&kernel, &packed, records.as_ref(), parts, &mut split)?;
            self.device.lap(&mut split, "device: free")?;
            results.extend(take(range, records.as_ref(), ended));
            split.end("device: unpack");
        }
        Ok(results)
    }
}

impl OdeBatchBackend for DeviceOdeSolver {
    fn name(&self) -> String {
        format!("cuda ({})", self.device.name())
    }

    fn compiler(&self) -> Option<String> {
        Some(self.device.compiler.name())
    }

    fn start_seconds(&self) -> f64 {
        let started = self.device.started.lock().expect("the device's clock");
        started.as_secs_f64()
    }

    fn solve(
        &self,
        problem: &OdeBatchProblem,
        lanes: &OdeLanes,
    ) -> Result<Vec<LaneStates>, String> {
        let take = |range, _: Option<&PackedRecords>, (states, saved, out, _): Ended| {
            unpack(problem, lanes, range, &states, &saved, &out)
        };
        self.run_all(problem, lanes, None, take)
            .map_err(|error| error.to_string())
    }

    fn score(
        &self,
        problem: &OdeBatchProblem,
        scoring: &OdeScoring,
        lanes: &OdeLanes,
        records: &OdeRecords,
    ) -> Result<Vec<LaneScore>, String> {
        let take = |_, packed: Option<&PackedRecords>, (states, saved, sums, next): Ended| {
            let packed = packed.expect("a scored run's records");
            unpack_scores(problem, packed, &states, &saved, &sums, &next)
        };
        self.run_all(problem, lanes, Some((scoring, records)), take)
            .map_err(|error| error.to_string())
    }

    fn sweep(
        &self,
        problem: &SweepProblem,
        lanes: &SweepLanes,
        records: &RecordCotangents<'_>,
    ) -> Result<Vec<LaneSweep>, String> {
        let run = || {
            self.device.bind()?;
            let (source, room) = gradient_device::source(problem).map_err(DeviceError::Refused)?;
            let kernel = self.compiled(source)?;
            gradient_device::sweep(
                &self.device,
                &kernel,
                (problem, room),
                lanes,
                records,
                &self.kept,
            )
        };
        run().map_err(|error: DeviceError| error.to_string())
    }

    fn sweep_effects(
        &self,
        problem: &SweepProblem,
        lanes: &EffectsLanes,
        score: &EffectsScore<'_>,
    ) -> Result<Vec<Result<EffectsSwept, String>>, String> {
        use mantra_engine::contracted_adjoint::batch::effects::EffectsBackend;
        let effects = self.effects.get_or_init(|| {
            crate::effects_device::DeviceEffects::new(
                self.device.clone(),
                crate::effects_device::Settings::default(),
            )
        });
        effects.sweep(problem, lanes, score)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every lane is in a block, no block is past the limit, and a batch that fits is spread over as
    /// many processors as it has lanes for: fails for full blocks, which leave processors idle.
    #[test]
    fn a_batch_is_spread_over_the_processors_until_blocks_are_full() {
        for processors in [1, 7, 56, 108] {
            for lanes in 1..=3 * LANES_PER_BLOCK * processors {
                let block = lanes_per_block(lanes, processors);
                let blocks = lanes.div_ceil(block);
                assert!((1..=LANES_PER_BLOCK).contains(&block));
                assert!(block * blocks >= lanes && block * (blocks - 1) < lanes);
                assert!(
                    blocks <= processors || block == LANES_PER_BLOCK,
                    "{lanes} lanes on {processors} processors"
                );
            }
        }
        // 49 lanes of 56 processors have one each; 120 have three in a block; from 3,584 on, 64.
        assert_eq!(
            [49, 120, 3_584, 60_000].map(|n| lanes_per_block(n, 56)),
            [1, 3, 64, 64]
        );
    }
}

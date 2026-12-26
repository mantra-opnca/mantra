//! A measurement, not a route (issue #425, the stiff plan's Gate A): `rodas4_jet`'s value-only
//! solves on a CUDA device, many lanes of one network at spread parameters, held to the engine's
//! bits and timed against `bdf` on this machine's threads. No command reaches it.
//!
//! `stiff_probe cuda|host|ladder|designs|designs-host|fetch INPUTS OUT.json [LIMIT_SECONDS [SPREAD [WHOLE [RATES [HOST_SECONDS [VARIANTS [WAYS [BASE [RTOL]]]]]]]]]`,
//! by default `900 0.3 1024,10240,40960 1024,4096,10240,40960,163840,655360 4 40960`. `INPUTS` holds one
//! folder per case with its `model.json` and `events.json`. `OUT.json` is one JSON array, whole after
//! every row, so a run the limit ends keeps what it found. `host` runs the text through `gcc` and
//! measures no time; `ladder` builds no kernel and gives both methods' error and work over a ladder
//! of tolerances; `fetch OUT.json` alone times straight-line code by its length. A lane multiplies every real-valued parameter by `exp(SPREAD z)`; a package has
//! no random effect and its events are one run of observations. `WHOLE` are the numbers of lanes
//! solved to the end and held to the engine's bits, `RATES` those whose steady rate is taken over a
//! second, `VARIANTS` the numbers of lanes the ways of writing the kernel are compared at, `WAYS`
//! the places of those to compare in the list of them, all if none is given, `BASE` the place of the
//! one the rest is measured with, `RTOL` the relative tolerance of every method but `bdf`.

#[path = "../../src/nvrtc.rs"]
#[allow(dead_code)]
mod nvrtc;
mod source;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use cudarc::driver::{
    CudaContext, CudaFunction, CudaStream, DeviceRepr, LaunchConfig, PushKernelArg,
};
use mantra_data::SubjectEvents;
use mantra_engine::kernel_program::tape_program::TapePrograms;
use mantra_engine::ode_batch::{
    LaneEnd, LaneStates, OdeBatch, OdeBatchBackend, OdeBatchProblem, OdeLanes, OdeOperation,
};
use mantra_engine::{observation_nll_at_eta, step_trace::watched_states};
use mantra_exec::Axis;
use mantra_model::{
    CompiledComponent, ExecutableModelPlan, GenericOdeBackendChoice, GenericOdeSolverMethod,
    GenericOdeSolverPolicy,
};
use mantra_types::math;
use serde_json::json;
use source::{Choices, Factors, Held, Solver};

/// The rows so far.
struct Report {
    path: std::path::PathBuf,
    rows: Mutex<Vec<serde_json::Value>>,
}

impl Report {
    fn row(&self, row: serde_json::Value) {
        println!("{row}");
        let mut rows = self.rows.lock().unwrap();
        rows.push(row);
        let part = self.path.with_extension("part");
        std::fs::write(&part, serde_json::to_vec_pretty(&*rows).unwrap()).unwrap();
        std::fs::rename(&part, &self.path).unwrap();
    }
}

/// `drive.h`'s `Lane`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct Lane {
    t: f64,
    h: f64,
    next: i32,
    accepted: i32,
    rejected: i32,
    rejects_left: i32,
    status: i32,
    started: i32,
    in_step: i32,
    exchanges: i32,
    order: i32,
    spare: i32,
    arm: i32,
    none: i32,
    rows: [u8; 32],
}
// SAFETY: a `repr(C)` struct of numbers, laid out as `drive.h` declares it.
unsafe impl DeviceRepr for Lane {}

const RUNNING: i32 = 0;
const DONE: i32 = 1;
const NO_ARM: i32 = 2;
/// Threads the device runs in lockstep.
const WARP: usize = 32;

impl Lane {
    fn attempts(&self) -> u64 {
        (self.accepted + self.rejected) as u64
    }
}

/// Lanes of one schedule, a lane's numbers side by side.
#[derive(Clone, Default)]
struct Lanes {
    start: f64,
    times: Vec<f64>,
    leaves: Vec<Vec<f64>>,
    states: Vec<Vec<f64>>,
}

impl Lanes {
    /// `count` lanes: these, over and over.
    fn cycled(&self, count: usize) -> Self {
        let over = |rows: &[Vec<f64>]| rows.iter().cycle().take(count).cloned().collect();
        Self {
            start: self.start,
            times: self.times.clone(),
            leaves: over(&self.leaves),
            states: over(&self.states),
        }
    }

    /// `count` copies of the first lane.
    fn repeated(&self, count: usize) -> Self {
        Self {
            start: self.start,
            times: self.times.clone(),
            leaves: vec![self.leaves[0].clone(); count],
            states: vec![self.states[0].clone(); count],
        }
    }
}

#[derive(Default)]
struct Run {
    lanes: Vec<Lane>,
    states: Vec<f64>,
    out: Vec<f64>,
    /// Seconds copying in, in launches, copying out.
    seconds: [f64; 3],
    launches: usize,
    /// Attempts made, and attempts the longest lane of each group of 32 held the group for.
    work: u64,
    held: u64,
    /// Attempts and seconds of the launches past the first.
    steady: (u64, f64),
    /// Groups launched, over all launches: all, those ending it with more than one row order, and
    /// those a lane of which took the general elimination in it.
    groups: [u64; 3],
}

enum Runner {
    Host(HostKernel),
    Device(DeviceKernel),
}

type HostRun =
    unsafe extern "C" fn(*mut Lane, *const f64, i32, *const f64, *mut f64, *mut f64, i32, i32);
struct HostKernel(libloading::Library);
struct DeviceKernel {
    context: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    function: CudaFunction,
    peak: [CudaFunction; 2],
    /// Instructions of each function of the intermediate text.
    listing: serde_json::Value,
}

fn strided(rows: &[Vec<f64>]) -> Vec<f64> {
    let (count, width) = (rows.len(), rows.first().map_or(0, Vec::len));
    let mut out = vec![0.0; count * width];
    for (lane, row) in rows.iter().enumerate() {
        for (i, value) in row.iter().enumerate() {
            out[i * count + lane] = *value;
        }
    }
    out
}

impl HostKernel {
    /// `name` is the library's where one is kept.
    fn new(solver: &Solver, name: &str, optimized: &str) -> Self {
        // A name of its own: the loader answers a path it holds open with what it loaded there.
        static BUILDS: AtomicUsize = AtomicUsize::new(0);
        let build = BUILDS.fetch_add(1, Ordering::Relaxed);
        let stem = format!("mantra-stiff-probe-{}-{build}", std::process::id());
        let stem = std::env::temp_dir().join(stem);
        let (text, library) = (stem.with_extension("c"), stem.with_extension("dll"));
        let source = format!(
                "{}\nvoid run(Lane *lanes, const double *times, int count, const double *leaf, double *state, \
                 double *out, int stride, int attempts) {{ int i; double work[BASE + FILLED]; \
                 for (i = 0; i < stride; i++) \
                 advance(lanes + i, times, count, leaf + i, stride, state + i, out + i, attempts, work, 1); }}\n",
                solver.text
            );
        // Libraries kept by a machine with a compiler for one without, each beside its source.
        let kept = std::env::var_os("HOST_KERNELS")
            .map(|folder| std::path::Path::new(&folder).join(format!("{name}.so")));
        if let Some(kept) = kept.as_ref().filter(|kept| kept.exists()) {
            let of = std::fs::read_to_string(kept.with_extension("c")).unwrap();
            assert!(of == source, "{} is of another source", kept.display());
            // SAFETY: a library this program made, which runs nothing on loading.
            return Self(unsafe { libloading::Library::new(kept).unwrap() });
        }
        std::fs::write(&text, &source).unwrap();
        let status = std::process::Command::new("gcc")
            .args([
                "-std=c99",
                optimized,
                "-ffp-contract=off",
                "-w",
                "-shared",
                "-fPIC",
                "-o",
            ])
            .arg(&library)
            .arg(&text)
            .arg("-lm")
            .status()
            .expect("gcc");
        assert!(status.success(), "{} did not compile", text.display());
        if let Some(kept) = kept {
            std::fs::copy(&library, &kept).unwrap();
            std::fs::write(kept.with_extension("c"), &source).unwrap();
        }
        // SAFETY: the library just built, which runs nothing on loading.
        Self(unsafe { libloading::Library::new(&library).unwrap() })
    }
}

/// Per function of the intermediate text: double-precision instructions, and loads and stores by the
/// memory they name (`any` is a pointer the callee does not know the memory of: here a thread's own).
/// The generated functions have no loop, so this is what one call does but for a guard that fails.
fn listing(ptx: &str) -> serde_json::Value {
    let mut all = serde_json::Map::new();
    let mut name = String::new();
    for line in ptx.lines().map(str::trim) {
        if line.contains(".func") || line.contains(".entry") {
            let word = line.split(['(', ' ', ')']).rfind(|word| {
                word.starts_with(|c: char| c == '_' || c.is_alphabetic()) && *word != "param"
            });
            name = word.unwrap_or("?").to_string();
        }
        let op = line.split_whitespace().next().unwrap_or("");
        let kind = if op.starts_with("ld.") || op.starts_with("st.") {
            let space = ["global", "local", "param", "const"]
                .into_iter()
                .find(|space| op.contains(&format!(".{space}")));
            format!("{}_{}", &op[..2], space.unwrap_or("any"))
        } else if op.starts_with("div.") && op.contains(".f64") {
            "f64_div".to_string()
        } else if op.contains(".f64") && !op.starts_with("mov") && !op.starts_with("cvt") {
            "f64".to_string()
        } else {
            continue;
        };
        let entry = all.entry(name.clone()).or_insert_with(|| json!({}));
        entry[&kind] = (entry[&kind].as_u64().unwrap_or(0) + 1).into();
    }
    all.into()
}

impl DeviceKernel {
    /// The kernel, with the seconds to the device's intermediate text and from there to its code.
    fn new(solver: &Solver) -> (Self, [f64; 2]) {
        let bench = PEAK;
        let context = CudaContext::new(0).unwrap();
        let text = format!(
            "{}\nextern \"C\" __global__ void run(Lane *lanes, const real *times, int count, const double *leaf, \
             double *state, double *out, int stride, int attempts, const int *active, int running, double *work) {{\n\
             int at = blockIdx.x * blockDim.x + threadIdx.x;\n\
             if (at < running) {{ int i = active[at]; advance(lanes + i, times, count, leaf + i, stride, state + i, \
             out + i, attempts, work + at, running); }}\n}}\n{bench}",
            solver.text
        );
        let clock = Instant::now();
        let ptx = nvrtc::compiler()
            .expect("NVRTC")
            .compile(&text, &["--fmad=false"])
            .unwrap_or_else(|why| panic!("{why}"));
        // For reading what the device's own compiler makes of it, for this card or another.
        if let Ok(folder) = std::env::var("STIFF_PTX") {
            let at = std::fs::read_dir(&folder).unwrap().count();
            std::fs::write(format!("{folder}/{at}.ptx"), &ptx).unwrap();
        }
        let listing = listing(&ptx);
        let first = clock.elapsed().as_secs_f64();
        let clock = Instant::now();
        let module = context
            .load_module(cudarc::nvrtc::Ptx::from_src(ptx))
            .unwrap();
        let function = module.load_function("run").unwrap();
        let peak = ["peak", "quotients"].map(|name| module.load_function(name).unwrap());
        let seconds = [first, clock.elapsed().as_secs_f64()];
        let stream = context.default_stream();
        (
            Self {
                context,
                stream,
                function,
                peak,
                listing,
            },
            seconds,
        )
    }
}

/// What straight-line code costs by its length: cycles an instruction of a thread, of one block of 256
/// threads a processor, the instructions run about the same at every length. Past the instruction
/// caches the arithmetic is the same and the fetching is not.
fn fetch(out: &str) {
    let context = CudaContext::new(0).unwrap();
    let mut rows = Vec::new();
    for (kind, digits) in [("float", "f"), ("double", "")] {
        for length in [256usize, 512, 1024, 2048, 4096, 8192, 16384, 32768] {
            // Eight chains, so that few instructions wait for the one before.
            let lines: String = (0..length / 2)
                .map(|at| {
                    format!(
                        "x{0}=x{0}*m+1.{1:05}{digits};\n",
                        at % 8,
                        1 + at * 7 % 99_991
                    )
                })
                .collect();
            let chains = |each: &str, by: &str| -> String {
                let all: Vec<String> = (0..8)
                    .map(|at| each.replace('#', &at.to_string()))
                    .collect();
                all.join(by)
            };
            let text = format!(
                "extern \"C\" __global__ void line({kind} *out, long long *cycles, int rounds, {kind} m) {{\n\
                 {kind} {};\nlong long from = clock64();\nfor (int i = 0; i < rounds; i++) {{\n{lines}}}\n\
                 int at = blockIdx.x * 256 + threadIdx.x;\nout[at] = {};\ncycles[at] = clock64() - from;\n}}\n",
                chains("x#=threadIdx.x+#", ","),
                chains("x#", "+"),
            );
            let ptx = nvrtc::compiler().expect("NVRTC");
            let ptx = ptx
                .compile(&text, &["--fmad=false"])
                .unwrap_or_else(|why| panic!("{why}"));
            let module = context
                .load_module(cudarc::nvrtc::Ptx::from_src(ptx))
                .unwrap();
            let (function, stream) = (
                module.load_function("line").unwrap(),
                context.default_stream(),
            );
            for blocks in [1u32, 16, 48] {
                let threads = blocks as usize * 256;
                let mut values = stream.alloc_zeros::<f64>(threads).unwrap();
                let mut cycles = stream.alloc_zeros::<i64>(threads).unwrap();
                let rounds = ((1 << 19) / length) as i32;
                let (single, wide) = (1.000_000_1f32, 1.000_000_1f64);
                for _ in 0..2 {
                    let mut launch = stream.launch_builder(&function);
                    launch.arg(&mut values).arg(&mut cycles).arg(&rounds);
                    if kind == "float" {
                        launch.arg(&single);
                    } else {
                        launch.arg(&wide);
                    }
                    // SAFETY: the kernel writes one number of each array per thread.
                    unsafe {
                        launch.launch(LaunchConfig {
                            grid_dim: (blocks, 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        })
                    }
                    .unwrap();
                }
                let mut taken = stream.clone_dtoh(&cycles).unwrap();
                taken.sort_unstable();
                let each = taken[threads / 2] as f64 / (rounds as usize * length) as f64;
                rows.push(
                    json!({ "row": "fetch", "kind": kind, "instructions": length, "blocks": blocks,
                                  "cycles_per_instruction_of_a_thread": each }),
                );
                eprintln!("{}", rows.last().unwrap());
                std::fs::write(out, serde_json::to_vec_pretty(&rows).unwrap()).unwrap();
            }
        }
    }
}

/// Eight chains of an addition and a multiplication, not fused, in registers; and of divisions.
const PEAK: &str = "\nextern \"C\" __global__ void peak(real *out, int rounds) {\n\
    real x[8]; int i, j; const real a = 1.0 + 1e-9 * threadIdx.x, b = 1e-9 * blockIdx.x;\n\
    for (j = 0; j < 8; j++) x[j] = j + a;\n\
    for (i = 0; i < rounds; i++) for (j = 0; j < 8; j++) x[j] = x[j] * a + b;\n\
    for (j = 1; j < 8; j++) x[0] += x[j];\n\
    out[blockIdx.x * blockDim.x + threadIdx.x] = x[0];\n}\n\
extern \"C\" __global__ void quotients(real *out, int rounds) {\n\
    real x[8]; int i, j; const real a = 1.7 + 1e-9 * threadIdx.x;\n\
    for (j = 0; j < 8; j++) x[j] = j + a;\n\
    for (i = 0; i < rounds; i++) for (j = 0; j < 8; j++) x[j] = a / x[j];\n\
    for (j = 1; j < 8; j++) x[0] += x[j];\n\
    out[blockIdx.x * blockDim.x + threadIdx.x] = x[0];\n}\n";

impl DeviceKernel {
    /// The card's rates of unfused double-precision operations and of divisions with nothing in
    /// their way, in 1e9/s.
    fn peak(&self) -> [f64; 2] {
        [(0, 16.0), (1, 8.0)].map(|(which, per_round)| self.rate_of(which, per_round))
    }

    fn rate_of(&self, which: usize, per_round: f64) -> f64 {
        const THREADS: usize = 1 << 18;
        let mut out = self.stream.alloc_zeros::<f64>(THREADS).unwrap();
        let mut rounds = 256i32;
        loop {
            let clock = Instant::now();
            let mut launch = self.stream.launch_builder(&self.peak[which]);
            launch.arg(&mut out).arg(&rounds);
            // SAFETY: the kernel writes one number per thread.
            unsafe {
                launch.launch(LaunchConfig {
                    grid_dim: ((THREADS / 256) as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .unwrap();
            self.stream.synchronize().unwrap();
            let seconds = clock.elapsed().as_secs_f64();
            if seconds > 0.3 {
                return THREADS as f64 * per_round * f64::from(rounds) / seconds / 1e9;
            }
            rounds *= 2;
        }
    }
}

impl Runner {
    /// Every lane to its end, or with `within` whole launches until so many seconds are measured,
    /// the first launch apart.
    fn run(
        &self,
        solver: &Solver,
        problem: &OdeBatchProblem,
        lanes: &Lanes,
        within: Option<f64>,
        grouped: bool,
    ) -> Run {
        let (count, n) = (lanes.leaves.len(), problem.compartments);
        let mut held = vec![
            Lane {
                t: lanes.start,
                ..Default::default()
            };
            count
        ];
        let states = problem.state_compartments.len();
        let leaves = mantra_exec::map(Axis::Point, &lanes.leaves, |leaves| {
            solver.leaves(leaves, states)
        });
        let (leaves, mut states) = (strided(&leaves), strided(&lanes.states));
        let out = lanes.times.len() * n * count;
        let mut run = Run::default();
        match self {
            Self::Host(kernel) => {
                // SAFETY: `run`'s parameters are `HostRun`'s, over arrays of the sizes it indexes.
                let call = unsafe { kernel.0.get::<HostRun>(b"run\0").unwrap() };
                let mut written = vec![0.0; out];
                // A few attempts a call, so that lanes stop and go on in the middle of a solve.
                while held.iter().any(|lane| lane.status == RUNNING) {
                    unsafe {
                        call(
                            held.as_mut_ptr(),
                            lanes.times.as_ptr(),
                            lanes.times.len() as i32,
                            leaves.as_ptr(),
                            states.as_mut_ptr(),
                            written.as_mut_ptr(),
                            count as i32,
                            HOST_ATTEMPTS.load(Ordering::Relaxed),
                        );
                    }
                }
                (run.lanes, run.states, run.out) = (held, states, written);
            }
            Self::Device(kernel) => {
                let stream = &kernel.stream;
                let clock = Instant::now();
                let mut on_lanes = stream.clone_htod(&held).unwrap();
                let times = stream.clone_htod(&lanes.times).unwrap();
                let leaf = stream.clone_htod(&leaves).unwrap();
                let mut state = stream.clone_htod(&states).unwrap();
                let mut written = stream.alloc_zeros::<f64>(out).unwrap();
                let numbers = if solver.choices.global_work {
                    solver.work * count
                } else {
                    1
                };
                let mut work = stream.alloc_zeros::<f64>(numbers).unwrap();
                stream.synchronize().unwrap();
                run.seconds[0] = clock.elapsed().as_secs_f64();
                let clock = Instant::now();
                let mut active: Vec<i32> = (0..count as i32).collect();
                // The display's driver stops a launch of seconds: each is sized by the last.
                let mut attempts = 4i32;
                while !active.is_empty() {
                    let launched = Instant::now();
                    let list = stream.clone_htod(&active).unwrap();
                    let (many, stride, running) =
                        (lanes.times.len() as i32, count as i32, active.len() as i32);
                    let mut launch = stream.launch_builder(&kernel.function);
                    launch
                        .arg(&mut on_lanes)
                        .arg(&times)
                        .arg(&many)
                        .arg(&leaf)
                        .arg(&mut state)
                        .arg(&mut written)
                        .arg(&stride)
                        .arg(&attempts)
                        .arg(&list)
                        .arg(&running)
                        .arg(&mut work);
                    // SAFETY: the kernel's parameters are these, and a lane writes only its own
                    // entries of arrays sized for every lane.
                    unsafe {
                        launch.launch(LaunchConfig {
                            grid_dim: (active.len().div_ceil(64) as u32, 1, 1),
                            block_dim: (64, 1, 1),
                            shared_mem_bytes: 0,
                        })
                    }
                    .unwrap();
                    let now = stream.clone_dtoh(&on_lanes).unwrap();
                    let mut made_now = 0;
                    for group in active.chunks(WARP) {
                        let made = group
                            .iter()
                            .map(|&i| now[i as usize].attempts() - held[i as usize].attempts());
                        made_now += made.clone().sum::<u64>();
                        run.held += (WARP as u64) * made.max().unwrap_or(0);
                        let order = |lane: &i32| now[*lane as usize].order;
                        run.groups[0] += 1;
                        run.groups[1] +=
                            u64::from(group.iter().any(|i| order(i) != order(&group[0])));
                        let general =
                            |&i: &i32| now[i as usize].exchanges > held[i as usize].exchanges;
                        run.groups[2] += u64::from(group.iter().any(general));
                    }
                    run.work += made_now;
                    // The lanes of a group wait for each other: those that eliminate in one row order
                    // together, and apart those whose order is not written out.
                    let looped = |lane: usize| now[lane].exchanges > held[lane].exchanges;
                    let kinds: Vec<_> = (0..count)
                        .filter(|_| grouped)
                        .map(|lane| (looped(lane), now[lane].order, now[lane].arm))
                        .collect();
                    if grouped {
                        active.sort_by_key(|&lane| kinds[lane as usize]);
                    }
                    held = now;
                    active.retain(|&lane| held[lane as usize].status == RUNNING);
                    run.launches += 1;
                    let took = launched.elapsed().as_secs_f64();
                    if run.launches > 1 {
                        run.steady.0 += made_now;
                        run.steady.1 += took;
                    }
                    if within.is_some_and(|seconds| run.steady.1 >= seconds) {
                        break;
                    }
                    attempts = ((f64::from(attempts) * (0.3 / took).min(4.0)) as i32).clamp(1, 64);
                }
                run.seconds[1] = clock.elapsed().as_secs_f64();
                let clock = Instant::now();
                run.states = stream.clone_dtoh(&state).unwrap();
                run.out = stream.clone_dtoh(&written).unwrap();
                run.seconds[2] = clock.elapsed().as_secs_f64();
                run.lanes = held;
            }
        }
        run
    }
}

/// Attempts a call of the host's library; few, so that its checks stop and resume every lane.
static HOST_ATTEMPTS: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(7);

/// Takes the lanes the engine makes. The engine's batch is asked for an explicit pair, whose
/// inputs are any value-only method's: nothing of the pair is read. Where a path has no recording,
/// the engine is told so and records it.
#[derive(Default)]
struct Capture {
    problem: Mutex<Option<OdeBatchProblem>>,
    lanes: Mutex<Lanes>,
    /// Points no arm held at, one per lane of the next call.
    refused: Mutex<Vec<Option<Vec<f64>>>>,
}

impl OdeBatchBackend for Capture {
    fn name(&self) -> String {
        "capture".into()
    }
    fn solve(
        &self,
        problem: &OdeBatchProblem,
        lanes: &OdeLanes,
    ) -> Result<Vec<LaneStates>, String> {
        let schedule = &lanes.schedules[0];
        assert!(lanes.schedules.iter().all(|other| other == schedule));
        assert!(matches!(
            schedule.operations[..],
            [OdeOperation::Solve { first: 0, .. }]
        ));
        let refused = std::mem::take(&mut *self.refused.lock().unwrap());
        if refused.iter().any(Option::is_some) {
            return Ok(refused
                .into_iter()
                .map(|state| match state {
                    Some(state) => LaneStates {
                        end: LaneEnd::NoArm {
                            state,
                            operation: 0,
                        },
                        states: vec![],
                    },
                    None => done(problem, schedule.times.len()),
                })
                .collect());
        }
        let count = lanes.schedule.len();
        let rows = |all: &[f64], width: usize| -> Vec<Vec<f64>> {
            all.chunks(width).map(<[f64]>::to_vec).collect()
        };
        let mut taken = self.lanes.lock().unwrap();
        taken.start = schedule.start;
        taken.times.clone_from(&schedule.times);
        taken.leaves.extend(rows(&lanes.leaves, problem.leaves));
        taken
            .states
            .extend(rows(&lanes.starts, problem.compartments));
        *self.problem.lock().unwrap() = Some(problem.clone());
        Ok((0..count)
            .map(|_| done(problem, schedule.times.len()))
            .collect())
    }
}

fn done(problem: &OdeBatchProblem, times: usize) -> LaneStates {
    LaneStates {
        end: LaneEnd::Done,
        states: vec![0.0; times * problem.compartments],
    }
}

/// Standard normal `at` of `lane`.
fn normal(lane: usize, at: usize) -> f64 {
    let uniform = |salt: u64| {
        let mut z =
            (lane as u64 * 4096 + at as u64 * 2 + salt + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    };
    (-2.0 * math::ln(1.0 - uniform(0))).sqrt() * math::cos(std::f64::consts::TAU * uniform(1))
}

/// The plan of lane `lane`: a parameter with a chart of its own (a volume) keeps its value.
fn at_lane(plan: &ExecutableModelPlan, spread: f64, lane: usize) -> ExecutableModelPlan {
    let charted = plan.free_fixed_coordinate_labels();
    let ids = plan.free_fixed_parameter_ids();
    let moved: Vec<f64> = plan
        .free_fixed_coordinates()
        .into_iter()
        .enumerate()
        .map(|(at, value)| {
            if charted[at] == ids[at].0 {
                value * math::exp(spread * normal(lane, at))
            } else {
                value
            }
        })
        .collect();
    plan.with_free_fixed_coordinates(&moved).unwrap()
}

/// The relative tolerance of every method but `bdf`, where one is declared; the absolute one keeps
/// its ratio to it.
static DEVICE_RTOL: OnceLock<f64> = OnceLock::new();

fn policy(method: GenericOdeSolverMethod) -> GenericOdeSolverPolicy {
    let mut solver = GenericOdeSolverPolicy {
        value_only: method,
        backend: GenericOdeBackendChoice::Integrator,
        ..Default::default()
    };
    if let (true, Some(rtol)) = (method != GenericOdeSolverMethod::Bdf, DEVICE_RTOL.get()) {
        solver.tolerances.atol *= rtol / solver.tolerances.rtol;
        solver.tolerances.rtol = *rtol;
    }
    solver
}

/// A package with each `0 > time` decided, false after the run's start, and how many there were. The
/// engine stops a right-hand side that reads the time at every record and differences it in time,
/// and its batch takes none; any other reading of the time stays, and the batch refuses it.
fn without_time(at: &mut serde_json::Value) -> usize {
    let nothing = at["lhs"]["value"] == 0.0 && at["rhs"]["op"] == "time";
    if nothing && at["op"] == "select" && at["cmp"] == "gt" {
        *at = at["otherwise"].take();
        return 1;
    }
    match at {
        serde_json::Value::Object(map) => map.values_mut().map(without_time).sum(),
        serde_json::Value::Array(all) => all.iter_mut().map(without_time).sum(),
        _ => 0,
    }
}

/// How the kernel is written but where a variant says otherwise.
const BEST: Choices = Choices {
    hollow: None,
    remember: true,
    hoist: true,
    global_work: false,
    inline: false,
    twice: 0,
    fuse: false,
    factors: Factors::Written,
    sink: false,
    rolled: false,
    fixed: None,
};

/// The ways of writing the kernel that are compared, by name.
fn ways() -> Vec<(&'static str, Choices)> {
    let plain = Choices::default();
    let steps = 200;
    let ways = [
        ("best", BEST),
        (
            "hollow",
            Choices {
                hollow: Some(steps),
                ..BEST
            },
        ),
        (
            "best, right-hand sides of the stages twice",
            Choices { twice: 1, ..BEST },
        ),
        ("best, differences twice", Choices { twice: 2, ..BEST }),
        ("best, elimination twice", Choices { twice: 3, ..BEST }),
        ("best, solves twice", Choices { twice: 4, ..BEST }),
        ("plain", plain),
        (
            "plain, path remembered",
            Choices {
                remember: true,
                ..plain
            },
        ),
        (
            "plain, leaf-only work once",
            Choices {
                hoist: true,
                ..plain
            },
        ),
        (
            "plain, matrices in device memory",
            Choices {
                global_work: true,
                ..plain
            },
        ),
        (
            "best, matrices in device memory",
            Choices {
                global_work: true,
                ..BEST
            },
        ),
        (
            "best, inlined",
            Choices {
                inline: true,
                ..BEST
            },
        ),
    ];
    let lean = |fuse, factors, sink| Choices {
        fuse,
        factors,
        sink,
        ..BEST
    };
    let leaner = [
        ("lean, sums by state", lean(true, Factors::Written, false)),
        (
            "lean, elimination in variables",
            lean(false, Factors::Variables, false),
        ),
        (
            "lean, elimination by column",
            lean(false, Factors::Columns, false),
        ),
        (
            "lean, elimination by column, factors read",
            lean(false, Factors::ColumnsRead, false),
        ),
        (
            "lean, right-hand side by output",
            lean(false, Factors::Written, true),
        ),
        (
            "lean, sums and right-hand side, variables",
            lean(true, Factors::Variables, true),
        ),
        (
            "lean, sums and right-hand side, by column",
            lean(true, Factors::Columns, true),
        ),
        (
            "lean, sums and right-hand side, factors read",
            lean(true, Factors::ColumnsRead, true),
        ),
    ];
    let small = |factors| Choices {
        rolled: true,
        ..lean(true, factors, true)
    };
    let smaller = [
        ("small, stepper's loops", small(Factors::Columns)),
        (
            "small, and elimination and solves over tables",
            small(Factors::Tables),
        ),
    ];
    ways.into_iter().chain(leaner).chain(smaller).collect()
}

/// Row orders an elimination is written out in.
const MAX_ORDERS: usize = 12;

/// Lanes with parameters of their own; more lanes repeat them.
const DISTINCT: usize = 10_240;

/// Lanes a rung of [`ladder`] solves.
const LADDER: usize = 400;

/// Lanes a pass of plans holds in memory.
const PLANS: usize = 2000;

struct Probe {
    name: String,
    plan: ExecutableModelPlan,
    /// The package as written, where [`without_time`] changed it.
    written: Option<ExecutableModelPlan>,
    subject: SubjectEvents,
    spread: f64,
    rows: Vec<Vec<usize>>,
    capture: Arc<Capture>,
    batch: OdeBatch,
    /// Seconds a lane the engine took around the last [`Self::lanes`]'s solves.
    prepared: Mutex<f64>,
}

impl Probe {
    fn plans(&self, lanes: std::ops::Range<usize>) -> Vec<ExecutableModelPlan> {
        self.spread_over(&self.plan, lanes)
    }

    fn spread_over(
        &self,
        plan: &ExecutableModelPlan,
        lanes: std::ops::Range<usize>,
    ) -> Vec<ExecutableModelPlan> {
        let lanes: Vec<usize> = lanes.collect();
        mantra_exec::map(Axis::Point, &lanes, |&lane| {
            at_lane(plan, self.spread, lane)
        })
    }

    /// The seconds the engine's batch takes around the device's solves: its own first solve of every
    /// lane, up to the inputs, and its last, over the states it is given.
    fn pass(&self, plans: &[ExecutableModelPlan]) -> f64 {
        let subjects: Vec<_> = plans.iter().map(|plan| (plan, &self.subject)).collect();
        let items: Vec<usize> = (0..plans.len()).collect();
        let solver = policy(GenericOdeSolverMethod::Tsit45Jet);
        let clock = Instant::now();
        let (_, report) = self.batch.evaluate(&subjects, &items, |item| {
            observation_nll_at_eta(&plans[item], &self.subject, &[], solver).is_ok()
        });
        let seconds = clock.elapsed().as_secs_f64();
        assert_eq!(report.solved, plans.len(), "{report:?}");
        seconds
    }

    /// The first `count` lanes, and the problem with the arms recorded so far.
    fn lanes(&self, count: usize) -> (OdeBatchProblem, Lanes) {
        *self.capture.lanes.lock().unwrap() = Lanes::default();
        let passes = (0..count).step_by(PLANS);
        let seconds = passes.map(|from| self.pass(&self.plans(from..(from + PLANS).min(count))));
        *self.prepared.lock().unwrap() = seconds.sum::<f64>() / count as f64;
        let problem = self.capture.problem.lock().unwrap().clone().unwrap();
        (
            problem,
            std::mem::take(&mut self.capture.lanes.lock().unwrap()),
        )
    }

    /// Records the paths `run` met with no arm. Whether there was one.
    fn record(&self, run: &Run, n: usize) -> bool {
        let count = run.lanes.len();
        let refused: Vec<_> = (0..count)
            .map(|lane| {
                (run.lanes[lane].status == NO_ARM).then(|| {
                    (0..n)
                        .map(|i| run.states[i * count + lane])
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        let any = refused.iter().any(Option::is_some);
        if any {
            *self.capture.refused.lock().unwrap() = refused;
            self.pass(&self.plans(0..count));
        }
        any
    }
}

/// Lanes among the first `count` whose every written state is not the engine's bits, whose step
/// counts are not the engine's, and that the engine fails.
fn compare(probe: &Probe, run: &Run, times: usize, n: usize, count: usize) -> serde_json::Value {
    let total = run.lanes.len();
    let plans = probe.plans(0..count);
    let lanes: Vec<usize> = (0..count).collect();
    let found = mantra_exec::map(Axis::Point, &lanes, |&lane| {
        let solver = policy(GenericOdeSolverMethod::Rodas4Jet);
        let (result, watch) = watched_states(n, || {
            observation_nll_at_eta(&plans[lane], &probe.subject, &[], solver)
        });
        let held = &run.lanes[lane];
        if result.is_err() {
            return [0, 0, 0, 1, usize::from(held.status == DONE)];
        }
        if held.status != DONE {
            return [0, 0, 0, 0, 1];
        }
        let same = watch.outputs.len() == times
            && watch.outputs.iter().enumerate().all(|(target, state)| {
                state.amounts.iter().enumerate().all(|(i, value)| {
                    run.out[(target * n + i) * total + lane].to_bits() == value.to_bits()
                })
            });
        let steps = watch.accepted.len() == held.accepted as usize
            && watch.rejected_trials == held.rejected as u64;
        [
            usize::from(same),
            usize::from(!same),
            usize::from(!steps),
            0,
            0,
        ]
    });
    let sum = |at: usize| found.iter().map(|one| one[at]).sum::<usize>();
    json!({ "same_bits": sum(0), "different": sum(1), "other_steps": sum(2), "engine_failed": sum(3), "ended_otherwise": sum(4) })
}

/// The worst relative difference of each method's written states from a tight `bdf`'s, each state
/// against its own largest amount over the run, over the first lanes.
fn accuracy(probe: &Probe, n: usize) -> [f64; 2] {
    let plans = probe.plans(0..40);
    let states = |plan: &ExecutableModelPlan, solver| {
        watched_states(n, || {
            observation_nll_at_eta(plan, &probe.subject, &[], solver)
        })
        .1
        .outputs
    };
    let worst = mantra_exec::map(Axis::Point, &plans, |plan| {
        let mut tight = policy(GenericOdeSolverMethod::Bdf);
        tight.tolerances.rtol = 1e-11;
        tight.tolerances.atol = 1e-13;
        let truth = states(plan, tight);
        [
            GenericOdeSolverMethod::Bdf,
            GenericOdeSolverMethod::Rodas4Jet,
        ]
        .map(|method| {
            let found = states(plan, policy(method));
            let mut worst = if found.len() == truth.len() && !truth.is_empty() {
                0.0f64
            } else {
                f64::NAN
            };
            for i in 0..n {
                let scale = truth
                    .iter()
                    .fold(1e-9f64, |most, state| most.max(state.amounts[i].abs()));
                for (a, b) in found.iter().zip(&truth) {
                    worst = worst.max((a.amounts[i] - b.amounts[i]).abs() / scale);
                }
            }
            worst
        })
    });
    std::array::from_fn(|method| {
        let mut all: Vec<f64> = worst.iter().map(|pair| pair[method]).collect();
        all.sort_by(f64::total_cmp);
        all[all.len() / 2]
    })
}

/// Work against error on the host: both methods over a ladder of tolerances with the default's ratio
/// of absolute to relative, against a tight `bdf`'s states over [`LADDER`] lanes. An error is a
/// lane's worst relative one, each state against its own largest amount over the run.
fn ladder(probe: &Probe, n: usize, row: &dyn Fn(&str, serde_json::Value)) {
    use GenericOdeSolverMethod::{Bdf, Rodas4Jet};
    let plans = probe.plans(0..LADDER);
    let at = |method, rtol: f64| {
        let mut solver = policy(method);
        solver.tolerances.atol *= rtol / solver.tolerances.rtol;
        solver.tolerances.rtol = rtol;
        solver
    };
    let watch = |plan: &ExecutableModelPlan, solver| {
        let solve = || observation_nll_at_eta(plan, &probe.subject, &[], solver);
        let (result, watch) = watched_states(n, solve);
        result.is_ok().then_some(watch)
    };
    let truth = mantra_exec::map(Axis::Point, &plans, |plan| watch(plan, at(Bdf, 1e-12)));
    let lanes: Vec<usize> = (0..LADDER).collect();
    let programs = TapePrograms::new(Arc::new(mantra_kernel_jit::Cranelift));
    let half_decades =
        |from: i32, to: i32| (from..=to).map(|half| math::powf(10.0, -0.5 * f64::from(half)));
    let rungs = half_decades(4, 20).map(|rtol| (Bdf, rtol));
    for (method, rtol) in rungs.chain(half_decades(2, 22).map(|rtol| (Rodas4Jet, rtol))) {
        let solver = at(method, rtol);
        let found = mantra_exec::map(Axis::Point, &lanes, |&lane| {
            let (truth, found) = (truth[lane].as_ref()?, watch(&plans[lane], solver)?);
            let mut worst = 0.0f64;
            for i in 0..n {
                let amounts = truth.outputs.iter().map(|state| state.amounts[i].abs());
                let scale = amounts.fold(1e-9f64, f64::max);
                for (a, b) in found.outputs.iter().zip(&truth.outputs) {
                    worst = worst.max((a.amounts[i] - b.amounts[i]).abs() / scale);
                }
            }
            let attempts = found.accepted.len() as f64 + found.rejected_trials as f64;
            Some((worst, attempts))
        });
        let mut errors: Vec<f64> = found.iter().flatten().map(|one| one.0).collect();
        errors.sort_by(f64::total_cmp);
        let solved = errors.len();
        let quantile = |q: f64| errors.get((q * (solved.max(1) - 1) as f64) as usize);
        let attempts = found.iter().flatten().map(|one| one.1).sum::<f64>() / solved.max(1) as f64;
        // The host's time with every path of these tolerances recorded first.
        let seconds = programs.run(|| {
            let solve = |plan: &ExecutableModelPlan| {
                observation_nll_at_eta(plan, &probe.subject, &[], solver).is_ok()
            };
            plans[..16].iter().for_each(|plan| {
                solve(plan);
            });
            let rounds = if method == Bdf { 5 } else { 1 };
            let clock = Instant::now();
            for _ in 0..rounds {
                mantra_exec::map(Axis::Point, &plans, solve);
            }
            clock.elapsed().as_secs_f64() / rounds as f64
        });
        row(
            "ladder",
            json!({
                "method": format!("{method:?}"), "rtol": rtol, "atol": solver.tolerances.atol,
                "lanes": LADDER, "solved": solved, "threads": mantra_exec::current_threads(),
                "error_median": quantile(0.5), "error_90": quantile(0.9), "error_most": quantile(1.0),
                "attempts_mean": attempts, "host_ms_per_solve": seconds / LADDER as f64 * 1e3,
            }),
        );
    }
}

/// The one case mode of [`designs`].
static DESIGNS: OnceLock<()> = OnceLock::new();

/// The gate by design: whole solves at the loosest tolerance whose 90th-percentile error is no more
/// than `bdf`'s at its default, against warm `bdf` on every thread, the engine's preparation
/// included. Only `present` is `rodas4_jet`; the others are methods of their own and named so.
fn designs(
    probe: &Probe,
    n: usize,
    device: bool,
    sizes: &[usize],
    host_seconds: f64,
    row: &dyn Fn(&str, serde_json::Value),
) {
    let plans = probe.plans(0..LADDER);
    let at = |rtol: f64| {
        let mut solver = policy(GenericOdeSolverMethod::Bdf);
        solver.tolerances.atol *= rtol / solver.tolerances.rtol;
        solver.tolerances.rtol = rtol;
        solver
    };
    let watch = |solver| {
        mantra_exec::map(Axis::Point, &plans, |plan| {
            let solve = || observation_nll_at_eta(plan, &probe.subject, &[], solver);
            let (result, watch) = watched_states(n, solve);
            result.is_ok().then_some(watch)
        })
    };
    let default = policy(GenericOdeSolverMethod::Bdf).tolerances.rtol;
    // The tolerance `bdf` itself is asked for.
    let base = std::env::var("BDF_RTOL").map_or(default, |text| text.parse().unwrap());
    let truth = watch(at(1e-12));
    // A lane's worst error over states and targets, `value(target, state)` against the truth.
    let error = |lane: usize, value: &dyn Fn(usize, usize) -> f64| {
        let truth = truth[lane].as_ref()?;
        let mut worst = 0.0f64;
        for i in 0..n {
            let amounts = truth.outputs.iter().map(|state| state.amounts[i].abs());
            let scale = amounts.fold(1e-9f64, f64::max);
            for (target, state) in truth.outputs.iter().enumerate() {
                worst = worst.max((value(target, i) - state.amounts[i]).abs() / scale);
            }
        }
        Some(worst)
    };
    let quantiles = |mut errors: Vec<f64>| {
        errors.sort_by(f64::total_cmp);
        [0.5, 0.9, 1.0].map(|q| {
            let at = (q * (errors.len().max(1) - 1) as f64) as usize;
            errors.get(at).copied().unwrap_or(f64::INFINITY)
        })
    };
    let found = watch(at(base));
    let steps = found
        .iter()
        .flatten()
        .map(|one| one.accepted.len())
        .sum::<usize>();
    let bdf = quantiles(
        (0..LADDER)
            .filter_map(|lane| {
                let found = found[lane].as_ref()?;
                error(lane, &|target, i| found.outputs[target].amounts[i])
            })
            .collect(),
    );
    let programs = TapePrograms::new(Arc::new(mantra_kernel_jit::Cranelift));
    let host = || {
        programs.run(|| {
            let plans = probe.plans(0..PLANS);
            let solve = |plan: &ExecutableModelPlan| {
                observation_nll_at_eta(plan, &probe.subject, &[], at(base)).is_ok()
            };
            plans[..16].iter().for_each(|plan| {
                solve(plan);
            });
            let (clock, mut solves) = (Instant::now(), 0);
            while clock.elapsed().as_secs_f64() < host_seconds {
                mantra_exec::map(Axis::Point, &plans, solve);
                solves += PLANS;
            }
            clock.elapsed().as_secs_f64() / solves as f64 * 1e3
        })
    };
    let before = host();
    row(
        "bdf",
        json!({ "states": n, "rtol": base, "errors_median_90_most": bdf, "steps_mean": steps as f64 / LADDER as f64,
                "threads": mantra_exec::current_threads(), "ms_per_solve": before }),
    );
    if std::env::var_os("CPU_PATHS").is_some() {
        cpu_paths(probe, base, before, bdf, &plans, &error, &quantiles, row);
    }
    let small = probe.lanes(LADDER);
    let mut arms = small.0.arms.clone();
    let lanes = small.1;
    let own = probe.lanes(DISTINCT).1;
    let methods = [
        ("present", BEST),
        (
            "one order, no pivoting",
            Choices {
                fixed: Some(Held::Double),
                ..BEST
            },
        ),
        (
            "one order, no pivoting, single-precision matrix and increments",
            Choices {
                fixed: Some(Held::Single),
                ..BEST
            },
        ),
    ];
    // Where each method's tolerance is known already, one a method, no other is tried.
    let known: Option<Vec<f64>> = std::env::var("DESIGN_RTOLS")
        .ok()
        .map(|all| all.split(',').map(|one| one.parse().unwrap()).collect());
    let wanted = std::env::var("DESIGNS").unwrap_or("0,1,2".into());
    let repeats: usize = std::env::var("REPEATS").map_or(5, |text| text.parse().unwrap());
    for (at_method, (name, choices)) in methods.into_iter().enumerate() {
        if !wanted.contains(&at_method.to_string()) {
            continue;
        }
        let mut orders: Vec<Vec<usize>> = Vec::new();
        // The kernel at a tolerance, once the lanes meet no path and few row orders not in it.
        let mut settled = |rtol: f64, orders: &mut Vec<Vec<usize>>| {
            let mut last = None;
            for _ in 0..16 {
                let mut problem = small.0.clone();
                problem.arms.clone_from(&arms);
                problem.relative_tolerance = rtol;
                let tolerances = problem.absolute_tolerances.iter_mut();
                tolerances.for_each(|one| *one *= rtol / default);
                let clock = Instant::now();
                let solver = source::source(&problem, &probe.rows, orders, choices).unwrap();
                let runner = if device {
                    Runner::Device(DeviceKernel::new(&solver).0)
                } else {
                    Runner::Host(HostKernel::new(&solver, "plain", "-O1"))
                };
                let built = clock.elapsed().as_secs_f64();
                let run = runner.run(&solver, &problem, &lanes, None, false);
                let known = (arms.len(), orders.len());
                if probe.record(&run, n) {
                    arms = probe.lanes(LADDER).0.arms;
                }
                let attempts: u64 = run.lanes.iter().map(Lane::attempts).sum();
                let looped: u64 = run.lanes.iter().map(|lane| lane.exchanges as u64).sum();
                if choices.fixed.is_none() && looped * 200 > attempts {
                    let mut met: Vec<(usize, Vec<usize>)> = Vec::new();
                    for lane in run.lanes.iter().filter(|lane| lane.exchanges > 0) {
                        let order = lane.rows[..n].iter().map(|&row| row as usize).collect();
                        match met.iter_mut().find(|(_, other)| *other == order) {
                            Some((count, _)) => *count += 1,
                            None => met.push((1, order)),
                        }
                    }
                    met.sort_by(|a, b| b.cmp(a));
                    let room = MAX_ORDERS - orders.len();
                    let new = met.into_iter().map(|(_, order)| order);
                    orders.extend(
                        new.filter(|one| !orders.contains(one))
                            .take(room.min(3))
                            .collect::<Vec<_>>(),
                    );
                }
                let done = known == (arms.len(), orders.len());
                last = Some((problem, solver, runner, run, built));
                if done {
                    break;
                }
            }
            last.unwrap()
        };
        let summary = |run: &Run, count: usize| {
            let of = |status: i32| {
                run.lanes
                    .iter()
                    .filter(|lane| lane.status == status)
                    .count()
            };
            let attempts: u64 = run.lanes.iter().map(Lane::attempts).sum();
            json!({ "done": of(DONE), "no_path": of(NO_ARM), "small_pivot_or_singular": of(6), "other": count - of(DONE) - of(NO_ARM) - of(6),
                    "attempts_mean": attempts as f64 / count as f64, "rejected_mean": run.lanes.iter().map(|lane| lane.rejected as u64).sum::<u64>() as f64 / count as f64,
                    "looped": run.lanes.iter().map(|lane| lane.exchanges as u64).sum::<u64>() })
        };
        let errors_of = |run: &Run| {
            quantiles(
                (0..LADDER)
                    .filter(|&lane| run.lanes[lane].status == DONE)
                    .filter_map(|lane| {
                        error(lane, &|target, i| run.out[(target * n + i) * LADDER + lane])
                    })
                    .collect(),
            )
        };
        // Half decades of the tolerance: down while the error is too large, up while it is not.
        let (mut half, mut errors_at) = (13i32, std::collections::BTreeMap::new());
        while known.is_none() && (2..=22).contains(&half) && !errors_at.contains_key(&half) {
            let rtol = math::powf(10.0, -0.5 * f64::from(half));
            let (problem, _, _, run, built) = settled(rtol, &mut orders);
            let errors = errors_of(&run);
            let good = errors[1] <= bdf[1];
            errors_at.insert(half, errors[1]);
            row(
                "design_error",
                json!({ "design": name, "rtol": rtol, "errors_median_90_most": errors, "within_bdf": good, "arms": problem.arms.len(),
                        "orders": orders.len(), "build_seconds": built, "lanes": summary(&run, LADDER) }),
            );
            half += if good { -1 } else { 1 };
        }
        // Between the two half decades around `bdf`'s error, where the logarithms' line meets it.
        let rtol = if let Some(known) = &known {
            known[at_method]
        } else {
            let Some((&tight, &below)) = errors_at.iter().find(|(_, error)| **error <= bdf[1])
            else {
                row(
                    "design",
                    json!({ "design": name, "states": n, "never_as_accurate": true }),
                );
                continue;
            };
            let back = errors_at.get(&(tight - 1)).map_or(0.0, |&above| {
                math::ln(bdf[1] / below) / math::ln(above / below)
            });
            math::powf(10.0, -0.5 * (f64::from(tight) - back))
        };
        let (problem, solver, runner, reached, built) = settled(rtol, &mut orders);
        // What sorting by the work of each lane could give: its attempts, known from a first solve.
        let first = runner.run(&solver, &problem, &own, None, false);
        let mut by_work: Vec<usize> = (0..DISTINCT).collect();
        by_work.sort_by_key(|&lane| first.lanes[lane].attempts());
        for &size in sizes {
            let lanes = own.cycled(size);
            let copies = size.div_ceil(DISTINCT);
            let sorted: Vec<usize> = by_work
                .iter()
                .flat_map(|&lane| std::iter::repeat_n(lane, copies))
                .take(size)
                .collect();
            let sorted = Lanes {
                leaves: sorted
                    .iter()
                    .map(|&lane| own.leaves[lane].clone())
                    .collect(),
                states: sorted
                    .iter()
                    .map(|&lane| own.states[lane].clone())
                    .collect(),
                ..own.clone()
            };
            // Turn about: `bdf`, the preparation, the card, the card with its lanes sorted.
            let (mut rows, mut run, mut ideal) = (Vec::new(), Run::default(), Run::default());
            for _ in 0..repeats {
                let again = host();
                probe.lanes(DISTINCT);
                let prepared = *probe.prepared.lock().unwrap() * 1e3;
                let mut timed = |lanes: &Lanes, into: &mut Run| {
                    let clock = Instant::now();
                    *into = runner.run(&solver, &problem, lanes, None, false);
                    clock.elapsed().as_secs_f64() / size as f64 * 1e3
                };
                let (plain, sorted) = (timed(&lanes, &mut run), timed(&sorted, &mut ideal));
                // A lane that is not done is the engine's to solve.
                let left = run.lanes.iter().filter(|lane| lane.status != DONE).count();
                let left = left as f64 / size as f64 * again;
                rows.push(json!({ "bdf": again, "prepare": prepared, "card": plain, "card_sorted": sorted, "engine_for_lanes_left": left,
                    "ratio": again / (plain + prepared + left), "ratio_sorted": again / (sorted + prepared + left) }));
            }
            let median = |key: &str| {
                let mut all: Vec<f64> = rows.iter().map(|one| one[key].as_f64().unwrap()).collect();
                all.sort_by(f64::total_cmp);
                json!([all[all.len() / 2], all[0], all[all.len() - 1]])
            };
            let occupancy = |run: &Run| run.work as f64 / run.held.max(1) as f64;
            // The same method on this machine's threads, its source compiled for them.
            let on_host = choices.fixed.is_some().then(|| {
                let kernel =
                    HostKernel::new(&solver, &format!("{}-{at_method}", probe.name), "-O2");
                let host = Runner::Host(kernel);
                let parts: Vec<Lanes> = (0..DISTINCT / 64)
                    .map(|part| Lanes {
                        leaves: own.leaves[part * 64..][..64].to_vec(),
                        states: own.states[part * 64..][..64].to_vec(),
                        ..own.clone()
                    })
                    .collect();
                HOST_ATTEMPTS.store(i32::MAX, Ordering::Relaxed);
                let mut all: Vec<f64> = (0..repeats)
                    .map(|_| {
                        let (clock, mut solves) = (Instant::now(), 0);
                        while clock.elapsed().as_secs_f64() < host_seconds / 2.0 {
                            mantra_exec::map(Axis::Point, &parts, |part| {
                                host.run(&solver, &problem, part, None, false).work
                            });
                            solves += parts.len() * 64;
                        }
                        clock.elapsed().as_secs_f64() / solves as f64 * 1e3
                    })
                    .collect();
                HOST_ATTEMPTS.store(7, Ordering::Relaxed);
                all.sort_by(f64::total_cmp);
                [all[all.len() / 2], all[0], all[all.len() - 1]]
            });
            row(
                "design",
                json!({ "design": name, "states": n, "rtol": rtol, "errors_median_90_most": errors_of(&reached), "lanes": size, "summary": summary(&run, size),
                        "median_least_most": { "bdf": median("bdf"), "prepare": median("prepare"), "card": median("card"), "card_sorted": median("card_sorted"),
                                               "ratio": median("ratio"), "ratio_sorted": median("ratio_sorted") },
                        "same_method_on_threads_ms": on_host, "repeats": rows,
                        "occupancy": occupancy(&run), "occupancy_sorted": occupancy(&ideal), "seconds_in_launches_out": run.seconds,
                        "stack_bytes": match &runner { Runner::Device(kernel) => kernel.function.local_size_bytes().unwrap(), Runner::Host(_) => 0 },
                        "build_seconds": built, "filled": solver.filled }),
            );
        }
    }
}

/// The engine's other methods for a value on this machine's threads, each at the tolerance where its
/// 90th-percentile error is that of `bdf` as asked for.
#[allow(clippy::too_many_arguments)]
fn cpu_paths(
    probe: &Probe,
    base: f64,
    bdf_ms: f64,
    bdf: [f64; 3],
    plans: &[ExecutableModelPlan],
    error: &(dyn Fn(usize, &dyn Fn(usize, usize) -> f64) -> Option<f64> + Sync),
    quantiles: &dyn Fn(Vec<f64>) -> [f64; 3],
    row: &dyn Fn(&str, serde_json::Value),
) {
    use mantra_model::GenericOdeLinearSolver::{Dense, Sparse};
    use GenericOdeSolverMethod::{Bdf, Rodas4Jet, Tsit45Jet, Vern7Jet};
    let n = probe.rows.len();
    let default = policy(Bdf).tolerances;
    // The package as written stops at every record; its error is of the same kind as the others'.
    if let Some(written) = &probe.written {
        let mut solver = policy(Bdf);
        solver.tolerances.atol = default.atol * (base / default.rtol);
        solver.tolerances.rtol = base;
        let as_written = probe.spread_over(written, 0..plans.len());
        let found = mantra_exec::map(Axis::Point, &as_written, |plan| {
            let solve = || observation_nll_at_eta(plan, &probe.subject, &[], solver);
            let (result, watch) = watched_states(n, solve);
            result.is_ok().then_some(watch)
        });
        let steps: usize = found.iter().flatten().map(|one| one.accepted.len()).sum();
        let errors = (0..plans.len()).filter_map(|lane| {
            let found = found[lane].as_ref()?;
            error(lane, &|target, i| {
                let state = found.outputs.get(target);
                state.map_or(f64::INFINITY, |state| state.amounts[i])
            })
        });
        row(
            "bdf_as_written",
            json!({ "rtol": base, "errors_median_90_most": quantiles(errors.collect()), "outputs": found[0].as_ref().map(|one| one.outputs.len()), "steps_mean": steps as f64 / plans.len() as f64 }),
        );
    }
    for (name, method, linear) in [
        ("bdf", Bdf, Dense),
        ("bdf, sparse", Bdf, Sparse),
        ("rodas4_jet", Rodas4Jet, Dense),
        ("tsit45_jet", Tsit45Jet, Dense),
        ("vern7_jet", Vern7Jet, Dense),
    ] {
        let at = |rtol: f64| {
            let mut solver = policy(method);
            solver.linear_solver = linear;
            solver.tolerances.rtol = rtol;
            solver.tolerances.atol = default.atol * (rtol / default.rtol);
            solver
        };
        let programs = TapePrograms::new(Arc::new(mantra_kernel_jit::Cranelift));
        let timed = |rtol: f64, seconds: f64| {
            programs.run(|| {
                let solve = |plan: &ExecutableModelPlan| {
                    observation_nll_at_eta(plan, &probe.subject, &[], at(rtol)).is_ok()
                };
                mantra_exec::map(Axis::Point, &plans[..40], solve);
                let (clock, mut solves) = (Instant::now(), 0);
                while solves == 0 || clock.elapsed().as_secs_f64() < seconds {
                    mantra_exec::map(Axis::Point, plans, solve);
                    solves += plans.len();
                }
                clock.elapsed().as_secs_f64() / solves as f64 * 1e3
            })
        };
        let errors = |rtol: f64| {
            let found = mantra_exec::map(Axis::Point, plans, |plan| {
                let solve = || observation_nll_at_eta(plan, &probe.subject, &[], at(rtol));
                let (result, watch) = watched_states(n, solve);
                result.is_ok().then_some(watch)
            });
            let failed = found.iter().filter(|one| one.is_none()).count();
            let all = (0..plans.len()).filter_map(|lane| {
                let found = found[lane].as_ref()?;
                error(lane, &|target, i| found.outputs[target].amounts[i])
            });
            (quantiles(all.collect()), failed)
        };
        let first = timed(1e-6, 0.2);
        if first > 5.0 * bdf_ms {
            row(
                "cpu_path",
                json!({ "method": name, "ms_per_solve_at_1e-6": first, "over_five_times_bdf": true }),
            );
            continue;
        }
        let (mut half, mut seen) = (13i32, std::collections::BTreeMap::new());
        while method != Bdf && (4..=22).contains(&half) && !seen.contains_key(&half) {
            let (found, _) = errors(math::powf(10.0, -0.5 * f64::from(half)));
            seen.insert(half, found[1]);
            half += if found[1] <= bdf[1] { -1 } else { 1 };
        }
        let rtol = if method == Bdf {
            base
        } else {
            let Some((&tight, &below)) = seen.iter().find(|(_, error)| **error <= bdf[1]) else {
                row(
                    "cpu_path",
                    json!({ "method": name, "never_as_accurate": true }),
                );
                continue;
            };
            let back = seen.get(&(tight - 1)).map_or(0.0, |&above| {
                math::ln(bdf[1] / below) / math::ln(above / below)
            });
            math::powf(10.0, -0.5 * (f64::from(tight) - back))
        };
        let (reached, failed) = errors(rtol);
        let mut all: Vec<f64> = (0..3).map(|_| timed(rtol, 2.0)).collect();
        all.sort_by(f64::total_cmp);
        row(
            "cpu_path",
            json!({ "method": name, "rtol": rtol, "errors_median_90_most": reached, "failed": failed, "of": plans.len(), "ms_median_least_most": [all[1], all[0], all[2]] }),
        );
    }
}

/// One case at one spread: the kernel, the host's rates, and each number of lanes.
#[allow(clippy::too_many_arguments)]
fn case(
    report: &Report,
    device: bool,
    only_ladder: bool,
    folder: &std::path::Path,
    spread: f64,
    sizes: &[usize],
    rates: &[usize],
    host_seconds: f64,
    variants: &[usize],
    chosen: &[usize],
    base: Choices,
) {
    let name = folder.file_name().unwrap().to_string_lossy().into_owned();
    let row = |kind: &str, mut row: serde_json::Value| {
        row["case"] = name.as_str().into();
        row["spread"] = spread.into();
        row["row"] = kind.into();
        report.row(row);
    };
    let package = std::fs::read(folder.join("model.json")).unwrap();
    let package: serde_json::Value = serde_json::from_slice(&package).unwrap();
    let compiled = |package: &serde_json::Value| {
        let package = serde_json::to_vec(package).unwrap();
        let package = mantra_model::load_model_package(&package).unwrap().package;
        package.compile().unwrap()
    };
    let mut timeless = package.clone();
    let reads_time = without_time(&mut timeless["scientific_model"]["components"]) > 0;
    let (plan, written) = (compiled(&timeless), reads_time.then(|| compiled(&package)));
    let events = std::fs::read(folder.join("events.json")).unwrap();
    let events = mantra_data::load_event_document(&events).unwrap();
    let events = mantra_data::compile_event_document(&events.document).unwrap();
    let CompiledComponent::GenericOde(ode) = &plan.kernel else {
        panic!("no generic_ode component")
    };
    let rows: Vec<Vec<usize>> = ode
        .jacobian_pattern
        .iter()
        .map(|row| row.to_vec())
        .collect();
    let n = rows.len();
    let capture = Arc::new(Capture::default());
    let batch = OdeBatch::new(
        capture.clone(),
        &plan,
        &policy(GenericOdeSolverMethod::Tsit45Jet),
    );
    let probe = Probe {
        name: name.clone(),
        batch: batch.unwrap(),
        prepared: Mutex::default(),
        subject: events.subjects[0].clone(),
        plan,
        written,
        spread,
        rows,
        capture,
    };
    if only_ladder {
        return ladder(&probe, n, &row);
    }
    if DESIGNS.get().is_some() {
        return designs(&probe, n, device, sizes, host_seconds, &row);
    }
    let build = |problem: &OdeBatchProblem, orders: &[Vec<usize>], choices: Choices| {
        let solver = source::source(problem, &probe.rows, orders, choices).unwrap();
        let (runner, seconds) = if device {
            let (kernel, seconds) = DeviceKernel::new(&solver);
            (Runner::Device(kernel), seconds)
        } else {
            (
                Runner::Host(HostKernel::new(&solver, "plain", "-O1")),
                [0.0; 2],
            )
        };
        let [registers, block, stack] = match &runner {
            Runner::Device(kernel) => {
                let of = &kernel.function;
                [
                    of.num_regs(),
                    of.max_threads_per_block(),
                    of.local_size_bytes(),
                ]
                .map(Result::unwrap)
            }
            Runner::Host(_) => [0; 3],
        };
        row(
            "kernel",
            json!({
                "arms": problem.arms.len(), "orders": orders.len(), "reads_time": reads_time, "states": n, "colours": solver.colours,
                "pattern": probe.rows.iter().map(Vec::len).sum::<usize>(), "filled": solver.filled,
                "choices": format!("{choices:?}"), "registers": registers, "threads_per_block": block, "stack_bytes": stack,
                "text_bytes": solver.text.len(), "ptx_seconds": seconds[0], "load_seconds": seconds[1],
                "rhs_operations": solver.count.rhs, "attempt_operations": solver.count.attempt,
                "rhs_evaluations_per_attempt": solver.count.evaluations,
                "operations_and_divisions_per_attempt": solver.count.of_attempt(),
            }),
        );
        (solver, runner)
    };
    // The paths of the right-hand side these lanes take, and the row orders, from a few of them.
    let few = 256.min(sizes[0]);
    let (mut problem, lanes) = probe.lanes(few);
    let mut orders: Vec<Vec<usize>> = Vec::new();
    let (mut solver, mut runner) = build(&problem, &orders, base);
    let mut run = runner.run(&solver, &problem, &lanes, None, false);
    for _ in 0..24 {
        let known = (problem.arms.len(), orders.len());
        if probe.record(&run, n) {
            problem = probe.lanes(few).0;
        }
        let mut met: Vec<(usize, Vec<usize>)> = Vec::new();
        for lane in run.lanes.iter().filter(|lane| lane.exchanges > 0) {
            let order: Vec<usize> = lane.rows[..n].iter().map(|&row| row as usize).collect();
            match met.iter_mut().find(|(_, other)| *other == order) {
                Some((count, _)) => *count += 1,
                None => met.push((1, order)),
            }
        }
        met.sort_by(|a, b| b.cmp(a));
        let attempts: u64 = run.lanes.iter().map(Lane::attempts).sum();
        let looped: u64 = run.lanes.iter().map(|lane| lane.exchanges as u64).sum();
        row(
            "orders",
            json!({ "written": orders.len(), "met": met.len(), "most_common": met.first().map(|one| one.0),
                    "looped": looped, "attempts": attempts }),
        );
        if looped * 200 > attempts {
            let room = MAX_ORDERS - orders.len();
            orders.extend(met.into_iter().map(|(_, order)| order).take(room.min(3)));
        }
        if known == (problem.arms.len(), orders.len()) {
            break;
        }
        (solver, runner) = build(&problem, &orders, base);
        run = runner.run(&solver, &problem, &lanes, None, false);
    }

    for &size in sizes.iter() {
        let clock = Instant::now();
        let lanes = probe.lanes(size.min(DISTINCT)).1.cycled(size);
        let captured = clock.elapsed().as_secs_f64();
        let prepared = *probe.prepared.lock().unwrap();
        let memory = || match &runner {
            Runner::Device(kernel) => kernel.context.mem_get_info().unwrap().0,
            Runner::Host(_) => 0,
        };
        let free = memory();
        let mut whole = 0.0;
        let mut run = Run::default();
        // Twice where that is short: the first pays for the device's own allocations.
        for _ in 0..if device && size <= 40_960 { 2 } else { 1 } {
            let clock = Instant::now();
            run = runner.run(&solver, &problem, &lanes, None, false);
            whole = clock.elapsed().as_secs_f64();
        }
        let clock = Instant::now();
        let sorted_run = runner.run(&solver, &problem, &lanes, None, true);
        let sorted_seconds = clock.elapsed().as_secs_f64();
        let bits = |of: &Run| -> Vec<u64> { of.out.iter().map(|value| value.to_bits()).collect() };
        let alike = bits(&run) == bits(&sorted_run);
        let attempts: Vec<u64> = run.lanes.iter().map(Lane::attempts).collect();
        let total: u64 = attempts.iter().sum();
        let groups = attempts.chunks(WARP);
        let alone: u64 = groups
            .map(|group| WARP as u64 * group.iter().max().unwrap())
            .sum();
        let mut sorted = attempts.clone();
        sorted.sort_unstable();
        let ended = |status: i32| {
            run.lanes
                .iter()
                .filter(|lane| lane.status == status)
                .count()
        };
        let names = [
            "running",
            "done",
            "no_arm",
            "step_budget",
            "step_size",
            "rejections",
            "singular",
        ];
        let ends: serde_json::Map<String, serde_json::Value> = (0..7)
            .map(|at| (names[at as usize].to_string(), ended(at).into()))
            .collect();
        let local = match &runner {
            Runner::Device(kernel) => kernel.function.local_size_bytes().unwrap(),
            Runner::Host(_) => 0,
        };
        let mut compared = compare(&probe, &run, lanes.times.len(), n, size.min(1000));
        compared["lanes"] = size.min(1000).into();
        row(
            "lanes",
            json!({
                "lanes": size, "distinct": size.min(DISTINCT), "ended": ends, "compared": compared,
                "attempts": { "least": sorted[0], "median": sorted[size / 2], "most": sorted[size - 1], "total": total },
                "rejected": run.lanes.iter().map(|lane| lane.rejected as u64).sum::<u64>(),
                "exchanged": run.lanes.iter().map(|lane| lane.exchanges as u64).sum::<u64>(),
                "seconds_in_launches_out": run.seconds, "whole_seconds": whole, "launches": run.launches,
                "ms_per_solve": whole / size as f64 * 1e3,
                "us_per_attempt": run.seconds[1] / total as f64 * 1e6,
                "occupancy": run.work as f64 / run.held.max(1) as f64,
                "occupancy_without_regrouping": total as f64 / alone as f64,
                "bytes_per_lane": 8 * (problem.leaves + n + lanes.times.len() * n) + std::mem::size_of::<Lane>(),
                "stack_bytes_per_thread": local, "device_free_before": free, "device_free_after": memory(),
                "groups_mixed_general": run.groups,
                "row_orders_in_use": run.lanes.iter().map(|lane| lane.order).collect::<std::collections::BTreeSet<_>>().len(),
                "sorted_by_row_order": { "launches": sorted_run.launches, "groups_mixed_general": sorted_run.groups,
                    "occupancy": sorted_run.work as f64 / sorted_run.held.max(1) as f64, "seconds_in_launches_out": sorted_run.seconds, "whole_seconds": sorted_seconds,
                    "ms_per_solve": sorted_seconds / size as f64 * 1e3, "same_bits_every_lane": alike,
                    "us_per_attempt": sorted_run.seconds[1] / total as f64 * 1e6 },
                "capture_seconds": captured, "prepare_ms_per_solve": prepared * 1e3,
                "end_to_end_ms_per_solve": (whole / size as f64 + prepared) * 1e3,
            }),
        );
    }
    if host_seconds > 0.0 {
        let [bdf, rodas] = accuracy(&probe, n);
        row(
            "accuracy",
            json!({ "median_worst_error": { "bdf": bdf, "rodas4_jet": rodas } }),
        );
        // One method over the lanes, in passes, with the tape programs' own counts.
        let host = |kind: &str,
                    programs: &Arc<TapePrograms>,
                    method,
                    plan: &ExecutableModelPlan,
                    least: f64| {
            let plans = probe.spread_over(plan, 0..PLANS);
            let before = programs.statistics();
            let (mut failed, mut passes) = (0, Vec::new());
            while passes.iter().sum::<f64>() < least {
                let clock = Instant::now();
                let results = mantra_exec::map(Axis::Point, &plans, |plan| {
                    observation_nll_at_eta(plan, &probe.subject, &[], policy(method)).is_ok()
                });
                passes.push(clock.elapsed().as_secs_f64());
                failed += results.iter().filter(|ok| !**ok).count();
            }
            let after = programs.statistics();
            let each = |seconds: f64| seconds / PLANS as f64 * 1e3;
            row(
                kind,
                json!({
                    "method": format!("{method:?}"), "as_written": !std::ptr::eq(plan, &probe.plan), "threads": mantra_exec::current_threads(),
                    "solves": passes.len() * PLANS, "failed": failed,
                    "ms_per_solve": each(passes.iter().sum::<f64>() / passes.len() as f64),
                    "fastest_pass": each(passes.iter().copied().fold(f64::INFINITY, f64::min)),
                    "slowest_pass": each(passes.iter().copied().fold(0.0, f64::max)),
                    "programs": after.programs, "in_program": after.in_program - before.in_program,
                    "walked": after.walked - before.walked,
                }),
            );
        };
        use GenericOdeSolverMethod::{Bdf, Rodas4Jet};
        let fresh = || TapePrograms::new(Arc::new(mantra_kernel_jit::Cranelift));
        // Every thread at once on an empty cache: what they record first may fill it (`walked`).
        let cold = fresh();
        cold.run(|| host("host_cold", &cold, Bdf, &probe.plan, f64::MIN_POSITIVE));
        // The reference: each path recorded once, by one thread, before the clock starts.
        let warm = fresh();
        warm.run(|| {
            let mut arms = vec![(Bdf, &probe.plan), (Rodas4Jet, &probe.plan)];
            arms.extend(probe.written.iter().map(|plan| (Bdf, plan)));
            for (method, plan) in arms {
                for lane in probe.spread_over(plan, 0..16) {
                    let _ = observation_nll_at_eta(&lane, &probe.subject, &[], policy(method));
                }
                host("host", &warm, method, plan, host_seconds);
            }
        });
    }
    let Runner::Device(kernel) = &runner else {
        return;
    };
    row("listing", json!({ "functions": kernel.listing }));
    let peak = kernel.peak();
    row("peak", json!({ "gops": peak[0], "gdivisions": peak[1] }));
    let rate = |solver: &Solver, runner: &Runner, lanes: &Lanes| {
        // The fastest of three: a slower one met something else on the machine.
        let mut runs = [0; 3].map(|_| runner.run(solver, &problem, lanes, Some(1.0), false));
        let each = |run: &Run| run.steady.1 / run.steady.0 as f64;
        runs.sort_by(|a, b| each(a).total_cmp(&each(b)));
        let slowest = each(&runs[2]) * 1e6;
        let run = &runs[0];
        let (attempts, seconds) = run.steady;
        // The time its arithmetic would take at the rates just measured, of the time it took.
        let [operations, divisions] = solver.count.of_attempt();
        let arithmetic = (operations / peak[0] + divisions / peak[1]) / 1e9;
        json!({
            "lanes": lanes.leaves.len(), "launches": run.launches,
            "us_per_attempt": seconds / attempts as f64 * 1e6, "slowest_of_three": slowest,
            "arithmetic_share": arithmetic * attempts as f64 / seconds,
            "occupancy": run.work as f64 / run.held as f64,
        })
    };
    for &size in rates {
        let own = probe.lanes(size.min(DISTINCT)).1;
        let mut spreading = rate(&solver, &runner, &own.cycled(size));
        spreading["one_parameter_set"] = false.into();
        row("rate", spreading);
        let mut alike = rate(&solver, &runner, &own.repeated(size));
        alike["one_parameter_set"] = true.into();
        row("rate", alike);
    }
    if variants.is_empty() {
        return;
    }
    let most = variants.iter().copied().fold(1000, usize::max);
    let own = probe.lanes(most.min(DISTINCT)).1;
    let spreading = own.cycled(1000);
    let ways = ways().into_iter().enumerate();
    for (_, (name, choices)) in ways.filter(|(at, _)| chosen.is_empty() || chosen.contains(at)) {
        let way = std::panic::AssertUnwindSafe(|| build(&problem, &orders, choices));
        let Ok((solver, runner)) = std::panic::catch_unwind(way) else {
            row("variant", json!({ "variant": name, "did_not_build": true }));
            continue;
        };
        let mut compared = serde_json::Value::Null;
        if choices.hollow.is_none() {
            let run = runner.run(&solver, &problem, &spreading, None, false);
            compared = compare(&probe, &run, spreading.times.len(), n, 1000);
        }
        for &size in variants {
            let mut found = rate(&solver, &runner, &own.cycled(size));
            found["variant"] = name.into();
            found["compared"] = compared.clone();
            row("variant", found);
        }
    }
}

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let at = |index: usize, default: &str| {
        arguments
            .get(index)
            .map_or(default.to_string(), String::clone)
    };
    let device = match at(0, "").as_str() {
        "cuda" => true,
        "designs" | "designs-host" => {
            DESIGNS.set(()).unwrap();
            at(0, "") == "designs"
        }
        "host" | "ladder" => false,
        "fetch" => return fetch(&at(1, "")),
        _ => {
            eprintln!("stiff_probe cuda|host|ladder|designs|designs-host|fetch INPUTS OUT.json [LIMIT_SECONDS [SPREAD [WHOLE [RATES [HOST_SECONDS [VARIANTS [WAYS [BASE [RTOL]]]]]]]]]");
            std::process::exit(2);
        }
    };
    let limit: u64 = at(3, "900").parse().unwrap();
    let spread: f64 = at(4, "0.3").parse().unwrap();
    let numbers = |text: String| -> Vec<usize> {
        let given = text.split(',').filter(|one| !one.is_empty());
        given.map(|one| one.parse().unwrap()).collect()
    };
    let sizes = numbers(at(5, "1024,10240,40960"));
    let rates = numbers(at(6, "1024,4096,10240,40960,163840,655360"));
    let host_seconds: f64 = at(7, "4").parse().unwrap();
    let variants = numbers(at(8, "40960"));
    let chosen = numbers(at(9, ""));
    let base = ways()[at(10, "0").parse::<usize>().unwrap()].1;
    if let Ok(rtol) = at(11, "").parse() {
        DEVICE_RTOL.set(rtol).unwrap();
    }
    let report = Arc::new(Report {
        path: at(2, "").into(),
        rows: Mutex::default(),
    });
    let started = Instant::now();
    let watched = report.clone();
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_secs(limit));
        watched.row(json!({ "row": "stopped", "limit_seconds": limit }));
        std::process::exit(3);
    });
    let machine = if device {
        let context = CudaContext::new(0).unwrap();
        json!({ "device": context.name().unwrap(), "device_bytes": context.mem_get_info().unwrap().1 })
    } else {
        json!({ "device": "gcc" })
    };
    report.row(
        json!({ "row": "machine", "device": machine, "threads": mantra_exec::current_threads() }),
    );
    let mut folders: Vec<_> = std::fs::read_dir(at(1, ""))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.join("model.json").is_file())
        .collect();
    folders.sort();
    for folder in &folders {
        case(
            &report,
            device,
            at(0, "") == "ladder",
            folder,
            spread,
            &sizes,
            &rates,
            host_seconds,
            &variants,
            &chosen,
            base,
        );
    }
    report.row(json!({ "row": "finished", "seconds": started.elapsed().as_secs_f64() }));
}

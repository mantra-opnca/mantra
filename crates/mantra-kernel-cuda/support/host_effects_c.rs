//! The contracted adjoint over the random effects compiled as C by this machine's compiler (issue
//! #480): the device's source and launches, on a machine without a device.

use std::ffi::{c_char, c_int, c_void, CString};
use std::sync::atomic::{AtomicUsize, Ordering};

use mantra_engine::contracted_adjoint::batch::effects::{EffectsLanes, EffectsScore, EffectsSwept};
use mantra_engine::contracted_adjoint::batch::SweepProblem;
use mantra_kernel_cuda::effects::{source, sweep, Batch, Launcher, Phases, CALL, PARAMETERS};
use mantra_kernel_cuda::gradient_lanes::{Back, Packed, SweepState};
use mantra_kernel_cuda::ode_lanes::{LaneState, Op};

extern "C" {
    fn dlopen(path: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(library: *mut c_void, name: *const c_char) -> *mut c_void;
}

type Run = unsafe extern "C" fn(
    *const Op,
    *const Back,
    *const i32,
    *const f64,
    *const i32,
    *const i32,
    *mut LaneState,
    *mut SweepState,
    *mut i32,
    *mut f64,
    *const i32,
    *const i32,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
);

fn compiled(text: &str) -> Run {
    static KERNELS: AtomicUsize = AtomicUsize::new(0);
    let count = KERNELS.fetch_add(1, Ordering::Relaxed);
    let stem = std::env::temp_dir().join(format!(
        "mantra-host-effects-{}-{count}",
        std::process::id()
    ));
    let (file, library) = (stem.with_extension("c"), stem.with_extension("so"));
    std::fs::write(&file, text).unwrap();
    let status = std::process::Command::new("cc")
        .args([
            "-std=c99",
            "-O1",
            "-ffp-contract=off",
            "-w",
            "-shared",
            "-fPIC",
            "-o",
        ])
        .args([&library, &file])
        .arg("-lm")
        .status()
        .unwrap();
    assert!(status.success(), "{} did not compile", file.display());
    let path = CString::new(library.to_str().unwrap()).unwrap();
    // SAFETY: loads the library just built and looks up the one function it exports.
    let run = unsafe { dlsym(dlopen(path.as_ptr(), 2), c"run".as_ptr()) };
    assert!(!run.is_null());
    let _ = (std::fs::remove_file(&file), std::fs::remove_file(&library));
    // SAFETY: the address is `run`'s, whose parameters `Run` lists.
    unsafe { std::mem::transmute::<*mut c_void, Run>(run) }
}

struct OnHost {
    run: Run,
    pool: Vec<f64>,
    parts: Vec<i32>,
    steps: Vec<i32>,
    capacity: usize,
}

impl Launcher for OnHost {
    fn load(&mut self, batch: &Batch) -> Result<(), String> {
        let lanes = batch.packed.lanes;
        // A number read before it is written shows.
        self.pool = vec![f64::NAN; batch.width() * lanes];
        self.parts = batch.parts();
        self.steps = vec![0; batch.steps * lanes];
        self.capacity = batch.capacity;
        Ok(())
    }

    fn write(&mut self, from: usize, numbers: &[f64]) -> Result<(), String> {
        self.pool[from..from + numbers.len()].copy_from_slice(numbers);
        Ok(())
    }

    fn read(&mut self, range: std::ops::Range<usize>) -> Result<Vec<f64>, String> {
        Ok(self.pool[range].to_vec())
    }

    fn run(&mut self, packed: &mut Packed, back: bool) -> Result<usize, String> {
        let active: Vec<i32> = (0..packed.lanes as i32).collect();
        let mut launches = 0;
        while packed.states.iter().any(LaneState::is_running) {
            let running: Vec<i32> = active
                .iter()
                .copied()
                .filter(|&lane| packed.states[lane as usize].is_running())
                .collect();
            // SAFETY: the arrays have the sizes the source indexes. A few steps a launch, so that
            // lanes stop and go on in the middle of a run.
            unsafe {
                (self.run)(
                    packed.ops.as_ptr(),
                    packed.backs.as_ptr(),
                    packed.ranges.as_ptr(),
                    packed.times.as_ptr(),
                    packed.reads.as_ptr(),
                    packed.schedule.as_ptr(),
                    packed.states.as_mut_ptr(),
                    packed.sweeps.as_mut_ptr(),
                    self.steps.as_mut_ptr(),
                    self.pool.as_mut_ptr(),
                    self.parts.as_ptr(),
                    running.as_ptr(),
                    running.len() as c_int,
                    packed.lanes as c_int,
                    self.capacity as c_int,
                    c_int::from(back),
                    if back { 5 } else { 7 },
                );
            }
            launches += 1;
        }
        Ok(launches)
    }
}

/// Every lane's two halves by the compiled source, the host's scoring between them.
pub fn sweep_on_host(
    problem: &SweepProblem,
    lanes: &EffectsLanes,
    score: &EffectsScore<'_>,
    keep_stages: bool,
    phases: &mut Phases,
) -> Result<Vec<Result<EffectsSwept, String>>, String> {
    let (mut text, room) =
        source(problem, lanes.effects, keep_stages).map_err(|why| why.to_string())?;
    text.push_str(&format!(
        "void run({PARAMETERS}) {{ for (int at = 0; at < count; at++) {CALL}; }}\n"
    ));
    let mut launcher = OnHost {
        run: compiled(&text),
        pool: Vec::new(),
        parts: Vec::new(),
        steps: Vec::new(),
        capacity: 0,
    };
    // Little room, so that lanes outgrow it.
    let mut capacity = 32;
    sweep(
        &mut launcher,
        problem,
        room,
        lanes,
        score,
        &mut capacity,
        keep_stages,
        1 << 26,
        phases,
    )
}

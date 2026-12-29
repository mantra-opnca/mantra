//! The contracted adjoint's prototype compiled as C by this machine's compiler, against the engine's
//! own pass to the bit (issue #480): friberg, whose start is declared, on both explicit pairs, with
//! its stages kept and walked again.
#![cfg(unix)]

#[path = "../support/effects_items.rs"]
mod effects_items;
#[path = "../../support/wide_network.rs"]
mod wide;

use std::ffi::{c_char, c_int, c_void, CString};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use effects_items::{bits, directions, solver, Items};
use mantra_engine::contracted_adjoint::batch::effects::{
    EffectsAdjoint, EffectsBackend, EffectsLanes, EffectsScore, EffectsSwept,
};
use mantra_engine::contracted_adjoint::batch::SweepProblem;
use mantra_kernel_cuda::effects::{source, sweep, Batch, Launcher, Phases, CALL, PARAMETERS};
use mantra_kernel_cuda::gradient_lanes::{Back, Packed, SweepState};
use mantra_kernel_cuda::ode_lanes::{LaneState, Op};
use mantra_model::GenericOdeSolverMethod;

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

struct Host {
    keep_stages: bool,
    phases: Mutex<Phases>,
}

impl EffectsBackend for Host {
    fn sweep(
        &self,
        problem: &SweepProblem,
        lanes: &EffectsLanes,
        score: &EffectsScore<'_>,
    ) -> Result<Vec<Result<EffectsSwept, String>>, String> {
        let (mut text, room) =
            source(problem, lanes.effects, self.keep_stages).map_err(|why| why.to_string())?;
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
            self.keep_stages,
            1 << 26,
            &mut self.phases.lock().unwrap(),
        )
    }
}

/// Holds every item of `items` to the engine's pass, on both steppers, stages kept and not.
fn holds_the_bits(items: &Items, outgrows: bool) {
    let items_of = items.items();
    for method in [
        GenericOdeSolverMethod::Tsit45Jet,
        GenericOdeSolverMethod::Vern7Jet,
    ] {
        let adjoint = EffectsAdjoint::new(&items.plan, solver(method)).unwrap();
        let expected: Vec<_> = (0..items_of.len())
            .map(|at| adjoint.by_engine(items_of[at], at, &directions))
            .collect();
        for keep_stages in [false, true] {
            let host = Host {
                keep_stages,
                phases: Mutex::default(),
            };
            let (found, report) = adjoint.evaluate(&host, &items_of, &directions);
            let phases = host.phases.lock().unwrap().clone();
            println!("{method:?} {keep_stages}: {report:?} {phases:?}");
            assert_eq!(report.solved, items_of.len(), "{report:?}");
            assert!(
                !outgrows || phases.capacity > 32,
                "no lane outgrew its room"
            );
            for (at, (found, expected)) in found.iter().zip(&expected).enumerate() {
                let (found, expected) = (bits(found).unwrap(), bits(expected).unwrap());
                assert!(expected.iter().any(|&bits| f64::from_bits(bits) != 0.0));
                let unlike = found.iter().zip(&expected).filter(|(a, b)| a != b).count();
                assert_eq!(
                    unlike,
                    0,
                    "{method:?} {keep_stages} item {at}: {unlike} of {}",
                    expected.len()
                );
            }
        }
    }
}

#[test]
fn two_effects_give_the_contracted_pass_to_the_bit() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let of = |file: &str| {
        root.join("examples/models/friberg-myelosuppression")
            .join(file)
    };
    holds_the_bits(
        &Items::read(&of("model.json"), &of("events.json"), 12),
        true,
    );
}

/// The hybrid neural ODE at widths on either side of two, one of them past the widths the engine
/// compiles a copy of the pass for.
#[test]
fn other_widths_give_the_contracted_pass_to_the_bit() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
    let model = std::fs::read(root.join("neural_hybrid_ode.model.json")).unwrap();
    let model: serde_json::Value = serde_json::from_slice(&model).unwrap();
    for effects in [1, 3, 6, 9] {
        let model = serde_json::to_vec(&wide::widened(model.clone(), effects)).unwrap();
        let events = root.join("neural_hybrid_ode.events.json");
        println!("{effects} effects");
        holds_the_bits(&Items::of(&model, &events, 5), false);
    }
}

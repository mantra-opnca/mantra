//! The generated ODE solver compiled as C by this machine's compiler: a back end whose control flow
//! and arithmetic are the device's source, on a machine without a device.

use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void, CString};
use std::sync::Mutex;

use mantra_engine::ode_batch::records::{LaneScore, OdeRecords, OdeScoring};
use mantra_engine::ode_batch::{
    LaneStates, OdeBatchBackend, OdeBatchOrder, OdeBatchProblem, OdeLanes,
};
use mantra_kernel_cuda::ode_lanes::{
    pack, pack_records, unpack, unpack_scores, LaneState, Op, Read,
};

#[path = "host_effects_c.rs"]
mod host_effects_c;

extern "C" {
    fn dlopen(path: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(library: *mut c_void, name: *const c_char) -> *mut c_void;
}

type Run = unsafe extern "C" fn(
    *mut LaneState,
    *const Op,
    *const i32,
    *const f64,
    *const i32,
    *mut f64,
    *mut f64,
    *mut f64,
    i32,
    i32,
);

type Score = unsafe extern "C" fn(
    *mut LaneState,
    *const Op,
    *const i32,
    *const f64,
    *const i32,
    *mut f64,
    *mut f64,
    *const Read,
    *const i32,
    *const i32,
    *const f64,
    *const f64,
    *mut f64,
    *mut i32,
    i32,
    i32,
);

/// The address of the function `run` that this machine's C compiler makes of `source`; `name`
/// keeps its files apart from another test's.
pub fn compiled(source: &str, name: &str) -> usize {
    // A library is loaded once a path, so two tests of one name must not share a file.
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let own = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let process = std::process::id();
    let stem = std::env::temp_dir().join(format!("mantra-host-{name}-{process}-{own}"));
    let (text, library) = (stem.with_extension("c"), stem.with_extension("so"));
    std::fs::write(&text, source).unwrap();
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
        .arg(&library)
        .arg(&text)
        .arg("-lm")
        .status()
        .unwrap();
    assert!(status.success(), "{} did not compile", text.display());
    let path = CString::new(library.to_str().unwrap()).unwrap();
    // SAFETY: loads the library just built and looks up the one function it exports.
    let run = unsafe { dlsym(dlopen(path.as_ptr(), 2), c"run".as_ptr()) };
    assert!(!run.is_null());
    let _ = (std::fs::remove_file(&text), std::fs::remove_file(&library));
    run as usize
}

/// The solver as a shared library per problem.
#[derive(Default)]
pub struct HostCompiler {
    pub kernels: Mutex<HashMap<String, usize>>,
    /// Keeps the files of one test apart from another's.
    pub name: &'static str,
    /// Of every call to solve, its order and its lanes.
    pub solves: Mutex<Vec<(OdeBatchOrder, usize)>>,
    /// The lanes of every call to score.
    pub scores: Mutex<Vec<usize>>,
}

impl HostCompiler {
    fn kernel(&self, problem: &OdeBatchProblem) -> Result<Run, String> {
        let mut source = mantra_kernel_cuda::ode::source(problem).map_err(|why| why.to_string())?;
        source.push_str(
            "void run(LaneState *states, const Op *ops, const int *ranges, const double *times, \
             const int *schedule, double *leaf, double *saved, double *out, int lanes, int attempts) {\n\
             for (int lane = 0; lane < lanes; lane++) solve_lane(lane, states, ops, ranges, times, \
             schedule, leaf, saved, out, lanes, attempts);\n}\n",
        );
        let address = self.address(source);
        // SAFETY: the address is `run`'s, whose parameters `Run` lists.
        Ok(unsafe { std::mem::transmute::<usize, Run>(address) })
    }

    fn address(&self, source: String) -> usize {
        let mut kernels = self.kernels.lock().unwrap();
        let count = kernels.len();
        *kernels
            .entry(source)
            .or_insert_with_key(|source| compiled(source, &format!("ode-{}-{count}", self.name)))
    }
}

impl OdeBatchBackend for HostCompiler {
    fn name(&self) -> String {
        "host C".into()
    }

    fn sweep_effects(
        &self,
        problem: &mantra_engine::contracted_adjoint::batch::SweepProblem,
        lanes: &mantra_engine::contracted_adjoint::batch::effects::EffectsLanes,
        score: &mantra_engine::contracted_adjoint::batch::effects::EffectsScore<'_>,
    ) -> Result<
        Vec<Result<mantra_engine::contracted_adjoint::batch::effects::EffectsSwept, String>>,
        String,
    > {
        let mut phases = mantra_kernel_cuda::effects::Phases::default();
        host_effects_c::sweep_on_host(problem, lanes, score, false, &mut phases)
    }

    fn solve(
        &self,
        problem: &OdeBatchProblem,
        lanes: &OdeLanes,
    ) -> Result<Vec<LaneStates>, String> {
        let run = self.kernel(problem)?;
        let asked = (problem.order, lanes.schedule.len());
        self.solves.lock().unwrap().push(asked);
        let range = 0..lanes.schedule.len();
        let mut packed = pack(problem, lanes, range.clone());
        let mut out = vec![0.0; packed.out];
        // A few attempts a launch, so that lanes stop and go on in the middle of a solve.
        while packed.states.iter().any(LaneState::is_running) {
            // SAFETY: the arrays are `pack`'s, of the sizes the source indexes.
            unsafe {
                run(
                    packed.states.as_mut_ptr(),
                    packed.ops.as_ptr(),
                    packed.ranges.as_ptr(),
                    packed.times.as_ptr(),
                    packed.schedule.as_ptr(),
                    packed.leaves.as_mut_ptr(),
                    packed.saved.as_mut_ptr(),
                    out.as_mut_ptr(),
                    packed.lanes as i32,
                    5,
                )
            }
        }
        Ok(unpack(
            problem,
            lanes,
            range,
            &packed.states,
            &packed.saved,
            &out,
        ))
    }

    fn score(
        &self,
        problem: &OdeBatchProblem,
        scoring: &OdeScoring,
        lanes: &OdeLanes,
        records: &OdeRecords,
    ) -> Result<Vec<LaneScore>, String> {
        let mut source = mantra_kernel_cuda::ode::score_source(problem, scoring)
            .map_err(|why| why.to_string())?;
        source.push_str(
            "void run(LaneState *states, const Op *ops, const int *ranges, const double *times, \
             const int *schedule, double *leaf, double *saved, const Read *reads, \
             const int *read_ranges, const int *table, const double *read_leaf, \
             const double *scales, double *sums, int *next, int lanes, int attempts) {\n\
             for (int lane = 0; lane < lanes; lane++) score_lane(lane, states, ops, ranges, times, \
             schedule, leaf, saved, reads, read_ranges, table, read_leaf, scales, sums, next, \
             lanes, attempts);\n}\n",
        );
        // SAFETY: the address is `run`'s, whose parameters `Score` lists.
        let run = unsafe { std::mem::transmute::<usize, Score>(self.address(source)) };
        let range = 0..lanes.schedule.len();
        self.scores.lock().unwrap().push(lanes.schedule.len());
        let mut packed = pack(problem, lanes, range.clone());
        let mut of = pack_records(scoring, records, range);
        while packed.states.iter().any(LaneState::is_running) {
            // SAFETY: the arrays are `pack`'s and `pack_records`', of the sizes the source indexes.
            unsafe {
                run(
                    packed.states.as_mut_ptr(),
                    packed.ops.as_ptr(),
                    packed.ranges.as_ptr(),
                    packed.times.as_ptr(),
                    packed.schedule.as_ptr(),
                    packed.leaves.as_mut_ptr(),
                    packed.saved.as_mut_ptr(),
                    of.reads.as_ptr(),
                    of.ranges.as_ptr(),
                    of.table.as_ptr(),
                    of.leaves.as_ptr(),
                    of.scales.as_ptr(),
                    of.sums.as_mut_ptr(),
                    of.next.as_mut_ptr(),
                    packed.lanes as i32,
                    5,
                )
            }
        }
        Ok(unpack_scores(
            problem,
            &of,
            &packed.states,
            &packed.saved,
            &of.sums,
            &of.next,
        ))
    }
}

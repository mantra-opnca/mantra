//! The generated ODE solver compiled as C by this machine's compiler: a back end whose control flow
//! and arithmetic are the device's source, on a machine without a device.

use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void, CString};
use std::sync::Mutex;

use mantra_engine::ode_batch::{LaneStates, OdeBatchBackend, OdeBatchProblem, OdeLanes};
use mantra_kernel_cuda::ode_lanes::{pack, unpack, LaneState, Op};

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
    *const f64,
    *mut f64,
    *mut f64,
    i32,
    i32,
);

/// The solver as a shared library per problem.
#[derive(Default)]
pub struct HostCompiler {
    pub kernels: Mutex<HashMap<String, usize>>,
    /// Keeps the files of one test apart from another's.
    pub name: &'static str,
}

impl HostCompiler {
    fn kernel(&self, problem: &OdeBatchProblem) -> Result<Run, String> {
        let mut source = mantra_kernel_cuda::ode::source(problem).map_err(|why| why.to_string())?;
        source.push_str(
            "void run(LaneState *states, const Op *ops, const int *ranges, const double *times, \
             const int *schedule, const double *leaf, double *saved, double *out, int lanes, int attempts) {\n\
             for (int lane = 0; lane < lanes; lane++) solve_lane(lane, states, ops, ranges, times, \
             schedule, leaf, saved, out, lanes, attempts);\n}\n",
        );
        let mut kernels = self.kernels.lock().unwrap();
        let count = kernels.len();
        let address = *kernels.entry(source).or_insert_with_key(|source| {
            let stem = std::env::temp_dir().join(format!(
                "mantra-host-ode-{}-{}-{count}",
                self.name,
                std::process::id()
            ));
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
        });
        // SAFETY: the address is `run`'s, whose parameters `Run` lists.
        Ok(unsafe { std::mem::transmute::<usize, Run>(address) })
    }
}

impl OdeBatchBackend for HostCompiler {
    fn name(&self) -> String {
        "host C".into()
    }

    fn solve(
        &self,
        problem: &OdeBatchProblem,
        lanes: &OdeLanes,
    ) -> Result<Vec<LaneStates>, String> {
        let run = self.kernel(problem)?;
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
                    packed.leaves.as_ptr(),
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
}

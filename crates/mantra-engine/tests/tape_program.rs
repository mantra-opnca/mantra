//! `generic_ode` solves whose tape runs as its recorded program (issue #425), interpreted,
//! against the same solves walking the tape: on every `generic_ode` package of the repository,
//! bit for bit and error for error.

#[path = "../../support/tape_program_sweep.rs"]
mod tape_program_sweep;

use std::sync::{Arc, Condvar, Mutex};

use mantra_data::{compile_event_document, load_event_document, SubjectEvents};
use mantra_engine::kernel_program::compiled::{Interpreter, ProgramBackend, RunnableProgram};
use mantra_engine::kernel_program::tape_program::{TapePrograms, MAX_VARIANTS};
use mantra_model::lanes::recorded::ScalarProgram;
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};

#[test]
fn a_solve_through_recorded_tape_programs_is_the_solve_through_the_tape_walk() {
    tape_program_sweep::sweep(Arc::new(Interpreter));
}

#[test]
fn a_right_hand_side_that_reads_no_state_runs_its_program_at_its_own_width() {
    tape_program_sweep::package(
        Arc::new(Interpreter),
        tape_program_sweep::STATELESS_MODEL,
        tape_program_sweep::STATELESS_EVENTS,
    );
}

#[test]
fn an_explicit_solve_through_programs_over_entries_is_the_solve_through_the_tape_walk() {
    tape_program_sweep::sweep_explicit(Arc::new(Interpreter));
}

/// `E` starts at zero and leaves by a power of itself, and a power at a zero base is a case of its
/// own: every solve starts on one branch of the tape and goes on on another.
const TWO_BRANCH_MODEL: &str = r#"{
  "schema_version": "mantra.model-package/v1alpha5",
  "scientific_model": {
    "id": "two-branch-right-hand-side",
    "parameters": [
      {"id": "K", "value": 0.7, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
      {"id": "KE", "value": 0.2, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
      {"id": "SIGMA_ADD", "value": 0.3, "unit": {"symbol": "mg"}, "domain": "nonnegative", "role": "residual"}
    ],
    "random_effects": [{"id": "IIV", "effects": ["ETA"], "covariance": [[0.04]]}],
    "individual_parameters": [
      {"id": "K_i", "unit": {"symbol": "1/h"},
       "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "K"},
         {"op": "exp", "arg": {"op": "random_effect", "id": "ETA"}}]}}
    ],
    "components": [
      {"kind": "generic_ode", "id": "CHAIN", "compartments": ["A", "E"],
       "derivatives": [
         {"op": "negate", "arg": {"op": "multiply", "args": [{"op": "individual", "id": "K_i"}, {"op": "state", "id": "A"}]}},
         {"op": "subtract",
          "left": {"op": "multiply", "args": [{"op": "individual", "id": "K_i"}, {"op": "state", "id": "A"}]},
          "right": {"op": "multiply", "args": [{"op": "fixed", "id": "KE"},
            {"op": "pow", "base": {"op": "state", "id": "E"}, "exponent": {"op": "constant", "value": 2.5}}]}}
       ],
       "dosing": {"mode": "routes", "iv": {"compartment": "A"}}}
    ],
    "endpoints": [
      {"id": "DV", "component": "CHAIN", "prediction": {"compartment": {"id": "E"}},
       "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}
    ]
  },
  "data_bindings": [],
  "capability_requirements": [],
  "extensions": {}
}"#;

const TWO_BRANCH_EVENTS: &str = r#"{
  "schema_version": "mantra.events/v1alpha5",
  "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
  "records": [
    {"subject": "s0", "time": 0.0, "order": 0, "source_row": 0, "kind": "dose", "amount": 4.0, "administration": "iv"},
    {"subject": "s0", "time": 1.0, "order": 0, "source_row": 1, "kind": "observation", "value": 1.5},
    {"subject": "s0", "time": 3.0, "order": 0, "source_row": 2, "kind": "observation", "value": 1.4},
    {"subject": "s0", "time": 8.0, "order": 0, "source_row": 3, "kind": "observation", "value": 0.9}
  ]
}"#;

/// Compiles as the interpreter does, but holds the first compilation until each of `threads`
/// threads is either compiling too or done with its solve: every thread that would record beside
/// another one does, whatever the scheduler does. It keeps what it compiled.
struct Overlap {
    threads: usize,
    /// How many threads are compiling or done, and whether that has once been all of them.
    met: Mutex<(usize, bool)>,
    all: Condvar,
    compiled: Mutex<Vec<ScalarProgram>>,
}

impl Overlap {
    fn new(threads: usize) -> Arc<Self> {
        Arc::new(Self {
            threads,
            met: Mutex::new((0, false)),
            all: Condvar::new(),
            compiled: Mutex::default(),
        })
    }

    fn arrive(&self) {
        let mut met = self.met.lock().unwrap();
        met.0 += 1;
        met.1 |= met.0 >= self.threads;
        if met.1 {
            self.all.notify_all();
        }
    }
}

impl ProgramBackend for Overlap {
    fn name(&self) -> &'static str {
        "overlap"
    }

    fn compile(&self, program: &ScalarProgram) -> Result<Box<dyn RunnableProgram>, String> {
        self.arrive();
        let met = self.met.lock().unwrap();
        drop(self.all.wait_while(met, |met| !met.1).unwrap());
        self.compiled.lock().unwrap().push(program.clone());
        Interpreter.compile(program)
    }
}

/// Counts a thread as done with its solve, on unwind too: a failure must not leave the others
/// waiting.
struct Done<'a>(&'a Overlap);

impl Drop for Done<'_> {
    fn drop(&mut self) {
        self.0.arrive();
    }
}

/// One solve of the two-branch model at `eta`, every number in its shortest exact text.
type Solve = fn(&ExecutableModelPlan, &SubjectEvents, f64) -> String;

/// Threads that start together on an empty set of programs make each branch once. Copies of the
/// first branch used to fill every place, and the second was then walked for the rest of the
/// process (a bdf solve of a stiff system took up to 17 times as long).
#[test]
fn threads_that_start_together_record_each_branch_of_a_tape_once() {
    let plan = load_model_package(TWO_BRANCH_MODEL.as_bytes())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let document = load_event_document(TWO_BRANCH_EVENTS.as_bytes()).unwrap();
    let subject = compile_event_document(&document.document)
        .unwrap()
        .subjects
        .swap_remove(0);
    let threads = MAX_VARIANTS + 4;
    let etas: Vec<f64> = (0..threads).map(|k| 0.02 * k as f64).collect();
    let solves: [(&str, Solve); 3] = [
        ("value", |plan, subject, eta| {
            let solver = RuntimePolicy::default().generic_ode_solver;
            format!(
                "{:?}",
                mantra_engine::observation_nll_at_eta(plan, subject, &[eta], solver).unwrap()
            )
        }),
        ("first order", |plan, subject, eta| {
            let solver = RuntimePolicy::default().generic_ode_solver;
            format!(
                "{:?}",
                mantra_engine::observation_nll_joint_gradient(plan, subject, &[eta], solver)
                    .unwrap()
            )
        }),
        ("second order", |plan, subject, eta| {
            let solver = RuntimePolicy::default().generic_ode_solver;
            format!(
                "{:?}",
                mantra_engine::simulate_subject_with_second_order_sensitivities(
                    plan,
                    subject,
                    &[eta],
                    solver,
                )
                .unwrap()
            )
        }),
    ];
    for (name, solve) in solves {
        let walked: Vec<String> = etas
            .iter()
            .map(|eta| solve(&plan, &subject, *eta))
            .collect();

        // How many branches these solves have, from one thread, which meets them in turn.
        let alone = Overlap::new(1);
        let programs = TapePrograms::new(alone.clone());
        for (eta, walked) in etas.iter().zip(&walked) {
            assert_eq!(
                &programs.run(|| solve(&plan, &subject, *eta)),
                walked,
                "{name}"
            );
        }
        let branches = programs.statistics().programs;
        assert!(branches >= 2, "{name}: {branches} branches");
        assert_eq!(programs.statistics().walked, 0, "{name}");

        let overlap = Overlap::new(threads);
        let programs = TapePrograms::new(overlap.clone());
        // Threads of the test's own: a pool may give one worker two solves, and the second would
        // wait for the first.
        std::thread::scope(|scope| {
            let running: Vec<_> = etas
                .iter()
                .map(|eta| {
                    let (plan, subject, programs, overlap) = (&plan, &subject, &programs, &overlap);
                    scope.spawn(move || {
                        let _done = Done(overlap);
                        programs.run(|| solve(plan, subject, *eta))
                    })
                })
                .collect();
            for (thread, walked) in running.into_iter().zip(&walked) {
                assert_eq!(&thread.join().unwrap(), walked, "{name}");
            }
        });
        let compiled = overlap.compiled.lock().unwrap();
        for (at, program) in compiled.iter().enumerate() {
            assert!(
                !compiled[..at].contains(program),
                "{name}: program {at} of {} is a copy",
                compiled.len()
            );
        }
        drop(compiled);
        assert_eq!(programs.statistics().programs, branches, "{name}");

        // Every branch has its program, so no later solve is walked anywhere.
        let before = programs.statistics();
        for workers in [Some(1), Some(3), None] {
            let later = programs.run(|| {
                mantra_exec::scope(workers, || {
                    mantra_exec::map(mantra_exec::Axis::Subject, &etas, |eta| {
                        solve(&plan, &subject, *eta)
                    })
                })
                .unwrap()
            });
            assert_eq!(later, walked, "{name} on {workers:?} workers");
        }
        let after = programs.statistics();
        assert_eq!(after.walked, before.walked, "{name}");
        assert_eq!(after.programs, branches, "{name}");
        assert!(after.in_program > before.in_program, "{name}");
    }
}

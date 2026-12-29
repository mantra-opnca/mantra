//! The contracted adjoint's prototype compiled as C by this machine's compiler, against the engine's
//! own pass to the bit (issue #480): friberg, whose start is declared, on both explicit pairs, with
//! its stages kept and walked again.
#![cfg(unix)]

#[path = "../support/effects_items.rs"]
mod effects_items;
#[path = "../support/host_effects_c.rs"]
mod host_effects_c;
#[path = "../../support/widened_network.rs"]
mod wide;

use std::path::Path;
use std::sync::Mutex;

use effects_items::{bits, directions, solver, Items};
use mantra_engine::contracted_adjoint::batch::effects::{
    EffectsAdjoint, EffectsBackend, EffectsLanes, EffectsScore, EffectsSwept,
};
use mantra_engine::contracted_adjoint::batch::SweepProblem;
use mantra_kernel_cuda::effects::Phases;
use mantra_model::GenericOdeSolverMethod;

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
        let mut phases = self.phases.lock().unwrap();
        host_effects_c::sweep_on_host(problem, lanes, score, self.keep_stages, &mut phases)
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

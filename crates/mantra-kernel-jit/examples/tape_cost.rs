//! Issue #425: one call of a `generic_ode` tape, walked by the engine's interpreter on the fixed
//! first-order carrier against the same tape recorded and compiled, on every `generic_ode`
//! package of the repository. Every compiled result is asserted to be the walk's, bit for bit,
//! before anything is timed. Writes JSON to standard output.
//!
//! `tape_cost ROOT [--calls N]`

use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::time::Instant;

use mantra_kernel_jit::CompiledProgram;
use mantra_model::lanes::recorded::ScalarScratch;
use mantra_model::{
    load_model_package, DualNumber, ExecutableModelPlan, FirstOrderFixed, ForwardValue,
};

fn packages(root: &Path) -> Vec<PathBuf> {
    let mut directories: Vec<_> = std::fs::read_dir(root.join("validation"))
        .unwrap()
        .map(|entry| entry.unwrap().path().join("fixtures"))
        .chain(std::iter::once(root.join("fixtures")))
        .filter(|directory| directory.is_dir())
        .collect();
    directories.sort();
    let mut paths = Vec::new();
    for directory in directories {
        let mut found: Vec<_> = std::fs::read_dir(directory)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.to_string_lossy().ends_with(".model.json"))
            .collect();
        found.sort();
        paths.extend(found);
    }
    paths
}

/// Leaf entries: positive values and derivatives of either sign.
fn leaves(count: usize, width: usize, salt: u64) -> Vec<f64> {
    (0..count * (width + 1))
        .map(|index| {
            let mut state = (index as u64 + 1)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(salt.wrapping_mul(0xD1B5_4A32_D192_ED03));
            state ^= state >> 31;
            state = state.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            state ^= state >> 29;
            let unit = (state >> 11) as f64 / (1u64 << 53) as f64;
            if index % (width + 1) == 0 {
                0.25 + 2.5 * unit
            } else {
                unit - 0.5
            }
        })
        .collect()
}

fn jets<const N: usize>(entries: &[f64]) -> Vec<FirstOrderFixed<N>> {
    // `as_chunks::<{N + 1}>` needs an expression in a const argument, which is not stable.
    #[allow(clippy::chunks_exact_to_as_chunks)]
    entries
        .chunks_exact(N + 1)
        .map(|leaf| FirstOrderFixed {
            value: leaf[0],
            derivatives: std::array::from_fn(|coordinate| leaf[1 + coordinate]),
        })
        .collect()
}

fn time_width<const N: usize>(
    plan: &ExecutableModelPlan,
    name: &str,
    salt: u64,
    calls: usize,
) -> Option<String> {
    let (fixed_ids, random_ids, state_ids) = plan.ode_tape_leaf_ids()?;
    let counts = [fixed_ids.len(), random_ids.len(), state_ids.len()];
    let all = leaves(counts.iter().sum(), N, salt);
    let (fixed, rest) = all.split_at(counts[0] * (N + 1));
    let (random, state) = rest.split_at(counts[1] * (N + 1));
    let (program, _) = plan.ode_tape_record(N, fixed, random, state).ok()?;
    let begun = Instant::now();
    let compiled = CompiledProgram::compile(&program).ok()?;
    let compile_seconds = begun.elapsed().as_secs_f64();
    let slots = plan.ode_tape_output_slots()?;
    let (fixed_jets, random_jets, mut state_jets) =
        (jets::<N>(fixed), jets::<N>(random), jets::<N>(state));
    let mut scratch = Vec::new();
    plan.ode_tape_forward_indexed(&fixed_jets, &random_jets, &state_jets, &mut scratch)
        .ok()?;
    let expected: Vec<f64> = slots
        .iter()
        .flat_map(|&slot| {
            std::iter::once(DualNumber::value(&scratch[slot])).chain(scratch[slot].derivatives)
        })
        .collect();
    let mut inputs = all.clone();
    let mut outputs = vec![0.0; program.outputs.len()];
    assert!(compiled.evaluate(&inputs, &mut outputs), "{name}: a guard");
    assert_eq!(
        outputs.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "{name}"
    );
    // A solver moves the state between calls: the first state's value is nudged each call, by
    // the same amount on both sides, so neither side is handed a constant.
    let state_at = (counts[0] + counts[1]) * (N + 1);
    let begun = Instant::now();
    let mut sum = 0.0;
    for call in 0..calls {
        if let Some(first) = state_jets.first_mut() {
            first.value += 1.0e-9 * (call % 3) as f64;
        }
        plan.ode_tape_forward_indexed(
            black_box(&fixed_jets),
            &random_jets,
            &state_jets,
            &mut scratch,
        )
        .unwrap();
        sum += DualNumber::value(&scratch[slots[0]]);
    }
    let walk_seconds = begun.elapsed().as_secs_f64();
    black_box(sum);
    let begun = Instant::now();
    let mut sum = 0.0;
    for call in 0..calls {
        if state_at < inputs.len() {
            inputs[state_at] += 1.0e-9 * (call % 3) as f64;
        }
        assert!(compiled.evaluate(black_box(&inputs), &mut outputs));
        sum += outputs[0];
    }
    let compiled_seconds = begun.elapsed().as_secs_f64();
    black_box(sum);
    // The recorded program run by the engine's interpreter: no generated code.
    let mut inputs = all.clone();
    let mut program_scratch = ScalarScratch::default();
    let begun = Instant::now();
    let mut sum = 0.0;
    for call in 0..calls {
        if state_at < inputs.len() {
            inputs[state_at] += 1.0e-9 * (call % 3) as f64;
        }
        assert!(program.evaluate(black_box(&inputs), &mut outputs, &mut program_scratch));
        sum += outputs[0];
    }
    let interpreted_seconds = begun.elapsed().as_secs_f64();
    black_box(sum);
    // The walk on the heap carrier, which the solver's value and directional closures use.
    let heap = |entries: &[f64]| -> Vec<ForwardValue> {
        #[allow(clippy::chunks_exact_to_as_chunks)]
        entries
            .chunks_exact(N + 1)
            .map(|leaf| ForwardValue {
                value: leaf[0],
                derivatives: leaf[1..].to_vec(),
            })
            .collect()
    };
    let (heap_fixed, heap_random, mut heap_state) = (heap(fixed), heap(random), heap(state));
    let mut heap_scratch = Vec::new();
    let begun = Instant::now();
    let mut sum = 0.0;
    for call in 0..calls {
        if let Some(first) = heap_state.first_mut() {
            first.value += 1.0e-9 * (call % 3) as f64;
        }
        plan.ode_tape_forward_indexed(
            black_box(&heap_fixed),
            &heap_random,
            &heap_state,
            &mut heap_scratch,
        )
        .unwrap();
        sum += heap_scratch[slots[0]].value;
    }
    let heap_seconds = begun.elapsed().as_secs_f64();
    black_box(sum);
    Some(format!(
        "{{\"model\":\"{name}\",\"width\":{N},\"tape_operations\":{},\"program_operations\":{},\
         \"guards\":{},\"walk_nanoseconds\":{:.2},\"compiled_nanoseconds\":{:.2},\
         \"interpreted_nanoseconds\":{:.2},\"heap_walk_nanoseconds\":{:.2},\
         \"compile_milliseconds\":{:.3}}}",
        scratch.len(),
        program.ops.len(),
        program.guards(),
        walk_seconds / calls as f64 * 1e9,
        compiled_seconds / calls as f64 * 1e9,
        interpreted_seconds / calls as f64 * 1e9,
        heap_seconds / calls as f64 * 1e9,
        compile_seconds * 1e3
    ))
}

fn main() {
    let arguments: Vec<String> = std::env::args().collect();
    let root = PathBuf::from(arguments.get(1).expect("the repository root"));
    let calls = arguments
        .iter()
        .position(|argument| argument == "--calls")
        .map_or(20_000, |at| arguments[at + 1].parse().unwrap());
    let mut rows = Vec::new();
    for (salt, path) in packages(&root).iter().enumerate() {
        let Some(plan) = load_model_package(&std::fs::read(path).unwrap())
            .ok()
            .and_then(|loaded| loaded.package.compile().ok())
        else {
            continue;
        };
        let name = path
            .strip_prefix(&root)
            .unwrap_or(path)
            .to_string_lossy()
            .replace('\\', "/");
        rows.extend(time_width::<0>(&plan, &name, salt as u64, calls));
        rows.extend(time_width::<1>(&plan, &name, salt as u64, calls));
        rows.extend(time_width::<3>(&plan, &name, salt as u64, calls));
        rows.extend(time_width::<7>(&plan, &name, salt as u64, calls));
    }
    println!("[{}]", rows.join(",\n"));
}

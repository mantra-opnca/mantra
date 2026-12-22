//! Compiled `generic_ode` tapes (issue #425) against the interpreter of the same recorded
//! program, on every `generic_ode` package of the repository, and each function a program
//! calls in the engine against the engine's own.

use std::path::{Path, PathBuf};

use mantra_kernel_jit::CompiledProgram;
use mantra_model::lanes::recorded::{
    HostFunction, HostTest, OuterRule, ScalarOp, ScalarProgram, ScalarScratch,
};
use mantra_model::{load_model_package, SpecialUnary};

fn packages() -> Vec<PathBuf> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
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

/// Leaf entries of a point: positive values and derivatives of either sign.
fn leaves(count: usize, width: usize, salt: u64, point: u64) -> Vec<f64> {
    (0..count * (width + 1))
        .map(|index| {
            let mut state = (index as u64 + 1)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(salt.wrapping_mul(0xD1B5_4A32_D192_ED03))
                .wrapping_add(point.wrapping_mul(0x94D0_49BB_1331_11EB));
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

/// A package's own salt, from its folder and file names: the point it is tested at does not move
/// when another package is added.
fn salt_of(path: &Path) -> u64 {
    path.iter()
        .rev()
        .take(3)
        .flat_map(|part| part.as_encoded_bytes())
        .fold(0xCBF2_9CE4_8422_2325, |hash, &byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01B3)
        })
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|value| value.to_bits()).collect()
}

#[test]
fn a_compiled_tape_is_its_recorded_program_to_the_bit() {
    let (mut compiled_tapes, mut held, mut stopped) = (0, 0, 0);
    for width in [0, 3, 7] {
        for path in &packages() {
            let salt = salt_of(path);
            let Some(plan) = load_model_package(&std::fs::read(path).unwrap())
                .ok()
                .and_then(|loaded| loaded.package.compile().ok())
            else {
                continue;
            };
            let Some((fixed_ids, random_ids, state_ids)) = plan.ode_tape_leaf_ids() else {
                continue;
            };
            let counts = [fixed_ids.len(), random_ids.len(), state_ids.len()];
            let entries = width + 1;
            let at = |point: u64| leaves(counts.iter().sum(), width, salt, point);
            let split = |all: &[f64]| {
                let (fixed, rest) = all.split_at(counts[0] * entries);
                let (random, state) = rest.split_at(counts[1] * entries);
                (fixed.to_vec(), random.to_vec(), state.to_vec())
            };
            // A drawn point may lie outside a function's domain (a negative base of a power, from a
            // difference of leaves), where there is no value to record: the first inside it is.
            let mut refusals = Vec::new();
            let (program, _) = (0..12)
                .find_map(|point| {
                    let (fixed, random, state) = split(&at(point));
                    plan.ode_tape_record(width, &fixed, &random, &state)
                        .map_err(|refusal| refusals.push(refusal.to_string()))
                        .ok()
                })
                .unwrap_or_else(|| panic!("{}: {refusals:?}", path.display()));
            let compiled = CompiledProgram::compile(&program)
                .unwrap_or_else(|refusal| panic!("{}: {refusal:?}", path.display()));
            compiled_tapes += 1;
            let mut scratch = ScalarScratch::default();
            let mut expected = vec![0.0; program.outputs.len()];
            let mut outputs = vec![0.0; program.outputs.len()];
            for point in 0..12 {
                let inputs = at(point);
                let ran = program.evaluate(&inputs, &mut expected, &mut scratch);
                assert_eq!(
                    compiled.evaluate(&inputs, &mut outputs),
                    ran,
                    "{} at point {point}: whether every guard held",
                    path.display()
                );
                if ran {
                    assert_eq!(
                        bits(&outputs),
                        bits(&expected),
                        "{} at point {point}",
                        path.display()
                    );
                    held += 1;
                } else {
                    stopped += 1;
                }
            }
        }
    }
    println!("{compiled_tapes} tapes compiled; {held} points equal, {stopped} stopped by a guard");
    // Every `generic_ode` package of the repository records and compiles.
    assert!(compiled_tapes >= 3 * 105, "{compiled_tapes} tapes compiled");
    assert!(held >= 3_000, "{held} points equal");
}

#[test]
fn a_function_called_in_the_engine_returns_the_engine_s_bits() {
    let rules = [
        OuterRule::Asin,
        OuterRule::Atan,
        OuterRule::Sqrt,
        OuterRule::Abs,
        OuterRule::Lgamma,
        OuterRule::Digamma,
        OuterRule::Special(SpecialUnary::Log1p),
        OuterRule::Special(SpecialUnary::Expm1),
        OuterRule::Special(SpecialUnary::Erf),
        OuterRule::Special(SpecialUnary::LogNdtr),
        OuterRule::Special(SpecialUnary::Trigamma),
        OuterRule::Special(SpecialUnary::Tanh),
        OuterRule::Special(SpecialUnary::Softplus),
        OuterRule::Special(SpecialUnary::Expit),
    ];
    let mut functions = vec![HostFunction::Sin, HostFunction::Cos];
    let mut tests = vec![HostTest::EvenBinaryScaleIsOne, HostTest::BelowMargin];
    for rule in rules {
        functions.extend((0..2).map(|order| HostFunction::Outer { rule, order }));
        tests.push(HostTest::Defined(rule));
    }
    // Each code names its own function: a back end carries the code, not the function.
    for function in &functions {
        assert_eq!(HostFunction::from_code(function.code()), Some(*function));
    }
    for test in &tests {
        assert_eq!(HostTest::from_code(test.code()), Some(*test));
    }
    let values = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.3,
        -0.3,
        0.5,
        2.0,
        3.0,
        -2.0,
        1.5,
        7.25,
        1.0e-3,
        1.0e-9,
        3.0e-50,
        1.0e-200,
        6.0e45,
        2.0e160,
        40.0,
        -40.0,
        400.0,
        -400.0,
        0.6690603093755458,
    ];
    // One program: each function of the input, then each test selecting between two numbers.
    let mut ops = vec![
        ScalarOp::Input(0),
        ScalarOp::Const(1.0),
        ScalarOp::Const(2.0),
    ];
    let mut outputs_at = Vec::new();
    for function in &functions {
        ops.push(ScalarOp::Host {
            function: *function,
            arg: 0,
        });
        outputs_at.push(ops.len() as u32 - 1);
    }
    for test in &tests {
        ops.push(ScalarOp::HostTest {
            test: *test,
            arg: 0,
        });
        ops.push(ScalarOp::Select {
            mask: ops.len() as u32 - 1,
            when_set: 1,
            otherwise: 2,
        });
        outputs_at.push(ops.len() as u32 - 1);
    }
    let program = ScalarProgram {
        inputs: 1,
        ops,
        outputs: outputs_at,
    };
    let compiled = CompiledProgram::compile(&program).unwrap();
    let mut scratch = ScalarScratch::default();
    let mut expected = vec![0.0; program.outputs.len()];
    let mut outputs = vec![0.0; program.outputs.len()];
    let (mut defined, mut set) = (0, 0);
    for value in values {
        assert!(program.evaluate(&[value], &mut expected, &mut scratch));
        assert!(compiled.evaluate(&[value], &mut outputs));
        assert_eq!(bits(&outputs), bits(&expected), "at {value}");
        defined += expected[..functions.len()]
            .iter()
            .filter(|result| !result.is_nan())
            .count();
        set += expected[functions.len()..]
            .iter()
            .filter(|chosen| **chosen == 1.0)
            .count();
    }
    // Not a comparison of NaNs with NaNs, nor of tests that all answer alike.
    assert!(
        defined > values.len() * functions.len() / 2,
        "{defined} values"
    );
    let asked = values.len() * tests.len();
    assert!(
        set > asked / 4 && set < asked,
        "{set} of {asked} tests held"
    );
}

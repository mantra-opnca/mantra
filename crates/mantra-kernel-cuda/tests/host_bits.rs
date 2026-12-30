//! The emitted source, compiled as C by this machine's compiler, against the interpreter of the
//! same recorded programs: every function where a wrong port shows, the one-compartment step on
//! every arm, and the tape of every `generic_ode` package of the repository. What the device runs
//! is this text; `examples/gate.rs` holds the device itself.
#![cfg(unix)]

#[path = "../support/programs.rs"]
mod programs;

use std::fs::File;
use std::process::Command;

use mantra_kernel_cuda::emit::{function_source, EmitRefusal, MATH};
use mantra_model::lanes::recorded::ScalarScratch;
use programs::{same, Case};

/// Runs the cases' emitted text and returns, per case, whether each point's guards held and its
/// outputs. The text is cut into parts whose compilers and programs run side by side.
fn run_as_c(what: &str, cases: &[&Case], bodies: &[String]) -> Vec<(Vec<i32>, Vec<f64>)> {
    const PARTS: usize = 8;
    let directory =
        std::env::temp_dir().join(format!("mantra-kernel-cuda-{}-{what}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    // Dealt out in turn, so that no part holds every long program.
    let part_of = |part: usize| (part..cases.len()).step_by(PARTS);
    let compilers: Vec<_> = (0..PARTS)
        .map(|part| {
            let mut source = format!("#include <stdio.h>\n#include <stdlib.h>\n{MATH}\n");
            source.extend(part_of(part).map(|at| bodies[at].as_str()));
            source.push_str("int main(void){\n");
            for at in part_of(part) {
                let case = cases[at];
                let (inputs, outputs, points) =
                    (case.program.inputs, case.program.outputs.len(), case.points);
                source.push_str(&format!(
                    "{{double*in=calloc({inputs}*{points}+1,8),*out=calloc({outputs}*{points}+1,8);\
                     int*held=calloc({points},4);\
                     if(fread(in,8,{inputs}*{points},stdin)!={inputs}*{points})return 1;\
                     for(int p=0;p<{points};p++)held[p]=p{at}(in+p,{points},out+p,{points});\
                     fwrite(held,4,{points},stdout);fwrite(out,8,{outputs}*{points},stdout);\
                     free(in);free(out);free(held);}}\n"
                ));
            }
            source.push_str("return 0;}\n");
            let text = directory.join(format!("{part}.c"));
            std::fs::write(&text, source).unwrap();
            let sent: Vec<u8> = part_of(part)
                .flat_map(|at| cases[at].inputs.iter().flat_map(|x| x.to_ne_bytes()))
                .collect();
            std::fs::write(directory.join(format!("{part}.in")), sent).unwrap();
            Command::new("cc")
                .args(["-std=c99", "-O1", "-ffp-contract=off", "-w", "-o"])
                .arg(directory.join(part.to_string()))
                .arg(&text)
                .arg("-lm")
                .spawn()
                .unwrap()
        })
        .collect();
    let running: Vec<_> = compilers
        .into_iter()
        .enumerate()
        .map(|(part, mut compiler)| {
            assert!(
                compiler.wait().unwrap().success(),
                "part {part} did not compile"
            );
            let file = |name: String| directory.join(name);
            Command::new(file(part.to_string()))
                .stdin(File::open(file(format!("{part}.in"))).unwrap())
                .stdout(File::create(file(format!("{part}.out"))).unwrap())
                .spawn()
                .unwrap()
        })
        .collect();
    let mut results: Vec<_> = cases.iter().map(|_| (Vec::new(), Vec::new())).collect();
    for (part, mut run) in running.into_iter().enumerate() {
        assert!(run.wait().unwrap().success(), "part {part} did not run");
        let bytes = std::fs::read(directory.join(format!("{part}.out"))).unwrap();
        let mut rest = bytes.as_slice();
        for at in part_of(part) {
            let case = cases[at];
            let (held, after) = rest.split_at(4 * case.points);
            let (out, after) = after.split_at(8 * case.points * case.program.outputs.len());
            rest = after;
            results[at] = (
                held.as_chunks()
                    .0
                    .iter()
                    .map(|b| i32::from_ne_bytes(*b))
                    .collect(),
                out.as_chunks()
                    .0
                    .iter()
                    .map(|b| f64::from_ne_bytes(*b))
                    .collect(),
            );
        }
        assert!(rest.is_empty());
    }
    std::fs::remove_dir_all(&directory).unwrap();
    results
}

/// Holds the emitted cases to the interpreter: `(emitted, refused, points equal, stopped)`.
fn hold(what: &str, cases: &[Case]) -> (usize, Vec<String>, usize, usize) {
    let (mut emitted, mut refused, mut bodies) = (Vec::new(), Vec::new(), Vec::new());
    for case in cases {
        match function_source(&format!("p{}", emitted.len()), &case.program) {
            Ok(body) => {
                bodies.push(body);
                emitted.push(case);
            }
            Err(refusal @ (EmitRefusal::Function(_) | EmitRefusal::Test(_))) => {
                refused.push(format!("{}: {refusal}", case.name));
            }
        }
    }
    let (mut equal, mut stopped) = (0, 0);
    let mut scratch = ScalarScratch::default();
    for (case, (held, out)) in emitted.iter().zip(run_as_c(what, &emitted, &bodies)) {
        let mut expected = vec![0.0; case.program.outputs.len()];
        for point in 0..case.points {
            let at: Vec<f64> = (0..case.program.inputs)
                .map(|i| case.inputs[i * case.points + point])
                .collect();
            let ran = case.program.evaluate(&at, &mut expected, &mut scratch);
            // The text may stop where the interpreter goes on (an angle past the ported
            // reduction); it may never go on where the interpreter stops.
            if held[point] == 0 {
                let past = case.name.contains("Sin") || case.name.contains("Cos");
                assert!(
                    !ran || (past && at[0].abs() > 1.0e6),
                    "{} stopped at {at:?}",
                    case.name
                );
                stopped += 1;
                continue;
            }
            assert!(ran, "{} went on past a guard at {at:?}", case.name);
            for (output, &value) in expected.iter().enumerate() {
                let found = out[output * case.points + point];
                assert!(
                    same(found, value),
                    "{} output {output} at {at:?}: {found:e}, not {value:e}",
                    case.name
                );
            }
            equal += 1;
        }
    }
    (emitted.len(), refused, equal, stopped)
}

#[test]
fn every_ported_function_has_the_engines_bits() {
    let (emitted, refused, equal, stopped) = hold("functions", &programs::functions(60_000));
    println!("{emitted} functions, {equal} points equal, {stopped} stopped; refused: {refused:#?}");
    // Every function and test of the engine has a form (issue #480): none is refused.
    assert!(refused.is_empty(), "{refused:?}");
    assert!(
        emitted >= 58 && equal > 3_400_000,
        "{emitted} functions, {equal} points"
    );
}

#[test]
fn the_emitted_step_is_the_recorded_step_on_every_arm() {
    let (emitted, refused, equal, stopped) = hold("steps", &programs::steps(60));
    assert_eq!((emitted, refused.len()), (40, 0), "{refused:?}");
    assert!(
        equal >= 40 * 12 && stopped >= 40 * 12,
        "{equal} equal, {stopped} stopped at a guard"
    );
}

#[test]
fn an_emitted_tape_is_its_recorded_program() {
    let (emitted, refused, equal, stopped) = hold("tapes", &programs::tapes(&[0, 3], 12));
    println!("{emitted} tapes, {equal} points equal, {stopped} stopped; refused: {refused:#?}");
    assert!(
        emitted >= 200 && equal >= 2_000,
        "{emitted} tapes, {equal} points"
    );
}

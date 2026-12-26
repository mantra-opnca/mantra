//! The emitted walk and transpose of a right-hand side, compiled as C by this machine's compiler,
//! against `mantra-model`'s own sweep to the bit (issue #484): every `generic_ode` package of the
//! repository the sweep covers and two networks, a run of stages at a time, with cotangents that
//! are zero, negative zero and subnormal among them.
#![cfg(unix)]

#[path = "../support/programs.rs"]
#[allow(dead_code)]
mod programs;
#[path = "../support/wide_network.rs"]
mod wide_network;

use std::ffi::{c_char, c_int, c_void, CString};
use std::path::Path;

use mantra_kernel_cuda::emit::MATH;
use mantra_kernel_cuda::sweep::{source, JETS};
use mantra_model::{load_model_package, ContractedJet, ContractedTape, SmoothJet};
use programs::Stream;

extern "C" {
    fn dlopen(path: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(library: *mut c_void, name: *const c_char) -> *mut c_void;
}

/// `(fixed, random, states, cotangents, outputs, state, fixed and random cotangents)`; the return
/// is 0 where a walk stopped.
type Run = unsafe extern "C" fn(
    *const f64,
    *const f64,
    *const f64,
    *const f64,
    *mut f64,
    *mut f64,
    *mut f64,
    *mut f64,
) -> c_int;

/// Stages in a run, and the lanes the strided arrays are spaced for.
const STAGES: usize = 3;
const LANES: usize = 2;
const POINTS: usize = 24;

const WIDE: &str = "two hidden layers of 32";

struct Case {
    name: String,
    tape: ContractedTape,
}

/// Every right-hand side of the repository's packages the sweep covers, and why the others are not.
fn cases() -> (Vec<Case>, Vec<String>) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut paths = programs::packages();
    paths.extend(
        std::fs::read_dir(root.join("examples/models"))
            .unwrap()
            .map(|entry| entry.unwrap().path().join("model.json"))
            .filter(|path| path.is_file()),
    );
    paths.sort();
    let packages = paths.iter().map(|path| {
        let name = path.strip_prefix(&root).unwrap().display().to_string();
        (name, std::fs::read(path).unwrap())
    });
    let wide = [(WIDE.to_owned(), wide_network::wide_network(32))];
    let (mut cases, mut refused): (Vec<Case>, _) = (Vec::new(), Vec::new());
    for (name, package) in packages.chain(wide) {
        let Some(plan) = load_model_package(&package)
            .ok()
            .and_then(|loaded| loaded.package.compile().ok())
        else {
            continue;
        };
        if plan.ode_tape_leaf_ids().is_none() {
            continue;
        }
        match plan.contracted_dynamics() {
            Ok(tape) if cases.iter().all(|known| known.tape != tape) => {
                cases.push(Case { name, tape })
            }
            Ok(_) => {}
            Err(why) => refused.push(format!("{name}: {why}")),
        }
    }
    (cases, refused)
}

/// The run of one case over the emitted functions `NAME`.
fn driver(name: &str, tape: &ContractedTape, room: mantra_kernel_cuda::sweep::Room) -> String {
    let (jets, numbers) = (room.jets, room.numbers);
    let (stage, beside) = (room.stage_jets, room.stage_numbers);
    let (n, outputs) = (tape.state_leaves().len(), tape.output_count());
    format!(
        "int run_{name}(const double *fixed, const double *random, const double *states, \
         const double *cotangents, double *outs, double *back, double *to_fixed, double *to_random) {{\n\
         static double h[(JET_C*{jets}+{numbers}+1)*{LANES}], b[(JET_C*{jets}+1)*{LANES}];\n\
         static Jet s[{stage}+1], t[{stage}+1], y[{n}+1], o[{outputs}+1]; static double d[{beside}+1];\n\
         int i, r; memset(b, 0, sizeof b);\n\
         if (!{name}_begin(fixed,1,random,1,h,{LANES})) return 0;\n\
         for (r={STAGES}-1;r>=0;r--) {{\n\
         for(i=0;i<{n};i++) y[i]=jet_load(states,1,r*{n}+i);\n\
         if (!{name}_stage(h,{LANES},y,s,d,o)) return 0;\n\
         for(i=0;i<{outputs};i++) {{ jet_store(outs,1,r*{outputs}+i,o[i]); \
         o[i]=jet_load(cotangents,1,r*{outputs}+i); }}\n\
         for(i=0;i<{n};i++) y[i]=jet_of(0.0);\n\
         {name}_pull(h,{LANES},s,d,o,t,b,{LANES},y);\n\
         for(i=0;i<{n};i++) jet_store(back,1,r*{n}+i,y[i]);\n}}\n\
         {name}_end(h,{LANES},b,{LANES},to_fixed,1,to_random,1);\n return 1;\n}}\n"
    )
}

fn flat<const C: usize>(jets: &[ContractedJet<C>]) -> Vec<f64> {
    jets.iter().flat_map(|jet| jet.0).collect()
}

/// The engine's own run: the outputs, then the state's, the fixed and the random cotangents.
fn swept<const C: usize>(
    tape: &ContractedTape,
    fixed: &[f64],
    random: &[ContractedJet<C>],
    states: &[Vec<ContractedJet<C>>],
    cotangents: &[Vec<ContractedJet<C>>],
) -> Option<[Vec<f64>; 4]> {
    let (mut slots, mut back) = (Vec::new(), Vec::new());
    let (mut outputs, mut walks) = (Vec::new(), Vec::new());
    tape.begin(fixed, random, &mut slots).ok()?;
    for state in states {
        tape.stage(state, &mut slots).ok()?;
        outputs.extend((0..tape.output_count()).map(|at| tape.output(at, &slots)));
        walks.push(slots.clone());
    }
    tape.begin_pull(&mut back);
    let n = tape.state_leaves().len();
    let mut to_state = vec![ContractedJet::zero(); STAGES * n];
    for r in (0..STAGES).rev() {
        let into = &mut to_state[r * n..(r + 1) * n];
        tape.pull_stage(&walks[r], &cotangents[r], &mut back, into)
            .ok()?;
    }
    let mut to_fixed = vec![ContractedJet::zero(); fixed.len()];
    let mut to_random = vec![ContractedJet::zero(); random.len()];
    tape.end_pull(&walks[0], &mut back, &mut to_fixed, &mut to_random)
        .ok()?;
    Some([
        flat(&outputs),
        flat(&to_state),
        flat(&to_fixed),
        flat(&to_random),
    ])
}

fn same(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

fn hold<const C: usize>(cases: &[Case]) {
    let mut text = format!("#define JET_C {C}\n{MATH}\n{JETS}\n");
    let mut emitted = Vec::new();
    for case in cases {
        let name = format!("r{}", emitted.len());
        let written = case
            .tape
            .program()
            .and_then(|program| source(&name, &program, C > 1).map_err(|why| why.to_string()));
        match written {
            Ok((source, room)) => {
                if case.name == WIDE {
                    // Neurons are loops, not one line each.
                    let lines = source.lines().count();
                    println!(
                        "{lines} lines for {} operations a stage",
                        case.tape.stage_operations()
                    );
                    assert!(lines < 400, "{source}");
                }
                text.push_str(&source);
                text.push_str(&driver(&name, &case.tape, room));
                emitted.push(case);
            }
            Err(why) => println!("{C} carriers, {}: {why}", case.name),
        }
    }
    let stem = std::env::temp_dir().join(format!("mantra-host-sweep-{}-{C}", std::process::id()));
    let (file, library) = (stem.with_extension("c"), stem.with_extension("so"));
    std::fs::write(&file, &text).unwrap();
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
    // SAFETY: loads the library just built.
    let handle = unsafe { dlopen(path.as_ptr(), 2) };
    assert!(!handle.is_null());
    let _ = (std::fs::remove_file(&file), std::fs::remove_file(&library));

    let (mut equal, mut both_stop, mut stopped, mut not_finite) = (0, 0, Vec::new(), 0);
    for (at, case) in emitted.iter().enumerate() {
        let symbol = CString::new(format!("run_r{at}")).unwrap();
        // SAFETY: the library exports one such function a case, of `Run`'s type.
        let run: Run = unsafe { std::mem::transmute(dlsym(handle, symbol.as_ptr())) };
        let tape = &case.tape;
        let mut stream = Stream(at as u64);
        let mut stops = 0;
        for point in 0..POINTS {
            // The last points reach where a factor overflows.
            let reach = if point + 4 < POINTS { 3.0 } else { 1.0e160 };
            let mut jet = |scale: f64| -> ContractedJet<C> {
                let mut jet = ContractedJet(std::array::from_fn(|_| stream.unit() - 0.5));
                jet.0[0] = (0.1 + stream.unit()) * scale;
                jet
            };
            let fixed: Vec<f64> = tape.fixed_leaves().iter().map(|_| jet(1.5).0[0]).collect();
            let random: Vec<_> = tape.random_leaves().iter().map(|_| jet(0.5)).collect();
            let states: Vec<Vec<_>> = (0..STAGES)
                .map(|_| tape.state_leaves().iter().map(|_| jet(reach)).collect())
                .collect();
            let mut cotangents: Vec<Vec<ContractedJet<C>>> = (0..STAGES)
                .map(|_| (0..tape.output_count()).map(|_| jet(1.0)).collect())
                .collect();
            for (at, cotangent) in cotangents.iter_mut().flatten().enumerate() {
                match (point + at) % 7 {
                    0 => *cotangent = ContractedJet([0.0; C]),
                    1 => *cotangent = ContractedJet([-0.0; C]),
                    2 => cotangent.0[0] = 3.0e-320,
                    3 => cotangent.0[0] = -cotangent.0[0],
                    _ => {}
                }
            }
            if point % 5 == 0 {
                cotangents[1].fill(ContractedJet([0.0; C]));
            }
            let (n, outputs) = (tape.state_leaves().len(), tape.output_count());
            let mut out = [
                vec![0.0; STAGES * outputs * C],
                vec![0.0; STAGES * n * C],
                vec![0.0; fixed.len() * C],
                vec![0.0; random.len() * C],
            ];
            let [outs, back, to_fixed, to_random] = &mut out;
            // SAFETY: the arrays have the sizes `driver` indexes.
            let ran = unsafe {
                run(
                    fixed.as_ptr(),
                    flat(&random).as_ptr(),
                    flat(&states.concat()).as_ptr(),
                    flat(&cotangents.concat()).as_ptr(),
                    outs.as_mut_ptr(),
                    back.as_mut_ptr(),
                    to_fixed.as_mut_ptr(),
                    to_random.as_mut_ptr(),
                )
            };
            match (ran, swept(tape, &fixed, &random, &states, &cotangents)) {
                (0, None) => both_stop += 1,
                (0, Some(_)) => stops += 1,
                (_, None) => panic!("{}: the text went on where the engine stops", case.name),
                (_, Some(expected)) => {
                    for (part, (a, b)) in out.iter().zip(&expected).enumerate() {
                        for (entry, (a, b)) in a.iter().zip(b).enumerate() {
                            assert!(
                                same(*a, *b),
                                "{} at {C} carriers, point {point}, part {part}, entry {entry}: \
                                 {a:e} against {b:e}",
                                case.name
                            );
                        }
                    }
                    not_finite += usize::from(expected.iter().flatten().any(|x| !x.is_finite()));
                    equal += 1;
                }
            }
        }
        if stops > 0 {
            stopped.push(format!("{} ({stops} of {POINTS})", case.name));
        }
    }
    println!(
        "{C} carriers: {} right-hand sides, {equal} points equal ({not_finite} with an entry that is \
         not finite), {both_stop} where both stop; the text alone stops at {stopped:?}",
        emitted.len()
    );
    assert!(emitted.len() * 10 >= cases.len() * 9 && not_finite > 0);
}

#[test]
fn the_emitted_sweep_is_the_engine_s_to_the_bit() {
    let (cases, refused) = cases();
    println!("not covered: {refused:#?}");
    assert!(cases.iter().any(|case| case.name.contains("friberg")));
    assert!(cases
        .iter()
        .any(|case| case.name == WIDE && case.tape.stage_operations() > 100));
    hold::<1>(&cases);
    hold::<5>(&cases);
}

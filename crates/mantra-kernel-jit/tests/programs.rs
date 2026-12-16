//! Compiled programs against the interpreter (issue #425): every operation at the numbers where
//! a wrong lowering shows (signed zeros, infinities, NaN, subnormals, ties), and generated
//! programs of every operation mixed, guards included.

use mantra_engine::kernel_program::compiled::ProgramBackend;
use mantra_kernel_jit::{CompileRefusal, CompiledProgram, Cranelift};
use mantra_model::lanes::recorded::{ScalarOp, ScalarProgram, ScalarScratch};

const EDGES: [f64; 14] = [
    0.0,
    -0.0,
    1.0,
    -1.0,
    0.5,
    -2.75,
    1.0e-310,
    -1.0e-310,
    f64::MIN_POSITIVE,
    f64::MAX,
    f64::INFINITY,
    f64::NEG_INFINITY,
    f64::NAN,
    709.0,
];

/// Bits, with every NaN one value: which NaN an operation on two NaNs returns is the
/// processor's choice of operand, not part of the engine's contract.
fn bits(values: &[f64]) -> Vec<u64> {
    values
        .iter()
        .map(|value| {
            if value.is_nan() {
                u64::MAX
            } else {
                value.to_bits()
            }
        })
        .collect()
}

/// Runs `program` both ways at `inputs` and holds the compiled run to the interpreter's:
/// the same guard outcome and, where the guards held, the same bits.
fn agree(program: &ScalarProgram, compiled: &CompiledProgram, inputs: &[f64], what: &str) -> bool {
    let mut scratch = ScalarScratch::default();
    let mut expected = vec![0.0; program.outputs.len()];
    let mut found = vec![0.0; program.outputs.len()];
    let held = program.evaluate(inputs, &mut expected, &mut scratch);
    assert_eq!(
        compiled.evaluate(inputs, &mut found),
        held,
        "{what} at {inputs:?}: the guards"
    );
    if held {
        assert_eq!(bits(&found), bits(&expected), "{what} at {inputs:?}");
    }
    held
}

/// A mask as a number, so that a program can return it.
fn as_number(ops: &mut Vec<ScalarOp>, mask: u32) -> u32 {
    let one = ops.len() as u32;
    ops.push(ScalarOp::Const(1.0));
    ops.push(ScalarOp::Const(0.0));
    ops.push(ScalarOp::Select {
        mask,
        when_set: one,
        otherwise: one + 1,
    });
    one + 2
}

#[test]
fn every_operation_is_the_interpreters_at_the_edges() {
    type Number = fn(u32, u32) -> ScalarOp;
    let numbers: [(&str, Number); 9] = [
        ("add", |a, b| ScalarOp::Add(a, b)),
        ("sub", |a, b| ScalarOp::Sub(a, b)),
        ("mul", |a, b| ScalarOp::Mul(a, b)),
        ("div", |a, b| ScalarOp::Div(a, b)),
        ("neg", |a, _| ScalarOp::Neg(a)),
        ("exp", |a, _| ScalarOp::Exp(a)),
        ("ln", |a, _| ScalarOp::Ln(a)),
        ("squared", |a, _| ScalarOp::Squared(a)),
        ("abs", |a, _| ScalarOp::Abs(a)),
    ];
    let masks: [(&str, Number); 5] = [
        ("less", |a, b| ScalarOp::Less(a, b)),
        ("at most", |a, b| ScalarOp::AtMost(a, b)),
        ("equals", |a, b| ScalarOp::Equals(a, b)),
        ("is finite", |a, _| ScalarOp::IsFinite(a)),
        ("is positive zero", |a, _| ScalarOp::IsPositiveZero(a)),
    ];
    let mut compared = 0;
    for (name, op) in numbers {
        let program = ScalarProgram {
            inputs: 2,
            ops: vec![ScalarOp::Input(0), ScalarOp::Input(1), op(0, 1)],
            outputs: vec![2],
        };
        let compiled = CompiledProgram::compile(&program).unwrap();
        for a in EDGES {
            for b in EDGES {
                compared += usize::from(agree(&program, &compiled, &[a, b], name));
            }
        }
    }
    for (name, op) in masks {
        // The mask itself, its negation, and its conjunction and disjunction with `b < a`.
        let mut ops = vec![
            ScalarOp::Input(0),
            ScalarOp::Input(1),
            op(0, 1),
            ScalarOp::Not(2),
            ScalarOp::Less(1, 0),
            ScalarOp::And(2, 4),
            ScalarOp::Or(2, 4),
        ];
        let outputs = [2, 3, 5, 6]
            .into_iter()
            .map(|mask| as_number(&mut ops, mask))
            .collect();
        let program = ScalarProgram {
            inputs: 2,
            ops,
            outputs,
        };
        let compiled = CompiledProgram::compile(&program).unwrap();
        for a in EDGES {
            for b in EDGES {
                compared += usize::from(agree(&program, &compiled, &[a, b], name));
            }
        }
    }
    assert_eq!(compared, 14 * EDGES.len() * EDGES.len());
}

#[test]
fn a_guard_stops_the_compiled_program_where_it_stops_the_interpreter() {
    // `a < b` expected true, then `a == 0` expected false; returns `a + b`.
    let program = ScalarProgram {
        inputs: 2,
        ops: vec![
            ScalarOp::Input(0),
            ScalarOp::Input(1),
            ScalarOp::Less(0, 1),
            ScalarOp::Guard {
                mask: 2,
                expected: true,
            },
            ScalarOp::Const(0.0),
            ScalarOp::Equals(0, 4),
            ScalarOp::Guard {
                mask: 5,
                expected: false,
            },
            ScalarOp::Add(0, 1),
        ],
        outputs: vec![7],
    };
    let compiled = CompiledProgram::compile(&program).unwrap();
    let (mut held, mut stopped) = (0, 0);
    for a in EDGES {
        for b in EDGES {
            if agree(&program, &compiled, &[a, b], "guards") {
                held += 1;
            } else {
                stopped += 1;
            }
        }
    }
    // Controls: both outcomes occur, and `-0.0 < 1.0` with `-0.0 == 0.0` is a stop.
    assert!(held > 20 && stopped > 20, "{held} held, {stopped} stopped");
    assert!(!compiled.evaluate(&[-0.0, 1.0], &mut [0.0]));
    assert!(compiled.evaluate(&[0.5, 1.0], &mut [0.0]));
}

struct Stream(u64);

impl Stream {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }

    fn below(&mut self, bound: usize) -> usize {
        (self.next() % bound as u64) as usize
    }

    fn unit(&mut self) -> f64 {
        self.next() as f64 / (1u64 << 31) as f64
    }
}

/// A program of `length` operations drawn over everything already defined, typed: a number
/// operand names a number, a mask operand a mask.
fn generated(seed: u64, inputs: usize, length: usize) -> ScalarProgram {
    let mut stream = Stream(seed);
    let mut ops: Vec<ScalarOp> = (0..inputs as u32).map(ScalarOp::Input).collect();
    let mut numbers: Vec<u32> = (0..inputs as u32).collect();
    let mut masks: Vec<u32> = Vec::new();
    for _ in 0..length {
        let at = ops.len() as u32;
        let a = numbers[stream.below(numbers.len())];
        let b = numbers[stream.below(numbers.len())];
        let choice = stream.below(if masks.is_empty() { 14 } else { 20 });
        let op = match choice {
            0 => ScalarOp::Const(stream.unit() * 4.0 - 2.0),
            1 => ScalarOp::Add(a, b),
            2 => ScalarOp::Sub(a, b),
            3 => ScalarOp::Mul(a, b),
            4 => ScalarOp::Div(a, b),
            5 => ScalarOp::Neg(a),
            6 => ScalarOp::Exp(a),
            7 => ScalarOp::Ln(a),
            8 => ScalarOp::Squared(a),
            9 => ScalarOp::Abs(a),
            10 => ScalarOp::Less(a, b),
            11 => ScalarOp::AtMost(a, b),
            12 => ScalarOp::IsFinite(a),
            13 => ScalarOp::Equals(a, b),
            14 => ScalarOp::Select {
                mask: masks[stream.below(masks.len())],
                when_set: a,
                otherwise: b,
            },
            15 => ScalarOp::And(
                masks[stream.below(masks.len())],
                masks[stream.below(masks.len())],
            ),
            16 => ScalarOp::Or(
                masks[stream.below(masks.len())],
                masks[stream.below(masks.len())],
            ),
            17 => ScalarOp::Not(masks[stream.below(masks.len())]),
            18 => ScalarOp::IsPositiveZero(a),
            _ => ScalarOp::Guard {
                mask: masks[stream.below(masks.len())],
                expected: stream.below(2) == 0,
            },
        };
        if matches!(op, ScalarOp::Guard { .. }) {
            // No value.
        } else if op.is_mask() {
            masks.push(at);
        } else {
            numbers.push(at);
        }
        ops.push(op);
    }
    ScalarProgram {
        inputs,
        ops,
        outputs: numbers[inputs..].to_vec(),
    }
}

#[test]
fn generated_programs_are_the_interpreters() {
    let (mut held, mut stopped) = (0, 0);
    for seed in 0..200 {
        let program = generated(seed, 4, 60);
        let compiled = CompiledProgram::compile(&program).unwrap();
        let mut stream = Stream(seed ^ 0x9e37_79b9);
        for _ in 0..40 {
            let inputs: Vec<f64> = (0..4)
                .map(|_| match stream.below(8) {
                    0 => EDGES[stream.below(EDGES.len())],
                    _ => stream.unit() * 6.0 - 3.0,
                })
                .collect();
            if agree(&program, &compiled, &inputs, &format!("seed {seed}")) {
                held += 1;
            } else {
                stopped += 1;
            }
        }
    }
    // Controls: programs both run to their end and stop at guards.
    assert!(
        held > 500 && stopped > 500,
        "{held} held, {stopped} stopped"
    );
}

#[test]
fn a_compiled_program_is_shared_across_threads_and_freed() {
    let program = generated(3, 4, 40);
    for _ in 0..50 {
        let compiled = CompiledProgram::compile(&program).unwrap();
        std::thread::scope(|scope| {
            for thread in 0..4 {
                let (program, compiled) = (&program, &compiled);
                scope.spawn(move || {
                    let inputs = [0.25 * thread as f64, 1.5, -0.75, 2.0];
                    agree(program, compiled, &inputs, "threads");
                });
            }
        });
    }
}

/// Threads that live across programs run each new program's own code. A freed program's memory
/// is handed to the next one, at the same address, and a processor with a separate instruction
/// cache per core (Apple Silicon) goes on running the freed program's instructions there unless
/// the new code is announced to every core: a load of a call's target then reads the new
/// program's instructions as an address. The programs differ in length so that the stale code's
/// layout is not the new one's.
#[test]
fn a_program_compiled_where_another_was_freed_runs_its_own_code_on_every_thread() {
    use std::sync::{mpsc, Arc};
    const WORKERS: usize = 6;
    std::thread::scope(|scope| {
        let (done, finished) = mpsc::channel::<bool>();
        let work: Vec<mpsc::Sender<Arc<(ScalarProgram, CompiledProgram)>>> = (0..WORKERS)
            .map(|worker| {
                let (send, receive) = mpsc::channel::<Arc<(ScalarProgram, CompiledProgram)>>();
                let done = done.clone();
                scope.spawn(move || {
                    for pair in receive {
                        let inputs = [0.25 * worker as f64, 1.5, -0.75, 2.0];
                        // A wrong result is reported, never left as a worker's panic that
                        // the round would wait on for ever.
                        let own_code =
                            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                for _ in 0..20 {
                                    agree(&pair.0, &pair.1, &inputs, "a reused address");
                                }
                            }))
                            .is_ok();
                        drop(pair);
                        done.send(own_code).unwrap();
                    }
                });
                send
            })
            .collect();
        for round in 0..600u64 {
            let program = generated(round, 4, 12 + (round as usize * 7) % 60);
            let compiled = CompiledProgram::compile(&program).unwrap();
            let pair = Arc::new((program, compiled));
            for send in &work {
                send.send(Arc::clone(&pair)).unwrap();
            }
            let own_code = (0..WORKERS).filter(|_| finished.recv().unwrap()).count();
            assert_eq!(
                own_code, WORKERS,
                "round {round}: a thread ran code that is not this program's"
            );
            // Every worker has dropped its copy: the program is freed here, before the next
            // is compiled.
            assert_eq!(Arc::strong_count(&pair), 1);
        }
        drop(work);
    });
}

/// A program too large to address is refused by name before anything is built, through the
/// back end as through the compiler, and every refusal says what it is.
#[test]
fn a_program_that_cannot_be_compiled_is_refused_by_name() {
    let unaddressable = ScalarProgram {
        inputs: usize::MAX / 2,
        ops: Vec::new(),
        outputs: Vec::new(),
    };
    assert!(matches!(
        CompiledProgram::compile(&unaddressable),
        Err(CompileRefusal::TooLarge)
    ));
    assert_eq!(Cranelift.name(), "cranelift");
    let Err(reason) = Cranelift.compile(&unaddressable) else {
        panic!("the back end compiled a program it cannot address");
    };
    assert_eq!(reason, CompileRefusal::TooLarge.to_string());
    for (refusal, names) in [
        (CompileRefusal::TooLarge, "too large"),
        (CompileRefusal::Host("no back end".into()), "no back end"),
        (CompileRefusal::CodeGenerator("verifier".into()), "verifier"),
    ] {
        assert!(refusal.to_string().contains(names), "{refusal}");
    }
    // The empty program compiles and returns nothing.
    let empty = ScalarProgram {
        inputs: 0,
        ops: Vec::new(),
        outputs: Vec::new(),
    };
    assert!(Cranelift.compile(&empty).unwrap().run(&[], &mut []));
}

//! The programs a back end is held to, and the points it is held at: every function alone, the
//! one-compartment step on every arm, and the tape of every `generic_ode` package of the
//! repository. Shared by the host's test and the device's gate.

use std::path::{Path, PathBuf};

use mantra_engine::kernel_program::step_program::{OneCompartmentStep, StepOrder};
use mantra_model::lanes::recorded::{HostFunction, HostTest, OuterRule, ScalarOp, ScalarProgram};
use mantra_model::{load_model_package, SpecialUnary};

pub struct Case {
    pub name: String,
    pub program: ScalarProgram,
    /// Input `i` of point `p` is `inputs[i * points + p]`.
    pub inputs: Vec<f64>,
    pub points: usize,
}

pub struct Stream(pub u64);

impl Stream {
    pub fn bits(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn unit(&mut self) -> f64 {
        (self.bits() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Numbers where a wrong port shows, then `count` drawn ones: a third any bit pattern at all, a
/// third within the range the engine meets, a third next to a threshold of the functions.
fn numbers(count: usize, seed: u64) -> Vec<f64> {
    let mut thresholds = vec![
        0.0,
        1.0,
        0.5,
        2.0,
        1.5,
        0.25,
        0.3,
        3.0,
        7.25,
        20.0,
        22.0,
        37.0,
        38.8,
        40.0,
        56.0,
        400.0,
        354.9,
        709.0,
        709.782712893384,
        710.0,
        745.1332191019411,
        746.0,
        1.0e-3,
        1.0e-9,
        3.0e-50,
        1.0e-200,
        6.0e45,
        2.0e160,
        1.0e-310,
        5.0e-324,
        0.34657359,
        1.0397207,
        0.5493061443340549,
        0.2554128118829953,
        0.41421356237309515,
        0.2928932188134524,
        std::f64::consts::FRAC_PI_4,
        std::f64::consts::FRAC_PI_2,
        2.356194490192345,
        std::f64::consts::PI,
        4.71238898038469,
        std::f64::consts::TAU,
        7.853981633974483,
        1.0e5,
        1647099.0,
        1.0e6,
        f64::MIN_POSITIVE,
        f64::MAX,
        f64::INFINITY,
    ];
    thresholds.extend(
        [
            -1022, -129, -128, -127, -54, -53, -28, -27, -26, 53, 54, 127, 128, 129, 1023,
        ]
        .map(|power: i32| 2.0_f64.powi(power)),
    );
    let mut out = vec![f64::NAN];
    for &at in &thresholds {
        for near in [
            at,
            f64::from_bits(at.to_bits().wrapping_add(1)),
            f64::from_bits(at.to_bits().saturating_sub(1)),
        ] {
            out.extend([near, -near]);
        }
    }
    let mut stream = Stream(seed);
    while out.len() < count {
        let any = f64::from_bits(stream.bits());
        let usual = (stream.unit() - 0.5) * 2.0_f64.powi((stream.bits() % 24) as i32 - 12);
        let at = thresholds[stream.bits() as usize % thresholds.len()];
        out.extend([any, usual, at * (1.0 + (stream.unit() - 0.5) * 1.0e-3)]);
    }
    out
}

const RULES: [OuterRule; 14] = [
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

/// Each operation and function of one or two numbers, a program each, at `count` points.
pub fn functions(count: usize) -> Vec<Case> {
    let mut cases: Vec<(String, Vec<ScalarOp>)> = Vec::new();
    let one = |op: ScalarOp| vec![ScalarOp::Input(0), op];
    let two = |op: ScalarOp| vec![ScalarOp::Input(0), ScalarOp::Input(1), op];
    let asked = |op: ScalarOp| {
        vec![
            ScalarOp::Input(0),
            ScalarOp::Const(1.0),
            ScalarOp::Const(2.0),
            op,
            ScalarOp::Select {
                mask: 3,
                when_set: 1,
                otherwise: 2,
            },
        ]
    };
    cases.push(("add".into(), two(ScalarOp::Add(0, 1))));
    cases.push(("sub".into(), two(ScalarOp::Sub(0, 1))));
    cases.push(("mul".into(), two(ScalarOp::Mul(0, 1))));
    cases.push(("div".into(), two(ScalarOp::Div(0, 1))));
    cases.push(("neg".into(), one(ScalarOp::Neg(0))));
    cases.push(("squared".into(), one(ScalarOp::Squared(0))));
    cases.push(("abs".into(), one(ScalarOp::Abs(0))));
    cases.push(("exp".into(), one(ScalarOp::Exp(0))));
    cases.push(("ln".into(), one(ScalarOp::Ln(0))));
    cases.push(("is finite".into(), asked(ScalarOp::IsFinite(0))));
    cases.push((
        "is positive zero".into(),
        asked(ScalarOp::IsPositiveZero(0)),
    ));
    let mut functions = vec![
        HostFunction::Sin,
        HostFunction::Cos,
        HostFunction::BinaryScale,
    ];
    let mut tests = vec![HostTest::EvenBinaryScaleIsOne, HostTest::BelowMargin];
    for rule in RULES {
        functions.extend((0..2).map(|order| HostFunction::Outer { rule, order }));
        tests.push(HostTest::Defined(rule));
    }
    for function in functions {
        cases.push((
            format!("{function:?}"),
            one(ScalarOp::Host { function, arg: 0 }),
        ));
    }
    for test in tests {
        cases.push((
            format!("{test:?}"),
            asked(ScalarOp::HostTest { test, arg: 0 }),
        ));
    }
    cases
        .into_iter()
        .enumerate()
        .map(|(at, (name, ops))| {
            let inputs = if matches!(ops[1], ScalarOp::Input(1)) {
                2
            } else {
                1
            };
            let mut numbers_ = numbers(count, at as u64);
            let points = numbers_.len();
            if inputs == 2 {
                let mut second = numbers(count, 1000 + at as u64);
                second.rotate_left(17);
                numbers_.extend(second);
            }
            Case {
                name,
                program: ScalarProgram {
                    inputs,
                    outputs: vec![ops.len() as u32 - 1],
                    ops,
                },
                inputs: numbers_,
                points,
            }
        })
        .collect()
}

/// The points of `rows`, input by input.
fn by_input(rows: &[Vec<f64>]) -> Vec<f64> {
    (0..rows[0].len())
        .flat_map(|input| rows.iter().map(move |row| row[input]))
        .collect()
}

/// The recorded one-compartment step: every arm's program at points of every arm.
pub fn steps(points: usize) -> Vec<Case> {
    const ARMS: [([f64; 6], f64); 5] = [
        ([12.0, 40.0, 0.0, 2.0, 10.0, 1.5], 1.5),
        ([12.0, 40.0, 0.0, 2.0, 10.0, 0.25], 1.5),
        ([12.0, 40.0, 3.0, 2.0, 10.0, 1.5], 0.75),
        ([12.0, 40.0, 3.0, 2.0, 10.0, 1.5], 0.0),
        ([-0.0, 40.0, 0.0, 2.0, 10.0, 1.5], 1.5),
    ];
    let mut cases = Vec::new();
    for order in [
        StepOrder::First(0),
        StepOrder::First(3),
        StepOrder::First(6),
        StepOrder::Second(3),
    ] {
        for depot in [true, false] {
            let step = OneCompartmentStep::new(order, depot).unwrap();
            let at = |arm: usize, moved: f64, stream: &mut Stream| {
                let (values, interval) = ARMS[arm];
                let mut carrier = |value: f64, constant: bool| {
                    let mut out = vec![value];
                    out.extend((1..step.entries()).map(|_| {
                        if constant {
                            0.0
                        } else {
                            stream.unit() - 0.5
                        }
                    }));
                    out
                };
                let amounts = [
                    carrier(values[0], false),
                    carrier(values[1] * moved, false),
                    carrier(values[2], true),
                ]
                .concat();
                let mut parameters =
                    [carrier(values[3] * moved, false), carrier(values[4], false)].concat();
                if depot {
                    parameters.extend(carrier(values[5], false));
                }
                let mut out = step.rates(&parameters);
                out.push(interval);
                out.extend(amounts);
                out
            };
            for arm in 0..ARMS.len() {
                let mut stream = Stream(arm as u64);
                let (program, _) = step.record(&at(arm, 1.0, &mut stream)).unwrap();
                let rows: Vec<_> = (0..points)
                    .map(|point| {
                        let moved = 0.5 + stream.unit();
                        at(point % ARMS.len(), moved, &mut stream)
                    })
                    .collect();
                cases.push(Case {
                    name: format!("step {order:?} depot {depot} arm {arm}"),
                    program,
                    inputs: by_input(&rows),
                    points,
                });
            }
        }
    }
    cases
}

pub fn packages() -> Vec<PathBuf> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut directories: Vec<_> = std::fs::read_dir(root.join("validation"))
        .unwrap()
        .map(|entry| entry.unwrap().path().join("fixtures"))
        .chain(std::iter::once(root.join("fixtures")))
        .filter(|directory| directory.is_dir())
        .collect();
    directories.sort();
    let mut paths: Vec<PathBuf> = Vec::new();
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

/// The tape of every `generic_ode` package at each width, at `points` points.
pub fn tapes(widths: &[usize], points: usize) -> Vec<Case> {
    let mut cases = Vec::new();
    for path in packages() {
        let Some(plan) = load_model_package(&std::fs::read(&path).unwrap())
            .ok()
            .and_then(|loaded| loaded.package.compile().ok())
        else {
            continue;
        };
        let Some((fixed, random, state)) = plan.ode_tape_leaf_ids() else {
            continue;
        };
        let name = path
            .iter()
            .rev()
            .take(3)
            .map(|part| part.to_string_lossy())
            .collect::<Vec<_>>();
        let name = format!("{}/{}", name[2], name[0]);
        let salt = name.bytes().fold(0xCBF2_9CE4_8422_2325, |hash: u64, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01B3)
        });
        for &width in widths {
            let entries = width + 1;
            let leaves = fixed.len() + random.len() + state.len();
            let mut stream = Stream(salt);
            let rows: Vec<Vec<f64>> = (0..points.max(12))
                .map(|_| {
                    (0..leaves * entries)
                        .map(|index| {
                            let unit = stream.unit();
                            if index % entries == 0 {
                                0.25 + 2.5 * unit
                            } else {
                                unit - 0.5
                            }
                        })
                        .collect()
                })
                .collect();
            // A drawn point may lie outside a function's domain: the first inside it is recorded.
            let (program, _) = rows
                .iter()
                .find_map(|row| {
                    let (a, rest) = row.split_at(fixed.len() * entries);
                    let (b, c) = rest.split_at(random.len() * entries);
                    plan.ode_tape_record(width, a, b, c).ok()
                })
                .unwrap_or_else(|| panic!("{name}: no point records"));
            cases.push(Case {
                name: format!("tape {name} width {width}"),
                program,
                inputs: by_input(&rows),
                points: rows.len(),
            });
        }
    }
    cases
}

/// Whether two results are the same number: the same bits, any NaN standing for every other
/// (which NaN an operation returns is the processor's choice, not the engine's contract).
pub fn same(found: f64, expected: f64) -> bool {
    found.to_bits() == expected.to_bits() || (found.is_nan() && expected.is_nan())
}

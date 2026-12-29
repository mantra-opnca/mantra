//! The contracted adjoint over the random effects (issue #480) as source text and arrays.
//! What launches them is [`Launcher`]'s: the device, or in the test the host's C compiler.

use std::fmt::Write;

use mantra_engine::contracted_adjoint::batch::effects::{
    contracted_entries, eta_entries, EffectsGiven, EffectsLanes, EffectsScore, EffectsSwept,
};
use mantra_engine::contracted_adjoint::batch::{SweepProblem, SweepReadout};
use mantra_model::SweepProgram;

use crate::emit::{literal, EmitRefusal};
use crate::gradient_lanes::{pack, Packed, KEPT_FULL};
use crate::ode::{drive, solver};
use crate::ode_lanes::{why, DONE, NO_ARM};
use crate::sweep::{self, Room, JETS};

const ETA_JETS: &str = include_str!("effects.h");
const EFFECTS_DRIVE: &str = include_str!("effects_drive.h");

/// The names of `effects.h`, and of what is written over it, with what each stands for.
const RENAMED: [(&str, &str); 13] = [
    ("Jet", "Eta"),
    ("jet_of", "eta_of"),
    ("jet_add", "eta_add"),
    ("jet_subtract", "eta_subtract"),
    ("jet_scaled", "eta_scaled"),
    ("jet_load", "eta_load"),
    ("jet_store", "eta_store"),
    ("jet_multiply", "eta_multiply"),
    ("jet_unary", "eta_unary"),
    ("jet_binary", "eta_binary"),
    ("jet_plus", "eta_plus"),
    ("sweep_point", "eta_point"),
    ("read_out", "eta_read_out"),
];

/// `program`'s walk alone, without its transpose, which the random effects' jets have no form of.
fn walk(name: &str, program: &SweepProgram) -> Result<String, EmitRefusal> {
    let (mut text, _) = sweep::source(name, program, true)?;
    let pull = text.find(&format!("FN_CALLED void {name}_pull("));
    text.truncate(pull.expect("a walk is followed by its transpose"));
    Ok(text)
}

/// The kernel's text for `effects` random effects up to and including `effects_lane`, and the room
/// of the right-hand side's walk.
pub fn source(
    problem: &SweepProblem,
    effects: usize,
    keep_stages: bool,
) -> Result<(String, Room), EmitRefusal> {
    let (eta, contracted) = (eta_entries(effects), contracted_entries(effects));
    let pair = &problem.solve.pair;
    let mut text = solver(&problem.solve, |leaf| problem.leaf(leaf))?;
    let (dynamics, room) = sweep::source("dyn", &problem.dynamics, true)?;
    let mut line = |line: String| writeln!(text, "{line}").expect("a string");
    line(format!(
        "#define SWEEP 1\n#define Q {effects}\n#define ETA_C {eta}\n#define JET_C {contracted}\n\
         #define KEEP_STAGES {}\n#define FIXED {}\n#define DYN_STATES {}\n#define DYN_HELD {}\n\
         #define DYN_JETS {}\n#define DYN_NUMBERS {}\n{JETS}\n{dynamics}",
        u8::from(keep_stages),
        problem.fixed,
        problem.dynamics.state_leaves,
        room.jets,
        room.stage_jets,
        room.stage_numbers,
    ));
    let order = |name: &str, order: &[usize]| {
        let mut out = format!("FN int {name}(int i) {{ switch (i) {{");
        for (leaf, compartment) in order.iter().enumerate() {
            write!(out, "case {leaf}: return {compartment};").expect("a string");
        }
        out + "} return 0; }"
    };
    line(order("order_of", &problem.order));
    // `contracted_adjoint::combine` over either jet: each weight times the step, the stages in turn.
    let stages = pair.stages;
    let rows = || pair.a.iter().chain(std::iter::once(&pair.b)).enumerate();
    let (mut points, mut pulls) = (String::new(), String::new());
    for (stage, row) in rows() {
        write!(points, "case {stage}: ").expect("a string");
        write!(pulls, "case {stage}: ").expect("a string");
        for (j, weight) in row.iter().enumerate().filter(|(_, weight)| **weight != 0.0) {
            let factor = format!("{{const double f=h*{};", literal(*weight));
            write!(
                points,
                "{factor}for(i=0;i<N;i++)out[i]=jet_plus(out[i],f,k[{j}][i]);}}"
            )
            .expect("a string");
            write!(
                pulls,
                "{factor}for(i=0;i<N;i++)k[{j}][i]=jet_plus(k[{j}][i],f,bar[i]);}}"
            )
            .expect("a string");
        }
        points.push_str("break;\n");
        pulls.push_str("break;\n");
    }
    let combined = format!(
        "FN Jet jet_plus(Jet a, double f, Jet b) {{ int i; \
         for (i = 0; i < JET_C; i++) a.v[i] += b.v[i] * f; return a; }}\n\
         FN void sweep_point(int s, double h, const Jet *y, Jet k[S][N], Jet *out) {{ int i;\n\
         for(i=0;i<N;i++)out[i]=y[i];\nswitch (s) {{\n{points}}} }}"
    );
    line(combined.clone());
    line(format!(
        "FN void sweep_pull(int s, double h, const Jet *bar, Jet *y, Jet k[S][N]) {{ int i;\n\
         for(i=0;i<N;i++)y[i]=jet_add(y[i],bar[i]);\nswitch (s) {{\n{pulls}}} }}\n\
         FN void sweep_weights(double theta, double *w) {{ int j; double sum;\n\
         for (j = 0; j < {stages}; j++) w[j] = 0.0;"
    ));
    for (stage, row) in pair.beta.iter().flatten().enumerate() {
        let mut terms = String::from("sum=0.0;");
        for coefficient in row.iter().rev() {
            write!(terms, "sum=(sum+{})*theta;", literal(*coefficient)).expect("a string");
        }
        line(format!("{terms}w[{stage}]=sum;"));
    }
    line("(void)sum; }".into());
    let mut forward = String::from(
        "FN int read_out(int endpoint, const double *leaf, int stride, const double *random, \
         const Jet *state, Jet *prediction) { switch (endpoint) {\n",
    );
    let mut backward = String::from(
        "FN int read_back(int endpoint, const double *leaf, int stride, const double *random, \
         const Jet *state, Jet given, double *total, Jet *bar) { switch (endpoint) {\n",
    );
    let mut walks = String::new();
    for (endpoint, readout) in problem.readouts.iter().enumerate() {
        match readout {
            SweepReadout::Compartment(at) => {
                writeln!(
                    forward,
                    "case {endpoint}: *prediction = state[{at}]; return 1;"
                )
                .expect("a string");
                writeln!(backward, "case {endpoint}: bar[{at}] = given; return 1;")
                    .expect("a string");
            }
            SweepReadout::Walk {
                program,
                order: compartments,
            } => {
                let name = format!("read{endpoint}");
                let (both, room) = sweep::source(&name, program, true)?;
                line(both);
                line(order(&format!("{name}_order"), compartments));
                walks += &walk(&format!("eta_{name}"), program)?;
                let states = program.state_leaves;
                let walked = |of: &str| {
                    format!(
                        "case {endpoint}: {{ double h[{}*JET_C+{}+1], d[{}+1]; Jet s[{}+1], in[{states}+1]; int i;\n\
                         for (i = 0; i < {states}; i++) in[i] = state[{name}_order(i)];\n\
                         if (!{of}_begin(leaf, stride, random, stride, h, 1)) return 0;\n",
                        room.jets, room.numbers, room.stage_numbers, room.stage_jets,
                    )
                };
                writeln!(
                    forward,
                    "{}return eta_{name}_stage(h, 1, in, s, d, prediction); }}",
                    walked(&format!("eta_{name}"))
                )
                .expect("a string");
                write!(
                    backward,
                    "{}{{ double b[{held}*JET_C+1]; Jet t[{}+1], out;\n\
                     if (!{name}_stage(h, 1, in, s, d, &out)) return 0;\n\
                     for (i = 0; i < {held}*JET_C; i++) b[i] = 0.0;\n\
                     for (i = 0; i < {states}; i++) in[i] = jet_of(0.0);\n\
                     {name}_pull(h, 1, s, d, &given, t, b, 1, in);\n\
                     {name}_end(h, 1, b, 1, total, stride, total + (long long)FIXED * JET_C * stride, stride);\n\
                     for (i = 0; i < {states}; i++) {{ int at = {name}_order(i); \
                     bar[at] = jet_add(bar[at], in[i]); }}\n return 1; }} }}\n",
                    walked(&name),
                    room.stage_jets,
                    held = room.jets,
                )
                .expect("a string");
            }
        }
    }
    line(backward + "} return 0; }");
    // The same forms over the random effects' jets.
    line("#undef JET_C\n#define JET_C ETA_C".into());
    for (name, stands_for) in RENAMED {
        line(format!("#define {name} {stands_for}"));
    }
    line(ETA_JETS.into());
    line(walk("eta_dyn", &problem.dynamics)?);
    line(walks);
    line(combined);
    line(forward + "} return 0; }");
    for (name, _) in RENAMED {
        line(format!("#undef {name}"));
    }
    line(format!("#undef JET_C\n#define JET_C {contracted}"));
    text.push_str(&drive());
    text.push_str(EFFECTS_DRIVE);
    Ok((text, room))
}

/// The parameters of `run` around `effects_lane`, one lane of `active` each.
pub const PARAMETERS: &str =
    "const Op *ops, const Back *backs, const int *ranges, const double *times, const int *reads, \
     const int *schedule, LaneState *states, SweepState *sweeps, int *steps, double *pool, \
     const int *parts, const int *active, int count, int lanes, int capacity, int back, int attempts";
pub const CALL: &str =
    "effects_lane(active[at], ops, backs, ranges, times, reads, schedule, states, sweeps, steps, \
     pool, parts, lanes, capacity, back, attempts)";

/// The places in the pool of what a lane has there: `effects_drive.h`'s parts in its order.
const HOST_FIRST: std::ops::Range<usize> = 0..5;
const HOST_SECOND: std::ops::Range<usize> = 5..13;
const HANDED: usize = 10;
const BAR: usize = 11;
const TOTAL: usize = 12;
const PREDICTION: usize = 13;
/// `effects_drive.h`'s `CLOSE`.
const CLOSE: i32 = 11;

/// A batch's arrays: `gradient_lanes`' own, and one pool of numbers, strided by the lanes.
pub struct Batch {
    pub packed: Packed,
    pub capacity: usize,
    /// Where each part begins in a lane's row, and at the end the row's width.
    parts: Vec<usize>,
    pub steps: usize,
    /// The jets a lane's resets restore.
    restored: usize,
    closes: bool,
}

impl Batch {
    fn new(
        problem: &SweepProblem,
        room: Room,
        lanes: &EffectsLanes,
        places: &[usize],
        capacity: usize,
        keep_stages: bool,
    ) -> Self {
        let packed = pack(problem, &lanes.lanes, places, None, room);
        let of = packed.room;
        let n = of.compartments;
        let leaves = problem.fixed + problem.random;
        let (effects, eta, contracted) = (
            lanes.effects,
            eta_entries(lanes.effects),
            contracted_entries(lanes.effects),
        );
        let state = n * eta;
        let kept = state + 2 + usize::from(keep_stages) * problem.solve.pair.stages * state;
        let widths = [
            leaves,
            3 * n,
            state,
            problem.random * eta,
            (of.amounts - n) * eta,
            of.targets * contracted,
            of.targets,
            problem.random * contracted,
            effects * effects,
            effects * effects,
            n * contracted,
            n * contracted,
            leaves * contracted,
            of.targets * eta,
            state,
            room.jets * eta + room.numbers,
            room.jets * contracted + room.numbers,
            room.jets * contracted,
            of.targets * state,
            of.replaced,
            capacity * kept,
        ];
        let mut parts = vec![0];
        for width in widths {
            parts.push(parts[parts.len() - 1] + width);
        }
        Self {
            steps: of.runs.max(1),
            restored: of.amounts - n,
            closes: lanes.closes,
            packed,
            capacity,
            parts,
        }
    }

    /// A lane's row, in numbers.
    pub fn width(&self) -> usize {
        self.parts[self.parts.len() - 1]
    }

    /// The parts' places, the row's width, and whether a lane stops at a reset for the host.
    pub fn parts(&self) -> Vec<i32> {
        let places = self.parts.iter().map(|&at| at as i32);
        places.chain([i32::from(self.closes)]).collect()
    }

    fn numbers(&self, parts: std::ops::Range<usize>) -> std::ops::Range<usize> {
        self.parts[parts.start] * self.packed.lanes..self.parts[parts.end] * self.packed.lanes
    }
}

/// Lanes' rows as columns of the lanes, on every thread.
fn columns(rows: &[Vec<f64>], width: usize) -> Vec<f64> {
    mantra_exec::map_indexed(mantra_exec::Axis::Point, width, |at| {
        rows.iter().map(|row| row[at]).collect::<Vec<f64>>()
    })
    .concat()
}

/// One lane's numbers of columns of the lanes.
fn row(columns: &[f64], lanes: usize, lane: usize) -> Vec<f64> {
    columns.iter().skip(lane).step_by(lanes).copied().collect()
}

/// What holds a batch's arrays and launches the kernel over them.
pub trait Launcher {
    /// Takes the arrays; the pool's numbers are not cleared.
    fn load(&mut self, batch: &Batch) -> Result<(), String>;
    fn write(&mut self, from: usize, numbers: &[f64]) -> Result<(), String>;
    fn read(&mut self, range: std::ops::Range<usize>) -> Result<Vec<f64>, String>;
    /// Launches one half until none of its lanes runs; `packed`'s states and sweeps are the
    /// batch's before and after. The launches.
    fn run(&mut self, packed: &mut Packed, back: bool) -> Result<usize, String>;
}

/// Where a batch's time went, in seconds, and its launches forward and back.
#[derive(Debug, Clone, Default)]
pub struct Phases {
    pub pack: f64,
    pub up: f64,
    pub forward: f64,
    pub score: f64,
    pub back: f64,
    pub down: f64,
    pub launches: [usize; 2],
    /// The lanes run and the room for steps they last had, and the numbers of a lane's row.
    pub lanes: usize,
    pub capacity: usize,
    pub width: usize,
}

/// The lanes of `lanes` at the launcher, as many at once as `numbers` hold. Lanes that outgrow
/// `capacity` run again with twice the room.
#[allow(clippy::too_many_arguments)]
pub fn sweep(
    launcher: &mut dyn Launcher,
    problem: &SweepProblem,
    room: Room,
    lanes: &EffectsLanes,
    score: &EffectsScore<'_>,
    capacity: &mut usize,
    keep_stages: bool,
    numbers: usize,
    phases: &mut Phases,
) -> Result<Vec<Result<EffectsSwept, String>>, String> {
    let count = lanes.lanes.schedule.len();
    let mut results: Vec<Result<EffectsSwept, String>> = vec![Err("not run".into()); count];
    let mut waiting: Vec<usize> = (0..count).collect();
    phases.lanes += count;
    while !waiting.is_empty() {
        let one = Batch::new(problem, room, lanes, &waiting[..1], *capacity, keep_stages).width();
        let fit = numbers / one;
        if fit == 0 {
            for at in waiting {
                results[at] = Err("more steps than are kept".into());
            }
            break;
        }
        let mut outgrown = Vec::new();
        for places in waiting.chunks(fit) {
            let mut clock = std::time::Instant::now();
            let mut lap = || std::mem::replace(&mut clock, std::time::Instant::now()).elapsed();
            let mut batch = Batch::new(problem, room, lanes, places, *capacity, keep_stages);
            let across = batch.packed.lanes;
            let n = batch.packed.room.compartments;
            let eta = eta_entries(lanes.effects);
            let start: Vec<Vec<f64>> = places
                .iter()
                .map(|&at| {
                    let mut row = [lanes.start[at].as_slice(), &lanes.random[at]].concat();
                    row.extend_from_slice(&lanes.restored[at]);
                    // A lane with fewer resets reads none of the rest.
                    row.resize((n + problem.random + batch.restored) * eta, 0.0);
                    row
                })
                .collect();
            let mut first = batch.packed.leaves.clone();
            first.extend_from_slice(&batch.packed.saved);
            first.extend(columns(&start, (n + problem.random + batch.restored) * eta));
            phases.pack += lap().as_secs_f64();
            launcher.load(&batch)?;
            let range = batch.numbers(HOST_FIRST);
            assert_eq!(range.len(), first.len());
            launcher.write(range.start, &first)?;
            phases.up += lap().as_secs_f64();
            phases.launches[0] += launcher.run(&mut batch.packed, false)?;
            phases.forward += lap().as_secs_f64();
            let predictions = launcher.read(batch.numbers(PREDICTION..PREDICTION + 1))?;
            phases.down += lap().as_secs_f64();
            let indices: Vec<usize> = (0..across).collect();
            let given: Vec<Option<EffectsGiven>> =
                mantra_exec::map(mantra_exec::Axis::Point, &indices, |&lane| {
                    (batch.packed.states[lane].status() == DONE)
                        .then(|| (score.score)(places[lane], &row(&predictions, across, lane)))?
                });
            let targets = batch.packed.room.targets;
            let width = batch.parts[HOST_SECOND.end] - batch.parts[HOST_SECOND.start];
            let second: Vec<Vec<f64>> = given
                .iter()
                .map(|given| {
                    let Some(given) = given else {
                        return vec![0.0; width];
                    };
                    let contracted = contracted_entries(lanes.effects);
                    let of = |target: usize| given.given.get(target).and_then(Option::as_ref);
                    let mut row: Vec<f64> = (0..targets)
                        .flat_map(|target| match of(target) {
                            Some(given) => given.clone(),
                            None => vec![0.0; contracted],
                        })
                        .collect();
                    row.extend((0..targets).map(|target| f64::from(of(target).is_some())));
                    row.extend(&given.random);
                    row.extend(&given.directions);
                    row.extend(&given.square);
                    // What the sweep adds to begins at zero.
                    debug_assert_eq!(
                        row.len(),
                        batch.parts[HANDED] - batch.parts[HOST_SECOND.start]
                    );
                    row.resize(width, 0.0);
                    row
                })
                .collect();
            let second = columns(&second, width);
            // The lanes with no score stay where they ended.
            let scored: Vec<_> = given
                .iter()
                .map(|given| given.as_ref().map(|_| Vec::new()))
                .collect();
            batch.packed.turn(&lanes.lanes, &scored);
            phases.score += lap().as_secs_f64();
            launcher.write(batch.numbers(HOST_SECOND).start, &second)?;
            phases.up += lap().as_secs_f64();
            phases.launches[1] += launcher.run(&mut batch.packed, true)?;
            phases.back += lap().as_secs_f64();
            let mut ended = launcher.read(batch.numbers(BAR..TOTAL + 1))?;
            phases.down += lap().as_secs_f64();
            let states = n * contracted_entries(lanes.effects) * across;
            // The lanes that stand at a reset: the host adds its amounts' transpose to the leaves'
            // cotangents as they are there, and the lanes go on. One whose transpose fails stays.
            let mut unclosed = vec![false; across];
            loop {
                let stands =
                    |lane: &usize| batch.packed.states[*lane].status() == CLOSE && !unclosed[*lane];
                let standing: Vec<usize> = indices.iter().copied().filter(stands).collect();
                if standing.is_empty() {
                    break;
                }
                let (bar, total) = ended.split_at_mut(states);
                let closed = mantra_exec::map(mantra_exec::Axis::Point, &standing, |&lane| {
                    let mut leaves = row(total, across, lane);
                    let passed = (score.close)(places[lane], &row(bar, across, lane), &mut leaves)?;
                    Some((passed, leaves))
                });
                for (&lane, closed) in standing.iter().zip(closed) {
                    let Some((passed, leaves)) = closed else {
                        unclosed[lane] = true;
                        continue;
                    };
                    for (at, number) in leaves.into_iter().enumerate() {
                        total[at * across + lane] = number;
                    }
                    batch.packed.pass_resets(lane, passed);
                }
                phases.score += lap().as_secs_f64();
                let from = batch.numbers(TOTAL..TOTAL + 1).start;
                launcher.write(from, &ended[states..])?;
                phases.up += lap().as_secs_f64();
                phases.launches[1] += launcher.run(&mut batch.packed, true)?;
                phases.back += lap().as_secs_f64();
                ended = launcher.read(batch.numbers(BAR..TOTAL + 1))?;
                phases.down += lap().as_secs_f64();
            }
            let (bar, total) = ended.split_at(states);
            for (lane, &at) in places.iter().enumerate() {
                results[at] = match batch.packed.states[lane].status() {
                    DONE if given[lane].is_some() => Ok(EffectsSwept {
                        leaves: row(total, across, lane),
                        start: row(bar, across, lane),
                    }),
                    DONE => Err("the records have no score at the predictions".into()),
                    KEPT_FULL => {
                        outgrown.push(at);
                        Err("more steps than are kept".into())
                    }
                    NO_ARM => Err("no recorded path of the right-hand side".into()),
                    CLOSE => Err("a reset's amounts have no transpose at the lane".into()),
                    10 => Err("the sweep's right-hand side or a read-out took another path".into()),
                    other => Err(why(other).into()),
                };
            }
            phases.pack += lap().as_secs_f64();
            (phases.capacity, phases.width) = (batch.capacity, batch.width());
        }
        if !outgrown.is_empty() {
            *capacity *= 2;
        }
        waiting = outgrown;
    }
    Ok(results)
}

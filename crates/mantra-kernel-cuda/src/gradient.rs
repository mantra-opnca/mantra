//! The checkpointed adjoint on an explicit pair as source text (issue #484): the value solver of
//! [`crate::ode`] with the sweep's hooks, the transposed right-hand side and read-outs of
//! [`crate::sweep`], and `gradient_drive.h`'s port of the engine's sweep over them.

use std::fmt::Write;

use mantra_engine::contracted_adjoint::batch::{SweepProblem, SweepReadout};

use crate::emit::{body, literal, EmitRefusal};
use crate::ode::{drive, solver};
use crate::sweep::{self, JETS};

const SWEEP_DRIVE: &str = include_str!("gradient_drive.h");

/// The source of `problem`'s forward and backward passes, `math.h` first, up to and including
/// `run_lane`; and the jets a lane holds for the right-hand side's walk, with the
/// numbers beside them.
pub fn source(problem: &SweepProblem) -> Result<(String, sweep::Room), EmitRefusal> {
    let pair = &problem.solve.pair;
    let mut text = solver(&problem.solve, |leaf| problem.leaf(leaf))?;
    let (dynamics, room) = sweep::source("dyn", &problem.dynamics, false)?;
    let mut line = |line: String| writeln!(text, "{line}").expect("a string");
    line(format!(
        "#define SWEEP 1\n#define JET_C 1\n#define FIXED {}\n#define DYN_STATES {}\n\
         #define DYN_HELD {}\n#define DYN_JETS {}\n#define DYN_NUMBERS {}\n{JETS}\n{dynamics}",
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
    let mut forward = String::from(
        "FN int read_out(int endpoint, const double *leaf, int stride, const Jet *state, \
         Jet *prediction) { switch (endpoint) {\n",
    );
    let mut backward = String::from(
        "FN int read_back(int endpoint, const double *leaf, int stride, const Jet *state, \
         Jet given, double *total, Jet *bar) { switch (endpoint) {\n",
    );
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
                let (walk, room) = sweep::source(&name, program, false)?;
                line(walk);
                line(order(&format!("{name}_order"), compartments));
                let states = program.state_leaves;
                let walked = format!(
                    "case {endpoint}: {{ double h[{}+1], d[{}+1]; Jet s[{}+1], in[{states}+1]; int i;\n\
                     for (i = 0; i < {states}; i++) in[i] = state[{name}_order(i)];\n\
                     if (!{name}_begin(leaf, stride, leaf + (long long)FIXED * stride, stride, h, 1)) return 0;\n",
                    room.jets + room.numbers,
                    room.stage_numbers,
                    room.stage_jets,
                );
                writeln!(
                    forward,
                    "{walked}return {name}_stage(h, 1, in, s, d, prediction); }}"
                )
                .expect("a string");
                write!(
                    backward,
                    "{walked}{{ double b[{}+1]; Jet t[{}+1], out;\n\
                     if (!{name}_stage(h, 1, in, s, d, &out)) return 0;\n\
                     for (i = 0; i < {}; i++) b[i] = 0.0;\n\
                     for (i = 0; i < {states}; i++) in[i] = jet_of(0.0);\n\
                     {name}_pull(h, 1, s, d, &given, t, b, 1, in);\n\
                     {name}_end(h, 1, b, 1, total, stride, total + (long long)FIXED * stride, stride);\n\
                     for (i = 0; i < {states}; i++) {{ int at = {name}_order(i); \
                     bar[at] = jet_add(bar[at], in[i]); }}\n return 1; }} }}\n",
                    room.jets, room.stage_jets, room.jets,
                )
                .expect("a string");
            }
        }
    }
    let (mut terms, mut parameters) = (String::new(), String::new());
    for (endpoint, law) in problem.laws.iter().enumerate() {
        let Some(law) = law else { continue };
        line(body(
            format!(
                "FN int record_term{endpoint}(double number, double prediction, \
                 const double *scales, double *out) {{\nint stop=0;\n"
            ),
            &law.term,
            |input| match input {
                0 => "number".into(),
                1 => "prediction".into(),
                scale => format!("scales[{}]", scale - 2),
            },
            |output| format!("out[{output}]"),
        )?);
        writeln!(
            terms,
            "case {endpoint}: return record_term{endpoint}(number, prediction, scales, out);"
        )
        .expect("a string");
        for (scale, parameter) in law.parameters.iter().enumerate() {
            writeln!(
                parameters,
                "if (endpoint == {endpoint} && scale == {scale}) return {parameter};"
            )
            .expect("a string");
        }
    }
    line(format!(
        "#define RESIDUAL {}\nFN int parameter_of(int endpoint, int scale) {{\n{parameters}return -1; }}\n\
         FN int record_term(int endpoint, double number, double prediction, const double *scales, \
         double *out) {{ switch (endpoint) {{\n{terms}}} return 0; }}",
        problem.residual,
    ));
    line(forward + "} return 0; }");
    line(backward + "} return 0; }");
    // `contracted_adjoint::combine` and its transpose: each weight times the step, the stages in
    // turn, one whose weight is zero left out.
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
    line(format!(
        "FN Jet jet_plus(Jet a, double f, Jet b) {{ int i; \
         for (i = 0; i < JET_C; i++) a.v[i] += b.v[i] * f; return a; }}\n\
         FN void sweep_point(int s, double h, const Jet *y, Jet k[S][N], Jet *out) {{ int i;\n\
         for(i=0;i<N;i++)out[i]=y[i];\nswitch (s) {{\n{points}}} }}\n\
         FN void sweep_pull(int s, double h, const Jet *bar, Jet *y, Jet k[S][N]) {{ int i;\n\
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
    text.push_str(&drive());
    text.push_str(SWEEP_DRIVE);
    Ok((text, room))
}

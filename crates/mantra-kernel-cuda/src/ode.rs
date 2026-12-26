//! A batch of explicit `generic_ode` solves as source text (issues #425, #88): the recorded
//! right-hand side and the pair's combinations written out, over `ode_drive.h`'s port of the
//! engine's own drive. As with [`crate::emit`], the text is C that is also CUDA C++.

use std::fmt::Write;

use mantra_engine::ode_batch::records::{OdeScoring, ReadOut};
use mantra_engine::ode_batch::OdeBatchProblem;

use crate::emit::{body, literal, EmitRefusal, MATH};

const DRIVE: &str = include_str!("ode_drive.h");
/// What `ode_drive.h` includes under SCORE.
const RECORDS: &str = include_str!("records.h");

/// The solver of `problem`, `math.h` first, up to and including `advance`.
pub fn source(problem: &OdeBatchProblem) -> Result<String, EmitRefusal> {
    Ok(solver(problem, |leaf| leaf)? + &drive())
}

/// The solver of `problem` with its lanes' records scored by `scoring`, up to and including
/// `score_lane`.
pub fn score_source(
    problem: &OdeBatchProblem,
    scoring: &OdeScoring,
) -> Result<String, EmitRefusal> {
    let mut text = solver(problem, |leaf| leaf)?;
    text.push_str("#define SCORE\n");
    let mut reads = String::from(
        "FN_CALLED int read_out(int endpoint, const double *leaf, int stride, const double *y, \
         double *out) {\nswitch (endpoint) {\n",
    );
    for (endpoint, (read, _, _)) in scoring.endpoints.iter().enumerate() {
        match read {
            ReadOut::Compartment(at) => writeln!(
                reads,
                "case {endpoint}: *out = y[{}]; return 1;",
                at * problem.entries
            )
            .expect("a string"),
            ReadOut::Output(output) => {
                writeln!(reads, "case {endpoint}:").expect("a string");
                for (at, path) in output.paths.iter().enumerate() {
                    let name = format!("read{endpoint}_{at}");
                    text.push_str(&body(
                        format!(
                            "FN int {name}(const double *leaf, int stride, const double *y, \
                             double *out) {{\nint stop=0;\n"
                        ),
                        path,
                        |input| match (input as usize).checked_sub(output.leaves) {
                            None => format!("leaf[{}*stride]", output.first_leaf + input as usize),
                            Some(state) => {
                                format!("y[{}]", output.state_compartments[state] * problem.entries)
                            }
                        },
                        |output| format!("out[{output}]"),
                    )?);
                    writeln!(reads, "if ({name}(leaf, stride, y, out)) return 1;")
                        .expect("a string");
                }
                reads.push_str("return 0;\n");
            }
        }
    }
    text.push_str(&reads);
    text.push_str("}\nreturn 0;\n}\n");
    let terms = scoring.endpoints.iter().map(|(_, _, terms)| terms);
    text.push_str(&crate::value::terms(terms)?);
    text.push_str(&DRIVE.replace("#include_records", RECORDS));
    Ok(text)
}

/// `ode_drive.h` with no records to score.
pub(crate) fn drive() -> String {
    DRIVE.replace("#include_records\n", "")
}

/// What [`DRIVE`] reads of `problem`, `math.h` first; `place` is where an arm's leaf stands among a
/// lane's.
pub(crate) fn solver(
    problem: &OdeBatchProblem,
    place: impl Fn(usize) -> usize,
) -> Result<String, EmitRefusal> {
    let pair = &problem.pair;
    let (n, entries, stages) = (problem.compartments, problem.entries, pair.stages);
    let mut text = format!(
        "{MATH}\n#define N {n}\n#define E {entries}\n#define W {}\n#define S {stages}\n\
         #define BUDGET {}\n#define RTOL {}\n#define SAME_AS_LAST {}\n#define CONTINUOUS {}\n\
         #define EXPONENT {}\n",
        n * entries,
        problem.step_budget,
        literal(problem.relative_tolerance),
        u8::from(pair.first_same_as_last),
        u8::from(pair.beta.is_some()),
        literal(pair.error_exponent),
    );
    let mut line = |line: String| writeln!(text, "{line}").expect("a string");
    // Each arm is the walk's bits where its guards hold and no answer where one does not.
    for (at, arm) in problem.arms.iter().enumerate() {
        line(body(
            format!(
                "FN int arm{at}(const double *leaf, int stride, const double *y, double *out) {{\n\
                 int stop=0;\n"
            ),
            arm,
            |input| {
                let input = input as usize;
                match input.checked_sub(problem.leaves) {
                    None => format!("leaf[{}*stride]", place(input)),
                    Some(state) => {
                        let compartment = problem.state_compartments[state / entries];
                        format!("y[{}]", compartment * entries + state % entries)
                    }
                }
            },
            |output| format!("out[{output}]"),
        )?);
    }
    line(
        "FN_CALLED int rhs(const double *leaf, int stride, const double *y, double *out) {".into(),
    );
    for at in 0..problem.arms.len() {
        line(format!("if (arm{at}(leaf, stride, y, out)) return 1;"));
    }
    line("return 0;\n}".into());
    // `explicit_flat::combine`: each weight times the step, then the stages left to right.
    let combination = |weights: &[f64]| {
        let used: Vec<usize> = (0..weights.len()).filter(|&j| weights[j] != 0.0).collect();
        let mut out = String::from("{");
        for &j in &used {
            write!(out, "const double f{j}=h*{};", literal(weights[j])).expect("a string");
        }
        out.push_str("int i;for(i=0;i<W;i++){double s=y[i];");
        for j in used {
            write!(out, "s+=k[{j}][i]*f{j};").expect("a string");
        }
        out + "out[i]=s;}}"
    };
    const SIGNATURE: &str = "double h, const double *y, double k[S][W], double *out";
    line(format!(
        "FN void stage_point(int s, {SIGNATURE}) {{ switch (s) {{"
    ));
    for stage in 1..stages {
        line(format!(
            "case {stage}: {} break;",
            combination(&pair.a[stage])
        ));
    }
    line("} }".into());
    line(format!(
        "FN void new_state({SIGNATURE}) {}",
        combination(&pair.b)
    ));
    line("FN double estimate(double h, double k[S][W], int at) { double sum=0.0;".into());
    for (stage, weight) in pair.d.iter().enumerate() {
        line(format!("sum+=h*{}*k[{stage}][at];", literal(*weight)));
    }
    line("return sum; }".into());
    line(format!("FN void interpolate(double theta, {SIGNATURE}) {{"));
    if let Some(continuous) = &pair.beta {
        line("double w[S], power, sum; int i, j;".into());
        for (stage, row) in continuous.iter().enumerate() {
            let mut terms = String::from("power=theta;sum=0.0;");
            for coefficient in row {
                write!(terms, "sum+={}*power;power*=theta;", literal(*coefficient))
                    .expect("a string");
            }
            line(format!("{terms}w[{stage}]=sum;"));
        }
        line("for(i=0;i<W;i++)out[i]=y[i];".into());
        line("for(j=0;j<S;j++)if(w[j]!=0.0){const double f=h*w[j];for(i=0;i<W;i++)out[i]+=k[j][i]*f;}".into());
    }
    line("}".into());
    line("FN double atol_of(int i) { switch (i) {".into());
    for (compartment, tolerance) in problem.absolute_tolerances.iter().enumerate() {
        line(format!(
            "case {compartment}: return {};",
            literal(*tolerance)
        ));
    }
    line("} return 0.0; }".into());
    Ok(text)
}

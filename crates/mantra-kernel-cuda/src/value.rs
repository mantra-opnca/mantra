//! A batch of whole items (`mantra_engine::value_batch`, issue #480) as source text: the recorded
//! programs written out, and `value_drive.h`'s event loop over them. As with [`crate::emit`], the
//! text is C that is also CUDA C++.

use mantra_engine::ode_batch::records::LawTerms;
use mantra_engine::value_batch::ValueProblem;
use mantra_model::lanes::recorded::ScalarProgram;

use crate::emit::{body, function_source, EmitRefusal, MATH};

const DRIVE: &str = include_str!("value_drive.h");

/// The source of `problem`, `math.h` first, up to and including `value_item`.
pub fn source(problem: &ValueProblem) -> Result<String, EmitRefusal> {
    let step = &problem.step;
    let mut text = format!(
        "{MATH}\n#define P {}\n#define R {}\n#define C {}\n#define F {}\n",
        problem.parameter_count(),
        problem.rate_count(),
        step.carried(),
        problem.fixed,
    );
    for (at, path) in problem.individual.iter().enumerate() {
        text.push_str(&body(
            format!(
                "FN int path{at}(const double *fixed, const double *effects, double *out) {{\n\
                 int stop=0;\n"
            ),
            path,
            |input| match (input as usize).checked_sub(problem.fixed) {
                None => format!("fixed[{input}]"),
                Some(random) => format!("effects[{}]", problem.random[random]),
            },
            |output| format!("out[{output}]"),
        )?);
    }
    text.push_str("FN int path(const double *fixed, const double *effects, double *out) {\n");
    for at in 0..problem.individual.len() {
        text.push_str(&format!("if (path{at}(fixed, effects, out)) return 1;\n"));
    }
    text.push_str("return 0;\n}\n");
    text.push_str(&function_source("rates", &problem.rates)?);
    text.push_str(&function_source("early", &step.early)?);
    let inputs = step.early.inputs;
    text.push_str(&body(
        "FN int late(const double *at, const double *kept, double *out) {\nint stop=0;\n".into(),
        &step.late,
        |input| match (input as usize).checked_sub(inputs) {
            None => format!("at[{input}]"),
            Some(kept) => format!("kept[{kept}]"),
        },
        |output| format!("out[{output}]"),
    )?);
    text.push_str(&function_source("read_out", &problem.read_out)?);
    text.push_str(&terms(problem.terms.iter().map(|(_, terms)| terms))?);
    text.push_str(DRIVE);
    Ok(text)
}

/// `term`, each endpoint's residual term by its programs, of an observation and of one below a
/// limit.
pub(crate) fn terms<'a>(
    endpoints: impl Iterator<Item = &'a LawTerms>,
) -> Result<String, EmitRefusal> {
    let programs: Vec<&ScalarProgram> = endpoints.flatten().collect();
    let mut text = String::new();
    for (at, term) in programs.iter().enumerate() {
        text.push_str(&body(
            format!(
                "FN int term{at}(double number, double prediction, const double *scales, \
                 double *out) {{\nint stop=0;\n"
            ),
            term,
            |input| match input {
                0 => "number".into(),
                1 => "prediction".into(),
                scale => format!("scales[{}]", scale - 2),
            },
            |output| format!("out[{output}]"),
        )?);
    }
    text.push_str(
        "FN int term(int endpoint, int below, double number, double prediction, \
         const double *scales, double *out) {\nswitch (2*endpoint+below) {\n",
    );
    for at in 0..programs.len() {
        text.push_str(&format!(
            "case {at}: return term{at}(number, prediction, scales, out);\n"
        ));
    }
    text.push_str("}\nreturn 0;\n}\n");
    Ok(text)
}

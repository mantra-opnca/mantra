//! A batch of whole items (`mantra_engine::value_batch`, issue #480) as source text: the recorded
//! programs written out, and `value_drive.h`'s event loop over them. As with [`crate::emit`], the
//! text is C that is also CUDA C++.

use mantra_engine::ode_batch::records::LawTerms;
use mantra_engine::value_batch::{RecordedSeed, ValueKernel, ValueProblem, ValueSeed};
use mantra_model::lanes::recorded::ScalarProgram;

use crate::emit::{body, function_source, EmitRefusal, MATH};

const DRIVE: &str = include_str!("value_drive.h");

/// How an item ends, as `value_item` returns it.
const ENDS: &str = "enum { VALUE = 0, NO_PATH = 1, UNFINISHED = 2, NO_STEP = 3 };\n";

/// The source of `problem`, `math.h` first, up to and including `value_item`.
pub fn source(problem: &ValueProblem) -> Result<String, EmitRefusal> {
    let kernel = &problem.kernel;
    let mut text = format!(
        "{MATH}\n{ENDS}#define K {}\n#define F {}\n#define ARMS {}\n#define CARRIED {}\n",
        kernel.carriers,
        problem.fixed(),
        kernel.steps.len(),
        kernel.carried(),
    );
    if let Some(inflow) = kernel.inflow {
        text.push_str(&format!("#define INFLOW {inflow}\n"));
    }
    if problem.predictions {
        text.push_str("#define PREDICT\n");
    }
    if let Some(inflow) = kernel.depot_inflow {
        text.push_str(&format!("#define DEPOT_INFLOW {inflow}\n"));
    }
    text.push_str(&match &problem.seed {
        ValueSeed::Recorded(seed) => recorded_seed(seed)?,
        ValueSeed::Given => "FN int seed(const double *fixed, const double *item, double *at) {\n\
             int i;\nfor (i = 0; i < K; i++) at[i] = item[i];\nreturn VALUE;\n}\n"
            .into(),
    });
    text.push_str(&advance(kernel)?);
    text.push_str(&doses(kernel)?);
    for (endpoint, read_out) in kernel.read_outs.iter().enumerate() {
        text.push_str(&function_source(&format!("read_out{endpoint}"), read_out)?);
    }
    text.push_str(
        "FN int read_out(int endpoint, const double *at, double *prediction) {\n\
         switch (endpoint) {\n",
    );
    for endpoint in 0..kernel.read_outs.len() {
        text.push_str(&format!(
            "case {endpoint}: return read_out{endpoint}(at, 1, prediction, 1);\n"
        ));
    }
    text.push_str("}\nreturn 0;\n}\n");
    text.push_str(&terms(problem.terms.iter().map(|(_, terms)| terms))?);
    text.push_str(DRIVE);
    Ok(text)
}

/// `seed` of a recorded seed: the individual parameters by the first path that holds, which
/// must be positive and finite, and the carriers from them.
fn recorded_seed(seed: &RecordedSeed) -> Result<String, EmitRefusal> {
    let mut text = String::new();
    for (at, path) in seed.individual.iter().enumerate() {
        text.push_str(&body(
            format!(
                "FN int path{at}(const double *fixed, const double *effects, double *out) {{\n\
                 int stop=0;\n"
            ),
            path,
            |input| match (input as usize).checked_sub(seed.fixed) {
                None => format!("fixed[{input}]"),
                Some(random) => format!("effects[{}]", seed.random[random]),
            },
            |output| format!("out[{output}]"),
        )?);
    }
    text.push_str(&function_source("carriers", &seed.carriers)?);
    text.push_str(&format!(
        "FN int seed(const double *fixed, const double *item, double *at) {{\n\
         double values[{}];\nint i;\n",
        seed.parameters
    ));
    let paths: Vec<String> = (0..seed.individual.len())
        .map(|at| format!("!path{at}(fixed, item, values)"))
        .collect();
    if paths.is_empty() {
        text.push_str("return NO_PATH;\n}\n");
        return Ok(text);
    }
    text.push_str(&format!(
        "if ({}) return NO_PATH;\n\
         for (i = 0; i < {}; i++)\n\
         if (!(values[i] > 0.0) || !m_finite(values[i])) return UNFINISHED;\n\
         if (!carriers(values, 1, at, 1)) return UNFINISHED;\n\
         return VALUE;\n}}\n",
        paths.join(" && "),
        seed.parameters
    ));
    Ok(text)
}

/// The carriers a step's or a dose's program returned written to `at`, where it reports no
/// error.
fn written(kernel: &ValueKernel) -> String {
    let mut text = format!("if (next[{}] != 0.0) return 0;\n", kernel.state.len());
    for (at, carrier) in kernel.state.iter().enumerate() {
        text.push_str(&format!("at[{carrier}] = next[{at}];\n"));
    }
    text.push_str("return 1;\n");
    text
}

/// `advance`: the step over `at`'s interval by the first arm whose guards hold: 1, 0 where the
/// engine reports an error, and -1 where no arm holds. An arm's early part is run once for an
/// interval and its inflows and kept, held or not.
fn advance(kernel: &ValueKernel) -> Result<String, EmitRefusal> {
    let mut text = String::new();
    let inputs = kernel.carriers + 1;
    for (arm, step) in kernel.steps.iter().enumerate() {
        text.push_str(&function_source(&format!("early{arm}"), &step.early)?);
        text.push_str(&body(
            format!(
                "FN int late{arm}(const double *at, const double *kept, double *out) {{\n\
                 int stop=0;\n"
            ),
            &step.late,
            |input| match (input as usize).checked_sub(inputs) {
                None => format!("at[{input}]"),
                Some(kept) => format!("kept[{kept}]"),
            },
            |output| format!("out[{output}]"),
        )?);
    }
    text.push_str(&format!(
        "FN int advance(double *at, double *kept, int *known) {{\ndouble next[{}];\nint held = 0;\n",
        kernel.state.len() + 1
    ));
    let mut first = 0;
    for (arm, step) in kernel.steps.iter().enumerate() {
        text.push_str(&format!(
            "if (!held) {{\n\
             if (known[{arm}] == 0) known[{arm}] = early{arm}(at, 1, kept + {first}, 1) ? 1 : -1;\n\
             if (known[{arm}] == 1 && late{arm}(at, kept + {first}, next)) held = 1;\n}}\n"
        ));
        first += step.carried();
    }
    text.push_str("if (!held) return -1;\n");
    text.push_str(&written(kernel));
    text.push_str("}\n");
    Ok(text)
}

/// `dose`: an action's program on the carriers and the dose's number.
fn doses(kernel: &ValueKernel) -> Result<String, EmitRefusal> {
    let mut text = String::new();
    let count = kernel.carriers as u32;
    for (action, dose) in &kernel.doses {
        text.push_str(&body(
            format!(
                "FN int dose{action}(const double *at, double number, double *out) {{\n\
                 int stop=0;\n"
            ),
            dose,
            |input| {
                if input == count {
                    "number".into()
                } else {
                    format!("at[{input}]")
                }
            },
            |output| format!("out[{output}]"),
        )?);
    }
    text.push_str(&format!(
        "FN int dose(int action, double *at, double number) {{\ndouble next[{}];\n\
         switch (action) {{\n",
        kernel.state.len() + 1
    ));
    for (action, _) in &kernel.doses {
        text.push_str(&format!(
            "case {action}: if (!dose{action}(at, number, next)) return 0; break;\n"
        ));
    }
    text.push_str("default: return 0;\n}\n");
    text.push_str(&written(kernel));
    text.push_str("}\n");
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

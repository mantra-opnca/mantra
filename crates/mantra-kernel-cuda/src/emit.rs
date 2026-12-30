//! A recorded program as source text (issue #425).
//!
//! One statement per operation, in the program's order. The text is C that is also CUDA C++, so
//! the same function is held to the interpreter's bits by the host's C compiler where there is no
//! device (`tests/host_bits.rs`) and by the device where there is one (`examples/gate.rs`).

use std::fmt::Write;

use mantra_model::lanes::recorded::{HostFunction, HostTest, OuterRule, ScalarOp, ScalarProgram};
use mantra_model::SpecialUnary;

/// The engine's elementary functions as source; every emitted program is compiled after it.
pub const MATH: &str = include_str!("math.h");

/// Why a program has no source. The engine still runs it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EmitRefusal {
    /// The program calls an engine function that has no port in `math.h`.
    Function(HostFunction),
    /// The program asks a question of the engine that has no port.
    Test(HostTest),
}

impl std::fmt::Display for EmitRefusal {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Function(function) => write!(formatter, "{function:?} has no device form"),
            Self::Test(test) => write!(formatter, "the test {test:?} has no device form"),
        }
    }
}

/// `value` as a literal of exactly its bits.
pub(crate) fn literal(value: f64) -> String {
    if value.is_finite() {
        // The shortest decimal that reads back as `value`; both compilers round it correctly.
        format!("({value:?})")
    } else {
        format!("m_double(0x{:016x}ULL)", value.to_bits())
    }
}

fn function(function: HostFunction, x: &str) -> Result<String, EmitRefusal> {
    let refused = Err(EmitRefusal::Function(function));
    let (rule, order) = match function {
        HostFunction::Sin => return Ok(format!("m_sin({x},&stop)")),
        HostFunction::Cos => return Ok(format!("m_cos({x},&stop)")),
        HostFunction::BinaryScale => return Ok(format!("m_binary_scale({x})")),
        HostFunction::Outer { rule, order } => (rule, order),
    };
    Ok(match (rule, order) {
        (OuterRule::Sqrt, 0) => format!("sqrt({x})"),
        (OuterRule::Sqrt, 1) => format!("m_sqrt_slope({x})"),
        (OuterRule::Abs, 0) => format!("m_abs({x})"),
        (OuterRule::Abs, 1) => format!("m_sign({x})"),
        (OuterRule::Asin, 0) => format!("m_asin_rule({x})"),
        (OuterRule::Asin, 1) => format!("m_asin_slope({x})"),
        (OuterRule::Atan, 0) => format!("m_atan({x})"),
        (OuterRule::Atan, 1) => format!("m_atan_slope({x})"),
        (OuterRule::Lgamma, 0) => format!("m_lgamma_rule({x})"),
        (OuterRule::Lgamma, 1) | (OuterRule::Digamma, 0) => format!("m_polygamma_rule(0,{x})"),
        (OuterRule::Digamma, 1) | (OuterRule::Special(SpecialUnary::Trigamma), 0) => {
            format!("m_polygamma_rule(1,{x})")
        }
        (OuterRule::Special(SpecialUnary::Trigamma), 1) => format!("m_polygamma_rule(2,{x})"),
        (OuterRule::Special(SpecialUnary::Log1p), 0) => format!("m_log1p_rule({x})"),
        (OuterRule::Special(SpecialUnary::Log1p), 1) => format!("m_log1p_slope({x})"),
        (OuterRule::Special(SpecialUnary::Erf), 0) => format!("m_erf({x})"),
        (OuterRule::Special(SpecialUnary::Erf), 1) => format!("m_erf_slope({x})"),
        (OuterRule::Special(SpecialUnary::LogNdtr), 0) => format!("m_ln_ndtr({x})"),
        (OuterRule::Special(SpecialUnary::LogNdtr), 1) => format!("m_ln_ndtr_slope({x})"),
        (OuterRule::Special(SpecialUnary::Expm1), 0) => format!("m_expm1({x})"),
        (OuterRule::Special(SpecialUnary::Expm1), 1) => format!("m_exp({x})"),
        (OuterRule::Special(SpecialUnary::Tanh), 0) => format!("m_tanh({x})"),
        (OuterRule::Special(SpecialUnary::Tanh), 1) => format!("m_sech_squared({x})"),
        (OuterRule::Special(SpecialUnary::Softplus), 0) => format!("m_softplus({x})"),
        (OuterRule::Special(SpecialUnary::Softplus), 1) => format!("m_expit({x})"),
        (OuterRule::Special(SpecialUnary::Expit), 0) => format!("m_expit({x})"),
        (OuterRule::Special(SpecialUnary::Expit), 1) => format!("m_expit_slope({x})"),
        _ => return refused,
    })
}

/// The rule's domain, as its sequence in `mantra-model` refuses it. A NaN is inside every one.
fn defined(rule: OuterRule, x: &str) -> String {
    match rule {
        OuterRule::Sqrt => format!("!({x}<0.0)"),
        OuterRule::Asin => format!("!(m_abs({x})>1.0)"),
        OuterRule::Lgamma | OuterRule::Digamma | OuterRule::Special(SpecialUnary::Trigamma) => {
            format!("!({x}<=0.0)")
        }
        OuterRule::Special(SpecialUnary::Log1p) => format!("!({x}<=-1.0)"),
        OuterRule::Abs
        | OuterRule::Atan
        | OuterRule::Special(
            SpecialUnary::Expm1
            | SpecialUnary::Erf
            | SpecialUnary::LogNdtr
            | SpecialUnary::Tanh
            | SpecialUnary::Softplus
            | SpecialUnary::Expit,
        ) => "1".into(),
    }
}

/// `program` as `FN int name(const double *in, int in_stride, double *out, int out_stride)`:
/// input `i` is `in[i * in_stride]`, output likewise. It returns 1 where every guard held and
/// the outputs were written, and 0 otherwise, where the outputs are unspecified.
pub fn function_source(name: &str, program: &ScalarProgram) -> Result<String, EmitRefusal> {
    let text = format!(
        "FN int {name}(const double *in, int in_stride, double *out, int out_stride) {{\nint stop=0;\n"
    );
    body(
        text,
        program,
        |input| format!("in[{input}*in_stride]"),
        |output| format!("out[{output}*out_stride]"),
    )
}

/// The rest of a function whose text so far is `text`, with an `int stop=0` in it: the program's
/// operations with input `i` read at `input(i)` and output `i` written at `output(i)`.
pub(crate) fn body(
    mut text: String,
    program: &ScalarProgram,
    input: impl Fn(u32) -> String,
    output: impl Fn(usize) -> String,
) -> Result<String, EmitRefusal> {
    let v = |at: u32| format!("v{at}");
    for (at, op) in program.ops.iter().enumerate() {
        let value = match *op {
            ScalarOp::Input(index) => input(index),
            ScalarOp::Const(value) => literal(value),
            ScalarOp::Add(x, y) => format!("v{x}+v{y}"),
            ScalarOp::Sub(x, y) => format!("v{x}-v{y}"),
            ScalarOp::Mul(x, y) => format!("v{x}*v{y}"),
            ScalarOp::Div(x, y) => format!("v{x}/v{y}"),
            ScalarOp::Neg(x) => format!("-v{x}"),
            ScalarOp::Exp(x) => format!("m_exp(v{x})"),
            ScalarOp::Ln(x) => format!("m_ln(v{x})"),
            ScalarOp::Squared(x) => format!("v{x}*v{x}"),
            ScalarOp::Abs(x) => format!("m_abs(v{x})"),
            ScalarOp::Select {
                mask,
                when_set,
                otherwise,
            } => format!("v{mask}?v{when_set}:v{otherwise}"),
            ScalarOp::MaskConst(value) => u32::from(value).to_string(),
            ScalarOp::Less(x, y) => format!("v{x}<v{y}"),
            ScalarOp::AtMost(x, y) => format!("v{x}<=v{y}"),
            ScalarOp::Equals(x, y) => format!("v{x}==v{y}"),
            ScalarOp::IsFinite(x) => format!("m_finite(v{x})"),
            ScalarOp::IsPositiveZero(x) => format!("m_positive_zero(v{x})"),
            ScalarOp::And(x, y) => format!("v{x}&v{y}"),
            ScalarOp::Or(x, y) => format!("v{x}|v{y}"),
            ScalarOp::Not(x) => format!("!v{x}"),
            ScalarOp::Guard { mask, expected } => {
                let failed = if expected { "!" } else { "" };
                writeln!(text, "if({failed}v{mask})return 0;").expect("a string");
                continue;
            }
            ScalarOp::Host { function: f, arg } => function(f, &v(arg))?,
            ScalarOp::HostTest { test, arg } => match test {
                HostTest::Defined(rule) => defined(rule, &v(arg)),
                HostTest::EvenBinaryScaleIsOne => format!("m_even_scale_is_one(v{arg})"),
                HostTest::BelowMargin => format!("m_below_margin(v{arg})"),
            },
        };
        let kind = if op.is_mask() { "int" } else { "double" };
        writeln!(text, "const {kind} v{at}={value};").expect("a string");
    }
    text.push_str("if(stop)return 0;\n");
    for (at, from) in program.outputs.iter().enumerate() {
        writeln!(text, "{}=v{from};", output(at)).expect("a string");
    }
    text.push_str("return 1;\n}\n");
    Ok(text)
}

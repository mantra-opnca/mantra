//! Native code for recorded scalar programs (issue #425).
//!
//! A [`ScalarProgram`] is the flat list of `f64` operations one evaluation of the engine's
//! generic source performs (`mantra_model::lanes::recorded`). [`CompiledProgram`] is that list as
//! machine code: one instruction per operation, in the program's order, with nothing fused and
//! nothing reassociated (Cranelift does neither), and `exp` and `ln` as calls to
//! `mantra_types::math`, the functions the engine calls. It therefore returns the bits
//! [`ScalarProgram::evaluate`] returns, which are the bits of the source that was recorded, and
//! stops at the guard the interpreter stops at.
//!
//! [`Cranelift`] is that as a back end of the engine's kernel programs
//! (`mantra_engine::kernel_program::compiled`): a program given it runs each one-compartment
//! step as machine code where a compiled program holds the step's arm, and by the engine's own
//! step otherwise, with the same bits either way.
//!
//! This crate is optional. It is the only crate with a code generator among its dependencies, no
//! crate the supported library surface reaches depends on it, and a compiled program is runtime
//! machinery: never part of a model package, a hash or a result.

use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{types, AbiParam, InstBuilder, MemFlags, Value};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{default_libcall_names, Linkage, Module};
use mantra_engine::kernel_program::compiled::{ProgramBackend, RunnableProgram};
use mantra_model::lanes::recorded::{
    host_test, host_value, HostFunction, HostTest, ScalarOp, ScalarProgram,
};

/// Why a program was not compiled. The interpreter still runs it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompileRefusal {
    /// The host has no Cranelift back end, or refused a setting.
    Host(String),
    /// Cranelift rejected the function built for the program.
    CodeGenerator(String),
    /// More inputs or outputs than a load or store offset addresses.
    TooLarge,
}

impl std::fmt::Display for CompileRefusal {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Host(reason) => write!(formatter, "no code generator for this host: {reason}"),
            Self::CodeGenerator(reason) => {
                write!(formatter, "the code generator refused: {reason}")
            }
            Self::TooLarge => formatter.write_str("the program is too large to address"),
        }
    }
}

extern "C" fn exp(value: f64) -> f64 {
    mantra_types::math::exp(value)
}

extern "C" fn ln(value: f64) -> f64 {
    mantra_types::math::ln(value)
}

extern "C" fn sin(value: f64) -> f64 {
    host_value(HostFunction::Sin, value)
}

extern "C" fn cos(value: f64) -> f64 {
    host_value(HostFunction::Cos, value)
}

/// [`host_value`] of the function `code` names. A program holds only codes its recording
/// wrote, so the NaN of an unknown code is never returned.
extern "C" fn host_value_of(code: u32, value: f64) -> f64 {
    HostFunction::from_code(code).map_or(f64::NAN, |function| host_value(function, value))
}

/// [`host_test`] of the test `code` names, as 0 or 1.
extern "C" fn host_test_of(code: u32, value: f64) -> u32 {
    u32::from(HostTest::from_code(code).is_some_and(|test| host_test(test, value)))
}

/// The compiled function: `(inputs, outputs) -> 1` where every guard held and the outputs were
/// written, `0` where one failed (and the outputs are unspecified).
type Entry = unsafe extern "C" fn(*const f64, *mut f64) -> u32;

/// A [`ScalarProgram`] as machine code.
pub struct CompiledProgram {
    // Owns the code `entry` points into; freed on drop.
    module: Option<JITModule>,
    entry: Entry,
    inputs: usize,
    outputs: usize,
}

// SAFETY: the compiled code is immutable once finalized, reads only its arguments and calls two
// pure functions; the module is held only to keep the code mapped and to free it.
unsafe impl Send for CompiledProgram {}
unsafe impl Sync for CompiledProgram {}

impl Drop for CompiledProgram {
    fn drop(&mut self) {
        if let Some(module) = self.module.take() {
            // SAFETY: `entry` is the only pointer into the module's code and dies with `self`.
            unsafe { module.free_memory() };
        }
    }
}

/// Tells every core that `bytes` of new instructions are at `code`.
///
/// The code generator's memory comes from the allocator and goes back to it when a program is
/// freed, so the next program can be written where a freed one was. A processor that keeps
/// instructions in a cache of each core's own (AArch64) goes on running what a core last saw at
/// those addresses until it is told, and the code generator's own notice does nothing on macOS:
/// a thread that ran the freed program then ran its instructions against the new program's
/// constants (`tests/programs.rs`, the reused-address test, which failed on its second program).
#[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
fn announce_code(code: *const u8, bytes: usize) {
    extern "C" {
        // libSystem's instruction-cache invalidation, for every core.
        fn sys_icache_invalidate(start: *mut std::ffi::c_void, len: usize);
    }
    // SAFETY: `code..code + bytes` is the finalized function, mapped and readable; the call
    // changes no byte of it.
    unsafe { sys_icache_invalidate(code.cast_mut().cast(), bytes) };
}

/// On x86-64 the instruction cache follows the data, so there is nothing to announce. Another
/// AArch64 host has not been run: the reused-address test is what would show it needs its own
/// notice here.
#[cfg(not(all(target_arch = "aarch64", target_vendor = "apple")))]
fn announce_code(_code: *const u8, _bytes: usize) {}

impl CompiledProgram {
    /// Compiles `program`.
    pub fn compile(program: &ScalarProgram) -> Result<Self, CompileRefusal> {
        let host = |error: &dyn std::fmt::Display| CompileRefusal::Host(error.to_string());
        let generator =
            |error: &dyn std::fmt::Display| CompileRefusal::CodeGenerator(error.to_string());
        if program.inputs.max(program.outputs.len()) > (i32::MAX / 8) as usize {
            return Err(CompileRefusal::TooLarge);
        }
        let mut flags = settings::builder();
        for (name, value) in [
            ("use_colocated_libcalls", "false"),
            ("is_pic", "false"),
            ("opt_level", "speed"),
        ] {
            flags.set(name, value).map_err(|e| host(&e))?;
        }
        let isa = cranelift_native::builder()
            .map_err(|e| host(&e))?
            .finish(settings::Flags::new(flags))
            .map_err(|e| host(&e))?;
        let mut builder = JITBuilder::with_isa(isa, default_libcall_names());
        builder.symbol("mantra_exp", exp as *const u8);
        builder.symbol("mantra_ln", ln as *const u8);
        builder.symbol("mantra_sin", sin as *const u8);
        builder.symbol("mantra_cos", cos as *const u8);
        builder.symbol("mantra_host_value", host_value_of as *const u8);
        builder.symbol("mantra_host_test", host_test_of as *const u8);
        let mut module = JITModule::new(builder);
        let pointer = module.target_config().pointer_type();

        let mut unary = module.make_signature();
        unary.params.push(AbiParam::new(types::F64));
        unary.returns.push(AbiParam::new(types::F64));
        let exp_id = module
            .declare_function("mantra_exp", Linkage::Import, &unary)
            .map_err(|e| generator(&e))?;
        let ln_id = module
            .declare_function("mantra_ln", Linkage::Import, &unary)
            .map_err(|e| generator(&e))?;
        let sin_id = module
            .declare_function("mantra_sin", Linkage::Import, &unary)
            .map_err(|e| generator(&e))?;
        let cos_id = module
            .declare_function("mantra_cos", Linkage::Import, &unary)
            .map_err(|e| generator(&e))?;
        let mut coded = module.make_signature();
        coded.params.push(AbiParam::new(types::I32));
        coded.params.push(AbiParam::new(types::F64));
        coded.returns.push(AbiParam::new(types::F64));
        let host_value_id = module
            .declare_function("mantra_host_value", Linkage::Import, &coded)
            .map_err(|e| generator(&e))?;
        let mut tested = module.make_signature();
        tested.params.push(AbiParam::new(types::I32));
        tested.params.push(AbiParam::new(types::F64));
        tested.returns.push(AbiParam::new(types::I32));
        let host_test_id = module
            .declare_function("mantra_host_test", Linkage::Import, &tested)
            .map_err(|e| generator(&e))?;

        let mut signature = module.make_signature();
        signature.params.push(AbiParam::new(pointer));
        signature.params.push(AbiParam::new(pointer));
        signature.returns.push(AbiParam::new(types::I32));
        let id = module
            .declare_function("program", Linkage::Export, &signature)
            .map_err(|e| generator(&e))?;
        let mut context = module.make_context();
        context.func.signature = signature;
        let mut builder_context = FunctionBuilderContext::new();
        {
            let mut b = FunctionBuilder::new(&mut context.func, &mut builder_context);
            let exp_ref = module.declare_func_in_func(exp_id, b.func);
            let ln_ref = module.declare_func_in_func(ln_id, b.func);
            let sin_ref = module.declare_func_in_func(sin_id, b.func);
            let cos_ref = module.declare_func_in_func(cos_id, b.func);
            let host_value_ref = module.declare_func_in_func(host_value_id, b.func);
            let host_test_ref = module.declare_func_in_func(host_test_id, b.func);
            let entry = b.create_block();
            b.append_block_params_for_function_params(entry);
            b.switch_to_block(entry);
            b.seal_block(entry);
            let (inputs, outputs) = (b.block_params(entry)[0], b.block_params(entry)[1]);
            let memory = MemFlags::trusted();
            // A truth value is an `i8` of 0 or 1.
            let mut values: Vec<Value> = Vec::with_capacity(program.ops.len());
            for op in &program.ops {
                let at = |index: u32| values[index as usize];
                let value = match *op {
                    ScalarOp::Input(index) => {
                        b.ins().load(types::F64, memory, inputs, (index as i32) * 8)
                    }
                    // From its bits through an integer register, not `f64const`: on aarch64
                    // that is a PC-relative load from a constant pool, which reaches about
                    // 1 MiB, and in a large program lies past that (Cranelift 0.127.4 panics in `MachBuffer`).
                    ScalarOp::Const(value) => {
                        let bits = b.ins().iconst(types::I64, value.to_bits() as i64);
                        b.ins().bitcast(types::F64, MemFlags::new(), bits)
                    }
                    ScalarOp::Add(x, y) => b.ins().fadd(at(x), at(y)),
                    ScalarOp::Sub(x, y) => b.ins().fsub(at(x), at(y)),
                    ScalarOp::Mul(x, y) => b.ins().fmul(at(x), at(y)),
                    ScalarOp::Div(x, y) => b.ins().fdiv(at(x), at(y)),
                    ScalarOp::Neg(x) => b.ins().fneg(at(x)),
                    ScalarOp::Exp(x) => {
                        let call = b.ins().call(exp_ref, &[at(x)]);
                        b.inst_results(call)[0]
                    }
                    ScalarOp::Ln(x) => {
                        let call = b.ins().call(ln_ref, &[at(x)]);
                        b.inst_results(call)[0]
                    }
                    // `powi(2)` is one multiplication.
                    ScalarOp::Squared(x) => b.ins().fmul(at(x), at(x)),
                    ScalarOp::Abs(x) => b.ins().fabs(at(x)),
                    ScalarOp::Select {
                        mask,
                        when_set,
                        otherwise,
                    } => b.ins().select(at(mask), at(when_set), at(otherwise)),
                    ScalarOp::MaskConst(value) => b.ins().iconst(types::I8, i64::from(value)),
                    ScalarOp::Less(x, y) => b.ins().fcmp(FloatCC::LessThan, at(x), at(y)),
                    ScalarOp::AtMost(x, y) => b.ins().fcmp(FloatCC::LessThanOrEqual, at(x), at(y)),
                    ScalarOp::Equals(x, y) => b.ins().fcmp(FloatCC::Equal, at(x), at(y)),
                    ScalarOp::IsFinite(x) => {
                        // `|x| < inf`, false for a NaN.
                        let magnitude = b.ins().fabs(at(x));
                        let infinity_bits =
                            b.ins().iconst(types::I64, f64::INFINITY.to_bits() as i64);
                        let infinity = b.ins().bitcast(types::F64, MemFlags::new(), infinity_bits);
                        b.ins().fcmp(FloatCC::LessThan, magnitude, infinity)
                    }
                    ScalarOp::IsPositiveZero(x) => {
                        let bits = b.ins().bitcast(
                            types::I64,
                            cranelift_codegen::ir::MemFlags::new(),
                            at(x),
                        );
                        b.ins().icmp_imm(IntCC::Equal, bits, 0)
                    }
                    // The engine's own function, called: the interpreter's bits.
                    ScalarOp::Host { function, arg } => {
                        let call = match function {
                            HostFunction::Sin => b.ins().call(sin_ref, &[at(arg)]),
                            HostFunction::Cos => b.ins().call(cos_ref, &[at(arg)]),
                            HostFunction::BinaryScale | HostFunction::Outer { .. } => {
                                let code = b.ins().iconst(types::I32, i64::from(function.code()));
                                b.ins().call(host_value_ref, &[code, at(arg)])
                            }
                        };
                        b.inst_results(call)[0]
                    }
                    ScalarOp::HostTest { test, arg } => {
                        let code = b.ins().iconst(types::I32, i64::from(test.code()));
                        let call = b.ins().call(host_test_ref, &[code, at(arg)]);
                        let answer = b.inst_results(call)[0];
                        b.ins().icmp_imm(IntCC::NotEqual, answer, 0)
                    }
                    ScalarOp::And(x, y) => b.ins().band(at(x), at(y)),
                    ScalarOp::Or(x, y) => b.ins().bor(at(x), at(y)),
                    ScalarOp::Not(x) => b.ins().bxor_imm(at(x), 1),
                    // Each guard returns through a block of its own placed right after it: a
                    // conditional branch on aarch64 reaches about 1 MiB, and one shared failure
                    // block at the end of a large program lies past that (Cranelift 0.127.4
                    // panics in `MachBuffer` on such a branch).
                    ScalarOp::Guard { mask, expected } => {
                        let held = b.create_block();
                        let stop = b.create_block();
                        if expected {
                            b.ins().brif(at(mask), held, &[], stop, &[]);
                        } else {
                            b.ins().brif(at(mask), stop, &[], held, &[]);
                        }
                        b.switch_to_block(stop);
                        b.seal_block(stop);
                        let stopped = b.ins().iconst(types::I32, 0);
                        b.ins().return_(&[stopped]);
                        b.switch_to_block(held);
                        b.seal_block(held);
                        // A guard has no value; its slot is never read.
                        at(mask)
                    }
                };
                values.push(value);
            }
            for (index, &output) in program.outputs.iter().enumerate() {
                b.ins()
                    .store(memory, values[output as usize], outputs, (index as i32) * 8);
            }
            let done = b.ins().iconst(types::I32, 1);
            b.ins().return_(&[done]);
            b.finalize();
        }
        module
            .define_function(id, &mut context)
            .map_err(|e| generator(&e))?;
        let code_bytes = context
            .compiled_code()
            .map_or(0, |compiled| compiled.code_buffer().len());
        module.clear_context(&mut context);
        module.finalize_definitions().map_err(|e| generator(&e))?;
        let code = module.get_finalized_function(id);
        announce_code(code, code_bytes);
        // SAFETY: `code` is the finalized function declared above with exactly `Entry`'s
        // signature on the host's C calling convention.
        let entry = unsafe { std::mem::transmute::<*const u8, Entry>(code) };
        Ok(Self {
            module: Some(module),
            entry,
            inputs: program.inputs,
            outputs: program.outputs.len(),
        })
    }

    /// [`ScalarProgram::evaluate`] of the program compiled: `true` with `outputs` written where
    /// every guard held, `false` where one failed.
    pub fn evaluate(&self, inputs: &[f64], outputs: &mut [f64]) -> bool {
        assert_eq!(inputs.len(), self.inputs, "the program's input count");
        assert_eq!(outputs.len(), self.outputs, "the program's output count");
        // SAFETY: the code reads `inputs[..self.inputs]` and writes `outputs[..self.outputs]`,
        // the lengths just checked, and nothing else.
        unsafe { (self.entry)(inputs.as_ptr(), outputs.as_mut_ptr()) == 1 }
    }
}

impl RunnableProgram for CompiledProgram {
    fn run(&self, inputs: &[f64], outputs: &mut [f64]) -> bool {
        self.evaluate(inputs, outputs)
    }
}

/// The back end that compiles: each recorded program becomes a [`CompiledProgram`]. Hand it to
/// `mantra_engine::kernel_program::compiled::CompiledSteps`.
pub struct Cranelift;

impl ProgramBackend for Cranelift {
    fn name(&self) -> &'static str {
        "cranelift"
    }

    fn compile(
        &self,
        program: &ScalarProgram,
    ) -> std::result::Result<Box<dyn RunnableProgram>, String> {
        CompiledProgram::compile(program)
            .map(|compiled| Box::new(compiled) as Box<dyn RunnableProgram>)
            .map_err(|refusal| refusal.to_string())
    }
}

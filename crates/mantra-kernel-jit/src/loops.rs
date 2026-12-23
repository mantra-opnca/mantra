//! Native code for looped programs (issue #425, `mantra_model::lanes::looped`).
//!
//! Each block of a [`LoopedProgram`] is one function: its operations once, inside a loop over the
//! block's iterations that finds each number it loads or stores by the block's index columns. The
//! operations of an iteration are the block's program in its order, nothing fused or
//! reassociated, so the blocks together return [`LoopedProgram::evaluate`]'s bits, and the code's
//! size is the blocks' and not the iterations'.

use std::cell::RefCell;

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{types, BlockArg, InstBuilder, MemFlags, Value};
use cranelift_frontend::FunctionBuilder;
use cranelift_jit::JITModule;
use mantra_engine::kernel_program::compiled::RunnableProgram;
use mantra_model::lanes::looped::{Area, Block, LoopedProgram, Place};

use crate::{write_ops, Calls, CompileRefusal, Generator};

/// A compiled block: `(inputs, outputs, workspace, columns, from, to) -> 1` where every guard of
/// the iterations `from..to`, at least one, held.
type BlockEntry =
    unsafe extern "C" fn(*const f64, *mut f64, *mut f64, *const *const u32, usize, usize) -> u32;

struct CompiledBlock {
    entry: BlockEntry,
    iterations: usize,
    continues: bool,
    columns: Vec<Vec<u32>>,
    /// The columns' addresses, as the code reads them.
    pointers: Vec<*const u32>,
}

/// A [`LoopedProgram`] as machine code.
pub struct CompiledLoops {
    // Owns the code the blocks point into; freed on drop.
    module: Option<JITModule>,
    blocks: Vec<CompiledBlock>,
    inputs: usize,
    outputs: usize,
    workspace: usize,
}

// SAFETY: the compiled code and the columns are immutable once built, a run writes only its own
// arguments and calls pure functions; `pointers` point into `columns`, whose storage moves with
// neither.
unsafe impl Send for CompiledLoops {}
unsafe impl Sync for CompiledLoops {}

impl Drop for CompiledLoops {
    fn drop(&mut self) {
        if let Some(module) = self.module.take() {
            // SAFETY: the blocks' entries are the only pointers into the module's code and die
            // with `self`.
            unsafe { module.free_memory() };
        }
    }
}

/// Whether every place of `block` lies in its array at every iteration: what makes a run's loads
/// and stores sound.
fn in_bounds(program: &LoopedProgram, block: &Block) -> bool {
    let size = |area| match area {
        Area::Input => program.inputs,
        Area::Output => program.outputs,
        Area::Workspace => program.workspace,
    };
    block.iterations > 0
        && block
            .columns
            .iter()
            .all(|column| column.len() == block.iterations)
        && block.loads.len() == block.program.inputs
        && block.stores.len() == block.program.outputs.len()
        && block
            .stores
            .iter()
            .all(|place| !matches!(place.area, Area::Input))
        && block.loads.iter().chain(&block.stores).all(|place| {
            // A place grows with each column, so its largest position is at most this.
            place
                .strides
                .iter()
                .all(|&(column, _)| column < block.columns.len())
                && (0..block.iterations)
                    .all(|iteration| place.at(&block.columns, iteration) < size(place.area))
        })
}

/// Whether a block that continues another is over its iterations: a body's parts run as one.
fn continues_its_body(program: &LoopedProgram) -> bool {
    program.blocks.first().is_none_or(|block| !block.continues)
        && program.bodies().all(|body| {
            body.iter().all(|block| {
                block.iterations == body[0].iterations && block.columns == body[0].columns
            })
        })
}

fn write_block(b: &mut FunctionBuilder, calls: &Calls, arguments: &[Value], block: &Block) {
    let memory = MemFlags::trusted();
    let pointer = b.func.dfg.value_type(arguments[0]);
    let straight = block.columns.is_empty();
    let addresses: Vec<Value> = (0..block.columns.len())
        .map(|column| {
            b.ins()
                .load(pointer, memory, arguments[3], (column * 8) as i32)
        })
        .collect();
    let body = b.create_block();
    b.append_block_param(body, pointer);
    let done = b.create_block();
    b.ins().jump(body, &[BlockArg::Value(arguments[4])]);
    b.switch_to_block(body);
    let iteration = b.block_params(body)[0];
    let areas = [arguments[0], arguments[1], arguments[2]];
    // Each column's number at this iteration, and each step taken from an array's start, once.
    let mut indices: Vec<Option<Value>> = vec![None; block.columns.len()];
    let mut steps = Vec::new();
    let mut address = |b: &mut FunctionBuilder, place: &Place| -> (Value, i32) {
        let mut from = areas[match place.area {
            Area::Input => 0,
            Area::Output => 1,
            Area::Workspace => 2,
        }];
        if !place.strides.is_empty() {
            let known = steps
                .iter()
                .find(|(area, strides, _): &&(Area, Vec<_>, Value)| {
                    *area == place.area && *strides == place.strides
                });
            from = if let Some((_, _, at)) = known {
                *at
            } else {
                for &(column, stride) in &place.strides {
                    let index = *indices[column].get_or_insert_with(|| {
                        let offset = b.ins().ishl_imm(iteration, 2);
                        let at = b.ins().iadd(addresses[column], offset);
                        b.ins().uload32(memory, at, 0)
                    });
                    let step = b.ins().imul_imm(index, (stride * 8) as i64);
                    from = b.ins().iadd(from, step);
                }
                steps.push((place.area, place.strides.clone(), from));
                from
            };
        }
        match i32::try_from(place.base * 8) {
            Ok(offset) => (from, offset),
            Err(_) => (b.ins().iadd_imm(from, (place.base * 8) as i64), 0),
        }
    };
    let values = write_ops(b, calls, &block.program.ops, |b, index| {
        let (from, offset) = address(b, &block.loads[index as usize]);
        b.ins().load(types::F64, memory, from, offset)
    });
    for (place, &output) in block.stores.iter().zip(&block.program.outputs) {
        let (to, offset) = address(b, place);
        b.ins().store(memory, values[output as usize], to, offset);
    }
    if straight {
        b.ins().jump(done, &[]);
    } else {
        let next = b.ins().iadd_imm(iteration, 1);
        let more = b.ins().icmp(IntCC::UnsignedLessThan, next, arguments[5]);
        b.ins()
            .brif(more, body, &[BlockArg::Value(next)], done, &[]);
    }
    b.seal_block(body);
    b.switch_to_block(done);
    b.seal_block(done);
    let held = b.ins().iconst(types::I32, 1);
    b.ins().return_(&[held]);
}

impl CompiledLoops {
    /// Compiles `program`, one function per block.
    pub fn compile(program: &LoopedProgram) -> Result<Self, CompileRefusal> {
        if !continues_its_body(program)
            || !program.blocks.iter().all(|block| in_bounds(program, block))
        {
            return Err(CompileRefusal::CodeGenerator(
                "a block reads or writes past its arrays".into(),
            ));
        }
        let mut generator = Generator::new()?;
        let mut functions = Vec::with_capacity(program.blocks.len());
        for (index, block) in program.blocks.iter().enumerate() {
            functions.push(generator.define(
                &format!("block{index}"),
                6,
                |b, calls, arguments| write_block(b, calls, arguments, block),
            )?);
        }
        let (module, code) = generator.finish(&functions)?;
        let blocks = program
            .blocks
            .iter()
            .zip(code)
            .map(|(block, code)| {
                let columns = block.columns.clone();
                CompiledBlock {
                    // SAFETY: `code` is a finalized function of six pointer-sized arguments
                    // returning a `u32` on the host's C calling convention.
                    entry: unsafe { std::mem::transmute::<*const u8, BlockEntry>(code) },
                    iterations: block.iterations,
                    continues: block.continues,
                    pointers: columns.iter().map(|column| column.as_ptr()).collect(),
                    columns,
                }
            })
            .collect();
        Ok(Self {
            module: Some(module),
            blocks,
            inputs: program.inputs,
            outputs: program.outputs,
            workspace: program.workspace,
        })
    }
}

thread_local! {
    static WORKSPACE: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
}

/// Runs `run` with at least `size` numbers of this thread's own, whose values are left over.
pub(crate) fn with_workspace<R>(size: usize, run: impl FnOnce(&mut [f64]) -> R) -> R {
    WORKSPACE.with(|workspace| {
        let mut workspace = workspace.borrow_mut();
        if workspace.len() < size {
            workspace.resize(size, 0.0);
        }
        run(&mut workspace)
    })
}

impl RunnableProgram for CompiledLoops {
    fn run(&self, inputs: &[f64], outputs: &mut [f64]) -> bool {
        assert_eq!(inputs.len(), self.inputs, "the program's input count");
        assert_eq!(outputs.len(), self.outputs, "the program's output count");
        with_workspace(self.workspace, |workspace| {
            let mut run = |block: &CompiledBlock, from: usize, to: usize| {
                debug_assert_eq!(block.columns.len(), block.pointers.len());
                // SAFETY: every load and store lies in its array at every iteration
                // (`in_bounds`), the arrays have the lengths just checked, each column holds one
                // number per iteration, and `from < to <= iterations`.
                unsafe {
                    (block.entry)(
                        inputs.as_ptr(),
                        outputs.as_mut_ptr(),
                        workspace.as_mut_ptr(),
                        block.pointers.as_ptr(),
                        from,
                        to,
                    ) == 1
                }
            };
            self.blocks
                .chunk_by(|_, next| next.continues)
                .all(|body| match body {
                    [block] => run(block, 0, block.iterations),
                    // An iteration's parts pass numbers in places the next iteration reuses.
                    parts => (0..parts[0].iterations)
                        .all(|at| parts.iter().all(|part| run(part, at, at + 1))),
                })
        })
    }
}

#[cfg(test)]
mod tests {
    use mantra_model::lanes::looped::LoopedScratch;
    use mantra_model::lanes::recorded::{ScalarOp, ScalarProgram};

    use super::*;

    fn place(area: Area, base: usize, strides: &[(usize, usize)]) -> Place {
        Place {
            area,
            base,
            strides: strides.to_vec(),
        }
    }

    /// `w = exp(x0)` once, then over five iterations in the order of an index column that is not
    /// the iteration `out[2 i + 1] = w / x[1 + c_i] - x[1 + c_i]`, each checked finite, in two
    /// parts that hand the quotient over in one place all iterations use.
    fn program() -> LoopedProgram {
        LoopedProgram {
            inputs: 6,
            outputs: 11,
            workspace: 2,
            blocks: vec![
                Block {
                    iterations: 1,
                    columns: Vec::new(),
                    program: ScalarProgram {
                        inputs: 1,
                        ops: vec![ScalarOp::Input(0), ScalarOp::Exp(0)],
                        outputs: vec![1, 0],
                    },
                    loads: vec![place(Area::Input, 0, &[])],
                    stores: vec![place(Area::Workspace, 1, &[]), place(Area::Output, 0, &[])],
                    continues: false,
                },
                Block {
                    iterations: 5,
                    columns: vec![vec![0, 1, 2, 3, 4], vec![3, 0, 4, 2, 1]],
                    program: ScalarProgram {
                        inputs: 2,
                        ops: vec![ScalarOp::Input(0), ScalarOp::Input(1), ScalarOp::Div(0, 1)],
                        outputs: vec![2],
                    },
                    loads: vec![
                        place(Area::Workspace, 1, &[]),
                        place(Area::Input, 1, &[(1, 1)]),
                    ],
                    stores: vec![place(Area::Workspace, 0, &[])],
                    continues: false,
                },
                Block {
                    iterations: 5,
                    columns: vec![vec![0, 1, 2, 3, 4], vec![3, 0, 4, 2, 1]],
                    program: ScalarProgram {
                        inputs: 2,
                        ops: vec![
                            ScalarOp::Input(0),
                            ScalarOp::Input(1),
                            ScalarOp::Sub(0, 1),
                            ScalarOp::IsFinite(2),
                            ScalarOp::Guard {
                                mask: 3,
                                expected: true,
                            },
                        ],
                        outputs: vec![2, 1],
                    },
                    loads: vec![
                        place(Area::Workspace, 0, &[]),
                        place(Area::Input, 1, &[(1, 1)]),
                    ],
                    stores: vec![
                        place(Area::Output, 1, &[(0, 2)]),
                        place(Area::Output, 2, &[(0, 2)]),
                    ],
                    continues: true,
                },
            ],
        }
    }

    /// Fails for a loop that stops an iteration early, reads the iteration in place of its index
    /// column, stops at a guard of the first iterations alone, or runs every iteration of a
    /// body's first part before its second.
    #[test]
    fn a_compiled_loop_is_its_interpretation_to_the_bit() {
        let program = program();
        let compiled = CompiledLoops::compile(&program).unwrap();
        let point = [0.3, 1.7, -2.9, 0.41, 5.3, -0.07];
        let run = |inputs: &[f64]| {
            let (mut want, mut got) = (vec![0.0; 11], vec![0.0; 11]);
            let held = program.evaluate(inputs, &mut want, &mut LoopedScratch::default());
            assert_eq!(compiled.run(inputs, &mut got), held, "{inputs:?}");
            if held {
                for (want, got) in want.iter().zip(&got) {
                    assert_eq!(want.to_bits(), got.to_bits(), "{inputs:?}");
                }
            }
            (held, want)
        };
        let (held, out) = run(&point);
        assert!(held);
        assert_eq!(
            out[1],
            mantra_types::math::exp(0.3) / 5.3 - 5.3,
            "the column's first member"
        );
        for index in 1..6 {
            let mut inputs = point;
            inputs[index] = 0.0;
            assert!(!run(&inputs).0, "a division by zero at input {index}");
        }
    }

    /// Machine code checks no bound, so a program that leaves its arrays is never compiled.
    #[test]
    fn a_block_that_leaves_its_arrays_is_refused() {
        for spoil in [
            |program: &mut LoopedProgram| program.blocks[1].columns[1][4] = 5,
            |program: &mut LoopedProgram| program.outputs = 10,
            |program: &mut LoopedProgram| program.blocks[0].continues = true,
            |program: &mut LoopedProgram| program.blocks[2].columns[1].swap(0, 1),
            |program: &mut LoopedProgram| program.workspace = 1,
            |program: &mut LoopedProgram| program.blocks[1].columns[0].truncate(4),
            |program: &mut LoopedProgram| program.blocks[0].stores[0].area = Area::Input,
        ] {
            let mut program = program();
            spoil(&mut program);
            assert!(CompiledLoops::compile(&program).is_err());
        }
    }
}

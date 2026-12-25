use mantra_cli::outcome::{recorded, CommandOutcome, InvocationVariables};

fn main() -> anyhow::Result<()> {
    // First, while the process has one thread: the two variables a caller sets for this
    // invocation alone (#463, #464).
    let variables = InvocationVariables::take();
    let file = variables.outcome_file()?;
    let write = |outcome: &CommandOutcome| {
        if let Some(file) = &file {
            file.write(outcome);
        }
    };
    let declared = variables
        .frontend()
        .inspect_err(|error| write(&CommandOutcome::of_error(error)))?;
    // Parsed through the attribution parser, so `--help` carries each method's credit (#427).
    let cli =
        mantra_cli::attribution::try_parse_from(std::env::args_os()).unwrap_or_else(|error| {
            write(&CommandOutcome::of_parse(&error));
            error.exit()
        });
    #[cfg(feature = "device-cuda")]
    mantra_cli::device::set_cuda(|| match mantra_kernel_cuda::device::Device::open() {
        Ok(device) => Ok(std::sync::Arc::new(
            mantra_kernel_cuda::device::DeviceOdeSolver::new(device),
        )),
        Err(why) => Err(why.to_string()),
    });
    let (outcome, ended) = recorded(&mantra_cli::Terminal, declared, |frontend| {
        with_kernel_jit(|| mantra_cli::execute(cli, frontend))
    });
    write(&outcome);
    match ended.unwrap_or_else(|panic| std::panic::resume_unwind(panic))? {
        mantra_cli::Exit::Success => Ok(()),
        mantra_cli::Exit::Failure => std::process::exit(1),
    }
}

/// Issue #425: the binary compiles the engine's kernel steps and `generic_ode` tapes to machine
/// code where it can, and runs compiled code only where it gives the engine's own bits, so no
/// result depends on it. The higher-order closed-form steps and `generic_ode` tapes are compiled
/// on background threads (`kernel_program::higher_order_steps`, `higher_order_tapes`); a first-
/// or second-order solve's tape is recorded and compiled at the first point it meets
/// (`kernel_program::tape_program`). `MANTRA_KERNEL_JIT=off` runs the engine's
/// own code alone; `MANTRA_KERNEL_JIT=stats` prints, on stderr at exit, what ran compiled and what
/// was walked and why; `MANTRA_KERNEL_JIT_MAX_OPERATIONS` replaces the size past which a
/// higher-order tape's program is not compiled. The
/// library, and so the R package, never links the code generator (`check_optional_backends.py`).
#[cfg(feature = "kernel-jit")]
fn with_kernel_jit<R>(work: impl FnOnce() -> R) -> R {
    use mantra_engine::kernel_program::{
        higher_order_steps, higher_order_tapes, tape_program::TapePrograms,
    };
    use std::sync::Arc;
    let setting = std::env::var_os("MANTRA_KERNEL_JIT");
    if setting.as_ref().is_some_and(|value| value == "off") {
        return work();
    }
    if let Ok(most) = std::env::var("MANTRA_KERNEL_JIT_MAX_OPERATIONS") {
        match most.parse() {
            Ok(most) => higher_order_tapes::set_max_operations(most),
            Err(_) => eprintln!(
                "MANTRA_KERNEL_JIT_MAX_OPERATIONS is not a number of operations: `{most}`; \
                 the default stands"
            ),
        }
    }
    higher_order_steps::install(Arc::new(mantra_kernel_jit::Cranelift));
    higher_order_tapes::install(Arc::new(mantra_kernel_jit::Cranelift));
    let tapes = TapePrograms::new(Arc::new(mantra_kernel_jit::Cranelift));
    let result = tapes.run(work);
    if setting.is_some_and(|value| value == "stats") {
        eprintln!("kernel JIT steps: {:?}", higher_order_steps::statistics());
        eprintln!("kernel JIT tapes: {:?}", tapes.statistics());
        eprintln!(
            "kernel JIT higher-order tapes: {:?}",
            higher_order_tapes::statistics()
        );
        for reason in higher_order_tapes::closed_keys() {
            eprintln!("kernel JIT higher-order tape walked: {reason}");
        }
        for (reason, solves) in higher_order_tapes::declined() {
            eprintln!("kernel JIT higher-order tapes walked in {solves} solves: {reason}");
        }
    }
    result
}

#[cfg(not(feature = "kernel-jit"))]
fn with_kernel_jit<R>(work: impl FnOnce() -> R) -> R {
    work()
}

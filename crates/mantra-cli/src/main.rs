use clap::Parser;

fn main() -> anyhow::Result<()> {
    install_kernel_jit();
    match mantra_cli::execute(mantra_cli::Cli::parse(), &mantra_cli::Terminal)? {
        mantra_cli::Exit::Success => Ok(()),
        mantra_cli::Exit::Failure => std::process::exit(1),
    }
}

/// Issue #425: the binary compiles the engine's kernel steps to machine code where it can, on a
/// background thread, and runs a compiled step only where it gives the engine's own bits, so no
/// result depends on it. `MANTRA_KERNEL_JIT=off` runs the engine's steps alone. The library, and
/// so the R package, never links the code generator (`check_optional_backends.py`).
#[cfg(feature = "kernel-jit")]
fn install_kernel_jit() {
    if std::env::var_os("MANTRA_KERNEL_JIT").is_some_and(|value| value == "off") {
        return;
    }
    mantra_engine::kernel_program::higher_order_steps::install(std::sync::Arc::new(
        mantra_kernel_jit::Cranelift,
    ));
}

#[cfg(not(feature = "kernel-jit"))]
fn install_kernel_jit() {}

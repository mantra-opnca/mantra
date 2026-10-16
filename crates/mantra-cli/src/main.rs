use clap::Parser;

fn main() -> anyhow::Result<()> {
    match mantra_cli::execute(mantra_cli::Cli::parse(), &mantra_cli::Terminal)? {
        mantra_cli::Exit::Success => Ok(()),
        mantra_cli::Exit::Failure => std::process::exit(1),
    }
}

//! `--device` (issues #425, #88): a run's batches of `generic_ode` solves at a device. The library
//! names none: a program that links a device back end says how to open it ([`set_cuda`]), and
//! without one the flag is refused by name.

use std::sync::{Arc, OnceLock};

use anyhow::{bail, Result};
use mantra_api::engine::ode_batch::Installed;
use mantra_api::fit::OptimizerKind;

use super::outcome::DeviceOutcome;
use super::postre_cli::PostreCommand;
use super::qsp_cli::QspCommand;
use super::{Cli, Command};

/// Opens a device's back ends for one run, or says why this machine has none.
pub type Opener = fn() -> std::result::Result<Arc<Installed>, String>;

static CUDA: OnceLock<Opener> = OnceLock::new();

/// Gives `--device cuda` its back end, once a process.
pub fn set_cuda(open: Opener) {
    let _ = CUDA.set(open);
}

/// Whether the command evaluates batches a device can take.
fn takes_batches(command: &Command) -> bool {
    match command {
        Command::Simulate { .. } | Command::HeldOutDensity { .. } | Command::Sir { .. } => true,
        // A surface bank's points, a draw bank's draws and redraws; the command refuses a method on
        // a surface bank, which solves no model, and `--exact`.
        Command::Postre { action } => matches!(
            action,
            PostreCommand::Bank { .. }
                | PostreCommand::Stepwise { .. }
                | PostreCommand::Lasso { .. }
                | PostreCommand::Search { .. }
                | PostreCommand::Projpred { .. }
                | PostreCommand::Library { .. }
                | PostreCommand::FullModel { .. }
                | PostreCommand::Frem { .. }
        ),
        Command::Information { kind, .. } => kind == "complete_data_louis",
        Command::Fit { args, .. } => matches!(
            args.optimizer.parse(),
            Ok(OptimizerKind::ImportanceSampling
                | OptimizerKind::ImportanceEm
                | OptimizerKind::Npag
                | OptimizerKind::Saem
                | OptimizerKind::Variational
                | OptimizerKind::MetropolisGibbs
                // Its gradients, by the declared checkpointed adjoint (issue #480).
                | OptimizerKind::Nuts
                // A Laplace fit's mode searches and, by the declared contracted adjoint, its
                // gradients (issue #480); refused by name without that declaration.
                | OptimizerKind::Lbfgs
                | OptimizerKind::Bfgs
                | OptimizerKind::Rbfgs
                | OptimizerKind::Rtr
                // The forward gradient's readers: their mode searches alone.
                | OptimizerKind::NaturalGradient
                | OptimizerKind::Fisher
                | OptimizerKind::Euclidean
                // The candidates a search ranks; a local fit's mode searches go where the plan
                // has a batched form.
                | OptimizerKind::Gage
                | OptimizerKind::CmaEs
                | OptimizerKind::Multistart
                | OptimizerKind::Ess)
        ),
        Command::Qsp { action } => matches!(
            action,
            // Whether its request declares a search of the cost is read by the fit, which refuses
            // any other by name.
            QspCommand::Fit { .. }
                | QspCommand::Abc { .. }
                | QspCommand::Sensitivity { metric: None, .. }
                | QspCommand::Cohort { .. }
                | QspCommand::SurrogateCohort { .. }
                | QspCommand::Simulate { vpop: Some(_), .. }
        ),
        _ => false,
    }
}

/// The back end the command line asks for: `None` under `--device off`.
pub(crate) fn requested(cli: &Cli) -> Result<Option<Arc<Installed>>> {
    if cli.device == "off" {
        return Ok(None);
    }
    if !takes_batches(&cli.command) {
        bail!(
            "`--device {}` is taken by `simulate`, by `sir`, by `fit` with `importance-sampling`, \
             `importance-em`, `npag`, `saem`, `variational`, `metropolis-gibbs`, `nuts`, `lbfgs`, `bfgs`, \
             `rbfgs`, `rtr`, `natural-gradient`, `fisher`, `euclidean`, \
             `gage`, `cma-es`, `multistart` or `ess`, by \
             `information --kind complete_data_louis`, and by `qsp cohort`, `qsp surrogate-cohort`, `qsp abc`, \
             `qsp simulate --vpop`, `qsp sensitivity` of an output and `qsp fit` with a search of \
             the residual cost, by `held-out-density`, and by `postre bank` and the `postre` \
             methods on a draw bank; `{}` as asked evaluates no batch a device takes",
            cli.device,
            cli.command.invocation().0
        );
    }
    let Some(open) = CUDA.get() else {
        bail!(
            "`--device {}`: this program was built without a device back end",
            cli.device
        );
    };
    match open() {
        Ok(installed) => Ok(Some(installed)),
        Err(why) => bail!("`--device {}`: {why}", cli.device),
    }
}

/// What the device solved and what the engine did.
pub(crate) fn ended(device: &Installed) -> DeviceOutcome {
    let report = device.report();
    let [before, within, after] = report.seconds;
    let counts = |by_reason: std::collections::BTreeMap<String, usize>| {
        let counted = by_reason.into_iter();
        counted.map(|(why, items)| (why, items as u64)).collect()
    };
    DeviceOutcome {
        name: device.name(),
        compiler: device.compiler(),
        items_on_device: report.solved as u64,
        items_on_host: counts(report.engine),
        items_scored_on_device: report.scored as u64,
        items_scored_on_host: counts(report.unscored),
        record_sets_checked: report.checked as u64,
        start_seconds: device.start_seconds(),
        before_solves_seconds: before,
        in_solves_seconds: within,
        after_solves_seconds: after,
    }
}

/// [`ended`], for a person.
pub(crate) fn account(device: &DeviceOutcome) -> String {
    let on_host: u64 = device.items_on_host.values().sum();
    let mut line = format!(
        "{}: {} of {} items solved on the device, started and compiled in {:.3} s{}",
        device.name,
        device.items_on_device,
        device.items_on_device + on_host,
        device.start_seconds,
        device
            .compiler
            .as_ref()
            .map_or(String::new(), |compiler| format!(" ({compiler})"))
    );
    line.push_str(&format!(
        "\n  {:.3} s before the solves, {:.3} s in them, {:.3} s after",
        device.before_solves_seconds, device.in_solves_seconds, device.after_solves_seconds
    ));
    if device.items_scored_on_device > 0 {
        line.push_str(&format!(
            "\n  {} of them scored there too, the first of each of {} sets of records checked here",
            device.items_scored_on_device, device.record_sets_checked
        ));
    }
    for (reason, items) in &device.items_scored_on_host {
        line.push_str(&format!(
            "\n  {items} of them scored on this machine's threads: {reason}"
        ));
    }
    for (reason, items) in &device.items_on_host {
        line.push_str(&format!("\n  {items} on this machine's threads: {reason}"));
    }
    line
}

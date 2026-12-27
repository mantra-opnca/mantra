//! `mantra mmf` (issue #328, `docs/mmf.md`): evidence for a declared context of use, assessed
//! against criteria pinned before the results, and frozen into a packet that verifies offline.
//! No command here says that anything is approved, accepted or ready to submit.

use super::{Ctx, Exit};
use anyhow::Result;
use clap::Subcommand;
use mantra_api::mmf::{self, Inputs};
use mantra_api::project::Store;
use std::path::{Path, PathBuf};

#[derive(Debug, Subcommand)]
pub enum MmfCommand {
    /// Assess the evidence against the plan (`mantra.mmf-assessment/v1alpha1`, its `result`
    /// written): every criterion `met`, `not_met`, `indeterminate` or `not_run`, with the ledger,
    /// the applicability and every gap. Without an assessment every criterion is `not_run`. An
    /// unmet criterion is a result, not an error.
    Check {
        /// The `mantra.mmf-request/v1alpha1`: the question, the context of use and the exact
        /// model, data, objective and engine version.
        request: PathBuf,
        /// The `mantra.mmf-evidence-plan/v1alpha1`, which pins the request.
        plan: PathBuf,
        /// The `mantra.mmf-assessment/v1alpha1`, which pins the plan. A path it names is read
        /// beside it.
        assessment: Option<PathBuf>,
        /// The project whose attempts the assessment names by id.
        #[arg(long)]
        project: Option<PathBuf>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Freeze the evidence, its assessment, a draft model analysis report and an orientation file
    /// into a new directory, whole or not at all, and print its
    /// `mantra.mmf-export-manifest/v1alpha1`. The same inputs give the same bytes.
    Build {
        /// The `mantra.mmf-request/v1alpha1`.
        request: PathBuf,
        /// The `mantra.mmf-evidence-plan/v1alpha1`.
        plan: PathBuf,
        /// The `mantra.mmf-assessment/v1alpha1`.
        assessment: PathBuf,
        /// The project whose attempts the assessment names by id.
        #[arg(long)]
        project: Option<PathBuf>,
        /// The packet's directory. An existing one is refused.
        #[arg(long)]
        output_dir: PathBuf,
    },
    /// Verify a packet from its own directory, offline: every file against the manifest, then the
    /// assessment and both reports computed again. Exits 1 where anything differs.
    Verify {
        /// The packet's directory.
        dir: PathBuf,
        /// The manifest's SHA-256 as it was handed over, which nothing in the packet can vouch
        /// for.
        #[arg(long, value_name = "SHA256")]
        expect_digest: Option<String>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
}

impl MmfCommand {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Check { .. } => "mmf-check",
            Self::Build { .. } => "mmf-build",
            Self::Verify { .. } => "mmf-verify",
        }
    }
}

fn load(
    request: &Path,
    plan: &Path,
    assessment: Option<&Path>,
    project: Option<&Path>,
) -> Result<Inputs> {
    let store = project
        .map(Store::open)
        .transpose()
        .map_err(anyhow::Error::msg)?;
    mmf::load(request, plan, assessment, store.as_ref()).map_err(anyhow::Error::msg)
}

pub(crate) fn run(ctx: &Ctx<'_>, command: MmfCommand) -> Result<Exit> {
    match command {
        MmfCommand::Check {
            request,
            plan,
            assessment,
            project,
            output,
        } => {
            let _phase = ctx.progress.phase("assess");
            let inputs = load(&request, &plan, assessment.as_deref(), project.as_deref())?;
            let document = mmf::completed(&inputs).map_err(anyhow::Error::msg)?;
            ctx.write_json(&document, output.as_deref())?;
        }
        MmfCommand::Build {
            request,
            plan,
            assessment,
            project,
            output_dir,
        } => {
            let _phase = ctx.progress.phase("build");
            let inputs = load(&request, &plan, Some(&assessment), project.as_deref())?;
            let manifest = mmf::build(&inputs, &output_dir).map_err(anyhow::Error::msg)?;
            ctx.progress.artifact(&output_dir);
            ctx.write_json(&manifest, None)?;
        }
        MmfCommand::Verify {
            dir,
            expect_digest,
            output,
        } => {
            let report = mmf::verify(&dir, expect_digest.as_deref()).map_err(anyhow::Error::msg)?;
            ctx.write_json(&report, output.as_deref())?;
            if !report.valid {
                return Ok(Exit::Failure);
            }
        }
    }
    Ok(Exit::Success)
}

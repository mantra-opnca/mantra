//! `mantra propose-effect` (issue #227, `docs/effect-discovery.md`; research): SINDy-style sparse
//! symbolic regression of a typed empirical effect function. `sample` reads a fitted teacher into
//! typed samples, `propose` searches a declared library over them, `lower` writes a proposal into
//! a model package by authoring operations, and `refit` estimates the lowered proposals and
//! declared comparators under the population objective. `folds` deals the subjects into
//! cross-fitting folds and writes each fold's training events.

use super::{fitted, load_events, read_json, write_json_file, Ctx, RuntimePolicyArgs};
use anyhow::{bail, Context, Result};
use clap::Subcommand;
use mantra_api::effect_discovery::{
    self as discovery, EffectProposal, EffectSamples, ProposalRequest, RefitRequest, SampleRequest,
    ShapeTreatment,
};
use mantra_api::{data, fit, model};
use serde::Serialize;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

pub const FOLDS_SCHEMA: &str = "mantra.effect-folds/v1alpha1";

/// The cross-fitting folds of an event document's subjects.
#[derive(Debug, Serialize)]
struct Folds {
    schema_version: String,
    folds: usize,
    seed: u64,
    event_fingerprint: String,
    /// Each subject's fold.
    assignment: BTreeMap<String, usize>,
    /// Each fold's training events, where they were written.
    training_events: Vec<String>,
}

// The fitting leaves carry the runtime-policy flags; clap builds the command once per process.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Subcommand)]
pub enum ProposeEffectCommand {
    /// Deal the subjects into cross-fitting folds (sorted, shuffled by a draw keyed by the seed and
    /// the events' fingerprint, dealt round robin) and write each fold's training events
    /// (`fold_<k>.train.events.json`: every subject outside fold k). A cross-fitted teacher is the
    /// same model fitted on each by an ordinary `mantra fit`.
    Folds {
        events: PathBuf,
        #[arg(long)]
        folds: usize,
        #[arg(long)]
        seed: u64,
        /// Where the training events are written.
        #[arg(long)]
        output_dir: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Sample a fitted teacher's effect function into typed samples
    /// (`mantra.effect-samples/v1alpha1`): the request's target slot and inputs evaluated by the
    /// model's own evaluators at each subject's baseline, at declared design points, or at each
    /// selected event from the state before it is applied. A row is a value or a named state,
    /// never a number standing for one. An event-scoped target evaluated after its own event is
    /// refused as `circular_evaluation_context`. With `--fold-fit`, each subject's rows come from
    /// the teacher fitted without that subject's fold.
    Sample {
        #[command(flatten)]
        runtime: RuntimePolicyArgs,
        /// The teacher's model package, as it was fitted from.
        model: PathBuf,
        events: PathBuf,
        /// The `mantra.effect-sample-request/v1alpha1`.
        request: PathBuf,
        /// The teacher's fit on every subject: a fit result or a fit's run bundle, of `model`.
        #[arg(long)]
        fit: PathBuf,
        /// `K=PATH`: the fit of `model` on fold K's training events. Repeat per fold; a fold
        /// without one has no teacher, and its rows say so.
        #[arg(long = "fold-fit")]
        fold_fits: Vec<String>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Propose compact expressions for sampled effect values (`mantra.effect-proposal/v1alpha1`):
    /// the request's library (no default), each solver's path (sequentially thresholded least
    /// squares, LASSO), the declared complexity rule, and the same selection on bootstrap
    /// resamples of the units, so correlated terms show as competing supports with their
    /// frequencies. Coefficients are unpenalized least squares on the surrogate
    /// `SparseLibraryLeastSquares`, a start for a refit and never a population estimate. Reads no
    /// model, events or fit. Not SINDy: no dynamics are identified.
    Propose {
        samples: PathBuf,
        /// The `mantra.effect-proposal-request/v1alpha1`.
        request: PathBuf,
        /// Worker threads; never changes a result.
        #[arg(long)]
        threads: Option<usize>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Lower one proposal into a model package: an `add_parameter` per coefficient and one
    /// `set_expression` on the target slot, applied under the compile gate. The expression must
    /// print and parse back to the same graph; a term the grammar has no form for is refused.
    /// Writes the new package; the source is never changed.
    Lower {
        /// The package to lower into.
        model: PathBuf,
        proposal: PathBuf,
        /// The proposal's index in the document.
        #[arg(long = "proposal", default_value_t = 0)]
        index: usize,
        /// `held` keeps a saturating term's declared kappa as a literal; `estimated` makes it a
        /// positive parameter.
        #[arg(long, value_parser = ["held", "estimated"])]
        shape: String,
        /// Lower into `model` at this fit's estimates.
        #[arg(long)]
        fit: Option<PathBuf>,
        /// Where the operations are written, as `mantra model apply --op` reads them.
        #[arg(long)]
        operations: Option<PathBuf>,
        /// Where the held-parameter request a fit of the lowered model needs is written: the
        /// reference and scale of an input with a unit are parameters in that unit, held at their
        /// declared values. Required where the lowering adds one.
        #[arg(long)]
        held_request: Option<PathBuf>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Refit lowered proposals and declared comparators (the teacher, the null, conventional
    /// forms) as `LaplaceContinuous` by `rtr` (`mantra.effect-refit-report/v1alpha1`), every
    /// other parameter started at the teacher fit's estimate, with held-out scores over folds of
    /// the subjects where the request declares them. A failed or unconverged refit is kept and
    /// named. Where the proposal read a discovery split, only the confirmation subjects are
    /// refitted; otherwise the report is labelled exploratory.
    Refit {
        #[command(flatten)]
        runtime: RuntimePolicyArgs,
        model: PathBuf,
        events: PathBuf,
        proposal: PathBuf,
        /// The `mantra.effect-refit-request/v1alpha1`.
        request: PathBuf,
        #[arg(long)]
        fit: PathBuf,
        /// `K=PATH`: the teacher's fit on fold K's training events, read by the `teacher`
        /// comparator's held-out score.
        #[arg(long = "fold-fit")]
        fold_fits: Vec<String>,
        /// Where each entry's model package and fit result are written.
        #[arg(long)]
        models: Option<PathBuf>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Replay a scripted list of programmed-network proposals against one parent package
    /// (`mantra.network-replay-report/v1alpha1`, issue #447, `docs/neural-networks.md`): each
    /// `mantra.network-edit/v1alpha1` is applied, the parameters the request frees are fitted on
    /// the training subjects as `LaplaceContinuous` by `rtr`, and the visible subjects are scored
    /// by `PlugInHeldOutDensity`. Every attempt spends a trial and is kept with its reason; the
    /// hidden subjects are scored once, after the choice, and no proposal is tried after that. A
    /// request that estimates nothing scores every model at its declared values. Proposes nothing
    /// itself.
    Replay {
        #[command(flatten)]
        runtime: RuntimePolicyArgs,
        /// The parent package.
        model: PathBuf,
        events: PathBuf,
        /// The `mantra.network-replay-request/v1alpha1`.
        request: PathBuf,
        /// The `mantra.network-proposals/v1alpha1`.
        proposals: PathBuf,
        /// The NDJSON journal of the attempts. An interrupted run given the same journal goes on
        /// from it and spends no attempt twice; another request's journal is refused.
        #[arg(long)]
        journal: PathBuf,
        /// Stop at the choice: the hidden subjects are not read, and a later run given the journal
        /// goes on with the proposals added to the script. Reading them seals the journal.
        #[arg(long)]
        visible_only: bool,
        /// Where the chosen package is written, at its training estimates. Nothing is written
        /// where the baseline is retained.
        #[arg(long)]
        selected: Option<PathBuf>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
}

impl ProposeEffectCommand {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Folds { .. } => "propose-effect-folds",
            Self::Sample { .. } => "propose-effect-sample",
            Self::Propose { .. } => "propose-effect-propose",
            Self::Lower { .. } => "propose-effect-lower",
            Self::Refit { .. } => "propose-effect-refit",
            Self::Replay { .. } => "propose-effect-replay",
        }
    }
}

/// The single-level fit at `path`, of `package`.
fn single_level(package: &model::ModelPackage, path: &Path) -> Result<fit::FitResult> {
    let fitted = fitted::read_fitted_for(package, path)?;
    match fitted.fit.single_level() {
        Some(fit) => Ok(fit.clone()),
        None => bail!(
            "mantra propose-effect reads a single-level fit; {} is a {:?} fit",
            path.display(),
            fitted.fit.latent_structure()
        ),
    }
}

/// `K=PATH` flags as one optional fit per fold.
fn fold_fits(
    package: &model::ModelPackage,
    flags: &[String],
    folds: usize,
) -> Result<Vec<Option<fit::FitResult>>> {
    let mut fits: Vec<Option<fit::FitResult>> = vec![None; folds];
    for flag in flags {
        let Some((fold, path)) = flag.split_once('=') else {
            bail!("--fold-fit takes K=PATH, not {flag:?}");
        };
        let fold: usize = fold
            .parse()
            .with_context(|| format!("--fold-fit {flag:?}: the fold is not a number"))?;
        if fold >= folds {
            bail!("--fold-fit names fold {fold} and the request declares {folds} folds");
        }
        if fits[fold].is_some() {
            bail!("--fold-fit names fold {fold} twice");
        }
        fits[fold] = Some(single_level(package, Path::new(path))?);
    }
    Ok(fits)
}

fn fingerprint(events: &Path) -> Result<String> {
    data::semantic_fingerprint(&load_events(events)?.document).map_err(anyhow::Error::msg)
}

/// A document of proposals as a lowering and a refit read it: `propose`'s
/// (`mantra.effect-proposal/v1alpha1`), or a library search on a PostRe draw bank
/// (`mantra.postre-library-search/v1alpha1`, issue #377).
fn read_view(path: &std::path::Path) -> Result<discovery::ProposalView> {
    let document: serde_json::Value = read_json(path)?;
    let schema = document
        .get("schema_version")
        .and_then(|v| v.as_str())
        .unwrap_or_default()
        .to_string();
    if schema == mantra_api::postre::library_search::POSTRE_LIBRARY_SEARCH_SCHEMA {
        let report: mantra_api::postre::library_search::LibrarySearchReport =
            serde_json::from_value(document)
                .with_context(|| format!("read {} as a library search", path.display()))?;
        return Ok(report.view());
    }
    let proposal: EffectProposal = serde_json::from_value(document)
        .with_context(|| format!("read {} as an effect proposal", path.display()))?;
    Ok((&proposal).into())
}

pub(crate) fn run(
    ctx: &Ctx<'_>,
    action: ProposeEffectCommand,
    generic_ode_solver: model::GenericOdeSolverPolicy,
) -> Result<super::Exit> {
    match action {
        ProposeEffectCommand::Folds {
            events,
            folds,
            seed,
            output_dir,
            output,
        } => {
            if folds < 2 {
                bail!("cross-fitting needs at least two folds");
            }
            let document = load_events(&events)?.document;
            let population = data::compile_event_document(&document).map_err(anyhow::Error::msg)?;
            let event_fingerprint =
                data::semantic_fingerprint(&document).map_err(anyhow::Error::msg)?;
            let assignment =
                discovery::fold_assignment(&population, folds, seed, &event_fingerprint);
            let mut training_events = Vec::new();
            for fold in 0..folds {
                let draws: Vec<(String, String)> = population
                    .subjects
                    .iter()
                    .map(|s| s.subject.0.clone())
                    .filter(|s| assignment[s] != fold)
                    .map(|s| (s.clone(), s))
                    .collect();
                let training = data::replication::resample_subjects(&document, &draws)
                    .map_err(anyhow::Error::msg)?;
                let path = output_dir.join(format!("fold_{fold}.train.events.json"));
                write_json_file(&training, &path)?;
                training_events.push(path.display().to_string());
            }
            ctx.write_json(
                &Folds {
                    schema_version: FOLDS_SCHEMA.into(),
                    folds,
                    seed,
                    event_fingerprint,
                    assignment,
                    training_events,
                },
                output.as_deref(),
            )?;
            Ok(super::Exit::Success)
        }
        ProposeEffectCommand::Sample {
            runtime,
            model: source,
            events,
            request,
            fit,
            fold_fits: flags,
            output,
        } => {
            let policy = runtime.policy(
                generic_ode_solver,
                model::DEFAULT_MAX_QUADRATURE_POINTS_PER_SUBJECT,
            )?;
            let request: SampleRequest = read_json(&request)?;
            let (package, population) = ctx.load(&source, &events)?;
            let teacher = single_level(&package, &fit)?;
            let policy = ctx.on_the_fits_solver(&policy, teacher.execution.as_ref());
            let folds = request.cross_fitting.as_ref().map_or(0, |c| c.folds);
            if folds == 0 && !flags.is_empty() {
                bail!("--fold-fit was given and the request declares no cross_fitting");
            }
            let fits = fold_fits(&package, &flags, folds)?;
            let fits: Vec<Option<&fit::FitResult>> = fits.iter().map(Option::as_ref).collect();
            let samples = {
                let _phase = ctx.progress.phase("effect samples");
                discovery::sample(
                    &discovery::SampleInputs {
                        package: &package,
                        fit: &teacher,
                        population: &population,
                        event_fingerprint: &fingerprint(&events)?,
                        policy: &policy,
                        fold_fits: &fits,
                        threads: policy.num_threads,
                    },
                    &request,
                )
                .map_err(anyhow::Error::msg)?
            };
            ctx.write_json(&samples, output.as_deref())?;
            Ok(super::Exit::Success)
        }
        ProposeEffectCommand::Propose {
            samples,
            request,
            threads,
            output,
        } => {
            let samples: EffectSamples = read_json(&samples)?;
            let request: ProposalRequest = read_json(&request)?;
            let proposal = {
                let _phase = ctx.progress.phase("effect proposal");
                discovery::propose(&samples, &request, threads).map_err(anyhow::Error::msg)?
            };
            ctx.write_json(&proposal, output.as_deref())?;
            Ok(super::Exit::Success)
        }
        ProposeEffectCommand::Lower {
            model: source,
            proposal,
            index,
            shape,
            fit,
            operations,
            held_request,
            output,
        } => {
            let document = read_view(&proposal)?;
            let bytes = fs::read(&source).with_context(|| format!("read {}", source.display()))?;
            let bytes = match fit {
                None => bytes,
                Some(path) => {
                    let mut package = model::load_model_package(&bytes)
                        .map_err(anyhow::Error::msg)?
                        .package;
                    package.scientific_model = single_level(&package, &path)?.model;
                    serde_json::to_vec(&package)?
                }
            };
            let shape = match shape.as_str() {
                "held" => ShapeTreatment::Held,
                _ => ShapeTreatment::Estimated,
            };
            let lowered =
                discovery::lower_of(&bytes, &document, index, shape).map_err(anyhow::Error::msg)?;
            if let Some(path) = operations {
                write_json_file(&lowered.operations, &path)?;
            }
            match (discovery::held_request(None, None, &lowered.held()), held_request) {
                (Some(request), Some(path)) => write_json_file(&request, &path)?,
                (Some(_), None) => bail!(
                    "the lowered model holds {} at declared values; name where the held-parameter request is written with --held-request",
                    lowered.held().join(", ")
                ),
                (None, _) => {}
            }
            ctx.frontend.note(&format!(
                "{} = {}",
                document.target.individual_parameter, lowered.expression_text
            ));
            let package: serde_json::Value = serde_json::from_slice(&lowered.bytes)?;
            ctx.write_json(&package, output.as_deref())?;
            Ok(super::Exit::Success)
        }
        ProposeEffectCommand::Refit {
            runtime,
            model: source,
            events,
            proposal,
            request,
            fit,
            fold_fits: flags,
            models,
            output,
        } => {
            let policy = runtime.policy(
                generic_ode_solver,
                model::DEFAULT_MAX_QUADRATURE_POINTS_PER_SUBJECT,
            )?;
            let document = read_view(&proposal)?;
            let request: RefitRequest = read_json(&request)?;
            let (package, population) = ctx.load(&source, &events)?;
            let teacher = single_level(&package, &fit)?;
            let policy = ctx.on_the_fits_solver(&policy, teacher.execution.as_ref());
            let folds = request.held_out.as_ref().map_or(0, |h| h.folds);
            let fits = fold_fits(&package, &flags, folds)?;
            let fits: Vec<Option<&fit::FitResult>> = fits.iter().map(Option::as_ref).collect();
            let (report, artifacts) = {
                let _phase = ctx.progress.phase("effect refits");
                discovery::refit_of(
                    &discovery::RefitInputs {
                        package: &package,
                        fit: &teacher,
                        population: &population,
                        event_fingerprint: &fingerprint(&events)?,
                        policy: &policy,
                        fold_fits: &fits,
                        threads: policy.num_threads,
                    },
                    &document,
                    &request,
                )
                .map_err(anyhow::Error::msg)?
            };
            if let Some(directory) = models {
                for artifact in &artifacts {
                    let package: serde_json::Value = serde_json::from_slice(&artifact.model)?;
                    write_json_file(
                        &package,
                        &directory.join(format!("{}.model.json", artifact.name)),
                    )?;
                    if let Some(fit) = &artifact.fit {
                        write_json_file(
                            fit,
                            &directory.join(format!("{}.fit.json", artifact.name)),
                        )?;
                    }
                }
            }
            ctx.write_json(&report, output.as_deref())?;
            Ok(super::Exit::Success)
        }
        ProposeEffectCommand::Replay {
            runtime,
            model: source,
            events,
            request,
            proposals,
            journal,
            visible_only,
            selected,
            output,
        } => {
            let policy = runtime.policy(
                generic_ode_solver,
                model::DEFAULT_MAX_QUADRATURE_POINTS_PER_SUBJECT,
            )?;
            let request: discovery::ReplayRequest = read_json(&request)?;
            let proposals: discovery::NetworkProposals = read_json(&proposals)?;
            let package = super::model_cli::load_package(&source)?;
            let document = load_events(&events)?.document;
            let outcome = {
                let _phase = ctx.progress.phase("network replay");
                discovery::replay(
                    &discovery::ReplayInputs {
                        parent: &package,
                        events: &document,
                        policy: &policy,
                        journal: &journal,
                        visible_only,
                    },
                    &request,
                    &proposals,
                )
                .map_err(anyhow::Error::msg)?
            };
            if let (Some(path), Some(package)) = (&selected, &outcome.selected) {
                write_json_file(package, path)?;
            }
            ctx.write_json(&outcome.report, output.as_deref())?;
            Ok(super::Exit::Success)
        }
    }
}

//! `mantra discriminate` (issue #238, `docs/model-discrimination.md`; research): one prespecified
//! pair of rival models judged by a declared statistic and decision rule. `check` resolves the
//! request against the two packages and the events, `apply` judges the observed events, and
//! `study` estimates the rule's operating characteristics by simulating each declared scenario
//! and refitting both models to every dataset.

use super::{load_events, read_json, Ctx, RuntimePolicyArgs};
use anyhow::{Context, Result};
use clap::{Args, Subcommand};
use mantra_api::discrimination::{
    self, dataset::Pair, request::DesignSpec, request::Generator, study, CheckpointFile,
    DiscriminationReport, DiscriminationRequest, NoStore, OutcomeStore, StudyInputs,
};
use mantra_api::{data, model};
use schemars::JsonSchema;
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub const CHECK_REPORT_SCHEMA: &str = "mantra.model-discrimination-check/v1alpha1";

/// What every leaf reads.
#[derive(Debug, Args)]
pub struct Inputs {
    #[command(flatten)]
    runtime: RuntimePolicyArgs,
    /// Model A's package.
    model_a: PathBuf,
    /// Model B's package.
    model_b: PathBuf,
    /// The events: the observed dataset for `apply`, the design template for `study`.
    events: PathBuf,
    /// The `mantra.model-discrimination-request/v1alpha1`; the paths it names are read beside it.
    request: PathBuf,
    #[arg(long)]
    output: Option<PathBuf>,
}

// Each leaf carries the runtime-policy flags; clap builds the command once per process.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Subcommand)]
pub enum DiscriminateCommand {
    /// Resolve the request against the two packages and the events and report what a study would
    /// run: each model's estimated coordinates, the statistic, the thresholds that need no
    /// calibration, the designs and the cells with their replicate counts. Every refusal is by
    /// name; nothing is simulated or fitted.
    Check {
        #[command(flatten)]
        inputs: Inputs,
    },
    /// Fit both models to the events and judge the dataset by the request's rule
    /// (`mantra.model-discrimination-report/v1alpha1`, its `observed` section): the statistic, the
    /// endpoint evidence and `prefer_a`, `prefer_b` or `indeterminate` with its reason. An
    /// empirical threshold is read from `--calibration`, a study report of the same request.
    Apply {
        #[command(flatten)]
        inputs: Inputs,
        /// A study report of the same request, for the empirical thresholds.
        #[arg(long)]
        calibration: Option<PathBuf>,
        /// The design of the calibrating report whose thresholds apply.
        #[arg(long, requires = "calibration")]
        design: Option<String>,
    },
    /// Estimate the rule's operating characteristics by full simulation and refitting: per design,
    /// scenario and truth point, the probability of each decision and of each named failure with
    /// Clopper-Pearson intervals over every replicate run, the type-I error or power of a scenario
    /// declared a hypothesis, and each empirical threshold with its order-statistic interval, from
    /// calibration streams the evaluation never reads.
    Study {
        #[command(flatten)]
        inputs: Inputs,
        /// An append-only NDJSON of every replicate's outcome: a run given an existing one reads
        /// the outcomes it holds instead of recomputing them and reports exactly what a fresh run
        /// would. It holds the fits and their evidence, so a request that changes only the
        /// statistic, the rule, the gates or the replicate counts reads the same file without
        /// refitting; a checkpoint of other models, events, fit specifications, scenarios,
        /// designs or seed is refused.
        #[arg(long)]
        checkpoint: Option<PathBuf>,
    },
    /// Mapped power (after Monte Carlo mapped power): per design, scenario and truth point, one
    /// large dataset, both models fitted to it once, and the units' paired terms resampled at
    /// the design's size (`mantra.model-discrimination-mapped-report/v1alpha1`). An accelerator
    /// to be read beside a study, never the reference: a null scenario, a unit that is not the
    /// subject, a non-additive objective and an endpoint-reading statistic are refused by name.
    /// It calibrates no threshold: an empirical one is read from `--calibration`.
    Mapped {
        #[command(flatten)]
        inputs: Inputs,
        /// A study report of the same request, for the empirical thresholds.
        #[arg(long)]
        calibration: Option<PathBuf>,
        /// The design of the calibrating report whose thresholds apply.
        #[arg(long, requires = "calibration")]
        design: Option<String>,
    },
    /// Parametric accelerators of a nested likelihood-ratio test's power
    /// (`mantra.model-discrimination-parametric-report/v1alpha1`): the statistic under each
    /// alternative read as noncentral chi-square, its noncentrality fitted to a study's first
    /// replicates (read from and written to `--checkpoint`, the study's own) or computed from
    /// the first-order information at the null with nothing simulated. Regular theory, to be
    /// read beside a study; any other statistic is refused.
    Parametric {
        #[command(flatten)]
        inputs: Inputs,
        #[arg(long)]
        checkpoint: Option<PathBuf>,
        /// A study report of the same request, for an empirical threshold.
        #[arg(long)]
        calibration: Option<PathBuf>,
        #[arg(long, requires = "calibration")]
        design: Option<String>,
    },
    /// Geometry diagnostics of the pair over each design
    /// (`mantra.model-discrimination-geometry-report/v1alpha1`): separations of the predicted
    /// laws, a nested pair's tested direction in the first-order information (its efficient
    /// information, local noncentrality and angle to the nuisance tangent space), and the
    /// baselines (raw prediction distance, condition number, log determinant). Nothing is
    /// simulated or fitted. Diagnostics, never a power.
    Geometry {
        #[command(flatten)]
        inputs: Inputs,
    },
}

impl DiscriminateCommand {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Check { .. } => "discriminate-check",
            Self::Apply { .. } => "discriminate-apply",
            Self::Study { .. } => "discriminate-study",
            Self::Mapped { .. } => "discriminate-mapped",
            Self::Parametric { .. } => "discriminate-parametric",
            Self::Geometry { .. } => "discriminate-geometry",
        }
    }

    fn inputs(&self) -> &Inputs {
        match self {
            Self::Check { inputs }
            | Self::Geometry { inputs }
            | Self::Apply { inputs, .. }
            | Self::Study { inputs, .. }
            | Self::Mapped { inputs, .. }
            | Self::Parametric { inputs, .. } => inputs,
        }
    }
}

#[derive(Debug, Serialize, JsonSchema)]
pub struct CheckedDesign {
    pub design: String,
    pub subjects: usize,
    pub informative_records: u64,
}

#[derive(Debug, Serialize, JsonSchema)]
pub struct CheckedCell {
    pub scenario: String,
    pub point: String,
    pub generator: String,
    /// Calibration replicates per design; zero where no empirical threshold names the scenario.
    pub calibration_replicates: usize,
    /// The most evaluation replicates per design.
    pub evaluation_replicates: usize,
}

#[derive(Debug, Serialize, JsonSchema)]
pub struct CheckReport {
    pub schema_version: String,
    pub a: discrimination::report::ModelSummary,
    pub b: discrimination::report::ModelSummary,
    pub statistic: discrimination::report::StatisticDeclaration,
    /// Each threshold as far as it is known before a study: an empirical one has no value yet.
    pub thresholds: Vec<discrimination::ResolvedThreshold>,
    pub designs: Vec<CheckedDesign>,
    pub cells: Vec<CheckedCell>,
    /// Datasets a study simulates, each fitted by both models.
    pub datasets: usize,
}

struct Resolved {
    a: model::ModelPackage,
    b: model::ModelPackage,
    template: data::CanonicalEventDocument,
    externals: BTreeMap<String, model::ModelPackage>,
    design_events: BTreeMap<String, data::CanonicalEventDocument>,
    request: DiscriminationRequest,
    policy: model::RuntimePolicy,
    /// Every file read, in a fixed order: what a checkpoint's outcomes are computed from.
    bytes: Vec<Vec<u8>>,
}

fn resolve(
    ctx: &Ctx<'_>,
    inputs: &Inputs,
    generic_ode_solver: model::GenericOdeSolverPolicy,
) -> Result<Resolved> {
    let policy = inputs.runtime.policy(
        generic_ode_solver,
        model::DEFAULT_MAX_QUADRATURE_POINTS_PER_SUBJECT,
    )?;
    let request: DiscriminationRequest = read_json(&inputs.request)?;
    request.validate().map_err(anyhow::Error::msg)?;
    let beside = inputs.request.parent().unwrap_or_else(|| Path::new("."));
    // `load` refuses what this command is not taught (a FREM model, model-event rules) and checks
    // each model's units against the events.
    let (a, _) = ctx.load(&inputs.model_a, &inputs.events)?;
    let (b, _) = ctx.load(&inputs.model_b, &inputs.events)?;
    let template = load_events(&inputs.events)?.document;
    // The request enters by what defines the fits, so a checkpoint serves every statistic and
    // rule over them.
    let mut bytes = vec![
        study::fits_identity(&request)
            .map_err(anyhow::Error::msg)?
            .into_bytes(),
        std::fs::read(&inputs.model_a)?,
        std::fs::read(&inputs.model_b)?,
        std::fs::read(&inputs.events)?,
    ];
    let mut externals = BTreeMap::new();
    for scenario in &request.scenarios {
        if let Generator::External { model: named } = &scenario.generator {
            let path = beside.join(named);
            let (package, _) = ctx
                .load(&path, &inputs.events)
                .with_context(|| format!("scenario `{}`: {}", scenario.id, path.display()))?;
            if externals.insert(named.clone(), package).is_none() {
                bytes.push(std::fs::read(&path)?);
            }
        }
    }
    let mut design_events = BTreeMap::new();
    for design in &request.designs {
        if let DesignSpec::Events { id, events } = design {
            let path = beside.join(events);
            let document = load_events(&path)
                .with_context(|| format!("design `{id}`: {}", path.display()))?
                .document;
            if design_events.insert(events.clone(), document).is_none() {
                bytes.push(std::fs::read(&path)?);
            }
        }
    }
    Ok(Resolved {
        a,
        b,
        template,
        externals,
        design_events,
        request,
        policy,
        bytes,
    })
}

fn check(resolved: &Resolved) -> Result<CheckReport> {
    let request = &resolved.request;
    let pair = Pair::new(&resolved.a, &resolved.b, request, &resolved.policy)
        .map_err(anyhow::Error::msg)?;
    let head = study::report_head(&pair, request).map_err(anyhow::Error::msg)?;
    let thresholds = study::fixed_thresholds(&pair, request)
        .map_err(anyhow::Error::msg)?
        .into_iter()
        .zip(request.decision.thresholds())
        .map(|((name, resolved), (_, spec))| {
            resolved.unwrap_or_else(|| {
                let mut empirical = discrimination::decision::empirical(
                    name,
                    match spec {
                        discrimination::request::ThresholdSpec::Empirical { scenario, .. } => {
                            scenario
                        }
                        _ => "",
                    },
                    match spec {
                        discrimination::request::ThresholdSpec::Empirical { level, .. } => *level,
                        _ => 0.5,
                    },
                    match spec {
                        discrimination::request::ThresholdSpec::Empirical { composite, .. } => {
                            *composite
                        }
                        _ => Default::default(),
                    },
                    &[],
                    request.interval_level,
                );
                empirical.note = Some("calibrated by a study".into());
                empirical
            })
        })
        .collect();
    let inputs = StudyInputs {
        a: &resolved.a,
        b: &resolved.b,
        externals: &resolved.externals,
        template: &resolved.template,
        design_events: &resolved.design_events,
        request,
        policy: &resolved.policy,
        store: &NoStore,
    };
    let mut designs = Vec::new();
    for design in request.designs() {
        let document = study::materialize(&design, &resolved.template, &resolved.design_events)
            .map_err(anyhow::Error::msg)?;
        let population = data::compile_event_document(&document).map_err(anyhow::Error::msg)?;
        // Every generator compiles against every design, at every truth point.
        for scenario in &request.scenarios {
            for point in scenario.points() {
                let (package, _) =
                    study::truth_package(&inputs, scenario, &point).map_err(anyhow::Error::msg)?;
                mantra_api::fit::compile_with_held(&package, None, &population)
                    .map_err(anyhow::Error::msg)
                    .with_context(|| {
                        format!(
                            "design `{}`, scenario `{}`, truth `{}`",
                            design.id(),
                            scenario.id,
                            point.id
                        )
                    })?;
            }
        }
        for (index, side) in ["a", "b"].into_iter().enumerate() {
            mantra_api::fit::compile_with_held(
                pair.packages[index],
                pair.fits[index].held.as_ref(),
                &population,
            )
            .map_err(anyhow::Error::msg)
            .with_context(|| format!("design `{}`, model {side}", design.id()))?;
        }
        let counts = mantra_api::project::comparison::event_counts(&document);
        designs.push(CheckedDesign {
            design: design.id().into(),
            subjects: counts.subjects.len(),
            informative_records: counts.observed + counts.censored + counts.aggregate,
        });
    }
    let calibrated = request.calibration_scenarios();
    let cells: Vec<CheckedCell> = request
        .scenarios
        .iter()
        .flat_map(|scenario| {
            let calibration = if calibrated.contains(&scenario.id) {
                request.replicates.calibration
            } else {
                0
            };
            scenario.points().into_iter().map(move |point| CheckedCell {
                scenario: scenario.id.clone(),
                point: point.id,
                generator: scenario.generator.word().into(),
                calibration_replicates: calibration,
                evaluation_replicates: request.replicates.evaluation,
            })
        })
        .collect();
    let datasets = designs.len()
        * cells
            .iter()
            .map(|cell| cell.calibration_replicates + cell.evaluation_replicates)
            .sum::<usize>();
    Ok(CheckReport {
        schema_version: CHECK_REPORT_SCHEMA.into(),
        a: head.a,
        b: head.b,
        statistic: head.statistic,
        thresholds,
        designs,
        cells,
        datasets,
    })
}

/// The checkpoint at `path`, under the fingerprint of everything the fits are computed from.
fn open_checkpoint(resolved: &Resolved, path: Option<&Path>) -> Result<Option<CheckpointFile>> {
    path.map(|path| {
        let parts: Vec<&[u8]> = resolved.bytes.iter().map(Vec::as_slice).collect();
        let fingerprint = mantra_api::interop::checkpoint::fingerprint(&parts);
        CheckpointFile::open(path, &fingerprint).map_err(anyhow::Error::msg)
    })
    .transpose()
}

/// The calibrating report and the design of it whose thresholds apply.
fn calibrating(
    calibration: Option<&Path>,
    design: Option<&String>,
) -> Result<Option<(DiscriminationReport, String)>> {
    let Some(path) = calibration else {
        return Ok(None);
    };
    let report: DiscriminationReport = read_json(path)?;
    let design = match (design, report.designs.as_slice()) {
        (Some(design), _) => design.clone(),
        (None, [only]) => only.design.clone(),
        (None, designs) => anyhow::bail!(
            "the calibrating report has {} designs: name one with --design",
            designs.len()
        ),
    };
    Ok(Some((report, design)))
}

pub(crate) fn run(
    ctx: &Ctx<'_>,
    action: DiscriminateCommand,
    generic_ode_solver: model::GenericOdeSolverPolicy,
) -> Result<super::Exit> {
    let inputs = action.inputs();
    let resolved = resolve(ctx, inputs, generic_ode_solver)?;
    let output = inputs.output.as_deref();
    match &action {
        DiscriminateCommand::Check { .. } => ctx.write_json(&check(&resolved)?, output)?,
        DiscriminateCommand::Apply {
            calibration,
            design,
            ..
        } => {
            let calibrated = calibrating(calibration.as_deref(), design.as_ref())?;
            // A prior converted from a fit of these observed events would count them twice.
            let priors: Vec<_> = [&resolved.request.models.a, &resolved.request.models.b]
                .into_iter()
                .filter_map(|model| model.fit.population_prior.as_deref())
                .collect();
            if !priors.is_empty() {
                let bytes = std::fs::read(&inputs.events)
                    .with_context(|| format!("read {}", inputs.events.display()))?;
                let digest = mantra_api::interop::bundle::compute_sha256(&bytes);
                for prior in priors {
                    mantra_api::fit::population_prior::refuse_reused_events(prior, &digest)
                        .map_err(anyhow::Error::msg)?;
                }
            }
            let report = {
                let _phase = ctx.progress.phase("fit both models");
                discrimination::apply(
                    &resolved.a,
                    &resolved.b,
                    &resolved.template,
                    &resolved.request,
                    &resolved.policy,
                    calibrated
                        .as_ref()
                        .map(|(report, design)| (report, design.as_str())),
                )
                .map_err(anyhow::Error::msg)?
            };
            ctx.write_json(&report, output)?;
        }
        DiscriminateCommand::Mapped {
            calibration,
            design,
            ..
        } => {
            let calibrated = calibrating(calibration.as_deref(), design.as_ref())?;
            let report = {
                let _phase = ctx.progress.phase("mapped power");
                discrimination::mapped::run_mapped(&discrimination::mapped::MappedInputs {
                    a: &resolved.a,
                    b: &resolved.b,
                    externals: &resolved.externals,
                    template: &resolved.template,
                    design_events: &resolved.design_events,
                    request: &resolved.request,
                    policy: &resolved.policy,
                    calibrated: calibrated
                        .as_ref()
                        .map(|(report, design)| (report, design.as_str())),
                })
                .map_err(anyhow::Error::msg)?
            };
            ctx.write_json(&report, output)?;
        }
        DiscriminateCommand::Geometry { .. } => {
            let report = discrimination::geometry::run_geometry(&StudyInputs {
                a: &resolved.a,
                b: &resolved.b,
                externals: &resolved.externals,
                template: &resolved.template,
                design_events: &resolved.design_events,
                request: &resolved.request,
                policy: &resolved.policy,
                store: &NoStore,
            })
            .map_err(anyhow::Error::msg)?;
            ctx.write_json(&report, output)?;
        }
        DiscriminateCommand::Parametric {
            checkpoint,
            calibration,
            design,
            ..
        } => {
            let calibrated = calibrating(calibration.as_deref(), design.as_ref())?;
            let file = open_checkpoint(&resolved, checkpoint.as_deref())?;
            let store: &dyn OutcomeStore = file.as_ref().map_or(&NoStore, |file| file);
            let report = {
                let _phase = ctx.progress.phase("parametric power");
                discrimination::parametric::run_parametric(
                    &StudyInputs {
                        a: &resolved.a,
                        b: &resolved.b,
                        externals: &resolved.externals,
                        template: &resolved.template,
                        design_events: &resolved.design_events,
                        request: &resolved.request,
                        policy: &resolved.policy,
                        store,
                    },
                    calibrated
                        .as_ref()
                        .map(|(report, design)| (report, design.as_str())),
                )
                .map_err(anyhow::Error::msg)?
            };
            ctx.write_json(&report, output)?;
        }
        DiscriminateCommand::Study { checkpoint, .. } => {
            let file = open_checkpoint(&resolved, checkpoint.as_deref())?;
            let store: &dyn OutcomeStore = file.as_ref().map_or(&NoStore, |file| file);
            let report = {
                let _phase = ctx.progress.phase("model discrimination study");
                discrimination::run_study(&StudyInputs {
                    a: &resolved.a,
                    b: &resolved.b,
                    externals: &resolved.externals,
                    template: &resolved.template,
                    design_events: &resolved.design_events,
                    request: &resolved.request,
                    policy: &resolved.policy,
                    store,
                })
                .map_err(anyhow::Error::msg)?
            };
            ctx.write_json(&report, output)?;
        }
    }
    Ok(super::Exit::Success)
}

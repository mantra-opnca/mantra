//! `mantra pbpk` (issue #342, `docs/pbpk.md`): physiologically based pharmacokinetic workflows.
//! `compile` turns a system, a model and its compounds into an ordinary model package with its
//! translation certificate; the other leaves audit it, run virtual trials and populations over a
//! protocol, calibrate it under a named `mantra-qsp` objective, and evaluate a credibility plan.

use super::{read_json, Ctx, RuntimePolicyArgs};
use anyhow::{Context, Result};
use clap::{Args, Subcommand};
use mantra_api::model;
use mantra_api::pbpk::{
    self, CredibilityPlan, PbpkAnalysisRequest, PbpkCompound, PbpkModel, PbpkPopulation,
    PbpkProtocol, PbpkSystem,
};
use mantra_api::qsp::QspMeasurements;
use std::fs;
use std::path::PathBuf;

/// The documents every leaf compiles.
#[derive(Debug, Args)]
pub struct Inputs {
    /// The `mantra.pbpk-system/v1alpha1`: organs, volumes, flows, compositions.
    system: PathBuf,
    /// The `mantra.pbpk-model/v1alpha1`: template, tissue submodels, routes, observations.
    model: PathBuf,
    /// A `mantra.pbpk-compound/v1alpha1`; repeat for the perpetrator of a declared interaction.
    #[arg(long = "compound", required = true)]
    compounds: Vec<PathBuf>,
}

#[derive(Debug, Subcommand)]
pub enum PbpkCommand {
    /// Compile the system, model and compounds into an ordinary `mantra.model-package/v1alpha5`
    /// with one `generic_ode` component: every flow, transfer, clearance and sink a declared
    /// reaction, the derivatives written from them and proved equal to `N v`, every quantity in
    /// a verified unit, the sinks explicit states. The translation certificate and construct map
    /// are in the package's `extensions.pbpk` (outside its semantic hash) and, with
    /// `--certificate`, in a file of their own. Every mismatch is refused by name.
    Compile {
        #[command(flatten)]
        inputs: Inputs,
        /// Where to write the certificate and construct map as well.
        #[arg(long)]
        certificate: Option<PathBuf>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Audit the system's flow and volume balances, the compiled plan's units and reaction proof
    /// and, with a protocol, the mass ledger of every compound read from the states on a grid
    /// along each arm without a perpetrator (`mantra.pbpk-audit/v1alpha1`).
    Audit {
        #[command(flatten)]
        runtime: RuntimePolicyArgs,
        #[command(flatten)]
        inputs: Inputs,
        /// A `mantra.pbpk-protocol/v1alpha1` whose arms the mass ledgers follow.
        #[arg(long)]
        protocol: Option<PathBuf>,
        /// The ledger grid's step, in the model's time unit.
        #[arg(long, default_value_t = 1.0, requires = "protocol")]
        step: f64,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Run a virtual trial (`mantra.pbpk-trial-report/v1alpha1`): the protocol's arms over the
    /// typical subject or, with `--ledger`, every accepted candidate of a population ledger; the
    /// sampled predictions, each exposure metric per subject and arm by the engine's derived
    /// metrics, and each exposure ratio paired per subject with its geometric mean and quantiles.
    /// A perpetrator arm simulates the perpetrator's own compiled package first and hands its
    /// unbound liver concentration to the victim as the interaction covariate's step series.
    /// Every requested subject stays in the denominators; a failure is named, never dropped.
    Trial {
        #[command(flatten)]
        runtime: RuntimePolicyArgs,
        #[command(flatten)]
        inputs: Inputs,
        /// The `mantra.pbpk-protocol/v1alpha1`.
        protocol: PathBuf,
        /// A population ledger (`pbpk population --ledger`) whose accepted candidates are the
        /// subjects.
        #[arg(long)]
        ledger: Option<PathBuf>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Draw a virtual population (`mantra.pbpk-population/v1alpha1`) over the compiled
    /// parameters, each candidate on its own keyed stream, screen it by the declared constraints
    /// and plausibility rules on the protocol's arms (none with a perpetrator), and write every
    /// candidate to the ledger with its status; the report
    /// (`mantra.pbpk-population-report/v1alpha1`) counts the requested, accepted, rejected and
    /// failed candidates. The draw and screen are `mantra qsp cohort`'s, unchanged.
    Population {
        #[command(flatten)]
        runtime: RuntimePolicyArgs,
        #[command(flatten)]
        inputs: Inputs,
        /// The `mantra.pbpk-protocol/v1alpha1`.
        protocol: PathBuf,
        /// The `mantra.pbpk-population/v1alpha1`.
        population: PathBuf,
        /// Where to write the ledger (`mantra.qsp-cohort-ledger/v1alpha1` NDJSON).
        #[arg(long)]
        ledger: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Calibrate the compiled package to measurements of the protocol's arms under the request's
    /// named objective (`DeterministicMechanisticLikelihood` or `WeightedResidualCost`), the
    /// named parameters estimated and every other held: `mantra qsp fit` on the compiled package
    /// and the protocol as a QSP protocol, unchanged, so the result is a
    /// `mantra.qsp-fit-result/v1alpha1` every marginal-fit reader refuses by name.
    Calibrate {
        #[command(flatten)]
        runtime: RuntimePolicyArgs,
        #[command(flatten)]
        inputs: Inputs,
        /// The `mantra.pbpk-protocol/v1alpha1` (no arm with a perpetrator).
        protocol: PathBuf,
        /// The `mantra.qsp-measurements/v1alpha1`: rows by arm (as experiment), observation (as
        /// endpoint) and time.
        measurements: PathBuf,
        /// The `mantra.pbpk-analysis-request/v1alpha1`.
        request: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Evaluate a credibility plan (`mantra.pbpk-credibility-plan/v1alpha1`): each verification
    /// activity (flow balance, unit audit, reaction proof, mass conservation, thread
    /// reproducibility) and each validation activity (an exposure or the concentrations within a
    /// declared fold of observed values) on the typical subject under the protocol, reported by
    /// category with its criterion (`mantra.pbpk-credibility-report/v1alpha1`). The report states
    /// that it is not a regulatory endorsement, a qualification or a claim of validated status.
    Credibility {
        #[command(flatten)]
        runtime: RuntimePolicyArgs,
        #[command(flatten)]
        inputs: Inputs,
        /// The `mantra.pbpk-protocol/v1alpha1`.
        protocol: PathBuf,
        /// The `mantra.pbpk-credibility-plan/v1alpha1`.
        plan: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
    },
}

impl PbpkCommand {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Compile { .. } => "pbpk-compile",
            Self::Audit { .. } => "pbpk-audit",
            Self::Trial { .. } => "pbpk-trial",
            Self::Population { .. } => "pbpk-population",
            Self::Calibrate { .. } => "pbpk-calibrate",
            Self::Credibility { .. } => "pbpk-credibility",
        }
    }
}

struct Loaded {
    system: PbpkSystem,
    model: PbpkModel,
    compounds: Vec<PbpkCompound>,
    compiled: pbpk::Compiled,
}

fn load(ctx: &Ctx<'_>, inputs: &Inputs) -> Result<Loaded> {
    let (system, model, compounds) = {
        let _phase = ctx.progress.phase("load");
        let system: PbpkSystem = read_json(&inputs.system)?;
        let model: PbpkModel = read_json(&inputs.model)?;
        let compounds: Vec<PbpkCompound> = inputs
            .compounds
            .iter()
            .map(|path| read_json(path))
            .collect::<Result<_>>()?;
        (system, model, compounds)
    };
    let compiled = {
        let _phase = ctx.progress.phase("compile");
        pbpk::compile(&system, &model, &compounds).map_err(anyhow::Error::msg)?
    };
    ctx.warn_compilation_notices(&compiled.plan);
    Ok(Loaded {
        system,
        model,
        compounds,
        compiled,
    })
}

impl Loaded {
    fn trial_inputs<'a>(
        &'a self,
        protocol: &'a PbpkProtocol,
        ledger: Option<&'a mantra_api::qsp::cohort::Ledger>,
        policy: &'a model::RuntimePolicy,
    ) -> pbpk::trial::TrialInputs<'a> {
        pbpk::trial::TrialInputs {
            system: &self.system,
            model: &self.model,
            compounds: &self.compounds,
            compiled: &self.compiled,
            protocol,
            ledger,
            policy,
        }
    }
}

pub(crate) fn run(
    ctx: &Ctx<'_>,
    command: PbpkCommand,
    generic_ode_solver: model::GenericOdeSolverPolicy,
) -> Result<super::Exit> {
    match command {
        PbpkCommand::Compile {
            inputs,
            certificate,
            output,
        } => {
            let loaded = load(ctx, &inputs)?;
            let lossy = loaded
                .compiled
                .certificate
                .entries
                .iter()
                .filter(|e| {
                    !matches!(
                        e.class,
                        mantra_api::interop::TranslationClass::Exact
                            | mantra_api::interop::TranslationClass::EquivalentRewrite
                    )
                })
                .count();
            if lossy > 0 {
                ctx.frontend.warning(&format!(
                    "{lossy} construct(s) are not translated exactly; see the certificate"
                ));
            }
            if let Some(path) = certificate {
                let written = pbpk::CompiledPbpk::new(
                    loaded.compiled.certificate.clone(),
                    loaded.compiled.construct_map.clone(),
                );
                fs::write(&path, serde_json::to_vec_pretty(&written)?)
                    .with_context(|| format!("write {}", path.display()))?;
            }
            ctx.write_json(&loaded.compiled.package, output.as_deref())?;
        }
        PbpkCommand::Audit {
            runtime,
            inputs,
            protocol,
            step,
            output,
        } => {
            let policy = runtime.policy(
                generic_ode_solver,
                model::DEFAULT_MAX_QUADRATURE_POINTS_PER_SUBJECT,
            )?;
            let loaded = load(ctx, &inputs)?;
            let protocol: Option<PbpkProtocol> = protocol.as_deref().map(read_json).transpose()?;
            let mut report = pbpk::audit::audit(&loaded.system, &loaded.compiled, None, &policy)
                .map_err(anyhow::Error::msg)?;
            if let Some(protocol) = &protocol {
                let _phase = ctx.progress.phase("mass ledgers");
                protocol
                    .validate_against(&loaded.model)
                    .map_err(anyhow::Error::msg)?;
                let trial_inputs = loaded.trial_inputs(protocol, None, &policy);
                for arm in protocol.arms.iter().filter(|a| a.perpetrator.is_none()) {
                    let population = pbpk::trial::typical_population(&trial_inputs, arm, None)
                        .map_err(anyhow::Error::msg)?;
                    let end = protocol.horizon(arm);
                    let ledgers = pbpk::audit::mass_ledgers(
                        &loaded.compiled,
                        &population,
                        0.0,
                        end,
                        step,
                        &policy,
                    )
                    .map_err(anyhow::Error::msg)?;
                    report
                        .mass_ledgers
                        .extend(ledgers.into_iter().map(|mut ledger| {
                            ledger.subject = format!("{}:{}", arm.id, ledger.subject);
                            ledger
                        }));
                }
            }
            if !report.flows.balanced {
                ctx.frontend
                    .warning("the system's organ flows do not sum to the cardiac output");
            }
            let worst = report
                .mass_ledgers
                .iter()
                .map(|l| l.max_relative_residual)
                .fold(0.0f64, f64::max);
            if worst > 1e-6 {
                ctx.frontend.warning(&format!(
                    "the mass ledger's largest relative residual is {worst:.3e}"
                ));
            }
            ctx.write_json(&report, output.as_deref())?;
        }
        PbpkCommand::Trial {
            runtime,
            inputs,
            protocol,
            ledger,
            output,
        } => {
            let policy = runtime.policy(
                generic_ode_solver,
                model::DEFAULT_MAX_QUADRATURE_POINTS_PER_SUBJECT,
            )?;
            let loaded = load(ctx, &inputs)?;
            let protocol: PbpkProtocol = read_json(&protocol)?;
            let ledger = match ledger {
                Some(path) => {
                    let bytes =
                        fs::read(&path).with_context(|| format!("read {}", path.display()))?;
                    Some(pbpk::population::read_ledger(&bytes).map_err(anyhow::Error::msg)?)
                }
                None => None,
            };
            let report = {
                let _phase = ctx.progress.phase("trial");
                pbpk::trial::run(&loaded.trial_inputs(&protocol, ledger.as_ref(), &policy))
                    .map_err(anyhow::Error::msg)?
            };
            let failed: usize = report.arms.iter().map(|a| a.failures.len()).sum();
            if failed > 0 {
                ctx.progress.failures("failed_subjects", failed);
                ctx.frontend.warning(&format!(
                    "{failed} subject-arm simulation(s) failed; each is in the report with its \
                     reason"
                ));
            }
            ctx.write_json(&report, output.as_deref())?;
        }
        PbpkCommand::Population {
            runtime,
            inputs,
            protocol,
            population,
            ledger,
            output,
        } => {
            let policy = runtime.policy(
                generic_ode_solver,
                model::DEFAULT_MAX_QUADRATURE_POINTS_PER_SUBJECT,
            )?;
            let loaded = load(ctx, &inputs)?;
            let protocol: PbpkProtocol = read_json(&protocol)?;
            let population: PbpkPopulation = read_json(&population)?;
            let (report, bytes) = {
                let _phase = ctx.progress.phase("population");
                pbpk::population::run(
                    &population,
                    &loaded.compiled,
                    &protocol,
                    &loaded.model,
                    &policy,
                )
                .map_err(anyhow::Error::msg)?
            };
            fs::write(&ledger, &bytes).with_context(|| format!("write {}", ledger.display()))?;
            let failed: usize = report.failed.values().sum();
            if failed > 0 {
                ctx.progress.failures("failed_candidates", failed);
                ctx.frontend.warning(&format!(
                    "{failed} candidate(s) could not be simulated; each is in the ledger with its \
                     reason"
                ));
            }
            if report.accepted == 0 {
                ctx.frontend
                    .warning("no candidate was accepted: the population has no subject");
            }
            ctx.write_json(&report, output.as_deref())?;
        }
        PbpkCommand::Calibrate {
            runtime,
            inputs,
            protocol,
            measurements,
            request,
            output,
        } => {
            let policy = runtime.policy(
                generic_ode_solver,
                model::DEFAULT_MAX_QUADRATURE_POINTS_PER_SUBJECT,
            )?;
            let loaded = load(ctx, &inputs)?;
            let protocol: PbpkProtocol = read_json(&protocol)?;
            let measurements: QspMeasurements = read_json(&measurements)?;
            let request: PbpkAnalysisRequest = read_json(&request)?;
            let qsp_protocol = protocol
                .to_qsp_protocol(&loaded.model)
                .map_err(anyhow::Error::msg)?;
            let calibration = request
                .to_calibration_request(&loaded.compiled)
                .map_err(anyhow::Error::msg)?;
            let result = {
                let _phase = ctx.progress.phase("fit");
                mantra_api::qsp::fit::fit(
                    &loaded.compiled.package,
                    &qsp_protocol,
                    &measurements,
                    &calibration,
                    &policy,
                )
                .map_err(anyhow::Error::msg)?
            };
            ctx.write_json(&result, output.as_deref())?;
            if !result.failures.is_empty() {
                ctx.progress
                    .failures("failed_experiments", result.failures.len());
                let named: Vec<String> = result
                    .failures
                    .iter()
                    .map(|f| format!("{} ({}): {}", f.experiment, f.subject, f.reason))
                    .collect();
                ctx.frontend.warning(&format!(
                    "{} arm replicate(s) failed at the point reported, so the objective is \
                     undefined and the result has no total: {}",
                    named.len(),
                    named.join("; ")
                ));
                return Ok(super::Exit::Failure);
            }
        }
        PbpkCommand::Credibility {
            runtime,
            inputs,
            protocol,
            plan,
            output,
        } => {
            let policy = runtime.policy(
                generic_ode_solver,
                model::DEFAULT_MAX_QUADRATURE_POINTS_PER_SUBJECT,
            )?;
            let loaded = load(ctx, &inputs)?;
            let protocol: PbpkProtocol = read_json(&protocol)?;
            let plan: CredibilityPlan = read_json(&plan)?;
            let report = {
                let _phase = ctx.progress.phase("credibility");
                pbpk::credibility::evaluate(
                    &plan,
                    &pbpk::credibility::CredibilityInputs {
                        system: &loaded.system,
                        model: &loaded.model,
                        compounds: &loaded.compounds,
                        compiled: &loaded.compiled,
                        protocol: &protocol,
                        policy: &policy,
                    },
                )
                .map_err(anyhow::Error::msg)?
            };
            let failed = report.summary.verification_failed + report.summary.validation_failed;
            if failed > 0 {
                ctx.frontend.warning(&format!(
                    "{failed} activit{} failed its criterion; see the report",
                    if failed == 1 { "y" } else { "ies" }
                ));
            }
            ctx.write_json(&report, output.as_deref())?;
        }
    }
    Ok(super::Exit::Success)
}

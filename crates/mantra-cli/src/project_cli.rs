//! `mantra project` (issue #288): the store's command arms, and the submission of a step as a
//! job whose result is a run record. Everything scientific happens in the command the
//! submission runs; this module registers.

use super::{Cli, Ctx, Exit, Frontend};
use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use mantra_api::bundle;
use mantra_api::jobs::{
    self, write_json_atomically, JobId, JobRequest, JobResult, ProjectBinding, Submitter,
    JOB_REQUEST_SCHEMA,
};
use mantra_api::project::decision::{Exclusion, Outcome};
use mantra_api::project::{
    self as project, Agent, Capture, DataDerivation, DataKind, DecisionInput, Derivation,
    ExportOptions, GcOptions, JobsRootKind, NewStep, Project, Recorder, RefKind, RefTarget,
    StepAnalysis, StepInputDisposition, StepReceipt, Store, StoreDeclaration, PROJECT_SCHEMA,
    STEP_ANALYSIS_SCHEMA, STEP_RECEIPT_SCHEMA,
};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

/// The arms of `mantra project`. Every one prints a JSON document: the manifest it recorded, a
/// listing, or a verification report.
#[derive(Debug, Subcommand)]
pub enum ProjectCommand {
    /// Creates a project at DIR: `project.json`, an empty `refs.json` and the store layout
    /// (`docs/project-contract.md` section 8).
    Init {
        dir: PathBuf,
        #[arg(long)]
        name: String,
    },
    /// Registers a model package as a revision: the bytes become an object, the revision names
    /// their digest and the two scientific hashes. `--from REV` records a `transformed_from`
    /// that revision (capture `asserted`); `--imported-from SOURCE` records an import of unknown
    /// history from that source artifact, which is kept, through `--adapter` (`unrecorded` when
    /// absent) with an optional `--certificate`; without either the revision is a root
    /// (`created`).
    AddModel {
        #[arg(long)]
        project: PathBuf,
        model: PathBuf,
        #[arg(long, conflicts_with = "imported_from")]
        from: Option<String>,
        #[arg(long)]
        imported_from: Option<PathBuf>,
        #[arg(long, requires = "imported_from")]
        adapter: Option<String>,
        #[arg(long, requires = "imported_from")]
        certificate: Option<PathBuf>,
        #[arg(long)]
        note: Option<String>,
        /// A name for the revision in `refs.json`, moved here if it exists.
        #[arg(long)]
        name: Option<String>,
    },
    /// Registers the model a build of a `.mantra` document made, and how it came to be: a revision
    /// for the model as written, and one for what each recipe made of it, each `transformed_from` the
    /// one before, or `composed_from` the models of a composition. BUILD is the directory `mantra
    /// dsl build --out-dir` wrote. A revision the project has already is used again, whatever the
    /// build and its recipes are called now, and the document's other builds are not recorded. Nothing
    /// is built. Prints `mantra.registered-build/v1alpha1`. `mantra project record-attempt` does the
    /// same for the bundle of a `mantra dsl fit`.
    AddBuild {
        #[arg(long)]
        project: PathBuf,
        build: PathBuf,
        /// The revision (an id or a name) the model as written is an edit of. Without it a model
        /// the project does not have is a new root: no name and no hash is read as descent.
        #[arg(long, conflicts_with = "base")]
        revises: Option<String>,
        /// The revision the model as written is, where the project has several of the same bytes.
        #[arg(long)]
        base: Option<String>,
        /// A name in `refs.json` for the revision of the build's model.
        #[arg(long)]
        name: Option<String>,
    },
    /// Registers a canonical event document as a data artifact and the view that is the whole
    /// of it. With `--source CSV --binding PROFILE --report REPORT` the three are registered
    /// too and the events name them as what they were bound from. `--corrects VIEW --reason
    /// TEXT` records a data correction (`mantra.data-correction/v1alpha1`): the new view
    /// supersedes VIEW for new work, and the evidence on VIEW stays as it was.
    AddData {
        #[arg(long)]
        project: PathBuf,
        events: PathBuf,
        #[arg(long, requires = "reason")]
        corrects: Option<String>,
        #[arg(long, requires = "corrects")]
        reason: Option<String>,
        #[arg(long, requires = "binding", requires = "report")]
        source: Option<PathBuf>,
        #[arg(long)]
        binding: Option<PathBuf>,
        /// The report the events came with: the binding's beside `--source` and `--binding`, or
        /// `generate-events`' beside `--request`.
        #[arg(long)]
        report: Option<PathBuf>,
        /// The `mantra.virtual-population-request/v1alpha1` that `mantra generate-events` made the
        /// events from, recorded with its `--report` as where they came from. The report has to
        /// be of this request and these events.
        #[arg(long, requires = "report", conflicts_with_all = ["source", "binding"])]
        request: Option<PathBuf>,
        /// A name for the view in `refs.json`.
        #[arg(long)]
        name: Option<String>,
    },
    /// Records a filtered view (`docs/project-contract.md` section 17): a canonical events
    /// artifact or an existing view (`--from`), and declared operations applied in order: those
    /// in `--selection FILE` (a JSON list of `keep_subjects`, `drop_subjects`, `exclude_records`
    /// and `resample` operations), then, with `--bootstrap-seed S`, a subject-level resample of
    /// what they leave, as many draws as subjects unless `--bootstrap-draws N`. The view pins its
    /// dataset's digest; the dataset itself is derived from the source when it is needed.
    AddView {
        #[arg(long)]
        project: PathBuf,
        /// A data id, a view id or a ref name.
        #[arg(long)]
        from: String,
        #[arg(long)]
        selection: Option<PathBuf>,
        #[arg(long)]
        bootstrap_seed: Option<u64>,
        #[arg(long, requires = "bootstrap_seed")]
        bootstrap_draws: Option<usize>,
        #[arg(long, requires = "reason")]
        corrects: Option<String>,
        #[arg(long, requires = "corrects")]
        reason: Option<String>,
        /// A name for the view in `refs.json`.
        #[arg(long)]
        name: Option<String>,
    },
    /// Creates `steps/NAME/source/`, the copyable step directory (section 9): the revision's
    /// model, the analysis request (`--command` and the flags after `--`), its request documents
    /// (`--request ROLE=PATH`, ROLE the flag that passes it, such as `held_request`, or
    /// `request` for the positional `REQUEST` of `explore` and `design-sampling`) and the
    /// runtime policy the command resolves from those flags.
    NewStep {
        #[arg(long)]
        project: PathBuf,
        name: String,
        /// A revision id or ref name.
        #[arg(long)]
        revision: String,
        /// A view id or ref name.
        #[arg(long)]
        view: String,
        /// A bundle-writing subcommand: `fit`, `fit-pipeline`, `evaluate-population`,
        /// `screen-models`, `simulate`, `design-sampling`, `explore`, `uncertainty`, `sir` or
        /// `classify`.
        #[arg(long)]
        command: String,
        #[arg(long = "request", value_name = "ROLE=PATH")]
        requests: Vec<String>,
        /// The directory to create the step in, in place of the project's `steps/`: an
        /// external project manager's own folder.
        #[arg(long)]
        dir: Option<PathBuf>,
        /// How a copy of the step finds the project: `relative` (default; the path from the
        /// step's `source/` to the project) or `env:VAR` (the variable VAR holds the root).
        #[arg(long, default_value = "relative")]
        resolver: String,
        #[arg(
            trailing_var_arg = true,
            allow_hyphen_values = true,
            value_name = "ARGS"
        )]
        args: Vec<String>,
    },
    /// Runs a `fit-pipeline` step's stages as attempts of their own (issue #305): each stage a
    /// `fit --stage-request` step on its revision, a stage that starts from another on the
    /// revision `initialized_from` that stage's attempt. `project submit` starts it as a detached
    /// job; it is not run by hand.
    #[command(hide = true)]
    DrivePipeline {
        #[arg(long)]
        step: PathBuf,
        #[arg(long)]
        project: Option<PathBuf>,
        #[arg(long)]
        jobs_root: Option<PathBuf>,
        #[arg(long)]
        output: PathBuf,
    },
    /// Submits a step: hashes its model (the origin revision is reused, or a transform of
    /// unknown capture is recorded), records the analysis, starts the command as a detached
    /// job under `<project>/jobs/<job id>/` whose result is a run record, and prints the step
    /// receipt. The job's supervisor records the attempt when the command has ended
    /// (`docs/job-contract.md`); `--wait` waits for that and prints the attempt instead.
    Submit {
        #[arg(long)]
        step: PathBuf,
        /// Rebinds a copied step to its project when its own locator does not resolve.
        #[arg(long)]
        project: Option<PathBuf>,
        #[arg(long)]
        jobs_root: Option<PathBuf>,
        /// Wait for the command to end and print the recorded attempt; the exit status is then
        /// a failure unless the job completed or was partial.
        #[arg(long)]
        wait: bool,
        /// The name of the external project manager submitting the step. Its ids
        /// below are kept namespaced on the receipt and the attempt, never used as identity.
        #[arg(long)]
        manager: Option<String>,
        /// The manager's id for its project.
        #[arg(long, requires = "manager")]
        manager_project: Option<String>,
        /// The manager's id for the step being submitted (a copy's own id, not its source's).
        #[arg(long, requires = "manager")]
        manager_step: Option<String>,
        /// The manager's id for this submission.
        #[arg(long, requires = "manager")]
        manager_job: Option<String>,
    },
    /// Plans and runs a tuning sweep (issue #176, `docs/tuning.md`) from a
    /// `mantra.tuning-request/v1alpha1` document: every tuple of the declared values in canonical
    /// order, each resolved to an exact revision and analysis, duplicates and infeasible tuples
    /// named. `--dry-run` prints that plan and records and runs nothing; otherwise the inventory is
    /// frozen and a detached driver job runs the candidates' trials as attempts, scores them,
    /// records a comparison and a decision and the sweep's `mantra.tuning-report/v1alpha1`.
    Tune {
        #[arg(long)]
        project: PathBuf,
        /// The `mantra.tuning-request/v1alpha1` document; the base request files it pins sit
        /// beside it.
        #[arg(long)]
        request: PathBuf,
        /// Print the plan (`mantra.tuning-plan/v1alpha1`): record nothing, run nothing.
        #[arg(long)]
        dry_run: bool,
        #[arg(long)]
        jobs_root: Option<PathBuf>,
        /// Wait for the sweep to end and print its report.
        #[arg(long)]
        wait: bool,
    },
    /// Runs a frozen tuning inventory's trials and records its report (issue #176). `project tune`
    /// and `project tune-resume` start it as a detached job; it is not run by hand.
    #[command(hide = true)]
    DriveTuning {
        #[arg(long)]
        project: PathBuf,
        #[arg(long)]
        inventory: String,
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        jobs_root: Option<PathBuf>,
        #[arg(long)]
        concurrency: Option<usize>,
        #[arg(long)]
        supersedes: Option<String>,
    },
    /// Resumes a tuning sweep from its frozen inventory (issue #176): every trial recorded with a
    /// result or a failure is kept and not run again, a cancelled or lost one runs again as a new
    /// attempt, and the new report supersedes the latest one. Refused by name when the inventory
    /// was frozen under another engine, when an input changed or is no longer available, or while
    /// a trial job of the sweep is still running.
    TuneResume {
        #[arg(long)]
        project: PathBuf,
        /// A tuning inventory id or ref name.
        #[arg(long)]
        inventory: String,
        /// Trial jobs in flight, in place of the request's (execution metadata).
        #[arg(long)]
        concurrency: Option<usize>,
        #[arg(long)]
        jobs_root: Option<PathBuf>,
        #[arg(long)]
        wait: bool,
    },
    /// Runs a candidate of a tuning report's sweep again (issue #176): its full-data analysis from
    /// the pinned revision, analysis, view and policy, as a new attempt linked to the one it
    /// repeats. The report and every earlier attempt are left as they are.
    TuneRerun {
        #[arg(long)]
        project: PathBuf,
        /// A tuning report id or ref name.
        #[arg(long)]
        report: String,
        /// The candidate, by label (`c3`) or key.
        #[arg(long)]
        candidate: String,
        #[arg(long)]
        jobs_root: Option<PathBuf>,
    },
    /// Prints a tuning inventory or report by id or ref name.
    TuneShow {
        #[arg(long)]
        project: PathBuf,
        id: String,
    },
    /// Writes a new standalone bundle of a tuning report's selected run (issue #176): the run's
    /// files as they were, with the report and inventory as two more digest-checked artifacts,
    /// under a new bundle id that names the original. Verifies without the project.
    TuneExport {
        #[arg(long)]
        project: PathBuf,
        /// A tuning report id or ref name.
        #[arg(long)]
        report: String,
        #[arg(long)]
        bundle: PathBuf,
    },
    /// Records an attempt: `--bundle DIR` ingests a verified standalone bundle (objects, a
    /// revision imported from it, data, view, analysis, run record and a completed attempt);
    /// `--job DIR` is the registrar of section 10, run on a job directory whose command has
    /// ended, and is idempotent.
    RecordAttempt {
        #[arg(long)]
        project: PathBuf,
        #[arg(long, conflicts_with = "job", required_unless_present = "job")]
        bundle: Option<PathBuf>,
        #[arg(long)]
        job: Option<PathBuf>,
        /// The revision (an id or a name) the bundle is a run of, which must hold the bundle's
        /// model. Without it the run is of the document's build the bundle keeps, where it keeps
        /// one, and else of the earliest revision with the same bytes.
        #[arg(long, requires = "bundle")]
        revision: Option<String>,
        /// A name for the attempt in `refs.json`.
        #[arg(long)]
        name: Option<String>,
    },
    /// Writes a run record back as a standalone bundle at `--bundle DIR`, which the standalone
    /// verifier accepts.
    Materialize {
        #[arg(long)]
        project: PathBuf,
        /// A run id (`run-...`), an attempt id, or a ref name of either.
        run: String,
        #[arg(long)]
        bundle: PathBuf,
    },
    /// Parses and validates every manifest, resolves every payload they name to one of its
    /// states (present, missing, altered, inaccessible, withheld, external, derivable,
    /// collected) and every ref. Exits 1 when anything is not as recorded or not present; a
    /// payload garbage collection removed is counted as collected and does not fail it.
    Verify {
        #[arg(long)]
        project: PathBuf,
        /// Re-resolve every filtered view from its source and hold it to the dataset it pins.
        #[arg(long)]
        rederive: bool,
    },
    /// Lists the projects at and under a directory (`mantra.project-find/v1alpha1`): each one's
    /// path, id, name, layout version, refs generation and counts of manifests by kind. A
    /// project's own directories (objects, manifests, jobs, steps) are not searched, others inside
    /// it are; archives and symbolic links are skipped. A project this version does not open is
    /// listed with the reason, and does not change the exit.
    Find {
        /// The directory to search.
        dir: PathBuf,
        /// How many directories below DIR to search (0: DIR alone); all of them when absent.
        #[arg(long)]
        max_depth: Option<usize>,
    },
    /// Lists the project: its identity, its refs and every manifest by kind.
    Ls {
        #[arg(long)]
        project: PathBuf,
        /// `revisions`, `data`, `views`, `analyses`, `attempts`, `runs`, `comparisons`,
        /// `decisions`, `corrections`, `themes`, `plotsets` or `figures`; all when absent.
        #[arg(long)]
        kind: Option<String>,
    },
    /// Compares candidate attempts with a reference attempt and records the comparison
    /// (`mantra.comparison/v1alpha1`): every eligibility check as the values it compared, whether
    /// the objectives may enter one ranking and whether the estimates are commensurate, each
    /// result's estimates with the uncertainty its report declares, its metric spectrum, its
    /// conditional-Hessian audit, and every subject's term with failed and observation-less
    /// subjects in the denominator. A candidate that cannot be compared stays listed and counted.
    Compare {
        #[arg(long)]
        project: PathBuf,
        /// The reference attempt (an id or ref name).
        reference: String,
        /// The candidate attempts (ids or ref names), at least one.
        #[arg(required = true)]
        candidates: Vec<String>,
        #[arg(long)]
        note: Option<String>,
        /// A name for the comparison in `refs.json`.
        #[arg(long)]
        name: Option<String>,
    },
    /// Records a decision over a comparison (`mantra.decision/v1alpha1`): `--select ATTEMPT` or
    /// `--indeterminate`, with `--rationale`, the `--criterion`s, any `--exclude ATTEMPT=REASON`,
    /// and `--supersedes` an earlier decision, which stays. The decision freezes the comparison's
    /// candidate universe and deletes nothing; a selection outside the compared candidates, or an
    /// excluded one, is refused by name.
    Decide {
        #[arg(long)]
        project: PathBuf,
        /// A comparison id or ref name.
        #[arg(long)]
        comparison: String,
        #[arg(
            long,
            conflicts_with = "indeterminate",
            required_unless_present = "indeterminate"
        )]
        select: Option<String>,
        #[arg(long)]
        indeterminate: bool,
        #[arg(long)]
        rationale: String,
        #[arg(long = "exclude", value_name = "ATTEMPT=REASON")]
        exclusions: Vec<String>,
        #[arg(long = "criterion", value_name = "TEXT")]
        criteria: Vec<String>,
        #[arg(long)]
        supersedes: Option<String>,
        /// A name for the decision in `refs.json`.
        #[arg(long)]
        name: Option<String>,
    },
    /// Prints the run table (`mantra.run-table/v1alpha1`): one row per attempt in id order with
    /// its analysis, revision and view (and their names), execution state, scientific status,
    /// run record and, for a fit, the objective by its name and whether it converged. The table
    /// carries no time of its own, so it is a function of the store.
    Runs {
        #[arg(long)]
        project: PathBuf,
    },
    /// Exports the project as an archive directory (`mantra.project-archive/v1alpha1`): its
    /// manifests and refs, every retained payload once, and the payloads it does not hold declared
    /// by state. `--withhold-data` withholds every data payload; `--external HEX=LOCATOR` declares
    /// a payload kept at a locator outside the project. The operations the archive cannot support
    /// are listed by name.
    Export {
        #[arg(long)]
        project: PathBuf,
        #[arg(long)]
        archive: PathBuf,
        #[arg(long)]
        withhold_data: bool,
        #[arg(long = "external", value_name = "HEX=LOCATOR")]
        external: Vec<String>,
    },
    /// Imports an archive into `--into DIR`: a new project, or a merge into the same project
    /// already there (a manifest with other bytes is a conflict). Objects first, then manifests,
    /// then the refs not already named; prints the verification, whose exit status is a failure
    /// when the project is not whole (a withheld or external payload is reported by its word).
    Import {
        #[arg(long)]
        archive: PathBuf,
        #[arg(long)]
        into: PathBuf,
    },
    /// Applies recorded transformations to a revision and registers the result as
    /// `transformed_from` it (capture `recorded`) with the operations and the structural diff.
    /// Each `--op` is a JSON operation, a JSON list of them, or `@FILE` holding either:
    /// `set_initial`, `set_covariance`, `add_peripheral`, `set_residual_error`,
    /// `add_covariate_effect`, `add_covariate_term`, any other operation of `mantra model`'s
    /// vocabulary, or an RFC 6902 `json_patch` recorded as such. The result must load and
    /// compile; a no-op is refused.
    Transform {
        #[arg(long)]
        project: PathBuf,
        /// A revision id or ref name.
        revision: String,
        #[arg(long = "op", value_name = "JSON|@FILE", required = true)]
        operations: Vec<String>,
        #[arg(long)]
        note: Option<String>,
        /// A name for the new revision in `refs.json`.
        #[arg(long)]
        name: Option<String>,
    },
    /// Flattens a composition document over child revisions (`--child NAMESPACE=REV`) and
    /// registers the flattened package as `composed_from` every child, each with its component
    /// and its map from its own ids to the composite's; the document and the flattening record
    /// are kept. A composition the flattener refuses is refused here.
    Compose {
        #[arg(long)]
        project: PathBuf,
        composition: PathBuf,
        #[arg(long = "child", value_name = "NAMESPACE=REV", required = true)]
        children: Vec<String>,
        #[arg(long)]
        note: Option<String>,
        #[arg(long)]
        name: Option<String>,
    },
    /// Writes the estimates of a completed fit attempt into a revision's structure under a
    /// declared transfer and registers the result as `initialized_from` the attempt, with the
    /// target as its base: every value taken, renames (`--map SOURCE=TARGET`), what kept its
    /// declared value, what had no place, and the source's convergence and audit. `--only`
    /// restricts the transfer (parameter ids or `omega(ROW,COLUMN)`); `--unmatched refuse`
    /// refuses a target parameter the source lacks; an unconverged source is refused unless
    /// `--allow-unconverged`, which is recorded.
    Transfer {
        #[arg(long)]
        project: PathBuf,
        /// The fit attempt (an id or ref name).
        #[arg(long)]
        from_attempt: String,
        /// The revision whose structure is kept (an id or ref name).
        #[arg(long)]
        to: String,
        #[arg(long = "map", value_name = "SOURCE=TARGET")]
        mappings: Vec<String>,
        #[arg(long = "only", value_name = "ID")]
        only: Vec<String>,
        #[arg(long, default_value = "keep_declared")]
        unmatched: String,
        #[arg(long)]
        allow_unconverged: bool,
        #[arg(long)]
        note: Option<String>,
        #[arg(long)]
        name: Option<String>,
    },
    /// Writes a revision's model package, byte for byte, to `--model-file` and prints the
    /// revision.
    Extract {
        #[arg(long)]
        project: PathBuf,
        /// A revision id or ref name.
        revision: String,
        #[arg(long)]
        model_file: PathBuf,
    },
    /// Prints a revision's lineage (`mantra.lineage/v1alpha1`): the derivation edges into and
    /// out of it with their capture, its analyses and attempts, corrected views, and the
    /// comparisons and decisions naming those attempts.
    Lineage {
        #[arg(long)]
        project: PathBuf,
        /// A revision id or ref name.
        revision: String,
    },
    /// Prints the staleness report (`mantra.staleness-report/v1alpha1`): every analysis on a
    /// corrected view, the fingerprint the same analysis has on the latest view, and whether it
    /// requires recomputation, is pending, or was recomputed. The earlier attempts stay as they
    /// were.
    Stale {
        #[arg(long)]
        project: PathBuf,
    },
    /// Garbage collection by reachability (`docs/project-contract.md` section 18). Prints what
    /// it keeps, each run with the roots that reach it, and what it removes: the outputs of runs
    /// no root reaches (refs, comparisons, decisions, warm starts, the project's steps; a run
    /// without an ended attempt is a lease), objects no manifest names, interrupted writes and
    /// the evictable caches. Manifests and every input payload are always kept. A dry run unless
    /// `--apply`; refused while a publication, export or materialization is in progress.
    Gc {
        #[arg(long)]
        project: PathBuf,
        /// Make the removals; a collected output is recorded as `collected`, never missing.
        #[arg(long)]
        apply: bool,
        /// Also remove the job directories (logs) of attempts registered as ended.
        #[arg(long)]
        evict_jobs: bool,
    },
    /// Points NAME at a manifest id (its kind is the id's), moving it if it exists. A name is
    /// a pin: garbage collection keeps the run an attempt or run name reaches. With
    /// `--expect-generation` the write is refused if `refs.json` moved since that generation.
    SetRef {
        #[arg(long)]
        project: PathBuf,
        name: String,
        id: String,
        #[arg(long)]
        expect_generation: Option<u64>,
    },
    /// Removes NAME from `refs.json`; what only it reached is released to garbage collection.
    RemoveRef {
        #[arg(long)]
        project: PathBuf,
        name: String,
        #[arg(long)]
        expect_generation: Option<u64>,
    },
    /// Records a plot theme (`mantra.theme-record/v1alpha1`, issue #87): a whole theme file, as
    /// `mantra plot theme` prints one to start from, or `--base` a built-in with `--patch`es
    /// (JSON merge patches) applied. A plotset names it as its base by id or ref name.
    AddTheme {
        #[arg(long)]
        project: PathBuf,
        /// A theme file; or `--base`.
        #[arg(conflicts_with = "base", required_unless_present = "base")]
        theme: Option<PathBuf>,
        /// A built-in theme: light, dark or print.
        #[arg(long)]
        base: Option<String>,
        #[arg(long = "patch", requires = "base")]
        patches: Vec<PathBuf>,
        #[arg(long)]
        note: Option<String>,
        /// A name for the theme in `refs.json`.
        #[arg(long)]
        name: Option<String>,
    },
    /// Checks a plotset document (`mantra.plotset/v1alpha1`) without recording it: the document
    /// itself, each plot's command lines against this binary's parser, and its theme and pinned
    /// sources against the project. Prints each problem by name and exits 1 when there is one.
    /// Colour patches drawn over a base theme they were not set for are listed as `warnings`, which
    /// change neither the verdict nor the exit.
    ValidatePlotset {
        #[arg(long)]
        project: PathBuf,
        plotset: PathBuf,
    },
    /// Records a plotset (`mantra.plotset/v1alpha1`): ordered named plots, each a `mantra plot`
    /// builder with its arguments, whose inputs are the project's runs by declared source rules
    /// (a pinned run or attempt, a ref, the latest attempt of an analysis), with the theme, page
    /// size and formats it is drawn in. A theme named by ref is pinned to its id.
    AddPlotset {
        #[arg(long)]
        project: PathBuf,
        plotset: PathBuf,
        /// An earlier plotset (id or ref name) this one replaces; it and its figures stay.
        #[arg(long)]
        supersedes: Option<String>,
        /// A name for the plotset in `refs.json`.
        #[arg(long)]
        name: Option<String>,
    },
    /// Draws a recorded plotset's plots and records a figure (`mantra.figure/v1alpha1`) for each:
    /// the runs each source rule resolved to are materialized, the plot's check and builder run
    /// through this binary's own commands, and the specification, resolved theme and every export
    /// are stored as objects. A plot whose current figure already shows the same thing drawn the
    /// same way is reported unchanged; a new figure supersedes the plot's earlier one. A plot that
    /// fails is reported with its reason and the others are drawn; the exit is 1 when one failed.
    RenderPlotset {
        #[arg(long)]
        project: PathBuf,
        /// A plotset id or ref name.
        plotset: String,
        /// Draw only these plots, by name.
        #[arg(long = "plot")]
        plots: Vec<String>,
        /// JSON merge patches applied after the plotset's and the plot's own (export settings).
        #[arg(long)]
        theme_patch: Vec<PathBuf>,
        /// Also write each export here as `<plot>.<svg|png>` (the plotset's destination otherwise).
        #[arg(long)]
        export_dir: Option<PathBuf>,
        /// Record new figures even where nothing changed.
        #[arg(long)]
        force: bool,
        /// Read a source of the plotset from another run in this rendering (repeatable). The
        /// figures record it, and supersede only figures of the same plot under the same bindings.
        #[arg(long = "bind", value_name = "SOURCE=RUN|ATTEMPT|REF")]
        bindings: Vec<String>,
    },
    /// Lists the kinds of starter plotset (`mantra.starter-kinds/v1alpha1`): the figures each
    /// draws, the inputs `starter-plotset --kind` reads for it, which of them it needs, the
    /// plotset source each is bound to and the plotset's default name.
    StarterKinds {},
    /// Writes a starter plotset from runs of the project (each an attempt, run or ref name).
    /// `fit-diagnostics` (the default): the diagnostic figures a fit's run holds the artifacts
    /// for, and with `--simulation` and `--vpc-request` a VPC. `covariate-frem`: a FREM report's
    /// effects (forest, ridgeline, combined, profiles), remaining variability and correlations,
    /// and a stratified VPC. `covariate-search`: a search's path and candidate evidence, the
    /// selected model's effects, and the base and selected models' estimates and matched,
    /// stratified VPC. A figure the inputs cannot supply is listed in the plotset's `omitted`
    /// with the reason. Record it with `add-plotset`.
    StarterPlotset {
        #[arg(long)]
        project: PathBuf,
        #[arg(long, value_enum, default_value = "fit-diagnostics")]
        kind: crate::figure_cli::StarterKind,
        /// The fit: the one diagnosed, the response model whose VPC stands beside a FREM analysis
        /// (a FREM model itself is not simulated), or a search's base model.
        #[arg(long)]
        fit: Option<String>,
        /// A simulation of the fitted model on the fit's events (`simulate --fit`), recorded in
        /// the project.
        #[arg(long, requires = "vpc_request")]
        simulation: Option<String>,
        /// A VPC request, kept in the plotset as a document.
        #[arg(long)]
        vpc_request: Option<PathBuf>,
        /// `covariate-frem`: the run `mantra frem report --bundle` wrote.
        #[arg(long)]
        frem_report: Option<String>,
        /// `covariate-search`: the run of a search, a stepwise search or a score screen.
        #[arg(long)]
        search: Option<String>,
        /// `covariate-search`: the fit of the selected model.
        #[arg(long)]
        refit: Option<String>,
        /// `covariate-search`: a simulation of the selected model's fit on the same events.
        #[arg(long, requires = "vpc_request")]
        refit_simulation: Option<String>,
        /// `covariate-search`: the run `mantra postre full-model --bundle` wrote.
        #[arg(long)]
        full_model: Option<String>,
        /// The plotset's name (default: `diagnostics`, `covariates-frem` or `covariates-search`).
        #[arg(long)]
        plotset_name: Option<String>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Lists the project's figures (`mantra.figure-list/v1alpha1`): the current ones, or with
    /// `--all` every one, with its short id, plotset and plot, lifecycle state and what it
    /// supersedes or is superseded by.
    Figures {
        #[arg(long)]
        project: PathBuf,
        #[arg(long)]
        all: bool,
    },
    /// Moves a figure forward in its lifecycle (draft, reviewed, final): draws it again under the
    /// new state (its footer and watermark change) and records that as a figure superseding it.
    /// A move backward, or of a superseded figure, is refused by name.
    FigureStatus {
        #[arg(long)]
        project: PathBuf,
        /// A figure ref, id or short id.
        figure: String,
        #[arg(long, value_enum)]
        to: LifecycleArg,
        #[arg(long)]
        note: Option<String>,
        /// A name for the new figure in `refs.json`.
        #[arg(long)]
        name: Option<String>,
    },
    /// Holds a figure (every figure where none is named) to its manifest: its id, every object
    /// present with its bytes, the specification and theme to their digests, each export carrying
    /// the figure's id, and each export drawn again to the same bytes. With `--file` a copy is
    /// held to the figure's exports. Exits 1 when anything does not hold.
    VerifyFigure {
        #[arg(long)]
        project: PathBuf,
        figure: Option<String>,
        #[arg(long)]
        file: Option<PathBuf>,
    },
    /// Names the figure a ref, id or short id (as a footer prints it) resolves to, or the figure a
    /// detached file is an export of (by its bytes, else by the id it carries).
    ResolveFigure {
        #[arg(long)]
        project: PathBuf,
        #[arg(conflicts_with = "file", required_unless_present = "file")]
        figure: Option<String>,
        #[arg(long)]
        file: Option<PathBuf>,
    },
    /// Writes a figure's export in one format, its bytes verified against the manifest, or what the
    /// figure was drawn from: its plot specification (`spec`) or its resolved theme (`theme`), which
    /// `mantra plot render SPEC --theme THEME` draws again.
    ExportFigure {
        #[arg(long)]
        project: PathBuf,
        figure: String,
        #[arg(long, value_enum)]
        format: FormatArg,
        #[arg(long)]
        output: PathBuf,
    },
    /// Prints one manifest by id or ref name as a `mantra.project-show/v1alpha1` document: its
    /// kind, the id the argument resolved to and the manifest, one shape with or without
    /// `--payloads` (issue #430).
    Show {
        /// The project directory.
        #[arg(long)]
        project: PathBuf,
        /// A manifest id (`rev:...`, `an:...`, an attempt or run id, ...) or a ref name.
        id: String,
        /// Also give the state of every payload the manifest names (`present`, `missing`,
        /// `withheld`, ...); without it `payloads` is null.
        #[arg(long)]
        payloads: bool,
    },
    /// Writes the one artifact of a kind (`fit_estimates`, `population_evaluation`, ...) that a
    /// run holds, read from the store and checked against its digest (issue #430). The run is
    /// named by its id, by the id of the attempt that recorded it, or by a ref name. A run with
    /// no artifact of the kind (its kinds are listed), with more than one, or whose artifact is
    /// withheld, external, collected or no longer matches its digest is refused by name.
    Artifact {
        /// The project directory.
        #[arg(long)]
        project: PathBuf,
        /// A run id (`run-...`), an attempt id or a ref name naming one.
        id: String,
        /// The artifact's kind, as the run record names it.
        #[arg(long)]
        kind: String,
        /// Write the artifact's exact bytes here. Without it the artifact is printed on stdout
        /// as text (a payload that is not UTF-8 needs `--output`).
        #[arg(long)]
        output: Option<PathBuf>,
    },
}

impl ProjectCommand {
    /// The invocation name a run reports: `project-init`, `project-submit`, ...
    pub fn name(&self) -> &'static str {
        match self {
            Self::Init { .. } => "project-init",
            Self::AddModel { .. } => "project-add-model",
            Self::AddBuild { .. } => "project-add-build",
            Self::AddData { .. } => "project-add-data",
            Self::AddView { .. } => "project-add-view",
            Self::NewStep { .. } => "project-new-step",
            Self::Submit { .. } => "project-submit",
            Self::DrivePipeline { .. } => "project-drive-pipeline",
            Self::Tune { .. } => "project-tune",
            Self::DriveTuning { .. } => "project-drive-tuning",
            Self::TuneResume { .. } => "project-tune-resume",
            Self::TuneRerun { .. } => "project-tune-rerun",
            Self::TuneShow { .. } => "project-tune-show",
            Self::TuneExport { .. } => "project-tune-export",
            Self::RecordAttempt { .. } => "project-record-attempt",
            Self::Materialize { .. } => "project-materialize",
            Self::Verify { .. } => "project-verify",
            Self::Find { .. } => "project-find",
            Self::Ls { .. } => "project-ls",
            Self::Show { .. } => "project-show",
            Self::Artifact { .. } => "project-artifact",
            Self::Compare { .. } => "project-compare",
            Self::Decide { .. } => "project-decide",
            Self::Runs { .. } => "project-runs",
            Self::Export { .. } => "project-export",
            Self::Import { .. } => "project-import",
            Self::Transform { .. } => "project-transform",
            Self::Compose { .. } => "project-compose",
            Self::Transfer { .. } => "project-transfer",
            Self::Extract { .. } => "project-extract",
            Self::Lineage { .. } => "project-lineage",
            Self::Stale { .. } => "project-stale",
            Self::Gc { .. } => "project-gc",
            Self::SetRef { .. } => "project-set-ref",
            Self::RemoveRef { .. } => "project-remove-ref",
            Self::AddTheme { .. } => "project-add-theme",
            Self::ValidatePlotset { .. } => "project-validate-plotset",
            Self::AddPlotset { .. } => "project-add-plotset",
            Self::RenderPlotset { .. } => "project-render-plotset",
            Self::StarterKinds {} => "project-starter-kinds",
            Self::StarterPlotset { .. } => "project-starter-plotset",
            Self::Figures { .. } => "project-figures",
            Self::FigureStatus { .. } => "project-figure-status",
            Self::VerifyFigure { .. } => "project-verify-figure",
            Self::ResolveFigure { .. } => "project-resolve-figure",
            Self::ExportFigure { .. } => "project-export-figure",
        }
    }
}

/// A figure's lifecycle state on the command line.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum LifecycleArg {
    Reviewed,
    Final,
}

/// An export format on the command line.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum FormatArg {
    Svg,
    Png,
    /// A figure with a 3-D scene, as one self-contained page.
    Html,
    /// The `mantra.plot-spec` document the figure draws.
    Spec,
    /// The resolved theme it was drawn under, every patch applied.
    Theme,
}

/// The subcommands a step may run: those that write a run bundle.
pub const BUNDLE_WRITING_COMMANDS: &[&str] = &[
    "fit",
    "fit-pipeline",
    "evaluate-population",
    "screen-models",
    "simulate",
    "design-sampling",
    "explore",
    "uncertainty",
    "sir",
    "classify",
];

fn now() -> String {
    bundle::format_utc_rfc3339(std::time::SystemTime::now())
}

pub(crate) fn recorder(frontend: &dyn Frontend) -> Recorder {
    Recorder {
        agent: Agent {
            frontend: frontend
                .environment()
                .frontend
                .map(|f| f.name)
                .unwrap_or_else(|| "mantra".to_string()),
            user: std::env::var("USER").ok().filter(|u| !u.is_empty()),
        },
        recorded_at: now(),
    }
}

/// Points `name`, where one was given, at a revision.
fn name_revision(store: &Store, name: Option<String>, id: &str) -> Result<()> {
    if let Some(name) = name {
        store
            .set_ref(
                &name,
                RefTarget {
                    kind: RefKind::Revision,
                    id: id.to_string(),
                },
            )
            .map_err(anyhow::Error::msg)?;
    }
    Ok(())
}

/// Points `name`, where one was given, at a manifest of `kind`.
fn name_target(store: &Store, name: Option<String>, kind: RefKind, id: &str) -> Result<()> {
    if let Some(name) = name {
        store
            .set_ref(
                &name,
                RefTarget {
                    kind,
                    id: id.to_string(),
                },
            )
            .map_err(anyhow::Error::msg)?;
    }
    Ok(())
}

fn read_plotset(path: &Path) -> Result<project::Plotset> {
    let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    serde_json::from_slice(&bytes)
        .with_context(|| format!("{} is not a plotset document", path.display()))
}

fn open(project: &Path) -> Result<Store> {
    Store::open(project).map_err(anyhow::Error::msg)
}

fn print<T: serde::Serialize>(ctx: &Ctx<'_>, value: &T) -> Result<()> {
    ctx.frontend.stdout(&serde_json::to_string_pretty(value)?);
    Ok(())
}

fn absolute(path: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(path))
            .unwrap_or_else(|_| path.to_path_buf())
    }
}

/// An id no attempt of the store has. The id's suffix is 16 bits, so two imports in one second can
/// draw the same one.
pub(super) fn unused_import_id(store: &Store) -> JobId {
    let process = u64::from(std::process::id());
    let mut salt = process;
    loop {
        let id = JobId::new("import", std::time::SystemTime::now(), salt);
        if !store.manifest_exists(project::layout::ATTEMPTS_DIR, id.as_str()) {
            return id;
        }
        salt = salt.wrapping_add(1 << 32);
    }
}

pub(super) fn run(ctx: &Ctx<'_>, command: ProjectCommand) -> Result<Exit> {
    match command {
        ProjectCommand::Init { dir, name } => {
            let project = Project {
                schema_version: PROJECT_SCHEMA.into(),
                project_id: JobId::new(
                    "proj",
                    std::time::SystemTime::now(),
                    u64::from(std::process::id()),
                )
                .as_str()
                .to_string(),
                name,
                created_at: now(),
                layout_version: project::layout::LAYOUT_VERSION,
                store: StoreDeclaration::Local,
            };
            fs::create_dir_all(&dir).with_context(|| format!("create {}", dir.display()))?;
            let store = Store::init(&dir, project).map_err(anyhow::Error::msg)?;
            print(ctx, store.project())?;
        }
        ProjectCommand::AddModel {
            project,
            model,
            from,
            imported_from,
            adapter,
            certificate,
            note,
            name,
        } => {
            let store = open(&project)?;
            let bytes = fs::read(&model).with_context(|| format!("read {}", model.display()))?;
            if let Some(source) = imported_from {
                let source_bytes =
                    fs::read(&source).with_context(|| format!("read {}", source.display()))?;
                let certificate_bytes = match &certificate {
                    Some(path) => {
                        Some(fs::read(path).with_context(|| format!("read {}", path.display()))?)
                    }
                    None => None,
                };
                let revision = project::import_model(
                    &store,
                    &bytes,
                    &source_bytes,
                    adapter.as_deref().unwrap_or("unrecorded"),
                    certificate_bytes.as_deref(),
                    note,
                    &recorder(ctx.frontend),
                )
                .map_err(anyhow::Error::msg)?;
                name_revision(&store, name, &revision.revision_id)?;
                print(ctx, &revision)?;
                return Ok(Exit::Success);
            }
            let (derivation, capture) = match from {
                Some(source) => (
                    Derivation::TransformedFrom {
                        source: store.resolve(&source).map_err(anyhow::Error::msg)?,
                        operations: Vec::new(),
                        diff: None,
                    },
                    Capture::Asserted,
                ),
                None => (Derivation::Created, Capture::Recorded),
            };
            let revision = project::register_model(
                &store,
                &bytes,
                derivation,
                capture,
                note,
                &recorder(ctx.frontend),
            )
            .map_err(anyhow::Error::msg)?;
            if let Some(name) = name {
                store
                    .set_ref(
                        &name,
                        RefTarget {
                            kind: RefKind::Revision,
                            id: revision.revision_id.clone(),
                        },
                    )
                    .map_err(anyhow::Error::msg)?;
            }
            print(ctx, &revision)?;
        }
        ProjectCommand::AddBuild {
            project,
            build,
            revises,
            base,
            name,
        } => {
            let store = open(&project)?;
            let files = project::BuildFiles::read(&build).map_err(anyhow::Error::msg)?;
            let id = |given: Option<String>| {
                given
                    .map(|given| store.resolve(&given).map_err(anyhow::Error::msg))
                    .transpose()
            };
            let (revises, base) = (id(revises)?, id(base)?);
            let written = match (&revises, &base) {
                (Some(id), _) => project::WrittenModel::Revises(id),
                (None, Some(id)) => project::WrittenModel::Is(id),
                (None, None) => project::WrittenModel::Found,
            };
            let recorder = recorder(ctx.frontend);
            let (revision, registered) =
                project::register_build(&store, &files, written, &recorder)
                    .map_err(anyhow::Error::msg)?;
            name_revision(&store, name, &revision.revision_id)?;
            print(ctx, &registered)?;
        }
        ProjectCommand::AddData {
            project,
            events,
            corrects,
            reason,
            source,
            binding,
            report,
            request,
            name,
        } => {
            let store = open(&project)?;
            let recorder = recorder(ctx.frontend);
            let read =
                |path: &Path| fs::read(path).with_context(|| format!("read {}", path.display()));
            let bytes = read(&events)?;
            let derived_from = match (source, binding, &report) {
                (Some(source), Some(binding), Some(report)) => {
                    let mut ids = Vec::new();
                    for (path, kind) in [
                        (&source, DataKind::SourceCsv),
                        (&binding, DataKind::BindingProfile),
                        (report, DataKind::BindingReport),
                    ] {
                        let artifact =
                            project::register_data_file(&store, path, kind, None, &recorder)
                                .map_err(anyhow::Error::msg)?;
                        ids.push(artifact.data_id);
                    }
                    Some(DataDerivation {
                        source: ids[0].clone(),
                        binding: ids[1].clone(),
                        report: ids[2].clone(),
                    })
                }
                (None, None, None) => None,
                (None, None, Some(_)) if request.is_some() => None,
                _ => anyhow::bail!(
                    "--report is given beside --source and --binding, or beside --request, and \
                     --binding beside --source: alone it would be recorded nowhere"
                ),
            };
            let artifact = match (&request, &report) {
                (Some(request), Some(report)) => project::register_generated_events(
                    &store,
                    &bytes,
                    &read(request)?,
                    &read(report)?,
                    &recorder,
                ),
                _ => project::register_data(
                    &store,
                    &bytes,
                    DataKind::CanonicalEvents,
                    derived_from,
                    &recorder,
                ),
            }
            .map_err(anyhow::Error::msg)?;
            let view =
                project::register_whole_view(&store, &artifact).map_err(anyhow::Error::msg)?;
            let correction = match (corrects, reason) {
                (Some(earlier), Some(reason)) => Some(
                    project::record_correction(
                        &store,
                        &store.resolve(&earlier).map_err(anyhow::Error::msg)?,
                        &view.view_id,
                        &reason,
                        &recorder.recorded_at,
                        recorder.agent.clone(),
                    )
                    .map_err(anyhow::Error::msg)?,
                ),
                _ => None,
            };
            if let Some(name) = name {
                store
                    .set_ref(
                        &name,
                        RefTarget {
                            kind: RefKind::View,
                            id: view.view_id.clone(),
                        },
                    )
                    .map_err(anyhow::Error::msg)?;
            }
            let mut printed = serde_json::json!({"data": artifact, "view": view});
            if let Some(correction) = correction {
                printed["correction"] = serde_json::to_value(correction)?;
            }
            print(ctx, &printed)?;
        }
        ProjectCommand::AddView {
            project,
            from,
            selection,
            bootstrap_seed,
            bootstrap_draws,
            corrects,
            reason,
            name,
        } => {
            let store = open(&project)?;
            let from = store.resolve(&from).map_err(anyhow::Error::msg)?;
            let base = if from.starts_with("view:") {
                project::views::ViewBase::View(from)
            } else {
                project::views::ViewBase::Data(from)
            };
            let mut operations: Vec<project::SelectionOperation> = match &selection {
                Some(path) => serde_json::from_slice(
                    &fs::read(path).with_context(|| format!("read {}", path.display()))?,
                )
                .with_context(|| {
                    format!("{} is not a list of selection operations", path.display())
                })?,
                None => Vec::new(),
            };
            if let Some(seed) = bootstrap_seed {
                // The draws are made from what the earlier operations leave, and written into
                // the view, so resolving it never runs the generator again.
                let (source, earlier) = match &base {
                    project::views::ViewBase::Data(id) => (store.data(id), Vec::new()),
                    project::views::ViewBase::View(id) => {
                        let view = store.view(id).map_err(anyhow::Error::msg)?;
                        let earlier = match view.selection {
                            project::Selection::Whole => Vec::new(),
                            project::Selection::Select { operations } => operations,
                        };
                        (store.data(&view.source), earlier)
                    }
                };
                let source = source.map_err(anyhow::Error::msg)?;
                let bytes = store
                    .read_object(&source.payload)
                    .map_err(anyhow::Error::msg)?;
                let mut before = earlier;
                before.extend(operations.iter().cloned());
                let left = if before.is_empty() {
                    bytes
                } else {
                    project::views::resolve(
                        &bytes,
                        &project::Selection::Select { operations: before },
                    )
                    .map_err(anyhow::Error::msg)?
                    .bytes
                };
                let subjects = project::views::subjects(&left).map_err(anyhow::Error::msg)?;
                let count = bootstrap_draws.unwrap_or(subjects.len());
                operations.push(project::SelectionOperation::Resample {
                    seed,
                    draws: project::views::bootstrap_draws(&subjects, seed, count),
                });
            }
            let (view, _) = project::views::register_view(&store, &base, operations)
                .map_err(anyhow::Error::msg)?;
            let recorder = recorder(ctx.frontend);
            let correction = match (corrects, reason) {
                (Some(earlier), Some(reason)) => Some(
                    project::record_correction(
                        &store,
                        &store.resolve(&earlier).map_err(anyhow::Error::msg)?,
                        &view.view_id,
                        &reason,
                        &recorder.recorded_at,
                        recorder.agent.clone(),
                    )
                    .map_err(anyhow::Error::msg)?,
                ),
                _ => None,
            };
            if let Some(name) = name {
                store
                    .set_ref(
                        &name,
                        RefTarget {
                            kind: RefKind::View,
                            id: view.view_id.clone(),
                        },
                    )
                    .map_err(anyhow::Error::msg)?;
            }
            print(
                ctx,
                &serde_json::json!({"view": view, "correction": correction}),
            )?;
        }
        ProjectCommand::NewStep {
            project,
            name,
            revision,
            view,
            command,
            requests,
            dir,
            resolver,
            args,
        } => {
            let store = open(&project)?;
            let resolver = match resolver.split_once(':') {
                None if resolver == "relative" => None,
                Some(("env", var)) if !var.is_empty() => Some(project::Resolver::Env {
                    var: var.to_string(),
                }),
                _ => anyhow::bail!("--resolver is `relative` or `env:VAR`, got `{resolver}`"),
            };
            if let Some(dir) = &dir {
                fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
            }
            anyhow::ensure!(
                BUNDLE_WRITING_COMMANDS.contains(&command.as_str()),
                "`{command}` writes no run bundle; a step runs one of {}",
                BUNDLE_WRITING_COMMANDS.join(", ")
            );
            let revision = store
                .revision(&store.resolve(&revision).map_err(anyhow::Error::msg)?)
                .map_err(anyhow::Error::msg)?;
            let view = store
                .view(&store.resolve(&view).map_err(anyhow::Error::msg)?)
                .map_err(anyhow::Error::msg)?;
            let mut request_names = BTreeMap::new();
            let mut request_bytes = BTreeMap::new();
            for entry in &requests {
                let (role, path) = entry
                    .split_once('=')
                    .with_context(|| format!("--request takes ROLE=PATH, got `{entry}`"))?;
                let path = Path::new(path);
                let file = path
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .with_context(|| format!("--request {role} names no file"))?;
                request_bytes.insert(
                    role.to_string(),
                    fs::read(path).with_context(|| format!("read {}", path.display()))?,
                );
                request_names.insert(role.to_string(), file);
            }
            let analysis = StepAnalysis {
                schema_version: STEP_ANALYSIS_SCHEMA.into(),
                command: command.clone(),
                arguments: args,
                requests: request_names,
            };
            analysis.validate().map_err(anyhow::Error::msg)?;
            // The policy is what the command resolves from these flags, through its own parser;
            // the request documents are passed as the files the step will hold.
            let runtime_policy = resolve_policy(&analysis, &|role| {
                analysis.requests.get(role).map(PathBuf::from)
            })?;
            let dir = project::create_step(
                &store,
                &NewStep {
                    name,
                    revision: &revision,
                    view: &view,
                    analysis,
                    request_bytes,
                    runtime_policy,
                    external: None,
                    parent: dir,
                    resolver,
                },
            )
            .map_err(anyhow::Error::msg)?;
            let descriptor: project::StepDescriptor =
                project::register::read_json_file(&dir.join("source/step.json"))
                    .map_err(anyhow::Error::msg)?;
            print(
                ctx,
                &serde_json::json!({"step": dir, "descriptor": descriptor}),
            )?;
        }
        ProjectCommand::Submit {
            step,
            project,
            jobs_root,
            wait,
            manager,
            manager_project,
            manager_step,
            manager_job,
        } => match submit(
            ctx,
            &step,
            project.as_deref(),
            jobs_root.as_deref(),
            wait,
            manager.map(|manager| jobs::ExternalIds {
                manager,
                project_id: manager_project,
                step_id: manager_step,
                job_id: manager_job,
            }),
            &SubmitLinks::default(),
        )? {
            Submitted::Receipt(receipt) => print(ctx, receipt.as_ref())?,
            Submitted::Pipeline(report) => {
                let failed = report
                    .get("failed")
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or(false);
                print(ctx, &report)?;
                if failed {
                    return Ok(Exit::Failure);
                }
            }
            Submitted::Attempt(attempt) => {
                print(ctx, attempt.as_ref())?;
                if !matches!(
                    attempt.execution.state,
                    jobs::JobState::Completed | jobs::JobState::Partial
                ) {
                    return Ok(Exit::Failure);
                }
            }
        },
        ProjectCommand::Tune {
            project,
            request,
            dry_run,
            jobs_root,
            wait,
        } => {
            let store = open(&project)?;
            if dry_run {
                let plan = super::tuning_cli::dry_run(&store, &request)?;
                print(ctx, &plan)?;
            } else {
                let (inventory, started) =
                    super::tuning_cli::tune(ctx, &store, &request, jobs_root.as_deref())?;
                let _ = &inventory;
                if wait {
                    let report = super::tuning_cli::wait_for_report(&started)?;
                    print(ctx, &report)?;
                } else {
                    print(ctx, &started)?;
                }
            }
        }
        ProjectCommand::DriveTuning {
            project,
            inventory,
            output,
            jobs_root,
            concurrency,
            supersedes,
        } => {
            let store = open(&project)?;
            let report = super::tuning_cli::drive(
                ctx,
                &store,
                &inventory,
                jobs_root.as_deref(),
                concurrency,
                supersedes,
            )?;
            write_json_atomically(&output, &report)?;
        }
        ProjectCommand::TuneResume {
            project,
            inventory,
            concurrency,
            jobs_root,
            wait,
        } => {
            let store = open(&project)?;
            let id = store.resolve(&inventory).map_err(anyhow::Error::msg)?;
            let frozen = store.tuning_inventory(&id).map_err(anyhow::Error::msg)?;
            super::tuning_cli::check_resumable(&store, &frozen, jobs_root.as_deref())?;
            let latest = super::tuning_cli::latest_report(&store, &id)?;
            let started = super::tuning_cli::start_driver(
                &store,
                &frozen,
                jobs_root.as_deref(),
                concurrency,
                latest.as_deref(),
            )?;
            if wait {
                print(ctx, &super::tuning_cli::wait_for_report(&started)?)?;
            } else {
                print(ctx, &started)?;
            }
        }
        ProjectCommand::TuneRerun {
            project,
            report,
            candidate,
            jobs_root,
        } => {
            let store = open(&project)?;
            let report = store.resolve(&report).map_err(anyhow::Error::msg)?;
            let attempt =
                super::tuning_cli::rerun(ctx, &store, &report, &candidate, jobs_root.as_deref())?;
            print(ctx, &attempt)?;
            if !matches!(
                attempt.execution.state,
                jobs::JobState::Completed | jobs::JobState::Partial
            ) {
                return Ok(Exit::Failure);
            }
        }
        ProjectCommand::TuneShow { project, id } => {
            let store = open(&project)?;
            print(ctx, &super::tuning_cli::show(&store, &id)?)?;
        }
        ProjectCommand::TuneExport {
            project,
            report,
            bundle,
        } => {
            let store = open(&project)?;
            let manifest = super::tuning_cli::export(&store, &report, &bundle)?;
            print(ctx, &manifest)?;
        }
        ProjectCommand::DrivePipeline {
            step,
            project,
            jobs_root,
            output,
        } => {
            let run = drive_pipeline(ctx, &step, project.as_deref(), jobs_root.as_deref())?;
            write_json_atomically(&output, &run)?;
        }
        ProjectCommand::RecordAttempt {
            project,
            bundle,
            job,
            revision,
            name,
        } => {
            let store = open(&project)?;
            let attempt = match (bundle, job) {
                (Some(bundle), None) => {
                    let revision = revision
                        .map(|given| store.resolve(&given).map_err(anyhow::Error::msg))
                        .transpose()?;
                    let id = unused_import_id(&store);
                    let recorder = recorder(ctx.frontend);
                    project::ingest_bundle_of(&store, &bundle, &id, revision.as_deref(), &recorder)
                        .map_err(anyhow::Error::msg)?
                        .attempt
                }
                (None, Some(job)) => {
                    let root = project::jobs_root_kind(&store, &job);
                    project::attempt_of_ended_job(&store, &job, root, ctx.frontend.environment())
                        .map_err(anyhow::Error::msg)?
                }
                _ => anyhow::bail!("record-attempt takes --bundle DIR or --job DIR"),
            };
            if let Some(name) = name {
                store
                    .set_ref(
                        &name,
                        RefTarget {
                            kind: RefKind::Attempt,
                            id: attempt.attempt_id.clone(),
                        },
                    )
                    .map_err(anyhow::Error::msg)?;
            }
            print(ctx, &attempt)?;
        }
        ProjectCommand::Materialize {
            project,
            run,
            bundle,
        } => {
            let store = open(&project)?;
            let id = store.resolve(&run).map_err(anyhow::Error::msg)?;
            let run_id = if id.starts_with("run-") {
                id
            } else {
                store
                    .attempt(&id)
                    .map_err(anyhow::Error::msg)?
                    .run_id
                    .with_context(|| format!("attempt {id} wrote no run record"))?
            };
            let manifest =
                project::materialize_run(&store, &run_id, &bundle).map_err(anyhow::Error::msg)?;
            print(ctx, &manifest)?;
        }
        ProjectCommand::AddTheme {
            project,
            theme,
            base,
            patches,
            note,
            name,
        } => {
            use mantra_api::plot::theme::{resolve, Theme};
            use mantra_api::project::figures::{ThemeDerivation, ThemeRecord};
            let store = open(&project)?;
            let (theme, derived_from) = match (theme, base) {
                (Some(path), None) => {
                    let bytes =
                        fs::read(&path).with_context(|| format!("read {}", path.display()))?;
                    let theme: Theme = serde_json::from_slice(&bytes)
                        .with_context(|| format!("{} is not a plot theme", path.display()))?;
                    (theme, None)
                }
                (None, Some(base)) => {
                    let built_in = Theme::built_in(&base).ok_or_else(|| {
                        anyhow::anyhow!(
                            "--base `{base}` is not a built-in theme ({})",
                            Theme::BUILT_IN.join(", ")
                        )
                    })?;
                    let values = patches
                        .iter()
                        .map(|p| {
                            let bytes =
                                fs::read(p).with_context(|| format!("read {}", p.display()))?;
                            serde_json::from_slice(&bytes)
                                .with_context(|| format!("{} is not JSON", p.display()))
                        })
                        .collect::<Result<Vec<serde_json::Value>>>()?;
                    let resolved = resolve(&built_in, &values).map_err(|problems| {
                        anyhow::anyhow!("the theme is invalid: {}", problems.join("; "))
                    })?;
                    (
                        resolved.theme,
                        Some(ThemeDerivation {
                            base,
                            patch_digests: resolved.patch_digests,
                        }),
                    )
                }
                _ => anyhow::bail!("give a theme file or --base"),
            };
            let stamp = recorder(ctx.frontend);
            let record = ThemeRecord {
                schema_version: project::THEME_RECORD_SCHEMA.into(),
                theme_id: String::new(),
                theme,
                derived_from,
                note,
                recorded_at: stamp.recorded_at,
                agent: stamp.agent,
            }
            .with_id()
            .map_err(anyhow::Error::msg)?;
            store.record_theme(&record).map_err(anyhow::Error::msg)?;
            name_target(&store, name, RefKind::Theme, &record.theme_id)?;
            print(ctx, &record)?;
        }
        ProjectCommand::ValidatePlotset { project, plotset } => {
            let store = open(&project)?;
            let document = read_plotset(&plotset)?;
            let mut checked = crate::figure_cli::check_plotset(&document);
            if checked.valid {
                match project::figures::prepare_plotset(
                    &store,
                    document,
                    None,
                    &recorder(ctx.frontend),
                ) {
                    Ok(prepared) => {
                        checked.problems = crate::figure_cli::theme_problems(&store, &prepared);
                        checked.valid = checked.problems.is_empty();
                        checked.warnings = crate::figure_cli::plotset_warnings(&store, &prepared);
                    }
                    Err(error) => {
                        checked.problems.push(error.to_string());
                        checked.valid = false;
                    }
                }
            }
            print(ctx, &checked)?;
            if !checked.valid {
                return Ok(Exit::Failure);
            }
        }
        ProjectCommand::AddPlotset {
            project,
            plotset,
            supersedes,
            name,
        } => {
            let store = open(&project)?;
            let document = read_plotset(&plotset)?;
            let checked = crate::figure_cli::check_plotset(&document);
            anyhow::ensure!(
                checked.valid,
                "the plotset is invalid: {}",
                checked.problems.join("; ")
            );
            let recorded = project::figures::prepare_plotset(
                &store,
                document,
                supersedes,
                &recorder(ctx.frontend),
            )
            .map_err(anyhow::Error::msg)?;
            let problems = crate::figure_cli::theme_problems(&store, &recorded);
            anyhow::ensure!(
                problems.is_empty(),
                "the plotset is invalid: {}",
                problems.join("; ")
            );
            store
                .record_plotset(&recorded)
                .map_err(anyhow::Error::msg)?;
            for warning in crate::figure_cli::plotset_warnings(&store, &recorded) {
                ctx.frontend.warning(&warning);
            }
            name_target(&store, name, RefKind::Plotset, &recorded.plotset_id)?;
            print(ctx, &recorded)?;
        }
        ProjectCommand::RenderPlotset {
            project,
            plotset,
            plots,
            theme_patch,
            export_dir,
            force,
            bindings,
        } => {
            let store = open(&project)?;
            let bindings = crate::figure_cli::parse_bindings(&store, &bindings)?;
            let id = store.resolve(&plotset).map_err(anyhow::Error::msg)?;
            let theme_patches = theme_patch
                .iter()
                .map(|p| {
                    let bytes = fs::read(p).with_context(|| format!("read {}", p.display()))?;
                    serde_json::from_slice(&bytes)
                        .with_context(|| format!("{} is not JSON", p.display()))
                })
                .collect::<Result<Vec<serde_json::Value>>>()?;
            let report = crate::figure_cli::render_plotset(
                ctx.frontend,
                &store,
                &id,
                &crate::figure_cli::RenderOptions {
                    plots,
                    theme_patches,
                    export_dir,
                    force,
                    bindings,
                },
                &recorder(ctx.frontend),
            )?;
            print(ctx, &report)?;
            if report.failed > 0 {
                return Ok(Exit::Failure);
            }
        }
        ProjectCommand::StarterKinds {} => print(ctx, &crate::figure_cli::starter_kinds())?,
        ProjectCommand::StarterPlotset {
            project,
            kind,
            fit,
            simulation,
            vpc_request,
            frem_report,
            search,
            refit,
            refit_simulation,
            full_model,
            plotset_name,
            output,
        } => {
            use crate::figure_cli::StarterInputs;
            let store = open(&project)?;
            let request: Option<serde_json::Value> = match &vpc_request {
                Some(path) => Some(super::read_json(path)?),
                None => None,
            };
            let plotset_name = plotset_name.unwrap_or_else(|| kind.plotset_name().to_string());
            let plotset = crate::figure_cli::starter_plotset(
                &store,
                &plotset_name,
                kind,
                StarterInputs {
                    fit,
                    simulation,
                    vpc_request: request,
                    frem_report,
                    search,
                    refit,
                    refit_simulation,
                    full_model,
                },
            )?;
            ctx.write_json(&plotset, output.as_deref())?;
        }
        ProjectCommand::Figures { project, all } => {
            let store = open(&project)?;
            let list = project::figures::figure_list(&store, all).map_err(anyhow::Error::msg)?;
            print(ctx, &list)?;
        }
        ProjectCommand::FigureStatus {
            project,
            figure,
            to,
            note,
            name,
        } => {
            let store = open(&project)?;
            let id =
                project::figures::resolve_figure(&store, &figure).map_err(anyhow::Error::msg)?;
            let to = match to {
                LifecycleArg::Reviewed => project::Lifecycle::Reviewed,
                LifecycleArg::Final => project::Lifecycle::Final,
            };
            let moved =
                crate::figure_cli::transition(&store, &id, to, note, &recorder(ctx.frontend))?;
            name_target(&store, name, RefKind::Figure, &moved.figure_id)?;
            print(ctx, &moved)?;
        }
        ProjectCommand::VerifyFigure {
            project,
            figure,
            file,
        } => {
            let store = open(&project)?;
            let report =
                crate::figure_cli::verify_figures(&store, figure.as_deref(), file.as_deref())?;
            print(ctx, &report)?;
            if !report.valid {
                return Ok(Exit::Failure);
            }
        }
        ProjectCommand::ResolveFigure {
            project,
            figure,
            file,
        } => {
            let store = open(&project)?;
            let resolution =
                crate::figure_cli::resolve_named(&store, figure.as_deref(), file.as_deref())?;
            print(ctx, &resolution)?;
        }
        ProjectCommand::ExportFigure {
            project,
            figure,
            format,
            output,
        } => {
            let store = open(&project)?;
            let id =
                project::figures::resolve_figure(&store, &figure).map_err(anyhow::Error::msg)?;
            use crate::figure_cli::{export, export_source, FigurePart};
            use mantra_api::plot::RenderFormat;
            let (word, digest) = match format {
                FormatArg::Svg => (
                    "svg",
                    export(&store, &id, RenderFormat::Svg, &output)?.digest,
                ),
                FormatArg::Png => (
                    "png",
                    export(&store, &id, RenderFormat::Png, &output)?.digest,
                ),
                FormatArg::Html => {
                    let page = export(&store, &id, RenderFormat::Html, &output)?;
                    ("html", page.digest)
                }
                FormatArg::Spec => {
                    let spec = export_source(&store, &id, FigurePart::Spec, &output)?;
                    ("spec", spec)
                }
                FormatArg::Theme => {
                    let theme = export_source(&store, &id, FigurePart::Theme, &output)?;
                    ("theme", theme)
                }
            };
            print(
                ctx,
                &serde_json::json!({
                    "figure_id": id,
                    "format": word,
                    "digest": digest,
                    "output": output.display().to_string(),
                }),
            )?;
        }
        ProjectCommand::Verify { project, rederive } => {
            let store = open(&project)?;
            let report = if rederive {
                store.verify_rederiving()
            } else {
                store.verify()
            }
            .map_err(anyhow::Error::msg)?;
            print(ctx, &report)?;
            if !report.valid {
                return Ok(Exit::Failure);
            }
        }
        ProjectCommand::Find { dir, max_depth } => {
            let found = project::find_projects(&dir, max_depth).map_err(anyhow::Error::msg)?;
            print(ctx, &found)?;
        }
        ProjectCommand::Ls { project, kind } => {
            let store = open(&project)?;
            let kinds: Vec<(&str, &str)> = project::store::manifest_kinds()
                .map(|(_, listing, dir)| (listing, dir))
                .filter(|(name, _)| kind.as_deref().is_none_or(|k| k == *name))
                .collect();
            anyhow::ensure!(
                !kinds.is_empty(),
                "--kind is one of {}",
                project::store::manifest_kinds()
                    .map(|(_, listing, _)| listing)
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            let mut listing = serde_json::Map::new();
            listing.insert("project".into(), serde_json::to_value(store.project())?);
            listing.insert(
                "refs".into(),
                serde_json::to_value(store.refs().map_err(anyhow::Error::msg)?)?,
            );
            for (name, dir) in kinds {
                let mut entries = Vec::new();
                for id in store.list_ids(dir).map_err(anyhow::Error::msg)? {
                    let (_, manifest) = store.manifest_by_id(&id).map_err(anyhow::Error::msg)?;
                    entries.push(manifest);
                }
                listing.insert(name.into(), serde_json::Value::Array(entries));
            }
            print(ctx, &serde_json::Value::Object(listing))?;
        }
        ProjectCommand::Transform {
            project,
            revision,
            operations,
            note,
            name,
        } => {
            let store = open(&project)?;
            let source = store.resolve(&revision).map_err(anyhow::Error::msg)?;
            let parsed = super::model_cli::parse_operations(&operations)?;
            let revision =
                project::transform_model(&store, &source, parsed, note, &recorder(ctx.frontend))
                    .map_err(anyhow::Error::msg)?;
            name_revision(&store, name, &revision.revision_id)?;
            print(ctx, &revision)?;
        }
        ProjectCommand::Compose {
            project,
            composition,
            children,
            note,
            name,
        } => {
            let store = open(&project)?;
            let bytes = fs::read(&composition)
                .with_context(|| format!("read {}", composition.display()))?;
            let mut map = BTreeMap::new();
            for child in &children {
                let (namespace, revision) = child
                    .split_once('=')
                    .with_context(|| format!("--child takes NAMESPACE=REV, got `{child}`"))?;
                let id = store.resolve(revision).map_err(anyhow::Error::msg)?;
                anyhow::ensure!(
                    map.insert(namespace.to_string(), id).is_none(),
                    "--child names namespace {namespace} more than once"
                );
            }
            let revision =
                project::compose_models(&store, &bytes, &map, note, &recorder(ctx.frontend))
                    .map_err(anyhow::Error::msg)?;
            name_revision(&store, name, &revision.revision_id)?;
            print(ctx, &revision)?;
        }
        ProjectCommand::Transfer {
            project,
            from_attempt,
            to,
            mappings,
            only,
            unmatched,
            allow_unconverged,
            note,
            name,
        } => {
            let store = open(&project)?;
            let attempt = store.resolve(&from_attempt).map_err(anyhow::Error::msg)?;
            let target = store.resolve(&to).map_err(anyhow::Error::msg)?;
            let mut map = BTreeMap::new();
            for entry in &mappings {
                let (from, to) = entry
                    .split_once('=')
                    .with_context(|| format!("--map takes SOURCE=TARGET, got `{entry}`"))?;
                map.insert(from.to_string(), to.to_string());
            }
            let request = project::TransferRequest {
                mappings: map,
                only: (!only.is_empty()).then(|| only.into_iter().collect()),
                unmatched: project::Unmatched::parse(&unmatched).map_err(anyhow::Error::msg)?,
                allow_unconverged,
            };
            let revision = project::transfer_parameters(
                &store,
                &attempt,
                &target,
                &request,
                note,
                &recorder(ctx.frontend),
            )
            .map_err(anyhow::Error::msg)?;
            name_revision(&store, name, &revision.revision_id)?;
            print(ctx, &revision)?;
        }
        ProjectCommand::Extract {
            project,
            revision,
            model_file,
        } => {
            let store = open(&project)?;
            let id = store.resolve(&revision).map_err(anyhow::Error::msg)?;
            let revision = store.revision(&id).map_err(anyhow::Error::msg)?;
            let bytes = project::revision_bytes(&store, &revision).map_err(anyhow::Error::msg)?;
            jobs::write_file_atomically(&model_file, &bytes)
                .with_context(|| format!("write {}", model_file.display()))?;
            print(ctx, &revision)?;
        }
        ProjectCommand::Lineage { project, revision } => {
            let store = open(&project)?;
            let id = store.resolve(&revision).map_err(anyhow::Error::msg)?;
            print(
                ctx,
                &project::lineage(&store, &id).map_err(anyhow::Error::msg)?,
            )?;
        }
        ProjectCommand::Gc {
            project,
            apply,
            evict_jobs,
        } => {
            let store = open(&project)?;
            let report = project::collect(
                &store,
                &GcOptions {
                    apply,
                    evict_jobs,
                    recorded_at: now(),
                },
            )
            .map_err(anyhow::Error::msg)?;
            print(ctx, &report)?;
        }
        ProjectCommand::SetRef {
            project,
            name,
            id,
            expect_generation,
        } => {
            let store = open(&project)?;
            let (kind, _) = store.manifest_by_id(&id).map_err(anyhow::Error::msg)?;
            let kind: RefKind = serde_json::from_value(serde_json::Value::String(kind.into()))
                .with_context(|| format!("a {kind} cannot be named"))?;
            let refs = store
                .update_refs(expect_generation, |refs| {
                    refs.insert(name, RefTarget { kind, id });
                })
                .map_err(anyhow::Error::msg)?;
            print(ctx, &refs)?;
        }
        ProjectCommand::RemoveRef {
            project,
            name,
            expect_generation,
        } => {
            let store = open(&project)?;
            if !store
                .refs()
                .map_err(anyhow::Error::msg)?
                .refs
                .contains_key(&name)
            {
                anyhow::bail!("no ref {name} in the project");
            }
            let refs = store
                .update_refs(expect_generation, |refs| {
                    refs.remove(&name);
                })
                .map_err(anyhow::Error::msg)?;
            print(ctx, &refs)?;
        }
        ProjectCommand::Stale { project } => {
            let store = open(&project)?;
            print(
                ctx,
                &project::staleness_report(&store).map_err(anyhow::Error::msg)?,
            )?;
        }
        ProjectCommand::Show {
            project,
            id,
            payloads,
        } => {
            let store = open(&project)?;
            let id = store.resolve(&id).map_err(anyhow::Error::msg)?;
            let (kind, manifest) = store.manifest_by_id(&id).map_err(anyhow::Error::msg)?;
            let payloads = payloads.then(|| {
                collect_digests(&manifest)
                    .into_iter()
                    .map(|digest| {
                        let state = store.payload_state(&digest);
                        serde_json::json!({"digest": digest, "state": state})
                    })
                    .collect()
            });
            print(
                ctx,
                &ProjectShow {
                    schema_version: PROJECT_SHOW_SCHEMA.into(),
                    kind: kind.into(),
                    id,
                    manifest,
                    payloads,
                },
            )?;
        }
        ProjectCommand::Artifact {
            project,
            id,
            kind,
            output,
        } => {
            let store = open(&project)?;
            let id = store.resolve(&id).map_err(anyhow::Error::msg)?;
            let (run, entry) = store.run_artifact(&id, &kind).map_err(anyhow::Error::msg)?;
            match output {
                // Hashed as it is copied; bytes that do not match the digest are refused and
                // the file removed.
                Some(output) => store
                    .copy_object_to(&entry.digest, &output)
                    .map_err(anyhow::Error::msg)?,
                None => {
                    let bytes = store
                        .read_object(&entry.digest)
                        .map_err(anyhow::Error::msg)?;
                    let read = project::Digest::of_bytes(&bytes);
                    anyhow::ensure!(
                        read == entry.digest,
                        "artifact `{kind}` ({}) of run {} does not match its digest {}: the \
                         bytes read hash to {} ({} bytes)",
                        entry.path,
                        run.run_id,
                        entry.digest,
                        read.hex,
                        read.size_bytes
                    );
                    let text = String::from_utf8(bytes).map_err(|_| {
                        anyhow::anyhow!(
                            "artifact `{kind}` ({}) of run {} is not UTF-8 text; write it with \
                             --output",
                            entry.path,
                            run.run_id
                        )
                    })?;
                    // The frontend ends what it prints with a newline of its own.
                    ctx.frontend
                        .stdout(text.strip_suffix('\n').unwrap_or(&text));
                }
            }
        }
        ProjectCommand::Compare {
            project,
            reference,
            candidates,
            note,
            name,
        } => {
            let store = open(&project)?;
            let reference = store.resolve(&reference).map_err(anyhow::Error::msg)?;
            let candidates = candidates
                .iter()
                .map(|c| store.resolve(c).map_err(anyhow::Error::msg))
                .collect::<Result<Vec<_>>>()?;
            let comparison = project::compare(
                &store,
                &reference,
                &candidates,
                note,
                &recorder(ctx.frontend),
            )
            .map_err(anyhow::Error::msg)?;
            store
                .record_comparison(&comparison)
                .map_err(anyhow::Error::msg)?;
            if let Some(name) = name {
                store
                    .set_ref(
                        &name,
                        RefTarget {
                            kind: RefKind::Comparison,
                            id: comparison.comparison_id.clone(),
                        },
                    )
                    .map_err(anyhow::Error::msg)?;
            }
            print(ctx, &comparison)?;
        }
        ProjectCommand::Decide {
            project,
            comparison,
            select,
            indeterminate,
            rationale,
            exclusions,
            criteria,
            supersedes,
            name,
        } => {
            let store = open(&project)?;
            let comparison = store.resolve(&comparison).map_err(anyhow::Error::msg)?;
            let outcome = match (select, indeterminate) {
                (Some(attempt), false) => Outcome::Selected {
                    attempt_id: store.resolve(&attempt).map_err(anyhow::Error::msg)?,
                },
                (None, true) => Outcome::Indeterminate,
                _ => anyhow::bail!("decide takes --select ATTEMPT or --indeterminate"),
            };
            let exclusions = exclusions
                .iter()
                .map(|entry| {
                    let (attempt, reason) = entry.split_once('=').with_context(|| {
                        format!("--exclude takes ATTEMPT=REASON, not `{entry}`")
                    })?;
                    Ok(Exclusion {
                        attempt_id: store.resolve(attempt).map_err(anyhow::Error::msg)?,
                        reason: reason.to_string(),
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let supersedes = supersedes
                .map(|earlier| store.resolve(&earlier).map_err(anyhow::Error::msg))
                .transpose()?;
            let decision = project::decide(
                &store,
                DecisionInput {
                    comparison,
                    exclusions,
                    criteria,
                    outcome,
                    rationale,
                    supersedes,
                },
                &recorder(ctx.frontend),
            )
            .map_err(anyhow::Error::msg)?;
            store
                .record_decision(&decision)
                .map_err(anyhow::Error::msg)?;
            if let Some(name) = name {
                store
                    .set_ref(
                        &name,
                        RefTarget {
                            kind: RefKind::Decision,
                            id: decision.decision_id.clone(),
                        },
                    )
                    .map_err(anyhow::Error::msg)?;
            }
            print(ctx, &decision)?;
        }
        ProjectCommand::Runs { project } => {
            let store = open(&project)?;
            let table = project::run_table(&store).map_err(anyhow::Error::msg)?;
            print(ctx, &table)?;
        }
        ProjectCommand::Export {
            project,
            archive,
            withhold_data,
            external,
        } => {
            let store = open(&project)?;
            let external = external
                .iter()
                .map(|entry| {
                    let (hex, locator) = entry
                        .split_once('=')
                        .with_context(|| format!("--external takes HEX=LOCATOR, not `{entry}`"))?;
                    Ok((hex.to_string(), locator.to_string()))
                })
                .collect::<Result<BTreeMap<_, _>>>()?;
            let manifest = project::export_archive(
                &store,
                &archive,
                &ExportOptions {
                    withhold_data,
                    external,
                },
                &recorder(ctx.frontend),
            )
            .map_err(anyhow::Error::msg)?;
            print(ctx, &manifest)?;
        }
        ProjectCommand::Import { archive, into } => {
            let (_, report) =
                project::import_archive(&archive, &into).map_err(anyhow::Error::msg)?;
            print(ctx, &report)?;
            if !report.valid {
                return Ok(Exit::Failure);
            }
        }
    }
    Ok(Exit::Success)
}

/// Every `Digest`-shaped object in a manifest, in document order.
fn collect_digests(value: &serde_json::Value) -> Vec<project::Digest> {
    let mut out = Vec::new();
    fn walk(value: &serde_json::Value, out: &mut Vec<project::Digest>) {
        match value {
            serde_json::Value::Object(map) => {
                if let Ok(digest) = serde_json::from_value::<project::Digest>(value.clone()) {
                    if digest.validate().is_ok() {
                        out.push(digest);
                        return;
                    }
                }
                for child in map.values() {
                    walk(child, out);
                }
            }
            serde_json::Value::Array(items) => {
                for item in items {
                    walk(item, out);
                }
            }
            _ => {}
        }
    }
    walk(value, &mut out);
    out
}

/// The runtime policy the command resolves from a step's arguments, as the pretty JSON the
/// command records, through the CLI's own parser. `request_path` gives the file each request
/// role is passed as, so the parse sees a path where the command wants one.
pub(crate) fn resolve_policy(
    analysis: &StepAnalysis,
    request_path: &dyn Fn(&str) -> Option<PathBuf>,
) -> Result<Vec<u8>> {
    let argv = analysis_argv(
        analysis,
        Path::new("model.json"),
        Path::new("events.json"),
        request_path,
        Path::new("bundle"),
    );
    let cli = Cli::try_parse_from(&argv).map_err(|error| {
        anyhow::anyhow!(
            "the step's analysis does not parse as `mantra {}`: {}",
            analysis.command,
            error.render()
        )
    })?;
    let policy = super::runtime_policy_of(&cli)?
        .with_context(|| format!("`{}` records no runtime policy", analysis.command))?;
    Ok(serde_json::to_vec_pretty(&policy)?)
}

/// The request role passed as the command's third positional, `REQUEST` (`explore`,
/// `design-sampling`); the name an ingested bundle gives that artifact. Every other role is the
/// flag that passes it.
pub const POSITIONAL_REQUEST_ROLE: &str = "request";

/// `mantra <command> MODEL EVENTS [REQUEST] <flags> --request-role PATH... --bundle BUNDLE`.
fn analysis_argv(
    analysis: &StepAnalysis,
    model: &Path,
    events: &Path,
    request_path: &dyn Fn(&str) -> Option<PathBuf>,
    bundle: &Path,
) -> Vec<String> {
    let mut argv = vec![
        "mantra".to_string(),
        analysis.command.clone(),
        model.display().to_string(),
        events.display().to_string(),
    ];
    if analysis.requests.contains_key(POSITIONAL_REQUEST_ROLE) {
        if let Some(path) = request_path(POSITIONAL_REQUEST_ROLE) {
            argv.push(path.display().to_string());
        }
    }
    argv.extend(analysis.arguments.iter().cloned());
    for role in analysis.requests.keys() {
        if role == POSITIONAL_REQUEST_ROLE {
            continue;
        }
        if let Some(path) = request_path(role) {
            argv.push(format!("--{}", role.replace('_', "-")));
            argv.push(path.display().to_string());
        }
    }
    argv.push("--bundle".into());
    argv.push(bundle.display().to_string());
    argv
}

/// Where `mantra project submit` finds the `mantra` executable the job runs: `MANTRA_CLI`, then
/// this executable when it is `mantra` itself, then the `mantra` beside it (the workspace,
/// `mantra-ui`, is installed beside `mantra`), then `PATH`. A language binding's process is not
/// `mantra`, which is why the variable comes first.
pub fn locate_mantra() -> Result<PathBuf> {
    locate_mantra_with(
        std::env::var_os("MANTRA_CLI"),
        std::env::current_exe().ok(),
        std::env::var_os("PATH"),
    )
}

/// `locate_mantra` over explicit inputs: the `MANTRA_CLI` value, the running executable and the
/// `PATH` value.
fn locate_mantra_with(
    configured: Option<std::ffi::OsString>,
    current_exe: Option<PathBuf>,
    search_path: Option<std::ffi::OsString>,
) -> Result<PathBuf> {
    let file = if cfg!(windows) {
        "mantra.exe"
    } else {
        "mantra"
    };
    let mut looked = Vec::new();
    if let Some(path) = configured {
        let path = PathBuf::from(path);
        if path.is_file() {
            return Ok(path);
        }
        // On Windows `target/release/mantra` names `mantra.exe`, as it does to CreateProcess.
        if cfg!(windows) && path.extension().is_none() {
            let mut exe = path.clone().into_os_string();
            exe.push(".exe");
            let exe = PathBuf::from(exe);
            if exe.is_file() {
                return Ok(exe);
            }
        }
        looked.push(format!("MANTRA_CLI={}", path.display()));
    }
    if let Some(exe) = current_exe {
        if exe.file_name().is_some_and(|n| n == file) {
            return Ok(exe);
        }
        looked.push(exe.display().to_string());
        if let Some(beside) = exe.parent().map(|dir| dir.join(file)) {
            if beside.is_file() {
                return Ok(beside);
            }
        }
    }
    if let Some(paths) = search_path {
        for dir in std::env::split_paths(&paths) {
            let candidate = dir.join(file);
            if candidate.is_file() {
                return Ok(candidate);
            }
        }
        looked.push("PATH".into());
    }
    anyhow::bail!(
        "the mantra executable was not found ({}); set MANTRA_CLI or put `mantra` on PATH",
        looked.join(", ")
    )
}

/// Submits a step (section 9): prepares the submission, writes the job request with the
/// run-record destination and the project binding, writes the receipt, and starts the detached
/// supervisor, which runs the command with the live feed injected and registers the attempt
/// when the command has ended (`docs/job-contract.md` section 3). With `wait`, waits for that
/// and returns the attempt; otherwise returns as soon as the supervisor exists.
/// What a driver job adds to a submission it makes: the activity the attempt is a member of, and
/// its own `children` ledger, which the new job directory is written to before the job starts.
#[derive(Default)]
pub(crate) struct SubmitLinks<'a> {
    pub activity: Option<jobs::ProjectActivity>,
    pub ledger: Option<&'a Path>,
}

pub(crate) fn submit(
    ctx: &Ctx<'_>,
    step: &Path,
    rebind: Option<&Path>,
    jobs_root: Option<&Path>,
    wait: bool,
    external: Option<jobs::ExternalIds>,
    links: &SubmitLinks<'_>,
) -> Result<Submitted> {
    let source = if step.join("source").is_dir() {
        step.join("source")
    } else {
        step.to_path_buf()
    };
    let source = absolute(&source);
    let resolved = project::resolve_step(&source, rebind, &jobs::root::process_env)
        .map_err(anyhow::Error::msg)?;
    let store = &resolved.store;
    let recorder = recorder(ctx.frontend);
    let descriptor = &resolved.descriptor;
    let step_analysis: StepAnalysis =
        project::register::read_json_file(&source.join(&descriptor.inputs.analysis))
            .map_err(anyhow::Error::msg)?;
    step_analysis.validate().map_err(anyhow::Error::msg)?;
    anyhow::ensure!(
        BUNDLE_WRITING_COMMANDS.contains(&step_analysis.command.as_str()),
        "`{}` writes no run bundle; a step runs one of {}",
        step_analysis.command,
        BUNDLE_WRITING_COMMANDS.join(", ")
    );
    if step_analysis.command == "fit-pipeline" {
        return submit_pipeline(ctx, &source, rebind, jobs_root, wait, store);
    }
    let request_file = |role: &str| step_analysis.requests.get(role).map(|f| source.join(f));
    let resolved_policy = resolve_policy(&step_analysis, &request_file)?;
    let submission = project::prepare_submission(
        &resolved,
        &resolved_policy,
        env!("CARGO_PKG_VERSION"),
        &recorder,
    )
    .map_err(anyhow::Error::msg)?;
    if submission.disposition == StepInputDisposition::NewRevision {
        project::refresh_origin(&resolved, &submission).map_err(anyhow::Error::msg)?;
    }

    // The job directory: its name is the attempt id. The command's argv names the store's
    // objects and a placeholder bundle path (the destination is the run record the supervisor
    // injects with `--record-run`).
    let root = jobs::jobs_root(jobs_root, Some(store.root()), &jobs::root::process_env);
    let model_path = store.object_path(&submission.revision.model.digest);
    // A filtered view's dataset is derived into the store's cache when it is not kept.
    let events_path = store
        .payload_path(&submission.view.effective.digest)
        .map_err(anyhow::Error::msg)?;
    let request_object = |role: &str| -> Option<PathBuf> {
        submission
            .analysis
            .requests
            .get(role)
            .map(|r| store.object_path(&r.digest))
    };
    let (job_id, job_dir) = jobs::create_job_directory(&root.path, &step_analysis.command)
        .with_context(|| format!("create a job directory under {}", root.path.display()))?;
    let run_id = format!("run-{job_id}");
    let argv = analysis_argv(
        &step_analysis,
        &model_path,
        &events_path,
        &request_object,
        &job_dir.join("bundle"),
    );
    let request = JobRequest {
        schema_version: JOB_REQUEST_SCHEMA.into(),
        job_id: job_id.clone(),
        created_at: now(),
        argv,
        cwd: source.display().to_string(),
        result: JobResult::RunRecord {
            project: store.root().display().to_string(),
            run_id,
        },
        submitted_by: Submitter {
            frontend: recorder.agent.frontend.clone(),
            pid: std::process::id(),
            hostname: jobs::state::local_hostname(),
        },
        project: Some(ProjectBinding {
            root: store.root().display().to_string(),
            analysis_id: submission.analysis.analysis_id.clone(),
            activity: links.activity.clone(),
        }),
        external: external.clone(),
    };
    write_json_atomically(&job_dir.join(jobs::record::REQUEST_FILE), &request)?;
    // The receipt outside the copy boundary, before the job runs: the attempt id is the job id.
    let receipt = StepReceipt {
        schema_version: STEP_RECEIPT_SCHEMA.into(),
        project_id: store.project().project_id.clone(),
        attempt_id: job_id.as_str().to_string(),
        analysis_id: submission.analysis.analysis_id.clone(),
        revision_id: submission.revision.revision_id.clone(),
        disposition: submission.disposition,
        submitted_at: request.created_at.clone(),
        job_dir: job_dir.display().to_string(),
        external,
    };
    project::write_receipt(&resolved, &receipt).map_err(anyhow::Error::msg)?;
    if let Some(ledger) = links.ledger {
        super::jobs_cli::list_child(ledger, &job_dir)?;
    }
    super::jobs_cli::spawn_supervisor(&job_dir)?;
    if !wait {
        return Ok(Submitted::Receipt(Box::new(receipt)));
    }
    super::jobs_cli::wait_for_end(&job_dir, None, &|_| {});
    // The supervisor registers the attempt on exit: that record is the attempt. Registering
    // covers a supervisor that could not (its log says why); a submitter running inside another
    // job (a pipeline's driver, issue #305) never records its own environment over it.
    let attempt = project::attempt_of_ended_job(
        store,
        &job_dir,
        match root.source {
            jobs::JobsRootSource::Project => JobsRootKind::Project,
            _ => JobsRootKind::User,
        },
        ctx.frontend.environment(),
    )
    .map_err(anyhow::Error::msg)?;
    Ok(Submitted::Attempt(Box::new(attempt)))
}

/// The `children` ledger of the job this process runs as, where it runs as one: the supervisor
/// sets `MANTRA_JOB_DIR` for its command (issue #176).
pub(crate) fn jobs_dir_of_driver() -> Option<PathBuf> {
    std::env::var_os(DRIVER_JOB_DIR_VARIABLE)
        .map(PathBuf::from)
        .map(|dir| dir.join(jobs::record::CHILDREN_FILE))
}

/// The variable the supervisor sets to the job directory of the command it runs.
pub(crate) const DRIVER_JOB_DIR_VARIABLE: &str = "MANTRA_JOB_DIR";

/// What `project submit` prints: the receipt as soon as the job is started, the attempt when
/// asked to wait for it.
pub(crate) enum Submitted {
    Receipt(Box<StepReceipt>),
    Attempt(Box<project::Attempt>),
    /// A `fit-pipeline` step: its driver job, or with `--wait` the run of its stages.
    Pipeline(serde_json::Value),
}

/// The schema of what `project show` prints (issue #430).
pub const PROJECT_SHOW_SCHEMA: &str = "mantra.project-show/v1alpha1";

/// What `project show` prints: one shape with or without `--payloads` (issue #430).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra project show")]
pub struct ProjectShow {
    /// Always `mantra.project-show/v1alpha1`.
    pub schema_version: String,
    /// The manifest's kind (`revision`, `analysis`, `attempt`, `run`, `comparison`, ...).
    pub kind: String,
    /// The id the argument resolved to: an id given as it is, a ref name to the id it names.
    pub id: String,
    /// The manifest, as stored.
    pub manifest: serde_json::Value,
    /// With `--payloads`, every payload the manifest names as `{digest, state}`, its state one
    /// of the store's payload states (`docs/project-contract.md` section 8); null without it.
    pub payloads: Option<Vec<serde_json::Value>>,
}

/// The schema of what `project submit` prints for a `fit-pipeline` step without `--wait`.
pub const PIPELINE_SUBMISSION_SCHEMA: &str = "mantra.pipeline-submission/v1alpha1";

/// What `project submit` prints for a `fit-pipeline` step as soon as its driver job is started
/// (issue #430). A driver is not an attempt: each stage it runs is one, with its own receipt
/// under the step's `output/`, and `--wait` prints the `mantra.project-pipeline-run/v1alpha1`
/// the driver writes.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra pipeline submission")]
pub struct PipelineSubmission {
    /// Always `mantra.pipeline-submission/v1alpha1`.
    pub schema_version: String,
    /// The driver job's id (`mantra job status` reads it).
    pub pipeline_job: String,
    /// The driver job's directory.
    pub job_dir: String,
    /// Where the driver writes the `mantra.project-pipeline-run/v1alpha1` when it ends.
    pub run_output: String,
    /// RFC 3339 UTC.
    pub submitted_at: String,
}

/// The schema of what a `fit-pipeline` step's driver writes.
pub const PROJECT_PIPELINE_RUN_SCHEMA: &str = "mantra.project-pipeline-run/v1alpha1";

/// One stage of a `fit-pipeline` step run as attempts (issue #305).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
pub(crate) struct ProjectPipelineStage {
    stage_id: String,
    /// `ran` or `not_run`.
    outcome: String,
    /// The revision the stage was fitted on: the step's own, or the one `initialized_from` its
    /// source stage's attempt.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    revision_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    attempt_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    initialized_from: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    state: Option<String>,
    converged: bool,
    seed_available: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    reason: Option<String>,
    /// What became of a latent seed the source stage handed over (issue #307): `seeded` or
    /// `discarded`, with why.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    latent_seed: Option<String>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
#[schemars(title = "mantra project pipeline run")]
pub(crate) struct ProjectPipelineRun {
    schema_version: String,
    step: String,
    stages: Vec<ProjectPipelineStage>,
    /// The final stage, when it is a marginal-integral fit that converged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    authoritative_stage: Option<String>,
    /// No stage is authoritative.
    failed: bool,
}

/// Starts a `fit-pipeline` step's driver as a detached job; with `wait`, waits for it and
/// returns what it wrote.
fn submit_pipeline(
    ctx: &Ctx<'_>,
    source: &Path,
    rebind: Option<&Path>,
    jobs_root: Option<&Path>,
    wait: bool,
    store: &Store,
) -> Result<Submitted> {
    let recorder = recorder(ctx.frontend);
    let root = jobs::jobs_root(jobs_root, Some(store.root()), &jobs::root::process_env);
    let (job_id, job_dir) = jobs::create_job_directory(&root.path, "project-drive-pipeline")
        .with_context(|| format!("create a job directory under {}", root.path.display()))?;
    let output = job_dir.join("pipeline-run.json");
    let mut argv = vec![
        "mantra".to_string(),
        "project".into(),
        "drive-pipeline".into(),
        "--step".into(),
        source.display().to_string(),
        "--output".into(),
        output.display().to_string(),
    ];
    if let Some(rebind) = rebind {
        argv.extend(["--project".into(), absolute(rebind).display().to_string()]);
    }
    argv.extend(["--jobs-root".into(), root.path.display().to_string()]);
    let request = JobRequest {
        schema_version: JOB_REQUEST_SCHEMA.into(),
        job_id: job_id.clone(),
        created_at: now(),
        argv,
        cwd: source.display().to_string(),
        result: JobResult::Output {
            path: output.display().to_string(),
        },
        submitted_by: Submitter {
            frontend: recorder.agent.frontend.clone(),
            pid: std::process::id(),
            hostname: jobs::state::local_hostname(),
        },
        project: None,
        external: None,
    };
    write_json_atomically(&job_dir.join(jobs::record::REQUEST_FILE), &request)?;
    super::jobs_cli::spawn_supervisor(&job_dir)?;
    if !wait {
        return Ok(Submitted::Pipeline(serde_json::to_value(
            PipelineSubmission {
                schema_version: PIPELINE_SUBMISSION_SCHEMA.into(),
                pipeline_job: job_id.as_str().to_string(),
                job_dir: job_dir.display().to_string(),
                run_output: output.display().to_string(),
                submitted_at: request.created_at.clone(),
            },
        )?));
    }
    let state = super::jobs_cli::wait_for_end(&job_dir, None, &|_| {});
    let run: serde_json::Value = match fs::read(&output) {
        Ok(bytes) => serde_json::from_slice(&bytes).context("parse the pipeline run")?,
        Err(_) => anyhow::bail!(
            "the pipeline driver job {} ended {} without writing its run; see {}",
            job_id.as_str(),
            state.word(),
            job_dir.join("stderr.log").display()
        ),
    };
    Ok(Submitted::Pipeline(run))
}

/// Runs a `fit-pipeline` step's stages as attempts (see `ProjectCommand::DrivePipeline`).
fn drive_pipeline(
    ctx: &Ctx<'_>,
    step: &Path,
    rebind: Option<&Path>,
    jobs_root: Option<&Path>,
) -> Result<ProjectPipelineRun> {
    use mantra_api::fit::pipeline::{
        ContinuationPolicy, PipelineRequest, StageFailurePolicy, StageFitRequest,
    };
    let source = absolute(step);
    let resolved = project::resolve_step(&source, rebind, &jobs::root::process_env)
        .map_err(anyhow::Error::msg)?;
    let store = &resolved.store;
    let recorder = recorder(ctx.frontend);
    let analysis: StepAnalysis =
        project::register::read_json_file(&source.join(&resolved.descriptor.inputs.analysis))
            .map_err(anyhow::Error::msg)?;
    anyhow::ensure!(
        analysis.command == "fit-pipeline",
        "a pipeline driver runs a fit-pipeline step, not `{}`",
        analysis.command
    );
    let request_file = analysis
        .requests
        .get("request")
        .context("a fit-pipeline step names its pipeline request under the role `request`")?;
    let pipeline: PipelineRequest = read_json_value(&source.join(request_file))?;
    pipeline.validate().map_err(anyhow::Error::msg)?;
    let base = resolved.descriptor.origin.revision_id.clone();
    let view = store
        .view(&resolved.descriptor.origin.view_id)
        .map_err(anyhow::Error::msg)?;
    let step_name = source
        .parent()
        .filter(|_| source.ends_with("source"))
        .unwrap_or(&source)
        .file_name()
        .map_or_else(
            || "pipeline".to_string(),
            |n| n.to_string_lossy().into_owned(),
        );
    let work = std::env::temp_dir().join(format!(
        "mantra-pipeline-{}-{}",
        std::process::id(),
        now().replace([':', '-'], "")
    ));
    fs::create_dir_all(&work)?;
    // (attempt, converged, seed available) of every stage that ran, by id.
    let mut ran: BTreeMap<String, (String, bool, bool)> = BTreeMap::new();
    let mut stages = Vec::new();
    let mut stopped = false;
    let mut skip_until: Option<String> = None;
    let last = pipeline.stages.len() - 1;
    for (index, stage) in pipeline.stages.iter().enumerate() {
        let not_run = |reason: String| ProjectPipelineStage {
            stage_id: stage.id.clone(),
            outcome: "not_run".into(),
            revision_id: None,
            attempt_id: None,
            initialized_from: None,
            state: None,
            converged: false,
            seed_available: false,
            reason: Some(reason),
            latent_seed: None,
        };
        if stopped {
            stages.push(not_run(
                "an earlier stage failed and its policy stops the pipeline".into(),
            ));
            continue;
        }
        if let Some(target) = &skip_until {
            if &stage.id != target {
                stages.push(not_run(format!(
                    "an earlier stage failed and fell back to `{target}`"
                )));
                continue;
            }
            skip_until = None;
        }
        let fail = |stopped: &mut bool, skip_until: &mut Option<String>| match &stage.on_failure {
            StageFailurePolicy::Stop => {
                *stopped = pipeline
                    .stages
                    .iter()
                    .any(|s| s.from.as_deref() == Some(stage.id.as_str()))
            }
            StageFailurePolicy::Fallback { stage: target } => *skip_until = Some(target.clone()),
        };
        let (revision_id, initialized_from) = match &stage.from {
            None => (base.clone(), None),
            Some(from) => match ran.get(from) {
                Some((attempt, converged, true)) => {
                    let request = project::TransferRequest {
                        mappings: stage.transfer.mappings.clone(),
                        only: stage.transfer.only.clone(),
                        unmatched: stage.transfer.unmatched,
                        allow_unconverged: !converged,
                    };
                    let revision = project::transfer_parameters(
                        store,
                        attempt,
                        &base,
                        &request,
                        Some(format!(
                            "fit-pipeline step {step_name}: stage {} starts from stage {from}",
                            stage.id
                        )),
                        &recorder,
                    )
                    .map_err(anyhow::Error::msg)?;
                    (revision.revision_id, Some(attempt.clone()))
                }
                _ => {
                    stages.push(not_run(format!(
                        "its source stage `{from}` produced no start under its continuation policy"
                    )));
                    fail(&mut stopped, &mut skip_until);
                    continue;
                }
            },
        };
        // A source's latent seed (issue #307) travels as a recorded request file of the stage's
        // step, its effects already renamed by the stage's mappings.
        let mut seed_file = None;
        let mut latent_seed_state = None;
        if let (Some(from), Some((attempt, _, _))) = (
            &stage.from,
            stage.from.as_ref().and_then(|from| ran.get(from)),
        ) {
            if let Some(mut seed) =
                project::latent_seed_of(store, attempt).map_err(anyhow::Error::msg)?
            {
                latent_seed_state = Some(
                    if stage.latent_seed == mantra_api::fit::pipeline::LatentSeedPolicy::Discard {
                        "discarded: the stage's latent_seed policy is discard".to_string()
                    } else if !mantra_api::fit::pipeline::starts_from_modes(stage.optimizer) {
                        format!(
                            "discarded: {} does not start its fit from conditional modes",
                            stage.optimizer.name()
                        )
                    } else {
                        for effect in &mut seed.effects {
                            if let Some(target) = stage.transfer.mappings.get(effect) {
                                *effect = target.clone();
                            }
                        }
                        let path = work.join(format!("latent-seed-{}.json", stage.id));
                        write_json_atomically(&path, &seed)?;
                        seed_file = Some(path);
                        format!("seeded from stage {from}")
                    },
                );
            }
        }
        let stage_file = work.join(format!("stage-{}.json", stage.id));
        write_json_atomically(&stage_file, &StageFitRequest::of(stage))?;
        let mut arguments = analysis.arguments.clone();
        // The default uncertainty is computed for the final stage alone. A first-order stage's own
        // comes with its result and is kept, as `fit-pipeline` keeps it, unless the analysis
        // itself declares --no-uncertainty (issue #475).
        if (index != last || !stage.optimizer.fits_marginal_objective())
            && stage.optimizer != mantra_api::fit::OptimizerKind::FullFisherRaoTrustRegion
            && !arguments.iter().any(|a| a == "--no-uncertainty")
        {
            arguments.push("--no-uncertainty".into());
        }
        let mut request_names = BTreeMap::new();
        let mut request_bytes = BTreeMap::new();
        request_names.insert(
            "stage_request".to_string(),
            "stage-request.json".to_string(),
        );
        request_bytes.insert("stage_request".to_string(), fs::read(&stage_file)?);
        if let Some(path) = &seed_file {
            request_names.insert("latent_seed".to_string(), "latent-seed.json".to_string());
            request_bytes.insert("latent_seed".to_string(), fs::read(path)?);
        }
        for (role, file) in &analysis.requests {
            if role == "request" {
                continue;
            }
            request_names.insert(role.clone(), file.clone());
            request_bytes.insert(role.clone(), fs::read(source.join(file))?);
        }
        let stage_analysis = StepAnalysis {
            schema_version: STEP_ANALYSIS_SCHEMA.into(),
            command: "fit".into(),
            arguments,
            requests: request_names,
        };
        stage_analysis.validate().map_err(anyhow::Error::msg)?;
        for (role, bytes) in &request_bytes {
            fs::write(work.join(&stage_analysis.requests[role]), bytes)?;
        }
        let runtime_policy = resolve_policy(&stage_analysis, &|role| {
            stage_analysis.requests.get(role).map(|f| work.join(f))
        })?;
        let revision = store.revision(&revision_id).map_err(anyhow::Error::msg)?;
        let dir = project::create_step(
            store,
            &NewStep {
                name: format!("{step_name}-{}", stage.id),
                revision: &revision,
                view: &view,
                analysis: stage_analysis,
                request_bytes,
                runtime_policy,
                external: None,
                parent: None,
                resolver: None,
            },
        )
        .map_err(anyhow::Error::msg)?;
        // The driver's own `children` ledger: cancelling the driver cancels the stage it runs.
        let ledger = jobs_dir_of_driver();
        let links = SubmitLinks {
            activity: None,
            ledger: ledger.as_deref(),
        };
        let attempt = match submit(ctx, &dir, None, jobs_root, true, None, &links)? {
            Submitted::Attempt(attempt) => attempt,
            _ => anyhow::bail!("stage {} did not record an attempt", stage.id),
        };
        let wrote = matches!(
            attempt.execution.state,
            jobs::JobState::Completed | jobs::JobState::Partial
        );
        let (converged, finite) = if wrote {
            project::fit_standing_of(store, &attempt.attempt_id).unwrap_or((false, false))
        } else {
            (false, false)
        };
        let seed =
            converged || (stage.continuation == ContinuationPolicy::AllowFiniteSeed && finite);
        ran.insert(
            stage.id.clone(),
            (attempt.attempt_id.clone(), converged, seed),
        );
        stages.push(ProjectPipelineStage {
            stage_id: stage.id.clone(),
            outcome: "ran".into(),
            revision_id: Some(revision_id),
            attempt_id: Some(attempt.attempt_id.clone()),
            initialized_from,
            state: Some(attempt.execution.state.word().to_string()),
            converged,
            seed_available: seed,
            reason: None,
            latent_seed: latent_seed_state,
        });
        if !seed {
            fail(&mut stopped, &mut skip_until);
        }
    }
    let _ = fs::remove_dir_all(&work);
    let authoritative_stage = stages
        .iter()
        .rev()
        .find(|s| s.outcome == "ran")
        .filter(|s| {
            s.converged
                && pipeline
                    .stages
                    .iter()
                    .find(|r| r.id == s.stage_id)
                    .is_some_and(|r| r.optimizer.fits_marginal_objective())
        })
        .map(|s| s.stage_id.clone());
    Ok(ProjectPipelineRun {
        schema_version: PROJECT_PIPELINE_RUN_SCHEMA.into(),
        step: source.display().to_string(),
        failed: authoritative_stage.is_none(),
        stages,
        authoritative_stage,
    })
}

fn read_json_value<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    serde_json::from_slice(&bytes).with_context(|| format!("parse {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_mantra_executable_is_found_by_variable_as_this_binary_or_on_path_else_named() {
        let dir = std::env::temp_dir().join(format!("mantra-locate-cli-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let on_path = dir.join("bin");
        fs::create_dir_all(&on_path).unwrap();
        let file = if cfg!(windows) {
            "mantra.exe"
        } else {
            "mantra"
        };
        let configured = dir.join("configured");
        fs::write(&configured, b"").unwrap();
        fs::write(on_path.join(file), b"").unwrap();
        let this = dir.join(file);
        let other = dir.join("not-mantra");
        let path_value = std::env::join_paths([dir.join("empty"), on_path.clone()]).unwrap();
        assert_eq!(
            locate_mantra_with(
                Some(configured.clone().into()),
                Some(this.clone()),
                Some(path_value.clone())
            )
            .unwrap(),
            configured
        );
        assert_eq!(
            locate_mantra_with(
                Some(dir.join("missing").into()),
                Some(this.clone()),
                Some(path_value.clone())
            )
            .unwrap(),
            this,
            "the running executable is taken by its name alone"
        );
        assert_eq!(
            locate_mantra_with(None, Some(other.clone()), Some(path_value)).unwrap(),
            on_path.join(file)
        );
        let error = locate_mantra_with(
            Some(dir.join("missing").into()),
            Some(other.clone()),
            Some(dir.join("empty").into()),
        )
        .unwrap_err()
        .to_string();
        for word in [
            "MANTRA_CLI=",
            "missing",
            "not-mantra",
            "PATH",
            "set MANTRA_CLI",
        ] {
            assert!(error.contains(word), "{error}");
        }
        assert!(locate_mantra_with(None, None, None)
            .unwrap_err()
            .to_string()
            .contains("not found ()"));
        // On Windows a MANTRA_CLI without an extension names the `.exe` beside it.
        if cfg!(windows) {
            let built = dir.join("built");
            fs::create_dir_all(&built).unwrap();
            fs::write(built.join("mantra.exe"), b"").unwrap();
            assert_eq!(
                locate_mantra_with(Some(built.join("mantra").into()), None, None).unwrap(),
                built.join("mantra.exe")
            );
        }
        // The `mantra` beside a running executable that is not `mantra` (the workspace).
        let installed = dir.join("installed");
        fs::create_dir_all(&installed).unwrap();
        fs::write(installed.join(file), b"").unwrap();
        assert_eq!(
            locate_mantra_with(None, Some(installed.join("mantra-ui")), None).unwrap(),
            installed.join(file)
        );
        let _ = fs::remove_dir_all(&dir);
    }
}

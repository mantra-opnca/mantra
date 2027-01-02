//! `mantra model` (issue #59): authoring a model package from the command line. Every editing
//! arm builds typed operations of `mantra-authoring`'s vocabulary, applies them to the file under
//! `Gate::Load` (the result must load against the grammar; whether it compiles is reported, never
//! a refusal, so a model can be built one step at a time), rewrites the file in place — or at
//! `--output`, or nowhere under `--dry-run` — and prints one JSON report with the operations, the
//! structural diff and the compile status. An expression is given as text (`CL * exp(ETA_CL)`)
//! and parsed against the model's declarations; the package stores the typed graph, never the
//! text. `docs/model-authoring.md` is the surface.
//!
//! Issue #336 added, on the same operations: the draft's `status` in every report and the
//! `--require compiles` exit contract, `explain`, the macros (`add-structural`, `--sd`,
//! `--correlation`, `--new-residual`), batches with `--preview` and `--expect-digest`, and the
//! intent `review`.

use super::{Ctx, Exit};
use anyhow::{anyhow, bail, Context, Result};
use clap::{Args, Subcommand};
use mantra_api::authoring::{
    self, explain, expression_text, grammar_text, macros, macros::MacroRecord, model_map, render,
    templates, DoseSlot, DraftStatus, Gate, IdClass, ModelDiff, TransformOperation,
};
use mantra_api::bundle;
use mantra_api::jobs::write_file_atomically;
use mantra_api::model::{
    DoseValueSource, Endpoint, ModelPackage, ParameterDomain, ParameterRole, StructuralComponent,
    MODEL_PACKAGE_SCHEMA,
};
use serde::Serialize;
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};

/// The package an editing arm reads and where it writes.
#[derive(Debug, Args)]
pub struct Target {
    /// The model package to edit; rewritten in place unless `--output` names another path.
    pub model: PathBuf,
    /// Write the edited package here and leave MODEL as it is.
    #[arg(long, alias = "out")]
    pub output: Option<PathBuf>,
    /// Print the report and write nothing.
    #[arg(long)]
    pub dry_run: bool,
    /// Refuse the edit, write nothing and exit 1 unless its result meets this (issue #336):
    /// `compiles` requires the result to compile. Without it an edit that applies exits 0
    /// whether or not the result compiles, and the report's `status.ready` says which.
    #[arg(long, value_parser = ["compiles"])]
    pub require: Option<String>,
    /// Also print the draft's status for a person on stderr: what is missing and what to run
    /// next. stdout is the report alone either way.
    #[arg(long)]
    pub summary: bool,
    /// Append the edit's operations to this batch file and leave the model as it is (issue
    /// #336): the edit is checked against the model with the file's operations applied, so a
    /// batch is built one leaf at a time and committed whole with `apply --op @FILE`.
    #[arg(long, value_name = "FILE", conflicts_with_all = ["output", "dry_run"])]
    pub to_batch: Option<PathBuf>,
    /// Write nothing and add to the report what each operation did to the draft's status,
    /// the model's listing before and after, and the digest of the bytes a commit would write.
    #[arg(long)]
    pub preview: bool,
    /// Refuse the edit unless the bytes it would write have this digest (a preview's
    /// `result_digest`): what is committed is what was previewed.
    #[arg(long, value_name = "SHA256")]
    pub expect_digest: Option<String>,
}

impl Target {
    /// The operations the batch file holds so far.
    fn batched(&self) -> Result<Vec<TransformOperation>> {
        match &self.to_batch {
            Some(path) if path.exists() => parse_operations(&[format!("@{}", path.display())]),
            _ => Ok(Vec::new()),
        }
    }

    /// The package an edit of this target starts from: the model, with the batch file's
    /// operations applied where the edit goes to a batch.
    fn source(&self) -> Result<Vec<u8>> {
        let bytes = read(&self.model)?;
        let batched = self.batched()?;
        if batched.is_empty() {
            return Ok(bytes);
        }
        Ok(authoring::apply_operations(&bytes, &batched, Gate::Load)
            .map_err(|e| {
                anyhow!(
                    "the batch `{}` no longer applies to {}: {e}",
                    self.to_batch.as_deref().unwrap_or(Path::new("")).display(),
                    self.model.display()
                )
            })?
            .bytes)
    }

    /// Whether the edit is refused unless its result compiles.
    fn requires_compiling(&self) -> bool {
        self.require.as_deref() == Some("compiles")
    }
}

const ID_CLASSES: [&str; 10] = [
    "parameter",
    "random_effect",
    "individual",
    "block",
    "state",
    "component",
    "endpoint",
    "covariate",
    "output",
    "model",
];

/// An occasion rule as flags (issue #396), each in the grammar's own words; `mantra model
/// set-level`, `add-occasion-effect` and `add-iov-lumped` read it, and `show` prints a level in this form.
#[derive(Debug, Args)]
pub struct RuleFlags {
    /// What opens an occasion: `dose`, `dose:every_nth=N`, `dose:administration_change`,
    /// `dose:tag_change=TAG`, `series_occurrence:SERIES` or `series_change:SERIES`.
    #[arg(long)]
    pub trigger: Option<String>,
    /// Whether occasions share a draw: `independent`, `pooled_by_key:series_value=SERIES`,
    /// `pooled_by_key:dose_tag=TAG` or `pooled_by_key:administration`.
    #[arg(long)]
    pub sharing: Option<String>,
    /// Records before a subject's first boundary: `reject`, `own_occasion` or `join_first`.
    #[arg(long)]
    pub before_first_boundary: Option<String>,
    /// A consumed record in a declared missing state: `reject` or `as_level`. Given only where
    /// the trigger or key reads a series or tag that admits one.
    #[arg(long)]
    pub missing_value: Option<String>,
}

impl RuleFlags {
    fn parse(&self) -> Result<mantra_api::model::OccasionRule> {
        authoring::spec_text::parse_rule(
            self.trigger.as_deref(),
            self.sharing.as_deref(),
            self.before_first_boundary.as_deref(),
            self.missing_value.as_deref(),
        )
        .map_err(|e| anyhow!("{e}"))
    }

    fn spec(&self, level: String, process: Option<String>) -> authoring::spec_text::LevelSpec {
        authoring::spec_text::LevelSpec {
            level,
            trigger: self.trigger.clone(),
            sharing: self.sharing.clone(),
            before_first_boundary: self.before_first_boundary.clone(),
            missing_value: self.missing_value.clone(),
            process,
        }
    }
}

const DOSE_SLOTS: [&str; 5] = ["amount", "rate", "duration", "lag", "bioavailability"];

/// The arms of `mantra model`. An editing arm prints the edit's report; `show` prints the model
/// as text (or JSON with `--format json`); `check`, `kinds` and `templates` print a report.
// Parsed once per invocation: the size of its largest arm (`add-trajectory`) costs nothing.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Subcommand)]
pub enum ModelCommand {
    /// Writes a new model package at MODEL: a complete `--template`, or an empty model to build
    /// up (it compiles once it has a component and an endpoint).
    New {
        model: PathBuf,
        /// The scientific model's id; the file's stem when absent.
        #[arg(long)]
        id: Option<String>,
        /// A starting point from `mantra model templates`.
        #[arg(long)]
        template: Option<String>,
        /// Overwrite an existing file.
        #[arg(long)]
        force: bool,
    },
    /// Prints the model: parameters, random-effect blocks, individual parameters with their
    /// expressions as text, the component, the endpoints, and whether it compiles.
    Show {
        model: PathBuf,
        /// `tables` (with `--view map`) prints the map as flat tables of rows, one per node,
        /// relation, omission, detail, read and annotation (`mantra.model-map-tables/v1alpha2`).
        #[arg(long, default_value = "text", value_parser = ["text", "json", "tables"])]
        format: String,
        /// `listing` prints the model's declarations; `map` prints the compiled model's topology
        /// as a matrix (row source -> column target) with a relation ledger (`docs/model-map.md`).
        #[arg(long, default_value = "listing", value_parser = ["listing", "map"])]
        view: String,
        /// The map's profile: `structural`, or `dependency`, which adds the population parameters,
        /// random effects and covariates each node and relation reads as a second matrix.
        #[arg(long, default_value = "structural", value_parser = ["structural", "dependency"])]
        profile: String,
        /// The characters a text map may use; `ascii` is 7-bit.
        #[arg(long, default_value = "ascii", value_parser = ["ascii", "unicode"])]
        charset: String,
        /// The width a text map's matrix must fit in; a wider one is printed in tiles of whole
        /// columns in matrix order, or, where not even one column fits, as a coordinate list of
        /// the same relations.
        #[arg(long, default_value_t = 100)]
        width: usize,
    },
    /// Compiles the model and reports the outcome; fails when it does not compile.
    Check { model: PathBuf },
    /// Reports what a model under construction still lacks (issue #336): whether it loads,
    /// whether it compiles, every missing declaration with a command that adds it. Exits 0
    /// either way; `check` is the gate.
    Status {
        model: PathBuf,
        #[arg(long, default_value = "json", value_parser = ["json", "text"])]
        format: String,
    },
    /// Says what a construction of the grammar takes (issue #336): a component kind, a
    /// likelihood kind, an expression node or a typed operation, with each field's type, its
    /// finite alternatives, the declaration a slot names, a residual parameter's scale, the
    /// commands that write it and a minimal example that compiles. Without KIND, the kinds.
    Explain {
        #[arg(value_parser = ["component", "likelihood", "expression", "operation"])]
        topic: String,
        kind: Option<String>,
        #[arg(long, default_value = "json", value_parser = ["json", "text"])]
        format: String,
    },
    /// Reviews what a model means before it is fit (issue #336): how each random effect enters,
    /// every variance with its standard deviation and every covariance with its correlation,
    /// each slot, route and dose quantity, each residual parameter with the scale its likelihood
    /// reads it on, and every covariate the model reads. Without `--events` a covariate
    /// `requires_binding`; with them the events' declarations, the covariate check and the unit
    /// boundary are read, and `--evaluate` adds the model's predictions on those records at
    /// zero random effects, counted by record state. An audit aid, not a proof.
    Review {
        model: PathBuf,
        /// A canonical event document to read the model's data against.
        #[arg(long)]
        events: Option<PathBuf>,
        /// With `--events`: evaluate the model on them (random effects at zero, no residual).
        #[arg(long, requires = "events")]
        evaluate: bool,
        /// Exit 1 unless the review meets this (repeatable): `interpreted`, every declared
        /// field restated by a section and every reference classified; `evaluated`, the
        /// `--evaluate` preview ran. The report is written either way.
        #[arg(long = "require", value_parser = ["interpreted", "evaluated"])]
        require: Vec<String>,
        #[arg(long, default_value = "json", value_parser = ["json", "text"])]
        format: String,
    },
    /// Lists what a fit of the model would step: each coordinate by the parameter or random effect
    /// it moves, its scale, its start on both scales and its unit, and the parameters it would
    /// not estimate with why. With a trust region's box or a search request, also the limits that
    /// request resolves to, in the model's units and on the coordinate's scale, and whether the
    /// start is inside them. Evaluates nothing; a request a fit would refuse is refused here in
    /// the same words.
    Coordinates {
        model: PathBuf,
        /// The held-parameter request the fit would take.
        #[arg(long)]
        held_request: Option<PathBuf>,
        /// The box `mantra fit --trust-region-bounds` would take.
        #[arg(long, conflicts_with = "search_request")]
        trust_region_bounds: Option<PathBuf>,
        /// The population search `mantra fit --search-request` would run.
        #[arg(long)]
        search_request: Option<PathBuf>,
        #[arg(long, default_value = "json", value_parser = ["json", "text"])]
        format: String,
    },
    /// Lists the structural component kinds with the fields each requires and may take.
    Kinds,
    /// Lists the templates `new --template` starts from.
    Templates,
    /// Expands a model source (`mantra.model-source/v1alpha1`: a base package and calls of Lua
    /// modules, each file named with its SHA-256) into an ordinary model package (issue #19,
    /// `docs/model-macros.md`). A module returns the typed operations `apply` takes, so it can
    /// write nothing the grammar lacks; the package holds no script, and its semantic hash is
    /// that of the same model written by hand. Prints the expansion report: every call's
    /// arguments, operations and the declarations it added, changed and removed. Refused, with
    /// nothing written: a changed file, a call that touches a declaration it does not list, an
    /// id outside its namespace, a script past its limits, and a result that does not compile.
    Expand {
        /// The model source; the files it names are beside it.
        source: PathBuf,
        /// Where the expanded package is written.
        #[arg(long)]
        output: PathBuf,
        /// Also write the report (`mantra.model-expansion/v1alpha1`) here.
        #[arg(long)]
        report: Option<PathBuf>,
    },
    /// Applies typed operations (`mantra project transform`'s vocabulary), each `--op` a JSON
    /// object, a JSON list of them, or `@FILE` holding either.
    Apply {
        #[command(flatten)]
        target: Target,
        #[arg(long = "op", required = true)]
        operations: Vec<String>,
    },
    /// Applies an RFC 6902 patch, JSON or `@FILE`, recorded as such.
    Patch {
        #[command(flatten)]
        target: Target,
        #[arg(long)]
        patch: String,
    },
    /// Declares a population parameter.
    AddParameter {
        #[command(flatten)]
        target: Target,
        id: String,
        /// The value; a negative one is read as a number (`-0.7`), never a flag.
        #[arg(allow_hyphen_values = true)]
        value: f64,
        /// The unit symbol (`L/h`; `1` for a dimensionless parameter).
        #[arg(long)]
        unit: String,
        /// `positive`, `real`, `nonnegative`, `bounded:L,U`, `greater-than:L` or `less-than:U`.
        #[arg(long, default_value = "positive")]
        domain: String,
        #[arg(long, default_value = "structural", value_parser = ["structural", "residual"])]
        role: String,
    },
    /// Changes a population parameter's value, unit or domain.
    SetParameter {
        #[command(flatten)]
        target: Target,
        id: String,
        #[arg(long, allow_hyphen_values = true)]
        value: Option<f64>,
        #[arg(long)]
        unit: Option<String>,
        #[arg(long)]
        domain: Option<String>,
    },
    /// Declares a parameter relation (issue #98): each `--dependent` determined by the `--source`
    /// in its position through KIND (`same`, `factor`, `lt`, `le`, `gt`, `ge`). Every kind but
    /// `same` declares its `--auxiliary` (the factor or the gap) with the value the stored
    /// dependents and sources give; `--form` (`ratio`, `difference`, `variance`, `sd`) where the
    /// domain admits two; `--block` for a relation between a block's effects.
    Relate {
        #[command(flatten)]
        target: Target,
        id: String,
        #[arg(value_parser = ["same", "factor", "lt", "le", "gt", "ge"])]
        kind: String,
        #[arg(long = "dependent", required = true)]
        dependent: Vec<String>,
        #[arg(long = "source", required = true)]
        source: Vec<String>,
        #[arg(long)]
        auxiliary: Option<String>,
        #[arg(long, value_parser = ["ratio", "difference", "variance", "sd"])]
        form: Option<String>,
        #[arg(long)]
        block: Option<String>,
    },
    /// Removes a parameter relation (issue #98); its dependents keep their values, and its
    /// auxiliary goes with it unless the model reads it elsewhere.
    RemoveRelation {
        #[command(flatten)]
        target: Target,
        id: String,
    },
    /// Introduces a population mixture (issue #176): `--class` in order, its weights (`--weights`,
    /// fitted unless `--fixed-weights`), and each `--split PARAM=v1,v2,...` parameter split into
    /// `<PARAM>_<class>` with one value per class, every read of it a `mixture_select` over the
    /// classes.
    AddMixture {
        #[command(flatten)]
        target: Target,
        id: String,
        #[arg(long = "class", required = true)]
        classes: Vec<String>,
        /// One weight per class, comma separated; summing to one.
        #[arg(long, value_delimiter = ',', required = true)]
        weights: Vec<f64>,
        /// The weights are fixed, not fitted.
        #[arg(long)]
        fixed_weights: bool,
        /// A parameter and its value in each class, in class order. `CL=CL_SLOW:2,CL_FAST:6` also
        /// names the class parameters, which are `<PARAM>_<CLASS>` otherwise.
        #[arg(
            long = "split",
            required = true,
            value_name = "PARAM=[ID:]V1,[ID:]V2,..."
        )]
        split: Vec<String>,
    },
    /// Declares a feed-forward network (issue #56, `docs/neural-networks.md`): its `--input`s in
    /// order, its `--hidden` layers in order, then an identity output layer of one unit per
    /// `--network-output`; every weight and bias a new dimensionless real parameter
    /// `<ID>_L<l>_W<j>_<k>`/`<ID>_L<l>_B<j>`, drawn by `--init` from `--seed` and recorded with the
    /// draw's digest. Read an output with `network(ID, [inputs...], OUTPUT)`.
    AddNetwork {
        #[command(flatten)]
        target: Target,
        id: String,
        /// `NAME:UNIT:CENTER:SCALE`: the network reads `(value - CENTER) / SCALE`.
        #[arg(long = "input", required = true, value_name = "NAME:UNIT:CENTER:SCALE")]
        inputs: Vec<String>,
        /// `WIDTH:ACTIVATION`, one per hidden layer (`identity`, `tanh`, `softplus`, `expit`).
        #[arg(long = "hidden", value_name = "WIDTH:ACTIVATION")]
        hidden: Vec<String>,
        /// `NAME:UNIT:TRANSFORM[:OFFSET:SCALE]` (`identity` or `positive`; offset 0, scale 1).
        #[arg(
            long = "network-output",
            required = true,
            value_name = "NAME:UNIT:TRANSFORM[:OFFSET:SCALE]"
        )]
        outputs: Vec<String>,
        /// Layers without bias.
        #[arg(long)]
        no_bias: bool,
        #[arg(long, default_value = "glorot_uniform", value_parser = ["glorot_uniform", "glorot_normal"])]
        init: String,
        #[arg(long)]
        seed: u64,
        /// A factor on the output layer's draws (issue #103): a small gain starts the network as
        /// a small correction to the model around it; recorded with the recipe.
        #[arg(long, value_name = "GAIN")]
        init_output_gain: Option<f64>,
    },
    /// Inserts or replaces one network whose slots are stated, together with every expression that
    /// calls it, from a `mantra.network-edit/v1alpha1` made against one named package (issue #447,
    /// `docs/neural-networks.md`). Every slot is a constant or an existing parameter, so a network
    /// of constants adds nothing to estimate. Refused by name, with nothing written: a base that
    /// is not this package, a weight matrix the edit's checks do not confirm, a parameter shared
    /// or a value read that the edit does not state, a call it does not name, and a result that
    /// does not compile.
    ApplyNetwork {
        #[command(flatten)]
        target: Target,
        /// The `mantra.network-edit/v1alpha1`.
        #[arg(long, value_name = "FILE")]
        request: PathBuf,
    },
    /// Removes the population mixture, keeping one class's branch of every read (issue #176).
    RemoveMixture {
        #[command(flatten)]
        target: Target,
        #[arg(long)]
        keep: String,
    },
    /// Removes a population parameter; a reference left behind shows in the compile status.
    RemoveParameter {
        #[command(flatten)]
        target: Target,
        id: String,
    },
    /// Adds a random effect to a block (created when absent) with a variance; the block's
    /// covariance grows by a zero row and column.
    AddEffect {
        #[command(flatten)]
        target: Target,
        effect: String,
        #[arg(long)]
        block: String,
        /// The effect's variance. Exactly one of `--variance` and `--sd` is given.
        #[arg(long)]
        variance: Option<f64>,
        /// The effect's standard deviation (issue #336): squared into the variance the package
        /// stores, both reported.
        #[arg(long)]
        sd: Option<f64>,
    },
    /// Removes a random effect and its row and column; an emptied block goes with it.
    RemoveEffect {
        #[command(flatten)]
        target: Target,
        effect: String,
    },
    /// Sets a covariance cell, both triangles, of the block holding both effects.
    SetCovariance {
        #[command(flatten)]
        target: Target,
        row: String,
        column: String,
        /// The covariance (a negative one is read as a number). Exactly one of VALUE and
        /// `--correlation` is given.
        #[arg(allow_hyphen_values = true)]
        value: Option<f64>,
        /// The cell as a correlation (issue #336): written as the covariance it is at the
        /// variances the model stores now (the correlation times the square root of their
        /// product), all three reported.
        #[arg(long, allow_hyphen_values = true)]
        correlation: Option<f64>,
    },
    /// Declares a structural population parameter with its individual parameter and, unless
    /// `--mapping none`, its random effect (issue #336): one edit that expands to
    /// `add-parameter`, `add-effect` and `add-individual`, reported as those operations. How the
    /// effect enters and whether its spread is a variance or a standard deviation are stated,
    /// never assumed.
    AddStructural {
        #[command(flatten)]
        target: Target,
        id: String,
        /// The value; a negative one (a `real` domain) is read as a number, never a flag.
        #[arg(allow_hyphen_values = true)]
        value: f64,
        #[arg(long)]
        unit: String,
        #[arg(long, default_value = "positive")]
        domain: String,
        /// The individual parameter's id.
        #[arg(long)]
        individual: String,
        /// `none` (`P_i = P`), `exponential` (`P * exp(eta)`), `additive` (`P + eta`) or
        /// `proportional` (`P * (1 + eta)`).
        #[arg(long, value_parser = ["none", "exponential", "additive", "proportional"])]
        mapping: String,
        #[arg(long)]
        effect: Option<String>,
        #[arg(long)]
        block: Option<String>,
        #[arg(long)]
        variance: Option<f64>,
        #[arg(long)]
        sd: Option<f64>,
    },
    /// Replaces an endpoint's residual error with one of the built-in normal kinds (issue
    /// #336), naming its parameters by `--residual FIELD=ID` or declaring them by
    /// `--new-residual FIELD=ID=VALUE:UNIT[:DOMAIN]`; a parameter no likelihood reads afterwards
    /// is removed.
    SetResidualError {
        #[command(flatten)]
        target: Target,
        endpoint: String,
        #[arg(long)]
        likelihood: Option<String>,
        #[arg(long = "residual", value_name = "FIELD=ID")]
        residuals: Vec<String>,
        #[arg(long = "new-residual", value_name = "FIELD=ID=VALUE:UNIT[:DOMAIN]")]
        new_residuals: Vec<String>,
        #[arg(long)]
        likelihood_json: Option<String>,
    },
    /// Adds a covariate effect to an individual parameter (issue #336; the operation
    /// `add_covariate_effect`): `power` `(c / reference)^theta`, `linear`
    /// `1 + theta (c - reference)` or `exponential` `exp(theta (c - reference))`.
    AddCovariateEffect {
        #[command(flatten)]
        target: Target,
        individual: String,
        covariate: String,
        #[arg(long, value_parser = ["power", "linear", "exponential"])]
        form: String,
        #[arg(long, allow_hyphen_values = true)]
        reference: f64,
        #[arg(long, value_name = "ID=VALUE:UNIT[:DOMAIN]")]
        coefficient: String,
    },
    /// Adds a covariate term to an individual parameter (issue #336; the operation
    /// `add_covariate_term`): functions of the covariate on a chart, each with a coefficient,
    /// entering as `--entry` says.
    AddCovariateTerm {
        #[command(flatten)]
        target: Target,
        individual: String,
        covariate: String,
        #[arg(long, value_parser = ["linear", "fractional_polynomial", "restricted_cubic_spline", "treatment_contrasts"])]
        term: String,
        /// How the term enters: `multiplicative`, `additive`, or `chart` (a
        /// `bounded_variability` parameter). Never assumed.
        #[arg(long, value_parser = ["multiplicative", "additive", "chart"])]
        entry: String,
        /// `identity`, `log` or `logit:LOWER,UPPER` (linear and spline terms).
        #[arg(long)]
        chart: Option<String>,
        #[arg(long, allow_hyphen_values = true)]
        reference: Option<f64>,
        /// A fractional polynomial's powers.
        #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
        powers: Vec<f64>,
        /// A spline's knots, in chart coordinates.
        #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
        knots: Vec<f64>,
        /// A categorical covariate's levels.
        #[arg(long, value_delimiter = ',')]
        levels: Vec<String>,
        #[arg(long)]
        reference_level: Option<String>,
        /// One per coefficient the term carries, in order.
        #[arg(long = "coefficient", value_name = "ID=VALUE:UNIT[:DOMAIN]")]
        coefficients: Vec<String>,
    },
    /// Declares an individual parameter from an expression written as text.
    AddIndividual {
        #[command(flatten)]
        target: Target,
        id: String,
        #[arg(long)]
        unit: String,
        /// `CL * (WT / 70) ^ 0.75 * exp(ETA_CL)`: names are the model's declarations.
        #[arg(long)]
        expression: String,
    },
    /// Replaces an individual parameter's expression.
    SetExpression {
        #[command(flatten)]
        target: Target,
        id: String,
        #[arg(long)]
        expression: String,
    },
    /// Removes an individual parameter.
    RemoveIndividual {
        #[command(flatten)]
        target: Target,
        id: String,
    },
    /// Sets the model's single structural component of KIND (see `kinds`): its fields by
    /// `--set KEY=VALUE` (a word, a number, or JSON), a `generic_ode`'s states by `--state` and
    /// their derivatives by `--derivative STATE=TEXT`, its dosing by `--dosing`, or the whole
    /// component by `--json`. `--scaffold` declares a slot's population parameter and, in the same
    /// edit, the individual parameter equal to it: `INDIVIDUAL`, or `ID_i` where none is named.
    AddComponent {
        #[command(flatten)]
        target: Target,
        kind: String,
        id: String,
        #[arg(long = "set", value_name = "KEY=VALUE")]
        settings: Vec<String>,
        #[arg(long = "state", value_name = "STATE")]
        states: Vec<String>,
        #[arg(long = "derivative", value_name = "STATE=TEXT")]
        derivatives: Vec<String>,
        /// `direct`, `direct:STATE` (a `generic_ode`), `direct:route=iv_bolus` (a mammillary
        /// component), or `MODE:KEY=VALUE,...` in general.
        #[arg(long)]
        dosing: Option<String>,
        /// The component as JSON or `@FILE`; `--set` and the others apply on top of it.
        #[arg(long)]
        json: Option<String>,
        #[arg(long = "scaffold", value_name = "ID[,INDIVIDUAL]=VALUE:UNIT[:DOMAIN]")]
        scaffold: Vec<String>,
    },
    /// Adds an endpoint: its component, prediction (`central_concentration`, `compartment=ID`
    /// or `output=ID`) and likelihood (a kind with `--residual KEY=ID` per residual parameter,
    /// or `--likelihood-json` for any kind).
    AddEndpoint {
        #[command(flatten)]
        target: Target,
        id: String,
        #[arg(long)]
        component: String,
        #[arg(long)]
        prediction: String,
        /// The likelihood's kind (`additive_normal`, `proportional_normal`, ...; see `mantra model
        /// explain likelihood`), its residual parameters named by `--residual` or declared by
        /// `--new-residual`. Exactly one of `--likelihood` and `--likelihood-json` is given.
        #[arg(long)]
        likelihood: Option<String>,
        /// A residual parameter of `--likelihood`'s kind: its field and the population parameter
        /// it names (`sigma_prop=SIGMA_PROP`).
        #[arg(long = "residual", value_name = "KEY=ID")]
        residuals: Vec<String>,
        /// Declares a residual parameter and names it in the likelihood in the same edit
        /// (issue #336).
        #[arg(long = "new-residual", value_name = "FIELD=ID=VALUE:UNIT[:DOMAIN]")]
        new_residuals: Vec<String>,
        /// The likelihood as JSON or `@FILE`, for any kind the grammar has, an expression field
        /// as the grammar's typed graph.
        #[arg(long)]
        likelihood_json: Option<String>,
        /// The endpoint's unit symbol, checked against its prediction's; without one the
        /// endpoint's unit is reported unverified.
        #[arg(long)]
        unit: Option<String>,
    },
    /// Declares an output port of the model's interface (issue #396): a named quantity written as
    /// text over the model's states, parameters, effects and covariates. An endpoint observes it
    /// with `--prediction output=ID`, and a composition may link it. A closed-form component's
    /// states are read by the names of the `generic_ode` it solves (`central`, `depot`,
    /// `peripheral_1`, ...), which it then compiles as.
    AddOutput {
        #[command(flatten)]
        target: Target,
        id: String,
        /// `central / V_i`: names are the model's declarations.
        #[arg(long)]
        expression: String,
        /// The output's unit symbol; without one the output's unit is reported unverified.
        #[arg(long)]
        unit: Option<String>,
    },
    /// Removes an output port; one an endpoint observes is refused, naming the endpoint.
    RemoveOutput {
        #[command(flatten)]
        target: Target,
        id: String,
    },
    /// Declares an input port of the model's interface (issue #396): the covariate COVARIATE in
    /// UNIT, named as a place a composition may connect a signal. Standalone the model reads the
    /// covariate from the data as it would without the port.
    AddInput {
        #[command(flatten)]
        target: Target,
        id: String,
        #[arg(long)]
        covariate: String,
        #[arg(long)]
        unit: String,
    },
    /// Removes an input port.
    RemoveInput {
        #[command(flatten)]
        target: Target,
        id: String,
    },
    /// Declares a hidden chain several endpoints share (issues #386, #396), written in the
    /// grammar's shape: `{id = copd, states = [remission, exacerbation], initial = [{state =
    /// remission}, {state = exacerbation, logit = PI_E}], transitions = [...], correlations =
    /// [...]}`. Each member endpoint names it with `--likelihood 'hidden_markov_member(chain = ID,
    /// emissions = [...])'`.
    AddHiddenChain {
        #[command(flatten)]
        target: Target,
        /// The chain as text, or `@FILE`.
        #[arg(long)]
        chain: String,
    },
    /// Removes a hidden chain no endpoint is a member of.
    RemoveHiddenChain {
        #[command(flatten)]
        target: Target,
        id: String,
    },
    /// Declares a reaction of the model's `generic_ode` component (issue #329), written in the
    /// grammar's shape: `{id = binding, stoichiometry = {L = -1, R = -1, C = 1}, rate =
    /// mass_action(forward = KON, reverse = KOFF), basis = concentration(volume = V)}`. Each state
    /// it changes has its term added to its derivative, unless `--declare-only`; the compiler
    /// proves the derivatives equal `N v` either way.
    AddReaction {
        #[command(flatten)]
        target: Target,
        /// The reaction as text, or `@FILE`.
        #[arg(long)]
        reaction: String,
        /// Declare the reaction without changing the derivatives.
        #[arg(long)]
        declare_only: bool,
    },
    /// Removes a declared reaction; the derivatives of the states it changed are rewritten as
    /// `N v` of the reactions that remain, unless `--declare-only`.
    RemoveReaction {
        #[command(flatten)]
        target: Target,
        id: String,
        /// Remove the declaration without changing the derivatives.
        #[arg(long)]
        declare_only: bool,
    },
    /// Rewrites every derivative of the `generic_ode` component as `N v` of its declared
    /// reactions (issue #329).
    DeriveDerivatives {
        #[command(flatten)]
        target: Target,
    },
    /// Declares a state assignment of the model's `generic_ode` component (issue #329), written
    /// in the grammar's shape: `{id = wash, values = {L = literal(value = 0)}}`. A `reset` event
    /// naming it (`{"kind": "reset", "assignment": "wash"}`) sets those states to its values.
    AddAssignment {
        #[command(flatten)]
        target: Target,
        /// The assignment as text, or `@FILE`.
        #[arg(long)]
        assignment: String,
    },
    /// Removes a declared state assignment.
    RemoveAssignment {
        #[command(flatten)]
        target: Target,
        id: String,
    },
    /// Declares a model-event rule (issues #194, #396) after those declared, written in the
    /// grammar's shape: `{id = rescue, trigger = threshold(expression = A / V_i, direction =
    /// falling, threshold = 10), events = [{action = dose(administration = iv, amount = 500),
    /// delay = 1, unit = {symbol = h}}]}`.
    AddModelEvent {
        #[command(flatten)]
        target: Target,
        /// The rule as text, or `@FILE`.
        #[arg(long)]
        rule: String,
    },
    /// Removes a model-event rule; one another rule is triggered by is refused.
    RemoveModelEvent {
        #[command(flatten)]
        target: Target,
        id: String,
    },
    /// Declares a model-event register (issues #326, #396): a number the rules remember,
    /// `--initial` at the state start.
    AddModelEventRegister {
        #[command(flatten)]
        target: Target,
        id: String,
        #[arg(long, allow_hyphen_values = true)]
        initial: f64,
    },
    /// Removes a model-event register.
    RemoveModelEventRegister {
        #[command(flatten)]
        target: Target,
        id: String,
    },
    /// Declares a subject-level block's covariance block-diagonal in the groups `--group`
    /// gives, which partition its effects, or with `--dense` removes the structure (issue #396).
    /// Every covariance between two groups must already be exactly zero; a nonzero one is refused
    /// by its cell, never set to zero.
    SetBlockStructure {
        #[command(flatten)]
        target: Target,
        block: String,
        /// One group of effects, `E1,E2,...`; given once per group.
        #[arg(
            long = "group",
            value_name = "E1,E2,...",
            required_unless_present = "dense",
            conflicts_with = "dense"
        )]
        groups: Vec<String>,
        /// Every cell of the block estimated: no structure.
        #[arg(long)]
        dense: bool,
    },
    /// Declares how a covariate is imputed between its series values (issue #396):
    /// `step_forward`, `step_backward`, `smooth` (linear), `smooth:linear` or `smooth:log`.
    SetImputation {
        #[command(flatten)]
        target: Target,
        covariate: String,
        imputation: String,
    },
    /// Sets the level a random-effect block is drawn at (issue #396): `subject`,
    /// `group:COVARIATE[:PARENT]`, `occasion` or `period` (each with its rule's flags), or
    /// `inferred_occasion` (with `--process`). A model has one occasion-level block.
    SetLevel {
        #[command(flatten)]
        target: Target,
        block: String,
        level: String,
        #[command(flatten)]
        rule: RuleFlags,
        /// An inferred occasion's process as JSON or `@FILE` (`docs/segmented-iov.md` section 2).
        #[arg(long)]
        process: Option<String>,
    },
    /// Adds an occasion-level random effect EFFECT with `--variance` to `--block` (issue #52),
    /// declared under the rule's flags if the model has no occasion block, and multiplies the
    /// individual parameter INDIVIDUAL by `exp(EFFECT)`. An existing occasion block keeps its
    /// rule, which the flags must state.
    AddOccasionEffect {
        #[command(flatten)]
        target: Target,
        effect: String,
        individual: String,
        #[arg(long)]
        block: String,
        #[arg(long)]
        variance: f64,
        #[command(flatten)]
        rule: RuleFlags,
    },
    /// Adds lumped inter-occasion variability (issue #183) to the individual parameter INDIVIDUAL:
    /// one subject-level effect per occasion, named by `--effects`, in the
    /// subject-level `--block`, all with the one `--variance` and none covarying with any other
    /// effect. Each record reads its own occasion's effect alone. Use it where the occasions are few
    /// and known; `add-occasion-effect` has no such limit.
    AddIovLumped {
        #[command(flatten)]
        target: Target,
        id: String,
        individual: String,
        #[arg(long)]
        block: String,
        #[arg(long)]
        variance: f64,
        /// The most occasions any subject has; a subject with more is refused when data are bound.
        #[arg(long)]
        max_groups: usize,
        /// The effects' ids, one per occasion in order, comma separated; `ID_OCC1` to `ID_OCC<N>`
        /// where left out.
        #[arg(long, value_delimiter = ',')]
        effects: Option<Vec<String>>,
        #[command(flatten)]
        rule: RuleFlags,
    },
    /// Removes an endpoint; a residual parameter no likelihood reads afterwards goes with it.
    RemoveEndpoint {
        #[command(flatten)]
        target: Target,
        id: String,
    },
    /// Sets a dose-value slot's source: `event`, `individual:ID` or `literal:X`.
    SetDoseValue {
        #[command(flatten)]
        target: Target,
        #[arg(value_parser = DOSE_SLOTS)]
        slot: String,
        #[arg(long)]
        source: String,
    },
    /// Adds a FREM curve trajectory (issue #216): COVARIATE, measured with error over time, is
    /// described by the individual parameter CURVE, an explicit `--form` in `--clock`. Each
    /// `--parameter` is one slot of the form, in order (linear: intercept, slope; exponential:
    /// initial, asymptote, rate; logistic: lower, upper, rate, midpoint; emax: initial, emax, t50,
    /// hill; rcs: intercept, slope, one per interior knot). The command also writes the random
    /// effects, an output port that is exactly the curve, the measurement endpoint with its
    /// `--error`, and the `frem.trajectories` entry. `--structural` names the response's
    /// coefficients on the curve; `--replace-covariate-reads` turns every read of COVARIATE as
    /// data into a read of the curve.
    AddTrajectory {
        #[command(flatten)]
        target: Target,
        covariate: String,
        curve: String,
        /// The curve's unit: the measured covariate's.
        #[arg(long)]
        unit: String,
        #[arg(long, value_parser = ["linear", "exponential", "logistic", "emax", "rcs"])]
        form: String,
        /// The spline's knots in the clock's unit, `K1,K2,K3,...` (`--form rcs`).
        #[arg(long)]
        knots: Option<String>,
        /// The clock as text: `time(h)`, or an anchored clock such as
        /// `time_since(state_start, select=first, side=after, unit=h)`.
        #[arg(long)]
        clock: String,
        #[arg(
            long = "parameter",
            value_name = "ID=VALUE:UNIT[:DOMAIN]",
            required = true
        )]
        parameters: Vec<String>,
        /// A random effect on one of the trajectory's parameters; multiplicative by default.
        #[arg(
            long = "random-effect",
            value_name = "PARAMETER=EFFECT:VARIANCE[:multiplicative|additive]"
        )]
        random_effects: Vec<String>,
        #[arg(long, default_value = "identity", value_parser = ["identity", "log"])]
        scale: String,
        /// The measurement error's standard deviation, a new residual parameter.
        #[arg(long, value_name = "ID=VALUE:UNIT")]
        error: String,
        /// The output port that is exactly the curve; `CURVE_OUT` when absent.
        #[arg(long)]
        output_port: Option<String>,
        /// The measurement endpoint; `COVARIATE_OBS` when absent.
        #[arg(long)]
        endpoint: Option<String>,
        #[arg(long, default_value = "positive", value_parser = ["positive", "real"])]
        domain: String,
        /// The interval the measurements lie in, `START,END`.
        #[arg(long, value_name = "START,END")]
        window: String,
        /// An event time every subject's state starts at, or `state_start`.
        #[arg(long, default_value = "0")]
        time_origin: String,
        /// Response effects associated with the trajectory's effects, `ETA_A,ETA_B`.
        #[arg(long)]
        associated: Option<String>,
        /// The block the effects start in a model with no subject-level one; `CURVE_IIV` where
        /// left out.
        #[arg(long)]
        block: Option<String>,
        /// The response's coefficients on the curve, `BWCL,BWV`: makes the trajectory structural.
        #[arg(long)]
        structural: Option<String>,
        #[arg(long)]
        replace_covariate_reads: bool,
    },
    /// Renames an id of one class everywhere the package reads it.
    Rename {
        #[command(flatten)]
        target: Target,
        #[arg(long, value_parser = ID_CLASSES)]
        class: String,
        from: String,
        to: String,
    },
}

impl ModelCommand {
    pub fn name(&self) -> &'static str {
        match self {
            Self::New { .. } => "model-new",
            Self::Show { .. } => "model-show",
            Self::Check { .. } => "model-check",
            Self::Status { .. } => "model-status",
            Self::Explain { .. } => "model-explain",
            Self::Review { .. } => "model-review",
            Self::Coordinates { .. } => "model-coordinates",
            Self::Kinds => "model-kinds",
            Self::Templates => "model-templates",
            Self::Expand { .. } => "model-expand",
            Self::Apply { .. } => "model-apply",
            Self::Patch { .. } => "model-patch",
            Self::AddParameter { .. } => "model-add-parameter",
            Self::SetParameter { .. } => "model-set-parameter",
            Self::RemoveParameter { .. } => "model-remove-parameter",
            Self::AddEffect { .. } => "model-add-effect",
            Self::RemoveEffect { .. } => "model-remove-effect",
            Self::SetCovariance { .. } => "model-set-covariance",
            Self::AddStructural { .. } => "model-add-structural",
            Self::SetResidualError { .. } => "model-set-residual-error",
            Self::AddCovariateEffect { .. } => "model-add-covariate-effect",
            Self::AddCovariateTerm { .. } => "model-add-covariate-term",
            Self::AddIndividual { .. } => "model-add-individual",
            Self::SetExpression { .. } => "model-set-expression",
            Self::RemoveIndividual { .. } => "model-remove-individual",
            Self::AddComponent { .. } => "model-add-component",
            Self::AddEndpoint { .. } => "model-add-endpoint",
            Self::RemoveEndpoint { .. } => "model-remove-endpoint",
            Self::SetDoseValue { .. } => "model-set-dose-value",
            Self::AddTrajectory { .. } => "model-add-trajectory",
            Self::Rename { .. } => "model-rename",
            Self::Relate { .. } => "model-relate",
            Self::RemoveRelation { .. } => "model-remove-relation",
            Self::AddMixture { .. } => "model-add-mixture",
            Self::RemoveMixture { .. } => "model-remove-mixture",
            Self::AddNetwork { .. } => "model-add-network",
            Self::ApplyNetwork { .. } => "model-apply-network",
            Self::AddOutput { .. } => "model-add-output",
            Self::RemoveOutput { .. } => "model-remove-output",
            Self::AddInput { .. } => "model-add-input",
            Self::RemoveInput { .. } => "model-remove-input",
            Self::AddHiddenChain { .. } => "model-add-hidden-chain",
            Self::RemoveHiddenChain { .. } => "model-remove-hidden-chain",
            Self::AddReaction { .. } => "model-add-reaction",
            Self::RemoveReaction { .. } => "model-remove-reaction",
            Self::DeriveDerivatives { .. } => "model-derive-derivatives",
            Self::AddAssignment { .. } => "model-add-assignment",
            Self::RemoveAssignment { .. } => "model-remove-assignment",
            Self::AddModelEvent { .. } => "model-add-model-event",
            Self::RemoveModelEvent { .. } => "model-remove-model-event",
            Self::AddModelEventRegister { .. } => "model-add-model-event-register",
            Self::RemoveModelEventRegister { .. } => "model-remove-model-event-register",
            Self::SetBlockStructure { .. } => "model-set-block-structure",
            Self::SetImputation { .. } => "model-set-imputation",
            Self::SetLevel { .. } => "model-set-level",
            Self::AddOccasionEffect { .. } => "model-add-occasion-effect",
            Self::AddIovLumped { .. } => "model-add-iov-lumped",
        }
    }
}

/// What a command's stdout is, for a binding (issue #59): `model` for an editing arm of
/// `mantra model`, whose report names the package it wrote and which R wraps as a model it can
/// pass on; `text` for `model show`, whose default output is not JSON; `file` for `plot render`,
/// which writes the file `--output` names and prints its record; `artifact` for `project
/// artifact`, whose output is a stored file's exact bytes, JSON or not; `report` for everything
/// else, one JSON document.
pub fn result_kind(command: &str) -> &'static str {
    match command {
        "model show" => "text",
        "model check" | "model status" | "model explain" | "model review" | "model coordinates"
        | "model kinds" | "model templates" => "report",
        // Writes the package `--output` names and prints the expansion report (issue #19).
        "model expand" => "file",
        // A package or a document, and without `--output` its text (issue #503).
        "dsl check" | "dsl build" | "dsl fit" | "dsl builds" | "dsl figures" | "dsl fmt"
        | "dsl export" | "dsl restore" | "dsl expand" | "dsl extensions" | "dsl reference" => {
            "text"
        }
        // `plot render` writes the image it is given with `--output` and prints its rendering
        // record (issue #87): `--output` is not the report's destination.
        // `project export-figure` does the same with a recorded figure.
        "plot render" | "project export-figure" => "file",
        // The bytes of one stored artifact, whatever its format.
        "project artifact" => "artifact",
        // The document leaves that write a document at `--output` print their report (issue
        // #384); `schemas` and `show` print text unless `--format json`.
        "document export" | "document migrate" | "document build" => "file",
        "document schemas" | "document show" => "text",
        // `references` and `update-check` print text unless `--format json` (issues #427, #513).
        "references" | "update-check" => "text",
        // The exchange commands write the package, SBML document or COMBINE archive `--output`
        // names and print their certificate (issue #329).
        "exchange sbml-import" | "exchange sbml-export" | "exchange omex-export" => "file",
        name if name.starts_with("model ") => "model",
        _ => "report",
    }
}

/// The report an editing arm prints.
#[derive(Debug, Serialize)]
struct EditReport {
    schema_version: String,
    scientific_model: String,
    model: String,
    output: Option<String>,
    operations: Vec<TransformOperation>,
    diff: ModelDiff,
    compiles: bool,
    compile_error: Option<String>,
    semantic_hash: Option<String>,
    /// What the result is apart from the edit having applied (issue #336): `ready` is whether
    /// a command that executes a model can take it.
    status: DraftStatus,
    /// The macro `operations` is the expansion of, with what it resolved (issue #336).
    #[serde(rename = "macro", skip_serializing_if = "Option::is_none")]
    expanded: Option<MacroRecord>,
    /// The SHA-256 of the package bytes the edit wrote, or would write (issue #336).
    result_digest: String,
    /// The batch file the operations were appended to, with how many it now holds.
    #[serde(skip_serializing_if = "Option::is_none")]
    batch: Option<Value>,
    /// Under `--preview`: each operation's effect on the status, and the listing before and after.
    #[serde(skip_serializing_if = "Option::is_none")]
    preview: Option<Value>,
}

fn print<T: serde::Serialize>(ctx: &Ctx<'_>, value: &T) -> Result<()> {
    ctx.frontend.stdout(&serde_json::to_string_pretty(value)?);
    Ok(())
}

fn read(path: &Path) -> Result<Vec<u8>> {
    fs::read(path).with_context(|| format!("read {}", path.display()))
}

/// `@FILE` or the text itself.
fn text_or_file(entry: &str) -> Result<String> {
    match entry.strip_prefix('@') {
        Some(path) => fs::read_to_string(path).with_context(|| format!("read {path}")),
        None => Ok(entry.to_string()),
    }
}

/// The operations `--op` entries name, each a JSON object, a list, or `@FILE` holding either.
pub(super) fn parse_operations(entries: &[String]) -> Result<Vec<TransformOperation>> {
    let mut parsed = Vec::new();
    for entry in entries {
        let text = text_or_file(entry)?;
        let value: Value =
            serde_json::from_str(&text).with_context(|| format!("--op is not JSON: {entry}"))?;
        let items = match value {
            Value::Array(items) => items,
            one => vec![one],
        };
        for item in items {
            parsed.push(
                serde_json::from_value(item.clone())
                    .with_context(|| format!("not a transform operation: {item}"))?,
            );
        }
    }
    Ok(parsed)
}

/// The package's document and declarations, loaded without compiling.
fn declarations(bytes: &[u8]) -> Result<expression_text::Declarations> {
    let document = authoring::package_document(bytes, Gate::Load).map_err(|e| anyhow!("{e}"))?;
    Ok(expression_text::Declarations::of_value(
        &document["scientific_model"],
    ))
}

fn parse_expression(
    text: &str,
    declarations: &expression_text::Declarations,
) -> Result<mantra_api::model::Expression> {
    expression_text::parse(text, declarations).map_err(|e| anyhow!("expression `{text}`: {e}"))
}

fn parse_domain(text: &str) -> Result<ParameterDomain> {
    let numbers = |rest: &str, n: usize| -> Result<Vec<f64>> {
        let values: Vec<f64> = rest
            .split(',')
            .map(|s| {
                s.trim()
                    .parse::<f64>()
                    .map_err(|_| anyhow!("`{s}` is not a number"))
            })
            .collect::<Result<_>>()?;
        if values.len() != n {
            bail!("`{text}` takes {n} bound(s)");
        }
        Ok(values)
    };
    Ok(match text.split_once(':') {
        None => match text {
            "positive" => ParameterDomain::Positive,
            "real" => ParameterDomain::Real,
            "nonnegative" => ParameterDomain::Nonnegative,
            other => bail!(
                "`{other}` is not a domain: positive, real, nonnegative, bounded:L,U, \
                 greater-than:L or less-than:U"
            ),
        },
        Some(("bounded", rest)) => {
            let b = numbers(rest, 2)?;
            ParameterDomain::Bounded {
                lower: b[0],
                upper: b[1],
            }
        }
        Some(("greater-than", rest)) => ParameterDomain::GreaterThan {
            lower: numbers(rest, 1)?[0],
        },
        Some(("less-than", rest)) => ParameterDomain::LessThan {
            upper: numbers(rest, 1)?[0],
        },
        Some((other, _)) => bail!(
            "`{other}` is not a domain: positive, real, nonnegative, bounded:L,U, \
             greater-than:L or less-than:U"
        ),
    })
}

fn parse_role(text: &str) -> Result<ParameterRole> {
    Ok(match text {
        "structural" => ParameterRole::Structural,
        "residual" => ParameterRole::Residual,
        "covariate-mean" | "covariate_mean" => ParameterRole::CovariateMean,
        "covariate-level-shift" | "covariate_level_shift" => ParameterRole::CovariateLevelShift,
        "covariate-cell-logit" | "covariate_cell_logit" => ParameterRole::CovariateCellLogit,
        "covariate-threshold" | "covariate_threshold" => ParameterRole::CovariateThreshold,
        other => bail!(
            "`{other}` is not a role: structural, residual, covariate-mean, \
             covariate-level-shift, covariate-cell-logit or covariate-threshold"
        ),
    })
}

fn parse_class(text: &str) -> Result<IdClass> {
    serde_json::from_value(Value::String(text.to_string()))
        .map_err(|_| anyhow!("`{text}` is not an id class: {}", ID_CLASSES.join(", ")))
}

fn parse_slot(text: &str) -> Result<DoseSlot> {
    serde_json::from_value(Value::String(text.to_string())).map_err(|_| {
        anyhow!(
            "`{text}` is not a dose-value slot: {}",
            DOSE_SLOTS.join(", ")
        )
    })
}

fn parse_source(text: &str) -> Result<DoseValueSource> {
    Ok(match text.split_once(':') {
        None if text == "event" => DoseValueSource::Event,
        Some(("individual", id)) => DoseValueSource::Individual {
            id: mantra_api::types::SemanticId(id.to_string()),
        },
        Some(("literal", value)) => DoseValueSource::Literal {
            value: value
                .parse()
                .map_err(|_| anyhow!("`{value}` is not a number"))?,
        },
        _ => bail!("`{text}` is not a source: event, individual:ID or literal:X"),
    })
}

/// `KEY=VALUE`, the value a JSON literal where it starts like one, a number where it reads as
/// one, `true`/`false`/`null`, else a word.
fn parse_setting(text: &str) -> Result<(String, Value)> {
    let (key, value) = text
        .split_once('=')
        .ok_or_else(|| anyhow!("`{text}` is not KEY=VALUE"))?;
    let value = value.trim();
    let parsed = if value.starts_with(['{', '[', '"']) {
        serde_json::from_str(value).with_context(|| format!("`{key}`'s value is not JSON"))?
    } else if let Ok(number) = serde_json::from_str::<serde_json::Number>(value) {
        Value::Number(number)
    } else {
        match value {
            "true" => Value::Bool(true),
            "false" => Value::Bool(false),
            "null" => Value::Null,
            word => Value::String(word.to_string()),
        }
    };
    Ok((key.trim().to_string(), parsed))
}

fn parse_dosing(text: &str) -> Result<Value> {
    Ok(match text.split_once(':') {
        None => json!({ "mode": text }),
        // `direct:STATE` names a `generic_ode`'s dose compartment; `direct:route=iv_bolus` is
        // the keyed form a `mammillary_linear` takes.
        Some(("direct", state)) if !state.contains('=') => {
            json!({ "mode": "direct", "dose_compartment": state })
        }
        Some((mode, rest)) => {
            let mut object = serde_json::Map::new();
            object.insert("mode".into(), json!(mode));
            for pair in rest.split(',').filter(|p| !p.is_empty()) {
                let (key, value) = parse_setting(pair)?;
                object.insert(key, value);
            }
            Value::Object(object)
        }
    })
}

/// The `add_network` operation from its command-line forms.
#[allow(clippy::too_many_arguments)]
fn network_operation(
    id: String,
    inputs: &[String],
    hidden: &[String],
    outputs: &[String],
    bias: bool,
    init: &str,
    seed: u64,
    output_gain: Option<f64>,
) -> Result<TransformOperation> {
    use mantra_api::model::networks::{
        Activation, InitializationMethod, NetworkInput, NetworkOutput, OutputTransform,
    };
    let number = |text: &str, what: &str| {
        text.parse::<f64>()
            .map_err(|_| anyhow!("`{what}` is not a number: `{text}`"))
    };
    let unit = |symbol: &str| mantra_api::types::Unit {
        symbol: symbol.to_string(),
    };
    let inputs = inputs
        .iter()
        .map(|text| {
            let parts: Vec<&str> = text.split(':').collect();
            let [name, symbol, center, scale] = parts[..] else {
                return Err(anyhow!("`{text}` is not NAME:UNIT:CENTER:SCALE"));
            };
            Ok(NetworkInput {
                id: mantra_api::types::SemanticId(name.to_string()),
                unit: unit(symbol),
                center: number(center, "CENTER")?,
                scale: number(scale, "SCALE")?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let hidden = hidden
        .iter()
        .map(|text| {
            let (width, activation) = text
                .split_once(':')
                .ok_or_else(|| anyhow!("`{text}` is not WIDTH:ACTIVATION"))?;
            let width = width
                .parse::<usize>()
                .map_err(|_| anyhow!("`{text}`: WIDTH is a count"))?;
            let activation: Activation = serde_json::from_value(json!(activation))
                .map_err(|_| anyhow!("`{text}`: unknown activation `{activation}`"))?;
            Ok(authoring::NetworkHiddenLayer { width, activation })
        })
        .collect::<Result<Vec<_>>>()?;
    let outputs = outputs
        .iter()
        .map(|text| {
            let parts: Vec<&str> = text.split(':').collect();
            let (name, symbol, transform, offset, scale) = match parts[..] {
                [name, symbol, transform] => (name, symbol, transform, 0.0, 1.0),
                [name, symbol, transform, offset, scale] => (
                    name,
                    symbol,
                    transform,
                    number(offset, "OFFSET")?,
                    number(scale, "SCALE")?,
                ),
                _ => {
                    return Err(anyhow!(
                        "`{text}` is not NAME:UNIT:TRANSFORM[:OFFSET:SCALE]"
                    ))
                }
            };
            let transform: OutputTransform = serde_json::from_value(json!(transform))
                .map_err(|_| anyhow!("`{text}`: unknown transform `{transform}`"))?;
            Ok(NetworkOutput {
                id: mantra_api::types::SemanticId(name.to_string()),
                unit: unit(symbol),
                transform,
                offset,
                scale,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let method: InitializationMethod =
        serde_json::from_value(json!(init)).map_err(|_| anyhow!("unknown --init `{init}`"))?;
    Ok(TransformOperation::AddNetwork {
        id,
        inputs,
        hidden,
        outputs,
        bias,
        method,
        seed,
        output_gain,
    })
}

/// The population parameter a scaffold declares and the individual parameter equal to it.
fn scaffold_names(text: &str) -> (String, String) {
    let ids = text.split_once('=').map_or(text, |(ids, _)| ids);
    match ids.split_once(',') {
        Some((parameter, individual)) => (parameter.to_string(), individual.to_string()),
        None => (ids.to_string(), format!("{ids}_i")),
    }
}

/// `ID=VALUE:UNIT[:DOMAIN]`: the population parameter a scaffold declares.
fn parse_scaffold(text: &str) -> Result<(String, f64, String, ParameterDomain)> {
    let form = "ID=VALUE:UNIT[:DOMAIN]";
    let (id, rest) = text
        .split_once('=')
        .ok_or_else(|| anyhow!("`{text}` is not {form}"))?;
    let mut parts = rest.splitn(3, ':');
    let value = parts
        .next()
        .and_then(|v| v.parse::<f64>().ok())
        .ok_or_else(|| anyhow!("`{text}` is not {form}: VALUE is a number"))?;
    let unit = parts
        .next()
        .filter(|u| !u.is_empty())
        .ok_or_else(|| anyhow!("`{text}` is not {form}: UNIT is required"))?;
    let domain = match parts.next() {
        Some(domain) => parse_domain(domain)?,
        None => ParameterDomain::Positive,
    };
    Ok((id.to_string(), value, unit.to_string(), domain))
}

fn parse_prediction(text: &str) -> Result<Value> {
    Ok(match text.split_once('=') {
        None if text == "central_concentration" => json!("central_concentration"),
        Some(("compartment", id)) => json!({ "compartment": { "id": id } }),
        Some(("output", id)) => json!({ "output": { "id": id } }),
        _ => bail!(
            "`{text}` is not a prediction: central_concentration, compartment=ID or output=ID"
        ),
    })
}

/// The fields a component kind requires and may take, from the grammar's schema.
fn kind_fields() -> Vec<(String, Vec<String>, Vec<String>)> {
    explain::component_fields(&explain::Grammar::new())
}

/// What is wrong with `value` as a construction of `topic`, as the lines of a refusal: the
/// field, what was found, what is allowed and where to read more (issue #336).
fn diagnosis(topic: explain::Topic, value: &Value, path: &str) -> String {
    explain::refusal(&explain::Grammar::new().diagnose(topic, value, path))
}

/// Applies `operations` to the target and prints the report.
fn edit(ctx: &Ctx<'_>, target: &Target, operations: Vec<TransformOperation>) -> Result<Exit> {
    edit_expanded(ctx, target, operations, None)
}

/// Applies a macro's expansion and reports the macro beside its operations.
fn expand(ctx: &Ctx<'_>, target: &Target, expansion: macros::Expansion) -> Result<Exit> {
    edit_expanded(ctx, target, expansion.operations, Some(expansion.record))
}

/// `FIELD=ID=VALUE:UNIT[:DOMAIN]`: a residual parameter an endpoint's edit declares, and the
/// likelihood field that names it.
fn parse_new_residual(text: &str) -> Result<(String, authoring::NewParameter)> {
    let form = "FIELD=ID=VALUE:UNIT[:DOMAIN]";
    let (field, rest) = text
        .split_once('=')
        .ok_or_else(|| anyhow!("`{text}` is not {form}"))?;
    Ok((field.to_string(), parse_new_parameter(rest, "nonnegative")?))
}

/// `ID=VALUE:UNIT[:DOMAIN]` as a parameter an operation adds, the domain a word of the grammar.
fn parse_new_parameter(text: &str, default_domain: &str) -> Result<authoring::NewParameter> {
    let form = "ID=VALUE:UNIT[:DOMAIN]";
    let (id, rest) = text
        .split_once('=')
        .ok_or_else(|| anyhow!("`{text}` is not {form}"))?;
    let mut parts = rest.splitn(3, ':');
    let value = parts
        .next()
        .and_then(|v| v.parse::<f64>().ok())
        .ok_or_else(|| anyhow!("`{text}` is not {form}: VALUE is a number"))?;
    let unit = parts
        .next()
        .filter(|u| !u.is_empty())
        .ok_or_else(|| anyhow!("`{text}` is not {form}: UNIT is required"))?;
    Ok(authoring::NewParameter {
        id: id.to_string(),
        value,
        unit: unit.to_string(),
        domain: parts.next().unwrap_or(default_domain).to_string(),
    })
}

/// The likelihood an endpoint edit names: `--likelihood-json`, the text form
/// (`distribution(family = normal, parameters = {...})`, issue #396) or a bare `KIND`, then each
/// `FIELD=ID`.
fn likelihood_value(
    likelihood: &Option<String>,
    likelihood_json: &Option<String>,
    named: &[(String, String)],
    target: &Target,
) -> Result<Value> {
    let mut value: Value = match (likelihood_json, likelihood) {
        (Some(text), _) => {
            serde_json::from_str(&text_or_file(text)?).context("--likelihood-json is not JSON")?
        }
        (None, Some(text)) if text.contains('(') || text.starts_with('@') => {
            let d = declarations(&target.source()?)?;
            grammar_text::parse_value("ObservationLikelihood", &text_or_file(text)?, &d)
                .map_err(|e| anyhow!("--likelihood: {e}"))?
        }
        (None, Some(kind)) => json!({ "kind": kind }),
        (None, None) => {
            bail!("an endpoint names its likelihood: --likelihood KIND or --likelihood-json")
        }
    };
    for (field, id) in named {
        value[field.as_str()] = json!(id);
    }
    Ok(value)
}

/// Likelihood fields with the parameter id each names.
type NamedFields = Vec<(String, String)>;

/// `--residual FIELD=ID` entries and `--new-residual` declarations as the fields they name.
fn residual_fields(
    residuals: &[String],
    new_residuals: &[String],
) -> Result<(NamedFields, Vec<authoring::NewParameter>)> {
    let mut named = Vec::new();
    for entry in residuals {
        let (field, id) = entry
            .split_once('=')
            .ok_or_else(|| anyhow!("`{entry}` is not KEY=ID"))?;
        named.push((field.to_string(), id.to_string()));
    }
    let mut declared = Vec::new();
    for entry in new_residuals {
        let (field, parameter) = parse_new_residual(entry)?;
        if named.iter().any(|(f, _)| *f == field) {
            bail!(
                "`{field}` is named by `--residual` and declared by `--new-residual`; allowed: \
                 one of the two for a field"
            );
        }
        named.push((field, parameter.id.clone()));
        declared.push(parameter);
    }
    Ok((named, declared))
}

fn edit_expanded(
    ctx: &Ctx<'_>,
    target: &Target,
    operations: Vec<TransformOperation>,
    expanded: Option<MacroRecord>,
) -> Result<Exit> {
    let bytes = target.source()?;
    // Always the load gate: the compile gate would also refuse a source that does not compile
    // yet, and the edit that completes a draft is the one `--require compiles` is for.
    let mut out = authoring::apply_operations(&bytes, &operations, Gate::Load).map_err(|e| {
        let at = e
            .operation
            .and_then(|i| serde_json::to_string(&operations[i]).ok())
            .map(|op| format!("\n  operation {}: {op}", e.operation.unwrap_or(0)))
            .unwrap_or_default();
        anyhow!("{e}{at}\nnothing was written")
    })?;
    // Which operation left each finding: traced where a list is previewed or does not compile.
    let steps = if target.preview || (operations.len() > 1 && !out.compiles) {
        authoring::trace_operations(&bytes, &operations).map_err(|e| anyhow!("{e}"))?
    } else {
        Vec::new()
    };
    authoring::attribute(&mut out.status, &steps);
    if target.requires_compiling() && !out.compiles {
        let status = out.status.for_model(&target.model.display().to_string());
        let findings: Vec<authoring::Finding> = status.blocking().cloned().collect();
        bail!(
            "the edit's result does not compile: {}{}\n`--require compiles` refused the edit and \
             wrote nothing; without it the edit applies and its report's `status` lists what the \
             draft lacks",
            out.compile_error.unwrap_or_default(),
            authoring::explain::refusal(&findings)
        );
    }
    let result_digest = bundle::compute_sha256(&out.bytes);
    if let Some(expected) = &target.expect_digest {
        if !expected.eq_ignore_ascii_case(&result_digest) {
            bail!(
                "the edit would write a package with digest {result_digest}, not the expected \
                 {expected}: the model or the operations changed since the preview; nothing was \
                 written"
            );
        }
    }
    let destination = target
        .output
        .clone()
        .unwrap_or_else(|| target.model.clone());
    let mut batch = None;
    let output = if let Some(path) = &target.to_batch {
        let mut all = target.batched()?;
        all.extend(operations.iter().cloned());
        if !target.preview {
            let mut text = serde_json::to_vec_pretty(&all)?;
            text.push(b'\n');
            write_file_atomically(path, &text)
                .with_context(|| format!("write {}", path.display()))?;
        }
        batch = Some(json!({ "path": path.display().to_string(), "operations": all.len() }));
        None
    } else if target.dry_run || target.preview {
        None
    } else {
        write_file_atomically(&destination, &out.bytes)
            .with_context(|| format!("write {}", destination.display()))?;
        Some(destination.display().to_string())
    };
    let preview = if target.preview {
        let listing = |bytes: &[u8]| -> Result<String> {
            let package: ModelPackage = serde_json::from_value(
                authoring::package_document(bytes, Gate::Load).map_err(|e| anyhow!("{e}"))?,
            )?;
            Ok(render::render(&package))
        };
        Some(json!({
            "steps": steps,
            "before": listing(&bytes)?,
            "after": listing(&out.bytes)?,
        }))
    } else {
        None
    };
    let document: Value = serde_json::from_slice(&out.bytes)?;
    let status = out.status.for_model(&destination.display().to_string());
    if target.summary {
        ctx.frontend.note(&status.summary());
    }
    print(
        ctx,
        &EditReport {
            schema_version: document["schema_version"]
                .as_str()
                .unwrap_or(MODEL_PACKAGE_SCHEMA)
                .to_string(),
            scientific_model: document["scientific_model"]["id"]
                .as_str()
                .unwrap_or_default()
                .to_string(),
            model: target.model.display().to_string(),
            output,
            operations,
            diff: out.diff,
            compiles: out.compiles,
            compile_error: out.compile_error,
            semantic_hash: out.semantic_hash,
            status,
            expanded,
            result_digest,
            batch,
            preview,
        },
    )?;
    Ok(Exit::Success)
}

/// A frontend that keeps a nested command's stdout (issue #336: `model review --evaluate` runs
/// this binary's own `simulate`), passes its warnings on and prints nothing itself.
struct Captured<'a> {
    parent: &'a dyn crate::Frontend,
    stdout: std::cell::RefCell<String>,
}

impl crate::Frontend for Captured<'_> {
    fn stdout(&self, text: &str) {
        self.stdout.borrow_mut().push_str(text);
    }
    fn warning(&self, message: &str) {
        self.parent.warning(message);
    }
    fn environment(&self) -> bundle::BundleEnvironment {
        self.parent.environment()
    }
}

/// The requirements `--require` names that the review does not meet, each with its reason
/// (issue #407). Compilation, interpretation and the preview are separate: none implies another.
fn unmet_review_requirements(
    review: &authoring::review::ModelReview,
    require: &[String],
) -> Vec<String> {
    let mut unmet = Vec::new();
    for requirement in require {
        match requirement.as_str() {
            "interpreted" => {
                let coverage = &review.coverage;
                if coverage.generic + coverage.unavailable > 0 {
                    unmet.push(format!(
                        "interpreted: {} of {} declared fields are shown as declared and {}                          are unavailable",
                        coverage.generic, coverage.fields, coverage.unavailable
                    ));
                }
                if !coverage.references.complete {
                    unmet.push(format!(
                        "interpreted: {} string(s) the reference walk does not classify",
                        coverage.references.unclassified_positions.len()
                    ));
                }
            }
            "evaluated" => {
                let evaluation = review
                    .data
                    .as_ref()
                    .map(|data| &data["evaluation"])
                    .filter(|e| !e.is_null());
                match evaluation {
                    None => unmet.push(
                        "evaluated: no preview was run (give --events and --evaluate)".into(),
                    ),
                    Some(e) if e["state"] != "evaluated" => unmet.push(format!(
                        "evaluated: the preview was refused: {}",
                        e["reason"].as_str().unwrap_or("no reason recorded")
                    )),
                    Some(_) => {}
                }
            }
            other => unmet.push(format!("`{other}` is not a review requirement")),
        }
    }
    unmet
}

/// What the events say of the model's data (issue #336): each covariate's declaration, the
/// plan's covariate check, the unit boundary, and, on request, the model's own predictions on
/// the events' records with every record state counted apart.
fn review_against_events(
    ctx: &Ctx<'_>,
    package: &ModelPackage,
    review: &mut authoring::review::ModelReview,
    model: &Path,
    events: &Path,
    evaluate: bool,
) -> Result<()> {
    use authoring::review::Binding;
    let bytes = read(events)?;
    let document = mantra_api::data::load_event_document(&bytes)
        .map_err(|e| anyhow!("{}: {e}", events.display()))?
        .document;
    let declarations = document.declarations();
    let declared = |id: &str| -> Option<&'static str> {
        if declarations.covariates.iter().any(|c| c.id == id) {
            Some("a time-invariant covariate")
        } else if declarations.series.iter().any(|c| c.id == id) {
            Some("a series")
        } else if declarations.measured_covariates.iter().any(|c| c.id == id) {
            Some("a measured covariate")
        } else {
            None
        }
    };
    for covariate in &mut review.covariates {
        covariate.binding = match declared(&covariate.id) {
            Some(what) => Binding::Declared {
                detail: what.to_string(),
            },
            None => Binding::Refused {
                reason: format!(
                    "{} declares no covariate, series or measured covariate `{}`",
                    events.display(),
                    covariate.id
                ),
            },
        };
    }
    let raw: Value = serde_json::from_slice(&bytes)?;
    let mut events_by_kind = std::collections::BTreeMap::<String, usize>::new();
    for record in raw["records"].as_array().into_iter().flatten() {
        *events_by_kind
            .entry(record["kind"].as_str().unwrap_or("unknown").to_string())
            .or_default() += 1;
    }
    let mut data = json!({
        "events": events.display().to_string(),
        "events_by_kind": events_by_kind,
    });
    match package.compile() {
        Err(e) => {
            data["plan"] = json!({ "state": "unavailable", "reason": e.to_string() });
        }
        Ok(plan) => {
            data["covariate_check"] =
                match mantra_api::engine::covariates::validate_plan_against_declarations(
                    &plan,
                    &declarations,
                ) {
                    Ok(()) => json!({ "state": "passed" }),
                    Err(e) => {
                        // The plan's own check is the authority: where it refuses a covariate the
                        // events declare, the declaration is not what the model reads.
                        let message = e.to_string();
                        for covariate in &mut review.covariates {
                            if matches!(covariate.binding, Binding::Declared { .. })
                                && message.contains(&format!("`{}`", covariate.id))
                            {
                                covariate.binding = Binding::Refused {
                                    reason: message.clone(),
                                };
                            }
                        }
                        json!({ "state": "refused", "reason": message })
                    }
                };
            data["unit_boundary"] =
                match mantra_api::engine::unit_boundary::validate_events_against_plan(
                    &plan, &document,
                ) {
                    Ok(report) => json!({
                        "state": "passed",
                        "verified": report.verified,
                        "unverified": report.unverified,
                    }),
                    Err(e) => json!({ "state": "refused", "reason": e.to_string() }),
                };
        }
    }
    if evaluate {
        let nested = Captured {
            parent: ctx.frontend,
            stdout: std::cell::RefCell::new(String::new()),
        };
        let argv = vec![
            "mantra".to_string(),
            "simulate".to_string(),
            model.display().to_string(),
            events.display().to_string(),
        ];
        data["evaluation"] = match crate::run_args(argv, &nested) {
            Ok(Exit::Success) => {
                let records: Vec<Value> = serde_json::from_str(&nested.stdout.borrow())
                    .context("`mantra simulate` printed no record list")?;
                // Every state is counted, present or not: a state with no record says so.
                let mut by_state = std::collections::BTreeMap::<String, usize>::new();
                for state in ["observed", "censored", "aggregate", "missing", "excluded"] {
                    by_state.insert(state.to_string(), 0);
                }
                // Ranges are per endpoint, each in its own unit (issue #407): endpoints in two
                // units are never pooled into one range.
                let units: std::collections::BTreeMap<String, Option<String>> = package
                    .scientific_model
                    .endpoints
                    .iter()
                    .map(|e| (e.id.0.clone(), e.unit.as_ref().map(|u| u.symbol.clone())))
                    .collect();
                // `simulate` names a record's endpoint only when the model has several (#46);
                // a single-endpoint model's records are that endpoint's.
                let only = match package.scientific_model.endpoints.as_slice() {
                    [one] => one.id.0.clone(),
                    _ => String::new(),
                };
                let endpoint_of = |record: &Value| -> String {
                    record["endpoint"]
                        .as_str()
                        .map(str::to_string)
                        .unwrap_or_else(|| only.clone())
                };
                let mut ranges =
                    std::collections::BTreeMap::<String, (usize, f64, f64, usize)>::new();
                for record in &records {
                    *by_state
                        .entry(
                            record["record_state"]
                                .as_str()
                                .unwrap_or("unknown")
                                .to_string(),
                        )
                        .or_default() += 1;
                    let entry = ranges.entry(endpoint_of(record)).or_insert((
                        0,
                        f64::INFINITY,
                        f64::NEG_INFINITY,
                        0,
                    ));
                    entry.0 += 1;
                    match record["prediction"].as_f64() {
                        Some(prediction) => {
                            entry.1 = entry.1.min(prediction);
                            entry.2 = entry.2.max(prediction);
                        }
                        None => entry.3 += 1,
                    }
                }
                let prediction_ranges: Vec<Value> = ranges
                    .iter()
                    .map(|(endpoint, (count, low, high, without))| {
                        json!({
                            "endpoint": endpoint,
                            "unit": units.get(endpoint).cloned().flatten(),
                            "records": count,
                            "records_without_prediction": without,
                            "range": if low.is_finite() { json!([low, high]) } else { Value::Null },
                        })
                    })
                    .collect();
                let first_subject = records.first().map(|r| r["subject"].clone());
                // The first subject's first records of each endpoint, named by endpoint.
                let mut shown = std::collections::BTreeMap::<String, usize>::new();
                let sample: Vec<Value> = records
                    .iter()
                    .filter(|r| Some(&r["subject"]) == first_subject.as_ref())
                    .filter(|r| {
                        let count = shown.entry(endpoint_of(r)).or_default();
                        *count += 1;
                        *count <= 6
                    })
                    .map(|r| {
                        json!({
                            "endpoint": endpoint_of(r),
                            "time": r["time"],
                            "prediction": r["prediction"],
                            "observation": r["observation"],
                            "record_state": r["record_state"],
                        })
                    })
                    .collect();
                json!({
                    "state": "evaluated",
                    "what": "population predictions on the events' records: random effects at \
                             zero, no residual draw. A preview of the predictions, never a \
                             likelihood, an objective or a fit check",
                    "records": records.len(),
                    "records_by_state": by_state,
                    "prediction_ranges": prediction_ranges,
                    "first_subject": first_subject,
                    "first_records": sample,
                })
            }
            Ok(_) => json!({ "state": "refused", "reason": "`mantra simulate` did not succeed" }),
            Err(e) => json!({ "state": "refused", "reason": format!("{e:#}") }),
        };
    }
    review.data = Some(data);
    Ok(())
}

pub(crate) fn load_package(path: &Path) -> Result<ModelPackage> {
    let bytes = read(path)?;
    let document = authoring::package_document(&bytes, Gate::Load).map_err(|e| anyhow!("{e}"))?;
    Ok(serde_json::from_value(document)?)
}

pub(super) fn run(ctx: &Ctx<'_>, command: ModelCommand) -> Result<Exit> {
    match command {
        ModelCommand::New {
            model,
            id,
            template,
            force,
        } => {
            if model.exists() && !force {
                bail!("{} exists; `--force` overwrites it", model.display());
            }
            let id = id.unwrap_or_else(|| {
                model
                    .file_name()
                    .and_then(|n| n.to_str())
                    .map(|n| {
                        n.trim_end_matches(".json")
                            .trim_end_matches(".model")
                            .to_string()
                    })
                    .unwrap_or_else(|| "model".into())
            });
            let mut document: Value = match &template {
                Some(name) => {
                    let template = templates::template(name).ok_or_else(|| {
                        anyhow!("no template `{name}`; `mantra model templates` lists them")
                    })?;
                    serde_json::from_str(template.bytes)?
                }
                None => templates::empty_document(&id),
            };
            document["scientific_model"]["id"] = json!(id);
            let package: ModelPackage = serde_json::from_value(document)?;
            let mut bytes = serde_json::to_vec_pretty(&package)?;
            bytes.push(b'\n');
            write_file_atomically(&model, &bytes)
                .with_context(|| format!("write {}", model.display()))?;
            let compilation = render::compilation(&package);
            print(
                ctx,
                &EditReport {
                    schema_version: package.schema_version.clone(),
                    scientific_model: package.scientific_model.id.0.clone(),
                    model: model.display().to_string(),
                    output: Some(model.display().to_string()),
                    operations: Vec::new(),
                    diff: ModelDiff {
                        changes: Vec::new(),
                    },
                    compiles: compilation.compile_error.is_none(),
                    compile_error: compilation.compile_error,
                    semantic_hash: compilation.semantic_hash,
                    status: authoring::package_status(&package)
                        .for_model(&model.display().to_string()),
                    expanded: None,
                    result_digest: bundle::compute_sha256(&bytes),
                    batch: None,
                    preview: None,
                },
            )?;
            Ok(Exit::Success)
        }
        ModelCommand::Show {
            model,
            format,
            view,
            profile,
            charset,
            width,
        } => {
            let package = load_package(&model)?;
            if view != "map" && (format == "tables" || profile != "structural") {
                return Err(anyhow!(
                    "`--format tables` and `--profile` are read with `--view map`"
                ));
            }
            if view == "map" {
                let profile = model_map::Profile::parse(&profile)
                    .ok_or_else(|| anyhow!("unknown map profile `{profile}`"))?;
                let map = model_map::project_with(&package, profile).map_err(|e| anyhow!("{e}"))?;
                if format == "json" {
                    print(ctx, &map)?;
                } else if format == "tables" {
                    print(ctx, &model_map::tables(&map))?;
                } else {
                    let charset = if charset == "unicode" {
                        model_map::Charset::Unicode
                    } else {
                        model_map::Charset::Ascii
                    };
                    ctx.frontend
                        .stdout(model_map::render(&map, charset, width).trim_end());
                }
            } else if format == "json" {
                print(ctx, &render::describe(&package))?;
            } else {
                ctx.frontend.stdout(render::render(&package).trim_end());
            }
            Ok(Exit::Success)
        }
        ModelCommand::Check { model } => {
            let package = load_package(&model)?;
            let compilation = render::compilation(&package);
            let compiles = compilation.compile_error.is_none();
            print(
                ctx,
                &json!({
                    "model": model.display().to_string(),
                    "scientific_model": package.scientific_model.id.0,
                    "compiles": compiles,
                    "compile_error": compilation.compile_error,
                    "semantic_hash": compilation.semantic_hash,
                    // The base an `apply-network` edit names (issue #447).
                    "package_hash": package.canonical_digest().map_err(anyhow::Error::msg)?,
                    "notices": compilation.notices,
                    "status": authoring::package_status(&package)
                        .for_model(&model.display().to_string()),
                }),
            )?;
            Ok(if compiles {
                Exit::Success
            } else {
                Exit::Failure
            })
        }
        ModelCommand::Status { model, format } => {
            let package = load_package(&model)?;
            let status =
                authoring::package_status(&package).for_model(&model.display().to_string());
            if format == "text" {
                ctx.frontend.stdout(&status.summary());
            } else {
                print(
                    ctx,
                    &json!({
                        "model": model.display().to_string(),
                        "scientific_model": package.scientific_model.id.0,
                        "status": status,
                    }),
                )?;
            }
            Ok(Exit::Success)
        }
        ModelCommand::Explain {
            topic,
            kind,
            format,
        } => {
            let topic = explain::Topic::parse(&topic).expect("clap restricts the topic");
            let grammar = explain::Grammar::new();
            match kind {
                None => {
                    let listing = explain::listing(&grammar, topic);
                    if format == "text" {
                        let mut out = format!("{} kinds:\n", topic.word());
                        for entry in listing["kinds"].as_array().into_iter().flatten() {
                            let summary = entry["summary"].as_str().unwrap_or("");
                            let first = summary.split(". ").next().unwrap_or("");
                            out.push_str(&format!(
                                "  {}{}\n",
                                entry["kind"].as_str().unwrap_or(""),
                                if first.is_empty() {
                                    String::new()
                                } else {
                                    format!(": {first}")
                                }
                            ));
                        }
                        ctx.frontend.stdout(out.trim_end());
                    } else {
                        print(ctx, &listing)?;
                    }
                }
                Some(kind) => {
                    let explanation = grammar.explain(topic, &kind).ok_or_else(|| {
                        anyhow!(
                            "`{kind}` is no {} kind; allowed: {}",
                            topic.word(),
                            grammar.kinds(topic).join(", ")
                        )
                    })?;
                    if format == "text" {
                        ctx.frontend
                            .stdout(explain::render(&explanation).trim_end());
                    } else {
                        print(ctx, &explanation)?;
                    }
                }
            }
            Ok(Exit::Success)
        }
        ModelCommand::Review {
            model,
            events,
            evaluate,
            require,
            format,
        } => {
            let package = load_package(&model)?;
            let mut review = authoring::review::review(&package);
            review.status = review.status.for_model(&model.display().to_string());
            if let Some(events) = &events {
                review_against_events(ctx, &package, &mut review, &model, events, evaluate)?;
            }
            if format == "text" {
                ctx.frontend
                    .stdout(authoring::review::render(&review).trim_end());
            } else {
                print(ctx, &review)?;
            }
            // A requirement is opt-in and never hides the report: what is unmet is named.
            let unmet = unmet_review_requirements(&review, &require);
            for reason in &unmet {
                ctx.frontend
                    .note(&format!("review requirement not met: {reason}"));
            }
            Ok(if unmet.is_empty() {
                Exit::Success
            } else {
                Exit::Failure
            })
        }
        ModelCommand::Coordinates {
            model,
            held_request,
            trust_region_bounds,
            search_request,
            format,
        } => {
            use mantra_api::fit::coordinate_listing::{model_coordinates, LimitsOf};
            let package = load_package(&model)?;
            let plan = package.compile()?;
            let (plan, _) = super::apply_held_request(plan, &package, held_request.as_deref())?;
            let bounds: Option<mantra_api::fit::ConventionalTrustRegion> = trust_region_bounds
                .as_deref()
                .map(super::read_json)
                .transpose()?;
            let search: Option<mantra_api::fit::global_search::GlobalSearchRequest> =
                search_request
                    .as_deref()
                    .map(super::read_json)
                    .transpose()?;
            if let Some(search) = &search {
                search.validate().map_err(anyhow::Error::msg)?;
            }
            let limits = match (&bounds, &search) {
                (Some(bounds), _) => LimitsOf::TrustRegion(bounds),
                (None, Some(search)) => LimitsOf::Search(search),
                (None, None) => LimitsOf::Nothing,
            };
            let listing = model_coordinates(&plan, limits)?;
            if format == "text" {
                ctx.frontend.stdout(listing.text().trim_end());
            } else {
                print(ctx, &listing)?;
            }
            Ok(Exit::Success)
        }
        ModelCommand::Kinds => {
            let kinds: Vec<Value> = kind_fields()
                .into_iter()
                .map(|(kind, required, optional)| {
                    json!({ "kind": kind, "required": required, "optional": optional })
                })
                .collect();
            print(ctx, &json!({ "kinds": kinds }))?;
            Ok(Exit::Success)
        }
        ModelCommand::Templates => {
            let templates: Vec<Value> = templates::TEMPLATES
                .iter()
                .map(|t| json!({ "name": t.name, "description": t.description }))
                .collect();
            print(ctx, &json!({ "templates": templates }))?;
            Ok(Exit::Success)
        }
        ModelCommand::Expand {
            source,
            output,
            report,
        } => super::macro_cli::expand(ctx, &source, &output, report.as_deref()),
        ModelCommand::Apply { target, operations } => {
            let operations = parse_operations(&operations)?;
            edit(ctx, &target, operations)
        }
        ModelCommand::Patch { target, patch } => {
            let text = text_or_file(&patch)?;
            let value: Value = serde_json::from_str(&text).context("--patch is not JSON")?;
            let patch = match value {
                Value::Array(items) => items,
                one => vec![one],
            };
            edit(ctx, &target, vec![TransformOperation::JsonPatch { patch }])
        }
        ModelCommand::AddParameter {
            target,
            id,
            value,
            unit,
            domain,
            role,
        } => edit(
            ctx,
            &target,
            vec![TransformOperation::AddParameter {
                id,
                value,
                unit,
                domain: parse_domain(&domain)?,
                role: parse_role(&role)?,
            }],
        ),
        ModelCommand::SetParameter {
            target,
            id,
            value,
            unit,
            domain,
        } => edit(
            ctx,
            &target,
            vec![TransformOperation::SetParameter {
                id,
                value,
                unit,
                domain: domain.as_deref().map(parse_domain).transpose()?,
            }],
        ),
        ModelCommand::Relate {
            target,
            id,
            kind,
            dependent,
            source,
            auxiliary,
            form,
            block,
        } => edit(
            ctx,
            &target,
            vec![TransformOperation::RelateParameters {
                id,
                relation: serde_json::from_value(serde_json::json!(kind))?,
                dependent,
                source,
                block,
                auxiliary,
                form: form
                    .map(|form| serde_json::from_value(serde_json::json!(form)))
                    .transpose()?,
            }],
        ),
        ModelCommand::RemoveRelation { target, id } => edit(
            ctx,
            &target,
            vec![TransformOperation::RemoveRelation { id }],
        ),
        ModelCommand::AddMixture {
            target,
            id,
            classes,
            weights,
            fixed_weights,
            split,
        } => {
            let split = split
                .iter()
                .map(|entry| {
                    let (parameter, values) = entry
                        .split_once('=')
                        .ok_or_else(|| anyhow!("--split {entry}: write PARAM=V1,V2,..."))?;
                    let mut ids = Vec::new();
                    let values = values
                        .split(',')
                        .map(|value| {
                            let value = match value.split_once(':') {
                                Some((id, value)) => {
                                    ids.push(id.trim().to_string());
                                    value
                                }
                                None => value,
                            };
                            value.trim().parse::<f64>()
                        })
                        .collect::<std::result::Result<Vec<_>, _>>()
                        .map_err(|e| anyhow!("--split {entry}: {e}"))?;
                    if !ids.is_empty() && ids.len() != values.len() {
                        bail!("--split {entry}: name the parameter of every class or of none");
                    }
                    Ok(authoring::MixtureSplit {
                        parameter: parameter.to_string(),
                        values,
                        ids: (!ids.is_empty()).then_some(ids),
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let weights = if fixed_weights {
                mantra_api::model::MixtureWeights::Fixed { values: weights }
            } else {
                mantra_api::model::MixtureWeights::Fit { initial: weights }
            };
            edit(
                ctx,
                &target,
                vec![TransformOperation::AddPopulationMixture {
                    id,
                    classes,
                    weights,
                    split,
                }],
            )
        }
        ModelCommand::AddNetwork {
            target,
            id,
            inputs,
            hidden,
            outputs,
            no_bias,
            init,
            seed,
            init_output_gain,
        } => {
            let operation = network_operation(
                id,
                &inputs,
                &hidden,
                &outputs,
                !no_bias,
                &init,
                seed,
                init_output_gain,
            )?;
            edit(ctx, &target, vec![operation])
        }
        ModelCommand::ApplyNetwork { target, request } => {
            let network = Box::new(super::read_json::<authoring::NetworkEdit>(&request)?);
            edit(
                ctx,
                &target,
                vec![TransformOperation::ApplyNetwork { edit: network }],
            )
        }
        ModelCommand::RemoveMixture { target, keep } => edit(
            ctx,
            &target,
            vec![TransformOperation::RemovePopulationMixture { keep }],
        ),
        ModelCommand::RemoveParameter { target, id } => edit(
            ctx,
            &target,
            vec![TransformOperation::RemoveParameter { id }],
        ),
        ModelCommand::AddEffect {
            target,
            effect,
            block,
            variance,
            sd,
        } => {
            let spread = macros::Spread::of(variance, sd).map_err(|e| anyhow!("{e}"))?;
            match spread {
                // A variance is the operation's own argument: the edit as it always was.
                macros::Spread::Variance(variance) => edit(
                    ctx,
                    &target,
                    vec![TransformOperation::AddRandomEffect {
                        effect,
                        block,
                        variance,
                    }],
                ),
                macros::Spread::Sd(_) => expand(
                    ctx,
                    &target,
                    macros::random_effect(&effect, &block, spread).map_err(|e| anyhow!("{e}"))?,
                ),
            }
        }
        ModelCommand::AddStructural {
            target,
            id,
            value,
            unit,
            domain,
            individual,
            mapping,
            effect,
            block,
            variance,
            sd,
        } => {
            let mapping = macros::Mapping::parse(&mapping).expect("clap restricts the mapping");
            let variability = match (effect, block) {
                (Some(effect), Some(block)) => Some(macros::Variability {
                    effect,
                    block,
                    spread: macros::Spread::of(variance, sd).map_err(|e| anyhow!("{e}"))?,
                }),
                (None, None) => {
                    if variance.is_some() || sd.is_some() {
                        bail!(
                            "`--variance`/`--sd` state a random effect's spread, and no \
                             `--effect ID --block BLOCK` names one"
                        );
                    }
                    None
                }
                _ => {
                    bail!("a random effect is named by `--effect ID` and `--block BLOCK` together")
                }
            };
            let expansion = macros::structural_parameter(
                &id,
                value,
                &unit,
                parse_domain(&domain)?,
                &individual,
                mapping,
                variability,
            )
            .map_err(|e| anyhow!("{e}"))?;
            expand(ctx, &target, expansion)
        }
        ModelCommand::SetResidualError {
            target,
            endpoint,
            likelihood,
            residuals,
            new_residuals,
            likelihood_json,
        } => {
            let (named, new_parameters) = residual_fields(&residuals, &new_residuals)?;
            let likelihood = likelihood_value(&likelihood, &likelihood_json, &named, &target)?;
            edit(
                ctx,
                &target,
                vec![TransformOperation::SetResidualError {
                    endpoint,
                    likelihood,
                    new_parameters,
                }],
            )
        }
        ModelCommand::AddCovariateEffect {
            target,
            individual,
            covariate,
            form,
            reference,
            coefficient,
        } => {
            let operation = json!({
                "kind": "add_covariate_effect",
                "individual_parameter": individual,
                "covariate": covariate,
                "form": form,
                "reference": reference,
                "coefficient": parse_new_parameter(&coefficient, "real")?,
            });
            edit(ctx, &target, vec![serde_json::from_value(operation)?])
        }
        ModelCommand::AddCovariateTerm {
            target,
            individual,
            covariate,
            term,
            entry,
            chart,
            reference,
            powers,
            knots,
            levels,
            reference_level,
            coefficients,
        } => {
            let chart_value = |chart: &Option<String>| -> Result<Value> {
                let text = chart.as_deref().ok_or_else(|| {
                    anyhow!(
                        "a `{term}` term states its `--chart` (allowed: identity, log, \
                         logit:LOWER,UPPER)"
                    )
                })?;
                Ok(match text.split_once(':') {
                    None if text == "identity" || text == "log" => json!({ "kind": text }),
                    Some(("logit", bounds)) => {
                        let bounds: Vec<f64> = bounds
                            .split(',')
                            .map(|b| b.trim().parse::<f64>())
                            .collect::<std::result::Result<_, _>>()
                            .map_err(|_| anyhow!("`{text}` is not logit:LOWER,UPPER"))?;
                        let [lower, upper] = bounds[..] else {
                            bail!("`{text}` is not logit:LOWER,UPPER");
                        };
                        json!({ "kind": "logit", "lower": lower, "upper": upper })
                    }
                    _ => {
                        bail!("`{text}` is not a chart (allowed: identity, log, logit:LOWER,UPPER)")
                    }
                })
            };
            let reference_value = || -> Result<f64> {
                reference.ok_or_else(|| anyhow!("a `{term}` term states its `--reference` value"))
            };
            let term_value = match term.as_str() {
                "linear" => json!({
                    "kind": "linear",
                    "chart": chart_value(&chart)?,
                    "reference": reference_value()?,
                }),
                "fractional_polynomial" => json!({
                    "kind": "fractional_polynomial",
                    "powers": powers,
                    "reference": reference_value()?,
                }),
                "restricted_cubic_spline" => json!({
                    "kind": "restricted_cubic_spline",
                    "chart": chart_value(&chart)?,
                    "knots": knots,
                    "reference": reference_value()?,
                }),
                _ => json!({
                    "kind": "treatment_contrasts",
                    "levels": levels,
                    "reference_level": reference_level.ok_or_else(|| {
                        anyhow!("a `treatment_contrasts` term states its `--reference-level`")
                    })?,
                }),
            };
            let coefficients: Vec<authoring::NewParameter> = coefficients
                .iter()
                .map(|c| parse_new_parameter(c, "real"))
                .collect::<Result<_>>()?;
            let operation = json!({
                "kind": "add_covariate_term",
                "individual_parameter": individual,
                "covariate": covariate,
                "term": term_value,
                "entry": entry,
                "coefficients": coefficients,
            });
            edit(ctx, &target, vec![serde_json::from_value(operation)?])
        }
        ModelCommand::RemoveEffect { target, effect } => edit(
            ctx,
            &target,
            vec![TransformOperation::RemoveRandomEffect { effect }],
        ),
        ModelCommand::SetCovariance {
            target,
            row,
            column,
            value,
            correlation,
        } => match (value, correlation) {
            (Some(value), None) => edit(
                ctx,
                &target,
                vec![TransformOperation::SetCovariance { row, column, value }],
            ),
            (None, Some(correlation)) => {
                let document = authoring::package_document(&target.source()?, Gate::Load)
                    .map_err(|e| anyhow!("{e}"))?;
                let expansion = macros::correlation(&document, &row, &column, correlation)
                    .map_err(|e| anyhow!("{e}"))?;
                expand(ctx, &target, expansion)
            }
            (Some(value), Some(correlation)) => bail!(
                "a covariance `{value}` and `--correlation {correlation}` were both given; a cell \
                 is stated once (allowed: one of VALUE, --correlation)"
            ),
            (None, None) => bail!(
                "a cell is stated as a covariance VALUE or as `--correlation R`; neither was given"
            ),
        },
        ModelCommand::AddIndividual {
            target,
            id,
            unit,
            expression,
        } => {
            let expression = parse_expression(&expression, &declarations(&target.source()?)?)?;
            edit(
                ctx,
                &target,
                vec![TransformOperation::AddIndividual {
                    id,
                    unit,
                    expression,
                }],
            )
        }
        ModelCommand::SetExpression {
            target,
            id,
            expression,
        } => {
            let expression = parse_expression(&expression, &declarations(&target.source()?)?)?;
            edit(
                ctx,
                &target,
                vec![TransformOperation::SetExpression {
                    individual: id,
                    expression,
                }],
            )
        }
        ModelCommand::RemoveIndividual { target, id } => edit(
            ctx,
            &target,
            vec![TransformOperation::RemoveIndividual { id }],
        ),
        ModelCommand::AddComponent {
            target,
            kind,
            id,
            settings,
            states,
            derivatives,
            dosing,
            json: whole,
            scaffold,
        } => {
            let bytes = target.source()?;
            let mut operations = Vec::new();
            for entry in &scaffold {
                let (parameter, individual) = scaffold_names(entry);
                let (_, value, unit, domain) = parse_scaffold(entry)?;
                operations.push(TransformOperation::AddParameter {
                    id: parameter.clone(),
                    value,
                    unit: unit.clone(),
                    domain,
                    role: ParameterRole::Structural,
                });
                operations.push(TransformOperation::AddIndividual {
                    id: individual,
                    unit,
                    expression: serde_json::from_value(json!({"op": "fixed", "id": parameter}))?,
                });
            }
            let mut component: Value = match &whole {
                Some(text) => serde_json::from_str(&text_or_file(text)?)
                    .context("--json is not a JSON object")?,
                None => json!({}),
            };
            if !component.is_object() {
                bail!("--json is not a JSON object");
            }
            component["kind"] = json!(kind);
            component["id"] = json!(id);
            for entry in &settings {
                let (key, value) = parse_setting(entry)?;
                component[key] = value;
            }
            if !states.is_empty() {
                component["compartments"] = json!(states);
            }
            if let Some(dosing) = &dosing {
                component["dosing"] = parse_dosing(dosing)?;
            }
            if !derivatives.is_empty() {
                let mut d = declarations(&bytes)?;
                let names: Vec<String> = component["compartments"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(Value::as_str)
                    .map(String::from)
                    .collect();
                d.states = names.iter().cloned().collect();
                // The scaffold's individual parameters are declared by the same edit.
                for entry in &scaffold {
                    let (parameter, individual) = scaffold_names(entry);
                    d.parameters.insert(parameter);
                    d.individuals.insert(individual);
                }
                let mut by_state = std::collections::BTreeMap::new();
                for entry in &derivatives {
                    let (state, text) = entry
                        .split_once('=')
                        .ok_or_else(|| anyhow!("`{entry}` is not STATE=TEXT"))?;
                    if !names.iter().any(|n| n == state) {
                        bail!(
                            "`{state}` is not a declared state; the states are {}",
                            names.join(", ")
                        );
                    }
                    by_state.insert(state.to_string(), parse_expression(text, &d)?);
                }
                let mut ordered = Vec::new();
                for name in &names {
                    let expression = by_state
                        .remove(name)
                        .ok_or_else(|| anyhow!("state `{name}` has no --derivative"))?;
                    ordered.push(serde_json::to_value(expression)?);
                }
                component["derivatives"] = Value::Array(ordered);
            }
            let component: StructuralComponent = serde_json::from_value(component.clone())
                .map_err(|e| {
                    let fields = kind_fields().into_iter().find(|(k, ..)| *k == kind);
                    let found = diagnosis(
                        explain::Topic::Component,
                        &component,
                        &format!("scientific_model.components[id={id}]"),
                    );
                    match fields {
                        Some((_, required, optional)) => anyhow!(
                            "component kind `{kind}` is not complete: {e}; it requires {} and may \
                             take {}{found}",
                            required
                                .iter()
                                .map(|f| format!("`{f}`"))
                                .collect::<Vec<_>>()
                                .join(", "),
                            optional
                                .iter()
                                .map(|f| format!("`{f}`"))
                                .collect::<Vec<_>>()
                                .join(", ")
                        ),
                        None => anyhow!(
                            "`{kind}` is not a component kind; `mantra model kinds` lists them \
                             ({e}){found}"
                        ),
                    }
                })?;
            operations.push(TransformOperation::SetComponent { component });
            edit(ctx, &target, operations)
        }
        ModelCommand::AddEndpoint {
            target,
            id,
            component,
            prediction,
            likelihood,
            residuals,
            new_residuals,
            likelihood_json,
            unit,
        } => {
            let (named, new_parameters) = residual_fields(&residuals, &new_residuals)?;
            let likelihood_value =
                likelihood_value(&likelihood, &likelihood_json, &named, &target)?;
            let mut operations: Vec<TransformOperation> = new_parameters
                .into_iter()
                .map(|p| {
                    Ok(TransformOperation::AddParameter {
                        id: p.id,
                        value: p.value,
                        unit: p.unit,
                        domain: parse_domain(&p.domain)?,
                        role: ParameterRole::Residual,
                    })
                })
                .collect::<Result<_>>()?;
            let mut endpoint = json!({
                "id": id,
                "component": component,
                "prediction": parse_prediction(&prediction)?,
                "likelihood": likelihood_value,
            });
            if let Some(unit) = unit {
                endpoint["unit"] = json!({ "symbol": unit });
            }
            let endpoint: Endpoint = serde_json::from_value(endpoint).map_err(|e| {
                anyhow!(
                    "the endpoint is not one the grammar accepts: {e}{}",
                    diagnosis(
                        explain::Topic::Likelihood,
                        &likelihood_value,
                        &format!("scientific_model.endpoints[id={id}].likelihood"),
                    )
                )
            })?;
            operations.push(TransformOperation::AddEndpoint { endpoint });
            edit(ctx, &target, operations)
        }
        ModelCommand::RemoveEndpoint { target, id } => edit(
            ctx,
            &target,
            vec![TransformOperation::RemoveEndpoint { id }],
        ),
        ModelCommand::SetDoseValue {
            target,
            slot,
            source,
        } => edit(
            ctx,
            &target,
            vec![TransformOperation::SetDoseValue {
                slot: parse_slot(&slot)?,
                source: parse_source(&source)?,
            }],
        ),
        ModelCommand::AddTrajectory {
            target,
            covariate,
            curve,
            unit,
            form,
            knots,
            clock,
            parameters,
            random_effects,
            scale,
            error,
            output_port,
            endpoint,
            domain,
            window,
            time_origin,
            associated,
            block,
            structural,
            replace_covariate_reads,
        } => {
            let clock = parse_expression(&clock, &declarations(&target.source()?)?)?;
            let numbers = |text: &str, what: &str| -> Result<Vec<f64>> {
                text.split(',')
                    .map(|v| {
                        v.trim().parse::<f64>().map_err(|_| {
                            anyhow!("{what} `{text}` is a comma-separated list of numbers")
                        })
                    })
                    .collect()
            };
            let names = |text: Option<String>| -> Vec<String> {
                text.map(|t| t.split(',').map(|v| v.trim().to_string()).collect())
                    .unwrap_or_default()
            };
            let form = match (form.as_str(), knots) {
                ("rcs", Some(knots)) => {
                    json!({"kind": "restricted_cubic_spline", "knots": numbers(&knots, "--knots")?})
                }
                ("rcs", None) => bail!("`--form rcs` needs `--knots`"),
                (_, Some(_)) => bail!("`--knots` belongs to `--form rcs`"),
                (word, None) => json!({ "kind": word }),
            };
            let new_parameter = |text: &str| -> Result<Value> {
                let (id, value, unit, domain) = parse_scaffold(text)?;
                if id.contains(',') {
                    bail!("`{id}` is not one parameter id: a curve reads its parameters itself");
                }
                Ok(json!({"id": id, "value": value, "unit": unit, "domain": domain}))
            };
            let parameters = parameters
                .iter()
                .map(|p| new_parameter(p))
                .collect::<Result<Vec<_>>>()?;
            let random_effects = random_effects
                .iter()
                .map(|text| {
                    let form = "PARAMETER=EFFECT:VARIANCE[:multiplicative|additive]";
                    let (parameter, rest) = text
                        .split_once('=')
                        .ok_or_else(|| anyhow!("`{text}` is not {form}"))?;
                    let mut parts = rest.splitn(3, ':');
                    let effect = parts.next().filter(|e| !e.is_empty());
                    let variance = parts.next().and_then(|v| v.parse::<f64>().ok());
                    let entry = parts.next().unwrap_or("multiplicative");
                    let (Some(effect), Some(variance)) = (effect, variance) else {
                        bail!("`{text}` is not {form}");
                    };
                    if !["multiplicative", "additive"].contains(&entry) {
                        bail!("`{text}`: the entry is `multiplicative` or `additive`");
                    }
                    Ok(
                        json!({"parameter": parameter, "effect": effect, "variance": variance,
                              "entry": entry}),
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            let window = numbers(&window, "--window")?;
            let [start, end] = window[..] else {
                bail!("`--window` is START,END");
            };
            let time_origin = if time_origin == "state_start" {
                json!({"anchor": "state_start"})
            } else {
                json!(time_origin
                    .parse::<f64>()
                    .map_err(|_| anyhow!("`--time-origin` is a time or `state_start`"))?)
            };
            let operation = json!({
                "kind": "add_trajectory",
                "covariate": covariate,
                "curve": curve,
                "unit": unit,
                "clock": clock,
                "form": form,
                "parameters": parameters,
                "random_effects": random_effects,
                "block": block,
                "measurement": {"scale": scale, "error": new_parameter(&error)?},
                "output": output_port.unwrap_or_else(|| format!("{curve}_OUT")),
                "endpoint": endpoint.unwrap_or_else(|| format!("{covariate}_OBS")),
                "domain": domain,
                "window": {"start": start, "end": end},
                "time_origin": time_origin,
                "associated_effects": names(associated),
                "structural_parameters": names(structural),
                "replace_covariate_reads": replace_covariate_reads,
            });
            let operation: TransformOperation = serde_json::from_value(operation)
                .context("the trajectory is not a valid `add_trajectory` operation")?;
            edit(ctx, &target, vec![operation])
        }
        ModelCommand::AddOutput {
            target,
            id,
            expression,
            unit,
        } => {
            let expression = parse_expression(&expression, &declarations(&target.source()?)?)?;
            edit(
                ctx,
                &target,
                vec![TransformOperation::AddOutput {
                    id,
                    unit,
                    expression,
                }],
            )
        }
        ModelCommand::RemoveOutput { target, id } => {
            edit(ctx, &target, vec![TransformOperation::RemoveOutput { id }])
        }
        ModelCommand::AddInput {
            target,
            id,
            covariate,
            unit,
        } => edit(
            ctx,
            &target,
            vec![TransformOperation::AddInput {
                id,
                covariate,
                unit,
            }],
        ),
        ModelCommand::RemoveInput { target, id } => {
            edit(ctx, &target, vec![TransformOperation::RemoveInput { id }])
        }
        ModelCommand::AddHiddenChain { target, chain } => {
            let d = declarations(&target.source()?)?;
            let chain = grammar_text::parse("HiddenMarkovChain", &text_or_file(&chain)?, &d)
                .map_err(|e| anyhow!("--chain: {e}"))?;
            edit(
                ctx,
                &target,
                vec![TransformOperation::AddHiddenChain { chain }],
            )
        }
        ModelCommand::RemoveHiddenChain { target, id } => edit(
            ctx,
            &target,
            vec![TransformOperation::RemoveHiddenChain { id }],
        ),
        ModelCommand::AddReaction {
            target,
            reaction,
            declare_only,
        } => {
            let d = declarations(&target.source()?)?;
            let reaction = grammar_text::parse("Reaction", &text_or_file(&reaction)?, &d)
                .map_err(|e| anyhow!("--reaction: {e}"))?;
            edit(
                ctx,
                &target,
                vec![TransformOperation::AddReaction {
                    reaction,
                    declare_only,
                }],
            )
        }
        ModelCommand::RemoveReaction {
            target,
            id,
            declare_only,
        } => edit(
            ctx,
            &target,
            vec![TransformOperation::RemoveReaction { id, declare_only }],
        ),
        ModelCommand::DeriveDerivatives { target } => {
            edit(ctx, &target, vec![TransformOperation::DeriveDerivatives])
        }
        ModelCommand::AddAssignment { target, assignment } => {
            let d = declarations(&target.source()?)?;
            let assignment =
                grammar_text::parse("StateAssignment", &text_or_file(&assignment)?, &d)
                    .map_err(|e| anyhow!("--assignment: {e}"))?;
            edit(
                ctx,
                &target,
                vec![TransformOperation::AddAssignment { assignment }],
            )
        }
        ModelCommand::RemoveAssignment { target, id } => edit(
            ctx,
            &target,
            vec![TransformOperation::RemoveAssignment { id }],
        ),
        ModelCommand::AddModelEvent { target, rule } => {
            let d = declarations(&target.source()?)?;
            let rule = grammar_text::parse("ModelEventRule", &text_or_file(&rule)?, &d)
                .map_err(|e| anyhow!("--rule: {e}"))?;
            edit(
                ctx,
                &target,
                vec![TransformOperation::AddModelEventRule { rule }],
            )
        }
        ModelCommand::RemoveModelEvent { target, id } => edit(
            ctx,
            &target,
            vec![TransformOperation::RemoveModelEventRule { id }],
        ),
        ModelCommand::AddModelEventRegister {
            target,
            id,
            initial,
        } => edit(
            ctx,
            &target,
            vec![TransformOperation::AddModelEventRegister {
                register: mantra_api::model::model_events::ModelEventRegister {
                    id: mantra_types::SemanticId(id),
                    initial,
                },
            }],
        ),
        ModelCommand::RemoveModelEventRegister { target, id } => edit(
            ctx,
            &target,
            vec![TransformOperation::RemoveModelEventRegister { id }],
        ),
        ModelCommand::SetBlockStructure {
            target,
            block,
            groups,
            dense: _,
        } => {
            let structure =
                authoring::spec_text::parse_structure(&groups).map_err(|e| anyhow!("{e}"))?;
            edit(
                ctx,
                &target,
                vec![TransformOperation::SetBlockStructure { block, structure }],
            )
        }
        ModelCommand::SetImputation {
            target,
            covariate,
            imputation,
        } => {
            let imputation =
                authoring::spec_text::parse_imputation(&imputation).map_err(|e| anyhow!("{e}"))?;
            edit(
                ctx,
                &target,
                vec![TransformOperation::SetCovariateImputation {
                    covariate,
                    imputation,
                }],
            )
        }
        ModelCommand::SetLevel {
            target,
            block,
            level,
            rule,
            process,
        } => {
            let process = process.as_deref().map(text_or_file).transpose()?;
            let level = authoring::spec_text::parse_level(&rule.spec(level, process))
                .map_err(|e| anyhow!("{e}"))?;
            edit(
                ctx,
                &target,
                vec![TransformOperation::SetBlockLevel { block, level }],
            )
        }
        ModelCommand::AddOccasionEffect {
            target,
            effect,
            individual,
            block,
            variance,
            rule,
        } => {
            let rule = rule.parse()?;
            edit(
                ctx,
                &target,
                vec![TransformOperation::AddOccasionEffect {
                    effect,
                    block,
                    individual_parameter: individual,
                    rule,
                    variance,
                }],
            )
        }
        ModelCommand::AddIovLumped {
            target,
            id,
            individual,
            block,
            variance,
            max_groups,
            effects,
            rule,
        } => {
            let rule = rule.parse()?;
            edit(
                ctx,
                &target,
                vec![TransformOperation::AddIovLumped {
                    id,
                    individual_parameter: individual,
                    block,
                    rule,
                    max_groups,
                    variance,
                    effects,
                }],
            )
        }
        ModelCommand::Rename {
            target,
            class,
            from,
            to,
        } => edit(
            ctx,
            &target,
            vec![TransformOperation::Rename {
                class: parse_class(&class)?,
                from,
                to,
            }],
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn refusal<T: std::fmt::Debug>(result: Result<T>) -> String {
        result.expect_err("the text is refused").to_string()
    }

    #[test]
    fn every_domain_form_reads_and_a_wrong_one_is_refused_by_name() {
        assert!(matches!(parse_domain("real"), Ok(ParameterDomain::Real)));
        assert!(matches!(
            parse_domain("nonnegative"),
            Ok(ParameterDomain::Nonnegative)
        ));
        assert!(matches!(
            parse_domain("greater-than:1"),
            Ok(ParameterDomain::GreaterThan { lower }) if lower == 1.0
        ));
        assert!(matches!(
            parse_domain("less-than:2"),
            Ok(ParameterDomain::LessThan { upper }) if upper == 2.0
        ));
        assert!(refusal(parse_domain("posative")).contains("`posative` is not a domain"));
        assert!(refusal(parse_domain("between:0,1")).contains("`between` is not a domain"));
        assert!(refusal(parse_domain("bounded:0")).contains("takes 2 bound(s)"));
        assert!(refusal(parse_domain("bounded:0,x")).contains("`x` is not a number"));
    }

    #[test]
    fn a_role_class_slot_or_source_outside_its_list_is_refused_naming_the_list() {
        assert!(matches!(
            parse_role("residual"),
            Ok(ParameterRole::Residual)
        ));
        assert!(refusal(parse_role("noise")).contains("structural, residual, covariate-mean"));
        assert!(refusal(parse_class("thing")).contains("is not an id class: parameter"));
        assert!(matches!(parse_slot("lag"), Ok(DoseSlot::Lag)));
        assert!(refusal(parse_slot("volume")).contains("is not a dose-value slot: amount"));
        assert!(matches!(
            parse_source("literal:2.5"),
            Ok(DoseValueSource::Literal { value }) if value == 2.5
        ));
        assert!(refusal(parse_source("literal:x")).contains("`x` is not a number"));
        assert!(refusal(parse_source("column:AMT")).contains("event, individual:ID or literal:X"));
    }

    #[test]
    fn a_setting_reads_json_numbers_and_words_and_refuses_a_missing_key() {
        assert_eq!(parse_setting("n=2").unwrap(), ("n".into(), json!(2)));
        assert_eq!(parse_setting("on=true").unwrap().1, json!(true));
        assert_eq!(parse_setting("on=false").unwrap().1, json!(false));
        assert_eq!(parse_setting("x=null").unwrap().1, json!(null));
        assert_eq!(parse_setting("route=iv").unwrap().1, json!("iv"));
        assert_eq!(parse_setting("a=[1,2]").unwrap().1, json!([1, 2]));
        assert!(refusal(parse_setting("a={")).contains("`a`'s value is not JSON"));
        assert!(refusal(parse_setting("loose")).contains("`loose` is not KEY=VALUE"));
        assert_eq!(parse_dosing("direct").unwrap(), json!({ "mode": "direct" }));
        assert_eq!(
            parse_dosing("transit:n=3,").unwrap(),
            json!({ "mode": "transit", "n": 3 })
        );
    }

    #[test]
    fn a_scaffold_or_prediction_in_the_wrong_form_is_refused_naming_the_form() {
        let (id, value, unit, domain) = parse_scaffold("CL=4:L/h:real").unwrap();
        assert_eq!((id.as_str(), value, unit.as_str()), ("CL", 4.0, "L/h"));
        assert!(matches!(domain, ParameterDomain::Real));
        assert!(refusal(parse_scaffold("CL")).contains("is not ID=VALUE:UNIT[:DOMAIN]"));
        assert!(refusal(parse_scaffold("CL=four:L")).contains("VALUE is a number"));
        assert!(refusal(parse_scaffold("CL=4")).contains("UNIT is required"));
        assert_eq!(
            parse_prediction("output=AUC").unwrap(),
            json!({ "output": { "id": "AUC" } })
        );
        assert!(refusal(parse_prediction("peak")).contains("central_concentration, compartment=ID"));
    }
}

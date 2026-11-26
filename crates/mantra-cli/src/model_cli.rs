//! `mantra model` (issue #59): authoring a model package from the command line. Every editing
//! arm builds typed operations of `mantra-authoring`'s vocabulary, applies them to the file under
//! `Gate::Load` (the result must load against the grammar; whether it compiles is reported, never
//! a refusal, so a model can be built one step at a time), rewrites the file in place — or at
//! `--output`, or nowhere under `--dry-run` — and prints one JSON report with the operations, the
//! structural diff and the compile status. An expression is given as text (`CL * exp(ETA_CL)`)
//! and parsed against the model's declarations; the package stores the typed graph, never the
//! text. `docs/model-authoring.md` is the surface.

use super::{Ctx, Exit};
use anyhow::{anyhow, bail, Context, Result};
use clap::{Args, Subcommand};
use mantra_api::authoring::{
    self, expression_text, model_map, render, templates, DoseSlot, Gate, IdClass, ModelDiff,
    TransformOperation,
};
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
    #[arg(long)]
    pub output: Option<PathBuf>,
    /// Print the report and write nothing.
    #[arg(long)]
    pub dry_run: bool,
}

const ID_CLASSES: [&str; 8] = [
    "parameter",
    "random_effect",
    "individual",
    "block",
    "state",
    "component",
    "endpoint",
    "covariate",
];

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
    /// Lists the structural component kinds with the fields each requires and may take.
    Kinds,
    /// Lists the templates `new --template` starts from.
    Templates,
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
        #[arg(long)]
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
        #[arg(long = "split", required = true, value_name = "PARAM=V1,V2,...")]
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
        #[arg(long)]
        variance: f64,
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
        value: f64,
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
    /// component by `--json`. `--scaffold` declares a slot's population parameter and its
    /// `ID_i = ID` individual parameter in the same edit.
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
        #[arg(long = "scaffold", value_name = "ID=VALUE:UNIT[:DOMAIN]")]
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
        #[arg(long)]
        likelihood: Option<String>,
        #[arg(long = "residual", value_name = "KEY=ID")]
        residuals: Vec<String>,
        #[arg(long)]
        likelihood_json: Option<String>,
        #[arg(long)]
        unit: Option<String>,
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
            Self::Kinds => "model-kinds",
            Self::Templates => "model-templates",
            Self::Apply { .. } => "model-apply",
            Self::Patch { .. } => "model-patch",
            Self::AddParameter { .. } => "model-add-parameter",
            Self::SetParameter { .. } => "model-set-parameter",
            Self::RemoveParameter { .. } => "model-remove-parameter",
            Self::AddEffect { .. } => "model-add-effect",
            Self::RemoveEffect { .. } => "model-remove-effect",
            Self::SetCovariance { .. } => "model-set-covariance",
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
        }
    }
}

/// What a command's stdout is, for a binding (issue #59): `model` for an editing arm of
/// `mantra model`, whose report names the package it wrote and which R wraps as a model it can
/// pass on; `text` for `model show`, whose default output is not JSON; `file` for `plot render`,
/// which writes the file `--output` names and prints its record; `report` for everything
/// else, one JSON document.
pub fn result_kind(command: &str) -> &'static str {
    match command {
        "model show" => "text",
        "model check" | "model kinds" | "model templates" => "report",
        // `plot render` writes the image it is given with `--output` and prints its rendering
        // record (issue #87): `--output` is not the report's destination.
        "plot render" => "file",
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
    let schema = serde_json::to_value(schemars::schema_for!(StructuralComponent)).unwrap();
    let mut out = Vec::new();
    for variant in schema["oneOf"].as_array().into_iter().flatten() {
        let Some(kind) = variant["properties"]["kind"]["const"].as_str() else {
            continue;
        };
        let required: Vec<String> = variant["required"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .filter(|f| *f != "kind" && *f != "id")
            .map(String::from)
            .collect();
        let optional: Vec<String> = variant["properties"]
            .as_object()
            .into_iter()
            .flat_map(|p| p.keys())
            .filter(|f| *f != "kind" && *f != "id" && !required.contains(f))
            .cloned()
            .collect();
        out.push((kind.to_string(), required, optional));
    }
    out
}

/// Applies `operations` to the target and prints the report.
fn edit(ctx: &Ctx<'_>, target: &Target, operations: Vec<TransformOperation>) -> Result<Exit> {
    let bytes = read(&target.model)?;
    let out =
        authoring::apply_operations(&bytes, &operations, Gate::Load).map_err(|e| anyhow!("{e}"))?;
    let destination = target
        .output
        .clone()
        .unwrap_or_else(|| target.model.clone());
    let output = if target.dry_run {
        None
    } else {
        write_file_atomically(&destination, &out.bytes)
            .with_context(|| format!("write {}", destination.display()))?;
        Some(destination.display().to_string())
    };
    let document: Value = serde_json::from_slice(&out.bytes)?;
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
        },
    )?;
    Ok(Exit::Success)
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
                None => json!({
                    "schema_version": MODEL_PACKAGE_SCHEMA,
                    "scientific_model": {
                        "id": id,
                        "parameters": [],
                        "random_effects": [],
                        "individual_parameters": [],
                        "components": [],
                        "endpoints": []
                    },
                    "data_bindings": [],
                    "capability_requirements": [],
                    "extensions": {}
                }),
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
                    "notices": compilation.notices,
                }),
            )?;
            Ok(if compiles {
                Exit::Success
            } else {
                Exit::Failure
            })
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
                    let values = values
                        .split(',')
                        .map(|v| v.trim().parse::<f64>())
                        .collect::<std::result::Result<Vec<_>, _>>()
                        .map_err(|e| anyhow!("--split {entry}: {e}"))?;
                    Ok(authoring::MixtureSplit {
                        parameter: parameter.to_string(),
                        values,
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
        } => edit(
            ctx,
            &target,
            vec![TransformOperation::AddRandomEffect {
                effect,
                block,
                variance,
            }],
        ),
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
        } => edit(
            ctx,
            &target,
            vec![TransformOperation::SetCovariance { row, column, value }],
        ),
        ModelCommand::AddIndividual {
            target,
            id,
            unit,
            expression,
        } => {
            let expression = parse_expression(&expression, &declarations(&read(&target.model)?)?)?;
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
            let expression = parse_expression(&expression, &declarations(&read(&target.model)?)?)?;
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
            let bytes = read(&target.model)?;
            let mut operations = Vec::new();
            for entry in &scaffold {
                let (parameter, value, unit, domain) = parse_scaffold(entry)?;
                operations.push(TransformOperation::AddParameter {
                    id: parameter.clone(),
                    value,
                    unit: unit.clone(),
                    domain,
                    role: ParameterRole::Structural,
                });
                operations.push(TransformOperation::AddIndividual {
                    id: format!("{parameter}_i"),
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
                    let (parameter, ..) = parse_scaffold(entry)?;
                    d.parameters.insert(parameter.clone());
                    d.individuals.insert(format!("{parameter}_i"));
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
                    match fields {
                        Some((_, required, optional)) => anyhow!(
                            "component kind `{kind}` is not complete: {e}; it requires {} and may \
                             take {}",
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
                             ({e})"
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
            likelihood_json,
            unit,
        } => {
            let mut likelihood_value: Value = match (&likelihood_json, &likelihood) {
                (Some(text), _) => serde_json::from_str(&text_or_file(text)?)
                    .context("--likelihood-json is not JSON")?,
                (None, Some(kind)) => json!({ "kind": kind }),
                (None, None) => bail!(
                    "an endpoint names its likelihood: --likelihood KIND or --likelihood-json"
                ),
            };
            for entry in &residuals {
                let (key, value) = entry
                    .split_once('=')
                    .ok_or_else(|| anyhow!("`{entry}` is not KEY=ID"))?;
                likelihood_value[key] = json!(value);
            }
            let mut endpoint = json!({
                "id": id,
                "component": component,
                "prediction": parse_prediction(&prediction)?,
                "likelihood": likelihood_value,
            });
            if let Some(unit) = unit {
                endpoint["unit"] = json!({ "symbol": unit });
            }
            let endpoint: Endpoint = serde_json::from_value(endpoint)
                .map_err(|e| anyhow!("the endpoint is not one the grammar accepts: {e}"))?;
            edit(
                ctx,
                &target,
                vec![TransformOperation::AddEndpoint { endpoint }],
            )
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
            structural,
            replace_covariate_reads,
        } => {
            let clock = parse_expression(&clock, &declarations(&read(&target.model)?)?)?;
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

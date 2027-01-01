//! From a run bundle back to a document (issue #503, `docs/model-text.md` "From a run back to a
//! document").
//!
//! `mantra dsl export --bundle` writes what the run was given: its starting model, what it held, its
//! prior, its events and its settings. Nothing is guessed. Each comes from what the bundle keeps, and
//! the document is then built and its fit resolved, without a fit, and compared with the
//! configuration and the runtime policy the run recorded. `mantra dsl restore` gives back the
//! document the run was built from, byte for byte, where the bundle has it.

use super::build_record::{DEPENDENCY_KIND, SOURCE_KIND, TEXT_DIR};
use super::dsl_build::{self, Origin, Runner, Staged};
use super::dsl_cli::source_name;
use super::dsl_fit::Given;
use super::frem_cli::write_new;
use super::{preview, Cli, Ctx, Exit};
use anyhow::{anyhow, bail, Context, Result};
use clap::CommandFactory;
use mantra_api::bundle::{
    verify_run_bundle, BundleArtifactEntry, RunBundleManifest, FIT_STAGE_RESULT_KIND,
};
use mantra_api::fit::FitConfig;
use mantra_api::jobs::write_file_atomically;
use mantra_api::model::{load_model_package, ModelPackage, RuntimePolicy};
use mantra_model_text::{
    analyze_in, difference, export as document_of, export_analysis, BuildRefusal, FitInputs,
    Override, Setting, Takes,
};
use serde_json::Value;
use std::path::{Path, PathBuf};

/// Where a bundle keeps what a flag named a file of.
#[derive(Debug, Clone, Copy)]
enum Kept {
    /// The artifact of this name; the n-th file of a flag given n times is `NAME-n`.
    Artifact(&'static str),
    /// This field of the fit's configuration, which is the file as it was read.
    Field(&'static str),
}

/// Each setting that names a file. A test holds the list to the table of settings.
const FILES: &[(&str, Kept)] = &[
    ("search-request", Kept::Field("global_search")),
    ("trust-region-bounds", Kept::Field("trust_region_step")),
    ("group-lasso-request", Kept::Field("group_lasso")),
    ("fisher-rao-request", Kept::Field("fisher_rao")),
    ("its-request", Kept::Field("iterative_two_stage")),
    ("saem-request", Kept::Field("saem")),
    ("importance-request", Kept::Field("importance_sampling")),
    ("importance-em-request", Kept::Field("importance_em")),
    ("variational-request", Kept::Field("variational")),
    ("sampling-request", Kept::Field("posterior_sampling")),
    ("support-request", Kept::Field("support_distribution")),
    ("segmentation-request", Kept::Field("segmentation")),
    ("stage-request", Kept::Artifact("stage-request")),
    ("uncertainty-request", Kept::Artifact("uncertainty-request")),
    (
        "output-trace-request",
        Kept::Artifact("output-trace-request"),
    ),
];

/// A verified bundle of one fit.
struct Recorded {
    directory: PathBuf,
    manifest: RunBundleManifest,
}

impl Recorded {
    fn open(directory: &Path) -> Result<Self> {
        let shown = directory.display();
        let report = verify_run_bundle(directory).map_err(anyhow::Error::msg)?;
        if !report.valid {
            bail!(
                "{shown} is not a whole run bundle, so nothing is read from it: {}",
                report.errors.join("; ")
            );
        }
        let bytes = std::fs::read(directory.join("manifest.json"))
            .with_context(|| format!("read {shown}"))?;
        Ok(Self {
            directory: directory.to_path_buf(),
            manifest: serde_json::from_slice(&bytes).with_context(|| format!("read {shown}"))?,
        })
    }

    fn bytes(&self, path: &str) -> Result<Vec<u8>> {
        let path = self.directory.join(path);
        std::fs::read(&path).with_context(|| format!("read {}", path.display()))
    }

    fn artifact(&self, name: &str) -> Option<&BundleArtifactEntry> {
        self.manifest.artifacts.iter().find(|a| a.name == name)
    }

    fn of_kind<'a>(&'a self, kind: &'a str) -> impl Iterator<Item = &'a BundleArtifactEntry> {
        self.manifest
            .artifacts
            .iter()
            .filter(move |a| a.kind == kind)
    }

    /// The document of the artifact `name`, or why there is none.
    fn document(&self, name: &str, what: &str) -> Result<Value> {
        let Some(entry) = self.artifact(name) else {
            bail!(
                "{}: the run was given {what}, and its bundle does not keep it; `--model-only` \
                 exports the starting model alone",
                self.directory.display()
            );
        };
        serde_json::from_slice(&self.bytes(&entry.path)?)
            .with_context(|| format!("read {}", entry.path))
    }

    /// The model the run started from, which the bundle has as it was given.
    fn package(&self) -> Result<ModelPackage> {
        let loaded = load_model_package(&self.bytes(&self.manifest.model.path)?);
        Ok(loaded.map_err(|e| anyhow!("{e}"))?.package)
    }

    /// What the command gave, as the document would give it.
    fn given(&self) -> Result<Given> {
        let words = &self.manifest.environment.cli_args;
        let shown = self.directory.display();
        if self.manifest.command != "fit" {
            bail!(
                "{shown} is the bundle of `mantra {}`; a document is exported from the bundle of a \
                 fit, and `--model-only` exports the model of any",
                self.manifest.command
            );
        }
        let mut root = Cli::command();
        root.build();
        let matches = root.clone().try_get_matches_from(words).map_err(|error| {
            let text = error.to_string();
            let first = text.lines().next().unwrap_or_default().to_string();
            anyhow!("{shown}: this MANTRA does not read the command the run recorded: {first}")
        })?;
        let fit = matches
            .subcommand_matches("fit")
            .ok_or_else(|| anyhow!("{shown}: the command the run recorded is no `mantra fit`"))?;
        Given::of_fit(root.find_subcommand("fit").expect("MANTRA fits"), fit)
    }
}

/// The file a flag named, as the bundle keeps it.
fn file_of(
    bundle: &Recorded,
    configuration: &Value,
    setting: &Setting,
    index: usize,
) -> Result<Value> {
    let (_, kept) = FILES
        .iter()
        .find(|(flag, _)| *flag == setting.flag)
        .ok_or_else(|| anyhow!("`{}` has no place in a bundle", setting.name))?;
    let what = format!("the file of `{}` (--{})", setting.name, setting.flag);
    match kept {
        Kept::Artifact(name) => {
            let name = match index {
                0 => (*name).to_string(),
                n => format!("{name}-{}", n + 1),
            };
            bundle.document(&name, &what)
        }
        Kept::Field(field) => {
            let mut value = configuration[*field].clone();
            if *field == "trust_region_step" {
                // The step's own tag is the setting `Trust region step`.
                value.as_object_mut().map(|o| o.remove("kind"));
            }
            if value.is_null() {
                bail!(
                    "{}: the run was given {what}, and its configuration does not have it; \
                     `--model-only` exports the starting model alone",
                    bundle.directory.display()
                );
            }
            Ok(value)
        }
    }
}

/// What a run read that no document says, by the flag that gave it.
fn refuse_unsaid(given: &Given, shown: &Path) -> Result<()> {
    for (flag, why) in [
        (
            "--latent-seed",
            "it started from another run's conditional distributions",
        ),
        (
            "--resume",
            "it may have gone on from another run's checkpoint",
        ),
    ] {
        if given.run.iter().any(|word| word == flag) {
            bail!(
                "{}: the run was given {flag}, and {why}, which a document cannot say; \
                 `--model-only` exports the starting model alone",
                shown.display()
            );
        }
    }
    Ok(())
}

/// `mantra dsl export --bundle`: the analysis at `output`, its files in a directory beside it.
pub(super) fn export(
    ctx: &Ctx<'_>,
    directory: &Path,
    output: &Path,
    overwrite: bool,
) -> Result<Exit> {
    let bundle = Recorded::open(directory)?;
    let given = bundle.given()?;
    refuse_unsaid(&given, directory)?;
    let name = output
        .file_name()
        .ok_or_else(|| anyhow!("{} names no file", output.display()))?;
    let parent = match output.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
        _ => PathBuf::from("."),
    };
    std::fs::create_dir_all(&parent).with_context(|| format!("create {}", parent.display()))?;
    let inside = |path: &Path| {
        let real = path.canonicalize();
        real.is_ok_and(|p| directory.canonicalize().is_ok_and(|d| p.starts_with(d)))
    };
    if inside(&parent) {
        bail!(
            "{} is inside the bundle, which stays as it is",
            output.display()
        );
    }
    if output.exists() && !overwrite {
        bail!(
            "{} exists; pass --overwrite to replace it",
            output.display()
        );
    }
    let stem = Path::new(name)
        .file_stem()
        .unwrap_or(name)
        .to_string_lossy();
    let companion = format!("{stem}.inputs");

    let configuration: Value =
        serde_json::from_value(bundle.document("configuration", "a configuration")?)?;
    let mut files: Vec<(String, Vec<u8>)> = vec![(
        "events.json".into(),
        bundle.bytes(&bundle.manifest.events.path)?,
    )];
    let mut settings = Vec::new();
    for one in &given.settings {
        let setting = Setting::of_flag(&one.flag)
            .ok_or_else(|| anyhow!("the language has no setting for --{}", one.flag))?;
        if !matches!(setting.takes, Takes::File | Takes::Files) {
            settings.push(one.clone());
            continue;
        }
        let mut values = Vec::new();
        for index in 0..one.values.len() {
            let document = file_of(&bundle, &configuration, setting, index)?;
            let file = match index {
                0 => format!("{}.json", setting.flag),
                n => format!("{}-{}.json", setting.flag, n + 1),
            };
            values.push(format!("{companion}/{file}"));
            files.push((file, dsl_build::json_text(&document)?.into_bytes()));
        }
        settings.push(Override {
            flag: one.flag.clone(),
            values,
        });
    }
    let has = |flag: &str| given.sections.iter().any(|(f, _)| f == flag);
    let inputs = FitInputs {
        held: has("held-request")
            .then(|| bundle.document("held-request", "parameters to hold (--held-request)"))
            .transpose()?
            .map(serde_json::from_value)
            .transpose()?,
        prior: has("population-prior")
            .then(|| bundle.document("population-prior", "a prior (--population-prior)"))
            .transpose()?,
        events: Some(format!("{companion}/events.json")),
        settings,
    };

    // Everything is made and checked beside the destination, and moved there when it is good.
    let staged = Staged(parent.join(format!(".{stem}.export-{}", std::process::id())));
    let apart = staged.0.join(&companion);
    std::fs::create_dir_all(&apart).with_context(|| format!("create {}", apart.display()))?;
    for (file, bytes) in &files {
        write_file_atomically(&apart.join(file), bytes)?;
    }
    let document = staged.0.join(name);
    let runner = Runner::new(ctx, &document, None, false);
    let text = export_analysis(&bundle.package()?, &inputs, &runner)
        .map_err(|e| anyhow!("{}: {e}", directory.display()))?;
    write_file_atomically(&document, text.as_bytes())?;
    fits_as_recorded(ctx, &bundle, &configuration, &document, &text, &runner)?;

    let destination = parent.join(&companion);
    place(&apart, &destination, overwrite)?;
    write_new(output, text.as_bytes(), overwrite)?;
    ctx.frontend.note(&format!("wrote {}", output.display()));
    ctx.frontend
        .note(&format!("wrote {}", destination.display()));
    for line in left_out(&bundle, &given) {
        ctx.frontend.note(&line);
    }
    Ok(Exit::Success)
}

/// Builds the document and holds the fit it would make to the one the run recorded.
fn fits_as_recorded(
    ctx: &Ctx<'_>,
    bundle: &Recorded,
    configuration: &Value,
    document: &Path,
    text: &str,
    runner: &Runner<'_>,
) -> Result<()> {
    let shown = bundle.directory.display();
    let analysis = analyze_in(text, 1, runner);
    let built = analysis.build(None, runner).map_err(|refusal| {
        let why = match refusal {
            BuildRefusal::Selection(message) => message,
            BuildRefusal::Findings(found) => {
                found.first().map(|d| d.message.clone()).unwrap_or_default()
            }
        };
        anyhow!("{shown}: its document does not build: {why}")
    })?;
    let build = document.with_file_name("build");
    let origin = Origin {
        name: &source_name(document),
        file: document,
        text,
    };
    let mut words = dsl_build::write_directory(&built, &origin, runner, &build, false)?;
    // The machine a fit runs on is no part of what is compared, and this one may have no device.
    let device = words.iter().position(|w| w == "--device");
    if let Some(at) = device {
        words.drain(at..at + 2);
    }
    // A trace goes into a bundle alone; none is written.
    words.extend(["--bundle".into(), build.join("run").display().to_string()]);
    let (fit, policy) = preview::of_fit(&words, ctx.frontend)
        .map_err(|e| anyhow!("{shown}: the fit of its document is refused: {e:#}"))?;
    let recorded: FitConfig = serde_json::from_value(configuration.clone())
        .with_context(|| format!("{shown}: read its configuration"))?;
    let recorded = serde_json::to_value(&recorded)?;
    let differs = |what: &str, path: String| {
        anyhow!(
            "{shown}: the document would not fit as the run did: {what} differs at `{path}`; the \
             run may be of another version of MANTRA. `--model-only` exports the starting model"
        )
    };
    if let Some(path) = difference(&recorded, &fit.configuration, "") {
        return Err(differs("the configuration", path));
    }
    let theirs: RuntimePolicy =
        serde_json::from_slice(&bundle.bytes(&bundle.manifest.runtime_policy.path)?)?;
    let theirs = serde_json::to_value(&theirs)?;
    if let Some(path) = difference(&theirs, &serde_json::to_value(&policy)?, "") {
        return Err(differs("the runtime policy", path));
    }
    Ok(())
}

/// Moves `from` to `to`. A directory in its place is replaced only where it holds the files such an
/// export writes and no other.
fn place(from: &Path, to: &Path, overwrite: bool) -> Result<()> {
    if to.exists() {
        let shown = to.display();
        if !overwrite {
            bail!("{shown} exists; pass --overwrite to replace it");
        }
        let known = |name: &str| {
            let stem = name.strip_suffix(".json").unwrap_or_default();
            let first = stem.trim_end_matches(|c: char| c.is_ascii_digit());
            let first = first.strip_suffix('-').unwrap_or(stem);
            let of = |stem: &str| stem == "events" || FILES.iter().any(|(flag, _)| *flag == stem);
            of(stem) || of(first)
        };
        for entry in std::fs::read_dir(to).with_context(|| format!("read {shown}"))? {
            let name = entry?.file_name().to_string_lossy().into_owned();
            if !known(&name) {
                bail!("{shown} also has {name}, which no export wrote; name another document");
            }
        }
        std::fs::remove_dir_all(to).with_context(|| format!("remove {shown}"))?;
    }
    std::fs::rename(from, to).with_context(|| format!("write {}", to.display()))
}

/// What the run was given that is about that run and in no document.
fn left_out(bundle: &Recorded, given: &Given) -> Vec<String> {
    let mut out = Vec::new();
    let flags: Vec<&str> = given
        .run
        .iter()
        .filter(|w| w.starts_with("--"))
        .map(String::as_str)
        .collect();
    if !flags.is_empty() {
        out.push(format!(
            "left out, since a document says nothing of one run's own files: {}",
            flags.join(", ")
        ));
    }
    if given.sections.iter().any(|(f, _)| f == "model-source") {
        out.push(
            "the run's model was expanded from a model source, which the bundle keeps under \
             authoring/; the document has the model it gave"
                .into(),
        );
    }
    if bundle.of_kind(SOURCE_KIND).next().is_some() {
        out.push(
            "the bundle keeps the document the run was built from; `mantra dsl restore` gives it"
                .into(),
        );
    }
    out
}

/// `mantra dsl export --bundle --model-only`: the starting model, and what is not in its document.
pub(super) fn export_model(ctx: &Ctx<'_>, directory: &Path) -> Result<String> {
    let bundle = Recorded::open(directory)?;
    let text =
        document_of(&bundle.package()?).map_err(|e| anyhow!("{}: {e}", directory.display()))?;
    let results = ["fit_estimates", FIT_STAGE_RESULT_KIND];
    let fitted = results
        .iter()
        .any(|kind| bundle.of_kind(kind).next().is_some());
    if fitted {
        ctx.frontend
            .note("the model the run started from, and not the one it fitted");
    }
    let command = bundle.manifest.environment.cli_args.join(" ");
    ctx.frontend.note(&format!(
        "left out: the events, and everything else the run was given: {command}"
    ));
    Ok(text)
}

/// `mantra dsl restore`: the document a run was built from, as it was.
pub(super) fn restore(
    ctx: &Ctx<'_>,
    directory: &Path,
    output: Option<&Path>,
    with_dependencies: bool,
    overwrite: bool,
) -> Result<Exit> {
    let bundle = Recorded::open(directory)?;
    let Some(source) = bundle.of_kind(SOURCE_KIND).next() else {
        bail!(
            "{} does not keep the document it was built from: a run keeps it only where it is \
             asked to, with `--keep-source`. `mantra dsl export --bundle {}` writes a new document \
             of the same analysis, without the comments and the recipes of the first",
            directory.display(),
            directory.display()
        );
    };
    let bytes = bundle.bytes(&source.path)?;
    let Some(output) = output else {
        let text = String::from_utf8(bytes).context("the document is no text")?;
        ctx.frontend
            .stdout(text.strip_suffix('\n').unwrap_or(&text));
        return Ok(Exit::Success);
    };
    let beside = output.parent().map(Path::to_path_buf).unwrap_or_default();
    let mut files = vec![(output.to_path_buf(), bytes)];
    let dependencies: Vec<&BundleArtifactEntry> = bundle.of_kind(DEPENDENCY_KIND).collect();
    let own = |entry: &BundleArtifactEntry| {
        let inside = entry.path.strip_prefix(TEXT_DIR).unwrap_or(&entry.path);
        inside.trim_start_matches('/').to_string()
    };
    if with_dependencies {
        for entry in &dependencies {
            files.push((beside.join(own(entry)), bundle.bytes(&entry.path)?));
        }
    }
    // All of them or none.
    for (path, _) in &files {
        if path.exists() && !overwrite {
            bail!("{} exists; pass --overwrite to replace it", path.display());
        }
    }
    for (path, bytes) in &files {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("create {}", parent.display()))?;
        }
        write_new(path, bytes, overwrite)?;
        ctx.frontend.note(&format!("wrote {}", path.display()));
    }
    if !with_dependencies && !dependencies.is_empty() {
        let names: Vec<String> = dependencies.iter().map(|d| own(d)).collect();
        ctx.frontend.note(&format!(
            "the bundle also keeps what it is written with, which --with-dependencies writes \
             beside it: {}",
            names.join(", ")
        ));
    }
    for missing in bundle.not_kept()? {
        ctx.frontend.note(&missing);
    }
    Ok(Exit::Success)
}

impl Recorded {
    /// What the document reads that the bundle says it does not have.
    fn not_kept(&self) -> Result<Vec<String>> {
        let Some(entry) = self.artifact(super::build_record::ASSOCIATION) else {
            return Ok(Vec::new());
        };
        let record: Value = serde_json::from_slice(&self.bytes(&entry.path)?)?;
        let missing = record["not_kept"].as_array().into_iter().flatten();
        let word = |v: &Value| v.as_str().unwrap_or("?").to_string();
        Ok(missing
            .map(|m| {
                format!(
                    "the bundle does not keep {}: {}",
                    word(&m["path"]),
                    word(&m["why"])
                )
            })
            .collect())
    }
}

/// The package at `model` with the requests given beside it, as a document.
pub(super) fn export_with(
    model: &Path,
    package: &ModelPackage,
    held: Option<&Path>,
    prior: Option<&Path>,
    runner: &Runner<'_>,
) -> Result<String> {
    let read = |path: &Path| -> Result<Value> {
        let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
        serde_json::from_slice(&bytes).with_context(|| format!("read {}", path.display()))
    };
    let held = held
        .map(|path| {
            let request = serde_json::from_value(read(path)?);
            request.with_context(|| format!("read {}", path.display()))
        })
        .transpose()?;
    let inputs = FitInputs {
        held,
        prior: prior.map(read).transpose()?,
        ..FitInputs::default()
    };
    export_analysis(package, &inputs, runner).map_err(|e| anyhow!("{}: {e}", source_name(model)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_model_text::SETTINGS;
    use serde_json::json;

    #[test]
    fn every_setting_that_names_a_file_has_its_place_in_a_bundle() {
        let files = SETTINGS
            .iter()
            .filter(|s| matches!(s.takes, Takes::File | Takes::Files));
        let named: Vec<&str> = files.map(|s| s.flag).collect();
        let placed: Vec<&str> = FILES.iter().map(|(flag, _)| *flag).collect();
        assert_eq!(named.len(), placed.len());
        assert!(named.iter().all(|flag| placed.contains(flag)), "{named:?}");
        let fields = serde_json::to_value(FitConfig::default()).unwrap();
        // A field that is left out where it is empty is known by being read.
        for (flag, kept) in FILES {
            let Kept::Field(field) = kept else { continue };
            let mut with = fields.clone();
            with[*field] = json!("no such value");
            let read = serde_json::from_value::<FitConfig>(with);
            let why = read.expect_err(flag).to_string();
            assert!(!why.contains("unknown field"), "--{flag}: {why}");
        }
    }
}

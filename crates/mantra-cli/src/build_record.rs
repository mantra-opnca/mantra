//! `mantra fit --build-record` (issue #503, `docs/model-text.md` "What a run keeps of its document"):
//! a run bundle that says which build of which `.mantra` document it fitted.
//!
//! The record is `mantra dsl build`'s own `manifest.json`, kept as it is beside an association that
//! says what this run was given otherwise. With `--keep-source` the document goes in too, with the
//! files it is written with. None of it is read by the fit, and none of it changes a result.

use super::dsl_build::{DocumentRecord, BUILD_MANIFEST_SCHEMA};
use super::dsl_extensions::Modules;
use super::dsl_fit::Given;
use super::{Cli, Command};
use anyhow::{anyhow, bail, Context, Result};
use clap::CommandFactory;
use mantra_api::bundle::{compute_sha256, RunBundleBuilder};
use mantra_api::project::{KEPT_BUILD, KEPT_BUILD_FILE, KEPT_DOCUMENT};
use mantra_macros::LoadedSource;
use mantra_model_text::Override;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};

/// The name of the artifact that says how a run and its build go together, and its form.
pub(super) const ASSOCIATION: &str = "model-text-association";
pub(super) const ASSOCIATION_SCHEMA: &str = "mantra.model-text-association/v1alpha1";
/// The kind of the document itself, and of each file it is written with.
pub(super) const SOURCE_KIND: &str = "model_text_source";
pub(super) const DEPENDENCY_KIND: &str = "model_text_dependency";
/// Where a bundle has them, each by its path from the document's directory.
pub(super) const TEXT_DIR: &str = "authoring/text";

#[derive(Debug, Clone, Default, clap::Args)]
pub(super) struct BuildRecordArgs {
    /// The `manifest.json` of the `mantra dsl build` MODEL is from (issue #503,
    /// `docs/model-text.md`): the bundle then keeps it, and says which settings of this run are not
    /// the build's. Refused unless MODEL, the held parameters and the prior are that build's. It
    /// changes no result, and is refused without `--bundle`. `mantra dsl fit` gives it itself.
    #[arg(long, value_name = "MANIFEST.json")]
    build_record: Option<PathBuf>,
    /// Keeps the `.mantra` document in the bundle too, whole: its comments and the builds that
    /// were not made with it, and the models and Lua modules it is written with. `mantra dsl
    /// restore` gives it back.
    #[arg(long)]
    keep_source: bool,
}

/// What is read of a build's manifest.
#[derive(Debug, Deserialize)]
struct Manifest {
    schema_version: String,
    document: DocumentRecord,
    build: BTreeMap<String, Value>,
    build_inputs: Vec<BTreeMap<String, Value>>,
    artifacts: Vec<Built>,
    fit_inputs: Vec<BTreeMap<String, Value>>,
    fit_command: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct Built {
    path: String,
    sha256: String,
    used_by: Vec<UsedBy>,
}

#[derive(Debug, Deserialize)]
struct UsedBy {
    argument: String,
}

/// How a run and the build it fitted go together.
#[derive(Debug, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct Association {
    schema_version: &'static str,
    document: DocumentRecord,
    /// The build's name; `base` for the model as written.
    build: String,
    /// Of the build's manifest.
    build_record_sha256: String,
    /// The settings that are not as the build has them. Empty where the run is the build's own fit.
    overrides: Vec<Changed>,
    /// Whether the document itself is in the bundle.
    source_kept: bool,
    /// What the document reads that is not beside it in the bundle, where it is kept.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    not_kept: Vec<NotKept>,
}

/// A setting a run was given otherwise.
#[derive(Debug, PartialEq, Serialize, JsonSchema)]
struct Changed {
    flag: String,
    /// What the build's own fit gives it, none where it leaves it alone.
    build: Option<Vec<String>>,
    run: Option<Vec<String>>,
}

#[derive(Debug, Serialize, JsonSchema)]
struct NotKept {
    path: String,
    why: String,
}

/// What goes into the bundle.
pub(super) struct BuildRecordFiles {
    association: Vec<u8>,
    manifest: Vec<u8>,
    /// The files of the build, by the manifest's paths, that are no input of the run: what a
    /// project needs to record how the model came to be.
    build: Vec<(String, Vec<u8>)>,
    /// The document first. Each by its path from the document's directory.
    texts: Vec<(String, Vec<u8>)>,
}

fn read(path: &Path) -> Result<Vec<u8>> {
    std::fs::read(path).with_context(|| format!("read {}", path.display()))
}

/// The settings of a fit by their flags, out of its words.
fn settings(words: &[String]) -> Result<Vec<Override>> {
    let mut root = Cli::command();
    root.build();
    // A build's command says nothing of a bundle, and a setting may go only with one.
    let bundle = ["--bundle", "RUN"].map(String::from);
    let names_one = words
        .iter()
        .any(|w| w == "--bundle" || w.starts_with("--bundle="));
    let words = words.iter().chain(bundle.iter().filter(|_| !names_one));
    let matches = root
        .clone()
        .try_get_matches_from(words)
        .map_err(|e| anyhow!("{}", e.to_string().trim_end()))?;
    let fit = matches
        .subcommand_matches("fit")
        .ok_or_else(|| anyhow!("its command is no `mantra fit`"))?;
    Ok(Given::of_fit(root.find_subcommand("fit").expect("MANTRA fits"), fit)?.settings)
}

/// What `run` gives otherwise than `build`.
fn changes(build: &[Override], run: &[Override]) -> Vec<Changed> {
    let of = |all: &[Override], flag: &str| {
        let found = all.iter().find(|o| o.flag == flag);
        found.map(|o| o.values.clone())
    };
    let mut flags: Vec<&str> = Vec::new();
    for one in build.iter().chain(run) {
        if !flags.contains(&one.flag.as_str()) {
            flags.push(&one.flag);
        }
    }
    let changed = flags.into_iter().map(|flag| Changed {
        flag: format!("--{flag}"),
        build: of(build, flag),
        run: of(run, flag),
    });
    changed.filter(|c| c.build != c.run).collect()
}

impl BuildRecordFiles {
    /// The record `command` names, refused unless the command's inputs are that build's. `words` are
    /// the command's own.
    pub(super) fn for_command(
        command: &Command,
        words: &[String],
        recorded: bool,
    ) -> Result<Option<Self>> {
        let Command::Fit { model, args, .. } = command else {
            return Ok(None);
        };
        let Some(path) = &args.build_record.build_record else {
            if args.build_record.keep_source {
                bail!("--keep-source keeps the document of --build-record, which is not given");
            }
            return Ok(None);
        };
        if args.bundle.is_none() && !recorded {
            bail!("--build-record goes into the run's bundle, and this run writes none: add `--bundle DIR`");
        }
        let shown = path.display();
        let bytes = read(path)?;
        let manifest: Manifest = serde_json::from_slice(&bytes)
            .with_context(|| format!("--build-record {shown}: this is no manifest of a build"))?;
        if manifest.schema_version != BUILD_MANIFEST_SCHEMA {
            bail!(
                "--build-record {shown} is `{}`, and the manifest of a build is \
                 `{BUILD_MANIFEST_SCHEMA}`",
                manifest.schema_version
            );
        }
        for (argument, given, what) in [
            ("MODEL", Some(model), "MODEL"),
            (
                "--held-request",
                args.held_request.as_ref(),
                "--held-request",
            ),
            (
                "--population-prior",
                args.population_prior.as_ref(),
                "--population-prior",
            ),
        ] {
            let used = |a: &&Built| a.used_by.iter().any(|u| u.argument == argument);
            let theirs = manifest.artifacts.iter().find(used).map(|a| &a.sha256);
            let ours = given.map(|path| read(path)).transpose()?;
            let ours = ours.as_deref().map(compute_sha256);
            if theirs != ours.as_ref() {
                let why = match (theirs, given) {
                    (Some(_), None) => {
                        format!("the build has one for {what}, and this run has none")
                    }
                    (None, Some(path)) => {
                        format!(
                            "the build has none for {what}, and this run has {}",
                            path.display()
                        )
                    }
                    (_, path) => format!(
                        "{} is not the file the build wrote for {what}",
                        path.map(|p| p.display().to_string()).unwrap_or_default()
                    ),
                };
                bail!("--build-record {shown}: this run is not of that build: {why}");
            }
        }
        let build =
            settings(&manifest.fit_command).map_err(|e| anyhow!("--build-record {shown}: {e}"))?;
        let directory = path.parent().unwrap_or(Path::new(""));
        let mut files = Vec::new();
        for file in &manifest.artifacts {
            mantra_api::bundle::safe_relative_path(&file.path)
                .map_err(|why| anyhow!("--build-record {shown}: the file `{}` {why}", file.path))?;
            let bytes = read(&directory.join(&file.path))?;
            if compute_sha256(&bytes) != file.sha256 {
                bail!(
                    "--build-record {shown}: {} is not the file the build wrote",
                    file.path
                );
            }
            files.push((file.path.clone(), bytes));
        }
        let mut kept = Keep::default();
        if args.build_record.keep_source {
            kept.document(&manifest)
                .map_err(|e| anyhow!("--keep-source: {e:#}"))?;
        }
        let association = Association {
            schema_version: ASSOCIATION_SCHEMA,
            build: manifest.build["name"].as_str().unwrap_or_default().into(),
            build_record_sha256: compute_sha256(&bytes),
            overrides: changes(&build, &settings(words)?),
            source_kept: args.build_record.keep_source,
            not_kept: kept.missing,
            document: manifest.document,
        };
        Ok(Some(Self {
            association: serde_json::to_vec_pretty(&association)?,
            manifest: bytes,
            build: files,
            texts: kept.files,
        }))
    }

    pub(super) fn attach(&self, builder: RunBundleBuilder) -> RunBundleBuilder {
        let builder = builder
            .with_artifact(
                ASSOCIATION,
                "authoring/model-text-association.json",
                "model_text_association",
                self.association.clone(),
            )
            .with_artifact(
                KEPT_BUILD,
                "authoring/model-text-build/manifest.json",
                "model_text_build",
                self.manifest.clone(),
            );
        let builder = self.build.iter().fold(builder, |builder, (path, bytes)| {
            builder.with_artifact(
                format!("{KEPT_BUILD_FILE}{path}"),
                format!("authoring/model-text-build/{path}"),
                "model_text_build_file",
                bytes.clone(),
            )
        });
        let texts = self.texts.iter().enumerate();
        texts.fold(builder, |builder, (i, (path, bytes))| {
            let (name, kind) = match i {
                0 => (KEPT_DOCUMENT.to_string(), SOURCE_KIND),
                _ => (format!("model-text-dependency:{path}"), DEPENDENCY_KIND),
            };
            builder.with_artifact(name, format!("{TEXT_DIR}/{path}"), kind, bytes.clone())
        })
    }
}

/// The document and the files beside it that a bundle can hold, and what it cannot.
#[derive(Default)]
struct Keep {
    files: Vec<(String, Vec<u8>)>,
    missing: Vec<NotKept>,
}

impl Keep {
    fn document(&mut self, manifest: &Manifest) -> Result<()> {
        let path = Path::new(&manifest.document.path);
        let bytes = read(path)?;
        if compute_sha256(&bytes) != manifest.document.sha256 {
            bail!(
                "{} has changed since the build was made; build it again",
                path.display()
            );
        }
        let text = String::from_utf8_lossy(&bytes).into_owned();
        let name = path
            .file_name()
            .ok_or_else(|| anyhow!("{} names no file", path.display()))?;
        self.files.push((name.to_string_lossy().into(), bytes));
        let directory = path.parent().map(Path::to_path_buf).unwrap_or_default();
        for input in &manifest.build_inputs {
            let word = |key: &str| input.get(key).and_then(Value::as_str).unwrap_or_default();
            match word("role") {
                "model_source" => {
                    let source = directory.join(word("path"));
                    let loaded = LoadedSource::load(&source).map_err(|e| anyhow!("{e}"))?;
                    let of = Path::new(word("path")).parent().unwrap_or(Path::new(""));
                    for file in loaded.files() {
                        self.file(&of.join(&file.path), file.bytes);
                    }
                }
                "child_model" => {
                    let child = Path::new(word("path"));
                    let bytes = read(&directory.join(child))?;
                    if compute_sha256(&bytes) != word("sha256") {
                        bail!("{} has changed since the build was made", child.display());
                    }
                    if child.extension().is_some_and(|e| e == "mantra") {
                        self.missing.push(NotKept {
                            path: format!("what {} reads in turn", child.display()),
                            why: "only the files the document itself names are kept".into(),
                        });
                    }
                    self.file(child, bytes);
                }
                _ => self.data(word("path"), "the events a recipe read are data"),
            }
        }
        for input in &manifest.fit_inputs {
            if let Some(path) = input.get("path").and_then(Value::as_str) {
                let why = "the bundle has what the run read of it among the run's own inputs";
                self.data(path, why);
            }
        }
        // The project's configuration, its lock and the modules the document names.
        let modules = Modules::of(&directory, false);
        let files = modules
            .files(|id| text.contains(id))
            .map_err(|e| anyhow!("{e}"))?;
        let here = |path: &Path| path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
        let root = here(match directory.as_os_str().is_empty() {
            true => Path::new("."),
            false => &directory,
        });
        for file in files {
            let bytes = read(&file)?;
            let real = here(&file);
            self.file(real.strip_prefix(&root).unwrap_or(&real), bytes);
        }
        Ok(())
    }

    fn data(&mut self, path: &str, why: &str) {
        if !self.missing.iter().any(|m| m.path == path) {
            self.missing.push(NotKept {
                path: path.into(),
                why: why.into(),
            });
        }
    }

    /// Keeps a file by its path from the document's directory, where it has one.
    fn file(&mut self, path: &Path, bytes: Vec<u8>) {
        let parts = path.components().filter(|c| *c != Component::CurDir);
        let inside = path
            .components()
            .all(|c| matches!(c, Component::Normal(_) | Component::CurDir));
        if !inside {
            let why = "it is not under the document's directory";
            return self.data(&path.display().to_string(), why);
        }
        let names: Vec<_> = parts.map(|c| c.as_os_str().to_string_lossy()).collect();
        let name = names.join("/");
        if !self.files.iter().any(|(known, _)| *known == name) {
            self.files.push((name, bytes));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_setting_given_otherwise_is_a_change_and_one_given_alike_is_none() {
        let of = |flag: &str, value: &str| Override {
            flag: flag.into(),
            values: vec![value.into()],
        };
        let build = [of("max-iterations", "5"), of("optimizer", "bfgs")];
        let run = [
            of("optimizer", "rtr"),
            of("threads", "2"),
            of("max-iterations", "5"),
        ];
        let said = changes(&build, &run);
        let one = |flag: &str, build: Option<&str>, run: Option<&str>| Changed {
            flag: flag.into(),
            build: build.map(|v| vec![v.into()]),
            run: run.map(|v| vec![v.into()]),
        };
        assert_eq!(
            said,
            [
                one("--optimizer", Some("bfgs"), Some("rtr")),
                one("--threads", None, Some("2"))
            ]
        );
    }

    #[test]
    fn only_a_file_under_the_documents_directory_is_kept() {
        let mut keep = Keep::default();
        keep.file(Path::new("./models/pk.json"), vec![1]);
        keep.file(Path::new("models/pk.json"), vec![1]);
        keep.file(Path::new("../pk.json"), vec![1]);
        keep.file(Path::new("/pk.json"), vec![1]);
        assert_eq!(keep.files, [("models/pk.json".to_string(), vec![1])]);
        let missing: Vec<_> = keep.missing.iter().map(|m| m.path.as_str()).collect();
        assert_eq!(missing, ["../pk.json", "/pk.json"]);
    }
}

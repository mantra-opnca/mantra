//! Revisions of a build of a `.mantra` document (issue #503, `docs/project-contract.md` section 5):
//! the model as written, and what each recipe made of it, read from the directory `mantra dsl build`
//! wrote or from the bundle of a run that keeps it. Nothing is built here, and only the models on
//! the way to the build that was made are recorded: a document's other builds are no revisions.

use crate::identity::Digest;
use crate::layout::REVISIONS_DIR;
use crate::manifests::ModelRevision;
use crate::provenance::{Capture, ComposedSource, CompositionObjects, Derivation};
use crate::register::{register_built, Recorder};
use crate::store::{Store, StoreError};
use crate::transform::{diff, normalized_package, TransformOperation};
use mantra_interop::bundle::compute_sha256;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

type Result<T> = std::result::Result<T, StoreError>;

/// The manifest `mantra dsl build --out-dir` writes.
pub const BUILD_MANIFEST_SCHEMA: &str = "mantra.model-text-build/v1alpha1";

/// What `mantra project add-build` prints.
pub const REGISTERED_BUILD_SCHEMA: &str = "mantra.registered-build/v1alpha1";

/// What a revision keeps of the build it is from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BuildOrigin {
    /// The manifest of the build that first gave this model here.
    pub record: Digest,
    /// SHA-256 of the document it was made from.
    pub document_sha256: String,
    /// The document itself, where it was given.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub document: Option<Digest>,
    /// The build's name in that document: a label, and no identity.
    pub build: String,
    /// The recipe that made this model of the one it is derived from. None for the model as written.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recipe: Option<String>,
    /// What the recipe wrote about its work.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub report: Option<Digest>,
    /// SHA-256 of the events the recipe read to make the model. What a fit reads is the analysis's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub construction_data: Option<String>,
}

impl BuildOrigin {
    /// The store objects it names.
    pub fn objects(&self) -> Vec<&Digest> {
        let optional = self.document.iter().chain(&self.report);
        std::iter::once(&self.record).chain(optional).collect()
    }
}

/// How the model of a build came to be, in its manifest.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BuildDerivation {
    /// The file of the model as written: the model itself where no recipe ran.
    pub written: String,
    /// The models it was composed of, by their names there; the composition and what flattening
    /// recorded are the files of those roles.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub children: BTreeMap<String, String>,
    /// What each recipe did, in the order they ran.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub recipes: Vec<RecipeStep>,
}

/// One recipe: the model it was given and the model it made, each a file beside the manifest.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RecipeStep {
    /// Its section.
    pub section: String,
    pub given: String,
    pub made: String,
    /// The authoring operations it is, where it is made of them alone.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub operations: Vec<TransformOperation>,
    /// Its report's file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub report: Option<String>,
    /// SHA-256 of the events it read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub events_sha256: Option<String>,
}

/// The part of a build's manifest a project reads.
#[derive(Debug, Deserialize)]
struct Manifest {
    schema_version: String,
    document: Document,
    build: Build,
    artifacts: Vec<File>,
    derivation: Option<BuildDerivation>,
}

#[derive(Debug, Deserialize)]
struct Document {
    sha256: String,
}

#[derive(Debug, Deserialize)]
struct Build {
    name: String,
}

#[derive(Debug, Deserialize)]
struct File {
    role: String,
    path: String,
    sha256: String,
}

/// A build as its files.
#[derive(Debug, Clone, Default)]
pub struct BuildFiles {
    pub manifest: Vec<u8>,
    /// The files the manifest lists, by its paths.
    pub files: BTreeMap<String, Vec<u8>>,
    /// The document, where it is at hand.
    pub document: Option<Vec<u8>>,
}

/// Which revision the model as written is, where the caller says so.
#[derive(Debug, Clone, Copy, Default)]
pub enum WrittenModel<'a> {
    /// The one the project has of this model as written, or a new root.
    #[default]
    Found,
    /// This revision, which must hold the same bytes.
    Is(&'a str),
    /// An edit of this revision: the caller says so, and no name or hash is read as saying it.
    Revises(&'a str),
}

/// One revision of a build.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RegisteredModel {
    pub revision_id: String,
    /// `created`, `transformed_from` and so on.
    pub derivation: String,
    /// The recipe that made it; none for the model as written and the models it is composed of.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recipe: Option<String>,
    /// Whether the project had it already.
    pub known: bool,
}

/// What registering a build recorded.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra registered build")]
pub struct RegisteredBuild {
    /// Always `mantra.registered-build/v1alpha1`.
    pub schema_version: String,
    pub project_id: String,
    pub build: String,
    /// Every revision of the build, each after what it is derived from.
    pub revisions: Vec<RegisteredModel>,
    /// The revision of the build's own model.
    pub revision_id: String,
}

fn invalid(message: impl Into<String>) -> StoreError {
    StoreError::Invalid(message.into())
}

/// A revision the project has of the same model, made the same way of the same revisions. The labels
/// of a document are no part of it: a build renamed gives the revision it gave.
fn known(
    store: &Store,
    bytes: &[u8],
    derivation: &Derivation,
    origin: &BuildOrigin,
) -> Result<Option<ModelRevision>> {
    let digest = Digest::of_bytes(bytes);
    let operations = |d: &Derivation| match d {
        Derivation::TransformedFrom { operations, .. } => operations.clone(),
        _ => Vec::new(),
    };
    let mut found: Option<ModelRevision> = None;
    for id in store.list_ids(REVISIONS_DIR)? {
        let held = store.revision(&id)?;
        let data = held
            .built
            .as_ref()
            .and_then(|b| b.construction_data.as_ref());
        let same = held.model.digest == digest
            && held.derivation.kind() == derivation.kind()
            && held.derivation.sources() == derivation.sources()
            && operations(&held.derivation) == operations(derivation)
            && data == origin.construction_data.as_ref();
        let earlier = |f: &ModelRevision| held.recorded_at < f.recorded_at;
        if same && found.as_ref().is_none_or(earlier) {
            found = Some(held);
        }
    }
    Ok(found)
}

/// The revision the model as written already is: one that was created with these bytes, or that a
/// document's model as written was. Two that differ in where they come from are not chosen between.
fn written_already(store: &Store, bytes: &[u8], document: &str) -> Result<Option<ModelRevision>> {
    let digest = Digest::of_bytes(bytes);
    let mut found = Vec::new();
    for id in store.list_ids(REVISIONS_DIR)? {
        let held = store.revision(&id)?;
        let written = matches!(held.derivation, Derivation::Created)
            || held.built.as_ref().is_some_and(|b| b.recipe.is_none());
        if held.model.digest == digest && written {
            found.push(held);
        }
    }
    found.sort_by(|a, b| a.recorded_at.cmp(&b.recorded_at));
    let of_document = |r: &&ModelRevision| {
        r.built
            .as_ref()
            .is_some_and(|b| b.document_sha256 == document)
    };
    if let Some(own) = found.iter().find(of_document) {
        return Ok(Some(own.clone()));
    }
    if found.len() > 1 {
        let ids: Vec<&str> = found.iter().map(|r| r.revision_id.as_str()).collect();
        return Err(invalid(format!(
            "{} revisions hold the model as written, each with a history of its own ({}); say which \
             it is with --base",
            ids.len(),
            ids.join(", ")
        )));
    }
    Ok(found.pop())
}

impl BuildFiles {
    /// The build in a directory of `mantra dsl build`. The document is taken along where the
    /// manifest's path still leads to the bytes it was built from.
    pub fn read(directory: &std::path::Path) -> Result<Self> {
        let read = |path: std::path::PathBuf| {
            std::fs::read(&path).map_err(|error| StoreError::Io { path, error })
        };
        let bytes = read(directory.join("manifest.json"))?;
        let manifest = parse(&bytes)?;
        let mut files = BTreeMap::new();
        for file in &manifest.artifacts {
            crate::run_record::safe_relative_path(&file.path)
                .map_err(|why| invalid(format!("the build's file `{}` {why}", file.path)))?;
            files.insert(file.path.clone(), read(directory.join(&file.path))?);
        }
        let path = serde_json::from_slice::<serde_json::Value>(&bytes)
            .ok()
            .and_then(|m| m["document"]["path"].as_str().map(String::from));
        let document = path.and_then(|path| std::fs::read(path).ok());
        Ok(Self {
            document: document.filter(|d| compute_sha256(d) == manifest.document.sha256),
            manifest: bytes,
            files,
        })
    }
}

fn parse(bytes: &[u8]) -> Result<Manifest> {
    let manifest: Manifest = serde_json::from_slice(bytes)
        .map_err(|e| invalid(format!("this is no manifest of a build: {e}")))?;
    if manifest.schema_version != BUILD_MANIFEST_SCHEMA {
        return Err(invalid(format!(
            "the build's manifest is `{}`, and this MANTRA reads {BUILD_MANIFEST_SCHEMA}",
            manifest.schema_version
        )));
    }
    Ok(manifest)
}

/// Records the revisions of a build, each `known` one once, and gives them in order. Every file is
/// held to the manifest's digest before anything is written.
pub fn register_build(
    store: &Store,
    build: &BuildFiles,
    written: WrittenModel<'_>,
    recorder: &Recorder,
) -> Result<(ModelRevision, RegisteredBuild)> {
    // Holds off a collection until what this reads is named by what it writes.
    let _guard = store.publication_guard()?;
    let manifest = parse(&build.manifest)?;
    let derivation = manifest.derivation.ok_or_else(|| {
        invalid("the build's manifest does not say how its model was made; build it again")
    })?;
    let file = |path: &str| -> Result<&[u8]> {
        let listed = manifest.artifacts.iter().find(|f| f.path == path);
        let listed = listed.ok_or_else(|| invalid(format!("the build lists no file `{path}`")))?;
        let bytes = build
            .files
            .get(path)
            .ok_or_else(|| invalid(format!("the build's file `{path}` is not here")))?;
        if compute_sha256(bytes) != listed.sha256 {
            return Err(invalid(format!(
                "the build's file `{path}` is not the one its manifest lists"
            )));
        }
        Ok(bytes)
    };
    let role = |role: &str| -> Result<&[u8]> {
        let listed = manifest.artifacts.iter().find(|f| f.role == role);
        let listed = listed.ok_or_else(|| invalid(format!("the build has no `{role}` file")))?;
        file(&listed.path)
    };
    if let Some(document) = &build.document {
        if compute_sha256(document) != manifest.document.sha256 {
            return Err(invalid(
                "the document is not the one the build was made from",
            ));
        }
    }
    // Every file first, so that a build with one missing records nothing.
    let model = role("model")?;
    let mut made = file(&derivation.written)?;
    for child in derivation.children.values() {
        file(child)?;
    }
    for step in &derivation.recipes {
        if file(&step.given)? != made {
            return Err(invalid(format!(
                "`{}` is not given the model made before it",
                step.section
            )));
        }
        made = file(&step.made)?;
        step.report.as_deref().map(file).transpose()?;
    }
    if made != model {
        return Err(invalid("the last model the build made is not its model"));
    }

    let origin = BuildOrigin {
        record: store.publish_object(&build.manifest)?,
        document_sha256: manifest.document.sha256.clone(),
        document: match &build.document {
            Some(bytes) => Some(store.publish_object(bytes)?),
            None => None,
        },
        build: manifest.build.name.clone(),
        recipe: None,
        report: None,
        construction_data: None,
    };
    let mut listed = Vec::new();
    let mut record = |revision: &ModelRevision, recipe: Option<&str>, known: bool| {
        listed.push(RegisteredModel {
            revision_id: revision.revision_id.clone(),
            derivation: revision.derivation.kind().into(),
            recipe: recipe.map(String::from),
            known,
        });
    };
    let register = |bytes: &[u8], derivation: Derivation, capture: Capture, origin: BuildOrigin| {
        if let Some(held) = known(store, bytes, &derivation, &origin)? {
            return Ok((held, true));
        }
        register_built(store, bytes, derivation, capture, Some(origin), recorder)
            .map(|revision| (revision, false))
    };
    let changes = |before: &[u8], after: &[u8]| {
        let of = |bytes| normalized_package(bytes).ok();
        Some(diff(&of(before)?, &of(after)?))
    };

    let as_written = file(&derivation.written)?;
    let (mut revision, mut known_already) = match written {
        WrittenModel::Is(id) => {
            let held = store.revision(id)?;
            if held.model.digest != Digest::of_bytes(as_written) {
                return Err(invalid(format!(
                    "{id} is not the model as written: it holds other bytes"
                )));
            }
            (held, true)
        }
        WrittenModel::Revises(id) => {
            let held = store.revision(id)?;
            if held.model.digest == Digest::of_bytes(as_written) {
                // The model is unchanged, so there is no edit to record.
                (held, true)
            } else {
                let before = store.read_object(&held.model.digest)?;
                let derivation = Derivation::TransformedFrom {
                    source: held.revision_id,
                    operations: Vec::new(),
                    diff: changes(&before, as_written),
                };
                register(as_written, derivation, Capture::Asserted, origin.clone())?
            }
        }
        WrittenModel::Found if !derivation.children.is_empty() => {
            let (sources, composition) = composed(
                store,
                &derivation,
                &file,
                &role,
                &register,
                &origin,
                &mut record,
            )?;
            let derivation = Derivation::ComposedFrom {
                sources,
                composition: Some(composition),
            };
            register(as_written, derivation, Capture::Recorded, origin.clone())?
        }
        WrittenModel::Found => {
            match written_already(store, as_written, &manifest.document.sha256)? {
                Some(held) => (held, true),
                None => register(
                    as_written,
                    Derivation::Created,
                    Capture::Recorded,
                    origin.clone(),
                )?,
            }
        }
    };
    record(&revision, None, known_already);
    for step in &derivation.recipes {
        let (given, made) = (file(&step.given)?, file(&step.made)?);
        let derivation = Derivation::TransformedFrom {
            source: revision.revision_id.clone(),
            operations: step.operations.clone(),
            diff: changes(given, made),
        };
        let report = step.report.as_deref().map(file).transpose()?;
        let origin = BuildOrigin {
            recipe: Some(step.section.clone()),
            report: report
                .map(|bytes| store.publish_object(bytes))
                .transpose()?,
            construction_data: step.events_sha256.clone(),
            ..origin.clone()
        };
        (revision, known_already) = register(made, derivation, Capture::Recorded, origin)?;
        record(&revision, Some(&step.section), known_already);
    }
    let registered = RegisteredBuild {
        schema_version: REGISTERED_BUILD_SCHEMA.into(),
        project_id: store.project().project_id.clone(),
        build: manifest.build.name,
        revisions: listed,
        revision_id: revision.revision_id.clone(),
    };
    Ok((revision, registered))
}

/// The revisions a composition is made of, and its two documents as objects.
#[allow(clippy::type_complexity)]
fn composed<'f>(
    store: &Store,
    derivation: &BuildDerivation,
    file: &dyn Fn(&str) -> Result<&'f [u8]>,
    role: &dyn Fn(&str) -> Result<&'f [u8]>,
    register: &dyn Fn(&[u8], Derivation, Capture, BuildOrigin) -> Result<(ModelRevision, bool)>,
    origin: &BuildOrigin,
    record: &mut dyn FnMut(&ModelRevision, Option<&str>, bool),
) -> Result<(Vec<ComposedSource>, CompositionObjects)> {
    let (document, flattening) = (role("composition")?, role("composition_record")?);
    let parsed: mantra_model::composition::flatten::CompositionRecord =
        serde_json::from_slice(flattening)
            .map_err(|e| invalid(format!("the build's composition record: {e}")))?;
    let mut sources = Vec::new();
    for child in &parsed.children {
        let path = derivation
            .children
            .get(&child.namespace)
            .ok_or_else(|| invalid(format!("the build has no model for `{}`", child.namespace)))?;
        let bytes = file(path)?;
        let (revision, known) = match written_already(store, bytes, &origin.document_sha256)? {
            Some(held) => (held, true),
            None => register(
                bytes,
                Derivation::Created,
                // Where the file came from is not said, only that the document names it.
                Capture::Unknown,
                origin.clone(),
            )?,
        };
        record(&revision, None, known);
        sources.push(ComposedSource {
            source: revision.revision_id,
            components: crate::authoring::component_ids(bytes)?,
            mappings: child.ids.clone(),
        });
    }
    let objects = CompositionObjects {
        document: store.publish_object(document)?,
        record: store.publish_object(flattening)?,
    };
    Ok((sources, objects))
}

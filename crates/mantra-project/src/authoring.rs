//! Revisions authored through MANTRA (issue #274, workflows 2, 3 and 9): a transformation of one
//! revision, a composition of several, and an import whose history is unknown. Each writes a
//! complete package and records how it came to be; none needs its ancestors to open.

use crate::identity::Digest;
use crate::manifests::ModelRevision;
use crate::provenance::{Capture, ComposedSource, CompositionObjects, Derivation};
use crate::register::{register_model, Recorder};
use crate::store::{Store, StoreError};
use crate::transform::{apply_operations, TransformOperation};
use std::collections::BTreeMap;

type Result<T> = std::result::Result<T, StoreError>;

/// The package bytes of a revision, read from the store and checked against their digest.
pub fn revision_bytes(store: &Store, revision: &ModelRevision) -> Result<Vec<u8>> {
    store.read_object(&revision.model.digest)
}

/// The ids of a package's structural components.
pub(crate) fn component_ids(bytes: &[u8]) -> Result<Vec<String>> {
    let package = mantra_model::load_model_package(bytes)
        .map_err(|e| StoreError::Invalid(format!("model package: {e}")))?
        .package;
    Ok(components_of(&package))
}

fn components_of(package: &mantra_model::ModelPackage) -> Vec<String> {
    let components = package.scientific_model.components.iter();
    let id = |c| {
        serde_json::to_value(c).ok()?["id"]
            .as_str()
            .map(String::from)
    };
    components.filter_map(id).collect()
}

/// Applies `operations` to `source` and records the result as `transformed_from` it, with the
/// operations and the structural diff, `capture: recorded`. A list that changes nothing, or a
/// result that does not compile, is refused and nothing is written.
pub fn transform_model(
    store: &Store,
    source: &str,
    operations: Vec<TransformOperation>,
    note: Option<String>,
    recorder: &Recorder,
) -> Result<ModelRevision> {
    let source_revision = store.revision(source)?;
    let bytes = revision_bytes(store, &source_revision)?;
    let transformed =
        apply_operations(&bytes, &operations).map_err(|e| StoreError::Invalid(e.to_string()))?;
    register_model(
        store,
        &transformed.bytes,
        Derivation::TransformedFrom {
            source: source_revision.revision_id,
            operations,
            diff: Some(transformed.diff),
        },
        Capture::Recorded,
        note,
        recorder,
    )
}

/// Flattens the composition document `composition` over the children's revisions (namespace to
/// revision id) with `mantra_model`'s flattener, and records the flattened package as
/// `composed_from` every child, each with its structural component and the flattener's map from
/// its own ids to the composite's. The document and the flattening record are kept as objects.
/// Children are named by revision, so no semantic hash is looked up; the flattener still checks
/// each child against the hash the document pins.
pub fn compose_models(
    store: &Store,
    composition: &[u8],
    children: &BTreeMap<String, String>,
    note: Option<String>,
    recorder: &Recorder,
) -> Result<ModelRevision> {
    // Holds off a collection until what this reads is named by what it writes.
    let _guard = store.publication_guard()?;
    use mantra_model::composition::document::ModelComposition;
    let document: ModelComposition = serde_json::from_slice(composition)
        .map_err(|e| StoreError::Invalid(format!("composition document: {e}")))?;
    let mut packages = BTreeMap::new();
    let mut revisions = BTreeMap::new();
    for (namespace, id) in children {
        let revision = store.revision(id)?;
        let bytes = revision_bytes(store, &revision)?;
        let package = mantra_model::load_model_package(&bytes)
            .map_err(|e| StoreError::Invalid(format!("child {namespace} ({id}): {e}")))?
            .package;
        packages.insert(namespace.clone(), package);
        revisions.insert(namespace.clone(), revision);
    }
    let flattened = mantra_model::composition::flatten::flatten(&document, &packages)
        .map_err(|e| StoreError::Invalid(format!("the composition does not flatten: {e}")))?;
    let mut model_bytes = serde_json::to_vec_pretty(&flattened.package)
        .map_err(|e| StoreError::Invalid(e.to_string()))?;
    model_bytes.push(b'\n');
    let mut record_bytes = serde_json::to_vec_pretty(&flattened.record)
        .map_err(|e| StoreError::Invalid(e.to_string()))?;
    record_bytes.push(b'\n');
    let mut sources = Vec::new();
    for child in &flattened.record.children {
        let revision = &revisions[&child.namespace];
        let components = components_of(&packages[&child.namespace]);
        sources.push(ComposedSource {
            source: revision.revision_id.clone(),
            components,
            mappings: child.ids.clone(),
        });
    }
    let document_digest = store.publish_object(composition)?;
    let record_digest = store.publish_object(&record_bytes)?;
    register_model(
        store,
        &model_bytes,
        Derivation::ComposedFrom {
            sources,
            composition: Some(CompositionObjects {
                document: document_digest,
                record: record_digest,
            }),
        },
        Capture::Recorded,
        note,
        recorder,
    )
}

/// Records a model brought in from outside with unknown history: the package as a revision
/// `imported_from` the source artifact (a legacy control stream, a hand translation's
/// original), through `adapter`, which says how it was translated (`unrecorded` where nobody
/// knows). The source and any certificate are kept as objects; no ancestor is invented.
pub fn import_model(
    store: &Store,
    model_bytes: &[u8],
    source: &[u8],
    adapter: &str,
    certificate: Option<&[u8]>,
    note: Option<String>,
    recorder: &Recorder,
) -> Result<ModelRevision> {
    // Holds off a collection until what this reads is named by what it writes.
    let _guard = store.publication_guard()?;
    if adapter.trim().is_empty() {
        return Err(StoreError::Invalid(
            "an import names its adapter (`unrecorded` where it is not known)".into(),
        ));
    }
    let source_digest = store.publish_object(source)?;
    let mut retained: Vec<Digest> = vec![source_digest.clone()];
    let certificate_digest = match certificate {
        Some(bytes) => {
            let digest = store.publish_object(bytes)?;
            retained.push(digest.clone());
            Some(digest.hex)
        }
        None => None,
    };
    register_model(
        store,
        model_bytes,
        Derivation::ImportedFrom {
            source_digest: source_digest.hex,
            adapter: adapter.to_string(),
            certificate_digest,
            retained,
        },
        Capture::Unknown,
        note,
        recorder,
    )
}

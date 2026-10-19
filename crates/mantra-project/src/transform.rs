//! Concise, recorded transformations of a model revision (issue #274, workflow 2). The vocabulary,
//! the diff and the application live in `mantra-authoring` (issue #59), where `mantra model`
//! applies the same operations to a file; a revision applies them under [`Gate::Compile`]: the
//! result is loaded and compiled before anything is registered, and an operation whose result
//! does not compile is refused by name, nothing written. The revision records the operations and
//! a structural diff, so opening it never replays them (`docs/project-contract.md` section 5).

pub use mantra_authoring::{
    diff, ChangeKind, CovariateForm, DiffEntry, Gate, ModelDiff, NewParameter, TransformError,
    TransformOperation, Transformed,
};

/// Applies `operations` to the package `source` under [`Gate::Compile`].
pub fn apply_operations(
    source: &[u8],
    operations: &[TransformOperation],
) -> std::result::Result<Transformed, TransformError> {
    mantra_authoring::apply_operations(source, operations, Gate::Compile)
}

/// The package document as MANTRA writes it, loaded and compiled: both sides of a revision's diff
/// are in this form.
pub fn normalized_package(bytes: &[u8]) -> std::result::Result<serde_json::Value, TransformError> {
    mantra_authoring::package_document(bytes, Gate::Compile)
}

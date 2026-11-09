//! Where a project store puts things (`store` is the store itself).

pub const PROJECT_FILE: &str = "project.json";
pub const REFS_FILE: &str = "refs.json";
pub const LOCK_FILE: &str = "lock";
/// The collection lock: shared by every publication, export and materialization, taken
/// exclusively by garbage collection (`docs/project-contract.md` section 18).
pub const COLLECTION_LOCK_FILE: &str = "gc.lock";
pub const OBJECTS_DIR: &str = "objects";
pub const OBJECTS_TMP_DIR: &str = "objects/tmp";
/// Markers of payloads an export withheld, by hex.
pub const WITHHELD_DIR: &str = "objects/withheld";
/// Markers of run outputs garbage collection removed, by hex.
pub const COLLECTED_DIR: &str = "objects/collected";
pub const MANIFESTS_DIR: &str = "manifests";
pub const REVISIONS_DIR: &str = "manifests/revisions";
pub const DATA_DIR: &str = "manifests/data";
pub const VIEWS_DIR: &str = "manifests/views";
pub const ANALYSES_DIR: &str = "manifests/analyses";
pub const ATTEMPTS_DIR: &str = "manifests/attempts";
pub const RUNS_DIR: &str = "manifests/runs";
pub const COMPARISONS_DIR: &str = "manifests/comparisons";
pub const DECISIONS_DIR: &str = "manifests/decisions";
pub const CORRECTIONS_DIR: &str = "manifests/corrections";
pub const THEMES_DIR: &str = "manifests/themes";
pub const PLOTSETS_DIR: &str = "manifests/plotsets";
pub const FIGURES_DIR: &str = "manifests/figures";
pub const TUNING_INVENTORIES_DIR: &str = "manifests/tuning-inventories";
pub const TUNING_REPORTS_DIR: &str = "manifests/tuning-reports";
pub const JOBS_DIR: &str = "jobs";
pub const STEPS_DIR: &str = "steps";
pub const INDEX_DIR: &str = "index";
/// Filtered views' datasets, derived from their sources when needed; evictable.
pub const DERIVED_CACHE_DIR: &str = "cache/derived";
/// The current on-disk layout.
pub const LAYOUT_VERSION: u32 = 1;

/// The manifest file of an id: `manifests/<kind>/<id with ':' as '-'>.json`.
pub fn manifest_path(dir: &str, id: &str) -> String {
    format!("{dir}/{}.json", id.replace(':', "-"))
}

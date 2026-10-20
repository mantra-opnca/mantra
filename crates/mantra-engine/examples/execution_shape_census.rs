//! Shape census of every checked-in event fixture (issue #17, stage 0).
//!
//! Batched execution across subjects needs subjects whose lowered event streams line up. This
//! example measures how often they do, at three levels of agreement, for every `*.events.json`
//! under `fixtures/` and `validation/*/fixtures/`:
//!
//! * **exact** — the same `(time, kind, endpoint)` sequence. Lanes could share one time grid.
//! * **topology** — the same `(kind, endpoint)` sequence. Lanes share control flow over the
//!   record axis but carry their own times.
//! * **length** — the same number of lowered records. Lanes carry their own time, kind and amount
//!   columns and only the trip count is shared.
//!
//! Dose amounts and observed values are lane data at every level and never part of a signature.
//! "Lowered" is the static lowering every non-`dose_values` kernel executes
//! (`mantra_data::lower_doses_for_execution`): a finite dose becomes an infusion start and stop,
//! and series and covariate records, which carry no state action, are dropped.
//!
//! For each level the census reports the bucket count and the share of subjects and of records
//! that sit in a bucket of at least `L` subjects, for lane widths `L` of 2, 4 and 8. It also
//! reports the padding a width-`L` packing costs if subjects are simply sorted by record count and
//! grouped `L` at a time, with every lane padded to the longest in its group — the alternative to
//! bucketing at all.
//!
//! It also counts the subjects that are already a stream as they stand, which a run reads in place.
//!
//! A fixture that fails to load or compile is reported with its error and stays in the fixture
//! count: several fixtures are deliberately invalid.
//!
//! Writes `validation/execution/reports/shape_census.json`.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::prepared::{PreparedPopulation, ShapeLevel, StreamColumns};
use serde_json::{json, Value};

const LANE_WIDTHS: [usize; 3] = [2, 4, 8];

/// Bucket sizes and the record count each bucket's subjects carry, largest bucket first.
fn level_report(columns: &StreamColumns, level: ShapeLevel) -> Value {
    // (subjects, records) of every bucket.
    let buckets: Vec<(usize, usize)> = columns
        .buckets(level)
        .iter()
        .map(|members| {
            (
                members.len(),
                members
                    .iter()
                    .map(|subject| columns.rows(*subject as usize).len())
                    .sum(),
            )
        })
        .collect();
    let subjects = columns.subjects();
    let records = columns.time.len();
    let mut sizes: Vec<usize> = buckets.iter().map(|(count, _)| *count).collect();
    sizes.sort_unstable_by(|a, b| b.cmp(a));
    let coverage: BTreeMap<String, Value> = LANE_WIDTHS
        .iter()
        .map(|&width| {
            // Subjects that fill whole width-`L` lane groups inside their bucket; the remainder
            // of a bucket (fewer than `L` subjects left over) would run on the scalar path.
            let (laned_subjects, laned_records) =
                buckets
                    .iter()
                    .fold((0usize, 0usize), |(s, r), (count, bucket_records)| {
                        let full = count / width * width;
                        // Every subject of a bucket at the exact, topology and length levels has
                        // the same record count, so the laned share of records is proportional.
                        (s + full, r + bucket_records / count * full)
                    });
            (
                format!("lanes_{width}"),
                json!({
                    "subject_share": share(laned_subjects, subjects),
                    "record_share": share(laned_records, records),
                }),
            )
        })
        .collect();
    json!({
        "buckets": buckets.len(),
        "largest_bucket": sizes.first().copied().unwrap_or(0),
        "singleton_buckets": sizes.iter().filter(|&&size| size == 1).count(),
        "coverage": coverage,
    })
}

fn share(part: usize, whole: usize) -> f64 {
    if whole == 0 {
        0.0
    } else {
        part as f64 / whole as f64
    }
}

/// Padding of a sorted width-`L` packing: subjects ordered by record count and grouped `L` at a
/// time, each lane padded to the longest in its group. Reported as padded steps per real record.
fn sorted_packing(lengths: &[usize]) -> BTreeMap<String, Value> {
    let mut sorted = lengths.to_vec();
    sorted.sort_unstable();
    let records: usize = sorted.iter().sum();
    LANE_WIDTHS
        .iter()
        .map(|&width| {
            let padded: usize = sorted
                .chunks(width)
                .map(|group| group.iter().max().copied().unwrap_or(0) * group.len())
                .sum();
            (
                format!("lanes_{width}"),
                json!({ "padding_per_record": share(padded - records, records) }),
            )
        })
        .collect()
}

/// The census of one population, read from the flat columns and shape buckets of its prepared
/// form (`mantra_engine::prepared`): the structure a lane kernel will read is what is counted.
fn census(population: &SegmentedPopulation) -> Result<Value, String> {
    let columns = PreparedPopulation::new(&population.subjects)
        .lowered_columns()
        .map_err(|error| error.to_string())?;
    let lengths: Vec<usize> = (0..columns.subjects())
        .map(|subject| columns.rows(subject).len())
        .collect();
    let mut kinds: BTreeMap<&'static str, usize> = BTreeMap::new();
    for kind in &columns.kind {
        *kinds.entry(kind.name()).or_insert(0) += 1;
    }
    let records: usize = lengths.iter().sum();
    Ok(json!({
        "subjects": lengths.len(),
        "lowered_records": records,
        "records_per_subject": {
            "min": lengths.iter().min().copied().unwrap_or(0),
            "max": lengths.iter().max().copied().unwrap_or(0),
            "mean": share(records, lengths.len()),
        },
        "kind_counts": kinds,
        "exact": level_report(&columns, ShapeLevel::Exact),
        "topology": level_report(&columns, ShapeLevel::Topology),
        "length": level_report(&columns, ShapeLevel::Length),
        "sorted_packing": sorted_packing(&lengths),
        "in_place": in_place(population),
    }))
}

/// How many of a population's subjects are a stream as they stand (`mantra_data::is_lowered_where`),
/// with every dose lowered and with doses kept whole: those a run reads where they are and keeps no
/// copy of.
fn in_place(population: &SegmentedPopulation) -> Value {
    let count = |lower: fn(mantra_data::DoseAdministration) -> bool| {
        let own: Vec<usize> = population
            .subjects
            .iter()
            .filter(|subject| mantra_data::is_lowered_where(subject, lower))
            .map(|subject| subject.events.len())
            .collect();
        json!({ "subjects": own.len(), "records": own.iter().sum::<usize>() })
    };
    json!({
        "source_records": population
            .subjects
            .iter()
            .map(|subject| subject.events.len())
            .sum::<usize>(),
        "lowered": count(|_| true),
        "doses_whole": count(|_| false),
    })
}

/// The files under `fixtures/` and `validation/` that git tracks and whose name ends in `suffix`.
/// The census is of the checked-in fixtures, so it never walks the tree: a scratch file another
/// study has open while the validation graph runs, or an ignored on-demand output, is not one.
fn checked_in_files(root: &Path, suffix: &str) -> Result<Vec<PathBuf>, Box<dyn std::error::Error>> {
    let output = std::process::Command::new("git")
        .arg("-C")
        .arg(root)
        .args(["ls-files", "-z", "--", "fixtures", "validation"])
        .output()?;
    if !output.status.success() {
        return Err(format!(
            "git ls-files failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        )
        .into());
    }
    let mut found = Vec::new();
    for name in output.stdout.split(|byte| *byte == 0) {
        let name = std::str::from_utf8(name)?;
        if !name.is_empty() && name.ends_with(suffix) {
            found.push(root.join(name));
        }
    }
    found.sort();
    Ok(found)
}

/// The lane capability table (`mantra_engine::lane_passes`) with, for each row, how many of the
/// checked-in models compile to a plan the row is for. Writes
/// `validation/execution/reports/lane_capabilities.json`.
fn lane_capabilities(root: &Path) -> Result<(), Box<dyn std::error::Error>> {
    use mantra_engine::lane_passes::{
        lane_capability, LANE_CAPABILITIES, LANE_FALLBACKS, LANE_PASSES,
    };
    let files = checked_in_files(root, ".model.json")?;
    let mut models = vec![0usize; LANE_CAPABILITIES.len()];
    let mut not_compiled = 0usize;
    for path in &files {
        let plan = fs::read(path)
            .ok()
            .and_then(|bytes| mantra_model::load_model_package(&bytes).ok())
            .and_then(|loaded| loaded.package.compile().ok());
        match plan {
            Some(plan) => {
                let row = lane_capability(&plan);
                let at = LANE_CAPABILITIES
                    .iter()
                    .position(|candidate| std::ptr::eq(candidate, row))
                    .expect("a plan's row is a row of the table");
                models[at] += 1;
            }
            // Several model fixtures are deliberately invalid.
            None => not_compiled += 1,
        }
    }
    let report = json!({
        "issue": 17,
        "description": "The lane capability table of mantra_engine::lane_passes, with the checked-in models that compile to each row.",
        "models_found": files.len(),
        "models_not_compiled": not_compiled,
        "kernels": LANE_CAPABILITIES
            .iter()
            .zip(&models)
            .map(|(row, models)| {
                let mut row = serde_json::to_value(row).expect("a row serializes");
                row["checked_in_models"] = json!(models);
                row
            })
            .collect::<Vec<_>>(),
        "passes": LANE_PASSES
            .iter()
            .map(|(pass, how)| json!({ "pass": pass, "how": how }))
            .collect::<Vec<_>>(),
        "fallbacks": LANE_FALLBACKS
            .iter()
            .map(|(when, because)| json!({ "when": when, "because": because }))
            .collect::<Vec<_>>(),
    });
    let out = root.join("validation/execution/reports/lane_capabilities.json");
    fs::write(&out, serde_json::to_string_pretty(&report)? + "\n")?;
    println!(
        "lane capabilities: {} models ({} not compiled) -> {}",
        files.len(),
        not_compiled,
        out.strip_prefix(root)?.display()
    );
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let root = root.canonicalize()?;
    let files = checked_in_files(&root, ".events.json")?;

    let mut fixtures = Vec::new();
    let mut unreadable = 0usize;
    for path in &files {
        let relative = path
            .strip_prefix(&root)?
            .components()
            .map(|c| c.as_os_str().to_string_lossy())
            .collect::<Vec<_>>()
            .join("/");
        let outcome = fs::read(path)
            .map_err(|error| error.to_string())
            .and_then(|bytes| load_event_document(&bytes).map_err(|error| error.to_string()))
            .and_then(|loaded| {
                compile_event_document(&loaded.document).map_err(|error| error.to_string())
            })
            .and_then(|population| census(&population));
        match outcome {
            Ok(mut report) => {
                report["fixture"] = json!(relative);
                fixtures.push(report);
            }
            Err(error) => {
                unreadable += 1;
                fixtures.push(json!({ "fixture": relative, "error": error }));
            }
        }
    }

    let report = json!({
        "issue": 17,
        "description": "Shape census of every checked-in event fixture: how many subjects share a lowered event stream at the exact, topology and length levels.",
        "lowering": "mantra_data::lower_doses_for_execution",
        "lane_widths": LANE_WIDTHS,
        "fixtures_found": files.len(),
        "fixtures_unreadable": unreadable,
        "fixtures": fixtures,
    });
    let out = root.join("validation/execution/reports/shape_census.json");
    fs::create_dir_all(out.parent().expect("report path has a parent"))?;
    fs::write(&out, serde_json::to_string_pretty(&report)? + "\n")?;
    println!(
        "shape census: {} fixtures ({} unreadable) -> {}",
        files.len(),
        unreadable,
        out.strip_prefix(&root)?.display()
    );
    lane_capabilities(&root)
}

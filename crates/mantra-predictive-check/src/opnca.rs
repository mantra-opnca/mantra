//! The opnca provider of the NCA check (issue #87, `docs/nca-check.md`): every profile instance
//! the check forms, already treated by its below-limit rule, is written to one CSV table, opnca
//! (`opnca calculate`, version recorded) is run on it once as a subprocess with every setting the
//! request declares passed explicitly, bounded by a deadline, and its JSON results are read back
//! per profile and metric. opnca's own plan and input digests are recorded with the digest of
//! the table handed to it. A missing binary, a failed run or a result the table does not explain
//! is refused by name; nothing is filled in.

use crate::nca::{
    IvBolusC0, MetricValue, NcaCheckRequest, NcaMetric, Profile, ProfileInstance, Provider,
    ProviderRecord, Route,
};
use mantra_engine::derived_metrics::sampled_profile::SampleInterpolation;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// How opnca is run.
#[derive(Debug, Clone)]
pub struct Opnca {
    pub binary: PathBuf,
    /// The run is killed and the check refused after this long.
    pub timeout: Duration,
}

impl Opnca {
    /// `explicit`, else `MANTRA_OPNCA`, else `opnca` on `PATH`; refused by name where none is
    /// found.
    pub fn locate(explicit: Option<&Path>, timeout: Duration) -> Result<Self, String> {
        let candidate = explicit
            .map(Path::to_path_buf)
            .or_else(|| std::env::var_os("MANTRA_OPNCA").map(PathBuf::from));
        let binary = match candidate {
            Some(path) => {
                if !path.is_file() {
                    return Err(format!(
                        "the opnca binary {} does not exist",
                        path.display()
                    ));
                }
                path
            }
            None => std::env::var_os("PATH")
                .and_then(|paths| {
                    std::env::split_paths(&paths)
                        .map(|dir| dir.join("opnca"))
                        .find(|p| p.is_file())
                })
                .ok_or_else(|| {
                    "the request names opnca as a provider and no opnca binary was found (give \
                     --opnca, set MANTRA_OPNCA, or put opnca on PATH)"
                        .to_string()
                })?,
        };
        Ok(Self { binary, timeout })
    }

    fn version(&self) -> Result<String, String> {
        let out = Command::new(&self.binary)
            .arg("--version")
            .output()
            .map_err(|e| format!("run {} --version: {e}", self.binary.display()))?;
        let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if !out.status.success() || !text.starts_with("opnca ") {
            return Err(format!(
                "{} --version did not name opnca ({text:?})",
                self.binary.display()
            ));
        }
        Ok(text)
    }
}

fn route_name(route: Route) -> &'static str {
    match route {
        Route::IvBolus => "iv-bolus",
        Route::IvInfusion { .. } => "iv-infusion",
        Route::Extravascular => "extravascular",
    }
}

/// The profile table handed to opnca: one row per sample of each instance with samples, the
/// instance's index as its id.
pub fn table(profiles: &[Profile], instances: &[ProfileInstance]) -> String {
    let mut csv = String::from("ID,TIME,CONC,DOSE,ROUTE,INF_DUR\n");
    for (id, instance) in instances.iter().enumerate() {
        let Ok(samples) = &instance.samples else {
            continue;
        };
        let p = &profiles[instance.profile];
        let dose = p
            .dose_amount
            .map_or("NaN".to_string(), |a| format!("{a:?}"));
        let duration = match p.route {
            Route::IvInfusion { duration } => format!("{duration:?}"),
            _ => String::new(),
        };
        for (t, c) in samples {
            let _ = writeln!(
                csv,
                "{id},{t:?},{c:?},{dose},{},{duration}",
                route_name(p.route)
            );
        }
    }
    csv
}

fn arguments(request: &NcaCheckRequest, metrics: &[NcaMetric]) -> Vec<String> {
    let mut args: Vec<String> = [
        "calculate",
        "--id-col",
        "ID",
        "--time-col",
        "TIME",
        "--conc-col",
        "CONC",
        "--dose-col",
        "DOSE",
        "--route-col",
        "ROUTE",
        "--engine",
        "tensor",
        "--blq-policy",
        "conventional",
        "--missing-policy",
        "exclude-and-bridge",
        "--aumc-linear-rule",
        "trapezoid-on-moment",
        "--terminal-compatibility",
        "pknca",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    args.push("--integration".into());
    args.push(
        match request.integration {
            SampleInterpolation::LinearTrapezoid => "linear",
            SampleInterpolation::LinearUpLogDown => "linear-up-log-down",
        }
        .into(),
    );
    args.push("--iv-bolus-c0".into());
    args.push(
        match request.iv_bolus_c0 {
            IvBolusC0::None => "none",
            IvBolusC0::BackExtrapolate => "back-extrapolate",
        }
        .into(),
    );
    if let Some(t) = &request.terminal {
        args.extend([
            "--terminal-min-points".into(),
            t.minimum_points.to_string(),
            "--terminal-adjusted-r2-tolerance".into(),
            format!("{:?}", t.adjusted_r2_tolerance),
        ]);
        if t.exclude_tmax {
            args.push("--terminal-exclude-tmax".into());
        }
        if let Some(r2) = t.minimum_adjusted_r2 {
            args.extend(["--terminal-min-r2-adjusted".into(), format!("{r2:?}")]);
        }
        if let Some(pct) = t.maximum_extrapolated_percent {
            args.extend([
                "--terminal-max-auc-extrapolated-pct".into(),
                format!("{pct:?}"),
            ]);
        }
    }
    if let Some(tau) = request.tau {
        args.extend(["--tau".into(), format!("{tau:?}")]);
    }
    args.push("--metrics".into());
    args.push(
        metrics
            .iter()
            .map(|m| m.token())
            .collect::<Vec<_>>()
            .join(","),
    );
    args.extend(["--format".into(), "json".into()]);
    args
}

#[derive(Deserialize)]
struct Results {
    schema_version: String,
    profiles: Vec<ResultProfile>,
}

#[derive(Deserialize)]
struct ResultProfile {
    profile_id: String,
    results: Vec<ResultRow>,
}

#[derive(Deserialize)]
struct ResultRow {
    metric: String,
    estimand: String,
    value: Option<f64>,
    status: String,
    #[serde(default)]
    flags: Vec<String>,
    #[serde(default)]
    provenance: Option<ResultProvenance>,
}

#[derive(Deserialize)]
struct ResultProvenance {
    plan_hash: Option<String>,
    input_hash: Option<String>,
}

/// `NotIdentifiable` as `not_identifiable`.
fn snake(name: &str) -> String {
    let mut out = String::new();
    for (i, c) in name.chars().enumerate() {
        if c.is_ascii_uppercase() {
            if i > 0 {
                out.push('_');
            }
            out.push(c.to_ascii_lowercase());
        } else {
            out.push(c);
        }
    }
    out
}

fn sha256(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let hex: String = Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    format!("sha256:{hex}")
}

/// opnca's values of `metrics` on every instance, indexed `[metric][instance]`, and the record of
/// the run. An instance with no samples takes its own reason for every metric.
pub fn run(
    opnca: &Opnca,
    request: &NcaCheckRequest,
    profiles: &[Profile],
    instances: &[ProfileInstance],
    metrics: &[NcaMetric],
) -> Result<(Vec<Vec<MetricValue>>, ProviderRecord), String> {
    let version = opnca.version()?;
    let csv = table(profiles, instances);
    static RUNS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!(
        "mantra-opnca-{}-{nanos}-{}",
        std::process::id(),
        RUNS.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
    let result = run_in(opnca, request, instances, metrics, &csv, &dir);
    let _ = std::fs::remove_dir_all(&dir);
    let (values, reported) = result?;
    let mut args = arguments(request, metrics);
    args.extend([
        "--input".into(),
        "profiles.csv".into(),
        "--output".into(),
        "results.json".into(),
    ]);
    Ok((
        values,
        ProviderRecord {
            provider: Provider::Opnca,
            version,
            arguments: args,
            input_digest: Some(sha256(csv.as_bytes())),
            reported,
        },
    ))
}

type RunOutput = (Vec<Vec<MetricValue>>, BTreeMap<String, String>);

fn run_in(
    opnca: &Opnca,
    request: &NcaCheckRequest,
    instances: &[ProfileInstance],
    metrics: &[NcaMetric],
    csv: &str,
    dir: &Path,
) -> Result<RunOutput, String> {
    let input = dir.join("profiles.csv");
    let output = dir.join("results.json");
    let log = dir.join("opnca.log");
    std::fs::write(&input, csv).map_err(|e| format!("write {}: {e}", input.display()))?;
    let log_file =
        std::fs::File::create(&log).map_err(|e| format!("create {}: {e}", log.display()))?;
    let mut child = Command::new(&opnca.binary)
        .args(arguments(request, metrics))
        .arg("--input")
        .arg(&input)
        .arg("--output")
        .arg(&output)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(log_file)
        .spawn()
        .map_err(|e| format!("run {}: {e}", opnca.binary.display()))?;
    let started = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if started.elapsed() > opnca.timeout => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!(
                    "opnca did not finish within {} s and was stopped",
                    opnca.timeout.as_secs()
                ));
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(20)),
            Err(e) => return Err(format!("wait for opnca: {e}")),
        }
    };
    let stderr = std::fs::read_to_string(&log).unwrap_or_default();
    if !status.success() {
        return Err(format!("opnca failed ({status}): {}", stderr.trim()));
    }
    let results: Results = serde_json::from_slice(
        &std::fs::read(&output).map_err(|e| format!("read opnca's results: {e}"))?,
    )
    .map_err(|e| format!("parse opnca's results: {e}"))?;
    if results.schema_version != "opnca-results/v4" {
        return Err(format!(
            "opnca wrote results of schema {}, which this adapter does not read (it reads opnca-results/v4)",
            results.schema_version
        ));
    }
    let mut table: BTreeMap<(usize, &'static str), MetricValue> = BTreeMap::new();
    let mut plan_hashes = std::collections::BTreeSet::new();
    let mut input_hashes = std::collections::BTreeSet::new();
    let names: BTreeMap<&str, NcaMetric> = metrics.iter().map(|m| (m.opnca_name(), *m)).collect();
    for profile in &results.profiles {
        let id: usize = profile
            .profile_id
            .parse()
            .ok()
            .filter(|id| *id < instances.len())
            .ok_or_else(|| {
                format!(
                    "opnca returned a profile {} the table does not have",
                    profile.profile_id
                )
            })?;
        for row in &profile.results {
            if row.estimand != "ObservedOnly" {
                return Err(format!(
                    "opnca returned the estimand {} for profile {id}; the check hands it treated profiles, \
                     whose only estimand is ObservedOnly",
                    row.estimand
                ));
            }
            let Some(metric) = names.get(row.metric.as_str()) else {
                return Err(format!(
                    "opnca returned the metric {} that was not requested",
                    row.metric
                ));
            };
            if let Some(p) = &row.provenance {
                plan_hashes.extend(p.plan_hash.clone());
                input_hashes.extend(p.input_hash.clone());
            }
            let status = snake(&row.status);
            table.insert(
                (id, metric.opnca_name()),
                MetricValue {
                    value: row.value.filter(|_| status == "ok"),
                    status,
                    flags: row.flags.iter().map(|f| snake(f)).collect(),
                },
            );
        }
    }
    let mut values = Vec::with_capacity(metrics.len());
    for metric in metrics {
        let mut column = Vec::with_capacity(instances.len());
        for (id, instance) in instances.iter().enumerate() {
            column.push(match &instance.samples {
                Err(reason) => MetricValue::not_estimable(reason.clone()),
                Ok(_) => table.remove(&(id, metric.opnca_name())).ok_or_else(|| {
                    format!("opnca returned no {} for profile {id}", metric.token())
                })?,
            });
        }
        values.push(column);
    }
    let mut reported = BTreeMap::new();
    let join = |s: std::collections::BTreeSet<String>| s.into_iter().collect::<Vec<_>>().join(",");
    reported.insert("plan_hash".into(), join(plan_hashes));
    reported.insert("input_hash".into(), join(input_hashes));
    if !stderr.trim().is_empty() {
        // Its warnings, the first few lines.
        let lines: Vec<&str> = stderr.trim().lines().take(5).collect();
        reported.insert("stderr".into(), lines.join("\n"));
    }
    Ok((values, reported))
}

#[cfg(test)]
mod tests {
    use super::snake;

    #[test]
    fn opnca_names_read_as_snake_case() {
        assert_eq!(snake("NotIdentifiable"), "not_identifiable");
        assert_eq!(snake("Ok"), "ok");
        assert_eq!(
            snake("TerminalInsufficientPoints"),
            "terminal_insufficient_points"
        );
    }
}

//! Issue #66: `mantra design` chooses an intervention against declared criteria. The decision
//! request is a separate artifact from the model (the model hash never moves), candidates are
//! materialised into ordinary event scenarios, and every result below is checked against an
//! independent closed-form one-compartment oral solution — not against the engine it exercises.
use mantra_types::math;

use serde_json::{json, Value};
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Tests run in parallel and several read the same request: every invocation gets its own output.
static COUNTER: AtomicUsize = AtomicUsize::new(0);

const MODEL: &str = "validation/decision/fixtures/decision_oral.model.json";
const EVENTS: &str = "validation/decision/fixtures/decision_oral.events.json";
const WTS: [f64; 12] = [
    6.0, 9.0, 12.0, 16.0, 22.0, 28.0, 35.0, 42.0, 50.0, 58.0, 64.0, 70.0,
];

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn request_path(name: &str) -> String {
    format!("validation/decision/fixtures/{name}.decision-request.json")
}

fn read_request(name: &str) -> Value {
    serde_json::from_slice(&fs::read(root().join(request_path(name))).unwrap()).unwrap()
}

fn design_at(request_file: &str, extra: &[&str]) -> (Output, PathBuf) {
    let output = std::env::temp_dir().join(format!(
        "mantra-design-{}-{}-{}.json",
        request_file.replace(['/', '\\', ':', '.'], "_"),
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::SeqCst)
    ));
    let result = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(["design", MODEL, EVENTS, request_file])
        .args(extra)
        .arg("--output")
        .arg(&output)
        .output()
        .unwrap();
    (result, output)
}

fn run_file(request_file: &str) -> Value {
    let (result, path) = design_at(request_file, &[]);
    assert!(
        result.status.success(),
        "design failed: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    let value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    fs::remove_file(path).unwrap();
    value
}

fn run_case(name: &str) -> Value {
    run_file(&request_path(name))
}

fn run_json(label: &str, request: &Value) -> (Output, Option<Value>) {
    let path = std::env::temp_dir().join(format!(
        "mantra-design-req-{label}-{}.json",
        std::process::id()
    ));
    fs::write(&path, serde_json::to_vec(request).unwrap()).unwrap();
    let (result, out) = design_at(path.to_str().unwrap(), &[]);
    let report = fs::read(&out)
        .ok()
        .map(|b| serde_json::from_slice(&b).unwrap());
    let _ = fs::remove_file(&out);
    fs::remove_file(path).unwrap();
    (result, report)
}

// Independent oracle: typical subject, one-compartment first-order absorption.
fn parameters(wt: f64) -> (f64, f64, f64) {
    (4.0 * math::powf(wt / 70.0, 0.75), 20.0 * wt / 70.0, 1.2)
}

fn auc(dose: f64, wt: f64, horizon: f64) -> f64 {
    let (cl, v, ka) = parameters(wt);
    let ke = cl / v;
    dose * ka / (v * (ka - ke))
        * ((1.0 - math::exp(-ke * horizon)) / ke - (1.0 - math::exp(-ka * horizon)) / ka)
}

fn conc(dose: f64, wt: f64, t: f64) -> f64 {
    let (cl, v, ka) = parameters(wt);
    let ke = cl / v;
    dose * ka / (v * (ka - ke)) * (math::exp(-ke * t) - math::exp(-ka * t))
}

fn log_rmse(dose: f64, wts: &[f64], target: f64) -> f64 {
    (wts.iter()
        .map(|w| math::ln(auc(dose, *w, 12.0) / target).powi(2))
        .sum::<f64>()
        / wts.len() as f64)
        .sqrt()
}

fn criterion<'a>(candidate: &'a Value, id: &str) -> &'a Value {
    candidate["criteria"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["id"] == id)
        .unwrap()
}

fn dose_of(candidate: &Value, id: &str) -> Vec<f64> {
    candidate["assignment"][id]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect()
}

#[test]
fn shared_dose_matches_the_closed_form_and_never_the_continuous_optimum() {
    let report = run_case("shared_auc_target");
    let grid = [5.0, 10.0, 20.0, 40.0, 80.0, 160.0];
    let mut best = (f64::INFINITY, 0.0);
    for (index, dose) in grid.iter().enumerate() {
        let candidate = &report["candidates"][index];
        assert_eq!(dose_of(candidate, "dose"), vec![*dose]);
        let expected = log_rmse(*dose, &WTS, 12.0);
        let value = criterion(candidate, "auc_target")["value"]
            .as_f64()
            .unwrap();
        assert!(
            (value - expected).abs() < 1e-6,
            "dose {dose}: {value} vs {expected}"
        );
        if expected < best.0 {
            best = (expected, *dose);
        }
    }
    let selected = report["selection"]["selected"].as_u64().unwrap() as usize;
    assert_eq!(
        dose_of(&report["candidates"][selected], "dose"),
        vec![best.1]
    );
    // A continuous optimum lies strictly between grid points, so a rounded/relaxed answer would
    // differ from every tablet candidate's loss.
    let mut fine = (f64::INFINITY, 0.0);
    for k in 1..4000 {
        let dose = k as f64 * 0.05;
        let loss = log_rmse(dose, &WTS, 12.0);
        if loss < fine.0 {
            fine = (loss, dose);
        }
    }
    assert!(
        fine.1 != best.1 && fine.0 < best.0,
        "grid optimum must differ from the continuous one"
    );
    assert_eq!(report["schema_version"], "mantra.decision-report/v1alpha1");
}

#[test]
fn model_hash_is_unchanged_by_any_decision_request_and_candidates_carry_fingerprints() {
    let a = run_case("shared_auc_target");
    let b = run_case("multi_target");
    assert_eq!(a["model_hash"], b["model_hash"]);
    assert_eq!(a["template_fingerprint"], b["template_fingerprint"]);
    let mut prints: Vec<&str> = a["candidates"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["fingerprint"].as_str().unwrap())
        .collect();
    let template = a["template_fingerprint"].as_str().unwrap();
    assert!(
        prints.iter().all(|p| *p != template),
        "candidates must differ from the template"
    );
    prints.sort();
    prints.dedup();
    assert_eq!(
        prints.len(),
        6,
        "distinct decisions give distinct scenarios"
    );
    assert_ne!(a["request_hash"], b["request_hash"]);
}

#[test]
fn multi_target_selects_the_best_feasible_candidate_with_margins_and_the_active_constraint() {
    let report = run_case("multi_target");
    let grid = [5.0, 10.0, 20.0, 30.0, 40.0, 60.0, 80.0, 120.0, 160.0];
    let mut expected = None;
    for (index, dose) in grid.iter().enumerate() {
        let candidate = &report["candidates"][index];
        let cmax_mean = criterion(candidate, "maximize_cmax")["value"]
            .as_f64()
            .unwrap();
        let auc_min = WTS
            .iter()
            .map(|w| auc(*dose, *w, 12.0))
            .fold(f64::INFINITY, f64::min);
        let trough_max = WTS
            .iter()
            .map(|w| conc(*dose, *w, 12.0) + 0.0)
            .fold(f64::NEG_INFINITY, f64::max);
        let auc_c = criterion(candidate, "minimum_auc");
        let trough_c = criterion(candidate, "maximum_trough");
        assert!((auc_c["value"].as_f64().unwrap() - auc_min).abs() < 1e-6 * auc_min.max(1.0));
        assert!((trough_c["value"].as_f64().unwrap() - trough_max).abs() < 1e-6);
        assert!((auc_c["margin"].as_f64().unwrap() - (auc_min - 8.0)).abs() < 1e-5);
        assert!((trough_c["margin"].as_f64().unwrap() - (1.0 - trough_max)).abs() < 1e-6);
        let feasible = auc_min >= 8.0 && trough_max <= 1.0;
        assert_eq!(candidate["feasible"], feasible, "dose {dose}");
        if feasible && expected.is_none_or(|(_, c)| cmax_mean > c) {
            expected = Some((index, cmax_mean));
        }
    }
    let selected = report["selection"]["selected"].as_u64().unwrap() as usize;
    assert_eq!(selected, expected.unwrap().0);
    assert_eq!(dose_of(&report["candidates"][selected], "dose"), vec![80.0]);
    assert_eq!(report["selection"]["tightest_constraint"], "maximum_trough");
    // The unconstrained best (160 mg) violates the trough bound and is not chosen.
    assert_eq!(report["candidates"][8]["feasible"], false);
}

#[test]
fn incompatible_bounds_return_structured_infeasibility_instead_of_dropping_a_target() {
    let report = run_case("infeasible");
    assert_eq!(report["selection"]["status"], "infeasible");
    assert!(report["selection"].get("selected").is_none());
    assert!(!report["selection"]["least_infeasible"]
        .as_array()
        .unwrap()
        .is_empty());
    for candidate in report["candidates"].as_array().unwrap() {
        assert_eq!(candidate["feasible"], false);
        assert!(candidate["relative_violation"].as_f64().unwrap() > 0.0);
        // Both declared hard constraints are still reported for every candidate.
        assert!(criterion(candidate, "minimum_auc")["satisfied"].is_boolean());
        assert!(criterion(candidate, "maximum_trough")["satisfied"].is_boolean());
    }
}

#[test]
fn group_decisions_bind_by_dose_tag_and_score_per_group() {
    let report = run_case("group_dose");
    let light: Vec<f64> = WTS.iter().cloned().filter(|w| *w < 30.0).collect();
    let heavy: Vec<f64> = WTS.iter().cloned().filter(|w| *w >= 30.0).collect();
    for candidate in report["candidates"].as_array().unwrap() {
        let l = dose_of(candidate, "dose_light")[0];
        let h = dose_of(candidate, "dose_heavy")[0];
        let el = log_rmse(l, &light, 12.0);
        let eh = log_rmse(h, &heavy, 12.0);
        assert!((criterion(candidate, "auc_light")["value"].as_f64().unwrap() - el).abs() < 1e-6);
        assert!((criterion(candidate, "auc_heavy")["value"].as_f64().unwrap() - eh).abs() < 1e-6);
        // 12 doses per group... 2 doses per subject: LIGHT has 6 subjects, HEAVY 6.
        assert_eq!(candidate["bindings"][0]["records_rewritten"], 12);
        assert_eq!(candidate["bindings"][1]["records_rewritten"], 12);
    }
}

#[test]
fn joint_attainment_is_evaluated_per_draw_and_is_not_a_marginal_rate() {
    let report = run_case("attainment_joint");
    let mut strictly_below = false;
    for candidate in report["candidates"].as_array().unwrap() {
        let joint = criterion(candidate, "joint_attainment");
        let auc_only = criterion(candidate, "auc_marginal");
        let cmax_only = criterion(candidate, "cmax_marginal");
        assert_eq!(joint["denominators"]["requested"], 12 * 300);
        assert_eq!(joint["denominators"]["failed"], 0);
        let (j, a, c) = (
            joint["value"].as_f64().unwrap(),
            auc_only["value"].as_f64().unwrap(),
            cmax_only["value"].as_f64().unwrap(),
        );
        assert!(
            j <= a.min(c) + 1e-12,
            "joint {j} above a marginal ({a}, {c})"
        );
        // Frechet lower bound: a joint rate is not recoverable from the marginals.
        if j < a.min(c) - 1e-3 {
            strictly_below = true;
        }
        assert_eq!(auc_only["role"], "report");
    }
    assert!(
        strictly_below,
        "the fixture must separate joint from marginal attainment"
    );
}

#[test]
fn a_dose_interval_decision_moves_the_second_dose_and_keeps_lineage() {
    let report = run_case("interval");
    let rows = &report["candidates"][2]["bindings"][0];
    assert_eq!(rows["records_rewritten"], 24);
    assert_eq!(rows["subjects"], 12);
    assert_eq!(
        rows["truncated"], false,
        "24 records fit under the lineage cap"
    );
    let fingerprints: std::collections::BTreeSet<&str> = report["candidates"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["fingerprint"].as_str().unwrap())
        .collect();
    // The 12 h interval equals the template's own scenario.
    assert!(fingerprints.contains(report["template_fingerprint"].as_str().unwrap()));
    assert_eq!(fingerprints.len(), 4);
}

#[test]
fn an_ambiguous_event_collision_fails_the_candidate_explicitly() {
    let report = run_case("collision");
    assert_eq!(report["selection"]["status"], "no_evaluable_candidate");
    assert_eq!(report["provenance"]["candidates_failed"], 2);
    for candidate in report["candidates"].as_array().unwrap() {
        assert_eq!(candidate["status"], "failed");
        assert!(candidate["failure"].as_str().unwrap().contains("order"));
    }
}

fn banded_costs(values: &[f64]) -> Vec<Vec<f64>> {
    // [value][subject] squared log-ratio at the closed-form AUC.
    values
        .iter()
        .map(|d| {
            WTS.iter()
                .map(|w| math::ln(auc(*d, *w, 12.0) / 12.0).powi(2))
                .collect()
        })
        .collect()
}

#[test]
fn separable_bands_pick_each_bands_own_argmin() {
    let report = run_case("banded_separable");
    let request = read_request("banded_separable");
    let values: Vec<f64> = request["decisions"][0]["domain"]["values"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let cuts = [10.0, 30.0, 55.0];
    let costs = banded_costs(&values);
    let band = |w: f64| cuts.iter().filter(|c| **c <= w).count();
    let mut chosen = Vec::new();
    for b in 0..4 {
        let members: Vec<usize> = (0..12).filter(|i| band(WTS[*i]) == b).collect();
        let best = (0..values.len())
            .min_by(|x, y| {
                let sx: f64 = members.iter().map(|i| costs[*x][*i]).sum();
                let sy: f64 = members.iter().map(|i| costs[*y][*i]).sum();
                sx.total_cmp(&sy)
            })
            .unwrap();
        chosen.push(values[best]);
        let table = &report["group_tables"][b];
        assert_eq!(table["subjects"], members.len());
        assert_eq!(table["selected_value"], values[best]);
        for (vi, loss) in table["loss"].as_array().unwrap().iter().enumerate() {
            let expected =
                (members.iter().map(|i| costs[vi][*i]).sum::<f64>() / members.len() as f64).sqrt();
            assert!((loss.as_f64().unwrap() - expected).abs() < 1e-6);
        }
    }
    assert_eq!(dose_of(&report["candidates"][0], "dose"), chosen);
}

#[test]
#[allow(clippy::needless_range_loop)]
fn band_dp_matches_a_brute_force_over_every_cutpoint_subset() {
    let report = run_case("band_dp");
    let request = read_request("band_dp");
    let values: Vec<f64> = request["decisions"][0]["domain"]["values"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let costs = banded_costs(&values);
    // Sort subjects by weight (already ascending). Cutpoints at any distinct weight except the
    // first; 4 bands; at least 2 subjects per band.
    let mut best = (f64::INFINITY, vec![], vec![]);
    for a in 1..12 {
        for b in (a + 1)..12 {
            for c in (b + 1)..12 {
                let bounds = [0, a, b, c, 12];
                if bounds.windows(2).any(|w| w[1] - w[0] < 2) {
                    continue;
                }
                let mut total = 0.0;
                let mut vals = vec![];
                for w in bounds.windows(2) {
                    let (v, s) = (0..values.len())
                        .map(|vi| (vi, (w[0]..w[1]).map(|i| costs[vi][i]).sum::<f64>()))
                        .min_by(|x, y| x.1.total_cmp(&y.1))
                        .unwrap();
                    total += s;
                    vals.push(values[v]);
                }
                if total < best.0 {
                    best = (total, vec![WTS[a], WTS[b], WTS[c]], vals);
                }
            }
        }
    }
    let dp = &report["band_dp"];
    // The engine quadrature is accurate to ~1e-6 relative; the optimum itself must agree exactly.
    assert!((dp["additive_total"].as_f64().unwrap() - best.0).abs() < 1e-6 * best.0);
    let cut: Vec<f64> = dp["cutpoints"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    assert_eq!(cut, best.1);
    assert_eq!(dose_of(&report["candidates"][0], "dose"), best.2);
    // Fitted cutpoints beat the fixed 10/30/55 kg bands of the separable request.
    let fixed = run_case("banded_separable");
    let fixed_loss = criterion(&fixed["candidates"][0], "auc_target")["value"]
        .as_f64()
        .unwrap();
    let dp_loss = criterion(&report["candidates"][0], "auc_target")["value"]
        .as_f64()
        .unwrap();
    assert!(dp_loss <= fixed_loss + 1e-12);
}

#[test]
fn a_nonadditive_criterion_falls_back_to_brute_force_and_agrees_with_the_dp() {
    // Two bands, five doses: small enough for the full-evaluator brute force.
    let mut additive = read_request("band_dp");
    additive["decisions"][0]["domain"]["values"] = json!([10.0, 20.0, 40.0, 60.0, 80.0]);
    additive["decisions"][0]["bands"]["cutpoints"] = json!([30.0]);
    let (result, dp) = run_json("dp2", &additive);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let dp = dp.unwrap();

    let mut coupled = additive.clone();
    coupled["criteria"].as_array_mut().unwrap().push(json!({
        "id": "always_true", "role": "hard_constraint", "relation": "<=", "bound": 1000.0,
        "statistic": {"kind": "metric_summary", "summary": "maximum",
            "metric": {"target": {"endpoint": "DV"},
                "trajectory": {"kind": "continuous_prediction", "window": {"start": 0.0, "end": 12.0}, "event_side": "after"},
                "metric": {"kind": "maximum"}}}
    }));
    // Without the fallback the request is rejected with the reason.
    let (rejected, _) = run_json("nofallback", &coupled);
    assert!(!rejected.status.success());
    assert!(String::from_utf8_lossy(&rejected.stderr).contains("ranked criterion"));
    coupled["strategy"]["fallback_max_candidates"] = json!(100000);
    let (result, brute) = run_json("brute", &coupled);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let brute = brute.unwrap();
    assert!(brute["band_dp"]["note"]
        .as_str()
        .unwrap()
        .contains("Non-additive"));
    assert_eq!(brute["band_dp"]["cutpoints"], dp["band_dp"]["cutpoints"]);
    assert_eq!(brute["band_dp"]["values"], dp["band_dp"]["values"]);
    assert!(brute["candidates"].as_array().unwrap().len() > 20);
}

#[test]
fn unsupported_features_are_explicit_rejections() {
    let mut continuous = read_request("shared_auc_target");
    continuous["decisions"][0]["domain"] =
        json!({"kind": "continuous", "lower": 1.0, "upper": 50.0});
    let (result, _) = run_json("continuous", &continuous);
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("continuous domains"));

    let mut optimize = read_request("shared_auc_target");
    optimize["strategy"] = json!({"kind": "optimize"});
    let (result, _) = run_json("optimize", &optimize);
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("nothing to optimize"));

    let mut treatment = read_request("shared_auc_target");
    treatment["parameter_treatment"] = json!("worst_case_over_draws");
    let (result, _) = run_json("treatment", &treatment);
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("outer parameter draws"));

    let mut empty = read_request("shared_auc_target");
    empty["decisions"][0]["selector"] =
        json!({"kind": "dose_tag", "tag": "GROUP", "level": "NOPE"});
    let (result, _) = run_json("nomatch", &empty);
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("matches no dose"));
}

#[test]
fn separable_selection_rejects_a_coupled_request() {
    let mut request = read_request("banded_separable");
    request["criteria"].as_array_mut().unwrap().push(json!({
        "id": "cap", "role": "hard_constraint", "relation": "<=", "bound": 1000.0,
        "statistic": {"kind": "metric_summary", "summary": "maximum",
            "metric": {"target": {"endpoint": "DV"},
                "trajectory": {"kind": "continuous_prediction", "window": {"start": 0.0, "end": 12.0}, "event_side": "after"},
                "metric": {"kind": "maximum"}}}
    }));
    let (result, _) = run_json("coupled", &request);
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("separable"));
}

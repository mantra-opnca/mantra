//! `mantra fit` on every latent structure (issue #185): a plan with an occasion level, a group
//! level, a chain of group tiers or a group level with occasions is fitted by that structure's
//! fitter, stepped by `rtr` or another optimizer the structure lists (issue #314), its result
//! tagged by the structure, its bundle written as `fit` with that structure's own artifacts; what
//! that fitter would not read is refused by name.

use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "mantra-fit-structured-{label}-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&path);
    fs::create_dir_all(&path).unwrap();
    path
}

fn mantra(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(args)
        .output()
        .unwrap()
}

fn refused(args: &[&str]) -> String {
    let output = mantra(args);
    assert!(!output.status.success(), "{args:?} was not refused");
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn read(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

const SINGLE_MODEL: &str = "validation/basic/fixtures/simple_initial.model.json";
const SINGLE_EVENTS: &str = "validation/basic/fixtures/simple_population.events.json";
const OCCASION_MODEL: &str = "fixtures/one_compartment_oral_iov_formulation.model.json";
const OCCASION_EVENTS: &str = "fixtures/one_compartment_oral_iov.events.json";
const GROUP_MODEL: &str = "fixtures/one_compartment_iv_bolus_group_only.model.json";
const GROUP_OCCASION_MODEL: &str = "fixtures/one_compartment_iv_bolus_group_iov.model.json";
const GROUP_EVENTS: &str = "fixtures/one_compartment_iv_bolus_group_iov.events.json";
const CHAIN_MODEL: &str = "validation/r_cli_parity/fixtures/group_chain.model.json";
const CHAIN_EVENTS: &str = "validation/r_cli_parity/fixtures/group_chain.events.json";

/// Each structure's fit is tagged, and its bundle is a `fit` bundle with the structure's own
/// evaluation and uncertainty artifacts, in the order each side command wrote them.
#[test]
fn fit_tags_each_structure_and_bundles_its_own_artifacts() {
    let cases = [
        (
            OCCASION_MODEL,
            OCCASION_EVENTS,
            "occasion",
            "occasion_population_evaluation",
            "occasion_parameter_uncertainty_report",
        ),
        (
            GROUP_MODEL,
            GROUP_EVENTS,
            "group",
            "group_laplace_closures",
            "group_parameter_uncertainty_report",
        ),
        (
            GROUP_OCCASION_MODEL,
            GROUP_EVENTS,
            "group_occasion",
            "group_occasion_laplace_closures",
            "group_occasion_parameter_uncertainty_report",
        ),
        (
            CHAIN_MODEL,
            CHAIN_EVENTS,
            "group_chain",
            "group_chain_laplace_closures",
            "group_chain_parameter_uncertainty_report",
        ),
    ];
    for (model, events, tag, evaluation_kind, report_kind) in cases {
        let dir = scratch(tag);
        let bundle = dir.join("bundle");
        let output = dir.join("fit.json");
        let run = mantra(&[
            "fit",
            model,
            events,
            "--max-iterations",
            "3",
            "--bundle",
            bundle.to_str().unwrap(),
            "--output",
            output.to_str().unwrap(),
        ]);
        assert!(
            run.status.success(),
            "{tag}: {}",
            String::from_utf8_lossy(&run.stderr)
        );
        let fit = read(&output);
        assert_eq!(fit["latent_structure"], tag);
        assert!(
            fit["uncertainty"].is_object(),
            "{tag}: uncertainty by default"
        );
        let manifest = read(&bundle.join("manifest.json"));
        assert_eq!(manifest["command"], "fit");
        let kinds: Vec<&str> = manifest["artifacts"]
            .as_array()
            .unwrap()
            .iter()
            .map(|a| a["kind"].as_str().unwrap())
            .collect();
        assert_eq!(kinds[0], "fit_estimates", "{tag}: {kinds:?}");
        assert_eq!(kinds[1], "fit_configuration", "{tag}: {kinds:?}");
        assert_eq!(kinds[2], evaluation_kind, "{tag}: {kinds:?}");
        assert_eq!(kinds.last().copied(), Some(report_kind), "{tag}: {kinds:?}");
        assert_eq!(read(&bundle.join("estimates.json")), fit);
        let _ = fs::remove_dir_all(&dir);
    }
}

/// A single-level fit carries the tag too, first, so every reader routes by one field.
#[test]
fn a_single_level_fit_is_tagged() {
    let output = mantra(&[
        "fit",
        SINGLE_MODEL,
        SINGLE_EVENTS,
        "--max-iterations",
        "2",
        "--no-uncertainty",
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(
        text.trim_start()
            .starts_with("{\n  \"latent_structure\": \"single_level\""),
        "{}",
        &text[..text.len().min(200)]
    );
}

/// `--occasion-metric dense` keeps the occasion metric's cross blocks, and the result and its
/// recorded configuration say so; the default writes no density.
#[test]
fn the_occasion_metric_density_is_named_in_the_result_and_the_configuration() {
    for (flags, label, recorded) in [
        (&[][..], "block-diagonal [fixed; omega; pi; residual]", None),
        (
            &["--occasion-metric", "dense"][..],
            "[fixed] and dense [omega; pi; residual]",
            Some("dense"),
        ),
    ] {
        let dir = scratch(if recorded.is_some() {
            "dense"
        } else {
            "diagonal"
        });
        let bundle = dir.join("bundle");
        let mut args = vec![
            "fit",
            OCCASION_MODEL,
            OCCASION_EVENTS,
            "--max-iterations",
            "1",
            "--no-uncertainty",
            "--bundle",
            bundle.to_str().unwrap(),
        ];
        args.extend_from_slice(flags);
        let output = mantra(&args);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let estimates = read(&bundle.join("estimates.json"));
        let metric = estimates["metric"].as_str().unwrap();
        assert!(metric.contains(label), "{metric}");
        let configuration = read(&bundle.join("configuration.json"));
        assert_eq!(
            configuration.get("metric_density").and_then(Value::as_str),
            recorded,
            "{configuration}"
        );
        let _ = fs::remove_dir_all(&dir);
    }
}

/// What the structured fitters would not read is refused by name, before any fit runs.
#[test]
fn what_a_structured_fit_would_not_read_is_refused_by_name() {
    let occasion = [OCCASION_MODEL, OCCASION_EVENTS];
    let group = [GROUP_MODEL, GROUP_EVENTS];
    let single = [SINGLE_MODEL, SINGLE_EVENTS];
    let cases: [(&[&str; 2], &[&str], &str); 7] = [
        (
            &occasion,
            &["--eta-predictor", "accepted-step"],
            "the eta predictor-corrector",
        ),
        (
            &group,
            &["--inner-treatment", "cold-start"],
            "an occasion inner treatment",
        ),
        (
            &single,
            &["--logdet-finite-difference-step", "1e-3"],
            "a log-determinant finite-difference step",
        ),
        (
            &occasion,
            &["--inexact-inner-max-iterations", "2"],
            "--inexact-inner-max-iterations",
        ),
        (&occasion, &["--lanes", "4"], "a lane count"),
        (
            &single,
            &["--occasion-metric", "dense"],
            "an occasion metric density",
        ),
        (
            &group,
            &["--occasion-metric", "block-diagonal"],
            "an occasion metric density",
        ),
    ];
    for (plan, flags, named) in cases {
        let mut args = vec!["fit", plan[0], plan[1], "--max-iterations", "1"];
        args.extend_from_slice(flags);
        let stderr = refused(&args);
        assert!(stderr.contains(named), "{flags:?}: {stderr}");
    }
}

/// `mantra uncertainty` reads a fit of any structure by its tag and estimates with that
/// structure's provider; `sir` reads single-level fits only and says so.
#[test]
fn uncertainty_routes_a_structured_fit_and_sir_refuses_one() {
    let dir = scratch("uncertainty");
    let fit_path = dir.join("fit.json");
    let fit = mantra(&[
        "fit",
        GROUP_MODEL,
        GROUP_EVENTS,
        "--max-iterations",
        "3",
        "--no-uncertainty",
        "--output",
        fit_path.to_str().unwrap(),
    ]);
    assert!(
        fit.status.success(),
        "{}",
        String::from_utf8_lossy(&fit.stderr)
    );
    let bundle = dir.join("bundle");
    let report_path = dir.join("report.json");
    let run = mantra(&[
        "uncertainty",
        GROUP_MODEL,
        GROUP_EVENTS,
        "--fit-result",
        fit_path.to_str().unwrap(),
        "--bundle",
        bundle.to_str().unwrap(),
        "--output",
        report_path.to_str().unwrap(),
    ]);
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let report = read(&report_path);
    assert_eq!(
        report["schema_version"],
        "mantra.group-parameter-uncertainty-report/v1alpha1"
    );
    let manifest = read(&bundle.join("manifest.json"));
    assert!(manifest["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .any(|a| a["kind"] == "group_parameter_uncertainty_report"));
    assert_eq!(
        read(&bundle.join("estimates.json"))["latent_structure"],
        "group"
    );
    let stderr = refused(&[
        "sir",
        GROUP_MODEL,
        GROUP_EVENTS,
        "--fit-result",
        fit_path.to_str().unwrap(),
    ]);
    assert!(stderr.contains("group-level plans"), "{stderr}");
    let _ = fs::remove_dir_all(&dir);
}

/// Issue #315: `fit-pipeline` runs a structured plan's stages with its structure's fitter, each
/// stage's settings its own; the authoritative stage's uncertainty comes from its structure's
/// provider, and `uncertainty` reads a structured stage result as its fit.
#[test]
fn fit_pipeline_runs_structured_stages_and_names_the_authoritative_one() {
    let dir = scratch("pipeline");
    let request = dir.join("pipeline.json");
    fs::write(
        &request,
        serde_json::to_vec(&serde_json::json!({
            "schema_version": "mantra.fit-pipeline-request/v1alpha1",
            "stages": [
                {"id": "short", "optimizer": "rtr", "continuation": "allow_finite_seed",
                 "config": {"max_iterations": 3}},
                {"id": "laplace", "optimizer": "rtr", "from": "short",
                 "config": {"max_iterations": 200}}
            ]
        }))
        .unwrap(),
    )
    .unwrap();
    let bundle = dir.join("bundle");
    let run = mantra(&[
        "fit-pipeline",
        GROUP_MODEL,
        GROUP_EVENTS,
        request.to_str().unwrap(),
        "--bundle",
        bundle.to_str().unwrap(),
    ]);
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let result = read(&bundle.join("pipeline-result.json"));
    assert_eq!(result["authoritative_stage"], "laplace");
    let stage = &result["stages"][1]["outcome"]["result"];
    assert_eq!(stage["payload"]["kind"], "structured_fit");
    assert_eq!(stage["payload"]["result"]["latent_structure"], "group");
    assert_eq!(stage["header"]["standing"]["groups"], 2);
    assert!(
        stage["payload"]["result"]["uncertainty"]["schema_version"]
            .as_str()
            .unwrap()
            .starts_with("mantra.group-parameter-uncertainty-report"),
        "{}",
        stage["payload"]["result"]["uncertainty"]
    );
    // A structured stage result is a fit a reader of any structure reads.
    let report = dir.join("report.json");
    let uncertainty = mantra(&[
        "uncertainty",
        GROUP_MODEL,
        GROUP_EVENTS,
        "--fit-result",
        bundle.join("stage-laplace.json").to_str().unwrap(),
        "--output",
        report.to_str().unwrap(),
    ]);
    assert!(
        uncertainty.status.success(),
        "{}",
        String::from_utf8_lossy(&uncertainty.stderr)
    );
    // A stage request on a structured plan carries its settings, and refuses the flags.
    let stage_request = dir.join("stage.json");
    fs::write(
        &stage_request,
        serde_json::to_vec(&serde_json::json!({
            "schema_version": "mantra.fit-stage-request/v1alpha1",
            "stage_id": "warm",
            "optimizer": "rtr",
            "config": {"max_iterations": 2},
            "latent_structure": {"occasion_inner": "warm_start"}
        }))
        .unwrap(),
    )
    .unwrap();
    let estimates = dir.join("estimates.json");
    let fit = mantra(&[
        "fit",
        OCCASION_MODEL,
        OCCASION_EVENTS,
        "--stage-request",
        stage_request.to_str().unwrap(),
        "--no-uncertainty",
        "--output",
        estimates.to_str().unwrap(),
    ]);
    assert!(
        fit.status.success(),
        "{}",
        String::from_utf8_lossy(&fit.stderr)
    );
    let estimates = read(&estimates);
    assert_eq!(estimates["latent_structure"], "occasion");
    assert_eq!(estimates["optimizer"], "rtr[occasion; warm_start]");
    let stderr = refused(&[
        "fit",
        OCCASION_MODEL,
        OCCASION_EVENTS,
        "--stage-request",
        stage_request.to_str().unwrap(),
        "--inner-treatment",
        "cold-start",
    ]);
    assert!(stderr.contains("--stage-request sets"), "{stderr}");
    // Both were once read and then dropped, without a word, beside a stage request.
    for flags in [
        &["--expected-curvature"][..],
        &["--prior-moment-nodes", "5"][..],
    ] {
        let mut args = vec![
            "fit",
            OCCASION_MODEL,
            OCCASION_EVENTS,
            "--stage-request",
            stage_request.to_str().unwrap(),
        ];
        args.extend(flags);
        let stderr = refused(&args);
        assert!(
            stderr.contains("--stage-request sets"),
            "{flags:?}: {stderr}"
        );
    }
    let _ = fs::remove_dir_all(&dir);
}

/// Issue #314: an optimizer the structure lists other than `rtr` steps the structure's fitter;
/// its result names it, and the bundle's configuration records it (an `rtr` bundle's does not).
#[test]
fn a_listed_optimizer_fits_a_structured_plan_and_its_bundle_records_it() {
    let dir = scratch("bfgs");
    let bundle = dir.join("bundle");
    let output = mantra(&[
        "fit",
        GROUP_MODEL,
        GROUP_EVENTS,
        "--optimizer",
        "bfgs",
        "--no-uncertainty",
        "--bundle",
        bundle.to_str().unwrap(),
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let estimates = read(&bundle.join("estimates.json"));
    assert_eq!(estimates["latent_structure"], "group");
    assert_eq!(estimates["optimizer"], "bfgs[group]");
    let configuration = read(&bundle.join("configuration.json"));
    assert_eq!(configuration["optimizer"], "bfgs", "{configuration}");
    let _ = fs::remove_dir_all(&dir);
}

/// Issue #314: a population search on a structured plan searches the structure's own variance
/// coordinate, and its bundle carries the request and the archive as a single-level search's does.
#[test]
fn a_population_search_fits_a_structured_plan_and_bundles_its_archive() {
    let dir = scratch("search");
    let bundle = dir.join("bundle");
    let output = mantra(&[
        "fit",
        GROUP_MODEL,
        GROUP_EVENTS,
        "--optimizer",
        "multistart",
        "--search-request",
        "crates/mantra-cli/tests/fixtures/probe_search_group.json",
        "--no-uncertainty",
        "--bundle",
        bundle.to_str().unwrap(),
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let estimates = read(&bundle.join("estimates.json"));
    assert_eq!(estimates["latent_structure"], "group");
    assert_eq!(estimates["optimizer"], "multistart");
    assert_eq!(estimates["global_search"]["polish"]["optimizer"], "bfgs");
    let manifest = read(&bundle.join("manifest.json"));
    let kinds: Vec<&str> = manifest["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| a["kind"].as_str().unwrap())
        .collect();
    assert!(kinds.contains(&"global_search_request"), "{kinds:?}");
    assert!(kinds.contains(&"global_search_archive"), "{kinds:?}");
    let _ = fs::remove_dir_all(&dir);
}

/// Issue #325: the group, group-chain and group-with-occasion fitters read a held request: a held
/// structural parameter and a held residual scale stay at their declared numbers, the result
/// carries the request, and the report tags the held entry with no standard error beside the free
/// ones'.
#[test]
fn the_group_fitters_read_a_held_request_and_report_their_uncertainty() {
    let dir = scratch("group-held");
    let structures = [
        ("group", GROUP_MODEL, GROUP_EVENTS),
        ("group-chain", CHAIN_MODEL, CHAIN_EVENTS),
        ("group-occasion", GROUP_OCCASION_MODEL, GROUP_EVENTS),
    ];
    for (name, model, events) in structures {
        for (index, id) in ["V", "SIGMA_ADD"].into_iter().enumerate() {
            let label = format!("{name}, holding {id}");
            let request = dir.join(format!("{name}-held{index}.json"));
            fs::write(
                &request,
                format!(
                    r#"{{"schema_version":"mantra.held-parameter-request/v1alpha1","held":[{{"kind":"parameter","id":"{id}"}}]}}"#
                ),
            )
            .unwrap();
            let out = dir.join(format!("{name}-fit{index}.json"));
            let output = mantra(&[
                "fit",
                model,
                events,
                "--held-request",
                request.to_str().unwrap(),
                "--max-iterations",
                "6",
                "--output",
                out.to_str().unwrap(),
            ]);
            assert!(
                output.status.success(),
                "{label}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            let result = read(&out);
            let body = result.get("result").unwrap_or(&result);
            assert_eq!(
                body["held"]["held"].as_array().map(Vec::len),
                Some(1),
                "{label}"
            );
            assert!(
                body.get("uncertainty_unavailable").is_none(),
                "{label}: {}",
                body["uncertainty_unavailable"]
            );
            let declared = read(&root().join(model));
            let value = |m: &Value| {
                m["parameters"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|p| p["id"] == id)
                    .unwrap()["value"]
                    .clone()
            };
            assert_eq!(
                value(&body["model"]),
                value(&declared["scientific_model"]),
                "{label}: the held number moved"
            );
            let tagged: Vec<(String, bool)> = body["uncertainty"]["parameter_summaries"]
                .as_array()
                .unwrap_or_else(|| panic!("{label}: the fit carries its uncertainty report"))
                .iter()
                .filter(|p| !p["descriptor"]["derivation"].is_null())
                .map(|p| {
                    (
                        p["descriptor"]["parameter"].as_str().unwrap().to_string(),
                        p["natural"]["standard_deviation"].is_null(),
                    )
                })
                .collect();
            assert_eq!(tagged, vec![(id.to_string(), true)], "{label}");
        }
    }
    let _ = fs::remove_dir_all(&dir);
}

/// Issue #325: the group, group-with-occasion and group-chain fitters hold a cell, a correlation and a
/// group of a group tier's own `Sigma` (a tier of two effects, the second acting on `V`), keep the
/// declared number, and report the held entry tagged beside the free ones' standard errors.
#[test]
fn a_group_tier_fit_holds_a_cell_a_correlation_and_a_group_and_reports_them() {
    let dir = scratch("group-tier-held");
    // (structure, model, events, block's place among the model's blocks, its id, the report's prefix)
    let structures = [
        ("group", GROUP_MODEL, GROUP_EVENTS, 1, "IOG", "sigma_group"),
        (
            "group-occasion",
            GROUP_OCCASION_MODEL,
            GROUP_EVENTS,
            2,
            "IOG",
            "sigma_group",
        ),
        (
            "group-chain",
            CHAIN_MODEL,
            CHAIN_EVENTS,
            1,
            "IOG_SITE",
            "sigma_tier",
        ),
    ];
    for (structure, model_path, events, at, block, prefix) in structures {
        let cell = format!("{prefix}_covariance[KAPPA_SITE_V,KAPPA_SITE]");
        let variance = format!("{prefix}_variance[KAPPA_SITE_V]");
        type Tagged<'a> = Vec<(&'a str, &'a str, bool)>;
        let cases: [(String, f64, Tagged); 3] = [
            (
                format!(
                    r#"{{"kind":"covariance_cell","block":"{block}","effects":["KAPPA_SITE","KAPPA_SITE_V"]}}"#
                ),
                0.01,
                vec![(&cell, "held_fixed", true)],
            ),
            (
                format!(
                    r#"{{"kind":"correlation_cell","block":"{block}","effects":["KAPPA_SITE","KAPPA_SITE_V"]}}"#
                ),
                0.01,
                vec![(&cell, "held_correlation", false)],
            ),
            (
                format!(
                    r#"{{"kind":"random_effect_group","block":"{block}","effects":["KAPPA_SITE_V"]}}"#
                ),
                0.0,
                vec![(&cell, "held_fixed", true), (&variance, "held_fixed", true)],
            ),
        ];
        for (index, (target, cross, expected)) in cases.iter().enumerate() {
            let label = format!("{structure}, {target}");
            let mut document = read(&root().join(model_path));
            let model = &mut document["scientific_model"];
            // Each fixture's tier has one effect, `KAPPA_SITE`; a second acts on `V`.
            model["random_effects"][at]["effects"] =
                serde_json::json!(["KAPPA_SITE", "KAPPA_SITE_V"]);
            model["random_effects"][at]["covariance"] =
                serde_json::json!([[0.09, cross], [cross, 0.05]]);
            model["individual_parameters"][1]["expression"] = serde_json::json!({
                "op": "multiply",
                "args": [
                    {"op": "fixed", "id": "V"},
                    {"op": "exp", "arg": {"op": "random_effect", "id": "KAPPA_SITE_V"}}
                ]
            });
            let model_file = dir.join(format!("{structure}-model{index}.json"));
            fs::write(&model_file, serde_json::to_vec(&document).unwrap()).unwrap();
            let request = dir.join(format!("{structure}-held{index}.json"));
            fs::write(
                &request,
                format!(
                    r#"{{"schema_version":"mantra.held-parameter-request/v1alpha1","held":[{target}]}}"#
                ),
            )
            .unwrap();
            let out = dir.join(format!("{structure}-fit{index}.json"));
            let output = mantra(&[
                "fit",
                model_file.to_str().unwrap(),
                events,
                "--held-request",
                request.to_str().unwrap(),
                "--max-iterations",
                "6",
                "--output",
                out.to_str().unwrap(),
            ]);
            assert!(
                output.status.success(),
                "{label}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            let result = read(&out);
            let body = result.get("result").unwrap_or(&result);
            assert_eq!(
                body["held"]["held"].as_array().map(Vec::len),
                Some(1),
                "{label}"
            );
            assert!(
                body.get("uncertainty_unavailable").is_none(),
                "{label}: {}",
                body["uncertainty_unavailable"]
            );
            let tagged: Vec<(String, String, bool)> = body["uncertainty"]["parameter_summaries"]
                .as_array()
                .unwrap_or_else(|| panic!("{label}: the fit carries its uncertainty report"))
                .iter()
                .filter(|p| !p["descriptor"]["derivation"].is_null())
                .map(|p| {
                    (
                        p["descriptor"]["parameter"].as_str().unwrap().to_string(),
                        p["descriptor"]["derivation"]["kind"]
                            .as_str()
                            .unwrap()
                            .to_string(),
                        p["natural"]["standard_deviation"].is_null(),
                    )
                })
                .collect();
            let expected: Vec<(String, String, bool)> = expected
                .iter()
                .map(|(name, kind, none)| (name.to_string(), kind.to_string(), *none))
                .collect();
            assert_eq!(tagged, expected, "{label}");
            // A held cell or group is the declared number; a held correlation keeps its ratio instead.
            let tier = &body["model"]["random_effects"][at]["covariance"];
            match (expected[0].1.as_str(), expected.len()) {
                ("held_fixed", 1) => {
                    assert_eq!(
                        tier[1][0].as_f64(),
                        Some(*cross),
                        "{label}: the held cell moved"
                    )
                }
                ("held_fixed", _) => {
                    assert_eq!(
                        tier[1][1].as_f64(),
                        Some(0.05),
                        "{label}: the held variance moved"
                    )
                }
                _ => {
                    let ratio = tier[1][0].as_f64().unwrap()
                        / (tier[0][0].as_f64().unwrap() * tier[1][1].as_f64().unwrap()).sqrt();
                    let declared = 0.01 / (0.09_f64 * 0.05).sqrt();
                    assert!(
                        (ratio - declared).abs() < 1e-9,
                        "{label}: {ratio} vs {declared}"
                    );
                }
            }
        }
    }
    let _ = fs::remove_dir_all(&dir);
}

/// Issue #325: a structured pipeline stage fits the plan the caller's held request leaves, and its
/// header names what it held.
#[test]
fn a_structured_pipeline_stage_holds_what_the_request_holds() {
    let dir = scratch("pipeline-held");
    let request = dir.join("pipeline.json");
    fs::write(
        &request,
        serde_json::to_vec(&serde_json::json!({
            "schema_version": "mantra.fit-pipeline-request/v1alpha1",
            "stages": [{"id": "laplace", "optimizer": "rtr", "config": {"max_iterations": 5}}]
        }))
        .unwrap(),
    )
    .unwrap();
    let held = dir.join("held.json");
    fs::write(
        &held,
        r#"{"schema_version":"mantra.held-parameter-request/v1alpha1","held":[{"kind":"parameter","id":"V"}]}"#,
    )
    .unwrap();
    let bundle = dir.join("bundle");
    let run = mantra(&[
        "fit-pipeline",
        GROUP_MODEL,
        GROUP_EVENTS,
        request.to_str().unwrap(),
        "--held-request",
        held.to_str().unwrap(),
        "--bundle",
        bundle.to_str().unwrap(),
    ]);
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let result = read(&bundle.join("pipeline-result.json"));
    let stage = &result["stages"][0]["outcome"]["result"];
    assert_eq!(stage["header"]["held"], serde_json::json!(["V"]));
    assert_eq!(
        stage["payload"]["result"]["held"]["held"][0]["id"], "V",
        "the stage's fit carries the request"
    );
    let _ = fs::remove_dir_all(&dir);
}

/// Issue #325: a population search on a held occasion plan searches only the free coordinates. The held
/// cell's own coordinate is not one the plan has, so a request naming it is refused by name, and a search
/// over the others returns a model whose cell is the declared number to the bit, with the request
/// carried.
#[test]
fn a_population_search_over_a_held_occasion_plan_searches_the_free_coordinates() {
    let dir = scratch("occasion-held-search");
    let held = dir.join("held.json");
    fs::write(
        &held,
        r#"{"schema_version":"mantra.held-parameter-request/v1alpha1","held":[{"kind":"covariance_cell","block":"IIV","effects":["ETA_CL","ETA_V"]}]}"#,
    )
    .unwrap();
    let search = |label: &str, target: &str, offset: &str| {
        let request = dir.join(format!("search-{label}.json"));
        fs::write(
            &request,
            format!(
                r#"{{"schema_version":"mantra.global-search-request/v1alpha2","algorithm":{{"kind":"multistart","starts":2,"include_package_start":true,"same_optimum_radius":0.01}},"coordinates":[{{"target":{target},"range":{{"chart_offset":[-{offset},{offset}]}}}},{{"target":{{"kind":"parameter","id":"CL"}},"range":{{"chart_offset":[-0.05,0.05]}}}}],"held":"package_values","box_policy":{{"kind":"reflect"}},"budget":{{"evaluations":3}},"seed":306,"polish":{{"optimizer":"rtr","representatives":2,"alternative_optimum_tolerance":1e-3}}}}"#
            ),
        )
        .unwrap();
        let out = dir.join(format!("fit-{label}.json"));
        let output = mantra(&[
            "fit",
            OCCASION_MODEL,
            OCCASION_EVENTS,
            "--held-request",
            held.to_str().unwrap(),
            "--optimizer",
            "multistart",
            "--search-request",
            request.to_str().unwrap(),
            "--no-uncertainty",
            "--max-iterations",
            "6",
            "--output",
            out.to_str().unwrap(),
        ]);
        (output, out)
    };

    // The held cell is IIV's (ETA_V, ETA_CL), the strict-lower coordinate (1, 0): not a coordinate here.
    let (refused, _) = search(
        "held",
        r#"{"kind":"covariance_factor","effects":["ETA_V","ETA_CL"]}"#,
        "0.2",
    );
    assert!(
        !refused.status.success(),
        "the held cell's coordinate was searched"
    );
    let message = String::from_utf8_lossy(&refused.stderr);
    assert!(
        message.contains("ETA_V") && message.contains("ETA_CL") && message.contains("held"),
        "{message}"
    );

    let (accepted, out) = search(
        "free",
        r#"{"kind":"covariance_factor","effects":["ETA_V","ETA_V"]}"#,
        "0.2",
    );
    assert!(
        accepted.status.success(),
        "{}",
        String::from_utf8_lossy(&accepted.stderr)
    );
    let result = read(&out);
    let body = result.get("result").unwrap_or(&result);
    assert_eq!(body["optimizer"], "multistart");
    assert_eq!(body["held"]["held"].as_array().map(Vec::len), Some(1));
    let labels: Vec<&str> = body["global_search"]["coordinates"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["label"].as_str().unwrap())
        .collect();
    assert_eq!(labels, ["omega_log_cholesky_1_1", "log_CL"]);
    let block = &body["model"]["random_effects"][0];
    assert_eq!(block["id"], "IIV");
    assert_eq!(
        block["covariance"][1][0].as_f64(),
        Some(0.01),
        "the held cell moved: {}",
        block["covariance"]
    );
    let _ = fs::remove_dir_all(&dir);
}

/// Issue #325: the occasion level's own interior cell. A model with two occasion-level effects (the
/// fixture's `KAPPA_CL` and a `KAPPA_V` on the volume) fit with their covariance held keeps the
/// declared number to the bit in its fitted model, and its report tags that entry held with no
/// standard error, the variances beside it free.
#[test]
fn an_occasion_fit_holds_a_pi_cell_and_reports_it() {
    let dir = scratch("occasion-held-pi");
    let mut model = read(&root().join(OCCASION_MODEL));
    let scientific = &mut model["scientific_model"];
    scientific["random_effects"][1]["effects"] = serde_json::json!(["KAPPA_CL", "KAPPA_V"]);
    scientific["random_effects"][1]["covariance"] =
        serde_json::json!([[0.04, 0.012], [0.012, 0.03]]);
    scientific["individual_parameters"][1]["expression"] = serde_json::json!({
        "op": "multiply", "args": [
            {"op": "fixed", "id": "V"},
            {"op": "exp", "arg": {"op": "add", "args": [
                {"op": "random_effect", "id": "ETA_V"},
                {"op": "random_effect", "id": "KAPPA_V"}]}}]
    });
    let model_path = dir.join("two_kappa.model.json");
    fs::write(&model_path, serde_json::to_vec(&model).unwrap()).unwrap();
    let request = dir.join("held.json");
    fs::write(
        &request,
        r#"{"schema_version":"mantra.held-parameter-request/v1alpha1","held":[
            {"kind":"covariance_cell","block":"IOV","effects":["KAPPA_CL","KAPPA_V"]}]}"#,
    )
    .unwrap();
    let out = dir.join("fit.json");
    let output = mantra(&[
        "fit",
        model_path.to_str().unwrap(),
        OCCASION_EVENTS,
        "--held-request",
        request.to_str().unwrap(),
        "--max-iterations",
        "6",
        "--output",
        out.to_str().unwrap(),
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result = read(&out);
    let body = result.get("result").unwrap_or(&result);
    assert_eq!(body["held"]["held"].as_array().map(Vec::len), Some(1));
    assert_eq!(
        body["model"]["random_effects"][1]["covariance"][1][0],
        serde_json::json!(0.012),
        "the held number moved"
    );
    assert!(
        body.get("uncertainty_unavailable").is_none(),
        "{}",
        body["uncertainty_unavailable"]
    );
    let tagged: Vec<(String, String, bool)> = body["uncertainty"]["parameter_summaries"]
        .as_array()
        .expect("the fit carries its uncertainty report")
        .iter()
        .filter(|p| !p["descriptor"]["derivation"].is_null())
        .map(|p| {
            (
                p["descriptor"]["parameter"].as_str().unwrap().to_string(),
                p["descriptor"]["derivation"]["kind"]
                    .as_str()
                    .unwrap()
                    .to_string(),
                p["natural"]["standard_deviation"].is_null(),
            )
        })
        .collect();
    assert_eq!(
        tagged,
        vec![(
            "pi_covariance[KAPPA_V,KAPPA_CL]".to_string(),
            "held_fixed".to_string(),
            true
        )]
    );
}

/// Issue #325: the occasion fitter reads a held request. A held structural parameter, a held
/// covariance cell and a held correlation stay at their declared numbers in the fitted model, the
/// result carries the request, and its uncertainty report tags the held entry (a held number gets
/// no standard error, a held correlation keeps the cell's, estimated through its variances).
#[test]
fn an_occasion_fit_reads_a_held_request_and_reports_its_uncertainty() {
    let dir = scratch("occasion-held");
    let cases = [
        (
            r#"{"kind":"parameter","id":"V"}"#,
            "V is held at its declared value",
        ),
        (
            r#"{"kind":"covariance_cell","block":"IIV","effects":["ETA_CL","ETA_V"]}"#,
            "the cell is held at its declared value",
        ),
        (
            r#"{"kind":"correlation_cell","block":"IIV","effects":["ETA_CL","ETA_V"]}"#,
            "the correlation is held",
        ),
    ];
    for (index, (target, what)) in cases.iter().enumerate() {
        let request = dir.join(format!("held{index}.json"));
        fs::write(
            &request,
            format!(
                r#"{{"schema_version":"mantra.held-parameter-request/v1alpha1","held":[{target}]}}"#
            ),
        )
        .unwrap();
        let out = dir.join(format!("fit{index}.json"));
        let output = mantra(&[
            "fit",
            OCCASION_MODEL,
            OCCASION_EVENTS,
            "--held-request",
            request.to_str().unwrap(),
            "--max-iterations",
            "6",
            "--output",
            out.to_str().unwrap(),
        ]);
        assert!(
            output.status.success(),
            "{what}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let result = read(&out);
        let body = result.get("result").unwrap_or(&result);
        assert_eq!(
            body["held"]["held"].as_array().map(Vec::len),
            Some(1),
            "{what}"
        );
        assert!(
            body.get("uncertainty_unavailable").is_none(),
            "{what}: {}",
            body["uncertainty_unavailable"]
        );
        let tagged: Vec<(String, String, bool)> = body["uncertainty"]["parameter_summaries"]
            .as_array()
            .unwrap_or_else(|| panic!("{what}: the fit carries its uncertainty report"))
            .iter()
            .filter(|p| !p["descriptor"]["derivation"].is_null())
            .map(|p| {
                (
                    p["descriptor"]["parameter"].as_str().unwrap().to_string(),
                    p["descriptor"]["derivation"]["kind"]
                        .as_str()
                        .unwrap()
                        .to_string(),
                    p["natural"]["standard_deviation"].is_null(),
                )
            })
            .collect();
        let (name, kind, no_standard_error) = match index {
            0 => ("V", "held_fixed", true),
            1 => ("omega_covariance[ETA_V,ETA_CL]", "held_fixed", true),
            _ => ("omega_covariance[ETA_V,ETA_CL]", "held_correlation", false),
        };
        assert_eq!(
            tagged,
            vec![(name.to_string(), kind.to_string(), no_standard_error)],
            "{what}"
        );
        let model = &body["model"];
        let declared = read(&root().join(OCCASION_MODEL));
        let cov = |m: &Value| m["random_effects"][0]["covariance"].clone();
        if target.contains("covariance_cell") {
            assert_eq!(
                cov(model)[1][0],
                cov(&declared["scientific_model"])[1][0],
                "{what}"
            );
        } else if target.contains("\"parameter\"") {
            let value = |m: &Value| {
                m["parameters"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|p| p["id"] == "V")
                    .unwrap()["value"]
                    .clone()
            };
            assert_eq!(value(model), value(&declared["scientific_model"]), "{what}");
        } else {
            let omega = cov(model);
            let rho = omega[1][0].as_f64().unwrap()
                / (omega[0][0].as_f64().unwrap() * omega[1][1].as_f64().unwrap()).sqrt();
            let declared_omega = cov(&declared["scientific_model"]);
            let declared_rho = declared_omega[1][0].as_f64().unwrap()
                / (declared_omega[0][0].as_f64().unwrap() * declared_omega[1][1].as_f64().unwrap())
                    .sqrt();
            assert!((rho - declared_rho).abs() < 1e-12, "{what}: {rho}");
        }
    }
    let _ = fs::remove_dir_all(&dir);
}

/// Issue #325: a correlation held beside a later column. `ETA_KA` and `ETA_V` are neither first in
/// their group, so the plan is compiled with `ETA_V` first; the fit is the one a model that declares
/// `ETA_V` first makes of the same request, to the optimum, and its model lists the effects in the
/// order it ran in, the held correlation preserved and tagged with the standard error it has.
#[test]
fn a_correlation_beside_a_later_column_is_the_fit_of_the_order_that_puts_it_first() {
    let dir = scratch("later-column");
    let source = root().join("validation/parameter_holding/fixtures");
    let events = source.join("cell_population.events.json");
    let mut declared = read(&source.join("cell_initial.model.json"));
    let block = &mut declared["scientific_model"]["random_effects"][0];
    // A nonzero covariance between the two later effects, so the held correlation is a number.
    block["covariance"] =
        serde_json::json!([[0.07, 0.03, 0.0], [0.03, 0.13, 0.04], [0.0, 0.04, 0.2]]);
    // The same model with `ETA_V` declared first.
    let mut first = declared.clone();
    first["scientific_model"]["random_effects"][0]["effects"] =
        serde_json::json!(["ETA_V", "ETA_CL", "ETA_KA"]);
    first["scientific_model"]["random_effects"][0]["covariance"] =
        serde_json::json!([[0.13, 0.03, 0.04], [0.03, 0.07, 0.0], [0.04, 0.0, 0.2]]);
    let fit = |name: &str, model: &Value| {
        let model_path = dir.join(format!("{name}.model.json"));
        fs::write(&model_path, serde_json::to_vec(model).unwrap()).unwrap();
        let request = dir.join(format!("{name}.request.json"));
        fs::write(
            &request,
            r#"{"schema_version":"mantra.held-parameter-request/v1alpha1","held":[
                {"kind":"correlation_cell","block":"IIV","effects":["ETA_KA","ETA_V"]}]}"#,
        )
        .unwrap();
        let out = dir.join(format!("{name}.fit.json"));
        let output = mantra(&[
            "fit",
            model_path.to_str().unwrap(),
            events.to_str().unwrap(),
            "--held-request",
            request.to_str().unwrap(),
            "--max-iterations",
            "200",
            "--output",
            out.to_str().unwrap(),
        ]);
        assert!(
            output.status.success(),
            "{name}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let result = read(&out);
        result.get("result").cloned().unwrap_or(result)
    };
    let later = fit("later", &declared);
    let early = fit("early", &first);
    for (name, body) in [("later", &later), ("early", &early)] {
        assert_eq!(body["converged"], true, "{name}");
    }
    let cell = |body: &Value| {
        let block = &body["model"]["random_effects"][0];
        let position = |id: &str| {
            block["effects"]
                .as_array()
                .unwrap()
                .iter()
                .position(|e| e == id)
                .unwrap()
        };
        let (v, k) = (position("ETA_V"), position("ETA_KA"));
        let c = |i: usize, j: usize| block["covariance"][i][j].as_f64().unwrap();
        (
            block["effects"].clone(),
            c(k, v) / (c(k, k) * c(v, v)).sqrt(),
        )
    };
    let (order, rho) = cell(&later);
    assert_eq!(order, serde_json::json!(["ETA_V", "ETA_CL", "ETA_KA"]));
    let declared_rho = 0.04 / (0.13f64 * 0.2).sqrt();
    assert!(
        (rho - declared_rho).abs() < 1e-10,
        "{rho} against {declared_rho}"
    );
    // The same slice, so the same optimum.
    let (objective, other) = (
        later["objective"].as_f64().unwrap(),
        early["objective"].as_f64().unwrap(),
    );
    assert!(
        (objective - other).abs() <= 1e-6 * objective.abs().max(1.0),
        "{objective} against {other}"
    );
    let tagged = |body: &Value| -> Vec<(String, String)> {
        body["uncertainty"]["parameter_summaries"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|p| !p["descriptor"]["derivation"].is_null())
            .filter(|p| p["descriptor"]["derivation"]["kind"] != "independent")
            .map(|p| {
                (
                    p["descriptor"]["parameter"].as_str().unwrap().to_string(),
                    p["descriptor"]["derivation"]["kind"]
                        .as_str()
                        .unwrap()
                        .to_string(),
                )
            })
            .collect()
    };
    assert_eq!(
        tagged(&later),
        vec![(
            "omega_covariance[ETA_KA,ETA_V]".to_string(),
            "held_correlation".to_string()
        )]
    );
    // The request is carried as the plan named it.
    assert_eq!(later["held"]["held"].as_array().map(Vec::len), Some(1));
}

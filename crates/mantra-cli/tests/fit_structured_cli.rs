//! `mantra fit` on every latent structure (issue #185): a plan with an occasion level, a group
//! level, a chain of group tiers or a group level with occasions is fitted by `rtr`'s
//! trust-region fitter of that structure, its result tagged by the structure, its bundle written
//! as `fit` with that structure's own artifacts; what that fitter would not read is refused by
//! name.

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
    let cases: [(&[&str; 2], &[&str], &str); 9] = [
        (
            &occasion,
            &["--optimizer", "bfgs"],
            "bfgs fits single-level plans only",
        ),
        (&occasion, &["--held-request", "x.json"], "--held-request"),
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

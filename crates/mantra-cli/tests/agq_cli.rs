//! The adaptive Gauss-Hermite request on the command line (issue #252): `mantra fit --agq-nodes N`
//! reaches the fitter, is stated in the result and the run bundle, flows into the default
//! uncertainty report, and is rejected rather than ignored where a command cannot honor it.

use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

const MODEL: &str = "validation/basic/fixtures/simple_initial.model.json";
const EVENTS: &str = "validation/basic/fixtures/simple_population.events.json";

fn mantra(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(args)
        .output()
        .unwrap()
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mantra-agq-cli-{}-{name}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn fit(extra: &[&str], output: &Path) -> Output {
    let mut args = vec![
        "fit",
        MODEL,
        EVENTS,
        "--max-iterations",
        "30",
        "--output",
        output.to_str().unwrap(),
    ];
    args.extend_from_slice(extra);
    mantra(&args)
}

fn json(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

#[test]
fn omitting_the_flag_or_asking_for_one_node_is_the_laplace_fit_byte_for_byte() {
    let dir = scratch("one-node");
    let (default, one) = (dir.join("default.json"), dir.join("one.json"));
    assert!(fit(&[], &default).status.success());
    assert!(fit(&["--agq-nodes", "1"], &one).status.success());
    assert_eq!(fs::read(&default).unwrap(), fs::read(&one).unwrap());
    let result = json(&default);
    assert_eq!(
        result["population_evaluation"]["objective_name"],
        "LaplaceContinuous"
    );
    assert!(result.get("marginal_approximation").is_none());
}

/// Fails under: the flag not reaching `FitConfig` (the objective keeps the Laplace name), a result
/// that does not declare the approximation, an uncertainty report still labelled Laplace, or the
/// bundle's recorded configuration/policy omitting the choice.
#[test]
fn agq_nodes_reach_the_fitter_the_result_the_uncertainty_report_and_the_bundle() {
    let dir = scratch("agq");
    let output = dir.join("agq.json");
    let bundle = dir.join("bundle");
    let run = fit(
        &[
            "--agq-nodes",
            "3",
            "--max-quadrature-points",
            "5000",
            "--bundle",
            bundle.to_str().unwrap(),
        ],
        &output,
    );
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let result = json(&output);
    assert_eq!(
        result["population_evaluation"]["objective_name"],
        "AdaptiveGaussHermiteContinuous"
    );
    let declaration = &result["marginal_approximation"];
    assert_eq!(
        declaration["objective_name"],
        "AdaptiveGaussHermiteContinuous"
    );
    assert_eq!(declaration["nodes_per_dimension"], 3);
    assert_eq!(declaration["max_quadrature_points_per_subject"], 5000);
    assert_eq!(
        declaration["nodes_per_subject"].as_u64().unwrap(),
        3u64.pow(declaration["random_effect_dimension"].as_u64().unwrap() as u32)
    );
    assert!(result["converged"].as_bool().unwrap());
    // Every subject carries its grid byproducts.
    for subject in result["population_evaluation"]["subjects"]
        .as_array()
        .unwrap()
    {
        assert!(subject["quadrature"]["effective_nodes"].as_f64().unwrap() >= 1.0);
    }
    // The default uncertainty report is the AGQ one.
    let metric = &result["uncertainty"]["provenance"]["metric"];
    assert_eq!(metric["kind"], "observed_agq_hessian");
    assert!(metric["objective"]
        .as_str()
        .unwrap()
        .contains("AdaptiveGaussHermiteContinuous"));
    // The bundle records the request and the policy guard.
    let recorded = fs::read_dir(&bundle)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect::<Vec<_>>();
    let configuration = recorded
        .iter()
        .find(|path| path.file_name().unwrap() == "configuration.json")
        .unwrap_or_else(|| panic!("configuration.json missing from {recorded:?}"));
    let configuration = json(&configuration.clone());
    assert_eq!(
        configuration["marginal_approximation"]["kind"],
        "adaptive_gauss_hermite_continuous"
    );
    assert_eq!(
        configuration["marginal_approximation"]["adaptive_gauss_hermite_continuous"]
            ["nodes_per_dimension"]
            .as_u64()
            .or_else(|| configuration["marginal_approximation"]["nodes_per_dimension"].as_u64()),
        Some(3)
    );
    let policy = recorded
        .iter()
        .find(|path| path.file_name().unwrap() == "runtime-policy.json")
        .unwrap();
    assert_eq!(
        json(&policy.clone())["max_quadrature_points_per_subject"],
        5000
    );
}

#[test]
fn a_grid_over_the_guard_is_refused_with_both_sizes_and_never_reduced() {
    let dir = scratch("guard");
    let run = fit(
        &["--agq-nodes", "5", "--max-quadrature-points", "100"],
        &dir.join("out.json"),
    );
    assert!(!run.status.success());
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(
        stderr.contains("125") && stderr.contains("100"),
        "requested and permitted sizes must both be reported: {stderr}"
    );
}

#[test]
fn unsupported_requests_are_rejected_by_name() {
    let dir = scratch("reject");
    // An optimizer that is not routed through the adaptive grid.
    let run = fit(
        &["--agq-nodes", "3", "--optimizer", "joint-simultaneous"],
        &dir.join("joint.json"),
    );
    assert!(!run.status.success());
    assert!(String::from_utf8_lossy(&run.stderr).contains("AdaptiveGaussHermiteContinuous"));
    // The fit of an occasion- or group-level plan, which minimizes LaplaceContinuous, does not
    // silently ignore an adaptive grid (issue #185).
    for (model, events) in [
        (
            "fixtures/one_compartment_oral_iov_formulation.model.json",
            "fixtures/one_compartment_oral_iov.events.json",
        ),
        (
            "fixtures/one_compartment_iv_bolus_group_only.model.json",
            "fixtures/one_compartment_iv_bolus_group_iov.events.json",
        ),
        (
            "fixtures/one_compartment_iv_bolus_group_iov.model.json",
            "fixtures/one_compartment_iv_bolus_group_iov.events.json",
        ),
    ] {
        let run = mantra(&["fit", model, events, "--agq-nodes", "3"]);
        assert!(!run.status.success(), "{model} must not accept --agq-nodes");
        assert!(
            String::from_utf8_lossy(&run.stderr).contains("AdaptiveGaussHermiteContinuous"),
            "{model}: {}",
            String::from_utf8_lossy(&run.stderr)
        );
    }
    // Zero nodes is not a request.
    let run = fit(&["--agq-nodes", "0"], &dir.join("zero.json"));
    assert!(!run.status.success());
}

#[test]
fn identifiability_rejects_an_undeclared_objective_at_an_agq_fit_by_name() {
    let dir = scratch("anchor");
    let output = dir.join("agq.json");
    assert!(fit(&["--agq-nodes", "3", "--no-uncertainty"], &output)
        .status
        .success());
    let request = dir.join("identifiability.request.json");
    fs::write(
        &request,
        serde_json::json!({
            "schema_version": "mantra.identifiability-request/v1alpha1",
            "mode": "post_fit",
            "operator": {"kind": "eta_zero_expected_fim"}
        })
        .to_string(),
    )
    .unwrap();
    let run = mantra(&[
        "identifiability",
        MODEL,
        EVENTS,
        "--request",
        request.to_str().unwrap(),
        "--fit-report",
        output.to_str().unwrap(),
    ]);
    assert!(
        !run.status.success(),
        "identifiability must not accept an AGQ fit result silently"
    );
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(
        stderr.contains("mantra identifiability")
            && stderr.contains("AdaptiveGaussHermiteContinuous"),
        "the rejection must come from the AGQ guard and name it: {stderr}"
    );
}

#[test]
fn laplace_adequacy_reports_the_prediction_beside_the_measured_grid_gain() {
    let dir = scratch("adequacy");
    let output = dir.join("adequacy.json");
    let run = mantra(&[
        "laplace-adequacy",
        MODEL,
        EVENTS,
        "--agq-nodes",
        "5",
        "--output",
        output.to_str().unwrap(),
    ]);
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let report = json(&output);
    assert_eq!(
        report["schema_version"],
        "mantra.laplace-adequacy-report/v1alpha1"
    );
    assert_eq!(report["objective_name"], "LaplaceContinuous");
    assert_eq!(
        report["corrected_objective_name"],
        "LaplaceSecondOrderCorrectedContinuous"
    );
    let subjects = report["subjects"].as_array().unwrap();
    assert!(!subjects.is_empty());
    for subject in subjects {
        let predicted = subject["predicted_log_marginal_gain"].as_f64().unwrap();
        let terms = subject["kurtosis_term"].as_f64().unwrap()
            + subject["skewness_trace_term"].as_f64().unwrap()
            + subject["skewness_full_term"].as_f64().unwrap();
        assert!((predicted - terms).abs() < 1e-12 * predicted.abs().max(1.0));
        assert!(subject["measured_log_marginal_gain"].is_number());
        assert!(
            (subject["corrected_laplace_nll"].as_f64().unwrap()
                - (subject["laplace_nll"].as_f64().unwrap() - predicted))
                .abs()
                < 1e-12
        );
    }
    let measured = &report["totals"]["measured"];
    assert_eq!(measured["nodes_per_dimension"], 5);
    assert!(report["non_claims"]
        .as_str()
        .unwrap()
        .contains("value-only"));
    // The information comparison is asked for: it is not there otherwise, and it changes nothing
    // beside it.
    assert!(report.get("information").is_none());
    let run = mantra(&["laplace-adequacy", MODEL, EVENTS, "--information"]);
    assert!(!run.status.success());
    assert!(String::from_utf8_lossy(&run.stderr).contains("--agq-nodes"));
    let run = mantra(&[
        "laplace-adequacy",
        MODEL,
        EVENTS,
        "--agq-nodes",
        "5",
        "--information",
        "--output",
        output.to_str().unwrap(),
    ]);
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let mut asked = json(&output);
    let information = asked
        .as_object_mut()
        .unwrap()
        .remove("information")
        .unwrap();
    assert_eq!(asked, report);
    // The package's starting values are no optimum: the grid's own observed Hessian has a negative
    // direction there, which is said, and nothing is compared in it.
    assert_eq!(information["outcome"], "reference_not_positive_definite");
    assert_eq!(information["reference_inertia"]["negative"], 1);
    let size = |value: &Value| value.as_array().unwrap().len();
    assert_eq!(
        size(&information["reference_information"]),
        size(&information["parameters"])
    );
    assert!(information.get("relative_eigenvalues").is_none());
    // One node has no gain to measure over the Laplace term.
    let run = mantra(&["laplace-adequacy", MODEL, EVENTS, "--agq-nodes", "1"]);
    assert!(!run.status.success());
}

/// Issue #53: `--fit` reads the report at a fit's estimates and says which fit; there, unlike at
/// the package's starting values, both observed Hessians are positive definite and compared.
#[test]
fn laplace_adequacy_reads_at_a_fit_and_names_it() {
    let dir = scratch("adequacy-at-fit");
    let (estimates, output) = (dir.join("estimates.json"), dir.join("adequacy.json"));
    let fitted = fit(&[], &estimates);
    assert!(
        fitted.status.success(),
        "{}",
        String::from_utf8_lossy(&fitted.stderr)
    );
    let adequacy = |extra: &[&str]| {
        let mut args = vec![
            "laplace-adequacy",
            MODEL,
            EVENTS,
            "--agq-nodes",
            "5",
            "--information",
            "--output",
            output.to_str().unwrap(),
        ];
        args.extend_from_slice(extra);
        let run = mantra(&args);
        assert!(
            run.status.success(),
            "{}",
            String::from_utf8_lossy(&run.stderr)
        );
        json(&output)
    };
    let at_start = adequacy(&[]);
    assert!(at_start.get("fitted_estimates").is_none());
    let at_fit = adequacy(&["--fit", estimates.to_str().unwrap()]);
    let record = &at_fit["fitted_estimates"];
    assert_eq!(record["objective"], "LaplaceContinuous");
    assert!(record["digest"].as_str().unwrap().starts_with("sha256:"));
    // The fit's own objective is the report's Laplace objective at its estimates.
    let objective = json(&estimates)["population_evaluation"]["objective"]
        .as_f64()
        .unwrap();
    let laplace = at_fit["totals"]["laplace_objective"].as_f64().unwrap();
    assert!(
        (laplace - objective).abs() < 1e-8 * objective.abs(),
        "{laplace} against the fit's {objective}"
    );
    assert_ne!(at_start["totals"], at_fit["totals"]);
    assert_eq!(
        at_start["information"]["outcome"],
        "reference_not_positive_definite"
    );
    assert_eq!(at_fit["information"]["outcome"], "compared");
}

#[test]
fn geometry_scores_the_adaptive_objective_for_the_adaptive_information_kind() {
    let dir = scratch("geometry-kind");
    let request = dir.join("geometry.request.json");
    let write = |ebe: bool| {
        fs::write(
            &request,
            serde_json::json!({
                "schema_version": "mantra.geometry-request/v1alpha2",
                "information_kind": {"population_agq_nll_observed_hessian": {"nodes_per_dimension": 5}},
                "finite_difference_step": 1e-4,
                "rank_relative_tolerance": 1e-10,
                "ill_condition_threshold": 1e8,
                "fixed_chart_radius": 0.1,
                "information_distance": 1.0,
                "information_scaled_chart_radius_cap": 0.5,
                "weak_direction_count": 1,
                "ebe_sensitivity_diagnostic": ebe
            })
            .to_string(),
        )
        .unwrap();
    };
    write(false);
    let output = dir.join("geometry.json");
    let run = mantra(&[
        "geometry",
        MODEL,
        EVENTS,
        "--request",
        request.to_str().unwrap(),
        "--output",
        output.to_str().unwrap(),
    ]);
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let report = json(&output);
    assert_eq!(
        report["provenance"]["objective"],
        "AdaptiveGaussHermiteContinuous (5 nodes per dimension)"
    );
    // The Laplace STOP-gradient diagnostic is not an adaptive quantity: rejected by name.
    write(true);
    let run = mantra(&[
        "geometry",
        MODEL,
        EVENTS,
        "--request",
        request.to_str().unwrap(),
    ]);
    assert!(!run.status.success());
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(
        stderr.contains("PopulationAgqNllObservedHessian")
            && stderr.contains("ebe_sensitivity_diagnostic"),
        "{stderr}"
    );
}

#[test]
fn explore_rejects_an_undeclared_objective_at_an_agq_fit_by_name() {
    let dir = scratch("explore-anchor");
    let fit_path = dir.join("agq.json");
    let explore_fixtures = "validation/explore/fixtures";
    let model = format!("{explore_fixtures}/simple.model.json");
    let events = format!("{explore_fixtures}/simple.events.json");
    let fitted = mantra(&[
        "fit",
        &model,
        &events,
        "--agq-nodes",
        "3",
        "--no-uncertainty",
        "--output",
        fit_path.to_str().unwrap(),
    ]);
    assert!(
        fitted.status.success(),
        "{}",
        String::from_utf8_lossy(&fitted.stderr)
    );
    let run = mantra(&[
        "explore",
        &model,
        &events,
        &format!("{explore_fixtures}/radial_observed_chart.request.json"),
        "--fit-report",
        fit_path.to_str().unwrap(),
    ]);
    assert!(
        !run.status.success(),
        "explore must not anchor at an AGQ fit result"
    );
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(
        stderr.contains("mantra explore") && stderr.contains("AdaptiveGaussHermiteContinuous"),
        "{stderr}"
    );
}

#[test]
fn iov_lumped_fits_under_the_adaptive_objective_and_says_so() {
    let dir = scratch("iov-lumped");
    let output = dir.join("iov.json");
    let run = mantra(&[
        "fit",
        "fixtures/one_compartment_oral_iov_lumped.model.json",
        "fixtures/one_compartment_oral_iov_lumped.events.json",
        "--agq-nodes",
        "3",
        "--no-uncertainty",
        "--max-iterations",
        "3",
        "--output",
        output.to_str().unwrap(),
    ]);
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let result: serde_json::Value = serde_json::from_slice(&fs::read(&output).unwrap()).unwrap();
    let declaration = &result["marginal_approximation"];
    assert_eq!(
        declaration["objective_name"],
        "AdaptiveGaussHermiteContinuous"
    );
    assert_eq!(declaration["random_effect_dimension"], 5);
    assert_eq!(declaration["nodes_per_subject"], 243);
}

const EXPLORE_FIXTURES: &str = "validation/explore/fixtures";

fn agq_fit_for_explore(dir: &Path, nodes: &str) -> PathBuf {
    let fit_path = dir.join("agq.json");
    let fitted = mantra(&[
        "fit",
        &format!("{EXPLORE_FIXTURES}/simple.model.json"),
        &format!("{EXPLORE_FIXTURES}/simple.events.json"),
        "--agq-nodes",
        nodes,
        "--no-uncertainty",
        "--output",
        fit_path.to_str().unwrap(),
    ]);
    assert!(
        fitted.status.success(),
        "{}",
        String::from_utf8_lossy(&fitted.stderr)
    );
    fit_path
}

fn explore_request(dir: &Path, name: &str, nodes: usize, evaluand: &str) -> PathBuf {
    let path = dir.join(name);
    fs::write(
        &path,
        serde_json::json!({
            "schema_version": "mantra.surface-exploration-request/v1alpha1",
            "anchor": {"kind": "fit_report"},
            "marginal_approximation": {
                "kind": "adaptive_gauss_hermite_continuous",
                "nodes_per_dimension": nodes
            },
            "axes": [{"coordinate": "log_CL",
                      "range": {"kind": "chart_offset_from_anchor", "min": -0.1, "max": 0.1}}],
            "nuisance_treatment": {"kind": "held_at_anchor"},
            "evaluands": [{"id": "nll", "kind": evaluand}],
            "design": {"kind": "tensor_grid", "points_per_axis": 3},
            "summaries": []
        })
        .to_string(),
    )
    .unwrap();
    path
}

#[test]
fn explore_scores_the_declared_adaptive_objective_at_an_agq_fit() {
    let dir = scratch("explore-agq");
    let fit_path = agq_fit_for_explore(&dir, "3");
    let model = format!("{EXPLORE_FIXTURES}/simple.model.json");
    let events = format!("{EXPLORE_FIXTURES}/simple.events.json");
    let report_path = dir.join("explore.json");
    let request = explore_request(&dir, "ok.json", 3, "adaptive_gauss_hermite_observed_nll");
    let run = mantra(&[
        "explore",
        &model,
        &events,
        request.to_str().unwrap(),
        "--fit-report",
        fit_path.to_str().unwrap(),
        "--output",
        report_path.to_str().unwrap(),
    ]);
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let report = json(&report_path);
    let description = report["evaluands"][0]["description"].as_str().unwrap();
    assert!(
        description.contains("AdaptiveGaussHermiteContinuous (3 nodes per dimension)"),
        "{description}"
    );
    assert_eq!(report["denominators"]["failed"], 0);

    // A different node count is a different surface than the one that was fitted.
    let other = explore_request(&dir, "other.json", 5, "adaptive_gauss_hermite_observed_nll");
    let run = mantra(&[
        "explore",
        &model,
        &events,
        other.to_str().unwrap(),
        "--fit-report",
        fit_path.to_str().unwrap(),
    ]);
    assert!(!run.status.success());
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(
        stderr.contains("3 nodes per dimension") && stderr.contains("5 nodes per dimension"),
        "the mismatch must name both node counts: {stderr}"
    );
}

// Issue #266: `--resume` continues only a stream scored under this request's objective, request and
// anchor; points from a different objective are never spliced into one surface.
#[test]
fn explore_resume_refuses_a_stream_from_another_objective_or_request() {
    let dir = scratch("explore-resume");
    let model = format!("{EXPLORE_FIXTURES}/simple.model.json");
    let events = format!("{EXPLORE_FIXTURES}/simple.events.json");
    let run = |request: &Path, bundle: &str, resume: Option<&Path>| {
        let mut args = vec![
            "explore",
            model.as_str(),
            events.as_str(),
            request.to_str().unwrap(),
            "--bundle",
        ];
        let bundle = dir.join(bundle);
        args.push(bundle.to_str().unwrap());
        if let Some(path) = resume {
            args.push("--resume");
            args.push(path.to_str().unwrap());
        }
        mantra(&args)
    };
    // An adaptive request anchored at the model's own values, with an optional grid factor.
    let adaptive = |name: &str, nodes: usize, grid_factor: Option<&str>| {
        let path = dir.join(name);
        let mut approximation = serde_json::json!({
            "kind": "adaptive_gauss_hermite_continuous",
            "nodes_per_dimension": nodes
        });
        if let Some(factor) = grid_factor {
            approximation["grid_factor"] = factor.into();
        }
        fs::write(
            &path,
            serde_json::json!({
                "schema_version": "mantra.surface-exploration-request/v1alpha1",
                "anchor": {"kind": "model"},
                "marginal_approximation": approximation,
                "axes": [{"coordinate": "log_CL",
                          "range": {"kind": "chart_offset_from_anchor", "min": -0.1, "max": 0.1}}],
                "nuisance_treatment": {"kind": "held_at_anchor"},
                "evaluands": [{"id": "nll", "kind": "adaptive_gauss_hermite_observed_nll"}],
                "design": {"kind": "tensor_grid", "points_per_axis": 3},
                "summaries": []
            })
            .to_string(),
        )
        .unwrap();
        path
    };
    let laplace = root().join(EXPLORE_FIXTURES).join("cl_held.request.json");
    let stderr = |output: &Output| String::from_utf8_lossy(&output.stderr).into_owned();

    // A Laplace stream resumed under an adaptive request names both objectives.
    let first = run(&laplace, "laplace-bundle", None);
    assert!(first.status.success(), "{}", stderr(&first));
    let laplace_stream = dir.join("laplace-bundle/points.ndjson");
    let three = adaptive("three.json", 3, None);
    let refused = run(&three, "x1", Some(&laplace_stream));
    assert!(!refused.status.success());
    let message = stderr(&refused);
    assert!(
        message.contains("objective (marginal_approximation)")
            && message.contains("laplace_continuous")
            && message.contains("adaptive_gauss_hermite_continuous"),
        "{message}"
    );

    // An adaptive stream resumes under the identical request, but not under another grid factor
    // or node count, and the objective line says which.
    let first = run(&three, "adaptive-bundle", None);
    assert!(first.status.success(), "{}", stderr(&first));
    let adaptive_stream = dir.join("adaptive-bundle/points.ndjson");
    let resumed = run(&three, "x2", Some(&adaptive_stream));
    assert!(resumed.status.success(), "{}", stderr(&resumed));
    let factor = adaptive("factor.json", 3, Some("inverse_transpose_cholesky"));
    let refused = run(&factor, "x3", Some(&adaptive_stream));
    assert!(!refused.status.success());
    let message = stderr(&refused);
    assert!(
        message.contains("objective (marginal_approximation)")
            && message.contains("inverse_transpose_cholesky"),
        "{message}"
    );
    let five = adaptive("five.json", 5, None);
    let refused = run(&five, "x4", Some(&adaptive_stream));
    assert!(!refused.status.success());
    assert!(stderr(&refused).contains("objective (marginal_approximation)"));
}

#[test]
fn explore_sensitivity_accepts_an_agq_fit_and_names_its_objective() {
    let dir = scratch("sensitivity-agq");
    let fit_path = agq_fit_for_explore(&dir, "3");
    let request_path = dir.join("sensitivity.request.json");
    let mut request: serde_json::Value = serde_json::from_slice(
        &fs::read(format!(
            "../../{EXPLORE_FIXTURES}/sensitivity_trajectory.request.json"
        ))
        .unwrap(),
    )
    .unwrap();
    request["anchor"] = serde_json::json!({"kind": "fit_report"});
    fs::write(&request_path, request.to_string()).unwrap();
    let report_path = dir.join("sensitivity.json");
    let run = mantra(&[
        "explore-sensitivity",
        &format!("{EXPLORE_FIXTURES}/simple.model.json"),
        &format!("{EXPLORE_FIXTURES}/simple.events.json"),
        request_path.to_str().unwrap(),
        "--fit-report",
        fit_path.to_str().unwrap(),
        "--output",
        report_path.to_str().unwrap(),
    ]);
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let report = json(&report_path);
    assert_eq!(report["anchor_kind"], "fit_report");
    assert_eq!(report["anchor_objective"], "AdaptiveGaussHermiteContinuous");
    assert!(!report["trajectory_rows"].as_array().unwrap().is_empty());
}

#[test]
fn identifiability_assesses_the_declared_adaptive_objective_at_an_agq_fit() {
    let dir = scratch("identifiability-agq");
    let fit_path = dir.join("agq.json");
    assert!(fit(&["--agq-nodes", "3", "--no-uncertainty"], &fit_path)
        .status
        .success());
    let request = dir.join("identifiability.request.json");
    let write = |nodes: usize| {
        fs::write(
            &request,
            serde_json::json!({
                "schema_version": "mantra.identifiability-request/v1alpha1",
                "mode": "post_fit",
                "operator": {"kind": "adaptive_gauss_hermite_observed_hessian", "block": "full_theta"},
                "marginal_approximation": {
                    "kind": "adaptive_gauss_hermite_continuous",
                    "nodes_per_dimension": nodes
                }
            })
            .to_string(),
        )
        .unwrap();
    };
    write(3);
    let output = dir.join("identifiability.json");
    let run = mantra(&[
        "identifiability",
        MODEL,
        EVENTS,
        "--request",
        request.to_str().unwrap(),
        "--fit-report",
        fit_path.to_str().unwrap(),
        "--output",
        output.to_str().unwrap(),
    ]);
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let report = json(&output);
    assert_eq!(
        report["operator"]["kind"],
        serde_json::json!({"population_agq_nll_observed_hessian": {"nodes_per_dimension": 3}})
    );
    assert_eq!(
        report["operator"]["positive_semidefinite_by_construction"],
        false
    );

    // A different node count than the one that was fitted is a different surface.
    write(5);
    let run = mantra(&[
        "identifiability",
        MODEL,
        EVENTS,
        "--request",
        request.to_str().unwrap(),
        "--fit-report",
        fit_path.to_str().unwrap(),
    ]);
    assert!(!run.status.success());
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(
        stderr.contains("3 nodes per dimension") && stderr.contains("5 nodes per dimension"),
        "the mismatch must name both node counts: {stderr}"
    );
}

/// `--agq-grid-factor` (the FeRx orientation `L_H^-T`) reaches the optimizer, is stated in the
/// result's declaration and in the uncertainty report's objective, changes the fitted objective
/// (a tensor grid is not rotation-invariant), and is refused where there is no grid to orient.
#[test]
fn the_grid_factor_flag_reaches_the_fit_the_declaration_and_the_uncertainty_report() {
    let dir = scratch("grid-factor");
    let (default, other) = (dir.join("default.json"), dir.join("other.json"));
    assert!(fit(&["--agq-nodes", "3"], &default).status.success());
    let run = fit(
        &[
            "--agq-nodes",
            "3",
            "--agq-grid-factor",
            "inverse-transpose-cholesky",
        ],
        &other,
    );
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let (default, other) = (json(&default), json(&other));
    // The default's declaration is unchanged on the wire; the other factor is stated.
    assert!(default["marginal_approximation"]
        .get("grid_factor")
        .is_none());
    assert_eq!(
        other["marginal_approximation"]["grid_factor"],
        "inverse_transpose_cholesky"
    );
    assert!(other["marginal_approximation"]["scale"]
        .as_str()
        .unwrap()
        .contains("L_H^-T"));
    assert_ne!(
        default["objective"], other["objective"],
        "a different grid orientation is a different objective at a finite n"
    );
    // The uncertainty report is the other factor's observed Hessian and says so.
    let metric = &other["uncertainty"]["provenance"]["metric"];
    assert_eq!(metric["kind"], "observed_agq_hessian");
    assert!(
        metric["objective"]
            .as_str()
            .unwrap()
            .contains("inverse_transpose_cholesky"),
        "{metric}"
    );
    assert!(!default["uncertainty"]["provenance"]["metric"]["objective"]
        .as_str()
        .unwrap()
        .contains("inverse_transpose_cholesky"));

    // A factor without a multi-node grid has nothing to orient: refused, never ignored.
    for extra in [
        vec!["--agq-grid-factor", "inverse-transpose-cholesky"],
        vec![
            "--agq-nodes",
            "1",
            "--agq-grid-factor",
            "inverse-transpose-cholesky",
        ],
    ] {
        let run = fit(&extra, &dir.join("refused.json"));
        assert!(!run.status.success(), "{extra:?}");
        let stderr = String::from_utf8_lossy(&run.stderr);
        assert!(
            stderr.contains("--agq-grid-factor") && stderr.contains("--agq-nodes"),
            "{stderr}"
        );
    }
}

/// An AGQ fit anchors an explore request only when the request declares the same grid, factor
/// included: the surface of one orientation at the estimate of another is a different objective.
#[test]
fn explore_requires_the_fitted_grid_factor_as_well_as_the_node_count() {
    let dir = scratch("explore-factor");
    let fit_path = dir.join("agq.json");
    let fitted = mantra(&[
        "fit",
        &format!("{EXPLORE_FIXTURES}/simple.model.json"),
        &format!("{EXPLORE_FIXTURES}/simple.events.json"),
        "--agq-nodes",
        "3",
        "--agq-grid-factor",
        "inverse-transpose-cholesky",
        "--no-uncertainty",
        "--output",
        fit_path.to_str().unwrap(),
    ]);
    assert!(
        fitted.status.success(),
        "{}",
        String::from_utf8_lossy(&fitted.stderr)
    );
    let model = format!("{EXPLORE_FIXTURES}/simple.model.json");
    let events = format!("{EXPLORE_FIXTURES}/simple.events.json");
    let request = |name: &str, factor: Option<&str>| -> PathBuf {
        let mut approximation = serde_json::json!({
            "kind": "adaptive_gauss_hermite_continuous",
            "nodes_per_dimension": 3
        });
        if let Some(factor) = factor {
            approximation["grid_factor"] = factor.into();
        }
        let path = dir.join(name);
        fs::write(
            &path,
            serde_json::json!({
                "schema_version": "mantra.surface-exploration-request/v1alpha1",
                "anchor": {"kind": "fit_report"},
                "marginal_approximation": approximation,
                "axes": [{"coordinate": "log_CL",
                          "range": {"kind": "chart_offset_from_anchor", "min": -0.1, "max": 0.1}}],
                "nuisance_treatment": {"kind": "held_at_anchor"},
                "evaluands": [{"id": "nll", "kind": "adaptive_gauss_hermite_observed_nll"}],
                "design": {"kind": "tensor_grid", "points_per_axis": 3},
                "summaries": []
            })
            .to_string(),
        )
        .unwrap();
        path
    };
    let run = |request: &Path| {
        mantra(&[
            "explore",
            &model,
            &events,
            request.to_str().unwrap(),
            "--fit-report",
            fit_path.to_str().unwrap(),
        ])
    };
    // Same node count, default factor: a different surface than the fitted one.
    let wrong = run(&request("default-factor.json", None));
    assert!(!wrong.status.success());
    let stderr = String::from_utf8_lossy(&wrong.stderr);
    assert!(
        stderr.contains("grid factor inverse_transpose_cholesky") && stderr.contains("grid_factor"),
        "the mismatch must name the factor: {stderr}"
    );
    // Declaring the fitted factor is accepted, and the surface says which orientation it scored.
    let right = request("fitted-factor.json", Some("inverse_transpose_cholesky"));
    let output = dir.join("explore.json");
    let ok = mantra(&[
        "explore",
        &model,
        &events,
        right.to_str().unwrap(),
        "--fit-report",
        fit_path.to_str().unwrap(),
        "--output",
        output.to_str().unwrap(),
    ]);
    assert!(
        ok.status.success(),
        "{}",
        String::from_utf8_lossy(&ok.stderr)
    );
    let description = json(&output)["evaluands"][0]["description"]
        .as_str()
        .unwrap()
        .to_string();
    assert!(
        description.contains("inverse_transpose_cholesky"),
        "{description}"
    );
}

/// `--agq-anchor prior-floored` reaches the fit and is stated in its declaration and its uncertainty
/// report's objective. On this data set no subject's prior-whitened conditional Hessian has an
/// eigenvalue below one, so the floored objective is the default one bit for bit and the fit is
/// the same fit; the anchor is refused where there is no grid to scale.
#[test]
fn the_grid_anchor_flag_is_stated_and_is_the_default_grid_where_nothing_is_floored() {
    let dir = scratch("grid-anchor");
    let (default, floored) = (dir.join("default.json"), dir.join("floored.json"));
    assert!(fit(&["--agq-nodes", "3"], &default).status.success());
    let run = fit(
        &["--agq-nodes", "3", "--agq-anchor", "prior-floored"],
        &floored,
    );
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let (default, floored) = (json(&default), json(&floored));
    assert!(default["marginal_approximation"].get("anchor").is_none());
    assert_eq!(floored["marginal_approximation"]["anchor"], "prior_floored");
    assert!(floored["marginal_approximation"]["scale"]
        .as_str()
        .unwrap()
        .contains("H_f"));
    assert_eq!(default["objective"], floored["objective"]);
    assert_eq!(default["estimates"], floored["estimates"]);
    assert!(floored["uncertainty"]["provenance"]["metric"]["objective"]
        .as_str()
        .unwrap()
        .contains("prior_floored"));

    // An anchor with no grid is refused, never ignored. One node under the floored anchor is a
    // grid of its own, not resolved to the Laplace objective.
    let run = fit(
        &["--agq-anchor", "prior-floored"],
        &dir.join("refused.json"),
    );
    assert!(!run.status.success());
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(
        stderr.contains("--agq-anchor") && stderr.contains("--agq-nodes"),
        "{stderr}"
    );
    let one = dir.join("one.json");
    assert!(
        fit(&["--agq-nodes", "1", "--agq-anchor", "prior-floored"], &one)
            .status
            .success()
    );
    let one = json(&one);
    assert_ne!(
        one["population_evaluation"]["objective_name"],
        "LaplaceContinuous"
    );
    assert_eq!(one["marginal_approximation"]["anchor"], "prior_floored");
}

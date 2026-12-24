//! Issue #231: `mantra fit --optimizer` and the library agree on what an optimizer is called. The
//! catalog (`mantra optimizers`) is the one list; the CLI accepts every spelling it holds and
//! advertises exactly the ones it marks advertised.

use mantra_api::fit::OptimizerKind;
use serde_json::Value;
use std::path::PathBuf;
use std::process::Command;

const MODEL: &str = "validation/basic/fixtures/simple_initial.model.json";
const EVENTS: &str = "validation/basic/fixtures/simple_population.events.json";

fn run_mantra(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../.."))
        .args(args)
        .output()
        .unwrap()
}

/// The search request a population search (issue #306) needs on this test's model, as extra
/// arguments; none for any other optimizer.
fn search_request_args(spelling: &str) -> Vec<&'static str> {
    match spelling.parse::<OptimizerKind>() {
        Ok(OptimizerKind::Gage) => vec![
            "--search-request",
            "crates/mantra-cli/tests/fixtures/probe_search_gage.json",
        ],
        Ok(OptimizerKind::CmaEs) => vec![
            "--search-request",
            "crates/mantra-cli/tests/fixtures/probe_search_cma_es.json",
        ],
        Ok(OptimizerKind::Multistart) => vec![
            "--search-request",
            "crates/mantra-cli/tests/fixtures/probe_search_multistart.json",
        ],
        Ok(OptimizerKind::Ess) => vec![
            "--search-request",
            "crates/mantra-cli/tests/fixtures/probe_search_ess.json",
        ],
        // The first-order recovery step optimizes its own objective (issue #305) and writes a
        // stage result.
        Ok(OptimizerKind::FullFisherRaoTrustRegion) => {
            vec!["--population-objective", "first-order-gaussian-continuous"]
        }
        // So does the iterative two-stage stage (issue #307).
        Ok(OptimizerKind::IterativeTwoStage) => {
            vec!["--population-objective", "iterative-two-stage-gaussian"]
        }
        // And the SAEM reference stage (issue #54), on a schedule short enough for a probe.
        // And the importance-sampling evaluation (issue #54), with a handful of draws.
        Ok(OptimizerKind::ImportanceSampling) => vec![
            "--population-objective",
            "importance-sampling-continuous",
            "--importance-request",
            "crates/mantra-cli/tests/fixtures/probe_importance.json",
        ],
        // And importance-sampling EM (issue #304), for one iterate of a handful of draws.
        Ok(OptimizerKind::ImportanceEm) => vec![
            "--population-objective",
            "importance-sampling-em",
            "--importance-em-request",
            "crates/mantra-cli/tests/fixtures/probe_importance_em.json",
        ],
        // And the variational stage (issue #55), for two iterations of a handful of draws.
        Ok(OptimizerKind::Variational) => vec![
            "--population-objective",
            "gaussian-variational-bound",
            "--variational-request",
            "crates/mantra-cli/tests/fixtures/probe_variational.json",
        ],
        // And the posterior samplers (issue #304), for two short chains under a proper prior.
        Ok(OptimizerKind::Nuts | OptimizerKind::MetropolisGibbs) => vec![
            "--population-objective",
            "bayesian-joint-continuous",
            "--population-prior",
            "crates/mantra-cli/tests/fixtures/probe_population_prior.json",
            "--sampling-request",
            "crates/mantra-cli/tests/fixtures/probe_sampling.json",
        ],
        // And NPAG (issue #304), on a small grid with three cycles.
        Ok(OptimizerKind::Npag) => vec![
            "--population-objective",
            "discrete-mixing-continuous",
            "--support-request",
            "crates/mantra-cli/tests/fixtures/probe_support.json",
        ],
        Ok(OptimizerKind::Saem) => vec![
            "--population-objective",
            "stochastic-approximation-em",
            "--saem-request",
            "crates/mantra-cli/tests/fixtures/probe_saem.json",
        ],
        Ok(OptimizerKind::GroupLasso) => vec![
            "--group-lasso-request",
            "validation/covariates_bayesian/fixtures/wt.group-lasso-request.json",
        ],
        _ => Vec::new(),
    }
}

fn fitted_optimizer_label(spelling: &str) -> String {
    // A penalized fit (issue #368) needs coefficients to penalize, which this test's model has
    // none of: it runs on the covariate fixture with its request.
    let penalized = spelling
        .parse::<OptimizerKind>()
        .is_ok_and(OptimizerKind::is_penalized);
    let (model, events) = if penalized {
        (
            "validation/covariates_bayesian/fixtures/wt_coefficients.model.json",
            "validation/basic/fixtures/simple_covariate.events.json",
        )
    } else {
        (MODEL, EVENTS)
    };
    let mut args = vec![
        "fit",
        model,
        events,
        "--optimizer",
        spelling,
        "--max-iterations",
        "1",
        "--no-uncertainty",
    ];
    args.extend(search_request_args(spelling));
    let output = run_mantra(&args);
    assert!(
        output.status.success(),
        "--optimizer {spelling}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: Value = serde_json::from_slice(&output.stdout).unwrap();
    // A recovery stage's result names its optimizer in its header.
    result["optimizer"]
        .as_str()
        .or_else(|| result["header"]["optimizer"].as_str())
        .unwrap()
        .to_owned()
}

/// `--no-uncertainty` on every kind of stage result (issue #475): a first-order fit leaves its
/// uncertainty out and says why, and changes nothing else; every other stage computes none, so its
/// result is the same with the flag. Fails under: the flag accepted and ignored.
#[test]
fn no_uncertainty_is_honoured_by_every_stage_kind() {
    let mut kinds = std::collections::BTreeSet::new();
    for kind in OptimizerKind::ALL {
        if kind.fits_marginal_objective() {
            continue;
        }
        let run = |extra: &[&str]| -> Value {
            let mut args = vec![
                "fit",
                MODEL,
                EVENTS,
                "--optimizer",
                kind.name(),
                "--max-iterations",
                "1",
            ];
            args.extend(search_request_args(kind.name()));
            args.extend(extra);
            let output = run_mantra(&args);
            assert!(
                output.status.success(),
                "{}: {}",
                kind.name(),
                String::from_utf8_lossy(&output.stderr)
            );
            without_timings(serde_json::from_slice(&output.stdout).unwrap())
        };
        let mut with = run(&[]);
        let without = run(&["--no-uncertainty"]);
        let result = &without["payload"]["result"];
        assert!(result.get("uncertainty").is_none(), "{}", kind.name());
        if kind == OptimizerKind::FullFisherRaoTrustRegion {
            assert!(result["uncertainty_not_requested"]
                .as_str()
                .unwrap()
                .contains("--no-uncertainty"));
            let fit = with["payload"]["result"].as_object_mut().unwrap();
            assert!(fit.remove("uncertainty").unwrap().is_object());
            fit.insert(
                "uncertainty_not_requested".into(),
                result["uncertainty_not_requested"].clone(),
            );
        }
        assert_eq!(with, without, "{}", kind.name());
        kinds.insert(without["payload"]["kind"].as_str().unwrap().to_owned());
    }
    // Every stage kind but the two marginal ones, whose uncertainty is their caller's step.
    assert_eq!(kinds.len(), 8, "{kinds:?}");
}

/// A result without its wall times.
fn without_timings(mut value: Value) -> Value {
    match &mut value {
        Value::Object(map) => {
            map.retain(|key, _| !key.contains("seconds") && !key.contains("wall_time"));
            for child in map.values_mut() {
                *child = without_timings(child.take());
            }
        }
        Value::Array(items) => {
            for child in items {
                *child = without_timings(child.take());
            }
        }
        _ => {}
    }
    value
}

/// Fails under: the CLI keeping its own list of accepted values, which rejected six spellings the
/// library parses (`l-bfgs`, `riemannian_bfgs`, ...) before the fit ever saw them.
#[test]
fn fit_accepts_every_spelling_the_library_parses() {
    for kind in OptimizerKind::ALL {
        let spec = kind.spec();
        let canonical = fitted_optimizer_label(spec.name);
        for alias in spec.aliases {
            assert_eq!(
                fitted_optimizer_label(alias.text),
                canonical,
                "{}",
                alias.text
            );
        }
    }
}

/// The help text lists the advertised spellings only; an unadvertised alias is accepted, not
/// promoted.
#[test]
fn fit_help_advertises_only_the_advertised_spellings() {
    let output = run_mantra(&["fit", "--help"]);
    let help = String::from_utf8(output.stdout).unwrap();
    let listed = help
        .lines()
        .skip_while(|line| !line.contains("--optimizer"))
        .find_map(|line| line.split("[possible values: ").nth(1))
        .and_then(|line| line.trim_end().strip_suffix(']'))
        .expect("the --optimizer possible values line")
        .split(", ")
        .collect::<Vec<_>>();
    assert_eq!(listed, OptimizerKind::advertised_spellings());
    assert!(OptimizerKind::accepted_spellings().len() > listed.len());
}

#[test]
fn the_optimizers_command_prints_the_catalog() {
    let output = run_mantra(&["optimizers"]);
    assert!(output.status.success());
    let catalog: Value = serde_json::from_slice(&output.stdout).unwrap();
    let names = catalog
        .as_array()
        .or_else(|| catalog["optimizers"].as_array())
        .expect("a list of optimizers")
        .iter()
        .map(|entry| entry["name"].as_str().unwrap().to_owned())
        .collect::<Vec<_>>();
    assert_eq!(names, OptimizerKind::ALL.map(|kind| kind.name().to_owned()));
}

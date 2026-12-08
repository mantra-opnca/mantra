//! The covariate figures from report files (issue #380): `plot covariate-effects`,
//! `frem-variability`, `covariate-search` and `covariate-correlation` read a report by its
//! schema, draw what it holds on the scale and with the interval asked for, and refuse by name a
//! report of another kind, a flag that belongs to another view and a source that cannot supply
//! the figure. The reports here are written by hand, so every expected number is stated.

use serde_json::{json, Value};
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};

const EVENTS: &str = "validation/covariate_plotset/fixtures/population.events.json";
const SCREENING: &str = "fixtures/screening/wt_covariates.covariate-screening-report.json";
const SELECTION: &str = "fixtures/postre/simple.selection.json";
/// The standard normal's 90th percentile: an 80% Wald interval's multiplier.
const Z80: f64 = 1.2815515655446004;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn mantra(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(args)
        .output()
        .unwrap()
}

fn figure(args: &[&str]) -> Value {
    let output = mantra(args);
    assert!(
        output.status.success(),
        "mantra {}: {}",
        args.join(" "),
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

fn failure(args: &[&str]) -> String {
    let output = mantra(args);
    assert!(
        !output.status.success(),
        "mantra {} succeeded",
        args.join(" ")
    );
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn refused(args: &[&str], phrase: &str) {
    let message = failure(args);
    assert!(message.contains(phrase), "{phrase}: {message}");
}

struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "mantra-covariate-plot-{name}-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn write(&self, name: &str, value: &Value) -> String {
        let path = self.0.join(name);
        fs::write(&path, serde_json::to_vec(value).unwrap()).unwrap();
        path.display().to_string()
    }

    fn text(&self, name: &str, text: &str) -> String {
        let path = self.0.join(name);
        fs::write(&path, text).unwrap();
        path.display().to_string()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn notes(figure: &Value) -> Vec<String> {
    figure["notes"]
        .as_array()
        .map(|notes| {
            notes
                .iter()
                .map(|n| n.as_str().unwrap().to_string())
                .collect()
        })
        .unwrap_or_default()
}

fn has_note(figure: &Value, text: &str) {
    assert!(
        notes(figure).iter().any(|n| n.contains(text)),
        "no note with `{text}` among {:#?}",
        notes(figure)
    );
}

fn table<'a>(figure: &'a Value, id: &str) -> &'a Value {
    figure["tables"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["id"] == id)
        .unwrap_or_else(|| panic!("no table {id}"))
}

fn column<'a>(figure: &'a Value, id: &str, name: &str) -> &'a Value {
    table(figure, id)["columns"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("no column {name} in {id}"))
}

fn numbers(figure: &Value, id: &str, name: &str) -> Vec<f64> {
    column(figure, id, name)["values"]["data"]
        .as_array()
        .unwrap_or_else(|| panic!("{id}.{name} is not a number column"))
        .iter()
        .map(|v| v.as_f64().unwrap_or(f64::NAN))
        .collect()
}

fn texts(figure: &Value, id: &str, name: &str) -> Vec<String> {
    let values = &column(figure, id, name)["values"];
    // A category column holds codes into its levels; a text column holds the texts.
    if let (Some(levels), Some(codes)) = (values["levels"].as_array(), values["codes"].as_array()) {
        return codes
            .iter()
            .map(|code| match code.as_u64() {
                Some(code) => levels[code as usize].as_str().unwrap().to_string(),
                None => String::new(),
            })
            .collect();
    }
    values["data"]
        .as_array()
        .unwrap_or_else(|| panic!("{id}.{name} is not a text column"))
        .iter()
        .map(|v| v.as_str().unwrap_or("").to_string())
        .collect()
}

/// The names of the layers of one geometry, in order.
fn layers(figure: &Value, geom: &str) -> Vec<String> {
    figure["layers"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|l| l["geom"]["kind"] == geom)
        .map(|l| l["name"].as_str().unwrap().to_string())
        .collect()
}

fn near(found: f64, expected: f64) {
    assert!((found - expected).abs() < 1e-9, "{found} vs {expected}");
}

fn est(estimate: f64, se: f64, quantiles: Option<[f64; 3]>) -> Value {
    let mut value = json!({"estimate": estimate, "standard_error": se});
    if let Some(quantiles) = quantiles {
        value["draw_quantiles"] = json!(quantiles);
    }
    value
}

fn frem_effect(name: &str, link: Value, fraction: f64, remaining: f64, contrasts: Value) -> Value {
    json!({
        "effect": name,
        "link": link,
        "coefficients": [],
        "marginal_variance": est(0.09, 0.01, None),
        "remaining_variance": est(remaining, 0.01, None),
        "fraction_explained": est(fraction, 0.1, None),
        "contrasts": contrasts,
    })
}

/// One continuous covariate (WT, log, reference 70 kg), a log-link and an identity-link effect.
fn frem_report() -> Value {
    let log = json!({"kind": "log", "individual": "CL_i", "theta": "CL"});
    let identity = json!({"kind": "identity", "individual": "V_i", "theta": "V"});
    let contrast = |value: f64, shift: f64, low: f64, high: f64| {
        json!({
            "covariate": "WT",
            "value": value,
            "shift": est(shift, 0.05, Some([low, shift, high])),
            "ratio": {"estimate": mantra_types::math::exp(shift), "draw_quantiles": [
                mantra_types::math::exp(low), mantra_types::math::exp(shift), mantra_types::math::exp(high)
            ]},
        })
    };
    json!({
        "schema_version": "mantra.frem-report/v1alpha1",
        "model_hash": "frem-model-hash",
        "interpretation": "i",
        "covariates": [{
            "covariate": "WT",
            "effect": "ETA_FREM_WT",
            "transform": {"kind": "log", "reference": 70.0},
            "unit": "kg",
            "mean": est(0.0, 0.01, None),
            "contrast_values": [50.0, 90.0, 110.0],
        }],
        "subsets": [
            {
                "subset": [],
                "kind": "none",
                "effects": [
                    frem_effect("ETA_CL", log.clone(), 0.0, 0.09, json!([])),
                    frem_effect("ETA_V", identity.clone(), 0.0, 0.04, json!([])),
                ],
                "remaining_covariance": [],
            },
            {
                "subset": ["WT"],
                "kind": "all",
                "effects": [
                    frem_effect("ETA_CL", log, 0.4, 0.054, json!([
                        contrast(50.0, -0.2, -0.3, -0.1),
                        contrast(90.0, 0.15, 0.07, 0.23),
                        contrast(110.0, 0.3, 0.14, 0.46),
                    ])),
                    frem_effect("ETA_V", identity, 0.2, 0.032, json!([
                        {"covariate": "WT", "value": 90.0, "shift": est(0.1, 0.02, None)},
                    ])),
                ],
                "remaining_covariance": [],
            },
        ],
        "uncertainty": {
            "status": "ok",
            "qualified": true,
            "standard_error": "delta_method",
            "draws": 40,
            "failed_draws": 0,
            "quantile_probabilities": [0.025, 0.5, 0.975],
        },
    })
}

fn wald(estimate: f64, lower: f64, upper: f64) -> Value {
    json!({"estimate": estimate, "standard_error": 0.1, "lower": lower, "upper": upper})
}

fn full_model_report() -> Value {
    json!({
        "schema_version": "mantra.postre-full-model/v1alpha1",
        "maturity": "research",
        "bank_digest": "d",
        "objective": "ImportanceRecycledMarginalContinuous",
        "request": {},
        "fit": {"coefficients": [], "value": 0.0, "stop": "converged"},
        "groups": [
            {
                "group": "CL_i~WT",
                "individual_parameter": "CL_i",
                "chart": "log",
                "covariate": "WT",
                "unit": "kg",
                "reference": 70.0,
                "df": 1,
                "wald": 9.0,
                "p_value": 0.003,
                "coefficients": [],
                "contrasts": [
                    {"at": "q95", "value": 90.0, "shift": wald(0.2, 0.05, 0.35), "ratio": [1.22, 1.05, 1.42]},
                ],
            },
            {
                "group": "V_i~WT",
                "individual_parameter": "V_i",
                "chart": "identity",
                "covariate": "WT",
                "unit": "kg",
                "reference": 70.0,
                "df": 1,
                "wald": 0.5,
                "p_value": 0.5,
                "coefficients": [],
                "contrasts": [
                    {"at": "q95", "value": 90.0, "shift": wald(1.5, -2.0, 5.0)},
                ],
            },
        ],
        "note": "n",
    })
}

#[test]
fn covariate_effects_are_drawn_on_the_scale_and_with_the_interval_asked_for() {
    let scratch = Scratch::new("effects");
    let frem = scratch.write("frem.json", &frem_report());
    let full = scratch.write("full.json", &full_model_report());

    // The default: ratios, the draw quantiles where the report has them, a forest.
    let ratio = figure(&["plot", "covariate-effects", &frem]);
    assert_eq!(ratio["analysis"], "covariate-effects");
    assert_eq!(layers(&ratio, "point"), ["FREM marginal"]);
    assert_eq!(
        texts(&ratio, "s0_0", "row"),
        ["WT 50 vs 70 kg", "WT 90 vs 70 kg", "WT 110 vs 70 kg"]
    );
    let exp = mantra_types::math::exp;
    near(numbers(&ratio, "s0_0", "estimate")[0], exp(-0.2));
    near(numbers(&ratio, "s0_0", "lower")[0], exp(-0.3));
    near(numbers(&ratio, "s0_0", "upper")[2], exp(0.46));
    has_note(&ratio, "no ratio (the report recognizes no log link): V_i");
    has_note(&ratio, "parameter: CL_i");
    assert_eq!(ratio["provenance"]["sources"].as_array().unwrap().len(), 1);

    // Shifts with the delta method at 80%: the identity-link parameter is a panel too.
    let shift = figure(&[
        "plot",
        "covariate-effects",
        &frem,
        "--scale",
        "shift",
        "--interval",
        "delta",
        "--level",
        "0.8",
    ]);
    assert_eq!(numbers(&shift, "s0_0", "estimate"), [-0.2, 0.15, 0.3, 0.1]);
    let lower = numbers(&shift, "s0_0", "lower");
    near(lower[0], -0.2 - Z80 * 0.05);
    near(lower[3], 0.1 - Z80 * 0.02);
    assert_eq!(
        texts(&shift, "s0_0", "panel"),
        ["CL_i", "CL_i", "CL_i", "V_i"]
    );
    // The draw quantiles asked for by name: the shift's own.
    let draws = figure(&[
        "plot",
        "covariate-effects",
        &frem,
        "--scale",
        "shift",
        "--interval",
        "draws",
        "--parameter",
        "CL_i",
    ]);
    assert_eq!(numbers(&draws, "s0_0", "lower"), [-0.3, 0.07, 0.14]);
    assert_eq!(numbers(&draws, "s0_0", "upper"), [-0.1, 0.23, 0.46]);

    // Two sources: the same contrast by two estimands is one row, two series.
    let both = figure(&["plot", "covariate-effects", &frem, &full]);
    assert_eq!(layers(&both, "point"), ["FREM marginal", "full model"]);
    assert_eq!(texts(&both, "s1_0", "row"), ["WT 90 vs 70 kg"]);
    assert_eq!(numbers(&both, "s1_0", "estimate"), [1.22]);
    assert_eq!(
        both["y"]["levels"],
        json!(["WT 50 vs 70 kg", "WT 90 vs 70 kg", "WT 110 vs 70 kg"])
    );
    has_note(&both, "no ratio (not a log chart): V_i~WT");
    assert_eq!(both["provenance"]["sources"].as_array().unwrap().len(), 2);

    // Only the parameters asked for; one no source reports is refused with those reported.
    let one = figure(&[
        "plot",
        "covariate-effects",
        &full,
        "--scale",
        "shift",
        "--parameter",
        "V_i",
    ]);
    assert_eq!(numbers(&one, "s0_0", "estimate"), [1.5]);
    has_note(&one, "parameter: V_i");
    refused(
        &[
            "plot",
            "covariate-effects",
            &full,
            "--scale",
            "shift",
            "--parameter",
            "KA_i",
        ],
        "no source reports an effect on `KA_i` (reported: CL_i, V_i)",
    );

    // A PostRe selection gives its reference's coefficients, each with its draws' interval.
    let reference = figure(&[
        "plot",
        "covariate-effects",
        SELECTION,
        "--scale",
        "shift",
        "--level",
        "0.5",
    ]);
    assert_eq!(layers(&reference, "point"), ["reference coefficients"]);
    assert_eq!(
        texts(&reference, "s0_0", "row"),
        ["CL_i~WT:SCR1_1", "CL_i~AGE:SCR2_1", "V_i~WT:SCR3_1"]
    );
    let (low, high) = (
        numbers(&reference, "s0_0", "lower"),
        numbers(&reference, "s0_0", "upper"),
    );
    assert!(low.iter().zip(&high).all(|(l, h)| l < h));
    let description = reference["layers"]
        .as_array()
        .unwrap()
        .iter()
        .find(|l| l["name"] == "reference coefficients")
        .unwrap()["interval"]["description"]
        .as_str()
        .unwrap()
        .to_string();
    assert_eq!(
        description,
        "central 50% of 200 reference draws (Hyndman-Fan type 7)"
    );
}

#[test]
fn a_covariate_effects_request_that_does_not_fit_its_sources_is_refused_by_name() {
    let scratch = Scratch::new("effects-refusals");
    let frem = scratch.write("frem.json", &frem_report());
    let full = scratch.write("full.json", &full_model_report());
    let empty = scratch.write("empty.json", &json!({}));
    let effects = |rest: &[&str]| -> Vec<String> {
        ["plot", "covariate-effects"]
            .iter()
            .chain(rest)
            .map(|s| s.to_string())
            .collect()
    };
    let run = |rest: &[&str], phrase: &str| {
        let args = effects(rest);
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        refused(&args, phrase);
    };
    run(&[&frem, "--level", "1.5"], "--level 1.5 is not in (0, 1)");
    run(
        &[SCREENING],
        "is mantra.covariate-screening-report/v1alpha1: covariate effects are read from a FREM report, a PostRe full model or a PostRe selection",
    );
    run(
        &[&empty],
        "is not a report: covariate effects are read from",
    );
    // Retained draws belong to a FREM report, and to the one that names them.
    let draws = scratch.text("draws.ndjson", "not a header\n");
    run(
        &[&full, "--draws", &draws],
        "--draws names a FREM report's contrast draws, and no source is a FREM report",
    );
    run(&[&frem, "--draws", &draws], "FREM contrast draws, line 1:");
    let header = json!({"stream_header": {
        "schema_version": "mantra.frem-contrast-draws/v1alpha1",
        "model_hash": "frem-model-hash",
        "description": "d",
        "quantities": [],
    }});
    let draws = scratch.text(
        "own.ndjson",
        &format!("{header}\n{{\"draw\":0,\"values\":[]}}\n"),
    );
    run(
        &[&frem, "--draws", &draws],
        "the FREM report names no contrast draws: these are not its own",
    );
    // A profile names its covariate; no other view takes one.
    run(
        &[&frem, "--view", "profile"],
        "--view profile needs --covariate",
    );
    run(
        &[&frem, "--covariate", "WT"],
        "--covariate and --events belong to --view profile",
    );
    run(
        &[&frem, "--events", EVENTS],
        "--covariate and --events belong to --view profile",
    );
    // A categorical covariate has no value grid to profile.
    run(
        &[&frem, "--view", "profile", "--covariate", "SEX", "--events", EVENTS],
        "insufficient inputs: a profile of SEX needs its contrasts at three values or more on the ratio scale",
    );
    // An interval-only source has no ridgeline.
    run(
        &[&full, "--view", "ridgeline"],
        "insufficient inputs: a ridgeline needs draws, and no row has any",
    );
    // A report with the right schema and the wrong content is named as what it is not.
    let broken = scratch.write(
        "broken.json",
        &json!({"schema_version": "mantra.postre-full-model/v1alpha1"}),
    );
    run(&[&broken], "is not a PostRe full-model report");
}

#[test]
fn a_profile_shades_the_observed_range_read_from_the_events() {
    let scratch = Scratch::new("profile");
    let frem = scratch.write("frem.json", &frem_report());
    let profile = figure(&[
        "plot",
        "covariate-effects",
        &frem,
        "--view",
        "profile",
        "--covariate",
        "WT",
        "--events",
        EVENTS,
        "--scale",
        "shift",
        "--interval",
        "delta",
    ]);
    assert_eq!(profile["title"], "Effect of WT");
    // The reference is a point of the curve, at the null.
    assert_eq!(
        numbers(&profile, "profile0", "value"),
        [50.0, 70.0, 90.0, 110.0, 70.0, 90.0]
    );
    assert_eq!(
        numbers(&profile, "profile0", "effect"),
        [-0.2, 0.0, 0.15, 0.3, 0.0, 0.1]
    );
    let band = profile["layers"]
        .as_array()
        .unwrap()
        .iter()
        .find(|l| l["name"] == "observed range")
        .expect("the observed range");
    let (from, to) = (
        band["geom"]["line"]["from"].as_f64().unwrap(),
        band["geom"]["line"]["to"].as_f64().unwrap(),
    );
    assert!(from < 70.0 && to > 70.0, "{from} to {to}");
    has_note(
        &profile,
        &format!("shaded: the observed range of WT, {from} to {to} kg (80 subjects with a value)"),
    );
    // The events are a source of the figure beside the report.
    assert!(profile["provenance"]["events_fingerprint"].is_string());
    let kinds: Vec<&str> = profile["provenance"]["sources"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["kind"].as_str().unwrap())
        .collect();
    assert_eq!(kinds.len(), 2);
    assert_eq!(kinds[1], "events");

    // With no events the profile says it shows no data support.
    let bare = figure(&[
        "plot",
        "covariate-effects",
        &frem,
        "--view",
        "profile",
        "--covariate",
        "WT",
    ]);
    has_note(
        &bare,
        "no observed value of WT was given: data support is not shown",
    );
    assert!(bare["provenance"]["events_fingerprint"].is_null());
}

#[test]
fn frem_variability_shows_the_fraction_or_the_variance_that_remains() {
    let scratch = Scratch::new("variability");
    let frem = scratch.write("frem.json", &frem_report());
    let fraction = figure(&["plot", "frem-variability", &frem]);
    assert_eq!(fraction["title"], "Variability explained by covariates");
    assert_eq!(fraction["analysis"], "frem-variability");
    assert_eq!(
        texts(&fraction, "s0_0", "row"),
        ["no covariate", "no covariate", "WT", "WT"]
    );
    assert_eq!(numbers(&fraction, "s0_0", "estimate"), [0.0, 0.0, 0.4, 0.2]);
    assert_eq!(
        fraction["provenance"]["model_semantic_hash"],
        "frem-model-hash"
    );
    let remaining = figure(&[
        "plot",
        "frem-variability",
        &frem,
        "--show",
        "remaining-variance",
        "--interval",
        "delta",
        "--level",
        "0.8",
    ]);
    assert_eq!(remaining["title"], "Variability remaining given covariates");
    assert_eq!(
        numbers(&remaining, "s0_0", "estimate"),
        [0.09, 0.04, 0.054, 0.032]
    );
    near(numbers(&remaining, "s0_0", "upper")[0], 0.09 + Z80 * 0.01);
    refused(
        &["plot", "frem-variability", &frem, "--level", "0"],
        "--level 0 is not in (0, 1)",
    );
    let full = scratch.write("full.json", &full_model_report());
    refused(&["plot", "frem-variability", &full], "is not a FREM report");
}

fn candidate(change: &str, delta: f64, threshold: f64) -> Value {
    json!({"change": change, "structure": "s", "delta_ofv": delta, "df": 1, "threshold": threshold})
}

fn stepwise_report() -> Value {
    json!({
        "schema_version": "mantra.postre-stepwise/v1alpha1",
        "maturity": "research",
        "bank_digest": "d",
        "objective": "ImportanceRecycledMarginalContinuous",
        "request": {},
        "steps": [
            {
                "phase": "forward",
                "from": "base",
                "candidates": [candidate("CL~WT", 13.8, 3.84), candidate("V~WT", 0.2, 3.84)],
                "chosen": "CL~WT",
            },
            {
                "phase": "backward",
                "from": "base+CL~WT",
                "candidates": [candidate("CL~WT", 13.8, 6.63)],
            },
        ],
        "selected": "base+CL~WT",
        "selected_groups": ["CL~WT"],
        "coefficient_labels": [],
        "fits": 3,
        "failed_fits": 0,
        "dictionary": {"groups": [], "refused": []},
        "note": "n",
    })
}

fn lasso_report() -> Value {
    let point = |lambda: f64, beta: f64| {
        json!({"lambda": lambda, "point": {
            "lambda": lambda, "coefficients": [beta], "active_groups": [],
            "value": 1.0, "penalty": 0.0, "iterations": 1,
        }})
    };
    json!({
        "schema_version": "mantra.postre-lasso/v1alpha1",
        "maturity": "research",
        "bank_digest": "d",
        "objective": "ImportanceRecycledMarginalContinuous",
        "request": {"fold_seed": 1},
        "coefficient_labels": ["CL_i~WT:linear"],
        "units": [2.0],
        "unpenalized": [],
        "lambda_max": 1.0,
        "path": [point(1.0, 0.0), point(0.5, 0.25)],
        "folds": [],
        "lambda_chosen": 0.5,
        "selected_groups": ["CL_i~WT"],
        "rule": "min",
        "note": "n",
    })
}

fn projpred_report() -> Value {
    let step = |size: usize, difference: f64| {
        json!({
            "size": size, "structure": [], "label": "l", "coefficients": size,
            "failed_draws": 0, "folds_agreeing": 5, "held_out_draws_without_term": 0,
            "difference_from_best": difference, "difference_from_best_se": 1.0,
        })
    };
    json!({
        "schema_version": "mantra.postre-projpred/v1alpha1",
        "maturity": "research",
        "bank_digest": "d",
        "objective": "ImportanceRecycledMarginalContinuous",
        "method": "drawwise_projection(latent_gaussian_kl)",
        "dictionary": {"groups": [], "refused": []},
        "reference": {
            "objective": "draw_map(gaussian_group)", "labels": [], "point": [],
            "point_kind": "mode", "draws": 20, "draws_out_of_support": 0, "qualified": true,
        },
        "folds": [],
        "path": [step(0, 4.0), step(1, 0.0)],
        "baseline": "reference",
        "selected_size": 1,
        "note": "n",
    })
}

#[test]
fn a_covariate_search_figure_is_chosen_by_the_reports_schema() {
    let scratch = Scratch::new("search");
    let stepwise = scratch.write("stepwise.json", &stepwise_report());
    let path = figure(&["plot", "covariate-search", &stepwise]);
    assert_eq!(path["title"], "Covariate search");
    assert_eq!(path["analysis"], "covariate-search");
    assert_eq!(
        layers(&path, "point"),
        ["chosen", "did not meet its threshold"]
    );
    assert_eq!(path["x"]["levels"], json!(["1 forward", "2 backward"]));
    has_note(&path, "1 forward: chose CL~WT");
    has_note(&path, "thresholds differ by candidate (3.84, 6.63)");
    let rows = figure(&[
        "plot",
        "covariate-search",
        &stepwise,
        "--view",
        "candidates",
    ]);
    assert_eq!(rows["y"]["levels"], json!(["CL~WT", "V~WT"]));
    assert_eq!(numbers(&rows, "thresholds", "value"), [3.84, 3.84, 6.63]);

    // A score screen carries the model it screened.
    let screen = figure(&["plot", "covariate-search", SCREENING]);
    assert_eq!(screen["title"], "Covariate score screen");
    let committed: Value =
        serde_json::from_slice(&fs::read(root().join(SCREENING)).unwrap()).unwrap();
    assert_eq!(
        screen["provenance"]["model_semantic_hash"],
        committed["source_model_hash"]
    );
    assert_eq!(
        layers(&screen, "point"),
        ["chosen", "did not meet its threshold"]
    );

    // A penalty path and a projection path are paths, with no candidate view.
    let lasso = scratch.write("lasso.json", &lasso_report());
    let penalty = figure(&["plot", "covariate-search", &lasso]);
    assert_eq!(penalty["title"], "Penalty path");
    assert_eq!(layers(&penalty, "line"), ["CL_i~WT:linear"]);
    assert_eq!(numbers(&penalty, "coefficient0", "coefficient"), [0.0, 0.5]);
    refused(
        &["plot", "covariate-search", &lasso, "--view", "candidates"],
        "insufficient inputs: a penalty path has no candidate tests; `--view path` draws it",
    );
    let projpred = scratch.write("projpred.json", &projpred_report());
    let projection = figure(&["plot", "covariate-search", &projpred]);
    assert_eq!(projection["title"], "Projection path");
    assert_eq!(numbers(&projection, "path", "lower"), [3.0, -1.0]);
    refused(
        &[
            "plot",
            "covariate-search",
            &projpred,
            "--view",
            "candidates",
        ],
        "insufficient inputs: a projection path has no candidate tests; `--view path` draws it",
    );

    // Anything else is named as what it is.
    let refit = scratch.write(
        "refit.json",
        &json!({"schema_version": "mantra.postre-refit/v1alpha1"}),
    );
    refused(
        &["plot", "covariate-search", &refit],
        "is mantra.postre-refit/v1alpha1: a refit or a library search is not a covariate search path",
    );
    let frem = scratch.write("frem.json", &frem_report());
    refused(
        &["plot", "covariate-search", &frem],
        "is mantra.frem-report/v1alpha1: `plot covariate-search` reads a structure search, a score screen",
    );
    let empty = scratch.write("empty.json", &json!([]));
    refused(
        &["plot", "covariate-search", &empty],
        "is not a report: `plot covariate-search` reads",
    );
    let broken = scratch.write(
        "broken.json",
        &json!({"schema_version": "mantra.postre-stepwise/v1alpha1"}),
    );
    refused(
        &["plot", "covariate-search", &broken],
        "is not a PostRe stepwise report",
    );
}

fn cell(figure: &Value, column: &str, row: &str) -> Option<f64> {
    let columns = texts(figure, "labels", "column");
    let rows = texts(figure, "labels", "row");
    let values = numbers(figure, "labels", "value");
    (0..rows.len())
        .find(|&k| columns[k] == column && rows[k] == row)
        .map(|k| values[k])
}

#[test]
fn a_correlation_matrix_is_observed_from_events_or_read_from_a_fitted_joint_block() {
    let scratch = Scratch::new("correlation");
    let observed = figure(&[
        "plot",
        "covariate-correlation",
        EVENTS,
        "--view",
        "covariates",
    ]);
    assert_eq!(observed["title"], "Observed covariates");
    assert_eq!(observed["x"]["levels"], json!(["WT (kg)", "SEX"]));
    assert_eq!(cell(&observed, "WT (kg)", "WT (kg)"), Some(1.0));
    let r = cell(&observed, "WT (kg)", "SEX").unwrap();
    assert!(r > -1.0 && r < 1.0 && r != 0.0, "{r}");
    has_note(&observed, "SEX / WT (kg): 80");
    has_note(&observed, "SEX: coded 0 for F and 1 for M");
    assert!(observed["provenance"]["events_fingerprint"].is_string());
    // One covariate is no matrix; one the events do not declare is refused by its name.
    refused(
        &[
            "plot",
            "covariate-correlation",
            EVENTS,
            "--view",
            "covariates",
            "--covariate",
            "WT",
        ],
        "insufficient inputs: a correlation matrix needs two covariates with a number per subject, and 1 of the 1 named have one",
    );
    refused(
        &[
            "plot",
            "covariate-correlation",
            EVENTS,
            "--view",
            "covariates",
            "--covariate",
            "WT",
            "--covariate",
            "HEIGHT",
        ],
        "HEIGHT",
    );

    // A FREM report's joint block, where its request asked for one.
    let mut report = frem_report();
    let without = scratch.write("frem.json", &report);
    refused(
        &["plot", "covariate-correlation", &without, "--view", "joint"],
        "holds no joint covariance; set `joint_covariance: true` in the FREM report request",
    );
    refused(
        &[
            "plot",
            "covariate-correlation",
            &without,
            "--view",
            "joint",
            "--covariate",
            "WT",
        ],
        "--covariate belongs to --view covariates",
    );
    report["joint"] = json!({
        "labels": ["ETA_CL", "ETA_V", "WT"],
        "response_effects": 2,
        "covariance": [[0.04, 0.0, 0.03], [0.0, 0.09, 0.0], [0.03, 0.0, 0.25]],
    });
    let with = scratch.write("frem-joint.json", &report);
    let joint = figure(&["plot", "covariate-correlation", &with, "--view", "joint"]);
    assert_eq!(joint["title"], "FREM joint correlation");
    near(cell(&joint, "ETA_CL", "WT").unwrap(), 0.3);
    has_note(&joint, "FREM fit: a fitted association of the joint model");
    assert_eq!(
        joint["provenance"]["model_semantic_hash"],
        "frem-model-hash"
    );

    // A draw bank's FREM report: its covariates are the last labels.
    let bank = scratch.write(
        "bank.json",
        &json!({
            "schema_version": "mantra.postre-frem-bank/v1alpha1",
            "maturity": "research",
            "bank_digest": "d",
            "objective": "ImportanceRecycledFremJointContinuous",
            "request": {"covariates": []},
            "value": 1.0,
            "stop": "converged",
            "covariates": [{
                "covariate": "WT", "transform": "log", "reference": 70.0, "observed": 80,
                "mean": {"estimate": 0.0},
            }],
            "joint_labels": ["CL_i", "V_i", "WT"],
            "joint_covariance": [[0.04, 0.0, -0.05], [0.0, 0.09, 0.0], [-0.05, 0.0, 0.25]],
            "locations": [],
            "subsets": [],
            "patterns": [],
            "note": "n",
        }),
    );
    let joint = figure(&["plot", "covariate-correlation", &bank, "--view", "joint"]);
    near(cell(&joint, "CL_i", "WT").unwrap(), -0.5);
    has_note(
        &joint,
        "random effects: CL_i, V_i; covariate coordinates (each covariate on its declared transform): WT",
    );
    has_note(
        &joint,
        "FREM on a draw bank (ImportanceRecycledFremJointContinuous): a fitted association",
    );
    let full = scratch.write("full.json", &full_model_report());
    refused(
        &["plot", "covariate-correlation", &full, "--view", "joint"],
        "is mantra.postre-full-model/v1alpha1: a joint correlation is read from a FREM report or a `mantra postre frem` report",
    );
}

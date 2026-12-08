//! Covariate effect rows and their figures (issue #380). A FREM report, a PostRe full model and a
//! PostRe reference lower to one row type; a row names its estimand, and rows of different
//! estimands share a figure row only where covariate, value, reference and scale agree. An
//! interval is the one the request names (delta method or draw quantiles), on the request's
//! scale, and a row with none is given none. A parameter no covariate reaches and a parameter
//! with no ratio are named and left out.

use mantra_frem::report::{FremContrastDrawsRecord, FremReport};
use mantra_frem::FremContrastDraws;
use mantra_plot::covariate_effects::{
    effects_figure, frem_rows, frem_variability_figure, full_model_rows, profile_figure,
    reference_rows, EffectContrast, EffectDraws, EffectRow, EffectScale, EffectsRequest, Estimand,
    FremEffectsRequest, FremInterval, Variability,
};
use mantra_plot::forest::ForestView;
use mantra_plot::*;
use mantra_postre::full_model::FullModelReport;
use mantra_postre::reference::Reference;
use mantra_types::math::exp;
use serde_json::{json, Value};

/// The standard normal's 97.5th percentile.
const Z95: f64 = 1.959963984540054;
const FREM_OBJECTIVE: &str = "LaplaceContinuous joint observed-data likelihood p(y, c)";

fn near(found: f64, expected: f64) {
    assert!((found - expected).abs() < 1e-9, "{found} vs {expected}");
}

fn near_pair(found: Option<(f64, f64)>, expected: (f64, f64)) {
    let found = found.expect("an interval");
    near(found.0, expected.0);
    near(found.1, expected.1);
}

fn numbers(figure: &Figure, table: &str, column: &str) -> Vec<Option<f64>> {
    let table = figure
        .table(table)
        .unwrap_or_else(|| panic!("no table {table}"));
    let values = &table.column(column).expect("the column").values;
    (0..table.rows()).map(|r| values.number_at(r)).collect()
}

fn texts(figure: &Figure, table: &str, column: &str) -> Vec<String> {
    let table = figure
        .table(table)
        .unwrap_or_else(|| panic!("no table {table}"));
    let values = &table.column(column).expect("the column").values;
    (0..table.rows())
        .map(|r| values.text_at(r).unwrap_or("").to_string())
        .collect()
}

fn reference(figure: &Figure, name: &str) -> Option<ReferenceLine> {
    figure.layers.iter().find_map(|l| match &l.geom {
        Geom::Reference { line } if l.name == name => Some(line.clone()),
        _ => None,
    })
}

fn has_note(figure: &Figure, text: &str) {
    assert!(
        figure.notes.iter().any(|n| n == text),
        "no note `{text}` among {:#?}",
        figure.notes
    );
}

fn levels(scale: &Scale) -> Vec<String> {
    match scale {
        Scale::Discrete { levels, .. } => levels.clone(),
        other => panic!("{other:?}"),
    }
}

fn est(estimate: f64, se: Option<f64>, quantiles: Option<[f64; 3]>) -> Value {
    let mut value = json!({"estimate": estimate});
    if let Some(se) = se {
        value["standard_error"] = json!(se);
    }
    if let Some(quantiles) = quantiles {
        value["draw_quantiles"] = json!(quantiles);
    }
    value
}

fn contrast(covariate: &str, value: f64, shift: Value, ratio: Option<Value>) -> Value {
    let mut contrast = json!({"covariate": covariate, "value": value, "shift": shift});
    if let Some(ratio) = ratio {
        contrast["ratio"] = ratio;
    }
    contrast
}

fn log_link() -> Value {
    json!({"kind": "log", "individual": "CL_i", "theta": "CL"})
}

fn identity_link() -> Value {
    json!({"kind": "identity", "individual": "V_i", "theta": "V"})
}

fn effect(name: &str, link: Value, fraction: f64, remaining: f64, contrasts: Vec<Value>) -> Value {
    json!({
        "effect": name,
        "link": link,
        "coefficients": [],
        "marginal_variance": est(0.09, None, None),
        "remaining_variance": est(remaining, Some(0.01), None),
        "fraction_explained": est(fraction, Some(0.1), None),
        "contrasts": contrasts,
    })
}

fn subset(names: &[&str], kind: &str, effects: Vec<Value>) -> Value {
    json!({"subset": names, "kind": kind, "effects": effects, "remaining_covariance": []})
}

/// Two continuous covariates and three response effects: `ETA_CL` through a log link, `ETA_V`
/// through an identity link and `ETA_KA`, which no covariate reaches and whose link the report
/// does not recognize. The `[WT]` subset is reported twice.
fn frem_report() -> FremReport {
    let wt_alone = vec![
        effect(
            "ETA_CL",
            log_link(),
            0.4,
            0.054,
            vec![
                contrast(
                    "WT",
                    50.0,
                    est(-0.2, Some(0.05), Some([-0.3, -0.2, -0.1])),
                    Some(est(exp(-0.2), None, Some([0.74, 0.82, 0.9]))),
                ),
                contrast(
                    "WT",
                    90.0,
                    est(0.15, Some(0.04), Some([0.07, 0.15, 0.23])),
                    Some(est(exp(0.15), None, Some([1.07, 1.16, 1.26]))),
                ),
                contrast("WT", 110.0, est(0.3, Some(0.08), None), None),
                // A covariate the report does not describe has no reference: no row.
                contrast("HT", 180.0, est(0.5, Some(0.1), None), None),
            ],
        ),
        effect(
            "ETA_V",
            identity_link(),
            0.2,
            0.03,
            vec![contrast("WT", 90.0, est(0.1, Some(0.02), None), None)],
        ),
        effect(
            "ETA_KA",
            json!({"kind": "unrecognized"}),
            0.0,
            0.5,
            vec![contrast("WT", 90.0, est(0.0, Some(0.0), None), None)],
        ),
    ];
    let both = vec![
        effect(
            "ETA_CL",
            log_link(),
            0.5,
            0.045,
            vec![
                contrast("WT", 90.0, est(0.12, Some(0.05), None), None),
                contrast(
                    "AGE",
                    60.0,
                    est(-0.05, Some(0.03), Some([-0.11, -0.05, 0.01])),
                    None,
                ),
            ],
        ),
        effect("ETA_V", identity_link(), 0.25, 0.028, Vec::new()),
        effect(
            "ETA_KA",
            json!({"kind": "unrecognized"}),
            0.0,
            0.5,
            Vec::new(),
        ),
    ];
    let none = vec![
        effect("ETA_CL", log_link(), 0.0, 0.09, Vec::new()),
        effect("ETA_V", identity_link(), 0.0, 0.04, Vec::new()),
        effect(
            "ETA_KA",
            json!({"kind": "unrecognized"}),
            0.0,
            0.5,
            Vec::new(),
        ),
    ];
    let repeated = vec![effect(
        "ETA_CL",
        log_link(),
        0.99,
        0.99,
        vec![contrast("WT", 90.0, est(99.0, Some(1.0), None), None)],
    )];
    serde_json::from_value(json!({
        "schema_version": "mantra.frem-report/v1alpha1",
        "model_hash": "h",
        "interpretation": "i",
        "covariates": [
            {
                "covariate": "WT",
                "effect": "ETA_FREM_WT",
                "transform": {"kind": "log", "reference": 70.0},
                "unit": "kg",
                "mean": est(0.0, None, None),
                "contrast_values": [50.0, 90.0, 110.0],
            },
            {
                "covariate": "AGE",
                "effect": "ETA_FREM_AGE",
                "transform": {"kind": "identity", "reference": 40.0},
                "unit": "a",
                "mean": est(0.0, None, None),
                "contrast_values": [60.0],
            },
        ],
        "subsets": [
            subset(&[], "none", none),
            subset(&["WT"], "marginal", wt_alone),
            subset(&["WT", "AGE"], "all", both),
            subset(&["WT"], "requested", repeated),
        ],
        "uncertainty": {
            "status": "ok",
            "qualified": true,
            "standard_error": "delta_method",
            "draws": 40,
            "failed_draws": 0,
            "quantile_probabilities": [0.025, 0.5, 0.975],
        },
    }))
    .expect("a FREM report")
}

fn request(scale: EffectScale, interval: FremInterval) -> FremEffectsRequest {
    FremEffectsRequest {
        scale,
        interval,
        level: 0.95,
    }
}

fn names(rows: &[EffectRow]) -> Vec<String> {
    rows.iter()
        .map(|r| format!("{} | {} | {}", r.parameter, r.item(), r.series()))
        .collect()
}

#[test]
fn frem_shifts_take_a_wald_interval_and_an_unreached_parameter_is_named() {
    let report = frem_report();
    let (rows, notes) = frem_rows(
        &report,
        None,
        &request(EffectScale::Shift, FremInterval::Delta),
    )
    .unwrap();
    // Subset order, then effect, then contrast; the repeated subset and the undescribed
    // covariate give nothing, and ETA_KA's exact null is left out.
    assert_eq!(
        names(&rows),
        [
            "CL_i | WT 50 vs 70 kg | FREM marginal",
            "CL_i | WT 90 vs 70 kg | FREM marginal",
            "CL_i | WT 110 vs 70 kg | FREM marginal",
            "V_i | WT 90 vs 70 kg | FREM marginal",
            "CL_i | WT 90 vs 70 kg | FREM mutually adjusted",
            "CL_i | AGE 60 vs 40 a | FREM mutually adjusted",
        ]
    );
    assert_eq!(
        notes,
        ["not drawn (no covariate reaches it in this model: every contrast is the null exactly): ETA_KA"]
    );
    let first = &rows[0];
    assert_eq!(
        first.contrast,
        EffectContrast::Value {
            value: 50.0,
            reference: 70.0,
            unit: "kg".into()
        }
    );
    assert_eq!(
        first.estimand,
        Estimand::FremConditional {
            subset: vec!["WT".into()],
            all: false
        }
    );
    assert_eq!(
        rows[4].estimand,
        Estimand::FremConditional {
            subset: vec!["WT".into(), "AGE".into()],
            all: true
        }
    );
    assert_eq!(first.scale, EffectScale::Shift);
    assert_eq!(first.method, "FREM");
    assert_eq!(first.objective.as_deref(), Some(FREM_OBJECTIVE));
    near(first.estimate, -0.2);
    near_pair(first.interval, (-0.2 - Z95 * 0.05, -0.2 + Z95 * 0.05));
    assert_eq!(
        first.definition.description,
        "95% Wald interval, delta method on the fitted point's coordinate covariance"
    );
    assert_eq!(first.definition.source.as_deref(), Some("delta method"));
    assert_eq!(first.definition.level, Some(0.95));
    assert_eq!(first.definition.scale.as_deref(), Some("shift"));
    assert_eq!(first.definition.qualification, Qualification::Qualified);
    assert!(rows.iter().all(|r| r.draws.is_none()));
    // The identity-link parameter has its shift.
    near(rows[3].estimate, 0.1);
    near_pair(rows[3].interval, (0.1 - Z95 * 0.02, 0.1 + Z95 * 0.02));

    // A narrower level narrows the interval: the 80% quantile is not the 95% one.
    let (narrow, _) = frem_rows(
        &report,
        None,
        &FremEffectsRequest {
            scale: EffectScale::Shift,
            interval: FremInterval::Delta,
            level: 0.8,
        },
    )
    .unwrap();
    let z80 = 1.2815515655446004;
    near_pair(narrow[0].interval, (-0.2 - z80 * 0.05, -0.2 + z80 * 0.05));
    assert!(narrow[0].definition.description.starts_with("80% Wald"));
}

#[test]
fn frem_ratios_read_the_draw_quantiles_and_name_the_parameters_with_none() {
    let mut report = frem_report();
    {
        let u = report.uncertainty.as_mut().unwrap();
        u.qualified = false;
        u.status = mantra_types::Status::Warning;
        u.failed_draws = 2;
    }
    let (rows, notes) = frem_rows(
        &report,
        None,
        &request(EffectScale::Ratio, FremInterval::Auto),
    )
    .unwrap();
    // Only the log-link parameter has a ratio.
    assert_eq!(
        names(&rows),
        [
            "CL_i | WT 50 vs 70 kg | FREM marginal",
            "CL_i | WT 90 vs 70 kg | FREM marginal",
            "CL_i | WT 110 vs 70 kg | FREM marginal",
            "CL_i | WT 90 vs 70 kg | FREM mutually adjusted",
            "CL_i | AGE 60 vs 40 a | FREM mutually adjusted",
        ]
    );
    assert_eq!(
        notes,
        [
            "no ratio (the report recognizes no log link): V_i, ETA_KA",
            "FREM: 2 of 42 uncertainty draws failed and are in no quantile or distribution",
        ]
    );
    // The ratio's own quantiles, lowest to highest probability.
    near(rows[0].estimate, exp(-0.2));
    near_pair(rows[0].interval, (0.74, 0.9));
    let definition = &rows[0].definition;
    assert_eq!(
        definition.description,
        "2.5th to 97.5th percentile over 40 draws of the fit's uncertainty report (2 failed draws left out)"
    );
    assert_eq!(definition.source.as_deref(), Some("uncertainty draws"));
    near(definition.level.unwrap(), 0.95);
    assert_eq!(definition.scale.as_deref(), Some("ratio"));
    assert_eq!(
        definition.qualification,
        Qualification::Unqualified {
            reason: "the fit's uncertainty report is not qualified (status warning)".into()
        }
    );
    // No quantiles for this contrast: the delta method, formed on the shift and exponentiated.
    near(rows[2].estimate, exp(0.3));
    near_pair(
        rows[2].interval,
        (exp(0.3 - Z95 * 0.08), exp(0.3 + Z95 * 0.08)),
    );
    assert_eq!(
        rows[2].definition.description,
        "95% Wald interval, delta method on the fitted point's coordinate covariance, formed on the shift and exponentiated"
    );
    assert_eq!(rows[2].definition.scale.as_deref(), Some("shift"));
    // No ratio estimate in the report: the shift's quantiles through the exponential.
    near(rows[4].estimate, exp(-0.05));
    near_pair(rows[4].interval, (exp(-0.11), exp(0.01)));
    assert_eq!(
        rows[4].definition.source.as_deref(),
        Some("uncertainty draws")
    );

    // Asked for the delta method, the same row takes it even where quantiles exist.
    let (delta, _) = frem_rows(
        &report,
        None,
        &request(EffectScale::Ratio, FremInterval::Delta),
    )
    .unwrap();
    near_pair(
        delta[0].interval,
        (exp(-0.2 - Z95 * 0.05), exp(-0.2 + Z95 * 0.05)),
    );
}

#[test]
fn a_frem_row_with_no_uncertainty_of_the_requested_kind_has_no_interval() {
    let mut report = frem_report();
    // Draw quantiles asked for: the contrast at 110 has none.
    let (rows, _) = frem_rows(
        &report,
        None,
        &request(EffectScale::Shift, FremInterval::Draws),
    )
    .unwrap();
    near_pair(rows[0].interval, (-0.3, -0.1));
    assert_eq!(rows[2].interval, None);
    assert_eq!(
        rows[2].definition.description,
        "no interval: the report has no uncertainty of this kind"
    );
    assert_eq!(rows[2].definition.source.as_deref(), Some("none"));
    near(rows[2].estimate, 0.3);
    // ETA_KA has an estimate of the null and no interval: still unreached, not a row.
    assert!(rows.iter().all(|r| r.parameter != "ETA_KA"));

    // No uncertainty report: the delta method's interval is not stated as qualified, and the
    // draws have no probabilities to be read at.
    report.uncertainty = None;
    let (rows, notes) = frem_rows(
        &report,
        None,
        &request(EffectScale::Shift, FremInterval::Delta),
    )
    .unwrap();
    assert_eq!(rows[0].definition.qualification, Qualification::NotStated);
    assert_eq!(
        notes.last().unwrap(),
        "FREM: no uncertainty report, so no interval"
    );
    let (rows, _) = frem_rows(
        &report,
        None,
        &request(EffectScale::Shift, FremInterval::Draws),
    )
    .unwrap();
    assert!(rows.iter().all(|r| r.interval.is_none()));
}

/// The report with a nominal covariate (SEX, reference F), an ordinal one (GRADE) and the
/// continuous covariate's effect unadjusted for them.
fn categorical_report() -> FremReport {
    let mut value = serde_json::to_value(frem_report()).unwrap();
    value["categorical"] = json!({
        "interpretation": "i",
        "cells": [],
        "covariates": [{
            "covariate": "SEX",
            "levels": ["F", "M"],
            "reference": "F",
            "level_probabilities": [],
            "contrasts": [
                {
                    "level": "M",
                    "against": "F",
                    "effects": [
                        {
                            "effect": "ETA_CL",
                            "shift": est(-0.1, Some(0.02), Some([-0.14, -0.1, -0.06])),
                            "ratio": est(exp(-0.1), None, Some([0.87, 0.9, 0.94])),
                            "adjusted": [{
                                "subset": ["WT"],
                                "shift": est(-0.08, Some(0.02), Some([-0.12, -0.08, -0.04])),
                            }],
                        },
                        {
                            "effect": "ETA_V",
                            "shift": est(0.3, Some(0.1), None),
                            "adjusted": [],
                        },
                    ],
                    "coordinates": [],
                },
                // Not against the reference level: not a contrast of this figure.
                {
                    "level": "F",
                    "against": "M",
                    "effects": [{
                        "effect": "ETA_CL",
                        "shift": est(0.1, Some(0.02), None),
                        "adjusted": [],
                    }],
                    "coordinates": [],
                },
            ],
        }],
        "unadjusted_effects": [
            {"covariate": "WT", "effect": "ETA_CL", "value": 90.0, "shift": est(0.14, Some(0.04), None)},
            {"covariate": "WT", "effect": "ETA_V", "value": 90.0, "shift": est(0.09, Some(0.02), None)},
            {"covariate": "HT", "effect": "ETA_CL", "value": 180.0, "shift": est(0.5, Some(0.1), None)},
        ],
        "missing_category_subjects": [],
        "ordinal": [{
            "covariate": "GRADE",
            "levels": ["low", "mid", "high"],
            "reference": "low",
            "thresholds": [],
            "level_probabilities": [],
            "contrasts": [{
                "level": "high",
                "against": "low",
                "effects": [
                    {"effect": "ETA_CL", "shift": est(0.2, Some(0.1), None)},
                    {"effect": "ETA_V", "shift": est(-0.4, Some(0.2), None)},
                ],
            }],
        }],
    });
    serde_json::from_value(value).expect("a categorical FREM report")
}

#[test]
fn categorical_contrasts_are_level_rows_each_with_its_own_estimand() {
    let report = categorical_report();
    let (rows, _) = frem_rows(
        &report,
        None,
        &request(EffectScale::Shift, FremInterval::Delta),
    )
    .unwrap();
    // After the six continuous rows: the level against the reference, unadjusted then adjusted;
    // the ordinal levels; the continuous effect unadjusted for the categorical covariates.
    assert_eq!(
        names(&rows[6..]),
        [
            "CL_i | SEX M vs F | FREM marginal",
            "CL_i | SEX M vs F | FREM adjusted for WT",
            "V_i | SEX M vs F | FREM marginal",
            "CL_i | GRADE high vs low | FREM through the latent",
            "V_i | GRADE high vs low | FREM through the latent",
            "CL_i | WT 90 vs 70 kg | FREM unadjusted for the categorical covariates",
            "V_i | WT 90 vs 70 kg | FREM unadjusted for the categorical covariates",
        ]
    );
    assert_eq!(
        rows[6].contrast,
        EffectContrast::Level {
            level: "M".into(),
            against: "F".into()
        }
    );
    assert_eq!(
        rows[6].estimand,
        Estimand::FremLevel {
            adjusted_for: Vec::new()
        }
    );
    assert_eq!(
        rows[7].estimand,
        Estimand::FremLevel {
            adjusted_for: vec!["WT".into()]
        }
    );
    near(rows[7].estimate, -0.08);
    assert_eq!(rows[9].estimand, Estimand::FremOrdinal);
    near_pair(rows[9].interval, (0.2 - Z95 * 0.1, 0.2 + Z95 * 0.1));
    assert_eq!(rows[11].estimand, Estimand::FremUnadjusted);
    assert_eq!(
        rows[11].contrast,
        EffectContrast::Value {
            value: 90.0,
            reference: 70.0,
            unit: "kg".into()
        }
    );

    // On the ratio scale the identity-link parameter gives no categorical row either, and an
    // adjusted level contrast, which the report gives no ratio for, is its shift exponentiated.
    let (rows, notes) = frem_rows(
        &report,
        None,
        &request(EffectScale::Ratio, FremInterval::Draws),
    )
    .unwrap();
    assert_eq!(
        names(&rows[5..]),
        [
            "CL_i | SEX M vs F | FREM marginal",
            "CL_i | SEX M vs F | FREM adjusted for WT",
            "CL_i | GRADE high vs low | FREM through the latent",
            "CL_i | WT 90 vs 70 kg | FREM unadjusted for the categorical covariates",
        ]
    );
    near(rows[5].estimate, exp(-0.1));
    near_pair(rows[5].interval, (0.87, 0.94));
    near(rows[6].estimate, exp(-0.08));
    near_pair(rows[6].interval, (exp(-0.12), exp(-0.04)));
    assert_eq!(rows[7].interval, None);
    near(rows[8].estimate, exp(0.14));
    assert_eq!(
        notes,
        ["no ratio (the report recognizes no log link): V_i, ETA_KA"]
    );

    // Each series is described once, by what it is conditional on.
    let (rows, notes) = frem_rows(
        &report,
        None,
        &request(EffectScale::Shift, FremInterval::Delta),
    )
    .unwrap();
    let figure = effects_figure(
        "effects",
        &rows,
        &EffectsRequest {
            scale: EffectScale::Shift,
            view: ForestView::Estimates,
        },
        &notes,
    )
    .unwrap();
    for tail in [
        "FREM marginal: FREM under {o}; conditional on the covariate alone",
        "FREM mutually adjusted: FREM under {o}; each effect conditional on WT, AGE together",
        "FREM marginal: FREM under {o}; a level contrast unadjusted for the continuous covariates",
        "FREM adjusted for WT: FREM under {o}",
        "FREM through the latent: FREM under {o}; not adjusted for any other covariate",
        "FREM unadjusted for the categorical covariates: FREM under {o}; a mixture over the categorical cells",
    ] {
        has_note(&figure, &tail.replace("{o}", FREM_OBJECTIVE));
    }
    assert_eq!(
        figure
            .notes
            .iter()
            .filter(|n| n.starts_with("FREM marginal: "))
            .count(),
        2
    );
    has_note(&figure, notes[0].as_str());
}

fn quantity(
    kind: &str,
    covariate: &str,
    scale: &str,
    subset: &[&str],
    value: Option<f64>,
    level: Option<(&str, &str)>,
) -> Value {
    let mut q = json!({
        "kind": kind,
        "effect": "ETA_CL",
        "covariate": covariate,
        "scale": scale,
        "subset": subset,
    });
    if let Some(value) = value {
        q["value"] = json!(value);
    }
    if let Some((level, against)) = level {
        q["level"] = json!(level);
        q["against"] = json!(against);
    }
    q
}

/// Three draw lines, the second failed, over: WT 50 as a shift and as a ratio, WT 90 as a shift
/// alone, the SEX level contrast adjusted for WT, the GRADE contrast and the unadjusted WT 90.
fn contrast_draws() -> FremContrastDraws {
    FremContrastDraws {
        header: serde_json::from_value(json!({
            "schema_version": "mantra.frem-contrast-draws/v1alpha1",
            "model_hash": "h",
            "description": "d",
            "quantities": [
                quantity("contrast", "WT", "shift", &["WT"], Some(50.0), None),
                quantity("contrast", "WT", "ratio", &["WT"], Some(50.0), None),
                quantity("contrast", "WT", "shift", &["WT"], Some(90.0), None),
                quantity("level_contrast", "SEX", "shift", &["WT"], None, Some(("M", "F"))),
                quantity("ordinal_contrast", "GRADE", "shift", &[], None, Some(("high", "low"))),
                quantity("unadjusted_contrast", "WT", "shift", &[], Some(90.0), None),
            ],
        }))
        .unwrap(),
        draws: serde_json::from_value(json!([
            {"draw": 0, "values": [-0.25, 0.7, 0.1, -0.07, 0.25, 0.12]},
            {"draw": 1, "failure": "the draw left the chart"},
            {"draw": 2, "values": [-0.15, 0.9, 0.2, -0.09, 0.15, 0.16]},
        ]))
        .unwrap(),
    }
}

fn with_draws_record(mut report: FremReport, draws: &FremContrastDraws) -> FremReport {
    report.contrast_draws = Some(FremContrastDrawsRecord {
        filename: "frem-contrast-draws.ndjson".into(),
        sha256: draws.sha256().unwrap(),
        quantities: draws.header.quantities.len(),
        rows: draws.draws.len(),
        failed_draws: 1,
    });
    report
}

fn row<'a>(rows: &'a [EffectRow], name: &str) -> &'a EffectRow {
    rows.iter()
        .find(|r| format!("{} | {} | {}", r.parameter, r.item(), r.series()) == name)
        .unwrap_or_else(|| panic!("no row {name} among {:#?}", names(rows)))
}

#[test]
fn retained_draws_are_matched_by_quantity_and_checked_against_the_reports_record() {
    let draws = contrast_draws();
    let report = with_draws_record(categorical_report(), &draws);
    let (rows, _) = frem_rows(
        &report,
        Some(&draws),
        &request(EffectScale::Shift, FremInterval::Delta),
    )
    .unwrap();
    let description = "2 draws of the fit's uncertainty report (1 failed draws left out)";
    // The successful draws of the quantity's own column; the failed line gives no value.
    assert_eq!(
        row(&rows, "CL_i | WT 50 vs 70 kg | FREM marginal").draws,
        Some(EffectDraws {
            values: vec![-0.25, -0.15],
            description: description.into()
        })
    );
    assert_eq!(
        row(&rows, "CL_i | WT 90 vs 70 kg | FREM marginal")
            .draws
            .as_ref()
            .unwrap()
            .values,
        [0.1, 0.2]
    );
    // The same covariate and value under another subset is another quantity: no column.
    assert_eq!(
        row(&rows, "CL_i | WT 90 vs 70 kg | FREM mutually adjusted").draws,
        None
    );
    assert_eq!(
        row(&rows, "CL_i | WT 110 vs 70 kg | FREM marginal").draws,
        None
    );
    // The adjusted level contrast has a column, the unadjusted one does not.
    assert_eq!(
        row(&rows, "CL_i | SEX M vs F | FREM adjusted for WT")
            .draws
            .as_ref()
            .unwrap()
            .values,
        [-0.07, -0.09]
    );
    assert_eq!(row(&rows, "CL_i | SEX M vs F | FREM marginal").draws, None);
    assert_eq!(
        row(&rows, "CL_i | GRADE high vs low | FREM through the latent")
            .draws
            .as_ref()
            .unwrap()
            .values,
        [0.25, 0.15]
    );
    assert_eq!(
        row(
            &rows,
            "CL_i | WT 90 vs 70 kg | FREM unadjusted for the categorical covariates"
        )
        .draws
        .as_ref()
        .unwrap()
        .values,
        [0.12, 0.16]
    );

    // A ratio reads its own column where the artifact has one, the shift's exponential otherwise.
    let (rows, _) = frem_rows(
        &report,
        Some(&draws),
        &request(EffectScale::Ratio, FremInterval::Delta),
    )
    .unwrap();
    assert_eq!(
        row(&rows, "CL_i | WT 50 vs 70 kg | FREM marginal")
            .draws
            .as_ref()
            .unwrap()
            .values,
        [0.7, 0.9]
    );
    let through = &row(&rows, "CL_i | WT 90 vs 70 kg | FREM marginal")
        .draws
        .as_ref()
        .unwrap()
        .values;
    near(through[0], exp(0.1));
    near(through[1], exp(0.2));

    // Draws that are not the report's own are refused before any row is made.
    let mut other = draws.clone();
    other.draws[0].draw = 7;
    let refused = frem_rows(
        &report,
        Some(&other),
        &request(EffectScale::Shift, FremInterval::Delta),
    )
    .unwrap_err();
    assert!(refused.contains("the report names"), "{refused}");
    let refused = frem_rows(
        &categorical_report(),
        Some(&draws),
        &request(EffectScale::Shift, FremInterval::Delta),
    )
    .unwrap_err();
    assert_eq!(
        refused,
        "the FREM report names no contrast draws: these are not its own"
    );
}

fn interval(estimate: f64, lower: f64, upper: f64) -> Value {
    json!({"estimate": estimate, "standard_error": 0.1, "lower": lower, "upper": upper})
}

fn full_model_report() -> FullModelReport {
    serde_json::from_value(json!({
        "schema_version": "mantra.postre-full-model/v1alpha1",
        "maturity": "research",
        "bank_digest": "d",
        "objective": "ImportanceRecycledMarginalContinuous",
        "request": {"level": 0.9},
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
                    {"at": "q05", "value": 50.0, "shift": interval(-0.25, -0.4, -0.1), "ratio": [0.78, 0.67, 0.9]},
                    {"at": "q95", "value": 90.0, "shift": interval(0.2, 0.05, 0.35), "ratio": [1.22, 1.05, 1.42]},
                ],
            },
            {
                "group": "CL_i~SEX",
                "individual_parameter": "CL_i",
                "chart": "log",
                "covariate": "SEX",
                "reference_level": "F",
                "df": 1,
                "wald": 1.0,
                "p_value": 0.3,
                "coefficients": [],
                "contrasts": [
                    {"at": "M", "level": "M", "shift": interval(-0.1, -0.3, 0.1), "ratio": [0.9, 0.74, 1.1]},
                ],
            },
            {
                "group": "V_i~AGE",
                "individual_parameter": "V_i",
                "chart": "identity",
                "covariate": "AGE",
                "df": 1,
                "wald": 0.5,
                "p_value": 0.5,
                "coefficients": [],
                "contrasts": [
                    {"at": "q95", "value": 60.0, "shift": interval(1.5, -2.0, 5.0)},
                    {"at": "q05", "value": 25.0, "shift": interval(-1.0, -4.0, 2.0)},
                    {"at": "per unit", "shift": interval(0.07, -0.1, 0.24)},
                ],
            },
        ],
        "note": "n",
    }))
    .expect("a full-model report")
}

#[test]
fn a_full_models_contrasts_are_rows_of_one_estimand_with_the_reports_own_intervals() {
    let report = full_model_report();
    let (rows, notes) = full_model_rows(&report, EffectScale::Shift);
    assert!(notes.is_empty());
    assert_eq!(
        names(&rows),
        [
            "CL_i | WT 50 vs 70 kg | full model",
            "CL_i | WT 90 vs 70 kg | full model",
            "CL_i | SEX M vs F | full model",
            // No reference and no unit in the report: neither is invented.
            "V_i | AGE 60 vs NaN | full model",
            "V_i | AGE 25 vs NaN | full model",
            // Neither a value nor a level: a coefficient, named by its group and where it is.
            "V_i | V_i~AGE at per unit | full model",
        ]
    );
    assert!(rows.iter().all(|r| r.estimand == Estimand::FullModel
        && r.method == "PostRe full model"
        && r.objective.as_deref() == Some("ImportanceRecycledMarginalContinuous")
        && r.draws.is_none()));
    near(rows[0].estimate, -0.25);
    assert_eq!(rows[0].interval, Some((-0.4, -0.1)));
    assert_eq!(
        rows[5].contrast,
        EffectContrast::Coefficient {
            label: "V_i~AGE at per unit".into()
        }
    );
    let definition = &rows[0].definition;
    assert_eq!(
        definition.description,
        "90% Wald interval from the recycled objective's Hessian at the full model's fit"
    );
    assert_eq!(definition.level, Some(0.9));
    assert!(
        matches!(&definition.qualification, Qualification::Unqualified { reason } if reason.contains("research estimate")),
        "{definition:?}"
    );

    // The ratio is the report's triple; a group with none is named once and left out.
    let (rows, notes) = full_model_rows(&report, EffectScale::Ratio);
    assert_eq!(
        names(&rows),
        [
            "CL_i | WT 50 vs 70 kg | full model",
            "CL_i | WT 90 vs 70 kg | full model",
            "CL_i | SEX M vs F | full model",
        ]
    );
    near(rows[1].estimate, 1.22);
    assert_eq!(rows[1].interval, Some((1.05, 1.42)));
    assert_eq!(rows[1].scale, EffectScale::Ratio);
    assert_eq!(notes, ["no ratio (not a log chart): V_i~AGE"]);
}

fn postre_reference(qualified: bool, because: &[&str], out_of_support: usize) -> Reference {
    serde_json::from_value(json!({
        "objective": "SurfaceRecycledLaplaceContinuous",
        "labels": ["CL_i~WT:linear", "intercept", "V_i~AGE"],
        "point": [0.3, -1.0],
        "point_kind": "mode",
        "draws": [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0], [5.0, 50.0]],
        "draws_out_of_support": out_of_support,
        "qualified": qualified,
        "unqualified_because": because,
        "note": "n",
    }))
    .expect("a reference")
}

#[test]
fn reference_coefficients_are_rows_with_their_draws_central_interval() {
    let rows = reference_rows(&postre_reference(true, &[], 0), 0.5);
    assert_eq!(rows.len(), 3);
    // `parameter~covariate:form` is split; a label with no `~` is a coefficient of no parameter.
    assert_eq!(
        (rows[0].parameter.as_str(), rows[0].covariate.as_str()),
        ("CL_i", "WT")
    );
    assert_eq!(
        (rows[1].parameter.as_str(), rows[1].covariate.as_str()),
        ("coefficients", "intercept")
    );
    assert_eq!(
        (rows[2].parameter.as_str(), rows[2].covariate.as_str()),
        ("V_i", "AGE")
    );
    assert_eq!(rows[0].item(), "CL_i~WT:linear");
    assert_eq!(rows[0].series(), "reference coefficients");
    assert_eq!(rows[0].scale, EffectScale::Shift);
    assert_eq!(rows[0].estimate, 0.3);
    // Type 7 quartiles of 1..5.
    assert_eq!(rows[0].interval, Some((2.0, 4.0)));
    assert_eq!(rows[1].interval, Some((20.0, 40.0)));
    assert_eq!(
        rows[0].definition.description,
        "central 50% of 5 reference draws (Hyndman-Fan type 7)"
    );
    assert_eq!(rows[0].definition.qualification, Qualification::Qualified);
    assert_eq!(
        rows[0].draws,
        Some(EffectDraws {
            values: vec![1.0, 2.0, 3.0, 4.0, 5.0],
            description: "5 draws of the PostRe reference".into()
        })
    );
    // A coefficient the draws and the point do not reach: no interval, no draws, no number.
    assert!(rows[2].estimate.is_nan());
    assert_eq!(rows[2].interval, None);
    assert_eq!(rows[2].draws, None);
    assert_eq!(
        rows[2].definition.description,
        "central 50% of 0 reference draws (Hyndman-Fan type 7)"
    );

    let rows = reference_rows(
        &postre_reference(false, &["divergences", "low ESS"], 3),
        0.5,
    );
    assert_eq!(
        rows[0].definition.qualification,
        Qualification::Unqualified {
            reason: "divergences; low ESS".into()
        }
    );
    assert_eq!(
        rows[0].draws.as_ref().unwrap().description,
        "5 draws of the PostRe reference (3 left support and were dropped)"
    );
    let rows = reference_rows(&postre_reference(false, &[], 0), 0.5);
    assert_eq!(
        rows[0].definition.qualification,
        Qualification::Unqualified {
            reason: "the reference is not qualified".into()
        }
    );
}

#[allow(clippy::too_many_arguments)]
fn hand_row(
    parameter: &str,
    covariate: &str,
    value: f64,
    reference: f64,
    estimand: Estimand,
    scale: EffectScale,
    estimate: f64,
    interval: Option<(f64, f64)>,
) -> EffectRow {
    let full_model = estimand == Estimand::FullModel;
    EffectRow {
        parameter: parameter.into(),
        covariate: covariate.into(),
        contrast: EffectContrast::Value {
            value,
            reference,
            unit: "kg".into(),
        },
        estimand,
        scale,
        method: if full_model {
            "PostRe full model"
        } else {
            "FREM"
        }
        .into(),
        objective: (!full_model).then(|| "O".to_string()),
        estimate,
        interval,
        definition: IntervalDefinition::described(if full_model {
            "the full model's interval"
        } else {
            "the FREM interval"
        }),
        draws: None,
    }
}

fn conditional(subset: &[&str], all: bool) -> Estimand {
    Estimand::FremConditional {
        subset: subset.iter().map(|s| s.to_string()).collect(),
        all,
    }
}

/// Ratios of two parameters by three estimands, and one row on the shift scale.
fn mixed_rows() -> Vec<EffectRow> {
    let ratio = EffectScale::Ratio;
    let mut marginal = hand_row(
        "CL_i",
        "WT",
        90.0,
        70.0,
        conditional(&["WT"], false),
        ratio,
        1.2,
        Some((1.1, 1.3)),
    );
    marginal.draws = Some(EffectDraws {
        values: (0..40).map(|k| 1.1 + 0.005 * k as f64).collect(),
        description: "40 draws of the fit's uncertainty report".into(),
    });
    vec![
        marginal,
        hand_row(
            "CL_i",
            "WT",
            90.0,
            70.0,
            Estimand::FullModel,
            ratio,
            1.15,
            Some((1.0, 1.3)),
        ),
        hand_row(
            "CL_i",
            "AGE",
            60.0,
            40.0,
            conditional(&["WT", "AGE"], false),
            ratio,
            0.9,
            None,
        ),
        hand_row(
            "V_i",
            "WT",
            90.0,
            70.0,
            conditional(&["WT", "AGE"], true),
            ratio,
            1.05,
            Some((0.95, 1.15)),
        ),
        hand_row(
            "CL_i",
            "WT",
            90.0,
            70.0,
            conditional(&["WT"], false),
            EffectScale::Shift,
            0.18,
            Some((0.1, 0.26)),
        ),
    ]
}

#[test]
fn rows_of_different_estimands_share_a_figure_row_only_for_the_same_contrast() {
    let rows = mixed_rows();
    let figure = effects_figure(
        "effects",
        &rows,
        &EffectsRequest {
            scale: EffectScale::Ratio,
            view: ForestView::Estimates,
        },
        &["a note of the source".to_string()],
    )
    .unwrap();
    // The FREM and the full-model contrast of WT at 90 against 70 are one row; AGE is another.
    assert_eq!(levels(&figure.y), ["WT 90 vs 70 kg", "AGE 60 vs 40 kg"]);
    assert_eq!(figure.x.transform(), Transform::Log10);
    // A series per estimand, in first appearance.
    let series: Vec<&str> = figure
        .layers
        .iter()
        .filter(|l| matches!(l.geom, Geom::Point))
        .map(|l| l.name.as_str())
        .collect();
    assert_eq!(
        series,
        [
            "FREM marginal",
            "full model",
            "FREM adjusted for WT",
            "FREM mutually adjusted"
        ]
    );
    assert_eq!(texts(&figure, "s0_0", "row"), ["WT 90 vs 70 kg"]);
    assert_eq!(numbers(&figure, "s0_0", "estimate"), [Some(1.2)]);
    assert_eq!(numbers(&figure, "s0_0", "lower"), [Some(1.1)]);
    assert_eq!(texts(&figure, "s1_0", "row"), ["WT 90 vs 70 kg"]);
    assert_eq!(numbers(&figure, "s1_0", "upper"), [Some(1.3)]);
    assert_eq!(numbers(&figure, "s2_0", "lower"), [None]);
    assert_eq!(texts(&figure, "s3_0", "panel"), ["V_i"]);
    assert_eq!(texts(&figure, "s0_0", "panel"), ["CL_i"]);
    // Each layer carries its own interval's definition.
    assert_eq!(
        figure
            .layer("e1_0")
            .unwrap()
            .interval
            .as_ref()
            .unwrap()
            .description,
        "the full model's interval"
    );
    // A panel per parameter, named as that.
    match &figure.facet {
        Some(Facet::Wrap { variables, .. }) => {
            assert_eq!(variables[0].label, "parameter");
            assert_eq!(variables[0].levels, ["CL_i", "V_i"]);
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(
        reference(&figure, "reference"),
        Some(ReferenceLine::Vertical { x: 1.0 })
    );
    has_note(&figure, "not estimated by full model: AGE 60 vs 40 kg");
    has_note(
        &figure,
        "FREM marginal: FREM under O; conditional on the covariate alone",
    );
    has_note(
        &figure,
        "full model: PostRe full model; every candidate group in the model at once",
    );
    has_note(
        &figure,
        "FREM adjusted for WT: FREM under O; conditional on WT, AGE together",
    );
    has_note(
        &figure,
        "FREM mutually adjusted: FREM under O; each effect conditional on WT, AGE together",
    );
    has_note(&figure, "null: 1 (a ratio to the value at the reference)");
    has_note(&figure, "1 rows are on another scale and are not drawn");
    assert_eq!(figure.notes.last().unwrap(), "a note of the source");
    assert!(!figure.notes.iter().any(|n| n.starts_with("parameter: ")));
    assert!(
        figure.problems(&[]).is_empty(),
        "{:?}",
        figure.problems(&[])
    );

    // The shift scale keeps the one shift row: one parameter, named in a note, null 0.
    let figure = effects_figure(
        "effects",
        &rows,
        &EffectsRequest {
            scale: EffectScale::Shift,
            view: ForestView::Estimates,
        },
        &[],
    )
    .unwrap();
    assert_eq!(figure.x.transform(), Transform::Linear);
    assert!(figure.facet.is_none());
    assert_eq!(numbers(&figure, "s0_0", "estimate"), [Some(0.18)]);
    assert_eq!(
        reference(&figure, "reference"),
        Some(ReferenceLine::Vertical { x: 0.0 })
    );
    has_note(&figure, "parameter: CL_i");
    has_note(&figure, "null: 0 (a difference on the parameter's chart)");
    has_note(&figure, "4 rows are on another scale and are not drawn");

    // No row on the requested scale is refused by the scale's name.
    let refused = effects_figure(
        "effects",
        &rows[..4],
        &EffectsRequest {
            scale: EffectScale::Shift,
            view: ForestView::Estimates,
        },
        &[],
    )
    .unwrap_err();
    assert_eq!(refused, "insufficient inputs: no effect on the shift scale");
}

#[test]
fn a_ridge_is_drawn_only_from_draws_and_a_row_with_none_is_named() {
    let rows = mixed_rows();
    let ridges = effects_figure(
        "effects",
        &rows,
        &EffectsRequest {
            scale: EffectScale::Ratio,
            view: ForestView::Ridges,
        },
        &[],
    )
    .unwrap();
    // One polygon layer, of the one series with draws; no estimate marks.
    let polygons: Vec<&str> = ridges
        .layers
        .iter()
        .filter(|l| matches!(l.geom, Geom::Polygon))
        .map(|l| l.name.as_str())
        .collect();
    assert_eq!(polygons, ["FREM marginal"]);
    assert!(!ridges.layers.iter().any(|l| matches!(l.geom, Geom::Point)));
    has_note(
        &ridges,
        "ridges: densities of 40 draws of the fit's uncertainty report",
    );
    has_note(
        &ridges,
        "ridges not drawn (no draws): full model WT 90 vs 70 kg (CL_i), FREM adjusted for WT AGE 60 vs 40 kg (CL_i), FREM mutually adjusted WT 90 vs 70 kg (V_i)",
    );
    // The ridge lies within the draws' range, cut at it or a bandwidth beyond.
    let values: Vec<f64> = numbers(&ridges, "s0_0_density", "value")
        .into_iter()
        .flatten()
        .collect();
    assert!(values.iter().all(|v| *v > 0.9 && *v < 1.5), "{values:?}");

    // Side by side: the estimates and the distributions as columns, the parameters as rows.
    let combined = effects_figure(
        "effects",
        &rows,
        &EffectsRequest {
            scale: EffectScale::Ratio,
            view: ForestView::Combined,
        },
        &[],
    )
    .unwrap();
    match &combined.facet {
        Some(Facet::Grid { rows, cols, .. }) => {
            let rows = rows.as_ref().unwrap();
            assert_eq!(rows.label, "parameter");
            assert_eq!(rows.levels, ["CL_i", "V_i"]);
            let cols = cols.as_ref().unwrap();
            assert_eq!(cols.label, "view");
            assert_eq!(cols.levels, ["estimates", "distributions"]);
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(
        combined
            .layers
            .iter()
            .filter(|l| matches!(l.geom, Geom::Point))
            .count(),
        4
    );
    assert_eq!(
        combined
            .layers
            .iter()
            .filter(|l| matches!(l.geom, Geom::Polygon))
            .count(),
        1
    );

    // No row with draws: a ridgeline is refused, naming what has none.
    let refused = effects_figure(
        "effects",
        &rows[1..],
        &EffectsRequest {
            scale: EffectScale::Ratio,
            view: ForestView::Ridges,
        },
        &[],
    )
    .unwrap_err();
    assert!(
        refused.starts_with("insufficient inputs: a ridgeline needs draws, and no row has any"),
        "{refused}"
    );
}

fn profile_rows() -> Vec<EffectRow> {
    let shift = EffectScale::Shift;
    let marginal = || conditional(&["WT"], false);
    let mut rows = vec![
        // Out of order, to be sorted by value within each parameter.
        hand_row(
            "CL_i",
            "WT",
            110.0,
            70.0,
            marginal(),
            shift,
            0.3,
            Some((0.14, 0.46)),
        ),
        hand_row(
            "CL_i",
            "WT",
            50.0,
            70.0,
            marginal(),
            shift,
            -0.2,
            Some((-0.3, -0.1)),
        ),
        hand_row(
            "CL_i",
            "WT",
            90.0,
            70.0,
            marginal(),
            shift,
            0.15,
            Some((0.07, 0.23)),
        ),
        hand_row("V_i", "WT", 90.0, 70.0, marginal(), shift, 0.1, None),
        hand_row("V_i", "WT", 50.0, 70.0, marginal(), shift, -0.1, None),
        hand_row(
            "CL_i",
            "WT",
            50.0,
            70.0,
            Estimand::FullModel,
            shift,
            -0.25,
            None,
        ),
        hand_row(
            "CL_i",
            "WT",
            90.0,
            70.0,
            Estimand::FullModel,
            shift,
            0.2,
            None,
        ),
        // Another covariate, another scale and a level contrast are not points of this profile.
        hand_row("CL_i", "AGE", 60.0, 40.0, marginal(), shift, 7.0, None),
        hand_row(
            "CL_i",
            "WT",
            130.0,
            70.0,
            marginal(),
            EffectScale::Ratio,
            7.0,
            None,
        ),
    ];
    let mut level = hand_row("CL_i", "WT", 0.0, 70.0, marginal(), shift, 7.0, None);
    level.contrast = EffectContrast::Level {
        level: "heavy".into(),
        against: "light".into(),
    };
    rows.push(level);
    rows
}

#[test]
fn a_profile_passes_through_the_null_at_the_reference_and_shades_the_observed_range() {
    let rows = profile_rows();
    let figure = profile_figure(
        "profile",
        &rows,
        "WT",
        EffectScale::Shift,
        &[45.0, f64::NAN, 120.0, 80.0],
        &["from the FREM report".to_string()],
    )
    .unwrap();
    match &figure.x {
        Scale::Continuous { label, unit, .. } => {
            assert_eq!(label, "WT");
            assert_eq!(unit.as_deref(), Some("kg"));
        }
        other => panic!("{other:?}"),
    }
    // Each parameter's curve in order of the covariate, the reference a point of it at the null:
    // with an interval of zero width where the curve has intervals, none where it has none.
    assert_eq!(
        numbers(&figure, "profile0", "value"),
        [50.0, 70.0, 90.0, 110.0, 50.0, 70.0, 90.0].map(Some)
    );
    assert_eq!(
        numbers(&figure, "profile0", "effect"),
        [-0.2, 0.0, 0.15, 0.3, -0.1, 0.0, 0.1].map(Some)
    );
    assert_eq!(
        numbers(&figure, "profile0", "lower"),
        [
            Some(-0.3),
            Some(0.0),
            Some(0.07),
            Some(0.14),
            None,
            None,
            None
        ]
    );
    assert_eq!(
        numbers(&figure, "profile0", "upper"),
        [
            Some(-0.1),
            Some(0.0),
            Some(0.23),
            Some(0.46),
            None,
            None,
            None
        ]
    );
    assert_eq!(
        texts(&figure, "profile0", "parameter"),
        ["CL_i", "CL_i", "CL_i", "CL_i", "V_i", "V_i", "V_i"]
    );
    // The second estimand is its own line; it has no interval, so no band.
    assert_eq!(
        numbers(&figure, "profile1", "effect"),
        [-0.25, 0.0, 0.2].map(Some)
    );
    assert_eq!(numbers(&figure, "profile1", "lower"), [None, None, None]);
    let band = figure.layer("band0").unwrap();
    assert!(matches!(band.geom, Geom::Ribbon));
    assert_eq!(band.attached_to.as_deref(), Some("line0"));
    assert!(!band.in_legend);
    assert_eq!(
        band.interval.as_ref().unwrap().description,
        "the FREM interval"
    );
    assert_eq!(band.mapping.group.as_deref(), Some("parameter"));
    assert!(figure.layer("band1").is_none());
    assert_eq!(figure.layer("line0").unwrap().name, "FREM marginal");
    assert_eq!(figure.layer("line1").unwrap().name, "full model");
    assert_eq!(
        reference(&figure, "observed range"),
        Some(ReferenceLine::VerticalBand {
            from: 45.0,
            to: 120.0
        })
    );
    assert_eq!(
        reference(&figure, "null"),
        Some(ReferenceLine::Horizontal { y: 0.0 })
    );
    assert_eq!(
        reference(&figure, "reference"),
        Some(ReferenceLine::Vertical { x: 70.0 })
    );
    match &figure.facet {
        Some(Facet::Wrap {
            variables, columns, ..
        }) => {
            assert_eq!(variables[0].column, "parameter");
            assert_eq!(variables[0].levels, ["CL_i", "V_i"]);
            assert_eq!(*columns, 2);
        }
        other => panic!("{other:?}"),
    }
    has_note(
        &figure,
        "shaded: the observed range of WT, 45 to 120 kg (3 subjects with a value)",
    );
    has_note(
        &figure,
        "reference: WT = 70 kg, where every effect is 0 by definition (a point of each curve)",
    );
    has_note(
        &figure,
        "FREM marginal: FREM under O; conditional on the covariate alone",
    );
    assert_eq!(figure.notes.last().unwrap(), "from the FREM report");
    assert!(
        figure.problems(&[]).is_empty(),
        "{:?}",
        figure.problems(&[])
    );
}

#[test]
fn a_ratio_profile_of_one_parameter_passes_through_one_and_says_it_has_no_support() {
    let rows: Vec<EffectRow> = [
        (50.0, 0.8, (0.7, 0.9)),
        (90.0, 1.2, (1.1, 1.3)),
        (110.0, 1.4, (1.2, 1.6)),
    ]
    .into_iter()
    .map(|(value, estimate, interval)| {
        hand_row(
            "CL_i",
            "WT",
            value,
            70.0,
            conditional(&["WT"], false),
            EffectScale::Ratio,
            estimate,
            Some(interval),
        )
    })
    .collect();
    let figure = profile_figure("profile", &rows, "WT", EffectScale::Ratio, &[], &[]).unwrap();
    assert_eq!(figure.y.transform(), Transform::Log10);
    assert_eq!(
        numbers(&figure, "profile0", "effect"),
        [0.8, 1.0, 1.2, 1.4].map(Some)
    );
    assert_eq!(
        numbers(&figure, "profile0", "lower"),
        [0.7, 1.0, 1.1, 1.2].map(Some)
    );
    assert_eq!(
        reference(&figure, "null"),
        Some(ReferenceLine::Horizontal { y: 1.0 })
    );
    assert_eq!(reference(&figure, "observed range"), None);
    assert!(figure.facet.is_none());
    has_note(
        &figure,
        "no observed value of WT was given: data support is not shown",
    );
    has_note(&figure, "parameter: CL_i");
    has_note(
        &figure,
        "reference: WT = 70 kg, where every effect is 1 by definition (a point of each curve)",
    );

    // Two values are not a profile; contrasts against two references are not one profile.
    assert_eq!(
        profile_figure("profile", &rows[..2], "WT", EffectScale::Ratio, &[], &[]).unwrap_err(),
        "insufficient inputs: a profile of WT needs its contrasts at three values or more on the ratio scale (the report request's `contrasts`), and the source has 2"
    );
    assert_eq!(
        profile_figure("profile", &rows, "AGE", EffectScale::Ratio, &[], &[]).unwrap_err(),
        "insufficient inputs: a profile of AGE needs its contrasts at three values or more on the ratio scale (the report request's `contrasts`), and the source has 0"
    );
    let mut two = rows;
    two.push(hand_row(
        "CL_i",
        "WT",
        130.0,
        75.0,
        Estimand::FullModel,
        EffectScale::Ratio,
        1.5,
        None,
    ));
    assert_eq!(
        profile_figure("profile", &two, "WT", EffectScale::Ratio, &[], &[]).unwrap_err(),
        "the contrasts of WT are against different references: a profile takes one"
    );
}

#[test]
fn frem_variability_is_a_row_per_subset_and_a_panel_per_parameter() {
    let report = frem_report();
    // The request's ratio scale does not apply to a fraction or a variance.
    let request = request(EffectScale::Ratio, FremInterval::Delta);
    let figure = frem_variability_figure(
        "variability",
        &report,
        Variability::FractionExplained,
        &request,
    )
    .unwrap();
    assert_eq!(levels(&figure.y), ["no covariate", "WT", "WT, AGE"]);
    // Subset by subset, each response effect; the repeated subset is not a fourth row.
    assert_eq!(
        texts(&figure, "s0_0", "row"),
        [
            "no covariate",
            "no covariate",
            "no covariate",
            "WT",
            "WT",
            "WT",
            "WT, AGE",
            "WT, AGE",
            "WT, AGE"
        ]
    );
    assert_eq!(
        numbers(&figure, "s0_0", "estimate"),
        [0.0, 0.0, 0.0, 0.4, 0.2, 0.0, 0.5, 0.25, 0.0].map(Some)
    );
    let lower = numbers(&figure, "s0_0", "lower");
    near(lower[3].unwrap(), 0.4 - Z95 * 0.1);
    assert_eq!(
        texts(&figure, "s0_0", "panel")[..3],
        ["CL_i", "V_i", "ETA_KA"]
    );
    match &figure.facet {
        Some(Facet::Wrap { variables, .. }) => {
            assert_eq!(variables[0].label, "parameter");
            assert_eq!(variables[0].levels, ["CL_i", "V_i", "ETA_KA"]);
        }
        other => panic!("{other:?}"),
    }
    assert!(figure.layers.iter().all(|l| !l.in_legend));
    assert_eq!(
        reference(&figure, "reference"),
        Some(ReferenceLine::Vertical { x: 0.0 })
    );
    match &figure.x {
        Scale::Continuous { label, .. } => {
            assert_eq!(label, "fraction of the random effect's variance explained")
        }
        other => panic!("{other:?}"),
    }
    has_note(
        &figure,
        "fraction explained: 1 - V_S / Omega, of the random effect's variance on its own scale",
    );
    assert!(!figure.notes.iter().any(|n| n.contains("uncertainty")));

    let mut failed = report.clone();
    failed.uncertainty.as_mut().unwrap().failed_draws = 2;
    let figure = frem_variability_figure(
        "variability",
        &failed,
        Variability::RemainingVariance,
        &request,
    )
    .unwrap();
    assert_eq!(
        numbers(&figure, "s0_0", "estimate"),
        [0.09, 0.04, 0.5, 0.054, 0.03, 0.5, 0.045, 0.028, 0.5].map(Some)
    );
    let upper = numbers(&figure, "s0_0", "upper");
    near(upper[0].unwrap(), 0.09 + Z95 * 0.01);
    // A variance has no null to mark.
    assert_eq!(reference(&figure, "reference"), None);
    match &figure.x {
        Scale::Continuous { label, .. } => {
            assert_eq!(label, "remaining variance of the random effect")
        }
        other => panic!("{other:?}"),
    }
    has_note(
        &figure,
        "remaining variance: V_S, the random effect's variance given the subset",
    );
    has_note(
        &figure,
        "2 of 42 uncertainty draws failed and are in no quantile",
    );

    let mut bare = report;
    bare.uncertainty = None;
    let figure = frem_variability_figure(
        "variability",
        &bare,
        Variability::RemainingVariance,
        &request,
    )
    .unwrap();
    has_note(&figure, "no uncertainty report, so no interval");
    bare.subsets.clear();
    assert_eq!(
        frem_variability_figure(
            "variability",
            &bare,
            Variability::FractionExplained,
            &request
        )
        .unwrap_err(),
        "insufficient inputs: the FREM report has no subset"
    );
}

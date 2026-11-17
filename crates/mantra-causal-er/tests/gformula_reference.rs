//! The Monte Carlo g-computation against `mantra_reference::causal_er`'s exact nested Gauss-Hermite
//! functional, on supplied nuisance values (so only the integration is tested), three intervals.
//!
//! The test must fail under the plausible wrong implementations: a mediator held at its first value
//! (conditioning on the mediator rather than marginalizing over its history) and independent
//! streams per level (no common random numbers) are each shown to be detectable at this precision.

use mantra_causal_er::gcomp::{contrast, curves, simulate_subject, FittedModel, Keys};
use mantra_causal_er::nuisance::fit::Model;
use mantra_causal_er::table::{IntervalRow, SubjectHistory, Table};
use mantra_causal_er::{IntervalGrid, NuisanceModel};
use mantra_reference::causal_er::reference_gformula_survival;
use mantra_types::math;
use mantra_types::ReductionOrder;
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};

const KB: f64 = 0.3;
const IE50: f64 = 1.2;
const SIGMA: f64 = 0.25;
const A0: f64 = -1.0;
const AE: f64 = 0.4;
const AB: f64 = -2.5;
const INTERVALS: usize = 3;

fn admissible(names: &[&str]) -> BTreeSet<String> {
    names.iter().map(|s| s.to_string()).collect()
}

fn models() -> (FittedModel, FittedModel) {
    let transition: NuisanceModel = serde_json::from_value(json!({
        "parameters": [
            {"id": "KB", "chart": "log_positive", "start": KB},
            {"id": "IE50", "chart": "log_positive", "start": IE50},
            {"id": "SIGMA_B", "chart": "log_positive", "start": SIGMA}
        ],
        "family": {"kind": "normal", "error": {"kind": "proportional_normal", "sigma_prop": "SIGMA_B"}},
        "predictor": {"op": "add", "args": [
            {"op": "multiply", "args": [
                {"op": "subtract", "left": {"op": "constant", "value": 1.0},
                 "right": {"op": "exp", "arg": {"op": "negate", "arg": {"op": "fixed", "id": "KB"}}}},
                {"op": "divide", "numerator": {"op": "covariate", "id": "B0"},
                 "denominator": {"op": "add", "args": [{"op": "constant", "value": 1.0},
                    {"op": "divide", "numerator": {"op": "covariate", "id": "exposure_lag1"},
                     "denominator": {"op": "fixed", "id": "IE50"}}]}}]},
            {"op": "multiply", "args": [
                {"op": "exp", "arg": {"op": "negate", "arg": {"op": "fixed", "id": "KB"}}},
                {"op": "covariate", "id": "B_lag1"}]}]}
    }))
    .unwrap();
    let hazard: NuisanceModel = serde_json::from_value(json!({
        "parameters": [
            {"id": "A0", "chart": "real", "start": A0},
            {"id": "AE", "chart": "real", "start": AE},
            {"id": "AB", "chart": "real", "start": AB}
        ],
        "family": {"kind": "bernoulli_logit"},
        "predictor": {"op": "add", "args": [
            {"op": "fixed", "id": "A0"},
            {"op": "multiply", "args": [{"op": "fixed", "id": "AE"}, {"op": "covariate", "id": "exposure"}]},
            {"op": "multiply", "args": [{"op": "fixed", "id": "AB"}, {"op": "covariate", "id": "B"}]}]}
    }))
    .unwrap();
    let t = Model::new(
        "transition",
        &transition,
        &admissible(&["B0", "exposure_lag1", "B_lag1"]),
    )
    .unwrap();
    let h = Model::new("hazard", &hazard, &admissible(&["exposure", "B"])).unwrap();
    (
        FittedModel::new(t, vec![KB, IE50, SIGMA]),
        FittedModel::new(h, vec![A0, AE, AB]),
    )
}

fn table(baselines: &[f64]) -> Table {
    let grid = IntervalGrid {
        id: "g".into(),
        boundaries: (0..=INTERVALS).map(|i| i as f64).collect(),
    };
    Table {
        grid,
        mediators: vec!["B".into()],
        subjects: baselines
            .iter()
            .enumerate()
            .map(|(index, b0)| SubjectHistory {
                id: format!("s{index}"),
                index,
                baseline: BTreeMap::from([("B0".to_string(), *b0)]),
                rows: vec![IntervalRow {
                    interval: 1,
                    start: 0.0,
                    end: 1.0,
                    event: false,
                    exposure: Ok(1.0),
                    mediators: vec![Some(*b0)],
                }],
                event_interval: None,
                censored: false,
            })
            .collect(),
        excluded: Vec::new(),
    }
}

fn expit(x: f64) -> f64 {
    1.0 / (1.0 + math::exp(-x))
}

/// The exact functional averaged over the subjects; `frozen` holds the mediator at its first value.
fn exact(baselines: &[f64], e: f64, frozen: bool) -> f64 {
    baselines
        .iter()
        .map(|&b0| {
            let transition = |_: usize, b: f64| {
                let decay = math::exp(-KB);
                let mean = (1.0 - decay) * b0 / (1.0 + e / IE50) + decay * b;
                if frozen {
                    (b, 0.0)
                } else {
                    (mean, SIGMA * mean.abs())
                }
            };
            let hazard = |_: usize, b: f64| expit(A0 + AE * e + AB * b);
            1.0 - reference_gformula_survival(b0, INTERVALS, 40, &transition, &hazard)
        })
        .sum::<f64>()
        / baselines.len() as f64
}

#[test]
fn the_monte_carlo_curve_agrees_with_the_exact_functional_and_detects_a_conditioned_mediator() {
    let baselines = [0.6, 0.8, 1.0, 1.2, 1.5];
    let table = table(&baselines);
    let (transition, hazard) = models();
    let levels = [0.5, 2.0];
    let keys = Keys {
        seed: 7,
        run_id: None,
        purpose: "test".into(),
    };
    let paths: Vec<_> = table
        .subjects
        .iter()
        .map(|s| {
            simulate_subject(
                &table,
                s,
                &levels,
                std::slice::from_ref(&transition),
                &hazard,
                20_000,
                &keys,
            )
            .unwrap()
        })
        .collect();
    let curve = curves(
        &paths,
        levels.len(),
        INTERVALS,
        ReductionOrder::OrderedLeftFold,
    );
    for (l, &e) in levels.iter().enumerate() {
        let estimate = curve[l].cumulative_risk[INTERVALS - 1];
        let se = curve[l].mc_standard_error.unwrap();
        let truth = exact(&baselines, e, false);
        let conditioned = exact(&baselines, e, true);
        assert!(
            (estimate - truth).abs() < 4.0 * se,
            "e={e}: {estimate} vs {truth} (se {se})"
        );
        assert!(
            (conditioned - truth).abs() > 10.0 * se,
            "the conditioned-mediator mutant must be detectable: {conditioned} vs {truth} (se {se})"
        );
    }
    // Common random numbers: the paired contrast is far more precise than independent streams.
    let (difference, paired) = contrast(&paths, 0, 1, INTERVALS, ReductionOrder::OrderedLeftFold);
    let independent = (curve[0].mc_standard_error.unwrap().powi(2)
        + curve[1].mc_standard_error.unwrap().powi(2))
    .sqrt();
    let truth = exact(&baselines, 2.0, false) - exact(&baselines, 0.5, false);
    assert!((difference - truth).abs() < 4.0 * paired.unwrap());
    assert!(
        paired.unwrap() < 0.5 * independent,
        "{paired:?} vs {independent}"
    );
}

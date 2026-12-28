//! The Monte Carlo g-computation against `mantra_reference::causal_er`'s exact nested Gauss-Hermite
//! functional, on supplied nuisance values (so only the integration is tested), three intervals.
//!
//! The test must fail under the plausible wrong implementations: a mediator held at its first value
//! (conditioning on the mediator rather than marginalizing over its history) and independent
//! streams per level (no common random numbers) are each shown to be detectable at this precision.

use mantra_causal_er::gcomp::{
    contrast, curves, simulate_subject, ArmSpec, Competing, FittedModel, Keys,
};
use mantra_causal_er::nuisance::fit::Model;
use mantra_causal_er::table::{IntervalEvent, IntervalRow, SubjectHistory, Table};
use mantra_causal_er::{
    Comparison, CompetingEstimand, ExposureAction, IntervalGrid, NuisanceModel, Regime,
    WithinIntervalOrder,
};
use mantra_reference::causal_er::{
    piecewise_normal_expectation, reference_cause_specific_incidence,
    reference_dynamic_rule_survival, reference_gformula_survival,
};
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
                    event: IntervalEvent::None,
                    exposure: Ok(1.0),
                    mediators: vec![Some(*b0)],
                    weight: 1.0,
                }],
                event_interval: None,
                competing_interval: None,
                censored: false,
            })
            .collect(),
        excluded: Vec::new(),
        competing: false,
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
    let arms: Vec<ArmSpec<'_>> = levels.iter().map(|l| ArmSpec::Constant(*l)).collect();
    let paths: Vec<_> = table
        .subjects
        .iter()
        .map(|s| {
            simulate_subject(
                &table,
                s,
                &arms,
                std::slice::from_ref(&transition),
                &hazard,
                None,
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

/// A competing hazard on the same features with its own coefficients.
fn competing_model() -> FittedModel {
    let (_, hazard) = models();
    FittedModel::new(hazard.model, vec![-1.5, -0.2, 1.0])
}

#[test]
fn the_cause_specific_incidence_agrees_with_the_exact_functional_and_detects_a_dropped_competing_event(
) {
    let baselines = [0.6, 0.8, 1.0, 1.2, 1.5];
    let table = table(&baselines);
    let (transition, hazard) = models();
    let e = 1.5;
    let keys = Keys {
        seed: 11,
        run_id: None,
        purpose: "test".into(),
    };
    for (order, competing_first) in [
        (WithinIntervalOrder::CompetingFirst, true),
        (WithinIntervalOrder::PrimaryFirst, false),
    ] {
        let competing = Competing {
            hazard: competing_model(),
            order,
            estimand: CompetingEstimand::TotalEffect,
        };
        let paths: Vec<_> = table
            .subjects
            .iter()
            .map(|s| {
                simulate_subject(
                    &table,
                    s,
                    &[ArmSpec::Constant(e)],
                    std::slice::from_ref(&transition),
                    &hazard,
                    Some(&competing),
                    20_000,
                    &keys,
                )
                .unwrap()
            })
            .collect();
        let curve = curves(&paths, 1, INTERVALS, ReductionOrder::OrderedLeftFold);
        let estimate = curve[0].cumulative_risk[INTERVALS - 1];
        let se = curve[0].mc_standard_error.unwrap();
        let exact: f64 = baselines
            .iter()
            .map(|&b0| {
                let transition = |_: usize, b: f64| {
                    let decay = math::exp(-KB);
                    let mean = (1.0 - decay) * b0 / (1.0 + e / IE50) + decay * b;
                    (mean, SIGMA * mean.abs())
                };
                let primary = |_: usize, b: f64| expit(A0 + AE * e + AB * b);
                let competing = |_: usize, b: f64| expit(-1.5 - 0.2 * e + 1.0 * b);
                reference_cause_specific_incidence(
                    b0,
                    INTERVALS,
                    40,
                    competing_first,
                    &transition,
                    &primary,
                    &competing,
                )
            })
            .sum::<f64>()
            / baselines.len() as f64;
        assert!(
            (estimate - exact).abs() < 4.0 * se,
            "{order:?}: {estimate} vs {exact} (se {se})"
        );
        // The wrong implementation: a hazard with no competing event (the competing event treated
        // as censoring) is the ordinary cumulative risk, well above the cause-specific incidence.
        let dropped = exact_without_competing(&baselines, e);
        assert!(
            (dropped - exact).abs() > 10.0 * se,
            "{order:?}: the dropped competing event must be detectable: {dropped} vs {exact}"
        );
        // The competing incidence and the event-free survival sum to one with the primary's.
        let competing_incidence = curve[0].competing_incidence.as_ref().unwrap()[INTERVALS - 1];
        assert!(competing_incidence > 0.0 && competing_incidence + estimate < 1.0);
    }
}

fn exact_without_competing(baselines: &[f64], e: f64) -> f64 {
    baselines
        .iter()
        .map(|&b0| {
            let transition = |_: usize, b: f64| {
                let decay = math::exp(-KB);
                let mean = (1.0 - decay) * b0 / (1.0 + e / IE50) + decay * b;
                (mean, SIGMA * mean.abs())
            };
            let hazard = |_: usize, b: f64| expit(A0 + AE * e + AB * b);
            1.0 - reference_gformula_survival(b0, INTERVALS, 40, &transition, &hazard)
        })
        .sum::<f64>()
        / baselines.len() as f64
}

#[test]
fn a_dynamic_exposure_rule_agrees_with_the_exact_functional_and_detects_a_rule_read_before_the_draw(
) {
    let baselines = [0.6, 0.8, 1.0, 1.2, 1.5];
    let table = table(&baselines);
    let (transition, hazard) = models();
    let threshold = 0.9;
    let regime = Regime::ExposureRule {
        id: "hold_when_low".into(),
        baseline_level: 2.0,
        mediator: "B".into(),
        comparison: Comparison::LessThan,
        threshold,
        then: ExposureAction::HoldZero,
    };
    let keys = Keys {
        seed: 5,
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
                &[ArmSpec::ExposureRule {
                    regime: &regime,
                    mediator_index: 0,
                }],
                std::slice::from_ref(&transition),
                &hazard,
                None,
                20_000,
                &keys,
            )
            .unwrap()
        })
        .collect();
    let curve = curves(&paths, 1, INTERVALS, ReductionOrder::OrderedLeftFold);
    let estimate = curve[0].cumulative_risk[INTERVALS - 1];
    let se = curve[0].mc_standard_error.unwrap();
    let rule = |_: usize, b: f64| if b < threshold { 0.0 } else { 2.0 };
    let exact = |lagged_rule: bool| -> f64 {
        baselines
            .iter()
            .map(|&b0| {
                let transition = |_: usize, b: f64, e_prev: f64| {
                    let decay = math::exp(-KB);
                    let mean = (1.0 - decay) * b0 / (1.0 + e_prev / IE50) + decay * b;
                    (mean, SIGMA * mean.abs())
                };
                let hazard = |_: usize, b: f64, e: f64| expit(A0 + AE * e + AB * b);
                if lagged_rule {
                    // The wrong implementation: the rule read on the previous interval's mediator,
                    // before this interval's draw. Exact for a rule whose decision is carried: the
                    // exposure of interval i is rule(b_{i-1}), the first interval's the baseline.
                    1.0 - reference_dynamic_rule_lagged(b0, &rule, &transition, &hazard)
                } else {
                    1.0 - reference_dynamic_rule_survival(
                        b0,
                        INTERVALS,
                        60,
                        &[threshold],
                        &rule,
                        &transition,
                        &hazard,
                    )
                }
            })
            .sum::<f64>()
            / baselines.len() as f64
    };
    let truth = exact(false);
    assert!(
        (estimate - truth).abs() < 4.0 * se,
        "{estimate} vs {truth} (se {se})"
    );
    let before_draw = exact(true);
    assert!(
        (before_draw - truth).abs() > 10.0 * se,
        "a rule read before the draw must be detectable: {before_draw} vs {truth} (se {se})"
    );
    // The assigned exposure is what the rule set: every value is 0 or the baseline level.
    for p in &paths {
        for interval in &p.assigned_exposure[0] {
            assert!(interval.iter().all(|e| *e == 0.0 || *e == 2.0));
        }
        assert!(p.fired[0].iter().sum::<usize>() > 0);
    }
}

/// The exact survival with the rule read on the previous interval's mediator (nested piecewise
/// quadrature, three intervals): `e_1 = 2`, `e_i = rule(b_{i-1})`.
fn reference_dynamic_rule_lagged(
    b0: f64,
    rule: &dyn Fn(usize, f64) -> f64,
    transition: &dyn Fn(usize, f64, f64) -> (f64, f64),
    hazard: &dyn Fn(usize, f64, f64) -> f64,
) -> f64 {
    let breakpoints = [0.9];
    let e1 = 2.0;
    let stay1 = 1.0 - hazard(1, b0, e1);
    let (m2, s2) = transition(2, b0, e1);
    stay1
        * piecewise_normal_expectation(m2, s2, &breakpoints, 60, &|b2| {
            let e2 = rule(1, b0);
            let stay2 = 1.0 - hazard(2, b2, e2);
            let (m3, s3) = transition(3, b2, e2);
            stay2
                * piecewise_normal_expectation(m3, s3, &breakpoints, 60, &|b3| {
                    1.0 - hazard(3, b3, rule(2, b2))
                })
        })
}

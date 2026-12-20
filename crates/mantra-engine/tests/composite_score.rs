//! Issue #422: the law of a composite item score, held to an independent hand-enumeration oracle
//! (`mantra-reference`'s `composite_score.rs`: recursion over the declared ids, brute enumeration,
//! closed-form item masses).
//!
//! Each check fails under the plausible wrong implementation it names: a plug-in `g(E[s])` for
//! `E[g(s)]`, an indicator of the expected score for a tail probability, items convolved as if
//! independent after marginalizing a shared latent, a baseline drawn independently of its
//! follow-up, a linear predictor in place of an item's mean, or undeclared mass scored as zero.

use mantra_engine::composite_score::{
    item_law, law_derivative, mean_gradient, score_law, tail_gradient, ItemLaw, ScoreBudget,
    ScoreLaw, ScoreMethod,
};
use mantra_engine::rng::KeyedRng;
use mantra_model::metric_contract::Comparison;
use mantra_model::score_definition::{
    CompiledScore, ItemState, ItemValue, ProvenSupport, ScoreDefinition, ScoreValue,
};
use mantra_model::{load_model_package, ExecutableModelPlan, ResidualError};
use mantra_reference::composite_score::{
    bernoulli_logit, ordered_logistic_masses, reference_difference, reference_item_scores,
    reference_mixture, reference_score_law, three_parameter_logistic, ReferenceItem,
};
use serde_json::{json, Value};

fn plan(example: &str) -> ExecutableModelPlan {
    let path = format!(
        "{}/../../examples/models/{example}/model.json",
        env!("CARGO_MANIFEST_DIR")
    );
    load_model_package(&std::fs::read(path).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn definition(items: Value, nodes: Value, output: &str, support: Value) -> ScoreDefinition {
    serde_json::from_value(json!({
        "schema_version": "mantra.score-definition/v1alpha1",
        "id": "ADAS_REDUCED",
        "unit": "points",
        "orientation": "higher_is_worse",
        "items": items,
        "nodes": nodes,
        "output": output,
        "support": support,
    }))
    .unwrap()
}

fn residual<'a>(plan: &'a ExecutableModelPlan, endpoint: &str) -> &'a ResidualError {
    let index = plan
        .endpoints
        .iter()
        .position(|e| e.id.0 == endpoint)
        .unwrap();
    plan.endpoint_residual(index)
}

fn parameter(plan: &ExecutableModelPlan, endpoint: &str, id: &str) -> f64 {
    let ResidualError::Custom(custom) = residual(plan, endpoint) else {
        panic!("{endpoint} is a library law");
    };
    let k = custom.parameter_ids.iter().position(|p| p.0 == id).unwrap();
    custom.parameter_values[k]
}

/// The ordered item's cutpoints from its `c1, d2, d3` parameters.
fn cutpoints(plan: &ExecutableModelPlan, endpoint: &str) -> Vec<f64> {
    let c1 = parameter(plan, endpoint, &format!("C1_{endpoint}"));
    let d2 = parameter(plan, endpoint, &format!("D2_{endpoint}"));
    let d3 = parameter(plan, endpoint, &format!("D3_{endpoint}"));
    vec![c1, c1 + d2, c1 + d2 + d3]
}

/// The engine's item laws at `predictions`, item order.
fn engine_items(
    plan: &ExecutableModelPlan,
    score: &CompiledScore,
    predictions: &[f64],
) -> Vec<ItemLaw> {
    score
        .items
        .iter()
        .zip(predictions)
        .map(|(item, p)| item_law(item, residual(plan, &item.endpoint), *p).unwrap())
        .collect()
}

/// The oracle's items for the ADAS model: closed-form masses per declared category.
fn oracle_items(
    plan: &ExecutableModelPlan,
    definition: &ScoreDefinition,
    predictions: &[f64],
) -> Vec<ReferenceItem> {
    definition
        .items
        .iter()
        .zip(predictions)
        .map(|(item, &eta)| {
            let endpoint = item.endpoint.0.as_str();
            let masses: Vec<(f64, f64)> = match endpoint {
                "LNG" | "WFD" => ordered_logistic_masses(eta, &cutpoints(plan, endpoint))
                    .into_iter()
                    .enumerate()
                    .map(|(k, p)| ((k + 1) as f64, p))
                    .collect(),
                _ => vec![
                    (0.0, 1.0 - bernoulli_logit(eta)),
                    (1.0, bernoulli_logit(eta)),
                ],
            };
            reference_item_scores(&item.map)
                .into_iter()
                .map(|(value, score)| {
                    let p = masses.iter().find(|m| m.0 == value).map_or(0.0, |m| m.1);
                    (value, score, p)
                })
                .collect()
        })
        .collect()
}

fn assert_same_law(engine: &ScoreLaw, oracle: &[(f64, f64)], what: &str) {
    let kept: Vec<&(f64, f64)> = oracle.iter().filter(|a| a.1 > 0.0).collect();
    assert_eq!(engine.values.len(), kept.len(), "{what}: support sizes");
    for ((v, p), (w, q)) in engine.values.iter().zip(&engine.probs).zip(kept) {
        assert!((v - w).abs() < 1e-12, "{what}: value {v} against {w}");
        assert!(
            (p - q).abs() < 1e-13,
            "{what}: mass at {v}: {p} against {q}"
        );
    }
}

fn items() -> Value {
    json!([
        {"id": "ori", "endpoint": "ORI", "map": {"kind": "identity", "values": [0, 1]}},
        {"id": "nam", "endpoint": "NAM", "map": {"kind": "reverse", "values": [0, 1]}},
        {"id": "cmd", "endpoint": "CMD", "map": {"kind": "table",
            "scores": [{"value": 0, "score": 0}, {"value": 1, "score": 2.5}]}},
        {"id": "lng", "endpoint": "LNG", "map": {"kind": "identity", "values": [1, 2, 3, 4]}},
        {"id": "wfd", "endpoint": "WFD", "map": {"kind": "table", "scores": [
            {"value": 1, "score": 0}, {"value": 2, "score": 0.5},
            {"value": 3, "score": 1}, {"value": 4, "score": 1.5}]}}
    ])
}

/// Two subscales sharing `nam`, a half-weighted one, a non-unit and a fractional item.
fn affine_definition() -> ScoreDefinition {
    definition(
        items(),
        json!([
            {"id": "total", "op": {"kind": "sum", "terms": [
                {"of": "memory"}, {"of": "language", "weight": 0.5}, {"of": "cmd"}, {"of": "wfd"}]}},
            {"id": "memory", "op": {"kind": "sum", "terms": [{"of": "ori"}, {"of": "nam"}]}},
            {"id": "language", "op": {"kind": "sum", "terms": [{"of": "nam"}, {"of": "lng"}]}}
        ]),
        "total",
        json!({"kind": "lattice", "lower": 0, "upper": 9, "step": 0.5}),
    )
}

/// A product of items and a branch on an item: `E[g] != g(E)` by construction.
fn nonlinear_definition() -> ScoreDefinition {
    definition(
        items(),
        json!([
            {"id": "interaction", "op": {"kind": "product", "factors": ["ori", "lng"]}},
            {"id": "memory", "op": {"kind": "sum", "terms": [{"of": "ori"}, {"of": "nam"}]}},
            {"id": "zero", "op": {"kind": "constant", "value": 0}},
            {"id": "gated", "op": {"kind": "piecewise",
                "condition": {"of": "lng", "comparison": "greater_than_or_equal", "threshold": 3},
                "then": "memory", "otherwise": "zero"}},
            {"id": "total", "op": {"kind": "sum", "offset": 1, "terms": [
                {"of": "interaction"}, {"of": "gated"}, {"of": "cmd"}, {"of": "wfd"}]}}
        ]),
        "total",
        json!({"kind": "lattice", "lower": 0, "upper": 12, "step": 0.5}),
    )
}

const PREDICTIONS: [f64; 5] = [0.3, -0.8, 1.1, 0.7, -0.2];

#[test]
fn an_affine_score_is_the_convolution_of_its_items_and_matches_hand_enumeration() {
    let plan = plan("irt-adas-cog-reduced");
    let definition = affine_definition();
    let score = definition.compile(&plan).unwrap();
    let affine = score
        .affine
        .as_ref()
        .expect("a weighted sum of subscales is affine");
    // nam is read by both subscales: 1 + 0.5.
    assert_eq!(affine.coefficients, vec![1.0, 1.5, 1.0, 0.5, 1.0]);
    let items = engine_items(&plan, &score, &PREDICTIONS);
    let (law, method) = score_law(&score, &items, ScoreBudget::default(), None).unwrap();
    assert_eq!(method, ScoreMethod::AffineConvolution);
    let oracle = reference_score_law(&definition, &oracle_items(&plan, &definition, &PREDICTIONS));
    assert_same_law(&law, &oracle, "affine");
    assert!((law.total() - 1.0).abs() < 1e-13);
    let ProvenSupport::Exact { values } = &score.support else {
        panic!("an affine support is exact");
    };
    assert!(law
        .values
        .iter()
        .all(|v| values.iter().any(|w| (v - w).abs() < 1e-12)));
    assert_eq!((values[0], *values.last().unwrap()), (0.5, 8.5));
    // The mean is the sum of the scored items' means, never of their predictors.
    let by_items: f64 = score
        .items
        .iter()
        .zip(&items)
        .zip(&affine.coefficients)
        .map(|((item, law), c)| c * law.mean(item))
        .sum();
    assert!((law.mean() - by_items).abs() < 1e-12);
    let predictor_sum: f64 = PREDICTIONS.iter().sum();
    assert!((law.mean() - predictor_sum).abs() > 1.0);
    // Tails at a lattice point count the tie by the comparison's own inclusivity.
    for c in [2.0, 3.5, 4.0, 6.5] {
        let at = oracle
            .iter()
            .filter(|a| (a.0 - c).abs() < 1e-12)
            .map(|a| a.1)
            .sum::<f64>();
        let ge: f64 = oracle
            .iter()
            .filter(|a| a.0 >= c - 1e-12)
            .map(|a| a.1)
            .sum();
        assert!((law.tail(Comparison::GreaterThanOrEqual, c) - ge).abs() < 1e-13);
        assert!((law.tail(Comparison::GreaterThan, c) - (ge - at)).abs() < 1e-13);
    }
    // A lattice quantile is a lattice point.
    for p in [0.05, 0.5, 0.95] {
        let q = law.quantile(p);
        assert!(score.on_declared_support(q), "quantile {q}");
        let below: f64 = oracle.iter().filter(|a| a.0 < q - 1e-12).map(|a| a.1).sum();
        let through: f64 = below
            + oracle
                .iter()
                .filter(|a| (a.0 - q).abs() < 1e-12)
                .map(|a| a.1)
                .sum::<f64>();
        assert!(below < p && through >= p - 1e-12, "quantile {p}: {q}");
    }
}

#[test]
fn a_nonlinear_score_is_enumerated_and_is_not_its_plug_in() {
    let plan = plan("irt-adas-cog-reduced");
    let definition = nonlinear_definition();
    let score = definition.compile(&plan).unwrap();
    assert!(score.affine.is_none());
    let items = engine_items(&plan, &score, &PREDICTIONS);
    let (law, method) = score_law(&score, &items, ScoreBudget::default(), None).unwrap();
    assert_eq!(method, ScoreMethod::JointEnumeration { outcomes: 128 });
    let oracle = reference_score_law(&definition, &oracle_items(&plan, &definition, &PREDICTIONS));
    assert_same_law(&law, &oracle, "nonlinear");
    // The plug-in g(E[s_1], ..., E[s_J]) is a different number.
    let means: Vec<f64> = score
        .items
        .iter()
        .zip(&items)
        .map(|(item, law)| law.mean(item))
        .collect();
    let plug_in = score.value_of_scores(&means);
    assert!(
        (law.mean() - plug_in).abs() > 0.1,
        "E[g] = {} and g(E) = {plug_in}",
        law.mean()
    );
    // And a tail probability is not an indicator of the expected score.
    let c = 4.0;
    let tail = law.tail(Comparison::GreaterThanOrEqual, c);
    let indicator = if law.mean() >= c { 1.0 } else { 0.0 };
    assert!(tail > 0.05 && tail < 0.95 && (tail - indicator).abs() > 0.05);
}

#[test]
fn past_the_enumeration_budget_a_nonlinear_score_is_refused_or_estimated_as_declared() {
    let plan = plan("irt-adas-cog-reduced");
    let score = nonlinear_definition().compile(&plan).unwrap();
    let items = engine_items(&plan, &score, &PREDICTIONS);
    let budget = ScoreBudget {
        enumeration_limit: 100,
        monte_carlo_draws: None,
    };
    let refused = score_law(&score, &items, budget, None)
        .unwrap_err()
        .to_string();
    assert!(refused.contains("128 joint item outcomes") && refused.contains("Monte Carlo"));
    let (exact, _) = score_law(&score, &items, ScoreBudget::default(), None).unwrap();
    let budget = ScoreBudget {
        enumeration_limit: 100,
        monte_carlo_draws: Some(40_000),
    };
    let mut rng = KeyedRng::new(422, None, 0, "s", "composite_score");
    let (estimate, method) = score_law(&score, &items, budget, Some(&mut rng)).unwrap();
    assert_eq!(method, ScoreMethod::MonteCarlo { draws: 40_000 });
    assert!(!method.is_exact());
    let variance: f64 = exact
        .values
        .iter()
        .zip(&exact.probs)
        .map(|(v, p)| p * (v - exact.mean()).powi(2))
        .sum();
    let mcse = (variance / 40_000.0).sqrt();
    assert!((estimate.mean() - exact.mean()).abs() < 4.0 * mcse);
    // The same key draws the same estimate.
    let mut again = KeyedRng::new(422, None, 0, "s", "composite_score");
    assert_eq!(
        score_law(&score, &items, budget, Some(&mut again))
            .unwrap()
            .0,
        estimate
    );
}

/// Central differences of `f` at item `j`'s coordinate `a`, built by moving the prediction
/// (`a = 0`) or a residual parameter of the item's own compiled law.
fn finite_difference(
    plan: &ExecutableModelPlan,
    score: &CompiledScore,
    predictions: &[f64],
    j: usize,
    a: usize,
    f: &dyn Fn(&ScoreLaw) -> f64,
) -> f64 {
    let h = 1e-6;
    let at = |sign: f64| {
        let mut moved = predictions.to_vec();
        let laws: Vec<ItemLaw> = score
            .items
            .iter()
            .enumerate()
            .map(|(i, item)| {
                let mut residual = residual(plan, &item.endpoint).clone();
                if i == j {
                    if a == 0 {
                        moved[i] += sign * h;
                    } else if let ResidualError::Custom(custom) = &mut residual {
                        custom.parameter_values[a - 1] += sign * h;
                    }
                }
                item_law(item, &residual, moved[i]).unwrap()
            })
            .collect();
        f(&score_law(score, &laws, ScoreBudget::default(), None)
            .unwrap()
            .0)
    };
    (at(1.0) - at(-1.0)) / (2.0 * h)
}

#[test]
fn mean_and_tail_derivatives_in_predictions_cutpoints_and_mixture_weights_are_exact() {
    for (example, definition, predictions) in [
        (
            "irt-adas-cog-reduced",
            affine_definition(),
            PREDICTIONS.to_vec(),
        ),
        (
            "irt-adas-cog-reduced",
            nonlinear_definition(),
            PREDICTIONS.to_vec(),
        ),
        (
            "irt-mixed-item-3pl",
            definition(
                json!([
                    {"id": "rec", "endpoint": "REC", "map": {"kind": "identity", "values": [0, 1]}},
                    {"id": "nam", "endpoint": "NAM", "map": {"kind": "reverse", "values": [0, 1]}},
                    {"id": "lng", "endpoint": "LNG", "map": {"kind": "identity", "values": [1, 2, 3, 4]}}
                ]),
                json!([
                    {"id": "both", "op": {"kind": "product", "factors": ["rec", "lng"]}},
                    {"id": "total", "op": {"kind": "sum", "terms": [{"of": "both"}, {"of": "nam"}]}}
                ]),
                "total",
                json!({"kind": "lattice", "lower": 0, "upper": 5, "step": 1}),
            ),
            vec![-0.4, 0.6, 0.2],
        ),
    ] {
        let plan = plan(example);
        let score = definition.compile(&plan).unwrap();
        let items = engine_items(&plan, &score, &predictions);
        let mean = mean_gradient(&score, &items).unwrap();
        let tail = tail_gradient(&score, &items, Comparison::GreaterThanOrEqual, 3.0).unwrap();
        let mut checked = 0;
        for (j, law) in items.iter().enumerate() {
            assert_eq!(law.coordinates.len(), mean[j].len());
            for a in 0..law.coordinates.len() {
                let fd_mean = finite_difference(&plan, &score, &predictions, j, a, &|l| l.mean());
                let fd_tail = finite_difference(&plan, &score, &predictions, j, a, &|l| {
                    l.tail(Comparison::GreaterThanOrEqual, 3.0)
                });
                let what = format!("{example} item {j} coordinate {}", law.coordinates[a]);
                assert!(
                    (mean[j][a] - fd_mean).abs() < 1e-7 * fd_mean.abs().max(1.0),
                    "{what}: d mean {} against {fd_mean}",
                    mean[j][a]
                );
                assert!(
                    (tail[j][a] - fd_tail).abs() < 1e-7,
                    "{what}: d tail {} against {fd_tail}",
                    tail[j][a]
                );
                // The derivative law carries no mass in total: the law stays normalized.
                assert!(law_derivative(&score, &items, j, a).unwrap().total().abs() < 1e-12);
                checked += 1;
            }
        }
        // The cutpoints (C1, D2, D3) and the 3PL guessing weight are among the coordinates.
        assert!(checked >= score.items.len() + 3, "{example}: {checked}");
    }
    // The 3PL item's mass is the oracle's closed form.
    let plan = plan("irt-mixed-item-3pl");
    let lc = parameter(&plan, "REC", "LC_REC");
    let score = definition(
        json!([{"id": "rec", "endpoint": "REC", "map": {"kind": "identity", "values": [0, 1]}}]),
        json!([]),
        "rec",
        json!({"kind": "lattice", "lower": 0, "upper": 1, "step": 1}),
    )
    .compile(&plan)
    .unwrap();
    let law = &engine_items(&plan, &score, &[-0.4])[0];
    assert!((law.probs[1] - three_parameter_logistic(-0.4, lc)).abs() < 1e-14);
}

/// Effect draws at equally weighted normal quantiles: the integral over a shared latent.
fn latent_draws(m: usize) -> Vec<f64> {
    (0..m)
        .map(|k| {
            mantra_engine::diagnostics::refined_standard_normal_quantile(
                (k as f64 + 0.5) / m as f64,
            )
        })
        .collect()
}

#[test]
fn a_shared_latent_makes_items_dependent_and_a_responder_reads_one_joint_law() {
    let plan = plan("irt-adas-cog-reduced");
    let definition = affine_definition();
    let score = definition.compile(&plan).unwrap();
    // Every item's predictor moves with one disability effect z; follow-up is lower by 0.8.
    let base = [0.3, -0.8, 1.1, 0.7, -0.2];
    let at =
        |z: f64, shift: f64| -> Vec<f64> { base.iter().map(|b| b + 1.4 * z - shift).collect() };
    let draws = latent_draws(64);
    let conditional = |shift: f64| -> Vec<ScoreLaw> {
        draws
            .iter()
            .map(|&z| {
                score_law(
                    &score,
                    &engine_items(&plan, &score, &at(z, shift)),
                    ScoreBudget::default(),
                    None,
                )
                .unwrap()
                .0
            })
            .collect()
    };
    let (baseline, follow_up) = (conditional(0.0), conditional(0.8));
    let integrated = ScoreLaw::mixture(&baseline);
    let oracle: Vec<Vec<(f64, f64)>> = draws
        .iter()
        .map(|&z| reference_score_law(&definition, &oracle_items(&plan, &definition, &at(z, 0.0))))
        .collect();
    assert_same_law(
        &integrated,
        &reference_mixture(&oracle),
        "integrated over the latent",
    );
    // Convolving the population-marginal item laws as if independent is a different law: its
    // variance misses the covariance the shared effect induces.
    let marginal_items: Vec<ItemLaw> = (0..score.items.len())
        .map(|j| {
            let k = score.items[j].categories.len();
            let mut probs = vec![0.0; k];
            for &z in &draws {
                let law = &engine_items(&plan, &score, &at(z, 0.0))[j];
                for (p, q) in probs.iter_mut().zip(&law.probs) {
                    *p += q / draws.len() as f64;
                }
            }
            ItemLaw::from_probs(probs)
        })
        .collect();
    let independent = score_law(&score, &marginal_items, ScoreBudget::default(), None)
        .unwrap()
        .0;
    let variance = |law: &ScoreLaw| {
        law.values
            .iter()
            .zip(&law.probs)
            .map(|(v, p)| p * (v - law.mean()).powi(2))
            .sum::<f64>()
    };
    assert!((integrated.mean() - independent.mean()).abs() < 1e-12);
    assert!(
        variance(&integrated) > 1.1 * variance(&independent),
        "{} against {}",
        variance(&integrated),
        variance(&independent)
    );
    // P(T(1) - T(0) <= -2) under the joint law: at each effect draw the two visits are independent
    // given it, then integrated. A baseline drawn independently of its follow-up is another law.
    let joint = ScoreLaw::mixture(
        &follow_up
            .iter()
            .zip(&baseline)
            .map(|(f, b)| f.minus(b))
            .collect::<Vec<_>>(),
    );
    let oracle_joint = reference_mixture(
        &draws
            .iter()
            .map(|&z| {
                reference_difference(
                    &reference_score_law(
                        &definition,
                        &oracle_items(&plan, &definition, &at(z, 0.8)),
                    ),
                    &reference_score_law(
                        &definition,
                        &oracle_items(&plan, &definition, &at(z, 0.0)),
                    ),
                )
            })
            .collect::<Vec<_>>(),
    );
    assert_same_law(&joint, &oracle_joint, "responder difference");
    let unpaired = ScoreLaw::mixture(&follow_up).minus(&integrated);
    let responder = joint.tail(Comparison::LessThanOrEqual, -2.0);
    let wrong = unpaired.tail(Comparison::LessThanOrEqual, -2.0);
    assert!(
        responder > 0.05 && (responder - wrong).abs() > 0.02,
        "{responder} against {wrong}"
    );
    // And thresholding the expected change is not a responder probability.
    let expected_change = joint.mean();
    assert!(expected_change > -2.0 && responder > 0.05);
}

#[test]
fn an_item_law_with_undeclared_categories_or_no_mass_function_is_refused_by_name() {
    let plan = plan("irt-adas-cog-reduced");
    let short = definition(
        json!([{"id": "lng", "endpoint": "LNG", "map": {"kind": "identity", "values": [1, 2, 3]}}]),
        json!([]),
        "lng",
        json!({"kind": "lattice", "lower": 1, "upper": 3, "step": 1}),
    )
    .compile(&plan)
    .unwrap();
    let error = item_law(&short.items[0], residual(&plan, "LNG"), 0.7)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("puts mass on 4") && error.contains("does not declare"),
        "{error}"
    );
    let continuous = load_model_package(include_bytes!(
        "../../../fixtures/one_compartment_oral.model.json"
    ))
    .unwrap()
    .package
    .compile()
    .unwrap();
    let id = continuous.endpoints[0].id.0.clone();
    let score = definition(
        json!([{"id": "c", "endpoint": id, "map": {"kind": "identity", "values": [0, 1]}}]),
        json!([]),
        "c",
        json!({"kind": "bounded", "lower": 0, "upper": 1}),
    )
    .compile(&continuous)
    .unwrap();
    let error = item_law(&score.items[0], continuous.endpoint_residual(0), 1.0)
        .unwrap_err()
        .to_string();
    assert!(error.contains("its law is continuous"), "{error}");
}

#[test]
fn compilation_refuses_what_a_definition_cannot_mean() {
    let plan = plan("irt-adas-cog-reduced");
    let refused = |items: Value, nodes: Value, output: &str, support: Value, incomplete: Value| {
        let mut document = serde_json::to_value(definition(items, nodes, output, support)).unwrap();
        document["incomplete"] = incomplete;
        serde_json::from_value::<ScoreDefinition>(document)
            .unwrap()
            .compile(&plan)
            .unwrap_err()
    };
    let lattice = json!({"kind": "lattice", "lower": 0, "upper": 20, "step": 0.5});
    let none = json!({"kind": "non_evaluable"});
    let sum = |a: &str, b: &str| json!({"kind": "sum", "terms": [{"of": a}, {"of": b}]});
    for (items, nodes, output, support, incomplete, phrase) in [
        (
            items(),
            json!([{"id": "a", "op": sum("b", "ori")}, {"id": "b", "op": sum("a", "nam")}]),
            "a",
            lattice.clone(),
            none.clone(),
            "read each other in a cycle",
        ),
        (
            items(),
            json!([{"id": "a", "op": sum("ori", "nope")}]),
            "a",
            lattice.clone(),
            none.clone(),
            "reads `nope`, which is neither an item nor a node",
        ),
        (
            items(),
            json!([{"id": "ori", "op": sum("nam", "cmd")}]),
            "ori",
            lattice.clone(),
            none.clone(),
            "`ori` is declared twice",
        ),
        (
            json!([{"id": "x", "endpoint": "NOPE", "map": {"kind": "identity", "values": [0, 1]}}]),
            json!([]),
            "x",
            lattice.clone(),
            none.clone(),
            "which the model does not declare",
        ),
        (
            items(),
            json!([{"id": "t", "op": sum("ori", "lng")}]),
            "t",
            json!({"kind": "lattice", "lower": 0, "upper": 3, "step": 1}),
            none.clone(),
            "the score can take 4, which its declared support",
        ),
        (
            items(),
            json!([{"id": "t", "op": sum("wfd", "lng")}]),
            "t",
            json!({"kind": "lattice", "lower": 0, "upper": 10, "step": 1}),
            none.clone(),
            "which its declared support (0 to 10 in steps of 1) does not contain",
        ),
        (
            items(),
            json!([{"id": "t", "op": {"kind": "product", "factors": ["ori", "lng"]}}]),
            "t",
            lattice.clone(),
            json!({"kind": "prorate", "minimum_answered": 1}),
            "proration is defined for an affine score",
        ),
        (
            json!([{"id": "a", "endpoint": "ORI", "map": {"kind": "identity", "values": [0, 0]}}]),
            json!([]),
            "a",
            lattice.clone(),
            none.clone(),
            "category 0 is declared twice",
        ),
    ] {
        let error = refused(items, nodes, output, support, incomplete);
        assert!(error.contains(phrase), "expected `{phrase}` in: {error}");
    }
}

#[test]
fn an_assessment_keeps_every_item_state_and_prorates_only_as_declared() {
    let plan = plan("irt-adas-cog-reduced");
    let score = affine_definition().compile(&plan).unwrap();
    let full = [1.0, 0.0, 1.0, 3.0, 2.0].map(ItemValue::Value);
    // memory = 1 + 1, language = 1 + 3, cmd 2.5, wfd 0.5: 2 + 2 + 2.5 + 0.5.
    assert_eq!(score.evaluate(&full).unwrap(), ScoreValue::Complete(7.0));
    let mut partial = full;
    partial[2] = ItemValue::Missing(ItemState::Censored);
    partial[4] = ItemValue::Missing(ItemState::Absent);
    assert_eq!(
        score.evaluate(&partial).unwrap(),
        ScoreValue::NonEvaluable(vec![
            ("cmd".into(), ItemState::Censored),
            ("wfd".into(), ItemState::Absent)
        ])
    );
    let error = score
        .evaluate(&[1.0, 0.0, 0.5, 3.0, 2.0].map(ItemValue::Value))
        .unwrap_err();
    assert!(error.contains("has the value 0.5, which is not one of its declared categories"));
    let mut document = serde_json::to_value(affine_definition()).unwrap();
    document["incomplete"] = json!({"kind": "prorate", "minimum_answered": 4});
    let prorating = serde_json::from_value::<ScoreDefinition>(document)
        .unwrap()
        .compile(&plan)
        .unwrap();
    let mut one_missing = full;
    one_missing[0] = ItemValue::Missing(ItemState::Missing);
    // Answered: nam 1 * 1.5, cmd 2.5, lng 3 * 0.5, wfd 0.5 = 6.0 over weight 4.0 of 5.0.
    assert_eq!(
        prorating.evaluate(&one_missing).unwrap(),
        ScoreValue::Prorated {
            value: 6.0 * 5.0 / 4.0,
            answered: 4
        }
    );
    assert!(matches!(
        prorating.evaluate(&partial).unwrap(),
        ScoreValue::NonEvaluable(_)
    ));
}

#[test]
fn draws_tails_and_quantiles_at_the_edges_of_a_law() {
    // Masses that sum short of one (a truncated law): a uniform past them is the last category.
    let short = ItemLaw::from_probs(vec![0.2, 0.3]);
    assert_eq!(
        [0.1, 0.2, 0.4, 0.5, 0.9, 1.0].map(|u| short.draw(u)),
        [0, 0, 1, 1, 1, 1]
    );
    let law = ScoreLaw {
        values: vec![0.0, 1.0, 2.0],
        probs: vec![0.2, 0.3, 0.5],
    };
    // A tie at the threshold is excluded by `<` and included by `<=`.
    assert_eq!(law.tail(Comparison::LessThan, 1.0), 0.2);
    assert_eq!(law.tail(Comparison::LessThanOrEqual, 1.0), 0.5);
    assert_eq!(law.tail(Comparison::LessThan, 0.0), 0.0);
    assert_eq!(law.quantile(0.2), 0.0);
    assert_eq!(law.quantile(0.5), 1.0);
    // Past the law's total mass the quantile is its largest value; an empty law has none.
    let truncated = ScoreLaw {
        values: vec![1.0, 2.0],
        probs: vec![0.25, 0.25],
    };
    assert_eq!(truncated.quantile(0.9), 2.0);
    let empty = ScoreLaw {
        values: vec![],
        probs: vec![],
    };
    assert!(empty.quantile(0.5).is_nan());
}

#[test]
fn a_law_needs_one_item_law_per_item() {
    let plan = plan("irt-adas-cog-reduced");
    let score = affine_definition().compile(&plan).unwrap();
    let items = engine_items(&plan, &score, &PREDICTIONS);
    let error = score_law(&score, &items[..4], ScoreBudget::default(), None)
        .unwrap_err()
        .to_string();
    assert!(
        error.ends_with("score `ADAS_REDUCED` reads 5 items, 4 laws were given"),
        "{error}"
    );
}

#[test]
fn a_declared_category_the_law_cannot_take_has_zero_mass_and_zero_derivative() {
    let plan = plan("irt-adas-cog-reduced");
    let score = definition(
        json!([{"id": "ori", "endpoint": "ORI", "map": {"kind": "identity", "values": [0, 1, 2]}}]),
        json!([]),
        "ori",
        json!({"kind": "lattice", "lower": 0, "upper": 2, "step": 1}),
    )
    .compile(&plan)
    .unwrap();
    let law = item_law(&score.items[0], residual(&plan, "ORI"), 0.3).unwrap();
    let p = bernoulli_logit(0.3);
    assert!((law.probs[0] - (1.0 - p)).abs() < 1e-15);
    assert!((law.probs[1] - p).abs() < 1e-15);
    assert_eq!(law.probs[2], 0.0);
    assert_eq!(law.jacobian[2], vec![0.0; law.coordinates.len()]);
    // d p / d eta = p (1 - p) for the declared value 1, its negative for 0.
    assert!((law.jacobian[1][0] - p * (1.0 - p)).abs() < 1e-14);
    assert!((law.jacobian[0][0] + p * (1.0 - p)).abs() < 1e-14);
}

#[test]
fn a_continuous_library_law_has_no_mass_function_to_score() {
    let mut document: Value = serde_json::from_slice(include_bytes!(
        "../../../fixtures/one_compartment_oral.model.json"
    ))
    .unwrap();
    let science = &mut document["scientific_model"];
    science["endpoints"][0]["likelihood"] = json!({
        "kind": "distribution", "family": "normal",
        "parameters": {"mu": {"prediction": {"link": "identity"}},
                       "sigma": {"residual": {"id": "SIGMA_ADD"}}}
    });
    science["parameters"]
        .as_array_mut()
        .unwrap()
        .retain(|p| p["id"] != "SIGMA_PROP");
    let normal = load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let score = definition(
        json!([{"id": "c", "endpoint": "DV", "map": {"kind": "identity", "values": [0, 1]}}]),
        json!([]),
        "c",
        json!({"kind": "bounded", "lower": 0, "upper": 1}),
    )
    .compile(&normal)
    .unwrap();
    let error = item_law(&score.items[0], normal.endpoint_residual(0), 1.0)
        .unwrap_err()
        .to_string();
    assert!(
        error.ends_with(
            "composite score item `c` (endpoint `DV`): its law has no enumerated mass function \
             (the record is continuous)"
        ),
        "{error}"
    );
}

/// A nonlinear score of `ori * nam` with `n` categories per item, and laws uniform over them
/// with one coordinate each.
fn wide_product(plan: &ExecutableModelPlan, endpoints: &[&str], n: usize) -> CompiledScore {
    let values: Vec<usize> = (0..n).collect();
    let items: Vec<Value> = endpoints
        .iter()
        .map(|e| {
            json!({"id": e.to_lowercase(), "endpoint": e,
                        "map": {"kind": "identity", "values": values}})
        })
        .collect();
    let factors: Vec<String> = endpoints.iter().map(|e| e.to_lowercase()).collect();
    definition(
        json!(items),
        json!([{"id": "product", "op": {"kind": "product", "factors": factors}}]),
        "product",
        json!({"kind": "bounded", "lower": 0, "upper": 1e30}),
    )
    .compile(plan)
    .unwrap()
}

fn uniform_laws(score: &CompiledScore) -> Vec<ItemLaw> {
    score
        .items
        .iter()
        .map(|item| {
            let n = item.categories.len();
            ItemLaw {
                probs: vec![1.0 / n as f64; n],
                jacobian: vec![vec![0.0]; n],
                coordinates: vec!["prediction".into()],
            }
        })
        .collect()
}

#[test]
fn a_count_of_joint_outcomes_past_u64_is_stated_by_its_order_of_magnitude() {
    let plan = plan("irt-adas-cog-reduced");
    // 2000^6 = 6.4e19 joint outcomes, past u64::MAX (1.8e19): log10 = 6 * 3.301 = 19.8.
    let score = wide_product(&plan, &["ORI", "NAM", "CMD", "PRX", "LNG", "WFD"], 2000);
    assert_eq!(score.joint_outcomes(), u64::MAX);
    let error = score_law(&score, &uniform_laws(&score), ScoreBudget::default(), None)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains(
            "score `ADAS_REDUCED` is not affine and has about 10^19.8 joint item outcomes, past \
             the enumeration limit of 1048576"
        ),
        "{error}"
    );
}

#[test]
fn a_law_past_the_enumeration_limit_has_no_derivative() {
    let plan = plan("irt-adas-cog-reduced");
    // 1025^2 = 1050625 joint outcomes, just past the 2^20 limit.
    let score = wide_product(&plan, &["ORI", "NAM"], 1025);
    let error = law_derivative(&score, &uniform_laws(&score), 0, 0)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains(
            "score `ADAS_REDUCED`: the derivative of its law is exact only by enumeration, and \
             its 1050625 joint outcomes are past the limit; a Monte Carlo law has no derivative \
             here"
        ),
        "{error}"
    );
}

#[test]
fn a_record_state_is_an_item_value_and_an_aggregate_record_is_refused() {
    use mantra_engine::composite_score::item_value;
    use mantra_engine::PredictionRecordState as S;
    assert_eq!(
        item_value(S::Observed, Some(2.0), 1).unwrap(),
        ItemValue::Value(2.0)
    );
    // An observed record with no value is a failed draw, never a zero.
    assert_eq!(
        item_value(S::Observed, None, 1).unwrap(),
        ItemValue::Missing(ItemState::Failed)
    );
    assert_eq!(
        item_value(S::Censored, Some(0.0), 1).unwrap(),
        ItemValue::Missing(ItemState::Censored)
    );
    assert_eq!(
        item_value(S::Missing, None, 1).unwrap(),
        ItemValue::Missing(ItemState::Missing)
    );
    assert_eq!(
        item_value(S::Excluded, Some(1.0), 1).unwrap(),
        ItemValue::Missing(ItemState::Excluded)
    );
    assert_eq!(
        item_value(S::Aggregate, Some(1.0), 17)
            .unwrap_err()
            .to_string(),
        mantra_types::MantraError::Unsupported(
            "source row 17 is an aggregate record: a score item is one subject's category".into()
        )
        .to_string()
    );
}

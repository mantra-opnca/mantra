//! Proven scale separation (issue #306, stage 6): whether a fixed parameter is a pure output
//! scale of one endpoint, decided by structural inspection of the authored model and never by
//! evaluating it.
//!
//! A positive fixed parameter `P` is a pure scale of endpoint `e` when
//!
//! - exactly one individual parameter `I` reads `P`, and its expression is `fixed(P)` itself (no
//!   random effect, no covariate, no transform, no `bounded_variability`);
//! - `I` is read nowhere but in the output port endpoint `e` observes, and only one endpoint
//!   observes that port;
//! - that port's expression is `N / I`, or a product with `I` as exactly one factor, where `N` (the
//!   other factors) does not read `I`;
//! - `P` and `I` appear in no component field, derivative, dosing value, initial state, other
//!   output or likelihood expression;
//! - the endpoint's likelihood is `additive_normal`, `proportional_normal` or `log_normal`.
//!
//! Then `prediction_e = s(P) N(...)` with `s = 1/P` (divisor) or `s = P` (factor), `N` free of `P`
//! at every random effect, and at `eta = 0` the pooled likelihood of the endpoint's observed
//! records has a closed-form maximizer in `s` (see `profile_scale`). The rule is purely
//! structural: `P * x / P` is refused although its value is free of `P`.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{ObservationLikelihood, ParameterDomain, PredictionSource, ScientificModel};

/// How a proven scale enters its endpoint's prediction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ScaleForm {
    /// `prediction = N / P`.
    Divisor,
    /// `prediction = P * N`.
    Factor,
}

/// The closed-form profile a proven scale admits at `eta = 0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ScaleProfile {
    /// Additive normal: one-dimensional linear least squares.
    LeastSquares,
    /// Proportional normal: the positive root of a quadratic in the scale.
    Proportional,
    /// Log-normal: a shift of the log mean.
    LogShift,
}

/// A proven separation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ScaleSeparation {
    pub parameter: String,
    pub individual: String,
    pub endpoint: String,
    pub output: String,
    pub form: ScaleForm,
    pub profile: ScaleProfile,
}

/// Why a parameter is not a proven pure scale.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum NotSeparableReason {
    NoSuchParameter,
    NotPositive,
    /// Not exactly one individual parameter reads it, or the one that does is not `fixed(P)`.
    NotAPlainIndividual {
        readers: Vec<String>,
    },
    /// The individual parameter (or `P`) is read somewhere other than one endpoint's output.
    ReadElsewhere {
        places: Vec<String>,
    },
    /// The endpoint's output is not `N / I` or a product with `I` as one factor.
    NotAScaledOutput {
        output: String,
    },
    /// The endpoint's likelihood admits no closed-form profile.
    Likelihood {
        endpoint: String,
    },
}

/// Every JSON path under `value` at which the string `needle` appears.
fn occurrences(value: &Value, needle: &str, path: &mut Vec<String>, found: &mut Vec<String>) {
    match value {
        Value::String(text) if text == needle => found.push(path.join(".")),
        Value::Array(items) => {
            for (index, item) in items.iter().enumerate() {
                path.push(index.to_string());
                occurrences(item, needle, path, found);
                path.pop();
            }
        }
        Value::Object(map) => {
            for (key, item) in map {
                path.push(key.clone());
                occurrences(item, needle, path, found);
                path.pop();
            }
        }
        _ => {}
    }
}

fn is_individual(expression: &Value, id: &str) -> bool {
    expression.get("op").and_then(Value::as_str) == Some("individual")
        && expression.get("id").and_then(Value::as_str) == Some(id)
}

fn reads(expression: &Value, id: &str) -> bool {
    let mut found = Vec::new();
    occurrences(expression, id, &mut Vec::new(), &mut found);
    !found.is_empty()
}

/// The form of `expression` as a scale by the individual parameter `id`, if it is `N / I` or a
/// product with `I` as exactly one factor and the rest free of `I`.
fn scaled_by(expression: &Value, id: &str) -> Option<ScaleForm> {
    match expression.get("op").and_then(Value::as_str)? {
        "divide" => {
            let denominator = expression.get("denominator")?;
            let numerator = expression.get("numerator")?;
            (is_individual(denominator, id) && !reads(numerator, id)).then_some(ScaleForm::Divisor)
        }
        "multiply" => {
            let args = expression.get("args")?.as_array()?;
            let scale: Vec<&Value> = args.iter().filter(|a| is_individual(a, id)).collect();
            let rest_free = args
                .iter()
                .filter(|a| !is_individual(a, id))
                .all(|a| !reads(a, id));
            (scale.len() == 1 && rest_free).then_some(ScaleForm::Factor)
        }
        _ => None,
    }
}

/// Whether the fixed parameter `parameter` is a proven pure output scale of one endpoint.
pub fn prove_scale_separation(
    model: &ScientificModel,
    parameter: &str,
) -> std::result::Result<ScaleSeparation, NotSeparableReason> {
    let Some(declared) = model.parameters.iter().find(|p| p.id.0 == parameter) else {
        return Err(NotSeparableReason::NoSuchParameter);
    };
    if declared.domain != ParameterDomain::Positive {
        return Err(NotSeparableReason::NotPositive);
    }
    let json = serde_json::to_value(model).expect("a model serializes");
    let individuals = json
        .get("individual_parameters")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let readers: Vec<&Value> = individuals
        .iter()
        .filter(|i| i.get("expression").is_some_and(|e| reads(e, parameter)))
        .collect();
    let plain = |i: &Value| {
        let expression = i.get("expression");
        expression.and_then(|e| e.get("op")).and_then(Value::as_str) == Some("fixed")
            && expression.and_then(|e| e.get("id")).and_then(Value::as_str) == Some(parameter)
    };
    let reader_ids: Vec<String> = readers
        .iter()
        .filter_map(|i| i.get("id").and_then(Value::as_str).map(String::from))
        .collect();
    if readers.len() != 1 || !plain(readers[0]) {
        return Err(NotSeparableReason::NotAPlainIndividual {
            readers: reader_ids,
        });
    }
    let individual = reader_ids[0].clone();
    // The endpoints whose output reads the individual parameter.
    let outputs = json
        .pointer("/interface/outputs")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let reading: Vec<(usize, &Value)> = outputs
        .iter()
        .enumerate()
        .filter(|(_, o)| o.get("expression").is_some_and(|e| reads(e, &individual)))
        .collect();
    let mut elsewhere = Vec::new();
    for (needle, allowed) in [
        (
            parameter,
            vec![
                "parameters".to_string(),
                "individual_parameters".to_string(),
            ],
        ),
        (
            individual.as_str(),
            vec!["individual_parameters".to_string()],
        ),
    ] {
        let mut found = Vec::new();
        occurrences(&json, needle, &mut Vec::new(), &mut found);
        for place in found {
            let head: Vec<&str> = place.split('.').collect();
            let in_definition = allowed
                .iter()
                .any(|root| head.first() == Some(&root.as_str()))
                && (head.last() == Some(&"id") || head.ends_with(&["expression", "id"]));
            let in_scaled_output = needle == individual
                && reading.len() == 1
                && place.starts_with(&format!("interface.outputs.{}.expression", reading[0].0));
            if !(in_definition || in_scaled_output) {
                elsewhere.push(place);
            }
        }
    }
    if !elsewhere.is_empty() || reading.len() != 1 {
        return Err(NotSeparableReason::ReadElsewhere { places: elsewhere });
    }
    let (_, output) = reading[0];
    let output_id = output
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let Some(form) = output
        .get("expression")
        .and_then(|e| scaled_by(e, &individual))
    else {
        return Err(NotSeparableReason::NotAScaledOutput { output: output_id });
    };
    let observing: Vec<_> = model
        .endpoints
        .iter()
        .filter(|e| matches!(&e.prediction, PredictionSource::Output { id } if id.0 == output_id))
        .collect();
    if observing.len() != 1 {
        return Err(NotSeparableReason::ReadElsewhere {
            places: observing
                .iter()
                .map(|e| format!("endpoint {}", e.id.0))
                .collect(),
        });
    }
    let endpoint = observing[0];
    let profile = match &endpoint.likelihood {
        ObservationLikelihood::AdditiveNormal { .. } => ScaleProfile::LeastSquares,
        ObservationLikelihood::ProportionalNormal { .. } => ScaleProfile::Proportional,
        ObservationLikelihood::LogNormal { .. } => ScaleProfile::LogShift,
        _ => {
            return Err(NotSeparableReason::Likelihood {
                endpoint: endpoint.id.0.clone(),
            })
        }
    };
    Ok(ScaleSeparation {
        parameter: parameter.into(),
        individual,
        endpoint: endpoint.id.0.clone(),
        output: output_id,
        form,
        profile,
    })
}

/// The factor `lambda` the scale should be multiplied by to maximize the pooled `eta = 0`
/// likelihood of the endpoint's observed records, given their observations `y` and current
/// predictions `p` (both positive where the profile needs it) and, for the proportional profile,
/// the current proportional SD `sigma`: the new prediction is `lambda p`.
///
/// - least squares: `lambda = sum y p / sum p^2`;
/// - log shift: `ln lambda = mean(ln y - ln p)`;
/// - proportional: with `a = y / p`, the positive root of `n sigma^2 lambda^2 + lambda sum a -
///   sum a^2 = 0` (the stationary point of `n ln lambda + sum (a / lambda - 1)^2 / (2 sigma^2)`).
///
/// `None` with no usable record.
pub fn profile_scale(
    profile: ScaleProfile,
    observations: &[f64],
    predictions: &[f64],
    sigma: f64,
) -> Option<f64> {
    let pairs: Vec<(f64, f64)> = observations
        .iter()
        .zip(predictions)
        .map(|(y, p)| (*y, *p))
        .filter(|(y, p)| y.is_finite() && p.is_finite())
        .collect();
    let lambda = match profile {
        ScaleProfile::LeastSquares => {
            let cross: f64 = pairs.iter().map(|(y, p)| y * p).sum();
            let square: f64 = pairs.iter().map(|(_, p)| p * p).sum();
            (square > 0.0).then(|| cross / square)?
        }
        ScaleProfile::LogShift => {
            let logs: Vec<f64> = pairs
                .iter()
                .filter(|(y, p)| *y > 0.0 && *p > 0.0)
                .map(|(y, p)| mantra_types::math::ln(*y) - mantra_types::math::ln(*p))
                .collect();
            if logs.is_empty() {
                return None;
            }
            mantra_types::math::exp(logs.iter().sum::<f64>() / logs.len() as f64)
        }
        ScaleProfile::Proportional => {
            let ratios: Vec<f64> = pairs
                .iter()
                .filter(|(_, p)| *p != 0.0)
                .map(|(y, p)| y / p)
                .collect();
            let n = ratios.len() as f64;
            if n == 0.0 || !(sigma.is_finite() && sigma > 0.0) {
                return None;
            }
            let (s1, s2): (f64, f64) = (ratios.iter().sum(), ratios.iter().map(|a| a * a).sum());
            let a = n * sigma * sigma;
            (-s1 + (s1 * s1 + 4.0 * a * s2).sqrt()) / (2.0 * a)
        }
    };
    (lambda.is_finite() && lambda > 0.0).then_some(lambda)
}

/// The owner's prototype's `vadj` factor: the median ratio of observation to prediction over the
/// records where the ratio is finite (the mean of the middle two for an even count), so the new
/// prediction is `lambda p`. `None` with no finite ratio.
pub fn median_ratio(observations: &[f64], predictions: &[f64]) -> Option<f64> {
    let mut ratios: Vec<f64> = observations
        .iter()
        .zip(predictions)
        .map(|(y, p)| y / p)
        .filter(|r| r.is_finite())
        .collect();
    if ratios.is_empty() {
        return None;
    }
    ratios.sort_by(f64::total_cmp);
    let n = ratios.len();
    let median = if n % 2 == 1 {
        ratios[n / 2]
    } else {
        0.5 * (ratios[n / 2 - 1] + ratios[n / 2])
    };
    (median.is_finite() && median > 0.0).then_some(median)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::load_model_package;

    /// A one-compartment `generic_ode` in `(K, V)` whose concentration output is `A / V_i`, with
    /// `V_i = fixed(V)`: `V` is a pure scale of `DV`.
    fn model(edit: impl FnOnce(&mut Value)) -> ScientificModel {
        let mut package = serde_json::json!({
          "schema_version": "mantra.model-package/v1alpha5",
          "scientific_model": {
            "id": "one_compartment_k_v",
            "parameters": [
              {"id": "K", "value": 0.2, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
              {"id": "V", "value": 20.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
              {"id": "PROP", "value": 0.1, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_K"], "covariance": [[0.09]]}],
            "individual_parameters": [
              {"id": "K_i", "unit": {"symbol": "1/h"}, "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "K"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_K"}}]}},
              {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
            ],
            "components": [{"kind": "generic_ode", "id": "PK", "compartments": ["A"],
                            "derivatives": [{"op": "negate", "arg": {"op": "multiply", "args": [{"op": "individual", "id": "K_i"}, {"op": "state", "id": "A"}]}}],
                            "dosing": {"mode": "direct", "dose_compartment": "A"}}],
            "interface": {"inputs": [], "outputs": [{"id": "CONC", "expression": {"op": "divide", "numerator": {"op": "state", "id": "A"}, "denominator": {"op": "individual", "id": "V_i"}}}]},
            "endpoints": [{"id": "DV", "component": "PK", "prediction": {"output": {"id": "CONC"}}, "likelihood": {"kind": "proportional_normal", "sigma_prop": "PROP"}}]
          },
          "data_bindings": [], "capability_requirements": ["pk.generic_ode"], "extensions": {}
        });
        edit(&mut package["scientific_model"]);
        load_model_package(&serde_json::to_vec(&package).unwrap())
            .unwrap()
            .package
            .scientific_model
    }

    #[test]
    fn a_volume_read_only_by_one_endpoints_output_is_a_proven_divisor() {
        let separation = prove_scale_separation(&model(|_| {}), "V").unwrap();
        assert_eq!(separation.form, ScaleForm::Divisor);
        assert_eq!(separation.profile, ScaleProfile::Proportional);
        assert_eq!(separation.endpoint, "DV");
    }

    /// The plausible wrong provers: one that accepts a scale the dynamics read, one with a random
    /// effect, one read by a second place, one through a non-scaled output, a rate.
    #[test]
    fn a_scale_read_anywhere_else_or_carrying_a_random_effect_is_refused() {
        let in_dynamics = model(|m| {
            m["components"][0]["derivatives"][0] = serde_json::json!({"op": "negate", "arg": {"op": "divide",
                "numerator": {"op": "multiply", "args": [{"op": "fixed", "id": "K"}, {"op": "state", "id": "A"}]},
                "denominator": {"op": "individual", "id": "V_i"}}});
        });
        assert!(matches!(
            prove_scale_separation(&in_dynamics, "V"),
            Err(NotSeparableReason::ReadElsewhere { .. })
        ));
        let with_eta = model(|m| {
            m["random_effects"][0] = serde_json::json!({"id": "IIV", "effects": ["ETA_K", "ETA_V"], "covariance": [[0.09, 0.0], [0.0, 0.09]]});
            m["individual_parameters"][1]["expression"] = serde_json::json!({"op": "multiply", "args": [{"op": "fixed", "id": "V"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_V"}}]});
        });
        assert!(matches!(
            prove_scale_separation(&with_eta, "V"),
            Err(NotSeparableReason::NotAPlainIndividual { .. })
        ));
        let not_scaled = model(|m| {
            m["interface"]["outputs"][0]["expression"] = serde_json::json!({"op": "subtract",
                "left": {"op": "state", "id": "A"}, "right": {"op": "individual", "id": "V_i"}});
        });
        assert!(matches!(
            prove_scale_separation(&not_scaled, "V"),
            Err(NotSeparableReason::NotAScaledOutput { .. })
        ));
        // `K` is read by the dynamics through `K_i`, which is not `fixed(K)`.
        assert!(matches!(
            prove_scale_separation(&model(|_| {}), "K"),
            Err(NotSeparableReason::NotAPlainIndividual { .. })
        ));
        let additive = model(|m| {
            m["parameters"].as_array_mut().unwrap().push(serde_json::json!(
                {"id": "POW", "value": 0.5, "unit": {"symbol": "1"}, "domain": "real", "role": "residual"}));
            m["endpoints"][0]["likelihood"] =
                serde_json::json!({"kind": "power_normal", "sigma_prop": "PROP", "power": "POW"});
        });
        assert!(matches!(
            prove_scale_separation(&additive, "V"),
            Err(NotSeparableReason::Likelihood { .. })
        ));
    }

    /// An analytical kernel names its volume by id; the prover refuses it (its elimination reads
    /// the volume as `CL / V`).
    #[test]
    fn an_analytical_kernel_volume_is_never_a_proven_scale() {
        let package = load_model_package(include_bytes!(
            "../../../validation/basic/fixtures/simple_initial.model.json"
        ))
        .unwrap()
        .package;
        assert!(prove_scale_separation(&package.scientific_model, "V").is_err());
    }

    #[test]
    fn the_median_ratio_is_the_middle_ratio_and_skips_infinite_ones() {
        assert_eq!(median_ratio(&[2.0, 3.0, 8.0], &[1.0, 1.0, 1.0]), Some(3.0));
        assert_eq!(
            median_ratio(&[2.0, 4.0, 5.0, 9.0], &[1.0, 1.0, 1.0, 0.0]),
            Some(4.0)
        );
        assert_eq!(median_ratio(&[1.0, 3.0], &[1.0, 1.0]), Some(2.0));
        assert_eq!(median_ratio(&[1.0], &[0.0]), None);
    }

    /// Each closed form is the maximizer of its pooled likelihood: checked against a fine grid.
    #[test]
    fn each_profile_is_the_maximizer_of_its_pooled_likelihood() {
        let y = [1.3, 0.9, 2.2, 1.7, 0.4];
        let p = [1.0, 1.1, 1.8, 1.5, 0.5];
        let sigma = 0.3;
        let nll = |profile: ScaleProfile, lambda: f64| -> f64 {
            y.iter()
                .zip(&p)
                .map(|(y, p)| {
                    let mean = lambda * p;
                    match profile {
                        ScaleProfile::LeastSquares => (y - mean).powi(2),
                        ScaleProfile::LogShift => {
                            (mantra_types::math::ln(*y) - mantra_types::math::ln(mean)).powi(2)
                        }
                        ScaleProfile::Proportional => {
                            mantra_types::math::ln(sigma * mean)
                                + (y - mean).powi(2) / (2.0 * (sigma * mean).powi(2))
                        }
                    }
                })
                .sum()
        };
        for profile in [
            ScaleProfile::LeastSquares,
            ScaleProfile::LogShift,
            ScaleProfile::Proportional,
        ] {
            let lambda = profile_scale(profile, &y, &p, sigma).unwrap();
            let best = (1..20_000)
                .map(|k| 0.5 + k as f64 * 1e-4)
                .min_by(|a, b| nll(profile, *a).total_cmp(&nll(profile, *b)))
                .unwrap();
            assert!(
                (lambda - best).abs() < 2e-4,
                "{profile:?}: {lambda} vs {best}"
            );
        }
    }
}

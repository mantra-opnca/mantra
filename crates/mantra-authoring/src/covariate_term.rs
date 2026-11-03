//! `add_covariate_term` (issue #85): a covariate term with its own coefficients, on a declared
//! chart, entering an individual parameter as declared.
//!
//! The functions a term adds are built here as grammar expressions, and evaluated here as numbers
//! ([`term_functions`]) for the consumers that need their values at the data (the covariate
//! screen's tangent attribution, and the tests that hold the two to each other). Every function is
//! zero at the term's reference value, so a term with every coefficient at zero changes no
//! prediction: the parameter is multiplied by `exp(0) = 1` or has `0` added.

use serde_json::{json, Value};

use crate::apply::{add_parameter, combine_individual, replace_capability, Step};
use crate::operations::{CovariateChart, CovariateTerm, EffectEntry, NewParameter};
use mantra_manifolds::{ManifoldFactor, ProductManifold, ProductPoint, ProductPointFactor};
use mantra_types::math;

fn constant(value: f64) -> Value {
    json!({"op": "constant", "value": value})
}

fn subtract(left: Value, right: Value) -> Value {
    json!({"op": "subtract", "left": left, "right": right})
}

fn multiply(args: Vec<Value>) -> Value {
    json!({"op": "multiply", "args": args})
}

fn ln(arg: Value) -> Value {
    json!({"op": "log", "arg": arg})
}

/// The manifold factor of a chart: the covariate's domain as `mantra-manifolds` describes it
/// (`Real`, `LogPositive`, `Bounded`), whose own coordinate maps are the chart's.
pub fn chart_factor(
    chart: &CovariateChart,
) -> (ProductManifold, fn(Vec<f64>) -> ProductPointFactor) {
    match *chart {
        CovariateChart::Identity => (
            ProductManifold::new(vec![ManifoldFactor::Real { dimension: 1 }]),
            ProductPointFactor::Real,
        ),
        CovariateChart::Log => (
            ProductManifold::new(vec![ManifoldFactor::LogPositive { dimension: 1 }]),
            ProductPointFactor::LogPositive,
        ),
        CovariateChart::Logit { lower, upper } => (
            ProductManifold::new(vec![ManifoldFactor::Bounded {
                bounds: vec![(lower, upper)],
            }]),
            ProductPointFactor::Bounded,
        ),
    }
}

/// The chart coordinate of a covariate value, by the chart's manifold factor; `None` outside the
/// chart's domain.
pub fn chart_coordinate(chart: &CovariateChart, value: f64) -> Option<f64> {
    if !value.is_finite() {
        return None;
    }
    let (manifold, point) = chart_factor(chart);
    ProductPoint {
        factors: vec![point(vec![value])],
    }
    .to_coordinates(&manifold)
    .ok()
    .and_then(|coordinates| coordinates.first().copied())
}

/// The covariate value at a chart coordinate, by the chart's manifold factor.
pub fn chart_value(chart: &CovariateChart, coordinate: f64) -> Option<f64> {
    let (manifold, _) = chart_factor(chart);
    let point = ProductPoint::from_coordinates(&manifold, &[coordinate]).ok()?;
    match point.factors.first()? {
        ProductPointFactor::Real(v)
        | ProductPointFactor::LogPositive(v)
        | ProductPointFactor::Bounded(v) => v.first().copied(),
        _ => None,
    }
}

fn chart_expression(chart: &CovariateChart, covariate: Value) -> Value {
    match *chart {
        CovariateChart::Identity => covariate,
        CovariateChart::Log => ln(covariate),
        CovariateChart::Logit { lower, upper } => ln(json!({
            "op": "divide",
            "numerator": subtract(covariate.clone(), constant(lower)),
            "denominator": subtract(constant(upper), covariate),
        })),
    }
}

fn check_chart(chart: &CovariateChart) -> Step<()> {
    if let CovariateChart::Logit { lower, upper } = *chart {
        if !(lower.is_finite() && upper.is_finite() && lower < upper) {
            return Err(format!(
                "a logit chart needs finite bounds with lower < upper, got ({lower}, {upper})"
            ));
        }
    }
    Ok(())
}

fn reference_coordinate(chart: &CovariateChart, reference: f64) -> Step<f64> {
    chart_coordinate(chart, reference).ok_or_else(|| {
        format!("the reference value {reference} is outside the domain of the {chart:?} chart")
    })
}

/// The restricted cubic spline's truncated-cubic coefficients for interior knot `j`:
/// `g_j(z) = [(z-k_j)^3_+ - a (z-k_{K-1})^3_+ + b (z-k_K)^3_+] / (k_K - k_1)^2`.
fn spline_weights(knots: &[f64], j: usize) -> (f64, f64, f64) {
    let last = knots.len() - 1;
    let (k_j, k_penultimate, k_last) = (knots[j], knots[last - 1], knots[last]);
    let span = k_last - k_penultimate;
    let a = (k_last - k_j) / span;
    let b = (k_penultimate - k_j) / span;
    let scale = (knots[last] - knots[0]) * (knots[last] - knots[0]);
    (a, b, scale)
}

fn cube_plus(z: f64, knot: f64) -> f64 {
    let u = (z - knot).max(0.0);
    u * u * u
}

fn spline_basis(knots: &[f64], j: usize, z: f64) -> f64 {
    let last = knots.len() - 1;
    let (a, b, scale) = spline_weights(knots, j);
    (cube_plus(z, knots[j]) - a * cube_plus(z, knots[last - 1]) + b * cube_plus(z, knots[last]))
        / scale
}

fn cube_plus_expression(z: &Value, knot: f64) -> Value {
    let u =
        json!({"op": "max", "left": subtract(z.clone(), constant(knot)), "right": constant(0.0)});
    multiply(vec![u.clone(), u.clone(), u])
}

pub(crate) fn spline_expression(knots: &[f64], j: usize, z: &Value) -> Value {
    let last = knots.len() - 1;
    let (a, b, scale) = spline_weights(knots, j);
    json!({
        "op": "divide",
        "numerator": {"op": "add", "args": [
            cube_plus_expression(z, knots[j]),
            multiply(vec![constant(-a), cube_plus_expression(z, knots[last - 1])]),
            multiply(vec![constant(b), cube_plus_expression(z, knots[last])]),
        ]},
        "denominator": constant(scale),
    })
}

/// `(power, how many times it has appeared before)` for each fractional-polynomial power.
fn fractional_powers(powers: &[f64]) -> Vec<(f64, usize)> {
    powers
        .iter()
        .enumerate()
        .map(|(i, &p)| (p, powers[..i].iter().filter(|&&q| q == p).count()))
        .collect()
}

fn fractional_value(x: f64, power: f64, repeat: usize) -> f64 {
    let lx = math::ln(x);
    let base = if power == 0.0 {
        lx
    } else {
        math::powf(x, power)
    };
    if repeat == 0 {
        if power == 0.0 {
            lx
        } else {
            base - 1.0
        }
    } else {
        base * lx.powi(repeat as i32)
    }
}

fn fractional_expression(x: &Value, power: f64, repeat: usize) -> Value {
    let lx = ln(x.clone());
    let base = if power == 0.0 {
        lx.clone()
    } else {
        json!({"op": "pow", "base": x.clone(), "exponent": constant(power)})
    };
    if repeat == 0 {
        if power == 0.0 {
            lx
        } else {
            subtract(base, constant(1.0))
        }
    } else {
        let mut factors = vec![base];
        factors.extend(std::iter::repeat_n(lx, repeat));
        multiply(factors)
    }
}

fn validate(term: &CovariateTerm) -> Step<()> {
    match term {
        CovariateTerm::Linear { chart, reference } => {
            check_chart(chart)?;
            reference_coordinate(chart, *reference)?;
        }
        CovariateTerm::FractionalPolynomial { powers, reference } => {
            if powers.is_empty() || powers.iter().any(|p| !p.is_finite()) {
                return Err("a fractional polynomial needs finite powers".into());
            }
            if !(*reference > 0.0 && reference.is_finite()) {
                return Err(format!(
                    "a fractional polynomial divides by its reference, which is {reference}"
                ));
            }
        }
        CovariateTerm::RestrictedCubicSpline {
            chart,
            knots,
            reference,
        } => {
            check_chart(chart)?;
            reference_coordinate(chart, *reference)?;
            if knots.len() < 3 {
                return Err(format!(
                    "a restricted cubic spline needs at least three knots, got {}",
                    knots.len()
                ));
            }
            if knots.iter().any(|k| !k.is_finite()) || knots.windows(2).any(|w| w[0] >= w[1]) {
                return Err(format!(
                    "a restricted cubic spline's knots must be finite and increasing, got {knots:?}"
                ));
            }
        }
        CovariateTerm::TreatmentContrasts {
            levels,
            reference_level,
        } => {
            if !levels.contains(reference_level) {
                return Err(format!(
                    "the reference level `{reference_level}` is not one of {levels:?}"
                ));
            }
            let distinct: std::collections::BTreeSet<&String> = levels.iter().collect();
            if distinct.len() != levels.len() || levels.len() < 2 {
                return Err(format!(
                    "treatment contrasts need at least two distinct levels, got {levels:?}"
                ));
            }
        }
    }
    Ok(())
}

/// The values of a term's functions at a covariate value (numeric) or level (categorical), in
/// coefficient order; `None` where the value is outside the term's domain. The numbers the
/// expressions built by [`add_covariate_term`] evaluate to.
pub fn term_functions(term: &CovariateTerm, value: &TermValue) -> Option<Vec<f64>> {
    match (term, value) {
        (CovariateTerm::Linear { chart, reference }, TermValue::Numeric(c)) => Some(vec![
            chart_coordinate(chart, *c)? - chart_coordinate(chart, *reference)?,
        ]),
        (CovariateTerm::FractionalPolynomial { powers, reference }, TermValue::Numeric(c)) => {
            if c.is_nan() || *c <= 0.0 {
                return None;
            }
            let x = c / reference;
            Some(
                fractional_powers(powers)
                    .into_iter()
                    .map(|(p, repeat)| fractional_value(x, p, repeat))
                    .collect(),
            )
        }
        (
            CovariateTerm::RestrictedCubicSpline {
                chart,
                knots,
                reference,
            },
            TermValue::Numeric(c),
        ) => {
            let z = chart_coordinate(chart, *c)?;
            let z0 = chart_coordinate(chart, *reference)?;
            let mut values = vec![z - z0];
            for j in 0..knots.len() - 2 {
                values.push(spline_basis(knots, j, z) - spline_basis(knots, j, z0));
            }
            Some(values)
        }
        (
            CovariateTerm::TreatmentContrasts {
                levels,
                reference_level,
            },
            TermValue::Level(level),
        ) => Some(
            levels
                .iter()
                .filter(|l| *l != reference_level)
                .map(|l| if l == level { 1.0 } else { 0.0 })
                .collect(),
        ),
        _ => None,
    }
}

/// A covariate's value for [`term_functions`].
#[derive(Debug, Clone, PartialEq)]
pub enum TermValue {
    Numeric(f64),
    Level(String),
}

fn term_expressions(term: &CovariateTerm, covariate: &str) -> Vec<Value> {
    let c = json!({"op": "covariate", "id": covariate});
    match term {
        CovariateTerm::Linear { chart, reference } => {
            let z0 = chart_coordinate(chart, *reference).expect("validated");
            vec![subtract(chart_expression(chart, c), constant(z0))]
        }
        CovariateTerm::FractionalPolynomial { powers, reference } => {
            let x = json!({"op": "divide", "numerator": c, "denominator": constant(*reference)});
            fractional_powers(powers)
                .into_iter()
                .map(|(p, repeat)| fractional_expression(&x, p, repeat))
                .collect()
        }
        CovariateTerm::RestrictedCubicSpline {
            chart,
            knots,
            reference,
        } => {
            let z = chart_expression(chart, c);
            let z0 = chart_coordinate(chart, *reference).expect("validated");
            let mut out = vec![subtract(z.clone(), constant(z0))];
            for j in 0..knots.len() - 2 {
                out.push(subtract(
                    spline_expression(knots, j, &z),
                    constant(spline_basis(knots, j, z0)),
                ));
            }
            out
        }
        CovariateTerm::TreatmentContrasts {
            levels,
            reference_level,
        } => levels
            .iter()
            .filter(|l| *l != reference_level)
            .map(|l| json!({"op": "categorical_covariate_equals", "id": covariate, "value": l}))
            .collect(),
    }
}

/// The id of the `bounded_variability` declaration that owns `individual`, if one does.
fn bounded_declaration(document: &Value, individual: &str) -> Step<Option<String>> {
    Ok(document["scientific_model"]["bounded_variability"]
        .as_array()
        .and_then(|declarations| {
            declarations
                .iter()
                .find(|d| d["parameter"].as_str() == Some(individual))
        })
        .and_then(|d| d["id"].as_str().map(str::to_string)))
}

pub(crate) fn add_covariate_term(
    document: &mut Value,
    individual: &str,
    covariate: &str,
    term: &CovariateTerm,
    entry: EffectEntry,
    coefficients: &[NewParameter],
) -> Step<()> {
    validate(term)?;
    let expected = term.coefficient_count();
    if coefficients.len() != expected {
        return Err(format!(
            "the term carries {expected} coefficient(s), {} were declared",
            coefficients.len()
        ));
    }
    for coefficient in coefficients {
        add_parameter(document, coefficient, "structural")?;
    }
    let products: Vec<Value> = term_expressions(term, covariate)
        .into_iter()
        .zip(coefficients)
        .map(|(function, coefficient)| {
            multiply(vec![json!({"op": "fixed", "id": coefficient.id}), function])
        })
        .collect();
    let predictor = if products.len() == 1 {
        products.into_iter().next().expect("one")
    } else {
        json!({"op": "add", "args": products})
    };
    let declaration = bounded_declaration(document, individual)?;
    match (entry, declaration) {
        (EffectEntry::Chart, None) => {
            return Err(format!(
                "`{individual}` has no bounded_variability declaration, so it has no chart to \
                 enter a term on; use the multiplicative or additive entry"
            ))
        }
        (EffectEntry::Multiplicative | EffectEntry::Additive, Some(id)) => {
            return Err(format!(
                "`{individual}`'s variability is owned by the bounded_variability declaration \
                 `{id}`, whose expression must stay fixed(population); enter the term on its \
                 chart (`entry: chart`)"
            ))
        }
        _ => {}
    }
    match entry {
        EffectEntry::Chart => {
            let model = crate::apply::model_mut(document)?;
            let declarations = model
                .get_mut("bounded_variability")
                .and_then(Value::as_array_mut)
                .ok_or_else(|| "the model has no bounded_variability declarations".to_string())?;
            let target = declarations
                .iter_mut()
                .find(|d| d["parameter"].as_str() == Some(individual))
                .expect("found above");
            let object = target
                .as_object_mut()
                .ok_or_else(|| "a bounded_variability declaration is not an object".to_string())?;
            object
                .entry("chart_terms")
                .or_insert_with(|| json!([]))
                .as_array_mut()
                .ok_or_else(|| "chart_terms is not a list".to_string())?
                .push(predictor);
        }
        EffectEntry::Multiplicative => combine_individual(
            document,
            individual,
            json!({"op": "exp", "arg": predictor}),
            "multiply",
        )?,
        EffectEntry::Additive => combine_individual(document, individual, predictor, "add")?,
    }
    replace_capability(document, &[], &["covariate.time_invariant"])
}

//! Shared helpers for the library-distribution validation: the committed scipy grid, parameter
//! bindings, expression evaluation and the quadrature/goodness-of-fit utilities. Included by
//! `tests/likelihood_library.rs` and by the evidence example, so both use identical code.

#![allow(dead_code)]

use mantra_model::distributions::ParamSpec;
use mantra_model::{
    evaluate_likelihood_expression, DistributionFamily as F, ParameterBinding, ParameterLink,
};
use mantra_reference::distributions::{
    reference_interval_log_mass, reference_log_cdf, reference_log_density, reference_log_sf,
};
use mantra_types::math;
use mantra_types::{CensoringLimits, SemanticId};
use serde_json::Value;
use std::collections::BTreeMap;

pub const GRID: &str =
    include_str!("../../../../validation/likelihood_library/fixtures/scipy_grid.json");

pub struct Case {
    pub family: F,
    pub parameters: BTreeMap<String, f64>,
    pub y: Vec<f64>,
    pub logpdf: Vec<f64>,
    /// `None` per entry at a discrete family's exact `P = 0` boundary (e.g. `P(Y < 0)` on a
    /// nonnegative count), where MANTRA rejects the censored branch as a domain error rather than
    /// returning `-inf`; the harness checks agreement (production errors there too) instead of a
    /// numeric comparison.
    pub logcdf: Option<Vec<Option<f64>>>,
    pub logsf: Option<Vec<Option<f64>>>,
    /// `(lower, upper, ln P(lower <= Y < upper))` rows for a discrete family (`ln P(lower < Y <
    /// upper)` for a continuous one, where inclusivity does not matter); the mass is `None` at the
    /// same kind of `P = 0` boundary as `logcdf` (production's interval formula reuses the
    /// left-censoring piece, so it rejects `lower` there too).
    pub interval: Option<Vec<(f64, f64, Option<f64>)>>,
    pub mean: Option<f64>,
    pub variance: Option<f64>,
}

pub fn cases() -> Vec<Case> {
    let doc: Value = serde_json::from_str(GRID).unwrap();
    doc["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            let floats = |v: &Value| -> Vec<f64> {
                v.as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_f64().unwrap())
                    .collect()
            };
            let opt_floats = |v: &Value| -> Vec<Option<f64>> {
                v.as_array().unwrap().iter().map(|x| x.as_f64()).collect()
            };
            Case {
                family: serde_json::from_value(c["family"].clone()).unwrap(),
                parameters: c["parameters"]
                    .as_object()
                    .unwrap()
                    .iter()
                    .map(|(k, v)| (k.clone(), v.as_f64().unwrap()))
                    .collect(),
                y: floats(&c["y"]),
                logpdf: floats(&c["logpdf"]),
                logcdf: c["logcdf"].as_array().map(|_| opt_floats(&c["logcdf"])),
                logsf: c["logsf"].as_array().map(|_| opt_floats(&c["logsf"])),
                interval: c["interval"].as_array().map(|rows| {
                    rows.iter()
                        .map(|row| {
                            let row = row.as_array().unwrap();
                            (
                                row[0].as_f64().unwrap(),
                                row[1].as_f64().unwrap(),
                                row[2].as_f64(),
                            )
                        })
                        .collect()
                }),
                mean: c["mean"].as_f64(),
                variance: c["variance"].as_f64(),
            }
        })
        .collect()
}

/// The family's parameter specs for a case (the ordered-logistic cutpoint count comes from the keys).
pub fn specs(case: &Case) -> Vec<ParamSpec> {
    let probe: BTreeMap<String, ParameterBinding> = case
        .parameters
        .keys()
        .map(|k| (k.clone(), ParameterBinding::Constant { value: 1.0 }))
        .collect();
    case.family.param_specs(&probe).unwrap()
}

/// Parameter values in the family's canonical order.
pub fn canonical(case: &Case) -> Vec<f64> {
    specs(case)
        .iter()
        .map(|s| case.parameters[&s.name])
        .collect()
}

pub fn residual_id(name: &str) -> SemanticId {
    SemanticId(format!("P_{name}"))
}

/// Bindings with every non-support parameter a residual parameter (values supplied through the
/// parameter map), except `primary`, which is bound to the prediction through `link`.
pub fn bindings(
    case: &Case,
    primary: Option<(&str, ParameterLink)>,
) -> BTreeMap<String, ParameterBinding> {
    specs(case)
        .into_iter()
        .map(|s| {
            let binding = if s.constant_only {
                ParameterBinding::Constant {
                    value: case.parameters[&s.name],
                }
            } else if let Some((name, link)) = primary.filter(|(n, _)| *n == s.name) {
                let _ = name;
                ParameterBinding::Prediction { link }
            } else {
                ParameterBinding::Residual {
                    id: residual_id(&s.name),
                }
            };
            (s.name, binding)
        })
        .collect()
}

pub fn parameter_map(case: &Case) -> BTreeMap<SemanticId, f64> {
    case.parameters
        .iter()
        .map(|(k, v)| (residual_id(k), *v))
        .collect()
}

pub fn eval(
    expression: &mantra_model::Expression,
    case: &Case,
    prediction: f64,
    observation: Option<f64>,
    lloq: Option<f64>,
) -> mantra_types::Result<f64> {
    evaluate_likelihood_expression(
        expression,
        &BTreeMap::new(),
        &parameter_map(case),
        prediction,
        observation,
        mantra_types::CensoringLimits::new(lloq, None),
    )
}

/// Evaluates an expression with explicit censoring limits (`eval` covers the left-only case).
pub fn eval_with(
    expression: &mantra_model::Expression,
    case: &Case,
    observation: Option<f64>,
    limits: CensoringLimits,
) -> mantra_types::Result<f64> {
    evaluate_likelihood_expression(
        expression,
        &BTreeMap::new(),
        &parameter_map(case),
        0.0,
        observation,
        limits,
    )
}

pub fn close(actual: f64, expected: f64, tolerance: f64) -> bool {
    (actual - expected).abs() <= tolerance * expected.abs().max(1.0)
}

pub fn link_value(link: ParameterLink, x: f64) -> f64 {
    match link {
        ParameterLink::Identity => x,
        ParameterLink::Log => math::exp(x),
        ParameterLink::Logit => 1.0 / (1.0 + math::exp(-x)),
    }
}

pub fn link_inverse(link: ParameterLink, value: f64) -> f64 {
    match link {
        ParameterLink::Identity => value,
        ParameterLink::Log => math::ln(value),
        ParameterLink::Logit => math::ln(value / (1.0 - value)),
    }
}

/// The natural link for a family parameter: log for a positive one, logit for a probability,
/// identity otherwise.
pub fn natural_link(spec: &ParamSpec) -> ParameterLink {
    use mantra_model::distributions::ParamDomain::*;
    match spec.domain {
        Positive => ParameterLink::Log,
        Unit => ParameterLink::Logit,
        _ => ParameterLink::Identity,
    }
}

/// `int f` over the support by the trapezoid rule after a smoothing change of variable: `tan` on the
/// real line, `exp` on a half line, logistic on `(0, 1)`. `density(y)` is `exp(-nll)`.
pub fn integrate(family: F, case: &Case, density: &dyn Fn(f64) -> f64) -> f64 {
    let step = 0.005;
    let mut total = 0.0;
    let mut u: f64 = -40.0;
    let real_line = matches!(
        family,
        F::Normal
            | F::StudentT
            | F::Cauchy
            | F::DoubleExponential
            | F::Logistic
            | F::Gumbel
            | F::SkewNormal
    );
    let unit = matches!(family, F::Beta | F::BetaProportion);
    let (lo, hi) = if real_line {
        (-1.569, 1.569) // t in (-pi/2, pi/2), stopped just short of the poles
    } else if family == F::Pareto {
        (0.0, 40.0)
    } else {
        (-40.0, 40.0)
    };
    u = if real_line || family == F::Pareto {
        lo
    } else {
        u
    };
    // Midpoint rule: no half-weight endpoint bias where the integrand does not vanish (Pareto).
    u += step / 2.0;
    while u <= hi {
        let (x, jacobian) = if real_line {
            let (centre_at, scale_at) = if family == F::StudentT {
                (1, 2)
            } else {
                (0, 1)
            };
            let centre = canonical(case)[centre_at];
            let scale = canonical(case)[scale_at].abs().max(0.1);
            (centre + scale * math::tan(u), scale / math::cos(u).powi(2))
        } else if unit {
            let x = 1.0 / (1.0 + math::exp(-u));
            (x, x * (1.0 - x))
        } else if family == F::Pareto {
            let y_min = case.parameters["y_min"];
            (y_min * math::exp(u), y_min * math::exp(u))
        } else {
            (math::exp(u), math::exp(u))
        };
        let value = density(x) * jacobian;
        if value.is_finite() {
            total += value * step;
        }
        u += step;
    }
    total
}

/// `E[(d nll / d pred)^2]` — the Fisher information — by summing (discrete) or integrating
/// (continuous) the oracle density against the square of the oracle's finite-difference score.
/// (The score form, unlike an expected second derivative, stays correct for the Laplace kink.)
pub fn expected_score_squared(case: &Case, primary_index: usize, link: ParameterLink) -> f64 {
    let canonical = canonical(case);
    let x0 = link_inverse(link, canonical[primary_index]);
    let family = case.family;
    let nll = |y: f64, x: f64| -> Option<f64> {
        let mut p = canonical.clone();
        p[primary_index] = link_value(link, x);
        reference_log_density(family, y, &p).ok().map(|v| -v)
    };
    let h = 1e-4;
    let integrand = |y: f64| -> f64 {
        let (Some(f0), Some(fp), Some(fm)) = (nll(y, x0), nll(y, x0 + h), nll(y, x0 - h)) else {
            return 0.0;
        };
        let score = (fp - fm) / (2.0 * h);
        math::exp(-f0) * score * score
    };
    if family.is_discrete() {
        let upper = canonical.iter().cloned().fold(0.0, f64::max) * 12.0 + 400.0;
        (0..=(upper as u64)).map(|k| integrand(k as f64)).sum()
    } else {
        integrate(family, case, &integrand)
    }
}

/// Kolmogorov–Smirnov distance of `draws` from the oracle CDF. Evaluates the (possibly
/// quadrature-backed, issue #204) oracle CDF at only ~1000 anchors spread through the sorted draws
/// rather than independently at all of them -- a draw between two anchors gets the cdf linearly
/// interpolated, which is far more than accurate enough for a goodness-of-fit statistic compared
/// against a critical value with a generous margin, and turns what would otherwise be tens of
/// thousands of from-scratch quadratures into about a thousand.
pub fn ks_distance(family: F, canonical: &[f64], draws: &mut [f64]) -> f64 {
    draws.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = draws.len();
    let stride = (n / 1000).max(1);
    let mut anchor_indices: Vec<usize> = (0..n).step_by(stride).collect();
    if *anchor_indices.last().unwrap() != n - 1 {
        anchor_indices.push(n - 1);
    }
    let anchors: Vec<(f64, f64)> = anchor_indices
        .into_iter()
        .map(|i| {
            let x = draws[i];
            let cdf = math::exp(reference_log_cdf(family, x, canonical).unwrap().unwrap());
            (x, cdf)
        })
        .collect();
    let cdf_at = |x: f64| -> f64 {
        let idx = anchors.partition_point(|&(ax, _)| ax <= x);
        if idx == 0 {
            anchors[0].1
        } else if idx >= anchors.len() {
            anchors[anchors.len() - 1].1
        } else {
            let (x0, y0) = anchors[idx - 1];
            let (x1, y1) = anchors[idx];
            if x1 > x0 {
                y0 + (y1 - y0) * (x - x0) / (x1 - x0)
            } else {
                y0
            }
        }
    };
    let n = n as f64;
    draws
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            let cdf = cdf_at(x);
            ((i + 1) as f64 / n - cdf)
                .abs()
                .max((cdf - i as f64 / n).abs())
        })
        .fold(0.0, f64::max)
}

/// Pearson chi-square of integer `draws` against the oracle pmf; cells under 5 expected counts are
/// merged into their neighbours. Returns `(statistic, degrees of freedom)`.
pub fn chi_square_against_oracle(family: F, canonical: &[f64], draws: &[f64]) -> (f64, usize) {
    let n = draws.len() as f64;
    let upper = (canonical.iter().cloned().fold(0.0, f64::max) * 12.0 + 400.0) as usize;
    let mut observed = vec![0.0; upper + 1];
    for &d in draws {
        observed[(d as usize).min(upper)] += 1.0;
    }
    let (mut cells, mut o_acc, mut e_acc) = (Vec::new(), 0.0, 0.0);
    for (k, &o) in observed.iter().enumerate() {
        let e = reference_log_density(family, k as f64, canonical)
            .map(|v| n * math::exp(v))
            .unwrap_or(0.0);
        o_acc += o;
        e_acc += e;
        if e_acc >= 5.0 {
            cells.push((o_acc, e_acc));
            (o_acc, e_acc) = (0.0, 0.0);
        }
    }
    if let Some(last) = cells.last_mut() {
        last.0 += o_acc;
        last.1 += e_acc;
    }
    (
        cells.iter().map(|(o, e)| (o - e).powi(2) / e).sum(),
        cells.len() - 1,
    )
}

// ---- checks shared by the tests (assertions) and the evidence example (tables) -----------------

use mantra_engine::distribution_sampler::sample_distribution;
use mantra_engine::rng::KeyedRng;
use mantra_model::distributions::build;
use mantra_model::{
    evaluate_likelihood_expression_forward, DualNumber, ExpectedInformationSupport, GradingPolicy,
    HigherOrderDual,
};
use mantra_reference::distributions::reference_mean;

/// Largest relative error of the production expressions against scipy and the oracle over a case.
pub struct ProductionErrors {
    pub nll_vs_scipy: f64,
    pub nll_vs_reference: f64,
    pub censored_vs_scipy: Option<f64>,
    pub censored_vs_reference: Option<f64>,
    /// Right-censored `-ln P(Y > uloq)` against scipy's `logsf` and the natural-scale survival.
    pub right_vs_scipy: Option<f64>,
    pub right_vs_reference: Option<f64>,
    /// Interval-censored `-ln P(lloq < Y < uloq)` against scipy's CDF difference and the oracle's.
    pub interval_vs_scipy: Option<f64>,
    pub interval_vs_reference: Option<f64>,
    pub mean_vs_scipy: Option<f64>,
    pub mean_vs_reference: Option<f64>,
    /// Whether production and scipy agree on which families have a closed-form CDF.
    pub censoring_agrees: bool,
}

fn rel(actual: f64, expected: f64) -> f64 {
    (actual - expected).abs() / expected.abs().max(1.0)
}

pub fn production_errors(case: &Case) -> ProductionErrors {
    let built = build(case.family, &bindings(case, None)).unwrap();
    let canonical = canonical(case);
    let mut out = ProductionErrors {
        nll_vs_scipy: 0.0,
        nll_vs_reference: 0.0,
        censored_vs_scipy: None,
        censored_vs_reference: None,
        right_vs_scipy: None,
        right_vs_reference: None,
        interval_vs_scipy: None,
        interval_vs_reference: None,
        mean_vs_scipy: None,
        mean_vs_reference: None,
        censoring_agrees: built.censored_nll.is_some() == case.logcdf.is_some()
            && built.right_censored_nll.is_some() == case.logsf.is_some()
            && built.interval_censored_nll.is_some() == case.interval.is_some(),
    };
    for (i, &y) in case.y.iter().enumerate() {
        let nll = eval(&built.observed_nll, case, 0.0, Some(y), None).unwrap();
        out.nll_vs_scipy = out.nll_vs_scipy.max(rel(nll, -case.logpdf[i]));
        let oracle = reference_log_density(case.family, y, &canonical).unwrap();
        out.nll_vs_reference = out.nll_vs_reference.max(rel(nll, -oracle));
        if let (Some(expression), Some(logcdf)) = (&built.censored_nll, &case.logcdf) {
            match logcdf[i] {
                Some(target) => {
                    let censored = eval(expression, case, 0.0, None, Some(y)).unwrap();
                    let scipy = rel(censored, -target);
                    out.censored_vs_scipy = Some(out.censored_vs_scipy.unwrap_or(0.0).max(scipy));
                    let reference = rel(
                        censored,
                        -reference_log_cdf(case.family, y, &canonical)
                            .unwrap()
                            .unwrap(),
                    );
                    out.censored_vs_reference =
                        Some(out.censored_vs_reference.unwrap_or(0.0).max(reference));
                }
                // scipy and MANTRA agree this `y` is an exact `P = 0` boundary (e.g. `P(Y < 0)` on
                // a nonnegative count): both reject it as a domain error rather than returning
                // `-inf`, so the check here is that production *does* error, not a numeric one.
                None => {
                    assert!(
                        eval(expression, case, 0.0, None, Some(y)).is_err(),
                        "{}: expected a domain error at the P=0 boundary y={y}",
                        case.family.name()
                    );
                }
            }
        }
    }
    if let (Some(expression), Some(logsf)) = (&built.right_censored_nll, &case.logsf) {
        for (i, &y) in case.y.iter().enumerate() {
            match logsf[i] {
                Some(target) => {
                    let right =
                        eval_with(expression, case, None, CensoringLimits::new(None, Some(y)))
                            .unwrap();
                    out.right_vs_scipy =
                        Some(out.right_vs_scipy.unwrap_or(0.0).max(rel(right, -target)));
                    let reference = rel(
                        right,
                        -reference_log_sf(case.family, y, &canonical)
                            .unwrap()
                            .unwrap(),
                    );
                    out.right_vs_reference =
                        Some(out.right_vs_reference.unwrap_or(0.0).max(reference));
                }
                None => {
                    assert!(
                        eval_with(expression, case, None, CensoringLimits::new(None, Some(y)))
                            .is_err(),
                        "{}: expected a domain error at the P=0 boundary y={y}",
                        case.family.name()
                    );
                }
            }
        }
    }
    if let (Some(expression), Some(rows)) = (&built.interval_censored_nll, &case.interval) {
        for &(lower, upper, log_mass) in rows {
            let limits = CensoringLimits::new(Some(lower), Some(upper));
            match log_mass {
                Some(log_mass) => {
                    let interval = eval_with(expression, case, None, limits).unwrap();
                    out.interval_vs_scipy = Some(
                        out.interval_vs_scipy
                            .unwrap_or(0.0)
                            .max(rel(interval, -log_mass)),
                    );
                    let reference =
                        reference_interval_log_mass(case.family, lower, upper, &canonical)
                            .unwrap()
                            .unwrap();
                    out.interval_vs_reference = Some(
                        out.interval_vs_reference
                            .unwrap_or(0.0)
                            .max(rel(interval, -reference)),
                    );
                }
                // Same `P = 0` boundary as `logcdf`'s `None` case (production's interval formula
                // reuses the left-censoring piece at `lower`).
                None => {
                    assert!(
                        eval_with(expression, case, None, limits).is_err(),
                        "{}: expected a domain error at the interval P=0 boundary lower={lower}",
                        case.family.name()
                    );
                }
            }
        }
    }
    if let (Some(expression), Some(mean)) = (&built.expected_observation, case.mean) {
        let value = eval(expression, case, 0.0, None, None).unwrap();
        out.mean_vs_scipy = Some(rel(value, mean));
        out.mean_vs_reference = Some(rel(value, reference_mean(case.family, &canonical).unwrap()));
    }
    out
}

/// Largest relative error, over the case's observations, of the AD value and derivatives (orders
/// 1-4, wrt the prediction driving the first non-support parameter through its natural link) against
/// Richardson-extrapolated central stencils of the independent oracle. `None` for a family with no
/// prediction-bindable parameter.
pub fn ad_errors(case: &Case) -> Option<[f64; 5]> {
    let specs = specs(case);
    let primary = specs.iter().find(|s| !s.constant_only)?;
    let link = natural_link(primary);
    let built = build(case.family, &bindings(case, Some((&primary.name, link)))).unwrap();
    let canonical = canonical(case);
    let primary_index = specs.iter().position(|s| s.name == primary.name).unwrap();
    let x0 = link_inverse(link, canonical[primary_index]);
    let parameters: BTreeMap<SemanticId, HigherOrderDual> = case
        .parameters
        .iter()
        .map(|(k, v)| (residual_id(k), HigherOrderDual::constant(*v, 1)))
        .collect();
    let mut worst = [0.0_f64; 5];
    let observations: Vec<f64> = case
        .y
        .iter()
        .copied()
        .filter(|y| case.family != F::DoubleExponential || (y - case.parameters["mu"]).abs() > 0.2)
        .step_by(3)
        .collect();
    for y in observations {
        let prediction = HigherOrderDual::seeded_coordinate_through_order(
            x0,
            1,
            4,
            1,
            GradingPolicy::Dense,
            0,
            [1.0, 0.0, 0.0, 0.0],
            None,
        );
        let dual = evaluate_likelihood_expression_forward(
            &built.observed_nll,
            &BTreeMap::new(),
            &parameters,
            &prediction,
            Some(y),
            mantra_types::CensoringLimits::NONE,
        )
        .unwrap();
        let f = |x: f64| -> f64 {
            let mut p = canonical.clone();
            p[primary_index] = link_value(link, x);
            -reference_log_density(case.family, y, &p).unwrap()
        };
        let stencils = |h: f64| {
            let (f0, fp1, fm1, fp2, fm2) = (
                f(x0),
                f(x0 + h),
                f(x0 - h),
                f(x0 + 2.0 * h),
                f(x0 - 2.0 * h),
            );
            [
                f0,
                (fp1 - fm1) / (2.0 * h),
                (fp1 - 2.0 * f0 + fm1) / (h * h),
                (fp2 - 2.0 * fp1 + 2.0 * fm1 - fm2) / (2.0 * h.powi(3)),
                (fp2 - 4.0 * fp1 + 6.0 * f0 - 4.0 * fm1 + fm2) / h.powi(4),
            ]
        };
        let (coarse, fine) = (stencils(0.02), stencils(0.01));
        let oracle: Vec<f64> = (0..5)
            .map(|k| {
                if k == 0 {
                    fine[0]
                } else {
                    (4.0 * fine[k] - coarse[k]) / 3.0
                }
            })
            .collect();
        let ad = [
            dual.value,
            dual.d1[0],
            dual.d2[0][0],
            dual.d3[[0, 0, 0]],
            dual.d4[[0, 0, 0, 0]],
        ];
        for k in 0..5 {
            worst[k] = worst[k].max(rel(ad[k], oracle[k]));
        }
    }
    Some(worst)
}

/// `|integral of the density (or sum of the mass) - 1|` for the production expression.
pub fn normalisation_residual(case: &Case) -> f64 {
    let built = build(case.family, &bindings(case, None)).unwrap();
    let density = |y: f64| -> f64 {
        eval(&built.observed_nll, case, 0.0, Some(y), None)
            .map(|nll| math::exp(-nll))
            .unwrap_or(0.0)
    };
    let total = if case.family.is_discrete() {
        let upper = case.parameters.values().cloned().fold(0.0, f64::max) * 12.0 + 400.0;
        (0..=(upper as u64)).map(|k| density(k as f64)).sum::<f64>()
    } else {
        integrate(case.family, case, &density)
    };
    (total - 1.0).abs()
}

/// One closed-form Fisher-weight check.
pub struct FisherCheck {
    pub family: F,
    pub parameter: String,
    pub link: ParameterLink,
    pub weight: f64,
    pub expected: f64,
}

/// Every family/parameter/link combination with a closed-form Fisher weight, against `E[score^2]`
/// by quadrature of the oracle; combinations the family declares `Unsupported` are skipped (the
/// caller checks the declaration separately).
pub fn fisher_checks(case: &Case) -> Vec<FisherCheck> {
    use mantra_model::distributions::ParamDomain;
    let mut checks = Vec::new();
    let specs = specs(case);
    for (index, spec) in specs.iter().enumerate().filter(|(_, s)| !s.constant_only) {
        let mut links = vec![ParameterLink::Identity];
        if natural_link(spec) != ParameterLink::Identity {
            links.push(natural_link(spec));
        }
        for link in links {
            if link == ParameterLink::Logit && spec.domain != ParamDomain::Unit {
                continue;
            }
            let built = build(case.family, &bindings(case, Some((&spec.name, link)))).unwrap();
            if let (Ok(weight), ExpectedInformationSupport::ClosedForm) =
                (&built.fisher_weight, built.expected_information())
            {
                let x0 = link_inverse(link, canonical(case)[index]);
                checks.push(FisherCheck {
                    family: case.family,
                    parameter: spec.name.clone(),
                    link,
                    weight: eval(weight, case, x0, None, None).unwrap(),
                    expected: expected_score_squared(case, index, link),
                });
            }
        }
    }
    checks
}

/// A sampler goodness-of-fit result: which statistic, its value and its pass limit.
pub struct SamplerCheck {
    pub statistic_name: &'static str,
    pub statistic: f64,
    pub limit: f64,
}

/// `n` draws from the family's exact sampler tested against the distribution it is named for:
/// chi-square against the exact pmf (discrete), Kolmogorov-Smirnov against the closed-form CDF
/// (continuous with one), otherwise the largest standardised deviation of the mean/variance from
/// scipy's.
pub fn sampler_check(case: &Case, n: usize) -> SamplerCheck {
    let canonical = canonical(case);
    let name = case.family.name();
    let mut rng = KeyedRng::new(11, Some("moments"), 0, "S", name);
    let mut draws: Vec<f64> = (0..n)
        .map(|_| sample_distribution(case.family, &canonical, &mut rng).unwrap())
        .collect();
    if case.family.is_discrete() {
        let (statistic, df) = chi_square_against_oracle(case.family, &canonical, &draws);
        SamplerCheck {
            statistic_name: "chi-square / (df + 6 sqrt(2 df))",
            statistic: statistic / (df as f64 + 6.0 * (2.0 * df as f64).sqrt()),
            limit: 1.0,
        }
    } else if case.logcdf.is_some() {
        let d = ks_distance(case.family, &canonical, &mut draws);
        SamplerCheck {
            statistic_name: "KS distance / critical (p = 1e-6)",
            statistic: d / (2.69 / (n as f64).sqrt()),
            limit: 1.0,
        }
    } else {
        let (mean, variance) = (case.mean.unwrap(), case.variance.unwrap());
        let m = draws.iter().sum::<f64>() / n as f64;
        let v = draws.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (n - 1) as f64;
        let fourth = draws.iter().map(|x| (x - m).powi(4)).sum::<f64>() / n as f64;
        let z_mean = (m - mean).abs() / (variance / n as f64).sqrt();
        let z_var = (v - variance).abs() / ((fourth - v * v).max(0.0) / n as f64).sqrt().max(1e-12);
        SamplerCheck {
            statistic_name: "max |z| of mean and variance",
            statistic: z_mean.max(z_var),
            limit: 5.0,
        }
    }
}

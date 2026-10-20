//! Quantitative evidence for the MBMA aggregate likelihoods (issue #206).
//!
//! Writes `validation/mbma/reports/evidence.json`:
//!
//! - **recovery** — the primary evidence: per model, the `SIGMA_ADD`/`CL` estimates over several
//!   independently generated cohorts, with the naive alternative fitted to the *same* data as a
//!   control;
//! - **truncated_moments** — the moments `mbma_truncated_summary` scores its reported mean against,
//!   over a grid of censored fractions, versus the same moments obtained by direct numerical
//!   integration of the truncated density;
//! - **order_statistics** — the order-statistic density's integral over a grid of sample sizes
//!   (integer and non-integer ranks, the claim that the continuous-rank convention keeps it proper),
//!   and the density itself against the discrete factorial form and a Monte Carlo histogram;
//! - **clt_grid** — the agreement, over every point of
//!   [`validation/mbma/fixtures/clt_grid.json`](../../../validation/mbma/fixtures/clt_grid.json),
//!   between what the production expression tree scores a summary record as and the same quantity
//!   from `scipy`. That fixture bounds the composite's central-limit approximation of the reported
//!   mean; this section is what pins the bound to the shipped expressions rather than to a formula
//!   written out twice.
//!
//! `validation/scripts/plot_mbma.py` renders the figures and the README tables from this file;
//! nothing in the README's evidence block is typed by hand. The generator, oracles and model
//! builders are shared with `tests/mbma_recovery.rs`, so the committed numbers and the every-commit
//! test run identical code.
use mantra_types::math;

#[path = "../tests/support/mbma.rs"]
mod support;

use mantra_model::ExecutableModelPlan;
use serde_json::{json, Value};
use support::{
    big_phi, cohort, discrete_order_statistic_density, fit, median, median_only_likelihood,
    median_record_population, naive_likelihood, order_statistic_likelihood, start_plan,
    truncated_likelihood, truncated_moments, truncated_record_population, truth_plan, Rng, Shape,
    TRUE_CL, TRUE_SIGMA, TRUE_V,
};

const RECOVERY_SEEDS: [u64; 5] = [1, 2, 3, 4, 5];
const SMALL_SEEDS: [u64; 5] = [31, 32, 33, 34, 35];
const QUARTILE_SEEDS: [u64; 5] = [11, 12, 13, 14, 15];
const TERM_SEEDS: [u64; 3] = [21, 22, 23];

/// The reported-SD-as-its-own-term likelihood, mirroring the recovery test's.
fn mean_and_sd_likelihood() -> Value {
    let sigma = json!({"op": "fixed", "id": "SIGMA_ADD"});
    let sq = |e: Value| json!({"op": "multiply", "args": [e.clone(), e]});
    let sd_variance = json!({"op": "divide",
        "numerator": sq(sigma.clone()),
        "denominator": {"op": "multiply", "args": [
            {"op": "constant", "value": 2.0},
            {"op": "subtract", "left": {"op": "summary", "id": "n"},
             "right": {"op": "constant", "value": 1.0}}]}});
    let mean_variance = json!({"op": "divide",
        "numerator": sq(sigma.clone()),
        "denominator": {"op": "summary", "id": "n"}});
    let gaussian = |residual: Value, variance: Value| {
        json!({"op": "multiply", "args": [
            {"op": "constant", "value": 0.5},
            {"op": "add", "args": [
                {"op": "log", "arg": {"op": "multiply", "args": [
                    {"op": "constant", "value": 2.0 * std::f64::consts::PI}, variance.clone()]}},
                {"op": "divide", "numerator": sq(residual), "denominator": variance}]}]})
    };
    json!({"kind": "aggregate_likelihood", "terms": [
        {"id": "mean", "observation": {"kind": "value"},
         "likelihood": {"kind": "custom", "parameters": ["SIGMA_ADD"],
             "observed_nll": gaussian(
                 json!({"op": "subtract", "left": {"op": "observation"}, "right": {"op": "prediction"}}),
                 mean_variance.clone()),
             "fisher_weight": {"op": "divide", "numerator": {"op": "constant", "value": 1.0},
                               "denominator": mean_variance}}},
        {"id": "dispersion", "observation": {"kind": "summary", "statistic": "sd"},
         "likelihood": {"kind": "custom", "parameters": ["SIGMA_ADD"],
             "observed_nll": gaussian(
                 json!({"op": "subtract", "left": {"op": "summary", "id": "sd"}, "right": sigma}),
                 sd_variance)}}
    ]})
}

/// One recovery row: the estimates over every seed, and the aggregate summary the README tables use.
fn recovery_row(
    label: &str,
    control: bool,
    likelihood: Value,
    shape: Shape,
    seeds: &[u64],
) -> Value {
    let mut sigmas = Vec::new();
    let mut cls = Vec::new();
    let mut converged = 0;
    let mut worst_gradient = 0.0_f64;
    for &seed in seeds {
        let population = cohort(shape, seed);
        let fitted = fit(
            &start_plan(likelihood.clone(), TRUE_SIGMA * 2.2),
            &population,
        );
        sigmas.push(fitted.sigma);
        cls.push(fitted.cl);
        converged += usize::from(fitted.converged);
        worst_gradient = worst_gradient.max(fitted.gradient_norm);
    }
    let sigma = median(sigmas.clone());
    let cl = median(cls.clone());
    json!({
        "label": label,
        "control": control,
        "fits": seeds.len(),
        "converged": converged,
        "max_final_gradient_norm": worst_gradient,
        "sigma_truth": TRUE_SIGMA,
        "sigma_start": TRUE_SIGMA * 2.2,
        "sigma_median": sigma,
        "sigma_relative_error": (sigma - TRUE_SIGMA) / TRUE_SIGMA,
        "sigma_estimates": sigmas,
        "cl_truth": TRUE_CL,
        "cl_median": cl,
        "cl_relative_error": (cl - TRUE_CL) / TRUE_CL,
        "cl_estimates": cls,
    })
}

/// The prediction of the probe record, so the moment grids can be centred on it.
fn probe_prediction(
    plan: &ExecutableModelPlan,
    population: &mantra_data::SegmentedPopulation,
) -> f64 {
    let subject = &population.subjects[0];
    let eta = vec![0.0; plan.eta_dimension()];
    mantra_engine::simulate_subject(plan, subject, &eta, Default::default()).unwrap()[0].prediction
}

/// The moments the composite scores against, over a grid of censored fractions, versus direct
/// numerical integration of the truncated density.
fn truncated_moment_grid() -> Vec<Value> {
    let plan = truth_plan(truncated_likelihood());
    let mut rows = Vec::new();
    let n = 40.0_f64;
    // A reference population just to obtain the prediction the probe sits at.
    let reference = truncated_record_population(n, 0.0, -1e6, 1.0);
    let pred = probe_prediction(&plan, &reference);
    for fraction in [0.0_f64, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7] {
        // Choose the threshold that censors `fraction` of the sample in expectation, by inverting
        // Phi((c - pred)/sigma) = fraction through bisection on the integrated CDF.
        let (mut lo, mut hi) = (pred - 8.0 * TRUE_SIGMA, pred + 8.0 * TRUE_SIGMA);
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if big_phi((mid - pred) / TRUE_SIGMA) < fraction {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let threshold = 0.5 * (lo + hi);
        let censored = (fraction * n).round();
        let retained = n - censored;
        if retained < 2.0 {
            continue;
        }
        let population = truncated_record_population(n, censored, threshold, pred);
        let subject = &population.subjects[0];
        let eta = vec![0.0; plan.eta_dimension()];
        let predictions =
            mantra_engine::simulate_subject(&plan, subject, &eta, Default::default()).unwrap();
        let record = predictions[0].likelihood_record();
        let (mean, variance) = plan
            .endpoint_residual(0)
            .summary_moments(predictions[0].prediction, &record)
            .expect("the composite declares its summary moments");
        let (oracle_mean, oracle_variance) = truncated_moments(pred, TRUE_SIGMA, threshold);
        let oracle_variance = oracle_variance / retained;
        // What the naive model would have used instead.
        let naive_variance = TRUE_SIGMA * TRUE_SIGMA / n;
        rows.push(json!({
            "censored_fraction": fraction,
            "threshold": threshold,
            "retained": retained,
            "mean": mean,
            "oracle_mean": oracle_mean,
            "mean_relative_error": ((mean - oracle_mean) / oracle_mean).abs(),
            "variance": variance,
            "oracle_variance": oracle_variance,
            "variance_relative_error": ((variance - oracle_variance) / oracle_variance).abs(),
            "naive_mean": pred,
            "naive_variance": naive_variance,
        }));
    }
    rows
}

/// The order-statistic density's integral over a grid of sample sizes — the claim that continuous
/// ranks keep it a proper density — plus its agreement with the discrete form and a Monte Carlo
/// histogram.
fn order_statistic_evidence() -> Value {
    // The median-only form: the three-quantile density is joint, so integrating it over the
    // median alone with the quartiles pinned would not integrate to one.
    let plan = truth_plan(median_only_likelihood());
    let reference = median_record_population(9.0, 1.0);
    let pred = probe_prediction(&plan, &reference);
    let eta = vec![0.0; plan.eta_dimension()];
    let density_at = |n: f64, x: f64| {
        let population = median_record_population(n, x);
        let subject = &population.subjects[0];
        let predictions =
            mantra_engine::simulate_subject(&plan, subject, &eta, Default::default()).unwrap();
        math::exp(-mantra_engine::observation_nll_for_plan(&predictions, &plan).unwrap())
    };

    // 1. Normalization, by Simpson, at integer and non-integer ranks.
    let mut normalization = Vec::new();
    for n in [7.0_f64, 9.0, 10.0, 15.0, 23.0, 40.0] {
        let steps = 1_200;
        let (lower, upper) = (pred - 8.0 * TRUE_SIGMA, pred + 8.0 * TRUE_SIGMA);
        let h = (upper - lower) / steps as f64;
        let mut mass = 0.0;
        for step in 0..=steps {
            let w = if step == 0 || step == steps {
                1.0
            } else if step % 2 == 1 {
                4.0
            } else {
                2.0
            };
            mass += w * density_at(n, lower + h * step as f64);
        }
        mass *= h / 3.0;
        let rank = 0.5 * (n + 1.0);
        normalization.push(json!({
            "n": n,
            "rank": rank,
            "integer_rank": (rank.fract() == 0.0),
            "integral": mass,
            "absolute_error": (mass - 1.0).abs(),
        }));
    }

    // 2. The density curve at n = 9 (integer rank 5) against the discrete factorial form, and a
    //    Monte Carlo histogram of the 5th of 9 draws.
    let mut rng = Rng(0x5DEE_CE66_D1CE_4B9D);
    let draws = 120_000;
    let (bin_lo, bin_hi, bins) = (pred - 2.2 * TRUE_SIGMA, pred + 2.2 * TRUE_SIGMA, 18_usize);
    let width = (bin_hi - bin_lo) / bins as f64;
    let mut counts = vec![0_usize; bins];
    for _ in 0..draws {
        let mut sample: Vec<f64> = (0..9).map(|_| pred + TRUE_SIGMA * rng.normal()).collect();
        sample.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let value = sample[4];
        if value >= bin_lo && value < bin_hi {
            counts[((value - bin_lo) / width) as usize] += 1;
        }
    }
    let mut curve = Vec::new();
    for (index, &count) in counts.iter().enumerate() {
        let left = bin_lo + width * index as f64;
        let centre = left + 0.5 * width;
        // The bin's probability, by Simpson across the bin: a midpoint rule's O(w^2) bias exceeds
        // the sampling error at this precision.
        let nodes = 8;
        let step = width / nodes as f64;
        let mut probability = 0.0;
        for node in 0..=nodes {
            let w = if node == 0 || node == nodes {
                1.0
            } else if node % 2 == 1 {
                4.0
            } else {
                2.0
            };
            probability += w * density_at(9.0, left + step * node as f64);
        }
        probability *= step / 3.0;
        let empirical = count as f64 / draws as f64;
        let standard_error = (probability * (1.0 - probability) / draws as f64)
            .sqrt()
            .max(1e-12);
        curve.push(json!({
            "centre": centre,
            "density": density_at(9.0, centre),
            "discrete_density": discrete_order_statistic_density(centre, pred, TRUE_SIGMA, 9, 5),
            "bin_probability": probability,
            "empirical_probability": empirical,
            "standard_errors": (empirical - probability).abs() / standard_error,
        }));
    }
    json!({
        "prediction": pred,
        "sigma": TRUE_SIGMA,
        "bin_width": width,
        "monte_carlo_draws": draws,
        "normalization": normalization,
        "curve": curve,
    })
}

/// The production composite evaluated at every point of the scipy CLT grid.
///
/// The grid is standardised (`mu = 0`, `sigma = 1`); the probe records live at this plan's own
/// prediction with `sigma = TRUE_SIGMA`, so a grid position `z` maps to a threshold
/// `pred + sigma * z` and a reported mean the same way. A density transforms under that scaling, so
/// the mean factor's NLL picks up `ln sigma` while the count factor — a probability — does not. That
/// asymmetry is deliberate evidence: an implementation that scored the count with the mean's
/// Jacobian, or the mean without it, disagrees here.
fn clt_grid_agreement() -> Value {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../validation/mbma/fixtures/clt_grid.json");
    let grid: Value = serde_json::from_slice(
        &std::fs::read(&path).expect("validation/scripts/generate_mbma_clt_grid.py has been run"),
    )
    .expect("the grid is JSON");
    let plan = truth_plan(truncated_likelihood());
    let eta = vec![0.0; plan.eta_dimension()];
    let reference = truncated_record_population(40.0, 0.0, -1e6, 1.0);
    let pred = probe_prediction(&plan, &reference);
    let jacobian = math::ln(TRUE_SIGMA);

    let mut points = Vec::new();
    let (mut worst_nll, mut worst_moment) = (0.0_f64, 0.0_f64);
    for point in grid["points"].as_array().unwrap() {
        let n = point["n"].as_f64().unwrap();
        let censored = point["censored"].as_f64().unwrap();
        let retained = point["retained"].as_f64().unwrap();
        let threshold = pred + TRUE_SIGMA * point["threshold"].as_f64().unwrap();
        // scipy's own truncated moments, mapped onto this plan's scale.
        let scipy_mean = pred + TRUE_SIGMA * point["truncated_mean"].as_f64().unwrap();
        let scipy_variance =
            TRUE_SIGMA * TRUE_SIGMA * point["reported_mean_variance"].as_f64().unwrap();

        let mut nll_error = 0.0_f64;
        let mut moment_error = 0.0_f64;
        for probe in point["probes"].as_array().unwrap() {
            let reported = pred + TRUE_SIGMA * probe["reported_mean"].as_f64().unwrap();
            let population = truncated_record_population(n, censored, threshold, reported);
            let predictions = mantra_engine::simulate_subject(
                &plan,
                &population.subjects[0],
                &eta,
                Default::default(),
            )
            .unwrap();
            let produced = mantra_engine::observation_nll_for_plan(&predictions, &plan).unwrap();
            let expected = probe["count_nll"].as_f64().unwrap()
                + probe["mean_nll"].as_f64().unwrap()
                + jacobian;
            nll_error = nll_error.max((produced - expected).abs());
            let record = predictions[0].likelihood_record();
            let (mean, variance) = plan
                .endpoint_residual(0)
                .summary_moments(predictions[0].prediction, &record)
                .expect("the composite declares its summary moments");
            moment_error = moment_error
                .max(((mean - scipy_mean) / scipy_mean).abs())
                .max(((variance - scipy_variance) / scipy_variance).abs());
        }
        worst_nll = worst_nll.max(nll_error);
        worst_moment = worst_moment.max(moment_error);
        points.push(json!({
            "censored_fraction": point["censored_fraction"],
            "retained": retained,
            "n": n,
            "censored": censored,
            "nll_absolute_error": nll_error,
            "moment_relative_error": moment_error,
        }));
    }
    json!({
        "fixture": "validation/mbma/fixtures/clt_grid.json",
        "generator": grid["generator"],
        "scipy": grid["scipy"],
        "draws": grid["draws"],
        "prediction": pred,
        "sigma": TRUE_SIGMA,
        "points": points,
        "max_nll_absolute_error": worst_nll,
        "max_moment_relative_error": worst_moment,
    })
}

fn main() {
    let recovery = vec![
        recovery_row(
            "mbma_truncated_summary",
            false,
            truncated_likelihood(),
            Shape::TruncatedMean,
            &RECOVERY_SEEDS,
        ),
        recovery_row(
            "sample_size_scaled (naive control)",
            true,
            naive_likelihood(),
            Shape::TruncatedMean,
            &RECOVERY_SEEDS,
        ),
        recovery_row(
            "mbma_truncated_summary (small samples)",
            false,
            truncated_likelihood(),
            Shape::SmallTruncatedMean,
            &SMALL_SEEDS,
        ),
        recovery_row(
            "mbma_order_statistic_summary",
            false,
            order_statistic_likelihood(),
            Shape::Quartiles,
            &QUARTILE_SEEDS,
        ),
        recovery_row(
            "mean + SD as two terms",
            false,
            mean_and_sd_likelihood(),
            Shape::Quartiles,
            &TERM_SEEDS,
        ),
    ];
    let evidence = json!({
        "truth": {"cl": TRUE_CL, "v": TRUE_V, "sigma": TRUE_SIGMA},
        "recovery": recovery,
        "truncated_moments": truncated_moment_grid(),
        "order_statistics": order_statistic_evidence(),
        "clt_grid": clt_grid_agreement(),
    });
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../validation/mbma/reports/evidence.json");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(
        &path,
        serde_json::to_string_pretty(&evidence).unwrap() + "\n",
    )
    .unwrap();
    let rows = evidence["recovery"].as_array().unwrap();
    println!(
        "wrote {} ({} recovery rows, {} moment grid points, {} normalization points)",
        path.display(),
        rows.len(),
        evidence["truncated_moments"].as_array().unwrap().len(),
        evidence["order_statistics"]["normalization"]
            .as_array()
            .unwrap()
            .len()
    );
    for row in rows {
        println!(
            "  {:<36} sigma {:.4} ({:+.1}%)  CL {:.3} ({:+.1}%)  {}/{} converged",
            row["label"].as_str().unwrap(),
            row["sigma_median"].as_f64().unwrap(),
            100.0 * row["sigma_relative_error"].as_f64().unwrap(),
            row["cl_median"].as_f64().unwrap(),
            100.0 * row["cl_relative_error"].as_f64().unwrap(),
            row["converged"].as_u64().unwrap(),
            row["fits"].as_u64().unwrap(),
        );
    }
}

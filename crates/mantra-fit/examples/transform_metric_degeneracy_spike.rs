//! Issue #190 research spike: is the default `rtr` optimizer's stall on every
//! `random_effect_transforms`-declared model caused by the eta=0 fixed-effect metric block being
//! structurally blind to the transform's shape parameters?
//!
//! Pre-registered predictions and the full write-up live in
//! `validation/random_effect_transforms/metric_degeneracy/README.md`. On-demand only
//! (`just transform-metric-spike`), not part of `just validation` — the declared-fixture fit grid
//! takes tens of minutes, matching this repo's other `*_spike`/`*_ablation` examples.
//!
//! Three sections, all written to one JSON report:
//! 1. **Metric rank at the start point** — for issue #110's five declared-transform truth-recovery
//!    fixtures (at the exact perturbed starts that study fits from), its three identity controls,
//!    and a regression set of ordinary fixtures: the eta=0 expected-FIM fixed block and the
//!    conditional-mode Gauss-Newton fixed block, each summarized by
//!    `fixed_effect_metric_rank_diagnostic` (exactly what `FixedEffectMetric::Auto` thresholds),
//!    plus the share of the fixed-block natural-gradient direction `G⁻¹∇f` that lands on shape
//!    coordinates under each metric.
//! 2. **Cross-optimizer grid** — every `OptimizerKind` from the identical start, budget, and
//!    `capture_subject_failures` policy, under the default fixed block; then the four
//!    Fisher-metric optimizers again under `ConditionalGaussNewton` and `Auto`.
//! 3. **Auto bitwise invariance** — `rtr` default vs `rtr` + `Auto` on regression fixtures, which
//!    must agree bit for bit wherever the eta=0 block has full numerical rank.
//!
//! The recorded report includes a `heavy_tail` fixture; that kind was removed afterwards (issue
//! #190 RQ3), so a rerun covers the other four declared kinds only.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::evaluate_population;
use mantra_fit::{
    fit_with_optimizer, fixed_effect_metric_rank_diagnostic, FitConfig, FitResult,
    FixedEffectMetric, OptimizerKind,
};
use mantra_information::{
    conditional_gauss_newton_at_modes_decomposition, expected_fim_eta_zero,
    population_laplace_nll_implicit_function_theorem_closure,
};
use mantra_manifolds::symmetric_eigenvalues;
use mantra_model::{cholesky, load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_types::{Result, SubjectId};
use serde_json::{json, Value};

const RIDGE: f64 = 1e-6;

struct Args {
    max_iterations: usize,
    only: Option<String>,
    skip_grid: bool,
    output: PathBuf,
}

fn parse_args(root: &Path) -> Args {
    let mut args = Args {
        max_iterations: 150,
        only: None,
        skip_grid: false,
        output: root.join(
            "validation/random_effect_transforms/metric_degeneracy/reports/transform_metric_degeneracy_spike.json",
        ),
    };
    let argv: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < argv.len() {
        match argv[i].as_str() {
            "--max-iterations" => {
                args.max_iterations = argv[i + 1].parse().expect("integer");
                i += 2;
            }
            "--only" => {
                args.only = Some(argv[i + 1].clone());
                i += 2;
            }
            "--skip-grid" => {
                args.skip_grid = true;
                i += 1;
            }
            "--output" => {
                args.output = PathBuf::from(&argv[i + 1]);
                i += 2;
            }
            other => panic!("unknown argument {other}"),
        }
    }
    args
}

struct Fixture {
    name: String,
    group: &'static str,
    /// Fixed-effect ids that are declared transform shape parameters (empty for controls).
    shape_parameters: Vec<String>,
    plan: ExecutableModelPlan,
    population: SegmentedPopulation,
}

fn load(root: &Path, model: &str, events: &str) -> (ExecutableModelPlan, SegmentedPopulation) {
    let plan = load_model_package(&fs::read(root.join(model)).expect(model))
        .expect("valid model package")
        .package
        .compile()
        .expect("compiles");
    let document = load_event_document(&fs::read(root.join(events)).expect(events))
        .expect("valid events")
        .document;
    (plan, compile_event_document(&document).expect("compiles"))
}

fn fixtures(root: &Path) -> Vec<Fixture> {
    let transforms = "validation/random_effect_transforms";
    let mut out = Vec::new();
    for (scenario, kind, shapes) in [
        (
            "shash_skew_and_kurtosis",
            "shash",
            &["EPSILON", "DELTA"][..],
        ),
        ("shash_skew_and_kurtosis", "tukey_g_h", &["G", "H"][..]),
        ("shash_kurtosis_only", "heavy_tail_t_dist", &["DF"][..]),
        ("shash_skew_only", "box_cox", &["LAMBDA"][..]),
    ] {
        let (plan, population) = load(
            root,
            &format!("{transforms}/reports/{scenario}.declared_{kind}.perturbed_start.model.json"),
            &format!("{transforms}/fixtures/{scenario}.events.json"),
        );
        out.push(Fixture {
            name: format!("{scenario}.declared_{kind}"),
            group: "declared_transform",
            shape_parameters: shapes.iter().map(|s| format!("ETA_CL_{s}")).collect(),
            plan,
            population,
        });
    }
    for scenario in [
        "shash_skew_and_kurtosis",
        "shash_kurtosis_only",
        "shash_skew_only",
    ] {
        let (plan, population) = load(
            root,
            &format!("{transforms}/fixtures/{scenario}.identity.model.json"),
            &format!("{transforms}/fixtures/{scenario}.events.json"),
        );
        out.push(Fixture {
            name: format!("{scenario}.identity"),
            group: "identity_control",
            shape_parameters: Vec::new(),
            plan,
            population,
        });
    }
    let scaling = "validation/optimizer_scaling/fixtures";
    for tier in [
        "tier1_1cmt_add",
        "tier2_1cmt_comb",
        "tier3_1cmt_full_iiv",
        "tier4_2cmt_mammillary",
        "tier5_3cmt_mammillary",
    ] {
        let (plan, population) = load(
            root,
            &format!("{scaling}/{tier}_initial.model.json"),
            &format!("{scaling}/{tier}.events.json"),
        );
        out.push(Fixture {
            name: tier.into(),
            group: "regression",
            shape_parameters: Vec::new(),
            plan,
            population,
        });
    }
    for (name, model, events) in [
        (
            "simple_population",
            "validation/basic/fixtures/simple_initial.model.json",
            "validation/basic/fixtures/simple_population.events.json",
        ),
        (
            "mixed_domain_chart",
            "validation/geometric_uncertainty/fixtures/mixed_domain_initial.model.json",
            "validation/geometric_uncertainty/fixtures/population.events.json",
        ),
    ] {
        let (plan, population) = load(root, model, events);
        out.push(Fixture {
            name: name.into(),
            group: "regression",
            shape_parameters: Vec::new(),
            plan,
            population,
        });
    }
    out
}

/// `capture_subject_failures` with retries, exactly the CLI's `--capture-failures` default that
/// issue #110's truth-recovery study fits with.
fn policy() -> RuntimePolicy {
    RuntimePolicy {
        capture_subject_failures: true,
        retry_captured_subjects: true,
        ..RuntimePolicy::default()
    }
}

fn correlation(values: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
    let n = values.len();
    let scale: Vec<f64> = (0..n).map(|i| values[i][i].sqrt()).collect();
    if scale.iter().any(|s| !(s.is_finite() && *s > 0.0)) {
        return None;
    }
    Some(
        (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| values[i][j] / (scale[i] * scale[j]))
                    .collect()
            })
            .collect(),
    )
}

/// Fixed-block natural-gradient direction `(G + ridge)⁻¹ g` under the same relative ridge
/// `assemble_metric` applies, and the share of its squared norm on the shape coordinates.
fn shape_share_of_natural_gradient(
    metric: &[Vec<f64>],
    gradient: &[f64],
    shape_indices: &[usize],
) -> Result<f64> {
    let mut regularized = metric.to_vec();
    for (i, row) in regularized.iter_mut().enumerate() {
        row[i] += RIDGE * row[i].abs().max(1.0);
    }
    let lower = cholesky(&regularized)?;
    let direction = mantra_engine::solve_cholesky(&lower, gradient)?;
    let total: f64 = direction.iter().map(|d| d * d).sum();
    let shape: f64 = shape_indices
        .iter()
        .map(|&i| direction[i] * direction[i])
        .sum();
    Ok(if total > 0.0 { shape / total } else { 0.0 })
}

fn metric_summary(
    labels: &[String],
    values: &[Vec<f64>],
    gradient: Option<&[f64]>,
    shape_indices: &[usize],
) -> Value {
    let rank = fixed_effect_metric_rank_diagnostic(values);
    let correlation_eigenvalues = correlation(values)
        .and_then(|c| symmetric_eigenvalues(&c).ok())
        .map(|mut e| {
            e.sort_by(|a, b| a.partial_cmp(b).unwrap());
            e
        });
    let shape_share = gradient.map(|g| {
        shape_share_of_natural_gradient(values, g, shape_indices)
            .map(|s| json!(s))
            .unwrap_or_else(|e| json!(format!("error: {e}")))
    });
    json!({
        "parameters": labels,
        "diagonal": (0..values.len()).map(|i| values[i][i]).collect::<Vec<_>>(),
        "min_relative_diagonal": rank.min_relative_diagonal,
        "min_correlation_pivot": rank.min_correlation_pivot,
        "auto_would_switch": mantra_fit::fixed_effect_metric_is_degenerate(values),
        "correlation_eigenvalues": correlation_eigenvalues,
        "correlation": correlation(values),
        "natural_gradient_shape_share": shape_share,
    })
}

fn start_point_metrics(fixture: &Fixture) -> Value {
    let policy = policy();
    let step = FitConfig::default().finite_difference_step;
    let plan = &fixture.plan;
    let labels = plan.fixed_coordinate_labels();
    let shape_indices: Vec<usize> = plan
        .fixed_parameter_ids
        .iter()
        .enumerate()
        .filter(|(_, id)| fixture.shape_parameters.contains(&id.0))
        .map(|(i, _)| i)
        .collect();
    let p = plan.fixed_parameter_ids.len();
    let gradient = population_laplace_nll_implicit_function_theorem_closure(
        plan,
        &fixture.population,
        &policy,
    )
    .map(|(gradient, _)| gradient.gradient.values[..p].to_vec());

    let eta_zero =
        expected_fim_eta_zero(plan, &fixture.population, step, policy.generic_ode_solver)
            .map(|info| info.values);
    let evaluation = evaluate_population(plan, &fixture.population, &policy);
    let gauss_newton = evaluation
        .as_ref()
        .map_err(|e| e.to_string())
        .and_then(|evaluation| {
            let modes: BTreeMap<SubjectId, Vec<f64>> = evaluation
                .subjects
                .iter()
                .map(|s| (s.subject.clone(), s.eta.clone()))
                .collect();
            let with_modes = fixture
                .population
                .filter_subjects(|s| modes.contains_key(&s.subject));
            conditional_gauss_newton_at_modes_decomposition(
                plan,
                &with_modes,
                &modes,
                step,
                policy.generic_ode_solver,
            )
            .map(|d| d.information.values)
            .map_err(|e| e.to_string())
        });
    let failed = evaluation.as_ref().map(|e| e.failed_subjects).ok();
    let failed_ids: Vec<String> = evaluation
        .as_ref()
        .map(|e| e.failures.iter().map(|f| f.subject.0.clone()).collect())
        .unwrap_or_default();
    json!({
        "shape_parameters": fixture.shape_parameters,
        "start_failed_subjects": failed,
        "start_failed_subject_ids": failed_ids,
        "gradient_error": gradient.as_ref().err().map(|e| e.to_string()),
        "eta_zero_expected_fim": match &eta_zero {
            Ok(values) => metric_summary(&labels, values, gradient.as_deref().ok(), &shape_indices),
            Err(e) => json!({"error": e.to_string()}),
        },
        "conditional_gauss_newton_at_modes": match &gauss_newton {
            Ok(values) => metric_summary(&labels, values, gradient.as_deref().ok(), &shape_indices),
            Err(e) => json!({"error": e}),
        },
    })
}

fn optimizer_name(kind: OptimizerKind) -> &'static str {
    match kind {
        OptimizerKind::NaturalGradient => "natural-gradient",
        OptimizerKind::Fisher => "fisher",
        OptimizerKind::Euclidean => "euclidean",
        OptimizerKind::Bfgs => "bfgs",
        OptimizerKind::Lbfgs => "lbfgs",
        OptimizerKind::Rbfgs => "rbfgs",
        OptimizerKind::Rtr => "rtr",
        OptimizerKind::JointSimultaneous => "joint-simultaneous",
    }
}

fn metric_name(metric: FixedEffectMetric) -> &'static str {
    match metric {
        FixedEffectMetric::EtaZeroExpected => "eta-zero",
        FixedEffectMetric::ConditionalGaussNewton => "conditional-gauss-newton",
        FixedEffectMetric::Auto => "auto",
    }
}

fn fit_summary(fixture: &Fixture, result: &Result<FitResult>, wall_seconds: f64) -> Value {
    match result {
        Err(error) => json!({"error": error.to_string(), "wall_seconds": wall_seconds}),
        Ok(fit) => {
            let attempted: Vec<_> = fit
                .iterations
                .iter()
                .filter_map(|it| it.used_curvature_fallback)
                .collect();
            let fallback_fraction = (!attempted.is_empty()).then(|| {
                attempted.iter().filter(|used| **used).count() as f64 / attempted.len() as f64
            });
            let parameters: BTreeMap<String, f64> = fit
                .model
                .parameters
                .iter()
                .filter(|p| {
                    fixture.shape_parameters.contains(&p.id.0)
                        || ["CL", "V", "Ka", "LOG_CL"].contains(&p.id.0.as_str())
                })
                .map(|p| (p.id.0.clone(), p.value))
                .collect();
            json!({
                "objective": fit.objective,
                "converged": fit.converged,
                "iterations": fit.iterations.len(),
                "accepted_steps": fit.iterations.iter().filter(|it| it.step > 0.0).count(),
                "curvature_fallback_fraction": fallback_fraction,
                "failed_subjects": fit.population_evaluation.failed_subjects,
                "parameters": parameters,
                "auto_switch_diagnostics": fit
                    .boundary_diagnostics
                    .iter()
                    .filter(|d| d.contains("fixed_effect_metric = Auto"))
                    .collect::<Vec<_>>(),
                "metric": fit.metric,
                "wall_seconds": wall_seconds,
            })
        }
    }
}

fn run_fit(
    fixture: &Fixture,
    optimizer: OptimizerKind,
    metric: FixedEffectMetric,
    max_iterations: usize,
) -> (Result<FitResult>, f64) {
    let config = FitConfig {
        max_iterations,
        fixed_effect_metric: metric,
        ..FitConfig::default()
    };
    let start = Instant::now();
    let result = fit_with_optimizer(
        optimizer,
        &fixture.plan,
        &fixture.population,
        &policy(),
        &config,
    );
    (result, start.elapsed().as_secs_f64())
}

fn write(output: &Path, report: &Value) {
    fs::create_dir_all(output.parent().unwrap()).unwrap();
    fs::write(output, serde_json::to_string_pretty(report).unwrap()).unwrap();
}

fn main() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let args = parse_args(&root);
    let fixtures: Vec<Fixture> = fixtures(&root)
        .into_iter()
        .filter(|f| args.only.as_ref().is_none_or(|only| f.name.contains(only)))
        .collect();

    let mut report = json!({
        "issue": 190,
        "max_iterations": args.max_iterations,
        "metric_ridge": RIDGE,
        "auto_pivot_floor": mantra_fit::AUTO_FIXED_EFFECT_METRIC_PIVOT_FLOOR,
        "start_point_metrics": {},
        "optimizer_grid": {},
        "auto_bitwise_invariance": {},
    });

    for fixture in &fixtures {
        eprintln!("[metrics] {}", fixture.name);
        let mut entry = start_point_metrics(fixture);
        entry["group"] = json!(fixture.group);
        report["start_point_metrics"][&fixture.name] = entry;
    }
    write(&args.output, &report);

    let fisher_group = [
        OptimizerKind::Rtr,
        OptimizerKind::Rbfgs,
        OptimizerKind::NaturalGradient,
        OptimizerKind::Fisher,
    ];
    let all = [
        OptimizerKind::Rtr,
        OptimizerKind::Rbfgs,
        OptimizerKind::NaturalGradient,
        OptimizerKind::Fisher,
        OptimizerKind::Bfgs,
        OptimizerKind::Lbfgs,
        OptimizerKind::Euclidean,
        OptimizerKind::JointSimultaneous,
    ];
    if !args.skip_grid {
        for fixture in fixtures.iter().filter(|f| f.group != "regression") {
            // Optimizers without a Fisher-type fixed block run at the config default (a non-default
            // fixed-effect metric is rejected for them) and are keyed `no-fixed-block`.
            let mut runs: Vec<(OptimizerKind, FixedEffectMetric)> = Vec::new();
            if fixture.group == "declared_transform" {
                runs.extend(all.iter().map(|&o| {
                    if fisher_group.contains(&o) {
                        (o, FixedEffectMetric::EtaZeroExpected)
                    } else {
                        (o, FixedEffectMetric::default())
                    }
                }));
                for metric in [
                    FixedEffectMetric::ConditionalGaussNewton,
                    FixedEffectMetric::Auto,
                ] {
                    runs.extend(fisher_group.iter().map(|&o| (o, metric)));
                }
            } else {
                runs.push((OptimizerKind::Rtr, FixedEffectMetric::EtaZeroExpected));
                runs.push((OptimizerKind::Lbfgs, FixedEffectMetric::default()));
                runs.push((OptimizerKind::Rtr, FixedEffectMetric::Auto));
            }
            for (optimizer, metric) in runs {
                let block = if fisher_group.contains(&optimizer) {
                    metric_name(metric)
                } else {
                    "no-fixed-block"
                };
                let key = format!("{}/{block}", optimizer_name(optimizer));
                eprintln!("[fit] {} {key}", fixture.name);
                let (result, wall) = run_fit(fixture, optimizer, metric, args.max_iterations);
                let summary = fit_summary(fixture, &result, wall);
                eprintln!(
                    "      objective={} converged={} fallback={} ({wall:.1}s)",
                    summary["objective"],
                    summary["converged"],
                    summary["curvature_fallback_fraction"]
                );
                report["optimizer_grid"][&fixture.name][&key] = summary;
                write(&args.output, &report);
            }
        }
    }

    for fixture in fixtures.iter().filter(|f| {
        f.group == "regression"
            && ["tier1_1cmt_add", "simple_population", "mixed_domain_chart"]
                .contains(&f.name.as_str())
    }) {
        eprintln!("[bitwise] {}", fixture.name);
        let (default, _) = run_fit(
            fixture,
            OptimizerKind::Rtr,
            FixedEffectMetric::EtaZeroExpected,
            8,
        );
        let (auto, _) = run_fit(fixture, OptimizerKind::Rtr, FixedEffectMetric::Auto, 8);
        let entry = match (&default, &auto) {
            (Ok(default), Ok(auto)) => json!({
                "objective_default": default.objective,
                "objective_auto": auto.objective,
                "objectives_bitwise_equal": default.objective.to_bits() == auto.objective.to_bits(),
                "models_equal": default.model == auto.model,
                "traces_equal": default.iterations == auto.iterations,
                "auto_switched": auto.boundary_diagnostics.iter().any(|d| d.contains("fixed_effect_metric = Auto")),
            }),
            _ => json!({
                "default_error": default.as_ref().err().map(|e| e.to_string()),
                "auto_error": auto.as_ref().err().map(|e| e.to_string()),
            }),
        };
        report["auto_bitwise_invariance"][&fixture.name] = entry;
        write(&args.output, &report);
    }
    eprintln!("wrote {}", args.output.display());
}

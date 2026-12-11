//! Issue #404 Stage A: two candidate objectives for subjects whose conditional distribution of
//! the random effects has two modes, measured where the hidden-chain studies' fits stall.
//!
//! The stalled fits are #385's seed 2 (five-node `AdaptiveGaussHermiteContinuous` on the
//! prior-floored anchor) and #386's seeds 2 and 4 (`LaplaceContinuous`). Each is rerun with its
//! study's settings, and its population objective is sliced through the stall point along the
//! negative gradient of the declared objective. Central differences give that gradient in the
//! chart of the free fixed coordinates, the free residual log coordinates and Omega's
//! log-Cholesky entries. The slice's points crowd towards the stall point (`t = T s |s|`, with
//! `s` uniform on `[-1, 1]`).
//!
//! Five integrals give a subject's term, `-ln ∫ p(y | eta) N(eta; 0, Omega) d eta`, all in the
//! prior-whitened coordinates `w` (`eta = L w`, with `L` Omega's Cholesky factor):
//!
//! - **declared**: the study's objective. Its mode searches are warm-started along the slice from
//!   the stall point outward (the path an optimizer walks), and also run cold at every point.
//! - **reference**: the trapezoid rule on a square grid over `±8` in `w`. It is value only and
//!   reads no mode. Its step is checked against half of it at the stall point.
//! - **prior grid** (`n`): the `n x n` Gauss-Hermite rule of the prior, with nodes fixed in `w`.
//!   This is the mode-free candidate.
//! - **two-mode AGQ**: a 5 x 5 prior-floored grid at each local minimum of the joint objective
//!   `-ln p(y | L w) + |w|^2 / 2`, combined by the balance heuristic. Each mode's weight is
//!   proportional to its floored Laplace mass. The minima are found on the reference grid and
//!   refined by Newton steps on finite differences.
//! - **one-mode AGQ**: the same grid at the lowest mode alone (what #392's lower mode gives).
//!
//! The candidates are value-only prototypes for the owner's decision, not production code. Both
//! studies have `q = 2`.
//!
//! At the stall point every subject's term is computed by every integral; this is the accuracy
//! table. Along the slice, the population totals are computed under the declared objective and
//! the prior grid, and the subjects the fit names have their terms computed by every integral.
//!
//! Writes `validation/multimodal_conditionals/reports/multimodal_conditional_slices.json`, or
//! `..._smoke.json` under `--smoke`. The smoke run takes the #385 case at its generating point,
//! with no fit, and a coarse grid. `--reuse` takes the stall points from the report already
//! written instead of refitting.
//!
//! `cargo run --release -p mantra-fit --example multimodal_conditional_slices [--smoke] [--reuse]`.
#[path = "../tests/support/logit_chain.rs"]
mod logit_chain;
#[path = "../tests/support/shared_chain.rs"]
mod shared_chain;

use mantra_data::{SegmentedPopulation, SubjectEvents};
use mantra_engine::{
    evaluate_population_with_approximation, observation_nll_for_plan, simulate_subject,
    PopulationEvaluation, SubjectModeCache,
};
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_model::{ExecutableModelPlan, GridAnchor, MarginalApproximation, RuntimePolicy};
use mantra_types::math::{exp, ln, log_sum_exp};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

const LN_2PI: f64 = 1.837_877_066_409_345_5;
/// The random-effect dimension both studies declare.
const Q: usize = 2;
/// The reference grid's half-width in prior standard deviations.
const BOUND: f64 = 8.0;
/// The two-mode and one-mode grids' nodes per dimension.
const AGQ_NODES: usize = 5;
/// A grid minimum within this many nats of the lowest is a mode.
const MODE_DEPTH: f64 = 25.0;
/// The finite-difference step of the mode refinement, in `w`.
const FD_STEP: f64 = 1e-4;
/// The finite-difference step of the slice direction, in chart units.
const DIRECTION_STEP: f64 = 1e-4;

static NLL_EVALUATIONS: AtomicU64 = AtomicU64::new(0);
static NLL_FAILURES: AtomicU64 = AtomicU64::new(0);

struct Settings {
    smoke: bool,
    reuse: bool,
    points: usize,
    half_width: f64,
    reference_step: f64,
    prior_grid_nodes: Vec<usize>,
    population_prior_grid_nodes: usize,
    center_subjects: Option<usize>,
}

impl Settings {
    fn from_args() -> Self {
        let args: Vec<String> = std::env::args().skip(1).collect();
        let smoke = args.iter().any(|a| a == "--smoke");
        let reuse = args.iter().any(|a| a == "--reuse");
        if smoke {
            Settings {
                smoke,
                reuse,
                points: 9,
                half_width: 0.05,
                reference_step: 0.25,
                prior_grid_nodes: vec![10, 20],
                population_prior_grid_nodes: 10,
                center_subjects: Some(20),
            }
        } else {
            Settings {
                smoke,
                reuse,
                points: 41,
                half_width: 0.05,
                reference_step: 0.2,
                prior_grid_nodes: vec![10, 20, 30, 50],
                population_prior_grid_nodes: 20,
                center_subjects: None,
            }
        }
    }

    fn report_path(&self) -> std::path::PathBuf {
        let stem = if self.smoke {
            "multimodal_conditional_slices_smoke"
        } else {
            "multimodal_conditional_slices"
        };
        std::path::Path::new("validation/multimodal_conditionals/reports")
            .join(format!("{stem}.json"))
    }
}

struct Case {
    name: &'static str,
    issue: u64,
    seed: u64,
    start: ExecutableModelPlan,
    truth: ExecutableModelPlan,
    population: SegmentedPopulation,
    declared: MarginalApproximation,
    policy: RuntimePolicy,
}

fn cases(settings: &Settings) -> Vec<Case> {
    let mut cases = Vec::new();
    let truth = logit_chain::plan(true, true);
    cases.push(Case {
        name: "expression_logits_seed_2",
        issue: 385,
        seed: 2,
        start: logit_chain::perturbed(&truth),
        population: logit_chain::simulated(&truth, 200, 2),
        truth,
        declared: MarginalApproximation::AdaptiveGaussHermiteContinuous {
            nodes_per_dimension: NonZeroUsize::new(5).unwrap(),
            grid_factor: Default::default(),
            anchor: GridAnchor::PriorFloored,
        },
        policy: RuntimePolicy {
            eta_tolerance: 1e-9,
            ..RuntimePolicy::default()
        },
    });
    if settings.smoke {
        return cases;
    }
    for seed in [2, 4] {
        let truth = shared_chain::plan(true);
        cases.push(Case {
            name: if seed == 2 {
                "shared_chain_seed_2"
            } else {
                "shared_chain_seed_4"
            },
            issue: 386,
            seed,
            start: shared_chain::perturbed(&truth),
            population: shared_chain::simulated(&truth, 120, seed),
            truth,
            declared: MarginalApproximation::LaplaceContinuous,
            policy: RuntimePolicy::default(),
        });
    }
    cases
}

/// `f(0..n)` on every available thread, in index order.
fn par_map<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let threads = std::thread::available_parallelism()
        .map_or(1, |t| t.get())
        .min(n.max(1));
    let chunk = n.div_ceil(threads.max(1)).max(1);
    let f = &f;
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..n)
            .step_by(chunk)
            .map(|lo| scope.spawn(move || (lo..(lo + chunk).min(n)).map(f).collect::<Vec<T>>()))
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect()
    })
}

/// One subject's observation NLL as a function of `w`, at one population point.
struct Subject<'a> {
    events: &'a SubjectEvents,
    plan: ExecutableModelPlan,
    lower: Vec<Vec<f64>>,
    policy: &'a RuntimePolicy,
}

impl<'a> Subject<'a> {
    fn new(
        plan: &ExecutableModelPlan,
        events: &'a SubjectEvents,
        policy: &'a RuntimePolicy,
    ) -> Self {
        let bound = mantra_engine::covariates::bind_subject_covariates(plan, events)
            .unwrap()
            .unwrap_or_else(|| plan.clone());
        let lower = mantra_model::cholesky(&plan.omega).unwrap();
        assert_eq!(lower.len(), Q);
        Subject {
            events,
            plan: bound,
            lower,
            policy,
        }
    }

    /// `-ln p(y | L w)`; a failed solve is `+inf` (no mass) and counted.
    fn nll(&self, w: &[f64]) -> f64 {
        NLL_EVALUATIONS.fetch_add(1, Ordering::Relaxed);
        let eta: Vec<f64> = (0..Q)
            .map(|i| (0..=i).map(|j| self.lower[i][j] * w[j]).sum())
            .collect();
        let value = simulate_subject(
            &self.plan,
            self.events,
            &eta,
            self.policy.generic_ode_solver,
        )
        .and_then(|predictions| observation_nll_for_plan(&predictions, &self.plan));
        match value {
            Ok(v) if v.is_finite() => v,
            _ => {
                NLL_FAILURES.fetch_add(1, Ordering::Relaxed);
                f64::INFINITY
            }
        }
    }

    /// The joint objective in `w`.
    fn joint(&self, w: &[f64]) -> f64 {
        self.nll(w) + 0.5 * (w[0] * w[0] + w[1] * w[1])
    }
}

/// The joint objective on the reference grid, row-major (`w0` outer).
struct Grid {
    step: f64,
    side: usize,
    joint: Vec<f64>,
}

impl Grid {
    fn new(subject: &Subject, step: f64, parallel: bool) -> Self {
        let side = (2.0 * BOUND / step).round() as usize + 1;
        let at = |k: usize| -BOUND + step * k as f64;
        let row = |i: usize| {
            (0..side)
                .map(|j| subject.joint(&[at(i), at(j)]))
                .collect::<Vec<_>>()
        };
        let rows: Vec<Vec<f64>> = if parallel {
            par_map(side, row)
        } else {
            (0..side).map(row).collect()
        };
        Grid {
            step,
            side,
            joint: rows.concat(),
        }
    }

    fn at(&self, k: usize) -> f64 {
        -BOUND + self.step * k as f64
    }

    /// `-ln p(y)` by the trapezoid rule, and the share of the mass on the grid's edge (which the
    /// rule weights in full rather than by half: the share says whether that matters).
    fn reference(&self) -> (f64, f64) {
        let terms: Vec<f64> = self.joint.iter().map(|f| -f).collect();
        let total = log_sum_exp(&terms);
        let edge: Vec<f64> = (0..self.side * self.side)
            .filter(|&k| {
                let (i, j) = (k / self.side, k % self.side);
                i == 0 || j == 0 || i + 1 == self.side || j + 1 == self.side
            })
            .map(|k| terms[k])
            .collect();
        let value = -(total + 2.0 * ln(self.step) - LN_2PI);
        (value, exp(log_sum_exp(&edge) - total))
    }

    /// The grid's strict local minima within `MODE_DEPTH` of its lowest point.
    fn minima(&self) -> Vec<[f64; 2]> {
        let n = self.side;
        let lowest = self.joint.iter().copied().fold(f64::INFINITY, f64::min);
        let mut out = Vec::new();
        for i in 1..n - 1 {
            for j in 1..n - 1 {
                let f = self.joint[i * n + j];
                if f > lowest + MODE_DEPTH {
                    continue;
                }
                let mut minimum = true;
                for di in [-1i64, 0, 1] {
                    for dj in [-1i64, 0, 1] {
                        if di == 0 && dj == 0 {
                            continue;
                        }
                        let k = (i as i64 + di) as usize * n + (j as i64 + dj) as usize;
                        if self.joint[k] <= f {
                            minimum = false;
                        }
                    }
                }
                if minimum {
                    out.push([self.at(i), self.at(j)]);
                }
            }
        }
        out
    }
}

/// The joint objective's value, gradient and Hessian at `w` by central differences.
fn derivatives(subject: &Subject, w: [f64; 2]) -> (f64, [f64; 2], [[f64; 2]; 2]) {
    let h = FD_STEP;
    let f = |a: f64, b: f64| subject.joint(&[w[0] + a, w[1] + b]);
    let f0 = f(0.0, 0.0);
    let (fp0, fm0, f0p, f0m) = (f(h, 0.0), f(-h, 0.0), f(0.0, h), f(0.0, -h));
    let (fpp, fpm, fmp, fmm) = (f(h, h), f(h, -h), f(-h, h), f(-h, -h));
    let gradient = [(fp0 - fm0) / (2.0 * h), (f0p - f0m) / (2.0 * h)];
    let h00 = (fp0 - 2.0 * f0 + fm0) / (h * h);
    let h11 = (f0p - 2.0 * f0 + f0m) / (h * h);
    let h01 = (fpp - fpm - fmp + fmm) / (4.0 * h * h);
    (f0, gradient, [[h00, h01], [h01, h11]])
}

/// A grid minimum refined by damped Newton steps; `None` if it does not settle.
fn refine(subject: &Subject, start: [f64; 2]) -> Option<([f64; 2], f64, [[f64; 2]; 2])> {
    let mut w = start;
    for _ in 0..40 {
        let (f, g, h) = derivatives(subject, w);
        let det = h[0][0] * h[1][1] - h[0][1] * h[0][1];
        if !(det > 0.0 && h[0][0] > 0.0) || !f.is_finite() {
            return None;
        }
        let step = [
            (h[1][1] * g[0] - h[0][1] * g[1]) / det,
            (h[0][0] * g[1] - h[0][1] * g[0]) / det,
        ];
        let mut scale = 1.0;
        let mut moved = false;
        for _ in 0..30 {
            let next = [w[0] - scale * step[0], w[1] - scale * step[1]];
            if subject.joint(&next) <= f {
                w = next;
                moved = true;
                break;
            }
            scale *= 0.5;
        }
        let size = (step[0] * step[0] + step[1] * step[1]).sqrt() * scale;
        if !moved || size < 1e-9 {
            let (f, g, h) = derivatives(subject, w);
            let det = h[0][0] * h[1][1] - h[0][1] * h[0][1];
            return (det > 0.0 && (g[0].abs() + g[1].abs()) < 1e-3).then_some((w, f, h));
        }
    }
    None
}

/// One local minimum of the joint objective and its prior-floored grid.
struct Mode {
    at: [f64; 2],
    joint: f64,
    /// `w = at + S z`: `S = V diag(max(lambda, 1)^(-1/2))`.
    scale: [[f64; 2]; 2],
    /// `ln |det S|`.
    log_det: f64,
    /// `S^-1 = diag(max(lambda, 1)^(1/2)) V^T`.
    inverse: [[f64; 2]; 2],
}

fn modes(subject: &Subject, grid: &Grid) -> Vec<Mode> {
    let mut found: Vec<Mode> = Vec::new();
    for start in grid.minima() {
        let Some((at, joint, hessian)) = refine(subject, start) else {
            continue;
        };
        if found
            .iter()
            .any(|m| ((m.at[0] - at[0]).powi(2) + (m.at[1] - at[1]).powi(2)).sqrt() < 0.05)
        {
            continue;
        }
        let system =
            mantra_model::eigen::symmetric_eigen(&[hessian[0].to_vec(), hessian[1].to_vec()])
                .unwrap();
        let floored: Vec<f64> = system.values.iter().map(|l| l.max(1.0)).collect();
        let v = &system.vectors;
        // Column k of S is v_k / sqrt(lambda_k); row k of S^-1 is sqrt(lambda_k) v_k.
        let scale = [
            [v[0][0] / floored[0].sqrt(), v[1][0] / floored[1].sqrt()],
            [v[0][1] / floored[0].sqrt(), v[1][1] / floored[1].sqrt()],
        ];
        let inverse = [
            [floored[0].sqrt() * v[0][0], floored[0].sqrt() * v[0][1]],
            [floored[1].sqrt() * v[1][0], floored[1].sqrt() * v[1][1]],
        ];
        found.push(Mode {
            at,
            joint,
            scale,
            log_det: -0.5 * (ln(floored[0]) + ln(floored[1])),
            inverse,
        });
    }
    found.sort_by(|a, b| a.joint.total_cmp(&b.joint));
    found
}

fn tensor_rule(order: usize) -> Vec<([f64; 2], f64)> {
    let (nodes, weights) = mantra_model::gauss_hermite::standard_normal_rule(order).unwrap();
    let mut rule = Vec::with_capacity(order * order);
    for i in 0..order {
        for j in 0..order {
            rule.push(([nodes[i], nodes[j]], ln(weights[i]) + ln(weights[j])));
        }
    }
    rule
}

/// The mode-free candidate: `-ln sum_k omega_k p(y | L w_k)`.
fn prior_grid(subject: &Subject, rule: &[([f64; 2], f64)]) -> f64 {
    let terms: Vec<f64> = rule
        .iter()
        .map(|(z, ln_weight)| ln_weight - subject.nll(z))
        .collect();
    -log_sum_exp(&terms)
}

fn node(mode: &Mode, z: &[f64; 2]) -> [f64; 2] {
    [
        mode.at[0] + mode.scale[0][0] * z[0] + mode.scale[0][1] * z[1],
        mode.at[1] + mode.scale[1][0] * z[0] + mode.scale[1][1] * z[1],
    ]
}

/// One mode's floored grid: `-ln |S| sum_k omega_k exp(-f(w_k) + |z_k|^2 / 2)`.
fn one_mode(subject: &Subject, mode: &Mode, rule: &[([f64; 2], f64)]) -> f64 {
    let terms: Vec<f64> = rule
        .iter()
        .map(|(z, ln_weight)| {
            ln_weight - subject.joint(&node(mode, z)) + 0.5 * (z[0] * z[0] + z[1] * z[1])
        })
        .collect();
    -(mode.log_det + log_sum_exp(&terms))
}

/// The balance-heuristic combination of every mode's floored grid.
fn two_mode(subject: &Subject, modes: &[Mode], rule: &[([f64; 2], f64)]) -> f64 {
    let masses: Vec<f64> = modes.iter().map(|m| m.log_det - m.joint).collect();
    let total = log_sum_exp(&masses);
    let ln_pi: Vec<f64> = masses.iter().map(|m| m - total).collect();
    let ln_q_mix = |w: &[f64; 2]| {
        let terms: Vec<f64> = modes
            .iter()
            .zip(&ln_pi)
            .map(|(m, ln_pi)| {
                let d = [w[0] - m.at[0], w[1] - m.at[1]];
                let u = [
                    m.inverse[0][0] * d[0] + m.inverse[0][1] * d[1],
                    m.inverse[1][0] * d[0] + m.inverse[1][1] * d[1],
                ];
                ln_pi - LN_2PI - m.log_det - 0.5 * (u[0] * u[0] + u[1] * u[1])
            })
            .collect();
        log_sum_exp(&terms)
    };
    let mut terms = Vec::new();
    for (mode, ln_pi) in modes.iter().zip(&ln_pi) {
        for (z, ln_weight) in rule {
            let w = node(mode, z);
            terms.push(ln_pi + ln_weight - LN_2PI - subject.joint(&w) - ln_q_mix(&w));
        }
    }
    -log_sum_exp(&terms)
}

/// Every integral of one subject at one point.
struct Terms {
    reference: f64,
    edge_mass: f64,
    prior_grid: BTreeMap<usize, f64>,
    one_mode: Option<f64>,
    two_mode: Option<f64>,
    modes: Vec<Value>,
}

fn terms(subject: &Subject, settings: &Settings, parallel: bool) -> Terms {
    let grid = Grid::new(subject, settings.reference_step, parallel);
    let (reference, edge_mass) = grid.reference();
    let rule = tensor_rule(AGQ_NODES);
    let found = modes(subject, &grid);
    Terms {
        reference,
        edge_mass,
        prior_grid: settings
            .prior_grid_nodes
            .iter()
            .map(|&n| (n, prior_grid(subject, &tensor_rule(n))))
            .collect(),
        one_mode: found.first().map(|m| one_mode(subject, m, &rule)),
        two_mode: (!found.is_empty()).then(|| two_mode(subject, &found, &rule)),
        modes: found
            .iter()
            .map(|m| json!({"w": m.at, "joint": m.joint}))
            .collect(),
    }
}

fn terms_json(t: &Terms) -> Value {
    json!({
        "reference": t.reference,
        "edge_mass": t.edge_mass,
        "prior_grid": t
            .prior_grid
            .iter()
            .map(|(n, v)| (n.to_string(), json!(v)))
            .collect::<serde_json::Map<_, _>>(),
        "one_mode_agq": t.one_mode,
        "two_mode_agq": t.two_mode,
        "modes": t.modes,
    })
}

/// The chart: free fixed coordinates, free residual log coordinates, then the log-Cholesky
/// entries of Omega that are not zero at the stall point.
struct Chart {
    fixed: usize,
    residual: usize,
    cells: Vec<(usize, usize)>,
}

impl Chart {
    fn new(plan: &ExecutableModelPlan) -> Self {
        assert_eq!(plan.omega_free_indices().len(), plan.omega.len());
        let lower = mantra_model::cholesky(&plan.omega).unwrap();
        let mut cells = Vec::new();
        for (i, row) in lower.iter().enumerate() {
            for (j, value) in row.iter().enumerate().take(i + 1) {
                if i == j || *value != 0.0 {
                    cells.push((i, j));
                }
            }
        }
        Chart {
            fixed: plan.free_fixed_coordinates().len(),
            residual: plan.free_residual_log_coordinates().len(),
            cells,
        }
    }

    fn coordinates(&self, plan: &ExecutableModelPlan) -> Vec<f64> {
        let lower = mantra_model::cholesky(&plan.omega).unwrap();
        let mut c = plan.free_fixed_coordinates();
        c.extend(plan.free_residual_log_coordinates());
        c.extend(self.cells.iter().map(
            |&(i, j)| {
                if i == j {
                    ln(lower[i][i])
                } else {
                    lower[i][j]
                }
            },
        ));
        c
    }

    fn plan(&self, base: &ExecutableModelPlan, c: &[f64]) -> ExecutableModelPlan {
        let (fixed, rest) = c.split_at(self.fixed);
        let (residual, cells) = rest.split_at(self.residual);
        let mut lower = vec![vec![0.0; base.omega.len()]; base.omega.len()];
        for (&(i, j), value) in self.cells.iter().zip(cells) {
            lower[i][j] = if i == j { exp(*value) } else { *value };
        }
        base.with_free_population_values(fixed, residual, Some(&lower))
            .unwrap()
    }
}

fn declared(
    case: &Case,
    plan: &ExecutableModelPlan,
    seeds: Option<&SubjectModeCache>,
) -> PopulationEvaluation {
    evaluate_population_with_approximation(
        plan,
        &case.population,
        &case.policy,
        case.declared,
        seeds,
        None,
    )
    .unwrap()
}

fn seeds_of(evaluation: &PopulationEvaluation) -> SubjectModeCache {
    let mut cache = SubjectModeCache::new();
    cache.record_from_population(evaluation);
    cache
}

fn subject_term(evaluation: &PopulationEvaluation, subject: &str) -> f64 {
    evaluation
        .subjects
        .iter()
        .find(|s| s.subject.0 == subject)
        .map_or(f64::NAN, |s| s.laplace_nll)
}

/// The stall point and the subjects the fit names: refitted, reused from the last report, or (in
/// the smoke run) the generating point with the subject #385 named.
fn stall(
    case: &Case,
    settings: &Settings,
    previous: &Value,
) -> (ExecutableModelPlan, Vec<String>, Value) {
    if settings.smoke {
        return (
            case.truth.clone(),
            vec!["s137".into()],
            json!({"refitted": false}),
        );
    }
    if settings.reuse {
        let earlier = previous["cases"]
            .as_array()
            .and_then(|cases| cases.iter().find(|c| c["name"] == case.name))
            .unwrap_or_else(|| panic!("--reuse: no {} in the last report", case.name));
        let model = serde_json::from_value(earlier["stall_model"].clone()).unwrap();
        let named = serde_json::from_value(earlier["named"].clone()).unwrap();
        return (
            case.start.with_model_values(model).unwrap(),
            named,
            earlier["fit"].clone(),
        );
    }
    let started = Instant::now();
    let fit = fit_with_optimizer(
        OptimizerKind::Rtr,
        &case.start,
        &case.population,
        &case.policy,
        &FitConfig {
            max_iterations: 120,
            marginal_approximation: case.declared,
            ..FitConfig::default()
        },
    )
    .unwrap();
    let audit = fit.conditional_hessian_audit.as_ref();
    let mut named: Vec<String> = audit.map_or(Vec::new(), |a| {
        a.start_dependent_modes
            .iter()
            .map(|m| m.block.clone())
            .chain(a.flagged.iter().map(|b| b.block.clone()))
            .collect()
    });
    named.sort();
    named.dedup();
    let last = fit.iterations.last();
    let summary = json!({
        "refitted": true,
        "seconds": started.elapsed().as_secs_f64(),
        "converged": fit.converged,
        "iterations": fit.iterations.len(),
        "objective": fit.objective,
        "final_gradient_norm": last.map(|it| it.gradient_norm),
        "trust_region_radius": last.and_then(|it| it.trust_region_radius),
        "start_dependent_modes": audit.map_or(Vec::new(), |a| {
            a.start_dependent_modes.iter().map(|m| json!(m)).collect()
        }),
        "flagged": audit.map_or(Vec::new(), |a| a.flagged.iter().map(|b| b.block.clone()).collect()),
        "boundary_diagnostics": fit.boundary_diagnostics,
    });
    eprintln!(
        "{}: fit converged {} in {} iterations, objective {:.4}; names {named:?}",
        case.name,
        fit.converged,
        fit.iterations.len(),
        fit.objective
    );
    (
        case.start.with_model_values(fit.model).unwrap(),
        named,
        summary,
    )
}

fn named_events<'a>(case: &'a Case, name: &str) -> &'a SubjectEvents {
    case.population
        .subjects
        .iter()
        .find(|s| s.subject.0 == name)
        .unwrap()
}

fn run_case(case: &Case, settings: &Settings, previous: &Value) -> Value {
    let (center_plan, named, fit) = stall(case, settings, previous);
    let chart = Chart::new(&center_plan);
    let center = chart.coordinates(&center_plan);
    let at = |c: &[f64]| chart.plan(&center_plan, c);

    // The center's modes: each subject's lowest of the cold starts.
    let started = Instant::now();
    let cold_center = declared(case, &center_plan, None);
    let declared_seconds = started.elapsed().as_secs_f64();
    let center_seeds = seeds_of(&cold_center);

    // The direction: minus the declared objective's central-difference gradient.
    let gradient: Vec<f64> = (0..center.len())
        .map(|i| {
            let mut plus = center.clone();
            let mut minus = center.clone();
            plus[i] += DIRECTION_STEP;
            minus[i] -= DIRECTION_STEP;
            let value = |c: &[f64]| {
                declared(case, &at(c), Some(&center_seeds))
                    .objective_value()
                    .unwrap()
            };
            (value(&plus) - value(&minus)) / (2.0 * DIRECTION_STEP)
        })
        .collect();
    let norm = gradient.iter().map(|g| g * g).sum::<f64>().sqrt();
    let direction: Vec<f64> = gradient.iter().map(|g| -g / norm).collect();
    eprintln!("{}: gradient norm {norm:.3e}", case.name);

    // The slice, warm outward from the center and cold at each point.
    let p = settings.points;
    let mid = p / 2;
    let t: Vec<f64> = (0..p)
        .map(|j| {
            let s = -1.0 + 2.0 * j as f64 / (p - 1) as f64;
            settings.half_width * s * s.abs()
        })
        .collect();
    let plans: Vec<ExecutableModelPlan> = t
        .iter()
        .map(|t| {
            let c: Vec<f64> = center
                .iter()
                .zip(&direction)
                .map(|(c, d)| c + t * d)
                .collect();
            at(&c)
        })
        .collect();
    let mut warm: Vec<Option<PopulationEvaluation>> = vec![None; p];
    warm[mid] = Some(declared(case, &plans[mid], Some(&center_seeds)));
    for order in [(mid + 1..p).collect::<Vec<_>>(), (0..mid).rev().collect()] {
        let mut seeds = center_seeds.clone();
        for j in order {
            let evaluation = declared(case, &plans[j], Some(&seeds));
            seeds = seeds_of(&evaluation);
            warm[j] = Some(evaluation);
        }
    }
    let warm: Vec<PopulationEvaluation> = warm.into_iter().map(Option::unwrap).collect();
    let cold: Vec<PopulationEvaluation> = plans
        .iter()
        .map(|plan| declared(case, plan, None))
        .collect();
    let population_rule = tensor_rule(settings.population_prior_grid_nodes);
    let population_prior_grid: Vec<f64> = plans
        .iter()
        .map(|plan| {
            par_map(case.population.subjects.len(), |k| {
                prior_grid(
                    &Subject::new(plan, &case.population.subjects[k], &case.policy),
                    &population_rule,
                )
            })
            .iter()
            .sum()
        })
        .collect();
    let mut subjects = Vec::new();
    for name in &named {
        let events = named_events(case, name);
        let along: Vec<Terms> = par_map(p, |j| {
            terms(
                &Subject::new(&plans[j], events, &case.policy),
                settings,
                false,
            )
        });
        subjects.push(json!({
            "subject": name,
            "declared_warm": warm.iter().map(|e| subject_term(e, name)).collect::<Vec<_>>(),
            "declared_cold": cold.iter().map(|e| subject_term(e, name)).collect::<Vec<_>>(),
            "integrals": along.iter().map(terms_json).collect::<Vec<_>>(),
        }));
        eprintln!("{}: sliced {name}", case.name);
    }

    // Every subject at the stall point, with the reference step checked on the named ones.
    let count = settings
        .center_subjects
        .unwrap_or(case.population.subjects.len())
        .min(case.population.subjects.len());
    let started = Instant::now();
    let center_terms: Vec<Terms> = par_map(count, |k| {
        terms(
            &Subject::new(&center_plan, &case.population.subjects[k], &case.policy),
            settings,
            false,
        )
    });
    let center_seconds = started.elapsed().as_secs_f64();
    let mut prior_grid_seconds = serde_json::Map::new();
    for &n in &settings.prior_grid_nodes {
        let rule = tensor_rule(n);
        let started = Instant::now();
        let _: Vec<f64> = par_map(case.population.subjects.len(), |k| {
            prior_grid(
                &Subject::new(&center_plan, &case.population.subjects[k], &case.policy),
                &rule,
            )
        });
        prior_grid_seconds.insert(n.to_string(), json!(started.elapsed().as_secs_f64()));
    }
    let step_check: Vec<Value> = named
        .iter()
        .map(|name| {
            let subject = Subject::new(&center_plan, named_events(case, name), &case.policy);
            let coarse = Grid::new(&subject, settings.reference_step, true)
                .reference()
                .0;
            let fine = Grid::new(&subject, settings.reference_step / 2.0, true)
                .reference()
                .0;
            json!({"subject": name, "step": coarse, "half_step": fine, "difference": fine - coarse})
        })
        .collect();
    let center_subjects: Vec<Value> = center_terms
        .iter()
        .enumerate()
        .map(|(k, terms)| {
            let name = &case.population.subjects[k].subject.0;
            let mut value = terms_json(terms);
            value["subject"] = json!(name);
            value["declared"] = json!(subject_term(&cold_center, name));
            value
        })
        .collect();

    json!({
        "name": case.name,
        "issue": case.issue,
        "seed": case.seed,
        "subjects": case.population.subjects.len(),
        "declared_objective": cold_center.objective_name,
        "fit": fit,
        "stall_model": center_plan.model,
        "named": named,
        "chart": {
            "fixed": chart.fixed,
            "residual": chart.residual,
            "omega_cells": chart.cells,
            "center": center,
        },
        "gradient_norm": norm,
        "direction": direction,
        "slice": {
            "t": t,
            "population": {
                "declared_warm": warm.iter().map(|e| e.objective_value().unwrap()).collect::<Vec<_>>(),
                "declared_cold": cold.iter().map(|e| e.objective_value().unwrap()).collect::<Vec<_>>(),
                "prior_grid_nodes": settings.population_prior_grid_nodes,
                "prior_grid": population_prior_grid,
            },
            "subjects": subjects,
        },
        "center": {
            "reference_step_check": step_check,
            "subjects": center_subjects,
        },
        "cost": {
            "declared_population_seconds": declared_seconds,
            "prior_grid_population_seconds": prior_grid_seconds,
            "every_integral_seconds": center_seconds,
        },
    })
}

fn main() {
    let settings = Settings::from_args();
    let path = settings.report_path();
    let previous: Value = std::fs::read_to_string(&path)
        .ok()
        .and_then(|text| serde_json::from_str(&text).ok())
        .unwrap_or(Value::Null);
    let started = Instant::now();
    let results: Vec<Value> = cases(&settings)
        .iter()
        .map(|case| run_case(case, &settings, &previous))
        .collect();
    let report = json!({
        "schema": "mantra.validation.multimodal-conditional-slices/v1",
        "issue": 404,
        "tier": if settings.smoke { "smoke" } else { "full" },
        "settings": {
            "points": settings.points,
            "half_width": settings.half_width,
            "reference_bound": BOUND,
            "reference_step": settings.reference_step,
            "prior_grid_nodes": settings.prior_grid_nodes,
            "agq_nodes": AGQ_NODES,
            "mode_depth": MODE_DEPTH,
            "threads": std::thread::available_parallelism().map_or(1, |t| t.get()),
        },
        "nll_evaluations": NLL_EVALUATIONS.load(Ordering::Relaxed),
        "nll_failures": NLL_FAILURES.load(Ordering::Relaxed),
        "seconds": started.elapsed().as_secs_f64(),
        "cases": results,
    });
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, serde_json::to_string_pretty(&report).unwrap() + "\n").unwrap();
    println!("wrote {}", path.display());
}

//! The no-U-turn sampler (issue #304, `docs/extended-inference.md` section 5, "Kernels").
//!
//! Multinomial NUTS with the generalized U-turn criterion checked across and between subtrees
//! (Betancourt 2017, *A Conceptual Introduction to Hamiltonian Monte Carlo*, appendix A), a
//! diagonal Euclidean metric, step size by Nesterov dual averaging (Hoffman and Gelman 2014) and
//! the metric by windowed variance adaptation. The algorithm is Stan's (`base_nuts`,
//! `stepsize_adaptation`, `windowed_adaptation`, `var_adaptation`, `base_hmc::init_stepsize`), and
//! its defaults are Stan's: target acceptance 0.8, largest depth 10, `gamma = 0.05`, `t0 = 10`,
//! `kappa = 0.75`, windows 75 / 25 / 50, a divergence where the energy error exceeds 1000. No
//! compatibility with Stan's output is claimed; the reference is the algorithm.
//!
//! **Failures.** A potential or gradient that cannot be evaluated ends the trajectory, as a
//! divergence does, but is counted apart from divergences and names its reason: the chain does
//! not silently sample the posterior restricted to where the model evaluates.
//!
//! **Randomness.** Each transition draws from keyed streams `(seed, run, iteration,
//! "__chain__/<c>", purpose)` for `momentum`, `direction` and `multinomial`, and the step-size
//! heuristic from its own `step_size/<window>` stream, so a chain's draws depend on nothing but its
//! key, never on a thread count or another chain.

use mantra_engine::KeyedRng;
use mantra_jobs::checkpoint::{bits, floats};
use mantra_types::{math, MantraError, Result};

use crate::checkpointing::Checkpointing;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// A potential `U(q) = -ln p(q)` up to a constant, with its gradient.
pub trait Potential: Sync {
    fn dimension(&self) -> usize;
    /// `(U(q), dU/dq)`; an error is a numerically failed evaluation.
    fn potential_with_gradient(&self, q: &[f64]) -> Result<(f64, Vec<f64>)>;
}

/// NUTS's declared settings (Stan's defaults).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NutsSettings {
    /// The dual-averaging target of the mean acceptance statistic.
    pub target_acceptance: f64,
    /// The largest tree depth: at most `2^max_depth - 1` leapfrog steps per transition.
    pub max_depth: usize,
    /// The step size the heuristic starts from.
    pub initial_step_size: f64,
    /// Dual averaging's `gamma`, `t0` and `kappa`.
    pub gamma: f64,
    pub t0: f64,
    pub kappa: f64,
    /// Windowed adaptation: the warm-up's fast initial buffer, first slow window and fast
    /// terminal buffer.
    pub init_buffer: usize,
    pub base_window: usize,
    pub term_buffer: usize,
    /// An energy error above this ends the trajectory as a divergence.
    pub max_energy_error: f64,
}

impl Default for NutsSettings {
    fn default() -> Self {
        Self {
            target_acceptance: 0.8,
            max_depth: 10,
            initial_step_size: 1.0,
            gamma: 0.05,
            t0: 10.0,
            kappa: 0.75,
            init_buffer: 75,
            base_window: 25,
            term_buffer: 50,
            max_energy_error: 1000.0,
        }
    }
}

impl NutsSettings {
    pub fn validate(&self) -> Result<()> {
        let refuse = |what: &str| Err(MantraError::Validation(format!("nuts settings: {what}")));
        if !(self.target_acceptance > 0.0 && self.target_acceptance < 1.0) {
            return refuse("target_acceptance must lie in (0, 1)");
        }
        if self.max_depth == 0 || self.max_depth > 20 {
            return refuse("max_depth must be between 1 and 20");
        }
        if !(self.initial_step_size > 0.0 && self.initial_step_size.is_finite()) {
            return refuse("initial_step_size must be positive and finite");
        }
        if !(self.gamma > 0.0 && self.t0 >= 0.0 && self.kappa > 0.5 && self.kappa <= 1.0) {
            return refuse("dual averaging needs gamma > 0, t0 >= 0 and kappa in (0.5, 1]");
        }
        if self.base_window == 0 {
            return refuse("base_window must be positive");
        }
        if self.max_energy_error.is_nan() || self.max_energy_error <= 0.0 {
            return refuse("max_energy_error must be positive");
        }
        Ok(())
    }
}

/// Where a chain's streams are keyed.
#[derive(Debug, Clone)]
pub struct ChainKey {
    pub seed: u64,
    pub run: String,
    pub chain: usize,
}

impl ChainKey {
    fn stream(&self, iteration: usize, purpose: &str) -> KeyedRng {
        KeyedRng::new(
            self.seed,
            Some(&self.run),
            iteration,
            &format!("__chain__/{}", self.chain),
            purpose,
        )
    }
}

/// One transition's outcome.
#[derive(Debug, Clone, PartialEq)]
pub struct Transition {
    /// The state it moved to (the state it started from where nothing was accepted).
    pub q: Vec<f64>,
    pub potential: f64,
    /// The Hamiltonian at the state sampled, with the momentum it was reached with.
    pub energy: f64,
    /// The mean Metropolis acceptance probability over the trajectory's leapfrog steps.
    pub accept_stat: f64,
    pub step_size: f64,
    pub leapfrog_steps: usize,
    pub depth: usize,
    /// The trajectory reached `max_depth` without a U-turn.
    pub saturated: bool,
    pub divergent: bool,
    /// Why an evaluation failed, where one did: the trajectory ended there.
    pub failure: Option<String>,
}

/// A phase-space point: position, momentum, potential and its gradient.
#[derive(Debug, Clone)]
struct Point {
    q: Vec<f64>,
    p: Vec<f64>,
    potential: f64,
    gradient: Vec<f64>,
}

/// `ln(e^a + e^b)` (Stan's `log_sum_exp` of two).
fn log_sum_exp(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if a == f64::INFINITY && b == f64::INFINITY {
        return f64::INFINITY;
    }
    if a > b {
        a + math::ln_1p(math::exp(b - a))
    } else {
        b + math::ln_1p(math::exp(a - b))
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn add(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x + y).collect()
}

/// The generalized U-turn criterion: the trajectory still moves apart at both ends.
fn no_u_turn(p_sharp_minus: &[f64], p_sharp_plus: &[f64], rho: &[f64]) -> bool {
    dot(p_sharp_plus, rho) > 0.0 && dot(p_sharp_minus, rho) > 0.0
}

/// The Hamiltonian system under a diagonal metric.
struct System<'a, P: Potential> {
    potential: &'a P,
    inverse_metric: &'a [f64],
}

impl<P: Potential> System<'_, P> {
    fn hamiltonian(&self, z: &Point) -> f64 {
        let kinetic: f64 =
            z.p.iter()
                .zip(self.inverse_metric)
                .map(|(p, m)| p * p * m)
                .sum();
        z.potential + 0.5 * kinetic
    }

    fn velocity(&self, z: &Point) -> Vec<f64> {
        z.p.iter()
            .zip(self.inverse_metric)
            .map(|(p, m)| p * m)
            .collect()
    }

    fn evaluate(&self, q: Vec<f64>, p: Vec<f64>) -> Result<Point> {
        let (potential, gradient) = self.potential.potential_with_gradient(&q)?;
        if !potential.is_finite() && potential != f64::INFINITY {
            return Err(MantraError::Numerical(format!(
                "the potential is {potential}"
            )));
        }
        if gradient.iter().any(|g| !g.is_finite()) && potential.is_finite() {
            return Err(MantraError::Numerical(
                "the potential's gradient is not finite".into(),
            ));
        }
        Ok(Point {
            q,
            p,
            potential,
            gradient,
        })
    }

    /// One leapfrog step of `epsilon` (negative backwards).
    fn leapfrog(&self, z: &Point, epsilon: f64) -> Result<Point> {
        let half: Vec<f64> =
            z.p.iter()
                .zip(&z.gradient)
                .map(|(p, g)| p - 0.5 * epsilon * g)
                .collect();
        let q: Vec<f64> =
            z.q.iter()
                .zip(&half)
                .zip(self.inverse_metric)
                .map(|((q, p), m)| q + epsilon * m * p)
                .collect();
        let mut next = self.evaluate(q, half)?;
        for (p, g) in next.p.iter_mut().zip(&next.gradient) {
            *p -= 0.5 * epsilon * g;
        }
        Ok(next)
    }

    fn momentum(&self, rng: &mut KeyedRng) -> Vec<f64> {
        self.inverse_metric
            .iter()
            .map(|m| rng.sample_standard_normal() / m.sqrt())
            .collect()
    }
}

/// What one transition's tree accumulates.
struct Tree<'r> {
    epsilon: f64,
    h0: f64,
    max_energy_error: f64,
    leapfrog_steps: usize,
    sum_metropolis: f64,
    divergent: bool,
    failure: Option<String>,
    multinomial: &'r mut KeyedRng,
}

/// The subtree's ends, its summed momentum and its log weight, as Stan's `build_tree` passes them.
struct Ends<'v> {
    p_sharp_begin: &'v mut Vec<f64>,
    p_sharp_end: &'v mut Vec<f64>,
    rho: &'v mut Vec<f64>,
    p_begin: &'v mut Vec<f64>,
    p_end: &'v mut Vec<f64>,
    log_sum_weight: &'v mut f64,
}

#[allow(clippy::too_many_arguments)]
fn build_tree<P: Potential>(
    system: &System<P>,
    tree: &mut Tree,
    depth: usize,
    sign: f64,
    z: &mut Point,
    z_propose: &mut Point,
    ends: Ends,
) -> bool {
    if depth == 0 {
        tree.leapfrog_steps += 1;
        match system.leapfrog(z, sign * tree.epsilon) {
            Ok(next) => *z = next,
            Err(error) => {
                tree.failure = Some(error.to_string());
                return false;
            }
        }
        let mut h = system.hamiltonian(z);
        if h.is_nan() {
            h = f64::INFINITY;
        }
        if h - tree.h0 > tree.max_energy_error {
            tree.divergent = true;
        }
        *ends.log_sum_weight = log_sum_exp(*ends.log_sum_weight, tree.h0 - h);
        tree.sum_metropolis += if tree.h0 - h > 0.0 {
            1.0
        } else {
            math::exp(tree.h0 - h)
        };
        *z_propose = z.clone();
        *ends.p_sharp_begin = system.velocity(z);
        *ends.p_sharp_end = ends.p_sharp_begin.clone();
        for (r, p) in ends.rho.iter_mut().zip(&z.p) {
            *r += p;
        }
        *ends.p_begin = z.p.clone();
        *ends.p_end = z.p.clone();
        return !tree.divergent;
    }
    let n = z.q.len();
    // The initial subtree.
    let mut log_sum_weight_init = f64::NEG_INFINITY;
    let mut p_init_end = vec![0.0; n];
    let mut p_sharp_init_end = vec![0.0; n];
    let mut rho_init = vec![0.0; n];
    if !build_tree(
        system,
        tree,
        depth - 1,
        sign,
        z,
        z_propose,
        Ends {
            p_sharp_begin: &mut *ends.p_sharp_begin,
            p_sharp_end: &mut p_sharp_init_end,
            rho: &mut rho_init,
            p_begin: &mut *ends.p_begin,
            p_end: &mut p_init_end,
            log_sum_weight: &mut log_sum_weight_init,
        },
    ) {
        return false;
    }
    // The final subtree.
    let mut z_propose_final = z.clone();
    let mut log_sum_weight_final = f64::NEG_INFINITY;
    let mut p_final_begin = vec![0.0; n];
    let mut p_sharp_final_begin = vec![0.0; n];
    let mut rho_final = vec![0.0; n];
    if !build_tree(
        system,
        tree,
        depth - 1,
        sign,
        z,
        &mut z_propose_final,
        Ends {
            p_sharp_begin: &mut p_sharp_final_begin,
            p_sharp_end: &mut *ends.p_sharp_end,
            rho: &mut rho_final,
            p_begin: &mut p_final_begin,
            p_end: &mut *ends.p_end,
            log_sum_weight: &mut log_sum_weight_final,
        },
    ) {
        return false;
    }
    // Multinomial sample from the right subtree.
    let log_sum_weight_subtree = log_sum_exp(log_sum_weight_init, log_sum_weight_final);
    *ends.log_sum_weight = log_sum_exp(*ends.log_sum_weight, log_sum_weight_subtree);
    if log_sum_weight_final > log_sum_weight_subtree {
        *z_propose = z_propose_final;
    } else {
        let accept = math::exp(log_sum_weight_final - log_sum_weight_subtree);
        if tree.multinomial.sample_uniform() < accept {
            *z_propose = z_propose_final;
        }
    }
    let rho_subtree = add(&rho_init, &rho_final);
    for (r, s) in ends.rho.iter_mut().zip(&rho_subtree) {
        *r += s;
    }
    // Demand satisfaction around the merged subtrees, and between them.
    no_u_turn(ends.p_sharp_begin, ends.p_sharp_end, &rho_subtree)
        && no_u_turn(
            ends.p_sharp_begin,
            &p_sharp_final_begin,
            &add(&rho_init, &p_final_begin),
        )
        && no_u_turn(
            &p_sharp_init_end,
            ends.p_sharp_end,
            &add(&rho_final, &p_init_end),
        )
}

/// Nesterov dual averaging of `ln epsilon` (Stan's `stepsize_adaptation`).
#[derive(Debug, Clone)]
struct DualAveraging {
    mu: f64,
    counter: f64,
    s_bar: f64,
    x_bar: f64,
}

impl DualAveraging {
    fn new(initial_step_size: f64) -> Self {
        Self {
            mu: math::ln(10.0 * initial_step_size),
            counter: 0.0,
            s_bar: 0.0,
            x_bar: 0.0,
        }
    }

    fn restart(&mut self, step_size: f64) {
        self.mu = math::ln(10.0 * step_size);
        self.counter = 0.0;
        self.s_bar = 0.0;
        self.x_bar = 0.0;
    }

    fn learn(&mut self, settings: &NutsSettings, accept_stat: f64) -> f64 {
        self.counter += 1.0;
        let statistic = accept_stat.min(1.0);
        let eta = 1.0 / (self.counter + settings.t0);
        self.s_bar = (1.0 - eta) * self.s_bar + eta * (settings.target_acceptance - statistic);
        let x = self.mu - self.s_bar * self.counter.sqrt() / settings.gamma;
        let x_eta = math::powf(self.counter, -settings.kappa);
        self.x_bar = (1.0 - x_eta) * self.x_bar + x_eta * x;
        math::exp(x)
    }
}

/// Stan's windowed adaptation schedule with a Welford variance estimator over each slow window.
#[derive(Debug, Clone)]
struct MetricAdaptation {
    warmup: usize,
    init_buffer: usize,
    term_buffer: usize,
    window_size: usize,
    next_window: usize,
    counter: usize,
    enabled: bool,
    samples: f64,
    mean: Vec<f64>,
    m2: Vec<f64>,
}

impl MetricAdaptation {
    fn new(settings: &NutsSettings, warmup: usize, dimension: usize) -> Self {
        let (init_buffer, term_buffer, base_window, enabled) = if warmup < 20 {
            (0, 0, 0, false)
        } else if settings.init_buffer + settings.base_window + settings.term_buffer > warmup {
            let init = (0.15 * warmup as f64) as usize;
            let term = (0.1 * warmup as f64) as usize;
            (init, term, warmup - (init + term), true)
        } else {
            (
                settings.init_buffer,
                settings.term_buffer,
                settings.base_window,
                true,
            )
        };
        Self {
            warmup,
            init_buffer,
            term_buffer,
            window_size: base_window,
            next_window: (init_buffer + base_window).saturating_sub(1),
            counter: 0,
            enabled,
            samples: 0.0,
            mean: vec![0.0; dimension],
            m2: vec![0.0; dimension],
        }
    }

    fn in_window(&self) -> bool {
        self.counter >= self.init_buffer
            && self.counter < self.warmup - self.term_buffer
            && self.counter != self.warmup
    }

    fn window_ends(&self) -> bool {
        self.counter == self.next_window && self.counter != self.warmup
    }

    fn compute_next_window(&mut self) {
        let last = self.warmup - self.term_buffer - 1;
        if self.next_window == last {
            return;
        }
        self.window_size *= 2;
        self.next_window = self.counter + self.window_size;
        if self.next_window != last && self.next_window + 2 * self.window_size > last {
            self.next_window = last;
        }
    }

    /// Adds `q` to the window; at a window's end, writes the regularized variance into
    /// `inverse_metric` and says so.
    fn learn(&mut self, q: &[f64], inverse_metric: &mut [f64]) -> bool {
        if !self.enabled {
            return false;
        }
        if self.in_window() {
            self.samples += 1.0;
            for ((m, s), v) in self.mean.iter_mut().zip(&mut self.m2).zip(q) {
                let delta = v - *m;
                *m += delta / self.samples;
                *s += (v - *m) * delta;
            }
        }
        if self.window_ends() {
            self.compute_next_window();
            let n = self.samples;
            for (metric, s) in inverse_metric.iter_mut().zip(&self.m2) {
                let variance = if n > 1.0 { s / (n - 1.0) } else { *metric };
                *metric = (n / (n + 5.0)) * variance + 1e-3 * (5.0 / (n + 5.0));
            }
            self.samples = 0.0;
            self.mean.iter_mut().for_each(|m| *m = 0.0);
            self.m2.iter_mut().for_each(|s| *s = 0.0);
            self.counter += 1;
            return true;
        }
        self.counter += 1;
        false
    }
}

/// One NUTS chain: its state, step size, metric and adaptation.
pub struct NutsChain<'a, P: Potential> {
    potential: &'a P,
    settings: NutsSettings,
    key: ChainKey,
    point: Point,
    step_size: f64,
    inverse_metric: Vec<f64>,
    dual: DualAveraging,
    metric: MetricAdaptation,
    adapting: bool,
    windows: usize,
    /// Evaluations the step-size heuristic could not make, by reason (they halve the step).
    heuristic_failures: Vec<String>,
}

impl<'a, P: Potential> NutsChain<'a, P> {
    /// A chain at `start`, adapting over `warmup` transitions: the step size from Stan's
    /// heuristic at the start, the metric the identity.
    pub fn new(
        potential: &'a P,
        settings: &NutsSettings,
        key: ChainKey,
        start: &[f64],
        warmup: usize,
    ) -> Result<Self> {
        settings.validate()?;
        let n = potential.dimension();
        if start.len() != n {
            return Err(MantraError::Validation(format!(
                "nuts: a start of {} coordinates for a potential of {n}",
                start.len()
            )));
        }
        let inverse_metric = vec![1.0; n];
        let system = System {
            potential,
            inverse_metric: &inverse_metric,
        };
        let point = system
            .evaluate(start.to_vec(), vec![0.0; n])
            .map_err(|error| {
                MantraError::Numerical(format!("nuts: chain {} cannot start: {error}", key.chain))
            })?;
        if !point.potential.is_finite() {
            return Err(MantraError::Numerical(format!(
                "nuts: chain {} starts where the potential is not finite",
                key.chain
            )));
        }
        let mut chain = Self {
            potential,
            settings: settings.clone(),
            key,
            point,
            step_size: settings.initial_step_size,
            inverse_metric,
            dual: DualAveraging::new(settings.initial_step_size),
            metric: MetricAdaptation::new(settings, warmup, n),
            adapting: warmup > 0,
            windows: 0,
            heuristic_failures: Vec::new(),
        };
        if chain.adapting {
            chain.init_step_size();
        }
        Ok(chain)
    }

    pub fn step_size(&self) -> f64 {
        self.step_size
    }

    pub fn inverse_metric(&self) -> &[f64] {
        &self.inverse_metric
    }

    pub fn heuristic_failures(&self) -> &[String] {
        &self.heuristic_failures
    }

    /// Stan's `init_stepsize`: double or halve the step until one leapfrog step's acceptance
    /// crosses 0.8.
    fn init_step_size(&mut self) {
        let mut rng = self.key.stream(self.windows, "step_size");
        let system = System {
            potential: self.potential,
            inverse_metric: &self.inverse_metric,
        };
        let threshold = math::ln(0.8);
        let mut trial = |epsilon: f64, failures: &mut Vec<String>| -> f64 {
            let mut z = self.point.clone();
            z.p = system.momentum(&mut rng);
            let h0 = system.hamiltonian(&z);
            let h = match system.leapfrog(&z, epsilon) {
                Ok(next) => {
                    let h = system.hamiltonian(&next);
                    if h.is_nan() {
                        f64::INFINITY
                    } else {
                        h
                    }
                }
                Err(error) => {
                    failures.push(error.to_string());
                    f64::INFINITY
                }
            };
            h0 - h
        };
        let mut epsilon = self.step_size;
        let mut failures = Vec::new();
        let direction = if trial(epsilon, &mut failures) > threshold {
            1.0
        } else {
            -1.0
        };
        loop {
            let delta = trial(epsilon, &mut failures);
            if (direction > 0.0 && delta <= threshold) || (direction < 0.0 && delta >= threshold) {
                break;
            }
            epsilon = if direction > 0.0 {
                2.0 * epsilon
            } else {
                0.5 * epsilon
            };
            if epsilon > 1e7 || epsilon == 0.0 {
                break;
            }
        }
        self.heuristic_failures.extend(failures);
        self.step_size = epsilon;
    }

    /// One transition at `iteration`; adapting while the warm-up lasts.
    pub fn transition(&mut self, iteration: usize) -> Transition {
        let n = self.point.q.len();
        let mut momentum = self.key.stream(iteration, "momentum");
        let mut direction = self.key.stream(iteration, "direction");
        let mut multinomial = self.key.stream(iteration, "multinomial");
        let system = System {
            potential: self.potential,
            inverse_metric: &self.inverse_metric,
        };
        let mut z = self.point.clone();
        z.p = system.momentum(&mut momentum);
        let mut z_forward = z.clone();
        let mut z_backward = z.clone();
        let mut z_sample = z.clone();
        let mut z_propose = z.clone();
        let p_sharp = system.velocity(&z);
        let (mut p_forward_forward, mut p_sharp_forward_forward) = (z.p.clone(), p_sharp.clone());
        let (mut p_forward_backward, mut p_sharp_forward_backward) = (z.p.clone(), p_sharp.clone());
        let (mut p_backward_forward, mut p_sharp_backward_forward) = (z.p.clone(), p_sharp.clone());
        let (mut p_backward_backward, mut p_sharp_backward_backward) = (z.p.clone(), p_sharp);
        let mut rho = z.p.clone();
        let mut log_sum_weight = 0.0;
        let h0 = system.hamiltonian(&z);
        let mut tree = Tree {
            epsilon: self.step_size,
            h0,
            max_energy_error: self.settings.max_energy_error,
            leapfrog_steps: 0,
            sum_metropolis: 0.0,
            divergent: false,
            failure: None,
            multinomial: &mut multinomial,
        };
        let mut depth = 0;
        while depth < self.settings.max_depth {
            let mut rho_forward = vec![0.0; n];
            let mut rho_backward = vec![0.0; n];
            let mut log_sum_weight_subtree = f64::NEG_INFINITY;
            let valid = if direction.sample_uniform() > 0.5 {
                z = z_forward.clone();
                rho_backward.clone_from(&rho);
                p_backward_forward.clone_from(&p_forward_backward);
                p_sharp_backward_forward.clone_from(&p_sharp_forward_backward);
                let valid = build_tree(
                    &system,
                    &mut tree,
                    depth,
                    1.0,
                    &mut z,
                    &mut z_propose,
                    Ends {
                        p_sharp_begin: &mut p_sharp_forward_backward,
                        p_sharp_end: &mut p_sharp_forward_forward,
                        rho: &mut rho_forward,
                        p_begin: &mut p_forward_backward,
                        p_end: &mut p_forward_forward,
                        log_sum_weight: &mut log_sum_weight_subtree,
                    },
                );
                z_forward = z.clone();
                valid
            } else {
                z = z_backward.clone();
                rho_forward.clone_from(&rho);
                p_forward_backward.clone_from(&p_backward_forward);
                p_sharp_forward_backward.clone_from(&p_sharp_backward_forward);
                let valid = build_tree(
                    &system,
                    &mut tree,
                    depth,
                    -1.0,
                    &mut z,
                    &mut z_propose,
                    Ends {
                        p_sharp_begin: &mut p_sharp_backward_forward,
                        p_sharp_end: &mut p_sharp_backward_backward,
                        rho: &mut rho_backward,
                        p_begin: &mut p_backward_forward,
                        p_end: &mut p_backward_backward,
                        log_sum_weight: &mut log_sum_weight_subtree,
                    },
                );
                z_backward = z.clone();
                valid
            };
            if !valid {
                break;
            }
            depth += 1;
            if log_sum_weight_subtree > log_sum_weight {
                z_sample = z_propose.clone();
            } else {
                let accept = math::exp(log_sum_weight_subtree - log_sum_weight);
                if tree.multinomial.sample_uniform() < accept {
                    z_sample = z_propose.clone();
                }
            }
            log_sum_weight = log_sum_exp(log_sum_weight, log_sum_weight_subtree);
            rho = add(&rho_backward, &rho_forward);
            let persist = no_u_turn(&p_sharp_backward_backward, &p_sharp_forward_forward, &rho)
                && no_u_turn(
                    &p_sharp_backward_backward,
                    &p_sharp_forward_backward,
                    &add(&rho_backward, &p_forward_backward),
                )
                && no_u_turn(
                    &p_sharp_backward_forward,
                    &p_sharp_forward_forward,
                    &add(&rho_forward, &p_backward_forward),
                );
            if !persist {
                break;
            }
        }
        let leapfrog_steps = tree.leapfrog_steps;
        let accept_stat = if leapfrog_steps > 0 {
            tree.sum_metropolis / leapfrog_steps as f64
        } else {
            0.0
        };
        let divergent = tree.divergent;
        let failure = tree.failure.take();
        let energy = system.hamiltonian(&z_sample);
        let step_size = self.step_size;
        self.point = z_sample;
        if self.adapting {
            self.step_size = self.dual.learn(&self.settings, accept_stat);
            if self
                .metric
                .learn(&self.point.q.clone(), &mut self.inverse_metric)
            {
                self.windows += 1;
                self.init_step_size();
                self.dual.restart(self.step_size);
            }
        }
        Transition {
            q: self.point.q.clone(),
            potential: self.point.potential,
            energy,
            accept_stat,
            step_size,
            leapfrog_steps,
            depth,
            saturated: depth == self.settings.max_depth,
            divergent,
            failure,
        }
    }

    /// Ends the warm-up: the step size becomes the dual average's, and nothing adapts again.
    pub fn end_warmup(&mut self) {
        if self.adapting {
            self.step_size = math::exp(self.dual.x_bar);
            self.adapting = false;
        }
    }

    /// Everything the next transition reads, every float as its bit pattern. The momentum is
    /// left out: each transition draws a fresh one.
    pub fn snapshot(&self) -> ChainState {
        let metric = &self.metric;
        ChainState {
            seed: self.key.seed,
            run: self.key.run.clone(),
            chain: self.key.chain,
            q: bits(&self.point.q),
            potential: self.point.potential.to_bits(),
            gradient: bits(&self.point.gradient),
            step_size: self.step_size.to_bits(),
            inverse_metric: bits(&self.inverse_metric),
            dual: bits(&[
                self.dual.mu,
                self.dual.counter,
                self.dual.s_bar,
                self.dual.x_bar,
            ]),
            metric: MetricState {
                warmup: metric.warmup,
                init_buffer: metric.init_buffer,
                term_buffer: metric.term_buffer,
                window_size: metric.window_size,
                next_window: metric.next_window,
                counter: metric.counter,
                enabled: metric.enabled,
                samples: metric.samples.to_bits(),
                mean: bits(&metric.mean),
                m2: bits(&metric.m2),
            },
            adapting: self.adapting,
            windows: self.windows,
            heuristic_failures: self.heuristic_failures.clone(),
        }
    }

    /// The chain [`snapshot`](Self::snapshot) recorded, under `key`: its next transition is the
    /// one the recorded chain would have made. A state recorded under another key or dimension
    /// is refused.
    pub fn resume(
        potential: &'a P,
        settings: &NutsSettings,
        key: ChainKey,
        state: &ChainState,
    ) -> Result<Self> {
        settings.validate()?;
        let n = potential.dimension();
        if state.seed != key.seed || state.run != key.run || state.chain != key.chain {
            return Err(MantraError::Validation(format!(
                "nuts: a checkpoint of chain {} of run {:?} (seed {}) cannot resume chain {} of \
                 run {:?} (seed {})",
                state.chain, state.run, state.seed, key.chain, key.run, key.seed
            )));
        }
        let lengths = [
            state.q.len(),
            state.gradient.len(),
            state.inverse_metric.len(),
            state.metric.mean.len(),
            state.metric.m2.len(),
        ];
        if lengths.iter().any(|&len| len != n) || state.dual.len() != 4 {
            return Err(MantraError::Validation(format!(
                "nuts: a checkpoint of chain {} does not hold a state of {n} coordinates",
                key.chain
            )));
        }
        let dual = floats(&state.dual);
        let metric = &state.metric;
        Ok(Self {
            potential,
            settings: settings.clone(),
            key,
            point: Point {
                q: floats(&state.q),
                p: vec![0.0; n],
                potential: f64::from_bits(state.potential),
                gradient: floats(&state.gradient),
            },
            step_size: f64::from_bits(state.step_size),
            inverse_metric: floats(&state.inverse_metric),
            dual: DualAveraging {
                mu: dual[0],
                counter: dual[1],
                s_bar: dual[2],
                x_bar: dual[3],
            },
            metric: MetricAdaptation {
                warmup: metric.warmup,
                init_buffer: metric.init_buffer,
                term_buffer: metric.term_buffer,
                window_size: metric.window_size,
                next_window: metric.next_window,
                counter: metric.counter,
                enabled: metric.enabled,
                samples: f64::from_bits(metric.samples),
                mean: floats(&metric.mean),
                m2: floats(&metric.m2),
            },
            adapting: state.adapting,
            windows: state.windows,
            heuristic_failures: state.heuristic_failures.clone(),
        })
    }
}

/// A chain's state between two transitions ([`NutsChain::snapshot`]), floats as bit patterns.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChainState {
    seed: u64,
    run: String,
    chain: usize,
    q: Vec<u64>,
    potential: u64,
    gradient: Vec<u64>,
    step_size: u64,
    inverse_metric: Vec<u64>,
    /// Dual averaging's `mu`, counter, `s_bar` and `x_bar`.
    dual: Vec<u64>,
    metric: MetricState,
    adapting: bool,
    windows: usize,
    heuristic_failures: Vec<String>,
}

/// The windowed metric adaptation's schedule and Welford accumulators.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct MetricState {
    warmup: usize,
    init_buffer: usize,
    term_buffer: usize,
    window_size: usize,
    next_window: usize,
    counter: usize,
    enabled: bool,
    samples: u64,
    mean: Vec<u64>,
    m2: Vec<u64>,
}

/// A transition as a checkpoint stores it.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct StoredTransition {
    q: Vec<u64>,
    potential: u64,
    energy: u64,
    accept_stat: u64,
    step_size: u64,
    leapfrog_steps: usize,
    depth: usize,
    saturated: bool,
    divergent: bool,
    failure: Option<String>,
}

impl From<&Transition> for StoredTransition {
    fn from(t: &Transition) -> Self {
        Self {
            q: bits(&t.q),
            potential: t.potential.to_bits(),
            energy: t.energy.to_bits(),
            accept_stat: t.accept_stat.to_bits(),
            step_size: t.step_size.to_bits(),
            leapfrog_steps: t.leapfrog_steps,
            depth: t.depth,
            saturated: t.saturated,
            divergent: t.divergent,
            failure: t.failure.clone(),
        }
    }
}

impl From<StoredTransition> for Transition {
    fn from(t: StoredTransition) -> Self {
        Self {
            q: floats(&t.q),
            potential: f64::from_bits(t.potential),
            energy: f64::from_bits(t.energy),
            accept_stat: f64::from_bits(t.accept_stat),
            step_size: f64::from_bits(t.step_size),
            leapfrog_steps: t.leapfrog_steps,
            depth: t.depth,
            saturated: t.saturated,
            divergent: t.divergent,
            failure: t.failure,
        }
    }
}

/// One checkpoint of a chain: the transitions from `first_iteration` on and the state after the
/// last of them. Segments are numbered from zero; a run resumes after the last of the unbroken
/// run of segments it finds.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Segment {
    first_iteration: usize,
    transitions: Vec<StoredTransition>,
    state: ChainState,
}

fn segment_name(run: &str, chain: usize, segment: usize) -> String {
    format!("nuts/{run}/chain-{chain}/segment-{segment}")
}

/// A run's declared shape: where its chains' streams are keyed and how long each runs.
#[derive(Debug, Clone)]
pub struct ChainSchedule {
    pub seed: u64,
    pub run: String,
    pub warmup: usize,
    pub draws: usize,
}

/// What a phase of one chain did, counted over its transitions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ChainSummary {
    pub transitions: usize,
    pub divergences: usize,
    /// Transitions whose trajectory ended on a failed evaluation, by reason (sorted by reason).
    pub failures: Vec<FailureCount>,
    /// Transitions that reached the largest depth without a U-turn.
    pub saturations: usize,
    pub mean_accept_stat: f64,
    pub mean_depth: f64,
    /// Every leapfrog step taken, each one gradient evaluation.
    pub leapfrog_steps: u64,
    /// The energy Bayesian fraction of missing information, where there are two transitions or
    /// more and the energies vary.
    pub e_bfmi: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FailureCount {
    pub reason: String,
    pub transitions: usize,
}

impl ChainSummary {
    pub fn of(transitions: &[Transition]) -> Self {
        let count = transitions.len();
        let mean = |f: &dyn Fn(&Transition) -> f64| {
            if count == 0 {
                0.0
            } else {
                transitions.iter().map(f).sum::<f64>() / count as f64
            }
        };
        let mut failures: Vec<FailureCount> = Vec::new();
        for reason in transitions.iter().filter_map(|t| t.failure.as_deref()) {
            match failures.iter_mut().find(|f| f.reason == reason) {
                Some(entry) => entry.transitions += 1,
                None => failures.push(FailureCount {
                    reason: reason.to_string(),
                    transitions: 1,
                }),
            }
        }
        failures.sort_by(|a, b| a.reason.cmp(&b.reason));
        let energies: Vec<f64> = transitions.iter().map(|t| t.energy).collect();
        Self {
            transitions: count,
            divergences: transitions.iter().filter(|t| t.divergent).count(),
            failures,
            saturations: transitions.iter().filter(|t| t.saturated).count(),
            mean_accept_stat: mean(&|t| t.accept_stat),
            mean_depth: mean(&|t| t.depth as f64),
            leapfrog_steps: transitions.iter().map(|t| t.leapfrog_steps as u64).sum(),
            e_bfmi: e_bfmi(&energies),
        }
    }

    /// Transitions that ended on a failed evaluation, whatever the reason.
    pub fn failed_transitions(&self) -> usize {
        self.failures.iter().map(|f| f.transitions).sum()
    }
}

/// The energy Bayesian fraction of missing information of one chain's energies,
/// `sum_{n>=1} (E_n - E_{n-1})^2 / sum_n (E_n - E_bar)^2` (Betancourt 2016, *Diagnosing
/// suboptimal cotangent disintegrations in Hamiltonian Monte Carlo*, the estimator Stan reports):
/// small where the momentum resampling moves the energy little against its marginal
/// spread. `None` for fewer than two energies, energies that do not vary, or a non-finite one.
pub fn e_bfmi(energies: &[f64]) -> Option<f64> {
    if energies.len() < 2 || energies.iter().any(|e| !e.is_finite()) {
        return None;
    }
    let mean = energies.iter().sum::<f64>() / energies.len() as f64;
    let spread: f64 = energies.iter().map(|e| (e - mean) * (e - mean)).sum();
    if spread <= 0.0 {
        return None;
    }
    let steps: f64 = energies
        .windows(2)
        .map(|w| (w[1] - w[0]) * (w[1] - w[0]))
        .sum();
    Some(steps / spread)
}

/// One chain's run: its retained transitions, what its two phases did, and what it adapted.
#[derive(Debug, Clone, PartialEq)]
pub struct ChainRun {
    pub chain: usize,
    pub draws: Vec<Transition>,
    pub warmup: ChainSummary,
    pub sampling: ChainSummary,
    /// The step size and inverse metric the warm-up ended with.
    pub step_size: f64,
    pub inverse_metric: Vec<f64>,
    /// Evaluations the step-size heuristic could not make, by reason.
    pub heuristic_failures: Vec<String>,
}

/// One NUTS chain per start, each warmed up and then sampled on its own keyed streams, on the
/// chain axis of the execution layer.
///
/// Chains share nothing: each adapts its own step size and metric, so a chain's transitions depend
/// on its key and start alone, and the result is the same at every thread count. A chain that
/// cannot start fails the run, the lowest such chain named.
pub fn run_chains<P: Potential>(
    potential: &P,
    settings: &NutsSettings,
    schedule: &ChainSchedule,
    starts: &[Vec<f64>],
    threads: Option<usize>,
) -> Result<Vec<ChainRun>> {
    settings.validate()?;
    if starts.is_empty() {
        return Err(MantraError::Validation(
            "nuts: a run needs at least one chain".into(),
        ));
    }
    let runs = mantra_exec::map_outer(mantra_exec::Axis::Chain, threads, starts.len(), |chain| {
        run_chain(potential, settings, schedule, chain, &starts[chain])
    })?;
    runs.into_iter().collect()
}

fn run_chain<P: Potential>(
    potential: &P,
    settings: &NutsSettings,
    schedule: &ChainSchedule,
    chain: usize,
    start: &[f64],
) -> Result<ChainRun> {
    let key = ChainKey {
        seed: schedule.seed,
        run: schedule.run.clone(),
        chain,
    };
    let total = schedule.warmup + schedule.draws;
    let checkpointing = Checkpointing::current();
    let mut transitions: Vec<Transition> = Vec::with_capacity(total);
    let mut segments = 0;
    let mut resumed = None;
    if let Some(checkpointing) = &checkpointing {
        while let Some(segment) =
            checkpointing.load::<Segment>(&segment_name(&schedule.run, chain, segments))?
        {
            let end = segment.first_iteration + segment.transitions.len();
            if segment.first_iteration != transitions.len() || end > total {
                return Err(MantraError::Validation(format!(
                    "nuts: checkpoint segment {segments} of chain {chain} holds iterations {} to \
                     {end}, where the chain has {} of {total}",
                    segment.first_iteration,
                    transitions.len()
                )));
            }
            transitions.extend(segment.transitions.into_iter().map(Transition::from));
            resumed = Some(segment.state);
            segments += 1;
        }
    }
    let mut sampler = match &resumed {
        Some(state) => NutsChain::resume(potential, settings, key, state)?,
        None => NutsChain::new(potential, settings, key, start, schedule.warmup)?,
    };
    let mut segment_start = transitions.len();
    for iteration in transitions.len()..total {
        if iteration == schedule.warmup {
            sampler.end_warmup();
        }
        transitions.push(sampler.transition(iteration));
        let done = iteration + 1;
        if let Some(checkpointing) = &checkpointing {
            if done % checkpointing.every() == 0 || done == total {
                checkpointing.write(
                    &segment_name(&schedule.run, chain, segments),
                    &Segment {
                        first_iteration: segment_start,
                        transitions: transitions[segment_start..]
                            .iter()
                            .map(StoredTransition::from)
                            .collect(),
                        state: sampler.snapshot(),
                    },
                )?;
                segments += 1;
                segment_start = done;
            }
        }
    }
    sampler.end_warmup();
    let draws = transitions.split_off(schedule.warmup);
    let warmup = transitions;
    Ok(ChainRun {
        chain,
        warmup: ChainSummary::of(&warmup),
        sampling: ChainSummary::of(&draws),
        draws,
        step_size: sampler.step_size(),
        inverse_metric: sampler.inverse_metric().to_vec(),
        heuristic_failures: sampler.heuristic_failures().to_vec(),
    })
}

//! CMA-ES (issue #306): the covariance matrix adaptation evolution strategy as Hansen's tutorial
//! (arXiv:1604.00772, 2016) states it, with positive recombination weights (no active update),
//! cumulative step-size adaptation, rank-one and rank-`mu` covariance updates, IPOP restarts
//! (Auger & Hansen 2005) and injection of external solutions (Hansen 2011, arXiv:1110.4181).
//!
//! The strategy runs in chart units: a coordinate divided by its unit, so its sampling is the
//! same whatever unit a coefficient is written in. Every candidate not sampled from the current
//! distribution (an injected point, or a sample the box policy moved) enters the update with its
//! step renormalized to Mahalanobis length at most `sqrt(n) + 2n/(n+2)`, so a point from outside
//! the distribution cannot destabilize it.

use std::collections::BTreeMap;

use mantra_types::{math, MantraError, Result};
use serde_json::json;

use super::box_policy::reflect_point;
use super::candidate::{Origin, ReinsertionTrigger};
use super::driver::{ranked_generation, Algorithm, Observation, Proposed, SearchContext};
use super::request::{BoxPolicy, CmaEsSpec, InitialMean, Restarts};
use super::space::SearchSpace;

/// The strategy's constants at one population size.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CmaConstants {
    pub n: usize,
    pub lambda: usize,
    pub mu: usize,
    pub weights: Vec<f64>,
    pub mu_eff: f64,
    pub c_sigma: f64,
    pub d_sigma: f64,
    pub c_c: f64,
    pub c_1: f64,
    pub c_mu: f64,
    /// `E ||N(0, I)||`.
    pub chi_n: f64,
    /// The largest Mahalanobis length an injected step enters the update with.
    pub c_y: f64,
}

impl CmaConstants {
    pub(crate) fn new(n: usize, lambda: usize, spec: &CmaEsSpec) -> Result<Self> {
        let overrides = spec.constants.unwrap_or_default();
        let nf = n as f64;
        let mu = overrides.mu.unwrap_or(lambda / 2).max(1);
        let raw: Vec<f64> = (1..=mu)
            .map(|i| math::ln((lambda as f64 + 1.0) / 2.0) - math::ln(i as f64))
            .collect();
        if raw.iter().any(|w| *w <= 0.0) || mu > lambda {
            return Err(MantraError::Validation(format!(
                "global search: cma_es mu = {mu} at lambda = {lambda} gives a recombination \
                 weight that is not positive; mu must be below (lambda + 1) / 2"
            )));
        }
        let total: f64 = raw.iter().sum();
        let weights: Vec<f64> = raw.iter().map(|w| w / total).collect();
        let mu_eff = 1.0 / weights.iter().map(|w| w * w).sum::<f64>();
        let c_sigma = overrides
            .c_sigma
            .unwrap_or((mu_eff + 2.0) / (nf + mu_eff + 5.0));
        let d_sigma = overrides
            .d_sigma
            .unwrap_or(1.0 + 2.0 * (((mu_eff - 1.0) / (nf + 1.0)).sqrt() - 1.0).max(0.0) + c_sigma);
        let c_c = overrides
            .c_c
            .unwrap_or((4.0 + mu_eff / nf) / (nf + 4.0 + 2.0 * mu_eff / nf));
        let c_1 = overrides.c_1.unwrap_or(2.0 / ((nf + 1.3).powi(2) + mu_eff));
        let c_mu = overrides.c_mu.unwrap_or(
            (1.0 - c_1).min(2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((nf + 2.0).powi(2) + mu_eff)),
        );
        if c_1 + c_mu > 1.0 {
            return Err(MantraError::Validation(format!(
                "global search: cma_es c_1 + c_mu = {} exceeds one",
                c_1 + c_mu
            )));
        }
        Ok(Self {
            n,
            lambda,
            mu,
            weights,
            mu_eff,
            c_sigma,
            d_sigma,
            c_c,
            c_1,
            c_mu,
            chi_n: nf.sqrt() * (1.0 - 1.0 / (4.0 * nf) + 1.0 / (21.0 * nf * nf)),
            c_y: nf.sqrt() + 2.0 * nf / (nf + 2.0),
        })
    }

    pub(crate) fn to_json(&self) -> serde_json::Value {
        json!({
            "lambda": self.lambda,
            "mu": self.mu,
            "weights": self.weights,
            "mu_eff": self.mu_eff,
            "c_sigma": self.c_sigma,
            "d_sigma": self.d_sigma,
            "c_c": self.c_c,
            "c_1": self.c_1,
            "c_mu": self.c_mu,
            "chi_n": self.chi_n,
            "c_y": self.c_y,
            "c_m": 1.0,
        })
    }
}

/// The default population size of the tutorial.
pub(crate) fn default_lambda(n: usize) -> usize {
    4 + (3.0 * math::ln(n as f64)).floor() as usize
}

/// The distribution, in chart units.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CmaState {
    pub mean: Vec<f64>,
    pub sigma: f64,
    pub c: Vec<Vec<f64>>,
    /// Eigenvectors of `C` as columns: `b[i][k]` is the `i`-th entry of the `k`-th.
    pub b: Vec<Vec<f64>>,
    /// Square roots of `C`'s eigenvalues.
    pub d: Vec<f64>,
    pub p_c: Vec<f64>,
    pub p_sigma: Vec<f64>,
    /// Generations updated in this run.
    pub g: usize,
}

impl CmaState {
    fn fresh(mean: Vec<f64>, sigma: f64) -> Self {
        let n = mean.len();
        let identity: Vec<Vec<f64>> = (0..n)
            .map(|i| (0..n).map(|j| f64::from(u8::from(i == j))).collect())
            .collect();
        Self {
            mean,
            sigma,
            c: identity.clone(),
            b: identity,
            d: vec![1.0; n],
            p_c: vec![0.0; n],
            p_sigma: vec![0.0; n],
            g: 0,
        }
    }

    fn to_json(&self) -> serde_json::Value {
        json!({
            "mean": self.mean,
            "sigma": self.sigma,
            "c": self.c,
            "p_c": self.p_c,
            "p_sigma": self.p_sigma,
            "g": self.g,
        })
    }

    /// `B D z`.
    fn transform(&self, z: &[f64]) -> Vec<f64> {
        let n = z.len();
        (0..n)
            .map(|i| (0..n).map(|k| self.b[i][k] * self.d[k] * z[k]).sum())
            .collect()
    }

    /// `C^{-1/2} y = B D^{-1} B^T y`.
    fn whiten(&self, y: &[f64]) -> Vec<f64> {
        let n = y.len();
        let projected: Vec<f64> = (0..n)
            .map(|k| (0..n).map(|i| self.b[i][k] * y[i]).sum::<f64>() / self.d[k])
            .collect();
        (0..n)
            .map(|i| (0..n).map(|k| self.b[i][k] * projected[k]).sum())
            .collect()
    }

    fn decompose(&mut self) -> Result<()> {
        let n = self.c.len();
        for i in 0..n {
            for j in 0..i {
                let value = 0.5 * (self.c[i][j] + self.c[j][i]);
                self.c[i][j] = value;
                self.c[j][i] = value;
            }
        }
        // The eigensolver's stop test is absolute below one (`1e-14 max(1, max |c_ij|)`), and a
        // CMA-ES covariance shrinks far below one as the distribution contracts (its entries reach
        // 1e-9 in the oracle's longer runs): the matrix is decomposed at unit scale, and its
        // eigenvalues scaled back, so its factor is accurate relative to the matrix itself.
        let scale = self
            .c
            .iter()
            .flatten()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        if !(scale.is_finite() && scale > 0.0) {
            return Err(MantraError::Numerical(format!(
                "global search: the CMA-ES covariance has no positive finite entry ({scale})"
            )));
        }
        let unit: Vec<Vec<f64>> = self
            .c
            .iter()
            .map(|row| row.iter().map(|v| v / scale).collect())
            .collect();
        let system = mantra_manifolds::eigen::symmetric_eigen(&unit)?;
        if system.values.iter().any(|v| !(v.is_finite() && *v > 0.0)) {
            return Err(MantraError::Numerical(format!(
                "global search: the CMA-ES covariance is no longer positive definite \
                 (eigenvalues {:?} times {scale:e})",
                system.values
            )));
        }
        self.d = system.values.iter().map(|v| (v * scale).sqrt()).collect();
        // `vectors[k]` is the `k`-th eigenvector.
        self.b = (0..n)
            .map(|i| (0..n).map(|k| system.vectors[k][i]).collect())
            .collect();
        Ok(())
    }
}

fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// Seeds resolved into points.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ResolvedSeed {
    pub point: Vec<f64>,
    pub label: String,
    pub generations: Vec<usize>,
    pub copies: usize,
}

pub(crate) struct CmaEs<'a> {
    spec: &'a CmaEsSpec,
    space: &'a SearchSpace,
    box_policy: BoxPolicy,
    seeds: Vec<ResolvedSeed>,
    pub(crate) constants: CmaConstants,
    pub(crate) state: CmaState,
    restart: usize,
    /// The previous generation's best was worse than the best-ever (the regression trigger).
    regressed: bool,
    /// Per proposed candidate of the current generation: its `z` (sampled) and whether the box
    /// policy moved it.
    last: Vec<(Option<Vec<f64>>, bool)>,
    /// The constants of every run, for the report.
    pub(crate) run_constants: Vec<serde_json::Value>,
}

impl<'a> CmaEs<'a> {
    pub(crate) fn new(
        spec: &'a CmaEsSpec,
        space: &'a SearchSpace,
        box_policy: BoxPolicy,
        seeds: Vec<ResolvedSeed>,
        context: &SearchContext<'_>,
    ) -> Result<Self> {
        let n = space.dimension();
        let lambda = spec.population.unwrap_or_else(|| default_lambda(n));
        let constants = CmaConstants::new(n, lambda, spec)?;
        let injections = usize::from(spec.injection.archive_reinsertion.is_some())
            + usize::from(spec.injection.mean)
            + seeds.iter().map(|seed| seed.copies).sum::<usize>();
        if injections + constants.mu > lambda {
            return Err(MantraError::Validation(format!(
                "global search: cma_es can inject {injections} candidates into a generation of \
                 {lambda}, which leaves fewer than mu = {} samples; every injection replaces a \
                 sample",
                constants.mu
            )));
        }
        let mean = match spec.initial_mean {
            InitialMean::PackageStart => space.start.clone(),
            InitialMean::BoxDraw => box_draw(space, context, 0),
        };
        let mean_units = to_units(space, &mean);
        let mut algorithm = Self {
            spec,
            space,
            box_policy,
            seeds,
            run_constants: vec![constants.to_json()],
            constants,
            state: CmaState::fresh(mean_units, spec.initial_step),
            restart: 0,
            regressed: false,
            last: Vec::new(),
        };
        algorithm.state.decompose()?;
        Ok(algorithm)
    }

    fn origin(&self) -> Origin {
        if self.restart == 0 {
            Origin::Sampled
        } else {
            Origin::Restart
        }
    }

    /// The final distribution's covariance, `sigma^2 C`, in chart units.
    pub(crate) fn spread(&self) -> Vec<Vec<f64>> {
        let s2 = self.state.sigma * self.state.sigma;
        self.state
            .c
            .iter()
            .map(|row| row.iter().map(|v| v * s2).collect())
            .collect()
    }
}

fn to_units(space: &SearchSpace, point: &[f64]) -> Vec<f64> {
    point.iter().zip(&space.unit).map(|(x, u)| x / u).collect()
}

fn from_units(space: &SearchSpace, point: &[f64]) -> Vec<f64> {
    point.iter().zip(&space.unit).map(|(s, u)| s * u).collect()
}

/// A uniform point in the box, from the run's keyed stream.
fn box_draw(space: &SearchSpace, context: &SearchContext<'_>, restart: usize) -> Vec<f64> {
    let u = context
        .streams
        .uniforms(restart, 0, 0, "initial_mean", space.dimension());
    (0..space.dimension())
        .map(|j| space.low[j] + u[j] * space.width(j))
        .collect()
}

impl Algorithm for CmaEs<'_> {
    fn propose(&mut self, context: &SearchContext<'_>, generation: usize) -> Result<Vec<Proposed>> {
        let n = self.space.dimension();
        let mut injected: Vec<Proposed> = Vec::new();
        if let Some(reinsertion) = self.spec.injection.archive_reinsertion {
            let periodic = reinsertion.every_generations > 0
                && generation > 0
                && generation.is_multiple_of(reinsertion.every_generations);
            let regression = reinsertion.on_regression && self.regressed;
            let trigger = match (periodic, regression) {
                (true, true) => Some(ReinsertionTrigger::PeriodicAndRegression),
                (true, false) => Some(ReinsertionTrigger::Periodic),
                (false, true) => Some(ReinsertionTrigger::Regression),
                (false, false) => None,
            };
            if let (Some(trigger), Some(point)) = (trigger, context.best_ever_point()) {
                injected.push(Proposed::at(
                    point.to_vec(),
                    Origin::ArchiveReinsertion { trigger },
                ));
            }
        }
        if self.restart == 0 {
            for seed in &self.seeds {
                if seed.generations.contains(&generation) {
                    for _ in 0..seed.copies {
                        injected.push(Proposed::at(
                            seed.point.clone(),
                            Origin::Seed {
                                label: seed.label.clone(),
                            },
                        ));
                    }
                }
            }
        }
        if self.spec.injection.mean {
            let mut mean = from_units(self.space, &self.state.mean);
            let reflected = reflect_point(&mut mean, &self.space.low, &self.space.high);
            injected.push(Proposed {
                reflected,
                ..Proposed::at(mean, Origin::Mean)
            });
        }
        let samples = self.constants.lambda - injected.len();
        let low_u = to_units(self.space, &self.space.low);
        let high_u = to_units(self.space, &self.space.high);
        let inside = |s: &[f64]| {
            s.iter()
                .enumerate()
                .all(|(j, &x)| x >= low_u[j] && x <= high_u[j])
        };
        let mut proposed = Vec::with_capacity(self.constants.lambda);
        self.last.clear();
        for k in 0..samples {
            let mut z = context
                .streams
                .normals(self.restart, generation, k, "sample", n);
            let sample = |z: &[f64]| -> Vec<f64> {
                let y = self.state.transform(z);
                (0..n)
                    .map(|i| self.state.mean[i] + self.state.sigma * y[i])
                    .collect()
            };
            let mut s = sample(&z);
            let mut candidate = Proposed::at(Vec::new(), self.origin());
            if !inside(&s) {
                match self.box_policy {
                    BoxPolicy::Reflect => {
                        reflect_point(&mut s, &low_u, &high_u);
                        candidate.reflected = true;
                    }
                    BoxPolicy::Resample { max_redraws } => {
                        for redraw in 1..=max_redraws {
                            candidate.redraws += 1;
                            z = context.streams.normals(
                                self.restart,
                                generation,
                                k,
                                &format!("sample/redraw/{redraw}"),
                                n,
                            );
                            s = sample(&z);
                            if inside(&s) {
                                break;
                            }
                        }
                        candidate.outside = !inside(&s);
                    }
                }
            }
            candidate.point = from_units(self.space, &s);
            self.last.push((Some(z), candidate.reflected));
            proposed.push(candidate);
        }
        for candidate in injected {
            self.last.push((None, candidate.reflected));
            proposed.push(candidate);
        }
        Ok(proposed)
    }

    fn observe(
        &mut self,
        context: &mut SearchContext<'_>,
        _generation: usize,
        first: usize,
    ) -> Result<Observation> {
        let n = self.space.dimension();
        let order = ranked_generation(context, first);
        let finite = order
            .iter()
            .filter(|&&index| context.archive[index].value().is_some())
            .count();
        let generation_best = order
            .first()
            .and_then(|&index| context.archive[index].value());
        self.regressed = match (generation_best, context.best_ever_value()) {
            (Some(best), Some(ever)) => best > ever,
            (None, Some(_)) => true,
            _ => false,
        };
        let mut operators = BTreeMap::new();
        let injected = context.archive[first..]
            .iter()
            .filter(|c| c.origin.is_injected())
            .count();
        if injected > 0 {
            operators.insert("injected".to_string(), injected as f64);
        }
        let state_in = self.state.clone();
        let mu = self.constants.mu;
        if finite < mu {
            if context.record_steps {
                context
                    .steps
                    .push(self.step_record(context, first, &state_in, &order, true));
            }
            return Ok(Observation {
                refused: Some(format!(
                    "insufficient_finite_candidates: {finite} finite of {} candidates, fewer \
                     than mu = {mu}",
                    context.archive.len() - first
                )),
                operators,
            });
        }
        let c = &self.constants;
        let mut clipped = 0usize;
        let steps: Vec<Vec<f64>> = order[..mu]
            .iter()
            .map(|&index| {
                let candidate = &context.archive[index];
                let s = to_units(self.space, &candidate.point);
                let mut y: Vec<f64> = (0..n)
                    .map(|i| (s[i] - state_in.mean[i]) / state_in.sigma)
                    .collect();
                let moved = self.last.get(index - first).is_some_and(|last| last.1);
                if candidate.origin.is_injected() || moved {
                    let length = norm(&state_in.whiten(&y));
                    if length > c.c_y {
                        clipped += 1;
                        let scale = c.c_y / length;
                        for value in &mut y {
                            *value *= scale;
                        }
                    }
                }
                y
            })
            .collect();
        if clipped > 0 {
            operators.insert("renormalized".to_string(), clipped as f64);
        }
        let y_w: Vec<f64> = (0..n)
            .map(|i| (0..mu).map(|k| c.weights[k] * steps[k][i]).sum())
            .collect();
        let state = &mut self.state;
        for (mean, step) in state.mean.iter_mut().zip(&y_w) {
            *mean += state_in.sigma * step;
        }
        let whitened = state_in.whiten(&y_w);
        let path_scale = (c.c_sigma * (2.0 - c.c_sigma) * c.mu_eff).sqrt();
        for (path, step) in state.p_sigma.iter_mut().zip(&whitened) {
            *path = (1.0 - c.c_sigma) * *path + path_scale * step;
        }
        let p_sigma_norm = norm(&state.p_sigma);
        let generations = (state.g + 1) as f64;
        let h_sigma = p_sigma_norm / (1.0 - math::powf(1.0 - c.c_sigma, 2.0 * generations)).sqrt()
            < (1.4 + 2.0 / (n as f64 + 1.0)) * c.chi_n;
        let h = f64::from(u8::from(h_sigma));
        let c_scale = (c.c_c * (2.0 - c.c_c) * c.mu_eff).sqrt();
        for (path, step) in state.p_c.iter_mut().zip(&y_w) {
            *path = (1.0 - c.c_c) * *path + h * c_scale * step;
        }
        let delta = (1.0 - h) * c.c_c * (2.0 - c.c_c);
        let keep = 1.0 + c.c_1 * delta - c.c_1 - c.c_mu;
        for i in 0..n {
            for j in 0..n {
                let rank_mu: f64 = (0..mu)
                    .map(|k| c.weights[k] * steps[k][i] * steps[k][j])
                    .sum();
                state.c[i][j] = keep * state_in.c[i][j]
                    + c.c_1 * state.p_c[i] * state.p_c[j]
                    + c.c_mu * rank_mu;
            }
        }
        state.sigma =
            state_in.sigma * math::exp((c.c_sigma / c.d_sigma) * (p_sigma_norm / c.chi_n - 1.0));
        state.g += 1;
        state.decompose()?;
        if context.record_steps {
            context
                .steps
                .push(self.step_record(context, first, &state_in, &order, false));
        }
        Ok(Observation {
            refused: None,
            operators,
        })
    }

    fn step(&self) -> Option<f64> {
        let largest = self.state.d.iter().copied().fold(0.0, f64::max);
        Some(self.state.sigma * largest)
    }

    fn restart(&mut self, context: &mut SearchContext<'_>) -> Result<bool> {
        let Restarts::Ipop { max_restarts } = self.spec.restarts else {
            return Ok(false);
        };
        if self.restart >= max_restarts {
            return Ok(false);
        }
        self.restart += 1;
        context.restart = self.restart;
        let lambda = 2 * self.constants.lambda;
        self.constants = CmaConstants::new(self.space.dimension(), lambda, self.spec)?;
        self.run_constants.push(self.constants.to_json());
        let mean = box_draw(self.space, context, self.restart);
        self.state = CmaState::fresh(to_units(self.space, &mean), self.spec.initial_step);
        self.state.decompose()?;
        self.regressed = false;
        Ok(true)
    }

    fn declares_restarts(&self) -> bool {
        matches!(self.spec.restarts, Restarts::Ipop { .. })
    }
}

impl CmaEs<'_> {
    fn step_record(
        &self,
        context: &SearchContext<'_>,
        first: usize,
        state_in: &CmaState,
        order: &[usize],
        refused: bool,
    ) -> serde_json::Value {
        let candidates: Vec<serde_json::Value> = context.archive[first..]
            .iter()
            .enumerate()
            .map(|(k, candidate)| {
                let (z, reflected) = self.last.get(k).cloned().unwrap_or((None, false));
                json!({
                    "id": candidate.id,
                    "point": candidate.point,
                    "origin": candidate.origin.kind(),
                    "injected": candidate.origin.is_injected(),
                    "reflected": reflected,
                    "z": z,
                    "value": candidate.value(),
                })
            })
            .collect();
        json!({
            "algorithm": "cma_es",
            "restart": self.restart,
            "unit": self.space.unit,
            "constants": self.constants.to_json(),
            "state_in": state_in.to_json(),
            "candidates": candidates,
            "rank": order.iter().map(|&index| index - first).collect::<Vec<_>>(),
            "refused": refused,
            "state_out": self.state.to_json(),
        })
    }
}

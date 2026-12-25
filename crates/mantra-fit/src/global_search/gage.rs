//! gage (issue #306): a real-coded genetic algorithm with the owner's R prototype's
//! population-management ("genetic engineering") operators, each named by its standard term:
//!
//! - fitness-diversity weighted parent selection (a diversity-preserving selection; its
//!   `sharing` alternative is Goldberg & Richardson's fitness sharing),
//! - random immigrants (Grefenstette 1992),
//! - elitist archive reinsertion, periodic and on regression (cf. Yang 2008),
//! - seeded (informed) injection,
//! - diversity-triggered hypermutation (cf. Cobb & Grefenstette 1993),
//! - fitness-weighted centroid injection,
//! - spread-adaptive per-coordinate mutation,
//! - pilot-run (estimation-of-distribution) initialization.
//!
//! One generation is `population` candidates, every injection charged inside it. A failed
//! candidate has no fitness and never enters the elite set, a diversity sample, the archive or a
//! centroid. Every draw comes from its own operator's keyed stream.

use std::collections::BTreeMap;

use mantra_types::{math, MantraError, Result};
use serde_json::json;

use super::box_policy::reflect_point;
use super::candidate::{same_point, Candidate, Origin, ReinsertionTrigger};
use super::cma_es::ResolvedSeed;
use super::driver::{ranked_generation, Algorithm, Observation, Proposed, SearchContext};
use super::request::{
    ArchiveSource, BoxPolicy, Crossover, DiversityRule, GageSpec, ImmigrantSource,
    InitialPopulation, Mutation,
};
use super::space::SearchSpace;

pub(crate) struct Gage<'a> {
    spec: &'a GageSpec,
    space: &'a SearchSpace,
    box_policy: BoxPolicy,
    seeds: Vec<ResolvedSeed>,
    /// The candidates of the next generation, offspring first.
    next: Vec<Proposed>,
    /// The parent pool of the last accepted update.
    parents: Option<Vec<Vec<f64>>>,
    /// The best-ever archive: `(value, id, point)`, best first, distinct points.
    archive: Vec<(f64, u64, Vec<f64>)>,
    step: Option<f64>,
    /// Immigrants drawn from the Sobol' sequence so far.
    sobol_immigrants: u64,
    /// The pilot runs' winners, when the initial population comes from them.
    pilot_winners: Option<Vec<Vec<f64>>>,
    /// Whether this is a pilot run (no pilots of its own).
    pilot: bool,
    /// The draws behind the population `propose` last built from scratch, for the oracle's step
    /// record.
    initial_draws: Option<serde_json::Value>,
    /// The prototype's `stadj` selection: each coordinate's latest multiplier, once selected.
    boosted: Vec<Option<f64>>,
    /// A coordinate left out of `stadj` (the prototype leaves out a volume `vadj` profiles).
    spread_excluded: Option<usize>,
}

/// The sample standard deviation.
fn sd(values: &[f64]) -> f64 {
    if values.len() < 2 {
        return 0.0;
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (values.len() - 1) as f64).sqrt()
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

/// Picks an index by its weight among those not yet taken, from one uniform on `(0, 1)`.
fn pick(log_weights: &[f64], taken: &[bool], u: f64) -> Option<usize> {
    let available: Vec<usize> = (0..log_weights.len()).filter(|&i| !taken[i]).collect();
    if available.is_empty() {
        return None;
    }
    let top = available
        .iter()
        .map(|&i| log_weights[i])
        .fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f64> = available
        .iter()
        .map(|&i| math::exp(log_weights[i] - top))
        .collect();
    let total: f64 = weights.iter().sum();
    let target = u * total;
    let mut cumulative = 0.0;
    for (k, &i) in available.iter().enumerate() {
        cumulative += weights[k];
        if target < cumulative {
            return Some(i);
        }
    }
    available.last().copied()
}

impl<'a> Gage<'a> {
    pub(crate) fn new(
        spec: &'a GageSpec,
        space: &'a SearchSpace,
        box_policy: BoxPolicy,
        seeds: Vec<ResolvedSeed>,
        pilot: bool,
    ) -> Result<Self> {
        let n = space.dimension();
        let sobol = spec.initial_population == InitialPopulation::Sobol
            || spec
                .engineering
                .random_immigrants
                .is_some_and(|immigrants| immigrants.source == ImmigrantSource::Sobol);
        if sobol && n > mantra_engine::sobol::MAX_DIMENSIONS {
            return Err(MantraError::Validation(format!(
                "global search: the Sobol' sequence covers at most {} dimensions; {n} are \
                 searched",
                mantra_engine::sobol::MAX_DIMENSIONS
            )));
        }
        Ok(Self {
            spec,
            space,
            box_policy,
            seeds,
            next: Vec::new(),
            parents: None,
            archive: Vec::new(),
            step: None,
            sobol_immigrants: 0,
            pilot_winners: None,
            pilot,
            initial_draws: None,
            boosted: vec![None; n],
            spread_excluded: None,
        })
    }

    /// Leaves `coordinate` out of spread-adaptive mutation (a profiled scale, as the prototype
    /// leaves out a volume `vadj` adjusts).
    pub(crate) fn without_spread_on(mut self, coordinate: Option<usize>) -> Self {
        self.spread_excluded = coordinate;
        self
    }

    pub(crate) fn with_pilot_winners(mut self, winners: Vec<Vec<f64>>) -> Self {
        self.pilot_winners = Some(winners);
        self
    }

    fn uniform_point(&self, u: &[f64]) -> Vec<f64> {
        (0..self.space.dimension())
            .map(|j| self.space.low[j] + u[j] * self.space.width(j))
            .collect()
    }

    fn sobol_point(&self, replicate: u64, index: u64, context: &SearchContext<'_>) -> Vec<f64> {
        let sequence = mantra_engine::sobol::ScrambledSobol::new(
            self.space.dimension(),
            context.streams.seed(),
            replicate,
            true,
        )
        .expect("dimension checked when the search was built");
        self.uniform_point(&sequence.point(index))
    }

    fn seeds_into(&self, generation: usize, into: &mut Vec<Proposed>) {
        if self.pilot {
            return;
        }
        for seed in &self.seeds {
            if seed.generations.contains(&generation) {
                for _ in 0..seed.copies {
                    into.push(Proposed::at(
                        seed.point.clone(),
                        Origin::Seed {
                            label: seed.label.clone(),
                        },
                    ));
                }
            }
        }
    }

    /// The initial population of generation `generation` (zero, or a refused generation with no
    /// parent pool to breed from), under `operator`'s stream.
    fn initial(
        &self,
        context: &SearchContext<'_>,
        generation: usize,
        operator: &str,
    ) -> (Vec<Proposed>, serde_json::Value) {
        let n = self.space.dimension();
        let mut draws: Vec<serde_json::Value> = Vec::new();
        let mut population = Vec::with_capacity(self.spec.population);
        if generation == 0 && self.spec.include_package_start && !self.pilot {
            population.push(Proposed::at(self.space.start.clone(), Origin::PackageStart));
        }
        let mut injected = Vec::new();
        if generation == 0 {
            self.seeds_into(0, &mut injected);
        }
        if let (0, Some(winners)) = (generation, &self.pilot_winners) {
            if !winners.is_empty() {
                for winner in winners {
                    population.push(Proposed::at(winner.clone(), Origin::PilotInitial));
                }
                let centre: Vec<f64> = (0..n)
                    .map(|j| mean(&winners.iter().map(|w| w[j]).collect::<Vec<_>>()))
                    .collect();
                let spread: Vec<f64> = (0..n)
                    .map(|j| sd(&winners.iter().map(|w| w[j]).collect::<Vec<_>>()))
                    .collect();
                let count = self
                    .spec
                    .population
                    .saturating_sub(population.len() + injected.len());
                for i in 0..count {
                    let mut normals = Vec::new();
                    let mut draw = |r: usize| {
                        let operator = if r == 0 {
                            "pilot_initial".to_string()
                        } else {
                            format!("pilot_initial/redraw/{r}")
                        };
                        let z = context.streams.normals(0, 0, i, &operator, n);
                        let point = (0..n)
                            .map(|j| centre[j] + spread[j] * z[j])
                            .collect::<Vec<f64>>();
                        normals.push(z);
                        point
                    };
                    let mut point = draw(0);
                    let mut candidate = Proposed::at(Vec::new(), Origin::PilotInitial);
                    if !self.space.contains(&point) {
                        match self.box_policy {
                            BoxPolicy::Reflect => {
                                reflect_point(&mut point, &self.space.low, &self.space.high);
                                candidate.reflected = true;
                            }
                            BoxPolicy::Resample { max_redraws } => {
                                for redraw in 1..=max_redraws {
                                    candidate.redraws += 1;
                                    point = draw(redraw);
                                    if self.space.contains(&point) {
                                        break;
                                    }
                                }
                                candidate.outside = !self.space.contains(&point);
                            }
                        }
                    }
                    candidate.point = point;
                    draws.push(json!({"normals": normals}));
                    population.push(candidate);
                }
                population.extend(injected);
                population.truncate(self.spec.population);
                let record =
                    json!({"kind": "pilot", "centre": centre, "spread": spread, "draws": draws});
                return (population, record);
            }
        }
        let count = self
            .spec
            .population
            .saturating_sub(population.len() + injected.len());
        for i in 0..count {
            let point = match self.spec.initial_population {
                InitialPopulation::Uniform => {
                    let u = context.streams.uniforms(0, generation, i, operator, n);
                    draws.push(json!(u));
                    self.uniform_point(&u)
                }
                // Sobol' replicate 1 is the initial population's; a refused generation's fresh
                // population continues the sequence after it.
                InitialPopulation::Sobol => {
                    self.sobol_point(1, (generation * self.spec.population + i) as u64, context)
                }
            };
            population.push(Proposed::at(point, Origin::Initial));
        }
        population.extend(injected);
        (population, json!({"kind": "uniform", "uniforms": draws}))
    }

    fn update_archive(&mut self, candidates: &[Candidate]) {
        for candidate in candidates {
            let Some(value) = candidate.value() else {
                continue;
            };
            if self
                .archive
                .iter()
                .any(|(_, _, point)| same_point(point, &candidate.point))
            {
                continue;
            }
            self.archive
                .push((value, candidate.id, candidate.point.clone()));
        }
        self.archive
            .sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        self.archive.truncate(self.spec.archive_size);
    }

    /// The diversity sample's log-weights over `remainder` (finite candidates outside the elite
    /// set, in rank order), and the zero-spread coordinates it met.
    fn diversity_log_weights(
        &self,
        rule: DiversityRule,
        remainder: &[&Candidate],
    ) -> (Vec<f64>, usize) {
        let n = self.space.dimension();
        let values: Vec<f64> = remainder.iter().map(|c| c.value().unwrap()).collect();
        let centre = mean(&values);
        let spread = sd(&values);
        let temperature = match rule {
            DiversityRule::PrototypeProduct { temperature }
            | DiversityRule::Sharing { temperature, .. } => temperature,
        };
        let fitness: Vec<f64> = values
            .iter()
            .map(|f| {
                if spread > 0.0 {
                    -(f - centre) / (temperature * spread)
                } else {
                    0.0
                }
            })
            .collect();
        match rule {
            DiversityRule::PrototypeProduct { .. } => {
                let coordinate_mean: Vec<f64> = (0..n)
                    .map(|j| mean(&remainder.iter().map(|c| c.point[j]).collect::<Vec<_>>()))
                    .collect();
                let coordinate_sd: Vec<f64> = (0..n)
                    .map(|j| sd(&remainder.iter().map(|c| c.point[j]).collect::<Vec<_>>()))
                    .collect();
                let zero_spread = coordinate_sd.iter().filter(|s| **s == 0.0).count();
                // The mean over the coordinates with a spread, as the prototype's
                // `rowMeans(abs(scale(.SD)), na.rm = TRUE)` drops a column `scale` leaves NaN.
                let spread = n - zero_spread;
                let weights = remainder
                    .iter()
                    .zip(&fitness)
                    .map(|(candidate, fitness)| {
                        let distance = if spread == 0 {
                            0.0
                        } else {
                            (0..n)
                                .filter(|&j| coordinate_sd[j] > 0.0)
                                .map(|j| {
                                    ((candidate.point[j] - coordinate_mean[j]) / coordinate_sd[j])
                                        .abs()
                                })
                                .sum::<f64>()
                                / spread as f64
                        };
                        fitness + mantra_model::log_standard_normal_cdf_with_mills(distance).0
                    })
                    .collect();
                (weights, zero_spread)
            }
            DiversityRule::Sharing {
                niche_radius,
                alpha,
                ..
            } => {
                let weights = remainder
                    .iter()
                    .zip(&fitness)
                    .map(|(candidate, fitness)| {
                        let niche: f64 = remainder
                            .iter()
                            .map(|other| {
                                let d = self.space.distance(&candidate.point, &other.point);
                                if d < niche_radius {
                                    1.0 - math::powf(d / niche_radius, alpha)
                                } else {
                                    0.0
                                }
                            })
                            .sum();
                        fitness - math::ln(niche)
                    })
                    .collect();
                (weights, 0)
            }
        }
    }
}

impl Algorithm for Gage<'_> {
    fn propose(&mut self, context: &SearchContext<'_>, generation: usize) -> Result<Vec<Proposed>> {
        if generation == 0 {
            let (population, draws) = self.initial(context, 0, "initial");
            self.initial_draws = Some(draws);
            return Ok(population);
        }
        Ok(std::mem::take(&mut self.next))
    }

    fn observe(
        &mut self,
        context: &mut SearchContext<'_>,
        generation: usize,
        first: usize,
    ) -> Result<Observation> {
        let n = self.space.dimension();
        let spec = self.spec;
        let engineering = &spec.engineering;
        let mut operators: BTreeMap<String, f64> = BTreeMap::new();
        let mut step: serde_json::Map<String, serde_json::Value> = serde_json::Map::new();
        if context.record_steps {
            if let Some(draws) = self.initial_draws.take() {
                step.insert("initial_draws".into(), draws);
            }
            step.insert(
                "archive_in".into(),
                json!(self
                    .archive
                    .iter()
                    .map(|a| json!({"value": a.0, "id": a.1, "point": a.2}))
                    .collect::<Vec<_>>()),
            );
        }
        self.update_archive(&context.archive[first..]);
        let order = ranked_generation(context, first);
        let finite: Vec<&Candidate> = order
            .iter()
            .map(|&index| &context.archive[index])
            .filter(|c| c.value().is_some())
            .collect();
        // 1. The elite set.
        let elite_count = ((spec.elite_fraction * spec.population as f64).ceil() as usize)
            .max(1)
            .min(finite.len());
        let elite = &finite[..elite_count];
        let mut pool: Vec<Vec<f64>> = elite.iter().map(|c| c.point.clone()).collect();
        let mut pool_ids: Vec<u64> = elite.iter().map(|c| c.id).collect();
        // 2. The diversity sample, without replacement.
        if let Some(selection) = engineering.diversity_selection {
            let remainder = &finite[elite_count..];
            if !remainder.is_empty() {
                let (log_weights, zero_spread) =
                    self.diversity_log_weights(selection.rule, remainder);
                let draws = selection.sample.min(remainder.len());
                let u = context
                    .streams
                    .uniforms(0, generation, 0, "diversity", draws);
                let mut taken = vec![false; remainder.len()];
                let mut picks = Vec::with_capacity(draws);
                for &u in &u {
                    if let Some(i) = pick(&log_weights, &taken, u) {
                        taken[i] = true;
                        picks.push(i);
                        pool.push(remainder[i].point.clone());
                        pool_ids.push(remainder[i].id);
                    }
                }
                operators.insert("diversity_sample".into(), picks.len() as f64);
                if zero_spread > 0 {
                    operators.insert(
                        "diversity_zero_spread_coordinates".into(),
                        zero_spread as f64,
                    );
                }
                if context.record_steps {
                    step.insert(
                        "remainder".into(),
                        json!(remainder.iter().map(|c| c.id).collect::<Vec<_>>()),
                    );
                    step.insert("diversity_log_weights".into(), json!(log_weights));
                    step.insert("diversity_uniforms".into(), json!(u));
                    step.insert("diversity_picks".into(), json!(picks));
                }
            }
        }
        // 3. Culling to the declared maximum, uniformly.
        if pool.len() > spec.max_parents {
            let u = context
                .streams
                .uniforms(0, generation, 0, "cull", pool.len());
            let mut order: Vec<usize> = (0..pool.len()).collect();
            order.sort_by(|&a, &b| u[a].total_cmp(&u[b]).then(a.cmp(&b)));
            let mut keep: Vec<usize> = order[..spec.max_parents].to_vec();
            keep.sort_unstable();
            operators.insert("culled".into(), (pool.len() - spec.max_parents) as f64);
            if context.record_steps {
                step.insert("pool_before_cull".into(), json!(pool_ids));
                step.insert("cull_uniforms".into(), json!(u));
            }
            pool = keep.iter().map(|&i| pool[i].clone()).collect();
            pool_ids = keep.iter().map(|&i| pool_ids[i]).collect();
        }
        // 4. Fewer than two distinct parents: the update is refused and the last pool kept.
        let distinct = pool
            .iter()
            .enumerate()
            .filter(|(i, point)| !pool[..*i].iter().any(|earlier| same_point(earlier, point)))
            .count();
        let mut refused = None;
        let parents = if distinct >= 2 {
            // The step `sigma_collapsed` reads: the largest standard deviation of a coordinate
            // over the pool's distinct points, in chart units. Copies (a reinsertion's, or a
            // crossover of equal parents) are counted once, so they cannot collapse it alone.
            let unique: Vec<&Vec<f64>> = pool
                .iter()
                .enumerate()
                .filter(|(i, point)| !pool[..*i].iter().any(|earlier| same_point(earlier, point)))
                .map(|(_, point)| point)
                .collect();
            self.step = Some(
                (0..n)
                    .map(|j| {
                        sd(&unique.iter().map(|p| p[j]).collect::<Vec<_>>()) / self.space.unit[j]
                    })
                    .fold(0.0, f64::max),
            );
            self.parents = Some(pool.clone());
            Some(pool)
        } else {
            refused = Some(format!(
                "insufficient_finite_candidates: {} finite of {} candidates give {distinct} \
                 distinct parents; two are needed",
                finite.len(),
                context.archive.len() - first
            ));
            self.parents.clone()
        };
        if context.record_steps {
            step.insert("pool".into(), json!(pool_ids));
            step.insert("refused".into(), json!(refused.is_some()));
        }
        // 5. The injections of the next generation.
        let next_generation = generation + 1;
        let mut injected: Vec<Proposed> = Vec::new();
        let mut immigrant_uniforms = Vec::new();
        let mut centroid_uniforms = Vec::new();
        let mut reinsertion_triggers = (false, false);
        if let Some(immigrants) = engineering.random_immigrants {
            for i in 0..immigrants.per_generation {
                let point = match immigrants.source {
                    ImmigrantSource::Uniform => {
                        let u = context
                            .streams
                            .uniforms(0, next_generation, i, "immigrant", n);
                        immigrant_uniforms.push(u.clone());
                        self.uniform_point(&u)
                    }
                    ImmigrantSource::Sobol => {
                        let point = self.sobol_point(2, self.sobol_immigrants, context);
                        self.sobol_immigrants += 1;
                        point
                    }
                };
                injected.push(Proposed::at(point, Origin::Immigrant));
            }
            operators.insert("immigrants".into(), immigrants.per_generation as f64);
        }
        // The prototype's order: immigrants, seeds, reinsertions, centroids.
        let before = injected.len();
        self.seeds_into(next_generation, &mut injected);
        if injected.len() > before {
            operators.insert("seeds".into(), (injected.len() - before) as f64);
        }
        if let Some(reinsertion) = engineering.archive_reinsertion {
            let periodic = reinsertion.every_generations > 0
                && next_generation.is_multiple_of(reinsertion.every_generations);
            let generation_best = finite.first().and_then(|c| c.value());
            let regression = reinsertion.on_regression
                && match (generation_best, self.archive.first()) {
                    (Some(best), Some(ever)) => best > ever.0,
                    (None, Some(_)) => true,
                    _ => false,
                };
            reinsertion_triggers = (periodic, regression);
            let trigger = match (periodic, regression) {
                (true, true) => Some(ReinsertionTrigger::PeriodicAndRegression),
                (true, false) => Some(ReinsertionTrigger::Periodic),
                (false, true) => Some(ReinsertionTrigger::Regression),
                (false, false) => None,
            };
            if let Some(trigger) = trigger {
                let points: Vec<Vec<f64>> = match reinsertion.source {
                    ArchiveSource::BestEver => self
                        .archive
                        .first()
                        .map(|a| vec![a.2.clone(); reinsertion.copies])
                        .unwrap_or_default(),
                    ArchiveSource::ArchiveTop => self
                        .archive
                        .iter()
                        .take(reinsertion.copies)
                        .map(|a| a.2.clone())
                        .collect(),
                };
                if periodic {
                    *operators.entry("reinsertion_periodic".into()).or_default() += 1.0;
                }
                if regression {
                    *operators
                        .entry("reinsertion_regression".into())
                        .or_default() += 1.0;
                }
                operators.insert("reinserted".into(), points.len() as f64);
                for point in points {
                    injected.push(Proposed::at(point, Origin::ArchiveReinsertion { trigger }));
                }
            }
        }
        if let Some(centroids) = engineering.centroid_injection {
            // The run's own finite candidates, a point repeated within one generation once (the
            // prototype averages over `unique(BigDT)`, its run's table).
            let mut seen = std::collections::BTreeSet::new();
            let history: Vec<&Candidate> = context
                .finite()
                .filter(|c| c.pilot == context.pilot)
                .filter(|c| {
                    let key: Vec<u64> = std::iter::once(c.restart as u64)
                        .chain(std::iter::once(c.generation as u64))
                        .chain(c.point.iter().map(|x| x.to_bits()))
                        .collect();
                    seen.insert(key)
                })
                .collect();
            if let Some(best) = history.iter().map(|c| c.value().unwrap()).reduce(f64::min) {
                let [low, high] = centroids.temperature_range;
                for i in 0..centroids.per_generation {
                    let u =
                        context
                            .streams
                            .uniforms(0, next_generation, i, "centroid_temperature", 1)[0];
                    centroid_uniforms.push(u);
                    let temperature =
                        math::exp(math::ln(low) + u * (math::ln(high) - math::ln(low)));
                    let weights: Vec<f64> = history
                        .iter()
                        .map(|c| math::exp(-(c.value().unwrap() - best) / temperature))
                        .collect();
                    let total: f64 = weights.iter().sum();
                    let point: Vec<f64> = (0..n)
                        .map(|j| {
                            history
                                .iter()
                                .zip(&weights)
                                .map(|(c, w)| w * c.point[j])
                                .sum::<f64>()
                                / total
                        })
                        .collect();
                    injected.push(Proposed::at(point, Origin::Centroid { temperature }));
                }
                operators.insert("centroids".into(), centroids.per_generation as f64);
            }
        }
        if context.record_steps {
            step.insert("immigrant_uniforms".into(), json!(immigrant_uniforms));
            step.insert("centroid_uniforms".into(), json!(centroid_uniforms));
            step.insert(
                "reinsertion_triggers".into(),
                json!({"periodic": reinsertion_triggers.0, "regression": reinsertion_triggers.1}),
            );
            step.insert("generation".into(), json!(generation));
        }
        // 6. Offspring, or a fresh population where there is no parent pool to breed from.
        let Some(parents) = parents else {
            let (mut next, draws) = self.initial(context, next_generation, "reinitial");
            if context.record_steps {
                step.insert("reinitial_draws".into(), draws);
            }
            next.truncate(spec.population - injected.len());
            next.extend(injected);
            self.next = next;
            if context.record_steps {
                step.insert(
                    "next".into(),
                    json!(self
                        .next
                        .iter()
                        .map(|p| json!({"point": p.point, "origin": p.origin}))
                        .collect::<Vec<_>>()),
                );
                context.steps.push(self.step_record(context, first, step));
            }
            return Ok(Observation { refused, operators });
        };
        let duplicates = parents
            .iter()
            .enumerate()
            .filter(|(i, point)| {
                parents[..*i]
                    .iter()
                    .any(|earlier| same_point(earlier, point))
            })
            .count();
        let Mutation::RandomReset {
            per_gene_probability,
        } = spec.mutation;
        let mut rate = per_gene_probability;
        if engineering.hypermutation_on_duplicates && duplicates > 0 {
            rate = 1.0 - (1.0 - per_gene_probability).powi(1 + duplicates as i32);
            operators.insert("hypermutation_rate".into(), rate);
        }
        if duplicates > 0 {
            operators.insert("duplicates".into(), duplicates as f64);
        }
        let rates = vec![rate; n];
        if let Some(spread) = engineering.spread_adaptive_mutation {
            if context.spent as f64 >= spread.after_budget_fraction * context.total_budget as f64 {
                self.select_spread_coordinates(context, spread.multiplier, &mut step);
            }
            let selected = self.boosted.iter().flatten().count();
            if selected > 0 {
                operators.insert("spread_boosted_coordinates".into(), selected as f64);
            }
        }
        let boost: Vec<Option<f64>> = self
            .boosted
            .iter()
            .map(|multiplier| multiplier.map(|c| 1.0 - math::powf(1.0 - rate, c)))
            .collect();
        let split = spec.crossover.split();
        let offspring = spec.population - injected.len();
        let count = parents.len();
        let mut next = Vec::with_capacity(spec.population);
        let mut breeding = Vec::new();
        for o in 0..offspring {
            let u = context
                .streams
                .uniforms(0, next_generation, o, "parents", 2);
            let a = ((u[0] * count as f64) as usize).min(count - 1);
            let mut b = ((u[1] * (count - 1) as f64) as usize).min(count - 2);
            if b >= a {
                b += 1;
            }
            let crossover = context
                .streams
                .uniforms(0, next_generation, o, "crossover", n);
            let mutation = context
                .streams
                .uniforms(0, next_generation, o, "mutation", n);
            let reset = context.streams.uniforms(0, next_generation, o, "reset", n);
            // Crossover, then mutation (the prototype's `BreedVects`, then `MutationCoef`).
            let threshold = match spec.crossover {
                Crossover::Uniform { .. } => split,
                Crossover::FixedFraction { .. } => quantile_type7(&crossover, split),
            };
            let mut child: Vec<f64> = (0..n)
                .map(|j| {
                    if mutation[j] < rates[j] {
                        self.space.low[j] + reset[j] * self.space.width(j)
                    } else {
                        let first = match spec.crossover {
                            Crossover::Uniform { .. } => crossover[j] < threshold,
                            Crossover::FixedFraction { .. } => crossover[j] <= threshold,
                        };
                        if first {
                            parents[a][j]
                        } else {
                            parents[b][j]
                        }
                    }
                })
                .collect();
            // The second pass on the coordinates `stadj` selected.
            let mut boost_draws = Vec::new();
            if boost.iter().any(Option::is_some) {
                let mutate = context
                    .streams
                    .uniforms(0, next_generation, o, "mutation_boost", n);
                let draw = context
                    .streams
                    .uniforms(0, next_generation, o, "reset_boost", n);
                for (j, probability) in boost.iter().enumerate() {
                    if let Some(probability) = probability {
                        if mutate[j] < *probability {
                            child[j] = self.space.low[j] + draw[j] * self.space.width(j);
                        }
                    }
                }
                boost_draws = vec![mutate, draw];
            }
            if context.record_steps {
                breeding.push(json!({"parents": [a, b], "parent_uniforms": u, "crossover": crossover, "mutation": mutation, "reset": reset, "boost": boost_draws}));
            }
            next.push(Proposed::at(child, Origin::Offspring));
        }
        next.extend(injected);
        self.next = next;
        if context.record_steps {
            step.insert("parents".into(), json!(parents));
            step.insert("rates".into(), json!(rates));
            step.insert("boost".into(), json!(boost));
            step.insert("duplicates".into(), json!(duplicates));
            step.insert("breeding".into(), json!(breeding));
            step.insert(
                "next".into(),
                json!(self
                    .next
                    .iter()
                    .map(|p| json!({"point": p.point, "origin": p.origin}))
                    .collect::<Vec<_>>()),
            );
            context.steps.push(self.step_record(context, first, step));
        }
        Ok(Observation { refused, operators })
    }

    fn step(&self) -> Option<f64> {
        self.step
    }

    fn restart(&mut self, _context: &mut SearchContext<'_>) -> Result<bool> {
        Ok(false)
    }

    fn declares_restarts(&self) -> bool {
        false
    }
}

/// R's default (type 7) sample quantile of `values` at `p`.
fn quantile_type7(values: &[f64], p: f64) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let h = (sorted.len() - 1) as f64 * p;
    let low = h.floor() as usize;
    let high = (low + 1).min(sorted.len() - 1);
    sorted[low] + (h - low as f64) * (sorted[high] - sorted[low])
}

impl Gage<'_> {
    /// The prototype's `stadj` selection: each coordinate's variance, in chart units, over the
    /// run's distinct finite candidates after its first generation, standardized across the
    /// coordinates; a coordinate with `Prob = 1 - Phi(z) < 1/2` takes multiplier
    /// `multiplier / Prob` and keeps the latest one.
    fn select_spread_coordinates(
        &mut self,
        context: &SearchContext<'_>,
        multiplier: f64,
        step: &mut serde_json::Map<String, serde_json::Value>,
    ) {
        let n = self.space.dimension();
        let mut seen = std::collections::BTreeSet::new();
        let history: Vec<&Candidate> = context
            .finite()
            .filter(|c| c.pilot == context.pilot && c.generation >= 1)
            .filter(|c| seen.insert(c.point.iter().map(|x| x.to_bits()).collect::<Vec<u64>>()))
            .collect();
        let coordinates: Vec<usize> = (0..n)
            .filter(|j| Some(*j) != self.spread_excluded)
            .collect();
        if history.len() < 2 || coordinates.len() < 2 {
            return;
        }
        let variances: Vec<f64> = coordinates
            .iter()
            .map(|&j| {
                let values: Vec<f64> = history
                    .iter()
                    .map(|c| c.point[j] / self.space.unit[j])
                    .collect();
                sd(&values).powi(2)
            })
            .collect();
        let centre = mean(&variances);
        let spread = sd(&variances);
        if spread.is_nan() || spread <= 0.0 {
            return;
        }
        let mut probabilities = Vec::new();
        for (k, &j) in coordinates.iter().enumerate() {
            let z = (variances[k] - centre) / spread;
            let probability = mantra_model::frem_ordinal::normal_cdf(-z);
            if probability < 0.5 {
                self.boosted[j] = Some(multiplier / probability);
            }
            probabilities.push(probability);
        }
        if context.record_steps {
            step.insert("spread_variances".into(), json!(variances));
            step.insert("spread_probabilities".into(), json!(probabilities));
            step.insert("spread_coordinates".into(), json!(coordinates));
        }
    }

    /// The best-ever archive's points, for the report's search spread.
    pub(crate) fn archive_points(&self) -> Vec<Vec<f64>> {
        self.archive.iter().map(|a| a.2.clone()).collect()
    }

    fn step_record(
        &self,
        context: &SearchContext<'_>,
        first: usize,
        mut step: serde_json::Map<String, serde_json::Value>,
    ) -> serde_json::Value {
        step.insert("algorithm".into(), json!("gage"));
        step.insert("spent".into(), json!(context.spent));
        step.insert("total_budget".into(), json!(context.total_budget));
        step.insert("pilot".into(), json!(context.pilot));
        step.insert("unit".into(), json!(self.space.unit));
        step.insert("low".into(), json!(self.space.low));
        step.insert("high".into(), json!(self.space.high));
        step.insert(
            "candidates".into(),
            json!(context.archive[first..]
                .iter()
                .map(|c| json!({"id": c.id, "point": c.point, "value": c.value(), "origin": c.origin}))
                .collect::<Vec<_>>()),
        );
        serde_json::Value::Object(step)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::global_search::candidate::{Outcome, Work};
    use crate::global_search::request::*;

    fn candidate(id: u64, value: f64, point: Vec<f64>) -> Candidate {
        Candidate {
            worker: None,
            id,
            pilot: None,
            restart: 0,
            generation: 0,
            origin: Origin::Initial,
            point,
            outcome: Outcome::Finite { value },
            work: Work::default(),
        }
    }

    /// The prototype's `rowMeans(abs(scale(.SD)), na.rm = TRUE)`: a coordinate with no spread in
    /// the remainder leaves the mean, so the distance is the mean over the others. The plausible
    /// wrong rule divides by every coordinate.
    #[test]
    fn the_diversity_distance_averages_over_the_coordinates_with_a_spread() {
        let space = SearchSpace::analytic(
            vec!["a".into(), "b".into(), "c".into()],
            vec![-5.0; 3],
            vec![5.0; 3],
            vec![0.0; 3],
        );
        let spec = GageSpec {
            population: 4,
            elite_fraction: 0.25,
            max_parents: 4,
            archive_size: 1,
            initial_population: InitialPopulation::Uniform,
            include_package_start: false,
            crossover: Crossover::FixedFraction { split: 0.5 },
            mutation: Mutation::RandomReset {
                per_gene_probability: 0.1,
            },
            engineering: Engineering::default(),
        };
        let gage = Gage::new(&spec, &space, BoxPolicy::Reflect, Vec::new(), false).unwrap();
        let remainder = [
            candidate(0, 1.0, vec![0.0, 1.0, 2.0]),
            candidate(1, 2.0, vec![1.0, 3.0, 2.0]),
            candidate(2, 4.0, vec![3.0, 2.0, 2.0]),
        ];
        let refs: Vec<&Candidate> = remainder.iter().collect();
        let (weights, zero_spread) =
            gage.diversity_log_weights(DiversityRule::PrototypeProduct { temperature: 1.0 }, &refs);
        assert_eq!(zero_spread, 1);
        let f = [1.0, 2.0, 4.0];
        let f_mean = 7.0 / 3.0;
        let f_sd = sd(&f);
        let columns = [[0.0, 1.0, 3.0], [1.0, 3.0, 2.0]];
        for (i, weight) in weights.iter().enumerate() {
            let distance = columns
                .iter()
                .map(|column| ((column[i] - mean(column)) / sd(column)).abs())
                .sum::<f64>()
                / 2.0;
            let expected = -(f[i] - f_mean) / f_sd
                + mantra_model::log_standard_normal_cdf_with_mills(distance).0;
            assert!(
                (weight - expected).abs() < 1e-14,
                "{i}: {weight} vs {expected}"
            );
        }
    }

    /// R's type-7 quantile, which the prototype's `BreedVects` cuts the child's uniforms at.
    #[test]
    fn the_type_seven_quantile_is_rs() {
        assert_eq!(quantile_type7(&[0.4, 0.1, 0.9], 0.5), 0.4);
        assert!((quantile_type7(&[0.2, 0.6], 0.5) - 0.4).abs() < 1e-15);
        assert!((quantile_type7(&[0.1, 0.2, 0.3, 0.9], 0.4) - 0.22).abs() < 1e-15);
        assert_eq!(quantile_type7(&[0.7], 0.5), 0.7);
    }
}

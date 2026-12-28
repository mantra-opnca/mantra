//! The bound of a population that shares one uncertain field, and its gradient (issue #337).
//!
//! ```text
//! F(psi, q) = sum_i E_q[obs_i(psi, a(w), B_Omega xi_i)]
//!           + KL(q(w) || N(0, I)) + sum_i E_q(w)[KL(q_i(xi | w) || N(0, I))]
//! ```
//!
//! with `q(w) = N(m, S)` and `q_i(xi | w) = N(b_i + C_i (w - m), T_i)`. The field's divergence is
//! paid once for the data set. `a_i = b_i - C_i m` gives the form `N(a_i + C_i w, T_i)`; the
//! centred one keeps `m` and `b_i` the means of what they name.
//!
//! One draw of `w` is one function, shared by every subject and held through each forward solve:
//! draw `k` is a plan of its own, whose coefficients are fixed data. The observation term alone is
//! inside the expectation; the subject gradient's `xi` prior is taken off before it is used, so
//! that prior enters once, by the divergence.

use super::feature::CoefficientMap;
use crate::geometric_uncertainty::{apply_coordinates_of, coordinates_of};
use crate::variational::family::PosteriorFamily;
use mantra_data::SegmentedPopulation;
use mantra_engine::KeyedRng;
use mantra_exec::reduce::Accumulator;
use mantra_exec::Axis;
use mantra_information::subject_gradient::{PopulationPoint, SubjectGradientRoute};
use mantra_information::SubjectGradientProgram;
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{math, MantraError, Result, SemanticId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::sync::Mutex;

/// Both blocks' covariances are full, by their factors.
pub(super) const FAMILY: PosteriorFamily = PosteriorFamily::Structured;
/// The keyed streams' population scope: no subject has this name.
const FIELD_STREAM: &str = "global_field:w";

/// One subject's conditional posterior `q_i(xi | w)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SubjectFieldPosterior {
    /// `b_i` and `T_i`'s lower factor, as [`PosteriorFamily::Structured`] stores them.
    pub local: Vec<f64>,
    /// `C_i`, one row per effect.
    pub coupling: Vec<Vec<f64>>,
}

/// The variational state: `q(w)` and every subject's conditional, in population order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FieldPosterior {
    /// `m` and `S`'s lower factor, as [`PosteriorFamily::Structured`] stores them.
    pub global: Vec<f64>,
    pub subjects: Vec<SubjectFieldPosterior>,
}

/// `A v`.
pub(super) fn times(a: &[Vec<f64>], v: &[f64]) -> Vec<f64> {
    a.iter()
        .map(|row| row.iter().zip(v).map(|(a, v)| a * v).sum())
        .collect()
}

/// `A' v`, `columns` long.
pub(super) fn transpose_times(a: &[Vec<f64>], v: &[f64], columns: usize) -> Vec<f64> {
    (0..columns)
        .map(|j| a.iter().zip(v).map(|(row, v)| row[j] * v).sum())
        .collect()
}

impl FieldPosterior {
    /// The prior, `q(w) = N(0, I)` and `q_i(xi | w) = N(0, I)`: where a search starts.
    pub fn prior(field: usize, effects: usize, subjects: usize) -> Self {
        Self {
            global: vec![0.0; FAMILY.parameters(field)],
            subjects: vec![
                SubjectFieldPosterior {
                    local: vec![0.0; FAMILY.parameters(effects)],
                    coupling: vec![vec![0.0; field]; effects],
                };
                subjects
            ],
        }
    }

    pub(super) fn zeros(&self) -> Self {
        Self {
            global: vec![0.0; self.global.len()],
            subjects: (self.subjects.iter())
                .map(|s| SubjectFieldPosterior {
                    local: vec![0.0; s.local.len()],
                    coupling: s.coupling.iter().map(|r| vec![0.0; r.len()]).collect(),
                })
                .collect(),
        }
    }

    /// `w - m` and `w` at the field's noise.
    fn field_draw(&self, m: usize, e: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let w = FAMILY.draw(m, &self.global, e);
        let from_mean = w.iter().zip(&self.global).map(|(w, m)| w - m).collect();
        (from_mean, w)
    }

    /// Subject `i`'s effects at the field `w = m + from_mean` and its own noise.
    fn effects_draw(&self, i: usize, q: usize, from_mean: &[f64], e: &[f64]) -> Vec<f64> {
        let own = &self.subjects[i];
        let mut xi = FAMILY.draw(q, &own.local, e);
        for (x, shift) in xi.iter_mut().zip(times(&own.coupling, from_mean)) {
            *x += shift;
        }
        xi
    }

    /// A draw of the field and of every subject's effects on streams of its own, for a report or
    /// a forecast: keyed by draw, the field's by the population and each subject's by its id.
    pub fn draw(&self, subjects: &[&str], seed: u64, run: &str, draw: usize) -> FieldDraw {
        let m = self.dimension();
        let q = self
            .subjects
            .first()
            .map_or(0, |s| effects_of(s.local.len()));
        let noise = |id: &str, d: usize| {
            KeyedRng::new(seed, Some(run), draw, id, "draw").sample_standard_normal_vector(d)
        };
        let (from_mean, w) = self.field_draw(m, &noise(FIELD_STREAM, m));
        let effects = (subjects.iter().enumerate())
            .map(|(i, id)| self.effects_draw(i, q, &from_mean, &noise(id, q)))
            .collect();
        FieldDraw { w, effects }
    }

    /// The field's dimension.
    pub fn dimension(&self) -> usize {
        effects_of(self.global.len())
    }
}

/// `k` where `k + k (k + 1) / 2` is `length`.
fn effects_of(length: usize) -> usize {
    (0..=length)
        .find(|k| FAMILY.parameters(*k) == length)
        .unwrap_or(0)
}

/// One coherent draw: a field and every subject's effects given it.
#[derive(Debug, Clone, PartialEq)]
pub struct FieldDraw {
    pub w: Vec<f64>,
    /// In whitened coordinates, `eta = B_Omega xi`.
    pub effects: Vec<Vec<f64>>,
}

/// The bound at a point, by part, with its gradients.
#[derive(Debug, Clone, PartialEq)]
pub struct FieldBound {
    /// `sum_i E_q[obs_i]` over the draws.
    pub observation: f64,
    /// `KL(q(w) || N(0, I))`, once.
    pub field_divergence: f64,
    /// `sum_i E_q(w)[KL(q_i(xi | w) || N(0, I))]`.
    pub effects_divergence: f64,
    /// Over the state, shaped as it is.
    pub gradient: FieldPosterior,
    /// Over the conventional parameters' chart coordinates.
    pub population_gradient: Vec<f64>,
}

impl FieldBound {
    pub fn value(&self) -> f64 {
        self.observation + self.field_divergence + self.effects_divergence
    }
}

/// The population, the field's map and the noise in force.
pub struct FieldObjective<'a> {
    pub population: &'a SegmentedPopulation,
    pub policy: &'a RuntimePolicy,
    base: &'a ExecutableModelPlan,
    map: CoefficientMap,
    /// Every chart coordinate of the plan; the field's slots are overwritten at each draw.
    coordinates: Vec<f64>,
    /// The field coefficients' chart coordinates, in the map's order.
    field: Vec<usize>,
    /// The same coefficients among all the plan's fixed effects, held ones included.
    field_fixed: Vec<usize>,
    /// The conventional parameters' chart coordinates.
    conventional: Vec<usize>,
    effects: usize,
    /// By draw.
    field_noise: Vec<Vec<f64>>,
    /// By subject, then draw.
    effects_noise: Vec<Vec<Vec<f64>>>,
    programs: Vec<Mutex<SubjectGradientProgram>>,
    route: Option<SubjectGradientRoute>,
}

/// One draw of one subject.
struct Pair {
    value: f64,
    field: Vec<f64>,
    effects: Vec<f64>,
    population: Vec<f64>,
}

impl<'a> FieldObjective<'a> {
    pub fn new(
        base: &'a ExecutableModelPlan,
        population: &'a SegmentedPopulation,
        policy: &'a RuntimePolicy,
        coefficients: &[SemanticId],
        map: CoefficientMap,
        effects: usize,
    ) -> Result<Self> {
        let refuse = |what: String| {
            Err(MantraError::Validation(format!(
                "the global field's coefficients: {what}"
            )))
        };
        if coefficients.len() != map.dimension() {
            return refuse(format!(
                "{} parameters are named and the prior has {} coefficients",
                coefficients.len(),
                map.dimension()
            ));
        }
        let free = base.free_fixed_parameter_ids();
        let mut field: Vec<usize> = Vec::with_capacity(coefficients.len());
        for id in coefficients {
            let Some(at) = free.iter().position(|p| p == id) else {
                return refuse(format!("{} is no free fixed effect of the plan", id.0));
            };
            let declared = base.model.parameters.iter().find(|p| p.id == *id);
            if !declared.is_some_and(|p| matches!(p.domain, mantra_model::ParameterDomain::Real)) {
                return refuse(format!(
                    "{} is not on the real domain, so its Gaussian prior would be on a chart",
                    id.0
                ));
            }
            if field.contains(&at) {
                return refuse(format!("{} is named twice", id.0));
            }
            field.push(at);
        }
        let coordinates = coordinates_of(base)?;
        let conventional = (0..coordinates.len())
            .filter(|c| !field.contains(c))
            .collect();
        let field_fixed = (coefficients.iter())
            .filter_map(|id| base.fixed_parameter_ids.iter().position(|p| p == id))
            .collect();
        Ok(Self {
            population,
            policy,
            base,
            field_fixed,
            map,
            coordinates,
            field,
            conventional,
            effects,
            field_noise: Vec::new(),
            effects_noise: Vec::new(),
            programs: Vec::new(),
            route: crate::variational::fit::declared_route(policy)?,
        })
    }

    pub fn field_dimension(&self) -> usize {
        self.map.dimension()
    }

    pub fn effects_dimension(&self) -> usize {
        self.effects
    }

    /// The conventional parameters' coordinates at the plan's start.
    pub fn conventional_start(&self) -> Vec<f64> {
        (self.conventional.iter())
            .map(|&c| self.coordinates[c])
            .collect()
    }

    pub(super) fn conventional_coordinates(&self) -> &[usize] {
        &self.conventional
    }

    /// The fewest draws whose joint second moment can be the identity.
    pub fn fewest_draws(&self) -> usize {
        2 * (self.map.dimension() + self.effects)
    }

    /// The draws of run `run`: antithetic pairs, mapped so that over the field's noise and each
    /// subject's together the second moment is the identity. The field's part is one stream of
    /// the population's and comes out of the map the same for every subject, because the map is
    /// lower triangular and the field's coordinates come first. With matched moments the bound of
    /// a linear Gaussian law is exact at any number of draws.
    pub fn draw_noise(&mut self, seed: u64, run: &str, draws: usize) -> Result<()> {
        let (m, q, half) = (self.map.dimension(), self.effects, draws / 2);
        if !draws.is_multiple_of(2) || draws < self.fewest_draws() {
            return Err(MantraError::Validation(format!(
                "the global field's draws: an even number of at least {} is needed for {m} \
                 coefficients and {q} effects, got {draws}: with fewer, a direction of the \
                 posterior no draw moves along has no likelihood term",
                self.fewest_draws()
            )));
        }
        let rows = |id: &str, d: usize| -> Vec<Vec<f64>> {
            let mut rng = KeyedRng::new(seed, Some(run), 0, id, "reparameterization");
            (0..half)
                .map(|_| rng.sample_standard_normal_vector(d))
                .collect()
        };
        let shared = rows(FIELD_STREAM, m);
        let mapped = mantra_exec::try_map(Axis::Subject, &self.population.subjects, |subject| {
            let raw: Vec<Vec<f64>> = (shared.iter())
                .zip(rows(&subject.subject.0, q))
                .map(|(w, xi)| w.iter().copied().chain(xi).collect())
                .collect();
            matched(raw)
        })?;
        let signed = |rows: &[Vec<f64>], part: std::ops::Range<usize>| -> Vec<Vec<f64>> {
            rows.iter()
                .flat_map(|e| {
                    let plus = e[part.clone()].to_vec();
                    let minus = plus.iter().map(|v| -v).collect();
                    [plus, minus]
                })
                .collect()
        };
        let Some(first) = mapped.first() else {
            return Err(MantraError::Validation(
                "the population has no subject".into(),
            ));
        };
        self.field_noise = signed(first, 0..m);
        self.effects_noise = mapped.iter().map(|e| signed(e, m..m + q)).collect();
        self.programs = (0..draws * mapped.len())
            .map(|_| Mutex::default())
            .collect();
        Ok(())
    }

    /// The plan whose field is `w` and whose conventional parameters are at `psi`.
    pub fn plan_at(&self, psi: &[f64], w: &[f64]) -> Result<ExecutableModelPlan> {
        let mut at = self.coordinates.clone();
        for (&c, v) in self.conventional.iter().zip(psi) {
            at[c] = *v;
        }
        for (&c, v) in self.field.iter().zip(self.map.coefficients(w)) {
            at[c] = v;
        }
        apply_coordinates_of(self.base, &at)
    }

    /// Where `ids` sit among the plan's fixed effects.
    pub(super) fn fixed_positions(&self, ids: &[SemanticId]) -> Result<Vec<usize>> {
        (ids.iter())
            .map(|id| {
                let at = self.base.fixed_parameter_ids.iter().position(|p| p == id);
                at.ok_or_else(|| {
                    MantraError::Validation(format!("{} is no fixed effect of the plan", id.0))
                })
            })
            .collect()
    }

    /// A derivative over the plan's fixed effects, over the whitened field coefficients.
    pub(super) fn whitened_field_row(&self, by_fixed: &[f64]) -> Vec<f64> {
        let own: Vec<f64> = self.field_fixed.iter().map(|&c| by_fixed[c]).collect();
        self.map.pull_back(&own)
    }

    /// One population point per draw of the field.
    pub(super) fn plans(
        &self,
        psi: &[f64],
        fields: &[Vec<f64>],
    ) -> Result<Vec<ExecutableModelPlan>> {
        mantra_exec::try_map(Axis::Draw, fields, |w| self.plan_at(psi, w))
    }

    pub(super) fn points<'p>(
        &self,
        plans: &'p [ExecutableModelPlan],
    ) -> Result<Vec<PopulationPoint<'p>>> {
        (plans.iter())
            .map(|plan| PopulationPoint::new(plan, self.route, self.policy.generic_ode_solver))
            .collect()
    }

    /// The bound and its gradients at the draws in force. A draw that cannot be evaluated is an
    /// error naming it: it is never averaged over the rest.
    pub fn evaluate(&self, psi: &[f64], state: &FieldPosterior) -> Result<FieldBound> {
        let (m, q) = (self.map.dimension(), self.effects);
        let (draws, subjects) = (self.field_noise.len(), self.population.subjects.len());
        let fields: Vec<(Vec<f64>, Vec<f64>)> = (self.field_noise.iter())
            .map(|e| state.field_draw(m, e))
            .collect();
        let at: Vec<Vec<f64>> = fields.iter().map(|(_, w)| w.clone()).collect();
        let plans = self.plans(psi, &at)?;
        let points = self.points(&plans)?;
        let pairs: Vec<usize> = (0..draws * subjects).collect();
        let found = mantra_exec::try_map(Axis::Subject, &pairs, |&pair| {
            let (k, i) = (pair / subjects, pair % subjects);
            let subject = &self.population.subjects[i];
            let xi = state.effects_draw(i, q, &fields[k].0, &self.effects_noise[i][k]);
            let mut program = self.programs[pair].lock().expect("a draw's program");
            let named = |e: MantraError| {
                MantraError::Numerical(format!(
                    "subject {}, field draw {k}: {e}",
                    subject.subject.0
                ))
            };
            let at = points[k].subject(subject).map_err(named)?;
            let joint = at.joint_gradient(&xi, &mut program).map_err(named)?;
            let effects: Vec<f64> = (joint.latent_gradient.iter().zip(&xi))
                .map(|(g, x)| g - x)
                .collect();
            let coefficients: Vec<f64> = (self.field.iter())
                .map(|&c| joint.theta_gradient[c])
                .collect();
            let pair = Pair {
                value: joint.conditional_nll - 0.5 * xi.iter().map(|x| x * x).sum::<f64>(),
                field: self.map.pull_back(&coefficients),
                effects,
                population: (self.conventional.iter())
                    .map(|&c| joint.theta_gradient[c])
                    .collect(),
            };
            let all = pair
                .field
                .iter()
                .chain(&pair.effects)
                .chain(&pair.population);
            if !pair.value.is_finite() || all.into_iter().any(|g| !g.is_finite()) {
                return Err(named(MantraError::Numerical(
                    "the observation term or its gradient is not finite".into(),
                )));
            }
            Ok(pair)
        })?;

        let order = self.policy.execution.reduction();
        let weight = 1.0 / draws as f64;
        let mut observation = Accumulator::scalar(order);
        let mut population_gradient = Accumulator::vector(order, self.conventional.len());
        let mut gradient = state.zeros();
        // What moves the field's factor and not its mean: `xi` follows `w - m`.
        let mut through_factor = vec![0.0; state.global.len()];
        for (k, of_draw) in found.chunks(subjects).enumerate() {
            let mut direct = vec![0.0; m];
            let mut through = vec![0.0; m];
            for (i, pair) in of_draw.iter().enumerate() {
                observation.add(&pair.value);
                population_gradient.add_slice(&pair.population);
                let own = &mut gradient.subjects[i];
                let noise = &self.effects_noise[i][k];
                let posterior = &state.subjects[i];
                FAMILY.pull_back(
                    q,
                    &posterior.local,
                    noise,
                    &pair.effects,
                    weight,
                    &mut own.local,
                );
                for (row, g) in own.coupling.iter_mut().zip(&pair.effects) {
                    for (c, d) in row.iter_mut().zip(&fields[k].0) {
                        *c += weight * g * d;
                    }
                }
                for (sum, g) in direct.iter_mut().zip(&pair.field) {
                    *sum += g;
                }
                let coupled = transpose_times(&posterior.coupling, &pair.effects, m);
                for (sum, g) in through.iter_mut().zip(coupled) {
                    *sum += g;
                }
            }
            let e = &self.field_noise[k];
            FAMILY.pull_back(m, &state.global, e, &direct, weight, &mut gradient.global);
            FAMILY.pull_back(m, &state.global, e, &through, weight, &mut through_factor);
        }

        let field_divergence = FAMILY.divergence(m, &state.global, &mut gradient.global)?;
        let mut effects_divergence = Accumulator::scalar(order);
        let factor = unit_images(m, &state.global);
        for (own, posterior) in gradient.subjects.iter_mut().zip(&state.subjects) {
            let mut value = FAMILY.divergence(q, &posterior.local, &mut own.local)?;
            // `0.5 tr(C S C')`, one column of the field's factor at a time.
            for (j, column) in factor.iter().enumerate() {
                let image = times(&posterior.coupling, column);
                value += 0.5 * image.iter().map(|v| v * v).sum::<f64>();
                for (row, v) in own.coupling.iter_mut().zip(&image) {
                    for (c, l) in row.iter_mut().zip(column) {
                        *c += v * l;
                    }
                }
                let back = transpose_times(&posterior.coupling, &image, m);
                let mut unit = vec![0.0; m];
                unit[j] = 1.0;
                FAMILY.pull_back(m, &state.global, &unit, &back, 1.0, &mut through_factor);
            }
            effects_divergence.add(&value);
        }
        for (g, f) in gradient.global[m..].iter_mut().zip(&through_factor[m..]) {
            *g += f;
        }
        Ok(FieldBound {
            observation: weight * observation.finish(),
            field_divergence,
            effects_divergence: effects_divergence.finish(),
            gradient,
            population_gradient: (population_gradient.finish().into_iter())
                .map(|g| weight * g)
                .collect(),
        })
    }

    /// Whether every solve of every draw succeeds, by the observation term's value at `draws`
    /// draws of their own, and its mean over them: `(values by draw, failures)`.
    pub(super) fn observation_values(
        &self,
        psi: &[f64],
        draws: &[FieldDraw],
    ) -> Result<Vec<Vec<std::result::Result<f64, String>>>> {
        let fields: Vec<Vec<f64>> = draws.iter().map(|d| d.w.clone()).collect();
        let plans = self.plans(psi, &fields)?;
        let points = self.points(&plans)?;
        let subjects = self.population.subjects.len();
        let pairs: Vec<usize> = (0..draws.len() * subjects).collect();
        let values = mantra_exec::map(Axis::Subject, &pairs, |&pair| {
            let (k, i) = (pair / subjects, pair % subjects);
            let at = points[k]
                .subject(&self.population.subjects[i])
                .map_err(|e| e.to_string())?;
            match at.observation_value(&draws[k].effects[i]) {
                Ok(v) if v.is_finite() => Ok(v),
                Ok(v) => Err(format!("the observation term is {v}")),
                Err(e) => Err(e.to_string()),
            }
        });
        let mut values = values.into_iter();
        Ok((0..draws.len())
            .map(|_| values.by_ref().take(subjects).collect())
            .collect())
    }
}

/// The columns of the structured family's lower factor.
pub(super) fn unit_images(m: usize, p: &[f64]) -> Vec<Vec<f64>> {
    let entry = |i: usize, j: usize| p[m + i * (i + 1) / 2 + j];
    (0..m)
        .map(|j| {
            (0..m)
                .map(|i| match i.cmp(&j) {
                    std::cmp::Ordering::Less => 0.0,
                    std::cmp::Ordering::Equal => math::exp(entry(j, j)),
                    std::cmp::Ordering::Greater => entry(i, j),
                })
                .collect()
        })
        .collect()
}

/// `rows` mapped so that their second moment is the identity.
fn matched(rows: Vec<Vec<f64>>) -> Result<Vec<Vec<f64>>> {
    let d = rows[0].len();
    let second: Vec<Vec<f64>> = (0..d)
        .map(|a| {
            (0..d)
                .map(|b| rows.iter().map(|e| e[a] * e[b]).sum::<f64>() / rows.len() as f64)
                .collect()
        })
        .collect();
    let factor = mantra_model::cholesky(&second)?;
    rows.iter()
        .map(|row| mantra_engine::solve_cholesky_forward_substitution(&factor, row))
        .collect()
}

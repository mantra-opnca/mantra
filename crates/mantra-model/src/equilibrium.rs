//! The equilibrium a declared state start settles to (issue #329, slice 3; `docs/qsp.md`,
//! "Equilibrated initial states").
//!
//! A state start that declares `equilibrate` begins at a root `x*` of the dynamics `f(x, p) = 0`
//! reached from the declared initial state `x0`, never at `x0` itself. Each conserved total holds
//! where it started: a state whose derivative is the constant zero keeps its value, and each
//! conserved moiety of the declared reactions (`reactions.rs`, exact) keeps `c' x = c' x0`. Those
//! rows replace as many rows of `f`, chosen by elimination on the conservation rows, so the system
//! solved is square, `R(x) = 0`. A conserved total the model does not declare leaves `R_x`
//! singular, and the solve refuses it by name rather than picking a root.
//!
//! The root is found on values: damped Newton from `x0`, and under `auto`, where Newton fails,
//! pseudo-transient continuation (backward-Euler steps of the dynamics, whose step grows as the
//! residual falls, each keeping every conserved total) polished by Newton. Its derivatives are the
//! implicit ones, `dx*/dp = -R_x^-1 R_p` and its higher orders, whatever found the value: the
//! chord iteration `x <- x - J^-1 R(x, p)` run on the caller's carrier from the root, with `J` the
//! value of `R_x` there, gains at least one exact derivative order per step (the error's lowest
//! order is multiplied by `I - J^-1 R_x`, whose value is zero), so [`CHORD_STEPS`] steps give
//! every order a carrier holds.
//!
//! Dynamics that read the event time only to switch (a `select` comparing it with data or
//! parameters: a step input) are autonomous once every switch has passed, and it is there that a
//! run from the state start settles, so the root is of those dynamics (issue #479,
//! `late_instant`). Dynamics that read the time otherwise have no equilibrium and are refused.

use crate::{
    CompiledComponent, CompiledGenericOdeDosing, CompiledOdeComponent, DualNumber,
    ExecutableModelPlan, Expression, ForwardValue, SemanticId,
};
use mantra_types::equilibration::{RootMethod, StartEquilibration};
use mantra_types::{MantraError, Result};
use nalgebra::{DMatrix, DVector};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Chord steps run on the caller's carrier from the root: one per derivative order of the
/// fourth-order carrier, and one more.
pub const CHORD_STEPS: usize = 5;

/// Newton steps taken past the root test, each kept only where it lowers the residual, so the
/// root the chord steps start from is at rounding.
const POLISH_STEPS: usize = 2;

/// What one attempt at the root did.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RootAttemptMethod {
    Newton,
    /// Pseudo-transient continuation, then Newton.
    Continuation,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RootAttempt {
    pub method: RootAttemptMethod,
    pub iterations: usize,
    /// The scaled residual where the attempt converged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub residual: Option<f64>,
    pub converged: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<String>,
}

/// A conserved total: `coefficients . x = coefficients . x0`, in place of `f`'s row `replaces`.
#[derive(Debug, Clone, PartialEq)]
pub struct ConservationRow {
    pub replaces: usize,
    pub coefficients: Vec<f64>,
    /// Where it comes from: a constant state or a declared reaction's moiety.
    pub source: String,
}

/// The root of a state start's equilibration, on values.
#[derive(Debug, Clone)]
pub struct Equilibrium {
    pub states: Vec<SemanticId>,
    pub root: Vec<f64>,
    /// `f(x*)`, each state's rate at the root under the conditions it was found under.
    pub rates: Vec<f64>,
    /// `max_i |f_i(x*)| / (|x*_i| + absolute_floor)`.
    pub residual: f64,
    pub attempts: Vec<RootAttempt>,
    pub conservation: Vec<ConservationRow>,
    /// `f_x` at the root.
    pub jacobian: Vec<Vec<f64>>,
    /// The inverse of the square system's Jacobian `R_x` at the root.
    inverse: DMatrix<f64>,
}

impl Equilibrium {
    /// The eigenvalues of `f_x` at the root on the directions the conserved totals leave free,
    /// `Q' f_x Q` for an orthonormal basis `Q` of the conservation rows' null space, as
    /// `(re, im)` pairs sorted by real part. A conserved direction's own zero is not among them.
    pub fn free_spectrum(&self) -> Vec<(f64, f64)> {
        let n = self.root.len();
        let jacobian = DMatrix::from_fn(n, n, |i, j| self.jacobian[i][j]);
        // Gram-Schmidt over the conservation rows, then over the unit vectors: the vectors past
        // the rows' own span are the free directions.
        let mut basis: Vec<DVector<f64>> = Vec::new();
        let mut free = Vec::new();
        let candidates = self
            .conservation
            .iter()
            .map(|row| (DVector::from_vec(row.coefficients.clone()), false))
            .chain((0..n).map(|e| (DVector::from_fn(n, |i, _| f64::from(i == e)), true)));
        for (mut v, is_free) in candidates {
            for b in &basis {
                let projection = b.dot(&v);
                v -= b * projection;
            }
            let norm = v.norm();
            if norm > 1e-8 {
                let unit = v / norm;
                if is_free {
                    free.push(unit.clone());
                }
                basis.push(unit);
            }
        }
        if free.is_empty() {
            return Vec::new();
        }
        let q = DMatrix::from_columns(&free);
        let restricted = q.transpose() * jacobian * &q;
        let mut eigenvalues: Vec<(f64, f64)> = restricted
            .complex_eigenvalues()
            .iter()
            .map(|z| (z.re, z.im))
            .collect();
        eigenvalues.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
        eigenvalues
    }
}

impl ExecutableModelPlan {
    /// `fixed` with the subject's covariates and, in their place, any pre-condition's values
    /// (PEtab's pre-equilibration): what an equilibration is solved under. A pre-condition
    /// covariate the model does not read at subject level is refused by name.
    pub fn equilibration_conditions<T: DualNumber>(
        &self,
        fixed: &BTreeMap<SemanticId, T>,
        random: &BTreeMap<SemanticId, T>,
        dimension: usize,
        request: &StartEquilibration,
    ) -> Result<BTreeMap<SemanticId, T>> {
        let mut conditioned = fixed.clone();
        self.extend_fixed_with_covariates(&mut conditioned);
        for (id, value) in &request.covariates {
            let id = SemanticId(id.clone());
            if !self.binding.resolved_covariates.contains_key(&id) {
                return Err(MantraError::Validation(format!(
                    "the state start's equilibration sets covariate {}, which is not a \
                     subject-level covariate the model reads (issue #329)",
                    id.0
                )));
            }
            conditioned.insert(id, T::constant(*value, dimension));
        }
        if self.dynamics_read_time() {
            self.switch_late(&mut conditioned, random, dimension)?;
        }
        Ok(conditioned)
    }

    /// Whether the dynamics read the event time in the comparison of a `select` alone, so that
    /// they no longer change once every such switch has passed (issue #479). An anchored clock, a
    /// time-varying input and a time in any value count as reading it otherwise.
    pub fn dynamics_only_switch_in_time(&self) -> bool {
        fn walk(plan: &ExecutableModelPlan, value: &serde_json::Value, compared: bool) -> bool {
            match value {
                serde_json::Value::Object(map) => {
                    let op = map.get("op").and_then(serde_json::Value::as_str);
                    match op {
                        Some("time") => return compared,
                        Some(op) if crate::CLOCK_OPS.contains(&op) => return false,
                        Some("individual") => {
                            let definition = map
                                .get("id")
                                .and_then(serde_json::Value::as_str)
                                .map(|id| SemanticId(id.into()))
                                .filter(|id| plan.time_scoped_parameters.contains(id))
                                .and_then(|id| plan.individual_parameter_definitions.get(&id));
                            return definition.is_none_or(|definition| {
                                serde_json::to_value(definition)
                                    .is_ok_and(|value| walk(plan, &value, compared))
                            });
                        }
                        _ => {}
                    }
                    let smoothed = map.get("smoothing").is_some_and(|s| !s.is_null());
                    map.iter().all(|(field, child)| {
                        let side = op == Some("select")
                            && !smoothed
                            && matches!(field.as_str(), "lhs" | "rhs");
                        walk(plan, child, compared || side)
                    })
                }
                serde_json::Value::Array(items) => {
                    items.iter().all(|item| walk(plan, item, compared))
                }
                _ => true,
            }
        }
        let CompiledComponent::GenericOde(ode) = &self.kernel else {
            return false;
        };
        !self.model.has_dose_inputs()
            && ode.clock_switches.iter().all(|switch| {
                switch.covariates.iter().all(|id| {
                    !id.0.starts_with("__clock::")
                        && !self.series_backed_covariates.contains_key(id)
                })
            })
            && ode.derivatives.iter().all(|derivative| {
                serde_json::to_value(derivative).is_ok_and(|value| walk(self, &value, false))
            })
    }

    /// Puts into `conditioned` an instant after every switch of the dynamics, and the side each
    /// moving switch is on there. No derivative: the dynamics are constant in time around it.
    fn switch_late<T: DualNumber>(
        &self,
        conditioned: &mut BTreeMap<SemanticId, T>,
        random: &BTreeMap<SemanticId, T>,
        dimension: usize,
    ) -> Result<()> {
        let CompiledComponent::GenericOde(ode) = &self.kernel else {
            return Ok(());
        };
        let values = |map: &BTreeMap<SemanticId, T>| {
            map.iter()
                .map(|(id, value)| (id.clone(), value.value()))
                .collect::<BTreeMap<_, _>>()
        };
        let (fixed, effects) = (values(conditioned), values(random));
        let evaluate = |expression: &Expression| {
            crate::evaluate_expression(
                expression,
                &self.individual_parameter_definitions,
                &fixed,
                &effects,
                &mut BTreeMap::new(),
                &mut std::collections::BTreeSet::new(),
                None,
            )
        };
        let mut lines = Vec::new();
        for switch in &ode.clock_switches {
            lines.push((evaluate(&switch.slope)?, evaluate(&switch.offset)?));
        }
        let late = lines
            .iter()
            .filter(|(slope, _)| *slope != 0.0)
            .map(|(slope, offset)| (offset / slope).abs())
            .fold(1.0_f64, f64::max)
            * 2.0;
        if !late.is_finite() {
            return Err(MantraError::Numerical(
                "the state start's equilibration: a switch of the dynamics in time has no finite \
                 instant"
                    .into(),
            ));
        }
        conditioned.insert(
            crate::time_leaf_synthetic_id(),
            T::constant(late, dimension),
        );
        for (index, (switch, (slope, offset))) in ode.clock_switches.iter().zip(&lines).enumerate()
        {
            if switch.moving {
                let side = if slope * late + offset > 0.0 {
                    1.0
                } else {
                    0.0
                };
                conditioned.insert(crate::switch_side_id(index), T::constant(side, dimension));
            }
        }
        Ok(())
    }

    /// The equilibrium of a state start at `time` on values, as the engine finds it: the
    /// declared initial state there and the dynamics both under `request`'s conditions, from the
    /// parameter values `fixed` and random effects `random`. What a certificate reads.
    pub fn equilibrium_at(
        &self,
        fixed: &BTreeMap<SemanticId, f64>,
        random: &BTreeMap<SemanticId, f64>,
        time: f64,
        request: &StartEquilibration,
    ) -> Result<Equilibrium> {
        let lift = |map: &BTreeMap<SemanticId, f64>| {
            map.iter()
                .map(|(id, v)| (id.clone(), ForwardValue::constant(*v, 0)))
                .collect::<BTreeMap<_, _>>()
        };
        let random = lift(random);
        let conditioned = self.equilibration_conditions(&lift(fixed), &random, 0, request)?;
        let start: Vec<f64> = self
            .equilibration_start(&conditioned, &random, 0, time.into(), request)?
            .into_iter()
            .map(|v| v.value)
            .collect();
        let values = |map: &BTreeMap<SemanticId, ForwardValue>| {
            map.iter()
                .map(|(id, v)| (id.clone(), v.value))
                .collect::<BTreeMap<_, _>>()
        };
        self.solve_equilibrium(&values(&conditioned), &values(&random), &start, request)
    }

    /// Where an equilibration starts: the declared initial state at `at`, then the request's
    /// declared state assignment over the states it names, both under `conditioned`.
    pub(crate) fn equilibration_start<T: DualNumber>(
        &self,
        conditioned: &BTreeMap<SemanticId, T>,
        random: &BTreeMap<SemanticId, T>,
        dimension: usize,
        at: crate::clocks::ClockInstant,
        request: &StartEquilibration,
    ) -> Result<Vec<T>> {
        let declared = self.initial_state_forward(conditioned, random, dimension, at.clone())?;
        let n = self.kernel.compartment_names().len();
        let mut start: Vec<T> = (0..n)
            .map(|i| {
                declared
                    .get(i)
                    .cloned()
                    .flatten()
                    .unwrap_or_else(|| T::constant(0.0, dimension))
            })
            .collect();
        if let Some(id) = &request.assignment {
            let mut assigned_at = at;
            assigned_at.assignment = Some(SemanticId(id.clone()));
            let assigned =
                self.initial_state_forward(conditioned, random, dimension, assigned_at)?;
            for (slot, value) in start.iter_mut().zip(assigned) {
                if let Some(value) = value {
                    *slot = value;
                }
            }
        }
        Ok(start)
    }

    /// The component an equilibration runs on, or a refusal naming why it cannot.
    fn equilibrium_component(&self) -> Result<&CompiledOdeComponent> {
        let CompiledComponent::GenericOde(ode) = &self.kernel else {
            return Err(MantraError::Unsupported(
                "an equilibrated state start needs a generic_ode component: the closed-form \
                 kernels have no right-hand side to find a root of (issue #329)"
                    .into(),
            ));
        };
        if ode.quadratures > 0 {
            return Err(MantraError::Unsupported(
                "an equilibrated state start is refused beside an integral-family processed \
                 value: its hidden quadrature has no equilibrium (issue #329)"
                    .into(),
            ));
        }
        if matches!(ode.dosing, CompiledGenericOdeDosing::Transit { .. }) {
            return Err(MantraError::Unsupported(
                "an equilibrated state start is refused on a transit-dosed generic_ode, whose \
                 input is dose history rather than state (issue #329)"
                    .into(),
            ));
        }
        if self.dynamics_read_time() && !self.dynamics_only_switch_in_time() {
            return Err(MantraError::Unsupported(
                "an equilibrated state start is refused where the dynamics read the event time \
                 other than to switch at an instant: a system whose dynamics keep changing with \
                 time has no equilibrium (issue #329)"
                    .into(),
            ));
        }
        Ok(ode)
    }

    /// The conserved totals of the component, each with the row of `f` it replaces: a state
    /// whose derivative is the constant zero, then each conserved moiety of the declared
    /// reactions, a row the earlier ones span dropped. The replaced rows are the pivots of an
    /// elimination on the conservation rows, so `R_x` is nonsingular wherever `f_x` is on the
    /// directions the totals leave free.
    pub fn conservation_rows(&self) -> Result<Vec<ConservationRow>> {
        let ode = self.equilibrium_component()?;
        let n = ode.compartments.len();
        let mut rows: Vec<(Vec<f64>, String)> = Vec::new();
        for (i, derivative) in ode.derivatives.iter().enumerate() {
            if matches!(derivative, Expression::Constant { value } if *value == 0.0) {
                let mut row = vec![0.0; n];
                row[i] = 1.0;
                rows.push((row, format!("the constant state {}", ode.compartments[i].0)));
            }
        }
        if let Some(moieties) = ode.reactions.as_ref().and_then(|r| r.conserved.as_ref()) {
            for moiety in moieties {
                let mut row = vec![0.0; n];
                for (state, coefficient) in &moiety.coefficients {
                    if let Some(i) = ode.compartments.iter().position(|c| c == state) {
                        row[i] = *coefficient;
                    }
                }
                let named: Vec<String> = moiety
                    .coefficients
                    .iter()
                    .map(|(state, c)| format!("{c} {}", state.0))
                    .collect();
                rows.push((row, format!("the conserved total {}", named.join(" + "))));
            }
        }
        // Elimination with partial pivoting over a working copy picks each kept row's pivot
        // state; a row that reduces to zero repeats the earlier ones and is dropped.
        let mut work: Vec<Vec<f64>> = rows.iter().map(|(row, _)| row.clone()).collect();
        let mut used = vec![false; n];
        let mut kept = Vec::new();
        for k in 0..work.len() {
            let scale = rows[k].0.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            let pivot = (0..n)
                .filter(|j| !used[*j])
                .max_by(|a, b| work[k][*a].abs().total_cmp(&work[k][*b].abs()))
                .filter(|j| work[k][*j].abs() > 1e-12 * scale);
            let Some(pivot) = pivot else {
                continue;
            };
            used[pivot] = true;
            let (done, rest) = work.split_at_mut(k + 1);
            let row = &done[k];
            for later in rest {
                let factor = later[pivot] / row[pivot];
                if factor != 0.0 {
                    for (entry, value) in later.iter_mut().zip(row) {
                        *entry -= factor * value;
                    }
                }
            }
            kept.push(ConservationRow {
                replaces: pivot,
                coefficients: rows[k].0.clone(),
                source: rows[k].1.clone(),
            });
        }
        Ok(kept)
    }

    /// `f(x)` and `f_x` on values, at `x`, under `fixed` and `random`.
    fn rhs_and_jacobian(
        &self,
        ode: &CompiledOdeComponent,
        fixed: &BTreeMap<SemanticId, f64>,
        random: &BTreeMap<SemanticId, f64>,
        x: &[f64],
    ) -> Result<(Vec<f64>, DMatrix<f64>)> {
        let n = x.len();
        let constant = |map: &BTreeMap<SemanticId, f64>| {
            map.iter()
                .map(|(id, v)| (id.clone(), ForwardValue::constant(*v, n)))
                .collect::<BTreeMap<_, _>>()
        };
        let (fixed, random) = (constant(fixed), constant(random));
        let state: BTreeMap<SemanticId, ForwardValue> = ode
            .compartments
            .iter()
            .enumerate()
            .map(|(i, id)| {
                let mut derivatives = vec![0.0; n];
                derivatives[i] = 1.0;
                (
                    id.clone(),
                    ForwardValue {
                        value: x[i],
                        derivatives,
                    },
                )
            })
            .collect();
        let mut scratch = Vec::new();
        self.ode_tape_forward(&fixed, &random, &state, &mut scratch)?;
        let slots = self
            .ode_tape_output_slots()
            .expect("a generic_ode component has a tape");
        let mut f = vec![0.0; n];
        let mut jacobian = DMatrix::zeros(n, n);
        for (i, &slot) in slots.iter().enumerate().take(n) {
            f[i] = scratch[slot].value;
            for j in 0..n {
                jacobian[(i, j)] = scratch[slot].derivatives.get(j).copied().unwrap_or(0.0);
            }
        }
        if let Some(i) = f.iter().position(|v| !v.is_finite()) {
            return Err(MantraError::Numerical(format!(
                "the dynamics of {} are not finite at the trial state",
                ode.compartments[i].0
            )));
        }
        Ok((f, jacobian))
    }

    /// Finds the root of a state start's equilibration on values: `x0` the declared initial
    /// state, `fixed` and `random` with any pre-condition's covariate values already in place.
    pub fn solve_equilibrium(
        &self,
        fixed: &BTreeMap<SemanticId, f64>,
        random: &BTreeMap<SemanticId, f64>,
        x0: &[f64],
        request: &StartEquilibration,
    ) -> Result<Equilibrium> {
        self.solve_equilibrium_under(fixed, random, x0, &[], request)
    }

    /// [`Self::solve_equilibrium`] of `f(x, p) + inflow = 0`, a constant inflow into each state
    /// (`inflow` empty for none): the state a constant infusion settles to (issue #495). An
    /// inflow into a state of a conserved total has no equilibrium and is refused.
    fn solve_equilibrium_under(
        &self,
        fixed: &BTreeMap<SemanticId, f64>,
        random: &BTreeMap<SemanticId, f64>,
        x0: &[f64],
        inflow: &[f64],
        request: &StartEquilibration,
    ) -> Result<Equilibrium> {
        request.validate()?;
        let ode = self.equilibrium_component()?;
        let n = ode.compartments.len();
        let conservation = self.conservation_rows()?;
        for row in &conservation {
            if row
                .coefficients
                .iter()
                .zip(inflow)
                .any(|(c, r)| c * r != 0.0)
            {
                return Err(MantraError::Numerical(format!(
                    "a constant inflow into {} grows without end: there is no equilibrium",
                    row.source
                )));
            }
        }
        let evaluate = |x: &[f64]| -> Result<(Vec<f64>, DMatrix<f64>)> {
            let (mut f, jacobian) = self.rhs_and_jacobian(ode, fixed, random, x)?;
            for (rate, inflow) in f.iter_mut().zip(inflow) {
                *rate += inflow;
            }
            Ok((f, jacobian))
        };
        let floor = request.absolute_floor;
        let scaled = |f: &[f64], x: &[f64]| {
            f.iter()
                .zip(x)
                .map(|(fi, xi)| fi.abs() / (xi.abs() + floor))
                .fold(0.0_f64, f64::max)
        };
        // The square system: `f` with each conservation row in place of its pivot's row.
        let square = |f: &[f64], jacobian: &DMatrix<f64>, x: &[f64]| {
            let mut r = f.to_vec();
            let mut j = jacobian.clone();
            for row in &conservation {
                r[row.replaces] = row
                    .coefficients
                    .iter()
                    .zip(x.iter().zip(x0))
                    .map(|(c, (xi, x0i))| c * (xi - x0i))
                    .sum();
                for k in 0..n {
                    j[(row.replaces, k)] = row.coefficients[k];
                }
            }
            (r, j)
        };
        let norm = |r: &[f64], x: &[f64]| {
            r.iter()
                .zip(x)
                .map(|(ri, xi)| (ri / (xi.abs() + floor)).powi(2))
                .sum::<f64>()
                .sqrt()
        };
        let passes = |f: &[f64], r: &[f64], x: &[f64]| {
            scaled(f, x) <= request.residual_tolerance
                && conservation.iter().all(|row| {
                    let total: f64 = row
                        .coefficients
                        .iter()
                        .zip(x0)
                        .map(|(c, v)| (c * v).abs())
                        .sum();
                    r[row.replaces].abs() <= 1e-10 * (total + floor)
                })
        };

        // Damped Newton from `start`, each step halved until the scaled residual norm falls; past
        // the root test, up to `POLISH_STEPS` more steps that lower it.
        let newton = |start: Vec<f64>| -> (Vec<f64>, usize, Result<f64>) {
            let mut x = start;
            let mut used = 0;
            let mut polished = 0;
            loop {
                let (f, jacobian) = match evaluate(&x) {
                    Ok(value) => value,
                    Err(error) => return (x, used, Err(error)),
                };
                let (r, j) = square(&f, &jacobian, &x);
                let converged = passes(&f, &r, &x);
                if converged && polished >= POLISH_STEPS {
                    let residual = scaled(&f, &x);
                    return (x, used, Ok(residual));
                }
                if used >= request.max_iterations {
                    let residual = scaled(&f, &x);
                    return if converged {
                        (x, used, Ok(residual))
                    } else {
                        let message = format!(
                            "Newton reached its {} steps at a scaled residual of {residual:e}",
                            request.max_iterations
                        );
                        (x, used, Err(MantraError::Numerical(message)))
                    };
                }
                let Some(step) = j.lu().solve(&DVector::from_vec(r.clone())) else {
                    return (
                        x,
                        used,
                        Err(MantraError::Numerical(
                            "the Jacobian of the dynamics, each declared conserved total in \
                             place of a row, is singular: a conserved total the model does not \
                             declare, or a degenerate root"
                                .into(),
                        )),
                    );
                };
                used += 1;
                let before = norm(&r, &x);
                let mut length = 1.0;
                let mut accepted = None;
                for _ in 0..40 {
                    let trial: Vec<f64> = x
                        .iter()
                        .zip(step.iter())
                        .map(|(xi, si)| xi - length * si)
                        .collect();
                    if let Ok((ft, jt)) = evaluate(&trial) {
                        let (rt, _) = square(&ft, &jt, &trial);
                        let after = norm(&rt, &trial);
                        if after < before || after == 0.0 {
                            accepted = Some(trial);
                            break;
                        }
                    }
                    if converged {
                        // Polishing takes full steps only.
                        break;
                    }
                    length *= 0.5;
                }
                match accepted {
                    Some(trial) => {
                        x = trial;
                        if converged {
                            polished += 1;
                        }
                    }
                    // At rounding: no step lowers the residual.
                    None if converged => {
                        let residual = scaled(&f, &x);
                        return (x, used, Ok(residual));
                    }
                    None => {
                        let message = format!(
                            "Newton found no step that lowers the residual from {:e}",
                            scaled(&f, &x)
                        );
                        return (x, used, Err(MantraError::Numerical(message)));
                    }
                }
            }
        };

        let mut attempts = Vec::new();
        let (mut root, iterations, outcome) = newton(x0.to_vec());
        attempts.push(attempt(RootAttemptMethod::Newton, iterations, &outcome));
        let mut found = outcome.is_ok();
        if !found && request.method == RootMethod::Auto {
            // Backward-Euler steps of the dynamics, `(I - h f_x) d = h f`, from the declared
            // state, the step growing as the residual falls (switched evolution relaxation).
            // `c' f_x = 0` for every conserved total, so each step keeps them.
            let mut x = x0.to_vec();
            let mut used = 0;
            let mut failure = None;
            let mut previous: Option<f64> = None;
            let mut h = 0.0;
            while used < request.max_iterations {
                let (f, jacobian) = match evaluate(&x) {
                    Ok(value) => value,
                    Err(error) => {
                        failure = Some(error);
                        break;
                    }
                };
                if scaled(&f, &x) <= request.residual_tolerance {
                    break;
                }
                let size = norm(&f, &x);
                h = match previous {
                    // The first step is one over the fastest rate the Jacobian shows.
                    None => 1.0 / jacobian.amax().max(f64::MIN_POSITIVE),
                    Some(before) => h * (before / size).min(10.0),
                };
                previous = Some(size);
                let system = DMatrix::identity(n, n) - &jacobian * h;
                let rhs = DVector::from_vec(f.iter().map(|v| v * h).collect());
                let Some(d) = system.lu().solve(&rhs) else {
                    failure = Some(MantraError::Numerical(
                        "a continuation step's system is singular".into(),
                    ));
                    break;
                };
                x.iter_mut().zip(d.iter()).for_each(|(xi, di)| *xi += di);
                used += 1;
            }
            let (polished, polish, outcome) = match failure {
                Some(error) => (x, 0, Err(error)),
                None => newton(x),
            };
            attempts.push(attempt(
                RootAttemptMethod::Continuation,
                used + polish,
                &outcome,
            ));
            if outcome.is_ok() {
                root = polished;
                found = true;
            }
        }
        if !found {
            let tried: Vec<String> = attempts
                .iter()
                .map(|a| {
                    format!(
                        "{}: {}",
                        match a.method {
                            RootAttemptMethod::Newton => "newton",
                            RootAttemptMethod::Continuation => "continuation",
                        },
                        a.failure.as_deref().unwrap_or("not converged")
                    )
                })
                .collect();
            return Err(MantraError::Numerical(format!(
                "the state start's equilibration found no root ({})",
                tried.join("; ")
            )));
        }
        let (f, jacobian) = evaluate(&root)?;
        let (_, j) = square(&f, &jacobian, &root);
        let Some(inverse) = j.try_inverse() else {
            return Err(MantraError::Numerical(
                "the equilibrium's Jacobian, each declared conserved total in place of a row, is \
                 singular at the root: its derivatives are not defined"
                    .into(),
            ));
        };
        Ok(Equilibrium {
            states: ode.compartments.clone(),
            residual: scaled(&f, &root),
            rates: f,
            root,
            attempts,
            conservation,
            jacobian: (0..n)
                .map(|i| (0..n).map(|k| jacobian[(i, k)]).collect())
                .collect(),
            inverse,
        })
    }

    /// The equilibrium on the caller's carrier: `x0` the declared initial state on it, `fixed`
    /// and `random` its seeded maps with any pre-condition in place. The value is the root found
    /// on values; the derivatives are the implicit ones, by [`CHORD_STEPS`] chord steps. A root
    /// with a state below `-absolute_floor` is refused as no physical start.
    pub fn equilibrium_forward<T: DualNumber>(
        &self,
        fixed: &BTreeMap<SemanticId, T>,
        random: &BTreeMap<SemanticId, T>,
        dimension: usize,
        x0: &[T],
        request: &StartEquilibration,
    ) -> Result<Vec<T>> {
        self.equilibrium_under_inflow(fixed, random, dimension, x0, &[], request)
    }

    /// [`Self::equilibrium_forward`] under a constant `inflow` into each state (empty for none):
    /// the state a constant infusion that has run for ever settles to (issue #495).
    pub fn equilibrium_under_inflow<T: DualNumber>(
        &self,
        fixed: &BTreeMap<SemanticId, T>,
        random: &BTreeMap<SemanticId, T>,
        dimension: usize,
        x0: &[T],
        inflow: &[T],
        request: &StartEquilibration,
    ) -> Result<Vec<T>> {
        let values = |map: &BTreeMap<SemanticId, T>| {
            map.iter()
                .map(|(id, v)| (id.clone(), v.value()))
                .collect::<BTreeMap<_, _>>()
        };
        let start: Vec<f64> = x0.iter().map(DualNumber::value).collect();
        let equilibrium = self.solve_equilibrium_under(
            &values(fixed),
            &values(random),
            &start,
            &inflow.iter().map(DualNumber::value).collect::<Vec<_>>(),
            request,
        )?;
        if let Some((state, amount)) = equilibrium
            .states
            .iter()
            .zip(&equilibrium.root)
            .find(|(_, v)| **v < -request.absolute_floor)
        {
            return Err(MantraError::Numerical(format!(
                "the state start's equilibrium has state {} at {amount:e}, below zero: not a \
                 physical start",
                state.0
            )));
        }
        let n = equilibrium.root.len();
        let slots = self
            .ode_tape_output_slots()
            .expect("a generic_ode component has a tape")
            .to_vec();
        let mut x: Vec<T> = equilibrium
            .root
            .iter()
            .map(|v| T::constant(*v, dimension))
            .collect();
        let mut scratch = Vec::new();
        for _ in 0..CHORD_STEPS {
            let state: BTreeMap<SemanticId, T> = equilibrium
                .states
                .iter()
                .cloned()
                .zip(x.iter().cloned())
                .collect();
            self.ode_tape_forward(fixed, random, &state, &mut scratch)?;
            let mut r: Vec<T> = slots.iter().take(n).map(|&s| scratch[s].clone()).collect();
            for (rate, inflow) in r.iter_mut().zip(inflow) {
                *rate = rate.add(inflow);
            }
            for row in &equilibrium.conservation {
                let mut total = T::constant(0.0, dimension);
                for (k, c) in row.coefficients.iter().enumerate() {
                    if *c != 0.0 {
                        total = total.add(&x[k].subtract(&x0[k]).scale(*c));
                    }
                }
                r[row.replaces] = total;
            }
            x = (0..n)
                .map(|i| {
                    let mut correction = T::constant(0.0, dimension);
                    for (k, rk) in r.iter().enumerate() {
                        let a = equilibrium.inverse[(i, k)];
                        if a != 0.0 {
                            correction = correction.add(&rk.scale(a));
                        }
                    }
                    x[i].subtract(&correction)
                })
                .collect();
        }
        Ok(x)
    }
}

fn attempt(method: RootAttemptMethod, iterations: usize, outcome: &Result<f64>) -> RootAttempt {
    match outcome {
        Ok(residual) => RootAttempt {
            method,
            iterations,
            residual: Some(*residual),
            converged: true,
            failure: None,
        },
        Err(error) => RootAttempt {
            method,
            iterations,
            residual: None,
            converged: false,
            failure: Some(error.to_string()),
        },
    }
}

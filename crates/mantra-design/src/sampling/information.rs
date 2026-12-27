//! The information a design criterion reads (issue #49): per world, per group, the mean over the
//! group's template subjects of one subject's information, from the declared operator, with its
//! derivatives in the group's sample times.
//!
//! A group's total is that mean times its size, `G = sum_g n_g M_g`, which holds because every
//! operator here is a sum of independent subject contributions (a plan whose subjects are coupled,
//! through group-level random effects, is refused by every operator). The Laplace operator keeps
//! its two forms apart (`E[s s^T]` and `E[H]`); the sandwich is formed on totals, never per group.

use std::cell::RefCell;
use std::collections::BTreeMap;

use mantra_data::compile_event_document;
use mantra_information::{
    first_order_fisher_rao_information, information_totals,
    laplace_expected::expected_information_by_quadrature, FirstOrderInformationVariant,
    FlaggedDraws, InformationKind, LaplaceDraws, LaplaceInformationForm,
};
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{MantraError, Result};

use super::request::{LaplaceFormSpec, OperatorSpec, TimeDerivativeSpec};
use super::space::{DesignPoint, DesignSpace};

/// One group's mean per-subject information.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum GroupMatrix {
    Single(Vec<Vec<f64>>),
    /// The Laplace operator's two forms and their Monte Carlo standard errors.
    Laplace {
        score: Vec<Vec<f64>>,
        hessian: Vec<Vec<f64>>,
        score_se: Vec<Vec<f64>>,
        hessian_se: Vec<Vec<f64>>,
        /// The mean gradient, zero in expectation for the simulated law's own likelihood.
        mean_gradient: Vec<f64>,
    },
}

impl GroupMatrix {
    pub fn scaled_add(&self, into: &mut Option<GroupMatrix>, factor: f64) {
        fn add(a: &mut [Vec<f64>], b: &[Vec<f64>], f: f64) {
            for (ra, rb) in a.iter_mut().zip(b) {
                for (x, y) in ra.iter_mut().zip(rb) {
                    *x += f * y;
                }
            }
        }
        fn scaled(m: &[Vec<f64>], f: f64) -> Vec<Vec<f64>> {
            m.iter()
                .map(|r| r.iter().map(|v| f * v).collect())
                .collect()
        }
        match (self, into.as_mut()) {
            (GroupMatrix::Single(m), None) => *into = Some(GroupMatrix::Single(scaled(m, factor))),
            (
                GroupMatrix::Laplace {
                    score,
                    hessian,
                    score_se,
                    hessian_se,
                    mean_gradient,
                },
                None,
            ) => {
                *into = Some(GroupMatrix::Laplace {
                    score: scaled(score, factor),
                    hessian: scaled(hessian, factor),
                    // Standard errors add in quadrature across independent groups.
                    score_se: scaled(&square(score_se), factor * factor),
                    hessian_se: scaled(&square(hessian_se), factor * factor),
                    mean_gradient: mean_gradient.iter().map(|v| v * factor).collect(),
                })
            }
            (GroupMatrix::Single(m), Some(GroupMatrix::Single(acc))) => add(acc, m, factor),
            (
                GroupMatrix::Laplace {
                    score,
                    hessian,
                    score_se,
                    hessian_se,
                    mean_gradient,
                },
                Some(GroupMatrix::Laplace {
                    score: s,
                    hessian: h,
                    score_se: sse,
                    hessian_se: hse,
                    mean_gradient: total,
                }),
            ) => {
                for (x, y) in total.iter_mut().zip(mean_gradient) {
                    *x += factor * y;
                }
                add(s, score, factor);
                add(h, hessian, factor);
                add(sse, &square(score_se), factor * factor);
                add(hse, &square(hessian_se), factor * factor);
            }
            _ => unreachable!("one operator per evaluation"),
        }
    }
}

fn square(m: &[Vec<f64>]) -> Vec<Vec<f64>> {
    m.iter()
        .map(|r| r.iter().map(|v| v * v).collect())
        .collect()
}

/// A group's information at one design and its derivative in each of its samples' times (`None`
/// for a sample the design leaves out or does not search).
#[derive(Debug, Clone)]
pub(crate) struct GroupInformation {
    pub matrix: GroupMatrix,
    pub time_derivatives: Vec<Option<GroupMatrix>>,
}

/// The operator resolved against the compiled plan.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Operator {
    Laplace {
        form: LaplaceFormSpec,
        draws: LaplaceDraws,
        flag_below: f64,
        /// Records are reported under the samples' declared limits (issue #51).
        under_limits: bool,
        /// Adaptive Gauss-Hermite nodes for each random effect; absent for the Laplace closure.
        nodes: Option<usize>,
    },
    FirstOrder(FirstOrderInformationVariant),
    EtaZero {
        step: f64,
    },
}

/// The default central-difference step of an operator under declared limits, as a fraction of the
/// horizon. On fixed draws the information jumps where a moved record crosses its limit, and those
/// jumps are part of its expectation's slope; a step of `1e-4` straddles almost none of them and
/// would return the slope with that part left out.
pub(crate) const LIMITED_STEP_FRACTION: f64 = 1e-2;

impl Operator {
    pub fn from_spec(spec: &OperatorSpec) -> Result<Self> {
        Ok(match spec {
            OperatorSpec::LaplaceExpected {
                form,
                draws,
                conditional_hessian_flag_below,
                ..
            }
            | OperatorSpec::LaplaceExpectedUnderDeclaredLimits {
                form,
                draws,
                conditional_hessian_flag_below,
                ..
            }
            | OperatorSpec::AdaptiveGaussHermiteExpectedUnderDeclaredLimits {
                form,
                draws,
                conditional_hessian_flag_below,
                ..
            } => {
                let nodes = match spec {
                    OperatorSpec::AdaptiveGaussHermiteExpectedUnderDeclaredLimits {
                        nodes_per_dimension,
                        ..
                    } => Some(*nodes_per_dimension),
                    _ => None,
                };
                if nodes.is_some_and(|n| n < 2) {
                    return Err(MantraError::Validation(
                        "nodes_per_dimension must be at least 2".into(),
                    ));
                }
                if draws.virtual_subjects < 2 {
                    return Err(MantraError::Validation(
                        "laplace_expected needs at least two virtual subjects".into(),
                    ));
                }
                Self::Laplace {
                    form: *form,
                    draws: draws.clone(),
                    flag_below: *conditional_hessian_flag_below,
                    under_limits: !matches!(spec, OperatorSpec::LaplaceExpected { .. }),
                    nodes,
                }
            }
            OperatorSpec::FirstOrderFisherRao { variant } => Self::FirstOrder(*variant),
            OperatorSpec::IndividualExpectedFimAtEtaZero { step } => {
                if !(step.is_finite() && *step > 0.0) {
                    return Err(MantraError::Validation(
                        "individual_expected_fim_at_eta_zero step must be positive".into(),
                    ));
                }
                Self::EtaZero { step: *step }
            }
        })
    }

    pub fn name(&self) -> String {
        match self {
            Self::Laplace {
                form,
                under_limits,
                nodes,
                ..
            } => format!(
                "{}/{}",
                match (under_limits, nodes) {
                    (true, None) => mantra_information::LAPLACE_EXPECTED_UNDER_LIMITS,
                    (true, Some(_)) => mantra_information::QUADRATURE_EXPECTED_UNDER_LIMITS,
                    (false, None) => "laplace_expected_information",
                    (false, Some(_)) => "adaptive_gauss_hermite_expected_information",
                },
                match form {
                    LaplaceFormSpec::ScoreOuterProduct => "score_outer_product",
                    LaplaceFormSpec::ExpectedObservedHessian => "expected_observed_hessian",
                    LaplaceFormSpec::Sandwich => "sandwich",
                }
            ),
            Self::FirstOrder(v) => format!("first_order_fisher_rao/{}", v.name()),
            Self::EtaZero { .. } => "individual_expected_fim_at_eta_zero".into(),
        }
    }

    /// The operator's coordinate labels on `plan`.
    pub fn labels(&self, plan: &ExecutableModelPlan) -> Vec<String> {
        match self {
            Self::EtaZero { .. } => plan.free_fixed_coordinate_labels(),
            _ => {
                let mut names = plan.free_fixed_coordinate_labels();
                names.extend(plan.free_residual_coordinate_labels());
                for (a, b) in plan.omega_free_coordinate_entries() {
                    names.push(format!("omega_log_cholesky_{a}_{b}"));
                }
                names
            }
        }
    }

    /// The quadrature nodes for each random effect, where the operator integrates by them.
    pub fn nodes(&self) -> Option<usize> {
        match self {
            Self::Laplace { nodes, .. } => *nodes,
            _ => None,
        }
    }

    /// The same operator with every value reported.
    pub fn with_every_value_reported(&self) -> Self {
        let mut out = self.clone();
        if let Self::Laplace { under_limits, .. } = &mut out {
            *under_limits = false;
        }
        out
    }

    /// Whether this operator reads the samples' declared limits.
    pub fn under_limits(&self) -> bool {
        matches!(
            self,
            Self::Laplace {
                under_limits: true,
                ..
            }
        )
    }

    /// Whether this operator has an exact time derivative.
    pub fn has_exact_time_derivative(&self) -> bool {
        !matches!(self, Self::Laplace { .. })
    }

    /// The resolved time-derivative method.
    pub fn resolve_time_derivative(
        &self,
        declared: Option<&TimeDerivativeSpec>,
    ) -> Result<TimeDerivativeSpec> {
        match declared {
            Some(TimeDerivativeSpec::Exact) if !self.has_exact_time_derivative() => {
                Err(MantraError::Unsupported(format!(
                    "{} has no exact time derivative (it would need fourth-order jets through the \
                     conditional mode); declare time_derivative central_difference",
                    self.name()
                )))
            }
            Some(TimeDerivativeSpec::CentralDifference { step_fraction })
                if !(step_fraction.is_finite() && *step_fraction > 0.0) =>
            {
                Err(MantraError::Validation(
                    "time_derivative step_fraction must be positive".into(),
                ))
            }
            Some(spec) => Ok(spec.clone()),
            None if self.has_exact_time_derivative() => Ok(TimeDerivativeSpec::Exact),
            None => Ok(TimeDerivativeSpec::CentralDifference {
                step_fraction: if self.under_limits() {
                    LIMITED_STEP_FRACTION
                } else {
                    1e-4
                },
            }),
        }
    }
}

/// Information of one group of the design under one world, cached by the group's times.
pub(crate) struct InformationSource<'a> {
    pub space: &'a DesignSpace,
    pub plans: &'a [ExecutableModelPlan],
    /// Each world's observation-rate plan, for the exact time derivative.
    pub rate_plans: Option<&'a [ExecutableModelPlan]>,
    pub operator: Operator,
    pub time_derivative: TimeDerivativeSpec,
    pub policy: &'a RuntimePolicy,
    cache: RefCell<MatrixCache>,
    pub(crate) exact_cache: RefCell<ExactCache>,
    pub evaluations: RefCell<usize>,
}

/// Per world, group and times: the group's information and its draws without a score.
type MatrixCache = BTreeMap<(usize, usize, Vec<u64>), std::rc::Rc<(GroupMatrix, Vec<String>)>>;

/// Per world, group and times: each subject's information derivative by its record's source row.
pub(crate) type ExactCache =
    BTreeMap<(usize, usize, Vec<u64>), std::rc::Rc<BTreeMap<(String, usize), Vec<Vec<f64>>>>>;

pub(crate) fn key_of(times: &[Option<f64>]) -> Vec<u64> {
    times
        .iter()
        .map(|t| t.map_or(u64::MAX, f64::to_bits))
        .collect()
}

impl<'a> InformationSource<'a> {
    pub fn new(
        space: &'a DesignSpace,
        plans: &'a [ExecutableModelPlan],
        rate_plans: Option<&'a [ExecutableModelPlan]>,
        operator: Operator,
        time_derivative: TimeDerivativeSpec,
        policy: &'a RuntimePolicy,
    ) -> Self {
        Self {
            space,
            plans,
            rate_plans,
            operator,
            time_derivative,
            policy,
            cache: RefCell::new(BTreeMap::new()),
            exact_cache: RefCell::new(BTreeMap::new()),
            evaluations: RefCell::new(0),
        }
    }

    /// The mean per-subject information of group `g` under world `w` at `times`.
    pub fn group_matrix(
        &self,
        w: usize,
        g: usize,
        times: &[Option<f64>],
    ) -> Result<std::rc::Rc<(GroupMatrix, Vec<String>)>> {
        let key = (w, g, key_of(times));
        if let Some(hit) = self.cache.borrow().get(&key) {
            return Ok(hit.clone());
        }
        let mut point = self.space.baseline();
        point.groups[g].times = times.to_vec();
        let (mut document, _) = self.space.materialize_groups(&point, Some(g))?;
        if self.operator.under_limits() {
            self.space.carry_limits(&mut document, None);
        }
        let population = compile_event_document(&document)?;
        let plan = &self.plans[w];
        let count = self.space.groups[g].subjects.len() as f64;
        let mean = |m: Vec<Vec<f64>>| -> Vec<Vec<f64>> {
            m.into_iter()
                .map(|r| r.into_iter().map(|v| v / count).collect())
                .collect()
        };
        *self.evaluations.borrow_mut() += 1;
        let value = match &self.operator {
            Operator::FirstOrder(variant) => {
                let info =
                    first_order_fisher_rao_information(plan, &population, *variant, self.policy)?;
                (
                    GroupMatrix::Single(mean(info.information.values)),
                    Vec::new(),
                )
            }
            Operator::EtaZero { step } => {
                let info = information_totals(
                    InformationKind::IndividualExpectedFimAtEtaZero,
                    plan,
                    &population,
                    self.policy,
                    *step,
                )?;
                (
                    GroupMatrix::Single(mean(info.information.values)),
                    Vec::new(),
                )
            }
            Operator::Laplace {
                draws,
                flag_below,
                nodes,
                ..
            } => {
                let info = expected_information_by_quadrature(
                    plan,
                    &population,
                    draws,
                    *flag_below,
                    FlaggedDraws::Fail,
                    self.policy,
                    LaplaceInformationForm::ExpectedObservedHessian,
                    *nodes,
                )?;
                let failures: Vec<String> = info
                    .failures
                    .iter()
                    .map(|f| match &f.detail {
                        Some(d) => format!("{} draw {}: {} ({d})", f.subject.0, f.draw, f.status),
                        None => format!("{} draw {}: {}", f.subject.0, f.draw, f.status),
                    })
                    .collect();
                match (
                    info.score,
                    info.hessian,
                    info.score_standard_error,
                    info.hessian_standard_error,
                    info.mean_score,
                ) {
                    (Some(s), Some(h), Some(sse), Some(hse), Some(gradient)) => (
                        GroupMatrix::Laplace {
                            score: mean(s),
                            hessian: mean(h),
                            score_se: mean(sse),
                            hessian_se: mean(hse),
                            mean_gradient: gradient.into_iter().map(|v| v / count).collect(),
                        },
                        failures,
                    ),
                    _ => {
                        return Err(MantraError::Numerical(format!(
                            "the {} expected information of group {} has {} draws without a \
                             score: {}",
                            if nodes.is_some() {
                                "adaptive Gauss-Hermite"
                            } else {
                                "Laplace"
                            },
                            self.space.groups[g].id,
                            failures.len(),
                            failures.join("; ")
                        )))
                    }
                }
            }
        };
        let value = std::rc::Rc::new(value);
        self.cache.borrow_mut().insert(key, value.clone());
        Ok(value)
    }

    /// The step a central difference in sample `s` of group `g` takes at `times`.
    pub fn step(&self, g: usize, s: usize, times: &[Option<f64>], fraction: f64) -> f64 {
        let h = self.space.horizon;
        let group = &self.space.groups[g];
        let t = times[s].expect("searched sample");
        let mut gap = (t - h.start).min(h.end - t);
        for w in &group.samples[s].windows {
            if t > w.0 && t < w.1 {
                gap = gap.min(t - w.0).min(w.1 - t);
            }
        }
        for seq in &group.sequences {
            if let Some(pos) = seq.iter().position(|&i| i == s) {
                let neighbours = seq[..pos]
                    .iter()
                    .rev()
                    .find(|&&i| times[i].is_some())
                    .into_iter()
                    .chain(seq[pos + 1..].iter().find(|&&i| times[i].is_some()));
                for &n in neighbours {
                    gap = gap.min((times[n].unwrap() - t).abs() - group.min_spacing);
                }
            }
        }
        (fraction * (h.end - h.start)).min(gap / 4.0)
    }

    /// Group `g`'s information at `times` and its derivative in each searched sample's time.
    pub fn group_information(
        &self,
        w: usize,
        g: usize,
        times: &[Option<f64>],
        searched: &[usize],
        derivatives: bool,
    ) -> Result<GroupInformation> {
        let centre = self.group_matrix(w, g, times)?;
        let mut time_derivatives = vec![None; times.len()];
        if derivatives {
            for &s in searched {
                time_derivatives[s] = Some(match &self.time_derivative {
                    TimeDerivativeSpec::CentralDifference { step_fraction } => {
                        self.central_difference(w, g, times, s, *step_fraction)?
                    }
                    TimeDerivativeSpec::Exact => self.exact_derivative(w, g, times, s)?,
                });
            }
        }
        Ok(GroupInformation {
            matrix: centre.0.clone(),
            time_derivatives,
        })
    }

    fn central_difference(
        &self,
        w: usize,
        g: usize,
        times: &[Option<f64>],
        s: usize,
        fraction: f64,
    ) -> Result<GroupMatrix> {
        let h = self.step(g, s, times, fraction);
        if h.is_nan() || h <= 0.0 {
            return Err(MantraError::Numerical(format!(
                "no room for a central difference in sample {}",
                self.space.groups[g].samples[s].id
            )));
        }
        let mut up = times.to_vec();
        let mut down = times.to_vec();
        up[s] = Some(times[s].unwrap() + h);
        down[s] = Some(times[s].unwrap() - h);
        let (a, b) = (
            self.group_matrix(w, g, &up)?,
            self.group_matrix(w, g, &down)?,
        );
        let mut out = None;
        a.0.scaled_add(&mut out, 0.5 / h);
        b.0.scaled_add(&mut out, -0.5 / h);
        let mut out = out.expect("added");
        // The standard errors of a difference are not the difference of standard errors; the
        // derivative's are not carried.
        if let GroupMatrix::Laplace {
            score_se,
            hessian_se,
            ..
        } = &mut out
        {
            for r in score_se.iter_mut().chain(hessian_se.iter_mut()) {
                for v in r.iter_mut() {
                    *v = f64::NAN;
                }
            }
        }
        Ok(out)
    }

    fn exact_derivative(
        &self,
        w: usize,
        g: usize,
        times: &[Option<f64>],
        s: usize,
    ) -> Result<GroupMatrix> {
        super::time_derivative::exact_group_derivative(self, w, g, times, s)
    }
}

/// The total over groups at `point`: `sum_g n_g M_g`.
pub(crate) fn total(groups: &[GroupInformation], point: &DesignPoint) -> GroupMatrix {
    let mut out = None;
    for (info, p) in groups.iter().zip(&point.groups) {
        info.matrix.scaled_add(&mut out, p.size);
    }
    let mut out = out.expect("at least one group");
    if let GroupMatrix::Laplace {
        score_se,
        hessian_se,
        ..
    } = &mut out
    {
        for r in score_se.iter_mut().chain(hessian_se.iter_mut()) {
            for v in r.iter_mut() {
                *v = v.sqrt();
            }
        }
    }
    out
}

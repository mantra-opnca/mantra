//! Whether a `generic_ode` component's dynamics are affine in its state (issue #139).
//!
//! A right-hand side `y' = A y + b`, with `A` and `b` free of the state, is a linear system the
//! matrix exponential propagates exactly between events. This module proves that structure from
//! the derivative expressions themselves, or says by name why it cannot. The proof is a symbolic
//! rewrite of each derivative into `b_i + sum_j A_ij y_j`: a state leaf is linear, a sum or
//! difference of affine terms is affine, a product is affine where at most one factor reads the
//! state, a quotient where its denominator does not, and a data-conditioned `select` where both of
//! its branches are. Every other operation applied to something that reads the state is
//! nonlinear. The degree is structural: `pow(x, 1)` or `x * x / x` is refused although its value
//! is linear, and nothing is ever decided by evaluating an expression at sample states.
//!
//! What the proof covers beyond the derivatives: a coefficient must also be constant between the
//! breakpoints the engine already segments on, so one that reads a covariate declared with
//! `smooth` imputation (directly or through an individual parameter) is refused, and so is a
//! transit input, whose forcing is a continuous function of time since each dose.
//!
//! The coefficients are kept as expressions over the same leaves the derivatives read and lowered
//! by the derivatives' own tape builder, so they evaluate at every derivative order through the
//! tape executor, with no second implementation of any operation.

use std::collections::{BTreeMap, BTreeSet};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::routes::{DoseLanding, OdeLandings};
use crate::{
    build_generic_ode_tape, expression_leaf_ids, series_scoped_parameter_ids, Expression,
    GenericOdeTape, Result, SemanticId,
};

/// Why a `generic_ode` component is not affine in its state.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum NotAffineReason {
    /// A product with more than one factor that reads the state.
    ProductOfStates,
    /// A quotient whose denominator reads the state.
    StateInDenominator,
    /// An operation other than a sum, difference, negation, product, quotient or data-conditioned
    /// `select` applied to something that reads the state; `op` is its wire name.
    NonlinearOperation { op: String },
    /// An individual parameter that reads the state. Compilation already refuses one inside the
    /// derivatives, so this is defensive.
    StateReadingParameter { parameter: SemanticId },
    /// A coefficient that reads a covariate declared with `smooth` imputation, directly or through
    /// the individual parameter `through`: it changes continuously between events.
    SmoothCovariateCoefficient {
        #[serde(skip_serializing_if = "Option::is_none")]
        covariate: Option<SemanticId>,
        #[serde(skip_serializing_if = "Option::is_none")]
        through: Option<SemanticId>,
    },
    /// A transit input, whose forcing is a continuous function of time since each dose.
    TransitInput,
    /// A derivative that reads the event time (issue #303), directly or through the individual
    /// parameter `through`: its coefficients change continuously between events.
    TimeCoefficient {
        #[serde(skip_serializing_if = "Option::is_none")]
        through: Option<SemanticId>,
    },
    /// The component declares algebraic variables (issue #22): its dynamics are the reduced ODE
    /// of a DAE, which the integrator alone executes.
    AlgebraicVariables,
}

/// One reason a component is not affine, with the compartment whose derivative it is in where it
/// is in one.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NotAffine {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compartment: Option<SemanticId>,
    pub reason: NotAffineReason,
}

impl NotAffine {
    /// The reason as one phrase.
    pub fn message(&self) -> String {
        let what = match &self.reason {
            NotAffineReason::ProductOfStates => {
                "a product of more than one factor that reads the state".to_string()
            }
            NotAffineReason::StateInDenominator => {
                "a quotient whose denominator reads the state".to_string()
            }
            NotAffineReason::NonlinearOperation { op } => {
                format!("`{op}` applied to the state")
            }
            NotAffineReason::StateReadingParameter { parameter } => {
                format!("the state-reading individual parameter `{}`", parameter.0)
            }
            NotAffineReason::SmoothCovariateCoefficient { covariate, through } => {
                match (covariate, through) {
                    (Some(covariate), _) => format!(
                        "a coefficient reading the smooth-imputed covariate `{}`",
                        covariate.0
                    ),
                    (None, Some(parameter)) => format!(
                        "a coefficient reading a smooth-imputed covariate through `{}`",
                        parameter.0
                    ),
                    (None, None) => "a coefficient reading a smooth-imputed covariate".into(),
                }
            }
            NotAffineReason::TransitInput => {
                "a transit input, a continuous function of time since each dose".to_string()
            }
            NotAffineReason::TimeCoefficient { through } => match through {
                Some(parameter) => format!(
                    "a term reading the event time through `{}`, which changes between events",
                    parameter.0
                ),
                None => "a term reading the event time, which changes between events".to_string(),
            },
            NotAffineReason::AlgebraicVariables => {
                "algebraic variables, solved from their constraints wherever the dynamics are \
evaluated (issue #22)"
                    .to_string()
            }
        };
        match &self.compartment {
            Some(compartment) => format!("{what} in the derivative of `{}`", compartment.0),
            None => what,
        }
    }
}

/// A proof that `y' = A y + b` with `A` and `b` constant between events, as the expressions of
/// `A`'s and `b`'s nonzero entries and their compiled tape.
#[derive(Debug, Clone, PartialEq)]
pub struct AffineStateForm {
    /// `b_i`; `None` where the derivative has no state-free term.
    pub constant: Vec<Option<Expression>>,
    /// `A_ij`, the coefficient of compartment `j` in the derivative of compartment `i`; `None`
    /// where it does not appear.
    pub rates: Vec<Vec<Option<Expression>>>,
    /// The nonzero entries lowered into one tape: `b`'s first, in compartment order, then `A`'s,
    /// row by row.
    pub(crate) tape: GenericOdeTape,
    /// The tape output holding each `b_i`.
    pub(crate) constant_outputs: Vec<Option<usize>>,
    /// `(i, j, output)` for each nonzero `A_ij`.
    pub(crate) rate_outputs: Vec<(usize, usize, usize)>,
}

impl AffineStateForm {
    /// The number of nonzero entries of `A`.
    pub fn nonzero_rates(&self) -> usize {
        self.rate_outputs.len()
    }

    /// The number of nonzero entries of `b`.
    pub fn constant_terms(&self) -> usize {
        self.constant_outputs.iter().flatten().count()
    }
}

/// What compilation proved about a `generic_ode` component's dependence on its state.
#[derive(Debug, Clone, PartialEq)]
pub enum AffineStateAnalysis {
    Affine(Box<AffineStateForm>),
    /// Every reason found: the first one in each compartment's derivative, then those of the
    /// component as a whole.
    NotAffine(Vec<NotAffine>),
}

impl AffineStateAnalysis {
    pub fn form(&self) -> Option<&AffineStateForm> {
        match self {
            Self::Affine(form) => Some(form),
            Self::NotAffine(_) => None,
        }
    }

    /// The analysis as reported by `inspect-model`.
    pub fn summary(&self) -> AffineStateSummary {
        match self {
            Self::Affine(form) => AffineStateSummary {
                affine: true,
                nonzero_rates: Some(form.nonzero_rates()),
                constant_terms: Some(form.constant_terms()),
                reasons: Vec::new(),
            },
            Self::NotAffine(reasons) => AffineStateSummary {
                affine: false,
                nonzero_rates: None,
                constant_terms: None,
                reasons: reasons.clone(),
            },
        }
    }
}

/// [`AffineStateAnalysis`] without its expressions.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AffineStateSummary {
    pub affine: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nonzero_rates: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub constant_terms: Option<usize>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub reasons: Vec<NotAffine>,
}

/// Proves or refutes that the component with these `compartments`, `derivatives` (already
/// desugared, as the derivative tape lowers them) and dose `landings` is affine in its state.
/// `event_scoped` are the individual parameters that read the state; `smooth_covariates` the
/// covariates declared with `smooth` imputation. An error is an internal one from the tape
/// builder, never a verdict.
pub(crate) fn analyze(
    compartments: &[SemanticId],
    derivatives: &[Expression],
    definitions: &BTreeMap<SemanticId, &Expression>,
    landings: &OdeLandings,
    event_scoped: &BTreeSet<SemanticId>,
    smooth_covariates: &BTreeSet<SemanticId>,
) -> Result<AffineStateAnalysis> {
    let index: BTreeMap<&SemanticId, usize> = compartments
        .iter()
        .enumerate()
        .map(|(position, id)| (id, position))
        .collect();
    let dynamics_scoped = crate::dynamics_scoped_parameter_ids(definitions);
    let rewriter = Rewriter {
        index: &index,
        event_scoped,
        dynamics: definitions
            .iter()
            .filter(|(id, _)| dynamics_scoped.contains(*id))
            .map(|(id, expression)| (id, *expression))
            .collect(),
    };
    let mut reasons = Vec::new();
    // Issue #303: a derivative that reads the event time is not constant between events, whatever
    // its shape in the state. Checked first and by itself, since the rewriter below would take a
    // state-free `time` term for a constant coefficient.
    let time_parameters = crate::time_scoped_parameter_ids(definitions);
    for (compartment, derivative) in compartments.iter().zip(derivatives) {
        if crate::expression_reads_time(derivative) {
            reasons.push(NotAffine {
                compartment: Some(compartment.clone()),
                reason: NotAffineReason::TimeCoefficient { through: None },
            });
        }
        for parameter in expression_leaf_ids(derivative, "individual")
            .into_iter()
            .filter(|id| time_parameters.contains(id))
        {
            reasons.push(NotAffine {
                compartment: Some(compartment.clone()),
                reason: NotAffineReason::TimeCoefficient {
                    through: Some(parameter),
                },
            });
        }
    }
    if !reasons.is_empty() {
        return Ok(AffineStateAnalysis::NotAffine(reasons));
    }
    // Issue #22: a delayed state read is not a function of the current state, so the rewriter
    // below would take it for a constant coefficient; the delayed system has no matrix
    // exponential.
    for (compartment, derivative) in compartments.iter().zip(derivatives) {
        if !crate::delays::delayed_reads(derivative).is_empty() {
            reasons.push(NotAffine {
                compartment: Some(compartment.clone()),
                reason: NotAffineReason::NonlinearOperation {
                    op: "delayed".into(),
                },
            });
        }
    }
    if !reasons.is_empty() {
        return Ok(AffineStateAnalysis::NotAffine(reasons));
    }
    let mut forms = Vec::with_capacity(derivatives.len());
    for (compartment, derivative) in compartments.iter().zip(derivatives) {
        match rewriter.rewrite(derivative) {
            Ok(form) => forms.push(form),
            Err(reason) => reasons.push(NotAffine {
                compartment: Some(compartment.clone()),
                reason,
            }),
        }
    }
    let shapes = [
        landings.iv_bolus,
        landings.iv_infusion,
        landings.extravascular_instantaneous,
        landings.extravascular_finite,
    ];
    if shapes.contains(&Some(DoseLanding::Transit)) {
        reasons.push(NotAffine {
            compartment: None,
            reason: NotAffineReason::TransitInput,
        });
    }
    if !reasons.is_empty() {
        return Ok(AffineStateAnalysis::NotAffine(reasons));
    }

    let n = compartments.len();
    let constant: Vec<Option<Expression>> =
        forms.iter().map(|form| form.constant.clone()).collect();
    let mut rates = vec![vec![None; n]; n];
    for (row, form) in forms.into_iter().enumerate() {
        for (column, coefficient) in form.coefficients {
            rates[row][column] = Some(coefficient.materialize());
        }
    }

    if !smooth_covariates.is_empty() {
        let smooth_parameters = series_scoped_parameter_ids(definitions, smooth_covariates);
        let mut found = BTreeSet::new();
        for (compartment, entry) in compartments
            .iter()
            .zip(&constant)
            .map(|(compartment, entry)| (compartment, entry.as_ref()))
            .chain(rates.iter().enumerate().flat_map(|(row, entries)| {
                entries
                    .iter()
                    .map(move |entry| (&compartments[row], entry.as_ref()))
            }))
            .filter_map(|(compartment, entry)| entry.map(|entry| (compartment, entry)))
        {
            let covariates = expression_leaf_ids(entry, "covariate")
                .into_iter()
                .chain(expression_leaf_ids(entry, "has_covariate_occurred"));
            for covariate in covariates.filter(|id| smooth_covariates.contains(id)) {
                found.insert((
                    compartment.clone(),
                    NotAffineReason::SmoothCovariateCoefficient {
                        covariate: Some(covariate),
                        through: None,
                    },
                ));
            }
            for parameter in expression_leaf_ids(entry, "individual")
                .into_iter()
                .filter(|id| smooth_parameters.contains(id))
            {
                found.insert((
                    compartment.clone(),
                    NotAffineReason::SmoothCovariateCoefficient {
                        covariate: None,
                        through: Some(parameter),
                    },
                ));
            }
        }
        if !found.is_empty() {
            return Ok(AffineStateAnalysis::NotAffine(
                found
                    .into_iter()
                    .map(|(compartment, reason)| NotAffine {
                        compartment: Some(compartment),
                        reason,
                    })
                    .collect(),
            ));
        }
    }

    let mut lowered = Vec::new();
    let mut constant_outputs = Vec::with_capacity(n);
    for entry in &constant {
        constant_outputs.push(entry.as_ref().map(|entry| {
            lowered.push(entry.clone());
            lowered.len() - 1
        }));
    }
    let mut rate_outputs = Vec::new();
    for (row, entries) in rates.iter().enumerate() {
        for (column, entry) in entries.iter().enumerate() {
            if let Some(entry) = entry {
                lowered.push(entry.clone());
                rate_outputs.push((row, column, lowered.len() - 1));
            }
        }
    }
    let tape = build_generic_ode_tape(&lowered, definitions)?;
    Ok(AffineStateAnalysis::Affine(Box::new(AffineStateForm {
        constant,
        rates,
        tape,
        constant_outputs,
        rate_outputs,
    })))
}

/// A feed-forward affine block of a component that is not affine as a whole (issue #437): the
/// compartments `upstream`, whose derivatives read only each other's state and are affine in it
/// with coefficients constant between events, `u' = A_U u + b_U`, and which no other compartment's
/// derivative feeds. Between events the block is `u(t0 + s) = exp(A_U s) u(t0) + ...` in closed
/// form, and the rest of the system is integrated with it as a known input.
#[derive(Debug, Clone, PartialEq)]
pub struct AffineSplit {
    /// The block's compartments, as positions in the component's declared compartments, in order.
    pub upstream: Vec<usize>,
    /// `A_U` and `b_U`, indexed by position in `upstream`.
    pub form: AffineStateForm,
}

/// Why a component has no [`AffineSplit`] (issue #437).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AffineSplitUnavailable {
    /// The whole component is affine: the matrix exponential executes all of it.
    WhollyAffine,
    /// A transit input, a continuous function of time since each dose.
    TransitInput,
    /// A dose input slot (a `lag_spread`, a model-sourced infusion duration or rate, or an input
    /// level), which enters the right-hand side between events.
    DoseInputs,
    /// No compartment's derivative is affine in the block's own states alone.
    NoAffineBlock,
    /// The dynamics read a delayed state (issue #22), which only the method-of-steps driver
    /// evaluates.
    DelayedStates,
    /// The component declares algebraic variables (issue #22).
    AlgebraicVariables,
}

impl AffineSplitUnavailable {
    /// Why, as one phrase.
    pub fn message(self) -> &'static str {
        match self {
            Self::WhollyAffine => {
                "the component is affine in its whole state, so the matrix exponential executes \
all of it (`--generic-ode-backend auto`)"
            }
            Self::TransitInput => {
                "the component has a transit input, a continuous function of time since each dose"
            }
            Self::DoseInputs => {
                "the component takes a dose input slot (a lag_spread, a model-sourced infusion \
duration or rate, or an input level), which changes the right-hand side between events"
            }
            Self::NoAffineBlock => {
                "no set of its compartments has derivatives affine in that set's own states, with \
coefficients constant between events"
            }
            Self::DelayedStates => {
                "the dynamics read a delayed state (issue #22), which only the method-of-steps \
driver evaluates"
            }
            Self::AlgebraicVariables => {
                "the component declares algebraic variables, solved from their constraints \
wherever the dynamics are evaluated (issue #22)"
            }
        }
    }
}

/// What compilation found about a feed-forward affine block of a `generic_ode` component (issue
/// #437).
#[derive(Debug, Clone, PartialEq)]
pub enum AffineSplitAnalysis {
    Split(Box<AffineSplit>),
    Unavailable(AffineSplitUnavailable),
}

impl AffineSplitAnalysis {
    pub fn split(&self) -> Option<&AffineSplit> {
        match self {
            Self::Split(split) => Some(split),
            Self::Unavailable(_) => None,
        }
    }

    /// The block as `inspect-model` reports it, the compartments by id; `None` without one.
    pub fn summary(&self, compartments: &[SemanticId]) -> Option<AffineSplitSummary> {
        self.split().map(|split| AffineSplitSummary {
            upstream: split
                .upstream
                .iter()
                .map(|&i| compartments[i].clone())
                .collect(),
            nonzero_rates: split.form.nonzero_rates(),
            constant_terms: split.form.constant_terms(),
        })
    }
}

/// [`AffineSplit`] without its expressions.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AffineSplitSummary {
    /// The block's compartments, solved in closed form under `--generic-ode-backend affine_split`.
    pub upstream: Vec<SemanticId>,
    pub nonzero_rates: usize,
    pub constant_terms: usize,
}

/// The largest feed-forward affine block of a component whose dynamics are not affine as a whole
/// (issue #437), or why there is none: every compartment is in it (the component is affine), the
/// component has a transit input, or no compartment's derivative is affine in the block alone.
/// Found by proving the block affine on its own: a compartment whose derivative reads a state
/// outside the block, or that is not affine for any of [`analyze`]'s reasons, leaves it, until
/// what is left is proved. Structural, as the proof is; nothing is evaluated.
pub(crate) fn split(
    compartments: &[SemanticId],
    derivatives: &[Expression],
    definitions: &BTreeMap<SemanticId, &Expression>,
    landings: &OdeLandings,
    event_scoped: &BTreeSet<SemanticId>,
    smooth_covariates: &BTreeSet<SemanticId>,
) -> Result<AffineSplitAnalysis> {
    let mut upstream: Vec<usize> = (0..compartments.len()).collect();
    loop {
        if upstream.is_empty() {
            return Ok(AffineSplitAnalysis::Unavailable(
                AffineSplitUnavailable::NoAffineBlock,
            ));
        }
        let ids: Vec<SemanticId> = upstream.iter().map(|&i| compartments[i].clone()).collect();
        let block: Vec<Expression> = upstream.iter().map(|&i| derivatives[i].clone()).collect();
        match analyze(
            &ids,
            &block,
            definitions,
            landings,
            event_scoped,
            smooth_covariates,
        )? {
            AffineStateAnalysis::Affine(form) => {
                if upstream.len() == compartments.len() {
                    return Ok(AffineSplitAnalysis::Unavailable(
                        AffineSplitUnavailable::WhollyAffine,
                    ));
                }
                return Ok(AffineSplitAnalysis::Split(Box::new(AffineSplit {
                    upstream,
                    form: *form,
                })));
            }
            AffineStateAnalysis::NotAffine(reasons) => {
                let mut leaving = BTreeSet::new();
                for reason in &reasons {
                    match &reason.compartment {
                        Some(compartment) => {
                            leaving.insert(compartment.clone());
                        }
                        // A reason of the component as a whole: a transit input.
                        None => {
                            return Ok(AffineSplitAnalysis::Unavailable(
                                AffineSplitUnavailable::TransitInput,
                            ))
                        }
                    }
                }
                upstream.retain(|&i| !leaving.contains(&compartments[i]));
            }
        }
    }
}

/// A coefficient of the state: exactly one (a bare state leaf), or an expression.
#[derive(Debug, Clone)]
enum Coefficient {
    One,
    Of(Expression),
}

impl Coefficient {
    fn materialize(self) -> Expression {
        match self {
            Self::One => Expression::Constant { value: 1.0 },
            Self::Of(expression) => expression,
        }
    }

    /// This coefficient times the state-free `factors`.
    fn times(self, factors: &[Expression]) -> Self {
        match self {
            Self::One => Self::Of(product(factors.to_vec())),
            Self::Of(expression) => {
                let mut args = vec![expression];
                args.extend(factors.iter().cloned());
                Self::Of(product(args))
            }
        }
    }

    fn over(self, denominator: &Expression) -> Self {
        Self::Of(Expression::Divide {
            numerator: Box::new(self.materialize()),
            denominator: Box::new(denominator.clone()),
        })
    }

    fn negated(self) -> Self {
        match self {
            Self::One => Self::Of(Expression::Constant { value: -1.0 }),
            Self::Of(expression) => Self::Of(Expression::Negate {
                arg: Box::new(expression),
            }),
        }
    }
}

fn product(mut factors: Vec<Expression>) -> Expression {
    if factors.len() == 1 {
        factors.remove(0)
    } else {
        Expression::Multiply { args: factors }
    }
}

fn sum(mut terms: Vec<Expression>) -> Expression {
    if terms.len() == 1 {
        terms.remove(0)
    } else {
        Expression::Add { args: terms }
    }
}

fn zero() -> Expression {
    Expression::Constant { value: 0.0 }
}

/// `constant + sum_j coefficients[j] * y_j`.
#[derive(Debug, Clone, Default)]
struct Form {
    constant: Option<Expression>,
    coefficients: BTreeMap<usize, Coefficient>,
}

impl Form {
    fn constant(expression: &Expression) -> Self {
        Self {
            constant: Some(expression.clone()),
            coefficients: BTreeMap::new(),
        }
    }

    fn reads_state(&self) -> bool {
        !self.coefficients.is_empty()
    }
}

struct Rewriter<'a> {
    index: &'a BTreeMap<&'a SemanticId, usize>,
    event_scoped: &'a BTreeSet<SemanticId>,
    /// The network definitions that read the dynamics' own state (issue #56): read through, so a
    /// network is affine exactly where its lowered operations are.
    dynamics: BTreeMap<&'a SemanticId, &'a Expression>,
}

impl Rewriter<'_> {
    /// Whether `expression` reads the state, directly or through a network definition that does.
    fn reads_state(&self, expression: &Expression) -> bool {
        !expression_leaf_ids(expression, "state").is_empty()
            || expression_leaf_ids(expression, "individual")
                .iter()
                .any(|id| self.dynamics.contains_key(id))
    }

    fn rewrite(&self, expression: &Expression) -> std::result::Result<Form, NotAffineReason> {
        match expression {
            Expression::State { id } => match self.index.get(id) {
                Some(&column) => Ok(Form {
                    constant: None,
                    coefficients: BTreeMap::from([(column, Coefficient::One)]),
                }),
                // Compilation refuses a state leaf naming another component's compartment before
                // this runs; an unknown one is not a linear term of this system.
                None => Err(NotAffineReason::NonlinearOperation { op: "state".into() }),
            },
            Expression::Individual { id } if self.dynamics.contains_key(id) => {
                self.rewrite(self.dynamics[id])
            }
            Expression::Individual { id } if self.event_scoped.contains(id) => {
                Err(NotAffineReason::StateReadingParameter {
                    parameter: id.clone(),
                })
            }
            Expression::Add { args } => {
                let forms = args
                    .iter()
                    .map(|arg| self.rewrite(arg))
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                if !forms.iter().any(Form::reads_state) {
                    return Ok(Form::constant(expression));
                }
                let mut constants = Vec::new();
                let mut coefficients: BTreeMap<usize, Vec<Coefficient>> = BTreeMap::new();
                for form in forms {
                    constants.extend(form.constant);
                    for (column, coefficient) in form.coefficients {
                        coefficients.entry(column).or_default().push(coefficient);
                    }
                }
                Ok(Form {
                    constant: (!constants.is_empty()).then(|| sum(constants)),
                    coefficients: coefficients
                        .into_iter()
                        .map(|(column, mut terms)| {
                            let coefficient = if terms.len() == 1 {
                                terms.remove(0)
                            } else {
                                Coefficient::Of(sum(terms
                                    .into_iter()
                                    .map(Coefficient::materialize)
                                    .collect()))
                            };
                            (column, coefficient)
                        })
                        .collect(),
                })
            }
            Expression::Subtract { left, right } => {
                let (left_form, right_form) = (self.rewrite(left)?, self.rewrite(right)?);
                if !left_form.reads_state() && !right_form.reads_state() {
                    return Ok(Form::constant(expression));
                }
                let constant = match (left_form.constant, right_form.constant) {
                    (Some(left), Some(right)) => Some(Expression::Subtract {
                        left: Box::new(left),
                        right: Box::new(right),
                    }),
                    (Some(left), None) => Some(left),
                    (None, Some(right)) => Some(Expression::Negate {
                        arg: Box::new(right),
                    }),
                    (None, None) => None,
                };
                let mut coefficients = left_form.coefficients;
                for (column, coefficient) in right_form.coefficients {
                    let combined = match coefficients.remove(&column) {
                        Some(left) => Coefficient::Of(Expression::Subtract {
                            left: Box::new(left.materialize()),
                            right: Box::new(coefficient.materialize()),
                        }),
                        None => coefficient.negated(),
                    };
                    coefficients.insert(column, combined);
                }
                Ok(Form {
                    constant,
                    coefficients,
                })
            }
            Expression::Negate { arg } => {
                let form = self.rewrite(arg)?;
                if !form.reads_state() {
                    return Ok(Form::constant(expression));
                }
                Ok(Form {
                    constant: form.constant.map(|constant| Expression::Negate {
                        arg: Box::new(constant),
                    }),
                    coefficients: form
                        .coefficients
                        .into_iter()
                        .map(|(column, coefficient)| (column, coefficient.negated()))
                        .collect(),
                })
            }
            Expression::Multiply { args } => {
                let forms = args
                    .iter()
                    .map(|arg| self.rewrite(arg))
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                let mut reading = forms
                    .iter()
                    .enumerate()
                    .filter(|(_, form)| form.reads_state());
                let Some((position, _)) = reading.next() else {
                    return Ok(Form::constant(expression));
                };
                if reading.next().is_some() {
                    return Err(NotAffineReason::ProductOfStates);
                }
                let factors: Vec<Expression> = args
                    .iter()
                    .enumerate()
                    .filter(|(other, _)| *other != position)
                    .map(|(_, arg)| arg.clone())
                    .collect();
                let form = forms.into_iter().nth(position).unwrap_or_default();
                if factors.is_empty() {
                    return Ok(form);
                }
                Ok(Form {
                    constant: form.constant.map(|constant| {
                        let mut args = vec![constant];
                        args.extend(factors.iter().cloned());
                        product(args)
                    }),
                    coefficients: form
                        .coefficients
                        .into_iter()
                        .map(|(column, coefficient)| (column, coefficient.times(&factors)))
                        .collect(),
                })
            }
            Expression::Divide {
                numerator,
                denominator,
            } => {
                let (numerator_form, denominator_form) =
                    (self.rewrite(numerator)?, self.rewrite(denominator)?);
                if denominator_form.reads_state() {
                    return Err(NotAffineReason::StateInDenominator);
                }
                if !numerator_form.reads_state() {
                    return Ok(Form::constant(expression));
                }
                Ok(Form {
                    constant: numerator_form.constant.map(|constant| Expression::Divide {
                        numerator: Box::new(constant),
                        denominator: denominator.clone(),
                    }),
                    coefficients: numerator_form
                        .coefficients
                        .into_iter()
                        .map(|(column, coefficient)| (column, coefficient.over(denominator)))
                        .collect(),
                })
            }
            // The condition reads data only (compilation enforces it), so each coefficient is a
            // `select` of the branches' coefficients on the same condition: it is constant
            // between the breakpoints of the data it reads, and only the taken branch is ever
            // evaluated, as in the derivative itself.
            Expression::Select {
                lhs,
                rhs,
                then,
                otherwise,
                smoothing: Some(smoothing),
                ..
            } => self.rewrite(&crate::smoothed_select(
                lhs, rhs, then, otherwise, smoothing,
            )),
            Expression::Select {
                cmp,
                lhs,
                rhs,
                then,
                otherwise,
                smoothing: None,
            } => {
                let (then_form, otherwise_form) = (self.rewrite(then)?, self.rewrite(otherwise)?);
                if !then_form.reads_state() && !otherwise_form.reads_state() {
                    return Ok(Form::constant(expression));
                }
                let select =
                    |then: Option<Expression>, otherwise: Option<Expression>| Expression::Select {
                        cmp: *cmp,
                        smoothing: None,
                        lhs: lhs.clone(),
                        rhs: rhs.clone(),
                        then: Box::new(then.unwrap_or_else(zero)),
                        otherwise: Box::new(otherwise.unwrap_or_else(zero)),
                    };
                let constant = match (then_form.constant, otherwise_form.constant) {
                    (None, None) => None,
                    (then, otherwise) => Some(select(then, otherwise)),
                };
                let mut then_coefficients = then_form.coefficients;
                let mut otherwise_coefficients = otherwise_form.coefficients;
                let columns: BTreeSet<usize> = then_coefficients
                    .keys()
                    .chain(otherwise_coefficients.keys())
                    .copied()
                    .collect();
                let coefficients = columns
                    .into_iter()
                    .map(|column| {
                        let then = then_coefficients
                            .remove(&column)
                            .map(Coefficient::materialize);
                        let otherwise = otherwise_coefficients
                            .remove(&column)
                            .map(Coefficient::materialize);
                        (column, Coefficient::Of(select(then, otherwise)))
                    })
                    .collect();
                Ok(Form {
                    constant,
                    coefficients,
                })
            }
            // Every other operation: a constant where it reads no state, nonlinear where it does.
            // An individual parameter reads none (compilation refuses a state-reading one in a
            // derivative, and `event_scoped` catches it above), so its definition is not walked;
            // a network definition reading the dynamics is read through (issue #56).
            other => {
                if !self.reads_state(other) {
                    Ok(Form::constant(other))
                } else {
                    Err(NotAffineReason::NonlinearOperation {
                        op: wire_name(other),
                    })
                }
            }
        }
    }
}

/// An expression proved linear in the state (issue #22, the SDE slice): `c + sum_j h_j y_j`, its
/// coefficients and constant kept as expressions over the state-free leaves, by the same
/// structural rewrite the affine proof uses. A read-out the Kalman law observes.
#[derive(Debug, Clone, PartialEq)]
pub struct LinearReadout {
    /// `h_j`; `None` where compartment `j` does not appear.
    pub coefficients: Vec<Option<Expression>>,
    /// `c`; `None` where the read-out has no state-free term.
    pub constant: Option<Expression>,
}

/// Proves `expression` linear in the `compartments`' state, or names why it is not. A read-out
/// that reads the event time is refused here as a coefficient that changes between events.
pub(crate) fn linear_readout(
    compartments: &[SemanticId],
    expression: &Expression,
    definitions: &BTreeMap<SemanticId, &Expression>,
    event_scoped: &BTreeSet<SemanticId>,
) -> std::result::Result<LinearReadout, NotAffineReason> {
    if crate::expression_reads_time(expression) {
        return Err(NotAffineReason::TimeCoefficient { through: None });
    }
    let time_parameters = crate::time_scoped_parameter_ids(definitions);
    if let Some(parameter) = expression_leaf_ids(expression, "individual")
        .into_iter()
        .find(|id| time_parameters.contains(id))
    {
        return Err(NotAffineReason::TimeCoefficient {
            through: Some(parameter),
        });
    }
    let index: BTreeMap<&SemanticId, usize> = compartments
        .iter()
        .enumerate()
        .map(|(position, id)| (id, position))
        .collect();
    let dynamics_scoped = crate::dynamics_scoped_parameter_ids(definitions);
    let rewriter = Rewriter {
        index: &index,
        event_scoped,
        dynamics: definitions
            .iter()
            .filter(|(id, _)| dynamics_scoped.contains(*id))
            .map(|(id, expression)| (id, *expression))
            .collect(),
    };
    let form = rewriter.rewrite(expression)?;
    let mut coefficients = vec![None; compartments.len()];
    for (column, coefficient) in form.coefficients {
        coefficients[column] = Some(coefficient.materialize());
    }
    Ok(LinearReadout {
        coefficients,
        constant: form.constant,
    })
}

/// The `op` tag an expression carries on the wire.
fn wire_name(expression: &Expression) -> String {
    serde_json::to_value(expression)
        .ok()
        .and_then(|value| {
            value
                .get("op")
                .and_then(|op| op.as_str())
                .map(str::to_string)
        })
        .unwrap_or_else(|| "expression".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DualNumber, ExecutableModelPlan, ForwardValue, ScientificModel};
    use serde_json::{json, Value};

    fn state(id: &str) -> Value {
        json!({"op": "state", "id": id})
    }
    fn fixed(id: &str) -> Value {
        json!({"op": "fixed", "id": id})
    }
    fn individual(id: &str) -> Value {
        json!({"op": "individual", "id": id})
    }
    fn constant(value: f64) -> Value {
        json!({"op": "constant", "value": value})
    }
    fn times(args: Vec<Value>) -> Value {
        json!({"op": "multiply", "args": args})
    }
    fn over(numerator: Value, denominator: Value) -> Value {
        json!({"op": "divide", "numerator": numerator, "denominator": denominator})
    }
    fn minus(left: Value, right: Value) -> Value {
        json!({"op": "subtract", "left": left, "right": right})
    }
    fn plus(args: Vec<Value>) -> Value {
        json!({"op": "add", "args": args})
    }
    fn unary(op: &str, arg: Value) -> Value {
        json!({"op": op, "arg": arg})
    }

    /// The two-compartment IV fixture with its component's derivatives replaced (compartments
    /// `Central`, `Peripheral`), and `covariates` declared on the model.
    fn plan_with(derivatives: [Value; 2], covariates: Value) -> ExecutableModelPlan {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/two_compartment_iv_bolus.model.json"
        );
        let package: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let mut model = package["scientific_model"].clone();
        model["components"][0]["derivatives"] = json!(derivatives);
        model["covariates"] = covariates;
        serde_json::from_value::<ScientificModel>(model)
            .unwrap()
            .compile()
            .unwrap()
    }

    fn plan(derivatives: [Value; 2]) -> ExecutableModelPlan {
        plan_with(derivatives, json!([]))
    }

    fn reasons(plan: &ExecutableModelPlan) -> Vec<NotAffine> {
        match plan.generic_ode_affine_state().unwrap() {
            AffineStateAnalysis::NotAffine(reasons) => reasons.clone(),
            AffineStateAnalysis::Affine(form) => panic!("proved affine: {form:?}"),
        }
    }

    fn central_reason(derivative: Value) -> NotAffineReason {
        let reasons = reasons(&plan([derivative, constant(0.0)]));
        assert_eq!(reasons.len(), 1, "{reasons:?}");
        assert_eq!(reasons[0].compartment, Some(SemanticId("Central".into())));
        reasons[0].reason.clone()
    }

    /// The parameters' values and the eta, every one a coordinate of a first-order carrier.
    fn leaves(
        plan: &ExecutableModelPlan,
    ) -> (
        BTreeMap<SemanticId, ForwardValue>,
        BTreeMap<SemanticId, ForwardValue>,
    ) {
        let parameters = &plan.model.parameters;
        let dimension = parameters.len() + 1;
        let variable = |value: f64, index: usize| {
            let mut derivatives = vec![0.0; dimension];
            derivatives[index] = 1.0;
            ForwardValue { value, derivatives }
        };
        let fixed = parameters
            .iter()
            .enumerate()
            .map(|(index, parameter)| (parameter.id.clone(), variable(parameter.value, index)))
            .collect();
        let random = BTreeMap::from([(
            SemanticId("ETA_CL".into()),
            variable(0.17, parameters.len()),
        )]);
        (fixed, random)
    }

    /// `A y + b` against the derivative tape itself, value and gradient, at several states: the
    /// rewrite is exact algebra, so the two agree to rounding wherever the proof accepted.
    fn assert_reproduces_tape(plan: &ExecutableModelPlan) {
        let (fixed, random) = leaves(plan);
        let (rates, constant) = plan
            .generic_ode_affine_forward(&fixed, &random, &mut Vec::new())
            .unwrap();
        let compartments = &plan.model.components[0];
        let crate::StructuralComponent::GenericOde { compartments, .. } = compartments else {
            unreachable!()
        };
        let dimension = random.values().next().unwrap().derivatives.len();
        for states in [
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [3.7, -1.25],
            [-41.0, 1.0e3],
        ] {
            let state = compartments
                .iter()
                .zip(states)
                .map(|(id, value)| (id.clone(), ForwardValue::constant(value, dimension)))
                .collect();
            let mut scratch = Vec::new();
            plan.ode_tape_forward(&fixed, &random, &state, &mut scratch)
                .unwrap();
            for row in 0..compartments.len() {
                let tape = plan.ode_tape_compartment(&scratch, row).unwrap();
                let mut value = constant[row].value;
                let mut gradient = constant[row].derivatives.clone();
                for (column, amount) in states.iter().enumerate() {
                    value += rates[row][column].value * amount;
                    for (total, entry) in gradient.iter_mut().zip(&rates[row][column].derivatives) {
                        *total += entry * amount;
                    }
                }
                let scale = 1.0 + tape.value.abs();
                assert!(
                    (value - tape.value).abs() <= 1e-13 * scale,
                    "row {row} at {states:?}: {value} vs {}",
                    tape.value
                );
                for (ours, theirs) in gradient.iter().zip(&tape.derivatives) {
                    assert!(
                        (ours - theirs).abs() <= 1e-13 * (1.0 + theirs.abs()) * scale,
                        "row {row} at {states:?}: gradient {gradient:?} vs {:?}",
                        tape.derivatives
                    );
                }
            }
        }
    }

    #[test]
    fn the_two_compartment_fixture_is_affine_with_its_four_rates() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/two_compartment_iv_bolus.model.json"
        );
        let package: crate::ModelPackage =
            serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let plan = package.compile().unwrap();
        let form = plan.generic_ode_affine_state().unwrap().form().unwrap();
        assert_eq!(form.nonzero_rates(), 4);
        assert_eq!(form.constant_terms(), 0);
        assert_reproduces_tape(&plan);
    }

    #[test]
    fn a_backend_set_on_a_plan_survives_a_value_update() {
        // A fit moves the plan by recompiling it from the scientific model; a backend the plan was
        // set to must not revert to the default there.
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/two_compartment_iv_bolus.model.json"
        );
        let package: crate::ModelPackage =
            serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let plan = package
            .compile()
            .unwrap()
            .with_generic_ode_backend(crate::CompiledGenericOdeBackend::MatrixExponential)
            .unwrap();
        let mut coordinates = plan.fixed_log_coordinates();
        coordinates[0] += 0.1;
        let moved = plan.with_fixed_log_coordinates(&coordinates).unwrap();
        let crate::CompiledComponent::GenericOde(kernel) = &moved.kernel else {
            unreachable!()
        };
        assert_eq!(
            kernel.backend,
            crate::CompiledGenericOdeBackend::MatrixExponential
        );
        assert!(!moved.is_numerically_integrated(crate::GenericOdeBackendChoice::Auto));
        // The integrator stays reachable through the runtime policy.
        assert!(moved.is_numerically_integrated(crate::GenericOdeBackendChoice::Integrator));
    }

    #[test]
    fn a_feed_forward_affine_block_is_split_from_nonlinear_dynamics() {
        let k12 = over(individual("Q_i"), individual("V1_i"));
        let saturable = over(
            state("Peripheral"),
            plus(vec![individual("V2_i"), state("Peripheral")]),
        );
        let plan = plan([
            times(vec![constant(-1.0), k12.clone(), state("Central")]),
            minus(times(vec![k12, state("Central")]), saturable),
        ]);
        assert!(plan.generic_ode_affine_state().unwrap().form().is_none());
        let split = plan
            .generic_ode_affine_split()
            .unwrap()
            .split()
            .expect("the Central block feeds Peripheral and reads nothing else");
        assert_eq!(split.upstream, vec![0]);
        assert_eq!(split.form.nonzero_rates(), 1);
        assert_eq!(split.form.constant_terms(), 0);
        // The block's rate evaluates to the coefficient the derivative reads, with its derivatives.
        let (fixed, random) = leaves(&plan);
        let (rates, constant) = plan
            .generic_ode_affine_split_forward(&fixed, &random, &mut Vec::new())
            .unwrap();
        assert_eq!(constant.len(), 1);
        assert_eq!(constant[0].value(), 0.0);
        // `-Q / V1` at Q = 8, V1 = 20, over (CL, V1, Q, V2, SIGMA_ADD, ETA_CL).
        assert_eq!(rates[0][0].value(), -0.4);
        assert_eq!(
            rates[0][0].derivatives,
            vec![0.0, 8.0 / 400.0, -1.0 / 20.0, 0.0, 0.0, 0.0]
        );
    }

    #[test]
    fn a_block_that_reads_the_nonlinear_state_is_no_split() {
        let saturable = over(
            state("Peripheral"),
            plus(vec![individual("V2_i"), state("Peripheral")]),
        );
        let feedback = plan([
            minus(
                times(vec![individual("Q_i"), state("Peripheral")]),
                times(vec![individual("CL_i"), state("Central")]),
            ),
            minus(state("Central"), saturable),
        ]);
        assert_eq!(
            feedback.generic_ode_affine_split().unwrap(),
            &AffineSplitAnalysis::Unavailable(AffineSplitUnavailable::NoAffineBlock)
        );
        let affine = plan([
            times(vec![constant(-1.0), individual("CL_i"), state("Central")]),
            minus(state("Central"), state("Peripheral")),
        ]);
        assert_eq!(
            affine.generic_ode_affine_split().unwrap(),
            &AffineSplitAnalysis::Unavailable(AffineSplitUnavailable::WhollyAffine)
        );
    }

    #[test]
    fn sums_products_quotients_negations_and_constants_are_affine() {
        let k12 = over(individual("Q_i"), individual("V1_i"));
        let plan = plan([
            // -(CL/V1) * C * 2 + (Q / V2) * P / 3 + V1 - (C - P) * Q
            plus(vec![
                times(vec![
                    unary("negate", over(individual("CL_i"), individual("V1_i"))),
                    state("Central"),
                    constant(2.0),
                ]),
                over(
                    times(vec![over(fixed("Q"), fixed("V2")), state("Peripheral")]),
                    constant(3.0),
                ),
                fixed("V1"),
                unary(
                    "negate",
                    times(vec![
                        minus(state("Central"), state("Peripheral")),
                        fixed("Q"),
                    ]),
                ),
            ]),
            // k12 * C - (P - exp(eta)) : a constant inside a state-reading difference
            minus(
                times(vec![k12, state("Central")]),
                minus(
                    state("Peripheral"),
                    unary("exp", json!({"op": "random_effect", "id": "ETA_CL"})),
                ),
            ),
        ]);
        let form = plan.generic_ode_affine_state().unwrap().form().unwrap();
        assert_eq!(form.nonzero_rates(), 4);
        assert_eq!(form.constant_terms(), 2);
        assert_reproduces_tape(&plan);
    }

    /// Issue #433: a `linear_algebra` node that reads no state is a coefficient like any other
    /// state-free expression, evaluated by the walk the tape shares; one that reads the state is
    /// refused by its own name.
    #[test]
    fn a_state_free_linear_algebra_coefficient_is_affine_and_a_state_reading_one_is_not() {
        let matrix = |corner: Value| json!([fixed("CL"), constant(0.5), constant(0.25), corner]);
        let rate = json!({
            "op": "linear_algebra", "function": "inverse_entry", "n": 2,
            "matrix": matrix(fixed("V1")), "row": 1, "col": 1
        });
        let input = json!({
            "op": "linear_algebra", "function": "det", "n": 2, "matrix": matrix(fixed("Q"))
        });
        let plan = plan([
            plus(vec![
                unary("negate", times(vec![rate, state("Central")])),
                input,
            ]),
            minus(state("Central"), state("Peripheral")),
        ]);
        let form = plan.generic_ode_affine_state().unwrap().form().unwrap();
        assert_eq!(form.nonzero_rates(), 3);
        assert_eq!(form.constant_terms(), 1);
        assert_reproduces_tape(&plan);

        assert_eq!(
            central_reason(json!({
                "op": "linear_algebra", "function": "det", "n": 2,
                "matrix": matrix(state("Central"))
            })),
            NotAffineReason::NonlinearOperation {
                op: "linear_algebra".into()
            }
        );
    }

    #[test]
    fn a_state_free_derivative_is_a_constant_input() {
        let plan = plan([
            times(vec![
                fixed("CL"),
                unary("exp", json!({"op": "random_effect", "id": "ETA_CL"})),
            ]),
            constant(0.0),
        ]);
        let form = plan.generic_ode_affine_state().unwrap().form().unwrap();
        assert_eq!(form.nonzero_rates(), 0);
        assert_eq!(form.constant_terms(), 2);
        assert_reproduces_tape(&plan);
    }

    #[test]
    fn a_data_conditioned_select_of_affine_branches_is_affine() {
        let condition = |then: Value, otherwise: Value| {
            json!({
                "op": "select", "cmp": "gt",
                "lhs": {"op": "covariate", "id": "WT"}, "rhs": constant(70.0),
                "then": then, "otherwise": otherwise,
            })
        };
        let derivatives = [
            condition(
                unary("negate", times(vec![fixed("CL"), state("Central")])),
                plus(vec![
                    times(vec![fixed("Q"), state("Peripheral")]),
                    fixed("V1"),
                ]),
            ),
            minus(state("Central"), state("Peripheral")),
        ];
        for weight in [60.0, 80.0] {
            let plan = plan(derivatives.clone());
            let plan = plan
                .with_covariates(&BTreeMap::from([(SemanticId("WT".into()), weight)]))
                .unwrap();
            let form = plan.generic_ode_affine_state().unwrap().form().unwrap();
            assert_eq!(form.nonzero_rates(), 4);
            assert_eq!(form.constant_terms(), 1);
            let (mut fixed_values, random) = leaves(&plan);
            let dimension = random.values().next().unwrap().derivatives.len();
            fixed_values.insert(
                SemanticId("WT".into()),
                ForwardValue::constant(weight, dimension),
            );
            let (rates, constant) = plan
                .generic_ode_affine_forward(&fixed_values, &random, &mut Vec::new())
                .unwrap();
            if weight > 70.0 {
                assert_eq!(rates[0][0].value, -plan_value(&plan, "CL"));
                assert_eq!(rates[0][1].value, 0.0);
                assert_eq!(constant[0].value, 0.0);
            } else {
                assert_eq!(rates[0][0].value, 0.0);
                assert_eq!(rates[0][1].value, plan_value(&plan, "Q"));
                assert_eq!(constant[0].value, plan_value(&plan, "V1"));
            }
        }
    }

    fn plan_value(plan: &ExecutableModelPlan, id: &str) -> f64 {
        plan.model
            .parameters
            .iter()
            .find(|parameter| parameter.id.0 == id)
            .unwrap()
            .value
    }

    #[test]
    fn a_product_of_two_state_reading_factors_is_refused() {
        assert_eq!(
            central_reason(times(vec![state("Central"), state("Central")])),
            NotAffineReason::ProductOfStates
        );
        // Bilinear, as an enzyme turnover writes it.
        assert_eq!(
            central_reason(times(vec![
                fixed("CL"),
                state("Central"),
                state("Peripheral")
            ])),
            NotAffineReason::ProductOfStates
        );
        // The degree is structural: x * x / x is linear in value and still refused, at its
        // numerator.
        assert_eq!(
            central_reason(over(
                times(vec![state("Central"), state("Central")]),
                state("Central")
            )),
            NotAffineReason::ProductOfStates
        );
    }

    #[test]
    fn a_state_in_a_denominator_is_refused() {
        // Michaelis-Menten: Vmax * C / (Km + C).
        assert_eq!(
            central_reason(over(
                times(vec![fixed("CL"), state("Central")]),
                plus(vec![fixed("V1"), state("Central")])
            )),
            NotAffineReason::StateInDenominator
        );
    }

    #[test]
    fn a_nonlinear_operation_on_the_state_is_refused_even_where_its_value_is_linear() {
        let refused = |derivative: Value, op: &str| {
            assert_eq!(
                central_reason(derivative),
                NotAffineReason::NonlinearOperation { op: op.into() }
            );
        };
        refused(
            json!({"op": "pow", "base": state("Central"), "exponent": constant(1.0)}),
            "pow",
        );
        refused(unary("exp", unary("log", state("Central"))), "exp");
        refused(unary("abs", state("Central")), "abs");
        refused(
            json!({"op": "max", "left": state("Central"), "right": constant(0.0)}),
            "max",
        );
        refused(
            unary("sqrt", times(vec![state("Central"), state("Central")])),
            "sqrt",
        );
        // A state-reading branch combined nonlinearly is refused at the combination.
        refused(
            unary(
                "exp",
                json!({
                    "op": "select", "cmp": "gt",
                    "lhs": {"op": "covariate", "id": "WT"}, "rhs": constant(70.0),
                    "then": state("Central"), "otherwise": constant(0.0),
                }),
            ),
            "exp",
        );
    }

    #[test]
    fn every_compartment_reports_its_own_reason() {
        let reasons = reasons(&plan([
            times(vec![state("Central"), state("Peripheral")]),
            unary("log", state("Peripheral")),
        ]));
        assert_eq!(
            reasons,
            vec![
                NotAffine {
                    compartment: Some(SemanticId("Central".into())),
                    reason: NotAffineReason::ProductOfStates,
                },
                NotAffine {
                    compartment: Some(SemanticId("Peripheral".into())),
                    reason: NotAffineReason::NonlinearOperation { op: "log".into() },
                },
            ]
        );
    }

    #[test]
    fn a_coefficient_reading_a_smooth_covariate_is_refused_and_a_step_one_is_not() {
        let derivatives = [
            unary(
                "negate",
                times(vec![
                    json!({"op": "covariate", "id": "WT"}),
                    state("Central"),
                ]),
            ),
            minus(state("Central"), state("Peripheral")),
        ];
        let smooth = plan_with(
            derivatives.clone(),
            json!([{"id": "WT", "imputation": {"smooth": {"curve": "linear"}}}]),
        );
        assert_eq!(
            reasons(&smooth),
            vec![NotAffine {
                compartment: Some(SemanticId("Central".into())),
                reason: NotAffineReason::SmoothCovariateCoefficient {
                    covariate: Some(SemanticId("WT".into())),
                    through: None,
                },
            }]
        );
        let step = plan_with(
            derivatives,
            json!([{"id": "WT", "imputation": "step_forward"}]),
        );
        assert!(step.generic_ode_affine_state().unwrap().form().is_some());
    }
}

//! Structural identifiability by Sedoglavic's probabilistic rank test (issue #329, slice 5;
//! `docs/structural-identifiability.md`).
//!
//! The question is the noise-free one: do a `generic_ode` model's observed outputs, as functions
//! of time under a declared input, determine its unknown parameters (and any initial states
//! declared unknown) near a generic point? The outputs are analytic in time, so they are determined
//! by their Taylor coefficients at the start, and the unknowns are locally identifiable exactly
//! where the Jacobian of those coefficients with respect to them has full column rank at a generic
//! point.
//!
//! As Sedoglavic (2002) does, the coefficients are computed by power-series arithmetic over the
//! prime field `F_p`, `p = 2^61 - 1`, at points drawn uniformly at random, with each coefficient's
//! exact derivative in every unknown carried along. No floating-point step touches a quantity that
//! depends on an unknown, so the rank is exact at the point. A rank deficiency found at the drawn
//! points can be an accident of the points, with a probability bounded through the
//! Schwartz-Zippel lemma by the degree bound reported beside it. Full column rank is never an
//! accident: it is certain.
//!
//! Only rational dynamics can be evaluated over `F_p`. A node that depends on an unknown or on the
//! state must be built from sums, products, quotients, negations and integer powers; any other
//! node there is refused by name. A node that depends on neither is a known constant, evaluated by
//! the model's own evaluator and embedded exactly: every finite `f64` is a dyadic rational.

use std::collections::{BTreeMap, BTreeSet};

use mantra_model::{
    expression_leaf_ids, CompiledComponent, CompiledGenericOdeDosing, DualNumber,
    ExecutableModelPlan, Expression, ForwardValue, InitialValueSource, SemanticId,
};
use mantra_types::{MantraError, Result};
use rand::Rng;
use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha8Rng;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const STRUCTURAL_IDENTIFIABILITY_REQUEST_SCHEMA: &str =
    "mantra.structural-identifiability-request/v1alpha1";
pub const STRUCTURAL_IDENTIFIABILITY_REPORT_SCHEMA: &str =
    "mantra.structural-identifiability-report/v1alpha1";
/// The method's name in a report.
pub const STRUCTURAL_IDENTIFIABILITY_METHOD: &str = "sedoglavic_taylor_rank";

/// The prime field's modulus, the Mersenne prime `2^61 - 1`.
pub const STRUCTURAL_IDENTIFIABILITY_PRIME: u64 = (1 << 61) - 1;
const P: u64 = STRUCTURAL_IDENTIFIABILITY_PRIME;

/// The most Taylor coefficients a request may ask for.
pub const MAX_STRUCTURAL_ORDERS: usize = 400;
/// How many draws a point may take before a pole at the start refuses the request.
const POINT_ATTEMPTS: usize = 8;

/// How the system is driven, into the component's dose compartment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum StructuralInput {
    /// One bolus of a known, generic amount at the start.
    Bolus,
    /// A constant infusion of a known, generic rate from the start.
    Infusion,
    /// No input: the declared initial state alone drives the system.
    None,
}

/// `mantra.structural-identifiability-request/v1alpha1`: what is unknown, what is observed and how
/// the system is driven. Everything not declared unknown is known at the package's value.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StructuralIdentifiabilityRequest {
    pub schema_version: String,
    pub input: StructuralInput,
    /// The unknown parameters. Omitted: every estimated structural parameter the dynamics, the
    /// initial state or an observed output reads.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameters: Option<Vec<SemanticId>>,
    /// The states whose initial values are unknown too.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unknown_initial_states: Vec<SemanticId>,
    /// The observed endpoints. Omitted: every endpoint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoints: Option<Vec<SemanticId>>,
    /// A known value of every covariate the model reads; never defaulted.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub covariates: BTreeMap<SemanticId, f64>,
    /// How many Taylor coefficients of each output enter the rank (orders `0..orders`).
    /// Omitted: `2 (n + m) + 1` for `n` states and `m` unknowns.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orders: Option<usize>,
    /// How many independent random points the rank is taken at (the largest rank is kept).
    pub points: usize,
    pub seed: u64,
}

impl StructuralIdentifiabilityRequest {
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != STRUCTURAL_IDENTIFIABILITY_REQUEST_SCHEMA {
            return Err(MantraError::Validation(format!(
                "a structural identifiability request is `{STRUCTURAL_IDENTIFIABILITY_REQUEST_SCHEMA}`, not `{}`",
                self.schema_version
            )));
        }
        if self.points == 0 {
            return Err(MantraError::Validation(
                "a structural identifiability request needs at least one point".into(),
            ));
        }
        if let Some(orders) = self.orders {
            if orders == 0 || orders > MAX_STRUCTURAL_ORDERS {
                return Err(MantraError::Validation(format!(
                    "`orders` must be in 1..={MAX_STRUCTURAL_ORDERS}, got {orders}"
                )));
            }
        }
        for (id, value) in &self.covariates {
            if !value.is_finite() {
                return Err(MantraError::Validation(format!(
                    "covariate `{}` has the non-finite value {value}",
                    id.0
                )));
            }
        }
        Ok(())
    }
}

/// What kind of unknown a column of the rank matrix is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum StructuralUnknownKind {
    Parameter,
    InitialState,
}

/// An unknown's finding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum StructuralStatus {
    /// Removing the unknown's column lowers the rank: locally identifiable.
    LocallyIdentifiable,
    /// Removing it keeps the rank: not locally identifiable from the coefficients used.
    NotLocallyIdentifiable,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct StructuralUnknown {
    pub id: SemanticId,
    pub kind: StructuralUnknownKind,
    pub status: StructuralStatus,
}

/// `mantra.structural-identifiability-report/v1alpha1`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct StructuralIdentifiabilityReport {
    pub schema_version: String,
    pub method: String,
    pub input: StructuralInput,
    pub states: Vec<SemanticId>,
    pub endpoints: Vec<SemanticId>,
    pub unknowns: Vec<StructuralUnknown>,
    /// Orders `0..orders` of each output's Taylor series.
    pub orders: usize,
    pub prime: u64,
    pub points: usize,
    pub seed: u64,
    /// Draws replaced because a denominator vanished at the start.
    pub redrawn_points: usize,
    /// The rank of the coefficients' Jacobian, the largest over the points.
    pub rank: usize,
    /// The rank after each order, at a point attaining `rank`.
    pub rank_profile: Vec<usize>,
    /// Whether every unknown is locally identifiable: certain, since full column rank cannot
    /// come from an accident of the points.
    pub all_locally_identifiable: bool,
    /// A bound on the degree of the polynomial whose vanishing at a point hides rank.
    pub degree_bound: f64,
    /// A bound on the probability that any finding is an accident of the points:
    /// `(m + 1) (degree_bound / p)^points`, zero when every unknown is identifiable.
    pub error_probability_bound: f64,
    /// Whether every state's initial value is an unknown, the generic case in which
    /// `n + m` orders are known to suffice.
    pub generic_initial_state: bool,
    pub notes: Vec<String>,
}

// ---------------------------------------------------------------------------------------------
// The prime field.

fn add(a: u64, b: u64) -> u64 {
    let s = a + b;
    if s >= P {
        s - P
    } else {
        s
    }
}

fn sub(a: u64, b: u64) -> u64 {
    if a >= b {
        a - b
    } else {
        a + P - b
    }
}

fn mul(a: u64, b: u64) -> u64 {
    let w = (a as u128) * (b as u128);
    add((w as u64) & P, (w >> 61) as u64)
}

fn power(mut base: u64, mut exponent: u64) -> u64 {
    let mut out = 1;
    while exponent > 0 {
        if exponent & 1 == 1 {
            out = mul(out, base);
        }
        base = mul(base, base);
        exponent >>= 1;
    }
    out
}

fn inverse(a: u64) -> u64 {
    power(a, P - 2)
}

/// The dyadic rational a finite `f64` is, in `F_p`.
fn embed(x: f64) -> Result<u64> {
    if !x.is_finite() {
        return Err(MantraError::Validation(format!(
            "a known constant of the dynamics is {x}, which has no value in the prime field"
        )));
    }
    if x == 0.0 {
        return Ok(0);
    }
    let bits = x.to_bits();
    let negative = bits >> 63 == 1;
    let exponent_bits = ((bits >> 52) & 0x7ff) as i64;
    let fraction = bits & ((1 << 52) - 1);
    // x = mantissa * 2^exponent exactly.
    let (mantissa, exponent) = if exponent_bits == 0 {
        (fraction, -1074)
    } else {
        (fraction | (1 << 52), exponent_bits - 1075)
    };
    // 2 has order 61 in F_p (2^61 = 1), so 2^e = 2^(e mod 61).
    let shift = exponent.rem_euclid(61) as u64;
    let value = mul(mantissa % P, power(2, shift));
    Ok(if negative { sub(0, value) } else { value })
}

// ---------------------------------------------------------------------------------------------
// Truncated power series over F_p whose coefficients carry their derivatives in the unknowns.

/// `len` coefficients, each `width = 1 + m` slots: the value, then one derivative per unknown.
#[derive(Debug, Clone)]
struct Series {
    len: usize,
    width: usize,
    slots: Vec<u64>,
}

/// A denominator's constant coefficient was zero at the point.
#[derive(Debug)]
struct Pole;

#[derive(Debug)]
enum EvalError {
    Pole,
    Refused(MantraError),
}

impl From<MantraError> for EvalError {
    fn from(error: MantraError) -> Self {
        Self::Refused(error)
    }
}

impl From<Pole> for EvalError {
    fn from(_: Pole) -> Self {
        Self::Pole
    }
}

impl Series {
    fn zero(len: usize, width: usize) -> Self {
        Self {
            len,
            width,
            slots: vec![0; len * width],
        }
    }

    fn constant(value: u64, len: usize, width: usize) -> Self {
        let mut out = Self::zero(len, width);
        out.slots[0] = value;
        out
    }

    fn coefficient(&self, k: usize) -> &[u64] {
        &self.slots[k * self.width..(k + 1) * self.width]
    }

    fn coefficient_mut(&mut self, k: usize) -> &mut [u64] {
        let width = self.width;
        &mut self.slots[k * width..(k + 1) * width]
    }

    fn truncated(&self, len: usize) -> Self {
        let mut out = Self::zero(len, self.width);
        let kept = len.min(self.len) * self.width;
        out.slots[..kept].copy_from_slice(&self.slots[..kept]);
        out
    }

    fn add(&self, other: &Self) -> Self {
        let mut out = self.clone();
        for (a, b) in out.slots.iter_mut().zip(&other.slots) {
            *a = add(*a, *b);
        }
        out
    }

    fn sub(&self, other: &Self) -> Self {
        let mut out = self.clone();
        for (a, b) in out.slots.iter_mut().zip(&other.slots) {
            *a = sub(*a, *b);
        }
        out
    }

    fn negate(&self) -> Self {
        let mut out = self.clone();
        for a in out.slots.iter_mut() {
            *a = sub(0, *a);
        }
        out
    }

    fn mul(&self, other: &Self) -> Self {
        let width = self.width;
        let mut out = Self::zero(self.len, width);
        for k in 0..self.len {
            for i in 0..=k {
                let a = self.coefficient(i);
                let b = other.coefficient(k - i);
                if a.iter().all(|&s| s == 0) || b.iter().all(|&s| s == 0) {
                    continue;
                }
                let c = out.coefficient_mut(k);
                c[0] = add(c[0], mul(a[0], b[0]));
                for s in 1..width {
                    c[s] = add(c[s], add(mul(a[0], b[s]), mul(a[s], b[0])));
                }
            }
        }
        out
    }

    /// `self / other`, which needs `other`'s constant value to be nonzero.
    fn div(&self, other: &Self) -> std::result::Result<Self, Pole> {
        let width = self.width;
        let b0 = other.coefficient(0).to_vec();
        if b0[0] == 0 {
            return Err(Pole);
        }
        let inv0 = inverse(b0[0]);
        let mut out = Self::zero(self.len, width);
        for k in 0..self.len {
            // r = a_k - sum_{j=1..k} b_j q_{k-j}
            let mut r = self.coefficient(k).to_vec();
            for j in 1..=k {
                let b = other.coefficient(j);
                if b.iter().all(|&s| s == 0) {
                    continue;
                }
                let q = out.coefficient(k - j);
                r[0] = sub(r[0], mul(b[0], q[0]));
                for s in 1..width {
                    r[s] = sub(r[s], add(mul(b[0], q[s]), mul(b[s], q[0])));
                }
            }
            // q_k = r / b_0 on the dual numbers.
            let value = mul(r[0], inv0);
            let c = out.coefficient_mut(k);
            c[0] = value;
            for s in 1..width {
                c[s] = mul(sub(r[s], mul(value, b0[s])), inv0);
            }
        }
        Ok(out)
    }

    fn powi(&self, exponent: i64) -> std::result::Result<Self, Pole> {
        let mut base = self.clone();
        let mut out = Self::constant(1, self.len, self.width);
        let mut n = exponent.unsigned_abs();
        while n > 0 {
            if n & 1 == 1 {
                out = out.mul(&base);
            }
            n >>= 1;
            if n > 0 {
                base = base.mul(&base);
            }
        }
        if exponent < 0 {
            Self::constant(1, self.len, self.width).div(&out)
        } else {
            Ok(out)
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The dynamics over F_p.

/// A rational function's degree bound in the unknowns and the state: numerator, denominator.
type Degree = (u64, u64);

struct Dynamics<'a> {
    plan: &'a ExecutableModelPlan,
    /// Each unknown parameter's column.
    unknown: BTreeMap<SemanticId, usize>,
    /// Known fixed parameters, covariates and omega leaves, as the model's evaluator reads them.
    known: BTreeMap<SemanticId, ForwardValue>,
    random: BTreeMap<SemanticId, ForwardValue>,
    width: usize,
}

impl Dynamics<'_> {
    /// Whether `expression` depends on an unknown or on the state.
    fn depends(&self, expression: &Expression, seen: &mut BTreeSet<SemanticId>) -> bool {
        if !expression_leaf_ids(expression, "state").is_empty() {
            return true;
        }
        if expression_leaf_ids(expression, "fixed")
            .iter()
            .any(|id| self.unknown.contains_key(id))
        {
            return true;
        }
        expression_leaf_ids(expression, "individual")
            .into_iter()
            .any(|id| {
                if !seen.insert(id.clone()) {
                    return false;
                }
                self.plan
                    .individual_parameter_definitions
                    .get(&id)
                    .is_some_and(|definition| self.depends(definition, seen))
            })
    }

    fn fold(&self, expression: &Expression, len: usize) -> Result<Series> {
        let value = self
            .plan
            .evaluate_expression_with_state(
                expression,
                &self.known,
                &self.random,
                &BTreeMap::new(),
            )?
            .value;
        Ok(Series::constant(embed(value)?, len, self.width))
    }

    fn refuse(expression: &Expression) -> MantraError {
        let op = serde_json::to_value(expression)
            .ok()
            .and_then(|value| value.get("op").and_then(|op| op.as_str()).map(String::from))
            .unwrap_or_else(|| "this node".into());
        MantraError::Unsupported(format!(
            "structural identifiability evaluates rational dynamics over a prime field: `{op}` \
             depends on an unknown or on the state and is not a sum, product, quotient, negation \
             or integer power"
        ))
    }

    /// The integer exponent of a `pow` whose exponent is a known integer.
    fn integer_exponent(&self, exponent: &Expression) -> Result<Option<i64>> {
        if self.depends(exponent, &mut BTreeSet::new()) {
            return Ok(None);
        }
        let value = self
            .plan
            .evaluate_expression_with_state(exponent, &self.known, &self.random, &BTreeMap::new())?
            .value;
        Ok((value.fract() == 0.0 && value.abs() <= 64.0).then_some(value as i64))
    }

    fn eval(
        &self,
        expression: &Expression,
        point: &[u64],
        state: &BTreeMap<SemanticId, Series>,
        len: usize,
    ) -> std::result::Result<Series, EvalError> {
        if !self.depends(expression, &mut BTreeSet::new()) {
            return Ok(self.fold(expression, len)?);
        }
        Ok(match expression {
            Expression::Fixed { id } => {
                let column = self.unknown[id];
                let mut out = Series::constant(point[column], len, self.width);
                out.slots[1 + column] = 1;
                out
            }
            Expression::State { id } => state
                .get(id)
                .ok_or_else(|| {
                    MantraError::Validation(format!("unresolved state reference {}", id.0))
                })?
                .truncated(len),
            Expression::Individual { id } => {
                let definition = self
                    .plan
                    .individual_parameter_definitions
                    .get(id)
                    .ok_or_else(|| {
                        MantraError::Validation(format!("unresolved individual parameter {}", id.0))
                    })?;
                self.eval(definition, point, state, len)?
            }
            Expression::Add { args } => {
                let mut out = Series::zero(len, self.width);
                for arg in args {
                    out = out.add(&self.eval(arg, point, state, len)?);
                }
                out
            }
            Expression::Multiply { args } => {
                let mut out = Series::constant(1, len, self.width);
                for arg in args {
                    out = out.mul(&self.eval(arg, point, state, len)?);
                }
                out
            }
            Expression::Subtract { left, right } => self
                .eval(left, point, state, len)?
                .sub(&self.eval(right, point, state, len)?),
            Expression::Divide {
                numerator,
                denominator,
            } => self.eval(numerator, point, state, len)?.div(&self.eval(
                denominator,
                point,
                state,
                len,
            )?)?,
            Expression::Negate { arg } => self.eval(arg, point, state, len)?.negate(),
            Expression::Pow { base, exponent } => match self.integer_exponent(exponent)? {
                Some(n) => self.eval(base, point, state, len)?.powi(n)?,
                None => return Err(Self::refuse(expression).into()),
            },
            other => return Err(Self::refuse(other).into()),
        })
    }

    /// The degree bound of `expression` as a rational function of the unknowns and the state.
    fn degree(&self, expression: &Expression) -> Result<Degree> {
        if !self.depends(expression, &mut BTreeSet::new()) {
            return Ok((0, 0));
        }
        Ok(match expression {
            Expression::Fixed { .. } | Expression::State { .. } => (1, 0),
            Expression::Individual { id } => self.degree(
                self.plan
                    .individual_parameter_definitions
                    .get(id)
                    .ok_or_else(|| {
                        MantraError::Validation(format!("unresolved individual parameter {}", id.0))
                    })?,
            )?,
            Expression::Add { args } => {
                let mut out: Degree = (0, 0);
                for arg in args {
                    out = sum_degree(out, self.degree(arg)?);
                }
                out
            }
            Expression::Multiply { args } => {
                let mut out: Degree = (0, 0);
                for arg in args {
                    let (n, d) = self.degree(arg)?;
                    out = (out.0.saturating_add(n), out.1.saturating_add(d));
                }
                out
            }
            Expression::Subtract { left, right } => {
                sum_degree(self.degree(left)?, self.degree(right)?)
            }
            Expression::Divide {
                numerator,
                denominator,
            } => {
                let (na, da) = self.degree(numerator)?;
                let (nb, db) = self.degree(denominator)?;
                (na.saturating_add(db), da.saturating_add(nb))
            }
            Expression::Negate { arg } => self.degree(arg)?,
            Expression::Pow { base, exponent } => match self.integer_exponent(exponent)? {
                Some(n) => {
                    let (nb, db) = self.degree(base)?;
                    let k = n.unsigned_abs();
                    if n >= 0 {
                        (nb.saturating_mul(k), db.saturating_mul(k))
                    } else {
                        (db.saturating_mul(k), nb.saturating_mul(k))
                    }
                }
                None => return Err(Self::refuse(expression)),
            },
            other => return Err(Self::refuse(other)),
        })
    }
}

fn sum_degree((na, da): Degree, (nb, db): Degree) -> Degree {
    (
        na.saturating_add(db).max(nb.saturating_add(da)),
        da.saturating_add(db),
    )
}

// ---------------------------------------------------------------------------------------------
// Rank over F_p.

/// Row echelon basis built one row at a time: the rank after each insertion.
struct Echelon {
    rows: Vec<(usize, Vec<u64>)>,
}

impl Echelon {
    fn new() -> Self {
        Self { rows: Vec::new() }
    }

    fn insert(&mut self, mut row: Vec<u64>) {
        for (pivot, basis) in &self.rows {
            let factor = row[*pivot];
            if factor != 0 {
                for (r, b) in row.iter_mut().zip(basis) {
                    *r = sub(*r, mul(factor, *b));
                }
            }
        }
        if let Some(pivot) = row.iter().position(|&value| value != 0) {
            let scale = inverse(row[pivot]);
            for value in row.iter_mut() {
                *value = mul(*value, scale);
            }
            self.rows.push((pivot, row));
        }
    }

    fn rank(&self) -> usize {
        self.rows.len()
    }
}

fn rank_without(rows: &[Vec<u64>], column: Option<usize>) -> usize {
    let mut echelon = Echelon::new();
    for row in rows {
        let row = match column {
            Some(c) => row
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != c)
                .map(|(_, v)| *v)
                .collect(),
            None => row.clone(),
        };
        echelon.insert(row);
    }
    echelon.rank()
}

// ---------------------------------------------------------------------------------------------
// The test.

struct Setup<'a> {
    dynamics: Dynamics<'a>,
    compartments: Vec<SemanticId>,
    derivatives: Vec<Expression>,
    /// Each state's initial value: a known expression, or an unknown's column.
    initial: Vec<Initial>,
    dose_index: Option<usize>,
    outputs: Vec<Expression>,
    unknowns: Vec<(SemanticId, StructuralUnknownKind)>,
}

enum Initial {
    Zero,
    Expression(Expression),
    Unknown(usize),
}

/// Assesses `plan` under `request`. The plan's random effects are held at zero: the question is
/// asked of the typical individual's dynamics.
pub fn assess_structural(
    plan: &ExecutableModelPlan,
    request: &StructuralIdentifiabilityRequest,
) -> Result<StructuralIdentifiabilityReport> {
    request.validate()?;
    let setup = setup(plan, request)?;
    let n = setup.compartments.len();
    let m = setup.unknowns.len();
    let width = 1 + m;
    let orders = request.orders.unwrap_or(2 * (n + m) + 1);

    let mut best: Option<(usize, Vec<usize>)> = None;
    let mut without = vec![0usize; m];
    let mut redrawn = 0usize;
    for point_index in 0..request.points {
        let mut attempt = 0;
        let rows = loop {
            let draws = draw_point(request.seed, point_index, attempt, m + 2);
            match taylor_rows(&setup, &draws, width, orders, request.input) {
                Ok(rows) => break rows,
                Err(EvalError::Pole) => {
                    attempt += 1;
                    redrawn += 1;
                    if attempt == POINT_ATTEMPTS {
                        return Err(MantraError::Unsupported(format!(
                            "structural identifiability: a denominator of the dynamics or the \
                             outputs is zero at the start at {POINT_ATTEMPTS} draws of point \
                             {point_index}; the series of a quotient whose denominator vanishes \
                             at the start does not exist (declare its state's initial value \
                             unknown or drive the system so that it is nonzero)"
                        )));
                    }
                }
                Err(EvalError::Refused(error)) => return Err(error),
            }
        };
        // The rank after each order: rows are ordered by order, then by output.
        let outputs = setup.outputs.len();
        let mut echelon = Echelon::new();
        let mut profile = Vec::with_capacity(orders);
        for k in 0..orders {
            for e in 0..outputs {
                echelon.insert(rows[k * outputs + e].clone());
            }
            profile.push(echelon.rank());
        }
        let rank = echelon.rank();
        if best.as_ref().is_none_or(|(best_rank, _)| rank > *best_rank) {
            best = Some((rank, profile));
        }
        for (j, kept) in without.iter_mut().enumerate() {
            *kept = (*kept).max(rank_without(&rows, Some(j)));
        }
    }
    let (rank, rank_profile) = best.expect("at least one point");

    let unknowns: Vec<StructuralUnknown> = setup
        .unknowns
        .iter()
        .enumerate()
        .map(|(j, (id, kind))| StructuralUnknown {
            id: id.clone(),
            kind: *kind,
            status: if without[j] < rank {
                StructuralStatus::LocallyIdentifiable
            } else {
                StructuralStatus::NotLocallyIdentifiable
            },
        })
        .collect();
    let all_locally_identifiable = rank == m;
    let degree_bound = degree_bound(&setup, orders, rank.max(1))?;
    let per_claim = (degree_bound / P as f64)
        .min(1.0)
        .powi(request.points as i32);
    let error_probability_bound = if all_locally_identifiable {
        0.0
    } else {
        ((m + 1) as f64 * per_claim).min(1.0)
    };
    let generic_initial_state = setup
        .initial
        .iter()
        .all(|initial| matches!(initial, Initial::Unknown(_)));
    let mut notes = vec![
        "random effects are held at zero: the typical individual's dynamics".to_string(),
        "local identifiability only: a locally identifiable parameter can still have several \
         isolated values that give the same outputs"
            .to_string(),
    ];
    if !all_locally_identifiable && !generic_initial_state {
        notes.push(format!(
            "the initial state is not generic, so more than {orders} orders could still raise the \
             rank; the rank profile shows where it stopped growing"
        ));
    }
    let endpoints = endpoint_ids(plan, request)?;
    Ok(StructuralIdentifiabilityReport {
        schema_version: STRUCTURAL_IDENTIFIABILITY_REPORT_SCHEMA.into(),
        method: STRUCTURAL_IDENTIFIABILITY_METHOD.into(),
        input: request.input,
        states: setup.compartments.clone(),
        endpoints,
        unknowns,
        orders,
        prime: P,
        points: request.points,
        seed: request.seed,
        redrawn_points: redrawn,
        rank,
        rank_profile,
        all_locally_identifiable,
        degree_bound,
        error_probability_bound,
        generic_initial_state,
        notes,
    })
}

/// `count` uniform draws in `F_p` for one point's attempt: the unknowns, then the input.
fn draw_point(seed: u64, point: usize, attempt: usize, count: usize) -> Vec<u64> {
    let key = mantra_engine::rng::derive_stream_seed(
        seed,
        Some("structural_identifiability"),
        point,
        &attempt.to_string(),
        "point",
    );
    let mut rng = ChaCha8Rng::from_seed(key);
    // Zero is excluded: an unknown drawn at zero sits on the coordinate planes, where a
    // parameter's own column can vanish.
    (0..count).map(|_| rng.random_range(1..P)).collect()
}

/// The Jacobian rows of every output's Taylor coefficients `0..orders`, ordered by order, then
/// output.
fn taylor_rows(
    setup: &Setup<'_>,
    draws: &[u64],
    width: usize,
    orders: usize,
    input: StructuralInput,
) -> std::result::Result<Vec<Vec<u64>>, EvalError> {
    let m = width - 1;
    let point = &draws[..m];
    let input_value = draws[m];
    let dynamics = &setup.dynamics;
    let n = setup.compartments.len();
    // x_0.
    let mut states: Vec<Series> = Vec::with_capacity(n);
    for (i, initial) in setup.initial.iter().enumerate() {
        let mut series = match initial {
            Initial::Zero => Series::zero(orders, width),
            Initial::Expression(expression) => {
                let mut series = Series::zero(orders, width);
                let value = dynamics.eval(expression, point, &BTreeMap::new(), 1)?;
                series
                    .coefficient_mut(0)
                    .copy_from_slice(value.coefficient(0));
                series
            }
            Initial::Unknown(column) => {
                let mut series = Series::zero(orders, width);
                series.slots[0] = point[*column];
                series.slots[1 + column] = 1;
                series
            }
        };
        if input == StructuralInput::Bolus && setup.dose_index == Some(i) {
            series.slots[0] = add(series.slots[0], input_value);
        }
        states.push(series);
    }
    // x_{k+1} = f_k / (k + 1), with f evaluated on x known through order k.
    for k in 0..orders.saturating_sub(1) {
        let len = k + 1;
        let map: BTreeMap<SemanticId, Series> = setup
            .compartments
            .iter()
            .cloned()
            .zip(states.iter().map(|s| s.truncated(len)))
            .collect();
        let scale = inverse((k + 1) as u64);
        for (i, (state, derivative)) in states.iter_mut().zip(&setup.derivatives).enumerate() {
            let f = dynamics.eval(derivative, point, &map, len)?;
            let mut coefficient = f.coefficient(k).to_vec();
            if input == StructuralInput::Infusion && setup.dose_index == Some(i) && k == 0 {
                coefficient[0] = add(coefficient[0], input_value);
            }
            let target = state.coefficient_mut(k + 1);
            for (t, c) in target.iter_mut().zip(&coefficient) {
                *t = mul(*c, scale);
            }
        }
    }
    let map: BTreeMap<SemanticId, Series> =
        setup.compartments.iter().cloned().zip(states).collect();
    let outputs: Vec<Series> = setup
        .outputs
        .iter()
        .map(|output| dynamics.eval(output, point, &map, orders))
        .collect::<std::result::Result<_, _>>()?;
    let mut rows = Vec::with_capacity(orders * outputs.len());
    for k in 0..orders {
        for output in &outputs {
            rows.push(output.coefficient(k)[1..].to_vec());
        }
    }
    Ok(rows)
}

/// The Schwartz-Zippel degree bound of a maximal minor's numerator (section "The error bound" of
/// `docs/structural-identifiability.md`). With `Q` the product of the dynamics' denominators (degree
/// `q`), `e` the largest degree of a derivative times `Q`, and `H / Q_h` an output (degrees `h`,
/// `q_h`), the order-`k` coefficient is `P_k / (Q_h^a Q^b)` with `deg P_k <= h + k (e + q_h + q)`,
/// a Jacobian entry's numerator has degree at most `deg P_k + q_h + q`, and a minor over `r` rows
/// at most their sum; substituting an initial state of degree `d0` multiplies it by `d0`.
fn degree_bound(setup: &Setup<'_>, orders: usize, rank: usize) -> Result<f64> {
    let dynamics = &setup.dynamics;
    let degrees: Vec<Degree> = setup
        .derivatives
        .iter()
        .map(|d| dynamics.degree(d))
        .collect::<Result<_>>()?;
    let q: f64 = degrees.iter().map(|(_, d)| *d as f64).sum();
    let e = degrees
        .iter()
        .map(|(n, d)| *n as f64 + q - *d as f64)
        .fold(q, f64::max);
    let mut h = 0.0_f64;
    let mut q_h = 0.0_f64;
    for output in &setup.outputs {
        let (n, d) = dynamics.degree(output)?;
        h = h.max(n as f64);
        q_h = q_h.max(d as f64);
    }
    let mut d0 = 1.0_f64;
    for initial in &setup.initial {
        if let Initial::Expression(expression) = initial {
            let (n, d) = dynamics.degree(expression)?;
            d0 = d0.max(n as f64).max(d as f64);
        }
    }
    // The `rank` rows of the largest orders.
    let outputs = setup.outputs.len().max(1);
    let mut total = 0.0;
    let mut taken = 0;
    'rows: for k in (0..orders).rev() {
        for _ in 0..outputs {
            if taken == rank {
                break 'rows;
            }
            total += h + k as f64 * (e + q_h + q) + q_h + q;
            taken += 1;
        }
    }
    Ok(d0 * total.max(1.0))
}

fn endpoint_ids(
    plan: &ExecutableModelPlan,
    request: &StructuralIdentifiabilityRequest,
) -> Result<Vec<SemanticId>> {
    let all: Vec<SemanticId> = plan.endpoints.iter().map(|e| e.id.clone()).collect();
    match &request.endpoints {
        None => Ok(all),
        Some(ids) => {
            for id in ids {
                if !all.contains(id) {
                    return Err(MantraError::Validation(format!(
                        "the model has no endpoint `{}`",
                        id.0
                    )));
                }
            }
            Ok(ids.clone())
        }
    }
}

fn setup<'a>(
    plan: &'a ExecutableModelPlan,
    request: &StructuralIdentifiabilityRequest,
) -> Result<Setup<'a>> {
    let refuse = |what: &str| {
        Err(MantraError::Unsupported(format!(
            "structural identifiability does not support {what}"
        )))
    };
    let CompiledComponent::GenericOde(ode) = &plan.kernel else {
        return refuse(
            "a component other than `generic_ode`; write the model's dynamics as a `generic_ode`",
        );
    };
    if plan.reads_time {
        return refuse("a model that reads time: the dynamics must be autonomous");
    }
    if !plan.clocks.is_empty() {
        return refuse("clocks");
    }
    if !plan.model_events.is_empty() {
        return refuse("model-triggered events");
    }
    if plan.population_mixture.is_some() {
        return refuse("a population mixture");
    }
    if !plan.series_backed_covariates.is_empty()
        || !plan.series_backed_categorical_covariates.is_empty()
    {
        return refuse("time-varying covariates");
    }
    let dose_index = match &ode.dosing {
        CompiledGenericOdeDosing::Direct { dose_compartment } => {
            ode.compartments.iter().position(|c| c == dose_compartment)
        }
        CompiledGenericOdeDosing::Transit { .. } => {
            if request.input != StructuralInput::None {
                return refuse("transit absorption dosing");
            }
            None
        }
    };
    if request.input != StructuralInput::None && dose_index.is_none() {
        return refuse("an input into a component with no dose compartment");
    }

    // Observed outputs.
    let endpoints = endpoint_ids(plan, request)?;
    let mut outputs = Vec::new();
    for id in &endpoints {
        let endpoint = plan
            .endpoints
            .iter()
            .find(|e| &e.id == id)
            .expect("checked above");
        if endpoint.time_to_event.is_some() {
            return refuse(&format!("the time-to-event endpoint `{}`", id.0));
        }
        let expression = match (endpoint.output, endpoint.compartment_index) {
            (Some(index), _) => plan.outputs[index].expression.clone(),
            (None, Some(index)) => Expression::State {
                id: ode.compartments[index].clone(),
            },
            (None, None) => {
                return refuse(&format!(
                    "endpoint `{}`, which reads neither a state nor an output",
                    id.0
                ))
            }
        };
        outputs.push(expression);
    }

    // Initial state.
    let mut initial_expressions: BTreeMap<usize, Expression> = BTreeMap::new();
    for value in &plan.initial_state {
        let expression = match &value.source {
            InitialValueSource::Literal { value } => Expression::Constant { value: *value },
            InitialValueSource::Individual { id } => Expression::Individual { id: id.clone() },
        };
        initial_expressions.insert(value.index, expression);
    }

    // The parameters every part of the question reads.
    let mut roots: Vec<&Expression> = ode.derivatives.iter().collect();
    roots.extend(outputs.iter());
    roots.extend(initial_expressions.values());
    let read = reachable_leaves(plan, &roots, "fixed");
    let covariates_read = reachable_leaves(plan, &roots, "covariate");

    let structural: BTreeSet<&SemanticId> = plan
        .fixed_parameter_ids
        .iter()
        .filter(|id| !plan.held_fixed_parameter_ids.contains(*id))
        .collect();
    let parameters: Vec<SemanticId> = match &request.parameters {
        Some(ids) => {
            for id in ids {
                if !plan.fixed_parameter_ids.contains(id) {
                    return Err(MantraError::Validation(format!(
                        "`{}` is not a structural parameter of the model",
                        id.0
                    )));
                }
                if plan.held_fixed_parameter_ids.contains(id) {
                    return Err(MantraError::Validation(format!(
                        "`{}` is held, so it is known",
                        id.0
                    )));
                }
                if !read.contains(id) {
                    return Err(MantraError::Validation(format!(
                        "`{}` is read by neither the dynamics, the initial state nor an observed \
                         output",
                        id.0
                    )));
                }
            }
            ids.clone()
        }
        None => plan
            .fixed_parameter_ids
            .iter()
            .filter(|id| structural.contains(id) && read.contains(*id))
            .cloned()
            .collect(),
    };
    let mut unknowns: Vec<(SemanticId, StructuralUnknownKind)> = parameters
        .iter()
        .map(|id| (id.clone(), StructuralUnknownKind::Parameter))
        .collect();
    let mut initial: Vec<Initial> = (0..ode.compartments.len())
        .map(|i| {
            initial_expressions
                .get(&i)
                .cloned()
                .map_or(Initial::Zero, Initial::Expression)
        })
        .collect();
    for id in &request.unknown_initial_states {
        let Some(index) = ode.compartments.iter().position(|c| c == id) else {
            return Err(MantraError::Validation(format!(
                "`{}` is not a state of the component",
                id.0
            )));
        };
        initial[index] = Initial::Unknown(unknowns.len());
        unknowns.push((id.clone(), StructuralUnknownKind::InitialState));
    }
    if unknowns.is_empty() {
        return Err(MantraError::Validation(
            "structural identifiability needs at least one unknown".into(),
        ));
    }

    // Known values: every other fixed parameter at the package's value, the declared covariates,
    // the omega leaves; random effects at zero.
    let mut known: BTreeMap<SemanticId, ForwardValue> = BTreeMap::new();
    for parameter in &plan.model.parameters {
        if !parameters.contains(&parameter.id) {
            known.insert(
                parameter.id.clone(),
                ForwardValue::constant(parameter.value, 0),
            );
        }
    }
    for id in &covariates_read {
        let Some(value) = request.covariates.get(id) else {
            return Err(MantraError::Validation(format!(
                "the model reads covariate `{}`: declare its known value in `covariates`",
                id.0
            )));
        };
        known.insert(id.clone(), ForwardValue::constant(*value, 0));
    }
    for (id, value) in &plan.omega_leaf_values {
        known.insert(id.clone(), ForwardValue::constant(*value, 0));
    }
    let random: BTreeMap<SemanticId, ForwardValue> = plan
        .eta_ids
        .iter()
        .map(|id| (id.clone(), ForwardValue::constant(0.0, 0)))
        .collect();
    let unknown: BTreeMap<SemanticId, usize> = parameters
        .iter()
        .enumerate()
        .map(|(column, id)| (id.clone(), column))
        .collect();
    let width = 1 + unknowns.len();
    Ok(Setup {
        dynamics: Dynamics {
            plan,
            unknown,
            known,
            random,
            width,
        },
        compartments: ode.compartments.clone(),
        derivatives: ode.derivatives.clone(),
        initial,
        dose_index,
        outputs,
        unknowns,
    })
}

/// The `op` leaves reachable from `roots` through the individual parameters' definitions.
fn reachable_leaves(
    plan: &ExecutableModelPlan,
    roots: &[&Expression],
    op: &str,
) -> BTreeSet<SemanticId> {
    let mut found = BTreeSet::new();
    let mut seen = BTreeSet::new();
    let mut stack: Vec<&Expression> = roots.to_vec();
    while let Some(expression) = stack.pop() {
        found.extend(expression_leaf_ids(expression, op));
        for id in expression_leaf_ids(expression, "individual") {
            if seen.insert(id.clone()) {
                if let Some(definition) = plan.individual_parameter_definitions.get(&id) {
                    stack.push(definition);
                }
            }
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_field_embeds_dyadic_rationals_exactly() {
        assert_eq!(embed(1.0).unwrap(), 1);
        assert_eq!(embed(-3.0).unwrap(), P - 3);
        // 0.5 * 2 = 1.
        assert_eq!(mul(embed(0.5).unwrap(), 2), 1);
        // 0.75 * 4 = 3.
        assert_eq!(mul(embed(0.75).unwrap(), 4), 3);
        // 1e-300 * 2^997 ... a subnormal-free tiny value times its inverse is one.
        let tiny = embed(1e-300).unwrap();
        assert_eq!(mul(tiny, inverse(tiny)), 1);
        assert!(embed(f64::NAN).is_err());
        // The smallest subnormal is 2^-1074, and 2^1074 = 2^(1074 mod 61) = 2^37 in F_p.
        assert_eq!(mul(embed(f64::from_bits(1)).unwrap(), power(2, 37)), 1);
        assert_eq!(embed(0.0).unwrap(), 0);
    }

    #[test]
    fn series_division_inverts_multiplication() {
        let width = 2;
        let len = 6;
        let mut a = Series::zero(len, width);
        let mut b = Series::zero(len, width);
        for k in 0..len {
            a.coefficient_mut(k).copy_from_slice(&[(k as u64) + 3, 1]);
            b.coefficient_mut(k)
                .copy_from_slice(&[2 * (k as u64) + 5, k as u64]);
        }
        let q = a.div(&b).unwrap();
        let back = q.mul(&b);
        assert_eq!(back.slots, a.slots);
        let mut zero_start = b.clone();
        zero_start.slots[0] = 0;
        assert!(a.div(&zero_start).is_err());
        assert_eq!(b.powi(3).unwrap().slots, b.mul(&b).mul(&b).slots);
        assert_eq!(
            b.powi(-2).unwrap().mul(&b.mul(&b)).slots,
            Series::constant(1, len, width).slots
        );
    }
}

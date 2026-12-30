//! The full random-effects model (FREM, issue #212): subject baseline covariates modelled jointly
//! with the response random effects.
//!
//! A FREM package lists one Gaussian coordinate per covariate as a trailing row of its single
//! subject-level random-effect block, so the block is the joint covariance `Omega` over
//! `(eta, z)`, response effects first, and its `frem` section says which covariate each trailing
//! row is, through which fixed transform (`z = c - reference` or `z = ln(c / reference)`, `c` in
//! the declared unit), and which `covariate_mean` parameter is that coordinate's mean.
//!
//! Compilation splits the block. With the joint factor `L = [[Lee, 0], [Lze, Lzz]]`, the plan's
//! Omega is the response block `Omega_RR = Lee Lee'` (its factor `Lee` exactly, no arithmetic),
//! which is the response effects' true marginal, so every consumer of the plan's Omega reads
//! what it always read. The covariate rows `[Lze Lzz]` and the means become a
//! [`CompiledFremBlock`]: given the response effects `eta = Lee w`, a subject's covariate
//! coordinates are `z | w ~ N(mu + Lze w, Lzz Lzz')`, and the engine scores the observed ones as
//! a Gaussian term in `w`. Pointwise in `eta`, `p(z_O | eta) p(eta)` is
//! `phi(z_O; mu_O, Omega_OO) phi(eta; m_i, V_i)`, the conditional prior of the FREM literature, so
//! the Laplace value is the joint observed-data likelihood exactly where the response model is
//! linear in eta.
//!
//! The plan's `model` keeps the joint block (in factor form once a chart has moved it), so a
//! written fit is the FREM package it came from; every setter that writes the response block
//! replaces `Lee` inside the joint factor and keeps the covariate rows.

use std::collections::BTreeSet;

use mantra_types::{math, MantraError, Result, SemanticId, Unit};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{
    cholesky, covariance_from_lower, CovarianceStructure, ExecutableModelPlan, ParameterDomain,
    ParameterRole, RandomEffectBlock, ScientificModel,
};

/// A model's FREM declaration: the covariates its subject block models jointly with the
/// response random effects, in the order of the block's trailing rows.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FremDeclaration {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub covariates: Vec<FremCovariate>,
    /// Covariate processes measured with error over time (issue #212, Stage 2;
    /// [`crate::frem_trajectory`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub trajectories: Vec<crate::frem_trajectory::FremTrajectory>,
    /// Categorical covariates under the general location model (issue #302;
    /// [`crate::frem_categorical`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub categorical: Vec<crate::frem_categorical::FremCategorical>,
    /// Declared interactions of the categorical covariates' mean shifts.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub interactions: Vec<crate::frem_categorical::FremInteraction>,
    /// The categorical covariates' cell table: one relative logit per non-reference cell.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cells: Option<crate::frem_categorical::FremCells>,
}

impl FremDeclaration {
    /// Whether the section models baseline covariates (continuous or categorical), whose density
    /// the joint objective scores, as opposed to trajectories alone.
    pub fn models_baseline_covariates(&self) -> bool {
        !self.covariates.is_empty() || !self.categorical.is_empty()
    }
}

/// One modelled covariate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FremCovariate {
    /// The subject block's row that is this covariate's Gaussian coordinate.
    pub effect: SemanticId,
    /// The time-invariant declared covariate it models (the event document's id).
    pub covariate: SemanticId,
    pub transform: FremTransform,
    /// The unit `c` is read in, and `reference` given in. A value recorded in another unit of
    /// the same dimension is converted, and its density is in the recorded unit.
    pub unit: Unit,
    /// The `covariate_mean` parameter that is the coordinate's mean: in `unit` for an identity
    /// transform, dimensionless for a log transform.
    pub mean: SemanticId,
}

/// The fixed map from a covariate value to its Gaussian coordinate. Never fitted.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum FremTransform {
    /// `z = c - reference`.
    Identity { reference: f64 },
    /// `z = ln(c / reference)`; requires `c > 0`.
    Log { reference: f64 },
}

impl FremTransform {
    pub fn reference(self) -> f64 {
        match self {
            Self::Identity { reference } | Self::Log { reference } => reference,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Identity { .. } => "identity",
            Self::Log { .. } => "log",
        }
    }

    /// `z` at a value `c` in the declared unit.
    pub fn coordinate(self, value: f64) -> Result<f64> {
        match self {
            Self::Identity { reference } => Ok(value - reference),
            Self::Log { reference } => {
                if !(value > 0.0 && value.is_finite()) {
                    return Err(MantraError::Validation(format!(
                        "a log-transformed FREM covariate needs a positive value, not {value}"
                    )));
                }
                Ok(math::ln(value / reference))
            }
        }
    }

    /// `c` at a coordinate `z`.
    pub fn value(self, coordinate: f64) -> f64 {
        match self {
            Self::Identity { reference } => coordinate + reference,
            Self::Log { reference } => reference * math::exp(coordinate),
        }
    }

    /// `ln |dz/dc|` at `c`, in the declared unit.
    pub fn log_jacobian(self, value: f64) -> f64 {
        match self {
            Self::Identity { .. } => 0.0,
            Self::Log { .. } => -math::ln(value),
        }
    }
}

/// One compiled covariate of a FREM block.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledFremCovariate {
    pub covariate: SemanticId,
    pub effect: SemanticId,
    pub transform: FremTransform,
    pub unit: Unit,
    pub mean: SemanticId,
    /// The scale of the unit the event document records the covariate in, in `unit`
    /// (`c_declared = scale * c_recorded`): `None` until the plan is checked against a
    /// population's declarations, which a subject cannot be bound before.
    pub recorded_scale: Option<f64>,
    /// An ordinal covariate's latent threshold model (issue #302): this row is the latent
    /// coordinate, observed only as the interval of its level. `None` for a continuous one.
    pub ordinal: Option<CompiledOrdinal>,
}

/// An ordinal covariate under the latent threshold model (issue #302;
/// [`crate::frem_ordinal`]): its levels in their order, its reference level, and its thresholds.
/// Its row's mean is zero and its joint factor diagonal one, neither a chart coordinate.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledOrdinal {
    pub levels: Vec<String>,
    pub reference: usize,
    pub thresholds: Vec<SemanticId>,
    /// `tau_1 < ... < tau_{K-1}`.
    pub values: Vec<f64>,
}

impl CompiledOrdinal {
    /// The interval of level `level`, a bound `None` where infinite.
    pub fn bounds(&self, level: usize) -> (Option<f64>, Option<f64>) {
        (
            level.checked_sub(1).map(|i| self.values[i]),
            self.values.get(level).copied(),
        )
    }
}

/// The covariate rows of a FREM plan's joint factor, and the covariate means (see the module
/// documentation). Indices `0..q` are the response effects (the plan's `eta_ids`), `q..q+K` the
/// covariate coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledFremBlock {
    pub covariates: Vec<CompiledFremCovariate>,
    /// `q`, the number of response effects.
    pub response_dimension: usize,
    /// `mu`, one per covariate.
    pub means: Vec<f64>,
    /// Row `k` of the joint factor at covariate `k`, of length `q + K`: `[Lze_k, Lzz_k]`, zero
    /// past its diagonal.
    pub rows: Vec<Vec<f64>>,
    /// The joint positions `(i, j)` (`i >= q`, `j <= i`) of the factor entries the chart moves,
    /// row by row: every lower-triangular entry of a covariate row except the structural zeros a
    /// `block_diagonal` structure puts between groups.
    pub factor_entries: Vec<(usize, usize)>,
    /// The covariates whose mean is held (a held-parameter request): not chart coordinates.
    pub held_means: BTreeSet<usize>,
    /// The categorical covariates' cell table (issue #302), when the section declares any.
    pub categories: Option<crate::frem_categorical::CompiledFremCategories>,
    /// The ordinal covariates (by covariate index) whose thresholds a held-parameter request
    /// holds: not chart coordinates.
    pub held_thresholds: BTreeSet<usize>,
}

impl CompiledFremBlock {
    pub fn dimension(&self) -> usize {
        self.covariates.len()
    }

    /// `Lze`, `K x q`.
    pub fn cross_factor(&self) -> Vec<Vec<f64>> {
        let q = self.response_dimension;
        self.rows.iter().map(|row| row[..q].to_vec()).collect()
    }

    /// `Lzz`, `K x K` lower triangular.
    pub fn covariate_factor(&self) -> Vec<Vec<f64>> {
        let q = self.response_dimension;
        self.rows.iter().map(|row| row[q..].to_vec()).collect()
    }

    /// The covariate means that are chart coordinates, in covariate order: an ordinal
    /// covariate's latent mean is zero, never a coordinate.
    pub fn free_means(&self) -> Vec<usize> {
        (0..self.dimension())
            .filter(|k| !self.held_means.contains(k) && self.covariates[*k].ordinal.is_none())
            .collect()
    }

    /// The ordinal covariates whose thresholds are chart coordinates (issue #302).
    pub fn free_thresholds(&self) -> Vec<usize> {
        (0..self.dimension())
            .filter(|k| self.covariates[*k].ordinal.is_some() && !self.held_thresholds.contains(k))
            .collect()
    }

    /// The number of threshold chart coordinates: `K - 1` per free ordinal covariate.
    fn threshold_coordinates(&self) -> usize {
        self.free_thresholds()
            .iter()
            .map(|&k| {
                self.covariates[k]
                    .ordinal
                    .as_ref()
                    .expect("ordinal")
                    .values
                    .len()
            })
            .sum()
    }

    /// Whether row `k` is an ordinal covariate's latent coordinate.
    pub fn is_ordinal(&self, k: usize) -> bool {
        self.covariates[k].ordinal.is_some()
    }

    /// The covariate-coordinate shifts of categorical levels that are chart coordinates (issue
    /// #302), as indices into the cell table's shifts.
    pub fn free_shifts(&self) -> Vec<usize> {
        self.categories
            .as_ref()
            .map_or_else(Vec::new, |categories| categories.free_coordinate_shifts())
    }

    /// The number of chart coordinates: the free means, the free coordinate shifts, then the
    /// factor entries.
    pub fn coordinate_dimension(&self) -> usize {
        self.free_means().len()
            + self.free_shifts().len()
            + self.threshold_coordinates()
            + self.factor_entries.len()
    }

    /// The chart point: each free mean as it is, each free coordinate shift as it is, then each
    /// factor entry, its log on the diagonal (the joint log-Cholesky chart's own coordinates).
    pub fn coordinates(&self) -> Vec<f64> {
        let q = self.response_dimension;
        let mut coordinates: Vec<f64> = self.free_means().iter().map(|&k| self.means[k]).collect();
        if let Some(categories) = &self.categories {
            coordinates.extend(
                self.free_shifts()
                    .iter()
                    .map(|&index| categories.shifts[index].value),
            );
        }
        // Each free ordinal covariate's thresholds: the first, then the log of each gap.
        for k in self.free_thresholds() {
            let values = &self.covariates[k].ordinal.as_ref().expect("ordinal").values;
            coordinates.push(values[0]);
            coordinates.extend(values.windows(2).map(|w| math::ln(w[1] - w[0])));
        }
        for &(i, j) in &self.factor_entries {
            let value = self.rows[i - q][j];
            coordinates.push(if i == j { math::ln(value) } else { value });
        }
        coordinates
    }

    /// Names of the chart coordinates: `frem_mean_<covariate>`, then
    /// `frem_log_cholesky_<i>_<j>` in joint indices.
    pub fn coordinate_labels(&self) -> Vec<String> {
        let mut labels: Vec<String> = self
            .free_means()
            .iter()
            .map(|&k| format!("frem_mean_{}", self.covariates[k].covariate.0))
            .collect();
        if let Some(categories) = &self.categories {
            labels.extend(
                self.free_shifts()
                    .iter()
                    .map(|&index| format!("frem_shift_{}", categories.shifts[index].parameter.0)),
            );
        }
        for k in self.free_thresholds() {
            let covariate = &self.covariates[k].covariate.0;
            let count = self.covariates[k]
                .ordinal
                .as_ref()
                .expect("ordinal")
                .values
                .len();
            labels.push(format!("frem_threshold_{covariate}_1"));
            labels.extend((2..=count).map(|t| format!("frem_threshold_log_gap_{covariate}_{t}")));
        }
        labels.extend(
            self.factor_entries
                .iter()
                .map(|(i, j)| format!("frem_log_cholesky_{i}_{j}")),
        );
        labels
    }

    /// This block at a chart point.
    pub fn at_coordinates(&self, coordinates: &[f64]) -> Result<Self> {
        if coordinates.len() != self.coordinate_dimension() {
            return Err(MantraError::Validation(format!(
                "FREM coordinate dimension mismatch: {} given, {} expected",
                coordinates.len(),
                self.coordinate_dimension()
            )));
        }
        let q = self.response_dimension;
        let mut block = self.clone();
        let free = self.free_means();
        for (&k, value) in free.iter().zip(coordinates) {
            block.means[k] = *value;
        }
        let shifts = self.free_shifts();
        if let Some(categories) = block.categories.as_mut() {
            for (&index, value) in shifts.iter().zip(&coordinates[free.len()..]) {
                categories.shifts[index].value = *value;
            }
        }
        let mut offset = free.len() + shifts.len();
        for k in self.free_thresholds() {
            let ordinal = block.covariates[k].ordinal.as_mut().expect("ordinal");
            let count = ordinal.values.len();
            ordinal.values[0] = coordinates[offset];
            for t in 1..count {
                ordinal.values[t] = ordinal.values[t - 1] + math::exp(coordinates[offset + t]);
            }
            offset += count;
        }
        for (&(i, j), value) in self.factor_entries.iter().zip(&coordinates[offset..]) {
            block.rows[i - q][j] = if i == j { math::exp(*value) } else { *value };
        }
        Ok(block)
    }
}

/// The joint factor a FREM block's covariance declares: its `covariance_cholesky`, or the factor
/// of its `covariance` (whose product the declared factor is, once
/// `with_declared_factor_covariances` has run).
pub(crate) fn joint_factor(block: &RandomEffectBlock) -> Result<Vec<Vec<f64>>> {
    let n = block.effects.len();
    let declared = block
        .covariance_cholesky
        .as_ref()
        .unwrap_or(&block.covariance);
    if declared.len() != n || declared.iter().any(|row| row.len() != n) {
        return Err(invalid(format!(
            "FREM block {} has {n} effects, so its covariance must be a {n}x{n} matrix",
            block.id.0
        )));
    }
    match &block.covariance_cholesky {
        Some(lower) => Ok(lower.clone()),
        None => cholesky(&block.covariance).map_err(|_| {
            MantraError::Validation(format!(
                "FREM block {}'s joint covariance over the response effects and the covariate \
                 coordinates is not numerically positive definite; a constant or duplicated \
                 covariate has no Gaussian coordinate, and the block is never repaired by a \
                 ridge",
                block.id.0
            ))
        }),
    }
}

/// The group of each effect of `block` under its `block_diagonal` structure; one group when it
/// has none.
pub(crate) fn effect_groups(block: &RandomEffectBlock) -> Vec<usize> {
    match &block.structure {
        None => vec![0; block.effects.len()],
        Some(CovarianceStructure::BlockDiagonal { blocks }) => block
            .effects
            .iter()
            .map(|effect| {
                blocks
                    .iter()
                    .position(|group| group.contains(effect))
                    .unwrap_or(usize::MAX)
            })
            .collect(),
    }
}

fn unsupported(message: String) -> MantraError {
    MantraError::Unsupported(message)
}

fn invalid(message: String) -> MantraError {
    MantraError::Validation(message)
}

/// Every `op` object in a JSON tree, with the name of the field the reference is under.
pub(crate) fn collect_reads<'a>(
    value: &'a serde_json::Value,
    out: &mut Vec<(&'a str, &'a str, &'a str)>,
) {
    match value {
        serde_json::Value::Object(object) => {
            if let Some(op) = object.get("op").and_then(serde_json::Value::as_str) {
                for field in ["id", "covariate", "row", "col", "effect"] {
                    if let Some(id) = object.get(field).and_then(serde_json::Value::as_str) {
                        out.push((op, field, id));
                    }
                }
            }
            for child in object.values() {
                collect_reads(child, out);
            }
        }
        serde_json::Value::Array(items) => {
            for item in items {
                collect_reads(item, out);
            }
        }
        _ => {}
    }
}

impl ScientificModel {
    /// The FREM split (see the module documentation): the model with its subject block reduced
    /// to the response effects and its `frem` section removed, and the compiled covariate
    /// block. A model with no `frem` section is returned as it is, after checking that it
    /// declares no `covariate_mean` parameter.
    /// A FREM section models subject-level variability only. Checked where the section desugars
    /// and, first, in `validate`, whose occasion pass would otherwise merge an occasion block into
    /// the subject block and refuse the model for a misplaced covariate row instead.
    pub(crate) fn refuse_frem_beyond_subject_level(&self) -> Result<()> {
        if self.frem.is_some()
            && self
                .random_effects
                .iter()
                .any(|block| !block.level.is_subject())
        {
            return Err(unsupported(
                "FREM models only subject-level variability (issue #212): occasion, period and \
                 group blocks are out of scope"
                    .into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn desugar_frem(
        &self,
    ) -> Result<(std::borrow::Cow<'_, Self>, Option<CompiledFremBlock>)> {
        let Some(frem) = &self.frem else {
            if let Some(parameter) = self
                .parameters
                .iter()
                .find(|p| p.role == ParameterRole::CovariateMean)
            {
                return Err(invalid(format!(
                    "parameter {} has role 'covariate_mean' but the model declares no `frem` \
                     section naming it",
                    parameter.id.0
                )));
            }
            return Ok((std::borrow::Cow::Borrowed(self), None));
        };
        // Ordinal covariates under the threshold model (issue #302) are latent rows after the
        // continuous ones.
        let continuous = frem.covariates.len();
        let ordinals: Vec<(
            &crate::frem_categorical::FremCategorical,
            &SemanticId,
            &[SemanticId],
        )> = frem
            .categorical
            .iter()
            .filter_map(|c| match &c.model {
                crate::frem_categorical::FremCategoricalModel::Threshold { effect, thresholds } => {
                    Some((c, effect, thresholds.as_slice()))
                }
                crate::frem_categorical::FremCategoricalModel::GeneralLocation { .. } => None,
            })
            .collect();
        let k = continuous + ordinals.len();
        if !frem.models_baseline_covariates() && frem.trajectories.is_empty() {
            return Err(invalid(
                "a `frem` section must name at least one covariate or trajectory".into(),
            ));
        }
        if self.population_mixture.is_some() || self.gauss_hermite_cohort.is_some() {
            return Err(unsupported(
                "FREM with a population mixture is not supported (issue #212): the covariate \
                 distribution would have to be declared per class"
                    .into(),
            ));
        }
        if !self.iov_lumped.is_empty() {
            return Err(unsupported(
                "FREM with lumped-eta IOV is not supported (issue #212: occasion-level FREM is \
                 out of scope)"
                    .into(),
            ));
        }
        self.refuse_frem_beyond_subject_level()?;
        if !frem.models_baseline_covariates() {
            // Trajectories only: the subject block is the response block as it stands, and the
            // trajectories compile against the plan (`crate::frem_trajectory`).
            let mut model = self.clone();
            model.frem = None;
            return Ok((std::borrow::Cow::Owned(model), None));
        }
        let subject: Vec<&RandomEffectBlock> = self
            .random_effects
            .iter()
            .filter(|block| block.level.is_subject())
            .collect();
        let [block] = subject[..] else {
            return Err(unsupported(
                "a FREM model needs exactly one subject-level random-effect block".into(),
            ));
        };
        let n = block.effects.len();
        if n <= k {
            return Err(invalid(format!(
                "FREM block {} has {n} effects and {k} covariate coordinates: it needs at least \
                 one response effect before them",
                block.id.0
            )));
        }
        let q = n - k;
        for (index, covariate) in frem.covariates.iter().enumerate() {
            if block.effects[q + index] != covariate.effect {
                return Err(invalid(format!(
                    "FREM covariate {} names effect {}, but the block's trailing rows must be \
                     the covariate coordinates in the `frem` section's order: position {} of \
                     block {} is {}",
                    covariate.covariate.0,
                    covariate.effect.0,
                    q + index,
                    block.id.0,
                    block.effects[q + index].0
                )));
            }
        }
        for (index, (declaration, effect, _)) in ordinals.iter().enumerate() {
            let position = q + continuous + index;
            if block.effects[position] != **effect {
                return Err(invalid(format!(
                    "ordinal FREM covariate {} names latent coordinate {}, but the block's rows \
                     after the continuous covariates' must be the ordinal covariates' latent \
                     coordinates in the `categorical` list's order: position {position} of block \
                     {} is {}",
                    declaration.covariate.0, effect.0, block.id.0, block.effects[position].0
                )));
            }
        }
        if !block.same.is_empty() {
            return Err(unsupported(format!(
                "FREM block {} declares `same` replication; FREM's covariate rows read the \
                 response effects' own factor columns, which a replica does not have",
                block.id.0
            )));
        }
        let covariate_ids: BTreeSet<&SemanticId> = frem
            .covariates
            .iter()
            .map(|c| &c.covariate)
            .chain(frem.categorical.iter().map(|c| &c.covariate))
            .collect();
        let effect_ids: BTreeSet<&SemanticId> = frem
            .covariates
            .iter()
            .map(|c| &c.effect)
            .chain(ordinals.iter().map(|(_, effect, _)| *effect))
            .collect();
        if covariate_ids.len() != continuous + frem.categorical.len() {
            return Err(invalid(
                "a `frem` section names a covariate more than once".into(),
            ));
        }
        let mut means = Vec::with_capacity(k);
        let mut mean_ids = BTreeSet::new();
        for covariate in &frem.covariates {
            if !mean_ids.insert(&covariate.mean) {
                return Err(invalid(format!(
                    "FREM mean parameter {} is named by more than one covariate",
                    covariate.mean.0
                )));
            }
            let reference = covariate.transform.reference();
            if !reference.is_finite()
                || (matches!(covariate.transform, FremTransform::Log { .. }) && reference <= 0.0)
            {
                return Err(invalid(format!(
                    "FREM covariate {}'s reference {reference} must be finite, and positive \
                     under a log transform",
                    covariate.covariate.0
                )));
            }
            let parameter = self
                .parameters
                .iter()
                .find(|p| p.id == covariate.mean)
                .ok_or_else(|| {
                    invalid(format!(
                        "FREM covariate {} names mean parameter {}, which is not declared",
                        covariate.covariate.0, covariate.mean.0
                    ))
                })?;
            if parameter.role != ParameterRole::CovariateMean
                || parameter.domain != ParameterDomain::Real
            {
                return Err(invalid(format!(
                    "FREM mean parameter {} must have role 'covariate_mean' and domain 'real'",
                    parameter.id.0
                )));
            }
            let expected = match covariate.transform {
                FremTransform::Identity { .. } => covariate.unit.clone(),
                FremTransform::Log { .. } => Unit { symbol: "1".into() },
            };
            let (have, want) = (parameter.unit.signature(), expected.signature());
            let agree = match (&have, &want) {
                (Ok(have), Ok(want)) => have.agrees(want, 1e-12),
                _ => false,
            };
            if !agree {
                return Err(invalid(format!(
                    "FREM mean parameter {} is in {}, but a mean of a{} {} coordinate is in {}",
                    parameter.id.0,
                    parameter.unit.symbol,
                    if covariate.transform.name() == "identity" {
                        "n"
                    } else {
                        ""
                    },
                    covariate.transform.name(),
                    expected.symbol
                )));
            }
            covariate.unit.signature().map_err(|error| {
                invalid(format!(
                    "FREM covariate {}'s unit {}: {error}",
                    covariate.covariate.0, covariate.unit.symbol
                ))
            })?;
            means.push(parameter.value);
        }
        if let Some(parameter) = self
            .parameters
            .iter()
            .find(|p| p.role == ParameterRole::CovariateMean && !mean_ids.contains(&p.id))
        {
            return Err(invalid(format!(
                "parameter {} has role 'covariate_mean' but no FREM covariate names it",
                parameter.id.0
            )));
        }
        self.refuse_reads_of_frem_rows(&covariate_ids, &effect_ids)?;
        // An ordinal covariate's latent mean is zero (issue #302).
        means.extend(std::iter::repeat_n(0.0, ordinals.len()));
        let ordinal_models = crate::frem_ordinal::compile_ordinals(self, &ordinals)?;

        let groups = effect_groups(block);
        let names: Vec<&SemanticId> = frem
            .covariates
            .iter()
            .map(|c| &c.covariate)
            .chain(ordinals.iter().map(|(c, _, _)| &c.covariate))
            .collect();
        for (index, name) in names.iter().enumerate() {
            let group = groups[q + index];
            if !(0..q).any(|j| groups[j] == group) {
                return Err(invalid(format!(
                    "FREM covariate {} is in a covariance group with no response effect: it \
                     would carry no information about the response, so it is not modelled; put \
                     it in its target effects' group",
                    name.0
                )));
            }
        }
        let joint = joint_factor(block)?;
        for (index, covariate) in frem.covariates.iter().enumerate() {
            if joint[q + index][q + index].is_nan() || joint[q + index][q + index] <= 0.0 {
                return Err(invalid(format!(
                    "FREM covariate {}'s coordinate has no variance of its own in block {}: a \
                     constant or exactly duplicated covariate is refused, never repaired",
                    covariate.covariate.0, block.id.0
                )));
            }
        }
        for (index, (declaration, _, _)) in ordinals.iter().enumerate() {
            let i = q + continuous + index;
            if (joint[i][i] - 1.0).abs() > 1e-12 {
                return Err(invalid(format!(
                    "ordinal FREM covariate {}'s latent coordinate has joint factor diagonal {} \
                     in block {}; the threshold model fixes it at one (its scale is what makes \
                     the thresholds identified), so declare the block by its \
                     `covariance_cholesky` with that entry one",
                    declaration.covariate.0, joint[i][i], block.id.0
                )));
            }
        }
        for (i, row) in joint.iter().enumerate().take(q) {
            if row[i].is_nan() || row[i] <= 0.0 {
                return Err(unsupported(format!(
                    "FREM block {} declares response effect {} with zero variance; a FREM block \
                     must be positive definite",
                    block.id.0, block.effects[i].0
                )));
            }
        }
        let mut factor_entries = Vec::new();
        for i in q..n {
            for j in 0..=i {
                // A latent row's diagonal is fixed at one (issue #302).
                if groups[i] == groups[j] && !(i == j && i >= q + continuous) {
                    factor_entries.push((i, j));
                }
            }
        }
        let general_location: Vec<crate::frem_categorical::FremCategorical> = frem
            .categorical
            .iter()
            .filter(|c| {
                matches!(
                    c.model,
                    crate::frem_categorical::FremCategoricalModel::GeneralLocation { .. }
                )
            })
            .cloned()
            .collect();
        let categories = crate::frem_categorical::compile_categories(
            self,
            &general_location,
            &frem.interactions,
            frem.cells.as_ref(),
            &crate::frem_categorical::BlockContext {
                response_effects: &block.effects[..q],
                coordinates: frem
                    .covariates
                    .iter()
                    .map(|c| {
                        (
                            &c.effect,
                            match c.transform {
                                FremTransform::Identity { .. } => c.unit.clone(),
                                FremTransform::Log { .. } => Unit { symbol: "1".into() },
                            },
                        )
                    })
                    .chain(
                        ordinals
                            .iter()
                            .map(|(_, effect, _)| (*effect, Unit { symbol: "1".into() })),
                    )
                    .collect(),
                continuous_covariates: frem.covariates.iter().map(|c| &c.covariate).collect(),
            },
        )?;
        if categories.is_some() || !ordinals.is_empty() {
            self.refuse_reads_of_categorical_parameters()?;
            if self
                .residual_effects
                .iter()
                .any(|binding| block.effects[..q].contains(&binding.effect))
            {
                return Err(unsupported(
                    "a FREM model with categorical covariates shifts its response effects' \
                     means by category, and a residual-effect binding reads an effect by \
                     position, where no shift reaches it (issue #302)"
                        .into(),
                ));
            }
        }
        let compiled = CompiledFremBlock {
            covariates: frem
                .covariates
                .iter()
                .map(|c| CompiledFremCovariate {
                    covariate: c.covariate.clone(),
                    effect: c.effect.clone(),
                    transform: c.transform,
                    unit: c.unit.clone(),
                    mean: c.mean.clone(),
                    recorded_scale: None,
                    ordinal: None,
                })
                .chain(ordinals.iter().zip(ordinal_models).map(
                    |((declaration, effect, _), ordinal)| CompiledFremCovariate {
                        covariate: declaration.covariate.clone(),
                        effect: (*effect).clone(),
                        transform: FremTransform::Identity { reference: 0.0 },
                        unit: Unit { symbol: "1".into() },
                        mean: SemanticId(format!("__frem_latent_mean::{}", effect.0)),
                        recorded_scale: Some(1.0),
                        ordinal: Some(ordinal),
                    },
                ))
                .collect(),
            response_dimension: q,
            means,
            rows: joint[q..].to_vec(),
            factor_entries,
            held_means: BTreeSet::new(),
            categories,
            held_thresholds: BTreeSet::new(),
        };

        let mut model = self.clone();
        model.frem = None;
        if let Some(categories) = &compiled.categories {
            model.population_mixture = Some(categories.mixture(self)?);
        }
        let reduced = model
            .random_effects
            .iter_mut()
            .find(|block| block.level.is_subject())
            .expect("checked above");
        reduced.effects.truncate(q);
        reduced.covariance = reduced
            .covariance
            .iter()
            .take(q)
            .map(|row| row[..q].to_vec())
            .collect();
        if reduced.covariance_cholesky.is_some() {
            reduced.covariance_cholesky =
                Some(joint.iter().take(q).map(|row| row[..q].to_vec()).collect());
        }
        if let Some(CovarianceStructure::BlockDiagonal { blocks }) = &mut reduced.structure {
            for group in blocks.iter_mut() {
                group.retain(|effect| !effect_ids.contains(effect));
            }
            blocks.retain(|group| !group.is_empty());
        }
        Ok((std::borrow::Cow::Owned(model), Some(compiled)))
    }

    /// A categorical FREM section's shift and logit parameters are read by the section alone: an
    /// expression that reads one would count it twice (issue #302).
    fn refuse_reads_of_categorical_parameters(&self) -> Result<()> {
        let mut model = self.clone();
        model.frem = None;
        let value = serde_json::to_value(&model)
            .map_err(|error| MantraError::Serialization(error.to_string()))?;
        let mut reads = Vec::new();
        collect_reads(&value, &mut reads);
        for (op, field, id) in reads {
            if (op, field) != ("fixed", "id") {
                continue;
            }
            if let Some(parameter) = self.parameters.iter().find(|p| {
                p.id.0 == id
                    && matches!(
                        p.role,
                        ParameterRole::CovariateLevelShift
                            | ParameterRole::CovariateCellLogit
                            | ParameterRole::CovariateThreshold
                    )
            }) {
                return Err(unsupported(format!(
                    "the model reads parameter {} (a `fixed` expression), but it is a \
                     categorical FREM covariate's shift or cell logit, which the `frem` section \
                     alone applies (issue #302)",
                    parameter.id.0
                )));
            }
        }
        Ok(())
    }

    /// A FREM covariate reaches the response only through the joint block: a direct read of
    /// the covariate, or of its coordinate, anywhere in the model is refused (issue #212).
    fn refuse_reads_of_frem_rows(
        &self,
        covariates: &BTreeSet<&SemanticId>,
        effects: &BTreeSet<&SemanticId>,
    ) -> Result<()> {
        let mut model = self.clone();
        model.frem = None;
        model.random_effects.clear();
        let value = serde_json::to_value(&model)
            .map_err(|error| MantraError::Serialization(error.to_string()))?;
        let mut reads = Vec::new();
        collect_reads(&value, &mut reads);
        let named = |set: &BTreeSet<&SemanticId>, id: &str| set.iter().any(|s| s.0 == id);
        for (op, field, id) in reads {
            let covariate_read = matches!(
                (op, field),
                ("covariate", "id")
                    | ("has_covariate_occurred", "id")
                    | ("categorical_covariate_equals", "id")
                    | ("categorical_select", "covariate")
                    | ("categorical_condition", "covariate")
            );
            if covariate_read && named(covariates, id) {
                return Err(unsupported(format!(
                    "the model reads FREM covariate {id} directly (a `{op}` expression), but a \
                     FREM covariate acts on the response only through the joint covariance \
                     block (issue #212): remove the direct effect, or leave {id} out of the \
                     `frem` section and keep it as a conventional covariate"
                )));
            }
            let effect_read = matches!(
                (op, field),
                ("random_effect", "id") | ("omega", "row") | ("omega", "col")
            );
            if effect_read && named(effects, id) {
                return Err(unsupported(format!(
                    "the model reads FREM covariate coordinate {id} (a `{op}` expression); a \
                     covariate coordinate is not a random effect of the response model"
                )));
            }
        }
        let refuse_effect = |id: &SemanticId, what: &str| -> Result<()> {
            if effects.contains(id) {
                return Err(unsupported(format!(
                    "{what} names FREM covariate coordinate {}; a covariate coordinate is not a \
                     random effect of the response model",
                    id.0
                )));
            }
            Ok(())
        };
        for declaration in &self.bounded_variability {
            for effect in &declaration.effects {
                refuse_effect(effect, &format!("bounded_variability {}", declaration.id.0))?;
            }
        }
        for declaration in &self.random_effect_transforms {
            refuse_effect(
                &declaration.effect,
                &format!("random-effect transform {}", declaration.id.0),
            )?;
        }
        for binding in &self.residual_effects {
            refuse_effect(
                &binding.effect,
                &format!("residual effect binding {}", binding.id.0),
            )?;
        }
        for declaration in &self.covariates {
            if covariates.contains(&declaration.id) {
                return Err(unsupported(format!(
                    "FREM covariate {} also declares a series imputation; a FREM covariate is a \
                     time-invariant baseline value",
                    declaration.id.0
                )));
            }
        }
        if let Some(interface) = &self.interface {
            for port in &interface.inputs {
                if covariates.contains(&port.covariate) {
                    return Err(unsupported(format!(
                        "input port {} feeds FREM covariate {}; a FREM covariate is data the \
                         model scores, never an input another model drives",
                        port.id.0, port.covariate.0
                    )));
                }
            }
        }
        Ok(())
    }
}

impl ExecutableModelPlan {
    /// The FREM covariate block, on a FREM plan.
    pub fn frem(&self) -> Option<&CompiledFremBlock> {
        self.frem.as_ref()
    }

    /// The FREM block's chart coordinates (empty for a plan without one).
    pub fn frem_coordinates(&self) -> Vec<f64> {
        self.frem()
            .map_or_else(Vec::new, CompiledFremBlock::coordinates)
    }

    pub fn frem_coordinate_dimension(&self) -> usize {
        self.frem()
            .map_or(0, CompiledFremBlock::coordinate_dimension)
    }

    pub fn frem_coordinate_labels(&self) -> Vec<String> {
        self.frem()
            .map_or_else(Vec::new, CompiledFremBlock::coordinate_labels)
    }

    /// This plan with the FREM block at a chart point: the covariate rows of the joint factor
    /// and the means written into the model, which is recompiled. The response block `Lee` is
    /// kept as it is.
    pub fn with_frem_coordinates(&self, coordinates: &[f64]) -> Result<Self> {
        let block = self
            .frem()
            .ok_or_else(|| invalid("the plan has no FREM block".into()))?
            .at_coordinates(coordinates)?;
        let mut model = self.model.clone();
        for (covariate, mean) in block.covariates.iter().zip(&block.means) {
            // An ordinal covariate's latent mean is no parameter; its thresholds are (issue #302).
            if let Some(ordinal) = &covariate.ordinal {
                for (id, value) in ordinal.thresholds.iter().zip(&ordinal.values) {
                    model
                        .parameters
                        .iter_mut()
                        .find(|p| p.id == *id)
                        .expect("compiled FREM threshold is declared")
                        .value = *value;
                }
                continue;
            }
            let parameter = model
                .parameters
                .iter_mut()
                .find(|p| p.id == covariate.mean)
                .expect("compiled FREM mean is declared");
            parameter.value = *mean;
        }
        if let Some(categories) = &block.categories {
            for index in categories.coordinate_shifts() {
                let shift = &categories.shifts[index];
                model
                    .parameters
                    .iter_mut()
                    .find(|p| p.id == shift.parameter)
                    .expect("compiled FREM shift is declared")
                    .value = shift.value;
            }
        }
        let subject = model
            .random_effects
            .iter_mut()
            .find(|block| block.level.is_subject())
            .expect("a FREM plan has a subject block");
        let mut joint = joint_factor(subject)?;
        let q = block.response_dimension;
        for (k, row) in block.rows.iter().enumerate() {
            joint[q + k].clone_from(row);
        }
        set_joint_factor(subject, joint, None)?;
        self.recompile_carrying(model)
    }

    /// The categorical shifts of covariate coordinates a held-parameter request holds (issue
    /// #302): not chart coordinates.
    pub(crate) fn hold_frem_shifts(&mut self, held: &BTreeSet<SemanticId>) {
        if let Some(categories) = self.frem.as_mut().and_then(|b| b.categories.as_mut()) {
            categories.held_shifts = categories
                .shifts
                .iter()
                .enumerate()
                .filter(|(_, shift)| held.contains(&shift.parameter))
                .map(|(index, _)| index)
                .collect();
        }
    }

    /// The ordinal covariates whose thresholds a held-parameter request holds (issue #302).
    pub(crate) fn hold_frem_thresholds(&mut self, held: &BTreeSet<SemanticId>) {
        if let Some(block) = self.frem.as_mut() {
            block.held_thresholds = block
                .covariates
                .iter()
                .enumerate()
                .filter(|(_, c)| {
                    c.ordinal
                        .as_ref()
                        .is_some_and(|o| o.thresholds.iter().any(|t| held.contains(t)))
                })
                .map(|(k, _)| k)
                .collect();
        }
    }

    /// The cell table's weights held where its logits put them (issue #302): `Fixed`, which no
    /// fitter moves.
    pub(crate) fn hold_frem_cell_logits(&mut self) {
        if let Some(mixture) = self.population_mixture.as_mut() {
            mixture.weights = crate::MixtureWeights::Fixed {
                values: mixture.weights.values().to_vec(),
            };
        }
    }

    /// The FREM block itself, as the model's means would be at the given values; the means a
    /// held-parameter request holds are not chart coordinates (see [`CompiledFremBlock`]).
    pub(crate) fn hold_frem_means(&mut self, held: &BTreeSet<SemanticId>) {
        if let Some(block) = self.frem.as_mut() {
            block.held_means = block
                .covariates
                .iter()
                .enumerate()
                .filter(|(_, covariate)| held.contains(&covariate.mean))
                .map(|(k, _)| k)
                .collect();
        }
    }
}

/// Writes a FREM block's joint factor and its product, keeping the response block's declared
/// cells (`response_covariance`, held numbers to the bit) where they are given.
pub(crate) fn set_joint_factor(
    block: &mut RandomEffectBlock,
    joint: Vec<Vec<f64>>,
    response_covariance: Option<&[Vec<f64>]>,
) -> Result<()> {
    crate::validate_covariance_factor(&joint, block.effects.len(), false)?;
    let mut covariance = covariance_from_lower(&joint);
    if let Some(response) = response_covariance {
        for (i, row) in response.iter().enumerate() {
            covariance[i][..row.len()].copy_from_slice(row);
        }
    }
    block.covariance = covariance;
    block.covariance_cholesky = Some(joint);
    Ok(())
}

/// On a FREM plan's model, replaces the response block of the subject block's joint factor
/// with `lower` and keeps the covariate rows: what a write of the plan's Omega means there.
pub(crate) fn replace_response_factor(
    block: &mut RandomEffectBlock,
    lower: &[Vec<f64>],
    response_covariance: Option<&[Vec<f64>]>,
) -> Result<()> {
    let q = lower.len();
    let mut joint = joint_factor(block)?;
    for (i, row) in lower.iter().enumerate() {
        joint[i][..q].copy_from_slice(row);
    }
    set_joint_factor(block, joint, response_covariance)
}

/// A FREM block's response-only view: its response effects, their covariance and the structure
/// restricted to them. What a held-parameter request resolves Omega groups against.
pub(crate) fn response_view(
    block: &RandomEffectBlock,
    frem: &FremDeclaration,
) -> RandomEffectBlock {
    let effects: BTreeSet<&SemanticId> = frem.covariates.iter().map(|c| &c.effect).collect();
    let q = block.effects.len() - frem.covariates.len();
    let mut view = block.clone();
    view.effects.truncate(q);
    view.covariance = block
        .covariance
        .iter()
        .take(q)
        .map(|row| row[..q].to_vec())
        .collect();
    view.covariance_cholesky = None;
    if let Some(CovarianceStructure::BlockDiagonal { blocks }) = &mut view.structure {
        for group in blocks.iter_mut() {
            group.retain(|effect| !effects.contains(effect));
        }
        blocks.retain(|group| !group.is_empty());
    }
    view
}

/// What a FREM plan's population objective is (issue #212), attached to its evaluations and
/// fits so that the number is never read as a response-only objective: the two are not
/// comparable, and a FREM objective minus `covariate_density_nll` is the response objective
/// given the observed covariates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FremObjectiveDeclaration {
    /// `"joint_observed_data"`: `-sum_i ln p(y_i, c_iO)`, the response integral by the declared
    /// marginal approximation.
    pub objective: String,
    pub covariates: Vec<FremCovariateDeclaration>,
    /// How a missing covariate enters: marginalized out of the joint Gaussian, valid under
    /// missingness that is ignorable (MCAR or MAR) for this model, never imputed.
    pub missing_covariates: String,
    /// The density's unit convention: of each value as recorded, the transform's and the unit
    /// conversion's Jacobians included.
    pub density: String,
    /// The sum over evaluated subjects of their covariate marginal density terms.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub covariate_density_nll: Option<f64>,
    /// The categorical covariates (issue #302), with their levels and reference levels.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub categorical: Vec<FremCategoricalDeclaration>,
    /// How a missing category enters, where the section has categorical covariates.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub missing_categories: Option<String>,
    /// What a subject's conditional mode of a shifted response effect is, where the section
    /// shifts any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_effects: Option<String>,
}

/// One categorical covariate of a [`FremObjectiveDeclaration`] (issue #302).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FremCategoricalDeclaration {
    pub covariate: SemanticId,
    pub levels: Vec<String>,
    pub reference: String,
    /// `"general_location"`.
    pub model: String,
}

/// One covariate of a [`FremObjectiveDeclaration`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FremCovariateDeclaration {
    pub covariate: SemanticId,
    pub effect: SemanticId,
    pub transform: FremTransform,
    pub unit: Unit,
    pub mean: SemanticId,
}

impl CompiledFremBlock {
    /// The declaration of the objective a plan with this block evaluates.
    pub fn objective_declaration(&self) -> FremObjectiveDeclaration {
        FremObjectiveDeclaration {
            objective: "joint_observed_data".into(),
            covariates: self
                .covariates
                .iter()
                .filter(|c| c.ordinal.is_none())
                .map(|c| FremCovariateDeclaration {
                    covariate: c.covariate.clone(),
                    effect: c.effect.clone(),
                    transform: c.transform,
                    unit: c.unit.clone(),
                    mean: c.mean.clone(),
                })
                .collect(),
            missing_covariates: "marginalized out of the joint Gaussian; valid where \
                 missingness is ignorable (MCAR or MAR), never imputed"
                .into(),
            density: "of each covariate value as recorded, with the transform's and the unit \
                 conversion's Jacobians"
                .into(),
            covariate_density_nll: None,
            categorical: self
                .categories
                .iter()
                .flat_map(|categories| {
                    categories
                        .covariates
                        .iter()
                        .map(|c| FremCategoricalDeclaration {
                            covariate: c.covariate.clone(),
                            levels: c.levels.clone(),
                            reference: c.levels[c.reference].clone(),
                            model: "general_location".into(),
                        })
                })
                .chain(self.covariates.iter().filter_map(|c| {
                    c.ordinal
                        .as_ref()
                        .map(|ordinal| FremCategoricalDeclaration {
                            covariate: c.covariate.clone(),
                            levels: ordinal.levels.clone(),
                            reference: ordinal.levels[ordinal.reference].clone(),
                            model: "threshold".into(),
                        })
                }))
                .collect(),
            missing_categories: (self.categories.is_some()
                || self.covariates.iter().any(|c| c.ordinal.is_some()))
            .then(|| {
                "under the general location model, the exact finite mixture over the cells a \
                 subject's observed categories allow, weighted by the cell probabilities; under \
                 the threshold model, the latent row left out, marginalized exactly; valid where \
                 missingness is ignorable (MCAR or MAR), never imputed"
                    .into()
            }),
            response_effects: self.categories.as_ref().and_then(|categories| {
                categories
                    .shifts
                    .iter()
                    .any(|shift| {
                        matches!(
                            shift.target,
                            crate::frem_categorical::ShiftTarget::Response(_)
                        )
                    })
                    .then(|| {
                        "a subject's conditional mode of a shifted response effect is eta' = eta - \
                         delta_cell, its effect within its cell; the absolute effect adds the \
                         cell's shift back"
                            .into()
                    })
            }),
        }
    }
}

/// One subject's FREM covariates (issue #212), bound once per subject by the engine from the
/// subject's `covariate_value` records: which covariates were observed, their coordinates
/// `z_k = h(c_k)` with each value converted from its recorded unit to the declared one, and the
/// log-Jacobian of the recorded values, `sum_k ln |dz_k / dc_k|` in recorded units.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SubjectFremBinding {
    pub observed: Vec<usize>,
    pub coordinates: Vec<f64>,
    pub log_jacobian: f64,
    /// Each observed ordinal covariate (issue #302) as `(covariate index, level index)`.
    pub ordinal: Vec<(usize, usize)>,
}

/// A bound subject's covariate term in the response effects' whitened coordinates
/// `z = Lee^-1 eta` (see the module documentation): with `T` the factor of the observed block of
/// `S = Lzz Lzz'`, `M = T^-1 Lze_O` and `b = T^-1 (z_O - mu_O)`,
///
/// ```text
/// g(z) = 0.5 |b - M z|^2 + sum_k ln T_kk + |O|/2 ln 2 pi - log_jacobian,
/// ```
///
/// the negative log-density of the observed covariate values given the response effects.
/// Everything here is formed by triangular solves, never an inverse.
#[derive(Debug, Clone, PartialEq)]
pub struct FremSubjectTerm {
    pub observed: Vec<usize>,
    /// `M`, `|O| x q`.
    pub m: Vec<Vec<f64>>,
    /// `b`, `|O|`.
    pub b: Vec<f64>,
    /// `sum_k ln T_kk + |O|/2 ln 2 pi - log_jacobian`.
    pub constant: f64,
    /// The observed ordinal covariates' interval term (issue #302), where there are any.
    pub ordinal: Option<OrdinalTerm>,
}

/// A subject's observed ordinal covariates given the response effects (issue #302): their
/// latent coordinates are `N(a + D z, Sigma)` given `z` and the observed continuous covariates,
/// and the term is `-ln P(latent in the levels' rectangle)` ([`crate::frem_ordinal`]).
#[derive(Debug, Clone, PartialEq)]
pub struct OrdinalTerm {
    pub a: Vec<f64>,
    /// `D`, `|R| x q`.
    pub d: Vec<Vec<f64>>,
    /// `sqrt(Sigma_ii)`.
    pub sds: Vec<f64>,
    /// `Sigma_12 / (s_1 s_2)` for two ordinal covariates; zero for one.
    pub rho: f64,
    pub bounds: Vec<(Option<f64>, Option<f64>)>,
}

impl OrdinalTerm {
    fn means(&self, z: &[f64]) -> Vec<f64> {
        self.a
            .iter()
            .zip(&self.d)
            .map(|(a, row)| a + row.iter().zip(z).map(|(d, z)| d * z).sum::<f64>())
            .collect()
    }

    /// `-ln P` and its derivatives in the means at `z`.
    pub fn at(&self, z: &[f64]) -> Result<crate::frem_ordinal::RectangleNll> {
        crate::frem_ordinal::RectangleNll::at(&self.means(z), &self.sds, self.rho, &self.bounds)
    }
}

impl FremSubjectTerm {
    pub fn is_empty(&self) -> bool {
        self.observed.is_empty() && self.ordinal.is_none()
    }

    /// The ordinal term's value at `z`: infinite where its rectangle has no probability left
    /// in floating point, which a search refuses as it refuses any non-finite objective.
    fn ordinal_value(&self, z: &[f64]) -> f64 {
        self.ordinal.as_ref().map_or(0.0, |term| {
            term.at(z).map_or(f64::INFINITY, |nll| nll.value)
        })
    }

    /// `d^2 g / dz dz'` at `z`: `M'M`, plus the ordinal term's `D' H D` (issue #302), which is
    /// not constant.
    pub fn curvature(&self, z: &[f64]) -> Vec<Vec<f64>> {
        let q = z.len();
        let mut hessian = self.hessian(q);
        if let Some(term) = &self.ordinal {
            if let Ok(nll) = term.at(z) {
                for i in 0..q {
                    for j in 0..q {
                        let mut value = 0.0;
                        for (a, row_a) in term.d.iter().enumerate() {
                            for (b, row_b) in term.d.iter().enumerate() {
                                value += row_a[i] * nll.hessian[a][b] * row_b[j];
                            }
                        }
                        hessian[i][j] += value;
                    }
                }
            }
        }
        hessian
    }

    /// `b - M z`.
    pub fn residual(&self, z: &[f64]) -> Vec<f64> {
        self.m
            .iter()
            .zip(&self.b)
            .map(|(row, b)| b - row.iter().zip(z).map(|(m, z)| m * z).sum::<f64>())
            .collect()
    }

    /// `g(z)`.
    pub fn value(&self, z: &[f64]) -> f64 {
        0.5 * self.residual(z).iter().map(|e| e * e).sum::<f64>()
            + self.constant
            + self.ordinal_value(z)
    }

    /// `dg/dz = -M' (b - M z)`, plus the ordinal term's `D' dg/dm` (issue #302).
    pub fn gradient(&self, z: &[f64]) -> Vec<f64> {
        let residual = self.residual(z);
        let q = z.len();
        let ordinal = self
            .ordinal
            .as_ref()
            .and_then(|term| term.at(z).ok().map(|nll| (term, nll)));
        (0..q)
            .map(|j| {
                let gaussian = -self
                    .m
                    .iter()
                    .zip(&residual)
                    .map(|(row, e)| row[j] * e)
                    .sum::<f64>();
                let interval = ordinal.as_ref().map_or(0.0, |(term, nll)| {
                    term.d
                        .iter()
                        .zip(&nll.gradient)
                        .map(|(row, g)| row[j] * g)
                        .sum::<f64>()
                });
                gaussian + interval
            })
            .collect()
    }

    /// `M' M`, the Gaussian part's constant Hessian: the conditional prior the response effects
    /// have given the continuous covariates. [`Self::curvature`] adds the ordinal term's.
    pub fn hessian(&self, q: usize) -> Vec<Vec<f64>> {
        (0..q)
            .map(|i| {
                (0..q)
                    .map(|j| self.m.iter().map(|row| row[i] * row[j]).sum())
                    .collect()
            })
            .collect()
    }
}

/// `x` with `T x = y`, `T` lower triangular.
fn forward_solve(lower: &[Vec<f64>], y: &[f64]) -> Vec<f64> {
    let mut x = vec![0.0; y.len()];
    for i in 0..y.len() {
        let partial: f64 = (0..i).map(|k| lower[i][k] * x[k]).sum();
        x[i] = (y[i] - partial) / lower[i][i];
    }
    x
}

impl CompiledFremBlock {
    /// The factor of the observed block of the conditional covariance `S = Lzz Lzz'` on
    /// `observed`, from `Lzz` itself.
    pub fn conditional_factor(&self, observed: &[usize]) -> Result<Vec<Vec<f64>>> {
        crate::principal_sub_block_factor(&self.covariate_factor(), observed)
    }

    /// The factor of the observed block of the covariate coordinates' marginal covariance
    /// `Omega_ZZ = Lze Lze' + Lzz Lzz'`, from the joint factor's covariate rows.
    pub fn marginal_factor(&self, observed: &[usize]) -> Result<Vec<Vec<f64>>> {
        let q = self.response_dimension;
        let n = q + self.dimension();
        // The covariate rows of the joint factor, completed with zero response rows: the
        // principal sub-block on the covariate positions depends on those rows alone.
        let mut joint = vec![vec![0.0; n]; n];
        for (i, row) in joint.iter_mut().enumerate().take(q) {
            row[i] = 1.0;
        }
        for (k, row) in self.rows.iter().enumerate() {
            joint[q + k].clone_from(row);
        }
        let positions: Vec<usize> = observed.iter().map(|k| q + k).collect();
        crate::principal_sub_block_factor(&joint, &positions)
    }
}

impl ExecutableModelPlan {
    /// This plan with the recorded-unit scale of each FREM covariate (see
    /// [`CompiledFremCovariate::recorded_scale`]), as a population's declarations give them.
    pub fn with_frem_recorded_scales(&self, scales: Vec<f64>) -> Result<Self> {
        let mut plan = self.clone();
        let block = plan
            .frem
            .as_mut()
            .ok_or_else(|| invalid("the plan has no FREM block".into()))?;
        if scales.len() != block.covariates.len()
            || scales
                .iter()
                .any(|scale| !(scale.is_finite() && *scale > 0.0))
        {
            return Err(invalid(
                "a FREM covariate's recorded-unit scale must be one finite positive number per \
                 covariate"
                    .into(),
            ));
        }
        for (covariate, scale) in block.covariates.iter_mut().zip(scales) {
            covariate.recorded_scale = Some(scale);
        }
        Ok(plan)
    }

    /// This plan bound to one subject's FREM covariates.
    pub fn with_frem_binding(&self, binding: SubjectFremBinding) -> Self {
        let mut plan = self.clone();
        plan.binding.frem = Some(binding);
        plan
    }

    pub fn frem_binding(&self) -> Option<&SubjectFremBinding> {
        self.binding.frem.as_ref()
    }

    /// The class of the cell table this plan is bound to (issue #302): `None` on a plan without
    /// categorical FREM covariates, and an error by name on one evaluated without its cell bound.
    pub fn frem_bound_class(&self) -> Result<Option<usize>> {
        let Some(categories) = self.frem().and_then(|block| block.categories.as_ref()) else {
            return Ok(None);
        };
        let mixture = SemanticId(crate::frem_categorical::CELL_MIXTURE.into());
        categories
            .class_ids
            .iter()
            .position(|class| {
                self.binding
                    .resolved_mixture_class
                    .get(&crate::mixture_class_equality_synthetic_id(&mixture, class))
                    == Some(&1.0)
            })
            .map(Some)
            .ok_or_else(|| {
                MantraError::Validation(
                    "a FREM plan with categorical covariates was evaluated without a cell of its \
                     cell table bound; a subject's term is that of its cell, or the mixture over \
                     the cells its observed categories allow (issue #302)"
                        .into(),
                )
            })
    }

    /// The covariate coordinates' means under the bound cell: `mu + delta^z_cell` (issue #302),
    /// or `mu` on a plan without categorical covariates. `None` on a plan without FREM.
    pub fn frem_cell_means(&self) -> Result<Option<Vec<f64>>> {
        self.frem()
            .map(|block| self.frem_bound_means(block))
            .transpose()
    }

    /// [`Self::frem_cell_means`] of `block`.
    fn frem_bound_means(&self, block: &CompiledFremBlock) -> Result<Vec<f64>> {
        let mut means = block.means.clone();
        if let (Some(categories), Some(class)) = (&block.categories, self.frem_bound_class()?) {
            for (row, mean) in means.iter_mut().enumerate() {
                *mean += categories.coordinate_shift(class, row);
            }
        }
        Ok(means)
    }

    /// The bound subject's covariate term (`None` on a plan without FREM). A FREM plan that was
    /// never bound to a subject's covariates has no term to give, and fails by name rather than
    /// score the response alone.
    pub fn frem_subject_term(&self) -> Result<Option<FremSubjectTerm>> {
        let Some(block) = self.frem() else {
            return Ok(None);
        };
        let binding = self.frem_binding().ok_or_else(|| {
            MantraError::Validation(
                "a FREM plan was evaluated without its subject's covariates bound; the joint \
                 objective needs them (issue #212)"
                    .into(),
            )
        })?;
        let means = self.frem_bound_means(block)?;
        let ordinal = ordinal_term(block, binding, &means)?;
        if binding.observed.is_empty() {
            return Ok(Some(FremSubjectTerm {
                observed: Vec::new(),
                m: Vec::new(),
                b: Vec::new(),
                constant: -binding.log_jacobian,
                ordinal,
            }));
        }
        let lower = block.conditional_factor(&binding.observed)?;
        let q = block.response_dimension;
        let cross = block.cross_factor();
        let centred: Vec<f64> = binding
            .observed
            .iter()
            .zip(&binding.coordinates)
            .map(|(&k, z)| z - means[k])
            .collect();
        let b = forward_solve(&lower, &centred);
        let mut m = vec![vec![0.0; q]; binding.observed.len()];
        for j in 0..q {
            let column: Vec<f64> = binding.observed.iter().map(|&k| cross[k][j]).collect();
            for (row, value) in m.iter_mut().zip(forward_solve(&lower, &column)) {
                row[j] = value;
            }
        }
        let log_determinant: f64 = (0..lower.len()).map(|i| math::ln(lower[i][i])).sum();
        Ok(Some(FremSubjectTerm {
            observed: binding.observed.clone(),
            m,
            b,
            constant: log_determinant
                + 0.5 * binding.observed.len() as f64 * math::ln(2.0 * std::f64::consts::PI)
                - binding.log_jacobian,
            ordinal,
        }))
    }

    /// The bound subject's covariate marginal density, `-ln phi(z_O; mu_O, Omega_OO)` minus the
    /// log-Jacobian: the part of the joint objective that does not depend on the response data.
    /// The rest of a subject's joint objective is its response objective given its observed
    /// covariates. `None` on a plan without FREM.
    pub fn frem_covariate_density_nll(&self) -> Result<Option<f64>> {
        let Some(block) = self.frem() else {
            return Ok(None);
        };
        let binding = self.frem_binding().ok_or_else(|| {
            MantraError::Validation(
                "a FREM plan was evaluated without its subject's covariates bound (issue #212)"
                    .into(),
            )
        })?;
        let means = self.frem_bound_means(block)?;
        // The observed ordinal covariates' interval probability given the observed continuous
        // ones, both marginal over the response effects (issue #302).
        let ordinal = match ordinal_marginal(block, binding, &means)? {
            Some(term) => term.at(&[])?.value,
            None => 0.0,
        };
        if binding.observed.is_empty() {
            return Ok(Some(-binding.log_jacobian + ordinal));
        }
        let lower = block.marginal_factor(&binding.observed)?;
        let centred: Vec<f64> = binding
            .observed
            .iter()
            .zip(&binding.coordinates)
            .map(|(&k, z)| z - means[k])
            .collect();
        let whitened = forward_solve(&lower, &centred);
        let log_determinant: f64 = (0..lower.len()).map(|i| math::ln(lower[i][i])).sum();
        Ok(Some(
            0.5 * whitened.iter().map(|v| v * v).sum::<f64>()
                + log_determinant
                + 0.5 * binding.observed.len() as f64 * math::ln(2.0 * std::f64::consts::PI)
                - binding.log_jacobian
                + ordinal,
        ))
    }
}

/// The law of the observed ordinal covariates' latent coordinates `R` given the observed
/// continuous ones `O` under a covariance `covariance` of the covariate coordinates (Gaussian
/// conditioning, by triangular solves on the factor of its `O` block): the factor `T`
/// (`T T' = C_OO`), `G = T^-1 C_OR` by column, and `Sigma = C_RR - G'G`.
type Conditioned = (Option<Vec<Vec<f64>>>, Vec<Vec<f64>>, Vec<Vec<f64>>);

fn conditional_on_observed(
    covariance: &[Vec<f64>],
    observed: &[usize],
    rows: &[usize],
) -> Result<Conditioned> {
    let sigma_rr: Vec<Vec<f64>> = rows
        .iter()
        .map(|&a| rows.iter().map(|&b| covariance[a][b]).collect())
        .collect();
    if observed.is_empty() {
        return Ok((None, Vec::new(), sigma_rr));
    }
    let block: Vec<Vec<f64>> = observed
        .iter()
        .map(|&a| observed.iter().map(|&b| covariance[a][b]).collect())
        .collect();
    let t = crate::cholesky(&block)?;
    let g: Vec<Vec<f64>> = rows
        .iter()
        .map(|&r| {
            let column: Vec<f64> = observed.iter().map(|&o| covariance[o][r]).collect();
            forward_solve(&t, &column)
        })
        .collect();
    let mut sigma = sigma_rr;
    for (a, ga) in g.iter().enumerate() {
        for (b, gb) in g.iter().enumerate() {
            sigma[a][b] -= ga.iter().zip(gb).map(|(x, y)| x * y).sum::<f64>();
        }
    }
    Ok((Some(t), g, sigma))
}

fn ordinal_bounds(
    block: &CompiledFremBlock,
    binding: &SubjectFremBinding,
) -> Vec<(Option<f64>, Option<f64>)> {
    binding
        .ordinal
        .iter()
        .map(|&(row, level)| {
            block.covariates[row]
                .ordinal
                .as_ref()
                .expect("an ordinal row")
                .bounds(level)
        })
        .collect()
}

fn sds_and_rho(sigma: &[Vec<f64>]) -> Result<(Vec<f64>, f64)> {
    let sds: Vec<f64> = (0..sigma.len())
        .map(|i| sigma[i][i].max(0.0).sqrt())
        .collect();
    if sds
        .iter()
        .any(|s| s.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater))
    {
        return Err(MantraError::Numerical(
            "an ordinal covariate's latent coordinate has no variance left given the observed \
             covariates"
                .into(),
        ));
    }
    let rho = if sigma.len() == 2 {
        sigma[0][1] / (sds[0] * sds[1])
    } else {
        0.0
    };
    Ok((sds, rho))
}

/// `T^-1 (z_O - mu_O)` for a subject's observed continuous coordinates.
fn whitened_centred(t: &[Vec<f64>], binding: &SubjectFremBinding, means: &[f64]) -> Vec<f64> {
    let centred: Vec<f64> = binding
        .observed
        .iter()
        .zip(&binding.coordinates)
        .map(|(&o, z)| z - means[o])
        .collect();
    forward_solve(t, &centred)
}

/// `mu_R + G'b`.
fn conditional_means(rows: &[usize], g: &[Vec<f64>], b: &[f64], means: &[f64]) -> Vec<f64> {
    rows.iter()
        .enumerate()
        .map(|(position, &r)| {
            means[r]
                + g.get(position)
                    .map_or(0.0, |gr| gr.iter().zip(b).map(|(x, y)| x * y).sum::<f64>())
        })
        .collect()
}

/// The ordinal term of a bound subject in the response effects' whitened coordinates (see
/// [`OrdinalTerm`]): with `S = Lzz Lzz'` and the observed continuous rows `O`,
/// `a = mu_R + G'b`, `D = Lze_R - G'M` and `Sigma = S_RR - G'G`.
fn ordinal_term(
    block: &CompiledFremBlock,
    binding: &SubjectFremBinding,
    means: &[f64],
) -> Result<Option<OrdinalTerm>> {
    if binding.ordinal.is_empty() {
        return Ok(None);
    }
    let q = block.response_dimension;
    let lzz = block.covariate_factor();
    let cross = block.cross_factor();
    let k = block.dimension();
    let s: Vec<Vec<f64>> = (0..k)
        .map(|a| {
            (0..k)
                .map(|b| (0..k).map(|c| lzz[a][c] * lzz[b][c]).sum())
                .collect()
        })
        .collect();
    let rows: Vec<usize> = binding.ordinal.iter().map(|&(row, _)| row).collect();
    let (t, g, sigma) = conditional_on_observed(&s, &binding.observed, &rows)?;
    let (b, m) = match &t {
        None => (Vec::new(), Vec::new()),
        Some(t) => {
            let m: Vec<Vec<f64>> = (0..q)
                .map(|j| {
                    let column: Vec<f64> = binding.observed.iter().map(|&o| cross[o][j]).collect();
                    forward_solve(t, &column)
                })
                .collect();
            (whitened_centred(t, binding, means), m)
        }
    };
    let a = conditional_means(&rows, &g, &b, means);
    let d: Vec<Vec<f64>> = rows
        .iter()
        .enumerate()
        .map(|(position, &r)| {
            (0..q)
                .map(|j| {
                    cross[r][j]
                        - g.get(position).map_or(0.0, |gr| {
                            gr.iter().zip(&m[j]).map(|(x, y)| x * y).sum::<f64>()
                        })
                })
                .collect()
        })
        .collect();
    let (sds, rho) = sds_and_rho(&sigma)?;
    Ok(Some(OrdinalTerm {
        a,
        d,
        sds,
        rho,
        bounds: ordinal_bounds(block, binding),
    }))
}

/// The observed ordinal covariates' law given the observed continuous ones, marginal over the
/// response effects (the covariate density's part): an [`OrdinalTerm`] with no `D`.
fn ordinal_marginal(
    block: &CompiledFremBlock,
    binding: &SubjectFremBinding,
    means: &[f64],
) -> Result<Option<OrdinalTerm>> {
    if binding.ordinal.is_empty() {
        return Ok(None);
    }
    let k = block.dimension();
    // `Omega_ZZ` from the joint factor's covariate rows.
    let omega: Vec<Vec<f64>> = (0..k)
        .map(|a| {
            (0..k)
                .map(|b| {
                    block.rows[a]
                        .iter()
                        .zip(&block.rows[b])
                        .map(|(x, y)| x * y)
                        .sum()
                })
                .collect()
        })
        .collect();
    let rows: Vec<usize> = binding.ordinal.iter().map(|&(row, _)| row).collect();
    let (t, g, sigma) = conditional_on_observed(&omega, &binding.observed, &rows)?;
    let b = t
        .as_ref()
        .map_or_else(Vec::new, |t| whitened_centred(t, binding, means));
    let (sds, rho) = sds_and_rho(&sigma)?;
    Ok(Some(OrdinalTerm {
        a: conditional_means(&rows, &g, &b, means),
        d: vec![Vec::new(); rows.len()],
        sds,
        rho,
        bounds: ordinal_bounds(block, binding),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
    use crate::{load_model_package, Expression};

    const FIXTURE: &str =
        include_str!("../../../fixtures/frem/one_compartment_oral_frem.model.json");

    fn model() -> ScientificModel {
        load_model_package(FIXTURE.as_bytes())
            .expect("fixture loads")
            .package
            .scientific_model
    }

    fn refusal(model: &ScientificModel) -> String {
        model.compile().expect_err("refused").to_string()
    }

    fn id(text: &str) -> SemanticId {
        SemanticId(text.into())
    }

    #[test]
    fn the_split_leaves_the_response_block_as_omega_and_its_factor_to_the_bit() {
        let model = model();
        let plan = model.compile().unwrap();
        assert_eq!(plan.eta_ids, vec![id("ETA_CL"), id("ETA_V"), id("ETA_KA")]);
        let joint = cholesky(&model.random_effects[0].covariance).unwrap();
        let lower = plan.omega_lower().unwrap();
        for i in 0..3 {
            assert_eq!(plan.omega[i], model.random_effects[0].covariance[i][..3]);
            assert_eq!(lower[i], joint[i][..3]);
        }
        let frem = plan.frem().unwrap();
        assert_eq!(frem.response_dimension, 3);
        assert_eq!(frem.means, vec![0.02, 2.0]);
        assert_eq!(frem.rows, joint[3..].to_vec());
        // ETA_KA is in its own group: the covariate rows' column 2 is a structural zero.
        assert_eq!(frem.rows[0][2], 0.0);
        assert_eq!(frem.rows[1][2], 0.0);
        assert_eq!(
            frem.factor_entries,
            vec![(3, 0), (3, 1), (3, 3), (4, 0), (4, 1), (4, 3), (4, 4)]
        );
        assert_eq!(frem.coordinate_dimension(), 9);
        assert_eq!(
            frem.coordinate_labels()[..3],
            ["frem_mean_WT", "frem_mean_AGE", "frem_log_cholesky_3_0"]
        );
        // The plan's model is the authored one: a written fit is the FREM package.
        assert_eq!(plan.model, model);
    }

    #[test]
    fn a_chart_move_of_either_block_keeps_the_other() {
        let plan = model().compile().unwrap();
        let lee = plan.omega_lower().unwrap().to_vec();
        let mut coordinates = plan.frem_coordinates();
        for (index, value) in coordinates.iter_mut().enumerate() {
            *value += 0.01 * (index as f64 + 1.0);
        }
        let moved = plan.with_frem_coordinates(&coordinates).unwrap();
        assert_eq!(moved.omega_lower().unwrap(), lee.as_slice());
        let frem = moved.frem().unwrap();
        for (got, want) in frem.coordinates().iter().zip(&coordinates) {
            assert!(
                (got - want).abs() <= 1e-15 * want.abs().max(1.0),
                "{got} {want}"
            );
        }
        let new_lee: Vec<Vec<f64>> = lee
            .iter()
            .enumerate()
            .map(|(i, row)| row.iter().map(|v| v * (1.0 + 0.1 * i as f64)).collect())
            .collect();
        let rescaled = moved.with_omega_factor(&new_lee).unwrap();
        assert_eq!(rescaled.omega_lower().unwrap(), new_lee.as_slice());
        assert_eq!(rescaled.frem().unwrap().rows, frem.rows);
        assert_eq!(rescaled.frem().unwrap().means, frem.means);
        // A matrix write too.
        let matrix = covariance_from_lower(&new_lee);
        let written = moved.with_omega(&matrix).unwrap();
        assert_eq!(written.omega, matrix);
        assert_eq!(written.frem().unwrap().rows, frem.rows);
    }

    #[test]
    fn a_package_without_frem_keeps_its_canonical_form() {
        let mut model = model();
        let text = serde_json::to_string(&model).unwrap();
        assert!(text.contains("\"frem\""));
        model.frem = None;
        assert!(!serde_json::to_string(&model).unwrap().contains("\"frem\""));
    }

    #[test]
    fn held_response_groups_and_means_resolve_and_a_covariate_row_is_refused() {
        let model = model();
        let plan = model.compile().unwrap();
        // ETA_CL and ETA_V covary with the covariate rows, but not with ETA_KA in Omega.
        let request = HeldParameterRequest::new(vec![
            HeldTarget::RandomEffectGroup {
                block: id("IIV"),
                effects: vec![id("ETA_CL"), id("ETA_V")],
            },
            HeldTarget::Parameter { id: id("MU_WT") },
        ]);
        let held = resolve_held_parameters(&model, &request).unwrap();
        assert_eq!(held.omega[0].indices, vec![0, 1]);
        let held_plan = plan.with_held_parameters(&held).unwrap();
        assert_eq!(held_plan.frem_coordinate_dimension(), 8);
        assert_eq!(held_plan.frem_coordinate_labels()[0], "frem_mean_AGE");
        let reconstructed = held_plan.held_parameter_request().unwrap();
        assert!(reconstructed
            .held
            .contains(&HeldTarget::Parameter { id: id("MU_WT") }));
        // A recompile carries the held mean.
        let moved = held_plan
            .with_frem_coordinates(&held_plan.frem_coordinates())
            .unwrap();
        assert_eq!(moved.frem_coordinate_dimension(), 8);
        let refused = resolve_held_parameters(
            &model,
            &HeldParameterRequest::new(vec![HeldTarget::RandomEffectGroup {
                block: id("IIV"),
                effects: vec![id("Z_WT")],
            }]),
        )
        .unwrap_err()
        .to_string();
        assert!(
            refused.contains("FREM covariate coordinate Z_WT"),
            "{refused}"
        );
    }

    #[test]
    fn a_direct_read_of_a_frem_covariate_or_coordinate_is_refused() {
        let mut direct = model();
        direct.individual_parameters[0].expression = Expression::Multiply {
            args: vec![
                direct.individual_parameters[0].expression.clone(),
                Expression::Covariate { id: id("WT") },
            ],
        };
        assert!(refusal(&direct).contains("reads FREM covariate WT directly"));
        let mut coordinate = model();
        coordinate.individual_parameters[1].expression =
            Expression::RandomEffect { id: id("Z_AGE") };
        assert!(refusal(&coordinate).contains("reads FREM covariate coordinate Z_AGE"));
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn malformed_frem_blocks_are_refused_by_name() {
        let mut order = model();
        order.frem.as_mut().unwrap().covariates.swap(0, 1);
        assert!(refusal(&order).contains("trailing rows"));

        let mut role = model();
        role.parameters[5].role = ParameterRole::Structural;
        assert!(refusal(&role).contains("role 'covariate_mean'"));

        let mut unit = model();
        unit.parameters[6].unit = Unit {
            symbol: "kg".into(),
        };
        assert!(refusal(&unit).contains("MU_AGE is in kg"));

        let mut alone = model();
        alone.random_effects[0].structure = Some(CovarianceStructure::BlockDiagonal {
            blocks: vec![
                vec![id("ETA_CL"), id("ETA_V"), id("Z_WT")],
                vec![id("ETA_KA")],
                vec![id("Z_AGE")],
            ],
        });
        let block = &mut alone.random_effects[0].covariance;
        for j in 0..4 {
            block[4][j] = 0.0;
            block[j][4] = 0.0;
        }
        assert!(refusal(&alone).contains("covariate AGE is in a covariance group with no response"));

        let mut constant = model();
        let block = &mut constant.random_effects[0].covariance;
        for j in 0..5 {
            block[4][j] = 0.0;
            block[j][4] = 0.0;
        }
        assert!(refusal(&constant).contains("not numerically positive definite"));

        for rows in [0, 4] {
            let mut short = model();
            short.random_effects[0].covariance.truncate(rows);
            assert!(refusal(&short).contains("must be a 5x5 matrix"));
        }

        let mut orphan = model();
        orphan.frem = None;
        assert!(refusal(&orphan).contains("declares no `frem` section"));
    }

    #[test]
    fn transforms_map_values_and_jacobians_exactly() {
        let log = FremTransform::Log { reference: 70.0 };
        assert_eq!(log.coordinate(70.0).unwrap(), 0.0);
        assert!((log.value(log.coordinate(91.3).unwrap()) - 91.3).abs() < 1e-12);
        assert_eq!(log.log_jacobian(80.0), -math::ln(80.0));
        assert!(log.coordinate(0.0).is_err());
        let identity = FremTransform::Identity { reference: 40.0 };
        assert_eq!(identity.coordinate(52.0).unwrap(), 12.0);
        assert_eq!(identity.log_jacobian(52.0), 0.0);
    }
}

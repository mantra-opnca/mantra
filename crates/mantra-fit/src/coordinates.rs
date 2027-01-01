//! The coordinate layout every population fitter shares (issue #231).
//!
//! A fit moves a point on a product manifold whose factors are *parameter blocks*: the fixed
//! effects, one covariance per random-effect level, the residual scales and, for a fitted
//! mixture, the class weights. Two orders of those blocks matter and they are not the same:
//!
//! - the **chart order** a fitter steps in, and
//! - the **theta order** `mantra-information`'s closures return gradients, Hessians and mode
//!   sensitivities in (`theta_parameter_names`).
//!
//! [`CoordinateLayout`] is the one description of both: which blocks exist, how long each is, and
//! the permutation between the two orders. Flattening, unflattening, the permutation, stepping,
//! norms and inner products are all written once against it, so a block that is registered in a
//! layout cannot be left out of any of them. [`JointCoordinates`] is a point in such a layout.

use std::ops::Range;
use std::sync::Arc;

use mantra_types::{MantraError, Result};

/// One factor of the product manifold a fitter works on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum ParameterBlockKind {
    /// Free fixed-effect coordinates, each in its declared domain's chart.
    Fixed,
    /// Subject-level covariance, log-Cholesky.
    Omega,
    /// A FREM plan's covariate block (issue #212): the free covariate means, then the joint
    /// factor's covariate-row entries, a diagonal as its logarithm (the joint log-Cholesky chart's
    /// own coordinates past the response block).
    Frem,
    /// Occasion-level covariance, log-Cholesky (issue #52).
    Pi,
    /// Period-level covariance, log-Cholesky (issue #81 Stage 2a).
    Rho,
    /// Group-level covariance of one tier of the group chain, log-Cholesky (issue #81 axis 1).
    GroupSigma { tier: usize },
    /// Free residual-error scales, log.
    Residual,
    /// `MixtureWeights::Fit` class weights, additive log-ratio (issue #175). Not part of `theta`:
    /// the closures return its derivatives separately.
    MixtureWeights,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct BlockSpan {
    kind: ParameterBlockKind,
    chart: Range<usize>,
    /// `None` for a block the closures' `theta` does not contain.
    theta: Option<Range<usize>>,
}

/// Which blocks a point has, in chart order, and where each sits in theta order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CoordinateLayout {
    blocks: Vec<BlockSpan>,
    /// Chart-coordinate index of each theta coordinate.
    theta_to_chart: Vec<usize>,
    /// Theta-coordinate index of each chart coordinate; `None` outside theta.
    chart_to_theta: Vec<Option<usize>>,
}

/// The fitters' chart order; a group chain's further tiers follow its first
/// ([`CoordinateLayout::with_deeper_tiers`]). A block absent from a plan is present here with length
/// zero, which is what makes an eta-only fit the historical `[fixed; omega; residual]`.
const JOINT_CHART_ORDER: [ParameterBlockKind; 8] = [
    ParameterBlockKind::Fixed,
    ParameterBlockKind::Omega,
    ParameterBlockKind::Frem,
    ParameterBlockKind::Pi,
    ParameterBlockKind::Rho,
    ParameterBlockKind::GroupSigma { tier: 0 },
    ParameterBlockKind::Residual,
    ParameterBlockKind::MixtureWeights,
];

/// `theta_parameter_names`'s order for the same blocks: residual directly after fixed, then the
/// covariances from the innermost level outwards.
const JOINT_THETA_ORDER: [ParameterBlockKind; 7] = [
    ParameterBlockKind::Fixed,
    ParameterBlockKind::Residual,
    ParameterBlockKind::Omega,
    ParameterBlockKind::Frem,
    ParameterBlockKind::Pi,
    ParameterBlockKind::Rho,
    ParameterBlockKind::GroupSigma { tier: 0 },
];

impl CoordinateLayout {
    /// `chart` lists every block with its length, in the order a fitter flattens them; `theta`
    /// lists, in closure order, the blocks `theta` contains. Every `theta` block must be in
    /// `chart`, and no block may appear twice in either.
    pub(crate) fn new(
        chart: &[(ParameterBlockKind, usize)],
        theta: &[ParameterBlockKind],
    ) -> Result<Self> {
        let invalid = |message: String| MantraError::Validation(message);
        for (index, (kind, _)) in chart.iter().enumerate() {
            if chart[..index].iter().any(|(earlier, _)| earlier == kind) {
                return Err(invalid(format!(
                    "coordinate layout lists block {kind:?} twice"
                )));
            }
        }
        for (index, kind) in theta.iter().enumerate() {
            if theta[..index].contains(kind) {
                return Err(invalid(format!(
                    "coordinate layout lists block {kind:?} twice in theta order"
                )));
            }
            if !chart.iter().any(|(listed, _)| listed == kind) {
                return Err(invalid(format!(
                    "coordinate layout puts block {kind:?} in theta order but not in the chart"
                )));
            }
        }
        let mut theta_ranges = Vec::with_capacity(theta.len());
        let mut theta_offset = 0;
        for kind in theta {
            let length = chart
                .iter()
                .find(|(listed, _)| listed == kind)
                .map(|(_, length)| *length)
                .unwrap_or(0);
            theta_ranges.push((*kind, theta_offset..theta_offset + length));
            theta_offset += length;
        }
        let mut blocks = Vec::with_capacity(chart.len());
        let mut chart_offset = 0;
        for (kind, length) in chart {
            blocks.push(BlockSpan {
                kind: *kind,
                chart: chart_offset..chart_offset + length,
                theta: theta_ranges
                    .iter()
                    .find(|(listed, _)| listed == kind)
                    .map(|(_, range)| range.clone()),
            });
            chart_offset += length;
        }
        let mut theta_to_chart = vec![0; theta_offset];
        let mut chart_to_theta = vec![None; chart_offset];
        for block in &blocks {
            if let Some(theta_range) = &block.theta {
                for (chart_index, theta_index) in block.chart.clone().zip(theta_range.clone()) {
                    theta_to_chart[theta_index] = chart_index;
                    chart_to_theta[chart_index] = Some(theta_index);
                }
            }
        }
        Ok(Self {
            blocks,
            theta_to_chart,
            chart_to_theta,
        })
    }

    /// The single-tier layout from named blocks. A block that is not named has length zero; a
    /// block outside this layout (a deeper group tier), or one named twice, is an error rather
    /// than a silently dropped coordinate.
    pub(crate) fn joint(lengths: &[(ParameterBlockKind, usize)]) -> Result<Self> {
        for (index, (kind, _)) in lengths.iter().enumerate() {
            if !JOINT_CHART_ORDER.contains(kind) {
                return Err(MantraError::Validation(format!(
                    "block {kind:?} is not part of the single-tier coordinate layout"
                )));
            }
            if lengths[..index].iter().any(|(earlier, _)| earlier == kind) {
                return Err(MantraError::Validation(format!(
                    "block {kind:?} is named twice"
                )));
            }
        }
        let chart: Vec<(ParameterBlockKind, usize)> = JOINT_CHART_ORDER
            .iter()
            .map(|kind| {
                let length = lengths
                    .iter()
                    .find(|(named, _)| named == kind)
                    .map(|(_, length)| *length)
                    .unwrap_or(0);
                (*kind, length)
            })
            .collect();
        Self::new(&chart, &JOINT_THETA_ORDER)
    }

    /// This layout with the group chain's tiers past the first, each `lengths` coordinates long,
    /// after the blocks of theta and before those outside it.
    pub(crate) fn with_deeper_tiers(&self, lengths: &[usize]) -> Result<Self> {
        let deeper: Vec<(ParameterBlockKind, usize)> = lengths
            .iter()
            .enumerate()
            .map(|(k, length)| (ParameterBlockKind::GroupSigma { tier: k + 1 }, *length))
            .collect();
        let mut chart = Vec::with_capacity(self.blocks.len() + deeper.len());
        for block in &self.blocks {
            chart.push((block.kind, block.chart.len()));
            if block.kind == (ParameterBlockKind::GroupSigma { tier: 0 }) {
                chart.extend(deeper.iter().copied());
            }
        }
        let mut theta = JOINT_THETA_ORDER.to_vec();
        theta.extend(deeper.iter().map(|(kind, _)| *kind));
        Self::new(&chart, &theta)
    }

    /// Total number of coordinates.
    pub(crate) fn dimension(&self) -> usize {
        self.chart_to_theta.len()
    }

    /// Number of coordinates the closures' `theta` contains.
    pub(crate) fn theta_dimension(&self) -> usize {
        self.theta_to_chart.len()
    }

    /// Every block in chart order, with its range in a flat chart-order vector.
    pub(crate) fn blocks(&self) -> impl Iterator<Item = (ParameterBlockKind, Range<usize>)> + '_ {
        self.blocks
            .iter()
            .map(|block| (block.kind, block.chart.clone()))
    }

    /// Where `kind` sits in a flat chart-order vector; an empty range if the layout has no such
    /// block.
    pub(crate) fn range(&self, kind: ParameterBlockKind) -> Range<usize> {
        self.blocks
            .iter()
            .find(|block| block.kind == kind)
            .map(|block| block.chart.clone())
            .unwrap_or(0..0)
    }

    /// Where `kind` sits in the closures' theta; an empty range if theta has no such block.
    pub(crate) fn theta_range(&self, kind: ParameterBlockKind) -> Range<usize> {
        self.blocks
            .iter()
            .find(|block| block.kind == kind)
            .and_then(|block| block.theta.clone())
            .unwrap_or(0..0)
    }

    /// Where `kind` sits in a [`Self::to_theta_order`] vector: [`Self::theta_range`], or, for a
    /// block outside theta, its place after it.
    pub(crate) fn theta_order_range(&self, kind: ParameterBlockKind) -> Range<usize> {
        let Some(block) = (self.blocks.iter()).find(|block| block.kind == kind) else {
            return 0..0;
        };
        block.theta.clone().unwrap_or_else(|| {
            let before = (self.outside_theta())
                .take_while(|index| !block.chart.contains(index))
                .count();
            let start = self.theta_dimension() + before;
            start..start + block.chart.len()
        })
    }

    /// The block chart coordinate `index` belongs to.
    pub(crate) fn kind_at(&self, index: usize) -> ParameterBlockKind {
        self.blocks
            .iter()
            .find(|block| block.chart.contains(&index))
            .map(|block| block.kind)
            .expect("chart index inside the layout")
    }

    /// Theta-order index of chart coordinate `index`; `None` for a block outside theta.
    pub(crate) fn theta_index(&self, index: usize) -> Option<usize> {
        self.chart_to_theta[index]
    }

    /// Reorders a chart-order vector into theta order, followed by the blocks outside theta in
    /// chart order.
    pub(crate) fn to_theta_order(&self, chart: &[f64]) -> Vec<f64> {
        assert_eq!(chart.len(), self.dimension(), "chart vector length");
        let mut flat = Vec::with_capacity(chart.len());
        flat.extend(self.theta_to_chart.iter().map(|&index| chart[index]));
        flat.extend(self.outside_theta().map(|index| chart[index]));
        flat
    }

    /// Inverse of [`Self::to_theta_order`].
    pub(crate) fn chart_from_theta_order(&self, theta: &[f64]) -> Vec<f64> {
        assert_eq!(theta.len(), self.dimension(), "theta-order vector length");
        let mut chart = vec![0.0; theta.len()];
        for (index, value) in self
            .theta_to_chart
            .iter()
            .copied()
            .chain(self.outside_theta())
            .zip(theta)
        {
            chart[index] = *value;
        }
        chart
    }

    /// A closure's theta-order vector as a chart-order vector over the theta blocks only: entry
    /// `i` is the value at the `i`-th chart coordinate that theta contains. For a layout with no
    /// block outside theta this is the whole chart vector.
    pub(crate) fn theta_vector_in_chart_order(&self, theta: &[f64]) -> Vec<f64> {
        self.theta_chart_order().map(|index| theta[index]).collect()
    }

    /// The matrix analogue of [`Self::theta_vector_in_chart_order`], permuting rows and columns.
    pub(crate) fn theta_matrix_in_chart_order(&self, theta: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let order: Vec<usize> = self.theta_chart_order().collect();
        order
            .iter()
            .map(|&row| order.iter().map(|&column| theta[row][column]).collect())
            .collect()
    }

    /// Theta indices, visited in chart order (skipping blocks outside theta).
    fn theta_chart_order(&self) -> impl Iterator<Item = usize> + '_ {
        self.chart_to_theta.iter().filter_map(|index| *index)
    }

    fn outside_theta(&self) -> impl Iterator<Item = usize> + '_ {
        self.chart_to_theta
            .iter()
            .enumerate()
            .filter(|(_, theta)| theta.is_none())
            .map(|(index, _)| index)
    }
}

/// A point (or a tangent/cotangent vector) in a [`CoordinateLayout`]: flat values in chart order.
#[derive(Debug, Clone)]
pub(crate) struct JointCoordinates {
    layout: Arc<CoordinateLayout>,
    values: Vec<f64>,
}

impl JointCoordinates {
    /// Builds a point from named blocks (see [`CoordinateLayout::joint`]). The group tiers past
    /// the first follow it in tier order; naming one without every tier before it is an error.
    pub(crate) fn from_blocks(blocks: Vec<(ParameterBlockKind, Vec<f64>)>) -> Result<Self> {
        let lengths: Vec<(ParameterBlockKind, usize)> = blocks
            .iter()
            .map(|(kind, values)| (*kind, values.len()))
            .collect();
        let is_deeper = |kind: &ParameterBlockKind| matches!(kind, ParameterBlockKind::GroupSigma { tier } if *tier > 0);
        let (deeper, single): (Vec<_>, Vec<_>) =
            lengths.into_iter().partition(|(kind, _)| is_deeper(kind));
        let mut layout = CoordinateLayout::joint(&single)?;
        if !deeper.is_empty() {
            let named_first = single
                .iter()
                .any(|(kind, _)| *kind == ParameterBlockKind::GroupSigma { tier: 0 });
            let in_order = deeper
                .iter()
                .enumerate()
                .all(|(k, (kind, _))| *kind == ParameterBlockKind::GroupSigma { tier: k + 1 });
            if !(named_first && in_order) {
                return Err(MantraError::Validation(
                    "a chart names its group tiers from the first, in order, with none left out"
                        .into(),
                ));
            }
            let deeper: Vec<usize> = deeper.into_iter().map(|(_, length)| length).collect();
            layout = layout.with_deeper_tiers(&deeper)?;
        }
        let mut values = vec![0.0; layout.dimension()];
        for (kind, block) in &blocks {
            values[layout.range(*kind)].copy_from_slice(block);
        }
        Ok(Self {
            layout: Arc::new(layout),
            values,
        })
    }

    pub(crate) fn layout(&self) -> &CoordinateLayout {
        &self.layout
    }

    pub(crate) fn block(&self, kind: ParameterBlockKind) -> &[f64] {
        &self.values[self.layout.range(kind)]
    }

    pub(crate) fn block_mut(&mut self, kind: ParameterBlockKind) -> &mut [f64] {
        let range = self.layout.range(kind);
        &mut self.values[range]
    }

    pub(crate) fn fixed(&self) -> &[f64] {
        self.block(ParameterBlockKind::Fixed)
    }

    pub(crate) fn fixed_mut(&mut self) -> &mut [f64] {
        self.block_mut(ParameterBlockKind::Fixed)
    }

    pub(crate) fn omega(&self) -> &[f64] {
        self.block(ParameterBlockKind::Omega)
    }

    pub(crate) fn frem(&self) -> &[f64] {
        self.block(ParameterBlockKind::Frem)
    }

    pub(crate) fn pi(&self) -> &[f64] {
        self.block(ParameterBlockKind::Pi)
    }

    pub(crate) fn rho(&self) -> &[f64] {
        self.block(ParameterBlockKind::Rho)
    }

    /// Each group tier's covariance block, `(tier, coordinates)`. A plan with no group tier has the
    /// first one's, empty.
    pub(crate) fn sigma_group_tiers(&self) -> impl Iterator<Item = (usize, &[f64])> + '_ {
        self.layout.blocks().filter_map(|(kind, range)| match kind {
            ParameterBlockKind::GroupSigma { tier } => Some((tier, &self.values[range])),
            _ => None,
        })
    }

    /// Whether any group tier has a covariance coordinate.
    pub(crate) fn has_sigma_group(&self) -> bool {
        self.sigma_group_tiers()
            .any(|(_, coordinates)| !coordinates.is_empty())
    }

    pub(crate) fn residual(&self) -> &[f64] {
        self.block(ParameterBlockKind::Residual)
    }

    pub(crate) fn weights(&self) -> &[f64] {
        self.block(ParameterBlockKind::MixtureWeights)
    }

    /// Flat chart-order values: `[fixed; omega; pi; rho; sigma_group; residual; weights]` in the
    /// single-tier layout, which is the historical `[fixed; omega; residual]` for every eta-only,
    /// non-mixture plan.
    pub(crate) fn to_vec(&self) -> Vec<f64> {
        self.values.clone()
    }

    /// The point in the same layout with flat chart-order values `flat`.
    pub(crate) fn with_vec(&self, flat: &[f64]) -> Self {
        assert_eq!(
            flat.len(),
            self.values.len(),
            "flat vector length must match coordinates"
        );
        Self {
            layout: Arc::clone(&self.layout),
            values: flat.to_vec(),
        }
    }

    /// Flattens into `mantra-information`'s closure order — `[fixed_log; residual_log;
    /// omega_log_cholesky; pi_log_cholesky; rho_log_cholesky; sigma_group_log_cholesky]`
    /// (`theta_parameter_names`/`eta_theta_sensitivity` column order), followed by the blocks
    /// `theta` does not contain (the mixture weights). Issue #138's predictor-corrector
    /// multiplies `eta_theta_sensitivity` against a `theta` in this order; chart order here would
    /// silently swap the omega and residual sensitivity blocks.
    pub(crate) fn to_theta_order_vec(&self) -> Vec<f64> {
        self.layout.to_theta_order(&self.values)
    }

    /// Inverse of [`Self::to_theta_order_vec`]: the point in this layout whose theta-order
    /// flattening is `theta`.
    pub(crate) fn with_theta_order_vec(&self, theta: &[f64]) -> Self {
        Self {
            layout: Arc::clone(&self.layout),
            values: self.layout.chart_from_theta_order(theta),
        }
    }

    /// A closure's theta-order vector (a gradient, say) as a point in this layout, with `outside`
    /// supplying, in chart order, the blocks theta does not contain.
    pub(crate) fn with_theta_order_blocks(&self, theta: &[f64], outside: Vec<f64>) -> Result<Self> {
        let layout = &self.layout;
        if theta.len() != layout.theta_dimension()
            || theta.len() + outside.len() != layout.dimension()
        {
            return Err(MantraError::Numerical(format!(
                "a closure returned {} theta coordinates and {} outside theta, but the fitted \
                 chart has {} and {}",
                theta.len(),
                outside.len(),
                layout.theta_dimension(),
                layout.dimension() - layout.theta_dimension()
            )));
        }
        let mut flat = theta.to_vec();
        flat.extend(outside);
        Ok(self.with_theta_order_vec(&flat))
    }

    /// `self - alpha * direction`, coordinate by coordinate.
    pub(crate) fn stepped_against(&self, direction: &Self, alpha: f64) -> Self {
        debug_assert_eq!(self.layout, direction.layout);
        Self {
            layout: Arc::clone(&self.layout),
            values: self
                .values
                .iter()
                .zip(&direction.values)
                .map(|(x, d)| x - alpha * d)
                .collect(),
        }
    }

    /// The same layout with every coordinate mapped through `f`, which is told the coordinate's
    /// block.
    pub(crate) fn map(&self, mut f: impl FnMut(ParameterBlockKind, f64) -> f64) -> Self {
        let mut values = Vec::with_capacity(self.values.len());
        for (kind, range) in self.layout.blocks() {
            values.extend(self.values[range].iter().map(|value| f(kind, *value)));
        }
        Self {
            layout: Arc::clone(&self.layout),
            values,
        }
    }

    /// Euclidean norm over every coordinate.
    pub(crate) fn norm(&self) -> f64 {
        self.values
            .iter()
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt()
    }

    /// Euclidean inner product over every coordinate.
    pub(crate) fn dot(&self, other: &Self) -> f64 {
        debug_assert_eq!(self.layout, other.layout);
        self.values
            .iter()
            .zip(&other.values)
            .map(|(x, y)| x * y)
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ParameterBlockKind::{Fixed, GroupSigma, MixtureWeights, Omega, Pi, Residual, Rho};

    /// Distinct, recognizable values: block `b`, entry `i` is `10 * (b + 1) + i`.
    fn labelled(lengths: &[(ParameterBlockKind, usize)]) -> JointCoordinates {
        JointCoordinates::from_blocks(
            lengths
                .iter()
                .enumerate()
                .map(|(block, (kind, length))| {
                    (
                        *kind,
                        (0..*length)
                            .map(|entry| (10 * (block + 1) + entry) as f64)
                            .collect(),
                    )
                })
                .collect(),
        )
        .unwrap()
    }

    /// The plan shapes the single-tier fitters meet: eta-only, IOV, IOV with a period block,
    /// group, group with occasion and period, and a fitted mixture.
    fn joint_shapes() -> Vec<Vec<(ParameterBlockKind, usize)>> {
        vec![
            vec![(Fixed, 3), (Omega, 6), (Residual, 2)],
            vec![(Fixed, 3), (Omega, 3), (Pi, 1), (Residual, 2)],
            vec![(Fixed, 2), (Omega, 3), (Pi, 3), (Rho, 1), (Residual, 1)],
            vec![
                (Fixed, 2),
                (Omega, 1),
                (GroupSigma { tier: 0 }, 3),
                (Residual, 2),
            ],
            vec![
                (Fixed, 2),
                (Omega, 1),
                (Pi, 1),
                (Rho, 1),
                (GroupSigma { tier: 0 }, 1),
                (Residual, 2),
            ],
            vec![(Fixed, 4), (Omega, 6), (Residual, 2), (MixtureWeights, 2)],
            // A held parameter only shortens a block; an entirely held block is length zero.
            vec![(Fixed, 0), (Omega, 1), (Residual, 1)],
        ]
    }

    #[test]
    fn chart_order_is_fixed_then_covariances_inside_out_then_residual_then_weights() {
        let point = labelled(&[
            (Residual, 1),
            (MixtureWeights, 1),
            (GroupSigma { tier: 0 }, 1),
            (Rho, 1),
            (Pi, 1),
            (Omega, 1),
            (Fixed, 1),
        ]);
        // Named in reverse; flattened in chart order regardless.
        assert_eq!(point.to_vec(), [70.0, 60.0, 50.0, 40.0, 30.0, 10.0, 20.0]);
        assert_eq!(
            point.to_theta_order_vec(),
            [70.0, 10.0, 60.0, 50.0, 40.0, 30.0, 20.0],
            "theta order is [fixed; residual; omega; pi; rho; sigma_group], weights appended"
        );
    }

    #[test]
    fn flattening_and_the_theta_permutation_round_trip_for_every_plan_shape() {
        for shape in joint_shapes() {
            let point = labelled(&shape);
            let layout = point.layout();
            assert_eq!(
                layout.dimension(),
                shape.iter().map(|(_, n)| n).sum::<usize>()
            );
            assert_eq!(point.with_vec(&point.to_vec()).to_vec(), point.to_vec());
            let theta = point.to_theta_order_vec();
            assert_eq!(
                point.with_theta_order_vec(&theta).to_vec(),
                point.to_vec(),
                "{shape:?}"
            );
            for (kind, length) in &shape {
                assert_eq!(point.block(*kind).len(), *length, "{shape:?} {kind:?}");
            }
            // The per-coordinate map agrees with the flattening, and misses only the weights.
            for index in 0..layout.dimension() {
                match layout.theta_index(index) {
                    Some(theta_index) => assert_eq!(theta[theta_index], point.to_vec()[index]),
                    None => assert_eq!(layout.kind_at(index), MixtureWeights),
                }
            }
            assert_eq!(
                layout.theta_dimension(),
                layout.dimension() - layout.range(MixtureWeights).len()
            );
        }
    }

    #[test]
    fn a_theta_order_gradient_and_hessian_are_permuted_block_by_block() {
        let point = labelled(&[(Fixed, 2), (Omega, 1), (Pi, 1), (Residual, 2)]);
        let layout = point.layout();
        // theta = [fixed(2); residual(2); omega(1); pi(1)], labelled by its own index.
        let theta: Vec<f64> = (0..6).map(|i| i as f64).collect();
        assert_eq!(
            layout.theta_vector_in_chart_order(&theta),
            [0.0, 1.0, 4.0, 5.0, 2.0, 3.0]
        );
        let matrix: Vec<Vec<f64>> = (0..6)
            .map(|i| (0..6).map(|j| (10 * i + j) as f64).collect())
            .collect();
        let chart = layout.theta_matrix_in_chart_order(&matrix);
        assert_eq!(chart[2][5], 43.0, "omega row, second residual column");
        assert_eq!(chart[4][0], 20.0, "first residual row, first fixed column");
    }

    #[test]
    fn a_group_chain_layout_carries_one_block_per_tier() {
        // The multi-tier uncertainty chart: `[fixed; omega; sigma tiers; residual]`, against the
        // chain closure's theta `[fixed; residual; omega; sigma tiers]`.
        let chart = [
            (Fixed, 2),
            (Omega, 3),
            (GroupSigma { tier: 0 }, 1),
            (GroupSigma { tier: 1 }, 3),
            (GroupSigma { tier: 2 }, 6),
            (Residual, 1),
        ];
        let theta = [
            Fixed,
            Residual,
            Omega,
            GroupSigma { tier: 0 },
            GroupSigma { tier: 1 },
            GroupSigma { tier: 2 },
        ];
        let layout = CoordinateLayout::new(&chart, &theta).unwrap();
        assert_eq!(layout.dimension(), 16);
        assert_eq!(layout.theta_dimension(), 16);
        assert_eq!(layout.range(Omega), 2..5);
        assert_eq!(layout.range(GroupSigma { tier: 1 }), 6..9);
        assert_eq!(layout.range(GroupSigma { tier: 2 }), 9..15);
        assert_eq!(layout.range(Residual), 15..16);
        assert_eq!(layout.theta_range(Residual), 2..3);
        assert_eq!(layout.theta_range(GroupSigma { tier: 2 }), 10..16);
        let values: Vec<f64> = (0..16).map(|i| i as f64).collect();
        let reordered = layout.to_theta_order(&values);
        assert_eq!(reordered[2], 15.0, "residual moves up to follow fixed");
        assert_eq!(layout.chart_from_theta_order(&reordered), values);
    }

    #[test]
    fn a_block_outside_the_layout_or_named_twice_is_an_error_not_a_dropped_coordinate() {
        assert!(JointCoordinates::from_blocks(vec![
            (Fixed, vec![1.0]),
            (GroupSigma { tier: 1 }, vec![2.0]),
        ])
        .is_err());
        assert!(
            JointCoordinates::from_blocks(vec![(Fixed, vec![1.0]), (Fixed, vec![2.0])]).is_err()
        );
        assert!(CoordinateLayout::new(&[(Fixed, 1)], &[Fixed, Omega]).is_err());
    }

    /// Issue #231: the norm and inner product used to enumerate the blocks by hand and left the
    /// group covariance out. Every registered block counts.
    #[test]
    fn the_norm_and_inner_product_include_every_block() {
        let shape = [
            (Fixed, 1),
            (Omega, 1),
            (Pi, 1),
            (Rho, 1),
            (GroupSigma { tier: 0 }, 1),
            (Residual, 1),
            (MixtureWeights, 1),
        ];
        let ones = labelled(&shape).map(|_, _| 1.0);
        assert_eq!(ones.norm(), 7.0_f64.sqrt());
        assert_eq!(ones.dot(&ones), 7.0);
        for (kind, _) in shape {
            let without = ones.map(|block, value| if block == kind { 0.0 } else { value });
            assert_eq!(without.dot(&ones), 6.0, "{kind:?} contributes");
            assert_eq!(without.norm(), 6.0_f64.sqrt(), "{kind:?} contributes");
        }
    }

    #[test]
    fn stepping_and_mapping_touch_every_block() {
        let shape = [
            (Fixed, 1),
            (Omega, 1),
            (Pi, 1),
            (Rho, 1),
            (GroupSigma { tier: 0 }, 1),
            (Residual, 1),
            (MixtureWeights, 1),
        ];
        let point = labelled(&shape);
        let ones = point.map(|_, _| 1.0);
        assert_eq!(
            point.stepped_against(&ones, 0.5).to_vec(),
            [9.5, 19.5, 29.5, 39.5, 49.5, 59.5, 69.5]
        );
        let doubled_omega =
            point.map(|kind, value| if kind == Omega { 2.0 * value } else { value });
        assert_eq!(doubled_omega.omega(), [40.0]);
        assert_eq!(doubled_omega.fixed(), [10.0]);
    }
}

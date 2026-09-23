//! Order-specific, kernel-agnostic `DualNumber` seeding for `ExecutableModelPlan`'s individual-
//! parameter/state evaluators (issue #214). Every derivative order (value, first-order forward,
//! eta-only second-order, joint second-order, joint higher-order, plus the directional-JVP
//! variants) needs exactly one seeding recipe, independent of which structural component kind is
//! being evaluated — the kernel-specific part is which ids get evaluated against the seeded maps,
//! not how the maps themselves are built. These functions used to be duplicated once per kernel
//! (each kernel's own hand-written `*_values` family in this file) and, separately, once more in
//! `mantra-engine::ode` for `generic_ode`'s own seeding (which could not reuse this crate's copies
//! across the dependency boundary); moving the canonical implementation here lets every kernel's
//! generic `*_values_forward<T: DualNumber>` accessor and `mantra-engine::ode` share one body.
//!
//! `kappa` (occasion-level random effects, issue #52 Stage 2) and `masked_indices` (`iov_lumped`'s
//! inactive-occasion-group masking, issue #183) are optional parameters on the orders that support
//! them today, rather than separate `_with_kappa`/`_masked` functions: passing `kappa: None` and
//! `masked_indices: &[]` reproduces the unparametrized behavior exactly (verified byte-for-byte
//! against the pre-unification `ode::seed_*` functions and this file's former per-kernel-hand-
//! written seeding blocks). No new (kernel, order, kappa/masked) combination is introduced beyond
//! what a hand-written accessor already exercised.

use std::collections::BTreeMap;

use mantra_types::SemanticId;

use crate::{
    seeded_second_order_dual, DualNumber, ExecutableModelPlan, ForwardValue, GradingPolicy,
    HigherOrderDual, SecondOrderDual,
};

/// `id -> position in the `[fixed_log_coordinates(); eta_ids]` joint coordinate — the same
/// convention every forward-mode seeding below uses.
impl ExecutableModelPlan {
    pub fn coordinate_index(&self) -> BTreeMap<SemanticId, usize> {
        let mut index = BTreeMap::new();
        for (position, id) in self.fixed_parameter_ids.iter().enumerate() {
            index.insert(id.clone(), position);
        }
        for (position, id) in self.eta_ids.iter().enumerate() {
            index.insert(id.clone(), self.fixed_parameter_ids.len() + position);
        }
        index
    }

    /// Value-only seeding: every fixed parameter and eta as a dimension-0 `ForwardValue` (no
    /// derivative coordinates at all), matching `matrix_exponential_values`'s existing convention
    /// for its own value-only wrapper. `kappa`, when present, is seeded the same way alongside eta.
    pub fn seed_value(
        &self,
        eta: &[f64],
        kappa: Option<&[f64]>,
    ) -> (
        BTreeMap<SemanticId, ForwardValue>,
        BTreeMap<SemanticId, ForwardValue>,
    ) {
        let fixed = self
            .model
            .parameters
            .iter()
            .map(|parameter| (parameter.id.clone(), ForwardValue::constant(parameter.value, 0)))
            .collect();
        let mut random: BTreeMap<_, _> = self
            .eta_ids
            .iter()
            .cloned()
            .zip(eta.iter().map(|&e| ForwardValue::constant(e, 0)))
            .collect();
        if let (Some(kappa), Some(occasion_block)) = (kappa, &self.occasion_block) {
            random.extend(
                occasion_block
                    .kappa_ids
                    .iter()
                    .cloned()
                    .zip(kappa.iter().map(|&k| ForwardValue::constant(k, 0))),
            );
        }
        (fixed, random)
    }

    /// Seeds every declared population parameter and every eta as a `ForwardValue` in the joint
    /// `[fixed_log_coordinates(); eta_ids]` coordinate (dimension `p + q`) — the standard forward-
    /// mode seeding for first-order sensitivities.
    pub fn seed_fixed_and_random(
        &self,
        eta: &[f64],
    ) -> (
        BTreeMap<SemanticId, ForwardValue>,
        BTreeMap<SemanticId, ForwardValue>,
    ) {
        let dimension = self.fixed_parameter_ids.len() + self.eta_ids.len();
        let fixed = self
            .model
            .parameters
            .iter()
            .map(|parameter| {
                let mut derivatives = vec![0.0; dimension];
                if let Some(index) = self
                    .fixed_parameter_ids
                    .iter()
                    .position(|id| *id == parameter.id)
                {
                    let (d1, _, _, _) = parameter.domain.coordinate_derivatives(parameter.value);
                    derivatives[index] = d1;
                }
                (
                    parameter.id.clone(),
                    ForwardValue {
                        value: parameter.value,
                        derivatives,
                    },
                )
            })
            .collect();
        let random = self
            .eta_ids
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, id)| {
                let mut derivatives = vec![0.0; dimension];
                derivatives[self.fixed_parameter_ids.len() + index] = 1.0;
                (
                    id,
                    ForwardValue {
                        value: eta[index],
                        derivatives,
                    },
                )
            })
            .collect();
        (fixed, random)
    }

    /// Seeds every declared population parameter and every eta as a `ForwardValue` carrying `k =
    /// directions.len()` caller-chosen tangent columns instead of `seed_fixed_and_random`'s full
    /// `[fixed_log_coordinates(); eta_ids]` standard basis — the directional/JVP primitive's own
    /// seeding (issue #128). Each `directions[j]` is a vector in that same joint coordinate; a
    /// given id's column-`j` tangent is `directions[j][coordinate_index(id)]`, contracted through
    /// the same `ParameterDomain::coordinate_derivatives` chart factor `seed_fixed_and_random`
    /// uses (etas have no chart, so their tangent is the raw `directions[j][idx]`). `k` need not
    /// equal `fixed_parameter_ids.len() + eta_ids.len()` — that is the entire point of this
    /// seeding.
    pub fn seed_fixed_and_random_directional(
        &self,
        eta: &[f64],
        directions: &[Vec<f64>],
    ) -> (
        BTreeMap<SemanticId, ForwardValue>,
        BTreeMap<SemanticId, ForwardValue>,
    ) {
        let k = directions.len();
        let coordinate_of = self.coordinate_index();
        let fixed = self
            .model
            .parameters
            .iter()
            .map(|parameter| {
                let derivatives = if let Some(&idx) = coordinate_of.get(&parameter.id) {
                    let (d1, _, _, _) = parameter.domain.coordinate_derivatives(parameter.value);
                    directions.iter().map(|v| v[idx] * d1).collect()
                } else {
                    vec![0.0; k]
                };
                (
                    parameter.id.clone(),
                    ForwardValue {
                        value: parameter.value,
                        derivatives,
                    },
                )
            })
            .collect();
        let random = self
            .eta_ids
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, id)| {
                let idx = self.fixed_parameter_ids.len() + index;
                let derivatives = directions.iter().map(|v| v[idx]).collect();
                (
                    id,
                    ForwardValue {
                        value: eta[index],
                        derivatives,
                    },
                )
            })
            .collect();
        (fixed, random)
    }

    /// Seeds fixed effects as `SecondOrderDual` constants and every eta as a `SecondOrderDual` in
    /// the eta-only coordinate (dimension `q`, or `q + r` when `kappa` is given a occasion-level
    /// group's own kappa alongside eta — issue #52 Stage 2). `masked_indices` (issue #183) seeds
    /// those eta indices as an exact `SecondOrderDual` *constant* at 0.0 — never given a coordinate
    /// tangent — rather than as a genuine coordinate: a masked eta's *unmasked* partial derivative
    /// can be nonzero even at `eta = 0` (e.g. in a summed occasion expression like
    /// `CL * exp(eta_1 + eta_2 + eta_3)`), so the derivative itself, not merely the value, must be
    /// zero — which constant-seeding guarantees automatically through every product/composition
    /// rule. Callers combine masking here with `with_transform_masked_definitions` when any masked
    /// index has a declared transform (issue #110): this seeding alone is exactly correct for a
    /// masked eta with no transform, but not sufficient for one whose transform's zero-point isn't
    /// itself zero.
    pub fn seed_eta_second_order(
        &self,
        eta: &[f64],
        kappa: Option<&[f64]>,
        masked_indices: &[usize],
    ) -> (
        BTreeMap<SemanticId, SecondOrderDual>,
        BTreeMap<SemanticId, SecondOrderDual>,
    ) {
        let dimension = self.eta_ids.len() + kappa.map_or(0, <[f64]>::len);
        let fixed = self
            .model
            .parameters
            .iter()
            .map(|parameter| {
                (
                    parameter.id.clone(),
                    SecondOrderDual::constant(parameter.value, dimension),
                )
            })
            .collect();
        let mut random: BTreeMap<_, _> = self
            .eta_ids
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, id)| {
                let dual = if masked_indices.contains(&index) {
                    SecondOrderDual::constant(0.0, dimension)
                } else {
                    seeded_second_order_dual(eta[index], index, dimension)
                };
                (id, dual)
            })
            .collect();
        if let (Some(kappa), Some(occasion_block)) = (kappa, &self.occasion_block) {
            let offset = self.eta_ids.len();
            random.extend(occasion_block.kappa_ids.iter().cloned().enumerate().map(
                |(index, id)| {
                    (
                        id,
                        seeded_second_order_dual(kappa[index], offset + index, dimension),
                    )
                },
            ));
        }
        (fixed, random)
    }

    /// Seeds fixed effects and every eta as `SecondOrderDual` in the *joint* `[fixed_log; eta]`
    /// coordinate (dimension `p + q`, or `p + q + r` with an occasion group's `kappa` appended).
    /// `masked_indices` masks eta exactly as `seed_eta_second_order` does. Fixed effects carry the
    /// log-positive chart's exact first- *and* second-order derivative at their own coordinate slot
    /// (`d(exp(theta))/d(theta) = d²(exp(theta))/d(theta)² = parameter`).
    pub fn seed_joint_second_order(
        &self,
        eta: &[f64],
        kappa: Option<&[f64]>,
        masked_indices: &[usize],
    ) -> (
        BTreeMap<SemanticId, SecondOrderDual>,
        BTreeMap<SemanticId, SecondOrderDual>,
    ) {
        let p = self.fixed_parameter_ids.len();
        let dimension = p + self.eta_ids.len() + kappa.map_or(0, <[f64]>::len);
        let fixed = self
            .model
            .parameters
            .iter()
            .map(|parameter| {
                let mut gradient = vec![0.0; dimension];
                let mut hessian = vec![vec![0.0; dimension]; dimension];
                if let Some(index) = self
                    .fixed_parameter_ids
                    .iter()
                    .position(|id| *id == parameter.id)
                {
                    let (d1, d2, _, _) = parameter.domain.coordinate_derivatives(parameter.value);
                    gradient[index] = d1;
                    hessian[index][index] = d2;
                }
                (
                    parameter.id.clone(),
                    SecondOrderDual {
                        value: parameter.value,
                        gradient,
                        hessian,
                    },
                )
            })
            .collect();
        let mut random: BTreeMap<_, _> = self
            .eta_ids
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, id)| {
                let dual = if masked_indices.contains(&index) {
                    SecondOrderDual::constant(0.0, dimension)
                } else {
                    seeded_second_order_dual(eta[index], p + index, dimension)
                };
                (id, dual)
            })
            .collect();
        if let (Some(kappa), Some(occasion_block)) = (kappa, &self.occasion_block) {
            let offset = p + self.eta_ids.len();
            random.extend(occasion_block.kappa_ids.iter().cloned().enumerate().map(
                |(index, id)| {
                    (
                        id,
                        seeded_second_order_dual(kappa[index], offset + index, dimension),
                    )
                },
            ));
        }
        (fixed, random)
    }

    /// Seeds fixed effects and every eta as `SecondOrderDual` at dimension `q + 1`: the first `q`
    /// columns are the dense eta standard basis (identical to `seed_eta_second_order`), and column
    /// `q` carries exactly one caller-chosen fixed-effect optimization-coordinate directional
    /// tangent `theta_fixed_direction` (length `p`), contracted through each fixed parameter's
    /// `ParameterDomain::coordinate_derivatives` chart factor exactly like `seed_joint_second_order`
    /// does for the full standard basis. Eta's own tangent along column `q` is held at exactly 0 —
    /// this seeding is for `d/d(theta direction)[grad_eta NLL]` at *fixed* eta (a mixed second-order
    /// cross term), not a joint eta+theta directional derivative (issue #129 research question 2).
    pub fn seed_eta_second_order_theta_directional(
        &self,
        eta: &[f64],
        theta_fixed_direction: &[f64],
    ) -> (
        BTreeMap<SemanticId, SecondOrderDual>,
        BTreeMap<SemanticId, SecondOrderDual>,
    ) {
        let q = self.eta_ids.len();
        let dimension = q + 1;
        let fixed = self
            .model
            .parameters
            .iter()
            .map(|parameter| {
                let mut gradient = vec![0.0; dimension];
                let mut hessian = vec![vec![0.0; dimension]; dimension];
                if let Some(index) = self
                    .fixed_parameter_ids
                    .iter()
                    .position(|id| *id == parameter.id)
                {
                    let (d1, d2, _, _) = parameter.domain.coordinate_derivatives(parameter.value);
                    let v = theta_fixed_direction[index];
                    gradient[q] = v * d1;
                    hessian[q][q] = v * v * d2;
                }
                (
                    parameter.id.clone(),
                    SecondOrderDual {
                        value: parameter.value,
                        gradient,
                        hessian,
                    },
                )
            })
            .collect();
        let random = self
            .eta_ids
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, id)| {
                let mut gradient = vec![0.0; dimension];
                gradient[index] = 1.0;
                (
                    id,
                    SecondOrderDual {
                        value: eta[index],
                        gradient,
                        hessian: vec![vec![0.0; dimension]; dimension],
                    },
                )
            })
            .collect();
        (fixed, random)
    }

    /// Seeds fixed effects and every eta as `HigherOrderDual` in the joint `[fixed_log; eta]`
    /// coordinate (dimension `p + q`, plus one extra directional column when `fixed_direction` is
    /// given, plus an occasion group's `kappa` when given), graded per `policy` through `max_order`.
    /// `masked_indices` masks eta exactly as `seed_eta_second_order` does, generalized to every
    /// order `HigherOrderDual` carries (constant-seeding zeroes every derivative order at once).
    #[allow(clippy::too_many_arguments)]
    pub fn seed_joint_higher_order_through_directed(
        &self,
        eta: &[f64],
        max_order: u8,
        policy: GradingPolicy,
        fixed_direction: Option<&[f64]>,
        kappa: Option<&[f64]>,
        masked_indices: &[usize],
    ) -> (
        BTreeMap<SemanticId, HigherOrderDual>,
        BTreeMap<SemanticId, HigherOrderDual>,
    ) {
        let p = self.fixed_parameter_ids.len();
        let q = self.eta_ids.len();
        let r = kappa.map_or(0, <[f64]>::len);
        let dimension = p + q + r + usize::from(fixed_direction.is_some());
        let fixed = self
            .model
            .parameters
            .iter()
            .map(|parameter| {
                let dual = match self
                    .fixed_parameter_ids
                    .iter()
                    .position(|id| *id == parameter.id)
                {
                    Some(index) => {
                        let (d1, d2, d3, d4) =
                            parameter.domain.coordinate_derivatives(parameter.value);
                        // Issue #146 round 2: diagonal affine chart-scale multiply. `s == 1.0` (the
                        // `chart_scale: None` default) makes this an exact no-op.
                        let s = self.chart_scale.as_ref().map_or(1.0, |scale| scale[index]);
                        let (d1, d2, d3, d4) =
                            (s * d1, s * s * d2, s * s * s * d3, s * s * s * s * d4);
                        HigherOrderDual::seeded_coordinate_through_order(
                            parameter.value,
                            dimension,
                            max_order,
                            p,
                            policy,
                            index,
                            [d1, d2, d3, d4],
                            fixed_direction.map(|v| (p + q + r, v[index])),
                        )
                    }
                    None => HigherOrderDual::constant_through_order_graded(
                        parameter.value,
                        dimension,
                        max_order,
                        p,
                        policy,
                    ),
                };
                (parameter.id.clone(), dual)
            })
            .collect();
        let mut random: BTreeMap<_, _> = self
            .eta_ids
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, id)| {
                let dual = if masked_indices.contains(&index) {
                    HigherOrderDual::constant_through_order_graded(
                        0.0, dimension, max_order, p, policy,
                    )
                } else {
                    let mut dual = HigherOrderDual::constant_through_order_graded(
                        eta[index], dimension, max_order, p, policy,
                    );
                    dual.d1[p + index] = 1.0;
                    dual
                };
                (id, dual)
            })
            .collect();
        if let (Some(kappa), Some(occasion_block)) = (kappa, &self.occasion_block) {
            let offset = p + q;
            random.extend(occasion_block.kappa_ids.iter().cloned().enumerate().map(
                |(index, id)| {
                    let mut dual = HigherOrderDual::constant_through_order_graded(
                        kappa[index],
                        dimension,
                        max_order,
                        p,
                        policy,
                    );
                    dual.d1[offset + index] = 1.0;
                    (id, dual)
                },
            ));
        }
        (fixed, random)
    }
}

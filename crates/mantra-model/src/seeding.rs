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
    /// Whether subject effect `index` is out of force in the occasion this plan is bound to (issue
    /// #512, [`ExecutableModelPlan::for_occasion`]).
    pub(crate) fn is_masked_effect(&self, index: usize) -> bool {
        self.binding
            .masked_effects
            .as_ref()
            .is_some_and(|masked| masked.contains(&index))
    }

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
    /// `period`, when present, is seeded the same way again, alongside `kappa` (issue #81 Stage
    /// 2a) — a period-level random effect's own kappa, nested within an occasion group's.
    /// `group`, when present, is seeded the same way again, flattened across every tier of
    /// `group_chain` in tier order (issue #81 axis 1) — unlike `kappa`/`period`, a group-level
    /// draw is resolved once per subject rather than switching mid-subject, but it is seeded
    /// identically at dimension 0: no derivative coordinate, just its resolved value.
    /// `masked_indices` (issue #183) seeds those eta indices as the constant `0.0` instead of
    /// their real value — at dimension 0 there is no derivative to zero, so this is simply "use
    /// 0.0 instead of eta[index]", unlike the derivative-carrying orders' masking.
    pub fn seed_value(
        &self,
        eta: &[f64],
        kappa: Option<&[f64]>,
        period: Option<&[f64]>,
        group: Option<&[f64]>,
        masked_indices: &[usize],
    ) -> (
        BTreeMap<SemanticId, ForwardValue>,
        BTreeMap<SemanticId, ForwardValue>,
    ) {
        // Zero-derivative constants of the decision block's width (issue #66 stage 3): `0` for
        // every plan without decision seeds, so every existing consumer is bit-for-bit unchanged.
        let dimension = self
            .decision_seeds
            .as_ref()
            .map_or(0, |layout| layout.dimension);
        let mut fixed: BTreeMap<SemanticId, ForwardValue> = self
            .model
            .parameters
            .iter()
            .map(|parameter| {
                (
                    parameter.id.clone(),
                    ForwardValue::constant(parameter.value, dimension),
                )
            })
            .collect();
        self.extend_fixed_with_covariates(&mut fixed);
        let mut random: BTreeMap<_, _> = self
            .eta_ids
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, id)| {
                let value = if masked_indices.contains(&index) || self.is_masked_effect(index) {
                    0.0
                } else {
                    eta[index]
                };
                (id, ForwardValue::constant(value, dimension))
            })
            .collect();
        if let (Some(kappa), Some(occasion_block)) = (kappa, &self.occasion_block) {
            random.extend(
                occasion_block
                    .kappa_ids
                    .iter()
                    .cloned()
                    .zip(kappa.iter().map(|&k| ForwardValue::constant(k, dimension))),
            );
        }
        if let (Some(period), Some(period_block)) = (period, &self.period_block) {
            random.extend(
                period_block
                    .kappa_ids
                    .iter()
                    .cloned()
                    .zip(period.iter().map(|&k| ForwardValue::constant(k, dimension))),
            );
        }
        if let Some(group) = group {
            random.extend(
                self.group_chain
                    .iter()
                    .flat_map(|tier| tier.group_effect_ids.iter().cloned())
                    .zip(group.iter().map(|&k| ForwardValue::constant(k, dimension))),
            );
        }
        (fixed, random)
    }

    /// Seeds every declared population parameter and every eta as a `ForwardValue` in the joint
    /// `[fixed_log_coordinates(); eta_ids]` coordinate (dimension `p + q`) — the standard forward-
    /// mode seeding for first-order sensitivities.
    ///
    /// Every kernel-generic `seed_*` function in this file merges `resolved_covariates` into
    /// `fixed` directly before returning (see [`ExecutableModelPlan::extend_fixed_with_covariates`]'s
    /// own doc comment) — not merely a convenience: a closed-form kernel's own `*_values`-family
    /// method happens to extend a second time right after seeding, which is harmless (`extend`
    /// with identical keys/values is idempotent), but `generic_ode`'s own dispatch
    /// (`mantra-engine::ode`, sharing this crate's seeding across the dependency boundary) calls
    /// these functions directly and passes the result straight to the ODE solver with **no**
    /// separate extend step of its own, for every derivative order — first-order (this function
    /// and [`Self::seed_fixed_and_random_directional`]), value-only ([`Self::seed_value`]),
    /// eta-only and joint second-order ([`Self::seed_eta_second_order`]/
    /// [`Self::seed_joint_second_order`]), the theta-directional cross term
    /// ([`Self::seed_eta_second_order_theta_directional`]), and joint higher-order
    /// ([`Self::seed_joint_higher_order_through_directed`]). An earlier version of this comment
    /// claimed only this function and its directional sibling needed the merge, based on an
    /// incomplete survey of `generic_ode`'s own callers — every other order turned out to have the
    /// exact same gap, caught one order at a time while building issue #187 Stage 3's remaining
    /// item's validation evidence (categorical/marker legality inside `generic_ode` derivatives):
    /// without it, a covariate reaching `generic_ode` only ever worked when a series breakpoint
    /// happened to insert it into `fixed` directly (`crate::covariates`'s breakpoint queue, applied
    /// by `mantra-engine::ode` itself, independent of this seeding) — a **time-invariant**
    /// covariate, or a marker/categorical-equality leaf whose id never gets a breakpoint for a
    /// given subject (e.g. a marker that never occurs, or a series-backed id used only via
    /// `categorical_covariate_equals` evaluated before its first declared occurrence), had no other
    /// way into `fixed` at all, surfacing as either an "unresolved fixed parameter or covariate"
    /// validation error or, worse, silently as `f64::NAN` inside the RHS closure the solver
    /// evaluates (`ode.rs`'s `rhs`/`jac` closures, and `evaluate_augmented_second_order_rhs`'s own
    /// `ode_tape_forward` call, all map an evaluation error to `NAN` — or, for the second-order
    /// path, treat *any* tape error identically, covariate-missing or not — rather than propagating
    /// it, since a domain error mid-solve is otherwise expected and handled by diffsol's own
    /// step-rejection) — so a missing covariate was previously indistinguishable from a genuine
    /// domain error, and NaN-poisoned every subsequent Newton iteration into
    /// `NonlinearSolverDiverged` instead of surfacing as a clear validation error or a wrong value.
    pub fn seed_fixed_and_random(
        &self,
        eta: &[f64],
    ) -> (
        BTreeMap<SemanticId, ForwardValue>,
        BTreeMap<SemanticId, ForwardValue>,
    ) {
        self.seed_fixed_and_random_with_group(eta, None)
    }

    /// [`Self::seed_fixed_and_random`] for `iov_lumped`'s masking contract (issue #183): every eta
    /// index in `masked_indices` is a `ForwardValue` *constant* at value `0.0` — never given a
    /// coordinate tangent — exactly as `seed_joint_second_order` masks at second order, so an
    /// inactive occasion group's eta contributes nothing to a segment's first-order gradient while
    /// the fixed-effect seeding is untouched. Passing `&[]` is `seed_fixed_and_random` exactly.
    pub fn seed_fixed_and_random_masked(
        &self,
        eta: &[f64],
        masked_indices: &[usize],
    ) -> (
        BTreeMap<SemanticId, ForwardValue>,
        BTreeMap<SemanticId, ForwardValue>,
    ) {
        let (fixed, mut random) = self.seed_fixed_and_random(eta);
        let dimension = self.fixed_parameter_ids.len() + self.eta_ids.len();
        for &index in masked_indices {
            if let Some(id) = self.eta_ids.get(index) {
                random.insert(id.clone(), ForwardValue::constant(0.0, dimension));
            }
        }
        (fixed, random)
    }

    /// Group-aware sibling of `seed_fixed_and_random` (issue #81 axis 1, phase 4b-i): identical
    /// `[fixed_log_coordinates(); eta_ids]` seeding, with a subject's resolved group vector (see
    /// `group_dimension`) appended as its own trailing coordinate range when present — the
    /// `generic_ode`/`matrix_exponential` analogue of `seed_value`'s own `group` extension, needed
    /// because both kernels' plain `simulate_subject` reuse this first-order-seeded function
    /// rather than `seed_value` (issue #117: the augmented-ODE machinery both kernels share is
    /// seeded uniformly regardless of whether derivatives are ultimately kept).
    pub fn seed_fixed_and_random_with_group(
        &self,
        eta: &[f64],
        group: Option<&[f64]>,
    ) -> (
        BTreeMap<SemanticId, ForwardValue>,
        BTreeMap<SemanticId, ForwardValue>,
    ) {
        let dimension =
            self.fixed_parameter_ids.len() + self.eta_ids.len() + group.map_or(0, <[f64]>::len);
        let mut fixed: BTreeMap<SemanticId, ForwardValue> = self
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
        self.extend_fixed_with_covariates(&mut fixed);
        let mut random: BTreeMap<_, _> = self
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
        if let Some(group) = group {
            let offset = self.fixed_parameter_ids.len() + self.eta_ids.len();
            random.extend(
                self.group_chain
                    .iter()
                    .flat_map(|tier| tier.group_effect_ids.iter().cloned())
                    .enumerate()
                    .map(|(index, id)| {
                        let mut derivatives = vec![0.0; dimension];
                        derivatives[offset + index] = 1.0;
                        (
                            id,
                            ForwardValue {
                                value: group[index],
                                derivatives,
                            },
                        )
                    }),
            );
        }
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
        let mut fixed: BTreeMap<SemanticId, ForwardValue> = self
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
        // See `seed_fixed_and_random`'s own doc comment for why this function merges covariates
        // in directly, unlike every other `seed_*` sibling in this file.
        self.extend_fixed_with_covariates(&mut fixed);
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
    /// `period`, when present alongside a period-level block (issue #81 Stage 2a), is seeded at
    /// its own coordinate range, appended after `kappa`'s: `[eta; kappa; period]`. `group`, when
    /// present, is appended once more after `period`'s: `[eta; kappa; period; group]` (issue #81
    /// axis 1). No production entry point drives a group-bearing plan through this order yet
    /// (phase 4b-i is value-only); this parameter exists for signature symmetry with
    /// `seed_value`/`seed_joint_second_order` and is exercised only by `group: None` today.
    pub fn seed_eta_second_order(
        &self,
        eta: &[f64],
        kappa: Option<&[f64]>,
        period: Option<&[f64]>,
        group: Option<&[f64]>,
        masked_indices: &[usize],
    ) -> (
        BTreeMap<SemanticId, SecondOrderDual>,
        BTreeMap<SemanticId, SecondOrderDual>,
    ) {
        let dimension = self.eta_ids.len()
            + kappa.map_or(0, <[f64]>::len)
            + period.map_or(0, <[f64]>::len)
            + group.map_or(0, <[f64]>::len);
        let mut fixed: BTreeMap<SemanticId, SecondOrderDual> = self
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
        self.extend_fixed_with_covariates(&mut fixed);
        let mut random: BTreeMap<_, _> = self
            .eta_ids
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, id)| {
                let dual = if masked_indices.contains(&index) || self.is_masked_effect(index) {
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
        if let (Some(period), Some(period_block)) = (period, &self.period_block) {
            let offset = self.eta_ids.len() + kappa.map_or(0, <[f64]>::len);
            random.extend(
                period_block
                    .kappa_ids
                    .iter()
                    .cloned()
                    .enumerate()
                    .map(|(index, id)| {
                        (
                            id,
                            seeded_second_order_dual(period[index], offset + index, dimension),
                        )
                    }),
            );
        }
        if let Some(group) = group {
            let offset =
                self.eta_ids.len() + kappa.map_or(0, <[f64]>::len) + period.map_or(0, <[f64]>::len);
            random.extend(
                self.group_chain
                    .iter()
                    .flat_map(|tier| tier.group_effect_ids.iter().cloned())
                    .enumerate()
                    .map(|(index, id)| {
                        (
                            id,
                            seeded_second_order_dual(group[index], offset + index, dimension),
                        )
                    }),
            );
        }
        (fixed, random)
    }

    /// Seeds fixed effects and every eta as `SecondOrderDual` in the *joint* `[fixed_log; eta]`
    /// coordinate (dimension `p + q`, or `p + q + r` with an occasion group's `kappa` appended, or
    /// `p + q + r + s` with a period group's own kappa appended again after `kappa` — issue #81
    /// Stage 2a phase 3b, the joint/Gate-B sibling of `seed_eta_second_order`'s own period
    /// extension), or `p + q + r + s + t` with a resolved group vector appended once more after
    /// `period` (issue #81 axis 1; unexercised in production today — see `seed_eta_second_order`'s
    /// own note on `group`). `masked_indices` masks eta exactly as `seed_eta_second_order` does.
    /// Fixed effects carry the log-positive chart's exact first- *and* second-order derivative at
    /// their own coordinate slot (`d(exp(theta))/d(theta) = d²(exp(theta))/d(theta)² = parameter`).
    pub fn seed_joint_second_order(
        &self,
        eta: &[f64],
        kappa: Option<&[f64]>,
        period: Option<&[f64]>,
        group: Option<&[f64]>,
        masked_indices: &[usize],
    ) -> (
        BTreeMap<SemanticId, SecondOrderDual>,
        BTreeMap<SemanticId, SecondOrderDual>,
    ) {
        let p = self.fixed_parameter_ids.len();
        let dimension = p
            + self.eta_ids.len()
            + kappa.map_or(0, <[f64]>::len)
            + period.map_or(0, <[f64]>::len)
            + group.map_or(0, <[f64]>::len);
        let mut fixed: BTreeMap<SemanticId, SecondOrderDual> = self
            .model
            .parameters
            .iter()
            .map(|parameter| {
                let mut gradient = vec![0.0; dimension];
                let mut hessian = crate::FlatSquare::zeros(dimension);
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
        self.extend_fixed_with_covariates(&mut fixed);
        let mut random: BTreeMap<_, _> = self
            .eta_ids
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, id)| {
                let dual = if masked_indices.contains(&index) || self.is_masked_effect(index) {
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
        if let (Some(period), Some(period_block)) = (period, &self.period_block) {
            let offset = p + self.eta_ids.len() + kappa.map_or(0, <[f64]>::len);
            random.extend(
                period_block
                    .kappa_ids
                    .iter()
                    .cloned()
                    .enumerate()
                    .map(|(index, id)| {
                        (
                            id,
                            seeded_second_order_dual(period[index], offset + index, dimension),
                        )
                    }),
            );
        }
        if let Some(group) = group {
            let offset = p
                + self.eta_ids.len()
                + kappa.map_or(0, <[f64]>::len)
                + period.map_or(0, <[f64]>::len);
            random.extend(
                self.group_chain
                    .iter()
                    .flat_map(|tier| tier.group_effect_ids.iter().cloned())
                    .enumerate()
                    .map(|(index, id)| {
                        (
                            id,
                            seeded_second_order_dual(group[index], offset + index, dimension),
                        )
                    }),
            );
        }
        (fixed, random)
    }

    /// Seeds the fixed effects at `moved` (indices into `fixed_parameter_ids`), in that order, as
    /// `SecondOrderDual` coordinates, and every other fixed effect and every eta as a constant at
    /// its value (issue #480): the columns of [`Self::seed_joint_second_order`] at `moved` alone.
    pub fn seed_moved_second_order(
        &self,
        eta: &[f64],
        moved: &[usize],
    ) -> (
        BTreeMap<SemanticId, SecondOrderDual>,
        BTreeMap<SemanticId, SecondOrderDual>,
    ) {
        let dimension = moved.len();
        let mut fixed: BTreeMap<SemanticId, SecondOrderDual> = self
            .model
            .parameters
            .iter()
            .map(|parameter| {
                let mut dual = SecondOrderDual::constant(parameter.value, dimension);
                if let Some(slot) = moved
                    .iter()
                    .position(|&index| self.fixed_parameter_ids[index] == parameter.id)
                {
                    let (d1, d2, _, _) = parameter.domain.coordinate_derivatives(parameter.value);
                    dual.gradient[slot] = d1;
                    dual.hessian[slot][slot] = d2;
                }
                (parameter.id.clone(), dual)
            })
            .collect();
        self.extend_fixed_with_covariates(&mut fixed);
        let random = self
            .eta_ids
            .iter()
            .cloned()
            .zip(
                eta.iter()
                    .map(|&value| SecondOrderDual::constant(value, dimension)),
            )
            .collect();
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
        let mut fixed: BTreeMap<SemanticId, SecondOrderDual> = self
            .model
            .parameters
            .iter()
            .map(|parameter| {
                let mut gradient = vec![0.0; dimension];
                let mut hessian = crate::FlatSquare::zeros(dimension);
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
        self.extend_fixed_with_covariates(&mut fixed);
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
                        hessian: crate::FlatSquare::zeros(dimension),
                    },
                )
            })
            .collect();
        (fixed, random)
    }

    /// Seeds fixed effects and every eta as `HigherOrderDual` in the joint `[fixed_log; eta]`
    /// coordinate (dimension `p + q`, plus one extra directional column when `fixed_direction` is
    /// given), graded per `policy` through `max_order`. `generic_ode`-only: the analytical kernels'
    /// occasion-kappa/`iov_lumped`-masked higher-order seeding goes through the separate, already
    /// covariate-aware `joint_higher_order_seeds`/`joint_higher_order_seeds_masked`/
    /// `joint_higher_order_seeds_with_kappa` (this crate), not through this function.
    pub fn seed_joint_higher_order_through_directed(
        &self,
        eta: &[f64],
        max_order: u8,
        policy: GradingPolicy,
        fixed_direction: Option<&[f64]>,
    ) -> (
        BTreeMap<SemanticId, HigherOrderDual>,
        BTreeMap<SemanticId, HigherOrderDual>,
    ) {
        let p = self.fixed_parameter_ids.len();
        let q = self.eta_ids.len();
        let dimension = p + q + usize::from(fixed_direction.is_some());
        let mut fixed: BTreeMap<SemanticId, HigherOrderDual> = self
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
                            fixed_direction.map(|v| (p + q, v[index])),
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
        self.extend_fixed_with_covariates(&mut fixed);
        let random: BTreeMap<_, _> = self
            .eta_ids
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, id)| {
                let mut dual = HigherOrderDual::constant_through_order_graded(
                    eta[index], dimension, max_order, p, policy,
                );
                dual.d1[p + index] = 1.0;
                (id, dual)
            })
            .collect();
        (fixed, random)
    }
}

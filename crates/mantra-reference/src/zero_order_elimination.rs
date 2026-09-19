//! Independent closed-form oracle for `StructuralComponent::OneCompartmentZeroOrderElimination`
//! (issue #63, a follow-up to issue #32's Michaelis-Menten promotion): `dA/dt = -K0`, so
//! `A(t) = max(A0 - K0*t, 0)`. Unlike `nonlinear_ode.rs`'s Michaelis-Menten oracle (needed because
//! MM elimination is genuinely nonlinear and hard to integrate at all), this kinetics is trivial
//! to integrate — what actually needs independent checking is the **clamp's derivative behavior**
//! at and past the exact elimination time `t* = A0/K0`. This module hand-derives that behavior
//! directly on plain `f64`, branch-selecting via explicit comparisons; it never calls
//! `crates/mantra-engine/src/zero_order_elimination.rs`'s `DualNumber::max`-based production
//! kernel, so this is a genuinely separate code path checking the same mathematical claim, not a
//! second call into the same primitive.
//!
//! `A` is affine in `K0` on each branch (`A0 - K0*t` before depletion, the constant `0` after), so
//! unlike Michaelis-Menten's Lambert-W identity, every derivative order beyond the first is
//! exactly zero on both branches — there is no hand-derived-formula scope limit forcing this
//! oracle to stop at second order the way `nonlinear_ode.rs` does.
//!
//! At the exact tie (`A0 - K0*t == 0` to the last bit), this module averages the two branches'
//! values/derivatives, matching `crates/mantra-model/src/higher_order_dual.rs`'s own documented
//! `min`/`max` tie-breaking convention (already independently unit-tested at the grammar level,
//! `min_max_select_the_correct_branch_and_average_at_an_exact_tie`) rather than inventing a new
//! one here — the point of this oracle is to check production's *use* of that convention on a
//! genuine multi-dose trajectory, not to re-litigate the convention itself.

use crate::jet::Jet3;
use std::cmp::Ordering;

/// Exact closed-form state `A(t) = max(A0 - K0*t, 0)`.
pub fn zero_order_elimination_state(k0: f64, a0: f64, t: f64) -> f64 {
    (a0 - k0 * t).max(0.0)
}

/// State plus exact sensitivity `dA/dK0` (with respect to the *individual* `K0` entering this
/// segment — the calling example chain-rules this into `[log K0, eta_K0]`, the same division of
/// labor `michaelis_menten_independent_oracle_validation.rs` uses for `dA/dVmax`). Branch
/// selection mirrors production's `DualNumber::max` convention (see module doc comment): the
/// depleted branch's derivative `-t` strictly before the elimination time, `0` strictly after,
/// and their average at an exact tie.
pub fn zero_order_elimination_state_and_sensitivity(k0: f64, a0: f64, t: f64) -> (f64, f64) {
    let depleted = a0 - k0 * t;
    debug_assert!(depleted.is_finite());
    match depleted.partial_cmp(&0.0).expect("finite depleted amount") {
        Ordering::Greater => (depleted, -t),
        Ordering::Less => (0.0, 0.0),
        Ordering::Equal => (0.0, -0.5 * t),
    }
}

/// State plus exact sensitivity and second derivative `d^2A/dK0^2` — identically zero on both
/// branches (and so at the tie too), since `A` is affine in `K0` on each branch. Provided for
/// symmetry with `nonlinear_ode::michaelis_menten_state_and_second_order_sensitivity`, so the
/// calling example can validate the full joint Hessian, not just the gradient.
pub fn zero_order_elimination_state_and_second_order_sensitivity(
    k0: f64,
    a0: f64,
    t: f64,
) -> (f64, f64, f64) {
    let (state, d_k0) = zero_order_elimination_state_and_sensitivity(k0, a0, t);
    (state, d_k0, 0.0)
}

/// `A(t) = max(a0 - k0*t, 0)` as a [`Jet3`] in whatever coordinates `k0` and `a0` are jets of
/// (issue #105: `a0` may be a parameter-dependent baseline or a state carried across a dose). The
/// branch is chosen by explicit comparison, with the same exact-tie average as above, so every
/// derivative order comes from the jet arithmetic of the surviving affine branch: nonzero
/// derivatives of the baseline and of `k0` (through `a0 - k0*t`) before depletion, identically
/// zero after.
pub fn zero_order_elimination_jet(k0: &Jet3, a0: &Jet3, t: f64) -> Jet3 {
    let depleted = a0.sub(&k0.scale(t));
    match depleted
        .v
        .partial_cmp(&0.0)
        .expect("finite depleted amount")
    {
        Ordering::Greater => depleted,
        Ordering::Less => Jet3::constant(depleted.m, 0.0),
        Ordering::Equal => depleted.scale(0.5),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jet_carries_baseline_and_rate_derivatives_before_depletion_and_none_after() {
        let (k0, a0) = (20.0, 100.0);
        let before =
            zero_order_elimination_jet(&Jet3::variable(2, 0, k0), &Jet3::variable(2, 1, a0), 2.0);
        assert_eq!(before.v, 60.0);
        assert_eq!(before.g, vec![-2.0, 1.0]);
        assert!(before.h.iter().chain(&before.t).all(|x| *x == 0.0));
        let after =
            zero_order_elimination_jet(&Jet3::variable(2, 0, k0), &Jet3::variable(2, 1, a0), 6.0);
        assert_eq!(after.v, 0.0);
        assert!(after
            .g
            .iter()
            .chain(&after.h)
            .chain(&after.t)
            .all(|x| *x == 0.0));
        // A baseline that is itself nonlinear in the coordinates keeps its curvature: a0 = 50 e^x.
        let curved = zero_order_elimination_jet(
            &Jet3::constant(1, k0),
            &Jet3::variable(1, 0, 0.0).exp().scale(50.0),
            1.0,
        );
        assert!((curved.t_at(0, 0, 0) - 50.0).abs() < 1e-12);
    }

    #[test]
    fn state_matches_dose_at_t_zero() {
        assert_eq!(zero_order_elimination_state(20.0, 100.0, 0.0), 100.0);
    }

    #[test]
    fn state_is_the_linear_formula_before_depletion() {
        assert!((zero_order_elimination_state(20.0, 100.0, 2.0) - 60.0).abs() < 1e-12);
    }

    #[test]
    fn state_clamps_at_exactly_zero_after_depletion() {
        assert_eq!(zero_order_elimination_state(20.0, 100.0, 8.0), 0.0);
    }

    #[test]
    fn state_is_exactly_zero_at_the_elimination_time() {
        // t* = 100/20 = 5, representable exactly in f64.
        assert_eq!(zero_order_elimination_state(20.0, 100.0, 5.0), 0.0);
    }

    #[test]
    fn sensitivity_matches_finite_difference_away_from_the_kink() {
        let (k0, a0, t) = (20.0, 100.0, 2.0);
        let (_, d_k0) = zero_order_elimination_state_and_sensitivity(k0, a0, t);
        let h = 1e-5 * k0;
        let fd = (zero_order_elimination_state(k0 + h, a0, t)
            - zero_order_elimination_state(k0 - h, a0, t))
            / (2.0 * h);
        assert!((d_k0 - fd).abs() < 1e-6, "closed={d_k0} fd={fd}");
    }

    #[test]
    fn sensitivity_is_exactly_zero_strictly_past_depletion() {
        let (_, d_k0) = zero_order_elimination_state_and_sensitivity(20.0, 100.0, 8.0);
        assert_eq!(d_k0, 0.0);
    }

    #[test]
    fn sensitivity_matches_the_linear_formula_strictly_before_depletion() {
        let (_, d_k0) = zero_order_elimination_state_and_sensitivity(20.0, 100.0, 2.0);
        assert_eq!(d_k0, -2.0);
    }

    #[test]
    fn sensitivity_averages_the_two_branches_at_an_exact_tie() {
        let (state, d_k0) = zero_order_elimination_state_and_sensitivity(20.0, 100.0, 5.0);
        assert_eq!(state, 0.0);
        // Average of the depleted branch's -t=-5 and the zero branch's 0.
        assert_eq!(d_k0, -2.5);
    }

    #[test]
    fn second_order_sensitivity_is_zero_everywhere() {
        for &t in &[0.0, 2.0, 5.0, 8.0] {
            let (_, _, d2_k0) =
                zero_order_elimination_state_and_second_order_sensitivity(20.0, 100.0, t);
            assert_eq!(d2_k0, 0.0);
        }
    }
}

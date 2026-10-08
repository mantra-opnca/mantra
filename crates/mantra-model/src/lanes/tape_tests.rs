//! Each lane of the lane tape walk is the scalar tape walk.
//!
//! `JetAlgebra` is not imported here: the scalar side goes through `DualNumber`, and a module
//! holding both in method scope cannot name their shared operations.

use serde_json::{json, Value};

use super::{LaneCarrier, LaneMask, Laned};
use crate::{
    load_model_package, DualNumber, ExecutableModelPlan, FirstOrderFixed, HigherOrderDual,
    SecondOrderFixed,
};

const LANES: usize = 4;

/// Two compartments whose derivatives use every op with a lane form: a four-term sum, a
/// logarithm outside any branch, and a `select` on a covariate with a logarithm in one branch and
/// a division in the other.
fn plan(second: Value) -> ExecutableModelPlan {
    let fixed = |id: &str| json!({"op": "fixed", "id": id});
    let individual = |name: &str, typical: &str, effect: &str| {
        json!({"id": name, "unit": {"symbol": "1"}, "expression": {"op": "multiply", "args": [
            fixed(typical), {"op": "exp", "arg": {"op": "random_effect", "id": effect}}]}})
    };
    let parameter = |id: &str, value: f64, role: &str| json!({"id": id, "value": value, "unit": {"symbol": "1"}, "domain": "positive", "role": role});
    let first = json!({"op": "add", "args": [
        {"op": "negate", "arg": {"op": "multiply", "args": [ind("ka"), state("A")]}},
        {"op": "divide",
         "numerator": {"op": "log", "arg": {"op": "add", "args": [state("A"), {"op": "constant", "value": 1.0}]}},
         "denominator": ind("ke")},
        {"op": "multiply", "args": [ind("ke"), state("B")]},
        {"op": "constant", "value": 0.1}
    ]});
    let package = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "lane-tape",
            "parameters": [parameter("KA", 1.2, "structural"), parameter("KE", 0.3, "structural"),
                           parameter("SIG", 0.1, "residual")],
            "random_effects": [{"id": "IIV", "effects": ["ETA_KA", "ETA_KE"],
                                "covariance": [[0.1, 0.0], [0.0, 0.1]]}],
            "individual_parameters": [individual("ka", "KA", "ETA_KA"), individual("ke", "KE", "ETA_KE")],
            "components": [{"kind": "generic_ode", "id": "PK", "compartments": ["A", "B"],
                            "derivatives": [first, second],
                            "dosing": {"mode": "direct", "dose_compartment": "A"}}],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": {"compartment": {"id": "B"}},
                           "likelihood": {"kind": "additive_normal", "sigma_add": "SIG"}}]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    });
    load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn ind(id: &str) -> Value {
    json!({"op": "individual", "id": id})
}

fn state(id: &str) -> Value {
    json!({"op": "state", "id": id})
}

fn selecting() -> Value {
    json!({"op": "select", "cmp": "gt",
        "lhs": {"op": "covariate", "id": "WT"}, "rhs": {"op": "constant", "value": 70.0},
        "then": {"op": "subtract",
            "left": {"op": "multiply", "args": [ind("ka"), state("A"), {"op": "log", "arg": state("B")}]},
            "right": {"op": "multiply", "args": [{"op": "exp", "arg": {"op": "negate", "arg": state("B")}}, state("B")]}},
        "otherwise": {"op": "divide",
            "numerator": {"op": "subtract", "left": state("A"), "right": state("B")},
            "denominator": {"op": "add", "args": [ind("ke"), state("B")]}}})
}

/// A scalar carrier of four coordinates with a lane form.
trait Carrier: DualNumber + Laned<LANES> {
    const NAME: &'static str;
    /// A value with a unit first derivative in one coordinate.
    fn seed(value: f64, coordinate: usize) -> Self;
    /// Every stored entry.
    fn entries(&self) -> Vec<f64>;
}

impl Carrier for FirstOrderFixed<4> {
    const NAME: &'static str = "FirstOrderFixed";
    fn seed(value: f64, coordinate: usize) -> Self {
        let mut seed = Self::constant(value, 4);
        seed.derivatives[coordinate] = 1.0;
        seed
    }
    fn entries(&self) -> Vec<f64> {
        std::iter::once(self.value)
            .chain(self.derivatives)
            .collect()
    }
}

impl Carrier for SecondOrderFixed<4> {
    const NAME: &'static str = "SecondOrderFixed";
    fn seed(value: f64, coordinate: usize) -> Self {
        let mut seed = Self::constant(value, 4);
        seed.gradient[coordinate] = 1.0;
        seed
    }
    fn entries(&self) -> Vec<f64> {
        std::iter::once(self.value)
            .chain(self.gradient)
            .chain(self.hessian.into_iter().flatten())
            .collect()
    }
}

impl Carrier for HigherOrderDual {
    const NAME: &'static str = "HigherOrderDual";
    fn seed(value: f64, coordinate: usize) -> Self {
        let mut seed = Self::constant_through_order(value, 4, 4);
        seed.d1[coordinate] = 1.0;
        seed
    }
    fn entries(&self) -> Vec<f64> {
        std::iter::once(self.value)
            .chain(self.d1.iter().copied())
            .chain(self.d2.as_flat_slice().iter().copied())
            .chain(self.d3.as_packed_slice().iter().copied())
            .chain(self.d4.as_packed_slice().iter().copied())
            .collect()
    }
}

/// A NaN's sign and payload are not a property of the computation.
fn bits(entries: &[f64]) -> Vec<u64> {
    entries
        .iter()
        .map(|value| {
            if value.is_nan() {
                f64::NAN.to_bits()
            } else {
                value.to_bits()
            }
        })
        .collect()
}

#[derive(Clone, Copy)]
struct Lane {
    weight: f64,
    eta_ka: f64,
    a: f64,
    b: f64,
}

const PLAIN: Lane = Lane {
    weight: 80.0,
    eta_ka: 0.2,
    a: 3.0,
    b: 2.0,
};

/// One lane's leaves, in the tape's leaf order. A state carries derivatives of every order in
/// every coordinate, as a state inside a solve does; its value is `value`.
fn leaves<C: Carrier>(plan: &ExecutableModelPlan, lane: Lane) -> [Vec<C>; 3] {
    let dense = |value: f64| {
        C::seed(value, 0)
            .multiply(&C::seed(1.0, 2))
            .add(&C::seed(0.0, 3).exp().multiply(&C::seed(1.0, 1)))
            .subtract(&C::constant(1.0, 4))
    };
    let of = |id: &str| match id {
        "KA" => C::seed(1.2, 0),
        "KE" => C::seed(0.5, 1),
        "WT" => C::constant(lane.weight, 4),
        "ETA_KA" => C::seed(lane.eta_ka, 2),
        "ETA_KE" => C::seed(0.0, 3),
        "A" => dense(lane.a),
        "B" => dense(lane.b),
        other => panic!("leaf {other}"),
    };
    let (fixed, random, state) = plan.ode_tape_leaf_ids().unwrap();
    [fixed, random, state].map(|ids| ids.iter().map(|id| of(&id.0)).collect())
}

/// The lane walk of four lanes against the scalar walk of each: the lanes the scalar walk
/// finishes are the lanes the mask keeps, and those hold the scalar walk's bits.
fn each_lane_is_its_scalar_walk<C: Carrier>(
    plan: &ExecutableModelPlan,
    lanes: [Lane; LANES],
    sound: [bool; LANES],
) {
    let alone: Vec<[Vec<C>; 3]> = lanes.iter().map(|lane| leaves(plan, *lane)).collect();
    let together: [Vec<<C as Laned<LANES>>::Lanes>; 3] = std::array::from_fn(|kind| {
        (0..alone[0][kind].len())
            .map(|leaf| LaneCarrier::from_lanes(|lane| alone[lane][kind][leaf].clone()))
            .collect()
    });
    let mut scratch = Vec::new();
    let mask = plan
        .ode_tape_forward_in_lanes(&together[0], &together[1], &together[2], &mut scratch)
        .unwrap();
    let slots = plan.ode_tape_output_slots().unwrap();
    for (lane, [fixed, random, state]) in alone.iter().enumerate() {
        let mut scalar = Vec::new();
        let walked = plan.ode_tape_forward_indexed(fixed, random, state, &mut scalar);
        assert_eq!(
            (walked.is_ok(), mask.lane(lane)),
            (sound[lane], sound[lane]),
            "{} lane {lane}: {walked:?}",
            C::NAME
        );
        // One lane through the lane source is the same walk: the scalar carrier is a lane carrier
        // of one lane, and it ends sound exactly where the scalar walk ends.
        let mut one_lane = Vec::new();
        let one = plan
            .ode_tape_forward_in_lanes(fixed, random, state, &mut one_lane)
            .unwrap();
        assert_eq!(one, sound[lane], "{} lane {lane} alone", C::NAME);
        if walked.is_err() {
            continue;
        }
        for slot in slots {
            assert_eq!(
                bits(&one_lane[*slot].entries()),
                bits(&scalar[*slot].entries()),
                "{} lane {lane} alone",
                C::NAME
            );
        }
        for (compartment, slot) in slots.iter().enumerate() {
            assert_eq!(
                bits(&scratch[*slot].lane(lane).entries()),
                bits(
                    &plan
                        .ode_tape_compartment(&scalar, compartment)
                        .unwrap()
                        .entries()
                ),
                "{} lane {lane} compartment {compartment}",
                C::NAME
            );
        }
    }
}

fn every_group<C: Carrier>() {
    let plan = plan(selecting());
    assert!(plan.ode_tape_has_a_lane_form());
    // Lanes on both sides of the `select`. Lane 1 has a negative `B`, whose logarithm is in the
    // branch it does not take; lane 2 takes that branch with the same `B`; lane 3 has the
    // logarithm outside any branch on a negative number.
    each_lane_is_its_scalar_walk::<C>(
        &plan,
        [
            PLAIN,
            Lane {
                weight: 60.0,
                a: 4.0,
                b: -1.0,
                ..PLAIN
            },
            Lane {
                a: 3.5,
                b: -1.0,
                ..PLAIN
            },
            Lane {
                weight: 60.0,
                a: -5.0,
                b: 1.0,
                ..PLAIN
            },
        ],
        [true, true, false, false],
    );
    // Every lane takes the first branch. Lane 1 overflows an exponential, which is no domain
    // error and is not finite; lane 3 takes the logarithm of zero.
    each_lane_is_its_scalar_walk::<C>(
        &plan,
        [
            PLAIN,
            Lane {
                eta_ka: 800.0,
                ..PLAIN
            },
            Lane {
                a: 0.5,
                b: 7.0,
                ..PLAIN
            },
            Lane { b: 0.0, ..PLAIN },
        ],
        [true, false, true, false],
    );
    // Every lane takes the second branch, with a `B` the first branch has no logarithm of; lane 3
    // divides by `ke + B = 0`.
    let other = Lane {
        weight: 60.0,
        b: -0.25,
        ..PLAIN
    };
    each_lane_is_its_scalar_walk::<C>(
        &plan,
        [
            other,
            Lane { a: 9.0, ..other },
            Lane {
                eta_ka: -0.4,
                ..other
            },
            Lane { b: -0.5, ..other },
        ],
        [true, true, true, false],
    );
}

#[test]
fn each_lane_of_the_tape_walk_is_the_scalar_tape_walk() {
    every_group::<FirstOrderFixed<4>>();
    every_group::<SecondOrderFixed<4>>();
    every_group::<HigherOrderDual>();
}

#[test]
fn a_tape_op_with_no_lane_form_is_refused() {
    let plan = plan(json!({"op": "negate", "arg": {"op": "multiply", "args": [
        ind("ke"), {"op": "sqrt", "arg": state("B")}]}}));
    assert!(!plan.ode_tape_has_a_lane_form());
    let [fixed, random, state] = leaves::<SecondOrderFixed<4>>(&plan, PLAIN);
    let lanes =
        |leaves: &[SecondOrderFixed<4>]| -> Vec<<SecondOrderFixed<4> as Laned<LANES>>::Lanes> {
            leaves
                .iter()
                .map(|leaf| LaneCarrier::from_lanes(|_| *leaf))
                .collect()
        };
    let refused = plan
        .ode_tape_forward_in_lanes(
            &lanes(&fixed),
            &lanes(&random),
            &lanes(&state),
            &mut Vec::new(),
        )
        .unwrap_err();
    assert!(
        refused.to_string().contains("has no lane form"),
        "{refused}"
    );
}

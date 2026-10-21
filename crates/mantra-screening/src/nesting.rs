//! The nesting of candidates (issue #50, `population_screening_policy/2`): which candidate's
//! parametrization contains which, derived from the catalog's declared `nests_in` on each axis
//! and the tuples that reached each candidate. A structural fact about the model space, stated
//! as data before any fit; the policy reads it from the frozen ledger.

use std::collections::{BTreeMap, BTreeSet};

use crate::candidates::{CandidateGraph, Derivation};
use crate::catalog::{Catalog, BASE_MECHANISM};
use crate::request::Axis;

/// The mechanism a tuple has on an axis: the one it chose, or, where it chose the base
/// construct or declares nothing on the axis, what the request declared the base to be there
/// (`Proposal::base_mechanism`), or else `base`.
fn mechanism_on<'a>(
    derivation: &'a Derivation,
    axis: Axis,
    base_mechanisms: &'a BTreeMap<Axis, String>,
) -> &'a str {
    match derivation.mechanisms.get(&axis).map(String::as_str) {
        Some(mechanism) if mechanism != BASE_MECHANISM => mechanism,
        _ => base_mechanisms
            .get(&axis)
            .map_or(BASE_MECHANISM, String::as_str),
    }
}

/// Whether the tuple `inner` is strictly nested in the tuple `outer`: on every axis either
/// declares a proposal for (an axis one of them leaves out is the base) the mechanisms are equal
/// or `inner`'s is declared nested in `outer`'s, and on at least one axis strictly.
pub fn derivation_nested(
    catalog: &Catalog,
    base_mechanisms: &BTreeMap<Axis, String>,
    inner: &Derivation,
    outer: &Derivation,
) -> bool {
    let axes: BTreeSet<Axis> = inner
        .mechanisms
        .keys()
        .chain(outer.mechanisms.keys())
        .copied()
        .collect();
    let mut strict = false;
    for axis in axes {
        let a = mechanism_on(inner, axis, base_mechanisms);
        let b = mechanism_on(outer, axis, base_mechanisms);
        if a == b {
            continue;
        }
        if catalog.nests_in(axis, a, b) {
            strict = true;
        } else {
            return false;
        }
    }
    strict
}

/// Candidate id to the ids of the candidates it is strictly nested in, over the graph's nodes:
/// `inner` is nested in `outer` when some derivation of `inner` is nested in some derivation of
/// `outer` (a package reached by several tuples nests through any of them). Sorted, so the ledger
/// does not depend on the graph's order.
pub fn nestings(graph: &CandidateGraph, catalog: &Catalog) -> BTreeMap<String, Vec<String>> {
    let mut out: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for inner in &graph.nodes {
        let mut supersets = Vec::new();
        for outer in &graph.nodes {
            if outer.candidate_id == inner.candidate_id {
                continue;
            }
            let nested = inner.derivations.iter().any(|di| {
                outer
                    .derivations
                    .iter()
                    .any(|d_outer| derivation_nested(catalog, &graph.base_mechanisms, di, d_outer))
            });
            if nested {
                supersets.push(outer.candidate_id.clone());
            }
        }
        if !supersets.is_empty() {
            supersets.sort();
            out.insert(inner.candidate_id.clone(), supersets);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn derivation(mechanisms: &[(Axis, &str)]) -> Derivation {
        Derivation {
            axes: mechanisms
                .iter()
                .map(|(a, m)| (*a, format!("p_{m}")))
                .collect(),
            mechanisms: mechanisms
                .iter()
                .map(|(a, m)| (*a, m.to_string()))
                .collect(),
            operations: Vec::new(),
            composition: None,
            diff: None,
            prespecified: true,
        }
    }

    #[test]
    fn a_tuple_nests_in_another_axis_by_axis_and_strictly() {
        let catalog = Catalog::v1();
        let none = BTreeMap::new();
        let derivation_nested = |inner: &Derivation, outer: &Derivation| {
            derivation_nested(&catalog, &none, inner, outer)
        };
        let one = derivation(&[(Axis::Disposition, "one_compartment")]);
        let two = derivation(&[(Axis::Disposition, "two_compartment")]);
        let three = derivation(&[(Axis::Disposition, "three_compartment")]);
        assert!(derivation_nested(&one, &two));
        assert!(derivation_nested(&one, &three), "transitive");
        assert!(!derivation_nested(&two, &one));
        assert!(!derivation_nested(&one, &one), "strict");
        // A second axis that is equal keeps the nesting; one that differs without a
        // declaration breaks it; one that is itself nested keeps it.
        let one_prop = derivation(&[
            (Axis::Disposition, "one_compartment"),
            (Axis::Residual, "proportional_normal"),
        ]);
        let two_prop = derivation(&[
            (Axis::Disposition, "two_compartment"),
            (Axis::Residual, "proportional_normal"),
        ]);
        let two_add = derivation(&[
            (Axis::Disposition, "two_compartment"),
            (Axis::Residual, "additive_normal"),
        ]);
        let two_comb = derivation(&[
            (Axis::Disposition, "two_compartment"),
            (Axis::Residual, "combined_normal"),
        ]);
        assert!(derivation_nested(&one_prop, &two_prop));
        assert!(!derivation_nested(&one_prop, &two_add));
        assert!(derivation_nested(&one_prop, &two_comb));
        // An axis one tuple leaves out is the base mechanism: an effect removed from the base
        // nests in a tuple that leaves the IIV axis alone, and that in an effect added.
        let removed = derivation(&[
            (Axis::Disposition, "one_compartment"),
            (Axis::Iiv, "remove_effect"),
        ]);
        let added = derivation(&[
            (Axis::Disposition, "one_compartment"),
            (Axis::Iiv, "add_effect"),
        ]);
        assert!(derivation_nested(&removed, &one));
        assert!(derivation_nested(&one, &added));
        assert!(derivation_nested(&removed, &added));
        // Two removals of different effects do not nest in each other.
        let other_removed = Derivation {
            axes: [
                (Axis::Disposition, "p".to_string()),
                (Axis::Iiv, "q".to_string()),
            ]
            .into_iter()
            .collect(),
            ..removed.clone()
        };
        assert!(!derivation_nested(&removed, &other_removed));
        assert!(!derivation_nested(&other_removed, &removed));
    }

    #[test]
    fn a_base_construct_is_placed_by_the_declared_base_mechanism() {
        let catalog = Catalog::v1();
        let base = derivation(&[(Axis::Disposition, "base")]);
        let two = derivation(&[(Axis::Disposition, "two_compartment")]);
        let none = BTreeMap::new();
        assert!(
            !derivation_nested(&catalog, &none, &base, &two),
            "an undeclared base nests in nothing"
        );
        let declared: BTreeMap<Axis, String> = [(Axis::Disposition, "one_compartment".to_string())]
            .into_iter()
            .collect();
        assert!(derivation_nested(&catalog, &declared, &base, &two));
        assert!(!derivation_nested(&catalog, &declared, &two, &base));
        let three = derivation(&[(Axis::Disposition, "three_compartment")]);
        assert!(derivation_nested(&catalog, &declared, &base, &three));
    }
}

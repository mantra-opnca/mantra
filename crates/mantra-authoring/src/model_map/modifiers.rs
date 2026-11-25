//! Dose modifiers as nodes of the map (issue #334, decision 6 as the owner decided it): every dose
//! quantity a route reads (its amount, rate, duration, lag and bioavailability, whether the model
//! supplies it or the dose record does, a lag spread and a depot's release window) is a
//! `dose_modifier` node with a `modify` relation into the input node of its route. The node's
//! equation is the quantity's expression text, its `reads` the model ids that expression names.
//!
//! One function turns the modifiers of each input relation into nodes ([`attach`]): the projection
//! calls it with the modifiers it read from the plan, the v1alpha1 reader with the modifiers it
//! parsed from a v1alpha1 input relation's detail lines, so the two cannot name a node differently.
//! Everything a node holds is a function of its route, its landings and its modifier, which a
//! v1alpha1 map also states.

use std::collections::BTreeMap;

use super::{local, MapNode, MapRelation, NodeRole, RelationKind};

/// The provenance of a quantity the model supplies: a `dose_values` block, a route's own block,
/// or an absorption submodel's declaration.
pub(super) const MODEL_SUPPLIED: &str = "model_supplied";
/// The provenance of a quantity the dose record supplies.
pub(super) const DOSE_RECORD: &str = "dose_record";
/// The provenance of a depot's release window.
pub(super) const DEPOT_RELEASE: &str = "depot_release";
/// The provenance of a declared lag spread.
pub(super) const LAG_SPREAD: &str = "lag_spread";

/// The landing provenance of a closed-form absorption history.
const HISTORY: &str = "absorption_history";

/// One dose quantity of one landing of a route.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Modifier {
    /// `amount`, `rate`, `duration`, `lag`, `bioavailability`, a submodel's own slot name,
    /// `lag_spread` or `release`.
    pub(super) slot: String,
    pub(super) equation: String,
    pub(super) reads: Vec<String>,
    pub(super) provenance: &'static str,
}

impl Modifier {
    /// A quantity the dose record supplies, with the default the engine takes where it gives
    /// none.
    pub(super) fn record(slot: &str) -> Self {
        let equation = match slot {
            "lag" => "lag from the dose record (0 where it gives none)".to_string(),
            "bioavailability" => {
                "bioavailability from the dose record (1 where it gives none)".to_string()
            }
            other => format!("{other} from the dose record"),
        };
        Self {
            slot: slot.to_string(),
            equation,
            reads: Vec::new(),
            provenance: DOSE_RECORD,
        }
    }
}

/// The order of a map's modifier lane: a dose's amount, its rate and duration, its lag and lag
/// spread, its bioavailability, a depot's release window, then any slot a submodel names itself.
fn slot_rank(slot: &str) -> usize {
    [
        "amount",
        "rate",
        "duration",
        "lag",
        "lag_spread",
        "bioavailability",
        "release",
    ]
    .iter()
    .position(|s| *s == slot)
    .unwrap_or(7)
}

/// Adds a `dose_modifier` node for each distinct dose quantity and a `modify` relation from it
/// into the input node of each route it modifies. `nodes` and `relations` are in matrix order (the
/// input relations of a route in the order of their targets). Quantities are the same node where
/// their slot, equation, reads and provenance are the same, whatever the route (the dose record's
/// amount modifies every route; a `dose_values` block's lag every route it applies to). A node is
/// named by its slot where that names one node (`lag`); where a slot has several, a node one
/// route alone reads is `<route>.<slot>` (an absorption history's own `<route>.absorption_history.
/// <slot>`); a depot's release window is `<depot>.release`. A node that modifies some of a route's
/// landings and not the others says which. The lane is in slot order ([`slot_rank`]), then in the
/// order the routes read the quantities. Returns, for each input relation, the nodes its
/// modifiers became.
pub(super) fn attach(
    nodes: &mut Vec<MapNode>,
    relations: &mut Vec<MapRelation>,
    modifiers: &BTreeMap<String, Vec<Modifier>>,
) -> BTreeMap<String, Vec<String>> {
    struct Group<'a> {
        modifier: &'a Modifier,
        landings: Vec<&'a MapRelation>,
    }
    let inputs: Vec<&str> = nodes
        .iter()
        .filter(|n| n.role == NodeRole::Input)
        .map(|n| n.id.as_str())
        .collect();
    let landings_of = |input: &str| -> Vec<&MapRelation> {
        relations
            .iter()
            .filter(|r| r.kind == RelationKind::Input && r.source == input)
            .collect()
    };
    let mut groups: Vec<Group> = Vec::new();
    for input in &inputs {
        for landing in landings_of(input) {
            for modifier in modifiers.get(&landing.id).into_iter().flatten() {
                let shared = modifier.slot != "release";
                match groups.iter_mut().find(|g| shared && g.modifier == modifier) {
                    Some(group) => group.landings.push(landing),
                    None => groups.push(Group {
                        modifier,
                        landings: vec![landing],
                    }),
                }
            }
        }
    }
    groups.sort_by_key(|g| slot_rank(&g.modifier.slot));

    let mut new_nodes: Vec<MapNode> = Vec::new();
    let mut new_relations: Vec<MapRelation> = Vec::new();
    let mut became: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for group in &groups {
        let slot = &group.modifier.slot;
        let mut routes: Vec<&str> = Vec::new();
        for landing in &group.landings {
            if !routes.contains(&landing.source.as_str()) {
                routes.push(&landing.source);
            }
        }
        let alone = groups.iter().filter(|g| g.modifier.slot == *slot).count() == 1;
        let targets = |landings: &[&MapRelation]| -> Vec<String> {
            landings
                .iter()
                .map(|r| local(&r.target).to_string())
                .collect()
        };
        let mut name = if slot == "release" {
            format!("{}.release", targets(&group.landings).join("+"))
        } else if alone || routes.len() > 1 {
            slot.clone()
        } else {
            let route = local(routes[0]);
            let all = landings_of(routes[0]);
            let general: Vec<&&MapRelation> =
                all.iter().filter(|r| r.provenance != HISTORY).collect();
            let has = |r: &MapRelation| group.landings.iter().any(|l| l.id == r.id);
            if (!general.is_empty() && general.iter().all(|r| has(r)))
                || (general.is_empty() && all.iter().all(|r| has(r)))
            {
                format!("{route}.{slot}")
            } else if group.landings.iter().all(|r| r.provenance == HISTORY) {
                format!("{route}.{HISTORY}.{slot}")
            } else {
                format!("{route}.{}.{slot}", targets(&group.landings).join("+"))
            }
        };
        let id_of = |name: &str| format!("{}:{name}", NodeRole::DoseModifier.name());
        let base = name.clone();
        let mut ordinal = 1;
        while new_nodes.iter().any(|n| n.id == id_of(&name)) {
            ordinal += 1;
            name = format!("{base}#{ordinal}");
        }
        let id = id_of(&name);
        let mut details = Vec::new();
        for route in &routes {
            let all = landings_of(route);
            let here: Vec<&MapRelation> = group
                .landings
                .iter()
                .copied()
                .filter(|l| l.source == *route)
                .collect();
            if here.len() < all.len() {
                details.push(format!(
                    "modifies the doses of {} that land in {}",
                    local(route),
                    targets(&here).join(", ")
                ));
            }
        }
        new_nodes.push(MapNode {
            id: id.clone(),
            role: NodeRole::DoseModifier,
            label: name.clone(),
            unit: None,
            equation: Some(group.modifier.equation.clone()),
            reads: group.modifier.reads.clone(),
            provenance: Some(group.modifier.provenance.to_string()),
            details,
            annotations: Vec::new(),
        });
        for route in &routes {
            new_relations.push(MapRelation {
                id: format!("{}:{name}->{}", RelationKind::Modify.name(), local(route)),
                display_id: String::new(),
                kind: RelationKind::Modify,
                source: id.clone(),
                target: route.to_string(),
                equation: None,
                reads: Vec::new(),
                provenance: group.modifier.provenance.to_string(),
                annotations: Vec::new(),
            });
        }
        for landing in &group.landings {
            became
                .entry(landing.id.clone())
                .or_default()
                .push(id.clone());
        }
    }
    nodes.extend(new_nodes);
    relations.extend(new_relations);
    became
}

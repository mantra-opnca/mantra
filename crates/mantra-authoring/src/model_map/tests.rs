//! Each test names the wrong map it would catch (issue #223): a reversed direction, an exchange
//! collapsed into one relation, a flow read out of a `generic_ode`'s derivatives, an absorption
//! history drawn as compartments, an endpoint without its likelihood, an order that moves, and a
//! renderer that says something the others do not.

use std::collections::{BTreeMap, BTreeSet};

use mantra_model::ModelPackage;
use serde_json::Value;

use super::*;
use crate::test_support::{fixture, model_files};
use crate::{package_document, Gate};

fn package_of(document: Value) -> ModelPackage {
    serde_json::from_value(document).expect("a loaded document is a package")
}

fn document(path: &str) -> Value {
    package_document(&fixture(path), Gate::Load).expect("the fixture loads")
}

fn map_of(path: &str) -> ModelMap {
    project(&package_of(document(path))).expect("the fixture compiles")
}

/// Issue #401: a record of competing causes reads the total hazard or its own cause's, so the
/// endpoint observes each of those ports.
#[test]
fn an_endpoint_of_competing_causes_observes_every_hazard_a_record_reads() {
    let map = map_of("validation/tte_processes/fixtures/causes.model.json");
    let mut observed: Vec<&str> = map
        .relations
        .iter()
        .filter(|r| r.kind == RelationKind::Observe && r.target == "endpoint:EVENT")
        .map(|r| r.source.as_str())
        .collect();
    observed.sort_unstable();
    assert_eq!(observed, ["readout:BASE", "readout:GROWTH", "readout:HAZ"]);
}

fn relation<'a>(map: &'a ModelMap, id: &str) -> &'a MapRelation {
    map.relations
        .iter()
        .find(|r| r.id == id)
        .unwrap_or_else(|| panic!("no relation {id} among {:?}", ids(map)))
}

fn ids(map: &ModelMap) -> Vec<&str> {
    map.relations.iter().map(|r| r.id.as_str()).collect()
}

fn node_ids(map: &ModelMap) -> Vec<&str> {
    map.nodes.iter().map(|n| n.id.as_str()).collect()
}

fn of_kind(map: &ModelMap, kind: RelationKind) -> Vec<&MapRelation> {
    map.relations.iter().filter(|r| r.kind == kind).collect()
}

/// The cells a text matrix shows, read back from the text alone, and its diagonal letters.
fn read_matrix(text: &str, charset: Charset) -> (BTreeMap<(usize, usize), Vec<String>>, String) {
    let glyphs = charset.glyphs();
    let mut cells = BTreeMap::new();
    let mut diagonal = String::new();
    let rule = text
        .lines()
        .position(|line| !line.is_empty() && line.chars().all(|c| c == glyphs.rule))
        .expect("the matrix has a rule under its header");
    for (row, line) in text
        .lines()
        .skip(rule + 1)
        .take_while(|line| !line.is_empty())
        .enumerate()
    {
        let (_, right) = line.split_once(glyphs.bar).expect("a matrix row has a bar");
        for (column, cell) in right.split_whitespace().enumerate() {
            if row == column {
                diagonal.push_str(cell.trim_matches(['[', ']']));
            } else if cell != glyphs.empty {
                cells.insert((row, column), cell.split(',').map(String::from).collect());
            }
        }
    }
    (cells, diagonal)
}

/// The cells a coordinate list shows, read back from the text alone.
fn read_list(text: &str, charset: Charset) -> BTreeMap<(usize, usize), Vec<String>> {
    let arrow = format!(" {} ", charset.glyphs().arrow);
    let mut cells = BTreeMap::new();
    for line in text
        .lines()
        .skip_while(|line| !line.starts_with("the matrix is wider"))
        .skip(1)
        .take_while(|line| !line.is_empty())
    {
        let (coordinate, ids) = line
            .rsplit_once(':')
            .expect("a coordinate line has a colon");
        let (source, target) = coordinate
            .split_once(&arrow)
            .expect("a coordinate has an arrow");
        let index = |side: &str| -> usize {
            side.split_whitespace()
                .next()
                .unwrap()
                .parse::<usize>()
                .unwrap()
                - 1
        };
        cells.insert(
            (index(source), index(target)),
            ids.trim().split(',').map(String::from).collect(),
        );
    }
    cells
}

#[test]
fn a_transfer_sits_in_its_source_row_and_target_column_never_the_mirror() {
    let path = "fixtures/parent_metabolite_enterohepatic.model.json";
    let source = document(path);
    let map = map_of(path);
    let transfers = source["scientific_model"]["components"][0]["transfers"]
        .as_array()
        .unwrap();
    assert_eq!(transfers.len(), 8);
    let cells = map.cells();
    let declared: BTreeSet<(String, String)> = transfers
        .iter()
        .map(|t| {
            (
                t["from"].as_str().unwrap().to_string(),
                t["to"].as_str().unwrap().to_string(),
            )
        })
        .collect();
    for (from, to) in &declared {
        let found = relation(&map, &format!("transfer:{from}->{to}"));
        assert_eq!(found.source, format!("state:{from}"));
        assert_eq!(found.target, format!("state:{to}"));
        let row = map.index_of(&found.source).unwrap();
        let column = map.index_of(&found.target).unwrap();
        assert!(cells[&(row, column)].contains(&found.display_id));
        // The mirror cell holds a transfer only where the model declares the reverse one.
        let mirrored = cells
            .get(&(column, row))
            .is_some_and(|ids| ids.iter().any(|id| id.starts_with('T')));
        assert_eq!(mirrored, declared.contains(&(to.clone(), from.clone())));
    }
    assert_eq!(of_kind(&map, RelationKind::Transfer).len(), 8);
    // Gallbladder -> Gut is one way: the matrix is not symmetric.
    assert!(ids(&map).contains(&"transfer:Gallbladder->Gut"));
    assert!(!ids(&map).contains(&"transfer:Gut->Gallbladder"));
    let removals: Vec<&str> = of_kind(&map, RelationKind::Removal)
        .iter()
        .map(|r| r.id.as_str())
        .collect();
    assert_eq!(
        removals,
        [
            "removal:CentralParent->outside",
            "removal:CentralMetabolite->outside"
        ]
    );
    assert_eq!(
        relation(&map, "transfer:Gut->CentralParent")
            .equation
            .as_deref(),
        Some("rate = k_a * Gut")
    );
}

/// A spatial field's endpoint (issue #22) is observed through every sensor of its table, each a
/// readout of the cells it weights, and never through a central concentration the field does
/// not have.
#[test]
fn a_spatial_field_endpoint_is_observed_through_each_sensor() {
    let map = map_of("validation/differential_classes/slices/pde/tissue.model.json");
    let states = map
        .nodes
        .iter()
        .filter(|n| n.role == NodeRole::State)
        .count();
    assert_eq!(states, 32);
    let observed: BTreeSet<&str> = map
        .relations
        .iter()
        .filter(|r| r.kind == RelationKind::Observe && r.target == "endpoint:C")
        .map(|r| r.source.as_str())
        .collect();
    assert_eq!(
        observed,
        BTreeSet::from([
            "readout:__field::TISSUE::sensor::CORE",
            "readout:__field::TISSUE::sensor::MIDDLE",
            "readout:__field::TISSUE::sensor::SURFACE",
        ])
    );
    assert!(!ids(&map)
        .iter()
        .any(|id| id.contains("central_concentration")));
    // The middle sensor interpolates between cells 12 and 13 and reads nothing else.
    let middle: BTreeSet<&str> = map
        .relations
        .iter()
        .filter(|r| r.target == "readout:__field::TISSUE::sensor::MIDDLE")
        .map(|r| r.source.as_str())
        .collect();
    assert_eq!(
        middle,
        BTreeSet::from(["state:__field::TISSUE::0012", "state:__field::TISSUE::0013"])
    );
}

#[test]
fn an_exchange_is_two_directed_relations_in_mirrored_cells() {
    let map = map_of("fixtures/mammillary_multi_route_depot.model.json");
    let cells = map.cells();
    let central = map.index_of("state:central").unwrap();
    for i in 1..=3 {
        let peripheral = map.index_of(&format!("state:peripheral_{i}")).unwrap();
        let out = relation(&map, &format!("transfer:central->peripheral_{i}"));
        let back = relation(&map, &format!("transfer:peripheral_{i}->central"));
        assert_ne!(out.display_id, back.display_id);
        assert_ne!(out.equation, back.equation);
        assert_eq!(
            cells[&(central, peripheral)],
            std::slice::from_ref(&out.display_id)
        );
        assert_eq!(
            cells[&(peripheral, central)],
            std::slice::from_ref(&back.display_id)
        );
    }
    // A depot empties into central and nothing returns to it.
    assert!(ids(&map).contains(&"transfer:depot_1->central"));
    assert!(!ids(&map).contains(&"transfer:central->depot_1"));
    // Each route lands where the compiled route table sends it.
    assert_eq!(relation(&map, "input:iv->central").source, "input:iv");
    assert_eq!(
        relation(&map, "input:extravascular->depot_1").target,
        "state:depot_1"
    );
}

#[test]
fn a_generic_ode_gives_state_dependencies_and_never_a_flow() {
    let map = map_of("validation/global_start/fixtures/full_tmdd.model.json");
    assert!(of_kind(&map, RelationKind::Transfer).is_empty());
    assert!(of_kind(&map, RelationKind::Removal).is_empty());
    assert!(map.nodes.iter().all(|n| n.role != NodeRole::Sink));
    // d(C)/dt reads R and RC; d(R)/dt reads C and RC; d(RC)/dt reads C and R. The source of a
    // dependency is the state that is read, the target the state whose derivative reads it.
    let dependencies: Vec<&str> = of_kind(&map, RelationKind::StateDependency)
        .iter()
        .map(|r| r.id.as_str())
        .collect();
    assert_eq!(
        dependencies,
        [
            "state_dependency:C->R",
            "state_dependency:C->RC",
            "state_dependency:R->C",
            "state_dependency:R->RC",
            "state_dependency:RC->C",
            "state_dependency:RC->R",
        ]
    );
    assert!(map
        .omissions
        .iter()
        .any(|o| o.code == "generic_ode_flows_not_inferred"));
    let r = &map.nodes[map.index_of("state:R").unwrap()];
    assert_eq!(r.details[0], "initial = R0_i");
    assert!(r.details[1].starts_with("d(R)/dt = KSYN_i"));
    // An output is a readout computed from the states it reads; a compartment is observed itself.
    assert_eq!(
        relation(&map, "observe:C->FREE_DRUG").equation.as_deref(),
        Some("proportional_normal(PROP_C)")
    );
    assert!(ids(&map).contains(&"derive:R->RTOT"));
    assert!(ids(&map).contains(&"derive:RC->RTOT"));
    assert!(!ids(&map).contains(&"derive:C->RTOT"));
    assert_eq!(
        relation(&map, "observe:RTOT->TOTAL_TARGET").source,
        "readout:RTOT"
    );
}

#[test]
fn a_derivative_cannot_hide_a_state_read_behind_an_individual_parameter() {
    // The map reads the `state` leaves of a derivative itself. That is every read only because
    // compilation refuses a derivative that reaches a state through an individual parameter; if
    // this refusal goes, the projection must follow the parameter.
    let mut source = document("validation/global_start/fixtures/full_tmdd.model.json");
    let model = &mut source["scientific_model"];
    model["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!({
            "id": "FEEDBACK_i",
            "unit": {"symbol": "nmol"},
            "expression": {"op": "state", "id": "RC"}
        }));
    model["components"][0]["derivatives"][0] =
        serde_json::json!({"op": "individual", "id": "FEEDBACK_i"});
    let error = project(&package_of(source)).unwrap_err();
    assert!(
        error.contains("is reached from a generic_ode derivative"),
        "{error}"
    );
}

#[test]
fn a_transit_history_is_an_input_relation_and_never_compartments() {
    let map = map_of("fixtures/two_compartment_transit_savic.model.json");
    let states: Vec<&str> = map
        .nodes
        .iter()
        .filter(|n| n.role == NodeRole::State)
        .map(|n| n.id.as_str())
        .collect();
    assert_eq!(states, ["state:central", "state:peripheral_1"]);
    let input = relation(&map, "input:extravascular->central");
    assert_eq!(input.provenance, "absorption_history");
    assert!(input.equation.as_deref().unwrap().contains("transit"));
    assert!(!input.reads.is_empty());
    assert_eq!(
        map.omissions
            .iter()
            .filter(|o| o.code == "absorption_history_not_addressable")
            .count(),
        1
    );
}

#[test]
fn a_complex_administration_splits_one_route_between_depots_and_a_history() {
    let map = map_of("fixtures/mammillary_complex_transit_late_depot.model.json");
    let inputs = of_kind(&map, RelationKind::Input);
    let histories: Vec<&&MapRelation> = inputs
        .iter()
        .filter(|r| r.provenance == "absorption_history")
        .collect();
    assert_eq!(histories.len(), 1);
    assert_eq!(histories[0].target, "state:central");
    assert!(histories[0]
        .equation
        .as_deref()
        .unwrap()
        .contains("fraction = "));
    let depots: Vec<&&MapRelation> = inputs
        .iter()
        .filter(|r| r.provenance == "declared_depot")
        .collect();
    assert!(!depots.is_empty());
    for depot in depots {
        assert!(depot.target.starts_with("state:depot_"));
        assert!(depot.equation.as_deref().unwrap().contains("fraction = "));
    }
}

#[test]
fn every_endpoint_has_exactly_one_observation_with_its_likelihood() {
    let path =
        "validation/multi_endpoint_likelihood_contributions/fixtures/three_endpoint.model.json";
    let source = document(path);
    let map = map_of(path);
    let endpoints = source["scientific_model"]["endpoints"].as_array().unwrap();
    assert_eq!(endpoints.len(), 3);
    for endpoint in endpoints {
        let node = format!("endpoint:{}", endpoint["id"].as_str().unwrap());
        let observed: Vec<&MapRelation> =
            map.relations.iter().filter(|r| r.target == node).collect();
        assert_eq!(observed.len(), 1, "{node}");
        assert_eq!(observed[0].kind, RelationKind::Observe);
        let kind = endpoint["likelihood"]["kind"].as_str().unwrap();
        let equation = observed[0].equation.as_deref().unwrap();
        assert!(equation.starts_with(&format!("{kind}(")), "{equation}");
        assert!(!observed[0].reads.is_empty());
    }
    // Endpoints own disjoint residual parameters.
    let mut seen = BTreeSet::new();
    for observe in of_kind(&map, RelationKind::Observe) {
        for id in &observe.reads {
            assert!(seen.insert(id.clone()), "{id} read by two endpoints");
        }
    }
}

#[test]
fn removing_a_transfer_leaves_every_other_identity_where_it_was() {
    let path = "fixtures/parent_metabolite_enterohepatic.model.json";
    let full = map_of(path);
    let mut source = document(path);
    let transfers = source["scientific_model"]["components"][0]["transfers"]
        .as_array_mut()
        .unwrap();
    let removed = transfers.remove(1);
    let gone = format!(
        "transfer:{}->{}",
        removed["from"].as_str().unwrap(),
        removed["to"].as_str().unwrap()
    );
    let smaller = project(&package_of(source)).expect("the edited model compiles");
    assert_eq!(node_ids(&smaller), node_ids(&full));
    let kept: Vec<&str> = ids(&full).into_iter().filter(|id| *id != gone).collect();
    assert_eq!(ids(&smaller), kept);
    // Display ids are labels and do move; identities are what a reader keeps.
    assert_ne!(
        relation(&smaller, "transfer:Gallbladder->Gut").display_id,
        relation(&full, "transfer:Gallbladder->Gut").display_id
    );
}

#[test]
fn lanes_are_in_role_order_and_states_in_the_plan_s_order() {
    let map = map_of("fixtures/one_compartment_oral.model.json");
    assert_eq!(
        node_ids(&map),
        [
            "dose_modifier:amount",
            "dose_modifier:lag",
            "dose_modifier:bioavailability",
            "input:extravascular",
            "state:central",
            "state:depot",
            "readout:central_concentration",
            "endpoint:DV",
            "sink:outside",
        ]
    );
    assert_eq!(
        ids(&map),
        [
            "modify:amount->extravascular",
            "modify:lag->extravascular",
            "modify:bioavailability->extravascular",
            "input:extravascular->depot",
            "derive:central->central_concentration",
            "removal:central->outside",
            "transfer:depot->central",
            "observe:central_concentration->DV",
        ]
    );
    assert_eq!(map.direction, "row_source_to_column_target");
    assert_eq!(map.schema_version, SCHEMA_VERSION);
    assert_eq!(
        relation(&map, "removal:central->outside").reads,
        ["CL_i", "V_i"]
    );
}

#[test]
fn every_renderer_shows_the_same_relations_in_the_same_cells() {
    for path in [
        "fixtures/one_compartment_oral.model.json",
        "fixtures/parent_metabolite_enterohepatic.model.json",
        "fixtures/mammillary_multi_route_depot.model.json",
        "validation/global_start/fixtures/full_tmdd.model.json",
        "validation/model_events/fixtures/platelet.model.json",
    ] {
        let map = map_of(path);
        let cells = map.cells();
        let letters: String = map.nodes.iter().map(|n| n.role.letter()).collect();
        let json: ModelMap = serde_json::from_value(serde_json::to_value(&map).unwrap())
            .expect("the map reads back");
        assert_eq!(json, map);
        for charset in [Charset::Ascii, Charset::Unicode] {
            let wide = render(&map, charset, usize::MAX);
            let (shown, diagonal) = read_matrix(&wide, charset);
            assert_eq!(shown, cells, "{path}");
            assert_eq!(diagonal, letters, "{path}");
            let narrow = render(&map, charset, 12);
            assert!(narrow.contains("the matrix is wider than 12 columns"));
            assert_eq!(read_list(&narrow, charset), cells, "{path}");
            // The ledgers do not depend on the width.
            let ledger = |text: &str| text[text.find("\nnodes:\n").unwrap()..].to_string();
            assert_eq!(ledger(&wide), ledger(&narrow));
            for relation in &map.relations {
                let line = wide
                    .lines()
                    .find(|l| {
                        l.trim_start()
                            .starts_with(&format!("{} ", relation.display_id))
                    })
                    .expect("the ledger lists every relation");
                assert!(line.contains(relation.kind.name()));
                if let Some(equation) = &relation.equation {
                    assert!(line.ends_with(equation.as_str()));
                }
            }
        }
        assert!(render(&map, Charset::Ascii, 100).is_ascii(), "{path}");
        assert!(render(&map, Charset::Ascii, 12).is_ascii(), "{path}");
    }
}

#[test]
fn ascii_escapes_what_unicode_prints() {
    let mut map = map_of("fixtures/one_compartment_oral.model.json");
    map.nodes[1].label = "c\u{e9}ntral".to_string();
    map.nodes[4].unit = Some("\u{b5}g/L".to_string());
    let ascii = render(&map, Charset::Ascii, 100);
    assert!(ascii.is_ascii());
    assert!(ascii.contains("c\\u{e9}ntral"));
    assert!(ascii.contains("[\\u{b5}g/L]"));
    let unicode = render(&map, Charset::Unicode, 100);
    assert!(unicode.contains("c\u{e9}ntral"));
    assert!(unicode.contains("\u{2192}"));
    // Meaning never rests on the glyphs: both carry the same cells.
    assert_eq!(
        read_matrix(&ascii, Charset::Ascii).0,
        read_matrix(&unicode, Charset::Unicode).0
    );
}

#[test]
fn a_model_that_does_not_compile_has_no_map_and_is_told_why() {
    let mut source = document("fixtures/one_compartment_oral.model.json");
    source["scientific_model"]["endpoints"]
        .as_array_mut()
        .unwrap()
        .clear();
    let error = project(&package_of(source)).unwrap_err();
    assert!(
        error.starts_with(
            "a model map is read from the compiled plan, and this model does not compile: "
        ),
        "{error}"
    );
}

#[test]
fn what_the_structural_profile_leaves_out_is_named() {
    let codes = |path: &str| -> Vec<String> {
        map_of(path).omissions.into_iter().map(|o| o.code).collect()
    };
    assert_eq!(
        codes("fixtures/one_compartment_oral.model.json"),
        ["structural_profile"]
    );
    assert!(
        codes("validation/population_mixture/fixtures/two_class_recovery.model.json")
            .contains(&"population_mixture".to_string())
    );
    assert!(
        codes("validation/model_events/fixtures/platelet.model.json")
            .contains(&"model_events".to_string())
    );
}

#[test]
fn every_fixture_that_compiles_projects_to_a_consistent_map() {
    let mut kinds: BTreeMap<String, usize> = BTreeMap::new();
    let mut omitted = BTreeSet::new();
    for path in model_files() {
        let bytes = std::fs::read(&path).unwrap();
        let Ok(document) = package_document(&bytes, Gate::Load) else {
            continue;
        };
        let Ok(package) = serde_json::from_value::<ModelPackage>(document) else {
            continue;
        };
        let Ok(map) = project(&package) else {
            continue;
        };
        let name = path.display();
        assert_eq!(project(&package).unwrap(), map, "{name}: not deterministic");
        *kinds.entry(map.component_kind.clone()).or_default() += 1;
        omitted.extend(map.omissions.iter().map(|o| o.code.clone()));

        let nodes: BTreeSet<&str> = map.nodes.iter().map(|n| n.id.as_str()).collect();
        assert_eq!(nodes.len(), map.nodes.len(), "{name}: a node twice");
        let roles: Vec<NodeRole> = map.nodes.iter().map(|n| n.role).collect();
        assert!(roles.is_sorted(), "{name}: lanes out of order");
        let mut relation_ids = BTreeSet::new();
        let mut display_ids = BTreeSet::new();
        for relation in &map.relations {
            assert!(
                relation_ids.insert(&relation.id),
                "{name}: {} twice",
                relation.id
            );
            assert!(display_ids.insert(&relation.display_id), "{name}");
            assert!(relation.display_id.starts_with(relation.kind.letter()));
            assert!(nodes.contains(relation.source.as_str()), "{name}");
            assert!(nodes.contains(relation.target.as_str()), "{name}");
            assert_ne!(
                relation.source, relation.target,
                "{name}: a relation on the diagonal"
            );
            let role = |id: &str| map.nodes[map.index_of(id).unwrap()].role;
            let (from, to) = (role(&relation.source), role(&relation.target));
            let expected = match relation.kind {
                RelationKind::Modify => (NodeRole::DoseModifier, NodeRole::Input),
                RelationKind::Input => (NodeRole::Input, NodeRole::State),
                RelationKind::Transfer | RelationKind::StateDependency => {
                    (NodeRole::State, NodeRole::State)
                }
                RelationKind::Removal => (NodeRole::State, NodeRole::Sink),
                RelationKind::Derive => (NodeRole::State, NodeRole::Readout),
                RelationKind::Observe => (from, NodeRole::Endpoint),
            };
            assert_eq!((from, to), expected, "{name}: {}", relation.id);
        }
        // Row-major order.
        let coordinates: Vec<(usize, usize)> = map
            .relations
            .iter()
            .map(|r| {
                (
                    map.index_of(&r.source).unwrap(),
                    map.index_of(&r.target).unwrap(),
                )
            })
            .collect();
        assert!(coordinates.is_sorted(), "{name}");
        let declared_reactions = map
            .relations
            .iter()
            .any(|r| r.provenance == "declared_reaction");
        if map.component_kind == "generic_ode" {
            // Flows are drawn only from declared reactions (issue #329), never inferred.
            for kind in [RelationKind::Transfer, RelationKind::Removal] {
                assert!(
                    of_kind(&map, kind)
                        .iter()
                        .all(|r| r.provenance == "declared_reaction"),
                    "{name}"
                );
            }
            assert_eq!(
                declared_reactions,
                !of_kind(&map, RelationKind::Transfer).is_empty()
                    || !of_kind(&map, RelationKind::Removal).is_empty(),
                "{name}"
            );
        } else {
            assert!(
                of_kind(&map, RelationKind::StateDependency).is_empty(),
                "{name}"
            );
            assert!(!of_kind(&map, RelationKind::Removal).is_empty(), "{name}");
        }
        let endpoints = map
            .nodes
            .iter()
            .filter(|n| n.role == NodeRole::Endpoint)
            .count();
        // One observation per endpoint, except that a spatial field's endpoint (issue #22) is
        // observed through each sensor of its table.
        let sensor_reads: usize = package
            .scientific_model
            .spatial_fields
            .iter()
            .map(|field| {
                let observers = package
                    .scientific_model
                    .endpoints
                    .iter()
                    .filter(|e| e.component == field.id)
                    .count();
                observers * (field.sensors.sensors.len() - 1)
            })
            .sum();
        // Competing causes (issue #401) are observed through their own hazards beside the total.
        let cause_reads: usize = package
            .scientific_model
            .endpoints
            .iter()
            .map(|endpoint| match &endpoint.likelihood {
                mantra_model::ObservationLikelihood::TimeToEvent {
                    causes: Some(causes),
                    ..
                } => causes.causes.len(),
                _ => 0,
            })
            .sum();
        assert_eq!(
            of_kind(&map, RelationKind::Observe).len(),
            endpoints + sensor_reads + cause_reads,
            "{name}"
        );
        assert!(endpoints > 0, "{name}");
        // A dose modifier has an equation, a provenance and only `modify` relations, at least one;
        // no other node has an equation; every route is modified (its amount at least).
        for node in &map.nodes {
            let out: Vec<&MapRelation> = map
                .relations
                .iter()
                .filter(|r| r.source == node.id)
                .collect();
            if node.role == NodeRole::DoseModifier {
                assert!(
                    node.equation.is_some() && node.provenance.is_some(),
                    "{name}"
                );
                assert!(!out.is_empty(), "{name}: {} modifies nothing", node.id);
                assert!(out.iter().all(|r| r.kind == RelationKind::Modify), "{name}");
            } else {
                assert!(node.equation.is_none() && node.reads.is_empty(), "{name}");
            }
            if node.role == NodeRole::Input {
                assert!(
                    map.relations
                        .iter()
                        .any(|r| r.target == node.id && r.kind == RelationKind::Modify),
                    "{name}: {} has no modifier",
                    node.id
                );
            }
        }
        // A map is the map its tables were printed from, under either profile, and reads back.
        let dependency = project_with(&package, Profile::Dependency).unwrap();
        for map in [&map, &dependency] {
            assert_eq!(&map_of_tables(tables(map)).unwrap(), map, "{name}");
            for bytes in [
                serde_json::to_vec(map).unwrap(),
                serde_json::to_vec(&tables(map)).unwrap(),
            ] {
                assert_eq!(&read(&bytes).unwrap(), map, "{name}");
            }
        }
        for width in [100, 20] {
            let text = render(&map, Charset::Ascii, width);
            assert!(text.is_ascii(), "{name}");
            for relation in &map.relations {
                assert!(text.contains(&relation.display_id), "{name}");
            }
        }
    }
    // The fixtures reach every component kind and the omissions the tests above do not.
    let reached: Vec<&str> = kinds.keys().map(String::as_str).collect();
    assert_eq!(
        reached,
        [
            "generic_ode",
            "mammillary_linear",
            "matrix_exponential",
            "one_compartment_linear",
            "one_compartment_michaelis_menten",
            "one_compartment_zero_order_elimination",
            "transit_absorption_linear",
        ]
    );
    let missing: Vec<&str> = [
        "occasion_effects",
        "group_effects",
        "clocks",
        "processed_values",
        "frem",
        "hidden_quadrature_states",
        "iov_lumped",
    ]
    .into_iter()
    .filter(|code| !omitted.contains(*code))
    .collect();
    assert_eq!(missing, [""; 0], "omissions no fixture reaches");
}

/// Cells by (row, column), each its display ids.
type Cells = BTreeMap<(usize, usize), Vec<String>>;

/// The cells of every tile of a tiled text matrix, read back from the text alone (the row's own
/// number and the tile's column header), with each tile's header line.
fn read_tiles(text: &str, charset: Charset) -> (Cells, Vec<String>) {
    let glyphs = charset.glyphs();
    let mut cells = BTreeMap::new();
    let mut headers = Vec::new();
    let lines: Vec<&str> = text.lines().collect();
    let mut i = 0;
    while i < lines.len() {
        if !lines[i].starts_with("tile ") {
            i += 1;
            continue;
        }
        headers.push(lines[i].to_string());
        let (_, numbers) = lines[i + 1].split_once(glyphs.bar).unwrap();
        let columns: Vec<usize> = numbers
            .split_whitespace()
            .map(|n| n.parse::<usize>().unwrap() - 1)
            .collect();
        i += 3;
        while i < lines.len() && lines[i].contains(glyphs.bar) {
            let (label, right) = lines[i].split_once(glyphs.bar).unwrap();
            let row = label
                .split_whitespace()
                .next()
                .unwrap()
                .parse::<usize>()
                .unwrap()
                - 1;
            for (k, cell) in right.split_whitespace().enumerate() {
                let column = columns[k];
                if row != column && cell != glyphs.empty {
                    cells.insert((row, column), cell.split(',').map(String::from).collect());
                }
            }
            i += 1;
        }
    }
    (cells, headers)
}

#[test]
fn a_matrix_wider_than_the_page_is_tiled_in_matrix_order_and_reads_back_to_the_same_cells() {
    let map = map_of("validation/model_events/fixtures/platelet.model.json");
    let cells = map.cells();
    for charset in [Charset::Ascii, Charset::Unicode] {
        let text = render(&map, charset, 60);
        assert!(
            text.contains("it is printed in 2 tiles of whole columns"),
            "{text}"
        );
        let (shown, headers) = read_tiles(&text, charset);
        assert_eq!(shown, cells);
        // A tile names its neighbours, and the tiles cover the columns in order.
        assert_eq!(
            headers,
            [
                "tile 1 of 2: columns 1-10 (next: tile 2, columns 11-19)",
                "tile 2 of 2: columns 11-19 (previous: tile 1, columns 1-10)",
            ]
        );
        let matrix = &text[..text.find("\nnodes:\n").unwrap()];
        for line in matrix.lines() {
            if line.contains(charset.glyphs().bar) || line.starts_with("tile ") {
                assert!(
                    line.chars().count() <= 60,
                    "`{line}` is wider than the page"
                );
            }
        }
    }
    // Adding a state shifts the later coordinates and moves no earlier column: tiles follow the
    // compiled order, never a reordering.
    let mut source = document("validation/model_events/fixtures/platelet.model.json");
    let component = &mut source["scientific_model"]["components"][0];
    component["compartments"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!("EXTRA"));
    component["derivatives"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!({"op": "constant", "value": 0.0}));
    let larger = project(&package_of(source)).expect("the larger model compiles");
    let before: Vec<&str> = node_ids(&map)
        .into_iter()
        .filter(|id| !id.starts_with("endpoint:"))
        .collect();
    assert_eq!(&node_ids(&larger)[..before.len()], before.as_slice());
}

#[test]
fn the_dependency_profile_follows_reads_through_individual_parameters_to_their_leaves() {
    let package = package_of(document("fixtures/one_compartment_oral.model.json"));
    let map = project_with(&package, Profile::Dependency).unwrap();
    assert_eq!(map.profile, "dependency");
    let profile = map.dependencies.as_ref().expect("the profile is projected");
    assert_eq!(profile.direction, "row_input_to_column_consumer");
    let reads: BTreeSet<(&str, &str, Vec<String>)> = profile
        .reads
        .iter()
        .map(|r| (r.input.as_str(), r.consumer.as_str(), r.via.clone()))
        .collect();
    let via = |id: &str| vec![id.to_string()];
    let expected: BTreeSet<(&str, &str, Vec<String>)> = [
        ("parameter:CL", "removal:central->outside", via("CL_i")),
        ("parameter:V", "removal:central->outside", via("V_i")),
        (
            "parameter:V",
            "derive:central->central_concentration",
            via("V_i"),
        ),
        ("parameter:Ka", "transfer:depot->central", via("Ka_i")),
        (
            "parameter:SIGMA_ADD",
            "observe:central_concentration->DV",
            vec![],
        ),
        (
            "parameter:SIGMA_PROP",
            "observe:central_concentration->DV",
            vec![],
        ),
        (
            "random_effect:ETA_CL",
            "removal:central->outside",
            via("CL_i"),
        ),
        (
            "random_effect:ETA_V",
            "removal:central->outside",
            via("V_i"),
        ),
        (
            "random_effect:ETA_V",
            "derive:central->central_concentration",
            via("V_i"),
        ),
        (
            "random_effect:ETA_KA",
            "transfer:depot->central",
            via("Ka_i"),
        ),
    ]
    .into_iter()
    .collect();
    assert_eq!(reads, expected);
    // Rows in declared order by role; columns in the structural matrix's order.
    let rows: Vec<&str> = profile.inputs.iter().map(|i| i.id.as_str()).collect();
    assert_eq!(
        rows,
        [
            "parameter:CL",
            "parameter:V",
            "parameter:Ka",
            "parameter:SIGMA_ADD",
            "parameter:SIGMA_PROP",
            "random_effect:ETA_CL",
            "random_effect:ETA_V",
            "random_effect:ETA_KA",
        ]
    );
    assert_eq!(
        profile.consumers,
        [
            "derive:central->central_concentration",
            "removal:central->outside",
            "transfer:depot->central",
            "observe:central_concentration->DV",
        ]
    );
    // The structural part is the structural map's, and the profile adds no relation.
    let structural = project(&package).unwrap();
    assert_eq!(map.nodes, structural.nodes);
    assert_eq!(map.relations, structural.relations);
    assert!(structural.dependencies.is_none());
    assert!(map.omissions.iter().any(|o| o.code == "dependency_profile"));
    // A projection changes nothing in the package: the map is presentation data.
    assert_eq!(map.semantic_hash, package.semantic_hash().ok());
}

#[test]
fn a_generic_ode_s_derivatives_and_outputs_are_consumers_and_levels_and_covariates_are_named() {
    let map = project_with(
        &package_of(document(
            "validation/global_start/fixtures/full_tmdd.model.json",
        )),
        Profile::Dependency,
    )
    .unwrap();
    let profile = map.dependencies.unwrap();
    // A generic_ode's state dependencies carry no equation; the reads are the derivatives'.
    assert!(profile
        .consumers
        .iter()
        .all(|c| !c.starts_with("state_dependency:")));
    for state in ["state:C", "state:R", "state:RC"] {
        assert!(profile.consumers.iter().any(|c| c == state), "{state}");
    }
    // An output that reads states alone reads no input.
    assert!(!profile.consumers.iter().any(|c| c == "readout:RTOT"));

    let map = project_with(
        &package_of(document(
            "fixtures/one_compartment_iv_bolus_group_iov.model.json",
        )),
        Profile::Dependency,
    )
    .unwrap();
    let profile = map.dependencies.unwrap();
    let detail = |id: &str| {
        profile
            .inputs
            .iter()
            .find(|i| i.id == id)
            .unwrap_or_else(|| panic!("{id}"))
            .details
            .clone()
    };
    assert_eq!(
        detail("random_effect:ETA_CL"),
        ["block: IIV, level: subject"]
    );
    assert_eq!(
        detail("random_effect:KAPPA_CL"),
        ["block: IOV, level: occasion"]
    );
    assert_eq!(
        detail("random_effect:KAPPA_SITE"),
        ["block: IOG, level: group"]
    );

    let map = project_with(
        &package_of(document("fixtures/neural_covariate.model.json")),
        Profile::Dependency,
    )
    .unwrap();
    let profile = map.dependencies.unwrap();
    let covariates: Vec<&str> = profile
        .inputs
        .iter()
        .filter(|i| i.role == InputRole::Covariate)
        .map(|i| i.id.as_str())
        .collect();
    assert!(!covariates.is_empty());
    assert!(covariates.windows(2).all(|w| w[0] < w[1]), "{covariates:?}");
}

fn node<'a>(map: &'a ModelMap, id: &str) -> &'a MapNode {
    map.nodes
        .iter()
        .find(|n| n.id == id)
        .unwrap_or_else(|| panic!("no node {id} among {:?}", node_ids(map)))
}

#[test]
fn every_dose_quantity_a_route_reads_is_a_modifier_node_with_its_expression() {
    // A model-supplied lag: its expression, the individual parameter it names, and a `modify`
    // relation from its row into the input node's column. The input relation keeps no read of it.
    let map = map_of("validation/model_composition/fixtures/pk_oral_lagged.model.json");
    let lag = node(&map, "dose_modifier:lag");
    assert_eq!(lag.role, NodeRole::DoseModifier);
    assert_eq!(
        lag.equation.as_deref(),
        Some("lag = ALAG_i = ALAG * exp(ETA_ALAG)")
    );
    assert_eq!(lag.reads, ["ALAG_i"]);
    assert_eq!(lag.provenance.as_deref(), Some("model_supplied"));
    let modify = relation(&map, "modify:lag->extravascular");
    assert_eq!(modify.source, lag.id);
    assert_eq!(modify.target, "input:extravascular");
    let (row, column) = (
        map.index_of(&modify.source).unwrap(),
        map.index_of(&modify.target).unwrap(),
    );
    assert!(map.cells()[&(row, column)].contains(&modify.display_id));
    assert!(modify.display_id.starts_with('M'));
    assert!(relation(&map, "input:extravascular->depot")
        .reads
        .is_empty());
    // What the record supplies is a node too, with the default the engine takes.
    let amount = node(&map, "dose_modifier:amount");
    assert_eq!(
        amount.equation.as_deref(),
        Some("amount from the dose record")
    );
    assert_eq!(amount.provenance.as_deref(), Some("dose_record"));
    assert!(amount.reads.is_empty());
    assert_eq!(
        node(&map, "dose_modifier:bioavailability")
            .equation
            .as_deref(),
        Some("bioavailability from the dose record (1 where it gives none)")
    );

    // A depot's release window modifies that depot's share alone and says so; a quantity every
    // landing shares is one node with one relation.
    let map = map_of("fixtures/mammillary_complex_transit_late_depot.model.json");
    let release = node(&map, "dose_modifier:depot_1.release");
    assert!(
        release
            .equation
            .as_deref()
            .unwrap()
            .starts_with("its share enters at a constant rate over duration = D_LATE_i = "),
        "{:?}",
        release.equation
    );
    assert_eq!(release.reads, ["D_LATE_i", "LAG_LATE_i"]);
    assert_eq!(release.provenance.as_deref(), Some("depot_release"));
    assert_eq!(
        release.details,
        ["modifies the doses of extravascular that land in depot_1"]
    );
    let amount = node(&map, "dose_modifier:amount");
    assert!(amount.details.is_empty(), "{:?}", amount.details);
    assert_eq!(
        of_kind(&map, RelationKind::Modify)
            .iter()
            .filter(|r| r.source == amount.id)
            .count(),
        1
    );
    let history = relation(&map, "input:extravascular->central");
    assert!(history
        .equation
        .as_deref()
        .unwrap()
        .starts_with("closed-form transit absorption history"));
    assert_eq!(history.reads, ["F_TRANSIT_i"]);

    // Model-supplied amount and bioavailability; a route that takes a finite-duration dose reads
    // a duration (here the model's) and a rate (here the record's).
    let map = map_of("validation/model_events/fixtures/platelet.model.json");
    assert!(node(&map, "dose_modifier:amount")
        .equation
        .as_deref()
        .unwrap()
        .starts_with("amount = DOSE_i = "));
    assert!(node(&map, "dose_modifier:bioavailability")
        .equation
        .as_deref()
        .unwrap()
        .starts_with("bioavailability = GIVEN_i = "));
    assert_eq!(
        node(&map, "dose_modifier:rate").equation.as_deref(),
        Some("rate from the dose record")
    );
    // Every modifier's equation is in the text ledger, on its node's line.
    let text = render(&map, Charset::Ascii, 200);
    for modifier in map
        .nodes
        .iter()
        .filter(|n| n.role == NodeRole::DoseModifier)
    {
        let line = text
            .lines()
            .find(|l| l.contains(&format!("[M]  {}", modifier.id)))
            .unwrap_or_else(|| panic!("{} is not in the ledger", modifier.id));
        assert!(
            line.ends_with(modifier.equation.as_deref().unwrap()),
            "{line}"
        );
    }
    // Only a route that takes a finite-duration dose reads a rate or a duration.
    let oral = map_of("fixtures/one_compartment_oral.model.json");
    let slots: Vec<&str> = oral
        .nodes
        .iter()
        .filter(|n| n.role == NodeRole::DoseModifier)
        .map(|n| n.label.as_str())
        .collect();
    assert_eq!(slots, ["amount", "lag", "bioavailability"]);
}

#[test]
fn a_dose_modifier_is_a_consumer_of_the_dependency_profile() {
    let package = package_of(document(
        "validation/model_composition/fixtures/pk_oral_lagged.model.json",
    ));
    let map = project_with(&package, Profile::Dependency).unwrap();
    let profile = map.dependencies.as_ref().unwrap();
    let lag = "dose_modifier:lag";
    // The first consumer: the modifier lane is the first of the matrix.
    assert_eq!(profile.consumers[0], lag);
    let reads: BTreeSet<(&str, Vec<String>)> = profile
        .reads
        .iter()
        .filter(|r| r.consumer == lag)
        .map(|r| (r.input.as_str(), r.via.clone()))
        .collect();
    assert_eq!(
        reads,
        [
            ("parameter:ALAG", vec!["ALAG_i".to_string()]),
            ("random_effect:ETA_ALAG", vec!["ALAG_i".to_string()]),
        ]
        .into_iter()
        .collect()
    );
    // Nothing reads the lag through the input relation any more.
    assert!(!profile
        .consumers
        .iter()
        .any(|c| c.starts_with("input:extravascular->")));
}

#[test]
fn model_events_clocks_and_processed_values_are_annotations_never_relations() {
    let map = map_of("validation/model_events/fixtures/reached.model.json");
    let iv = &map.nodes[map.index_of("input:iv").unwrap()];
    assert_eq!(iv.annotations[0].code, "model_event_dose");
    assert!(iv.annotations[0].text.starts_with("rule rescue"));
    let a = &map.nodes[map.index_of("state:A").unwrap()];
    assert!(a.annotations.iter().any(|x| x.code == "reads_clock"));

    // A reset annotates exactly the states it returns; it adds no relation.
    let mut source = document("validation/model_events/fixtures/reached.model.json");
    source["scientific_model"]["model_events"][0]["events"][0]["action"] =
        serde_json::json!({"kind": "reset", "compartments": ["A"]});
    let reset = project(&package_of(source)).expect("the reset model compiles");
    let a = &reset.nodes[reset.index_of("state:A").unwrap()];
    assert!(a
        .annotations
        .iter()
        .any(|x| x.code == "model_event_reset" && x.text.starts_with("rule rescue")));
    assert_eq!(ids(&reset), ids(&map));

    let map = map_of("validation/clocks/fixtures/one_value.model.json");
    let readout = &map.nodes[map.index_of("readout:TIME_GAP").unwrap()];
    assert_eq!(readout.annotations[0].code, "reads_clock");
    // The dose amount reads the clock: its modifier node carries it, not the input relation.
    let dose = node(&map, "dose_modifier:amount");
    assert!(dose.annotations.iter().any(|x| x.code == "reads_clock"));
    assert!(relation(&map, "input:iv->A").annotations.is_empty());
    let text = render(&map, Charset::Ascii, 200);
    for annotation in readout.annotations.iter().chain(&dose.annotations) {
        let line = format!("{}: {}", annotation.code, annotation.text);
        assert!(text.contains(&line), "{line}");
    }
}

#[test]
fn a_component_lowered_to_a_generic_ode_and_parameter_relations_are_named() {
    // A closed-form kernel runs a rule scheduled before the solve itself (issue #332): the map
    // draws the authored kernel, names no lowering, and annotates what the rule acts on.
    let mut source = document("fixtures/one_compartment_oral.model.json");
    source["scientific_model"]["model_events"] = serde_json::json!([{
        "id": "extra",
        "trigger": {"kind": "state_start"},
        "events": [{
            "delay": {"source": "literal", "value": 2.0},
            "unit": {"symbol": "h"},
            "action": {"kind": "reset", "compartments": ["central"]}
        }]
    }]);
    let native = project(&package_of(source.clone())).expect("the native model compiles");
    assert_eq!(native.component_kind, "one_compartment_linear");
    assert!(native
        .omissions
        .iter()
        .all(|o| o.code != "lowered_component"));
    let central = &native.nodes[native.index_of("state:central").unwrap()];
    assert!(central
        .annotations
        .iter()
        .any(|x| x.code == "model_event_reset"));

    // A rule with a guard compiles it as the generic_ode it solves.
    source["scientific_model"]["model_events"][0]["guard"] = serde_json::json!({
        "any": [{"all": [{
            "cmp": "gt",
            "lhs": {"op": "constant", "value": 1.0},
            "rhs": {"op": "constant", "value": 0.0}
        }]}]
    });
    let map = project(&package_of(source)).expect("the lowered model compiles");
    assert_eq!(map.component_kind, "generic_ode");
    let lowered = map
        .omissions
        .iter()
        .find(|o| o.code == "lowered_component")
        .expect("the lowering is named");
    assert!(
        lowered
            .reason
            .starts_with("authored as one_compartment_linear"),
        "{}",
        lowered.reason
    );
    assert!(of_kind(&map, RelationKind::Transfer).is_empty());

    let mut source = document("fixtures/one_compartment_oral.model.json");
    let model = &mut source["scientific_model"];
    model["parameters"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!({
            "id": "KA_REF", "value": 1.2, "unit": {"symbol": "1/h"},
            "domain": "positive", "role": "structural"
        }));
    model["parameter_relations"] = serde_json::json!([
        {"id": "R", "kind": "same", "dependent": ["Ka"], "source": ["KA_REF"]}
    ]);
    let map = project(&package_of(source)).expect("the related model compiles");
    assert!(map
        .omissions
        .iter()
        .any(|o| o.code == "parameter_relations"));
}

#[test]
fn the_tables_hold_every_row_of_the_map_with_ids_as_join_keys() {
    let package = package_of(document(
        "fixtures/mammillary_complex_transit_late_depot.model.json",
    ));
    let map = project_with(&package, Profile::Dependency).unwrap();
    let t = tables(&map);
    assert_eq!(t.schema_version, TABLES_SCHEMA_VERSION);
    assert_eq!(t.nodes.len(), map.nodes.len());
    assert_eq!(t.relations.len(), map.relations.len());
    assert_eq!(t.omissions.len(), map.omissions.len());
    let mut cells: BTreeMap<(usize, usize), Vec<String>> = BTreeMap::new();
    for r in &t.relations {
        cells
            .entry((r.row - 1, r.column - 1))
            .or_default()
            .push(r.display_id.clone());
    }
    assert_eq!(cells, map.cells());
    let nodes: BTreeSet<&str> = t.nodes.iter().map(|n| n.id.as_str()).collect();
    for r in &t.relations {
        assert!(nodes.contains(r.source.as_str()) && nodes.contains(r.target.as_str()));
    }
    let details: usize = map.nodes.iter().map(|n| n.details.len()).sum();
    assert_eq!(t.node_details.len(), details);
    let node_reads: usize = map.nodes.iter().map(|n| n.reads.len()).sum();
    assert_eq!(t.node_reads.len(), node_reads);
    // A dose modifier's row carries its equation and provenance; no other row does.
    for (row, node) in t.nodes.iter().zip(&map.nodes) {
        assert_eq!(row.equation, node.equation);
        assert_eq!(row.provenance, node.provenance);
        assert_eq!(row.role == "dose_modifier", row.equation.is_some());
    }
    assert!(t.node_reads.iter().any(|r| r.id == "D_LATE_i"));
    let reads: usize = map.relations.iter().map(|r| r.reads.len()).sum();
    assert_eq!(t.relation_reads.len(), reads);
    let profile = map.dependencies.as_ref().unwrap();
    assert_eq!(t.dependency_reads.len(), profile.reads.len());
    let via: usize = profile.reads.iter().map(|r| r.via.len()).sum();
    assert_eq!(t.dependency_via.len(), via);
    // Every row carries every field: an absent value is null, never a missing key.
    let value = serde_json::to_value(&t).unwrap();
    for (name, table) in value.as_object().unwrap() {
        let Some(rows) = table.as_array() else {
            continue;
        };
        let keys: BTreeSet<Vec<String>> = rows
            .iter()
            .map(|row| row.as_object().unwrap().keys().cloned().collect())
            .collect();
        assert!(keys.len() <= 1, "{name}: rows with different fields");
    }
    let back: ModelMapTables = serde_json::from_value(value).unwrap();
    assert_eq!(back, t);
}

#[test]
fn the_dependency_matrix_reads_back_from_the_text_at_every_width() {
    let map = project_with(
        &package_of(document(
            "validation/model_events/fixtures/platelet.model.json",
        )),
        Profile::Dependency,
    )
    .unwrap();
    let profile = map.dependencies.as_ref().unwrap();
    let expected: BTreeSet<(usize, String)> = profile
        .reads
        .iter()
        .map(|r| {
            let row = profile.inputs.iter().position(|i| i.id == r.input).unwrap();
            let column = match map.index_of(&r.consumer) {
                Some(index) => (index + 1).to_string(),
                None => relation(&map, &r.consumer).display_id.clone(),
            };
            (row, column)
        })
        .collect();
    for width in [usize::MAX, 70] {
        let text = render(&map, Charset::Ascii, width);
        let start = text.find("\ndependencies (").unwrap();
        let end = text.find("\ninputs:\n").unwrap();
        let mut shown = BTreeSet::new();
        let mut headers: Vec<String> = Vec::new();
        for line in text[start..end].lines() {
            let Some((label, right)) = line.split_once('|') else {
                continue;
            };
            if label.trim().is_empty() {
                headers = right.split_whitespace().map(String::from).collect();
                continue;
            }
            let row = label
                .split_whitespace()
                .next()
                .unwrap()
                .parse::<usize>()
                .unwrap()
                - 1;
            for (k, cell) in right.split_whitespace().enumerate() {
                if cell == "x" {
                    shown.insert((row, headers[k].clone()));
                }
            }
        }
        assert_eq!(shown, expected, "width {width}");
    }
}

/// The committed v1alpha1 documents (`validation/model_map/fixtures/v1alpha1/`, printed by the
/// binary before v1alpha2): each fixture's map under both profiles, and two fixtures' tables.
fn v1alpha1_index() -> Vec<Value> {
    let index: Value = serde_json::from_slice(&fixture(
        "validation/model_map/fixtures/v1alpha1/index.json",
    ))
    .unwrap();
    index["fixtures"].as_array().unwrap().clone()
}

fn v1alpha1_document(file: &str) -> Value {
    serde_json::from_slice(&fixture(&format!(
        "validation/model_map/fixtures/v1alpha1/{file}"
    )))
    .unwrap()
}

#[test]
fn a_v1alpha1_map_migrates_to_the_v1alpha2_map_of_the_same_model() {
    let mut details = 0;
    let mut tables_read = 0;
    for entry in v1alpha1_index() {
        let model = entry["model"].as_str().unwrap();
        let package = package_of(document(model));
        let mut documents = vec![
            (entry["map"].as_str().unwrap(), Profile::Structural),
            (entry["dependency"].as_str().unwrap(), Profile::Dependency),
        ];
        if let Some(file) = entry["tables"].as_str() {
            documents.push((file, Profile::Dependency));
            tables_read += 1;
        }
        for (file, profile) in documents {
            let old = v1alpha1_document(file);
            assert!(old["schema_version"]
                .as_str()
                .unwrap()
                .ends_with("/v1alpha1"));
            details += old["relations"]
                .as_array()
                .unwrap()
                .iter()
                .map(|r| r["details"].as_array().map_or(0, Vec::len))
                .sum::<usize>()
                + old["relation_details"].as_array().map_or(0, Vec::len);
            let migrated =
                read(&serde_json::to_vec(&old).unwrap()).unwrap_or_else(|e| panic!("{file}: {e}"));
            let projected = project_with(&package, profile).unwrap();
            if migrated != projected {
                let (a, b) = (
                    serde_json::to_value(&migrated).unwrap(),
                    serde_json::to_value(&projected).unwrap(),
                );
                panic!(
                    "{file}: the migration differs at {}",
                    first_difference(&a, &b, "")
                );
            }
        }
    }
    // The documents carry the detail lines the migration turns into nodes.
    assert!(details > 30, "{details}");
    assert_eq!(tables_read, 2);
}

/// Where two JSON values first differ, as a path with both values.
fn first_difference(a: &Value, b: &Value, at: &str) -> String {
    match (a, b) {
        (Value::Object(x), Value::Object(y)) => {
            for key in x.keys().chain(y.keys()) {
                let (u, v) = (&x.get(key), &y.get(key));
                if u != v {
                    return match (u, v) {
                        (Some(u), Some(v)) => first_difference(u, v, &format!("{at}.{key}")),
                        _ => format!("{at}.{key}: {u:?} / {v:?}"),
                    };
                }
            }
            String::new()
        }
        (Value::Array(x), Value::Array(y)) if x.len() == y.len() => x
            .iter()
            .zip(y)
            .enumerate()
            .find(|(_, (u, v))| u != v)
            .map(|(i, (u, v))| first_difference(u, v, &format!("{at}[{i}]")))
            .unwrap_or_default(),
        _ => format!("{at}: {a} / {b}"),
    }
}

fn complex_v1alpha1(profile: &str) -> Value {
    let entry = v1alpha1_index()
        .into_iter()
        .find(|e| e["name"] == "mammillary_complex")
        .unwrap();
    v1alpha1_document(entry[profile].as_str().unwrap())
}

fn refusal(document: &Value) -> String {
    read(&serde_json::to_vec(document).unwrap()).unwrap_err()
}

#[test]
fn a_v1alpha1_document_that_does_not_say_who_reads_what_is_refused_by_name() {
    // The late depot's relation reads its fraction itself and its release window through a
    // modifier: an annotation on it could be either's.
    let mut old = complex_v1alpha1("map");
    let late = old["relations"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|r| r["id"] == "input:extravascular->depot_1")
        .unwrap();
    late["annotations"] = serde_json::json!([{"code": "reads_clock", "text": "t"}]);
    let error = refusal(&old);
    assert!(error.contains("does not say which"), "{error}");

    // A read through the fraction and the release window at once cannot be split.
    let mut old = complex_v1alpha1("dependency");
    let read = old["dependencies"]["reads"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|r| r["consumer"] == "input:extravascular->depot_1")
        .expect("the late depot's relation reads an input");
    read["via"] = serde_json::json!(["D_LATE_i", "F_LATE_i"]);
    let error = refusal(&old);
    assert!(
        error.contains("passes through 2 of its quantities"),
        "{error}"
    );
    // ... and one no quantity reaches is no read of the relation.
    read_mut(&mut old)["via"] = serde_json::json!(["NOT_A_PARAMETER"]);
    let error = refusal(&old);
    assert!(
        error.contains("passes through 0 of its quantities"),
        "{error}"
    );

    // A detail line that is no dose modifier, or a detail on another kind of relation.
    for (index, line) in [
        (0, "a line the projection never wrote"),
        (0, "from the dose record: amount (no default stated)"),
        (0, "release window: over a day"),
        (0, "two words = x"),
    ] {
        let mut old = complex_v1alpha1("map");
        old["relations"][index]["details"] = serde_json::json!([line]);
        let error = refusal(&old);
        assert!(
            error.contains("is no dose modifier this reader knows"),
            "{error}"
        );
    }
    let mut old = complex_v1alpha1("map");
    let transfer = old["relations"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|r| r["kind"] == "transfer")
        .unwrap();
    transfer["details"] = serde_json::json!(["lag = 1"]);
    assert!(refusal(&old).contains("only an input relation's dose modifiers"));
    // A v1alpha2 role or kind is no v1alpha1 one.
    let mut old = complex_v1alpha1("map");
    old["nodes"][0]["role"] = serde_json::json!("dose_modifier");
    assert!(refusal(&old).starts_with("not a mantra.model-map/v1alpha1 document"));
    let old = complex_v1alpha1("map");
    let wrong: v1alpha1::ModelMap = serde_json::from_value(old).unwrap();
    let mut renamed = wrong.clone();
    renamed.schema_version = SCHEMA_VERSION.to_string();
    assert!(v1alpha1::migrate(renamed)
        .unwrap_err()
        .contains("is not mantra.model-map/v1alpha1"));
}

fn read_mut(old: &mut Value) -> &mut Value {
    old["dependencies"]["reads"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|r| r["consumer"] == "input:extravascular->depot_1")
        .unwrap()
}

#[test]
fn a_document_the_reader_does_not_know_or_that_names_what_it_lacks_is_refused() {
    let map = project_with(
        &package_of(document(
            "fixtures/mammillary_complex_transit_late_depot.model.json",
        )),
        Profile::Dependency,
    )
    .unwrap();
    assert!(read(b"not json")
        .unwrap_err()
        .starts_with("a model map document is JSON"));
    let error = read(br#"{"schema_version": "mantra.model-map/v0"}"#).unwrap_err();
    assert!(error.contains("no model map this reader knows"), "{error}");
    assert!(error.contains("mantra.model-map/v1alpha1"), "{error}");
    assert!(read(br#"{"schema_version": "mantra.model-map/v1alpha2"}"#)
        .unwrap_err()
        .starts_with("not a mantra.model-map/v1alpha2 document"));

    let refused = |edit: &dyn Fn(&mut Value)| -> String {
        let mut value = serde_json::to_value(&map).unwrap();
        edit(&mut value);
        refusal(&value)
    };
    let error = refused(&|v| v["relations"][0]["target"] = serde_json::json!("state:nowhere"));
    assert!(error.contains("which is no node of the map"), "{error}");
    let error = refused(&|v| {
        v["dependencies"]["reads"][0]["consumer"] = serde_json::json!("state:nowhere")
    });
    assert!(
        error.contains("names what the map does not hold"),
        "{error}"
    );
    let error = refused(&|v| {
        v["dependencies"]["reads"][0]["input"] = serde_json::json!("parameter:NOWHERE")
    });
    assert!(
        error.contains("names what the map does not hold"),
        "{error}"
    );

    // Tables: a role, a kind or an input role no map has; a column named twice or left empty;
    // a map version that is not the tables'.
    let tabled = |edit: &dyn Fn(&mut Value)| -> String {
        let mut value = serde_json::to_value(tables(&map)).unwrap();
        edit(&mut value);
        refusal(&value)
    };
    assert!(
        tabled(&|v| v["nodes"][0]["role"] = serde_json::json!("vat"))
            .contains("`vat` is no node role")
    );
    assert!(
        tabled(&|v| v["relations"][0]["kind"] = serde_json::json!("flux"))
            .contains("`flux` is no relation kind")
    );
    assert!(
        tabled(&|v| v["dependency_inputs"][0]["role"] = serde_json::json!("constant"))
            .contains("`constant` is no dependency input role")
    );
    let error = tabled(&|v| {
        let first = v["dependency_reads"][0]["column"].clone();
        let other = v["dependency_reads"]
            .as_array()
            .unwrap()
            .iter()
            .position(|r| r["column"] != first)
            .unwrap();
        v["dependency_reads"][other]["column"] = first;
    });
    assert!(error.contains("names both"), "{error}");
    let error = tabled(&|v| {
        for read in v["dependency_reads"].as_array_mut().unwrap() {
            let column = read["column"].as_u64().unwrap();
            read["column"] = serde_json::json!(column + 1);
        }
    });
    assert!(error.contains("leave a column with no consumer"), "{error}");
    let error =
        tabled(&|v| v["map_schema_version"] = serde_json::json!("mantra.model-map/v1alpha1"));
    assert!(
        error.contains("which is not mantra.model-map/v1alpha2"),
        "{error}"
    );
    let mut wrong = tables(&map);
    wrong.schema_version = "mantra.model-map-tables/v1alpha1".to_string();
    assert!(map_of_tables(wrong)
        .unwrap_err()
        .contains("is not mantra.model-map-tables/v1alpha2"));

    // v1alpha1 tables: an unknown role or kind; the wrong version handed to its reader.
    let entry = v1alpha1_index()
        .into_iter()
        .find(|e| e["tables"].is_string())
        .unwrap();
    let old = v1alpha1_document(entry["tables"].as_str().unwrap());
    let mut bad = old.clone();
    bad["nodes"][0]["role"] = serde_json::json!("dose_modifier");
    assert!(refusal(&bad).contains("is no v1alpha1 node role"));
    let mut bad = old.clone();
    bad["relations"][0]["kind"] = serde_json::json!("modify");
    assert!(refusal(&bad).contains("is no v1alpha1 relation kind"));
    let mut wrong: v1alpha1::ModelMapTables = serde_json::from_value(old).unwrap();
    wrong.schema_version = TABLES_SCHEMA_VERSION.to_string();
    assert!(v1alpha1::map_of_tables(wrong)
        .unwrap_err()
        .contains("is not mantra.model-map-tables/v1alpha1"));
}

#[test]
fn what_an_equation_reads_beyond_the_map_is_named_on_its_reader() {
    let dependency_of =
        |path: &str| project_with(&package_of(document(path)), Profile::Dependency).unwrap();
    // A processed value read by an equation is an annotation on that node or relation.
    let map = map_of("validation/model_composition/flattened/auc_window_driven.model.json");
    let annotated: Vec<&MapAnnotation> = map
        .nodes
        .iter()
        .flat_map(|n| &n.annotations)
        .chain(map.relations.iter().flat_map(|r| &r.annotations))
        .filter(|a| a.code == "reads_processed")
        .collect();
    assert!(!annotated.is_empty());
    assert!(annotated
        .iter()
        .all(|a| a.text.contains("processing.AUC24")));
    // An `omega` leaf is an input of its own, a covariance cell.
    let profile =
        dependency_of("validation/omega_sigma_leaves/fixtures/omega_mean_scale_sd_form.model.json")
            .dependencies
            .unwrap();
    let cell = profile
        .inputs
        .iter()
        .find(|i| i.id.starts_with("parameter:omega["))
        .expect("the omega leaf is an input");
    assert_eq!(cell.details, ["a covariance cell an `omega` leaf reads"]);
    // A covariate's declared imputation is its detail; an occurrence test reads the covariate.
    let profile = dependency_of(
        "validation/covariates_time_varying/fixtures/oracle_smooth_log_one_compartment_linear.model.json",
    )
    .dependencies
    .unwrap();
    let weight = profile
        .inputs
        .iter()
        .find(|i| i.id == "covariate:WT")
        .unwrap();
    assert_eq!(
        weight.details,
        ["declared imputation: {\"smooth\":{\"curve\":\"log\"}}"]
    );
    let profile =
        dependency_of("validation/categorical_covariates/fixtures/truth_marker.model.json")
            .dependencies
            .unwrap();
    assert!(profile.inputs.iter().any(|i| i.id == "covariate:ADA"));

    // The walk itself: a mixture class, a model event's switch, a categorical selection and an
    // individual parameter that reads itself (the walk stops rather than loop).
    let package = package_of(document("fixtures/one_compartment_oral.model.json"));
    let mut model = package.scientific_model.clone();
    let first = model.individual_parameters[0].id.0.clone();
    model.individual_parameters[0].expression =
        serde_json::from_value(serde_json::json!({"op": "individual", "id": first})).unwrap();
    let declarations = Declarations::of_model(&model);
    let walk = dependency::Walk::new(&model, &declarations);
    let reach = walk.reach(&[
        dependency::Root::Expr(serde_json::json!({"op": "mixture_class_equals", "class": "A"})),
        dependency::Root::Expr(serde_json::json!({"op": "model_event_reached", "rule": "r"})),
        dependency::Root::Expr(
            serde_json::json!({"op": "categorical_select", "covariate": "SEX", "cases": []}),
        ),
        dependency::Root::Id(first),
        dependency::Root::Id("NOT_DECLARED".to_string()),
    ]);
    let codes: Vec<String> = reach.annotations().into_iter().map(|a| a.code).collect();
    assert_eq!(codes, ["reads_model_event_switch", "reads_mixture_class"]);
}

#[test]
fn a_submodel_a_transit_history_and_a_lag_spread_supply_their_own_modifiers() {
    // A closed-form submodel other than transit declares every dose slot itself: the history's
    // slots are the submodel's, named for the one route that reads them where the slot has
    // several nodes, and the record's amount is still one node across both routes.
    let map = map_of("fixtures/mammillary_multi_route_absorption.model.json");
    let rate = node(&map, "dose_modifier:extravascular.rate");
    assert_eq!(rate.equation.as_deref(), Some("rate = Ka_i = Ka"));
    assert_eq!(rate.provenance.as_deref(), Some("model_supplied"));
    assert_eq!(
        node(&map, "dose_modifier:iv.rate").equation.as_deref(),
        Some("rate from the dose record")
    );
    let amount: Vec<&str> = of_kind(&map, RelationKind::Modify)
        .iter()
        .filter(|r| r.source == "dose_modifier:amount")
        .map(|r| r.target.as_str())
        .collect();
    assert_eq!(amount, ["input:iv", "input:extravascular"]);

    // A transit history's own bioavailability is the history's modifier where the record would
    // supply it.
    let mut source = document("fixtures/one_compartment_transit_fixed_n.model.json");
    let model = &mut source["scientific_model"];
    model["parameters"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!({
            "id": "F", "value": 0.7, "unit": {"symbol": "1"},
            "domain": {"bounded": {"lower": 0.0, "upper": 1.0}}, "role": "structural"
        }));
    model["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!({
            "id": "F_i", "unit": {"symbol": "1"}, "expression": {"op": "fixed", "id": "F"}
        }));
    model["components"][0]["absorption"]["bioavailability"] = serde_json::json!("F_i");
    let map = project(&package_of(source)).expect("the transit model with F compiles");
    let f = node(&map, "dose_modifier:bioavailability");
    assert_eq!(f.equation.as_deref(), Some("bioavailability = F_i = F"));
    assert_eq!(f.reads, ["F_i"]);

    // A declared lag spread is a modifier of its own.
    let mut source = document("validation/model_composition/fixtures/pk_oral_lagged.model.json");
    source["scientific_model"]["components"][0]["dosing"]["extravascular"]["dose_values"]
        ["lag_spread"] = serde_json::json!({"width": 0.2, "unit": {"symbol": "h"}});
    let map = project(&package_of(source)).expect("the spread lag compiles");
    let spread = node(&map, "dose_modifier:lag_spread");
    assert_eq!(
        spread.equation.as_deref(),
        Some("a triangular arrival of width 0.2 h about the lagged dose time")
    );
    assert_eq!(spread.provenance.as_deref(), Some("lag_spread"));
    let order: Vec<&str> = map
        .nodes
        .iter()
        .filter(|n| n.role == NodeRole::DoseModifier)
        .map(|n| n.label.as_str())
        .collect();
    assert_eq!(order, ["amount", "lag", "lag_spread", "bioavailability"]);
}

#[test]
fn a_relation_that_reads_a_mixture_class_is_annotated_in_every_rendering() {
    // CL_i chooses between two classes' clearances: the removal reads the subject's class. The
    // grammar's `mixture_condition` is what the plan keeps, so the walk names it.
    let map = map_of("validation/population_mixture/fixtures/two_class_recovery.model.json");
    let removal = relation(&map, "removal:central->outside");
    assert_eq!(
        removal.annotations,
        [MapAnnotation {
            code: "reads_mixture_class".to_string(),
            text: "its equation reads the subject's mixture class".to_string(),
        }]
    );
    let text = render(&map, Charset::Ascii, 200);
    assert!(text.contains("reads_mixture_class: its equation reads the subject's mixture class"));
    let t = tables(&map);
    assert!(t
        .annotations
        .iter()
        .any(|a| a.owner == removal.id && a.code == "reads_mixture_class"));
    assert_eq!(map_of_tables(t).unwrap(), map);
}

#[test]
fn two_endpoints_on_one_readout_share_its_node_and_its_derive_relations() {
    let mut source = document("validation/global_start/fixtures/full_tmdd.model.json");
    let model = &mut source["scientific_model"];
    model["parameters"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!({
            "id": "PROP_RTOT2", "value": 0.1, "unit": {"symbol": "1"},
            "domain": "nonnegative", "role": "residual"
        }));
    model["endpoints"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!({
            "id": "TOTAL_AGAIN", "component": "TMDD",
            "prediction": {"output": {"id": "RTOT"}},
            "likelihood": {"kind": "proportional_normal", "sigma_prop": "PROP_RTOT2"}
        }));
    let map = project(&package_of(source)).expect("the second endpoint compiles");
    let readouts: Vec<&str> = map
        .nodes
        .iter()
        .filter(|n| n.role == NodeRole::Readout)
        .map(|n| n.id.as_str())
        .collect();
    assert_eq!(readouts, ["readout:RTOT"]);
    assert_eq!(of_kind(&map, RelationKind::Derive).len(), 2);
    let observed: Vec<&str> = of_kind(&map, RelationKind::Observe)
        .iter()
        .filter(|r| r.source == "readout:RTOT")
        .map(|r| r.target.as_str())
        .collect();
    assert_eq!(observed, ["endpoint:TOTAL_TARGET", "endpoint:TOTAL_AGAIN"]);

    // The same for the central concentration of a closed-form kernel.
    let mut source = document("fixtures/one_compartment_oral.model.json");
    let model = &mut source["scientific_model"];
    model["parameters"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!({
            "id": "SIGMA_2", "value": 0.1, "unit": {"symbol": "1"},
            "domain": "nonnegative", "role": "residual"
        }));
    model["endpoints"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!({
            "id": "DV2", "component": "PK", "prediction": "central_concentration",
            "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_2"}
        }));
    let map = project(&package_of(source)).expect("the second endpoint compiles");
    assert_eq!(of_kind(&map, RelationKind::Derive).len(), 1);
    assert_eq!(of_kind(&map, RelationKind::Observe).len(), 2);
    // `project_plan` is `project` on a plan already compiled.
    let package = package_of(document("fixtures/one_compartment_oral.model.json"));
    let plan = package.compile().unwrap();
    assert_eq!(
        project_plan(
            &plan,
            &package.scientific_model.id.0,
            package.semantic_hash().ok()
        ),
        project(&package).unwrap()
    );
    for profile in [Profile::Structural, Profile::Dependency] {
        assert_eq!(Profile::parse(profile.name()), Some(profile));
    }
    assert_eq!(Profile::parse("flux"), None);
    for role in NodeRole::ALL {
        assert_eq!(NodeRole::parse(role.name()), Some(role));
    }
    for kind in RelationKind::ALL {
        assert_eq!(RelationKind::parse(kind.name()), Some(kind));
    }
}

#[test]
fn an_extravascular_event_dose_and_a_reset_of_every_state_annotate_their_nodes() {
    let mut source = document("validation/model_events/fixtures/reached.model.json");
    let model = &mut source["scientific_model"];
    let events = model["model_events"][0]["events"].as_array_mut().unwrap();
    let mut reset = events[0].clone();
    reset["action"] = serde_json::json!({"kind": "reset", "compartments": "all"});
    events.push(reset);
    let map = project(&package_of(source)).expect("the reset of every state compiles");
    for state in map.nodes.iter().filter(|n| n.role == NodeRole::State) {
        assert!(
            state
                .annotations
                .iter()
                .any(|a| a.code == "model_event_reset" && a.text.contains("(event 2)")),
            "{}",
            state.id
        );
    }
}

#[test]
fn a_v1alpha1_lag_spread_and_an_annotation_on_the_relation_itself_migrate() {
    // The lagged oral model's v1alpha1 map with a lag spread line where the projection wrote it
    // (after the model's lines, before the record's) migrates to the map of the spread model.
    let entry = v1alpha1_index()
        .into_iter()
        .find(|e| e["name"] == "lagged_oral_ode")
        .unwrap();
    let mut old = v1alpha1_document(entry["map"].as_str().unwrap());
    let details = old["relations"][0]["details"].as_array_mut().unwrap();
    assert!(details[0].as_str().unwrap().starts_with("lag = "));
    details.insert(
        1,
        serde_json::json!(
            "lag spread: a triangular arrival of width 0.2 h about the lagged dose time"
        ),
    );
    let mut migrated = read(&serde_json::to_vec(&old).unwrap()).unwrap();
    let mut source = document("validation/model_composition/fixtures/pk_oral_lagged.model.json");
    source["scientific_model"]["components"][0]["dosing"]["extravascular"]["dose_values"]
        ["lag_spread"] = serde_json::json!({"width": 0.2, "unit": {"symbol": "h"}});
    let mut projected = project(&package_of(source)).unwrap();
    // The spread changes the package and so its hash, and makes the plan read time (a `clocks`
    // omission the unspread model's document cannot have); nothing else of the map.
    migrated.semantic_hash = None;
    projected.semantic_hash = None;
    let codes: Vec<&str> = projected
        .omissions
        .iter()
        .map(|o| o.code.as_str())
        .collect();
    assert_eq!(
        codes,
        [
            "generic_ode_flows_not_inferred",
            "structural_profile",
            "clocks"
        ]
    );
    migrated.omissions = projected.omissions.clone();
    let (a, b) = (
        serde_json::to_value(&migrated).unwrap(),
        serde_json::to_value(&projected).unwrap(),
    );
    assert_eq!(a, b, "{}", first_difference(&a, &b, ""));

    // A v1alpha1 annotation on an input relation whose only reader is its own equation (the
    // history's transit rate; its modifiers are the record's) stays on the relation.
    let mut old = complex_v1alpha1("map");
    let history = old["relations"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|r| r["id"] == "input:extravascular->central")
        .unwrap();
    history["annotations"] = serde_json::json!([{"code": "reads_clock", "text": "t"}]);
    let migrated = read(&serde_json::to_vec(&old).unwrap()).unwrap();
    assert_eq!(
        relation(&migrated, "input:extravascular->central").annotations,
        [MapAnnotation {
            code: "reads_clock".to_string(),
            text: "t".to_string()
        }]
    );
    let text = render(&migrated, Charset::Unicode, 200);
    assert!(text.contains("reads_clock: t"));
}

#[test]
fn a_network_call_is_followed_to_what_it_reads_and_printed_as_written() {
    // The hybrid ODE's d(Central)/dt adds a network of Central and the covariate RENAL. The call
    // is lowered to a synthetic definition; the walk follows it to its inputs and weights, each
    // read passing through one step that names the network and output.
    let package = package_of(document("fixtures/neural_hybrid_ode.model.json"));
    let map = project_with(&package, Profile::Dependency).unwrap();
    let central = node(&map, "state:Central");
    assert!(
        central.details[0].ends_with("+ network(FLUX, [Central, RENAL], RATE)"),
        "{:?}",
        central.details
    );
    let profile = map.dependencies.as_ref().unwrap();
    let read = |input: &str| {
        profile
            .reads
            .iter()
            .find(|r| r.input == input && r.consumer == "state:Central")
            .unwrap_or_else(|| panic!("{input} is not read by state:Central"))
            .via
            .clone()
    };
    assert_eq!(read("covariate:RENAL"), ["network:FLUX.RATE"]);
    let text = render(&map, Charset::Ascii, 400);
    assert!(text.contains("[C]  covariate:RENAL"), "{text}");
    assert!(text.contains("RENAL -> 9") && text.contains("via network:FLUX.RATE"));
    assert_eq!(read("parameter:FLUX_L1_W0_0"), ["network:FLUX.RATE"]);
    assert_eq!(read("parameter:FLUX_L2_B0"), ["network:FLUX.RATE"]);
    // Every weight the network declares as a free parameter is read, and nothing synthetic
    // surfaces as an input or a step.
    let weights = package.scientific_model.networks[0].parameters();
    for weight in &weights {
        read(&format!("parameter:{}", weight.0));
    }
    assert!(profile
        .reads
        .iter()
        .flat_map(|r| r.via.iter().chain([&r.input]))
        .all(|s| !s.contains("__network")));

    // A network in d(Depot)/dt that reads Peripheral is a dependency of Depot on Peripheral,
    // which nothing else in the model reads there.
    let without = map_of("fixtures/neural_hybrid_ode.model.json");
    assert!(!ids(&without).contains(&"state_dependency:Peripheral->Depot"));
    let mut source = document("fixtures/neural_hybrid_ode.model.json");
    let depot = &mut source["scientific_model"]["components"][0]["derivatives"][0];
    *depot = serde_json::json!({"op": "add", "args": [depot.clone(), {
        "op": "network", "network": "FLUX",
        "inputs": [{"op": "state", "id": "Peripheral"}, {"op": "covariate", "id": "RENAL"}],
        "output": "RATE"
    }]});
    let map = project_with(&package_of(source), Profile::Dependency)
        .expect("a second network call compiles");
    let dependency = relation(&map, "state_dependency:Peripheral->Depot");
    assert_eq!(dependency.provenance, "derivative_reads_state");
    assert!(node(&map, "state:Depot").details[0]
        .ends_with("+ network(FLUX, [Peripheral, RENAL], RATE)"));
    let profile = map.dependencies.as_ref().unwrap();
    assert!(profile.reads.iter().any(|r| r.input == "covariate:RENAL"
        && r.consumer == "state:Depot"
        && r.via == ["network:FLUX.RATE"]));

    // A network read by an individual parameter is a step after that parameter.
    let map = project_with(
        &package_of(document("fixtures/neural_covariate.model.json")),
        Profile::Dependency,
    )
    .unwrap();
    let profile = map.dependencies.as_ref().unwrap();
    let through: Vec<&Vec<String>> = profile
        .reads
        .iter()
        .filter(|r| r.input.starts_with("covariate:"))
        .map(|r| &r.via)
        .collect();
    assert!(!through.is_empty());
    for via in through {
        assert!(via.iter().any(|v| v.starts_with("network:EFF.")), "{via:?}");
    }
}

#[test]
fn an_extravascular_model_event_dose_annotates_the_extravascular_input() {
    // A closed-form kernel with a model event compiles as the generic_ode it solves; the rule's
    // extravascular dose is stated on that route's input node.
    let mut source = document("fixtures/one_compartment_oral.model.json");
    source["scientific_model"]["model_events"] = serde_json::json!([{
        "id": "booster",
        "trigger": {"kind": "state_start"},
        "events": [{
            "delay": {"source": "literal", "value": 12.0},
            "unit": {"symbol": "h"},
            "action": {"kind": "dose", "administration": "extravascular",
                       "amount": {"source": "literal", "value": 5.0}}
        }]
    }]);
    let map = project(&package_of(source)).expect("the booster model compiles");
    let input = node(&map, "input:extravascular");
    assert_eq!(
        input.annotations,
        [MapAnnotation {
            code: "model_event_dose".to_string(),
            text: "rule booster (event 1) gives doses of this route at times the model computes"
                .to_string(),
        }]
    );
    let text = render(&map, Charset::Ascii, 200);
    assert!(text.contains("model_event_dose: rule booster (event 1)"));
}

/// A route of three landings, two depots and an absorption history, for the naming rules.
fn three_landings() -> (Vec<MapNode>, Vec<MapRelation>) {
    let node = |id: &str, role: NodeRole| MapNode {
        id: id.to_string(),
        role,
        label: local(id).to_string(),
        unit: None,
        equation: None,
        reads: Vec::new(),
        provenance: None,
        details: Vec::new(),
        annotations: Vec::new(),
    };
    let landing = |target: &str, provenance: &str| MapRelation {
        id: format!("input:extravascular->{target}"),
        display_id: String::new(),
        kind: RelationKind::Input,
        source: "input:extravascular".to_string(),
        target: format!("state:{target}"),
        equation: None,
        reads: Vec::new(),
        provenance: provenance.to_string(),
        annotations: Vec::new(),
    };
    (
        vec![
            node("input:extravascular", NodeRole::Input),
            node("state:central", NodeRole::State),
            node("state:depot_1", NodeRole::State),
            node("state:depot_2", NodeRole::State),
        ],
        vec![
            landing("central", "absorption_history"),
            landing("central", "absorption_history"),
            landing("depot_1", "declared_depot"),
            landing("depot_2", "declared_depot"),
        ],
    )
}

#[test]
fn a_modifier_some_landings_share_is_named_by_them_and_a_repeated_name_is_numbered() {
    let lag = |equation: &str| modifiers::Modifier {
        slot: "lag".to_string(),
        equation: equation.to_string(),
        reads: Vec::new(),
        provenance: modifiers::MODEL_SUPPLIED,
    };
    let (mut nodes, mut relations) = three_landings();
    // The second history landing is a distinct relation for this rule's sake.
    relations[1].id.push_str("#2");
    let by_landing: BTreeMap<String, Vec<modifiers::Modifier>> = [
        ("input:extravascular->central", lag("lag = H1")),
        ("input:extravascular->central#2", lag("lag = H2")),
        ("input:extravascular->depot_1", lag("lag = A")),
        ("input:extravascular->depot_2", lag("lag = B")),
    ]
    .into_iter()
    .map(|(id, m)| (id.to_string(), vec![m]))
    .collect();
    let became = modifiers::attach(&mut nodes, &mut relations, &by_landing);
    let named: Vec<(&str, &str)> = nodes
        .iter()
        .filter(|n| n.role == NodeRole::DoseModifier)
        .map(|n| (n.label.as_str(), n.equation.as_deref().unwrap()))
        .collect();
    assert_eq!(
        named,
        [
            ("extravascular.absorption_history.lag", "lag = H1"),
            ("extravascular.absorption_history.lag#2", "lag = H2"),
            ("extravascular.depot_1.lag", "lag = A"),
            ("extravascular.depot_2.lag", "lag = B"),
        ]
    );
    let depot = nodes
        .iter()
        .find(|n| n.label == "extravascular.depot_1.lag")
        .unwrap();
    assert_eq!(
        depot.details,
        ["modifies the doses of extravascular that land in depot_1"]
    );
    assert_eq!(
        became["input:extravascular->depot_2"],
        ["dose_modifier:extravascular.depot_2.lag"]
    );
    // One `modify` relation per node into the route's input.
    assert_eq!(
        relations
            .iter()
            .filter(|r| r.kind == RelationKind::Modify)
            .count(),
        4
    );
}

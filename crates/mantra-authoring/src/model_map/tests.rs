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
        if map.component_kind == "generic_ode" {
            assert!(of_kind(&map, RelationKind::Transfer).is_empty(), "{name}");
            assert!(of_kind(&map, RelationKind::Removal).is_empty(), "{name}");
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
        assert_eq!(
            of_kind(&map, RelationKind::Observe).len(),
            endpoints,
            "{name}"
        );
        assert!(endpoints > 0, "{name}");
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
                "tile 1 of 2: columns 1-10 (next: tile 2, columns 11-14)",
                "tile 2 of 2: columns 11-14 (previous: tile 1, columns 1-10)",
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

#[test]
fn an_input_relation_carries_its_dose_modifiers_with_their_expressions() {
    let map = map_of("validation/model_composition/fixtures/pk_oral_lagged.model.json");
    let input = relation(&map, "input:extravascular->depot");
    assert_eq!(input.details[0], "lag = ALAG_i = ALAG * exp(ETA_ALAG)");
    assert!(input.details[1].starts_with("from the dose record: amount, bioavailability"));
    assert!(input.reads.contains(&"ALAG_i".to_string()));

    let map = map_of("fixtures/mammillary_complex_transit_late_depot.model.json");
    let late = relation(&map, "input:extravascular->depot_1");
    assert!(
        late.details.iter().any(|d| d.starts_with(
            "release window: its share enters at a constant rate over duration = D_LATE_i"
        )),
        "{:?}",
        late.details
    );
    assert!(late.reads.contains(&"LAG_LATE_i".to_string()));
    let history = relation(&map, "input:extravascular->central");
    assert!(
        history
            .equation
            .as_deref()
            .unwrap()
            .starts_with("closed-form transit absorption history"),
        "{:?}",
        history.equation
    );

    let map = map_of("validation/model_events/fixtures/platelet.model.json");
    let iv = relation(&map, "input:iv->DEPOT");
    assert!(iv
        .details
        .iter()
        .any(|d| d.starts_with("amount = DOSE_i = ")));
    assert!(iv
        .details
        .iter()
        .any(|d| d.starts_with("bioavailability = GIVEN_i = ")));
    // Every detail is in the text ledger.
    let text = render(&map, Charset::Ascii, 200);
    for detail in &iv.details {
        assert!(text.contains(detail.as_str()), "{detail}");
    }
    // Only a route that takes a finite-duration dose lists a rate or a duration from the record.
    let oral = map_of("fixtures/one_compartment_oral.model.json");
    assert_eq!(
        relation(&oral, "input:extravascular->depot").details,
        ["from the dose record: amount, lag, bioavailability (bioavailability 1 and lag 0 where it gives none)"]
    );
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
    let dose = relation(&map, "input:iv->A");
    assert!(dose.annotations.iter().any(|x| x.code == "reads_clock"));
    let text = render(&map, Charset::Ascii, 200);
    for annotation in readout.annotations.iter().chain(&dose.annotations) {
        let line = format!("{}: {}", annotation.code, annotation.text);
        assert!(text.contains(&line), "{line}");
    }
}

#[test]
fn a_component_lowered_to_a_generic_ode_and_parameter_relations_are_named() {
    // A closed-form kernel with a model event compiles as the generic_ode it solves.
    let mut source = document("fixtures/one_compartment_oral.model.json");
    source["scientific_model"]["model_events"] = serde_json::json!([{
        "id": "extra",
        "trigger": {"kind": "state_start"},
        "events": [{
            "delay": {"source": "literal", "value": 2.0},
            "unit": {"symbol": "h"},
            "action": {"kind": "breakpoint"}
        }]
    }]);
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
    let details: usize = map.relations.iter().map(|r| r.details.len()).sum();
    assert_eq!(t.relation_details.len(), details);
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

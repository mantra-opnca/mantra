//! Issue #422: what a composite score definition is refused for before and during compilation,
//! the affine form of a product with constant factors, conservative support bounds by interval
//! arithmetic past the enumeration budget, and assessments in time order with their states.
//!
//! Each check fails under the plausible wrong implementation it names: a defect reported under
//! another name or not at all, a constant factor treated as a variable (no affine form), bounds
//! that ignore a negative weight or a branch, a negative time sorted after a positive one, or a
//! prorated assessment reported complete.

use mantra_model::score_definition::{
    Affine, AssessedItem, Assessment, AssessmentStatus, CategoryScore, DeclaredSupport,
    IncompleteRule, ItemRecord, ItemState, ItemValue, Orientation, ProvenSupport, ScoreCondition,
    ScoreDefinition, ScoreItem, ScoreMap, ScoreNode, ScoreOperation, ScoreValue, WeightedTerm,
    SCORE_DEFINITION_SCHEMA, SUPPORT_ENUMERATION_LIMIT,
};
use mantra_model::{load_model_package, metric_contract::Comparison, ExecutableModelPlan};
use mantra_types::SemanticId;
use serde_json::json;

/// The reduced ADAS-Cog model: six item endpoints, `ORI`, `NAM`, `CMD`, `PRX`, `LNG`, `WFD`.
fn plan() -> ExecutableModelPlan {
    let path = format!(
        "{}/../../examples/models/irt-adas-cog-reduced/model.json",
        env!("CARGO_MANIFEST_DIR")
    );
    load_model_package(&std::fs::read(path).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn id(s: &str) -> SemanticId {
    SemanticId(s.into())
}

fn item(item: &str, endpoint: &str, map: ScoreMap) -> ScoreItem {
    ScoreItem {
        id: id(item),
        endpoint: id(endpoint),
        map,
    }
}

fn node(name: &str, op: ScoreOperation) -> ScoreNode {
    ScoreNode { id: id(name), op }
}

fn term(of: &str, weight: f64) -> WeightedTerm {
    WeightedTerm { of: id(of), weight }
}

fn definition(
    items: Vec<ScoreItem>,
    nodes: Vec<ScoreNode>,
    output: &str,
    support: DeclaredSupport,
) -> ScoreDefinition {
    ScoreDefinition {
        schema_version: SCORE_DEFINITION_SCHEMA.into(),
        id: id("S"),
        description: None,
        unit: "points".into(),
        orientation: Orientation::HigherIsWorse,
        items,
        nodes,
        output: id(output),
        support,
        assessment: Default::default(),
        incomplete: IncompleteRule::NonEvaluable,
    }
}

fn binary(item_id: &str, endpoint: &str) -> ScoreItem {
    item(
        item_id,
        endpoint,
        ScoreMap::Identity {
            values: vec![0.0, 1.0],
        },
    )
}

#[test]
fn a_score_value_reads_its_number_only_where_it_has_one() {
    assert_eq!(ScoreValue::Complete(3.5).value(), Some(3.5));
    assert_eq!(
        ScoreValue::Prorated {
            value: 7.25,
            answered: 2
        }
        .value(),
        Some(7.25)
    );
    assert_eq!(
        ScoreValue::NonEvaluable(vec![("a".into(), ItemState::Censored)]).value(),
        None
    );
}

#[test]
fn every_defect_of_a_definition_is_named_in_declaration_order() {
    let defective = ScoreDefinition {
        schema_version: "mantra.score-definition/v0".into(),
        incomplete: IncompleteRule::Prorate {
            minimum_answered: 0,
        },
        ..definition(
            vec![
                item("a", "E", ScoreMap::Identity { values: vec![] }),
                item(
                    "b",
                    "E",
                    ScoreMap::Table {
                        scores: vec![CategoryScore {
                            value: 1.0,
                            score: f64::NAN,
                        }],
                    },
                ),
            ],
            vec![
                node(
                    "s",
                    ScoreOperation::Sum {
                        terms: vec![],
                        offset: f64::INFINITY,
                    },
                ),
                node(
                    "p",
                    ScoreOperation::Product {
                        factors: vec![id("a")],
                    },
                ),
                node(
                    "w",
                    ScoreOperation::Piecewise {
                        condition: ScoreCondition {
                            of: id("a"),
                            comparison: Comparison::GreaterThan,
                            threshold: f64::NAN,
                        },
                        then: id("a"),
                        otherwise: id("b"),
                    },
                ),
                node(
                    "c",
                    ScoreOperation::Constant {
                        value: f64::NEG_INFINITY,
                    },
                ),
                node(
                    "t",
                    ScoreOperation::Sum {
                        terms: vec![term("a", f64::NAN)],
                        offset: 0.0,
                    },
                ),
            ],
            "s",
            DeclaredSupport::Lattice {
                lower: 2.0,
                upper: 1.0,
                step: 0.0,
            },
        )
    };
    let expected: Vec<String> = [
        "schema_version: expected mantra.score-definition/v1alpha1, found \
         mantra.score-definition/v0",
        "items.a: the map declares no category",
        "items: endpoint `E` is read by two items; a record is one item's response",
        "items.b: a category's value and score are finite numbers",
        "nodes.s: a sum reads at least one term",
        "nodes.s: weights and the offset are finite",
        "nodes.p: a product reads at least two factors",
        "nodes.w: the threshold is finite",
        "nodes.c: a constant is finite",
        "nodes.t: weights and the offset are finite",
        "support: a lattice's step is positive",
        "support: lower and upper are finite, lower at most upper",
        "incomplete: minimum_answered is between 1 and the 2 items",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    assert_eq!(defective.problems(), expected);
    // Compilation reports them all, before reading the plan.
    let error = defective.compile(&plan()).unwrap_err();
    assert_eq!(
        error,
        format!("the score definition is invalid: {}", expected.join("; "))
    );

    // A score with no item, and a proration past the items it has.
    let empty = ScoreDefinition {
        incomplete: IncompleteRule::Prorate {
            minimum_answered: 1,
        },
        ..definition(
            vec![],
            vec![],
            "x",
            DeclaredSupport::Bounded {
                lower: 0.0,
                upper: f64::INFINITY,
            },
        )
    };
    assert_eq!(
        empty.problems(),
        vec![
            "items: a score reads at least one item".to_string(),
            "support: lower and upper are finite, lower at most upper".to_string(),
            "incomplete: minimum_answered is between 1 and the 0 items".to_string(),
        ]
    );
}

#[test]
fn a_product_with_constant_factors_keeps_the_score_affine() {
    let plan = plan();
    let score = definition(
        vec![binary("ori", "ORI"), binary("nam", "NAM")],
        vec![
            node("two", ScoreOperation::Constant { value: 2.0 }),
            node("three", ScoreOperation::Constant { value: 3.0 }),
            // Every factor constant: the product is the constant 6.
            node(
                "six",
                ScoreOperation::Product {
                    factors: vec![id("two"), id("three")],
                },
            ),
            // One variable factor: 2 * ori, still affine.
            node(
                "scaled",
                ScoreOperation::Product {
                    factors: vec![id("two"), id("ori")],
                },
            ),
            node(
                "total",
                ScoreOperation::Sum {
                    terms: vec![term("scaled", 1.0), term("six", 1.0), term("nam", 1.0)],
                    offset: 0.0,
                },
            ),
        ],
        "total",
        DeclaredSupport::Lattice {
            lower: 6.0,
            upper: 9.0,
            step: 1.0,
        },
    )
    .compile(&plan)
    .unwrap();
    assert_eq!(
        score.affine,
        Some(Affine {
            offset: 6.0,
            coefficients: vec![2.0, 1.0],
        })
    );
    assert_eq!(
        score.support,
        ProvenSupport::Exact {
            values: vec![6.0, 7.0, 8.0, 9.0]
        }
    );
    assert!(score.support_proved());
    // A product of two variables is not affine.
    let product = definition(
        vec![binary("ori", "ORI"), binary("nam", "NAM")],
        vec![node(
            "both",
            ScoreOperation::Product {
                factors: vec![id("ori"), id("nam")],
            },
        )],
        "both",
        DeclaredSupport::Bounded {
            lower: 0.0,
            upper: 1.0,
        },
    )
    .compile(&plan)
    .unwrap();
    assert_eq!(product.affine, None);
    assert_eq!(
        product.support,
        ProvenSupport::Exact {
            values: vec![0.0, 1.0]
        }
    );
}

#[test]
fn past_the_enumeration_budget_the_support_is_bounded_by_interval_arithmetic() {
    let plan = plan();
    // 1025 categories each: 1025^2 joint outcomes, past the 2^20 enumeration budget.
    let values: Vec<f64> = (0..=1024).map(f64::from).collect();
    let negative = ScoreMap::Table {
        scores: values
            .iter()
            .map(|v| CategoryScore {
                value: *v,
                score: -v,
            })
            .collect(),
    };
    let build = |support: DeclaredSupport| {
        definition(
            vec![
                item(
                    "a",
                    "ORI",
                    ScoreMap::Identity {
                        values: values.clone(),
                    },
                ),
                item("b", "NAM", negative.clone()),
            ],
            vec![
                // a in [0, 1024] times b in [-1024, 0]: [-1048576, 0].
                node(
                    "prod",
                    ScoreOperation::Product {
                        factors: vec![id("a"), id("b")],
                    },
                ),
                node("half", ScoreOperation::Constant { value: 0.5 }),
                // 3 - prod + 2 * 0.5: [4, 1048580]; the negative weight flips the bounds.
                node(
                    "scaled",
                    ScoreOperation::Sum {
                        terms: vec![term("prod", -1.0), term("half", 2.0)],
                        offset: 3.0,
                    },
                ),
                // Either branch: [-1024, 1048580].
                node(
                    "branch",
                    ScoreOperation::Piecewise {
                        condition: ScoreCondition {
                            of: id("a"),
                            comparison: Comparison::GreaterThan,
                            threshold: 10.0,
                        },
                        then: id("scaled"),
                        otherwise: id("b"),
                    },
                ),
            ],
            "branch",
            support,
        )
    };
    let wide = build(DeclaredSupport::Bounded {
        lower: -2000.0,
        upper: 2.0e6,
    })
    .compile(&plan)
    .unwrap();
    assert_eq!(wide.affine, None);
    assert_eq!(wide.joint_outcomes(), 1025 * 1025);
    assert!(wide.joint_outcomes() > SUPPORT_ENUMERATION_LIMIT);
    assert_eq!(
        wide.support,
        ProvenSupport::Conservative {
            lower: -1024.0,
            upper: 1_048_580.0
        }
    );
    assert!(wide.support_proved());
    // Conservative bounds past the declared support compile, and are not a proof.
    let narrow = build(DeclaredSupport::Bounded {
        lower: -1000.0,
        upper: 2.0e6,
    })
    .compile(&plan)
    .unwrap();
    assert!(!narrow.support_proved());
    let low = build(DeclaredSupport::Bounded {
        lower: -2000.0,
        upper: 1.0e6,
    })
    .compile(&plan)
    .unwrap();
    assert!(!low.support_proved());
}

#[test]
fn a_value_outside_a_bounded_support_is_refused_naming_the_interval() {
    let error = definition(
        vec![binary("ori", "ORI")],
        vec![],
        "ori",
        DeclaredSupport::Bounded {
            lower: 0.0,
            upper: 0.5,
        },
    )
    .compile(&plan())
    .unwrap_err();
    assert_eq!(
        error,
        "the score can take 1, which its declared support ([0, 0.5]) does not contain"
    );
}

fn record(endpoint: &str, time: f64, source_row: usize, value: ItemValue) -> ItemRecord {
    ItemRecord {
        endpoint: endpoint.into(),
        time,
        source_row,
        value,
    }
}

#[test]
fn assessments_are_in_time_order_with_prorated_scores_and_refusals_named() {
    let mut document = serde_json::to_value(definition(
        vec![binary("ori", "ORI"), binary("nam", "NAM")],
        vec![node(
            "total",
            ScoreOperation::Sum {
                terms: vec![term("ori", 1.0), term("nam", 1.0)],
                offset: 0.0,
            },
        )],
        "total",
        DeclaredSupport::Lattice {
            lower: 0.0,
            upper: 2.0,
            step: 1.0,
        },
    ))
    .unwrap();
    document["incomplete"] = json!({"kind": "prorate", "minimum_answered": 1});
    let score = serde_json::from_value::<ScoreDefinition>(document)
        .unwrap()
        .compile(&plan())
        .unwrap();
    let records = [
        record("ORI", 2.0, 10, ItemValue::Value(1.0)),
        record("NAM", 2.0, 11, ItemValue::Value(1.0)),
        record("ORI", -1.0, 12, ItemValue::Value(0.0)),
        record("NAM", -1.0, 13, ItemValue::Missing(ItemState::Excluded)),
        record("ORI", -2.0, 14, ItemValue::Value(1.0)),
        record("NAM", -2.0, 15, ItemValue::Value(0.0)),
        record("ORI", 0.5, 16, ItemValue::Value(1.0)),
    ];
    let assessments = score.assess(&records).unwrap();
    let times: Vec<f64> = assessments.iter().map(|a| a.time).collect();
    assert_eq!(times, vec![-2.0, -1.0, 0.5, 2.0]);
    // One of two answered, prorated: 1 * (1 + 1) / 1.
    assert_eq!(
        assessments[2],
        Assessment {
            time: 0.5,
            status: AssessmentStatus::Prorated,
            value: Some(2.0),
            items: vec![
                AssessedItem {
                    item: "ori".into(),
                    source_row: Some(16),
                    value: Some(1.0),
                    state: None,
                },
                AssessedItem {
                    item: "nam".into(),
                    source_row: None,
                    value: None,
                    state: Some(ItemState::Absent),
                },
            ],
        }
    );
    // An excluded item is prorated over too, its record kept with its state.
    assert_eq!(assessments[1].status, AssessmentStatus::Prorated);
    assert_eq!(assessments[1].value, Some(0.0));
    assert_eq!(assessments[1].items[1].source_row, Some(13));
    assert_eq!(assessments[1].items[1].state, Some(ItemState::Excluded));
    assert_eq!(
        (assessments[0].status, assessments[0].value),
        (AssessmentStatus::Complete, Some(1.0))
    );
    assert_eq!(
        (assessments[3].status, assessments[3].value),
        (AssessmentStatus::Complete, Some(2.0))
    );

    let error = score
        .assess(&[record("LNG", 0.0, 7, ItemValue::Value(2.0))])
        .unwrap_err();
    assert_eq!(
        error,
        "a record of endpoint `LNG` (source row 7) is not an item of score `S`"
    );
    let error = score
        .assess(&[record("ORI", f64::NAN, 3, ItemValue::Value(1.0))])
        .unwrap_err();
    assert_eq!(error, "source row 3 has a non-finite time");
    assert!(score.reads("NAM") && !score.reads("LNG"));
}

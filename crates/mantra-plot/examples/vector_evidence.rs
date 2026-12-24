//! Builds the vector-layer figures of `validation/vectors/` (issue #363) from the committed
//! fixtures, for `validation/scripts/vectors_evidence.py` to check against its own oracle and to
//! render through `mantra plot render`.
//!
//!     vector_evidence FIXTURES_DIR OUT_DIR
//!
//! Each fixture (`*.vectors.json`) holds declared rows on two axes and the views to build from
//! them; each view is written as `OUT_DIR/<id>.figure.json`, or, where the view expects a
//! refusal, its message is recorded. Every figure is built again from the rows in another order,
//! from the rows with every valid vector's size changed, and from the rows with one selected row
//! masked; the digests and the ids each build selected go to `OUT_DIR/builds.json`, with each
//! declared raising case's result, so the study can hold the figure to its row order, its
//! selection to the ids alone and the raise to an independent solve.

use mantra_plot::source::Axes;
use mantra_plot::vectors::{
    raise, vectors, Selection, VectorDeclaration, VectorLayerSource, VectorRequest, VectorRow,
    VectorState,
};
use mantra_plot::{
    Aspect, MetricBase, MetricDeclaration, Qualification, Representation, Restriction, Scale,
    Sense, Transform, VectorAnchor, VectorKind, VectorLength,
};
use serde_json::{json, Value};
use std::path::Path;

fn word<T: serde::de::DeserializeOwned>(value: &Value, what: &str) -> T {
    serde_json::from_value(value.clone()).unwrap_or_else(|e| panic!("{what} {value}: {e}"))
}

fn axis(spec: &Value) -> Scale {
    let limits = spec["limits"]
        .as_array()
        .map(|l| [l[0].as_f64().unwrap(), l[1].as_f64().unwrap()]);
    Scale::Continuous {
        label: spec["label"].as_str().unwrap_or("x").to_string(),
        unit: None,
        transform: spec
            .get("transform")
            .map_or(Transform::Linear, |t| word(t, "transform")),
        limits,
        breaks: None,
        reverse: spec["reverse"].as_bool().unwrap_or(false),
        numbers: None,
    }
}

fn pair(value: &Value) -> Option<[f64; 2]> {
    let list = value.as_array()?;
    Some([list.first()?.as_f64()?, list.get(1)?.as_f64()?])
}

fn state(row: &Value) -> VectorState {
    let reason = || row["reason"].as_str().unwrap_or("no reason").to_string();
    match row["state"].as_str().unwrap_or("valid") {
        "valid" => VectorState::Valid,
        "exact_zero" => VectorState::ExactZero,
        "missing" => VectorState::Missing,
        "failed_derivative" => VectorState::FailedDerivative(reason()),
        "failed_metric" => VectorState::FailedMetric(reason()),
        "unsupported" => VectorState::Unsupported(reason()),
        "unqualified" => VectorState::Unqualified(reason()),
        "excluded" => VectorState::Excluded(reason()),
        "out_of_bounds" => VectorState::OutOfBounds(reason()),
        "masked_by_source" => VectorState::MaskedBySource(reason()),
        other => panic!("unknown state {other}"),
    }
}

struct Rows {
    declaration: VectorDeclaration,
    axes: Axes,
    rows: Vec<VectorRow>,
}

impl VectorLayerSource for Rows {
    fn declaration(&self) -> VectorDeclaration {
        self.declaration.clone()
    }
    fn axes(&self) -> Axes {
        self.axes.clone()
    }
    fn rows(&self) -> Vec<VectorRow> {
        self.rows.clone()
    }
}

fn declaration(fixture: &Value) -> VectorDeclaration {
    let d = &fixture["declaration"];
    let kind: VectorKind = word(&d["kind"], "kind");
    VectorDeclaration {
        kind,
        sense: word(&d["sense"], "sense"),
        quantity: d["quantity"].as_str().expect("quantity").to_string(),
        objective: d["objective"].as_str().map(str::to_string),
        chart: d["chart"].as_str().unwrap_or("identity").to_string(),
        axes: [
            fixture["x"]["label"].as_str().unwrap_or("x").to_string(),
            fixture["y"]["label"].as_str().unwrap_or("y").to_string(),
        ],
        omitted_axes: Vec::new(),
        reference_scales: None,
        metric: (kind == VectorKind::RaisedDirection).then(|| MetricDeclaration {
            kind: d["metric"]
                .as_str()
                .unwrap_or("declared metric")
                .to_string(),
            chart: d["chart"].as_str().unwrap_or("identity").to_string(),
            expectation: None,
            random_effect_treatment: None,
            regularization: Some("none".into()),
            base: MetricBase::PerPoint,
            digest: None,
        }),
        restriction: d
            .get("restriction")
            .map_or(Restriction::FullChart, |r| word(r, "restriction")),
        representation: d
            .get("representation")
            .map_or(Representation::Tangent, |r| word(r, "representation")),
        sampled_field: d["sampled_field"].as_bool().unwrap_or(false),
        approximate: None,
        magnitude: None,
        qualification: Qualification::Qualified,
    }
}

fn rows(fixture: &Value) -> Vec<VectorRow> {
    fixture["rows"]
        .as_array()
        .expect("rows")
        .iter()
        .map(|row| {
            let base = pair(&row["base"]).expect("base");
            let id = row["id"].as_str().expect("id");
            let mut out = match pair(&row["components"]) {
                Some(c) => VectorRow::at(id, base, c),
                None => VectorRow::without(id, base, state(row)),
            };
            if row.get("state").is_some() {
                out.state = state(row);
            }
            out.grid_index = row["grid_index"].as_array().map(|g| {
                [
                    g[0].as_u64().unwrap() as usize,
                    g[1].as_u64().unwrap() as usize,
                ]
            });
            out
        })
        .collect()
}

fn request(view: &Value) -> VectorRequest {
    let length = &view["length"];
    let length = match length["kind"].as_str().unwrap_or("signed_raw") {
        "signed_raw" => VectorLength::SignedRaw {
            scale: length["scale"].as_f64().unwrap_or(1.0),
        },
        "direction_only" => VectorLength::DirectionOnly {
            length_px: length["length_px"].as_f64().expect("length_px"),
        },
        "fixed_length" => VectorLength::FixedLength {
            length_px: length["length_px"].as_f64().expect("length_px"),
        },
        other => panic!("unknown length {other}"),
    };
    let selection = &view["selection"];
    let two = |v: &Value| {
        let l = v.as_array().expect("pair");
        [
            l[0].as_u64().unwrap() as usize,
            l[1].as_u64().unwrap() as usize,
        ]
    };
    VectorRequest {
        name: view["name"].as_str().map(str::to_string),
        length,
        anchor: view
            .get("anchor")
            .map_or(VectorAnchor::Tail, |a| word(a, "anchor")),
        head_px: view["head_px"].as_f64().unwrap_or(7.0),
        selection: match selection["kind"].as_str().unwrap_or("all") {
            "all" => Selection::All,
            "ids" => Selection::Ids(word(&selection["ids"], "ids")),
            "grid_stride" => Selection::GridStride {
                stride: two(&selection["stride"]),
                offset: two(&selection["offset"]),
            },
            "seeded_rank_v1" => Selection::SeededRankV1 {
                seed: selection["seed"].as_u64().expect("seed"),
                budget: selection["budget"].as_u64().expect("budget") as usize,
            },
            other => panic!("unknown selection {other}"),
        },
    }
}

fn selected(figure: &mantra_plot::Figure) -> Value {
    figure
        .layer("vector")
        .map(|l| l.stat.parameters["selected_ids"].clone())
        .unwrap_or(Value::Null)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (fixtures, out) = match args.as_slice() {
        [_, f, o] => (Path::new(f), Path::new(o)),
        _ => panic!("usage: vector_evidence FIXTURES_DIR OUT_DIR"),
    };
    std::fs::create_dir_all(out).expect("output directory");
    let mut paths: Vec<_> = std::fs::read_dir(fixtures)
        .expect("fixtures")
        .map(|e| e.expect("entry").path())
        .filter(|p| p.to_string_lossy().ends_with(".vectors.json"))
        .collect();
    paths.sort();
    let mut builds = Vec::new();
    let mut raised = Vec::new();
    for path in paths {
        let fixture: Value =
            serde_json::from_slice(&std::fs::read(&path).expect("read")).expect("fixture JSON");
        for case in fixture["raise"].as_array().into_iter().flatten() {
            let b: Vec<f64> = word(&case["b"], "b");
            let g: Vec<Vec<f64>> = word(&case["g"], "g");
            let on: Vec<usize> = word(&case["selected"], "selected");
            let how: Restriction = word(&case["how"], "how");
            let sense: Sense = word(&case["sense"], "sense");
            raised.push(match raise(&b, &g, &on, how, sense) {
                Ok(r) => json!({
                    "id": case["id"], "components": r.components, "omitted": r.omitted,
                    "norm": r.norm, "refusal": null,
                }),
                Err(e) => json!({"id": case["id"], "refusal": e}),
            });
        }
        let Some(views) = fixture["views"].as_array() else {
            continue;
        };
        let original = rows(&fixture);
        let mut permuted = original.clone();
        permuted.reverse();
        let third = permuted.len() / 3;
        permuted.rotate_left(third);
        // Every valid vector a different size: no selection may read it.
        let mut resized = original.clone();
        for (k, row) in resized.iter_mut().enumerate() {
            if let (VectorState::Valid, Some(c)) = (&row.state, &mut row.components) {
                let factor = 1.0 + k as f64 * 17.0;
                *c = [c[0] * factor, c[1] * factor];
            }
        }
        for spec in views {
            let id = spec["id"].as_str().expect("id");
            let build = |rows: &[VectorRow]| {
                vectors(
                    fixture["title"].as_str().unwrap_or(id),
                    &Rows {
                        declaration: declaration(&fixture),
                        axes: Axes {
                            x: axis(&fixture["x"]),
                            y: axis(&fixture["y"]),
                        },
                        rows: rows.to_vec(),
                    },
                    &request(spec),
                )
                .map(|mut figure| {
                    match spec["aspect"].as_str() {
                        Some("equal") => figure.aspect = Some(Aspect::Equal),
                        Some(other) => panic!("{id}: unknown aspect {other}"),
                        None => {}
                    }
                    figure
                })
            };
            match (build(&original), build(&permuted)) {
                (Ok(figure), Ok(again)) => {
                    let problems = figure.problems(&[]);
                    assert!(problems.is_empty(), "{id}: {problems:?}");
                    std::fs::write(
                        out.join(format!("{id}.figure.json")),
                        mantra_plot::to_json(&figure),
                    )
                    .expect("write");
                    let kept = selected(&figure);
                    // Mask the first selected valid row: the others stay selected.
                    let first = kept
                        .as_array()
                        .and_then(|ids| {
                            ids.iter().filter_map(|i| i.as_str()).find(|i| {
                                original
                                    .iter()
                                    .any(|r| r.id == *i && r.state == VectorState::Valid)
                            })
                        })
                        .map(str::to_string);
                    let mut masked = original.clone();
                    if let Some(first) = &first {
                        for row in masked.iter_mut().filter(|r| &r.id == first) {
                            row.components = None;
                            row.state = VectorState::MaskedBySource("masked for the study".into());
                        }
                    }
                    builds.push(json!({
                        "id": id,
                        "fixture": fixture["name"],
                        "digest": figure.digest(),
                        "permuted_digest": again.digest(),
                        "selected_ids": kept,
                        "resized_selected_ids": build(&resized).map(|f| selected(&f)).ok(),
                        "masked_id": first,
                        "masked_selected_ids": build(&masked).map(|f| selected(&f)).ok(),
                        "refusal": null,
                    }));
                }
                (Err(e), Err(again)) => builds.push(json!({
                    "id": id,
                    "fixture": fixture["name"],
                    "digest": null,
                    "refusal": e,
                    "permuted_refusal": again,
                })),
                (a, b) => panic!(
                    "{id}: built {} in one order and {} in the other",
                    a.is_ok(),
                    b.is_ok()
                ),
            }
        }
    }
    std::fs::write(
        out.join("builds.json"),
        serde_json::to_string_pretty(&json!({"builds": builds, "raised": raised})).expect("json")
            + "\n",
    )
    .expect("write");
    println!(
        "wrote {} builds and {} raises to {}",
        builds.len(),
        raised.len(),
        out.display()
    );
}

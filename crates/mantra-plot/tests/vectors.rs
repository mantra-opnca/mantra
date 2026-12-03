//! Vector layers (issue #363). Raising a differential restricted to a slice is not raising it in
//! the full space and dropping coordinates, and the two are told apart on a metric with a cross
//! term; the pairing and the metric norm survive a change of chart; a metric that does not factor
//! is an error, never a ridge. A layer keeps every supplied row and its state, draws only the
//! valid rows a declared selection keeps, and that selection depends on the rows' ids alone: not
//! on their order, on a neighbour's value or on which rows are masked.

use mantra_plot::source::Axes;
use mantra_plot::vectors::{
    add_vector_layer, raise, vectors, Selection, VectorDeclaration, VectorLayerSource,
    VectorRequest, VectorRow, VectorState,
};
use mantra_plot::*;
use mantra_plot_render::{render_svg, RenderSettings};
use mantra_plot_spec::theme::resolve;

fn near(found: &[f64], expected: &[f64]) {
    assert_eq!(found.len(), expected.len(), "{found:?} vs {expected:?}");
    for (f, e) in found.iter().zip(expected) {
        assert!((f - e).abs() < 1e-12, "{found:?} vs {expected:?}");
    }
}

/// The issue's anisotropic cross-term fixture.
fn cross_term() -> (Vec<f64>, Vec<Vec<f64>>) {
    (
        vec![0.0, 0.0, 1.0],
        vec![
            vec![2.0, 0.0, 1.0],
            vec![0.0, 3.0, 0.0],
            vec![1.0, 0.0, 2.0],
        ],
    )
}

#[test]
fn restricting_then_raising_is_not_raising_then_projecting() {
    let (b, g) = cross_term();
    // On the first two coordinates the restricted differential is zero: so is the direction.
    let restricted = raise(
        &b,
        &g,
        &[0, 1],
        Restriction::RestrictedThenRaised,
        Sense::Ascent,
    )
    .unwrap();
    near(&restricted.components, &[0.0, 0.0]);
    assert!(restricted.omitted.is_empty());
    assert_eq!(restricted.norm, 0.0);
    // Raised in the full space, G^-1 b = (-1/3, 0, 2/3): its first two components are not zero.
    let projected = raise(
        &b,
        &g,
        &[0, 1],
        Restriction::ProjectedAmbient,
        Sense::Ascent,
    )
    .unwrap();
    near(&projected.components, &[-1.0 / 3.0, 0.0]);
    near(&projected.omitted, &[2.0 / 3.0]);
    near(&[projected.norm], &[(2.0_f64 / 3.0).sqrt()]);
    // A descent direction is the negative, with the same norm.
    let descent = raise(
        &b,
        &g,
        &[0, 1],
        Restriction::ProjectedAmbient,
        Sense::Descent,
    )
    .unwrap();
    near(&descent.components, &[1.0 / 3.0, 0.0]);
    near(&descent.omitted, &[-2.0 / 3.0]);
    near(&[descent.norm], &[projected.norm]);
    // The selection's order is the components' order.
    let swapped = raise(
        &b,
        &g,
        &[2, 0],
        Restriction::ProjectedAmbient,
        Sense::Ascent,
    )
    .unwrap();
    near(&swapped.components, &[2.0 / 3.0, -1.0 / 3.0]);
    near(&swapped.omitted, &[0.0]);
}

fn times(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    (0..a.len())
        .map(|i| {
            (0..b[0].len())
                .map(|j| (0..b.len()).map(|k| a[i][k] * b[k][j]).sum())
                .collect()
        })
        .collect()
}

fn transpose(a: &[Vec<f64>]) -> Vec<Vec<f64>> {
    (0..a[0].len())
        .map(|j| a.iter().map(|row| row[j]).collect())
        .collect()
}

fn apply(a: &[Vec<f64>], v: &[f64]) -> Vec<f64> {
    a.iter()
        .map(|row| row.iter().zip(v).map(|(a, v)| a * v).sum())
        .collect()
}

#[test]
fn a_change_of_chart_keeps_the_pairing_and_the_metric_norm() {
    // x = A y, a rotation by the 3-4-5 angle times unequal scales, with its exact inverse.
    let a = vec![vec![0.6 * 4.0, -0.8 * 0.5], vec![0.8 * 4.0, 0.6 * 0.5]];
    let inverse = vec![vec![0.6 / 4.0, 0.8 / 4.0], vec![-0.8 / 0.5, 0.6 / 0.5]];
    let g = vec![vec![5.0, 1.5], vec![1.5, 2.0]];
    let b = vec![0.75, -2.0];
    let x = raise(&b, &g, &[0, 1], Restriction::FullChart, Sense::Ascent).unwrap();
    // In the y chart the differential is A^T b and the metric A^T G A.
    let at = transpose(&a);
    let g_y = times(&times(&at, &g), &a);
    let b_y = apply(&at, &b);
    let y = raise(&b_y, &g_y, &[0, 1], Restriction::FullChart, Sense::Ascent).unwrap();
    // The tangent is one object: its y components are A^-1 of its x components.
    let pushed = apply(&inverse, &x.components);
    for (found, expected) in y.components.iter().zip(&pushed) {
        assert!((found - expected).abs() < 1e-12, "{y:?} vs {pushed:?}");
    }
    // Its norm, and the differential's value on it, do not depend on the chart.
    assert!((x.norm - y.norm).abs() < 1e-12);
    let pairing = |b: &[f64], v: &[f64]| b.iter().zip(v).map(|(b, v)| b * v).sum::<f64>();
    let (in_x, in_y) = (pairing(&b, &x.components), pairing(&b_y, &y.components));
    assert!((in_x - in_y).abs() < 1e-12);
    assert!((in_x - x.norm * x.norm).abs() < 1e-12);
    // G v = b in each chart.
    near(&apply(&g, &x.components), &b);
}

#[test]
fn a_metric_that_does_not_factor_and_a_request_raising_cannot_meet_are_errors() {
    let b = vec![1.0, 1.0];
    let indefinite = vec![vec![1.0, 2.0], vec![2.0, 1.0]];
    let singular = vec![vec![1.0, 1.0], vec![1.0, 1.0]];
    for g in [&indefinite, &singular] {
        let refused = raise(&b, g, &[0, 1], Restriction::FullChart, Sense::Ascent).unwrap_err();
        assert!(
            refused.contains("not numerically positive definite"),
            "{refused}"
        );
    }
    let g = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
    let refused =
        |selected: &[usize], how, sense, b: &[f64]| raise(b, &g, selected, how, sense).unwrap_err();
    assert_eq!(
        refused(&[0, 1], Restriction::FullChart, Sense::Ascent, &[1.0]),
        "a differential of 1 coordinates and a metric of 2 rows"
    );
    assert_eq!(
        refused(&[0, 2], Restriction::ProjectedAmbient, Sense::Ascent, &b),
        "[0, 2] does not select distinct coordinates of 2"
    );
    assert_eq!(
        refused(&[1, 1], Restriction::ProjectedAmbient, Sense::Ascent, &b),
        "[1, 1] does not select distinct coordinates of 2"
    );
    assert_eq!(
        refused(&[0, 1], Restriction::FullChart, Sense::Signed, &b),
        "a raised direction is an ascent or a descent direction, not `signed`"
    );
    assert_eq!(
        refused(&[0], Restriction::FullChart, Sense::Ascent, &b),
        "`full_chart` plots every coordinate; 1 of 2 are selected"
    );
    for how in [
        Restriction::GOrthogonalProjection,
        Restriction::ComponentView,
    ] {
        assert_eq!(
            refused(&[0, 1], how, Sense::Ascent, &b),
            format!(
                "`{}` is its source's own: it is supplied, never formed by raising here",
                how.name()
            )
        );
    }
    assert_eq!(
        refused(&[0, 1], Restriction::Restricted, Sense::Ascent, &b),
        "`restricted` is a differential's restriction: nothing is raised under it"
    );
}

/// A source of declared rows.
struct Rows {
    declaration: VectorDeclaration,
    rows: Vec<VectorRow>,
}

fn declaration(kind: VectorKind) -> VectorDeclaration {
    VectorDeclaration {
        kind,
        sense: match kind {
            VectorKind::Eigenaxis => Sense::Unsigned,
            _ => Sense::Signed,
        },
        quantity: "supplied direction".into(),
        objective: Some("LaplaceContinuous".into()),
        chart: "log".into(),
        axes: ["CL".into(), "V".into()],
        omitted_axes: vec!["KA".into()],
        reference_scales: None,
        metric: None,
        restriction: Restriction::ProjectedAmbient,
        representation: Representation::Tangent,
        sampled_field: true,
        approximate: None,
        magnitude: Some("metric norm of the full direction".into()),
        qualification: Qualification::Qualified,
    }
}

impl VectorLayerSource for Rows {
    fn declaration(&self) -> VectorDeclaration {
        self.declaration.clone()
    }
    fn axes(&self) -> Axes {
        Axes {
            x: Scale::continuous("CL"),
            y: Scale::continuous("V"),
        }
    }
    fn rows(&self) -> Vec<VectorRow> {
        self.rows.clone()
    }
    fn notes(&self) -> Vec<String> {
        vec!["nuisance held at the anchor".into()]
    }
    fn source(&self) -> Option<SourceRef> {
        Some(SourceRef {
            kind: "surface_exploration_report".into(),
            id: None,
            digest: Some("sha256:ab".into()),
        })
    }
}

/// Twelve rows on a 4 x 3 grid, ids `p00`..`p11`: nine valid, one exactly zero, one whose
/// derivative failed and one unqualified.
fn rows() -> Vec<VectorRow> {
    (0..12)
        .map(|k| {
            let (i, j) = (k % 4, k / 4);
            let base = [1.0 + i as f64, 10.0 + 5.0 * j as f64];
            let mut row = match k {
                3 => VectorRow::at(format!("p{k:02}"), base, [0.0, 0.0]),
                5 => VectorRow::without(
                    format!("p{k:02}"),
                    base,
                    VectorState::FailedDerivative("the mode search did not converge".into()),
                ),
                _ => VectorRow::at(format!("p{k:02}"), base, [0.1 * (k as f64 + 1.0), -0.5]),
            };
            if k == 7 {
                row.state = VectorState::Unqualified("the profile stopped at a bound".into());
            }
            if row.components.is_some() {
                row.omitted = vec![0.25];
                row.full_norm = Some(1.0);
                row.magnitude = Some(1.0 + k as f64);
            }
            row.grid_index = Some([i, j]);
            row
        })
        .collect()
}

fn fixed() -> VectorRequest {
    VectorRequest::new(VectorLength::FixedLength { length_px: 20.0 })
}

fn text(table: &DataTable, column: &str) -> Vec<String> {
    let c = table.column(column).unwrap();
    (0..table.rows())
        .map(|r| c.values.text_at(r).unwrap_or("-").to_string())
        .collect()
}

#[test]
fn every_row_is_kept_with_its_state_and_only_valid_rows_are_arrows() {
    let source = Rows {
        declaration: declaration(VectorKind::PointTangent),
        rows: rows(),
    };
    let figure = vectors("directions", &source, &fixed()).unwrap();
    assert!(
        figure.problems(&[]).is_empty(),
        "{:?}",
        figure.problems(&[])
    );
    // The table of every supplied row.
    let all = figure.table("vectors").unwrap();
    assert_eq!(all.rows(), 12);
    assert_eq!(all.column("id").unwrap().role, ColumnRole::SourceRow);
    let states = text(all, "state");
    assert_eq!(states[3], "exact_zero");
    assert_eq!(states[5], "failed_derivative");
    assert_eq!(states[7], "unqualified");
    assert_eq!(states.iter().filter(|s| *s == "valid").count(), 9);
    assert_eq!(text(all, "reason")[5], "the mode search did not converge");
    // The failed row has no components; the unqualified one keeps the ones its source holds.
    let u = all.column("u").unwrap();
    assert_eq!(u.values.number_at(5), None);
    assert_eq!(u.values.number_at(7), Some(0.8));
    assert_eq!(
        all.column("omitted_KA").unwrap().values.number_at(0),
        Some(0.25)
    );
    assert_eq!(all.column("full_norm").unwrap().values.number_at(5), None);
    // The arrows: the nine valid rows, by id.
    let arrows = figure.table("arrows").unwrap();
    assert_eq!(
        text(arrows, "id"),
        ["p00", "p01", "p02", "p04", "p06", "p08", "p09", "p10", "p11"]
    );
    let layer = figure.layer("vector").unwrap();
    assert_eq!(layer.geom, Geom::Vector);
    assert_eq!(layer.stat.transform, "glyph_selection");
    assert_eq!(layer.stat.algorithm.as_deref(), Some("all_v1"));
    assert_eq!(layer.stat.source_table.as_deref(), Some("vectors"));
    let p = &layer.stat.parameters;
    assert_eq!(
        (&p["supplied"], &p["eligible"], &p["selected"], &p["drawn"]),
        (&12.into(), &9.into(), &12.into(), &9.into())
    );
    assert_eq!(
        p["states"],
        serde_json::json!({"valid": 9, "exact_zero": 1, "failed_derivative": 1, "unqualified": 1})
    );
    let declared = layer.vector.as_ref().unwrap();
    assert_eq!(declared.kind, VectorKind::PointTangent);
    assert_eq!(declared.axes, ["CL", "V"]);
    assert_eq!(declared.omitted_axes, ["KA"]);
    assert_eq!(declared.display.head, VectorHead::Arrow);
    assert!(declared.sampled_field);
    assert_eq!(
        declared.magnitude,
        Some(MagnitudeDeclaration {
            column: "magnitude".into(),
            definition: "metric norm of the full direction".into()
        })
    );
    // Each other state is a layer of marks at its base points, in its own role.
    let marks: Vec<(&str, &str, SeriesRole)> = figure
        .layers
        .iter()
        .skip(1)
        .map(|l| (l.id.as_str(), l.name.as_str(), l.role))
        .collect();
    assert_eq!(
        marks,
        [
            ("exact_zero", "exactly zero", SeriesRole::Other),
            ("failed_derivative", "derivative failed", SeriesRole::Failed),
            ("unqualified", "not qualified", SeriesRole::Other),
        ]
    );
    assert_eq!(
        text(figure.table("failed_derivative").unwrap(), "id"),
        ["p05"]
    );
    assert_eq!(
        figure.notes,
        [
            "supplied direction: 12 vectors supplied, 9 valid, 9 drawn; 1 exact zero; 1 failed derivative; 1 unqualified",
            "supplied direction: every arrow drawn at one fixed length, which is not a quantity; the components are in the figure's table",
            "supplied direction: `p05` failed derivative: the mode search did not converge",
            "supplied direction: `p07` unqualified: the profile stopped at a bound",
            "nuisance held at the anchor",
        ]
    );
    assert_eq!(figure.provenance.sources.len(), 1);
    assert_eq!(
        figure.provenance.objective.as_deref(),
        Some("LaplaceContinuous")
    );
    assert_eq!(figure.analysis.as_deref(), Some("vectors"));
    // It draws: nine arrows, and the legend says the length is not a quantity.
    let theme = resolve(&Theme::light(), &[]).unwrap();
    let rendered = render_svg(&figure, &theme, &RenderSettings::default()).unwrap();
    assert_eq!(rendered.svg.matches("class=\"vector\"").count(), 9);
    assert!(rendered.svg.contains("supplied direction (fixed length)"));
    assert_eq!(rendered.glyphs.len(), 9);
}

#[test]
fn the_selection_reads_ids_alone_whatever_the_order_values_or_masks() {
    let request = VectorRequest {
        selection: Selection::SeededRankV1 { seed: 7, budget: 5 },
        ..fixed()
    };
    let build = |rows: Vec<VectorRow>| {
        vectors(
            "directions",
            &Rows {
                declaration: declaration(VectorKind::PointTangent),
                rows,
            },
            &request,
        )
        .unwrap()
    };
    let figure = build(rows());
    let selected =
        |figure: &Figure| figure.layer("vector").unwrap().stat.parameters["selected_ids"].clone();
    let kept = selected(&figure);
    assert_eq!(kept.as_array().unwrap().len(), 5);
    // The same rows supplied in another order give the same figure, byte for byte.
    let mut shuffled = rows();
    shuffled.reverse();
    shuffled.swap(2, 9);
    assert_eq!(to_json(&build(shuffled)), to_json(&figure));
    // A neighbour's magnitude, and a row that becomes masked, move no selected anchor.
    let mut changed = rows();
    for row in &mut changed {
        if let Some(c) = &mut row.components {
            if row.state == VectorState::Valid {
                c[0] *= 1000.0;
            }
        }
    }
    let first = kept[0].as_str().unwrap().to_string();
    let k = changed.iter().position(|r| r.id == first).unwrap();
    changed[k] = VectorRow::without(
        first.clone(),
        changed[k].base,
        VectorState::MaskedBySource("outside the declared region".into()),
    );
    let masked = build(changed);
    assert_eq!(selected(&masked), kept);
    // The masked row is selected and not drawn: the budget is not refilled from its neighbours.
    let was = text(figure.table("arrows").unwrap(), "id");
    let now = text(masked.table("arrows").unwrap(), "id");
    assert!(!now.contains(&first));
    assert!(now.iter().all(|id| was.contains(id)));
    assert_eq!(
        text(masked.table("masked_by_source").unwrap(), "id"),
        [first]
    );
    let p = &masked.layer("vector").unwrap().stat.parameters;
    assert_eq!((&p["seed"], &p["requested_budget"]), (&7.into(), &5.into()));
    // Another seed keeps other anchors; a budget past the rows keeps them all.
    let other = vectors(
        "directions",
        &Rows {
            declaration: declaration(VectorKind::PointTangent),
            rows: rows(),
        },
        &VectorRequest {
            selection: Selection::SeededRankV1 { seed: 8, budget: 5 },
            ..fixed()
        },
    )
    .unwrap();
    assert_ne!(selected(&other), kept);
    let every = vectors(
        "directions",
        &Rows {
            declaration: declaration(VectorKind::PointTangent),
            rows: rows(),
        },
        &VectorRequest {
            selection: Selection::SeededRankV1 {
                seed: 8,
                budget: 50,
            },
            ..fixed()
        },
    )
    .unwrap();
    assert_eq!(selected(&every).as_array().unwrap().len(), 12);
}

#[test]
fn a_grid_stride_and_an_id_list_select_by_index_and_by_name() {
    let source = Rows {
        declaration: declaration(VectorKind::PointTangent),
        rows: rows(),
    };
    let with = |selection| {
        vectors(
            "directions",
            &source,
            &VectorRequest {
                selection,
                ..fixed()
            },
        )
    };
    // Every second column from the second, every second row from the first: p01, p03, p09, p11.
    let striding = with(Selection::GridStride {
        stride: [2, 2],
        offset: [1, 0],
    })
    .unwrap();
    let layer = striding.layer("vector").unwrap();
    assert_eq!(
        layer.stat.parameters["selected_ids"],
        serde_json::json!(["p01", "p03", "p09", "p11"])
    );
    assert_eq!(layer.stat.parameters["stride"], serde_json::json!([2, 2]));
    assert_eq!(layer.stat.parameters["offset"], serde_json::json!([1, 0]));
    // The zero row keeps its place in the stride, as a mark.
    assert_eq!(
        text(striding.table("arrows").unwrap(), "id"),
        ["p01", "p09", "p11"]
    );
    assert_eq!(text(striding.table("exact_zero").unwrap(), "id"), ["p03"]);
    assert!(striding.notes[0].contains("(grid_stride_v1: 4 selected)"));
    // The failed row is not selected here, so it has no layer; the table still holds it.
    assert!(striding.table("failed_derivative").is_none());
    assert_eq!(striding.table("vectors").unwrap().rows(), 12);
    assert_eq!(
        text(striding.table("vectors").unwrap(), "selection")[0],
        "thinned"
    );
    let named = with(Selection::Ids(vec!["p10".into(), "p05".into()])).unwrap();
    assert_eq!(text(named.table("arrows").unwrap(), "id"), ["p10"]);
    assert_eq!(
        text(named.table("failed_derivative").unwrap(), "id"),
        ["p05"]
    );
    assert_eq!(
        with(Selection::Ids(vec!["p99".into()])).unwrap_err(),
        "the source supplies no vector `p99`"
    );
    assert_eq!(
        with(Selection::GridStride {
            stride: [0, 1],
            offset: [0, 0]
        })
        .unwrap_err(),
        "a grid stride is at least one on each axis"
    );
    let mut scattered = rows();
    scattered[4].grid_index = None;
    assert_eq!(
        vectors(
            "directions",
            &Rows {
                declaration: declaration(VectorKind::PointTangent),
                rows: scattered,
            },
            &VectorRequest {
                selection: Selection::GridStride {
                    stride: [1, 1],
                    offset: [0, 0]
                },
                ..fixed()
            },
        )
        .unwrap_err(),
        "a grid stride selects by grid index; the vector `p04` has none"
    );
}

#[test]
fn rows_that_contradict_their_state_or_share_an_id_are_refused() {
    let build = |rows: Vec<VectorRow>| {
        vectors(
            "directions",
            &Rows {
                declaration: declaration(VectorKind::PointTangent),
                rows,
            },
            &fixed(),
        )
    };
    let mut twice = rows();
    twice[1].id = "p00".into();
    assert_eq!(
        build(twice).unwrap_err(),
        "the vector id `p00` is supplied twice"
    );
    // A zero called valid, a non-finite component, a failed row with components, a zero state
    // on a vector that is not zero.
    let mut zero = rows();
    zero[0].components = Some([0.0, 0.0]);
    assert_eq!(
        build(zero).unwrap_err(),
        "the vector `p00` is `valid` with components Some([0.0, 0.0])"
    );
    let mut infinite = rows();
    infinite[0].components = Some([f64::INFINITY, 1.0]);
    assert!(build(infinite)
        .unwrap_err()
        .starts_with("the vector `p00` is `valid`"));
    let mut failed = rows();
    failed[5].components = Some([1.0, 1.0]);
    assert!(build(failed)
        .unwrap_err()
        .starts_with("the vector `p05` is `failed_derivative`"));
    let mut not_zero = rows();
    not_zero[3].components = Some([1.0, 0.0]);
    assert!(build(not_zero)
        .unwrap_err()
        .starts_with("the vector `p03` is `exact_zero`"));
    let mut omitted = rows();
    omitted[0].omitted = vec![1.0, 2.0];
    assert_eq!(
        build(omitted).unwrap_err(),
        "the vector `p00` has 2 omitted components for 1 omitted axes"
    );
}

#[test]
fn a_displacement_is_drawn_to_its_end_and_an_eigenaxis_without_a_head() {
    let mut step = declaration(VectorKind::Displacement);
    step.omitted_axes.clear();
    step.magnitude = None;
    let source = Rows {
        declaration: step,
        rows: vec![VectorRow::at("s", [1.0, 2.0], [0.5, -1.0])],
    };
    // The request's length and anchor are a tangent's: a step runs from its start to its end.
    let request = VectorRequest {
        anchor: VectorAnchor::Middle,
        name: Some("trial step".into()),
        ..fixed()
    };
    let figure = vectors("steps", &source, &request).unwrap();
    assert!(
        figure.problems(&[]).is_empty(),
        "{:?}",
        figure.problems(&[])
    );
    let arrows = figure.table("arrows").unwrap();
    assert_eq!(
        arrows.column("xend").unwrap().values.number_at(0),
        Some(1.5)
    );
    assert_eq!(
        arrows.column("yend").unwrap().values.number_at(0),
        Some(1.0)
    );
    assert!(arrows.column("u").is_none());
    let layer = figure.layer("vector").unwrap();
    assert_eq!(layer.name, "trial step");
    let display = &layer.vector.as_ref().unwrap().display;
    assert_eq!(display.length, VectorLength::SignedRaw { scale: 1.0 });
    assert_eq!(display.anchor, VectorAnchor::Tail);
    assert!(layer.vector.as_ref().unwrap().magnitude.is_none());

    let mut axis = declaration(VectorKind::Eigenaxis);
    axis.omitted_axes.clear();
    let source = Rows {
        declaration: axis,
        rows: vec![VectorRow::at("e0", [1.0, 2.0], [0.6, 0.8])],
    };
    let mut figure = Figure::new("axes", Scale::continuous("CL"), Scale::continuous("V"));
    add_vector_layer(&mut figure, &source, &request).unwrap();
    // A second layer on the same figure takes its own tables and ids.
    add_vector_layer(&mut figure, &source, &fixed()).unwrap();
    assert!(
        figure.problems(&[]).is_empty(),
        "{:?}",
        figure.problems(&[])
    );
    let ids: Vec<&str> = figure.layers.iter().map(|l| l.id.as_str()).collect();
    assert_eq!(ids, ["vector", "vector1"]);
    assert!(figure.table("vectors1").is_some() && figure.table("arrows1").is_some());
    let display = &figure.layers[0].vector.as_ref().unwrap().display;
    assert_eq!(display.head, VectorHead::Headless);
    assert_eq!(display.anchor, VectorAnchor::Middle);
    // No magnitude was supplied, so none is declared.
    assert!(figure.layers[0]
        .vector
        .as_ref()
        .unwrap()
        .magnitude
        .is_none());
}

#[test]
fn every_state_has_its_own_name_words_and_reason() {
    let reason = || "why".to_string();
    let states = [
        VectorState::Valid,
        VectorState::ExactZero,
        VectorState::Missing,
        VectorState::FailedDerivative(reason()),
        VectorState::FailedMetric(reason()),
        VectorState::Unsupported(reason()),
        VectorState::Unqualified(reason()),
        VectorState::Excluded(reason()),
        VectorState::OutOfBounds(reason()),
        VectorState::MaskedBySource(reason()),
    ];
    let names: std::collections::BTreeSet<_> = states.iter().map(|s| s.name()).collect();
    assert_eq!(names.len(), states.len());
    // Each state other than valid, supplied once, gets its own layer, table and count.
    let rows: Vec<VectorRow> = states
        .iter()
        .enumerate()
        .map(|(k, state)| {
            let mut row = VectorRow::without(format!("r{k}"), [k as f64, 1.0], state.clone());
            match state {
                VectorState::Valid => row.components = Some([1.0, 1.0]),
                VectorState::ExactZero => row.components = Some([0.0, 0.0]),
                _ => {}
            }
            row
        })
        .collect();
    let mut plain = declaration(VectorKind::SuppliedVector);
    plain.omitted_axes.clear();
    plain.magnitude = None;
    let figure = vectors(
        "states",
        &Rows {
            declaration: plain,
            rows,
        },
        &fixed(),
    )
    .unwrap();
    assert!(
        figure.problems(&[]).is_empty(),
        "{:?}",
        figure.problems(&[])
    );
    assert_eq!(figure.layers.len(), 10);
    let roles: Vec<SeriesRole> = figure.layers.iter().map(|l| l.role).collect();
    assert_eq!(roles[2], SeriesRole::Missing);
    // `excluded` is told apart from `failed`, which the theme draws alike.
    assert_eq!(roles[7], SeriesRole::Other);
    assert_eq!(
        figure.notes[0],
        "supplied direction: 10 vectors supplied, 1 valid, 1 drawn; 1 exact zero; 1 missing; 1 failed derivative; 1 failed metric; 1 unsupported; 1 unqualified; 1 excluded; 1 out of bounds; 1 masked by source"
    );
    assert_eq!(states[2].reason(), None);
    assert_eq!(states[4].reason(), Some("why"));
}

/// A source that declares only its rows: no notes and no reference.
struct Bare(Rows);

impl VectorLayerSource for Bare {
    fn declaration(&self) -> VectorDeclaration {
        self.0.declaration()
    }
    fn axes(&self) -> Axes {
        self.0.axes()
    }
    fn rows(&self) -> Vec<VectorRow> {
        self.0.rows()
    }
}

#[test]
fn a_source_s_defaults_add_no_note_and_no_reference() {
    let source = Bare(Rows {
        declaration: declaration(VectorKind::PointTangent),
        rows: rows(),
    });
    let figure = vectors("directions", &source, &fixed()).unwrap();
    assert!(figure.provenance.sources.is_empty());
    assert!(!figure
        .notes
        .iter()
        .any(|n| n.contains("nuisance held at the anchor")));
    assert_eq!(figure.table("vectors").unwrap().rows(), 12);
}

//! The renderer's contract: SVG and PNG from one drawing path, the same bytes every time,
//! provenance and notes on the figure, refusals by name.

use mantra_plot_render::{embedded_figure_id, render_png, render_svg, RenderError, RenderSettings};
use mantra_plot_spec::theme::{resolve, ResolvedTheme};
use mantra_plot_spec::*;
use std::path::Path;

fn theme(name: &str) -> ResolvedTheme {
    resolve(&Theme::built_in(name).unwrap(), &[]).unwrap()
}

fn root() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// A two-dose facet of observations, a 90% ribbon, a median line, estimates with qualified and
/// unqualified whiskers, a censored record and a zero line.
pub fn showcase() -> Figure {
    let mut figure = Figure::new(
        "Concentration by dose",
        Scale::continuous("Time").with_unit(Some("h".into())),
        Scale::continuous("Concentration").with_unit(Some("mg/L".into())),
    );
    figure.analysis = Some("showcase".into());
    let dose = |n: usize, level: u32| {
        Column::category(
            "dose",
            vec!["10 mg".into(), "50 mg".into()],
            vec![Some(level); n],
        )
    };
    for (level, scale) in [(0u32, 1.0), (1u32, 5.0)] {
        let times = [0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0];
        let conc: Vec<f64> = times
            .iter()
            .map(|t: &f64| scale * 8.0 * (libm::exp(-0.15 * t) - libm::exp(-1.2 * t)))
            .collect();
        let n = figure.tables.len();
        figure.tables.push(
            DataTable::new(format!("obs{n}"))
                .with(Column::finite("time", times))
                .with(Column::finite("conc", conc.iter().map(|c| c * 1.1)))
                .with(dose(times.len(), level))
                .with(Column::text(
                    "subject",
                    ColumnRole::Subject,
                    times.iter().map(|_| Some("S1".into())).collect(),
                )),
        );
        figure.tables.push(
            DataTable::new(format!("band{n}"))
                .with(Column::finite("time", times))
                .with(Column::finite("median", conc.iter().copied()))
                .with(Column::finite("lo", conc.iter().map(|c| c * 0.6)))
                .with(Column::finite("hi", conc.iter().map(|c| c * 1.5)))
                .with(dose(times.len(), level)),
        );
    }
    for (i, table) in ["band0", "band2"].iter().enumerate() {
        let mut ribbon = Layer::new(
            format!("ribbon{i}"),
            "90% prediction interval",
            SeriesRole::SimulatedStatistic,
            Geom::Ribbon,
        );
        ribbon.table = Some(table.to_string());
        ribbon.mapping = Mapping {
            x: Some("time".into()),
            ymin: Some("lo".into()),
            ymax: Some("hi".into()),
            ..Mapping::default()
        };
        ribbon.interval = Some(IntervalDefinition {
            level: Some(0.9),
            source: Some("simulation replicates".into()),
            qualification: Qualification::Qualified,
            ..IntervalDefinition::described("5th-95th percentile of 200 replicates")
        });
        figure.layers.push(ribbon);
        let mut median = Layer::new(
            format!("median{i}"),
            "simulated median",
            SeriesRole::SimulatedStatistic,
            Geom::Line,
        );
        median.table = Some(table.to_string());
        median.mapping = Mapping::xy("time", "median");
        figure.layers.push(median);
    }
    for (i, table) in ["obs0", "obs2"].iter().enumerate() {
        let mut observed = Layer::new(
            format!("observed{i}"),
            "observed",
            SeriesRole::Observed,
            Geom::Point,
        );
        observed.table = Some(table.to_string());
        observed.mapping = Mapping::xy("time", "conc");
        figure.layers.push(observed);
    }
    figure.tables.push(
        DataTable::new("blq")
            .with(Column::finite("time", [24.0]))
            .with(Column::finite("limit", [0.05]))
            .with(dose(1, 0)),
    );
    let mut censored = Layer::new(
        "censored",
        "censored (at LLOQ)",
        SeriesRole::Censored,
        Geom::Point,
    );
    censored.table = Some("blq".into());
    censored.mapping = Mapping::xy("time", "limit");
    figure.layers.push(censored);
    figure.push_reference("LLOQ", ReferenceLine::Horizontal { y: 0.05 });
    figure.facet = Some(Facet::Wrap {
        variables: vec![FacetVariable {
            column: "dose".into(),
            label: "dose".into(),
            levels: vec!["10 mg".into(), "50 mg".into()],
        }],
        columns: 2,
        scales: FacetScales::Fixed,
        empty: EmptyPanels::Show,
    });
    figure.panel_notes.push(PanelNote {
        panel: PanelKey(vec![("dose".into(), "10 mg".into())]),
        text: "12 subjects, 1 censored".into(),
    });
    figure.notes.push("2 missing records are not drawn".into());
    figure.provenance = Provenance {
        model_id: Some("one_compartment_oral".into()),
        model_semantic_hash: Some("sha256:3f2a9c0d1e7b44aa".into()),
        run_id: Some("run-20261102T101500".into()),
        objective: Some("fixed-estimate simulation".into()),
        ..Provenance::default()
    };
    figure
}

fn estimates() -> Figure {
    let mut figure = Figure::new(
        "Parameter estimates",
        Scale::continuous("estimate"),
        Scale::Discrete {
            label: "parameter".into(),
            levels: vec!["CL".into(), "V".into(), "Ka".into()],
        },
    );
    let mut qualified = SeriesData::new("reference", SeriesRole::Estimate, Geom::Point);
    qualified.x = Positions::finite([1.0, 10.0, 0.8]);
    qualified.y = Positions::Levels(vec!["CL".into(), "V".into(), "Ka".into()]);
    qualified.interval = Some(SeriesInterval {
        definition: IntervalDefinition {
            level: Some(0.95),
            source: Some("reported covariance".into()),
            qualification: Qualification::Qualified,
            ..IntervalDefinition::described("95% Wald interval")
        },
        xmin: Some(vec![Some(0.8), Some(8.0), Some(0.5)]),
        xmax: Some(vec![Some(1.2), Some(12.0), Some(1.1)]),
        ymin: None,
        ymax: None,
    });
    figure.push_series(qualified);
    let mut ridged = SeriesData::new("candidate", SeriesRole::Estimate, Geom::Point);
    ridged.x = Positions::finite([1.1, 11.0, 0.9]);
    ridged.y = Positions::Levels(vec!["CL".into(), "V".into(), "Ka".into()]);
    ridged.interval = Some(SeriesInterval {
        definition: IntervalDefinition {
            level: Some(0.95),
            source: Some("ridged covariance".into()),
            qualification: Qualification::Unqualified {
                reason: "metric rank deficient; ridge 1e-8".into(),
            },
            ..IntervalDefinition::described("95% Wald interval (ridged)")
        },
        xmin: Some(vec![Some(0.7), None, Some(0.4)]),
        xmax: Some(vec![Some(1.5), None, Some(1.4)]),
        ymin: None,
        ymax: None,
    });
    figure.push_series(ridged);
    figure.x = Scale::continuous("estimate").with_transform(Transform::Log10);
    figure
}

fn dump(name: &str, bytes: &[u8]) {
    if let Ok(dir) = std::env::var("MANTRA_PLOT_DUMP") {
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(Path::new(&dir).join(name), bytes).unwrap();
    }
}

#[test]
fn the_same_figure_theme_and_settings_give_the_same_bytes() {
    let figure = showcase();
    assert!(
        figure.problems(&[]).is_empty(),
        "{:?}",
        figure.problems(&[])
    );
    let settings = RenderSettings {
        status: Some("draft".into()),
        figure_id: Some("fig-3f2a9c".into()),
        watermark: Some("DRAFT".into()),
        ..RenderSettings::default()
    };
    for name in Theme::BUILT_IN {
        let theme = theme(name);
        let (png, rendered) = render_png(&figure, &theme, &settings).unwrap();
        let (again, rendered_again) = render_png(&figure, &theme, &settings).unwrap();
        assert_eq!(rendered.svg, rendered_again.svg);
        assert_eq!(png, again);
        dump(&format!("showcase-{name}.svg"), rendered.svg.as_bytes());
        dump(&format!("showcase-{name}.png"), &png);
        assert_eq!(rendered.figure_digest, figure.digest());
        assert_eq!(rendered.theme_digest, theme.digest);
    }
    let (_, estimates_rendered) =
        render_png(&estimates(), &theme("light"), &RenderSettings::default())
            .map(|(png, r)| {
                dump("estimates-light.png", &png);
                (png, r)
            })
            .unwrap();
    dump("estimates-light.svg", estimates_rendered.svg.as_bytes());
}

#[test]
fn the_svg_carries_its_title_description_provenance_footer_and_notes() {
    let figure = showcase();
    let settings = RenderSettings {
        status: Some("draft".into()),
        figure_id: Some("fig-3f2a9c".into()),
        ..RenderSettings::default()
    };
    let svg = render_svg(&figure, &theme("light"), &settings).unwrap().svg;
    assert!(svg.contains("<title id=\"figure-title\">Concentration by dose</title>"));
    assert!(svg.contains("<metadata id=\"mantra-provenance\"><![CDATA["));
    assert!(svg.contains(&figure.digest()));
    // The footer: title, model with a short hash, run, objective, status, figure id.
    assert!(
        svg.contains(
            "Concentration by dose [showcase] · model one_compartment_oral 3f2a9c0d1e7b · run \
         run-20261102T101500 · fixed-estimate simulation · draft · figure fig-3f2a9c"
        ),
        "{svg}"
    );
    // Each interval's definition and qualification is printed.
    assert!(
        svg.contains("90% prediction interval: 5th-95th percentile of 200 replicates (qualified)")
    );
    assert!(svg.contains("2 missing records are not drawn"));
    // A panel's own count is in its strip.
    assert!(svg.contains("12 subjects, 1 censored"));
    // Every mark keeps its row for exact-value access.
    assert!(svg.contains("data-table=\"obs0\""));
    assert!(svg.contains("data-row=\"6\""));
}

#[test]
fn an_unqualified_interval_is_labelled_unqualified_and_never_as_qualified() {
    let svg = render_svg(&estimates(), &theme("light"), &RenderSettings::default())
        .unwrap()
        .svg;
    assert!(svg.contains(
        "candidate: 95% Wald interval (ridged) (unqualified: metric rank deficient; ridge 1e-8)"
    ));
    assert!(svg.contains("reference: 95% Wald interval (qualified)"));
    // On the marks too: the unqualified whiskers are dashed, the qualified ones solid.
    let layer = |id: &str| {
        let start = svg.find(&format!("id=\"layer-{id}-all\"")).unwrap();
        svg[start..start + svg[start..].find("</g>").unwrap()].to_string()
    };
    assert!(layer("l1").contains("stroke-dasharray"));
    assert!(!layer("l0").contains("stroke-dasharray"));
}

#[test]
fn hiding_the_footer_keeps_the_provenance_metadata() {
    let figure = showcase();
    let mut hidden = Theme::light();
    hidden.footer.visible = false;
    let resolved = resolve(&hidden, &[]).unwrap();
    let svg = render_svg(&figure, &resolved, &RenderSettings::default())
        .unwrap()
        .svg;
    assert!(!svg.contains("id=\"footer\""));
    assert!(svg.contains("\"model_semantic_hash\":\"sha256:3f2a9c0d1e7b44aa\""));
    assert!(svg.contains("\"footer\":\"Concentration by dose [showcase]"));
}

#[test]
fn the_title_and_the_axis_titles_can_be_left_off_the_canvas() {
    let figure = estimates();
    let render = |patch: &str| {
        let resolved = resolve(
            &mantra_plot_spec::theme::Theme::light(),
            &[serde_json::from_str(patch).unwrap()],
        )
        .unwrap();
        render_svg(&figure, &resolved, &RenderSettings::default())
            .unwrap()
            .svg
    };
    // The title is drawn once and named in the metadata; left out, only the metadata names it.
    let count = |svg: &str, text: &str| svg.matches(text).count();
    let full = render("{}");
    let titled = count(&full, &figure.title);
    assert!(titled >= 2, "{titled}");
    let untitled = render(r#"{"titles": {"figure": false}}"#);
    assert_eq!(count(&untitled, &figure.title), titled - 1);
    assert_eq!(count(&untitled, ">estimate<"), count(&full, ">estimate<"));
    assert_eq!(count(&full, ">estimate<"), 1);
    let bare = render(r#"{"titles": {"figure": false, "axes": false}}"#);
    assert_eq!(count(&bare, ">estimate<"), 0);
    assert_eq!(count(&bare, ">parameter<"), 0);
    assert!(count(&bare, &figure.title) >= 1);
    // A theme that says nothing of titles is written without them, so its digest does not move.
    let light = serde_json::to_value(mantra_plot_spec::theme::Theme::light()).unwrap();
    assert!(light.get("titles").is_none());
}

#[test]
fn the_notes_can_be_counted_or_hidden_and_stay_in_the_metadata() {
    let figure = estimates();
    let render = |patch: &str| {
        let resolved = resolve(
            &mantra_plot_spec::theme::Theme::light(),
            &[serde_json::from_str(patch).unwrap()],
        )
        .unwrap();
        render_svg(&figure, &resolved, &RenderSettings::default())
            .unwrap()
            .svg
    };
    let printed = |svg: &str| {
        svg.find("id=\"notes\"")
            .map(|start| svg[start..start + svg[start..].find("</g>").unwrap()].to_string())
    };
    let note =
        "candidate: 95% Wald interval (ridged) (unqualified: metric rank deficient; ridge 1e-8)";
    let full = render("{}");
    assert!(printed(&full).unwrap().contains(note));
    let counted = render(r#"{"notes": "count"}"#);
    let line = printed(&counted).unwrap();
    assert!(
        line.contains("2 notes in the figure&#39;s metadata"),
        "{line}"
    );
    assert!(!line.contains("Wald"));
    let hidden = render(r#"{"notes": "hidden"}"#);
    assert!(printed(&hidden).is_none());
    // Every note is still in the metadata, and the unqualified whiskers are still dashed.
    let metadata = &hidden[hidden.find("mantra-provenance").unwrap()..];
    assert!(metadata.contains("\"notes\":[") && metadata.contains(note));
    let start = hidden.find("id=\"layer-l1-all\"").unwrap();
    assert!(
        hidden[start..start + hidden[start..].find("</g>").unwrap()].contains("stroke-dasharray")
    );
}

#[test]
fn a_footer_alias_replaces_an_id_on_the_caption_only() {
    let figure = showcase();
    let mut settings = RenderSettings::default();
    settings
        .aliases
        .insert("run-20261102T101500".into(), "run A".into());
    let svg = render_svg(&figure, &theme("light"), &settings).unwrap().svg;
    assert!(svg.contains("· run run A ·"));
    // The restricted metadata keeps the exact id.
    assert!(svg.contains("\"run_id\":\"run-20261102T101500\""));
}

#[test]
fn values_a_log_scale_cannot_place_are_counted_on_the_figure() {
    let mut figure = Figure::new(
        "residual magnitude",
        Scale::continuous("t"),
        Scale::continuous("y").with_transform(Transform::Log10),
    );
    figure.push_series(
        SeriesData::new("observed", SeriesRole::Observed, Geom::Point).points(&[
            (1.0, 2.0),
            (2.0, 0.0),
            (3.0, -1.0),
        ]),
    );
    let rendered = render_svg(&figure, &theme("light"), &RenderSettings::default()).unwrap();
    assert_eq!(
        rendered.rendered_notes,
        ["observed: 2 values not on the log10 y scale"]
    );
    assert!(rendered
        .svg
        .contains("observed: 2 values not on the log10 y scale"));
}

#[test]
fn an_invalid_figure_or_a_size_too_small_is_refused_by_name() {
    let mut figure = showcase();
    figure.layers[0].table = Some("nowhere".into());
    let error = render_svg(&figure, &theme("light"), &RenderSettings::default()).unwrap_err();
    assert_eq!(
        error,
        RenderError::Invalid(vec!["layers[0]: no table `nowhere`".into()])
    );
    let small = RenderSettings {
        width: 120.0,
        height: 90.0,
        ..RenderSettings::default()
    };
    let error = render_svg(&showcase(), &theme("light"), &small).unwrap_err();
    assert!(matches!(error, RenderError::TooSmall(_)), "{error}");
    assert!(error.to_string().contains("2 panels"));
}

#[test]
fn a_project_figure_id_is_carried_by_both_formats_and_printed_short() {
    let id = format!("fig:{}", "3f2a9c41d07e".repeat(5) + "abcd");
    let settings = RenderSettings {
        figure_id: Some(id.clone()),
        ..RenderSettings::default()
    };
    let (png, rendered) = render_png(&showcase(), &theme("light"), &settings).unwrap();
    assert_eq!(embedded_figure_id(&png).as_deref(), Some(id.as_str()));
    assert_eq!(
        embedded_figure_id(rendered.svg.as_bytes()).as_deref(),
        Some(id.as_str())
    );
    // The caption prints `fig:` and twelve hex characters; the metadata keeps the whole id.
    assert!(rendered.svg.contains("figure fig:3f2a9c41d07e"));
    assert!(!rendered.svg.contains(&format!("figure {id}")));
    // A figure drawn outside a project carries no text chunk: its PNG is what it always was.
    let (plain, _) = render_png(&showcase(), &theme("light"), &RenderSettings::default()).unwrap();
    assert_eq!(embedded_figure_id(&plain), None);
    assert!(mantra_plot_render::raster::text_chunks(&plain)
        .unwrap()
        .is_empty());
}

#[test]
fn a_lifecycle_state_draws_its_theme_mark_unless_a_watermark_is_given() {
    let svg_of =
        |status: Option<&str>, watermark: Option<&str>, patch: Option<serde_json::Value>| {
            let mut resolved = theme("light");
            if let Some(patch) = patch {
                resolved = resolve(&Theme::light(), &[patch]).unwrap();
            }
            let settings = RenderSettings {
                status: status.map(str::to_string),
                watermark: watermark.map(str::to_string),
                ..RenderSettings::default()
            };
            render_svg(&showcase(), &resolved, &settings).unwrap().svg
        };
    assert!(svg_of(Some("draft"), None, None).contains("watermark: DRAFT"));
    assert!(svg_of(Some("reviewed"), None, None).contains("watermark: REVIEWED"));
    assert!(!svg_of(Some("final"), None, None).contains("id=\"watermark\""));
    assert!(!svg_of(None, None, None).contains("id=\"watermark\""));
    assert!(svg_of(Some("final"), Some("CONFIDENTIAL"), None).contains("watermark: CONFIDENTIAL"));
    // A patch names only the states it changes; an empty text draws no mark.
    let patch = serde_json::json!({"watermark": {"lifecycle": {"draft": "", "final": "FINAL"}}});
    assert!(!svg_of(Some("draft"), None, Some(patch.clone())).contains("id=\"watermark\""));
    assert!(svg_of(Some("reviewed"), None, Some(patch.clone())).contains("watermark: REVIEWED"));
    assert!(svg_of(Some("final"), None, Some(patch)).contains("watermark: FINAL"));
    // The default marks are not written into a theme, so a built-in theme's digest is unchanged.
    let json = serde_json::to_string(&Theme::light()).unwrap();
    assert!(!json.contains("lifecycle"));
}

#[test]
fn display_labels_write_ids_on_the_drawing_and_keep_them_exact_in_the_metadata() {
    let mut figure = estimates();
    let ids = [
        "omega_variance[ETA_CL]",
        "omega_covariance[ETA_V,ETA_CL]",
        "SIGMA_ADD",
    ];
    figure.y = Scale::Discrete {
        label: "parameter".into(),
        levels: ids.iter().map(|s| s.to_string()).collect(),
    };
    for table in &mut figure.tables {
        for column in &mut table.columns {
            if let ColumnValues::Category { levels, .. } = &mut column.values {
                *levels = ids.iter().map(|s| s.to_string()).collect();
            }
        }
    }
    assert!(
        figure.problems(&[]).is_empty(),
        "{:?}",
        figure.problems(&[])
    );
    let plain = render_svg(&figure, &theme("light"), &RenderSettings::default()).unwrap();
    let mut labelled = Theme::light();
    labelled.labels = DisplayLabels::greek(false);
    let labelled = resolve(&labelled, &[]).unwrap();
    // The built-in themes are unchanged by the setting's existence; a theme that sets it differs.
    assert_ne!(labelled.digest, theme("light").digest);
    let shown = render_svg(&figure, &labelled, &RenderSettings::default()).unwrap();
    for (exact, symbol) in [
        ("omega_variance[ETA_CL]", "ω²(CL)"),
        ("omega_covariance[ETA_V,ETA_CL]", "ω(V, CL)"),
        ("SIGMA_ADD", "σ_add"),
    ] {
        assert!(plain.svg.contains(&format!(">{exact}<")), "{exact}");
        assert!(shown.svg.contains(&format!(">{symbol}<")), "{symbol}");
        assert!(!shown.svg.contains(&format!(">{exact}<")), "{exact}");
        assert!(shown
            .display_labels
            .iter()
            .any(|a| a.exact == exact && a.shown == symbol));
    }
    // The figure drawn is the exact one: its digest and its metadata name the ids.
    assert_eq!(shown.figure_digest, plain.figure_digest);
    let start = shown.svg.find("<![CDATA[").unwrap() + 9;
    let end = shown.svg.find("]]></metadata>").unwrap();
    let metadata: serde_json::Value = serde_json::from_str(&shown.svg[start..end]).unwrap();
    assert_eq!(metadata["figure_digest"], plain.figure_digest.as_str());
    assert_eq!(metadata["display_labels"].as_array().unwrap().len(), 3);
    assert!(plain.display_labels.is_empty());
    // The ASCII form, and a theme whose rules cannot be compiled, refused by name.
    let mut ascii = Theme::light();
    ascii.labels = DisplayLabels::greek(true);
    let ascii = render_svg(
        &figure,
        &resolve(&ascii, &[]).unwrap(),
        &RenderSettings::default(),
    )
    .unwrap();
    assert!(ascii.svg.contains(">omega^2(CL)<"));
    let mut runic = Theme::light();
    runic.labels.rule_sets = vec!["runic".into()];
    let error = resolve(&runic, &[]).unwrap_err().join("; ");
    assert!(error.contains("`runic`"), "{error}");
}

#[test]
fn the_png_has_the_requested_pixels_and_dpi() {
    let settings = RenderSettings {
        width: 600.0,
        height: 400.0,
        dpi: 144.0,
        ..RenderSettings::default()
    };
    let (png, _) = render_png(&showcase(), &theme("light"), &settings).unwrap();
    let decoder = png::Decoder::new(std::io::Cursor::new(&png));
    let reader = decoder.read_info().unwrap();
    let info = reader.info();
    assert_eq!((info.width, info.height), (900, 600));
    let dims = info.pixel_dims.unwrap();
    assert_eq!(dims.xppu, (144.0f64 / 0.0254).round() as u32);
}

#[test]
fn the_fill_key_is_drawn_wherever_the_legend_is() {
    // A discrete fill (stacked bars) and a continuous one (correlation tiles), from the catalog.
    for (fixture, says) in [
        ("stacked", [">category<", ">non-responder<"]),
        ("tiles", [">correlation<", ">-1<"]),
    ] {
        let path = format!("validation/plotting/catalog/{fixture}.figure.json");
        let figure = read_figure(&std::fs::read(root().join(path)).unwrap(), &[]).unwrap();
        let legend = |position: &str| {
            let resolved = resolve(
                &mantra_plot_spec::theme::Theme::light(),
                &[serde_json::json!({ "legend": position })],
            )
            .unwrap();
            let svg = render_svg(&figure, &resolved, &RenderSettings::default())
                .unwrap()
                .svg;
            svg.find("id=\"legend\"")
                .map(|start| svg[start..start + svg[start..].find("</g>").unwrap()].to_string())
        };
        for position in ["right", "bottom"] {
            let key = legend(position).unwrap_or_default();
            for text in says {
                assert!(
                    key.contains(text),
                    "{fixture} {position}: no {text} in {key}"
                );
            }
        }
        assert!(legend("hidden").is_none(), "{fixture}");
    }
}

#[test]
fn the_committed_timeline_fixture_renders() {
    let bytes =
        std::fs::read(root().join("validation/project/fixtures/plot_spec_event_timeline.json"))
            .unwrap();
    let figure = read_figure(&bytes, &[]).unwrap();
    let (png, rendered) = render_png(&figure, &theme("light"), &RenderSettings::default()).unwrap();
    dump("timeline-light.png", &png);
    dump("timeline-light.svg", rendered.svg.as_bytes());
    assert!(rendered.svg.contains(">dose<"));
}

#[test]
fn the_specification_and_the_renderer_depend_on_no_model_engine_or_builder_crate() {
    // Issue #87: the spec depends on neither a model implementation nor a renderer, and a
    // renderer depends on the spec only.
    for package in ["mantra-plot-spec", "mantra-plot-render"] {
        let output = std::process::Command::new(env!("CARGO"))
            .args(["tree", "-p", package, "-e", "normal", "--prefix", "none"])
            .current_dir(env!("CARGO_MANIFEST_DIR"))
            .output()
            .expect("cargo tree");
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let tree = String::from_utf8_lossy(&output.stdout);
        for forbidden in [
            "mantra-model ",
            "mantra-engine ",
            "mantra-data ",
            "mantra-fit ",
            "mantra-plot ",
            "mantra-types ",
        ] {
            assert!(
                !tree.lines().any(|line| line.starts_with(forbidden)),
                "{forbidden}is in {package}'s dependency closure"
            );
        }
        if package == "mantra-plot-spec" {
            assert!(!tree
                .lines()
                .any(|l| l.starts_with("mantra-plot-render ") || l.starts_with("resvg ")));
        }
    }
}

#[test]
fn a_size_or_dpi_that_is_not_positive_is_refused_and_every_error_says_what_it_is() {
    for (width, height) in [(0.0, 400.0), (600.0, f64::NAN)] {
        let settings = RenderSettings {
            width,
            height,
            ..RenderSettings::default()
        };
        let error = render_svg(&showcase(), &theme("light"), &settings).unwrap_err();
        assert!(matches!(error, RenderError::Settings(_)));
        assert!(error.to_string().contains("is not positive"), "{error}");
    }
    let svg = render_svg(&showcase(), &theme("light"), &RenderSettings::default())
        .unwrap()
        .svg;
    let png = mantra_plot_render::raster::rasterize(&svg, 96.0).unwrap();
    assert_eq!(&png[1..4], b"PNG");
    let error = mantra_plot_render::raster::rasterize(&svg, 0.0).unwrap_err();
    assert_eq!(error.to_string(), "render settings: dpi 0 is not positive");
    let error = mantra_plot_render::raster::rasterize(&svg, 1e9).unwrap_err();
    assert!(
        error.to_string().contains("pixel image is not drawn"),
        "{error}"
    );
    for (error, text) in [
        (
            RenderError::Invalid(vec!["a".into(), "b".into()]),
            "the figure is invalid: a; b",
        ),
        (RenderError::Raster("no".into()), "rasterizing: no"),
        (
            RenderError::Extension("cap".into(), "no".into()),
            "the extension `cap`: no",
        ),
    ] {
        assert_eq!(error.to_string(), text);
    }
}

//! Documents that are figures (issue #516): what they say, what they refuse and where.

use std::collections::BTreeMap;

use mantra_model_text::{
    analyze, analyze_plot, format, BoundInput, CellKind, Cells, CheckReport, CheckStatus,
    PlotAnalysis, PlotHost, ReportRows, ReportTable, Severity, REPORTS,
};
use mantra_plot_spec::{
    ColumnValues, Facet, Figure, Geom, Provenance, Qualification, Scale, SeriesRole, SourceRef,
};

/// Files by name, and a fit under `run` where it is given.
#[derive(Default)]
struct Files {
    files: BTreeMap<&'static str, &'static str>,
    fit: Option<Vec<Option<f64>>>,
}

impl PlotHost for Files {
    fn file(&self, path: &str) -> Result<Vec<u8>, String> {
        let found = self.files.get(path);
        found
            .map(|text| text.as_bytes().to_vec())
            .ok_or_else(|| format!("there is no file {path}"))
    }

    fn input(&self, input: &str) -> Option<Result<BoundInput, String>> {
        (input == "run" && self.fit.is_some()).then(|| {
            Ok(BoundInput {
                provenance: Provenance {
                    run_id: Some("run-1".into()),
                    ..Provenance::default()
                },
                notes: vec!["The fit did not converge.".into()],
            })
        })
    }

    fn rows(&self, _: &str, table: &ReportTable) -> Result<ReportRows, String> {
        let values = self.fit.clone().expect("the fit is given");
        let names = ["CL", "V", "KA"].iter().take(values.len());
        let names = names.map(|n| Some(n.to_string())).collect::<Vec<_>>();
        let columns = table.columns.iter().map(|(name, kind)| {
            let cells = match kind {
                CellKind::Number => Cells::Number(values.clone()),
                CellKind::Text => Cells::Text(names.clone()),
            };
            (name.to_string(), cells)
        });
        Ok(ReportRows {
            columns: columns.collect(),
            source: SourceRef {
                kind: "run_bundle:population_diagnostics".into(),
                id: Some("run-1".into()),
                digest: None,
            },
            notes: Vec::new(),
        })
    }
}

fn read(text: &str) -> PlotAnalysis {
    analyze_plot(text, 1, &Files::default())
}

fn built(text: &str) -> Figure {
    let analysis = read(text);
    match analysis.figure {
        Some(figure) => figure,
        None => panic!("{:#?}", analysis.diagnostics),
    }
}

/// Each finding as its code, the text it points at and its message.
fn findings(text: &str, host: &Files) -> Vec<(String, String, String)> {
    let analysis = analyze_plot(text, 1, host);
    let found = analysis.diagnostics.iter();
    found
        .map(|d| {
            let at = text[d.range.start..d.range.end].to_string();
            (d.code.clone(), at, d.message.clone())
        })
        .collect()
}

/// The one error of a document.
fn refusal(text: &str) -> (String, String, String) {
    let mut found = findings(text, &Files::default());
    assert_eq!(found.len(), 1, "{found:#?}");
    found.remove(0)
}

fn numbers(figure: &Figure, table: usize, column: &str) -> Vec<Option<f64>> {
    match &figure.tables[table]
        .column(column)
        .expect("a column")
        .values
    {
        ColumnValues::Number { data } => data.clone(),
        other => panic!("{other:?}"),
    }
}

const SCATTER: &str = r#"Plot "Measured concentrations in P01"
    X axis = continuous(label = "Time after dose", unit = "h")
    Y axis = continuous(label = "Concentration", unit = "mg/L")

Table visits
    Column hour = number(0.5, 1, 2)
    Column P01  = number(1.959672, 2.722970, 2.946301)

Layer individual from visits
    Geometry = point
    X = hour
    Y = P01
    Role = observed
    Name = "P01"
"#;

const COHORT: &str = r#"# The cohort's figure.
Plot "P01 and the cohort"
    Analysis = "Oral study"
    X axis = continuous(label = "Time after dose", unit = "h")
    Y axis = continuous(label = "Concentration", unit = "mg/L")

Table visits
    CSV = "profile.csv"
    Column hour   = number
    Column p10    = number
    Column median = number
    Column p90    = number

Layer range from visits
    Geometry = ribbon
    X = hour
    Ymin = p10
    Ymax = p90
    Role = distribution
    Name = "10th to 90th percentile"
    Opacity = 0.23
    Interval = "Central 80% of observed concentrations by visit"
    Source = "Empirical percentiles"
    Level = 0.8
    Scale = natural
    Qualification = not stated

Layer center from visits
    Geometry = line
    X = hour
    Y = median
    Role = observed statistic
    Name = "Visit median"
"#;

fn with_csv(csv: &'static str) -> Files {
    Files {
        files: BTreeMap::from([("profile.csv", csv)]),
        fit: None,
    }
}

const CSV: &str = "p90,hour,p10,other,median\n2.4,0.5,1.1,x,1.7\n3.1,1,1.6,,2.2\n";

#[test]
fn a_scatter_plot_is_read_as_it_is_written() {
    let figure = built(SCATTER);
    assert_eq!(figure.title, "Measured concentrations in P01");
    assert_eq!(numbers(&figure, 0, "P01")[1], Some(2.72297));
    let layer = &figure.layers[0];
    assert_eq!(
        (layer.id.as_str(), layer.name.as_str()),
        ("individual", "P01")
    );
    assert_eq!(layer.table.as_deref(), Some("visits"));
    assert_eq!(layer.mapping.x.as_deref(), Some("hour"));
    assert_eq!(layer.role, SeriesRole::Observed);
    // The legend's words are no column.
    let renamed = built(&SCATTER.replace("Name = \"P01\"", "Name = \"Participant 1\""));
    assert_eq!(renamed.layers[0].mapping, layer.mapping);
    assert_eq!(renamed.tables, figure.tables);
}

#[test]
fn a_csv_file_gives_its_columns_by_header_and_its_digest() {
    let analysis = analyze_plot(COHORT, 7, &with_csv(CSV));
    assert_eq!((analysis.version, analysis.files.len()), (7, 1));
    let figure = analysis.figure.expect("a figure");
    let names: Vec<&str> = figure.tables[0]
        .columns
        .iter()
        .map(|c| c.name.as_str())
        .collect();
    assert_eq!(names, ["hour", "p10", "median", "p90"]);
    assert_eq!(numbers(&figure, 0, "p90"), [Some(2.4), Some(3.1)]);
    let interval = figure.layers[0].interval.as_ref().expect("an interval");
    assert_eq!(interval.level, Some(0.8));
    assert_eq!(interval.scale.as_deref(), Some("natural"));
    assert_eq!(interval.qualification, Qualification::NotStated);
    let ids: Vec<&str> = figure.layers.iter().map(|l| l.id.as_str()).collect();
    assert_eq!(ids, ["range", "center"]);
    let source = &figure.provenance.sources[0];
    assert_eq!(
        source.digest,
        Some(mantra_plot_spec::bytes_digest(CSV.as_bytes()))
    );
    // The level is a statement about the band, and moves nothing.
    let wider = COHORT.replace("Level = 0.8", "Level = 0.9");
    let wider = analyze_plot(&wider, 1, &with_csv(CSV))
        .figure
        .expect("a figure");
    assert_eq!(wider.tables, figure.tables);
}

#[test]
fn a_bad_cell_is_named_by_line_and_column_and_never_becomes_a_number() {
    let found = findings(COHORT, &with_csv("hour,p10,median,p90\n1,NA,2,3\n2,1,,3\n"));
    assert_eq!(found.len(), 2, "{found:#?}");
    assert!(
        found[0]
            .2
            .contains("line 2, column `p10`: \"NA\" is no number"),
        "{found:?}"
    );
    assert!(
        found[1].2.contains("line 3, column `median`: \"\""),
        "{found:?}"
    );
    let said = COHORT.replace(
        "    Column hour",
        "    Missing = \"NA\", \"\"\n    Column hour",
    );
    let host = with_csv("hour,p10,median,p90\n1,NA,2,3\n2,1,,3\n");
    let figure = analyze_plot(&said, 1, &host).figure.expect("a figure");
    assert_eq!(numbers(&figure, 0, "p10"), [None, Some(1.0)]);

    for (csv, code, says) in [
        (
            "hour,P10,median,p90\n1,1,2,3\n",
            "csv",
            "has no column `p10`; its header is hour, P10",
        ),
        (
            "hour,p10,p10,median,p90\n1,1,1,2,3\n",
            "csv",
            "has 2 columns `p10`",
        ),
        ("hour,p10,median,p90\n1,1,2\n", "csv", "profile.csv"),
        (
            "hour,p10,median,p90\n1,1,2,inf\n",
            "csv",
            "\"inf\" is no number",
        ),
    ] {
        let found = findings(COHORT, &with_csv(csv));
        assert_eq!(found.len(), 1, "{csv}: {found:#?}");
        assert_eq!(found[0].0, code);
        assert!(found[0].2.contains(says), "{found:?}");
    }
    let absent = findings(COHORT, &Files::default());
    assert_eq!(absent[0].1, "\"profile.csv\"");
    assert_eq!(absent.len(), 1, "{absent:#?}");
}

#[test]
fn a_missing_upper_limit_is_said_at_the_layer() {
    let text = COHORT.replace("    Ymax = p90\n", "");
    let found = findings(&text, &with_csv(CSV));
    assert_eq!(found.len(), 1, "{found:#?}");
    assert_eq!(found[0].1, "Layer range from visits");
    assert_eq!(
        found[0].2,
        "a ribbon needs X, Ymin and Ymax; Ymax is missing. The number columns of `visits`: hour, \
         p10, median, p90"
    );
}

#[test]
fn a_ribbon_says_what_its_interval_is() {
    let start = COHORT.find("    Interval").unwrap();
    let end = COHORT.find("\nLayer center").unwrap();
    let found = findings(
        &format!("{}{}", &COHORT[..start], &COHORT[end..]),
        &with_csv(CSV),
    );
    assert_eq!(found.len(), 1, "{found:#?}");
    assert_eq!(
        (found[0].0.as_str(), found[0].1.as_str()),
        ("plot", "Layer range from visits")
    );
    let silent = COHORT.replace("    Qualification = not stated\n", "");
    let found = findings(&silent, &with_csv(CSV));
    assert_eq!(found.len(), 1, "{found:#?}");
    assert!(found[0].2.contains("`Qualification = qualified`"));
    let why = COHORT.replace("not stated", "unqualified(\"12 draws failed\")");
    let figure = analyze_plot(&why, 1, &with_csv(CSV))
        .figure
        .expect("a figure");
    assert_eq!(
        figure.layers[0].interval.as_ref().unwrap().qualification,
        Qualification::Unqualified {
            reason: "12 draws failed".into()
        }
    );
}

#[test]
fn what_is_wrong_is_said_once_and_where_it_stands() {
    for (from, to, code, at, says) in [
        (
            "Y = P01",
            "Y = P02",
            "undeclared_name",
            "P02",
            "it has hour, P01",
        ),
        (
            "from visits",
            "from visit",
            "undeclared_name",
            "visit",
            "the document has visits",
        ),
        (
            "Geometry = point",
            "Geometry = pie",
            "unreadable",
            "pie",
            "pie",
        ),
        (
            "Role = observed",
            "Role = observd",
            "unreadable",
            "observd",
            "observd",
        ),
        (
            "(0.5, 1, 2)",
            "(0.5, 1)",
            "column",
            "Column P01  = number(1.959672, 2.722970, 2.946301)",
            "`hour` has 2",
        ),
        (
            "(0.5, 1, 2)",
            "(0.5, one, 2)",
            "not_a_number",
            "one",
            "`one` is no number",
        ),
        (
            "(0.5, 1, 2)",
            "",
            "column",
            "Column hour = number",
            "has no values",
        ),
        (
            "    Name = \"P01\"\n",
            "",
            "missing_field",
            "Layer individual from visits",
            "Name",
        ),
        (
            "    Role = observed\n",
            "",
            "missing_field",
            "Layer individual from visits",
            "Role",
        ),
        (
            "Y = P01",
            "Y = P01\n    Colour = P01",
            "unknown_field",
            "Colour",
            "no row `Colour`",
        ),
        (
            "Y = P01",
            "Y = P01\n    Y = hour",
            "duplicate_field",
            "Y",
            "given twice",
        ),
        ("Table visits", "Table", "incomplete_heading", "Table", ""),
        (
            "continuous(label = \"Concentration\"",
            "continous(label = \"Concentration\"",
            "unreadable",
            "continous(label = \"Concentration\"",
            "",
        ),
        (
            "label = \"Concentration\"",
            "labl = \"Concentration\"",
            "unreadable",
            "labl = \"Concentration\"",
            "label",
        ),
        (
            "Name = \"P01\"",
            "Name = \"P01\"\n    Opacity = 2",
            "plot",
            "2",
            "[0, 1]",
        ),
        (
            "Y = P01",
            "Y = P01\n    Group = hour\n    Level = 0.9",
            "missing_field",
            "Level",
            "`Interval",
        ),
        (
            "Layer individual from visits",
            "Layer individual",
            "missing_field",
            "Layer individual",
            "from TABLE",
        ),
        (
            "    X axis = continuous(label = \"Time after dose\", unit = \"h\")\n",
            "",
            "missing_field",
            "Plot \"Measured concentrations in P01\"",
            "X axis",
        ),
    ] {
        assert!(SCATTER.contains(from), "{from}");
        let (found, place, message) = refusal(&SCATTER.replacen(from, to, 1));
        assert_eq!(
            (found.as_str(), place.as_str()),
            (code, at),
            "{to}: {message}"
        );
        assert!(message.contains(says), "{to}: {message}");
    }
}

#[test]
fn a_text_column_where_numbers_are_needed_points_at_the_mapping() {
    let text = SCATTER.replace(
        "number(1.959672, 2.722970, 2.946301)",
        "text(\"a\", \"b\", \"c\")",
    );
    let (code, at, _) = refusal(&text);
    assert_eq!((code.as_str(), at.as_str()), ("plot", "P01"));
}

#[test]
fn names_are_declared_once() {
    let twice = format!("{SCATTER}\n{}", &SCATTER[SCATTER.find("Layer").unwrap()..]);
    let analysis = read(&twice);
    assert_eq!(analysis.diagnostics.len(), 1);
    assert_eq!(analysis.diagnostics[0].code, "duplicate_declaration");
    assert_eq!(analysis.diagnostics[0].related.len(), 1);
    let (code, _, _) = refusal(&format!("{SCATTER}\nPlot \"Again\"\n"));
    assert_eq!(code, "duplicate_section");
    // A model's section is no section of a figure, and a figure's words name things in a model.
    let (code, at, _) = refusal(&format!("{SCATTER}\nFixed effects\n"));
    assert_eq!((code.as_str(), at.as_str()), ("not_a_row", "Fixed effects"));
}

const PATHS: &str = r#"Plot "Two profiles"
    X axis = continuous(label = "Time after dose", unit = "h")
    Y axis = continuous(label = "Concentration", unit = "mg/L")

Table profiles
    Column "Subject ID" = text("A", "B", "A", "B")
    Column hour         = number(1, 1, 2, 2)
    Column DV           = number(2.7, 2.5, 2.9, missing), unit = "mg/L", role = observation

Layer paths from profiles
    Geometry = line
    X = hour
    Y = DV
    Group = "Subject ID"
    Role = observed
    Name = "Individual profiles"
"#;

#[test]
fn groups_and_panels_are_apart() {
    let text = PATHS.replace(", role = observation", "");
    let figure = built(&text);
    assert_eq!(
        figure.layers[0].mapping.group.as_deref(),
        Some("Subject ID")
    );
    assert_eq!(figure.facet, None);
    assert_eq!(numbers(&figure, 0, "DV")[3], None);
    assert_eq!(
        figure.tables[0].column("DV").unwrap().unit.as_deref(),
        Some("mg/L")
    );

    let wrap = |levels: &str| {
        format!(
            "{text}\nFacet wrap\n    Column = \"Subject ID\"\n    Label = \"Subject\"\n    Levels = {levels}\n    Columns = 2\n    Scales = fixed\n"
        )
    };
    let listed = built(&wrap("\"A\", \"B\"")).facet.expect("a facet");
    let Facet::Wrap {
        variables, columns, ..
    } = &listed
    else {
        panic!("{listed:?}")
    };
    assert_eq!((variables[0].levels.len(), *columns), (2, 2));
    assert_eq!(built(&wrap("from table")).facet, Some(listed));

    let grid = format!(
        "{text}\nFacet grid\n    Columns = \"Subject ID\"\n    Columns label = \"Subject\"\n    Columns levels = from table\n    Scales = free y\n"
    );
    let Some(Facet::Grid {
        rows: None,
        cols: Some(cols),
        scales,
        ..
    }) = built(&grid).facet
    else {
        panic!("a grid")
    };
    assert_eq!(cols.levels, ["A", "B"]);
    assert_eq!(scales, mantra_plot_spec::FacetScales::FreeY);

    let (code, at, _) = refusal(&wrap("\"A\", \"B\"").replace("    Columns = 2\n", ""));
    assert_eq!(
        (code.as_str(), at.as_str()),
        ("missing_field", "Facet wrap")
    );
    let (code, _, message) =
        refusal(&wrap("\"A\", \"B\"").replace("    Label = \"Subject\"\n", ""));
    assert_eq!(code, "missing_field");
    assert!(message.contains("`Label = ...`"), "{message}");
}

#[test]
fn a_category_keeps_its_order_and_refuses_what_is_outside_it() {
    let text = PATHS.replace(", role = observation", "").replace(
        "text(\"A\", \"B\", \"A\", \"B\")",
        "category(levels = [\"B\", \"A\"], values = [\"A\", \"B\", \"A\", missing])",
    );
    let figure = built(&text);
    assert_eq!(
        figure.tables[0].columns[0].values,
        ColumnValues::Category {
            levels: vec!["B".into(), "A".into()],
            codes: vec![Some(1), Some(0), Some(1), None],
        }
    );
    let (code, _, message) = refusal(&text.replace("levels = [\"B\", \"A\"]", "levels = [\"B\"]"));
    assert_eq!(code, "column");
    assert!(
        message.contains("`A` is not one of the levels"),
        "{message}"
    );
}

const SHRINKAGE: &str = r#"Plot "Shrinkage by random effect"
    Input run = fit bundle
    X axis = discrete(label = "Random effect", levels = from table)
    Y axis = continuous(label = "SD shrinkage", unit = "%")

Table effects
    Rows = diagnostics(run).eta_shrinkage
    Column name = text
    Column sd_shrinkage_percent = number

Layer estimates from effects
    Geometry = point
    X = name
    Y = sd_shrinkage_percent
    Role = estimate
    Name = "SD shrinkage"
"#;

#[test]
fn a_figure_that_reads_a_fit_is_checked_without_one_and_filled_with_one() {
    let analysis = read(SHRINKAGE);
    assert!(analysis.is_waiting(), "{:#?}", analysis.diagnostics);
    assert_eq!(analysis.inputs, ["run"]);
    assert_eq!(analysis.diagnostics.len(), 1);
    assert_eq!(analysis.diagnostics[0].severity, Severity::Note);
    let report = CheckReport::of_plot("s.mantra", SHRINKAGE, &analysis);
    assert_eq!(report.status, CheckStatus::FigureNeedsFit);
    assert!(report.is_good() && report.text().contains("--input run=RUN"));

    let host = Files {
        fit: Some(vec![Some(-4.44), None, Some(-2.46)]),
        ..Files::default()
    };
    let figure = analyze_plot(SHRINKAGE, 1, &host).figure.expect("a figure");
    assert_eq!(
        numbers(&figure, 0, "sd_shrinkage_percent"),
        [Some(-4.44), None, Some(-2.46)]
    );
    let Scale::Discrete { levels, .. } = &figure.x else {
        panic!("a discrete axis")
    };
    assert_eq!(levels, &["CL", "V", "KA"]);
    assert_eq!(
        figure.notes,
        [
            "The fit did not converge.",
            "1 of 3 rows of diagnostics(run).eta_shrinkage have no sd_shrinkage_percent",
        ]
    );
    assert_eq!(figure.provenance.run_id.as_deref(), Some("run-1"));
    assert_eq!(figure.provenance.sources.len(), 1);
}

#[test]
fn a_fits_columns_are_checked_before_there_is_a_fit() {
    for (from, to, code, at) in [
        (
            "Column sd_shrinkage_percent = number",
            "Column sd_shrinkage = number",
            "undeclared_name",
            "sd_shrinkage",
        ),
        (
            "Column name = text",
            "Column name = number",
            "column",
            "Column name = number",
        ),
        (
            "diagnostics(run)",
            "diagnostics(fit)",
            "undeclared_name",
            "fit",
        ),
        (
            ".eta_shrinkage",
            ".shrinkage",
            "unknown_word",
            "diagnostics(run).shrinkage",
        ),
    ] {
        let text = SHRINKAGE.replace(from, to);
        let found = findings(&text, &Files::default());
        let errors: Vec<_> = found
            .iter()
            .filter(|f| f.0 != "fit_not_given" && f.0 != "unread_input")
            .collect();
        assert_eq!(errors.len(), 1, "{to}: {found:#?}");
        assert_eq!((errors[0].0.as_str(), errors[0].1.as_str()), (code, at));
    }
    assert!(REPORTS.iter().all(|t| !t.columns.is_empty()));
}

#[test]
fn the_formatter_moves_space_and_nothing_else() {
    let loose = COHORT
        .replace("    ", "  ")
        .replace("Column hour   =", "Column hour=");
    let once = format(&loose).text;
    assert_eq!(once, COHORT);
    assert_eq!(format(&once).text, once);
    assert_eq!(format(PATHS).text, PATHS);
}

#[test]
fn a_model_reader_says_that_it_is_a_figure() {
    let analysis = analyze(SCATTER, 1);
    let codes: Vec<&str> = analysis
        .diagnostics
        .iter()
        .map(|d| d.code.as_str())
        .collect();
    assert_eq!(codes, ["no_model"], "{:#?}", analysis.diagnostics);
}

/// The reference page's examples are whole documents, one for each geometry the format has.
#[test]
fn every_geometry_has_an_example_that_builds() {
    let page = mantra_model_text::reference();
    let examples: Vec<&str> = page
        .split("```text\n")
        .skip(1)
        .filter_map(|part| part.split("```").next())
        .filter(|text| text.starts_with("Plot "))
        .collect();
    let mut drawn: Vec<&'static str> = Vec::new();
    for text in &examples {
        let figure = built(text);
        drawn.extend(figure.layers.iter().map(|l| l.geom.name()));
        assert_eq!(format(text).text, **text);
    }
    let schema = schemars::schema_for!(Geom).to_value();
    let all = schema["oneOf"].as_array().expect("the geometries");
    assert_eq!((examples.len(), all.len()), (16, 16));
    for geometry in all {
        let name = geometry["properties"]["kind"]["const"]
            .as_str()
            .expect("a name");
        assert!(drawn.contains(&name), "{name}");
    }
}

/// `text` with one row or phrase changed, or with `to` at its end where `from` is nothing.
fn changed(text: &str, from: &str, to: &str) -> String {
    if from.is_empty() {
        return format!("{text}{to}");
    }
    assert!(text.contains(from), "{from}");
    text.replacen(from, to, 1)
}

const Y_AXIS: &str = "    Y axis = continuous(label = \"Concentration\", unit = \"mg/L\")\n";

#[test]
fn every_part_that_cannot_be_read_says_what_it_takes() {
    let hour = "number(0.5, 1, 2)";
    let layer = &SCATTER[SCATTER.find("\nLayer").unwrap()..];
    let more = |rows: &str| format!("{Y_AXIS}{rows}");
    let cases = [
        // The figure.
        (layer, "", "missing_field", "the figure draws nothing"),
        (
            Y_AXIS,
            &more("    Input run = fit\n"),
            "unknown_word",
            "is a `fit bundle`",
        ),
        (
            Y_AXIS,
            &more("    X axis = continuous(label = \"a\")\n"),
            "duplicate_field",
            "`X axis` is given twice",
        ),
        (
            "continuous(label = \"Time after dose\", unit = \"h\")",
            "discrete(label = \"T\", levels = from table)",
            "column",
            "no layer maps one to X",
        ),
        // The layers.
        (
            "X = hour",
            "X = \"hour",
            "unreadable",
            "not one text in quotes",
        ),
        (
            "X = hour",
            "X = hour of day",
            "name",
            "is written in quotes",
        ),
        (
            "X = hour",
            "X = hour\n    Occlude = yes",
            "unreadable",
            "true or false",
        ),
        (
            "X = hour",
            "X = hour\n    Attached to = nobody",
            "plot",
            "no layer `nobody`",
        ),
        (
            "X = hour",
            "X = hour\n    Graph lift = {surface = individual}",
            "plot",
            "the figure has no scene",
        ),
        (
            "Layer individual from visits",
            "Layer individual",
            "missing_field",
            "from TABLE",
        ),
        (
            "Geometry = point",
            "Geometry = reference(line = identity)",
            "plot",
            "reads no table",
        ),
        // The tables.
        (
            "\nLayer",
            "\nTable visits\n    Column a = number(1)\n\nLayer",
            "duplicate_declaration",
            "declared twice",
        ),
        (
            "\nLayer",
            "\nTable empty\n\nLayer",
            "missing_field",
            "`empty` has no column",
        ),
        (
            "Table visits",
            "Table visits\n    Missing = \"NA\"",
            "column",
            "write `missing` itself",
        ),
        (
            hour,
            "integer(1, 2, 3)",
            "unknown_word",
            "no kind of column",
        ),
        (
            hour,
            "number(0.5, 1, 2), role = king",
            "unreadable",
            "none of value, subject",
        ),
        (
            hour,
            "number(0.5, 1, 2), colour = 2",
            "unreadable",
            "after its kind",
        ),
        (
            hour,
            "category(\"a\", \"b\", \"a\")",
            "unreadable",
            "a category takes `levels",
        ),
        (
            hour,
            "category(levels = [\"a\"], values = [\"a\", \"b\", \"a\"])",
            "column",
            "`b` is not one of the levels of `hour`: a",
        ),
        // The panels.
        (
            "",
            "\nFacet wrap\n    Columns = 2\n",
            "missing_field",
            "`Column = NAME`",
        ),
        (
            "",
            "\nFacet wrap\n    Label = \"x\"\n",
            "missing_field",
            "comes before this",
        ),
        (
            "",
            "\nFacet grid\n    Scales = fixed\n",
            "missing_field",
            "`Rows = NAME`",
        ),
        (
            "",
            "\nFacet wrap\n    Column = hour\n",
            "missing_field",
            "`Columns = N`",
        ),
        (
            "",
            "\nFacet wrap\n    Column = hour\n    Label = \"a\"\n    Label = \"b\"\n",
            "duplicate_field",
            "twice for one column",
        ),
        (
            "",
            "\nFacet wrap\n    Column = hour\n\nFacet grid\n    Rows = hour\n",
            "duplicate_section",
            "one facet",
        ),
    ];
    for (from, to, code, says) in cases {
        let text = changed(SCATTER, from, to);
        let found = findings(&text, &Files::default());
        let said = found.iter().any(|f| f.0 == code && f.2.contains(says));
        assert!(said, "{to}: {found:#?}");
        assert!(read(&text).figure.is_none(), "{to}");
    }
    for (from, to, code, says) in [
        (
            "CSV = \"profile.csv\"",
            "CSV = \"profile.csv\"\n    Rows = diagnostics(run).eta_shrinkage",
            "column",
            "one source",
        ),
        (
            "CSV = \"profile.csv\"",
            "Rows = diagnostics",
            "unreadable",
            "REPORT(INPUT).ROWS",
        ),
        (
            "p10    = number",
            "p10 = number(1, 2)",
            "column",
            "has values of its own",
        ),
        (
            "median = number",
            "median = category",
            "missing_field",
            "says its levels in order",
        ),
        (
            "median = number",
            "median = text",
            "plot",
            "on a continuous scale",
        ),
    ] {
        let found = findings(&changed(COHORT, from, to), &with_csv(CSV));
        let said = found.iter().any(|f| f.0 == code && f.2.contains(says));
        assert!(said, "{to}: {found:#?}");
    }
    // Many bad cells of one column are counted and not all listed.
    let mut csv = String::from("hour,p10,median,p90\n");
    (0..9).for_each(|_| csv.push_str("1,x,2,3\n"));
    let found = findings(COHORT, &with_csv(csv.leak()));
    assert_eq!(found.len(), 6, "{found:#?}");
    assert!(found[5].2.contains("4 more cells"), "{found:#?}");
}

#[test]
fn what_the_format_has_beside_the_readable_rows_is_read_by_its_own_names() {
    let text = changed(
        SCATTER,
        "X = hour",
        "X = hour\n    Outline opacity = 0.5\n    Occlude = true\n    Tiled = false\n    \
         In legend = false",
    );
    let text = changed(
        &text,
        Y_AXIS,
        &format!(
            "{Y_AXIS}    Annotation = {{text = \"peak\", x = 2, y = 2.9}}\n    \
             Panel note = {{panel = [[\"hour\", \"1\"]], text = \"n\"}}\n"
        ),
    );
    let figure = built(&text);
    let layer = &figure.layers[0];
    assert_eq!(layer.outline_opacity, Some(0.5));
    assert!(layer.occlude && !layer.tiled && !layer.in_legend);
    assert_eq!(figure.annotations[0].text, "peak");
    assert_eq!(figure.panel_notes[0].text, "n");
    let role = built(&changed(SCATTER, "1, 2)", "1, 2), role = source_row"));
    assert_ne!(
        role.tables[0].columns[0].role,
        built(SCATTER).tables[0].columns[0].role
    );
}

/// A fit that cannot be read, and a second one of another run.
struct Runs;

impl PlotHost for Runs {
    fn file(&self, path: &str) -> Result<Vec<u8>, String> {
        Err(path.into())
    }
    fn input(&self, input: &str) -> Option<Result<BoundInput, String>> {
        let run = |id: &str| {
            Ok(BoundInput {
                provenance: Provenance {
                    run_id: Some(id.into()),
                    objective: Some("LaplaceContinuous".into()),
                    ..Provenance::default()
                },
                notes: Vec::new(),
            })
        };
        Some(match input {
            "lost" => Err("it is no bundle".into()),
            other => run(other),
        })
    }
    fn rows(&self, input: &str, table: &ReportTable) -> Result<ReportRows, String> {
        match input {
            "bare" => Err("the run has no diagnostics report".into()),
            _ => Files {
                files: BTreeMap::new(),
                fit: Some(vec![Some(-4.4)]),
            }
            .rows(input, table),
        }
    }
}

#[test]
fn a_figure_of_two_fits_names_neither_as_its_run() {
    let text = |one: &str, two: &str| {
        let table = |id: &str, run: &str| {
            format!(
                "Table {id}\n    Rows = diagnostics({run}).eta_shrinkage\n    Column name = text\n    \
                 Column sd_shrinkage_percent = number\n\nLayer l{id} from {id}\n    Geometry = point\n    \
                 X = name\n    Y = sd_shrinkage_percent\n    Role = estimate\n    Name = \"{run}\"\n\n"
            )
        };
        format!(
            "Plot \"Two runs\"\n    Input {one} = fit bundle\n    Input {two} = fit bundle\n    \
             X axis = discrete(label = \"Effect\", levels = from table)\n    \
             Y axis = continuous(label = \"SD shrinkage\", unit = \"%\")\n\n{}{}",
            table("a", one),
            table("b", two)
        )
    };
    let figure = analyze_plot(&text("first", "second"), 1, &Runs).figure;
    let provenance = figure.expect("a figure").provenance;
    assert_eq!(provenance.run_id, None);
    assert_eq!(provenance.objective.as_deref(), Some("LaplaceContinuous"));
    for (input, says) in [
        (
            "lost",
            "the fit given for `lost` cannot be read: it is no bundle",
        ),
        ("bare", "the run has no diagnostics report"),
    ] {
        let analysis = analyze_plot(&text("first", input), 1, &Runs);
        assert!(analysis.figure.is_none());
        let found = &analysis.diagnostics;
        let said = found
            .iter()
            .any(|d| d.code == "report" && d.message.contains(says));
        assert!(said, "{found:#?}");
    }
}

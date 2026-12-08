//! The retained contrast draws artifact (issue #380): a header line and a line per draw, a failed
//! draw keeping its line; read back to the same bytes, checked against the digest a report
//! records, and refused by name with the line at fault.

use mantra_frem::{
    FremContrastDraw, FremContrastDraws, FremContrastDrawsHeader, FremContrastDrawsRecord,
    FremDrawQuantity, FremDrawQuantityKind, FremDrawScale, FREM_CONTRAST_DRAWS_SCHEMA,
};

fn draws() -> FremContrastDraws {
    let quantity = |scale| FremDrawQuantity {
        kind: FremDrawQuantityKind::Contrast,
        effect: "ETA_CL".into(),
        covariate: "WT".into(),
        scale,
        subset: vec!["WT".into()],
        value: Some(90.0),
        level: None,
        against: None,
    };
    FremContrastDraws {
        header: FremContrastDrawsHeader {
            schema_version: FREM_CONTRAST_DRAWS_SCHEMA.into(),
            model_hash: "h".into(),
            description: "draws of the fit's uncertainty report".into(),
            quantities: vec![
                quantity(FremDrawScale::Shift),
                quantity(FremDrawScale::Ratio),
            ],
        },
        draws: vec![
            FremContrastDraw {
                draw: 0,
                values: Some(vec![0.25, 1.25]),
                failure: None,
            },
            FremContrastDraw {
                draw: 1,
                values: None,
                failure: Some("the draw left the chart".into()),
            },
            FremContrastDraw {
                draw: 2,
                values: Some(vec![0.5, 1.5]),
                failure: None,
            },
        ],
    }
}

fn refusal(text: &str) -> String {
    FremContrastDraws::from_ndjson(text)
        .unwrap_err()
        .to_string()
}

#[test]
fn the_artifact_reads_back_to_itself_and_a_failed_draw_keeps_its_line() {
    let draws = draws();
    let text = draws.to_ndjson().unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 4);
    assert!(lines[0].starts_with("{\"stream_header\":"), "{}", lines[0]);
    assert_eq!(
        lines[2],
        "{\"draw\":1,\"failure\":\"the draw left the chart\"}"
    );
    assert!(text.ends_with('\n'));
    let read = FremContrastDraws::from_ndjson(&text).unwrap();
    assert_eq!(read, draws);
    assert_eq!(read.to_ndjson().unwrap(), text);
}

#[test]
fn the_artifact_is_held_to_the_digest_its_report_records() {
    let draws = draws();
    let digest = draws.sha256().unwrap();
    assert_eq!(digest.len(), 64);
    assert!(digest.chars().all(|c| c.is_ascii_hexdigit()));
    let record = FremContrastDrawsRecord {
        filename: "frem-contrast-draws.ndjson".into(),
        sha256: digest.clone(),
        quantities: 2,
        rows: 3,
        failed_draws: 1,
    };
    draws.verify(&record).unwrap();
    // One value moved: another artifact, named with both digests.
    let mut moved = draws;
    moved.draws[2].values = Some(vec![0.5, 1.25]);
    let other = moved.sha256().unwrap();
    assert_ne!(other, digest);
    assert_eq!(
        moved.verify(&record).unwrap_err().to_string(),
        format!(
            "validation error: the FREM contrast draws have digest {other}; the report names {digest}"
        )
    );
}

#[test]
fn a_malformed_artifact_is_refused_with_the_line_at_fault() {
    let text = draws().to_ndjson().unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert!(refusal("").contains("FREM contrast draws: no header line"));
    // A draw line where the header belongs.
    let headless = refusal(&format!("{}\n{}\n", lines[1], lines[2]));
    assert!(
        headless.contains("FREM contrast draws, line 1:"),
        "{headless}"
    );
    let other_schema =
        lines[0].replace(FREM_CONTRAST_DRAWS_SCHEMA, "mantra.frem-contrast-draws/v9");
    let refused = refusal(&format!("{other_schema}\n{}\n", lines[1]));
    assert!(
        refused.contains(
            "FREM contrast draws are mantra.frem-contrast-draws/v1alpha1, not mantra.frem-contrast-draws/v9"
        ),
        "{refused}"
    );
    // A draw with one value for two quantities, on the fourth line.
    let short = refusal(&format!(
        "{}\n{}\n{}\n{{\"draw\":2,\"values\":[0.5]}}\n",
        lines[0], lines[1], lines[2]
    ));
    assert!(
        short.contains("FREM contrast draws, line 4: 1 values for 2 quantities"),
        "{short}"
    );
    // A line that is not a draw, on the third.
    let broken = refusal(&format!(
        "{}\n{}\n{{\"draw\":\"two\"}}\n",
        lines[0], lines[1]
    ));
    assert!(broken.contains("FREM contrast draws, line 3:"), "{broken}");
}

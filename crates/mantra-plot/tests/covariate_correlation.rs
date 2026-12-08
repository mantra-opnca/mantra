//! Correlation matrices of a covariate analysis (issue #380). A cell with no correlation (too
//! few subjects with both values, a constant column, a coordinate of zero fitted variance) is
//! empty and named with its reason, never a number; a value that is not of its covariate's kind
//! is not a value.

use mantra_plot::covariate_correlation::{joint_figure, observed_figure};
use mantra_plot::random_effects::{Covariate, CovariateValue};
use mantra_plot::*;

fn numeric(id: &str, unit: Option<&str>, values: &[(&str, f64)]) -> Covariate {
    Covariate {
        id: id.into(),
        unit: unit.map(str::to_string),
        levels: None,
        values: values
            .iter()
            .map(|(s, v)| (s.to_string(), CovariateValue::Number(*v)))
            .collect(),
    }
}

/// The cell's value, `Some(None)` where the cell is in the figure with no number.
fn cell(figure: &Figure, column: &str, row: &str) -> Option<Option<f64>> {
    let table = figure.table("labels").expect("the label table");
    (0..table.rows()).find_map(|r| {
        (table.column("column")?.values.text_at(r)? == column
            && table.column("row")?.values.text_at(r)? == row)
            .then(|| table.column("value").and_then(|c| c.values.number_at(r)))
    })
}

fn has_note(figure: &Figure, text: &str) {
    assert!(
        figure.notes.iter().any(|n| n == text),
        "no note `{text}` among {:#?}",
        figure.notes
    );
}

#[test]
fn a_pair_with_no_correlation_is_empty_and_named_with_its_reason() {
    let wt = numeric(
        "WT",
        Some("kg"),
        &[("a", 50.0), ("b", 60.0), ("c", 70.0), ("d", 90.0)],
    );
    // Two subjects in common with WT: too few for a correlation.
    let age = numeric("AGE", Some(""), &[("a", 30.0), ("b", 20.0), ("e", 10.0)]);
    // The same dose for everyone: a constant column has none either.
    let dose = numeric(
        "DOSE",
        None,
        &[("a", 100.0), ("b", 100.0), ("c", 100.0), ("d", 100.0)],
    );
    // A level outside the declared ones, a number where a level is declared and a non-finite
    // number are not values of their covariates.
    let mut sex = Covariate {
        id: "SEX".into(),
        unit: None,
        levels: Some(vec!["F".into(), "M".into()]),
        values: [("a", "F"), ("b", "M"), ("c", "M"), ("d", "X")]
            .into_iter()
            .map(|(s, l)| (s.to_string(), CovariateValue::Level(l.into())))
            .collect(),
    };
    sex.values.insert("e".into(), CovariateValue::Number(1.0));
    let mut height = numeric(
        "HT",
        Some("cm"),
        &[
            ("a", 150.0),
            ("b", 160.0),
            ("c", 175.0),
            ("d", f64::INFINITY),
        ],
    );
    height
        .values
        .insert("e".into(), CovariateValue::Level("tall".into()));

    let figure = observed_figure("c", &[wt, age, dose, sex, height]).unwrap();
    // Subjects a, b, c: WT 50, 60, 70 against SEX 0, 1, 1.
    let expected = 10.0 / (200.0_f64 * (2.0 / 3.0)).sqrt();
    let found = cell(&figure, "WT (kg)", "SEX").unwrap().unwrap();
    assert!((found - expected).abs() < 1e-12, "{found} vs {expected}");
    // An empty unit adds no parentheses; the cell is there, with no number.
    assert_eq!(cell(&figure, "WT (kg)", "AGE"), Some(None));
    assert_eq!(cell(&figure, "WT (kg)", "DOSE"), Some(None));
    assert_eq!(cell(&figure, "AGE", "AGE"), Some(Some(1.0)));
    // The lower triangle alone: the mirrored cell is not drawn.
    assert_eq!(cell(&figure, "SEX", "WT (kg)"), None);
    has_note(
        &figure,
        "subjects with both values (pairwise complete): AGE / WT (kg): 2; DOSE / WT (kg): 4; DOSE / AGE: 2; SEX / WT (kg): 3; SEX / AGE: 2; SEX / DOSE: 3; HT (cm) / WT (kg): 3; HT (cm) / AGE: 2; HT (cm) / DOSE: 3; HT (cm) / SEX: 3",
    );
    has_note(
        &figure,
        "no correlation: AGE / WT (kg) (2 subjects with both); DOSE / WT (kg) (a constant column); DOSE / AGE (2 subjects with both); SEX / AGE (2 subjects with both); SEX / DOSE (a constant column); HT (cm) / AGE (2 subjects with both); HT (cm) / DOSE (a constant column)",
    );
    has_note(&figure, "SEX: 3 subjects with a value");
    has_note(&figure, "HT (cm): 3 subjects with a value");
    has_note(&figure, "SEX: coded 0 for F and 1 for M");
    assert!(
        figure.problems(&[]).is_empty(),
        "{:?}",
        figure.problems(&[])
    );
}

#[test]
fn a_coordinate_of_zero_fitted_variance_has_no_correlation_and_is_named() {
    let labels: Vec<String> = ["ETA_CL", "ETA_KA", "WT"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    let covariance = vec![
        vec![0.04, 0.0, 0.03],
        vec![0.0, 0.0, 0.0],
        vec![0.03, 0.0, 0.25],
    ];
    let figure = joint_figure("j", &labels, 2, &covariance, "FREM fit abc").unwrap();
    assert_eq!(cell(&figure, "ETA_CL", "ETA_KA"), Some(None));
    assert_eq!(cell(&figure, "ETA_KA", "ETA_KA"), Some(None));
    let found = cell(&figure, "ETA_CL", "WT").unwrap().unwrap();
    assert!((found - 0.3).abs() < 1e-12, "{found}");
    has_note(
        &figure,
        "no correlation with a coordinate of zero fitted variance: ETA_KA",
    );
    has_note(
        &figure,
        "random effects: ETA_CL, ETA_KA; covariate coordinates (each covariate on its declared transform): WT",
    );
    has_note(
        &figure,
        "FREM fit abc: a fitted association of the joint model at its estimates, with no interval; not an observed correlation",
    );
    // A ragged matrix and a single label are refused with the sizes found.
    let ragged = vec![vec![1.0, 0.0, 0.0], vec![0.0, 1.0], vec![0.0, 0.0, 1.0]];
    assert_eq!(
        joint_figure("j", &labels, 2, &ragged, "x").unwrap_err(),
        "insufficient inputs: a joint correlation needs a square covariance over at least two labels (3 labels, 3 rows)"
    );
    assert_eq!(
        joint_figure("j", &labels[..1], 1, &[vec![1.0]], "x").unwrap_err(),
        "insufficient inputs: a joint correlation needs a square covariance over at least two labels (1 labels, 1 rows)"
    );
}

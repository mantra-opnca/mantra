//! Correlation matrices of a covariate analysis (issue #380): the observed covariates' pairwise
//! correlations, each cell with its own pairwise-complete support, and a fitted FREM model's joint
//! correlation of the response effects and the covariates' Gaussian coordinates. (The correlation
//! of the estimates is `plot correlation`, read from an uncertainty report.)

use crate::distribution::{correlation_scale, tiles};
use crate::random_effects::{Covariate, CovariateValue};
use crate::{builder, Figure, Scale};

fn matrix_figure(
    title: &str,
    axis: &str,
    fill: &str,
    labels: &[String],
    value: impl Fn(usize, usize) -> Option<f64>,
) -> Figure {
    let scale = |label: &str, levels: Vec<String>| Scale::Discrete {
        label: label.into(),
        levels,
    };
    // The lower triangle and the diagonal: a correlation matrix is symmetric, and drawing both
    // halves prints every number twice.
    let mut cells = Vec::new();
    for (i, row) in labels.iter().enumerate() {
        for (j, column) in labels.iter().enumerate().take(i + 1) {
            cells.push((column.clone(), row.clone(), value(i, j)));
        }
    }
    let mut rows = labels.to_vec();
    rows.reverse();
    let mut figure = tiles(
        title,
        scale(axis, labels.to_vec()),
        scale(axis, rows),
        correlation_scale(fill),
        &cells,
        2,
    );
    builder::stamp(&mut figure, "covariate-correlation");
    figure
}

/// The observed covariates' Pearson correlations over the subjects with both values. A
/// two-level categorical covariate is coded 0 for its first declared level and 1 for its second;
/// one with more levels has no single correlation and is named and left out.
pub fn observed_figure(title: &str, covariates: &[Covariate]) -> Result<Figure, String> {
    let mut columns: Vec<(String, std::collections::BTreeMap<&str, f64>)> = Vec::new();
    let mut notes = Vec::new();
    for covariate in covariates {
        let coded: Option<Vec<&String>> = match &covariate.levels {
            None => None,
            Some(levels) if levels.len() == 2 => {
                notes.push(format!(
                    "{}: coded 0 for {} and 1 for {}",
                    covariate.id, levels[0], levels[1]
                ));
                Some(levels.iter().collect())
            }
            Some(levels) => {
                notes.push(format!(
                    "{} is left out: a categorical covariate of {} levels has no single correlation",
                    covariate.id,
                    levels.len()
                ));
                continue;
            }
        };
        let values = covariate
            .values
            .iter()
            .filter_map(|(subject, value)| {
                let number = match (value, &coded) {
                    (CovariateValue::Number(v), None) => Some(*v),
                    (CovariateValue::Level(level), Some(levels)) => {
                        levels.iter().position(|l| *l == level).map(|i| i as f64)
                    }
                    _ => None,
                }?;
                number.is_finite().then_some((subject.as_str(), number))
            })
            .collect();
        let label = match &covariate.unit {
            Some(unit) if !unit.is_empty() => format!("{} ({unit})", covariate.id),
            _ => covariate.id.clone(),
        };
        columns.push((label, values));
    }
    if columns.len() < 2 {
        return Err(format!(
            "insufficient inputs: a correlation matrix needs two covariates with a number per subject, and {} of the {} named have one",
            columns.len(),
            covariates.len()
        ));
    }
    let pair = |i: usize, j: usize| -> (usize, Option<f64>) {
        let both: Vec<(f64, f64)> = columns[i]
            .1
            .iter()
            .filter_map(|(subject, a)| columns[j].1.get(subject).map(|b| (*a, *b)))
            .collect();
        let n = both.len();
        if n < 3 {
            return (n, None);
        }
        let mean = |f: fn(&(f64, f64)) -> f64| both.iter().map(f).sum::<f64>() / n as f64;
        let (ma, mb) = (mean(|p| p.0), mean(|p| p.1));
        let (mut saa, mut sbb, mut sab) = (0.0, 0.0, 0.0);
        for (a, b) in &both {
            saa += (a - ma) * (a - ma);
            sbb += (b - mb) * (b - mb);
            sab += (a - ma) * (b - mb);
        }
        let r = sab / (saa * sbb).sqrt();
        (n, r.is_finite().then_some(r))
    };
    let labels: Vec<String> = columns.iter().map(|c| c.0.clone()).collect();
    let mut figure = matrix_figure(
        title,
        "covariate",
        "Pearson correlation",
        &labels,
        |i, j| pair(i, j).1,
    );
    let mut support = Vec::new();
    let mut undefined = Vec::new();
    for i in 0..labels.len() {
        for j in 0..i {
            let (n, r) = pair(i, j);
            support.push(format!("{} / {}: {n}", labels[i], labels[j]));
            if r.is_none() {
                undefined.push(format!(
                    "{} / {} ({})",
                    labels[i],
                    labels[j],
                    if n < 3 {
                        format!("{n} subjects with both")
                    } else {
                        "a constant column".to_string()
                    }
                ));
            }
        }
    }
    figure.notes.push(format!(
        "subjects with both values (pairwise complete): {}",
        support.join("; ")
    ));
    for (label, values) in &columns {
        figure
            .notes
            .push(format!("{label}: {} subjects with a value", values.len()));
    }
    if !undefined.is_empty() {
        figure
            .notes
            .push(format!("no correlation: {}", undefined.join("; ")));
    }
    figure.notes.extend(notes);
    figure
        .notes
        .push("observed baseline values as the events record them; nothing imputed".into());
    Ok(figure)
}

/// A fitted joint covariance as a correlation matrix: the first `response_effects` labels are
/// random effects, the rest covariate coordinates. `source` names the fit it is read from.
pub fn joint_figure(
    title: &str,
    labels: &[String],
    response_effects: usize,
    covariance: &[Vec<f64>],
    source: &str,
) -> Result<Figure, String> {
    let n = labels.len();
    if n < 2 || covariance.len() != n || covariance.iter().any(|row| row.len() != n) {
        return Err(format!(
            "insufficient inputs: a joint correlation needs a square covariance over at least two labels ({n} labels, {} rows)",
            covariance.len()
        ));
    }
    let mut figure = matrix_figure(
        title,
        "random effect or covariate coordinate",
        "fitted correlation",
        labels,
        |i, j| {
            let r = covariance[i][j] / (covariance[i][i] * covariance[j][j]).sqrt();
            r.is_finite().then_some(r)
        },
    );
    figure.notes.push(format!(
        "random effects: {}; covariate coordinates (each covariate on its declared transform): {}",
        labels[..response_effects.min(n)].join(", "),
        labels[response_effects.min(n)..].join(", ")
    ));
    let collapsed: Vec<&str> = (0..n)
        .filter(|&i| covariance[i][i].partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater))
        .map(|i| labels[i].as_str())
        .collect();
    if !collapsed.is_empty() {
        figure.notes.push(format!(
            "no correlation with a coordinate of zero fitted variance: {}",
            collapsed.join(", ")
        ));
    }
    figure.notes.push(format!(
        "{source}: a fitted association of the joint model at its estimates, with no interval; not an observed correlation"
    ));
    Ok(figure)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn numeric(id: &str, unit: &str, values: &[(&str, f64)]) -> Covariate {
        Covariate {
            id: id.into(),
            unit: Some(unit.into()),
            levels: None,
            values: values
                .iter()
                .map(|(s, v)| (s.to_string(), CovariateValue::Number(*v)))
                .collect(),
        }
    }

    fn cell(figure: &Figure, column: &str, row: &str) -> Option<f64> {
        let table = figure.table("labels").expect("the label table");
        (0..table.rows()).find_map(|r| {
            (table.column("column")?.values.text_at(r)? == column
                && table.column("row")?.values.text_at(r)? == row)
                .then(|| table.column("value")?.values.number_at(r))
                .flatten()
        })
    }

    #[test]
    fn observed_correlations_are_pairwise_complete_and_name_their_support() {
        let wt = numeric(
            "WT",
            "kg",
            &[("a", 50.0), ("b", 60.0), ("c", 70.0), ("d", 80.0)],
        );
        // AGE is missing for d: its pair with WT reads three subjects.
        let age = numeric("AGE", "a", &[("a", 30.0), ("b", 20.0), ("c", 10.0)]);
        let sex = Covariate {
            id: "SEX".into(),
            unit: None,
            levels: Some(vec!["F".into(), "M".into()]),
            values: BTreeMap::from([
                ("a".to_string(), CovariateValue::Level("F".into())),
                ("b".to_string(), CovariateValue::Level("F".into())),
                ("c".to_string(), CovariateValue::Level("M".into())),
                ("d".to_string(), CovariateValue::Level("M".into())),
            ]),
        };
        let race = Covariate {
            id: "RACE".into(),
            unit: None,
            levels: Some(vec!["x".into(), "y".into(), "z".into()]),
            values: BTreeMap::new(),
        };
        let figure = observed_figure("c", &[wt, age, sex, race]).unwrap();
        assert!((cell(&figure, "WT (kg)", "AGE (a)").unwrap() + 1.0).abs() < 1e-12);
        let expected = 20.0 / (500.0f64 * 1.0).sqrt();
        assert!((cell(&figure, "WT (kg)", "SEX").unwrap() - expected).abs() < 1e-12);
        let notes = figure.notes.join("\n");
        assert!(notes.contains("AGE (a) / WT (kg): 3"), "{notes}");
        assert!(notes.contains("SEX / WT (kg): 4"), "{notes}");
        assert!(notes.contains("SEX: coded 0 for F and 1 for M"), "{notes}");
        assert!(notes.contains("RACE is left out"), "{notes}");
        let refused = observed_figure("c", &[numeric("WT", "kg", &[("a", 1.0)])]).unwrap_err();
        assert!(refused.starts_with("insufficient inputs"), "{refused}");
    }

    #[test]
    fn a_joint_covariance_is_drawn_as_its_correlations() {
        let labels = vec!["ETA_CL".to_string(), "ETA_V".to_string(), "WT".to_string()];
        let covariance = vec![
            vec![0.04, 0.01, 0.03],
            vec![0.01, 0.09, 0.0],
            vec![0.03, 0.0, 0.25],
        ];
        let figure = joint_figure("j", &labels, 2, &covariance, "FREM fit").unwrap();
        assert!((cell(&figure, "ETA_CL", "WT").unwrap() - 0.03 / (0.2 * 0.5)).abs() < 1e-12);
        assert_eq!(cell(&figure, "ETA_CL", "ETA_CL"), Some(1.0));
        assert!(figure
            .notes
            .iter()
            .any(|n| n.contains("random effects: ETA_CL, ETA_V; covariate coordinates")));
        assert!(joint_figure("j", &labels, 2, &covariance[..2], "x").is_err());
    }
}

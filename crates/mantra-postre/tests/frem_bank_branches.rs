//! FREM on the draw bank, off its main path (issue #318, `docs/postre.md` section 7b): what the
//! request's covariates are refused for, by name; the coordinate labels; each subject's Gaussian
//! against its closed form; the report's estimates and delta-method standard errors against
//! closed forms (under an identity covariance a standard error is the gradient's length); the
//! stops of a fit that is not stationary; and a fit followed through a redraw.

// Matrices are indexed by row and column, as their formulas are written.
#![allow(clippy::needless_range_loop)]

mod support;

use std::sync::OnceLock;

use mantra_data::{EventKind, SegmentedPopulation, SeriesDeclaration};
use mantra_frem::report::FremParameterLink;
use mantra_model::RuntimePolicy;
use mantra_postre::frem_bank::{
    fit_frem, frem_data, frem_report, run_frem, FremBankRequest, FremExit, FremObjective,
};
use mantra_postre::individual::{
    build_individual_bank, individual_bank_digest, DrawSupportRule, IndividualBank,
};
use mantra_postre::objective::RecycledEvaluation;
use mantra_postre::request::PostreRequest;
use mantra_postre::BankInputs;
use mantra_types::math;
use serde_json::{json, Value};
use support::base;

fn policy() -> &'static RuntimePolicy {
    static POLICY: OnceLock<RuntimePolicy> = OnceLock::new();
    POLICY.get_or_init(RuntimePolicy::default)
}

fn inputs() -> BankInputs<'static> {
    let base = base();
    BankInputs {
        package: &base.package,
        fit: (&base.fit).into(),
        population: &base.population,
        policy: policy(),
        parent: None,
    }
}

fn build(draws: usize) -> IndividualBank {
    let request: PostreRequest = serde_json::from_value(json!({
        "schema_version": "mantra.postre-request/v1alpha1",
        "bank": {"axes": ["CL", "V", "Ka"],
                 "design": {"kind": "importance_draws", "draws": draws},
                 "seed": 318}
    }))
    .unwrap();
    build_individual_bank(&inputs(), &request).unwrap()
}

/// Enough draws for every subject to stay inside support along a fit.
fn bank() -> &'static IndividualBank {
    static BANK: OnceLock<IndividualBank> = OnceLock::new();
    BANK.get_or_init(|| build(500))
}

/// Few draws: the joint fit leaves some subjects' support.
fn sparse() -> &'static IndividualBank {
    static BANK: OnceLock<IndividualBank> = OnceLock::new();
    BANK.get_or_init(|| build(60))
}

fn sex_of(i: usize) -> Option<&'static str> {
    Some(["F", "M", "M", "F", "M", "F", "F", "M"][i % 8])
}

fn sex_population() -> &'static SegmentedPopulation {
    static POPULATION: OnceLock<SegmentedPopulation> = OnceLock::new();
    POPULATION.get_or_init(|| support::population_with_sex(&sex_of))
}

fn settings(value: Value) -> FremBankRequest {
    serde_json::from_value(value).unwrap()
}

fn weight() -> Value {
    json!({"covariate": "WT", "transform": {"kind": "log", "reference": 70.0}})
}

fn age() -> Value {
    json!({"covariate": "AGE", "transform": {"kind": "identity", "reference": 40.0}})
}

/// The base population with the weight records of `missing` (bank order) removed.
fn population_without_weights(missing: &[usize]) -> SegmentedPopulation {
    let bank = bank();
    let mut population = base().population.clone();
    for subject in &mut population.subjects {
        let i = bank
            .subjects
            .iter()
            .position(|s| s.subject == subject.subject.0)
            .unwrap();
        if missing.contains(&i) {
            subject.events.retain(|record| {
                !matches!(&record.event,
                          EventKind::CovariateValue { covariate, .. } if covariate == "WT")
            });
        }
    }
    population
}

/// A point away from the start on every coordinate, with some association.
fn perturbed(objective: &FremObjective<'_>) -> Vec<f64> {
    let mut x = objective.start();
    for (k, value) in x.iter_mut().enumerate() {
        *value += 0.03 * ((k % 5) as f64 - 2.0) + 0.01;
    }
    x
}

/// An evaluation whose Hessian is the identity: under it a delta-method standard error is the
/// length of the estimate's gradient.
fn identity_evaluation(n: usize) -> RecycledEvaluation {
    RecycledEvaluation {
        value: 12.5,
        gradient: vec![0.0; n],
        hessian: (0..n)
            .map(|a| (0..n).map(|b| f64::from(a == b)).collect())
            .collect(),
    }
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-10 * (1.0 + b.abs())
}

#[test]
fn covariates_the_bank_cannot_read_are_refused_by_name() {
    let bank = bank();
    let refused = |population: &SegmentedPopulation, request: Value| {
        frem_data(bank, population, &settings(request))
            .err()
            .unwrap()
            .to_string()
    };
    let plain = &base().population;
    let sexed = sex_population();
    let why = refused(plain, json!({"covariates": []}));
    assert!(why.contains("needs at least one covariate"), "{why}");
    let why = refused(plain, json!({"covariates": [weight(), age(), weight()]}));
    assert!(why.contains("covariate `WT` is declared twice"), "{why}");
    let why = refused(
        plain,
        json!({"covariates": [{"covariate": "HT", "transform": {"kind": "identity",
                                                                  "reference": 170.0}}]}),
    );
    assert!(
        why.contains("the events declare no covariate `HT`"),
        "{why}"
    );
    let why = refused(
        sexed,
        json!({"covariates": [{"covariate": "SEX",
        "transform": {"kind": "identity", "reference": 0.0}}]}),
    );
    assert!(
        why.contains("`SEX` is categorical: declare it under `categorical`"),
        "{why}"
    );
    // A covariate declared as a series is not a baseline covariate, numeric or categorical.
    let mut series = sexed.clone();
    for id in ["AGE", "SEX"] {
        let position = series
            .declarations
            .covariates
            .iter()
            .position(|c| c.id == id)
            .unwrap();
        let declared = series.declarations.covariates.remove(position);
        series.declarations.series.push(SeriesDeclaration {
            id: declared.id,
            value: declared.value,
            missingness: declared.missingness,
        });
    }
    let why = refused(&series, json!({"covariates": [weight(), age()]}));
    assert!(
        why.contains("`AGE` is a series; FREM on the bank reads time-invariant covariates"),
        "{why}"
    );
    let sex = |reference: &str| json!({"covariate": "SEX", "reference": reference});
    let why = refused(
        &series,
        json!({"covariates": [weight()], "categorical": [sex("F")]}),
    );
    assert!(why.contains("`SEX` is a series"), "{why}");
    // A covariate carried by one subject has no variance to estimate.
    let lonely = population_without_weights(&[0, 1, 2, 3, 4, 5, 6]);
    let why = refused(&lonely, json!({"covariates": [age(), weight()]}));
    assert!(why.contains("fewer than two subjects carry `WT`"), "{why}");
    // The categorical declarations.
    let why = refused(
        sexed,
        json!({"covariates": [weight()], "categorical": [sex("F"), sex("F")]}),
    );
    assert!(why.contains("covariate `SEX` is declared twice"), "{why}");
    let why = refused(
        sexed,
        json!({"covariates": [weight()],
               "categorical": [{"covariate": "WT", "reference": "F"}]}),
    );
    assert!(why.contains("covariate `WT` is declared twice"), "{why}");
    for extra in [json!({"model": "threshold"}), json!({"shifts": ["ETA_CL"]})] {
        let mut declared = sex("F");
        for (key, value) in extra.as_object().unwrap() {
            declared[key] = value.clone();
        }
        let why = refused(
            sexed,
            json!({"covariates": [weight()], "categorical": [declared]}),
        );
        assert!(
            why.contains("`SEX`: FREM on the bank models a categorical covariate by the general")
                && why.contains("no threshold model, no `shifts` list"),
            "{why}"
        );
    }
    let why = refused(
        sexed,
        json!({"covariates": [], "categorical": [{"covariate": "RACE", "reference": "A"}]}),
    );
    assert!(
        why.contains("the events declare no covariate `RACE`"),
        "{why}"
    );
    let why = refused(
        sexed,
        json!({"covariates": [], "categorical": [{"covariate": "AGE", "reference": "F"}]}),
    );
    assert!(
        why.contains("`AGE` is numeric: declare it under `covariates`"),
        "{why}"
    );
    // The cell rule's default is the native model's, and names the cell and its count.
    let request = settings(json!({"covariates": [], "categorical": [sex("F")]}));
    assert_eq!(
        request.minimum_cell_subjects,
        mantra_frem::DEFAULT_MINIMUM_CELL_SUBJECTS
    );
    let why = refused(
        sexed,
        json!({"covariates": [], "categorical": [sex("M")], "minimum_cell_subjects": 5}),
    );
    assert!(
        why.contains(
            r#"the cell ["M"] holds 4 subject(s), fewer than `minimum_cell_subjects` (5)"#
        ),
        "{why}"
    );
}

/// A subject with no record of a numeric covariate has none in its pattern (never an imputed
/// value), and the report counts the patterns and the subjects that carry each covariate.
#[test]
fn a_missing_numeric_covariate_is_left_out_of_its_subjects_pattern() {
    let bank = bank();
    let population = population_without_weights(&[1, 6]);
    let request = settings(json!({"covariates": [weight(), age()]}));
    let data = frem_data(bank, &population, &request).unwrap();
    assert_eq!(data.names, vec!["WT", "AGE"]);
    for (i, row) in data.z.iter().enumerate() {
        let (wt, years) = support::covariates(i);
        assert_eq!(row[0].is_none(), i == 1 || i == 6);
        if let Some(z) = row[0] {
            assert!(close(z, math::ln(wt / 70.0)));
        }
        assert!(close(row[1].unwrap(), years - 40.0));
    }
    // No categorical covariate: one empty cell that every subject is in.
    assert_eq!(data.cells, vec![Vec::<String>::new()]);
    assert!(data.cell_of.iter().all(|&cell| cell == 0));
    let objective = FremObjective::new(bank, &data);
    assert_eq!(objective.dimension(), 20);
    let x = perturbed(&objective);
    let report = frem_report(
        &objective,
        &request,
        &x,
        &identity_evaluation(20),
        "a stop".into(),
    )
    .unwrap();
    assert_eq!(
        report.patterns,
        vec![
            (vec!["AGE".to_string()], 2),
            (vec!["WT".to_string(), "AGE".to_string()], 6)
        ]
    );
    assert_eq!(report.covariates[0].observed, 6);
    assert_eq!(report.covariates[1].observed, 8);
    assert_eq!(
        (
            report.covariates[0].transform.as_str(),
            report.covariates[0].reference
        ),
        ("log", 70.0)
    );
    assert_eq!(
        (
            report.covariates[1].transform.as_str(),
            report.covariates[1].reference
        ),
        ("identity", 40.0)
    );
    // A subject with both: `m = theta + B (z - mu_z)`, `V = S_pp - B S_zp`, by its own algebra.
    let sigma = objective.covariance(&x).unwrap();
    let det = sigma[3][3] * sigma[4][4] - sigma[3][4] * sigma[3][4];
    let b: Vec<[f64; 2]> = (0..3)
        .map(|a| {
            [
                (sigma[a][3] * sigma[4][4] - sigma[a][4] * sigma[3][4]) / det,
                (sigma[a][4] * sigma[3][3] - sigma[a][3] * sigma[3][4]) / det,
            ]
        })
        .collect();
    let remaining: Vec<Vec<f64>> = (0..3)
        .map(|a| {
            (0..3)
                .map(|c| sigma[a][c] - b[a][0] * sigma[3][c] - b[a][1] * sigma[4][c])
                .collect()
        })
        .collect();
    let factor = mantra_model::cholesky(&remaining).unwrap();
    let (mu, lower) = objective.subject_gaussian(&x, 0).unwrap();
    let z = &data.z[0];
    for a in 0..3 {
        let expected = x[a] + b[a][0] * (z[0].unwrap() - x[3]) + b[a][1] * (z[1].unwrap() - x[4]);
        assert!(close(mu[a], expected), "{} {expected}", mu[a]);
        for c in 0..3 {
            assert!(close(lower[a][c], factor[a][c]));
        }
    }
    // A subject with age alone conditions on age alone.
    let (mu, lower) = objective.subject_gaussian(&x, 6).unwrap();
    for a in 0..3 {
        let expected = x[a] + sigma[a][4] / sigma[4][4] * (data.z[6][1].unwrap() - x[4]);
        assert!(close(mu[a], expected), "{} {expected}", mu[a]);
    }
    let variance = sigma[0][0] - sigma[0][4] * sigma[0][4] / sigma[4][4];
    assert!(close(lower[0][0] * lower[0][0], variance));
    // The report's subsets: none, each covariate alone, both.
    assert_eq!(
        report
            .subsets
            .iter()
            .map(|s| (s.kind.as_str(), s.subset.clone()))
            .collect::<Vec<_>>(),
        vec![
            ("none", vec![]),
            ("marginal", vec!["WT".to_string()]),
            ("marginal", vec!["AGE".to_string()]),
            ("all", vec!["WT".to_string(), "AGE".to_string()])
        ]
    );
    let all = &report.subsets[3];
    for a in 0..3 {
        let effect = &all.effects[a];
        assert!(close(effect.coefficients[0].estimate, b[a][0]));
        assert!(close(effect.coefficients[1].estimate, b[a][1]));
        assert!(close(effect.marginal_variance.estimate, sigma[a][a]));
        assert!(close(effect.remaining_variance.estimate, remaining[a][a]));
        assert!(close(
            effect.fraction_explained.estimate,
            1.0 - remaining[a][a] / sigma[a][a]
        ));
        for c in 0..3 {
            assert!(close(all.remaining_covariance[a][c], remaining[a][c]));
        }
    }
    // Given nothing, nothing is explained, exactly and with no uncertainty.
    let none = &report.subsets[0];
    for (a, effect) in none.effects.iter().enumerate() {
        assert!(effect.coefficients.is_empty());
        assert!(close(effect.remaining_variance.estimate, sigma[a][a]));
        assert_eq!(effect.fraction_explained.estimate, 0.0);
        assert!(effect.fraction_explained.standard_error.unwrap() < 1e-12);
    }
    // Under the identity covariance: a coordinate's own standard error is one, and the first
    // effect's variance `exp(2 c_00)` has the standard error `2 exp(2 c_00)`.
    for location in &report.locations {
        assert!(close(location.standard_error.unwrap(), 1.0));
    }
    assert_eq!(
        report
            .locations
            .iter()
            .map(|l| l.estimate)
            .collect::<Vec<_>>(),
        x[..3].to_vec()
    );
    assert_eq!(report.covariates[1].mean.estimate, x[4]);
    assert!(close(
        report.covariates[1].mean.standard_error.unwrap(),
        1.0
    ));
    let first = &none.effects[0].marginal_variance;
    assert!(close(first.estimate, math::exp(2.0 * x[5])));
    assert!(close(first.standard_error.unwrap(), 2.0 * first.estimate));
    assert_eq!(
        report.joint_labels,
        vec!["ETA_CL", "ETA_V", "ETA_KA", "WT", "AGE"]
    );
    assert_eq!(report.joint_covariance, sigma);
    assert_eq!(report.value, 12.5);
    assert_eq!(report.stop, "a stop");
    assert_eq!(report.bank_digest, bank.digest.clone().unwrap());
    assert!(report.categorical.is_none());
    assert!(report.redraws.is_empty());
}

/// The report reads each axis's chart for the link it back-transforms through, and refuses a
/// Hessian with no factor.
#[test]
fn the_report_names_each_effects_link_and_refuses_an_indefinite_hessian() {
    let mut bank = bank().clone();
    bank.axes[1].chart = "identity".into();
    bank.axes[2].chart = "logit".into();
    let request = settings(json!({"covariates": [weight()]}));
    let data = frem_data(&bank, &base().population, &request).unwrap();
    let objective = FremObjective::new(&bank, &data);
    let n = objective.dimension();
    assert_eq!(n, 3 + 1 + 10);
    let x = perturbed(&objective);
    let report = frem_report(
        &objective,
        &request,
        &x,
        &identity_evaluation(n),
        String::new(),
    )
    .unwrap();
    // One covariate: no "all" subset beside its own.
    assert_eq!(report.subsets.len(), 2);
    let links: Vec<_> = report.subsets[1]
        .effects
        .iter()
        .map(|e| e.link.clone())
        .collect();
    assert_eq!(
        links,
        vec![
            FremParameterLink::Log {
                individual: "CL_i".into(),
                theta: "CL".into()
            },
            FremParameterLink::Identity {
                individual: "V_i".into(),
                theta: "V".into()
            },
            FremParameterLink::Unrecognized
        ]
    );
    let mut indefinite = identity_evaluation(n);
    indefinite.hessian[4][4] = -1.0;
    let why = frem_report(&objective, &request, &x, &indefinite, String::new())
        .unwrap_err()
        .to_string();
    assert!(
        why.contains("FREM on the bank: the Hessian at the fit is not positive definite"),
        "{why}"
    );
}

/// The categorical report: each cell's probability from the logits, and its shift of every
/// individual parameter given no numeric covariate (`delta_phi`) and given all of them
/// (`delta_phi - B delta_z`), with the coordinates named for their cell.
#[test]
fn the_categorical_report_gives_each_cells_probability_and_conditional_shifts() {
    let bank = bank();
    let population = sex_population();
    let request = settings(json!({"covariates": [weight()],
        "categorical": [{"covariate": "SEX", "reference": "F"}], "minimum_cell_subjects": 2}));
    let mut data = frem_data(bank, population, &request).unwrap();
    // One subject of the second cell without its weight.
    assert_eq!(data.cell_of[2], 1);
    data.z[2][0] = None;
    let objective = FremObjective::new(bank, &data);
    let n = objective.dimension();
    assert_eq!(n, 19);
    let labels = objective.labels();
    assert_eq!(labels.len(), n);
    assert_eq!(labels[..4], ["log_CL", "log_V", "log_Ka", "frem_mean_WT"]);
    assert_eq!(labels[4], "frem_joint_log_cholesky_0_0");
    assert_eq!(labels[5], "frem_joint_log_cholesky_1_0");
    assert_eq!(labels[13], "frem_joint_log_cholesky_3_3");
    assert_eq!(
        labels[14..],
        [
            "frem_shift_M_log_CL",
            "frem_shift_M_log_V",
            "frem_shift_M_log_Ka",
            "frem_shift_M_WT",
            "frem_cell_logit_M"
        ]
    );
    let x = perturbed(&objective);
    let (shift_z, logit) = (x[17], x[18]);
    let sigma = objective.covariance(&x).unwrap();
    let b: Vec<f64> = (0..3).map(|a| sigma[a][3] / sigma[3][3]).collect();
    // A subject of the second cell with its weight: both means shifted.
    assert_eq!(data.cell_of[1], 1);
    let (mu, lower) = objective.subject_gaussian(&x, 1).unwrap();
    for a in 0..3 {
        let expected = x[a] + x[14 + a] + b[a] * (data.z[1][0].unwrap() - x[3] - shift_z);
        assert!(close(mu[a], expected), "{} {expected}", mu[a]);
    }
    assert!(close(
        lower[0][0] * lower[0][0],
        sigma[0][0] - b[0] * sigma[3][0]
    ));
    // The one without: its cell's shift of the parameters alone, under the response block.
    let (mu, lower) = objective.subject_gaussian(&x, 2).unwrap();
    for a in 0..3 {
        assert!(close(mu[a], x[a] + x[14 + a]));
    }
    assert!(close(lower[0][0], math::exp(x[4])));
    assert!(close(lower[1][0], x[5]));
    // A subject of the reference cell has no shift.
    assert_eq!(data.cell_of[0], 0);
    let (mu, _) = objective.subject_gaussian(&x, 0).unwrap();
    for a in 0..3 {
        assert!(close(mu[a], x[a] + b[a] * (data.z[0][0].unwrap() - x[3])));
    }
    let report = frem_report(
        &objective,
        &request,
        &x,
        &identity_evaluation(n),
        String::new(),
    )
    .unwrap();
    let categorical = report.categorical.as_ref().unwrap();
    assert_eq!(categorical.covariates, vec!["SEX"]);
    let share = math::exp(logit) / (1.0 + math::exp(logit));
    let cells = &categorical.cells;
    assert_eq!(cells.len(), 2);
    assert_eq!(
        (cells[0].levels.clone(), cells[0].subjects),
        (vec!["F".to_string()], 4)
    );
    assert_eq!(
        (cells[1].levels.clone(), cells[1].subjects),
        (vec!["M".to_string()], 4)
    );
    assert!(close(cells[0].probability.estimate, 1.0 - share));
    assert!(close(cells[1].probability.estimate, share));
    // The logit is the probability's one coordinate: `dp/da = p (1 - p)`, for either cell.
    for cell in cells {
        assert!(close(
            cell.probability.standard_error.unwrap(),
            share * (1.0 - share)
        ));
    }
    // The non-reference cell, given nothing and given the weight.
    let shifts = &categorical.shifts;
    assert_eq!(shifts.len(), 2);
    assert!(shifts.iter().all(|s| s.levels == ["M"]));
    assert!(shifts[0].subset.is_empty());
    assert_eq!(shifts[1].subset, vec!["WT"]);
    for a in 0..3 {
        assert_eq!(shifts[0].effects[a].estimate, x[14 + a]);
        assert!(close(shifts[0].effects[a].standard_error.unwrap(), 1.0));
        assert!(close(
            shifts[1].effects[a].estimate,
            x[14 + a] - b[a] * shift_z
        ));
        // It moves with its own coordinate, the covariate's shift and `B`'s coordinates.
        assert!(shifts[1].effects[a].standard_error.unwrap() > (1.0 + b[a] * b[a]).sqrt() - 1e-12);
    }
    // The patterns are counted by covariates, over the cells.
    assert_eq!(
        report.patterns,
        vec![(vec![], 1), (vec!["WT".to_string()], 7)]
    );
    // Categorical covariates alone: the cells and their shifts given nothing, no numeric subset.
    let alone = settings(json!({"covariates": [],
        "categorical": [{"covariate": "SEX", "reference": "M"}], "minimum_cell_subjects": 2}));
    let data = frem_data(bank, population, &alone).unwrap();
    assert_eq!(
        data.cells,
        vec![vec!["M".to_string()], vec!["F".to_string()]]
    );
    let objective = FremObjective::new(bank, &data);
    // Locations, the response factor, one cell's three shifts and its logit.
    assert_eq!(objective.dimension(), 3 + 6 + 3 + 1);
    let x = perturbed(&objective);
    let report = frem_report(
        &objective,
        &alone,
        &x,
        &identity_evaluation(13),
        String::new(),
    )
    .unwrap();
    let categorical = report.categorical.unwrap();
    assert_eq!(categorical.shifts.len(), 1);
    assert_eq!(categorical.shifts[0].levels, ["F"]);
    assert_eq!(
        categorical.shifts[0]
            .effects
            .iter()
            .map(|e| e.estimate)
            .collect::<Vec<_>>(),
        x[9..12].to_vec()
    );
    assert_eq!(report.subsets.len(), 1);
    assert!(report.covariates.is_empty());
}

/// A subject with a failed draw has no term (a refit), one below the rule needs augmentation;
/// the exit counts each and names the first in bank order, and a bank with a failed draw has no
/// joint fit however many rounds may follow it.
#[test]
fn a_subject_with_no_term_is_counted_by_its_reason() {
    let request = settings(json!({"covariates": [weight()]}));
    let mut failed = sparse().clone();
    failed.subjects[5].failed = vec![3];
    failed.subjects[5].log_likelihood[3] = None;
    failed.subjects[5].first_failure = Some("the observation term is not a number".into());
    failed.digest = Some(individual_bank_digest(&failed).unwrap());
    let data = frem_data(&failed, &base().population, &request).unwrap();
    let mut objective = FremObjective::new(&failed, &data);
    let x = objective.start();
    let FremExit::Support(exit) = objective.evaluate(&x).unwrap_err() else {
        panic!("a support exit");
    };
    assert_eq!(
        (
            exit.augmentation_required,
            exit.refit_required,
            exit.first_subject
        ),
        (0, 1, 5)
    );
    objective.rule = DrawSupportRule {
        minimum_effective_sample_size: 61.0,
    };
    let FremExit::Support(exit) = objective.evaluate(&x).unwrap_err() else {
        panic!("a support exit");
    };
    assert_eq!(
        (
            exit.augmentation_required,
            exit.refit_required,
            exit.first_subject
        ),
        (7, 1, 0)
    );
    // The start has no value: there is no fit, and no point to redraw at.
    let objective = FremObjective::new(&failed, &data);
    let (_, at, blocked) = fit_frem(&objective, &x, 50).unwrap_err();
    assert!(at.is_none());
    assert!(blocked.is_empty());
    let why = run_frem(&inputs(), &failed, &request, 8)
        .unwrap_err()
        .to_string();
    assert!(
        why.contains("FREM on the bank has no fit:") && why.ends_with("(after 0 redraw round(s))"),
        "{why}"
    );
}

/// A fit out of iterations is a fit only where its remaining predicted decrease is negligible;
/// otherwise it is named with that decrease, or with a Hessian that has no factor, and carries
/// where it stopped.
#[test]
fn a_fit_out_of_iterations_is_named_by_what_is_left_of_it() {
    let bank = bank();
    let request = settings(json!({"covariates": [weight()]}));
    let data = frem_data(bank, &base().population, &request).unwrap();
    let objective = FremObjective::new(bank, &data);
    let start = objective.start();
    let (x, at, stop) = fit_frem(&objective, &start, 200).expect("the joint fit");
    assert!(!stop.contains("MaxIterations"), "{stop}");
    let (why, stopped, _) = fit_frem(&objective, &start, 1).unwrap_err();
    assert_eq!(
        why,
        "not stationary: MaxIterations where the Hessian is not positive definite"
    );
    // Where it stopped is inside support, no higher than the start, and has no factor there.
    let stopped = stopped.unwrap();
    let there = objective.evaluate(&stopped).unwrap();
    assert!(there.value <= objective.evaluate(&start).unwrap().value);
    assert!(mantra_model::cholesky(&there.hessian).is_err());
    let (why, stopped, _) = fit_frem(&objective, &start, 3).unwrap_err();
    assert!(
        why.starts_with("not stationary: MaxIterations with a Newton decrement of ")
            && why.ends_with(" nats"),
        "{why}"
    );
    assert!(objective.evaluate(&stopped.unwrap()).unwrap().value > at.value);
    // The first budget that ends within the tolerance of a stationary point is a fit, named by
    // its budget and its decrement, at the converged fit's point.
    let near = (4..40)
        .find_map(|budget| fit_frem(&objective, &start, budget).ok())
        .expect("a budget that reaches the fit");
    assert!(
        near.2.starts_with("MaxIterations, Newton decrement "),
        "{}",
        near.2
    );
    assert!((near.1.value - at.value).abs() < 1e-5);
    for (a, b) in near.0.iter().zip(&x) {
        assert!((a - b).abs() < 1e-2, "{a} {b}");
    }
}

/// A joint fit that leaves subjects' support is followed: the subjects that blocked it are
/// redrawn at their posteriors under the joint model and the fit continues on the redrawn bank;
/// with no round allowed it is a named failure.
#[test]
fn a_joint_fit_that_leaves_support_is_followed_through_a_redraw() {
    let bank = sparse();
    let request = settings(json!({"covariates": [weight()]}));
    let why = run_frem(&inputs(), bank, &request, 0)
        .unwrap_err()
        .to_string();
    assert!(
        why.contains("FREM on the bank has no fit: not stationary:")
            && why.ends_with("(after 0 redraw round(s))"),
        "{why}"
    );
    let report = run_frem(&inputs(), bank, &request, 4).unwrap();
    assert!(!report.redraws.is_empty());
    for (k, round) in report.redraws.iter().enumerate() {
        assert_eq!(round.round, k + 1);
        assert!(!round.subjects.is_empty());
        for subject in &round.subjects {
            assert!(bank.subjects.iter().any(|s| s.subject == *subject));
        }
    }
    // The report is of the last round's bank, not the bank as drawn.
    assert_eq!(
        report.redraws.last().unwrap().bank_digest,
        report.bank_digest
    );
    assert_ne!(report.bank_digest, bank.digest.clone().unwrap());
    assert!(!report.stop.contains("not stationary"));
    // The covariate's own moments do not depend on the draws: the sample's, as on any bank.
    let z: Vec<f64> = (0..8)
        .map(|i| math::ln(support::covariates(i).0 / 70.0))
        .collect();
    let mean = z.iter().sum::<f64>() / 8.0;
    let variance = z.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / 8.0;
    assert!((report.covariates[0].mean.estimate - mean).abs() < 1e-5);
    assert!((report.joint_covariance[3][3] - variance).abs() < 1e-5);
    // And the same at eight threads.
    let eight = RuntimePolicy {
        num_threads: Some(8),
        ..RuntimePolicy::default()
    };
    let base = base();
    let again = run_frem(
        &BankInputs {
            package: &base.package,
            fit: (&base.fit).into(),
            population: &base.population,
            policy: &eight,
            parent: None,
        },
        bank,
        &request,
        4,
    )
    .unwrap();
    assert_eq!(
        serde_json::to_string(&report).unwrap(),
        serde_json::to_string(&again).unwrap()
    );
}

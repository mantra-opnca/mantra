//! Issue #318: the missing-covariate rules of a covariate structure search
//! (`covariate_search::missing`): the rule's validation, EM for the multivariate normal with
//! missing values, the covariate model and the quadrature nodes a marginalizing rule gives each
//! lacking subject, each refusal by name, and the population written with filled values.

mod covariate_search_common;

use std::collections::{BTreeMap, BTreeSet};

use covariate_search_common::{all, categorical, numeric, population};
use mantra_data::{EventKind, MissingnessDeclaration, SegmentedPopulation, SeriesValue};
use mantra_screening::covariate_search::missing::{
    em_multivariate_normal, filled_population, marginalize, CovariateTransform, MissingCovariates,
    SubjectNode,
};
use mantra_types::math;
use serde_json::json;

fn names(n: usize) -> Vec<String> {
    (0..n).map(|i| format!("s{i}")).collect()
}

fn numbers(values: &[Option<f64>]) -> Vec<Option<SeriesValue>> {
    values.iter().map(|v| v.map(SeriesValue::Number)).collect()
}

fn levels(values: &[Option<&str>]) -> Vec<Option<SeriesValue>> {
    values
        .iter()
        .map(|v| v.map(|l| SeriesValue::Level(l.into())))
        .collect()
}

fn number(node: &SubjectNode, covariate: &str) -> f64 {
    match &node.values[covariate] {
        SeriesValue::Number(x) => *x,
        other => panic!("`{covariate}` is {other:?} at a node"),
    }
}

fn level<'a>(node: &'a SubjectNode, covariate: &str) -> &'a str {
    match &node.values[covariate] {
        SeriesValue::Level(l) => l,
        other => panic!("`{covariate}` is {other:?} at a node"),
    }
}

fn error_of<T>(result: mantra_types::Result<T>) -> String {
    match result {
        Ok(_) => panic!("expected a refusal"),
        Err(error) => error.to_string(),
    }
}

/// A rule is named as the request spells it, and a marginalizing rule with no node, no node
/// allowance, no EM iteration or a tolerance that is not a positive number is refused.
#[test]
fn a_rule_is_named_and_a_marginalizing_rule_is_validated() {
    let parse =
        |value: serde_json::Value| serde_json::from_value::<MissingCovariates>(value).unwrap();
    let refuse = parse(json!({"rule": "refuse"}));
    let reference = parse(json!({"rule": "reference", "values": {"WT": 70.0, "SEX": "F"}}));
    let marginal = parse(json!({"rule": "marginalize"}));
    assert_eq!(
        [refuse.name(), reference.name(), marginal.name()],
        ["refuse", "reference", "marginalize"]
    );
    assert!(refuse.is_refuse() && !reference.is_refuse() && !marginal.is_refuse());
    for rule in [&refuse, &reference, &marginal] {
        rule.validate().unwrap();
    }
    for field in ["nodes_per_dimension", "max_nodes", "em_max_iterations"] {
        let rule = parse(json!({"rule": "marginalize", field: 0}));
        let error = error_of(rule.validate());
        assert!(
            error.contains(
                "at least one node per dimension, one node per subject and one EM iteration"
            ),
            "{field}: {error}"
        );
    }
    for (tolerance, shown) in [(0.0, "0"), (-1e-8, "-0.00000001"), (f64::NAN, "NaN")] {
        let rule = MissingCovariates::Marginalize {
            transforms: BTreeMap::new(),
            nodes_per_dimension: 5,
            max_nodes: 625,
            em_tolerance: tolerance,
            em_max_iterations: 10,
        };
        let error = error_of(rule.validate());
        assert!(
            error.contains(&format!("the EM tolerance must be positive, not {shown}")),
            "{error}"
        );
    }
    let infinite = MissingCovariates::Marginalize {
        transforms: BTreeMap::new(),
        nodes_per_dimension: 5,
        max_nodes: 625,
        em_tolerance: f64::INFINITY,
        em_max_iterations: 10,
    };
    assert!(error_of(infinite.validate()).contains("must be positive, not inf"));
}

/// A covariate's distribution needs two observed values and some spread among them; the refusal
/// names the covariate's position in the model and what it found.
#[test]
fn em_refuses_a_covariate_with_too_few_values_or_no_spread() {
    let few = vec![
        vec![Some(1.0), Some(4.0)],
        vec![Some(2.0), None],
        vec![Some(3.0), None],
    ];
    let error = error_of(em_multivariate_normal(&few, 1e-10, 100));
    assert!(
        error.contains(
            "covariate_too_few_values: covariate 1 of the covariate model has 1 observed value(s)"
        ),
        "{error}"
    );
    let flat = vec![
        vec![Some(5.0), Some(1.0)],
        vec![Some(5.0), Some(2.0)],
        vec![Some(5.0), Some(4.0)],
    ];
    let error = error_of(em_multivariate_normal(&flat, 1e-10, 100));
    assert!(
        error.contains("covariate_no_spread: covariate 0 of the covariate model has no spread"),
        "{error}"
    );
}

fn monotone_rows() -> Vec<Vec<Option<f64>>> {
    (0..24)
        .map(|i| {
            let x = ((i * 5) % 11) as f64;
            let y = 1.0 + 0.7 * x + (((i * 3) % 7) as f64 - 3.0) / 2.0;
            vec![Some(x), (i % 3 != 0).then_some(y)]
        })
        .collect()
}

/// EM that runs out of iterations says so: the iterations it took are its budget, it is not
/// converged, and the change it reports is the last iteration's, above the tolerance. Given the
/// budget, the same data converge to another point with a change within it.
#[test]
fn em_that_exhausts_its_budget_is_not_converged() {
    let rows = monotone_rows();
    let (mean, covariance, iterations, converged, change) =
        em_multivariate_normal(&rows, 1e-12, 1).unwrap();
    assert_eq!((iterations, converged), (1, false));
    assert!(change.is_finite() && change > 1e-12, "{change}");
    // One step from the available-case start: the first covariate is complete, so its mean is
    // already the sample's; the covariance has gained an off-diagonal entry.
    let mx = rows.iter().map(|r| r[0].unwrap()).sum::<f64>() / rows.len() as f64;
    assert!((mean[0] - mx).abs() < 1e-12);
    assert_eq!(covariance[0][1], covariance[1][0]);
    let (settled_mean, settled, taken, converged, last) =
        em_multivariate_normal(&rows, 1e-12, 10_000).unwrap();
    assert!(converged && taken > 1 && last <= 1e-12, "{taken} {last}");
    assert!((settled[0][1] - covariance[0][1]).abs() > 1e-6);
    assert!((settled_mean[1] - mean[1]).abs() > 1e-9);
    // A budget of exactly the iterations taken converges; one less does not.
    let (_, _, again, converged, _) = em_multivariate_normal(&rows, 1e-12, taken).unwrap();
    assert!(converged && again == taken);
    let (_, _, short, converged, _) = em_multivariate_normal(&rows, 1e-12, taken - 1).unwrap();
    assert!(!converged && short == taken - 1);
}

/// A row with nothing observed carries no information: the estimate is the complete rows'
/// sample moments (divisor their count), as if the row were not there.
#[test]
fn em_reads_nothing_from_a_row_with_no_value() {
    let complete: Vec<Vec<Option<f64>>> = (0..15)
        .map(|i| {
            let x = ((i * 4) % 9) as f64;
            vec![Some(x), Some(2.0 - 0.5 * x + ((i * 5) % 4) as f64)]
        })
        .collect();
    let mut rows = complete.clone();
    rows.insert(4, vec![None, None]);
    rows.push(vec![None, None]);
    let (mean, covariance, _, converged, _) = em_multivariate_normal(&rows, 1e-13, 10_000).unwrap();
    assert!(converged);
    let n = complete.len() as f64;
    let m: Vec<f64> = (0..2)
        .map(|j| complete.iter().map(|r| r[j].unwrap()).sum::<f64>() / n)
        .collect();
    for a in 0..2 {
        assert!((mean[a] - m[a]).abs() < 1e-9, "{} vs {}", mean[a], m[a]);
        for b in 0..2 {
            let c = complete
                .iter()
                .map(|r| (r[a].unwrap() - m[a]) * (r[b].unwrap() - m[b]))
                .sum::<f64>()
                / n;
            assert!((covariance[a][b] - c).abs() < 1e-8, "{a}{b}");
        }
    }
}

/// Two covariates that are one (the second twice the first) have a singular covariance: a row
/// observing both and lacking a third cannot be conditioned on them, and EM fails by name.
#[test]
fn em_fails_by_name_where_the_observed_covariates_are_collinear() {
    let rows: Vec<Vec<Option<f64>>> = (0..12)
        .map(|i| {
            let x = ((i * 5) % 7) as f64;
            let z = ((i * 3) % 5) as f64 + 0.25 * x;
            vec![Some(x), Some(2.0 * x), (i % 4 != 1).then_some(z)]
        })
        .collect();
    let error = error_of(em_multivariate_normal(&rows, 1e-10, 100));
    assert!(
        error.contains(
            "the covariate model's covariance over the observed covariates is not positive \
             definite"
        ),
        "{error}"
    );
}

/// A categorical covariate takes its observed level frequencies, and a subject lacking it one
/// node per level weighted by them; with no continuous covariate there is no EM to run.
#[test]
fn a_lacking_categorical_covariate_gets_one_node_per_level_at_its_frequency() {
    let values = BTreeMap::from([(
        "SEX".to_string(),
        levels(&[
            Some("M"),
            Some("F"),
            None,
            Some("M"),
            Some("M"),
            None,
            Some("F"),
            Some("M"),
            Some("M"),
            Some("M"),
        ]),
    )]);
    let marginal = marginalize(&values, &BTreeMap::new(), 5, 625, 1e-10, 100, &names(10)).unwrap();
    let model = &marginal.model;
    assert!(model.continuous.is_empty() && model.mean.is_empty() && model.covariance.is_empty());
    assert_eq!((model.em_iterations, model.em_converged), (0, true));
    assert_eq!(model.em_change, 0.0);
    assert_eq!(model.categorical.len(), 1);
    assert_eq!(model.categorical[0].covariate, "SEX");
    // Six of the eight observed are `M`; levels in sorted order.
    assert_eq!(
        model.categorical[0].levels,
        [("F".to_string(), 0.25), ("M".to_string(), 0.75)]
    );
    assert_eq!((model.subjects_marginalized, model.nodes), (2, 4));
    assert_eq!(marginal.nodes.keys().copied().collect::<Vec<_>>(), [2, 5]);
    for nodes in marginal.nodes.values() {
        let read: Vec<(&str, f64)> = nodes.iter().map(|n| (level(n, "SEX"), n.weight)).collect();
        assert_eq!(read, [("F", 0.25), ("M", 0.75)]);
        assert!(nodes.iter().all(|n| n.values.len() == 1));
    }
}

/// A subject lacking a continuous and a categorical covariate gets the product of the two rules:
/// the Gauss-Hermite nodes of the conditional Gaussian on the declared log scale, each at every
/// level, the weights multiplied. Read over the levels, the continuous nodes carry the model's
/// log-scale mean and variance; read over the continuous nodes, the levels their frequencies.
#[test]
fn a_subject_lacking_both_kinds_gets_the_product_of_their_nodes() {
    let weights = [48.0, 55.0, 61.0, 70.0, 77.0, 83.0, 96.0, 110.0];
    let mut wt: Vec<Option<f64>> = weights.iter().copied().map(Some).collect();
    wt.push(None);
    wt.push(None);
    let sex = levels(&[
        Some("F"),
        Some("M"),
        Some("M"),
        Some("M"),
        Some("F"),
        Some("M"),
        Some("M"),
        Some("M"),
        None,
        Some("F"),
    ]);
    let values = BTreeMap::from([("SEX".to_string(), sex), ("WT".to_string(), numbers(&wt))]);
    let transforms = BTreeMap::from([("WT".to_string(), CovariateTransform::Log)]);
    let marginal = marginalize(&values, &transforms, 3, 6, 1e-12, 1000, &names(10)).unwrap();
    let model = &marginal.model;
    assert_eq!(model.continuous, ["WT"]);
    assert_eq!(model.transforms, [CovariateTransform::Log]);
    let logs: Vec<f64> = weights.iter().map(|w| math::ln(*w)).collect();
    let mean = logs.iter().sum::<f64>() / 8.0;
    let variance = logs.iter().map(|l| (l - mean).powi(2)).sum::<f64>() / 8.0;
    assert!((model.mean[0] - mean).abs() < 1e-10);
    assert!((model.covariance[0][0] - variance).abs() < 1e-10);
    assert!(model.em_converged);
    // Three of the nine observed are `F`.
    let frequencies = &model.categorical[0].levels;
    assert_eq!(frequencies[0].0, "F");
    assert!((frequencies[0].1 - 3.0 / 9.0).abs() < 1e-15);
    assert!((frequencies[1].1 - 6.0 / 9.0).abs() < 1e-15);
    assert_eq!((model.subjects_marginalized, model.nodes), (2, 9));

    // Subject 8 lacks both: three nodes by two levels.
    let both = &marginal.nodes[&8];
    assert_eq!(both.len(), 6);
    assert!((both.iter().map(|n| n.weight).sum::<f64>() - 1.0).abs() < 1e-14);
    let on_log = |nodes: &[SubjectNode]| -> (f64, f64) {
        let m: f64 = nodes
            .iter()
            .map(|n| n.weight * math::ln(number(n, "WT")))
            .sum();
        let v: f64 = nodes
            .iter()
            .map(|n| n.weight * (math::ln(number(n, "WT")) - m).powi(2))
            .sum();
        (m, v)
    };
    let (m, v) = on_log(both);
    assert!((m - mean).abs() < 1e-10, "{m} vs {mean}");
    assert!((v - variance).abs() < 1e-10, "{v} vs {variance}");
    let female: f64 = both
        .iter()
        .filter(|n| level(n, "SEX") == "F")
        .map(|n| n.weight)
        .sum();
    assert!((female - 3.0 / 9.0).abs() < 1e-14);
    // The levels vary fastest, and a node's weight is the product of its two parts.
    assert_eq!((level(&both[0], "SEX"), level(&both[1], "SEX")), ("F", "M"));
    assert_eq!(number(&both[0], "WT"), number(&both[1], "WT"));
    assert!((both[1].weight - 2.0 * both[0].weight).abs() < 1e-15);
    assert!(number(&both[0], "WT") < number(&both[2], "WT"));
    // The middle node is the log-scale mean itself: the geometric mean of the weights.
    assert!((number(&both[2], "WT") - math::exp(mean)).abs() < 1e-9);

    // Subject 9 lacks the weight alone: three nodes, no level among their values.
    let weight_only = &marginal.nodes[&9];
    assert_eq!(weight_only.len(), 3);
    assert!(weight_only.iter().all(|n| !n.values.contains_key("SEX")));
    let (m, v) = on_log(weight_only);
    assert!((m - mean).abs() < 1e-10 && (v - variance).abs() < 1e-10);
    // The three-point rule's weights: 1/6, 2/3, 1/6.
    assert!((weight_only[0].weight - 1.0 / 6.0).abs() < 1e-12);
    assert!((weight_only[1].weight - 2.0 / 3.0).abs() < 1e-12);

    // One node fewer than subject 8 needs is a refusal that names it and the count.
    let error =
        error_of(marginalize(&values, &transforms, 3, 5, 1e-12, 1000, &names(10)).map(|_| ()));
    assert!(
        error.contains(
            "missing_too_many_nodes: subject s8 lacks 1 continuous and 1 categorical \
             covariate(s), 6 nodes, more than max_nodes 5"
        ),
        "{error}"
    );
}

/// What the covariate model cannot read is refused by name: a covariate carrying numbers and
/// levels, a transform declared for a covariate that is not continuous, and a value outside the
/// log transform's domain, with its subject.
#[test]
fn the_covariate_model_refuses_what_it_cannot_read() {
    let run = |values: BTreeMap<String, Vec<Option<SeriesValue>>>,
               transforms: BTreeMap<String, CovariateTransform>| {
        let n = values.values().next().unwrap().len();
        error_of(marginalize(&values, &transforms, 5, 625, 1e-10, 100, &names(n)).map(|_| ()))
    };
    let mixed = vec![
        Some(SeriesValue::Number(1.0)),
        Some(SeriesValue::Level("high".into())),
        None,
    ];
    let error = run(BTreeMap::from([("X".to_string(), mixed)]), BTreeMap::new());
    assert!(
        error.contains("covariate_mixed_values: `X` carries both numbers and levels"),
        "{error}"
    );
    let sex = levels(&[Some("F"), Some("M"), None]);
    let wt = numbers(&[Some(50.0), Some(60.0), Some(70.0)]);
    for name in ["SEX", "AGE"] {
        let error = run(
            BTreeMap::from([
                ("SEX".to_string(), sex.clone()),
                ("WT".to_string(), wt.clone()),
            ]),
            BTreeMap::from([(name.to_string(), CovariateTransform::Log)]),
        );
        assert!(
            error.contains(&format!(
                "a transform is declared for `{name}`, which is not a continuous covariate"
            )),
            "{error}"
        );
    }
    let shifted = numbers(&[Some(2.0), Some(1.0), Some(-1.5), None]);
    let error = run(
        BTreeMap::from([("SHIFT".to_string(), shifted.clone())]),
        BTreeMap::from([("SHIFT".to_string(), CovariateTransform::Log)]),
    );
    assert!(
        error.contains(
            "covariate_outside_transform: `SHIFT` is -1.5 for subject s2, outside its log \
             transform's domain"
        ),
        "{error}"
    );
    // On its own scale the same covariate is modelled, the lacking subject given its nodes.
    let marginal = marginalize(
        &BTreeMap::from([("SHIFT".to_string(), shifted)]),
        &BTreeMap::new(),
        5,
        625,
        1e-10,
        100,
        &names(4),
    )
    .unwrap();
    assert_eq!(marginal.model.transforms, [CovariateTransform::Identity]);
    assert!((marginal.model.mean[0] - 0.5).abs() < 1e-12);
    assert_eq!(marginal.nodes[&3].len(), 5);
}

/// Two covariates that are one (the second twice the first in every row that has them) have no
/// distribution given each other, so a subject lacking both has no Gauss-Hermite rule. EM starts
/// from independent covariates and approaches the singular estimate geometrically: stopped at a
/// working tolerance it would still hand that subject nodes. The pair is refused by name before
/// EM runs, at any tolerance.
#[test]
fn collinear_covariates_are_refused_by_name_at_any_em_tolerance() {
    let a: Vec<Option<f64>> = (0..12).map(|i| Some(((i * 5) % 7) as f64)).collect();
    let b: Vec<Option<f64>> = (0..12)
        .map(|i| (i != 6).then_some(((i * 3) % 5) as f64 + 0.5 * ((i * 5) % 7) as f64))
        .collect();
    let c: Vec<Option<f64>> = b.iter().map(|v| v.map(|x| 2.0 * x)).collect();
    let values = BTreeMap::from([
        ("A".to_string(), numbers(&a)),
        ("B".to_string(), numbers(&b)),
        ("C".to_string(), numbers(&c)),
    ]);
    for tolerance in [1e-6, 1e-18] {
        let error = error_of(
            marginalize(
                &values,
                &BTreeMap::new(),
                3,
                625,
                tolerance,
                200,
                &names(12),
            )
            .map(|_| ()),
        );
        assert!(
            error.contains(
                "covariates_collinear: `B` and `C` are collinear on the 11 subject(s) that have \
                 both"
            ),
            "{error}"
        );
    }
}

/// Collinearity is decided on the subjects that have both covariates only where there are at
/// least three of them: two points always lie on a line, so a pair seen together on two
/// subjects is modelled, while the same pair seen on a third subject on that line is refused.
#[test]
fn a_pair_seen_together_on_fewer_than_three_subjects_is_not_tested_for_collinearity() {
    let a = numbers(&[Some(1.0), Some(2.0), Some(3.0), Some(4.0), None, None]);
    let two = numbers(&[None, None, Some(6.0), Some(8.0), Some(20.0), Some(35.0)]);
    let marginal = marginalize(
        &BTreeMap::from([("A".to_string(), a.clone()), ("B".to_string(), two)]),
        &BTreeMap::new(),
        3,
        625,
        1e-10,
        500,
        &names(6),
    )
    .unwrap();
    assert_eq!(marginal.model.continuous, ["A", "B"]);
    // Every subject lacks one of the two and carries its own nodes.
    assert_eq!(marginal.model.subjects_marginalized, 4);
    assert_eq!(
        marginal.nodes.keys().copied().collect::<Vec<_>>(),
        [0, 1, 4, 5]
    );
    let three = numbers(&[
        None,
        Some(4.0),
        Some(6.0),
        Some(8.0),
        Some(20.0),
        Some(35.0),
    ]);
    let error = error_of(
        marginalize(
            &BTreeMap::from([("A".to_string(), a), ("B".to_string(), three)]),
            &BTreeMap::new(),
            3,
            625,
            1e-10,
            500,
            &names(6),
        )
        .map(|_| ()),
    );
    assert!(
        error.contains(
            "covariates_collinear: `A` and `B` are collinear on the 3 subject(s) that have both"
        ),
        "{error}"
    );
}

const WT: [f64; 4] = [50.0, 60.0, 70.0, 80.0];

/// Four subjects; `s1` lacks `WT` (a record with the missing state), `s3` lacks `SEX`.
fn events() -> SegmentedPopulation {
    let mut wt = all(&WT);
    wt[1] = None;
    population(
        4,
        &[
            numeric("WT", Some(1.0), &wt),
            categorical("SEX", &["F", "M"], &[Some("F"), Some("M"), Some("M"), None]),
            numeric("AGE", None, &all(&[30.0, 40.0, 50.0, 60.0])),
        ],
        &[],
    )
}

fn covariate_records(
    population: &SegmentedPopulation,
    subject: &str,
) -> Vec<(String, Option<SeriesValue>, Option<String>)> {
    population
        .subjects
        .iter()
        .find(|s| s.subject.0 == subject)
        .unwrap()
        .events
        .iter()
        .filter_map(|record| match &record.event {
            EventKind::CovariateValue {
                covariate,
                value,
                missing,
            } => Some((covariate.clone(), value.clone(), missing.clone())),
            _ => None,
        })
        .collect()
}

fn missingness<'a>(
    population: &'a SegmentedPopulation,
    covariate: &str,
) -> &'a MissingnessDeclaration {
    &population
        .declarations
        .covariates
        .iter()
        .find(|c| c.id == covariate)
        .unwrap()
        .missingness
}

/// Filling writes each value into the subject's record of the covariate and clears its missing
/// state; with every subject kept, a filled covariate's declaration then admits no missing
/// state, and one nobody filled keeps its own.
#[test]
fn filling_writes_values_into_the_records_and_closes_the_declaration() {
    let population = events();
    assert_eq!(
        covariate_records(&population, "s1")[0],
        ("WT".to_string(), None, Some("not_recorded".to_string()))
    );
    let fills = BTreeMap::from([(
        "s1".to_string(),
        BTreeMap::from([("WT".to_string(), SeriesValue::Number(64.5))]),
    )]);
    let filled = filled_population(&population, &fills, None).unwrap();
    assert_eq!(filled.subjects.len(), 4);
    assert_eq!(filled.total_records, population.total_records);
    assert_eq!(
        covariate_records(&filled, "s1"),
        [
            ("WT".to_string(), Some(SeriesValue::Number(64.5)), None),
            (
                "SEX".to_string(),
                Some(SeriesValue::Level("M".into())),
                None
            ),
            ("AGE".to_string(), Some(SeriesValue::Number(40.0)), None),
        ]
    );
    // The other subjects' records are as they were.
    for subject in ["s0", "s2", "s3"] {
        assert_eq!(
            covariate_records(&filled, subject),
            covariate_records(&population, subject)
        );
    }
    assert_eq!(
        *missingness(&filled, "WT"),
        MissingnessDeclaration::Forbidden
    );
    assert!(matches!(
        missingness(&filled, "SEX"),
        MissingnessDeclaration::ExplicitStates { .. }
    ));
    // The source is untouched.
    assert!(matches!(
        missingness(&population, "WT"),
        MissingnessDeclaration::ExplicitStates { .. }
    ));
}

/// Keeping a subset drops the other subjects and their records. While a kept subject is not
/// filled the declaration still admits its missing state; once every kept subject is, it does
/// not.
#[test]
fn filling_a_kept_subset_closes_the_declaration_only_when_every_kept_subject_is_filled() {
    let population = events();
    let fill = |subjects: &[&str]| -> BTreeMap<String, BTreeMap<String, SeriesValue>> {
        subjects
            .iter()
            .map(|s| {
                (
                    s.to_string(),
                    BTreeMap::from([("SEX".to_string(), SeriesValue::Level("F".into()))]),
                )
            })
            .collect()
    };
    let keep: BTreeSet<String> = ["s2".to_string(), "s3".to_string()].into();
    let partial = filled_population(&population, &fill(&["s3"]), Some(&keep)).unwrap();
    let kept: Vec<&str> = partial
        .subjects
        .iter()
        .map(|s| s.subject.0.as_str())
        .collect();
    assert_eq!(kept, ["s2", "s3"]);
    assert_eq!(
        partial.total_records,
        partial
            .subjects
            .iter()
            .map(|s| s.events.len())
            .sum::<usize>()
    );
    assert!(partial.total_records < population.total_records);
    assert_eq!(
        covariate_records(&partial, "s3")[1],
        (
            "SEX".to_string(),
            Some(SeriesValue::Level("F".into())),
            None
        )
    );
    assert!(matches!(
        missingness(&partial, "SEX"),
        MissingnessDeclaration::ExplicitStates { .. }
    ));
    let every = filled_population(&population, &fill(&["s2", "s3"]), Some(&keep)).unwrap();
    assert_eq!(
        *missingness(&every, "SEX"),
        MissingnessDeclaration::Forbidden
    );
    // `s2` had a level; the fill replaced it.
    assert_eq!(
        covariate_records(&every, "s2")[1],
        (
            "SEX".to_string(),
            Some(SeriesValue::Level("F".into())),
            None
        )
    );
}

/// A subject with no record of the covariate gets one beside its first covariate record, at
/// that record's time; a subject with no covariate record at all has nowhere to write it, and
/// the refusal names the subject and the covariate.
#[test]
fn filling_adds_a_record_beside_the_first_covariate_record_or_refuses() {
    let mut population = events();
    // `s2` loses its weight record, `s0` every covariate record.
    for subject in &mut population.subjects {
        match subject.subject.0.as_str() {
            "s2" => subject.events.retain(|r| {
                !matches!(&r.event, EventKind::CovariateValue { covariate, .. } if covariate == "WT")
            }),
            "s0" => subject
                .events
                .retain(|r| !matches!(r.event, EventKind::CovariateValue { .. })),
            _ => {}
        }
    }
    population.total_records = population.subjects.iter().map(|s| s.events.len()).sum();
    let weight = |subject: &str, value: f64| {
        (
            subject.to_string(),
            BTreeMap::from([("WT".to_string(), SeriesValue::Number(value))]),
        )
    };
    let filled =
        filled_population(&population, &BTreeMap::from([weight("s2", 71.0)]), None).unwrap();
    assert_eq!(filled.total_records, population.total_records + 1);
    // After the first covariate record (SEX), before AGE.
    assert_eq!(
        covariate_records(&filled, "s2"),
        [
            (
                "SEX".to_string(),
                Some(SeriesValue::Level("M".into())),
                None
            ),
            ("WT".to_string(), Some(SeriesValue::Number(71.0)), None),
            ("AGE".to_string(), Some(SeriesValue::Number(50.0)), None),
        ]
    );
    let events = &filled
        .subjects
        .iter()
        .find(|s| s.subject.0 == "s2")
        .unwrap()
        .events;
    let at = events
        .iter()
        .position(|r| matches!(&r.event, EventKind::CovariateValue { covariate, .. } if covariate == "WT"))
        .unwrap();
    assert_eq!(events[at].time, events[at - 1].time);
    assert_eq!(events[at].subject.0, "s2");
    let error = error_of(
        filled_population(&population, &BTreeMap::from([weight("s0", 55.0)]), None).map(|_| ()),
    );
    assert!(
        error.contains("subject s0 carries no covariate record to write `WT` beside"),
        "{error}"
    );
}

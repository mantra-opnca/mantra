//! The exact refit's other paths (issue #318, `docs/postre.md` section 8): a structure holding
//! several selection roles, nested structures ordered by their refitted objective and a selection
//! reversed by a structure of the same size, a structure whose fits fail kept with its failure, a
//! `reference` missing rule read through the imputed population, and a marginalized structure
//! whose FREM construction is refused.

mod support;

use std::sync::OnceLock;

use mantra_data::{EventKind, MissingnessDeclaration, SegmentedPopulation, SeriesValue};
use mantra_model::RuntimePolicy;
use mantra_postre::objective::frozen_nuisance;
use mantra_postre::refit::{refit, RefitInputs, RefitReport, RefitRequest};
use mantra_postre::request::PostreRequest;
use mantra_postre::select::{run_selection, SelectionReport};
use mantra_postre::SurfaceBank;
use serde_json::json;
use support::{base, two_axis_bank};

const ORDER: mantra_types::ReductionOrder = mantra_types::ReductionOrder::OrderedLeftFold;

fn request(second: &str, missing: serde_json::Value) -> PostreRequest {
    let second = match second {
        "AGE" => json!({"individual_parameter": "V_i", "covariate": "AGE",
                        "entry": "multiplicative", "chart": {"kind": "log"},
                        "forms": [{"kind": "linear", "reference": 40.0}]}),
        _ => json!({"individual_parameter": "V_i", "covariate": "WT",
                    "entry": "multiplicative", "chart": {"kind": "log"},
                    "forms": [{"kind": "linear", "reference": 70.0}]}),
    };
    serde_json::from_value(json!({
        "schema_version": "mantra.postre-request/v1alpha1",
        "bank": {"axes": ["CL", "V"], "design": {"kind": "sobol_box", "points_per_scramble": 1,
                 "scrambles": 1, "diagnostic_scrambles": 0, "lower": [0, 0], "upper": [1, 1]},
                 "seed": 1},
        "surface": {"support": {"local_error_max": 1.0, "nearest_distance_multiple": 4.0}},
        "candidates": {"groups": [
            {"individual_parameter": "CL_i", "covariate": "WT", "entry": "multiplicative",
             "chart": {"kind": "log"}, "forms": [{"kind": "linear", "reference": 70.0}]},
            second
        ], "missing": missing},
        "reference": {"arm": {"kind": "gaussian_map", "scale": 0.5, "starts": 1}, "seed": 5,
                      "draws": 100},
        "selection": {"loss_tolerance": 2.0, "probability": 0.8, "folds": 4, "fold_seed": 9,
                      "cv_tolerance": 1.0, "fold_prior_scale": 0.5}
    }))
    .unwrap()
}

fn bank() -> &'static SurfaceBank {
    static BANK: OnceLock<SurfaceBank> = OnceLock::new();
    BANK.get_or_init(two_axis_bank)
}

/// The base population with the weight of the subjects in `missing` (bank order) not recorded.
fn population(missing: &[usize]) -> SegmentedPopulation {
    let mut population = base().population.clone();
    for subject in &mut population.subjects {
        let i = bank()
            .subjects
            .iter()
            .position(|s| *s == subject.subject.0)
            .unwrap();
        for record in &mut subject.events {
            if let EventKind::CovariateValue {
                covariate,
                value,
                missing: state,
            } = &mut record.event
            {
                if covariate == "WT" && missing.contains(&i) {
                    *value = None;
                    *state = Some("unknown".into());
                }
            }
        }
    }
    for declaration in &mut population.declarations.covariates {
        if declaration.id == "WT" && !missing.is_empty() {
            declaration.missingness = MissingnessDeclaration::ExplicitStates {
                states: vec!["unknown".into()],
            };
        }
    }
    population
}

/// The selection with `structure` in it (appended, with no point projection, where the search
/// did not visit it), and its index.
fn index_of(selection: &mut SelectionReport, structure: &[usize]) -> usize {
    let records = &mut selection.selection.structures;
    if let Some(k) = records.iter().position(|r| r.structure == structure) {
        return k;
    }
    let mut record = records[0].clone();
    record.structure = structure.to_vec();
    record.label = selection.dictionary.label(structure);
    record.coefficients = selection.dictionary.columns(structure).len();
    record.point_coefficients = Vec::new();
    records.push(record);
    records.len() - 1
}

/// `selection` naming `selected` in every role and `near` as its near-equivalent structures.
fn naming(
    mut selection: SelectionReport,
    selected: &[usize],
    near: &[&[usize]],
) -> SelectionReport {
    let k = index_of(&mut selection, selected);
    let near: Vec<usize> = near.iter().map(|s| index_of(&mut selection, s)).collect();
    selection.selection.selected = Some(k);
    selection.selection.best_predictive = Some(k);
    selection.selection.full_reference = k;
    selection.selection.near_equivalent = near;
    selection
}

fn refit_on(
    population: &SegmentedPopulation,
    selection: &SelectionReport,
    request: &PostreRequest,
) -> RefitReport {
    let base = base();
    refit(&RefitInputs {
        package: &base.package,
        fit: (&base.fit).into(),
        population,
        policy: &RuntimePolicy::default(),
        bank: bank(),
        selection,
        surface: request.surface.as_ref().unwrap(),
        refit: &RefitRequest::default(),
        threads: Some(1),
    })
    .unwrap()
}

fn complete_selection() -> &'static SelectionReport {
    static SELECTION: OnceLock<SelectionReport> = OnceLock::new();
    SELECTION.get_or_init(|| {
        let base = base();
        run_selection(
            bank(),
            &base.fit.model,
            &base.population,
            &request("AGE", json!({"rule": "refuse"})),
            ORDER,
            Some(1),
        )
        .unwrap()
    })
}

#[test]
fn nested_structures_rank_by_their_refit_and_an_equal_sized_better_one_reverses_the_selection() {
    let request = request("AGE", json!({"rule": "refuse"}));
    assert_eq!(
        serde_json::from_value::<RefitRequest>(json!({})).unwrap(),
        RefitRequest::default()
    );
    let full: &[usize] = &[1, 1];
    let selection = naming(
        complete_selection().clone(),
        full,
        &[&[1, 0], &[0, 1], &[0, 0], full],
    );
    let report = refit_on(&base().population, &selection, &request);
    assert_eq!(report.structures.len(), 4);
    // Three near-equivalent structures hold no other role; the selected one keeps the role too.
    assert_eq!(report.near_equivalent.found, 3);
    assert_eq!(report.near_equivalent.refitted, 3);
    assert_eq!(report.near_equivalent.could_reverse, 3);
    assert_eq!(report.near_equivalent.could_reverse_not_refitted, 0);
    let by = |structure: &[usize]| {
        report
            .structures
            .iter()
            .find(|s| s.structure == structure)
            .unwrap()
    };
    assert_eq!(
        by(full).roles,
        [
            "selected",
            "best_predictive",
            "full_reference",
            "near_equivalent"
        ]
    );
    assert_eq!(by(&[0, 0]).roles, ["near_equivalent"]);
    assert!(by(&[0, 0]).coefficient_ids.is_empty());
    let objective = |structure: &[usize]| by(structure).refit.objective.unwrap();
    for s in &report.structures {
        assert!(s.refit.failure.is_none() && s.frozen_fit.failure.is_none());
        // Authoritative is exactly: converged with a qualified uncertainty report.
        assert_eq!(
            s.authoritative,
            s.refit.converged && s.refit.uncertainty_qualified == Some(true)
        );
    }
    // The base structure's refit is the base fit; every structure nests it and is nested in the
    // full one, so the refits are ordered and the full structure is not reversed.
    assert!(by(&[0, 0]).authoritative);
    assert!((objective(&[0, 0]) - report.base_objective).abs() < 1e-5);
    for one in [[1, 0], [0, 1]] {
        assert!(objective(&one) <= objective(&[0, 0]) + 1e-6);
        assert!(objective(full) <= objective(&one) + 1e-6);
    }
    // The ranking is the converged refits, lowest objective first.
    let mut converged: Vec<_> = report
        .structures
        .iter()
        .filter(|s| s.refit.converged)
        .collect();
    converged.sort_by(|a, b| {
        a.refit
            .objective
            .unwrap()
            .total_cmp(&b.refit.objective.unwrap())
    });
    assert!(converged.len() >= 2);
    assert_eq!(
        report.refit_ranking,
        converged
            .iter()
            .map(|s| s.label.clone())
            .collect::<Vec<_>>()
    );
    assert_eq!(report.refit_ranking.last(), Some(&by(&[0, 0]).label));
    assert!(!report.selection_reversed);
    // A structure the search gave no point projection starts its fits from zero coefficients.
    for s in &report.structures {
        assert_eq!(s.recycled_coefficients.len(), s.coefficient_ids.len());
    }

    // Of the two one-coefficient structures, selecting the one whose refit is higher is reversed
    // by the other; selecting the lower is not.
    let (a, b) = (objective(&[1, 0]), objective(&[0, 1]));
    assert!((a - b).abs() > 1e-6, "{a} against {b}");
    let (worse, better): (&[usize], &[usize]) = if a > b {
        (&[1, 0], &[0, 1])
    } else {
        (&[0, 1], &[1, 0])
    };
    let reversed = refit_on(
        &base().population,
        &naming(complete_selection().clone(), worse, &[better]),
        &request,
    );
    assert!(reversed.selection_reversed);
    assert_eq!(reversed.structures.len(), 2);
    assert_eq!(reversed.structures[0].structure, worse);
    assert_eq!(reversed.structures[0].roles[0], "selected");
    let kept = refit_on(
        &base().population,
        &naming(complete_selection().clone(), better, &[worse]),
        &request,
    );
    assert!(!kept.selection_reversed);
}

#[test]
fn a_structure_whose_fits_fail_is_kept_with_the_failure_and_ranks_nowhere() {
    let request = request("AGE", json!({"rule": "refuse"}));
    let mut selection = naming(complete_selection().clone(), &[1, 0], &[]);
    let k = selection.selection.selected.unwrap();
    selection.selection.structures[k].point_coefficients = Vec::new();
    // The population the structure's package cannot be bound to: it declares no weight.
    let mut bare = base().population.clone();
    bare.declarations.covariates.retain(|c| c.id != "WT");
    for subject in &mut bare.subjects {
        subject.events.retain(|record| {
            !matches!(&record.event, EventKind::CovariateValue { covariate, .. } if covariate == "WT")
        });
    }
    let report = refit_on(&bare, &selection, &request);
    assert_eq!(report.structures.len(), 1);
    let structure = &report.structures[0];
    assert_eq!(structure.recycled_coefficients, vec![0.0]);
    // The bank's own objective needs no population; the exact ones do.
    assert!(structure.recycled_objective.is_some());
    assert_eq!(structure.frozen_objective_at_start, None);
    for (summary, name) in [
        (&structure.frozen_fit, "FrozenNuisanceLaplaceContinuous"),
        (&structure.refit, "LaplaceContinuous"),
    ] {
        assert_eq!(summary.objective_name, name);
        assert_eq!(summary.objective, None);
        assert!(!summary.converged);
        assert_eq!(summary.uncertainty_qualified, None);
        assert!(summary.coefficients.is_empty() && summary.nuisance.is_empty());
        assert!(summary
            .failure
            .as_deref()
            .unwrap()
            .contains("covariate 'WT' is read by the model but the event document declares no"));
    }
    assert!(!structure.authoritative);
    assert!(report.refit_ranking.is_empty());
    assert!(!report.selection_reversed);
}

#[test]
fn a_reference_rule_refits_on_the_population_with_the_imputed_values_written_in() {
    let missing = [0, 7];
    let lacking = population(&missing);
    let request = request("AGE", json!({"rule": "reference"}));
    let selection = run_selection(
        bank(),
        &base().fit.model,
        &lacking,
        &request,
        ORDER,
        Some(1),
    )
    .unwrap();
    let selection = naming(selection, &[1, 0], &[]);
    let report = refit_on(&lacking, &selection, &request);
    let record = report.missing.as_ref().unwrap();
    assert_eq!(record.rule, "reference");
    assert_eq!(record.imputed.len(), 1);
    assert_eq!(record.imputed[0].covariate, "WT");
    assert_eq!(record.imputed[0].subjects, 2);
    assert_eq!(record.imputed[0].value, SeriesValue::Number(70.0));
    let structure = &report.structures[0];
    assert_eq!(structure.marginalized_subjects, None);
    assert!(
        structure.refit.failure.is_none(),
        "{:?}",
        structure.refit.failure
    );
    assert!(structure.refit.converged);
    // The exact objective at the start is the one of the population with those two weights at
    // the reference, built here by hand.
    let mut by_hand = lacking.clone();
    for subject in &mut by_hand.subjects {
        for record in &mut subject.events {
            if let EventKind::CovariateValue {
                covariate,
                value,
                missing,
            } = &mut record.event
            {
                if covariate == "WT" && value.is_none() {
                    *value = Some(SeriesValue::Number(70.0));
                    *missing = None;
                }
            }
        }
    }
    for declaration in &mut by_hand.declarations.covariates {
        declaration.missingness = MissingnessDeclaration::Forbidden;
    }
    let (expected, _) = frozen_nuisance(
        &base().package,
        &base().fit,
        &by_hand,
        &RuntimePolicy::default(),
        &selection.dictionary,
        &structure.structure,
        &structure.recycled_coefficients,
    )
    .unwrap();
    let (found, expected) = (
        structure.frozen_objective_at_start.unwrap(),
        expected.unwrap(),
    );
    assert!(
        (found - expected).abs() < 1e-9,
        "{found} against {expected}"
    );
    // And it is not the complete population's: the two subjects' own weights are not 70.
    let (complete, _) = frozen_nuisance(
        &base().package,
        &base().fit,
        &base().population,
        &RuntimePolicy::default(),
        &selection.dictionary,
        &structure.structure,
        &structure.recycled_coefficients,
    )
    .unwrap();
    assert!(structure.recycled_coefficients[0].abs() > 1e-6);
    assert!((complete.unwrap() - expected).abs() > 1e-9);
}

#[test]
fn a_marginalized_structure_reads_each_covariate_once_and_a_refused_frem_is_named() {
    let missing = [0, 7];
    let lacking = population(&missing);
    let request = request(
        "WT",
        json!({"rule": "marginalize", "transforms": {"WT": "log"}}),
    );
    let selection = run_selection(
        bank(),
        &base().fit.model,
        &lacking,
        &request,
        ORDER,
        Some(1),
    )
    .unwrap();
    // Two groups on the weight: the FREM model declares the covariate once.
    let selection = naming(selection, &[1, 1], &[&[0, 1]]);
    let report = refit_on(&lacking, &selection, &request);
    assert_eq!(report.structures.len(), 2);
    for structure in &report.structures {
        assert_eq!(structure.marginalized_subjects, Some(2));
        assert_eq!(
            structure.refit.objective_name,
            mantra_postre::FREM_JOINT_OBJECTIVE
        );
        assert!(
            structure.refit.failure.is_none(),
            "{:?}",
            structure.refit.failure
        );
        assert!(structure.frozen_objective_at_start.is_some());
        let failure = structure.frozen_fit.failure.as_deref().unwrap();
        assert!(
            failure.starts_with("marginalized_frozen_fit_unavailable: 2 subject(s)"),
            "{failure}"
        );
    }
    // Both FREM refits model the weight alone: the same joint likelihood, never ranked.
    let (a, b) = (
        report.structures[0].refit.objective.unwrap(),
        report.structures[1].refit.objective.unwrap(),
    );
    assert!((a - b).abs() < 1e-6, "{a} against {b}");
    assert!(report.refit_ranking.is_empty());
    assert!(!report.selection_reversed);

    // The same selection against a population in which nobody's weight is recorded.
    let nobody = population(&[0, 1, 2, 3, 4, 5, 6, 7]);
    let refused = refit_on(&nobody, &naming(selection.clone(), &[1, 1], &[]), &request);
    let structure = &refused.structures[0];
    assert_eq!(
        structure.refit.failure.as_deref(),
        Some(
            "the FREM construction was refused: validation error: covariate WT is observed in 0 \
             subject(s); its distribution cannot be estimated"
        )
    );
    assert_eq!(
        structure.refit.objective_name,
        mantra_postre::FREM_JOINT_OBJECTIVE
    );
    assert_eq!(structure.refit.objective, None);
    assert!(!structure.authoritative);
}

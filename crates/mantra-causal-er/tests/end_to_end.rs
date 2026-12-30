//! `mantra_causal_er::run` on the committed fixtures: the exposure bridge against the closed form
//! of the fitted one-compartment model, the person-interval table against the event document,
//! thread invariance, and refusals.

mod support;

use mantra_causal_er::exposure::{modes_of, ExposureModel};
use mantra_causal_er::table::build;
use mantra_causal_er::{run, CensoringDeclaration, IntervalGrid};
use mantra_data::EventKind;
use mantra_fit::compile_fitted_plan;
use mantra_model::RuntimePolicy;
use mantra_types::math;
use std::collections::BTreeMap;

fn parameter(fit: &mantra_fit::FitResult, id: &str) -> f64 {
    fit.model
        .parameters
        .iter()
        .find(|p| p.id.0 == id)
        .unwrap()
        .value
}

#[test]
fn interval_exposure_is_the_fitted_one_compartment_closed_form_at_each_subjects_mode() {
    let study = support::study("dose");
    let policy = RuntimePolicy::default();
    let (_, _, plan) = compile_fitted_plan(&study.package, &study.fit, &study.population).unwrap();
    let exposure = ExposureModel::new(
        &plan,
        &policy,
        &study.request.exposure.endpoint,
        modes_of(&study.fit.population_evaluation),
    )
    .unwrap();
    let mut table = build(
        &study.population,
        &study.request,
        &study.request.estimand.grids[0],
    );
    exposure.fill(&study.population, &mut table);
    let (cl, v) = (parameter(&study.fit, "CL"), parameter(&study.fit, "V"));
    let modes = modes_of(&study.fit.population_evaluation);
    let mut checked = 0;
    for (subject, events) in table.subjects.iter().zip(&study.population.subjects) {
        assert_eq!(subject.id, events.subject.0);
        let eta = &modes[&subject.id].0;
        let (cl_i, v_i) = (cl * math::exp(eta[0]), v * math::exp(eta[1]));
        let k = cl_i / v_i;
        let doses: BTreeMap<u64, f64> = events
            .events
            .iter()
            .filter_map(|r| match &r.event {
                EventKind::Dose {
                    amount: Some(a), ..
                } => Some((r.time.to_bits(), *a)),
                _ => None,
            })
            .collect();
        let mut residual = 0.0;
        for row in &subject.rows {
            let start = residual + doses.get(&row.start.to_bits()).copied().unwrap_or(0.0) / v_i;
            let closed_form = start / k * (1.0 - math::exp(-k));
            let computed = *row.exposure.as_ref().unwrap();
            assert!(
                (computed - closed_form).abs() <= 1e-7 * closed_form,
                "{} interval {}: {computed} vs {closed_form}",
                subject.id,
                row.interval
            );
            residual = start * math::exp(-k);
            checked += 1;
        }
    }
    assert_eq!(checked, table.rows());
}

#[test]
fn the_table_holds_every_outcome_record_and_stops_at_each_first_event() {
    let study = support::study("dose");
    let table = build(
        &study.population,
        &study.request,
        &study.request.estimand.grids[0],
    );
    assert!(table.excluded.is_empty());
    for (subject, events) in table.subjects.iter().zip(&study.population.subjects) {
        let outcomes: Vec<f64> = events
            .events
            .iter()
            .filter_map(|r| match &r.event {
                EventKind::SeriesEvent {
                    series,
                    value: Some(mantra_data::SeriesValue::Number(v)),
                    ..
                } if series == "R" => Some(*v),
                _ => None,
            })
            .collect();
        assert_eq!(subject.rows.len(), outcomes.len());
        let first = outcomes.iter().position(|v| *v == 1.0).map(|k| k + 1);
        assert_eq!(subject.event_interval, first);
        assert!(
            !subject.censored,
            "the data-generating process censors only at the event"
        );
    }
}

#[test]
fn the_report_is_the_same_at_every_thread_count() {
    let study = support::study("pk");
    let one = RuntimePolicy {
        num_threads: Some(1),
        ..RuntimePolicy::default()
    };
    let four = RuntimePolicy {
        num_threads: Some(4),
        ..RuntimePolicy::default()
    };
    let mut a = run(&study.inputs(&one), &study.request).unwrap();
    let mut b = run(&study.inputs(&four), &study.request).unwrap();
    a.provenance.threads = 0;
    b.provenance.threads = 0;
    assert_eq!(a, b);
}

#[test]
fn a_transition_that_reads_its_own_intervals_exposure_is_refused_by_name() {
    let study = support::study("dose");
    let mut request = study.request.clone();
    let transition = request.factorization.mediators[0]
        .transition
        .as_mut()
        .unwrap();
    let text = serde_json::to_string(&transition.predictor)
        .unwrap()
        .replace("exposure_lag1", "exposure");
    transition.predictor = serde_json::from_str(&text).unwrap();
    let policy = RuntimePolicy::default();
    let error = run(&study.inputs(&policy), &request)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("feature 'exposure' is not admissible"),
        "{error}"
    );
}

#[test]
fn follow_up_that_ends_before_the_horizon_is_censored_or_refused_as_declared() {
    let study = support::study("dose");
    let mut request = study.request.clone();
    request.estimand.grids = vec![IntervalGrid {
        id: "longer".into(),
        boundaries: (0..=12).map(f64::from).collect(),
    }];
    let policy = RuntimePolicy::default();
    let report = run(&study.inputs(&policy), &request).unwrap();
    let table = &report.grids[0].table;
    assert_eq!(table.censored_subjects, 60 - table.events);
    request.identification.censoring = CensoringDeclaration::NoneExpected;
    let error = run(&study.inputs(&policy), &request)
        .unwrap_err()
        .to_string();
    assert!(error.contains("declares no censoring"), "{error}");
}

#[test]
fn a_bootstrap_refits_every_stage_and_keeps_its_denominator() {
    use mantra_causal_er::{
        PopPkTreatment, StatisticalUncertainty, SubjectBootstrap, UncertaintyRequest,
    };
    let study = support::study("dose");
    let policy = RuntimePolicy::default();
    for pop_pk in [PopPkTreatment::Refit, PopPkTreatment::FixedImputation] {
        let mut request = study.request.clone();
        request.factorization.baseline.push("ARM".into());
        request
            .identification
            .exchangeability
            .adjustment_set
            .push("ARM".into());
        request.uncertainty = UncertaintyRequest::SubjectBootstrap(SubjectBootstrap {
            replicates: 3,
            level: 0.9,
            strata: Some("ARM".into()),
            pop_pk,
        });
        let report = run(&study.inputs(&policy), &request).unwrap();
        let StatisticalUncertainty::SubjectBootstrap(summary) = &report.statistical_uncertainty
        else {
            panic!("a bootstrap was requested")
        };
        assert_eq!(summary.replicates.requested, 3);
        assert_eq!(summary.replicates.succeeded + summary.replicates.failed, 3);
        assert_eq!(summary.propagates_pop_pk, pop_pk == PopPkTreatment::Refit);
        assert_eq!(
            summary.refit_stages.contains(&"pop_pk_fit".to_string()),
            pop_pk == PopPkTreatment::Refit
        );
        for level in &report.grids[0].curve {
            let interval = level.interval.as_ref().unwrap();
            assert!(interval.lower <= interval.upper);
            assert_eq!(interval.replicates, summary.replicates.succeeded);
            assert_eq!(level.cumulative_risk_band.as_ref().unwrap().len(), 10);
        }
        assert!(report.grids[0].contrasts[0].interval.is_some());
    }
}

#[test]
fn a_second_grid_is_the_same_analysis_and_its_shift_is_reported() {
    let study = support::study("pk");
    let mut request = study.request.clone();
    request.estimand.grids.push(IntervalGrid {
        id: "two_unit".into(),
        boundaries: (0..=5).map(|i| f64::from(2 * i)).collect(),
    });
    request.outputs.person_interval_rows = true;
    let policy = RuntimePolicy::default();
    let report = run(&study.inputs(&policy), &request).unwrap();
    assert_eq!(report.grids.len(), 2);
    assert_eq!(report.grids[1].curve[0].cumulative_risk.len(), 5);
    let shift = &report.grid_sensitivity[0];
    for ((level, value), (primary, other)) in shift
        .acerc_shift
        .iter()
        .zip(report.grids[0].curve.iter().zip(&report.grids[1].curve))
    {
        assert_eq!(Some(*level), primary.level);
        assert_eq!(*value, other.acerc - primary.acerc);
    }
    let rows = report.grids[0].rows.as_ref().unwrap();
    assert_eq!(rows.len(), report.grids[0].table.rows);
    assert!(report.grids[1]
        .rows
        .as_ref()
        .unwrap()
        .iter()
        .all(|r| r.end - r.start == 2.0));
}

#[test]
fn every_level_counts_its_intervals_by_verdict() {
    let study = support::study("dose");
    let policy = RuntimePolicy::default();
    let report = run(&study.inputs(&policy), &study.request).unwrap();
    for level in &report.grids[0].positivity {
        assert_eq!(
            level.interval_verdicts.values().sum::<usize>(),
            level.intervals.len()
        );
        assert_eq!(
            level.verdict,
            level.intervals.iter().map(|i| i.verdict).max().unwrap()
        );
        for interval in &level.intervals {
            assert_eq!(
                interval.strata.len(),
                study.request.positivity.mediator_strata
            );
            assert!(interval.rows_within_bandwidth <= interval.at_risk_rows);
        }
    }
    // Interval 1: every exposure is a first dose's, so levels above the highest dose's are
    // outside the observed range.
    let top = report.grids[0].positivity.last().unwrap();
    assert_eq!(
        top.intervals[0].verdict,
        mantra_causal_er::SupportVerdict::ExtrapolationDominated
    );
}

#[test]
fn a_hazard_with_no_event_is_refused_by_name() {
    let mut study = support::study("dose");
    for record in &mut study.document.records {
        if let EventKind::SeriesEvent { series, value, .. } = &mut record.event {
            if series == "R" {
                *value = Some(mantra_data::SeriesValue::Number(0.0));
            }
        }
    }
    study.population = mantra_data::compile_event_document(&study.document).unwrap();
    let policy = RuntimePolicy::default();
    let error = run(&study.inputs(&policy), &study.request)
        .unwrap_err()
        .to_string();
    assert!(error.contains("hold 0 events"), "{error}");
}

fn drop_records(study: &mut support::Study, keep: impl Fn(&mantra_data::EventRecord) -> bool) {
    study.document.records.retain(|r| keep(r));
    study.population = mantra_data::compile_event_document(&study.document).unwrap();
}

#[test]
fn missing_values_are_carried_or_counted_as_declared_and_subjects_without_data_are_named() {
    use mantra_causal_er::MediatorRead;
    let mut study = support::study("dose");
    // S0001 loses its biomarker at t = 3 and S0002 at t = 0; S0003 loses every outcome record.
    drop_records(&mut study, |r| {
        let series = |name: &str| matches!(&r.event, EventKind::SeriesEvent { series, .. } if series == name);
        !((r.subject.0 == "S0001" && r.time == 3.0 && series("B"))
            || (r.subject.0 == "S0002" && r.time == 0.0 && series("B"))
            || (r.subject.0 == "S0003" && series("R")))
    });
    let policy = RuntimePolicy::default();
    let report = run(&study.inputs(&policy), &study.request).unwrap();
    let failures = &report.failures.subjects;
    assert!(failures
        .iter()
        .any(|f| f.subject == "S0002" && f.stage == "initial_mediator"));
    assert!(failures
        .iter()
        .any(|f| f.subject == "S0003" && f.stage == "follow_up"));
    let excluded = &report.grids[0].table.excluded_rows;
    assert!(excluded["hazard"]["missing_B"] >= 1);
    assert_eq!(report.grids[0].table.analysed_subjects, 58);

    // Carried forward, S0001's interval 4 reads its interval 3 value and nothing is missing there.
    let mut request = study.request.clone();
    request.factorization.mediators[0].read = MediatorRead::LastAtOrBeforeStart;
    let table = build(&study.population, &request, &request.estimand.grids[0]);
    let s1 = table.subjects.iter().find(|s| s.id == "S0001").unwrap();
    assert!(s1.rows.len() < 4 || s1.rows[3].mediators[0] == s1.rows[2].mediators[0]);
}

#[test]
fn a_subject_without_its_baseline_covariate_is_left_out_by_name() {
    let mut study = support::study("pk");
    study.document.records.retain(|r| {
        !(r.subject.0 == "S0010"
            && matches!(&r.event, EventKind::CovariateValue { covariate, .. } if covariate == "B0"))
    });
    let mut covariates = study.document.covariates.clone();
    for c in &mut covariates {
        if c.id == "B0" {
            c.missingness = mantra_data::MissingnessDeclaration::ExplicitStates {
                states: vec!["not_measured".into()],
            };
        }
    }
    study.document.covariates = covariates;
    study.document.records.push(mantra_data::EventRecord {
        record_values: Default::default(),
        subject: mantra_types::SubjectId("S0010".into()),
        time: 0.0,
        order: Some(9),
        source_row: 999_999,
        endpoint: None,
        nominal_time: None,
        event: EventKind::CovariateValue {
            covariate: "B0".into(),
            value: None,
            missing: Some("not_measured".into()),
        },
    });
    study.population = mantra_data::compile_event_document(&study.document).unwrap();
    let table = build(
        &study.population,
        &study.request,
        &study.request.estimand.grids[0],
    );
    let excluded = table
        .excluded
        .iter()
        .find(|e| e.subject == "S0010")
        .unwrap();
    assert_eq!(excluded.stage, "baseline");
    assert!(excluded.reason.contains("B0"));
}

#[test]
fn supplied_nuisance_values_are_used_as_given() {
    use mantra_causal_er::NuisanceSource;
    let study = support::study("dose");
    let mut request = study.request.clone();
    request.factorization.hazard.as_mut().unwrap().source = NuisanceSource::Supplied {
        values: BTreeMap::from([
            ("A0".into(), -1.0),
            ("AE".into(), 0.25),
            ("AB".into(), -3.0),
        ]),
    };
    let policy = RuntimePolicy::default();
    let report = run(&study.inputs(&policy), &request).unwrap();
    let hazard = report.grids[0]
        .nuisance_fits
        .iter()
        .find(|f| f.role == "hazard")
        .unwrap();
    assert_eq!(hazard.source, "supplied");
    assert_eq!(hazard.estimates, vec![-1.0, 0.25, -3.0]);
    assert_eq!(hazard.iterations, 0);
}

//! Occasion-schedule evidence for issue #52.
//!
//! Resolves occasion-level rules over (a) two simple, hand-built designs, (b) one complex sparse
//! multi-formulation design with baseline samples, tied predose troughs, a route change, and a
//! declared missing tag, and (c) a seeded randomized sweep over every trigger, sharing mode, and
//! pre-boundary policy. Inputs and the production schedules (or errors) are written to
//! `validation/iov/reports/occasion_gallery.json`; `validation/scripts/verify_iov_occasion_oracle.py`
//! recomputes every schedule with an independent implementation of the documented semantics.

use mantra_data::{
    compile_event_document, CanonicalEventDocument, DoseAdministration, DoseTagValue, EventKind,
    EventRecord, SeriesValue, EVENTS_SCHEMA,
};
use mantra_engine::occasions::{build_subject_schedule, validate_rule_against_declarations};
use mantra_model::{
    OccasionKey, OccasionMissingValue, OccasionRule, OccasionSharing, OccasionTrigger,
    PreBoundaryPolicy,
};
use mantra_types::SubjectId;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::PathBuf;

const SEED: u64 = 20_260_914;
const RANDOM_SUBJECTS: usize = 60;

fn declarations() -> Value {
    json!({
        "series": [{
            "id": "period",
            "value": {"type": "categorical", "levels": ["A", "B", "C"]},
            "missingness": {"policy": "explicit_states", "states": ["unrecorded"]}
        }],
        "dose_tags": [{
            "id": "formulation",
            "levels": ["tablet", "solution"],
            "missingness": {"policy": "explicit_states", "states": ["unknown"]}
        }]
    })
}

fn dose(administration: DoseAdministration, formulation: &str) -> EventKind {
    let value = if formulation == "unknown" {
        DoseTagValue::Missing {
            missing: "unknown".into(),
        }
    } else {
        DoseTagValue::Level(formulation.into())
    };
    EventKind::Dose {
        administration,
        amount: Some(100.0),
        rate: None,
        duration: None,
        lag: None,
        bioavailability: None,
        tags: BTreeMap::from([("formulation".to_owned(), value)]),
    }
}

fn period(level: &str) -> EventKind {
    if level == "unrecorded" {
        EventKind::SeriesEvent {
            series: "period".into(),
            value: None,
            missing: Some("unrecorded".into()),
        }
    } else {
        EventKind::SeriesEvent {
            series: "period".into(),
            value: Some(SeriesValue::Level(level.into())),
            missing: None,
        }
    }
}

fn observation(value: f64) -> EventKind {
    EventKind::Observation { value }
}

fn document(subject: &str, records: Vec<(f64, Option<i32>, EventKind)>) -> CanonicalEventDocument {
    let declarations = declarations();
    CanonicalEventDocument {
        record_values: Default::default(),
        unit_definitions: None,
        resets: None,
        model_infusions: Vec::new(),
        timeline: None,
        schema_version: EVENTS_SCHEMA.into(),
        units: None,
        series: serde_json::from_value(declarations["series"].clone()).unwrap(),
        dose_tags: serde_json::from_value(declarations["dose_tags"].clone()).unwrap(),
        covariates: Vec::new(),
        measured_covariates: Vec::new(),
        summary_statistics: Vec::new(),
        records: records
            .into_iter()
            .enumerate()
            .map(|(source_row, (time, order, event))| EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId(subject.into()),
                time,
                order,
                source_row,
                event,
            })
            .collect(),
    }
}

fn rule(
    trigger: OccasionTrigger,
    sharing: OccasionSharing,
    policy: PreBoundaryPolicy,
) -> OccasionRule {
    OccasionRule {
        trigger,
        sharing,
        before_first_boundary: policy,
        missing_value: None,
    }
}

fn every_dose() -> OccasionTrigger {
    OccasionTrigger::Dose {
        every_nth: None,
        administration_change: false,
        tag_change: None,
    }
}

fn tag_change() -> OccasionTrigger {
    OccasionTrigger::Dose {
        every_nth: None,
        administration_change: false,
        tag_change: Some("formulation".into()),
    }
}

fn pooled_tag() -> OccasionSharing {
    OccasionSharing::PooledByKey {
        key: OccasionKey::DoseTag {
            tag: "formulation".into(),
        },
    }
}

/// Every rule configuration the sweep covers; a rule reading a missing-capable value declares
/// `as_level`.
fn rule_grid() -> Vec<(String, OccasionRule)> {
    let triggers: Vec<(&str, OccasionTrigger, Option<OccasionSharing>)> = vec![
        ("every_dose", every_dose(), None),
        (
            "every_2nd_dose",
            OccasionTrigger::Dose {
                every_nth: Some(2),
                administration_change: false,
                tag_change: None,
            },
            None,
        ),
        (
            "every_3rd_dose",
            OccasionTrigger::Dose {
                every_nth: Some(3),
                administration_change: false,
                tag_change: None,
            },
            None,
        ),
        (
            "administration_change",
            OccasionTrigger::Dose {
                every_nth: None,
                administration_change: true,
                tag_change: None,
            },
            Some(OccasionSharing::PooledByKey {
                key: OccasionKey::Administration,
            }),
        ),
        ("formulation_change", tag_change(), Some(pooled_tag())),
        (
            "period_change",
            OccasionTrigger::SeriesChange {
                series: "period".into(),
            },
            Some(OccasionSharing::PooledByKey {
                key: OccasionKey::SeriesValue {
                    series: "period".into(),
                },
            }),
        ),
        (
            "period_occurrence",
            OccasionTrigger::SeriesOccurrence {
                series: "period".into(),
            },
            Some(OccasionSharing::PooledByKey {
                key: OccasionKey::SeriesValue {
                    series: "period".into(),
                },
            }),
        ),
    ];
    let policies = [
        ("reject", PreBoundaryPolicy::Reject),
        ("own_occasion", PreBoundaryPolicy::OwnOccasion),
        ("join_first", PreBoundaryPolicy::JoinFirst),
    ];
    let mut grid = Vec::new();
    for (trigger_name, trigger, pooled) in triggers {
        let mut sharings = vec![("independent", OccasionSharing::Independent)];
        if let Some(pooled) = pooled {
            sharings.push(("pooled", pooled));
        }
        for (sharing_name, sharing) in sharings {
            for (policy_name, policy) in policies {
                let mut candidate = rule(trigger.clone(), sharing.clone(), policy);
                let reads_value = matches!(
                    trigger,
                    OccasionTrigger::SeriesChange { .. }
                        | OccasionTrigger::Dose {
                            tag_change: Some(_),
                            ..
                        }
                ) || matches!(
                    sharing,
                    OccasionSharing::PooledByKey {
                        key: OccasionKey::SeriesValue { .. } | OccasionKey::DoseTag { .. }
                    }
                );
                if reads_value {
                    candidate.missing_value = Some(OccasionMissingValue::AsLevel);
                }
                candidate.validate().expect("grid rules are well formed");
                grid.push((
                    format!("{trigger_name}/{sharing_name}/{policy_name}"),
                    candidate,
                ));
            }
        }
    }
    grid
}

fn random_document(rng: &mut ChaCha8Rng, subject: usize) -> CanonicalEventDocument {
    let mut records = Vec::new();
    let mut time = 0.0;
    let count = rng.random_range(3..16);
    let mut index = 0;
    while index < count {
        // Occasionally place several records at one timestamp with explicit, distinct orders.
        let mut series_at_time = false;
        let tied = if rng.random_bool(0.25) {
            rng.random_range(2..4)
        } else {
            1
        };
        for order in 0..tied {
            let event = match rng.random_range(0..10) {
                0..=3 => dose(
                    if rng.random_bool(0.8) {
                        DoseAdministration::Extravascular
                    } else {
                        DoseAdministration::Iv
                    },
                    ["tablet", "solution", "unknown"][rng.random_range(0..3)],
                ),
                4..=6 => observation(1.0),
                7 => {
                    if rng.random_bool(0.5) {
                        EventKind::MissingObservation
                    } else {
                        EventKind::left_censored(0.1)
                    }
                }
                // One series cannot change twice at one timestamp.
                _ if series_at_time => observation(1.0),
                _ => {
                    series_at_time = true;
                    period(["A", "B", "C", "unrecorded"][rng.random_range(0..4)])
                }
            };
            records.push((time, (tied > 1).then_some(order), event));
            index += 1;
        }
        time += rng.random_range(1..48) as f64;
    }
    document(&format!("random-{subject:03}"), records)
}

fn resolve(rule: &OccasionRule, document: &CanonicalEventDocument) -> Value {
    let population = compile_event_document(document).expect("gallery documents compile");
    let subject = &population.subjects[0];
    let schedule = validate_rule_against_declarations(rule, &population.declarations)
        .and_then(|()| build_subject_schedule(rule, subject));
    json!({
        "records": subject.events,
        "schedule": match schedule {
            Ok(schedule) => serde_json::to_value(schedule).unwrap(),
            Err(error) => json!({"error": error.to_string()}),
        }
    })
}

fn main() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    use DoseAdministration::{Extravascular as Ev, Iv};

    // Simple 1: two IV doses a week apart, rich sampling after each.
    let washout = document(
        "washout",
        vec![
            (0.0, None, dose(Iv, "tablet")),
            (0.5, None, observation(8.0)),
            (2.0, None, observation(5.0)),
            (8.0, None, observation(1.5)),
            (168.0, None, dose(Iv, "tablet")),
            (168.5, None, observation(9.0)),
            (170.0, None, observation(6.0)),
            (176.0, None, observation(1.9)),
        ],
    );
    // Simple 2: a crossover-style period series A, B, A, each marking a dosing period.
    let crossover = document(
        "crossover",
        vec![
            (0.0, Some(0), period("A")),
            (0.0, Some(1), dose(Ev, "tablet")),
            (2.0, None, observation(3.0)),
            (168.0, Some(0), period("B")),
            (168.0, Some(1), dose(Ev, "solution")),
            (170.0, None, observation(3.6)),
            (336.0, Some(0), period("A")),
            (336.0, Some(1), dose(Ev, "tablet")),
            (338.0, None, observation(2.8)),
        ],
    );
    // Complex: baseline sample, sparse every-12-hour tablet dosing with a solution switch, an IV
    // day, a dose with an unrecorded formulation, predose troughs tied at dose times and ordered
    // before the dose, a sample tied after a dose, doses with no following sample, and a final
    // missing observation.
    let complex = document(
        "sparse-multiformulation",
        vec![
            (0.0, None, observation(0.0)),
            (1.0, Some(0), period("A")),
            (1.0, Some(1), dose(Ev, "tablet")),
            (13.0, None, dose(Ev, "tablet")),
            (24.0, Some(0), observation(0.9)),
            (24.0, Some(1), dose(Ev, "tablet")),
            (36.0, None, dose(Ev, "solution")),
            (48.0, Some(0), dose(Ev, "solution")),
            (48.0, Some(1), observation(2.4)),
            (60.0, Some(0), period("B")),
            (60.0, Some(1), dose(Iv, "solution")),
            (72.0, Some(0), observation(1.1)),
            (72.0, Some(1), dose(Ev, "unknown")),
            (84.0, None, dose(Ev, "tablet")),
            (96.0, None, dose(Ev, "tablet")),
            (100.0, None, EventKind::MissingObservation),
        ],
    );

    let with_missing = |mut candidate: OccasionRule| {
        candidate.missing_value = Some(OccasionMissingValue::AsLevel);
        candidate
    };
    let named_cases: Vec<(&str, &str, &str, OccasionRule, &CanonicalEventDocument)> = vec![
        (
            "simple",
            "washout/every_dose",
            "Two IV doses a week apart: one occasion per dose, all samples directly observed.",
            rule(every_dose(), OccasionSharing::Independent, PreBoundaryPolicy::Reject),
            &washout,
        ),
        (
            "simple",
            "crossover/period_change_independent",
            "Period A, B, A with independent draws: three groups.",
            with_missing(rule(
                OccasionTrigger::SeriesChange {
                    series: "period".into(),
                },
                OccasionSharing::Independent,
                PreBoundaryPolicy::Reject,
            )),
            &crossover,
        ),
        (
            "simple",
            "crossover/period_change_pooled",
            "Period A, B, A pooled by period: the return to A reuses group A.",
            with_missing(rule(
                OccasionTrigger::SeriesChange {
                    series: "period".into(),
                },
                OccasionSharing::PooledByKey {
                    key: OccasionKey::SeriesValue {
                        series: "period".into(),
                    },
                },
                PreBoundaryPolicy::Reject,
            )),
            &crossover,
        ),
        (
            "complex",
            "sparse/every_dose_own_baseline",
            "Every dose re-rolls; the baseline sample forms its own occasion. Many groups have no sample of their own.",
            rule(every_dose(), OccasionSharing::Independent, PreBoundaryPolicy::OwnOccasion),
            &complex,
        ),
        (
            "complex",
            "sparse/every_2nd_dose_join_first",
            "Every second dose re-rolls; the baseline sample joins the first occasion.",
            rule(
                OccasionTrigger::Dose {
                    every_nth: Some(2),
                    administration_change: false,
                    tag_change: None,
                },
                OccasionSharing::Independent,
                PreBoundaryPolicy::JoinFirst,
            ),
            &complex,
        ),
        (
            "complex",
            "sparse/formulation_pooled",
            "Formulation changes re-roll and pool by formulation; the unrecorded formulation is its own declared key.",
            with_missing(rule(tag_change(), pooled_tag(), PreBoundaryPolicy::OwnOccasion)),
            &complex,
        ),
        (
            "complex",
            "sparse/administration_pooled",
            "Route changes re-roll and pool by route: extravascular, IV, back to extravascular.",
            rule(
                OccasionTrigger::Dose {
                    every_nth: None,
                    administration_change: true,
                    tag_change: None,
                },
                OccasionSharing::PooledByKey {
                    key: OccasionKey::Administration,
                },
                PreBoundaryPolicy::JoinFirst,
            ),
            &complex,
        ),
        (
            "complex",
            "sparse/every_dose_reject_baseline",
            "The baseline sample precedes the first dose, so `reject` fails explicitly.",
            rule(every_dose(), OccasionSharing::Independent, PreBoundaryPolicy::Reject),
            &complex,
        ),
    ];

    let mut cases = Vec::new();
    for (category, name, description, candidate, document) in named_cases {
        let resolved = resolve(&candidate, document);
        cases.push(json!({
            "category": category,
            "name": name,
            "description": description,
            "rule": candidate,
            "records": resolved["records"],
            "schedule": resolved["schedule"],
        }));
    }

    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    let documents: Vec<CanonicalEventDocument> = (0..RANDOM_SUBJECTS)
        .map(|subject| random_document(&mut rng, subject))
        .collect();
    let mut randomized = Vec::new();
    for (rule_name, candidate) in rule_grid() {
        for document in &documents {
            let resolved = resolve(&candidate, document);
            randomized.push(json!({
                "category": "randomized",
                "name": format!("{rule_name}/{}", document.records[0].subject.0),
                "rule": candidate,
                "records": resolved["records"],
                "schedule": resolved["schedule"],
            }));
        }
    }

    let report = json!({
        "schema_version": "mantra.iov-occasion-gallery/v1alpha1",
        "seed": SEED,
        "random_subjects": RANDOM_SUBJECTS,
        "cases": cases,
        "randomized": randomized,
    });
    let path = root.join("validation/iov/reports/occasion_gallery.json");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, serde_json::to_vec_pretty(&report).unwrap()).unwrap();
    let errors = report["randomized"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|case| case["schedule"].get("error").is_some())
        .count();
    println!(
        "wrote {} named and {} randomized schedules ({errors} explicit rejections) to {}",
        report["cases"].as_array().unwrap().len(),
        report["randomized"].as_array().unwrap().len(),
        path.display()
    );
}

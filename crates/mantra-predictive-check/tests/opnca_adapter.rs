//! The opnca adapter refuses by name where it cannot run opnca, and never takes another program
//! for it (issue #87, `docs/nca-check.md`).

use mantra_predictive_check::opnca::Opnca;
use std::path::Path;
use std::time::Duration;

#[test]
fn a_missing_opnca_binary_is_refused_by_name() {
    let err = Opnca::locate(
        Some(Path::new("/nonexistent/opnca")),
        Duration::from_secs(1),
    )
    .unwrap_err();
    assert!(err.contains("/nonexistent/opnca does not exist"), "{err}");
}

#[cfg(unix)]
#[test]
fn a_program_that_is_not_opnca_is_refused() {
    use mantra_predictive_check::nca::{
        BlqRule, BlqTreatment, DoseSelection, IvBolusC0, MetricRequest, NcaCheckRequest, NcaMetric,
        NcaTime, Profile, ProfileEnd, ProfileInstance, ProfileRule, Provider, Route, Statistic,
        NCA_REQUEST_SCHEMA,
    };
    use mantra_predictive_check::vpc::FailurePolicy;
    use std::os::unix::fs::PermissionsExt;
    let dir = std::env::temp_dir().join(format!("mantra-fake-opnca-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let fake = dir.join("opnca");
    std::fs::write(&fake, "#!/bin/sh\necho 'something else 1.0'\n").unwrap();
    std::fs::set_permissions(&fake, std::fs::Permissions::from_mode(0o755)).unwrap();
    let opnca = Opnca::locate(Some(&fake), Duration::from_secs(5)).unwrap();
    let request = NcaCheckRequest {
        schema_version: NCA_REQUEST_SCHEMA.into(),
        endpoint: None,
        time: NcaTime::Actual,
        profiles: ProfileRule {
            doses: DoseSelection::First,
            end: ProfileEnd::LastRecord,
        },
        metrics: vec![MetricRequest {
            metric: NcaMetric::Cmax,
            provider: Provider::Opnca,
        }],
        integration:
            mantra_engine::derived_metrics::sampled_profile::SampleInterpolation::LinearTrapezoid,
        blq: BlqRule {
            predose: BlqTreatment::Zero,
            postdose: BlqTreatment::Exclude,
            terminal: BlqTreatment::Exclude,
        },
        simulated_lloq: None,
        terminal: None,
        iv_bolus_c0: IvBolusC0::None,
        tau: None,
        statistics: vec![Statistic::Mean],
        quantile_type: mantra_types::quantile::QuantileType::Type7,
        interval: 0.9,
        minimum_profiles: 1,
        design_assumptions: "none".into(),
        failure_policy: FailurePolicy::KeepInDenominator,
    };
    let profiles = vec![Profile {
        id: "a#1".into(),
        subject: "a".into(),
        dose_index: 1,
        dose_time: 0.0,
        dose_amount: Some(1.0),
        route: Route::Extravascular,
        records: vec![],
        missing: 0,
        excluded: 0,
    }];
    let instances = vec![ProfileInstance {
        profile: 0,
        replicate: None,
        samples: Ok(vec![(0.0, 0.0), (1.0, 1.0)]),
    }];
    let err = mantra_predictive_check::opnca::run(
        &opnca,
        &request,
        &profiles,
        &instances,
        &[NcaMetric::Cmax],
    )
    .unwrap_err();
    assert!(err.contains("did not name opnca"), "{err}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
mod fake {
    //! A stand-in for opnca: a shell script that names itself `opnca 0.1.4`, keeps the arguments
    //! and the table it was handed, and then does what its test asks (writes canned results, fails,
    //! or hangs).

    use mantra_engine::derived_metrics::sampled_profile::SampleInterpolation;
    use mantra_predictive_check::nca::{
        BlqRule, BlqTreatment, DoseSelection, IvBolusC0, MetricRequest, MetricValue,
        NcaCheckRequest, NcaMetric, NcaTime, Profile, ProfileEnd, ProfileInstance, ProfileRule,
        Provider, Route, Statistic, TerminalRule, NCA_REQUEST_SCHEMA,
    };
    use mantra_predictive_check::opnca::{self, Opnca};
    use mantra_predictive_check::vpc::FailurePolicy;
    use serde_json::{json, Value};
    use std::os::unix::fs::PermissionsExt;
    use std::path::PathBuf;
    use std::time::Duration;

    pub struct Fake {
        pub dir: PathBuf,
        pub opnca: Opnca,
    }

    impl Drop for Fake {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    /// A fake opnca in its own directory, running `body` after it has kept its inputs; `canned`
    /// is written next to it as `canned.json`.
    pub fn fake(name: &str, body: &str, canned: Option<Value>, timeout: Duration) -> Fake {
        let dir =
            std::env::temp_dir().join(format!("mantra-fake-opnca-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let script = format!(
            "#!/bin/sh\nDIR=$(dirname \"$0\")\n\
             if [ \"$1\" = \"--version\" ]; then echo 'opnca 0.1.4'; exit 0; fi\n\
             printf '%s\\n' \"$@\" > \"$DIR/args.txt\"\n\
             while [ $# -gt 0 ]; do\n  case \"$1\" in\n    --input) IN=\"$2\"; shift;;\n    \
             --output) OUT=\"$2\"; shift;;\n  esac\n  shift\ndone\n\
             cp \"$IN\" \"$DIR/seen.csv\"\n{body}\n"
        );
        let path = dir.join("opnca");
        std::fs::write(&path, script).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        if let Some(c) = canned {
            std::fs::write(dir.join("canned.json"), serde_json::to_vec(&c).unwrap()).unwrap();
        }
        let opnca = Opnca::locate(Some(&path), timeout).unwrap();
        Fake { dir, opnca }
    }

    pub const WRITE: &str = "cat \"$DIR/canned.json\" > \"$OUT\"";

    pub fn request() -> NcaCheckRequest {
        NcaCheckRequest {
            schema_version: NCA_REQUEST_SCHEMA.into(),
            endpoint: None,
            time: NcaTime::Actual,
            profiles: ProfileRule {
                doses: DoseSelection::First,
                end: ProfileEnd::LastRecord,
            },
            metrics: vec![
                MetricRequest {
                    metric: NcaMetric::Cmax,
                    provider: Provider::Opnca,
                },
                MetricRequest {
                    metric: NcaMetric::LambdaZ,
                    provider: Provider::Opnca,
                },
            ],
            integration: SampleInterpolation::LinearUpLogDown,
            blq: BlqRule {
                predose: BlqTreatment::Zero,
                postdose: BlqTreatment::Exclude,
                terminal: BlqTreatment::Exclude,
            },
            simulated_lloq: None,
            terminal: Some(TerminalRule {
                minimum_points: 3,
                adjusted_r2_tolerance: 1e-4,
                exclude_tmax: true,
                minimum_adjusted_r2: Some(0.9),
                maximum_extrapolated_percent: Some(20.0),
            }),
            iv_bolus_c0: IvBolusC0::BackExtrapolate,
            tau: Some(12.0),
            statistics: vec![Statistic::Mean],
            quantile_type: mantra_types::quantile::QuantileType::Type7,
            interval: 0.9,
            minimum_profiles: 1,
            design_assumptions: "none".into(),
            failure_policy: FailurePolicy::KeepInDenominator,
        }
    }

    pub fn profiles() -> Vec<Profile> {
        let profile = |id: &str, route, dose_amount| Profile {
            id: id.into(),
            subject: id.into(),
            dose_index: 1,
            dose_time: 0.0,
            dose_amount,
            route,
            records: vec![],
            missing: 0,
            excluded: 0,
        };
        vec![
            profile("a#1", Route::IvInfusion { duration: 2.0 }, Some(100.0)),
            profile("b#1", Route::Extravascular, None),
        ]
    }

    /// a observed, b observed with no samples (its own reason), a in replicate 0.
    pub fn instances() -> Vec<ProfileInstance> {
        vec![
            ProfileInstance {
                profile: 0,
                replicate: None,
                samples: Ok(vec![(0.0, 0.0), (1.0, 4.0), (4.0, 1.5)]),
            },
            ProfileInstance {
                profile: 1,
                replicate: None,
                samples: Err("simulation_absent".into()),
            },
            ProfileInstance {
                profile: 0,
                replicate: Some(0),
                samples: Ok(vec![(0.0, 0.25), (2.0, 7.0)]),
            },
        ]
    }

    pub fn row(metric: &str, value: f64, status: &str) -> Value {
        json!({"metric": metric, "estimand": "ObservedOnly", "value": value, "status": status})
    }

    pub fn results(profiles: Value) -> Value {
        json!({"schema_version": "opnca-results/v4", "profiles": profiles})
    }

    pub fn canned() -> Value {
        let mut first = row("Cmax", 4.0, "Ok");
        first["flags"] = json!(["LeadingAreaMissing"]);
        first["provenance"] = json!({"plan_hash": "plan-1", "input_hash": "input-1"});
        results(json!([
            {"profile_id": "0", "results": [first, row("LambdaZ", 0.3, "Ok")]},
            {"profile_id": "2", "results": [
                row("Cmax", 7.0, "Ok"), row("LambdaZ", 0.1, "TerminalInsufficientPoints")]}
        ]))
    }

    pub fn run(
        fake: &Fake,
    ) -> Result<
        (
            Vec<Vec<MetricValue>>,
            mantra_predictive_check::nca::ProviderRecord,
        ),
        String,
    > {
        opnca::run(
            &fake.opnca,
            &request(),
            &profiles(),
            &instances(),
            &[NcaMetric::Cmax, NcaMetric::LambdaZ],
        )
    }
}

#[test]
fn the_profile_table_holds_every_instance_with_samples() {
    use mantra_predictive_check::nca::{Profile, ProfileInstance, Route};
    let profile = |route, dose_amount| Profile {
        id: "p".into(),
        subject: "p".into(),
        dose_index: 1,
        dose_time: 0.0,
        dose_amount,
        route,
        records: vec![],
        missing: 0,
        excluded: 0,
    };
    let profiles = vec![
        profile(Route::IvInfusion { duration: 2.0 }, Some(100.0)),
        profile(Route::Extravascular, None),
        profile(Route::IvBolus, Some(5.0)),
    ];
    let instance = |profile, samples| ProfileInstance {
        profile,
        replicate: None,
        samples,
    };
    let instances = vec![
        instance(0, Ok(vec![(0.0, 0.0), (1.5, 4.0)])),
        instance(1, Err("duplicate_times".into())),
        instance(1, Ok(vec![(2.0, 3.25)])),
        instance(2, Ok(vec![(1.0, 0.5)])),
    ];
    assert_eq!(
        mantra_predictive_check::opnca::table(&profiles, &instances),
        "ID,TIME,CONC,DOSE,ROUTE,INF_DUR\n\
         0,0.0,0.0,100.0,iv-infusion,2.0\n\
         0,1.5,4.0,100.0,iv-infusion,2.0\n\
         2,2.0,3.25,NaN,extravascular,\n\
         3,1.0,0.5,5.0,iv-bolus,\n"
    );
}

#[cfg(unix)]
use serde_json::json;

#[cfg(unix)]
#[test]
fn opnca_s_results_come_back_per_instance_with_its_run_recorded() {
    use fake::*;
    use sha2::{Digest, Sha256};
    let f = fake(
        "ok",
        &format!("{WRITE}\necho 'warning: two points' >&2"),
        Some(canned()),
        Duration::from_secs(20),
    );
    let (values, record) = run(&f).unwrap();
    // Cmax: 4 (with its flag), the absent instance's own reason, 7.
    let cmax = &values[0];
    assert_eq!(cmax[0].value, Some(4.0));
    assert_eq!(cmax[0].status, "ok");
    assert_eq!(cmax[0].flags, vec!["leading_area_missing".to_string()]);
    assert_eq!(
        (cmax[1].value, cmax[1].status.as_str()),
        (None, "simulation_absent")
    );
    assert_eq!(cmax[2].value, Some(7.0));
    // A value under a status other than ok is not taken.
    let lambda = &values[1];
    assert_eq!(lambda[0].value, Some(0.3));
    assert_eq!(
        (lambda[2].value, lambda[2].status.as_str()),
        (None, "terminal_insufficient_points")
    );
    assert_eq!(record.version, "opnca 0.1.4");
    let table = mantra_predictive_check::opnca::table(&profiles(), &instances());
    assert_eq!(
        std::fs::read_to_string(f.dir.join("seen.csv")).unwrap(),
        table
    );
    let hex: String = Sha256::digest(table.as_bytes())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(record.input_digest, Some(format!("sha256:{hex}")));
    assert_eq!(record.reported["plan_hash"], "plan-1");
    assert_eq!(record.reported["input_hash"], "input-1");
    assert_eq!(record.reported["stderr"], "warning: two points");
    // Every setting is passed explicitly; the record names the files by their role.
    let seen: Vec<String> = std::fs::read_to_string(f.dir.join("args.txt"))
        .unwrap()
        .lines()
        .map(str::to_string)
        .collect();
    let recorded = &record.arguments;
    assert_eq!(seen.len(), recorded.len());
    for (a, b) in seen.iter().zip(recorded) {
        if a != b {
            assert!(
                b == "profiles.csv" || b == "results.json",
                "{a} against {b}"
            );
        }
    }
    let joined = recorded.join(" ");
    for part in [
        "calculate --id-col ID --time-col TIME --conc-col CONC --dose-col DOSE --route-col ROUTE",
        "--integration linear-up-log-down",
        "--iv-bolus-c0 back-extrapolate",
        "--terminal-min-points 3 --terminal-adjusted-r2-tolerance 0.0001 --terminal-exclude-tmax",
        "--terminal-min-r2-adjusted 0.9 --terminal-max-auc-extrapolated-pct 20.0",
        "--tau 12.0",
        "--metrics cmax,lambda_z --format json --input profiles.csv --output results.json",
    ] {
        assert!(joined.contains(part), "`{part}` in {joined}");
    }
}

#[cfg(unix)]
#[test]
fn a_failed_or_unexplained_opnca_run_is_refused_by_name() {
    use fake::*;
    let long = Duration::from_secs(20);
    let err = run(&fake(
        "exit",
        "echo 'bad input table' >&2\nexit 3",
        None,
        long,
    ))
    .unwrap_err();
    assert!(err.starts_with("opnca failed ("), "{err}");
    assert!(err.ends_with("): bad input table"), "{err}");

    let err = run(&fake("hang", "sleep 5", None, Duration::from_millis(200))).unwrap_err();
    assert_eq!(err, "opnca did not finish within 0 s and was stopped");

    let err = run(&fake("silent", "true", None, long)).unwrap_err();
    assert!(err.starts_with("read opnca's results: "), "{err}");

    let err = run(&fake("garbled", "echo '{' > \"$OUT\"", None, long)).unwrap_err();
    assert!(err.starts_with("parse opnca's results: "), "{err}");

    let mut v3 = canned();
    v3["schema_version"] = json!("opnca-results/v3");
    let err = run(&fake("schema", WRITE, Some(v3), long)).unwrap_err();
    assert_eq!(
        err,
        "opnca wrote results of schema opnca-results/v3, which this adapter does not read (it reads opnca-results/v4)"
    );

    let unknown = results(json!([{"profile_id": "7", "results": []}]));
    let err = run(&fake("unknown", WRITE, Some(unknown), long)).unwrap_err();
    assert_eq!(err, "opnca returned a profile 7 the table does not have");

    let mut extrapolated = row("Cmax", 4.0, "Ok");
    extrapolated["estimand"] = json!("WithC0");
    let estimand = results(json!([{"profile_id": "0", "results": [extrapolated]}]));
    let err = run(&fake("estimand", WRITE, Some(estimand), long)).unwrap_err();
    assert!(
        err.starts_with("opnca returned the estimand WithC0 for profile 0"),
        "{err}"
    );

    let unrequested = results(json!([{"profile_id": "0", "results": [row("Vz", 1.0, "Ok")]}]));
    let err = run(&fake("unrequested", WRITE, Some(unrequested), long)).unwrap_err();
    assert_eq!(err, "opnca returned the metric Vz that was not requested");

    let partial = results(json!([
        {"profile_id": "0", "results": [row("Cmax", 4.0, "Ok"), row("LambdaZ", 0.3, "Ok")]},
        {"profile_id": "2", "results": [row("Cmax", 7.0, "Ok")]}
    ]));
    let err = run(&fake("partial", WRITE, Some(partial), long)).unwrap_err();
    assert_eq!(err, "opnca returned no lambda_z for profile 2");
}

#[cfg(unix)]
#[test]
fn opnca_s_metrics_join_mantra_s_in_one_check() {
    use fake::*;
    use mantra_engine::simulate::SimulationProvenance;
    use mantra_engine::{PredictionRecordState, SimulatedRecord, SimulationReport};
    use mantra_predictive_check::nca::{MetricRequest, NcaMetric, Provider};
    use mantra_predictive_check::{nca_check, NcaSources};
    use mantra_types::{SemanticId, SubjectId};
    // One subject, oral 10 at 0, CP 2 and 1 at 1 and 2 h; two replicates of the same values.
    let population: mantra_data::SegmentedPopulation = serde_json::from_value(json!({
        "subjects": [{"subject": "a", "events": [
            {"subject": "a", "time": 0.0, "order": 0, "source_row": 1, "kind": "dose",
             "administration": "extravascular", "amount": 10.0},
            {"subject": "a", "time": 1.0, "order": null, "source_row": 2, "kind": "observation", "value": 2.0},
            {"subject": "a", "time": 2.0, "order": null, "source_row": 3, "kind": "observation", "value": 1.0}]}],
        "total_records": 3,
    }))
    .unwrap();
    let mut records = Vec::new();
    for rep in 0..2 {
        for (row, value) in [(2, 2.0), (3, 1.0)] {
            records.push(SimulatedRecord {
                cause: None,
                replicate: rep,
                subject: SubjectId("a".into()),
                time: 0.0,
                source_row: row,
                endpoint: None,
                prediction: 0.0,
                simulated_observation: Some(value),
                record_state: PredictionRecordState::Observed,
                lloq: None,
                uloq: None,
                hidden_state: None,
                eta: Vec::new(),
                mixture_class: None,
                grid: false,
            });
        }
    }
    let simulation = SimulationReport {
        frem: None,
        schema_version: "mantra.simulation-report/v1alpha1".into(),
        model_id: SemanticId("m".into()),
        model_hash: "sha256:m".into(),
        provenance: SimulationProvenance {
            process_noise: None,
            event_processes: None,
            rng_algorithm: "none".into(),
            seed: 3,
            replicates: 2,
            with_random_effects: true,
            with_residual_noise: true,
            execution: Default::default(),
            threads: 1,
            sample_grid: None,
            fitted_estimates: None,
        },
        records,
        failures: Vec::new(),
        simulation_failure: None,
        model_events: Vec::new(),
        segmentations: Vec::new(),
    };
    // opnca's Cmax is reported as 2 for each of the three instances.
    let canned = results(json!([
        {"profile_id": "0", "results": [row("Cmax", 2.0, "Ok")]},
        {"profile_id": "1", "results": [row("Cmax", 2.0, "Ok")]},
        {"profile_id": "2", "results": [row("Cmax", 2.0, "Ok")]}
    ]));
    let f = fake("joined", WRITE, Some(canned), Duration::from_secs(20));
    let mut request = request();
    request.terminal = None;
    request.tau = None;
    request.iv_bolus_c0 = mantra_predictive_check::nca::IvBolusC0::None;
    request.metrics = vec![
        MetricRequest {
            metric: NcaMetric::Cmax,
            provider: Provider::Opnca,
        },
        MetricRequest {
            metric: NcaMetric::Cmax,
            provider: Provider::Mantra,
        },
    ];
    let summary = nca_check(
        NcaSources {
            endpoints: &["CP".to_string()],
            model_hash: "sha256:m",
            population: &population,
            time_unit: None,
            simulation: &simulation,
        },
        &request,
        Some(&f.opnca),
    )
    .unwrap();
    assert_eq!(summary.providers.len(), 2);
    assert_eq!(summary.providers[1].provider, Provider::Opnca);
    assert_eq!(summary.providers[1].version, "opnca 0.1.4");
    for m in &summary.metrics {
        assert_eq!(m.observed[0].value, Some(2.0), "{:?}", m.provider);
        assert_eq!(m.simulated[0].median, Some(2.0));
        assert_eq!(m.profiles[0].defined_replicates, 2);
    }
}

/// The request's other settings reach opnca as stated: linear integration, no C0 back-extrapolation,
/// and with no terminal rule or tau no flag for either, so opnca's own defaults are never assumed.
#[cfg(unix)]
#[test]
fn linear_integration_and_no_terminal_rule_are_passed_as_declared() {
    use fake::*;
    use mantra_predictive_check::nca::{IvBolusC0, NcaMetric};
    let f = fake("linear", WRITE, Some(canned()), Duration::from_secs(20));
    let mut request = request();
    request.integration =
        mantra_engine::derived_metrics::sampled_profile::SampleInterpolation::LinearTrapezoid;
    request.iv_bolus_c0 = IvBolusC0::None;
    request.terminal = None;
    request.tau = None;
    let (_, record) = mantra_predictive_check::opnca::run(
        &f.opnca,
        &request,
        &profiles(),
        &instances(),
        &[NcaMetric::Cmax, NcaMetric::LambdaZ],
    )
    .unwrap();
    let joined = record.arguments.join(" ");
    assert!(
        joined.contains(
            "--integration linear --iv-bolus-c0 none --metrics cmax,lambda_z --format json"
        ),
        "{joined}"
    );
    assert!(!joined.contains("--terminal-min-points"), "{joined}");
    assert!(!joined.contains("--tau"), "{joined}");
    let seen = std::fs::read_to_string(f.dir.join("args.txt")).unwrap();
    assert!(seen.contains("--integration\nlinear\n"), "{seen}");
}

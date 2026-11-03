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

//! `mantra qsp simulate`'s trajectories (issue #329, `docs/qsp.md` "Trajectories"): the values
//! are checked against the scipy oracle (`validation/qsp_calibration/oracle.py`), never against
//! MANTRA's own compile path.

use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use mantra_qsp::protocol::{Action, Intervention, QspProtocol, Split};
use mantra_qsp::trajectories::{output_measurements, simulate, Trajectories, TRAJECTORIES_SCHEMA};

const EXAMPLE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../examples/models/qsp-ligand-receptor-signal"
);

fn read(name: &str) -> Vec<u8> {
    std::fs::read(format!("{EXAMPLE}/{name}")).unwrap()
}

fn package() -> ModelPackage {
    load_model_package(&read("model.json")).unwrap().package
}

fn protocol() -> QspProtocol {
    serde_json::from_slice(&read("protocol.json")).unwrap()
}

fn threads(n: usize) -> RuntimePolicy {
    RuntimePolicy {
        num_threads: Some(n),
        ..RuntimePolicy::default()
    }
}

fn value(trajectories: &Trajectories, experiment: &str, endpoint: &str, time: f64) -> f64 {
    let experiment = trajectories
        .experiments
        .iter()
        .find(|e| e.id == experiment)
        .unwrap();
    let endpoint = experiment
        .endpoints
        .iter()
        .find(|e| e.endpoint == endpoint)
        .unwrap();
    let k = endpoint.times.iter().position(|&t| t == time).unwrap();
    endpoint.values[k]
}

/// Each experiment, in both splits, reaches the oracle's trajectory, and an output at the
/// re-dose's time reads the state before it.
#[test]
fn each_experiments_trajectory_is_the_oracles() {
    let trajectories = simulate(&package(), &protocol(), None, &threads(1)).unwrap();
    assert_eq!(trajectories.schema_version, TRAJECTORIES_SCHEMA);
    let ids: Vec<&str> = trajectories
        .experiments
        .iter()
        .map(|e| e.id.as_str())
        .collect();
    assert_eq!(
        ids,
        ["low", "high", "high_inhibited", "rechallenge", "mid"],
        "experiments in the protocol's order"
    );
    let mid = &trajectories.experiments[4];
    assert_eq!(mid.split, Split::Validation);
    assert_eq!(mid.endpoints[0].unit.as_deref(), Some("nmol/L"));
    // (experiment, time, COMPLEX, SIGNAL) at the package's values, from the oracle.
    let oracle = [
        ("low", 1.0, 0.4399936928034256, 0.2555016777525133),
        ("low", 24.0, 0.15334246756333442, 0.6359405486653491),
        (
            "high_inhibited",
            6.0,
            1.7181084503659243,
            0.9505966152956523,
        ),
        ("rechallenge", 24.0, 0.15334246756331957, 0.6359405486653249),
        ("rechallenge", 36.0, 1.3179964047337225, 4.464589894204457),
        ("mid", 6.0, 1.0645769656773805, 3.0151948660434376),
    ];
    for (experiment, time, complex, signal) in oracle {
        for (endpoint, expected) in [("COMPLEX", complex), ("SIGNAL", signal)] {
            let got = value(&trajectories, experiment, endpoint, time);
            assert!(
                (got - expected).abs() / expected < 1e-6,
                "{experiment} {endpoint} at {time}: {got} against {expected}"
            );
        }
    }
    // The inhibitor acts on the signal only; the step sequence also follows the signal, so
    // the complex agrees to the solver's tolerance, not bitwise.
    let (high, inhibited) = (
        value(&trajectories, "high", "COMPLEX", 6.0),
        value(&trajectories, "high_inhibited", "COMPLEX", 6.0),
    );
    assert!(
        (high - inhibited).abs() / high < 1e-8,
        "{high} against {inhibited}"
    );
}

/// The grid adds evenly spaced times from the state start to the last declared output time, and
/// leaves the declared times' values unchanged.
#[test]
fn a_grid_adds_times_without_moving_the_declared_ones() {
    let plain = simulate(&package(), &protocol(), None, &threads(1)).unwrap();
    let gridded = simulate(&package(), &protocol(), Some(5), &threads(1)).unwrap();
    assert_eq!(gridded.grid_points, Some(5));
    let times = &gridded.experiments[0].endpoints[0].times;
    // 11 declared times; the grid 0, 12, 24, 36, 48 shares four of them.
    assert_eq!(times.len(), 12);
    assert_eq!(times[0], 0.0);
    assert!(times.windows(2).all(|w| w[0] < w[1]));
    for time in [1.0, 24.0, 48.0] {
        assert_eq!(
            value(&plain, "low", "SIGNAL", time),
            value(&gridded, "low", "SIGNAL", time)
        );
    }
    let error = output_measurements(&protocol(), Some(1))
        .unwrap_err()
        .to_string();
    assert!(error.contains("at least two points"), "{error}");
}

/// The report's bytes do not depend on the thread count.
#[test]
fn the_trajectories_are_the_same_bytes_at_any_thread_count() {
    let bytes = |n| {
        serde_json::to_vec(&simulate(&package(), &protocol(), Some(7), &threads(n)).unwrap())
            .unwrap()
    };
    let one = bytes(1);
    assert_eq!(one, bytes(2));
    assert_eq!(one, bytes(8));
}

/// An output at an unordered intervention's time is refused by name; a state start needs no
/// order, since it always acts first.
#[test]
fn an_output_at_an_unordered_intervention_is_refused_by_name() {
    let mut unordered = protocol();
    let rechallenge = unordered
        .experiments
        .iter_mut()
        .find(|e| e.id == "rechallenge")
        .unwrap();
    rechallenge.interventions[0].order = None;
    let error = simulate(&package(), &unordered, None, &threads(1))
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("experiment rechallenge reports endpoint COMPLEX at 24")
            && error.contains("give the intervention an order"),
        "{error}"
    );

    let mut started = protocol();
    started.experiments[0].interventions.push(Intervention {
        time: 0.0,
        order: None,
        action: Action::StateStart,
    });
    let trajectories = simulate(&package(), &started, Some(3), &threads(1)).unwrap();
    assert_eq!(trajectories.experiments[0].endpoints[0].times[0], 0.0);
}

/// An experiment the solver cannot follow keeps its place, names its failure and reports no
/// value; the others are unchanged.
#[test]
fn a_failed_experiment_keeps_its_place_with_its_failure() {
    let mut extreme = protocol();
    let mid = extreme
        .conditions
        .iter_mut()
        .find(|c| c.id == "mid_ligand")
        .unwrap();
    *mid.values.get_mut("L0").unwrap() = serde_json::from_value(serde_json::json!(1e300)).unwrap();
    let trajectories = simulate(&package(), &extreme, None, &threads(2)).unwrap();
    let failed = &trajectories.experiments[4];
    assert_eq!(failed.id, "mid");
    assert!(
        failed
            .failure
            .as_deref()
            .is_some_and(|f| f.contains("non-finite")),
        "{failed:?}"
    );
    assert!(failed.endpoints.is_empty());
    let plain = simulate(&package(), &protocol(), None, &threads(1)).unwrap();
    assert_eq!(trajectories.experiments[..4], plain.experiments[..4]);
}

/// Two interventions at one time, both ordered: an output there reads the state before the first
/// of them, and the second still acts. One of them unordered makes the output's order undecidable
/// and it is refused by name.
#[test]
fn an_output_at_two_ordered_interventions_reads_the_state_before_both() {
    let second_dose = |order: Option<i32>| {
        let mut doubled = protocol();
        let rechallenge = doubled
            .experiments
            .iter_mut()
            .find(|e| e.id == "rechallenge")
            .unwrap();
        let mut dose = rechallenge.interventions[0].clone();
        dose.order = order;
        rechallenge.interventions.push(dose);
        doubled
    };
    let plain = simulate(&package(), &protocol(), None, &threads(1)).unwrap();
    let doubled = simulate(&package(), &second_dose(Some(20)), None, &threads(1)).unwrap();
    assert_eq!(
        value(&doubled, "rechallenge", "COMPLEX", 24.0),
        value(&plain, "rechallenge", "COMPLEX", 24.0)
    );
    assert!(
        value(&doubled, "rechallenge", "COMPLEX", 36.0)
            > value(&plain, "rechallenge", "COMPLEX", 36.0)
    );
    let error = simulate(&package(), &second_dose(None), None, &threads(1))
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("experiment rechallenge reports endpoint COMPLEX at 24")
            && error.contains("give the intervention an order"),
        "{error}"
    );
}

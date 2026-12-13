use mantra_api::engine::{observation_nll, Prediction, PredictionRecordState};
use mantra_api::model::ResidualError;
use mantra_api::types::SubjectId;
use mantra_reference::likelihood::reference_record_nll;
use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn temporary_path(label: &str) -> PathBuf {
    std::env::temp_dir().join(format!("mantra-{label}-{}.json", std::process::id()))
}

#[test]
fn cli_information_monte_carlo_expected_fim_runs_and_outputs_valid_schema() {
    let output = temporary_path("mc-fim");
    let status = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args([
            "information",
            "fixtures/one_compartment_oral.model.json",
            "fixtures/one_compartment_oral.events.json",
            "--kind",
            "monte_carlo_expected_fim",
            "--samples",
            "10",
            "--seed",
            "42",
            "--output",
        ])
        .arg(&output)
        .status()
        .unwrap();

    assert!(status.success());
    let matrix: Value = serde_json::from_slice(&fs::read(&output).unwrap()).unwrap();
    assert_eq!(matrix["kind"], "monte_carlo_expected_fim");
    assert_eq!(matrix["chart"], "log-positive");
    assert_eq!(matrix["parameters"].as_array().unwrap().len(), 3);
    assert_eq!(matrix["values"].as_array().unwrap().len(), 3);

    // Verify diagonals are strictly positive
    for i in 0..3 {
        let diag = matrix["values"][i][i].as_f64().unwrap();
        assert!(diag > 0.0, "diagonal {i} must be positive, got {diag}");
    }

    fs::remove_file(output).unwrap();
}

#[test]
fn cli_information_matrix_free_checks_pass() {
    for kind in [
        "individual_expected_fim_at_eta_zero",
        "conditional_gauss_newton",
        "population_observed_hessian",
    ] {
        let status = Command::new(env!("CARGO_BIN_EXE_mantra"))
            .current_dir(root())
            .args([
                "information",
                "fixtures/one_compartment_oral.model.json",
                "fixtures/one_compartment_oral.events.json",
                "--kind",
                kind,
                "--matrix-free-check",
            ])
            .status()
            .unwrap();
        assert!(status.success(), "matrix-free check failed for {kind}");
    }
}

#[test]
fn clean_room_likelihood_reference_matches_engine_observation_nll() {
    let residual_models = [
        ResidualError::Additive { sigma_add: 0.5 },
        ResidualError::Proportional { sigma_prop: 0.15 },
        ResidualError::Combined {
            sigma_add: 0.2,
            sigma_prop: 0.1,
        },
        ResidualError::Power {
            sigma_prop: 0.15,
            power: 1.3,
        },
        ResidualError::CombinedSd {
            sigma_add: 0.2,
            sigma_prop: 0.1,
        },
        ResidualError::LogNormal { sigma_log: 0.25 },
    ];

    let predictions = [0.5, 1.2, 5.0, 15.0];
    let observations = [0.45, 1.35, 4.8, 16.2];

    for residual in &residual_models {
        for (&pred, &obs) in predictions.iter().zip(&observations) {
            let row = Prediction {
                record_values: Default::default(),
                state: None,
                clocks: None,
                subject: SubjectId("sub1".into()),
                time: 1.0,
                source_row: 1,
                endpoint: 0,
                prediction: pred,
                record_state: PredictionRecordState::Observed,
                observation: Some(obs),
                lloq: None,
                uloq: None,
                exclusion_reason: None,
                lag: None,
                summary: None,
            };

            let engine_nll = observation_nll(&[row], residual).unwrap();
            let ref_nll = reference_record_nll(
                residual,
                pred,
                Some(obs),
                mantra_api::types::CensoringLimits::NONE,
            )
            .unwrap();

            assert!(
                (engine_nll - ref_nll).abs() < 1e-12,
                "Continuous NLL mismatch for {residual:?}: engine={engine_nll}, ref={ref_nll}"
            );
        }

        // Test censored (BLQ) branch with predictions spanning both sides of the LLOQ
        let pred_censored = [0.8, 1.0, 1.2];
        for &pred in &pred_censored {
            let lloq = 1.0;
            let row = Prediction {
                record_values: Default::default(),
                state: None,
                clocks: None,
                subject: SubjectId("sub1".into()),
                time: 1.0,
                source_row: 1,
                endpoint: 0,
                prediction: pred,
                record_state: PredictionRecordState::Censored,
                observation: None,
                lloq: Some(lloq),
                uloq: None,
                exclusion_reason: None,
                lag: None,
                summary: None,
            };

            let engine_nll = observation_nll(&[row], residual).unwrap();
            let ref_nll = reference_record_nll(
                residual,
                pred,
                None,
                mantra_api::types::CensoringLimits::new(Some(lloq), None),
            )
            .unwrap();

            assert!(
                (engine_nll - ref_nll).abs() < 1e-6,
                "Censored NLL mismatch for {residual:?}: engine={engine_nll}, ref={ref_nll}"
            );
        }
    }
}

//! The Rust half of `validation/scripts/critical_values_oracle.py` (issue #195): the production
//! weighted chi-square law and weighted-reference operator, driven by a JSON file the oracle writes
//! and read back by it. Writes no committed report (the oracle's report carries the provenance), and
//! nothing here decides a result: it only evaluates.
//!
//! ```text
//! cargo run --release -p mantra-information --example critical_values_oracle -- law IN.json OUT.json
//! cargo run --release -p mantra-information --example critical_values_oracle -- operator IN.json OUT.json
//! ```
//!
//! `law`: `{"cases": [{"weights": [..], "xs": [..], "levels": [..]}]}` to each case's survival and
//! distribution function at `xs`, its upper quantiles at `levels` (`P(Q > c) = level`), the series'
//! length and its truncation bound, or the named refusal.
//!
//! `operator`: `{"cases": [{"parameters", "score", "subject_scores", "information", "tested",
//! "levels", "bootstrap"}]}` to the score test and its weighted reference.

use mantra_information::score_calibration::{
    weighted_reference, WeightBootstrap, WeightedReferenceRequest,
};
use mantra_information::score_test::{
    score_test_from, ScoreTestDeclaration, ScoreTestInputs, ScoreTestPartition,
};
use mantra_model::weighted_chi_square::WeightedChiSquare;
use serde_json::{json, Value};

fn floats(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .expect("an array")
        .iter()
        .map(|v| v.as_f64().expect("a number"))
        .collect()
}

fn law(case: &Value) -> Value {
    let weights = floats(&case["weights"]);
    let law = match WeightedChiSquare::new(&weights) {
        Ok(law) => law,
        Err(error) => return json!({"weights": weights, "refused": error.to_string()}),
    };
    let xs = floats(&case["xs"]);
    let levels = floats(&case["levels"]);
    let quantiles: Vec<Value> = levels
        .iter()
        .map(|&level| match law.quantile(1.0 - level) {
            Ok(value) => json!({"level": level, "value": value}),
            Err(error) => json!({"level": level, "refused": error.to_string()}),
        })
        .collect();
    json!({
        "weights": law.weights(),
        "terms": law.terms(),
        "truncation_bound": law.truncation_bound(),
        "sf": xs.iter().map(|&x| law.sf(x)).collect::<Vec<_>>(),
        "cdf": xs.iter().map(|&x| law.cdf(x)).collect::<Vec<_>>(),
        "quantiles": quantiles,
    })
}

fn operator(case: &Value) -> Value {
    let strings = |value: &Value| -> Vec<String> {
        value
            .as_array()
            .expect("an array")
            .iter()
            .map(|v| v.as_str().expect("a string").to_string())
            .collect()
    };
    let matrix = |value: &Value| -> Vec<Vec<f64>> {
        value
            .as_array()
            .expect("an array")
            .iter()
            .map(floats)
            .collect()
    };
    let note = || "critical_values_oracle fixture".to_string();
    let inputs = ScoreTestInputs {
        parameters: strings(&case["parameters"]),
        score: floats(&case["score"]),
        subject_scores: matrix(&case["subject_scores"]),
        information: matrix(&case["information"]),
        declaration: ScoreTestDeclaration {
            objective: note(),
            score: note(),
            information_kind: note(),
            information_expectation: note(),
            chart: note(),
            random_effect_treatment: note(),
            nuisance_treatment: note(),
            reference_distribution: note(),
        },
    };
    let partition = ScoreTestPartition::tested(strings(&case["tested"]));
    let result = match score_test_from(&inputs, &partition) {
        Ok(result) => result,
        Err(error) => return json!({"refused": error.to_string()}),
    };
    let bootstrap = case
        .get("bootstrap")
        .filter(|b| !b.is_null())
        .map(|b| WeightBootstrap {
            draws: b["draws"].as_u64().expect("draws") as usize,
            seed: b["seed"].as_u64().expect("seed"),
        });
    let request = WeightedReferenceRequest {
        levels: floats(&case["levels"]),
        bootstrap,
    };
    match weighted_reference(&inputs, &partition, &result, &request) {
        Ok(reference) => json!({"result": result, "weighted_reference": reference}),
        Err(error) => json!({"result": result, "refused": error.to_string()}),
    }
}

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let [mode, input, output] = arguments.as_slice() else {
        eprintln!("usage: critical_values_oracle (law|operator) IN.json OUT.json");
        std::process::exit(2);
    };
    let document: Value =
        serde_json::from_str(&std::fs::read_to_string(input).expect("read the input"))
            .expect("the input is JSON");
    let cases = document["cases"].as_array().expect("cases");
    let evaluated: Vec<Value> = cases
        .iter()
        .map(|case| match mode.as_str() {
            "law" => law(case),
            "operator" => operator(case),
            other => {
                eprintln!("unknown mode {other}");
                std::process::exit(2);
            }
        })
        .collect();
    let text = serde_json::to_string_pretty(&json!({"cases": evaluated})).expect("serialize");
    std::fs::write(output, text + "\n").expect("write the output");
}

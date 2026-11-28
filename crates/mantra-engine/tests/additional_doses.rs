//! A source with `ADDL`/`II` (issue #318) binds to the same population as the source with every
//! implied dose written out as its own row: the two documents differ only in the rows their
//! repeated doses carry, and every subject's Laplace evaluation agrees to the bit.

use mantra_data::{bind_csv, compile_events, DataBindingProfile};
use mantra_engine::evaluate_population;
use mantra_model::{load_model_package, RuntimePolicy};
use serde_json::{json, Value};

const MODEL: &[u8] = include_bytes!("../../../fixtures/one_compartment_oral.model.json");

fn profile(addl: bool) -> DataBindingProfile {
    let mut profile: Value = serde_json::from_str(include_str!(
        "../../../fixtures/one_compartment_oral.binding.json"
    ))
    .unwrap();
    if addl {
        profile["columns"]["addl"] = json!("ADDL");
        profile["columns"]["ii"] = json!("II");
    }
    serde_json::from_value(profile).unwrap()
}

#[test]
fn additional_doses_evaluate_as_the_doses_written_out() {
    let observations = "s1,6,0,,3.1,0,0,,1\n\
                        s1,30,0,,4.2,0,0,,1\n\
                        s1,54,0,,4.9,0,0,,1\n\
                        s2,2,0,,1.4,0,0,,1\n\
                        s2,20,0,,2.0,0,0,,1\n";
    let header = "ID,TIME,EVID,AMT,DV,MDV,CENS,LLOQ,ORDER";
    let explicit = format!(
        "{header}\ns1,0,1,100,,1,0,,0\ns1,24,1,100,,1,0,,0\ns1,48,1,100,,1,0,,0\n\
         s2,0,1,80,,1,0,,0\ns2,12,1,80,,1,0,,0\n{observations}"
    );
    let with_addl = {
        let rows: String = observations
            .lines()
            .map(|row| format!("{row},,\n"))
            .collect();
        format!("{header},ADDL,II\ns1,0,1,100,,1,0,,0,2,24\ns2,0,1,80,,1,0,,0,1,12\n{rows}")
    };
    let explicit = bind_csv(&profile(false), explicit.as_bytes())
        .document
        .expect("explicit binds");
    let expanded = bind_csv(&profile(true), with_addl.as_bytes())
        .document
        .expect("ADDL binds");
    assert_eq!(explicit.records.len(), expanded.records.len());

    let plan = load_model_package(MODEL)
        .unwrap()
        .package
        .compile()
        .unwrap();
    let policy = RuntimePolicy::default();
    let left =
        evaluate_population(&plan, &compile_events(&explicit.records).unwrap(), &policy).unwrap();
    let right =
        evaluate_population(&plan, &compile_events(&expanded.records).unwrap(), &policy).unwrap();
    assert!(left.objective.is_some());
    assert_eq!(
        left.objective.map(f64::to_bits),
        right.objective.map(f64::to_bits)
    );
    for (a, b) in left.subjects.iter().zip(&right.subjects) {
        assert_eq!(a.laplace_nll.to_bits(), b.laplace_nll.to_bits());
        let values = |s: &mantra_engine::SubjectEvaluation| -> Vec<u64> {
            s.predictions
                .iter()
                .map(|p| p.prediction.to_bits())
                .collect()
        };
        assert_eq!(values(a), values(b));
    }
}

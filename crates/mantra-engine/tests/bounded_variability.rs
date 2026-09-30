//! Issue #109: a `bounded_variability` declaration states which parameter an eta acts on, so the
//! variability reports read the declared parameter and its declared chart instead of guessing the
//! link from the expression graph.

use mantra_engine::diagnostics::extract_parameter_variabilities;
use mantra_model::{load_model_package, ParameterDomain};

fn plan(bytes: &[u8]) -> mantra_model::ExecutableModelPlan {
    load_model_package(bytes)
        .unwrap()
        .package
        .scientific_model
        .compile()
        .unwrap()
}

#[test]
fn variability_report_binds_each_declared_eta_to_its_bounded_parameter() {
    let plan = plan(include_bytes!(
        "../../../fixtures/one_compartment_oral_bounded_iiv.model.json"
    ));
    let reports = extract_parameter_variabilities(&plan);
    let ka = reports
        .iter()
        .find(|r| r.eta_id == "ETA_KA")
        .expect("ETA_KA is reported");
    // The declared individual parameter is a bare `fixed(Ka)` leaf, so an expression scan finds no
    // eta in it; the fallback would report a made-up positive parameter named after the eta.
    assert_eq!(ka.parameter_id, "Ka");
    assert_eq!(
        ka.domain,
        ParameterDomain::Bounded {
            lower: 0.01,
            upper: 10.0
        }
    );
    assert!((ka.typical_value - 1.2).abs() < 1e-12);
    // The chart-additive placement keeps the natural mean strictly inside the bounds and the
    // natural SD below the bound width, which the same eta on a log chart would not.
    assert!(ka.natural_mean > 0.01 && ka.natural_mean < 10.0);
    assert!(ka.natural_standard_deviation < 9.99);
    let cl = reports.iter().find(|r| r.eta_id == "ETA_CL").unwrap();
    assert_eq!(cl.parameter_id, "CL");
    assert_eq!(cl.domain, ParameterDomain::Positive);
}

//! Shared by the PostRe tests: one qualified fit of the simple population, made once per test
//! binary.

use std::sync::OnceLock;

use mantra_data::{compile_events, load_event_document, SegmentedPopulation};
use mantra_fit::uncertainty::{record_parameter_uncertainty, ParameterUncertaintyRequest};
use mantra_fit::{fit_with_optimizer, FitConfig, FitResult, OptimizerKind};
use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use mantra_postre::{build_bank, BankInputs, PostreRequest, SurfaceBank};

const MODEL: &[u8] =
    include_bytes!("../../../../validation/basic/fixtures/simple_initial.model.json");
const EVENTS: &[u8] =
    include_bytes!("../../../../validation/basic/fixtures/simple_population.events.json");

pub struct Base {
    pub package: ModelPackage,
    pub population: SegmentedPopulation,
    pub fit: FitResult,
}

pub fn base() -> &'static Base {
    static BASE: OnceLock<Base> = OnceLock::new();
    BASE.get_or_init(|| {
        let package = load_model_package(MODEL).unwrap().package;
        let document = load_event_document(EVENTS).unwrap().document;
        let population = compile_events(&document.records).unwrap();
        let plan = package.compile().unwrap();
        let policy = RuntimePolicy::default();
        let mut fit = fit_with_optimizer(
            OptimizerKind::Rtr,
            &plan,
            &population,
            &policy,
            &FitConfig::default(),
        )
        .unwrap();
        assert!(fit.converged);
        assert!(record_parameter_uncertainty(
            &package,
            &mut fit,
            &population,
            &policy,
            &ParameterUncertaintyRequest::default(),
        )
        .is_none());
        Base {
            package,
            population,
            fit,
        }
    })
}

pub fn request(bank: serde_json::Value) -> PostreRequest {
    serde_json::from_value(serde_json::json!({
        "schema_version": "mantra.postre-request/v1alpha1",
        "bank": bank,
    }))
    .unwrap()
}

#[allow(dead_code)]
pub fn build(
    request: &PostreRequest,
    threads: Option<usize>,
    parent: Option<&SurfaceBank>,
) -> SurfaceBank {
    let base = base();
    let policy = RuntimePolicy {
        num_threads: threads,
        ..RuntimePolicy::default()
    };
    build_bank(
        &BankInputs {
            package: &base.package,
            fit: &base.fit,
            population: &base.population,
            policy: &policy,
            parent,
        },
        request,
    )
    .unwrap()
}

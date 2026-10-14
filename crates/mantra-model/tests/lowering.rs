//! Issue #34: an analytical component written as the `generic_ode` it solves keeps what a reader
//! of the package sees (state names, route table, concentration endpoint) and is refused by name
//! where it cannot be exact. The numerical agreement with the closed forms is
//! `validation/model_composition`'s lowering oracle.

use mantra_model::composition::lower::{lower_package, CENTRAL_CONCENTRATION};
use mantra_model::routes::DoseShape;
use mantra_model::{
    load_model_package, CompiledComponent, ModelPackage, PredictionSource, StructuralComponent,
};

fn fixture(path: &str) -> ModelPackage {
    let bytes = std::fs::read(format!("{}/../../{path}", env!("CARGO_MANIFEST_DIR"))).unwrap();
    load_model_package(&bytes).unwrap().package
}

const SHAPES: [DoseShape; 4] = [
    DoseShape::IvBolus,
    DoseShape::IvInfusion,
    DoseShape::ExtravascularInstantaneous,
    DoseShape::ExtravascularFinite,
];

fn accepted(package: &ModelPackage) -> Vec<bool> {
    let table = package.compile().unwrap().kernel.route_table();
    SHAPES.iter().map(|shape| table.accepts(*shape)).collect()
}

#[test]
fn every_kind_keeps_its_state_names_and_its_route_table_shape_for_shape() {
    for (path, states) in [
        (
            "fixtures/one_compartment_oral.model.json",
            vec!["central", "depot"],
        ),
        (
            "fixtures/one_compartment_multi_route.model.json",
            vec!["central", "depot"],
        ),
        (
            "fixtures/mammillary_two_compartment.model.json",
            vec!["central", "peripheral_1"],
        ),
        (
            "fixtures/mammillary_four_compartment_extravascular.model.json",
            vec![
                "central",
                "peripheral_1",
                "peripheral_2",
                "peripheral_3",
                "depot_1",
            ],
        ),
        (
            "fixtures/one_compartment_michaelis_menten_multi_dose.model.json",
            vec!["central"],
        ),
        (
            "fixtures/one_compartment_transit_fixed_n.model.json",
            vec!["central"],
        ),
        (
            "fixtures/two_compartment_transit_savic_multi_route.model.json",
            vec!["central", "peripheral_1"],
        ),
        (
            "fixtures/two_compartment_matrix_exponential.model.json",
            vec![],
        ),
    ] {
        let original = fixture(path);
        let lowered = lower_package(&original).unwrap_or_else(|e| panic!("{path}: {e}"));
        let plan = lowered.package.compile().unwrap();
        assert!(
            matches!(plan.kernel, CompiledComponent::GenericOde(_)),
            "{path}"
        );
        if !states.is_empty() {
            assert_eq!(lowered.record.compartments, states, "{path}");
        }
        assert_eq!(
            accepted(&original),
            accepted(&lowered.package),
            "{path}: route table"
        );
    }
}

#[test]
fn a_concentration_endpoint_observes_the_lowered_output() {
    let lowered = lower_package(&fixture("fixtures/one_compartment_oral.model.json")).unwrap();
    let model = &lowered.package.scientific_model;
    assert_eq!(
        model.endpoints[0].prediction,
        PredictionSource::Output {
            id: mantra_model::SemanticId(CENTRAL_CONCENTRATION.into())
        }
    );
    let interface = model.interface.as_ref().unwrap();
    assert_eq!(interface.outputs[0].id.0, CENTRAL_CONCENTRATION);
    assert_eq!(
        lowered.record.concentration_output.as_deref(),
        Some(CENTRAL_CONCENTRATION)
    );
}

#[test]
fn the_lowered_states_are_amounts_in_the_unit_the_endpoints_imply() {
    // Without a declared endpoint unit the model does not say what its amounts are in.
    let unitless = lower_package(&fixture("fixtures/one_compartment_oral.model.json")).unwrap();
    let StructuralComponent::GenericOde { state_units, .. } =
        &unitless.package.scientific_model.components[0]
    else {
        panic!("lowered to a generic_ode");
    };
    assert!(state_units.is_empty());

    // In mg/L with a volume in L, every state is in mg, so the unit check reads the time unit
    // the kernel's rates imply (hours) from the lowered derivatives, as it did from the kernel.
    let mut package = fixture("fixtures/one_compartment_oral.model.json");
    package.scientific_model.endpoints[0].unit = Some(mantra_types::Unit::new("mg/L").unwrap());
    let lowered = lower_package(&package).unwrap();
    let StructuralComponent::GenericOde { state_units, .. } =
        &lowered.package.scientific_model.components[0]
    else {
        panic!("lowered to a generic_ode");
    };
    let milligram = mantra_types::Unit::new("mg").unwrap().signature().unwrap();
    for state in ["central", "depot"] {
        let unit = state_units[&mantra_model::SemanticId(state.into())]
            .signature()
            .unwrap();
        assert!(
            unit.dimension() == milligram.dimension()
                && (unit.scale() / milligram.scale() - 1.0).abs() < 1e-12,
            "{state}: {unit:?}"
        );
    }
    let plan = lowered.package.compile().unwrap();
    let implied = &plan.unit_report.implied_time_units;
    assert_eq!(implied.len(), 2, "{:?}", plan.unit_report);
    assert!(implied
        .iter()
        .all(|(_, time)| (time.scale() - 3600.0).abs() < 1e-9));
}

#[test]
fn a_narrowed_route_refuses_the_dose_shape_the_kernel_refused() {
    // A legacy `iv_bolus` one-compartment model accepts a bolus only; its lowering must refuse an
    // infusion, where an unnarrowed generic_ode intravenous route would accept it.
    let original = fixture("fixtures/one_compartment_iv_initial_state.model.json");
    let table = original.compile().unwrap().kernel.route_table();
    let lowered = lower_package(&original).unwrap();
    let lowered_table = lowered.package.compile().unwrap().kernel.route_table();
    for shape in SHAPES {
        assert_eq!(
            table.accepts(shape),
            lowered_table.accepts(shape),
            "{shape}"
        );
    }
    if !table.accepts(DoseShape::IvInfusion) {
        assert!(lowered_table.admit(DoseShape::IvInfusion).is_err());
    }
    let StructuralComponent::GenericOde { dosing, .. } =
        &lowered.package.scientific_model.components[0]
    else {
        panic!("lowered to a generic_ode");
    };
    let json = serde_json::to_string(dosing).unwrap();
    assert!(
        !table.accepts(DoseShape::IvInfusion) == json.contains("shapes"),
        "{json}"
    );
}

#[test]
fn what_cannot_be_written_exactly_is_refused_by_name() {
    for (path, needle) in [
        (
            "fixtures/one_compartment_zero_order_elimination_multi_dose.model.json",
            "stops at zero amount",
        ),
        (
            "fixtures/mammillary_multi_depot_absorption.model.json",
            "several depots",
        ),
        ("fixtures/mammillary_k0ka.model.json", "absorption submodel"),
    ] {
        let error = lower_package(&fixture(path)).unwrap_err().to_string();
        assert!(
            error.contains(needle) && error.contains("issue #34"),
            "{path}: {error}"
        );
    }
}

#[test]
fn a_generic_ode_is_its_own_lowering() {
    let original = fixture("fixtures/generic_ode_multi_route.model.json");
    let lowered = lower_package(&original).unwrap();
    assert_eq!(lowered.package.scientific_model, original.scientific_model);
}

//! The model/data unit boundary (issue #71).
//!
//! A model package and an event document are separate artifacts, so neither can prove the other's
//! scale. The numerical kernels run on raw scalars: a model whose clearance is `L/h` fed events
//! recorded in minutes evaluates without complaint and returns the wrong concentrations. This
//! function is the single place that compares the unit contract the *model* implies with the
//! canonical units the *events* declare, and rejects a mismatch instead of converting silently.
//! Conversion is the binding profile's job (`mantra_data::MultiplicativeUnitConversion`, whose
//! factor is itself checked against the units); by the time an event document exists its
//! canonical units are the ones the numbers are in.
//!
//! What the model can imply:
//! - **time**, from every first-order rate the components read (`absorption_rate`, transfer and
//!   elimination rates, `CL/V`, `Vmax/Km`): a rate in `1/h` fixes the time unit to `h`;
//! - **amount**, from a Michaelis–Menten `Km` and from `endpoint.unit * volume` for a concentration
//!   endpoint;
//! - **concentration**, from the declared `endpoint.unit` of a `central_concentration` endpoint.
//!
//! Anything the model does not declare is listed in the report rather than passed silently.
//!
//! Every unit on both sides is read under the model's and the events' declared unit definitions
//! merged (issue #240): a substance-tagged unit (`nmol{morphine}/L`) agrees only with the same
//! substance, and two definitions that declare one substance differently are refused by name.

use mantra_data::{CanonicalEventDocument, CanonicalEventUnits, DeclaredValueType};
use mantra_model::{ExecutableModelPlan, PredictionSource, StructuralComponent};
use mantra_types::unit_definitions::{ResolvedUnitDefinitions, UnitDefinitions};
use mantra_types::units::{engine, UnitSignature};
use mantra_types::{MantraError, Result, SemanticId, Unit};

/// What the boundary check verified and what it could not.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UnitBoundaryReport {
    pub verified: Vec<String>,
    pub unverified: Vec<String>,
}

fn signature(
    definitions: &ResolvedUnitDefinitions,
    symbol: &str,
    what: &str,
) -> Result<UnitSignature> {
    definitions
        .signature(symbol)
        .map_err(|e| MantraError::Validation(format!("event document {what} unit: {e}")))
}

fn model_signature(
    definitions: &ResolvedUnitDefinitions,
    unit: &Unit,
    what: &str,
) -> Result<UnitSignature> {
    definitions
        .signature(&unit.symbol)
        .map_err(|e| MantraError::Validation(format!("{what} unit: {e}")))
}

/// The definitions both sides' units are read under: the model's and the events', merged, a
/// substance or equivalence both declare declared alike (issue #240).
pub fn boundary_definitions(
    plan: &ExecutableModelPlan,
    events: Option<&UnitDefinitions>,
) -> Result<ResolvedUnitDefinitions> {
    let model = ResolvedUnitDefinitions::from_optional(plan.model.unit_definitions.as_ref())
        .map_err(|e| MantraError::Validation(format!("the model's unit definitions: {e}")))?;
    let events = ResolvedUnitDefinitions::from_optional(events)
        .map_err(|e| MantraError::Validation(format!("the events' unit definitions: {e}")))?;
    model.merge(&events).map_err(|e| {
        MantraError::Validation(format!(
            "the model's and the events' unit definitions disagree: {e}"
        ))
    })
}

/// Every check of `plan` against an event document (issues #71, #34, #303, #240): its input
/// ports, its clocks and processed values, and, where the document declares canonical units, the
/// unit contract the model implies, with every unit read under both sides' definitions merged.
pub fn validate_events_against_plan(
    plan: &ExecutableModelPlan,
    document: &CanonicalEventDocument,
) -> Result<UnitBoundaryReport> {
    let definitions = boundary_definitions(plan, document.unit_definitions.as_ref())?;
    // Issue #495: what the document's bound resets need of the plan.
    crate::bound_resets::check(plan, document)?;
    // Issue #401: the series and record values an event process reads.
    crate::time_to_event::check_declarations(plan, document)?;
    let mut report = input_ports_with(plan, document, &definitions)?;
    let clocks = clock_units_with(plan, document.units.as_ref(), &definitions)?;
    report.verified.extend(clocks.verified);
    report.unverified.extend(clocks.unverified);
    if let Some(units) = &document.units {
        let contract = plan_units_with(plan, units, &definitions)?;
        report.verified.extend(contract.verified);
        report.unverified.extend(contract.unverified);
    }
    Ok(report)
}

fn same(a: &UnitSignature, b: &UnitSignature) -> bool {
    a.agrees(b, 1e-9)
}

struct Boundary<'a> {
    plan: &'a ExecutableModelPlan,
    definitions: &'a ResolvedUnitDefinitions,
    time: UnitSignature,
    amount: UnitSignature,
    concentration: UnitSignature,
    units: &'a CanonicalEventUnits,
    report: UnitBoundaryReport,
}

impl Boundary<'_> {
    fn declared(&self, id: &SemanticId) -> Option<UnitSignature> {
        let model = &self.plan.model;
        let unit = model
            .individual_parameters
            .iter()
            .find(|p| &p.id == id)
            .map(|p| &p.unit)
            .or_else(|| {
                model
                    .parameters
                    .iter()
                    .find(|p| &p.id == id)
                    .map(|p| &p.unit)
            })?;
        self.definitions.signature(&unit.symbol).ok()
    }

    fn model_err(&self, message: String) -> MantraError {
        MantraError::Validation(format!("model/data unit mismatch: {message}"))
    }

    /// `rate` is a per-time quantity: its inverse must be the events' time unit.
    fn check_rate(&mut self, role: &str, rate: UnitSignature) -> Result<()> {
        let implied = rate
            .powi(-1)
            .map_err(|e| MantraError::Validation(e.to_string()))?;
        if !same(&implied, &self.time) {
            return Err(self.model_err(format!(
                "{role} implies a time unit of scale {:e} s but the events use `{}` (scale {:e} s); \
convert the events (data binding) or re-declare the model",
                implied.scale(),
                self.units.time,
                self.time.scale()
            )));
        }
        self.report.verified.push(format!(
            "{role}: time unit agrees with `{}`",
            self.units.time
        ));
        Ok(())
    }

    fn flow_over_volume(&self, cl: &SemanticId, v: &SemanticId) -> Option<UnitSignature> {
        self.declared(cl)?.div(&self.declared(v)?).ok()
    }

    fn check_component(&mut self, component: &StructuralComponent) -> Result<()> {
        use StructuralComponent as S;
        match component {
            S::OneCompartmentLinear {
                clearance, volume, ..
            } => {
                if let Some(rate) = self.flow_over_volume(clearance, volume) {
                    self.check_rate("clearance/volume", rate)?;
                }
                if let Some(ka) = component
                    .one_compartment_absorption_rate()
                    .and_then(|id| self.declared(id))
                {
                    self.check_rate("absorption rate", ka)?;
                }
            }
            S::MammillaryLinear {
                central_clearance,
                central_volume,
                peripherals,
                ..
            }
            | S::TransitAbsorptionLinear {
                central_clearance,
                central_volume,
                peripherals,
                ..
            } => {
                if let Some(rate) = self.flow_over_volume(central_clearance, central_volume) {
                    self.check_rate("central clearance/volume", rate)?;
                }
                for p in peripherals {
                    if let Some(rate) = self.flow_over_volume(&p.clearance, &p.volume) {
                        self.check_rate("peripheral clearance/volume", rate)?;
                    }
                }
            }
            S::OneCompartmentMichaelisMenten { vmax, km, .. } => {
                if let (Some(vm), Some(k)) = (self.declared(vmax), self.declared(km)) {
                    if !same(&k, &self.amount) {
                        return Err(self.model_err(format!(
                            "Michaelis-Menten Km is an amount but its unit differs from the \
events' amount unit `{}`",
                            self.units.amount
                        )));
                    }
                    let rate = vm
                        .div(&k)
                        .map_err(|e| MantraError::Validation(e.to_string()))?;
                    self.check_rate("Vmax/Km", rate)?;
                }
            }
            S::MatrixExponential {
                transfers,
                eliminations,
                ..
            } => {
                for t in transfers {
                    if let Some(rate) = self.declared(&t.rate) {
                        self.check_rate("transfer rate", rate)?;
                    }
                }
                for e in eliminations {
                    if let Some(rate) = self.declared(&e.rate) {
                        self.check_rate("elimination rate", rate)?;
                    }
                }
            }
            S::OneCompartmentZeroOrderElimination { k0, .. } => {
                if let Some(k) = self.declared(k0) {
                    let per_time = self
                        .amount
                        .div(&self.time)
                        .map_err(|e| MantraError::Validation(e.to_string()))?;
                    if !same(&k, &per_time) {
                        return Err(self.model_err(format!(
                            "zero-order elimination rate k0 must be `{}`/`{}`",
                            self.units.amount, self.units.time
                        )));
                    }
                    self.report
                        .verified
                        .push("k0: amount/time agrees with the events".into());
                }
            }
            S::GenericOde {
                id,
                dosing,
                state_units,
                ..
            } => {
                let prefix = format!("generic_ode {}:", id.0);
                let implied: Vec<_> = self
                    .plan
                    .unit_report
                    .implied_time_units
                    .iter()
                    .filter(|(label, _)| label.starts_with(&prefix))
                    .cloned()
                    .collect();
                if implied.is_empty() {
                    self.report.unverified.push(format!(
                        "generic_ode {}: no derivative has a declared state unit (state_units), so \
its scale against the events is not verified",
                        id.0
                    ));
                }
                for (label, time) in implied {
                    if !same(&time, &self.time) {
                        return Err(self.model_err(format!(
                            "{label} implies a time unit of scale {:e} s but the events use `{}` \
(scale {:e} s); convert the events (data binding) or re-declare the model",
                            time.scale(),
                            self.units.time,
                            self.time.scale()
                        )));
                    }
                    self.report.verified.push(format!(
                        "{label}: time unit agrees with `{}`",
                        self.units.time
                    ));
                }
                let transit_rate = dosing.transit_fields().map(|(rate, _)| rate);
                if let Some(rate) = transit_rate.and_then(|id| self.declared(id)) {
                    self.check_rate("transit rate", rate)?;
                }
                // A dose adds its recorded amount to the dosed compartment's state unchanged, so
                // that state must be in the events' amount unit (every route's, for a route set).
                // A spatial field accepts no dose (issue #22, refused when a subject has one).
                let dosed = if self.plan.spatial_fields.is_empty() {
                    dosing.dosed_compartments()
                } else {
                    Vec::new()
                };
                for target in dosed {
                    if let Some(unit) = state_units.get(target) {
                        let state = model_signature(
                            self.definitions,
                            unit,
                            &format!("state {}", target.0),
                        )?;
                        if !same(&state, &self.amount) {
                            return Err(self.model_err(format!(
                            "generic_ode {}: dosed compartment `{}` is declared in `{}` but the \
events' amount unit is `{}`",
                            id.0, target.0, unit.symbol, self.units.amount
                        )));
                        }
                        self.report.verified.push(format!(
                            "generic_ode {}: dosed state `{}` agrees with the events' amount unit",
                            id.0, target.0
                        ));
                    } else {
                        self.report.unverified.push(format!(
                        "generic_ode {}: dosed compartment `{}` declares no state unit, so the dose \
amount scale is not verified",
                        id.0, target.0
                    ));
                    }
                }
            }
        }
        Ok(())
    }

    fn volume_of(&self, component: &StructuralComponent) -> Option<UnitSignature> {
        match component {
            StructuralComponent::OneCompartmentLinear { volume, .. }
            | StructuralComponent::OneCompartmentMichaelisMenten { volume, .. }
            | StructuralComponent::OneCompartmentZeroOrderElimination { volume, .. } => {
                self.declared(volume)
            }
            StructuralComponent::MammillaryLinear { central_volume, .. }
            | StructuralComponent::TransitAbsorptionLinear { central_volume, .. } => {
                self.declared(central_volume)
            }
            _ => None,
        }
    }

    fn check_endpoints(&mut self) -> Result<()> {
        for endpoint in &self.plan.model.endpoints {
            let Some(unit) = &endpoint.unit else {
                self.report.unverified.push(format!(
                    "endpoint {} declares no unit, so its observations are not checked against the \
events' concentration/amount units",
                    endpoint.id.0
                ));
                continue;
            };
            let sig = model_signature(
                self.definitions,
                unit,
                &format!("endpoint {}", endpoint.id.0),
            )?;
            match &endpoint.prediction {
                PredictionSource::CentralConcentration => {
                    if !same(&sig, &self.concentration) {
                        return Err(self.model_err(format!(
                            "endpoint {} is a concentration declared in `{}` but the events' \
concentration unit is `{}`",
                            endpoint.id.0, unit.symbol, self.units.concentration
                        )));
                    }
                    if let Some(volume) = self
                        .plan
                        .model
                        .components
                        .iter()
                        .find(|c| c.id() == &endpoint.component)
                        .and_then(|c| self.volume_of(c))
                    {
                        let implied_amount = sig
                            .mul(&volume)
                            .map_err(|e| MantraError::Validation(e.to_string()))?;
                        if !same(&implied_amount, &self.amount) {
                            return Err(self.model_err(format!(
                                "endpoint {} concentration `{}` times the model volume is not the \
events' amount unit `{}`",
                                endpoint.id.0, unit.symbol, self.units.amount
                            )));
                        }
                    }
                }
                // An output's unit is its own declaration, checked against the endpoint's unit
                // by the model's unit check (issue #34); it is not an events unit.
                PredictionSource::Output { .. } => {}
                PredictionSource::Compartment { .. } => {
                    if !same(&sig, &self.amount) {
                        return Err(self.model_err(format!(
                            "endpoint {} predicts a compartment amount declared in `{}` but the \
events' amount unit is `{}`",
                            endpoint.id.0, unit.symbol, self.units.amount
                        )));
                    }
                }
            }
            self.report.verified.push(format!(
                "endpoint {}: `{}` agrees with the events",
                endpoint.id.0, unit.symbol
            ));
        }
        Ok(())
    }
}

/// The clock unit rule (issue #303): every `time` leaf's declared unit must equal the events'
/// time unit in scale, so a number is never read in the wrong unit, and a plan that reads `time`
/// against events that declare no units is refused rather than left unverified. Called wherever a
/// plan meets an event document, whether or not the document declares units.
pub fn validate_clock_units(
    plan: &ExecutableModelPlan,
    units: Option<&CanonicalEventUnits>,
) -> Result<UnitBoundaryReport> {
    clock_units_with(plan, units, &boundary_definitions(plan, None)?)
}

fn clock_units_with(
    plan: &ExecutableModelPlan,
    units: Option<&CanonicalEventUnits>,
    definitions: &ResolvedUnitDefinitions,
) -> Result<UnitBoundaryReport> {
    let mut report = UnitBoundaryReport::default();
    validate_processed_time_units(plan, units, definitions, &mut report)?;
    if plan.time_leaf_units.is_empty() && plan.model_events.units.is_empty() {
        return Ok(report);
    }
    let Some(units) = units else {
        return Err(MantraError::Validation(
            "the model reads `time` or declares model-triggered events, but the event document \
declares no units, so their time unit cannot be checked against the events' time unit; declare \
`units` in the events (the data binding's `units.time`) (issues #303, #194)"
                .into(),
        ));
    };
    let events = signature(definitions, &units.time, "time")?;
    for unit in &plan.model_events.units {
        let declared = model_signature(definitions, unit, "a model event's delay")?;
        if !same(&declared, &events) {
            return Err(MantraError::Validation(format!(
                "a model event's delay is declared in `{}` (scale {:e} s) but the events use `{}` \
(scale {:e} s); a delay is never converted at run time, so convert the events (the data binding's \
`units.time`) or re-declare the rule (issue #194)",
                unit.symbol,
                declared.scale(),
                units.time,
                events.scale()
            )));
        }
        report.verified.push(format!(
            "a model event's delay in `{}` agrees with the events' `{}`",
            unit.symbol, units.time
        ));
    }
    for unit in &plan.time_leaf_units {
        let declared = model_signature(definitions, unit, "`time`")?;
        if !same(&declared, &events) {
            return Err(MantraError::Validation(format!(
                "`time` is declared in `{}` (scale {:e} s) but the events use `{}` (scale {:e} \
s); a clock is never converted at run time, so convert the events (the data binding's `units.time`) \
or re-declare the model (issue #303)",
                unit.symbol,
                declared.scale(),
                units.time,
                events.scale()
            )));
        }
        report.verified.push(format!(
            "`time` in `{}` agrees with the events' `{}`",
            unit.symbol, units.time
        ));
    }
    Ok(report)
}

/// Compare the unit contract of `plan` with the canonical units of an event document.
///
/// Errors are definite scale or dimension conflicts; the report lists what the model does not
/// declare. Call this wherever a compiled plan meets a bound event document.
pub fn validate_plan_against_units(
    plan: &ExecutableModelPlan,
    units: &CanonicalEventUnits,
) -> Result<UnitBoundaryReport> {
    plan_units_with(plan, units, &boundary_definitions(plan, None)?)
}

fn plan_units_with(
    plan: &ExecutableModelPlan,
    units: &CanonicalEventUnits,
    definitions: &ResolvedUnitDefinitions,
) -> Result<UnitBoundaryReport> {
    let mut boundary = Boundary {
        plan,
        definitions,
        time: signature(definitions, &units.time, "time")?,
        amount: signature(definitions, &units.amount, "amount")?,
        concentration: signature(definitions, &units.concentration, "concentration")?,
        units,
        report: UnitBoundaryReport::default(),
    };
    let time_dimension = engine()
        .signature("s")
        .map_err(|e| MantraError::Validation(e.to_string()))?;
    if !boundary.time.is_commensurable(&time_dimension) {
        return Err(MantraError::Validation(format!(
            "event document time unit `{}` is not a unit of time",
            units.time
        )));
    }
    if plan.spatial_fields.is_empty() {
        for component in &plan.model.components {
            boundary.check_component(component)?;
        }
    } else {
        // A spatial field (issue #22) is checked as the `generic_ode` it is lowered to: its
        // derivatives' implied time unit against the events'.
        let (lowered, _) = mantra_model::spatial_fields::lower_spatial_fields(&plan.model)?;
        for component in &lowered.components {
            boundary.check_component(component)?;
        }
    }
    boundary.check_endpoints()?;
    let clocks = clock_units_with(plan, Some(units), definitions)?;
    boundary.report.verified.extend(clocks.verified);
    Ok(boundary.report)
}

/// Compare the unit each of `plan`'s input ports declares for its covariate (issue #34) with the
/// unit the event document declares for that covariate or series, through the unit engine.
///
/// A port names the unit its model reads the value in, so a value recorded in another unit is an
/// error, converted by the data binding and never here; equal units spelled differently agree. A
/// port on a categorical value is an error. A covariate the events do not declare is not this
/// check's to judge: binding the plan to the population refuses it.
pub fn validate_input_ports_against_declarations(
    plan: &ExecutableModelPlan,
    document: &CanonicalEventDocument,
) -> Result<UnitBoundaryReport> {
    input_ports_with(
        plan,
        document,
        &boundary_definitions(plan, document.unit_definitions.as_ref())?,
    )
}

fn input_ports_with(
    plan: &ExecutableModelPlan,
    document: &CanonicalEventDocument,
    definitions: &ResolvedUnitDefinitions,
) -> Result<UnitBoundaryReport> {
    let mut report = UnitBoundaryReport::default();
    let Some(interface) = &plan.model.interface else {
        return Ok(report);
    };
    for port in &interface.inputs {
        let declared = document
            .covariates
            .iter()
            .find(|d| d.id == port.covariate.0)
            .map(|d| &d.value)
            .or_else(|| {
                document
                    .series
                    .iter()
                    .find(|d| d.id == port.covariate.0)
                    .map(|d| &d.value)
            });
        let Some(declared) = declared else {
            continue;
        };
        let DeclaredValueType::Numeric { unit, .. } = declared else {
            return Err(MantraError::Validation(format!(
                "input port {} reads covariate {} in `{}`, but the events declare it as a \
                 non-numeric value",
                port.id.0, port.covariate.0, port.unit.symbol
            )));
        };
        let reads = model_signature(
            definitions,
            &port.unit,
            &format!("input port {}", port.id.0),
        )?;
        let recorded = signature(
            definitions,
            unit,
            &format!("covariate {}", port.covariate.0),
        )?;
        if !same(&reads, &recorded) {
            return Err(MantraError::Validation(format!(
                "input port {} reads covariate {} in `{}` but the events declare it in `{unit}`; \
                 convert it in the data binding",
                port.id.0, port.covariate.0, port.unit.symbol
            )));
        }
        report.verified.push(format!(
            "input port {}: `{}` agrees with the events' `{unit}`",
            port.id.0, port.unit.symbol
        ));
    }
    Ok(report)
}

/// A processed value whose unit involves a time (an integral's, a duration's, a rate's, issue
/// #317) states that time's scale; it must be the events' time unit, never converted at run time.
fn validate_processed_time_units(
    plan: &ExecutableModelPlan,
    units: Option<&CanonicalEventUnits>,
    definitions: &ResolvedUnitDefinitions,
    report: &mut UnitBoundaryReport,
) -> Result<()> {
    let timed: Vec<_> = plan
        .processed
        .iter()
        .filter_map(|value| value.implied_time.clone().map(|time| (value, time)))
        .collect();
    if timed.is_empty() {
        return Ok(());
    }
    let Some(units) = units else {
        return Err(MantraError::Validation(format!(
            "{} is declared in `{}`, which involves a time, but the event document declares no \
units, so that time cannot be checked against the events' (issue #317)",
            timed[0].0.label(),
            timed[0].0.declaration.unit.symbol
        )));
    };
    let events = signature(definitions, &units.time, "time")?;
    for (value, time) in timed {
        if !same(&time, &events) {
            return Err(MantraError::Validation(format!(
                "{} is declared in `{}`, whose time has scale {:e} s, but the events use `{}` \
(scale {:e} s); a processed value's unit is never converted at run time (issue #317)",
                value.label(),
                value.declaration.unit.symbol,
                time.scale(),
                units.time,
                events.scale()
            )));
        }
        report.verified.push(format!(
            "{} in `{}` agrees with the events' time `{}`",
            value.label(),
            value.declaration.unit.symbol,
            units.time
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_model::load_model_package;

    const ORAL: &[u8] = include_bytes!("../../../fixtures/one_compartment_oral.model.json");

    fn plan(bytes: &[u8]) -> ExecutableModelPlan {
        load_model_package(bytes)
            .expect("fixture loads")
            .package
            .compile()
            .expect("fixture compiles")
    }

    fn units(time: &str, amount: &str, concentration: &str) -> CanonicalEventUnits {
        CanonicalEventUnits {
            time: time.into(),
            amount: amount.into(),
            concentration: concentration.into(),
        }
    }

    fn with_endpoint_unit(symbol: &str) -> ExecutableModelPlan {
        let text = std::str::from_utf8(ORAL).unwrap().replace(
            r#""prediction": "central_concentration", "#,
            &format!(
                r#""prediction": "central_concentration", "unit": {{"symbol": "{symbol}"}}, "#
            ),
        );
        plan(text.as_bytes())
    }

    /// Issue #240: the oral fixture in nmol of morphine, with the opioid definitions embedded.
    fn molar_morphine() -> ExecutableModelPlan {
        let mut value: serde_json::Value = serde_json::from_slice(ORAL).unwrap();
        let model = &mut value["scientific_model"];
        model["unit_definitions"] = serde_json::from_str(OPIOIDS).unwrap();
        for p in model["parameters"].as_array_mut().unwrap() {
            if p["id"] == "SIGMA_ADD" {
                p["unit"] = serde_json::json!({"symbol": "nmol{morphine}/L"});
            }
        }
        model["endpoints"][0]["unit"] = serde_json::json!({"symbol": "nmol{morphine}/L"});
        plan(value.to_string().as_bytes())
    }

    const OPIOIDS: &str = include_str!("../../../fixtures/opioids.unit-definitions.json");

    #[test]
    fn substance_units_agree_only_with_the_same_substance_under_merged_definitions() {
        let plan = molar_morphine();
        let opioids: UnitDefinitions = serde_json::from_str(OPIOIDS).unwrap();
        let check = |amount: &str, concentration: &str, events: Option<&UnitDefinitions>| {
            boundary_definitions(&plan, events).and_then(|definitions| {
                plan_units_with(&plan, &units("h", amount, concentration), &definitions)
            })
        };
        // The events in the model's substance and scale agree, with or without their own copy.
        check("nmol{morphine}", "nmol{morphine}/L", None).unwrap();
        check("nmol{morphine}", "nmol{morphine}/mL", Some(&opioids)).unwrap_err();
        check("nmol{morphine}", "nmol{morphine}/L", Some(&opioids)).unwrap();
        // An untagged or another substance's concentration is refused: the binding converts.
        for concentration in ["nmol/L", "nmol{oxycodone}/L", "ug{morphine}/L"] {
            let error = check("nmol{morphine}", concentration, None)
                .unwrap_err()
                .to_string();
            assert!(error.contains("concentration"), "{concentration}: {error}");
        }
        // Events bound under a different molar mass of morphine are refused by name.
        let mut other = opioids.clone();
        other.substances[0].molar_mass.as_mut().unwrap().value = 285.0;
        let error = check("nmol{morphine}", "nmol{morphine}/L", Some(&other))
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("disagree") && error.contains("morphine"),
            "{error}"
        );
    }

    #[test]
    fn consistent_events_are_verified() {
        let report =
            validate_plan_against_units(&with_endpoint_unit("mg/L"), &units("h", "mg", "mg/L"))
                .expect("consistent");
        assert!(report
            .verified
            .iter()
            .any(|v| v.contains("absorption rate")));
        assert!(report.verified.iter().any(|v| v.contains("endpoint DV")));
        assert!(report.unverified.is_empty(), "{report:?}");
    }

    #[test]
    fn events_in_minutes_against_an_hourly_model_are_rejected() {
        // The motivating failure of issue #71: the raw numbers would evaluate without complaint.
        let error = validate_plan_against_units(&plan(ORAL), &units("min", "mg", "mg/L"))
            .unwrap_err()
            .to_string();
        assert!(error.contains("time unit"), "{error}");
    }

    #[test]
    fn concentration_and_amount_scale_mismatches_are_rejected() {
        let p = with_endpoint_unit("mg/L");
        let concentration = validate_plan_against_units(&p, &units("h", "mg", "ng/mL"))
            .unwrap_err()
            .to_string();
        assert!(concentration.contains("concentration"), "{concentration}");
        // mg/L * L = mg, so events in ug against a mg/L endpoint are inconsistent.
        let amount = validate_plan_against_units(&p, &units("h", "ug", "mg/L"))
            .unwrap_err()
            .to_string();
        assert!(amount.contains("amount"), "{amount}");
        // Mass and amount-of-substance are not interchangeable.
        assert!(validate_plan_against_units(&p, &units("h", "mmol", "mg/L")).is_err());
        // A non-time unit as the time unit.
        assert!(validate_plan_against_units(&p, &units("L", "mg", "mg/L")).is_err());
    }

    #[test]
    fn equivalent_spellings_of_the_same_units_pass() {
        let p = with_endpoint_unit("mg/L");
        assert!(validate_plan_against_units(&p, &units("3600.s", "mg", "ug/mL")).is_ok());
    }

    #[test]
    fn an_undeclared_endpoint_unit_is_reported_not_assumed() {
        let report = validate_plan_against_units(&plan(ORAL), &units("h", "mg", "mg/L")).unwrap();
        assert!(report.unverified.iter().any(|u| u.contains("endpoint DV")));
    }

    const ODE: &str = include_str!("../../../fixtures/generic_ode_transit_fixed_n.model.json");

    fn ode_with_state_unit(symbol: &str) -> ExecutableModelPlan {
        let text = ODE.replacen(
            r#""dosing": {"#,
            &format!(r#""state_units": {{"Central": {{"symbol": "{symbol}"}}}}, "dosing": {{"#),
            1,
        );
        plan(text.as_bytes())
    }

    #[test]
    fn a_generic_ode_with_declared_state_units_is_verified_against_the_events() {
        let p = ode_with_state_unit("mg");
        let report = validate_plan_against_units(&p, &units("h", "mg", "mg/L")).expect("agrees");
        assert!(
            report
                .verified
                .iter()
                .any(|v| v.contains("generic_ode PK: d(Central)/dt")),
            "{report:?}"
        );
        assert!(report
            .verified
            .iter()
            .any(|v| v.contains("dosed state `Central`")));
        assert!(report.verified.iter().any(|v| v.contains("transit rate")));
        // Events in minutes: the derivative's implied time unit (h) no longer agrees.
        let minutes = validate_plan_against_units(&p, &units("min", "mg", "mg/L"))
            .unwrap_err()
            .to_string();
        assert!(minutes.contains("time unit"), "{minutes}");
        // Events dosed in ug: the dosed state (mg) is in a different scale.
        let amount = validate_plan_against_units(&p, &units("h", "ug", "mg/L"))
            .unwrap_err()
            .to_string();
        assert!(amount.contains("dosed compartment"), "{amount}");
    }

    #[test]
    fn an_undeclared_generic_ode_is_reported_not_assumed() {
        let report =
            validate_plan_against_units(&plan(ODE.as_bytes()), &units("h", "mg", "mg/L")).unwrap();
        assert!(
            report
                .unverified
                .iter()
                .any(|u| u.contains("generic_ode PK")),
            "{report:?}"
        );
    }

    #[test]
    fn an_input_port_reads_its_covariate_in_the_unit_the_events_declare() {
        // Issue #34: a PD model reads concentration from the data through the port `CP_IN`, in
        // mg/L.
        let p = plan(include_bytes!(
            "../../../validation/model_composition/fixtures/pd_effect_emax.model.json"
        ));
        let events = |value: serde_json::Value| -> CanonicalEventDocument {
            serde_json::from_value(serde_json::json!({
                "schema_version": mantra_data::EVENTS_SCHEMA,
                "series": [{"id": "CP", "value": value, "missingness": {"policy": "forbidden"}}],
                "records": []}))
            .unwrap()
        };
        let numeric = |unit: &str| serde_json::json!({"type": "numeric", "unit": unit});
        // The same unit spelt another way agrees.
        let report =
            validate_input_ports_against_declarations(&p, &events(numeric("ug/mL"))).unwrap();
        assert!(
            report.verified.iter().any(|v| v.contains("CP_IN")),
            "{report:?}"
        );
        let scale = validate_input_ports_against_declarations(&p, &events(numeric("ug/L")))
            .unwrap_err()
            .to_string();
        assert!(scale.contains("events declare it in `ug/L`"), "{scale}");
        let categorical = validate_input_ports_against_declarations(
            &p,
            &events(serde_json::json!({"type": "categorical", "levels": ["low", "high"]})),
        )
        .unwrap_err()
        .to_string();
        assert!(categorical.contains("non-numeric"), "{categorical}");
    }
}

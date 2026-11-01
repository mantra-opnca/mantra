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

use mantra_data::{CanonicalEventDocument, CanonicalEventUnits, DeclaredValueType};
use mantra_model::{ExecutableModelPlan, PredictionSource, StructuralComponent};
use mantra_types::units::{engine, UnitSignature};
use mantra_types::{MantraError, Result, SemanticId, Unit};

/// What the boundary check verified and what it could not.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UnitBoundaryReport {
    pub verified: Vec<String>,
    pub unverified: Vec<String>,
}

fn signature(symbol: &str, what: &str) -> Result<UnitSignature> {
    engine()
        .signature(symbol)
        .map_err(|e| MantraError::Validation(format!("event document {what} unit: {e}")))
}

fn same(a: &UnitSignature, b: &UnitSignature) -> bool {
    a.is_commensurable(b) && (a.scale() / b.scale() - 1.0).abs() <= 1e-9
}

struct Boundary<'a> {
    plan: &'a ExecutableModelPlan,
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
        unit.signature().ok()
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
                for target in dosing.dosed_compartments() {
                    if let Some(unit) = state_units.get(target) {
                        let state = unit.signature().map_err(|e| {
                            MantraError::Validation(format!("state {} unit: {e}", target.0))
                        })?;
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
            let sig = Unit::signature(unit).map_err(|e| {
                MantraError::Validation(format!("endpoint {} unit: {e}", endpoint.id.0))
            })?;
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
    let mut report = UnitBoundaryReport::default();
    validate_processed_time_units(plan, units, &mut report)?;
    if plan.time_leaf_units.is_empty() {
        return Ok(report);
    }
    let Some(units) = units else {
        return Err(MantraError::Validation(
            "the model reads `time`, but the event document declares no units, so the clock's \
unit cannot be checked against the events' time unit; declare `units` in the events (the data \
binding's `units.time`) (issue #303)"
                .into(),
        ));
    };
    let events = signature(&units.time, "time")?;
    for unit in &plan.time_leaf_units {
        let declared = unit
            .signature()
            .map_err(|e| MantraError::Validation(format!("`time` unit: {e}")))?;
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
    let mut boundary = Boundary {
        plan,
        time: signature(&units.time, "time")?,
        amount: signature(&units.amount, "amount")?,
        concentration: signature(&units.concentration, "concentration")?,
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
    for component in &plan.model.components {
        boundary.check_component(component)?;
    }
    boundary.check_endpoints()?;
    let clocks = validate_clock_units(plan, Some(units))?;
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
        let reads = Unit::signature(&port.unit)
            .map_err(|e| MantraError::Validation(format!("input port {} unit: {e}", port.id.0)))?;
        let recorded = signature(unit, &format!("covariate {}", port.covariate.0))?;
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
    report: &mut UnitBoundaryReport,
) -> Result<()> {
    let timed: Vec<_> = plan
        .processed
        .iter()
        .filter_map(|value| value.implied_time.map(|time| (value, time)))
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
    let events = signature(&units.time, "time")?;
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

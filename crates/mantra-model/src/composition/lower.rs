//! An analytical structural component written as the `generic_ode` it solves (issue #34).
//!
//! A composition flattens its children into one `generic_ode` component, so a child whose
//! component is a closed-form kernel is first rewritten as the system of ODEs the kernel solves.
//! The rewrite keeps everything a reader of the package can see:
//! - the kernel's own state names (`central`, `depot`, `peripheral_k`, `depot_k`), so an
//!   `initial_state`, a reset event or an output port that names one still names it;
//! - the route table, shape for shape (`RouteTable` acceptance, checked after the rewrite);
//! - a `central_concentration` endpoint, which becomes an endpoint observing the output port
//!   `central_concentration = central / V`.
//!
//! What the closed form computes and the rewrite cannot reproduce exactly is refused by name: a
//! zero-order elimination clamped at zero, an absorption submodel, a dose split across depots,
//! transit dose values, and a smooth-imputed covariate (event-resampled by the closed forms,
//! continuous in a `generic_ode`). The closed-form kernels are the oracle the rewrite is held to
//! (`validation/model_composition`, the lowering oracle).

use mantra_types::{MantraError, Result, SemanticId, Unit};
use serde::{Deserialize, Serialize};

use crate::routes::{
    CompartmentRouteDeclaration, DoseShape, GenericOdeExtravascularRoute,
    MammillaryExtravascularRoute, RouteShapes,
};
use crate::{
    AbsorptionModel, AdministrationRoute, DepotCompartment, DepotDosing, Endpoint, Expression,
    GenericOdeDosing, LinearElimination, LinearTransfer, MammillaryDosing, ModelInterface,
    ModelPackage, OutputPort, PeripheralCompartment, PredictionSource, ScientificModel,
    SeriesImputation, StructuralComponent,
};

/// The id of the output port a lowered `central_concentration` endpoint observes.
pub const CENTRAL_CONCENTRATION: &str = "central_concentration";

/// What a lowering did, for the composition record and the evidence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LoweringRecord {
    /// The component kind before the rewrite.
    pub kind: String,
    /// The `generic_ode` state vector after it.
    pub compartments: Vec<String>,
    /// The output port a `central_concentration` endpoint now observes, where there was one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub concentration_output: Option<String>,
    /// The dose shapes accepted, before and after: equal, or the lowering is refused.
    pub accepted_shapes: Vec<String>,
}

/// A package whose component is written as a `generic_ode`, with the record of the rewrite.
#[derive(Debug, Clone)]
pub struct LoweredPackage {
    pub package: ModelPackage,
    pub record: LoweringRecord,
}

fn individual(id: &SemanticId) -> Expression {
    Expression::Individual { id: id.clone() }
}

fn state(id: &str) -> Expression {
    Expression::State {
        id: SemanticId(id.into()),
    }
}

fn product(left: Expression, right: Expression) -> Expression {
    Expression::Multiply {
        args: vec![left, right],
    }
}

fn ratio(numerator: Expression, denominator: Expression) -> Expression {
    Expression::Divide {
        numerator: Box::new(numerator),
        denominator: Box::new(denominator),
    }
}

/// `sum(terms)`, with an empty sum `0` and a single term itself.
fn sum(mut terms: Vec<Expression>) -> Expression {
    match terms.len() {
        0 => Expression::Constant { value: 0.0 },
        1 => terms.pop().unwrap(),
        _ => Expression::Add { args: terms },
    }
}

/// `inflow - outflow`, each a sum of terms.
fn balance(inflow: Vec<Expression>, outflow: Vec<Expression>) -> Expression {
    match (inflow.is_empty(), outflow.is_empty()) {
        (_, true) => sum(inflow),
        (true, false) => Expression::Negate {
            arg: Box::new(sum(outflow)),
        },
        (false, false) => Expression::Subtract {
            left: Box::new(sum(inflow)),
            right: Box::new(sum(outflow)),
        },
    }
}

fn shapes(instantaneous: bool, finite: bool) -> Option<RouteShapes> {
    (!(instantaneous && finite)).then_some(RouteShapes {
        instantaneous,
        finite,
    })
}

fn central_route(
    dose_values: Option<crate::DoseValueSources>,
    narrow: Option<RouteShapes>,
) -> CompartmentRouteDeclaration {
    CompartmentRouteDeclaration {
        compartment: SemanticId("central".into()),
        dose_values,
        shapes: narrow,
    }
}

fn depot_shapes(depot: &DepotCompartment) -> Option<RouteShapes> {
    match depot.dosing {
        DepotDosing::Bolus => shapes(true, false),
        DepotDosing::ZeroOrder => shapes(false, true),
        DepotDosing::Both => None,
    }
}

/// Why a complex administration (issue #171) does not lower: it splits a dose, part of it into a
/// closed-form absorption submodel.
const COMPLEX_REFUSAL: &str = "a complex administration (depots plus a closed-form absorption \
submodel sharing each dose) has no ODE form here";

fn refuse(kind: &str, why: &str) -> MantraError {
    MantraError::Unsupported(format!(
        "a {kind} component cannot be written as a generic_ode exactly: {why} (issue #34)"
    ))
}

/// One depot compartment, or a refusal: a dose split across depots by `dose_fraction` has no
/// `generic_ode` route form.
fn single_depot<'a>(kind: &str, depots: &'a [DepotCompartment]) -> Result<&'a DepotCompartment> {
    match depots {
        [depot] if depot.release.is_some() => Err(refuse(
            kind,
            "a depot release (a zero-order entry after a lag) has no route form",
        )),
        [depot] if depot.dose_fraction.is_none() => Ok(depot),
        [_] => Err(refuse(
            kind,
            "a depot's dose_fraction splits a dose, which a route cannot",
        )),
        _ => Err(refuse(
            kind,
            "a dose split across several depots has no route form",
        )),
    }
}

/// The central-and-peripherals balance of a mammillary system: elimination `CL/V`, and for each
/// peripheral `k` an exchange `Q_k/V central - Q_k/V_k peripheral_k`.
fn mammillary_balances(
    clearance: &SemanticId,
    volume: &SemanticId,
    peripherals: &[PeripheralCompartment],
    central_inflow: Vec<Expression>,
) -> Vec<(String, Expression)> {
    let central_rate = |rate: &SemanticId| {
        product(
            ratio(individual(rate), individual(volume)),
            state("central"),
        )
    };
    let mut inflow = central_inflow;
    let mut outflow = vec![central_rate(clearance)];
    let mut rows = Vec::new();
    for (k, peripheral) in peripherals.iter().enumerate() {
        let name = format!("peripheral_{}", k + 1);
        let back = product(
            ratio(
                individual(&peripheral.clearance),
                individual(&peripheral.volume),
            ),
            state(&name),
        );
        inflow.push(back.clone());
        outflow.push(central_rate(&peripheral.clearance));
        rows.push((
            name,
            balance(vec![central_rate(&peripheral.clearance)], vec![back]),
        ));
    }
    let mut out = vec![("central".to_string(), balance(inflow, outflow))];
    out.extend(rows);
    out
}

fn kind_of(component: &StructuralComponent) -> &'static str {
    match component {
        StructuralComponent::OneCompartmentLinear { .. } => "one_compartment_linear",
        StructuralComponent::GenericOde { .. } => "generic_ode",
        StructuralComponent::MammillaryLinear { .. } => "mammillary_linear",
        StructuralComponent::OneCompartmentMichaelisMenten { .. } => {
            "one_compartment_michaelis_menten"
        }
        StructuralComponent::OneCompartmentZeroOrderElimination { .. } => {
            "one_compartment_zero_order_elimination"
        }
        StructuralComponent::TransitAbsorptionLinear { .. } => "transit_absorption_linear",
        StructuralComponent::MatrixExponential { .. } => "matrix_exponential",
    }
}

/// The component as a `generic_ode`, and the volume of its central compartment where its
/// endpoints may read `central_concentration`.
fn lower_component(
    component: &StructuralComponent,
) -> Result<(StructuralComponent, Option<SemanticId>)> {
    let kind = kind_of(component);
    let (id, rows, dosing, initial_state, volume) = match component {
        StructuralComponent::GenericOde { .. } => return Ok((component.clone(), None)),
        StructuralComponent::OneCompartmentLinear {
            id,
            administration,
            clearance,
            volume,
            routes,
            initial_state,
            ..
        } => {
            let absorption = component.one_compartment_absorption_rate();
            let mut central_inflow = Vec::new();
            let mut rows = Vec::new();
            if let Some(ka) = absorption {
                let absorbed = product(individual(ka), state("depot"));
                central_inflow.push(absorbed.clone());
                rows.push(("depot".to_string(), balance(vec![], vec![absorbed])));
            }
            let mut balances = mammillary_balances(clearance, volume, &[], central_inflow);
            balances.extend(rows);
            let dosing = match (administration, routes) {
                (_, Some(routes)) => GenericOdeDosing::Routes {
                    iv: routes
                        .iv
                        .as_ref()
                        .map(|iv| central_route(iv.dose_values.clone(), None)),
                    extravascular: routes.extravascular.as_ref().map(|route| {
                        GenericOdeExtravascularRoute::Direct {
                            compartment: SemanticId("depot".into()),
                            dose_values: route.dose_values.clone(),
                            shapes: shapes(true, false),
                        }
                    }),
                },
                (Some(AdministrationRoute::IvBolus), None) => GenericOdeDosing::Routes {
                    iv: Some(central_route(None, shapes(true, false))),
                    extravascular: None,
                },
                (Some(AdministrationRoute::Infusion), None) => GenericOdeDosing::Routes {
                    iv: Some(central_route(None, None)),
                    extravascular: None,
                },
                (Some(AdministrationRoute::ExtravascularFirstOrder), None) => {
                    GenericOdeDosing::Routes {
                        iv: None,
                        extravascular: Some(GenericOdeExtravascularRoute::Direct {
                            compartment: SemanticId("depot".into()),
                            dose_values: None,
                            shapes: shapes(true, false),
                        }),
                    }
                }
                (None, None) => return Err(refuse(kind, "it declares no route")),
            };
            (id, balances, dosing, initial_state, Some(volume.clone()))
        }
        StructuralComponent::MammillaryLinear {
            id,
            dosing,
            central_clearance,
            central_volume,
            peripherals,
            initial_state,
        } => {
            let (iv, depot) = match dosing {
                MammillaryDosing::Direct { route } => (
                    Some(match route {
                        AdministrationRoute::IvBolus => central_route(None, shapes(true, false)),
                        AdministrationRoute::Infusion => central_route(None, shapes(false, true)),
                        AdministrationRoute::ExtravascularFirstOrder => {
                            return Err(refuse(kind, "a direct extravascular route"))
                        }
                    }),
                    None,
                ),
                MammillaryDosing::Depot { depots } => {
                    (None, Some((single_depot(kind, depots)?, None)))
                }
                MammillaryDosing::Absorption { .. } => {
                    return Err(refuse(
                        kind,
                        "a closed-form absorption submodel has no ODE form here",
                    ))
                }
                MammillaryDosing::Complex { .. } => return Err(refuse(kind, COMPLEX_REFUSAL)),
                MammillaryDosing::Routes { iv, extravascular } => (
                    iv.as_ref()
                        .map(|iv| central_route(iv.dose_values.clone(), None)),
                    match extravascular {
                        None => None,
                        Some(MammillaryExtravascularRoute::Depot {
                            depots,
                            dose_values,
                        }) => Some((single_depot(kind, depots)?, dose_values.clone())),
                        Some(MammillaryExtravascularRoute::Absorption { .. }) => {
                            return Err(refuse(
                                kind,
                                "a closed-form absorption submodel has no ODE form here",
                            ))
                        }
                        Some(MammillaryExtravascularRoute::Complex { .. }) => {
                            return Err(refuse(kind, COMPLEX_REFUSAL))
                        }
                    },
                ),
            };
            let mut central_inflow = Vec::new();
            let mut depot_rows = Vec::new();
            if let Some((depot, _)) = &depot {
                let absorbed = product(individual(&depot.rate_constant), state("depot_1"));
                central_inflow.push(absorbed.clone());
                depot_rows.push(("depot_1".to_string(), balance(vec![], vec![absorbed])));
            }
            let mut balances = mammillary_balances(
                central_clearance,
                central_volume,
                peripherals,
                central_inflow,
            );
            balances.extend(depot_rows);
            let dosing = GenericOdeDosing::Routes {
                iv,
                extravascular: depot.map(|(depot, dose_values)| {
                    GenericOdeExtravascularRoute::Direct {
                        compartment: SemanticId("depot_1".into()),
                        dose_values,
                        shapes: depot_shapes(depot),
                    }
                }),
            };
            (
                id,
                balances,
                dosing,
                initial_state,
                Some(central_volume.clone()),
            )
        }
        StructuralComponent::OneCompartmentMichaelisMenten {
            id,
            vmax,
            km,
            volume,
            initial_state,
        } => {
            // `dA/dt = -Vmax A / (Km + A)`, with `Km` an amount (`mantra_engine::michaelis_menten`).
            let elimination = ratio(
                product(individual(vmax), state("central")),
                Expression::Add {
                    args: vec![individual(km), state("central")],
                },
            );
            (
                id,
                vec![("central".to_string(), balance(vec![], vec![elimination]))],
                GenericOdeDosing::Routes {
                    iv: Some(central_route(None, shapes(true, false))),
                    extravascular: None,
                },
                initial_state,
                Some(volume.clone()),
            )
        }
        StructuralComponent::OneCompartmentZeroOrderElimination { .. } => {
            return Err(refuse(
                kind,
                "its elimination stops at zero amount, a clamp no smooth right-hand side carries",
            ))
        }
        StructuralComponent::TransitAbsorptionLinear {
            id,
            central_clearance,
            central_volume,
            peripherals,
            absorption,
            routes,
            initial_state,
        } => {
            let AbsorptionModel::Transit {
                rate,
                n,
                bioavailability,
            } = absorption
            else {
                return Err(refuse(
                    kind,
                    "only a transit absorption model has an ODE form here",
                ));
            };
            let transit = || GenericOdeExtravascularRoute::Transit {
                target_compartment: SemanticId("central".into()),
                rate: rate.clone(),
                n: n.clone(),
                bioavailability: bioavailability.clone(),
            };
            let dosing = match routes {
                // The legacy transit table: an intravenous bolus is absorbed through the transit
                // history too, exactly as a legacy transit-dosed generic_ode does.
                None => GenericOdeDosing::Transit {
                    target_compartment: SemanticId("central".into()),
                    rate: rate.clone(),
                    n: n.clone(),
                    bioavailability: bioavailability.clone(),
                },
                Some(routes) => {
                    if routes
                        .extravascular
                        .as_ref()
                        .is_some_and(|route| route.dose_values.is_some())
                    {
                        return Err(refuse(
                            kind,
                            "a transit route's dose values have no generic_ode transit form",
                        ));
                    }
                    GenericOdeDosing::Routes {
                        iv: routes
                            .iv
                            .as_ref()
                            .map(|iv| central_route(iv.dose_values.clone(), None)),
                        extravascular: Some(transit()),
                    }
                }
            };
            (
                id,
                mammillary_balances(central_clearance, central_volume, peripherals, vec![]),
                dosing,
                initial_state,
                Some(central_volume.clone()),
            )
        }
        StructuralComponent::MatrixExponential {
            id,
            compartments,
            transfers,
            eliminations,
            dose_compartment,
            routes,
            initial_state,
        } => {
            let rows = compartments
                .iter()
                .map(|compartment| {
                    (
                        compartment.0.clone(),
                        linear_balance(compartment, transfers, eliminations),
                    )
                })
                .collect();
            let dosing = match (dose_compartment, routes) {
                (_, Some(routes)) => GenericOdeDosing::Routes {
                    iv: routes.iv.clone(),
                    extravascular: routes.extravascular.as_ref().map(|route| {
                        GenericOdeExtravascularRoute::Direct {
                            compartment: route.compartment.clone(),
                            dose_values: route.dose_values.clone(),
                            shapes: route.shapes,
                        }
                    }),
                },
                (Some(compartment), None) => GenericOdeDosing::Direct {
                    dose_compartment: compartment.clone(),
                },
                (None, None) => return Err(refuse(kind, "it declares no dose compartment")),
            };
            (id, rows, dosing, initial_state, None)
        }
    };
    let (compartments, derivatives) = rows
        .into_iter()
        .map(|(name, derivative)| (SemanticId(name), derivative))
        .unzip();
    Ok((
        StructuralComponent::GenericOde {
            id: id.clone(),
            compartments,
            derivatives,
            dosing,
            initial_state: initial_state.clone(),
            state_units: Default::default(),
            reactions: Vec::new(),
            assignments: Vec::new(),
            history: Default::default(),
            algebraic: Vec::new(),
            // A closed-form kernel declares no process noise.
            process_noise: None,
        },
        volume,
    ))
}

/// `sum of transfers in - transfers out - eliminations` for one compartment of a linear system.
fn linear_balance(
    compartment: &SemanticId,
    transfers: &[LinearTransfer],
    eliminations: &[LinearElimination],
) -> Expression {
    let flow = |rate: &SemanticId, from: &SemanticId| product(individual(rate), state(&from.0));
    let inflow = transfers
        .iter()
        .filter(|t| t.to == *compartment)
        .map(|t| flow(&t.rate, &t.from))
        .collect();
    let outflow = transfers
        .iter()
        .filter(|t| t.from == *compartment)
        .map(|t| flow(&t.rate, compartment))
        .chain(
            eliminations
                .iter()
                .filter(|e| e.compartment == *compartment)
                .map(|e| flow(&e.rate, compartment)),
        )
        .collect();
    balance(inflow, outflow)
}

/// The amount unit a kernel's endpoints imply: a concentration endpoint's unit times the central
/// volume's, or an amount endpoint's own. Endpoints that imply two different units are refused;
/// a model that declares neither leaves the lowered states without one.
fn amount_unit(
    model: &ScientificModel,
    volume: Option<&SemanticId>,
    kind: &str,
) -> Result<Option<Unit>> {
    let volume_unit = volume.and_then(|v| {
        model
            .individual_parameters
            .iter()
            .find(|p| &p.id == v)
            .map(|p| &p.unit)
    });
    let mut implied: Vec<(Unit, String)> = Vec::new();
    for endpoint in &model.endpoints {
        let Some(unit) = &endpoint.unit else { continue };
        let amount = match (&endpoint.prediction, volume_unit) {
            (PredictionSource::CentralConcentration, Some(v)) => {
                Unit::new(format!("({}).({})", unit.symbol, v.symbol))?
            }
            (PredictionSource::Compartment { .. }, _) => unit.clone(),
            _ => continue,
        };
        implied.push((amount, endpoint.id.0.clone()));
    }
    let Some((first, first_endpoint)) = implied.first().cloned() else {
        return Ok(None);
    };
    let reference = first.signature()?;
    for (amount, endpoint) in &implied[1..] {
        let other = amount.signature()?;
        if !reference.agrees(&other, 1e-12) {
            return Err(refuse(
                kind,
                &format!(
                    "endpoints {first_endpoint} and {endpoint} imply different amount units ({} \
                     and {})",
                    first.symbol, amount.symbol
                ),
            ));
        }
    }
    Ok(Some(first))
}

/// The model with its structural component written as a `generic_ode` (see the module
/// documentation), unchecked: [`lower_package`] compiles the result and compares route tables.
pub fn lower_model(model: &ScientificModel) -> Result<(ScientificModel, Option<SemanticId>)> {
    lower_model_except(model, &Default::default())
}

/// [`lower_model`] for a model some of whose covariates a composition replaces with linked
/// signals (`linked`): those are no longer data, so how the closed form would have imputed them
/// does not matter.
pub fn lower_model_except(
    model: &ScientificModel,
    linked: &std::collections::BTreeSet<SemanticId>,
) -> Result<(ScientificModel, Option<SemanticId>)> {
    let [component] = model.components.as_slice() else {
        return Err(MantraError::Unsupported(
            "a model is lowered one structural component at a time".into(),
        ));
    };
    let kind = kind_of(component);
    if kind == "generic_ode" {
        return Ok((model.clone(), None));
    }
    if let Some(covariate) = model.covariates.iter().find(|c| {
        matches!(c.imputation, SeriesImputation::Smooth { .. }) && !linked.contains(&c.id)
    }) {
        return Err(refuse(
            kind,
            &format!(
                "covariate {} is smooth-imputed, which the closed form resamples at events and a \
                 generic_ode evaluates continuously",
                covariate.id.0
            ),
        ));
    }
    let (mut lowered, volume) = lower_component(component)?;
    let mut out = model.clone();
    // A model-level `dose_values` block applies to every dose. A single-route kernel takes one
    // route only, so the block is that route's own, which is where a route set carries it (a
    // route set and a model-level block are mutually exclusive).
    if let (
        Some(dose_values),
        StructuralComponent::GenericOde {
            dosing: GenericOdeDosing::Routes { iv, extravascular },
            ..
        },
    ) = (&model.dose_values, &mut lowered)
    {
        match (iv.as_mut(), extravascular.as_mut()) {
            (Some(route), None) if route.dose_values.is_none() => {
                route.dose_values = Some(dose_values.clone());
            }
            (
                None,
                Some(GenericOdeExtravascularRoute::Direct {
                    dose_values: slot, ..
                }),
            ) if slot.is_none() => {
                *slot = Some(dose_values.clone());
            }
            _ => return Err(refuse(
                kind,
                "a model-level dose_values block over a route set has no one route to belong to",
            )),
        }
        out.dose_values = None;
    }
    // The kernel's states are amounts in one unit (its rates are per time). Where the model says
    // which, the lowered states declare it, so the unit check and the model/data boundary verify
    // the lowered model's time and amount as they verified the kernel's.
    if let Some(amount) = amount_unit(model, volume.as_ref(), kind)? {
        if let StructuralComponent::GenericOde {
            compartments,
            state_units,
            ..
        } = &mut lowered
        {
            *state_units = compartments
                .iter()
                .map(|c| (c.clone(), amount.clone()))
                .collect();
        }
    }
    out.components = vec![lowered];
    let reads_concentration = model
        .endpoints
        .iter()
        .any(|e| e.prediction == PredictionSource::CentralConcentration);
    if !reads_concentration {
        return Ok((out, None));
    }
    let volume = volume.ok_or_else(|| refuse(kind, "it has no central volume"))?;
    let interface = out.interface.get_or_insert_with(ModelInterface::default);
    let port = SemanticId(CENTRAL_CONCENTRATION.into());
    if interface.outputs.iter().any(|o| o.id == port)
        || interface.inputs.iter().any(|i| i.id == port)
    {
        return Err(refuse(
            kind,
            "its interface already declares a port named central_concentration",
        ));
    }
    let unit = model
        .endpoints
        .iter()
        .find(|e| e.prediction == PredictionSource::CentralConcentration)
        .and_then(|e| e.unit.clone());
    interface.outputs.push(OutputPort {
        id: port.clone(),
        unit,
        expression: ratio(state("central"), individual(&volume)),
    });
    out.endpoints = model
        .endpoints
        .iter()
        .map(|endpoint| {
            let mut endpoint: Endpoint = endpoint.clone();
            if endpoint.prediction == PredictionSource::CentralConcentration {
                endpoint.prediction = PredictionSource::Output { id: port.clone() };
            }
            endpoint
        })
        .collect();
    Ok((out, Some(port)))
}

const SHAPES: [DoseShape; 4] = [
    DoseShape::IvBolus,
    DoseShape::IvInfusion,
    DoseShape::ExtravascularInstantaneous,
    DoseShape::ExtravascularFinite,
];

/// The package with its structural component written as a `generic_ode`, compiled, and refused
/// unless it accepts exactly the dose shapes the original did.
pub fn lower_package(package: &ModelPackage) -> Result<LoweredPackage> {
    lower_package_except(package, &Default::default())
}

/// [`lower_package`] with the covariates a composition links exempt from the smooth-imputation
/// refusal ([`lower_model_except`]).
pub fn lower_package_except(
    package: &ModelPackage,
    linked: &std::collections::BTreeSet<SemanticId>,
) -> Result<LoweredPackage> {
    let original = package.compile()?;
    let kind = kind_of(&package.scientific_model.components[0]);
    let (model, concentration_output) = lower_model_except(&package.scientific_model, linked)?;
    let mut lowered = package.clone();
    lowered.scientific_model = model;
    for requirement in &mut lowered.capability_requirements {
        if requirement.starts_with("pk.") {
            *requirement = "pk.generic_ode".into();
        }
    }
    let plan = lowered.compile().map_err(|error| {
        MantraError::Validation(format!(
            "the {kind} component written as a generic_ode: {error}"
        ))
    })?;
    let before = original.kernel.route_table();
    let after = plan.kernel.route_table();
    let accepted: Vec<String> = SHAPES
        .iter()
        .filter(|shape| before.accepts(**shape))
        .map(|shape| shape.to_string())
        .collect();
    for shape in SHAPES {
        if before.accepts(shape) != after.accepts(shape) {
            return Err(MantraError::Validation(format!(
                "the {kind} component written as a generic_ode would {} a {shape} dose the \
                 original {} (issue #34)",
                if after.accepts(shape) {
                    "accept"
                } else {
                    "refuse"
                },
                if before.accepts(shape) {
                    "accepts"
                } else {
                    "refuses"
                },
            )));
        }
    }
    Ok(LoweredPackage {
        record: LoweringRecord {
            kind: kind.into(),
            compartments: plan.kernel.compartment_names(),
            concentration_output: concentration_output.map(|id| id.0),
            accepted_shapes: accepted,
        },
        package: lowered,
    })
}

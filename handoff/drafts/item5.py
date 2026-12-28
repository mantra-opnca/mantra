R='/Users/jprybylski/mantra-wt-events/crates/'
def sub(p,pairs):
    s=open(R+p).read()
    for a,b in pairs:
        assert s.count(a)==1,(p,s.count(a),a[:100])
        s=s.replace(a,b)
    open(R+p,'w').write(s)
s=open(R+'mantra-model/src/model_events.rs').read()
i=s.index("        // Doses into central or into depots: a generated dose is split by the depots' fractions"); j=s.index("        // An integer stage count is a finite absorption state",i)
s=s[:i]+"""        // A generated dose is split by the depots' fractions and enters a release window as a
        // supplied one does (`mammillary::deliver_extravascular`; a fraction that reads the state
        // is event-scoped, and `state` is a solve leaf below). An absorption submodel keeps a
        // dose as a history entry whose lag carries the instant's derivatives, and a reset of
        // every compartment empties the history (`compile` refuses any other).
        [StructuralComponent::MammillaryLinear { .. }] => {}
"""+s[j:]
s=s.replace("""    use crate::{MammillaryDosing, StructuralComponent};
    // Named in full, so a field""","""    use crate::StructuralComponent;
    // Named in full, so a field""")
a="""    // The stage chain's absorption state is reset whole or not at all, as a supplied reset of
    // the kernel is (issue #105), so a rule that names compartments is refused here by name.
    if matches!(plan.kernel, CompiledComponent::TransitAbsorptionLinear(_)) {
        for rule in rules {
"""
assert s.count(a)==1
s=s.replace(a,"""    // The stage chain's absorption state is reset whole or not at all, as a supplied reset of
    // the kernel is (issue #105), so a rule that names compartments is refused here by name; so is
    // one of a history, which stays in flight through a reset of compartments beside it.
    let absorbing = match &plan.kernel {
        CompiledComponent::TransitAbsorptionLinear(_) => {
            Some(("transit_absorption_linear", "absorption-stage state"))
        }
        CompiledComponent::MammillaryLinear(kernel) => kernel
            .dosing
            .absorption_model()
            .map(|_| ("a mammillary_linear absorption submodel", "absorption history")),
        _ => None,
    };
    if let CompiledComponent::MammillaryLinear(kernel) = &plan.kernel {
        if let crate::MammillaryDosing::Absorption { model } = &kernel.dosing {
            for rule in rules {
                check_submodel_dose(rule, model)?;
            }
        }
    }
    if let Some((kernel, history)) = absorbing {
        for rule in rules {
""")
a="""                            "resets {} alone: transit_absorption_linear supports only a reset of \\
                             every compartment (`\\"all\\"`), because its absorption-stage state \\
                             cannot be partially reset (issues #105, #332)","""
assert s.count(a)==1
s=s.replace(a,"""                            "resets {} alone: {kernel} supports only a reset of every \\
                             compartment (`\\"all\\"`), because its {history} cannot be partially \\
                             reset (issues #105, #332)",""")
a="""/// Compiles and validates the plan's `model_events`. Called once"""
assert s.count(a)==1
s=s.replace(a,"""/// Whether the absorption submodel `model` can take the extravascular doses `rule` gives (issue
/// #332): such a dose has an amount and a bioavailability, and no other quantity of a record.
fn check_submodel_dose(rule: &ModelEventRule, model: &crate::AbsorptionModel) -> Result<()> {
    use crate::{AbsorptionModel, DoseValueSource, ParallelAbsorptionPathway};
    // The amount, the bioavailability and the slots a record alone could fill.
    let (amount, bioavailability, others): (_, _, Vec<(&str, &DoseValueSource)>) = match model {
        AbsorptionModel::Transit {
            bioavailability, ..
        } => {
            return check_submodel_sources(rule, true, bioavailability.is_some(), &[]);
        }
        AbsorptionModel::FirstOrder {
            amount,
            rate,
            lag,
            bioavailability,
        } => (amount, bioavailability, vec![("rate", rate), ("lag", lag)]),
        AbsorptionModel::ZeroOrder {
            amount,
            rate,
            duration,
            lag,
            bioavailability,
        } => {
            let mut others = vec![("lag", lag)];
            others.extend(rate.as_ref().map(|source| ("rate", source)));
            others.extend(duration.as_ref().map(|source| ("duration", source)));
            (amount, bioavailability, others)
        }
        AbsorptionModel::Parallel {
            amount,
            pathways,
            bioavailability,
        } => {
            let others = pathways
                .iter()
                .flat_map(|pathway| match pathway {
                    ParallelAbsorptionPathway::FirstOrder { rate, lag, .. } => {
                        [("rate", rate), ("lag", lag)]
                    }
                    ParallelAbsorptionPathway::ZeroOrder { duration, lag, .. } => {
                        [("duration", duration), ("lag", lag)]
                    }
                })
                .collect();
            (amount, bioavailability, others)
        }
        AbsorptionModel::SequentialZeroThenFirstOrder {
            amount,
            zero_order_fraction: _,
            duration,
            rate,
            lag,
            bioavailability,
        } => (
            amount,
            bioavailability,
            vec![("duration", duration), ("rate", rate), ("lag", lag)],
        ),
        AbsorptionModel::SequentialLinkedZeroThenFirstOrder {
            amount,
            zero_order_fraction: _,
            duration,
            lag,
            bioavailability,
        } => (
            amount,
            bioavailability,
            vec![("duration", duration), ("lag", lag)],
        ),
    };
    let from_record: Vec<&str> = others
        .iter()
        .filter(|(_, source)| matches!(source, DoseValueSource::Event))
        .map(|(name, _)| *name)
        .collect();
    check_submodel_sources(
        rule,
        matches!(amount, DoseValueSource::Event),
        !matches!(bioavailability, DoseValueSource::Event),
        &from_record,
    )
}

fn check_submodel_sources(
    rule: &ModelEventRule,
    takes_amount: bool,
    owns_bioavailability: bool,
    from_record: &[&str],
) -> Result<()> {
    for event in &rule.events {
        let ModelEventAction::Dose {
            administration: mantra_types::DoseAdministration::Extravascular,
            bioavailability,
            ..
        } = &event.action
        else {
            continue;
        };
        let why = if !takes_amount {
            "gives a dose with an amount, but the absorption submodel declares its own".to_owned()
        } else if owns_bioavailability && bioavailability.is_some() {
            "gives a dose with a bioavailability, but the absorption submodel declares its own"
                .to_owned()
        } else if let Some(name) = from_record.first() {
            format!(
                "gives a dose to an absorption submodel that reads each dose's {name} from its \\
                 record, and a generated dose has no record"
            )
        } else {
            continue;
        };
        return Err(refuse(&rule.id, format!("{why} (issue #332)")));
    }
    Ok(())
}

/// Compiles and validates the plan's `model_events`. Called once""")
open(R+'mantra-model/src/model_events.rs','w').write(s)

sub('mantra-engine/src/model_events.rs',[("""        | CompiledComponent::OneCompartmentZeroOrderElimination(_)
        | CompiledComponent::MammillaryLinear(_) => {
            plan.kernel.route_table().admit(shape)?;
            match shape {
""","""        | CompiledComponent::OneCompartmentZeroOrderElimination(_)
        | CompiledComponent::MammillaryLinear(_) => {
            plan.kernel.route_table().admit(shape)?;
            if let (CompiledComponent::MammillaryLinear(kernel), true) = (
                &plan.kernel,
                shape == DoseShape::ExtravascularInstantaneous,
            ) {
                // The history of an absorption submodel follows the compartments (issue #332).
                if matches!(
                    kernel.dosing,
                    mantra_model::MammillaryDosing::Absorption { .. }
                ) {
                    return Ok(plan.kernel.compartment_names().len());
                }
            }
            match shape {
""")])

sub('mantra-engine/src/mammillary.rs',[
("""                    crate::dose_events::Action::Extravascular { amount, extras } => {
                        deliver_extravascular(""","""                    // Only a model event rule gives an absorption history a dose that is no record
                    // (issue #332).
                    crate::dose_events::Action::Extravascular { amount, .. } if history_stream => {
                        dose_histories.push(generated_history_entry(
                            absorption.expect("a history has a submodel"),
                            &absorption_values,
                            amount,
                            &step.time,
                        )?);
                    }
                    crate::dose_events::Action::Extravascular { amount, extras } => {
                        deliver_extravascular("""),
("""                    // Compilation runs no rule beside an absorption history
                    // (`model_events::lowering_reason`), so a reset here is of amounts alone; one
                    // during a release window is refused as a supplied reset is (issue #171).
""","""                    // A reset during a release window is refused as a supplied one is (issue
                    // #171). Beside an absorption history it is of every compartment
                    // (`model_events::compile`), and the doses in flight go with them.
"""),
("""                        let disposition = state.compartments.len();
                        for (index, amount) in to {
""","""                        let disposition = state.compartments.len();
                        if absorption.is_some() {
                            if to.len() != disposition + state.depot_amounts.len() {
                                return Err(crate::dose_events::generated_reset_refused(
                                    "absorption history's partial",
                                ));
                            }
                            dose_histories.clear();
                        }
                        for (index, amount) in to {
"""),
("""/// Recomputes `(central_clearance, central_volume, peripherals, depots, absorption_values)` at a
""","""/// The history entry of a dose a model event rule gives an absorption submodel at `arrival`
/// (issue #332): `amount` holds the rule's own bioavailability, every other quantity is the
/// submodel's (`mantra_model::model_events::compile` refuses one a record would have to give), and
/// an instant that moves enters through the lag, as a decision's dose time does.
fn generated_history_entry<T: DualNumber>(
    absorption: &AbsorptionModel,
    shared: &[T],
    amount: T,
    arrival: &crate::dose_events::EventTime<T>,
) -> Result<ResolvedDose<T>> {
    let dimension = amount.dimension();
    let event = EventValues {
        amount: Some(amount),
        rate: None,
        duration: None,
        lag: None,
        bioavailability: Some(T::constant(1.0, dimension)),
    };
    let mut evaluate = |id: &mantra_model::SemanticId| -> Result<T> {
        Err(MantraError::Unsupported(format!(
            "a generated dose of an absorption submodel reads {} at its instant (issue #332)",
            id.0
        )))
    };
    let mut cursor = SourceCursor {
        individual: shared,
        index: 0,
        dimension,
        event_scoped: &std::collections::BTreeSet::new(),
        evaluate: &mut evaluate,
        recorded_row: None,
    };
    let mut dose = resolve_transit_free_of_record(absorption, &mut cursor, event, arrival.value)?;
    if let Some(moved) = &arrival.dual {
        dose.model
            .shift_lags(&moved.subtract(&T::constant(moved.value(), dimension)));
    }
    Ok(dose)
}

/// Recomputes `(central_clearance, central_volume, peripherals, depots, absorption_values)` at a
"""),
])
# transit submodel with its own bioavailability refuses an event one: hand it none
s=open(R+'mantra-engine/src/mammillary.rs').read()
s=s.replace("""    let mut dose = resolve_transit_free_of_record(absorption, &mut cursor, event, arrival.value)?;
""","""    let mut dose = resolve_dose(
        absorption,
        &mut cursor,
        &event,
        arrival.value,
        &mantra_model::DoseValueSources::default(),
    )?;
""")
s=s.replace("""        lag: None,
        bioavailability: Some(T::constant(1.0, dimension)),
    };
    let mut evaluate = |id: &mantra_model::SemanticId| -> Result<T> {
        Err(MantraError::Unsupported(format!(
            "a generated dose of""","""        lag: None,
        // The transit submodel takes one, or has its own and refuses another.
        bioavailability: match absorption {
            AbsorptionModel::Transit { .. } => None,
            _ => Some(T::constant(1.0, dimension)),
        },
    };
    let mut evaluate = |id: &mantra_model::SemanticId| -> Result<T> {
        Err(MantraError::Unsupported(format!(
            "a generated dose of""")
open(R+'mantra-engine/src/mammillary.rs','w').write(s)

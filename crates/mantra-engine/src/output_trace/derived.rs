//! Opt-in component-internal values (issue #100): the fluxes of a structural component's own
//! dynamics at a row's state, computed only when a request names one.
//!
//! Each kernel with a separable flow structure declares its flows here as data: a source
//! compartment, a destination compartment (or the elimination sink) and a rate law over the
//! individual parameters the kernel already reads. This is the dynamics' definition read off the
//! compiled component, not a second solver: the amounts come from the kernel's own probe read and
//! the tests check every flux against a finite difference of those amounts in time.
//!
//! A `generic_ode` component does not separate flows (its right-hand side is one expression per
//! compartment), so it answers `net_internal_rate`, by evaluating its compiled derivative tape at
//! the row's state, and the flux of each reaction it declares (issue #329), whose stoichiometry the
//! compiler proved against the derivatives; a transfer is never inferred from opposite signs. Dose-history absorption kernels (`transit_absorption_linear`,
//! `mammillary_linear` with an `absorption` dosing model) keep an explicit rejection: their
//! absorption stages are dose history, not compartments with a rate law.

use super::request::ComponentFlow;
use mantra_model::{CompiledComponent, MammillaryDosing};
use mantra_types::SemanticId;
use std::collections::BTreeMap;

/// How a flow's rate depends on the source amount and on individual parameters.
pub(super) enum Law {
    /// `numerator / denominator * A_from`, or `numerator * A_from` without a denominator.
    Linear {
        numerator: SemanticId,
        denominator: Option<SemanticId>,
    },
    /// `Vmax * A / (Km + A)`.
    MichaelisMenten { vmax: SemanticId, km: SemanticId },
    /// `K0` while the source holds a positive amount, else zero.
    ZeroOrder { k0: SemanticId },
}

pub(super) struct Flow {
    pub from: String,
    /// `None` is the elimination sink.
    pub to: Option<String>,
    pub law: Law,
}

/// The kernel's separable flows, `Ok(None)` for a kernel whose dynamics are one expression per
/// compartment (`generic_ode`), or the reason it declares none.
pub(super) fn declared_flows(kernel: &CompiledComponent) -> Result<Option<Vec<Flow>>, String> {
    let linear = |num: &SemanticId, den: Option<&SemanticId>| Law::Linear {
        numerator: num.clone(),
        denominator: den.cloned(),
    };
    match kernel {
        CompiledComponent::GenericOde(_) => Ok(None),
        CompiledComponent::OneCompartmentLinear(k) => {
            let mut flows = vec![Flow {
                from: "central".into(),
                to: None,
                law: linear(&k.clearance, Some(&k.volume)),
            }];
            if let Some(ka) = &k.absorption_rate {
                flows.push(Flow {
                    from: "depot".into(),
                    to: Some("central".into()),
                    law: linear(ka, None),
                });
            }
            Ok(Some(flows))
        }
        CompiledComponent::MammillaryLinear(k) => {
            let mut flows = vec![Flow {
                from: "central".into(),
                to: None,
                law: linear(&k.central_clearance, Some(&k.central_volume)),
            }];
            for (i, p) in k.peripherals.iter().enumerate() {
                let name = format!("peripheral_{}", i + 1);
                flows.push(Flow {
                    from: "central".into(),
                    to: Some(name.clone()),
                    law: linear(&p.clearance, Some(&k.central_volume)),
                });
                flows.push(Flow {
                    from: name,
                    to: Some("central".into()),
                    law: linear(&p.clearance, Some(&p.volume)),
                });
            }
            match &k.dosing {
                MammillaryDosing::Direct { .. } | MammillaryDosing::Routes { .. } => {}
                MammillaryDosing::Depot { depots } => {
                    for (j, depot) in depots.iter().enumerate() {
                        flows.push(Flow {
                            from: format!("depot_{}", j + 1),
                            to: Some("central".into()),
                            law: linear(&depot.rate_constant, None),
                        });
                    }
                }
                MammillaryDosing::Absorption { .. } | MammillaryDosing::Complex { .. } => {
                    return Err(dose_history_reason())
                }
            }
            Ok(Some(flows))
        }
        CompiledComponent::OneCompartmentMichaelisMenten(k) => Ok(Some(vec![Flow {
            from: "central".into(),
            to: None,
            law: Law::MichaelisMenten {
                vmax: k.vmax.clone(),
                km: k.km.clone(),
            },
        }])),
        CompiledComponent::OneCompartmentZeroOrderElimination(k) => Ok(Some(vec![Flow {
            from: "central".into(),
            to: None,
            law: Law::ZeroOrder { k0: k.k0.clone() },
        }])),
        CompiledComponent::MatrixExponential(k) => {
            let mut flows: Vec<Flow> = k
                .transfers
                .iter()
                .map(|t| Flow {
                    from: t.from.0.clone(),
                    to: Some(t.to.0.clone()),
                    law: linear(&t.rate, None),
                })
                .collect();
            flows.extend(k.eliminations.iter().map(|e| Flow {
                from: e.compartment.0.clone(),
                to: None,
                law: linear(&e.rate, None),
            }));
            Ok(Some(flows))
        }
        CompiledComponent::TransitAbsorptionLinear(_) => Err(dose_history_reason()),
    }
}

fn dose_history_reason() -> String {
    "this component's absorption stages are dose history, not compartments with a rate law, so it \
     declares no component flows (the stage amounts stay readable as `state` quantities)"
        .into()
}

/// The flow's rate law evaluated at the source amount, with `parameter` resolving individual
/// parameters at the row.
fn flow_rate(
    flow: &Flow,
    amounts: &BTreeMap<String, f64>,
    parameter: &dyn Fn(&SemanticId) -> Result<f64, String>,
) -> Result<f64, String> {
    let amount = *amounts.get(&flow.from).ok_or_else(|| {
        format!(
            "the amount of `{}` is not exposed by this kernel's probe read",
            flow.from
        )
    })?;
    Ok(match &flow.law {
        Law::Linear {
            numerator,
            denominator,
        } => {
            let k = match denominator {
                Some(den) => parameter(numerator)? / parameter(den)?,
                None => parameter(numerator)?,
            };
            k * amount
        }
        Law::MichaelisMenten { vmax, km } => parameter(vmax)? * amount / (parameter(km)? + amount),
        Law::ZeroOrder { k0 } => {
            if amount > 0.0 {
                parameter(k0)?
            } else {
                0.0
            }
        }
    })
}

/// Checks a requested flow against what the component declares.
pub(super) fn validate_flow(
    kernel: &CompiledComponent,
    flow: &ComponentFlow,
) -> Result<(), String> {
    let compartments = kernel.compartment_names();
    let known = |name: &SemanticId| compartments.contains(&name.0);
    let reactions = match kernel {
        CompiledComponent::GenericOde(ode) => ode.reactions.as_ref(),
        _ => None,
    };
    if let ComponentFlow::Reaction { reaction } = flow {
        return match reactions {
            Some(declared) if declared.index_of(&reaction.0).is_some() => Ok(()),
            Some(declared) => Err(format!(
                "`{}` is not a declared reaction of this component (reactions: {})",
                reaction.0,
                declared
                    .ids
                    .iter()
                    .map(|id| id.0.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            )),
            None => Err(
                "this component declares no reactions; a reaction flux is read only from a \
                 `generic_ode` component's declared `reactions` (issue #329)"
                    .into(),
            ),
        };
    }
    match declared_flows(kernel)? {
        None => match flow {
            ComponentFlow::NetInternalRate { compartment } if known(compartment) => Ok(()),
            ComponentFlow::NetInternalRate { compartment } => {
                Err(unknown_compartment(compartment, &compartments))
            }
            _ if reactions.is_some() => Err(
                "a generic_ode component's flows are its declared reactions; ask for \
                 `reaction` by id or for `net_internal_rate` (a transfer is never inferred)"
                    .into(),
            ),
            _ => Err(
                "a generic_ode component's derivatives are one expression per compartment \
                      and do not separate flows; ask for `net_internal_rate`, or declare \
                      `reactions` (issue #329)"
                    .into(),
            ),
        },
        Some(flows) => match flow {
            ComponentFlow::NetInternalRate { compartment } if known(compartment) => Ok(()),
            ComponentFlow::NetInternalRate { compartment } => {
                Err(unknown_compartment(compartment, &compartments))
            }
            ComponentFlow::Transfer { from, to } => {
                if flows
                    .iter()
                    .any(|f| f.from == from.0 && f.to.as_deref() == Some(to.0.as_str()))
                {
                    Ok(())
                } else {
                    Err(format!(
                        "this component declares no transfer from `{}` to `{}` (declared: {})",
                        from.0,
                        to.0,
                        describe(&flows)
                    ))
                }
            }
            ComponentFlow::Elimination { from } => {
                if flows.iter().any(|f| f.from == from.0 && f.to.is_none()) {
                    Ok(())
                } else {
                    Err(format!(
                        "this component declares no elimination from `{}` (declared: {})",
                        from.0,
                        describe(&flows)
                    ))
                }
            }
            ComponentFlow::Reaction { .. } => {
                unreachable!("a reaction flow is decided before the separable flows")
            }
        },
    }
}

fn unknown_compartment(name: &SemanticId, compartments: &[String]) -> String {
    format!(
        "`{}` is not a compartment of this component (compartments: {})",
        name.0,
        compartments.join(", ")
    )
}

fn describe(flows: &[Flow]) -> String {
    flows
        .iter()
        .map(|f| match &f.to {
            Some(to) => format!("{} -> {}", f.from, to),
            None => format!("{} -> elimination", f.from),
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// A separable flow's value, or the net internal rate as inflow minus outflow. `generic_ode`'s net
/// rate is not computed here (it needs the derivative tape); see [`declared_flows`].
pub(super) fn separable_flow_value(
    kernel: &CompiledComponent,
    flow: &ComponentFlow,
    amounts: &BTreeMap<String, f64>,
    parameter: &dyn Fn(&SemanticId) -> Result<f64, String>,
) -> Result<f64, String> {
    let flows = declared_flows(kernel)?
        .ok_or_else(|| "this component does not separate flows".to_string())?;
    match flow {
        ComponentFlow::Transfer { from, to } => flows
            .iter()
            .filter(|f| f.from == from.0 && f.to.as_deref() == Some(to.0.as_str()))
            .map(|f| flow_rate(f, amounts, parameter))
            .sum(),
        ComponentFlow::Elimination { from } => flows
            .iter()
            .filter(|f| f.from == from.0 && f.to.is_none())
            .map(|f| flow_rate(f, amounts, parameter))
            .sum(),
        ComponentFlow::NetInternalRate { compartment } => {
            let mut net = 0.0;
            for f in &flows {
                if f.to.as_deref() == Some(compartment.0.as_str()) {
                    net += flow_rate(f, amounts, parameter)?;
                }
                if f.from == compartment.0 {
                    net -= flow_rate(f, amounts, parameter)?;
                }
            }
            Ok(net)
        }
        ComponentFlow::Reaction { .. } => {
            Err("a reaction flux is read only from a generic_ode component".to_string())
        }
    }
}

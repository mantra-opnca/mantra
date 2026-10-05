//! The compiled dose-route table (issue #259).
//!
//! Which dose shapes a component accepts used to be decided in a dozen per-kernel event loops,
//! each comparing the event against whatever the component declared. This module is the single
//! place that decision lives: [`CompiledComponent::route_table`] derives a [`RouteTable`] from the
//! component's declaration, and [`RouteTable::admit`] is the only accept/reject point. A kernel
//! still decides *where* an accepted dose goes (central, a depot, a compartment index); the table
//! decides only *whether* it is accepted, so a route with no declared handler stays an explicit
//! error and is never coerced into another.
//!
//! The route axis is the event axis: a dose is intravenous or extravascular
//! (`mantra_data::DoseAdministration`), and either instantaneous or finite-duration. The four
//! combinations are [`DoseShape`]s.

use std::fmt;

use mantra_types::{MantraError, Result};

use crate::{
    AdministrationRoute, CompiledComponent, CompiledGenericOdeDosing, DepotDosing, MammillaryDosing,
};

/// One of the four shapes a dose event can take.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DoseShape {
    IvBolus,
    IvInfusion,
    ExtravascularInstantaneous,
    ExtravascularFinite,
}

impl fmt::Display for DoseShape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::IvBolus => "intravenous bolus",
            Self::IvInfusion => "intravenous finite-duration",
            Self::ExtravascularInstantaneous => "extravascular instantaneous",
            Self::ExtravascularFinite => "extravascular finite-duration",
        })
    }
}

/// Which intravenous shapes a route accepts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IvRoute {
    pub bolus: bool,
    pub infusion: bool,
}

/// Which extravascular shapes a route accepts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExtravascularRoute {
    pub instantaneous: bool,
    pub finite: bool,
}

/// How a route table came to be.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouteOrigin {
    /// Derived from a legacy single-route declaration (`administration`, a mammillary `dosing`
    /// mode other than `routes`, a `generic_ode` `dosing` mode other than `routes`, a bare
    /// `dose_compartment`). Preserves that declaration's acceptance exactly, including its
    /// historical asymmetries (a legacy transit kernel absorbs an intravenous bolus through its
    /// transit history, and `generic_ode`/`matrix_exponential` land an extravascular-tagged
    /// finite dose in the declared dose compartment).
    LegacySingleRoute,
}

/// The dose shapes a compiled component accepts. See the module documentation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RouteTable {
    /// The component kind, for error messages.
    pub kernel: &'static str,
    pub iv: Option<IvRoute>,
    pub extravascular: Option<ExtravascularRoute>,
    pub origin: RouteOrigin,
    /// Appended to a rejection when the kernel has a useful alternative to offer.
    pub hint: Option<&'static str>,
}

impl RouteTable {
    /// Whether the table accepts a dose of `shape`.
    pub fn accepts(&self, shape: DoseShape) -> bool {
        match shape {
            DoseShape::IvBolus => self.iv.is_some_and(|route| route.bolus),
            DoseShape::IvInfusion => self.iv.is_some_and(|route| route.infusion),
            DoseShape::ExtravascularInstantaneous => {
                self.extravascular.is_some_and(|route| route.instantaneous)
            }
            DoseShape::ExtravascularFinite => self.extravascular.is_some_and(|route| route.finite),
        }
    }

    /// The single accept/reject decision. A rejected shape is an explicit validation error naming
    /// the shape, the component kind and what the declaration does accept.
    pub fn admit(&self, shape: DoseShape) -> Result<()> {
        if self.accepts(shape) {
            return Ok(());
        }
        Err(MantraError::Validation(format!(
            "{shape} dose event used with a {kernel} model that does not accept it; this \
declaration accepts: {accepted}{hint}",
            kernel = self.kernel,
            accepted = self.describe_accepted(),
            hint = self.hint.map_or(String::new(), |hint| format!(" ({hint})")),
        )))
    }

    fn describe_accepted(&self) -> String {
        let mut accepted = Vec::new();
        for shape in [
            DoseShape::IvBolus,
            DoseShape::IvInfusion,
            DoseShape::ExtravascularInstantaneous,
            DoseShape::ExtravascularFinite,
        ] {
            if self.accepts(shape) {
                accepted.push(shape.to_string());
            }
        }
        if accepted.is_empty() {
            "no dose".into()
        } else {
            accepted.join(", ")
        }
    }
}

const BOLUS_ONLY_HINT: &str = "this closed-form kernel is bolus-only: declare depots on a \
mammillary_linear component or use generic_ode for any other dose";

impl CompiledComponent {
    /// The compiled route table of this component (issue #259).
    pub fn route_table(&self) -> RouteTable {
        let iv = |bolus, infusion| Some(IvRoute { bolus, infusion });
        let extravascular = |instantaneous, finite| {
            Some(ExtravascularRoute {
                instantaneous,
                finite,
            })
        };
        let origin = RouteOrigin::LegacySingleRoute;
        match self {
            Self::OneCompartmentLinear(kernel) => {
                let (iv, extravascular) = match kernel.administration {
                    AdministrationRoute::IvBolus => (iv(true, false), None),
                    // A legacy `infusion` one-compartment model also accepts a bolus.
                    AdministrationRoute::Infusion => (iv(true, true), None),
                    // A finite extravascular dose has no zero-order absorption kernel here.
                    AdministrationRoute::ExtravascularFirstOrder => {
                        (None, extravascular(true, false))
                    }
                };
                RouteTable {
                    kernel: "one_compartment_linear",
                    iv,
                    extravascular,
                    origin,
                    hint: None,
                }
            }
            Self::GenericOde(kernel) => {
                let (iv, extravascular) = match &kernel.dosing {
                    // An extravascular-tagged finite dose lands in `dose_compartment`.
                    CompiledGenericOdeDosing::Direct { .. } => {
                        (iv(true, true), extravascular(false, true))
                    }
                    // A transit-dosed model absorbs an intravenous bolus through the transit
                    // history; finite doses of either tag are rejected.
                    CompiledGenericOdeDosing::Transit { .. } => {
                        (iv(true, false), extravascular(true, false))
                    }
                };
                RouteTable {
                    kernel: "generic_ode",
                    iv,
                    extravascular,
                    origin,
                    hint: Some(match &kernel.dosing {
                        CompiledGenericOdeDosing::Direct { .. } => {
                            "declare a depot compartment and dose it with bolus/infusion instead"
                        }
                        CompiledGenericOdeDosing::Transit { .. } => {
                            "transit dosing has no continuous-infusion input: use \
extravascular/bolus dosing, or a Direct-dosed generic_ode with its own depot compartment"
                        }
                    }),
                }
            }
            Self::MammillaryLinear(kernel) => {
                let (iv, extravascular) = match &kernel.dosing {
                    MammillaryDosing::Direct { route } => match route {
                        AdministrationRoute::IvBolus => (iv(true, false), None),
                        AdministrationRoute::Infusion => (iv(false, true), None),
                        // Rejected at compile time; no dose is accepted.
                        AdministrationRoute::ExtravascularFirstOrder => (None, None),
                    },
                    MammillaryDosing::Depot { depots } => {
                        let instantaneous = depots
                            .iter()
                            .any(|d| matches!(d.dosing, DepotDosing::Bolus | DepotDosing::Both));
                        let finite = depots.iter().any(|d| {
                            matches!(d.dosing, DepotDosing::ZeroOrder | DepotDosing::Both)
                        });
                        (None, extravascular(instantaneous, finite))
                    }
                    // The submodel owns routing; which of its own shapes it takes is the
                    // submodel's decision.
                    MammillaryDosing::Absorption { .. } => (None, extravascular(true, true)),
                };
                RouteTable {
                    kernel: "mammillary_linear",
                    iv,
                    extravascular,
                    origin,
                    hint: None,
                }
            }
            Self::OneCompartmentMichaelisMenten(_) => RouteTable {
                kernel: "one_compartment_michaelis_menten",
                iv: iv(true, false),
                extravascular: None,
                origin,
                hint: Some(BOLUS_ONLY_HINT),
            },
            Self::OneCompartmentZeroOrderElimination(_) => RouteTable {
                kernel: "one_compartment_zero_order_elimination",
                iv: iv(true, false),
                extravascular: None,
                origin,
                hint: Some(BOLUS_ONLY_HINT),
            },
            // Both transit kernels absorb an intravenous bolus through the transit history; finite
            // doses are rejected.
            Self::TransitAbsorptionLinear(_) => RouteTable {
                kernel: "transit_absorption_linear",
                iv: iv(true, false),
                extravascular: extravascular(true, false),
                origin,
                hint: Some("use generic_ode for a finite-duration dose"),
            },
            Self::MatrixExponential(_) => RouteTable {
                kernel: "matrix_exponential",
                iv: iv(true, true),
                extravascular: extravascular(false, true),
                origin,
                hint: None,
            },
        }
    }
}

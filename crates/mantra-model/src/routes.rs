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
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{
    AbsorptionModel, AdministrationRoute, CompiledComponent, ComplexAbsorptionShare,
    DepotCompartment, DepotDosing, DoseValueSources, MammillaryDosing, SemanticId, TransitShape,
};

/// The dose routes a `one_compartment_linear` component declares (issue #259): the alternative to
/// the single-route `administration`/`absorption_rate` fields. Exactly one of the two forms is
/// legal on a component. Each entry names a route the component accepts; a route that is not
/// declared stays an explicit error, never a silent coercion into another.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OneCompartmentRoutes {
    /// Intravenous doses, bolus or finite-duration, into the central compartment.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub iv: Option<IvRouteDeclaration>,
    /// Instantaneous extravascular doses into a first-order absorption depot. A finite-duration
    /// extravascular dose has no zero-order absorption kernel here and stays an explicit error.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extravascular: Option<OneCompartmentExtravascularRoute>,
}

/// An intravenous route declaration. It names no parameter of its own for this kernel; the
/// object form leaves room for route-scoped declarations.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct IvRouteDeclaration {
    /// Route-scoped dose-quantity sources (issue #259): applied only to intravenous doses.
    /// Mutually exclusive with a model-level `dose_values` block (no precedence between them).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dose_values: Option<DoseValueSources>,
}

/// The extravascular route of a `one_compartment_linear` component: first-order absorption
/// through a `depot` compartment at the individual parameter `absorption_rate`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OneCompartmentExtravascularRoute {
    pub absorption_rate: SemanticId,
    /// Route-scoped dose-quantity sources (issue #259): applied only to extravascular doses, so
    /// a model-sourced bioavailability can belong to the oral route alone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dose_values: Option<DoseValueSources>,
}

/// The extravascular route of a `mammillary_linear` route set (issue #259): the depot or
/// absorption-submodel handler that owns extravascular doses, exactly as the legacy `depot` and
/// `absorption` dosing modes do.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum MammillaryExtravascularRoute {
    /// One or more depot compartments decaying first-order into `Central`.
    Depot {
        depots: Vec<DepotCompartment>,
        /// Route-scoped dose-quantity sources, applied to extravascular doses only.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        dose_values: Option<DoseValueSources>,
    },
    /// A closed-form absorption submodel. Every submodel but `transit` declares its amount, rate,
    /// duration, lag and bioavailability sources itself, so a route-scoped `dose_values` may name
    /// none of them; the `transit` submodel declares neither an amount nor a lag, which
    /// `dose_values` may source exactly as for `transit_absorption_linear` (issue #197).
    Absorption {
        model: AbsorptionModel,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        dose_values: Option<DoseValueSources>,
    },
    /// Depots and an absorption submodel sharing each dose (issue #171), exactly as the
    /// `complex` dosing mode. The dose's own amount, bioavailability and lag may be sourced by
    /// the route-scoped `dose_values`; every share receives its fraction of `amount * F`.
    Complex {
        depots: Vec<DepotCompartment>,
        absorption: ComplexAbsorptionShare,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        dose_values: Option<DoseValueSources>,
    },
}

/// A route that names the compartment its doses land in (issue #259): the declared form of the
/// `matrix_exponential` and `generic_ode` routes. A bolus adds to the compartment's amount; a
/// finite-duration dose adds a constant inflow to its balance for the dose's duration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CompartmentRouteDeclaration {
    pub compartment: SemanticId,
    /// Route-scoped dose-quantity sources (issue #259): applied only to doses of this route.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dose_values: Option<DoseValueSources>,
    /// The dose shapes the route accepts, where fewer than all (issue #34). Narrowing only: a
    /// route accepts its documented shapes, and `shapes` can only take some away. It lets a
    /// `generic_ode` lowered from an analytical kernel accept exactly what the kernel accepted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shapes: Option<RouteShapes>,
}

/// The dose shapes a declared compartment route accepts (issue #34). For an intravenous route
/// `instantaneous` is a bolus and `finite` a finite-duration dose.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RouteShapes {
    pub instantaneous: bool,
    pub finite: bool,
}

/// An error where a declared `shapes` accepts no dose at all: the route would be a declaration
/// that refuses every dose sent to it.
pub(crate) fn validate_route_shapes(shapes: Option<RouteShapes>, route: &str) -> Result<()> {
    match shapes {
        Some(RouteShapes {
            instantaneous: false,
            finite: false,
        }) => Err(MantraError::Validation(format!(
            "the {route} route's `shapes` accepts no dose; omit the route instead"
        ))),
        _ => Ok(()),
    }
}

fn narrowed_iv(shapes: Option<RouteShapes>) -> IvRoute {
    let shapes = shapes.unwrap_or(RouteShapes {
        instantaneous: true,
        finite: true,
    });
    IvRoute {
        bolus: shapes.instantaneous,
        infusion: shapes.finite,
    }
}

fn narrowed_extravascular(shapes: Option<RouteShapes>) -> ExtravascularRoute {
    let shapes = shapes.unwrap_or(RouteShapes {
        instantaneous: true,
        finite: true,
    });
    ExtravascularRoute {
        instantaneous: shapes.instantaneous,
        finite: shapes.finite,
    }
}

/// The dose routes a `matrix_exponential` component declares: the alternative to
/// `dose_compartment`. Each route may land in its own compartment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MatrixExponentialRoutes {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub iv: Option<CompartmentRouteDeclaration>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extravascular: Option<CompartmentRouteDeclaration>,
}

/// The extravascular route of a `generic_ode` route set (issue #259).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum GenericOdeExtravascularRoute {
    /// Doses land in a declared compartment: a bolus adds to its amount, a finite-duration dose
    /// adds a constant inflow to its balance. Unlike the single-route `direct` dosing mode, an
    /// extravascular dose is accepted here, into a compartment other than the intravenous one.
    Direct {
        compartment: SemanticId,
        /// Route-scoped dose-quantity sources (amount and bioavailability only, as for any
        /// directly-dosed `generic_ode`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        dose_values: Option<DoseValueSources>,
        /// The dose shapes accepted, where fewer than both (issue #34; narrowing only, as
        /// `CompartmentRouteDeclaration::shapes`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        shapes: Option<RouteShapes>,
    },
    /// Doses enter through the Gamma/Erlang transit input of `GenericOdeDosing::Transit` into
    /// `target_compartment`. A transit input has no continuous-infusion form, so a
    /// finite-duration extravascular dose stays an explicit error.
    Transit {
        target_compartment: SemanticId,
        rate: SemanticId,
        n: TransitShape,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        bioavailability: Option<SemanticId>,
    },
}

/// Where a dose of one shape lands in a `generic_ode` component (issue #259).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DoseLanding {
    /// Index into the component's compartments: a bolus adds to its amount, a finite-duration
    /// dose adds a constant inflow to its balance.
    Compartment(usize),
    /// The transit dose history.
    Transit,
}

/// Where each dose shape lands in a `generic_ode` component; `None` for a shape the component
/// has no handler for (the route table rejects such a dose before this is consulted).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OdeLandings {
    pub iv_bolus: Option<DoseLanding>,
    pub iv_infusion: Option<DoseLanding>,
    pub extravascular_instantaneous: Option<DoseLanding>,
    pub extravascular_finite: Option<DoseLanding>,
}

impl OdeLandings {
    pub fn of(&self, shape: DoseShape) -> Option<DoseLanding> {
        match shape {
            DoseShape::IvBolus => self.iv_bolus,
            DoseShape::IvInfusion => self.iv_infusion,
            DoseShape::ExtravascularInstantaneous => self.extravascular_instantaneous,
            DoseShape::ExtravascularFinite => self.extravascular_finite,
        }
    }
}

/// The dose routes a `transit_absorption_linear` component declares (issue #259). The
/// extravascular route is intrinsic — the transit input *is* the extravascular absorption — so
/// declaring `routes` at all accepts instantaneous extravascular doses and, unlike the legacy
/// component, routes nothing else through the transit history: an intravenous dose lands in
/// `central` only if an `iv` route is declared, and is an explicit error otherwise.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TransitRoutes {
    /// Intravenous doses into the central compartment: a bolus, or a finite-duration dose with
    /// its closed-form response. Its `dose_values` may source `amount` and `bioavailability`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub iv: Option<IvRouteDeclaration>,
    /// Route-scoped sources of the extravascular doses (`amount` and `lag`), in place of the
    /// model-level `dose_values` block.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extravascular: Option<TransitExtravascularDeclaration>,
}

/// The extravascular route of a `transit_absorption_linear` route set.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TransitExtravascularDeclaration {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dose_values: Option<DoseValueSources>,
}

/// The route axis of a dose (issue #259): the event's `administration`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DoseRoute {
    Iv,
    Extravascular,
}

impl DoseRoute {
    pub fn label(self) -> &'static str {
        match self {
            Self::Iv => "iv",
            Self::Extravascular => "extravascular",
        }
    }
}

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
    /// Declared by a `routes` block (issue #259). Strict: a declared route accepts exactly the
    /// shapes documented for it, uniformly across kernels.
    Declared,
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

impl RouteTable {
    /// The table of a legacy single-route `one_compartment_linear` declaration.
    pub(crate) fn one_compartment_legacy(administration: AdministrationRoute) -> Self {
        let (iv, extravascular) = match administration {
            AdministrationRoute::IvBolus => (
                Some(IvRoute {
                    bolus: true,
                    infusion: false,
                }),
                None,
            ),
            // A legacy `infusion` one-compartment model also accepts a bolus.
            AdministrationRoute::Infusion => (
                Some(IvRoute {
                    bolus: true,
                    infusion: true,
                }),
                None,
            ),
            // A finite extravascular dose has no zero-order absorption kernel here.
            AdministrationRoute::ExtravascularFirstOrder => (
                None,
                Some(ExtravascularRoute {
                    instantaneous: true,
                    finite: false,
                }),
            ),
        };
        Self {
            kernel: ONE_COMPARTMENT,
            iv,
            extravascular,
            origin: RouteOrigin::LegacySingleRoute,
            hint: None,
        }
    }

    /// The table of a declared `one_compartment_linear` `routes` block.
    pub(crate) fn one_compartment_declared(routes: &OneCompartmentRoutes) -> Self {
        Self {
            kernel: ONE_COMPARTMENT,
            iv: routes.iv.as_ref().map(|_| IvRoute {
                bolus: true,
                infusion: true,
            }),
            extravascular: routes.extravascular.as_ref().map(|_| ExtravascularRoute {
                instantaneous: true,
                finite: false,
            }),
            origin: RouteOrigin::Declared,
            hint: Some(
                "a finite-duration extravascular dose has no zero-order absorption kernel in \
one_compartment_linear; use an iv infusion or an instantaneous extravascular dose",
            ),
        }
    }
}

const ONE_COMPARTMENT: &str = "one_compartment_linear";
const TRANSIT: &str = "transit_absorption_linear";

impl RouteTable {
    /// The table of a legacy `transit_absorption_linear`: instantaneous doses of either tag enter
    /// through the transit history (the intravenous bolus conflation, preserved and documented);
    /// finite doses are rejected.
    pub(crate) fn transit_legacy() -> Self {
        Self {
            kernel: TRANSIT,
            iv: Some(IvRoute {
                bolus: true,
                infusion: false,
            }),
            extravascular: Some(ExtravascularRoute {
                instantaneous: true,
                finite: false,
            }),
            origin: RouteOrigin::LegacySingleRoute,
            hint: Some("use generic_ode for a finite-duration dose"),
        }
    }

    /// The table of a declared `transit_absorption_linear` route set: strict, and with the
    /// intravenous route present only if declared.
    pub(crate) fn transit_declared(routes: &TransitRoutes) -> Self {
        Self {
            kernel: TRANSIT,
            iv: routes.iv.as_ref().map(|_| IvRoute {
                bolus: true,
                infusion: true,
            }),
            extravascular: Some(ExtravascularRoute {
                instantaneous: true,
                finite: false,
            }),
            origin: RouteOrigin::Declared,
            hint: Some(
                "a finite-duration extravascular dose has no transit-input form; use an iv \
infusion, or a generic_ode component with a direct extravascular route",
            ),
        }
    }
}
const GENERIC_ODE: &str = "generic_ode";

impl RouteTable {
    /// The table of a legacy single-route `generic_ode` dosing mode.
    pub(crate) fn generic_ode_legacy(transit: bool) -> Self {
        let (iv, extravascular, hint) = if transit {
            // A transit-dosed model absorbs an intravenous bolus through the transit history;
            // finite doses of either tag are rejected.
            (
                IvRoute {
                    bolus: true,
                    infusion: false,
                },
                ExtravascularRoute {
                    instantaneous: true,
                    finite: false,
                },
                "transit dosing has no continuous-infusion input: use extravascular/bolus \
dosing, or a Direct-dosed generic_ode with its own depot compartment",
            )
        } else {
            // An extravascular-tagged finite dose lands in `dose_compartment`.
            (
                IvRoute {
                    bolus: true,
                    infusion: true,
                },
                ExtravascularRoute {
                    instantaneous: false,
                    finite: true,
                },
                "declare a depot compartment and dose it with bolus/infusion instead",
            )
        };
        Self {
            kernel: GENERIC_ODE,
            iv: Some(iv),
            extravascular: Some(extravascular),
            origin: RouteOrigin::LegacySingleRoute,
            hint: Some(hint),
        }
    }

    /// The table of a declared `generic_ode` route set.
    pub(crate) fn generic_ode_declared(
        iv: &Option<CompartmentRouteDeclaration>,
        extravascular: &Option<GenericOdeExtravascularRoute>,
    ) -> Self {
        Self {
            kernel: GENERIC_ODE,
            iv: iv.as_ref().map(|route| narrowed_iv(route.shapes)),
            extravascular: extravascular.as_ref().map(|route| match route {
                GenericOdeExtravascularRoute::Direct { shapes, .. } => {
                    narrowed_extravascular(*shapes)
                }
                GenericOdeExtravascularRoute::Transit { .. } => ExtravascularRoute {
                    instantaneous: true,
                    finite: false,
                },
            }),
            origin: RouteOrigin::Declared,
            hint: Some(
                "a transit extravascular route has no continuous-infusion input; use an iv \
infusion, or declare a direct extravascular route",
            ),
        }
    }
}
const MATRIX_EXPONENTIAL: &str = "matrix_exponential";

impl RouteTable {
    /// The table of a legacy `matrix_exponential` `dose_compartment`: bolus and finite doses of
    /// either tag, with an extravascular-tagged finite dose landing in the dose compartment.
    pub(crate) fn matrix_exponential_legacy() -> Self {
        Self {
            kernel: MATRIX_EXPONENTIAL,
            iv: Some(IvRoute {
                bolus: true,
                infusion: true,
            }),
            extravascular: Some(ExtravascularRoute {
                instantaneous: false,
                finite: true,
            }),
            origin: RouteOrigin::LegacySingleRoute,
            hint: None,
        }
    }

    /// The table of a declared `matrix_exponential` route set: each declared route accepts bolus
    /// and finite doses into its own compartment.
    pub(crate) fn matrix_exponential_declared(routes: &MatrixExponentialRoutes) -> Self {
        Self {
            kernel: MATRIX_EXPONENTIAL,
            iv: routes.iv.as_ref().map(|route| narrowed_iv(route.shapes)),
            extravascular: routes
                .extravascular
                .as_ref()
                .map(|route| narrowed_extravascular(route.shapes)),
            origin: RouteOrigin::Declared,
            hint: None,
        }
    }
}
const MAMMILLARY: &str = "mammillary_linear";

impl RouteTable {
    /// The table of a legacy single-route `mammillary_linear` dosing mode.
    pub(crate) fn mammillary_legacy(dosing: &MammillaryDosing) -> Self {
        let (iv, extravascular) = match dosing {
            MammillaryDosing::Direct { route } => match route {
                AdministrationRoute::IvBolus => (
                    Some(IvRoute {
                        bolus: true,
                        infusion: false,
                    }),
                    None,
                ),
                AdministrationRoute::Infusion => (
                    Some(IvRoute {
                        bolus: false,
                        infusion: true,
                    }),
                    None,
                ),
                // Rejected at compile time; no dose is accepted.
                AdministrationRoute::ExtravascularFirstOrder => (None, None),
            },
            MammillaryDosing::Depot { depots } => (None, Some(depot_route(depots))),
            // The submodel owns routing; which of its own shapes it takes is the submodel's
            // decision.
            MammillaryDosing::Absorption { .. } => (
                None,
                Some(ExtravascularRoute {
                    instantaneous: true,
                    finite: true,
                }),
            ),
            MammillaryDosing::Complex { .. } => (None, Some(COMPLEX_ROUTE)),
            // A declared route set builds its table through `mammillary_declared`.
            MammillaryDosing::Routes { .. } => (None, None),
        };
        Self {
            kernel: MAMMILLARY,
            iv,
            extravascular,
            origin: RouteOrigin::LegacySingleRoute,
            hint: matches!(dosing, MammillaryDosing::Complex { .. }).then_some(COMPLEX_HINT),
        }
    }

    /// The table of a declared `mammillary_linear` route set.
    pub(crate) fn mammillary_declared(
        iv: &Option<IvRouteDeclaration>,
        extravascular: &Option<MammillaryExtravascularRoute>,
    ) -> Self {
        Self {
            kernel: MAMMILLARY,
            iv: iv.as_ref().map(|_| IvRoute {
                bolus: true,
                infusion: true,
            }),
            extravascular: extravascular.as_ref().map(|route| match route {
                MammillaryExtravascularRoute::Depot { depots, .. } => depot_route(depots),
                MammillaryExtravascularRoute::Absorption { .. } => ExtravascularRoute {
                    instantaneous: true,
                    finite: true,
                },
                MammillaryExtravascularRoute::Complex { .. } => COMPLEX_ROUTE,
            }),
            origin: RouteOrigin::Declared,
            hint: matches!(
                extravascular,
                Some(MammillaryExtravascularRoute::Complex { .. })
            )
            .then_some(COMPLEX_HINT),
        }
    }
}

/// A complex administration (issue #171) splits an instantaneous dose between its depots and
/// its absorption submodel; a finite-duration dose has no share rule and stays an error.
const COMPLEX_ROUTE: ExtravascularRoute = ExtravascularRoute {
    instantaneous: true,
    finite: false,
};

const COMPLEX_HINT: &str = "a complex administration splits an instantaneous dose; give a depot a `release` or use a zero-order absorption submodel for a finite input";

fn depot_route(depots: &[DepotCompartment]) -> ExtravascularRoute {
    ExtravascularRoute {
        instantaneous: depots
            .iter()
            .any(|d| matches!(d.dosing, DepotDosing::Bolus | DepotDosing::Both)),
        finite: depots
            .iter()
            .any(|d| matches!(d.dosing, DepotDosing::ZeroOrder | DepotDosing::Both)),
    }
}

impl CompiledComponent {
    /// The compiled route table of this component (issue #259).
    pub fn route_table(&self) -> RouteTable {
        // The closed-form bolus-only kernels declare no route: they accept an intravenous bolus and
        // reject everything else (issue #259).
        let bolus_only = Some(IvRoute {
            bolus: true,
            infusion: false,
        });
        let origin = RouteOrigin::LegacySingleRoute;
        match self {
            Self::OneCompartmentLinear(kernel) => kernel.routes,
            Self::GenericOde(kernel) => kernel.routes,
            Self::MammillaryLinear(kernel) => kernel.routes,
            Self::OneCompartmentMichaelisMenten(_) => RouteTable {
                kernel: "one_compartment_michaelis_menten",
                iv: bolus_only,
                extravascular: None,
                origin,
                hint: Some(BOLUS_ONLY_HINT),
            },
            Self::OneCompartmentZeroOrderElimination(_) => RouteTable {
                kernel: "one_compartment_zero_order_elimination",
                iv: bolus_only,
                extravascular: None,
                origin,
                hint: Some(BOLUS_ONLY_HINT),
            },
            Self::TransitAbsorptionLinear(kernel) => kernel.routes,
            Self::MatrixExponential(kernel) => kernel.routes,
        }
    }
}

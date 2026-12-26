//! The second-order pass of each closed-form kernel, written once (issue #17).
//!
//! A kernel used to carry three copies of this pass, one per coordinate it can be seeded in (the
//! random effects, the joint fixed and random effects, and that joint with a group vector). The
//! copies differed in which seeding function they called and in nothing else. Here the coordinate
//! is a [`SecondOrderSeeding`] and each kernel has one function, which seeds, describes the pass
//! as a [`SecondOrderPass`] and hands it to [`run_second_order`] to run over the carrier chosen
//! for its width (`carrier`).

use crate::carrier::{
    lower_all, lower_dose_context, lower_initial, lower_map, run_second_order, CarrierChoice,
    SecondOrderCarrier, SecondOrderPass, SecondOrderPrediction,
};
use crate::derived_metrics::probe::TrajectoryPoint;
use crate::dose_events::{self, DoseContext};
use crate::initial_state::{self, InitialState};
use crate::{
    covariates, initial_series_covariate_state, mammillary, matrix_exponential, michaelis_menten,
    ode, transit_absorption, zero_order_elimination, ActiveCovariates, Prediction,
};
use mantra_data::SubjectEvents;
use mantra_model::{
    CompiledComponent, DualNumber, ExecutableModelPlan, IndividualValues, SecondOrderDual,
    TransitAbsorptionValues,
};
use mantra_types::{Result, SemanticId};
use std::borrow::Cow;
use std::collections::BTreeMap;

pub(crate) mod lanes;

/// The sink of runtime-only analysis probes, `None` for a pass that answers none.
type Probes<'a> = Option<&'a mut Vec<TrajectoryPoint>>;

/// The seeded `(fixed, random)` leaf maps of a kernel that evaluates its own expressions.
type LeafMaps = (
    BTreeMap<SemanticId, SecondOrderDual>,
    BTreeMap<SemanticId, SecondOrderDual>,
);

/// The coordinate a second-order pass is seeded in. They differ in what they seed and in
/// nothing a kernel does with the seeds.
#[derive(Debug, Clone, Copy)]
pub(crate) enum SecondOrderSeeding<'a> {
    /// `eta` alone, fixed effects held constant: the conditional-mode objective.
    Eta,
    /// The joint `[fixed_log; eta]`.
    Joint,
    /// The joint `[fixed_log; eta; group]` at a subject's resolved group vector.
    JointWithGroup(&'a [f64]),
    /// The fixed effects at these indices alone, every other one and `eta` held constant: the
    /// EM M-step's draws (issue #480).
    Moved(&'a [usize]),
}

impl SecondOrderSeeding<'_> {
    /// The declared initial amounts in this coordinate.
    fn initial(
        self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
    ) -> Result<InitialState<SecondOrderDual>> {
        match self {
            Self::Eta => initial_state::second_order(model, subject, eta),
            Self::Joint => initial_state::joint_second_order(model, subject, eta),
            Self::JointWithGroup(group) => {
                initial_state::joint_second_order_with_group(model, subject, eta, group)
            }
            Self::Moved(moved) => initial_state::moved_second_order(model, subject, eta, moved),
        }
    }

    /// The dose context in this coordinate, `None` for a plan that resolves no dose at execution.
    fn dose_context(
        self,
        model: &ExecutableModelPlan,
        eta: &[f64],
    ) -> Option<DoseContext<SecondOrderDual>> {
        match self {
            Self::Eta => dose_events::styles::second_order(model, eta),
            Self::Joint => dose_events::styles::joint_second_order(model, eta),
            Self::JointWithGroup(group) => {
                dose_events::styles::joint_second_order_with_group(model, eta, group)
            }
            Self::Moved(moved) => dose_events::styles::moved_second_order(model, eta, moved),
        }
    }

    /// The seeded leaf maps, for a kernel that evaluates its own expressions.
    pub(crate) fn leaf_maps(self, model: &ExecutableModelPlan, eta: &[f64]) -> LeafMaps {
        match self {
            Self::Eta => ode::seed_eta_second_order(model, eta),
            Self::Joint => ode::seed_joint_second_order(model, eta),
            Self::JointWithGroup(group) => {
                ode::seed_joint_second_order_with_group(model, eta, group)
            }
            Self::Moved(moved) => model.seed_moved_second_order(eta, moved),
        }
    }

    fn one_compartment_values(
        self,
        model: &ExecutableModelPlan,
        eta: &[f64],
    ) -> Result<IndividualValues<SecondOrderDual>> {
        match self {
            Self::Eta => model.second_order_individual_values(eta),
            Self::Joint => model.joint_second_order_individual_values(eta),
            Self::JointWithGroup(group) => {
                model.joint_second_order_individual_values_with_group(eta, group)
            }
            Self::Moved(moved) => {
                let (fixed, random) = model.seed_moved_second_order(eta, moved);
                model.individual_values_forward(&fixed, &random)
            }
        }
    }

    fn mammillary_values(
        self,
        model: &ExecutableModelPlan,
        eta: &[f64],
    ) -> Result<Vec<SecondOrderDual>> {
        match self {
            Self::Eta => model.second_order_mammillary_values(eta),
            Self::Joint => model.joint_second_order_mammillary_values(eta),
            Self::JointWithGroup(group) => {
                model.joint_second_order_mammillary_values_with_group(eta, group)
            }
            Self::Moved(moved) => {
                let (fixed, random) = model.seed_moved_second_order(eta, moved);
                model.mammillary_values_forward(&fixed, &random)
            }
        }
    }

    fn michaelis_menten_values(
        self,
        model: &ExecutableModelPlan,
        eta: &[f64],
    ) -> Result<Vec<SecondOrderDual>> {
        match self {
            Self::Eta => model.second_order_michaelis_menten_values(eta),
            Self::Joint => model.joint_second_order_michaelis_menten_values(eta),
            Self::JointWithGroup(group) => {
                model.joint_second_order_michaelis_menten_values_with_group(eta, group)
            }
            Self::Moved(moved) => {
                let (fixed, random) = model.seed_moved_second_order(eta, moved);
                model.michaelis_menten_values_forward(&fixed, &random)
            }
        }
    }

    fn zero_order_elimination_values(
        self,
        model: &ExecutableModelPlan,
        eta: &[f64],
    ) -> Result<Vec<SecondOrderDual>> {
        match self {
            Self::Eta => model.second_order_zero_order_elimination_values(eta),
            Self::Joint => model.joint_second_order_zero_order_elimination_values(eta),
            Self::JointWithGroup(group) => {
                model.joint_second_order_zero_order_elimination_values_with_group(eta, group)
            }
            Self::Moved(moved) => {
                let (fixed, random) = model.seed_moved_second_order(eta, moved);
                model.zero_order_elimination_values_forward(&fixed, &random)
            }
        }
    }

    fn transit_absorption_values(
        self,
        model: &ExecutableModelPlan,
        eta: &[f64],
    ) -> Result<TransitAbsorptionValues<SecondOrderDual>> {
        match self {
            Self::Eta => model.second_order_transit_absorption_values(eta),
            Self::Joint => model.joint_second_order_transit_absorption_values(eta),
            Self::JointWithGroup(group) => {
                model.joint_second_order_transit_absorption_values_with_group(eta, group)
            }
            Self::Moved(moved) => {
                let (fixed, random) = model.seed_moved_second_order(eta, moved);
                model.transit_absorption_values_forward(&fixed, &random)
            }
        }
    }
}

/// Where a subject's series-backed covariates stand at the start of its stream.
struct SeriesCovariates {
    breakpoints: Vec<covariates::SeriesCovariateBreakpoint>,
    categorical_breakpoints: Vec<covariates::CategoricalCovariateBreakpoint>,
    active: ActiveCovariates,
}

impl SeriesCovariates {
    fn at_start(model: &ExecutableModelPlan, subject: &SubjectEvents) -> Result<Self> {
        let (breakpoints, categorical_breakpoints, active) =
            initial_series_covariate_state(model, subject)?;
        Ok(Self {
            breakpoints,
            categorical_breakpoints,
            active,
        })
    }

    /// `model` with these covariate values bound, or `model` itself when it reads no series.
    fn bound<'m>(&self, model: &'m ExecutableModelPlan) -> Result<Cow<'m, ExecutableModelPlan>> {
        if model.series_backed_covariates.is_empty()
            && model.series_backed_categorical_covariates.is_empty()
            && model.has_covariate_occurred_series.is_empty()
        {
            return Ok(Cow::Borrowed(model));
        }
        Ok(Cow::Owned(rebound(model, &self.active)?))
    }
}

/// `model` re-bound to the covariate values in force after a breakpoint.
fn rebound(model: &ExecutableModelPlan, active: &ActiveCovariates) -> Result<ExecutableModelPlan> {
    model
        .with_covariates(&active.numeric)?
        .with_categorical_covariates(&active.categorical)
}

struct OneCompartmentPass<'a> {
    model: &'a ExecutableModelPlan,
    subject: &'a SubjectEvents,
    values: IndividualValues<SecondOrderDual>,
    initial: InitialState<SecondOrderDual>,
    dose_context: Option<DoseContext<SecondOrderDual>>,
    series: SeriesCovariates,
    recompute: &'a dyn Fn(&ActiveCovariates) -> Result<IndividualValues<SecondOrderDual>>,
    probes: Probes<'a>,
}

impl SecondOrderPass for OneCompartmentPass<'_> {
    fn width(&self) -> usize {
        self.values.clearance.dimension()
    }

    fn run<C: SecondOrderCarrier>(self) -> Result<Vec<(Prediction, C)>> {
        let recompute = self.recompute;
        let lowered = |values: IndividualValues<SecondOrderDual>| {
            (
                C::lower(values.clearance),
                C::lower(values.volume),
                values.absorption_rate.map(C::lower),
            )
        };
        let (clearance, volume, absorption_rate) = lowered(self.values);
        crate::simulate_subject_forward(
            self.model,
            self.subject,
            clearance,
            volume,
            absorption_rate,
            &self.initial.map(lower_initial),
            self.dose_context.map(lower_dose_context).as_ref(),
            self.series.breakpoints,
            self.series.categorical_breakpoints,
            self.series.active,
            &|active: &ActiveCovariates| Ok(lowered(recompute(active)?)),
            self.probes,
        )
    }
}

/// What seeds a `one_compartment_linear` second-order pass: the individual values of a plan
/// with the covariates in force bound, the declared initial amounts and the dose context. A
/// [`SecondOrderSeeding`] is one source of these; a pass that holds some random effects at zero
/// (`held_zero_eta`) is another, and runs the same pass.
pub(crate) struct OneCompartmentSeeds<'a> {
    pub values: &'a dyn Fn(&ExecutableModelPlan) -> Result<IndividualValues<SecondOrderDual>>,
    pub initial: &'a dyn Fn() -> Result<InitialState<SecondOrderDual>>,
    pub dose_context: &'a dyn Fn() -> Result<Option<DoseContext<SecondOrderDual>>>,
}

/// The `one_compartment_linear` second-order pass from `seeds`.
pub(crate) fn one_compartment_seeded(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    seeds: OneCompartmentSeeds<'_>,
    probes: Probes<'_>,
    choice: CarrierChoice,
) -> Result<Vec<SecondOrderPrediction>> {
    let series = SeriesCovariates::at_start(model, subject)?;
    let values = (seeds.values)(&*series.bound(model)?)?;
    run_second_order(
        OneCompartmentPass {
            model,
            subject,
            values,
            initial: (seeds.initial)()?,
            dose_context: (seeds.dose_context)()?,
            series,
            recompute: &|active: &ActiveCovariates| (seeds.values)(&rebound(model, active)?),
            probes,
        },
        choice,
    )
}

/// The `one_compartment_linear` second-order pass.
pub(crate) fn one_compartment(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    seeding: SecondOrderSeeding<'_>,
    probes: Probes<'_>,
    choice: CarrierChoice,
) -> Result<Vec<SecondOrderPrediction>> {
    one_compartment_seeded(
        model,
        subject,
        OneCompartmentSeeds {
            values: &|plan| seeding.one_compartment_values(plan, eta),
            initial: &|| seeding.initial(model, subject, eta),
            dose_context: &|| Ok(seeding.dose_context(model, eta)),
        },
        probes,
        choice,
    )
}

struct MammillaryPass<'a> {
    model: &'a ExecutableModelPlan,
    subject: &'a SubjectEvents,
    kernel: &'a mantra_model::CompiledMammillaryLinear,
    values: Vec<SecondOrderDual>,
    initial: InitialState<SecondOrderDual>,
    dose_context: Option<DoseContext<SecondOrderDual>>,
    series: SeriesCovariates,
    recompute: &'a dyn Fn(&ActiveCovariates) -> Result<Vec<SecondOrderDual>>,
    probes: Probes<'a>,
}

impl SecondOrderPass for MammillaryPass<'_> {
    fn width(&self) -> usize {
        self.values.first().map_or(0, DualNumber::dimension)
    }

    fn run<C: SecondOrderCarrier>(self) -> Result<Vec<(Prediction, C)>> {
        let (recompute, kernel) = (self.recompute, self.kernel);
        let (central_clearance, central_volume, peripherals, depots, absorption_values) =
            mammillary::unpack(lower_all::<C>(self.values), kernel);
        mammillary::simulate_subject_forward(
            self.model,
            self.subject,
            central_clearance,
            central_volume,
            peripherals,
            depots,
            absorption_values,
            &self.initial.map(lower_initial),
            self.dose_context.map(lower_dose_context).as_ref(),
            self.series.breakpoints,
            self.series.categorical_breakpoints,
            self.series.active,
            &|active: &ActiveCovariates| {
                Ok(mammillary::unpack(
                    lower_all::<C>(recompute(active)?),
                    kernel,
                ))
            },
            self.probes,
        )
    }
}

/// The `mammillary_linear` second-order pass.
pub(crate) fn mammillary(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    seeding: SecondOrderSeeding<'_>,
    probes: Probes<'_>,
    choice: CarrierChoice,
) -> Result<Vec<SecondOrderPrediction>> {
    let CompiledComponent::MammillaryLinear(kernel) = &model.kernel else {
        unreachable!("kernel_dispatch only calls this for a MammillaryLinear plan")
    };
    let series = SeriesCovariates::at_start(model, subject)?;
    let values = seeding.mammillary_values(&*series.bound(model)?, eta)?;
    run_second_order(
        MammillaryPass {
            model,
            subject,
            kernel,
            values,
            initial: seeding.initial(model, subject, eta)?,
            dose_context: seeding.dose_context(model, eta),
            series,
            recompute: &|active: &ActiveCovariates| {
                seeding.mammillary_values(&rebound(model, active)?, eta)
            },
            probes,
        },
        choice,
    )
}

/// What a pass without series-backed covariates is made of: flat seeded values.
struct FlatPass<'a, V> {
    model: &'a ExecutableModelPlan,
    subject: &'a SubjectEvents,
    values: V,
    initial: InitialState<SecondOrderDual>,
    dose_context: Option<DoseContext<SecondOrderDual>>,
    probes: Probes<'a>,
}

impl<'a, V> FlatPass<'a, V> {
    fn seeded(
        model: &'a ExecutableModelPlan,
        subject: &'a SubjectEvents,
        eta: &[f64],
        seeding: SecondOrderSeeding<'_>,
        values: V,
        probes: Probes<'a>,
    ) -> Result<Self> {
        Ok(Self {
            model,
            subject,
            values,
            initial: seeding.initial(model, subject, eta)?,
            dose_context: seeding.dose_context(model, eta),
            probes,
        })
    }
}

struct MichaelisMenten(Vec<SecondOrderDual>);

impl SecondOrderPass for FlatPass<'_, MichaelisMenten> {
    fn width(&self) -> usize {
        self.values.0.first().map_or(0, DualNumber::dimension)
    }

    fn run<C: SecondOrderCarrier>(self) -> Result<Vec<(Prediction, C)>> {
        let (vmax, km, volume) = michaelis_menten::unpack(lower_all::<C>(self.values.0));
        michaelis_menten::simulate_subject_forward(
            self.model,
            self.subject,
            vmax,
            km,
            volume,
            &self.initial.map(lower_initial),
            self.dose_context.map(lower_dose_context).as_ref(),
            self.probes,
        )
    }
}

/// The `one_compartment_michaelis_menten` second-order pass.
pub(crate) fn michaelis_menten(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    seeding: SecondOrderSeeding<'_>,
    probes: Probes<'_>,
    choice: CarrierChoice,
) -> Result<Vec<SecondOrderPrediction>> {
    let values = MichaelisMenten(seeding.michaelis_menten_values(model, eta)?);
    run_second_order(
        FlatPass::seeded(model, subject, eta, seeding, values, probes)?,
        choice,
    )
}

struct ZeroOrderElimination(Vec<SecondOrderDual>);

impl SecondOrderPass for FlatPass<'_, ZeroOrderElimination> {
    fn width(&self) -> usize {
        self.values.0.first().map_or(0, DualNumber::dimension)
    }

    fn run<C: SecondOrderCarrier>(self) -> Result<Vec<(Prediction, C)>> {
        let (k0, volume) = zero_order_elimination::unpack(lower_all::<C>(self.values.0));
        zero_order_elimination::simulate_subject_forward(
            self.model,
            self.subject,
            k0,
            volume,
            &self.initial.map(lower_initial),
            self.dose_context.map(lower_dose_context).as_ref(),
            self.probes,
        )
    }
}

/// The `one_compartment_zero_order_elimination` second-order pass.
pub(crate) fn zero_order_elimination(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    seeding: SecondOrderSeeding<'_>,
    probes: Probes<'_>,
    choice: CarrierChoice,
) -> Result<Vec<SecondOrderPrediction>> {
    let values = ZeroOrderElimination(seeding.zero_order_elimination_values(model, eta)?);
    run_second_order(
        FlatPass::seeded(model, subject, eta, seeding, values, probes)?,
        choice,
    )
}

impl SecondOrderPass for FlatPass<'_, TransitAbsorptionValues<SecondOrderDual>> {
    fn width(&self) -> usize {
        self.values.central_clearance.dimension()
    }

    fn run<C: SecondOrderCarrier>(self) -> Result<Vec<(Prediction, C)>> {
        let values = self.values;
        transit_absorption::simulate_subject_forward(
            self.model,
            self.subject,
            C::lower(values.central_clearance),
            C::lower(values.central_volume),
            values
                .peripherals
                .into_iter()
                .map(|(clearance, volume)| (C::lower(clearance), C::lower(volume)))
                .collect(),
            C::lower(values.transit_rate),
            C::lower(values.transit_shape),
            values.bioavailability.map(C::lower),
            &self.initial.map(lower_initial),
            self.dose_context.map(lower_dose_context).as_ref(),
            self.probes,
        )
    }
}

/// The `transit_absorption_linear` second-order pass.
pub(crate) fn transit_absorption(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    seeding: SecondOrderSeeding<'_>,
    probes: Probes<'_>,
    choice: CarrierChoice,
) -> Result<Vec<SecondOrderPrediction>> {
    let values = seeding.transit_absorption_values(model, eta)?;
    run_second_order(
        FlatPass::seeded(model, subject, eta, seeding, values, probes)?,
        choice,
    )
}

/// A `matrix_exponential` pass: the kernel evaluates its rate matrix from the seeded leaves.
struct MatrixExponentialPass<'a> {
    model: &'a ExecutableModelPlan,
    subject: &'a SubjectEvents,
    leaves: LeafMaps,
    dose_context: Option<DoseContext<SecondOrderDual>>,
    probes: Probes<'a>,
}

impl SecondOrderPass for MatrixExponentialPass<'_> {
    fn width(&self) -> usize {
        let (fixed, random) = &self.leaves;
        fixed
            .values()
            .chain(random.values())
            .next()
            .map_or(0, DualNumber::dimension)
    }

    fn run<C: SecondOrderCarrier>(self) -> Result<Vec<(Prediction, C)>> {
        let (fixed, random) = self.leaves;
        matrix_exponential::simulate_subject_forward(
            self.model,
            self.subject,
            &lower_map::<C>(fixed),
            &lower_map::<C>(random),
            self.dose_context.map(lower_dose_context).as_ref(),
            self.probes,
        )
    }
}

/// The `matrix_exponential` second-order pass.
pub(crate) fn matrix_exponential(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    seeding: SecondOrderSeeding<'_>,
    probes: Probes<'_>,
    choice: CarrierChoice,
) -> Result<Vec<SecondOrderPrediction>> {
    let leaves = seeding.leaf_maps(model, eta);
    let dose_context = dose_events::styles::seeded(model, &leaves.0, &leaves.1);
    run_second_order(
        MatrixExponentialPass {
            model,
            subject,
            leaves,
            dose_context,
            probes,
        },
        choice,
    )
}

/// A `generic_ode` component proved affine in its state, on the matrix-exponential backend (issue
/// #139): the generator is evaluated from the seeded leaves, as for `matrix_exponential`.
struct GenericOdeExponentialPass<'a> {
    model: &'a ExecutableModelPlan,
    subject: &'a SubjectEvents,
    leaves: LeafMaps,
    probes: Probes<'a>,
}

impl SecondOrderPass for GenericOdeExponentialPass<'_> {
    fn width(&self) -> usize {
        let (fixed, random) = &self.leaves;
        fixed
            .values()
            .chain(random.values())
            .next()
            .map_or(0, DualNumber::dimension)
    }

    fn run<C: SecondOrderCarrier>(self) -> Result<Vec<(Prediction, C)>> {
        let (fixed, random) = self.leaves;
        crate::generic_ode_exponential::simulate_subject_forward(
            self.model,
            self.subject,
            &lower_map::<C>(fixed),
            &lower_map::<C>(random),
            self.probes,
        )
    }
}

/// The second-order pass of a `generic_ode` component on the matrix-exponential backend.
pub(crate) fn generic_ode_exponential(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    seeding: SecondOrderSeeding<'_>,
    probes: Probes<'_>,
    choice: CarrierChoice,
) -> Result<Vec<SecondOrderPrediction>> {
    run_second_order(
        GenericOdeExponentialPass {
            model,
            subject,
            leaves: seeding.leaf_maps(model, eta),
            probes,
        },
        choice,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{covariates, kernel_dispatch};
    use mantra_data::{compile_event_document, load_event_document};
    use mantra_model::{load_model_package, GenericOdeSolverPolicy};
    use mantra_types::math;

    macro_rules! case {
        ($model:literal, $events:literal) => {
            (
                $model,
                include_bytes!(concat!("../../../", $model)).as_slice(),
                include_bytes!(concat!("../../../", $events)).as_slice(),
            )
        };
    }

    /// Every closed-form family, and within a family every feature that reaches the carrier: an
    /// absorption depot, peripheral compartments up to the trigonometric three-root solve,
    /// several depots and routes, linked zero- and first-order absorption, a declared initial
    /// state, a dose resolved at execution, series-backed numeric and categorical covariates and a marker series.
    const CASES: &[(&str, &[u8], &[u8])] = &[
        case!(
            "fixtures/one_compartment_oral.model.json",
            "fixtures/one_compartment_oral.events.json"
        ),
        case!(
            "fixtures/one_compartment_iv_initial_state.model.json",
            "fixtures/one_compartment_iv_initial_state.events.json"
        ),
        case!(
            "fixtures/one_compartment_multi_route.model.json",
            "fixtures/one_compartment_multi_route.events.json"
        ),
        case!(
            "validation/state_dependent_dosing/fixtures/iv_state_dependent_dose.model.json",
            "validation/state_dependent_dosing/fixtures/iv_state_dependent_dose.events.json"
        ),
        case!(
            "validation/covariates_time_varying/fixtures/oracle_one_compartment_linear.model.json",
            "validation/covariates_time_varying/fixtures/oracle_series.events.json"
        ),
        case!(
            "validation/categorical_covariates/fixtures/truth_form.model.json",
            "validation/categorical_covariates/fixtures/population_form.events.json"
        ),
        case!(
            "validation/categorical_covariates/fixtures/truth_marker.model.json",
            "validation/categorical_covariates/fixtures/population_marker.events.json"
        ),
        case!(
            "fixtures/mammillary_two_compartment.model.json",
            "fixtures/mammillary_two_compartment.events.json"
        ),
        case!(
            "fixtures/mammillary_three_compartment.model.json",
            "fixtures/mammillary_three_compartment.events.json"
        ),
        case!(
            "fixtures/mammillary_four_compartment_extravascular.model.json",
            "fixtures/mammillary_four_compartment_extravascular.events.json"
        ),
        case!(
            "fixtures/mammillary_dual_absorption.model.json",
            "fixtures/mammillary_dual_absorption.events.json"
        ),
        case!(
            "fixtures/mammillary_multi_depot_absorption.model.json",
            "fixtures/mammillary_multi_depot_absorption.events.json"
        ),
        case!(
            "fixtures/mammillary_k0ka_linked.model.json",
            "fixtures/mammillary_k0ka.events.json"
        ),
        case!(
            "fixtures/mammillary_multi_route_absorption.model.json",
            "fixtures/mammillary_multi_route.events.json"
        ),
        case!(
            "validation/covariates_time_varying/fixtures/oracle_mammillary_linear.model.json",
            "validation/covariates_time_varying/fixtures/oracle_series.events.json"
        ),
        case!(
            "fixtures/one_compartment_michaelis_menten_multi_dose.model.json",
            "fixtures/one_compartment_michaelis_menten_multi_dose.events.json"
        ),
        case!(
            "fixtures/one_compartment_zero_order_elimination_multi_dose.model.json",
            "fixtures/one_compartment_zero_order_elimination_multi_dose.events.json"
        ),
        case!(
            "fixtures/one_compartment_transit_fixed_n.model.json",
            "fixtures/transit_multi_dose.events.json"
        ),
        case!(
            "fixtures/two_compartment_transit_savic.model.json",
            "fixtures/transit_multi_dose.events.json"
        ),
        case!(
            "fixtures/two_compartment_matrix_exponential.model.json",
            "fixtures/two_compartment_matrix_exponential.events.json"
        ),
        case!(
            "fixtures/parent_metabolite_enterohepatic.model.json",
            "fixtures/parent_metabolite_enterohepatic.events.json"
        ),
        case!(
            "fixtures/one_compartment_iv_bolus_group_only.model.json",
            "fixtures/one_compartment_iv_bolus_group_iov.events.json"
        ),
    ];

    fn bits(pass: &[SecondOrderPrediction]) -> Vec<(u64, Vec<u64>, Vec<u64>)> {
        pass.iter()
            .map(|p| {
                (
                    p.prediction.prediction.to_bits(),
                    p.gradient.iter().map(|g| g.to_bits()).collect(),
                    p.hessian.iter().flatten().map(|h| h.to_bits()).collect(),
                )
            })
            .collect()
    }

    /// The fixed-width carrier is the dynamic one's arithmetic on the stack, so a pass gives the
    /// same prediction, gradient and Hessian to the bit over either. Held here for every kernel
    /// family in every coordinate a pass is seeded in, probes included. A carrier that fused a
    /// multiply-add, reordered a sum or mirrored a Hessian triangle would differ in the last
    /// place of some entry of these passes.
    #[test]
    fn closed_form_second_order_passes_agree_across_carriers() {
        let mut families = std::collections::HashSet::new();
        let mut compared = 0usize;
        let mut too_wide = std::collections::BTreeSet::new();
        for (name, model, events) in CASES {
            let plan = load_model_package(model)
                .unwrap_or_else(|error| panic!("{name}: {error}"))
                .package
                .compile()
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let population = compile_event_document(
                &load_event_document(events)
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
                    .document,
            )
            .unwrap_or_else(|error| panic!("{name}: {error}"));
            let plan = covariates::bind_series_backed_covariates(plan, &population.declarations)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let eta: Vec<f64> = (0..plan.eta_ids.len())
                .map(|i| 0.07 * (i as f64 + 1.0) * if i % 2 == 0 { 1.0 } else { -1.0 })
                .collect();
            let group: Vec<f64> = (0..plan.group_dimension())
                .map(|i| -0.05 * (i as f64 + 1.0))
                .collect();
            let seedings: &[SecondOrderSeeding<'_>] = if group.is_empty() {
                &[SecondOrderSeeding::Eta, SecondOrderSeeding::Joint]
            } else {
                &[SecondOrderSeeding::JointWithGroup(&group)]
            };
            families.insert(std::mem::discriminant(&plan.kernel));
            assert!(
                !matches!(plan.kernel, CompiledComponent::GenericOde(_)),
                "{name}: generic_ode runs its own augmented solve whatever the carrier choice"
            );
            for subject in population.subjects.iter().take(3) {
                let bound = covariates::bind_subject_covariates(&plan, subject)
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let plan = bound.as_ref().unwrap_or(&plan);
                for &seeding in seedings {
                    let run = |choice| {
                        let mut probes = Vec::new();
                        let pass = kernel_dispatch(&plan.kernel)
                            .second_order_pass(
                                plan,
                                subject,
                                &eta,
                                seeding,
                                GenericOdeSolverPolicy::default(),
                                Some(&mut probes),
                                choice,
                            )
                            .unwrap_or_else(|error| panic!("{name}, {seeding:?}: {error}"));
                        (pass, probes)
                    };
                    let (fixed, fixed_probes) = run(CarrierChoice::ByWidth);
                    let (dynamic, dynamic_probes) = run(CarrierChoice::Dynamic);
                    let width = dynamic[0].gradient.len();
                    if width > crate::carrier::SECOND_ORDER_FIXED_MAX {
                        // Both runs were the dynamic carrier: nothing was compared.
                        too_wide.insert(*name);
                        continue;
                    }
                    assert!(
                        dynamic
                            .iter()
                            .any(|p| p.hessian.iter().flatten().any(|h| *h != 0.0)),
                        "{name}, {seeding:?}: a pass with no curvature holds no carrier to anything"
                    );
                    assert_eq!(bits(&fixed), bits(&dynamic), "{name}, {seeding:?}");
                    assert_eq!(fixed_probes, dynamic_probes, "{name}, {seeding:?}");
                    compared += dynamic.len();
                }
            }
        }
        // one_compartment_linear, mammillary_linear, Michaelis-Menten, zero-order elimination,
        // transit absorption and matrix_exponential.
        assert_eq!(families.len(), 6);
        // The joint coordinate of these three models is wider than the fixed carrier goes, so
        // both choices ran the dynamic carrier there. Their `eta` passes are compared.
        assert_eq!(
            too_wide.into_iter().collect::<Vec<_>>(),
            [
                "fixtures/mammillary_four_compartment_extravascular.model.json",
                "fixtures/parent_metabolite_enterohepatic.model.json",
                "fixtures/two_compartment_transit_savic.model.json",
            ]
        );
        assert!(compared > 500, "only {compared} predictions compared");
    }

    /// Times the `one_compartment_linear` forward loop over both carriers at each width, on seeds
    /// with a dense gradient and Hessian, and checks the two give the same bits at every width
    /// (widths the production rule leaves on the dynamic carrier included). This is the
    /// measurement `carrier::SECOND_ORDER_FIXED_MAX` is read from. With `MANTRA_WRITE_EVIDENCE`
    /// set the table is written for the validation README.
    #[test]
    #[ignore = "on demand: run with just execution-carrier-width"]
    fn on_demand_carrier_width_timing() {
        use mantra_model::{FlatSquare, SecondOrderFixed};
        const REPETITIONS: usize = 2000;
        const BATCHES: usize = 7;
        let (name, model, events) = CASES[0];
        let plan = load_model_package(model)
            .expect("model")
            .package
            .compile()
            .expect("plan");
        let population =
            compile_event_document(&load_event_document(events).expect("events").document)
                .expect("population");
        let subject = &population.subjects[0];
        fn seed(value: f64, width: usize, salt: f64) -> SecondOrderDual {
            let mut hessian = FlatSquare::zeros(width);
            for i in 0..width {
                for j in 0..width {
                    hessian[i][j] = 0.01 * math::sin((i * 7 + j * 3) as f64 * salt);
                }
            }
            SecondOrderDual {
                value,
                gradient: (0..width)
                    .map(|i| 0.1 * math::cos((i as f64 + 1.0) * salt))
                    .collect(),
                hessian,
            }
        }
        /// Seconds per pass over one batch, and the bits of the last prediction's derivatives.
        fn batch<C: SecondOrderCarrier>(
            plan: &ExecutableModelPlan,
            subject: &SubjectEvents,
            width: usize,
        ) -> (f64, Vec<u64>) {
            let start = std::time::Instant::now();
            let mut last = Vec::new();
            for _ in 0..REPETITIONS {
                let out = crate::simulate_subject_forward::<C>(
                    plan,
                    subject,
                    C::lower(seed(1.0, width, 0.3)),
                    C::lower(seed(10.0, width, 0.7)),
                    Some(C::lower(seed(0.8, width, 1.1))),
                    &InitialState::constant(Vec::new()),
                    None,
                    Vec::new(),
                    Vec::new(),
                    ActiveCovariates::default(),
                    &|_| unreachable!("the fixture reads no series-backed covariate"),
                    None,
                )
                .expect("pass");
                let (gradient, hessian) = out
                    .into_iter()
                    .next_back()
                    .expect("a prediction")
                    .1
                    .into_gradient_and_hessian();
                last = gradient
                    .iter()
                    .chain(hessian.iter().flatten())
                    .map(|value| value.to_bits())
                    .collect();
            }
            (start.elapsed().as_secs_f64() / REPETITIONS as f64, last)
        }
        fn median(mut values: Vec<f64>) -> f64 {
            values.sort_by(f64::total_cmp);
            values[values.len() / 2]
        }
        let mut rows = Vec::new();
        macro_rules! width {
            ($($n:literal),*) => {$(
                let (mut dynamic, mut fixed) = (Vec::new(), Vec::new());
                for _ in 0..BATCHES {
                    let (seconds, reference) = batch::<SecondOrderDual>(&plan, subject, $n);
                    dynamic.push(seconds);
                    let (seconds, bits) = batch::<SecondOrderFixed<$n>>(&plan, subject, $n);
                    fixed.push(seconds);
                    assert_eq!(bits, reference, "width {}", $n);
                    assert!(reference.iter().any(|bits| f64::from_bits(*bits) != 0.0));
                }
                rows.push(serde_json::json!({
                    "width": $n,
                    "dynamic_samples_s": dynamic,
                    "fixed_samples_s": fixed,
                    "dynamic_s": median(dynamic.clone()),
                    "fixed_s": median(fixed.clone()),
                    "bitwise_identical": true,
                }));
            )*};
        }
        width!(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 20, 24, 32);
        if std::env::var_os("MANTRA_WRITE_EVIDENCE").is_some() {
            let report = serde_json::json!({
                "issue": 17,
                "description": "One second-order pass of the one_compartment_linear forward loop \
                    over the dynamic carrier (SecondOrderDual) and the fixed-width carrier \
                    (SecondOrderFixed<N>) at each coordinate width N, one thread, seeds with a \
                    dense gradient and Hessian. Each sample is the mean over a batch of passes; \
                    the batches of the two carriers alternate; the reported time is the median \
                    batch.",
                "fixture": name,
                "events_per_pass": subject.events.len(),
                "passes_per_batch": REPETITIONS,
                "batches": BATCHES,
                "fixed_carrier_limit": crate::carrier::SECOND_ORDER_FIXED_MAX,
                "widths": rows,
            });
            let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../validation/execution/reports/execution_carrier_width.json");
            std::fs::write(
                &path,
                serde_json::to_string_pretty(&report).expect("json") + "\n",
            )
            .expect("write the carrier width report");
        }
    }
}

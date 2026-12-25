//! The one-compartment kernel's individual parameters evaluated from slots (issue #341).
//!
//! [`ExecutableModelPlan::differentiated_individual_values`] used to seed every population
//! parameter, covariate and random effect into two maps keyed by name, then walk each
//! individual parameter's expression, looking every leaf up by name and memoizing each
//! individual parameter in a third map. The kernel's clearance, volume and absorption rate are
//! instead lowered once per plan body onto the `generic_ode` tape (`build_generic_ode_tape`,
//! the same lowering and executor the ODE right-hand side runs on), and each evaluation seeds
//! only the tape's own leaves, in its leaf order, by index.
//!
//! The tape is built from the expressions alone, so it is kept with the body and carried
//! across a value-only update; a parameter's value is read from the plan at each evaluation.
//! Where the lowering refuses a node, or an evaluation meets a leaf it cannot seed (a datum
//! the plan is not bound to, a group effect), the tree-walk runs instead: the slot path never
//! decides a result the tree-walk would not, and gives the same bits where it runs
//! (`the_slot_path_is_the_tree_walk_to_the_bit`).

use std::collections::BTreeMap;

use mantra_types::{MantraError, Result, SemanticId};

use crate::{
    build_generic_ode_tape, checked_individual_values, execute_tape_ops_in_range, run_every_op,
    CompiledComponent, DualNumber, ExecutableModelPlan, Expression, ForwardValue, GenericOdeTape,
    IndividualValues, TapeLeaves, MAMMILLARY_VALUES_REFUSAL, MICHAELIS_MENTEN_VALUES_REFUSAL,
    ZERO_ORDER_ELIMINATION_VALUES_REFUSAL,
};

/// Where one of the tape's fixed leaves takes its value from.
#[derive(Debug)]
enum FixedSource {
    /// A declared parameter: its position in the model's parameters, and its coordinate among
    /// the plan's fixed coordinates when it has one.
    Parameter {
        parameter: usize,
        coordinate: Option<usize>,
    },
    /// Data the plan is bound to (a covariate, a mixture class, an `omega` leaf), looked up by
    /// its id at each evaluation.
    Data,
}

/// Which kernel's values a tape computes, and how its tree-walk checks them.
#[derive(Debug)]
enum TapeKernel {
    /// The one-compartment clearance, volume and absorption rate (`checked_individual_values`).
    OneCompartment { absorption: bool },
    /// A list of values each of which must be positive and finite, refused in these words
    /// (`mammillary_values_forward` and its Michaelis-Menten and zero-order siblings).
    Positive { refusal: &'static str },
}

/// The kernel's individual parameters on a tape, with where each leaf is seeded from.
#[derive(Debug)]
pub(crate) struct IndividualTape {
    tape: GenericOdeTape,
    fixed: Vec<FixedSource>,
    /// For each random leaf, its index among the plan's effects; `None` for any other random
    /// leaf, which sends the evaluation to the tree-walk.
    random: Vec<Option<usize>>,
    kernel: TapeKernel,
}

impl IndividualTape {
    /// The tape of the individual values `plan`'s value-reading kernel reads, in the order its
    /// tree-walk returns them (issue #341 for the one-compartment kernel; issue #434 for the
    /// mammillary, Michaelis-Menten and zero-order ones); `None` for any other kernel, or where
    /// the lowering refuses one of their expressions.
    pub(crate) fn build(plan: &ExecutableModelPlan) -> Option<Self> {
        let (ids, kernel) = match &plan.kernel {
            CompiledComponent::OneCompartmentLinear(kernel) => {
                let mut ids = vec![kernel.clearance.clone(), kernel.volume.clone()];
                ids.extend(kernel.absorption_rate.clone());
                let absorption = kernel.absorption_rate.is_some();
                (ids, TapeKernel::OneCompartment { absorption })
            }
            CompiledComponent::MammillaryLinear(kernel) => (
                ExecutableModelPlan::mammillary_component_ids(kernel),
                TapeKernel::Positive {
                    refusal: MAMMILLARY_VALUES_REFUSAL,
                },
            ),
            CompiledComponent::OneCompartmentMichaelisMenten(kernel) => (
                ExecutableModelPlan::michaelis_menten_component_ids(kernel),
                TapeKernel::Positive {
                    refusal: MICHAELIS_MENTEN_VALUES_REFUSAL,
                },
            ),
            CompiledComponent::OneCompartmentZeroOrderElimination(kernel) => (
                ExecutableModelPlan::zero_order_elimination_component_ids(kernel),
                TapeKernel::Positive {
                    refusal: ZERO_ORDER_ELIMINATION_VALUES_REFUSAL,
                },
            ),
            _ => return None,
        };
        let outputs: Vec<Expression> = ids
            .into_iter()
            .map(|id| Expression::Individual { id })
            .collect();
        let definitions: BTreeMap<SemanticId, &Expression> = plan
            .individual_parameter_definitions
            .iter()
            .map(|(id, expression)| (id.clone(), expression))
            .collect();
        let tape = build_generic_ode_tape(&outputs, &definitions).ok()?;
        if !tape.state_leaves.is_empty() {
            return None;
        }
        let fixed = tape
            .fixed_leaves
            .iter()
            .map(|id| {
                match plan
                    .model
                    .parameters
                    .iter()
                    .position(|parameter| parameter.id == *id)
                {
                    Some(parameter) => FixedSource::Parameter {
                        parameter,
                        coordinate: plan
                            .fixed_parameter_ids
                            .iter()
                            .position(|known| known == id),
                    },
                    None => FixedSource::Data,
                }
            })
            .collect();
        let random = tape
            .random_leaves
            .iter()
            .map(|id| plan.eta_ids.iter().position(|known| known == id))
            .collect();
        Some(Self {
            tape,
            fixed,
            random,
            kernel,
        })
    }

    /// The kernel's individual values at `eta` with every fixed leaf a constant of width
    /// `dimension` and each effect `seed(eta[k], k)`, checked as the kernel's tree-walk checks
    /// them: on `T = SecondOrderDual` with the standard basis seeds and `dimension = eta.len()`,
    /// the values `ExecutableModelPlan::second_order_mammillary_values` and its siblings return,
    /// to the bit, and on any carrier of the same arithmetic (`SecondOrderFixed`) the same
    /// entries; with width 0 and constant seeds, the values `mammillary_values` and its siblings
    /// return (issue #434). `None` where a leaf cannot be seeded here.
    pub(crate) fn eta_values<T: DualNumber>(
        &self,
        plan: &ExecutableModelPlan,
        eta: &[f64],
        dimension: usize,
        seed: impl Fn(f64, usize) -> T,
    ) -> Result<Option<Vec<T>>> {
        let mut fixed = Vec::with_capacity(self.fixed.len());
        for (source, id) in self.fixed.iter().zip(&self.tape.fixed_leaves) {
            let Some(value) = self.fixed_value(plan, source, id) else {
                return Ok(None);
            };
            fixed.push(T::constant(value, dimension));
        }
        let mut random = Vec::with_capacity(self.random.len());
        for index in &self.random {
            let Some(index) = *index else {
                return Ok(None);
            };
            random.push(seed(eta[index], index));
        }
        let ops = self.tape.ops.len();
        let mut scratch = vec![T::constant(0.0, 0); ops];
        execute_tape_ops_in_range(
            &self.tape.ops,
            &self.tape.select_branch_starts,
            0..ops,
            None,
            dimension,
            TapeLeaves::Slices {
                fixed: &fixed,
                random: &random,
                state: &[],
            },
            &mut scratch,
            &mut run_every_op,
        )?;
        let values: Vec<T> = self
            .tape
            .output_slot
            .iter()
            .map(|&slot| scratch[slot].clone())
            .collect();
        match self.kernel {
            TapeKernel::OneCompartment { absorption } => {
                let mut values = values.into_iter();
                let (Some(clearance), Some(volume)) = (values.next(), values.next()) else {
                    return Ok(None);
                };
                let checked = checked_individual_values(IndividualValues {
                    clearance,
                    volume,
                    absorption_rate: if absorption { values.next() } else { None },
                })?;
                Ok(Some(
                    [checked.clearance, checked.volume]
                        .into_iter()
                        .chain(checked.absorption_rate)
                        .collect(),
                ))
            }
            TapeKernel::Positive { refusal } => {
                if values
                    .iter()
                    .any(|value| !value.value().is_finite() || value.value() <= 0.0)
                {
                    return Err(MantraError::Numerical(refusal.into()));
                }
                Ok(Some(values))
            }
        }
    }

    /// The tape's identity: two plans of one identity read one recording.
    pub(crate) fn identity(&self) -> crate::TapeIdentity {
        self.tape.identity()
    }

    /// The fixed leaves' count.
    pub(crate) fn fixed_count(&self) -> usize {
        self.fixed.len()
    }

    /// The effect each random leaf is; `None` where one is no effect of the plan's.
    pub(crate) fn effects(&self) -> Option<Vec<usize>> {
        self.random.iter().copied().collect()
    }

    /// The fixed leaves' values as [`Self::eta_values`] seeds them; `None` where one cannot be.
    pub(crate) fn fixed_values(&self, plan: &ExecutableModelPlan) -> Option<Vec<f64>> {
        self.fixed
            .iter()
            .zip(&self.tape.fixed_leaves)
            .map(|(source, id)| self.fixed_value(plan, source, id))
            .collect()
    }

    /// The program of the values from the fixed and the random leaves' values, on the path they
    /// take, and the values there. The kernel's check of them is its caller's.
    pub(crate) fn record(
        &self,
        fixed: &[f64],
        random: &[f64],
    ) -> std::result::Result<
        (crate::lanes::recorded::ScalarProgram, Vec<f64>),
        crate::lanes::recorded::RecordingRefusal,
    > {
        crate::record_tape(&self.tape, 1, 0, fixed, random, &[])
    }

    /// A fixed leaf's value under `plan`, as `extend_fixed_with_covariates` lays the tree-walk's
    /// map out: the bound data over the parameters' constants.
    fn fixed_value(
        &self,
        plan: &ExecutableModelPlan,
        source: &FixedSource,
        id: &SemanticId,
    ) -> Option<f64> {
        let datum = plan
            .omega_leaf_values
            .get(id)
            .or_else(|| plan.binding.resolved_mixture_class.get(id))
            .or_else(|| plan.binding.resolved_covariates.get(id));
        match (datum, source) {
            (Some(value), _) => Some(*value),
            (None, FixedSource::Parameter { parameter, .. }) => {
                Some(plan.model.parameters[*parameter].value)
            }
            (None, FixedSource::Data) => None,
        }
    }

    /// The kernel's individual values with their gradient in the joint `[fixed_log; eta]`
    /// coordinate, seeded as `seed_fixed_and_random` seeds them; `None` where a leaf cannot be
    /// seeded here.
    pub(crate) fn evaluate(
        &self,
        plan: &ExecutableModelPlan,
        eta: &[f64],
    ) -> Result<Option<IndividualValues<ForwardValue>>> {
        self.evaluate_seeded(plan, eta, true)
    }

    /// The kernel's individual values alone, seeded as `seed_value` seeds them (constants of no
    /// derivative coordinate; issue #425); `None` where a leaf cannot be seeded here, or where
    /// the plan's value pass carries decision seeds.
    pub(crate) fn evaluate_values(
        &self,
        plan: &ExecutableModelPlan,
        eta: &[f64],
    ) -> Result<Option<IndividualValues<ForwardValue>>> {
        if plan.decision_seeds.is_some() {
            return Ok(None);
        }
        self.evaluate_seeded(plan, eta, false)
    }

    fn evaluate_seeded(
        &self,
        plan: &ExecutableModelPlan,
        eta: &[f64],
        differentiated: bool,
    ) -> Result<Option<IndividualValues<ForwardValue>>> {
        // The one-compartment kernel's values alone; another kernel's are a list.
        let TapeKernel::OneCompartment { absorption } = self.kernel else {
            return Ok(None);
        };
        let p = plan.fixed_parameter_ids.len();
        let dimension = if differentiated {
            p + plan.eta_ids.len()
        } else {
            0
        };
        let mut fixed = Vec::with_capacity(self.fixed.len());
        for (source, id) in self.fixed.iter().zip(&self.tape.fixed_leaves) {
            // As `extend_fixed_with_covariates` lays the tree-walk's map out: the bound data
            // after the parameters, each source over the one before it.
            let datum = plan
                .omega_leaf_values
                .get(id)
                .or_else(|| plan.binding.resolved_mixture_class.get(id))
                .or_else(|| plan.binding.resolved_covariates.get(id));
            let value = match (datum, source) {
                (Some(value), _) => ForwardValue::constant(*value, dimension),
                (
                    None,
                    FixedSource::Parameter {
                        parameter,
                        coordinate,
                    },
                ) => {
                    let parameter = &plan.model.parameters[*parameter];
                    let mut derivatives = vec![0.0; dimension];
                    if let Some(index) = coordinate.filter(|_| differentiated) {
                        let (d1, _, _, _) =
                            parameter.domain.coordinate_derivatives(parameter.value);
                        derivatives[index] = d1;
                    }
                    ForwardValue {
                        value: parameter.value,
                        derivatives,
                    }
                }
                (None, FixedSource::Data) => return Ok(None),
            };
            fixed.push(value);
        }
        let mut random = Vec::with_capacity(self.random.len());
        for index in &self.random {
            let Some(index) = *index else {
                return Ok(None);
            };
            let mut derivatives = vec![0.0; dimension];
            if differentiated {
                derivatives[p + index] = 1.0;
            }
            random.push(ForwardValue {
                value: eta[index],
                derivatives,
            });
        }
        let ops = self.tape.ops.len();
        // Placeholders that hold nothing: every op that runs replaces its slot with its value,
        // and an output is always such a slot.
        let mut scratch = vec![ForwardValue::constant(0.0, 0); ops];
        execute_tape_ops_in_range(
            &self.tape.ops,
            &self.tape.select_branch_starts,
            0..ops,
            None,
            dimension,
            TapeLeaves::Slices {
                fixed: &fixed,
                random: &random,
                state: &[],
            },
            &mut scratch,
            &mut run_every_op,
        )?;
        let output = |i: usize| scratch[self.tape.output_slot[i]].clone();
        Ok(Some(IndividualValues {
            clearance: output(0),
            volume: output(1),
            absorption_rate: absorption.then(|| output(2)),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::load_model_package;

    fn packages() -> Vec<std::path::PathBuf> {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let layers = std::fs::read_dir(root.join("validation"))
            .unwrap()
            .map(|entry| entry.unwrap().path().join("fixtures"));
        let mut paths: Vec<_> = std::iter::once(root.join("fixtures"))
            .chain(layers)
            .flat_map(|dir| std::fs::read_dir(dir).into_iter().flatten())
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.to_string_lossy().ends_with(".model.json"))
            .collect();
        paths.sort();
        paths
    }

    fn bits(values: &IndividualValues<ForwardValue>) -> Vec<u64> {
        std::iter::once(&values.clearance)
            .chain(std::iter::once(&values.volume))
            .chain(values.absorption_rate.as_ref())
            .flat_map(|value| std::iter::once(value.value).chain(value.derivatives.iter().copied()))
            .map(f64::to_bits)
            .collect()
    }

    /// On every one-compartment package of the repository, its covariates bound to a value, at
    /// several effect vectors and population points: the slot path's values and gradients, and
    /// its values alone on the value path, are the tree-walk's to the bit, and an error is the tree-walk's error. Fails under a leaf
    /// seeded with another derivative, a datum taken in another precedence than the tree-walk's
    /// map, or a tape operation that rounds differently from the tree-walk's.
    #[test]
    fn the_slot_path_is_the_tree_walk_to_the_bit() {
        let (mut compared, mut on_tape, mut values_on_tape) = (0, 0, 0);
        for path in packages() {
            let Ok(loaded) = load_model_package(&std::fs::read(&path).unwrap()) else {
                continue;
            };
            let Ok(plan) = loaded.package.compile() else {
                continue;
            };
            if !matches!(plan.kernel, CompiledComponent::OneCompartmentLinear(_)) {
                continue;
            }
            let covariates: BTreeMap<SemanticId, f64> = plan
                .covariate_ids()
                .into_iter()
                .enumerate()
                .map(|(i, id)| (id, 0.7 + 0.45 * i as f64))
                .collect();
            let plan = if covariates.is_empty() {
                plan
            } else {
                match plan.with_covariates(&covariates) {
                    Ok(bound) => bound,
                    Err(_) => continue,
                }
            };
            let fixed0 = plan.free_fixed_coordinates();
            let residual = plan.free_residual_log_coordinates();
            for (k, step) in [0.0, 0.2, -0.35].into_iter().enumerate() {
                let fixed: Vec<f64> = fixed0
                    .iter()
                    .enumerate()
                    .map(|(i, v)| v + step * mantra_types::math::sin(1.1 * i as f64 + k as f64))
                    .collect();
                let Ok(moved) = plan.with_free_population_values(&fixed, &residual, None) else {
                    continue;
                };
                for scale in [0.0, 0.4, -1.3] {
                    let eta: Vec<f64> = (0..moved.eta_ids.len())
                        .map(|j| scale * mantra_types::math::cos(0.8 * j as f64 + 0.1))
                        .collect();
                    let walked = moved.differentiated_individual_values_by_tree_walk(&eta);
                    let slotted = moved.differentiated_individual_values(&eta);
                    on_tape += usize::from(moved.individual_tape().is_some_and(|tape| {
                        tape.evaluate(&moved, &eta).is_ok_and(|v| v.is_some())
                    }));
                    // The value path, against its own tree-walk.
                    let walked_values = moved.individual_values_by_tree_walk(&eta);
                    let slotted_values = moved.individual_values(&eta);
                    values_on_tape += usize::from(moved.individual_tape().is_some_and(|tape| {
                        tape.evaluate_values(&moved, &eta)
                            .is_ok_and(|v| v.is_some())
                    }));
                    match (&walked_values, &slotted_values) {
                        (Ok(a), Ok(b)) => {
                            assert_eq!(bits(a), bits(b), "{}: values at {eta:?}", path.display())
                        }
                        (Err(a), Err(b)) => {
                            assert_eq!(a.to_string(), b.to_string(), "{}", path.display())
                        }
                        _ => panic!(
                            "{}: value tree-walk {:?}, slots {:?}",
                            path.display(),
                            walked_values.as_ref().err(),
                            slotted_values.as_ref().err()
                        ),
                    }
                    match (&walked, &slotted) {
                        (Ok(a), Ok(b)) => {
                            assert_eq!(bits(a), bits(b), "{}: eta {eta:?}", path.display())
                        }
                        (Err(a), Err(b)) => {
                            assert_eq!(a.to_string(), b.to_string(), "{}", path.display())
                        }
                        _ => panic!(
                            "{}: tree-walk {:?}, slots {:?}",
                            path.display(),
                            walked.as_ref().err(),
                            slotted.as_ref().err()
                        ),
                    }
                    compared += 1;
                }
            }
        }
        eprintln!(
            "{compared} points compared, {on_tape} on the tape, {values_on_tape} values on it"
        );
        assert!(compared > 300 && on_tape > 250, "{compared} {on_tape}");
        assert!(values_on_tape > 250, "{values_on_tape}");
    }

    fn second_order_bits(values: &[crate::SecondOrderDual]) -> Vec<u64> {
        values
            .iter()
            .flat_map(|value| {
                let q = value.gradient.len();
                std::iter::once(value.value)
                    .chain(value.gradient.iter().copied())
                    .chain((0..q).flat_map(move |i| (0..q).map(move |j| value.hessian[i][j])))
            })
            .map(f64::to_bits)
            .collect()
    }

    /// The tree-walk's second-order values in `eta` of the plan's value-reading kernel.
    fn walked_eta_second_order(
        plan: &ExecutableModelPlan,
        eta: &[f64],
    ) -> Result<Vec<crate::SecondOrderDual>> {
        match &plan.kernel {
            CompiledComponent::OneCompartmentLinear(_) => {
                let values = plan.second_order_individual_values(eta)?;
                Ok([values.clearance, values.volume]
                    .into_iter()
                    .chain(values.absorption_rate)
                    .collect())
            }
            CompiledComponent::MammillaryLinear(_) => plan.second_order_mammillary_values(eta),
            CompiledComponent::OneCompartmentMichaelisMenten(_) => {
                plan.second_order_michaelis_menten_values(eta)
            }
            CompiledComponent::OneCompartmentZeroOrderElimination(_) => {
                plan.second_order_zero_order_elimination_values(eta)
            }
            _ => unreachable!("only value-reading kernels are compared"),
        }
    }

    /// The tree-walk's values alone of the plan's value-reading kernel.
    fn walked_values(plan: &ExecutableModelPlan, eta: &[f64]) -> Result<Vec<ForwardValue>> {
        match &plan.kernel {
            CompiledComponent::OneCompartmentLinear(_) => {
                let values = plan.individual_values_by_tree_walk(eta)?;
                Ok([values.clearance, values.volume]
                    .into_iter()
                    .chain(values.absorption_rate)
                    .collect())
            }
            CompiledComponent::MammillaryLinear(_) => plan.mammillary_values(eta),
            CompiledComponent::OneCompartmentMichaelisMenten(_) => {
                plan.michaelis_menten_values(eta)
            }
            CompiledComponent::OneCompartmentZeroOrderElimination(_) => {
                plan.zero_order_elimination_values(eta)
            }
            _ => unreachable!("only value-reading kernels are compared"),
        }
    }

    fn value_bits(values: &[ForwardValue]) -> Vec<u64> {
        values
            .iter()
            .flat_map(|value| std::iter::once(value.value).chain(value.derivatives.iter().copied()))
            .map(f64::to_bits)
            .collect()
    }

    /// The value path from slots against the tree-walk: the same bits on `ForwardValue` and on
    /// `FirstOrderFixed<0>`, or the same error; `true` where it ran on slots.
    fn value_path_is_the_walk(plan: &ExecutableModelPlan, eta: &[f64], path: &str) -> bool {
        let walked = walked_values(plan, eta);
        let dynamic = plan.value_kernel_values::<ForwardValue>(eta);
        let fixed = plan.value_kernel_values::<crate::FirstOrderFixed<0>>(eta);
        match (&walked, &dynamic, &fixed) {
            (_, Ok(None), Ok(None)) => false,
            (Ok(a), Ok(Some(b)), Ok(Some(c))) => {
                assert_eq!(value_bits(a), value_bits(b), "{path}: values at {eta:?}");
                let c: Vec<u64> = c.iter().map(|v| v.value().to_bits()).collect();
                assert_eq!(value_bits(a), c, "{path}: fixed values at {eta:?}");
                true
            }
            (Err(a), Err(b), Err(c)) => {
                assert_eq!(a.to_string(), b.to_string(), "{path}");
                assert_eq!(a.to_string(), c.to_string(), "{path}");
                true
            }
            _ => panic!(
                "{path}: value tree-walk {:?}, slots {:?}",
                walked.as_ref().err(),
                dynamic.as_ref().err()
            ),
        }
    }

    /// The slot path's values on the fixed carrier of width `N`, raised to the dynamic one.
    fn on_fixed<const N: usize>(
        plan: &ExecutableModelPlan,
        eta: &[f64],
    ) -> Option<Vec<crate::SecondOrderDual>> {
        let values = plan
            .eta_second_order_kernel_values(eta, |v, i| {
                crate::SecondOrderFixed::<N>::from_dynamic(&eta_seed(v, i, N))
            })
            .ok()??;
        Some(
            values
                .iter()
                .map(crate::SecondOrderFixed::to_dynamic)
                .collect(),
        )
    }

    fn eta_seed(value: f64, index: usize, q: usize) -> crate::SecondOrderDual {
        let mut seed = crate::SecondOrderDual::constant(value, q);
        seed.gradient[index] = 1.0;
        seed
    }

    /// On every package of the repository whose kernel reads individual values (one
    /// compartment, mammillary, Michaelis-Menten, zero-order elimination), its covariates bound,
    /// at several effect vectors and population points (issue #434): the slot path's values
    /// seeded to second order in the effects are the tree-walk's to the bit on the dynamic
    /// carrier and hold the same entries on the fixed one, and an error is the tree-walk's.
    /// Fails under a component taken in another order than the tree-walk's, a refusal in other
    /// words, a seed or datum another than the tree-walk's, or a carrier operation that rounds
    /// differently.
    #[test]
    fn the_eta_second_order_slot_path_is_the_tree_walk_to_the_bit() {
        let (mut compared, mut on_tape, mut kernels) = (0, 0, BTreeMap::new());
        let (mut fixed_compared, mut values_compared) = (0, 0);
        for path in packages() {
            let Ok(loaded) = load_model_package(&std::fs::read(&path).unwrap()) else {
                continue;
            };
            let Ok(plan) = loaded.package.compile() else {
                continue;
            };
            let kind = match plan.kernel {
                CompiledComponent::OneCompartmentLinear(_) => "one_compartment",
                CompiledComponent::MammillaryLinear(_) => "mammillary",
                CompiledComponent::OneCompartmentMichaelisMenten(_) => "michaelis_menten",
                CompiledComponent::OneCompartmentZeroOrderElimination(_) => "zero_order",
                _ => continue,
            };
            // The eta pass's plans: one subject level, no occasion, period or group effect.
            if plan.occasion_block.is_some()
                || plan.period_block.is_some()
                || !plan.group_chain.is_empty()
                || plan.eta_ids.is_empty()
            {
                continue;
            }
            let covariates: BTreeMap<SemanticId, f64> = plan
                .covariate_ids()
                .into_iter()
                .enumerate()
                .map(|(i, id)| (id, 0.7 + 0.45 * i as f64))
                .collect();
            let plan = if covariates.is_empty() {
                plan
            } else {
                match plan.with_covariates(&covariates) {
                    Ok(bound) => bound,
                    Err(_) => continue,
                }
            };
            let fixed0 = plan.free_fixed_coordinates();
            let residual = plan.free_residual_log_coordinates();
            for (k, step) in [0.0, 0.2, -0.35].into_iter().enumerate() {
                let fixed: Vec<f64> = fixed0
                    .iter()
                    .enumerate()
                    .map(|(i, v)| v + step * mantra_types::math::sin(1.1 * i as f64 + k as f64))
                    .collect();
                let Ok(moved) = plan.with_free_population_values(&fixed, &residual, None) else {
                    continue;
                };
                let q = moved.eta_ids.len();
                for scale in [0.0, 0.4, -1.3] {
                    let eta: Vec<f64> = (0..q)
                        .map(|j| scale * mantra_types::math::cos(0.8 * j as f64 + 0.1))
                        .collect();
                    values_compared += usize::from(value_path_is_the_walk(
                        &moved,
                        &eta,
                        &path.display().to_string(),
                    ));
                    let walked = walked_eta_second_order(&moved, &eta);
                    let slotted =
                        moved.eta_second_order_kernel_values(&eta, |v, i| eta_seed(v, i, q));
                    match (&walked, &slotted) {
                        (_, Ok(None)) => {}
                        (Ok(a), Ok(Some(b))) => {
                            assert_eq!(
                                second_order_bits(a),
                                second_order_bits(b),
                                "{}: eta {eta:?}",
                                path.display()
                            );
                            let raised = match q {
                                1 => on_fixed::<1>(&moved, &eta),
                                2 => on_fixed::<2>(&moved, &eta),
                                3 => on_fixed::<3>(&moved, &eta),
                                4 => on_fixed::<4>(&moved, &eta),
                                _ => None,
                            };
                            if let Some(raised) = raised {
                                assert_eq!(
                                    second_order_bits(a),
                                    second_order_bits(&raised),
                                    "{}: fixed carrier at eta {eta:?}",
                                    path.display()
                                );
                                fixed_compared += 1;
                            }
                            on_tape += 1;
                            *kernels.entry(kind).or_insert(0) += 1;
                        }
                        (Err(a), Err(b)) => {
                            assert_eq!(a.to_string(), b.to_string(), "{}", path.display());
                            on_tape += 1;
                        }
                        _ => panic!(
                            "{}: tree-walk {:?}, slots {:?}",
                            path.display(),
                            walked.as_ref().err(),
                            slotted.as_ref().err()
                        ),
                    }
                    compared += 1;
                }
            }
        }
        eprintln!(
            "{compared} points compared, {on_tape} on the tape ({fixed_compared} on the fixed \
             carrier), by kernel {kernels:?}"
        );
        assert!(compared > 300 && on_tape > 250, "{compared} {on_tape}");
        assert!(fixed_compared > 250, "{fixed_compared}");
        assert!(values_compared > 250, "{values_compared}");
        for kind in [
            "one_compartment",
            "mammillary",
            "michaelis_menten",
            "zero_order",
        ] {
            assert!(
                kernels.get(kind).is_some_and(|n| *n > 0),
                "{kind}: {kernels:?}"
            );
        }
    }
}

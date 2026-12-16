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

use mantra_types::{Result, SemanticId};

use crate::{
    build_generic_ode_tape, execute_tape_ops_in_range, run_every_op, CompiledComponent, DualNumber,
    ExecutableModelPlan, Expression, ForwardValue, GenericOdeTape, IndividualValues, TapeLeaves,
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

/// The kernel's individual parameters on a tape, with where each leaf is seeded from.
#[derive(Debug)]
pub(crate) struct IndividualTape {
    tape: GenericOdeTape,
    fixed: Vec<FixedSource>,
    /// For each random leaf, its index among the plan's effects; `None` for any other random
    /// leaf, which sends the evaluation to the tree-walk.
    random: Vec<Option<usize>>,
    absorption: bool,
}

impl IndividualTape {
    /// The tape of `plan`'s one-compartment clearance, volume and absorption rate; `None` for
    /// any other kernel, or where the lowering refuses one of their expressions.
    pub(crate) fn build(plan: &ExecutableModelPlan) -> Option<Self> {
        let CompiledComponent::OneCompartmentLinear(kernel) = &plan.kernel else {
            return None;
        };
        let mut outputs = vec![
            Expression::Individual {
                id: kernel.clearance.clone(),
            },
            Expression::Individual {
                id: kernel.volume.clone(),
            },
        ];
        if let Some(rate) = &kernel.absorption_rate {
            outputs.push(Expression::Individual { id: rate.clone() });
        }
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
            absorption: kernel.absorption_rate.is_some(),
        })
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
            absorption_rate: self.absorption.then(|| output(2)),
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
}

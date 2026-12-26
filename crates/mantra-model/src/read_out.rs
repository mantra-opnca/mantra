//! A declared output's prediction from the state, as a recorded program (issue #480).
//!
//! [`ExecutableModelPlan::evaluate_output_with_state`] walks the output's expression over maps
//! keyed by name. A back end that scores a record where it solved it needs the same number from
//! slots: the expression is lowered onto the `generic_ode` tape (the lowering the right-hand side
//! has), and the tape's value walk is recorded. The bits are the tree-walk's
//! (`a_recorded_output_is_the_tree_walk_to_the_bit`), or there is no program.

use std::collections::BTreeMap;

use mantra_types::{MantraError, Result, SemanticId};

use crate::lanes::recorded::{RecordingRefusal, ScalarProgram};
use crate::{
    build_generic_ode_tape, CompiledComponent, ExecutableModelPlan, Expression, GenericOdeTape,
    TapeIdentity,
};

/// One declared output on a tape of its own.
#[derive(Debug, Clone)]
pub struct ReadOutTape {
    tape: GenericOdeTape,
}

impl ExecutableModelPlan {
    /// Output port `output` (an index into `self.outputs`) on a tape. Refused where the lowering
    /// refuses its expression, and where the state it reads holds algebraic variables, which are
    /// solved at each read.
    pub fn read_out_tape(&self, output: usize) -> Result<ReadOutTape> {
        let port = self.outputs.get(output).ok_or_else(|| {
            MantraError::Validation(format!("the plan has no output port {output}"))
        })?;
        if let CompiledComponent::GenericOde(kernel) = &self.kernel {
            if kernel.algebraic.is_some() {
                return Err(MantraError::Unsupported(
                    "an output of a model with algebraic variables has no tape".into(),
                ));
            }
        }
        let definitions: BTreeMap<SemanticId, &Expression> = self
            .individual_parameter_definitions
            .iter()
            .map(|(id, expression)| (id.clone(), expression))
            .collect();
        let tape = build_generic_ode_tape(std::slice::from_ref(&port.expression), &definitions)?;
        Ok(ReadOutTape { tape })
    }
}

impl ReadOutTape {
    /// Two outputs of one identity read one recording.
    pub fn identity(&self) -> TapeIdentity {
        self.tape.identity()
    }

    /// The fixed and covariate leaves, the random effects and the states it reads, in the order
    /// [`Self::record`] takes their values.
    pub fn leaf_ids(&self) -> (&[SemanticId], &[SemanticId], &[SemanticId]) {
        (
            &self.tape.fixed_leaves,
            &self.tape.random_leaves,
            &self.tape.state_leaves,
        )
    }

    /// The program of the prediction from the leaves' values, on the path they take and guarded
    /// there, and the prediction. An evaluation the tree-walk reports an error for has none.
    pub fn record(
        &self,
        fixed: &[f64],
        random: &[f64],
        state: &[f64],
    ) -> std::result::Result<(ScalarProgram, Vec<f64>), RecordingRefusal> {
        crate::record_tape(&self.tape, 1, 0, fixed, random, state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lanes::recorded::ScalarScratch;
    use crate::{load_model_package, DualNumber, ForwardValue};
    use std::path::Path;

    /// Every output of every example package, at states and effects of several sizes: the program
    /// gives the tree-walk's bits or does not hold, and it never holds where the walk fails.
    #[test]
    fn a_recorded_output_is_the_tree_walk_to_the_bit() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/models");
        let (mut outputs, mut held) = (0, 0);
        for entry in std::fs::read_dir(root).unwrap() {
            let Ok(bytes) = std::fs::read(entry.unwrap().path().join("model.json")) else {
                continue;
            };
            let Some(plan) = load_model_package(&bytes)
                .ok()
                .and_then(|loaded| loaded.package.compile().ok())
            else {
                continue;
            };
            for output in 0..plan.outputs.len() {
                let Ok(tape) = plan.read_out_tape(output) else {
                    continue;
                };
                outputs += 1;
                let (fixed, random, state) = tape.leaf_ids();
                let mut program = None;
                for point in 0..12_u32 {
                    let number = |at: usize, spread: f64| {
                        spread * (f64::from((point * 7 + at as u32 * 5 + 3) % 13) / 6.0 - 1.0)
                    };
                    let fixed_at: Vec<f64> = fixed
                        .iter()
                        .enumerate()
                        .map(|(at, id)| {
                            let of = plan.model.parameters.iter().find(|p| p.id == *id);
                            of.map_or(1.0 + number(at, 0.5), |parameter| parameter.value)
                        })
                        .collect();
                    let random_at: Vec<f64> = (0..random.len()).map(|at| number(at, 0.4)).collect();
                    // The last points hold empty and negative amounts, where a logarithm or a
                    // power of one leaves the recorded path.
                    let state_at: Vec<f64> = (0..state.len())
                        .map(|at| {
                            if point < 9 {
                                20.0 + number(at, 19.0)
                            } else {
                                number(at, 5.0)
                            }
                        })
                        .collect();
                    let map = |ids: &[SemanticId], values: &[f64]| {
                        ids.iter()
                            .cloned()
                            .zip(values.iter().map(|&value| ForwardValue::constant(value, 0)))
                            .collect::<BTreeMap<_, _>>()
                    };
                    let walked = plan
                        .evaluate_output_with_state(
                            output,
                            &map(fixed, &fixed_at),
                            &map(random, &random_at),
                            &map(state, &state_at),
                        )
                        .map(|value| value.value.to_bits());
                    if program.is_none() {
                        program = tape.record(&fixed_at, &random_at, &state_at).ok();
                    }
                    let Some((program, _)) = &program else {
                        continue;
                    };
                    let inputs = [fixed_at, random_at, state_at].concat();
                    let mut found = [0.0];
                    if program.evaluate(&inputs, &mut found, &mut ScalarScratch::default()) {
                        held += 1;
                        assert_eq!(walked.ok(), Some(found[0].to_bits()), "output {output}");
                    }
                }
            }
        }
        assert!(
            outputs > 10 && held > 8 * outputs,
            "{held} of {outputs} outputs"
        );
    }
}

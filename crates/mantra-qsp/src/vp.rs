//! A virtual patient (issue #329, slice 4; `docs/qsp-vpop.md`): a point over declared mechanistic
//! axes, simulated under every experiment of a protocol. A VP is the model package's own
//! population parameters with the axes' values in place, applied to the plan as its fixed
//! coordinates (`ExecutableModelPlan::with_free_fixed_coordinates`, which writes every place a
//! value reaches, or recompiles the plan where it cannot, so no copy of a value is left behind). It
//! needs no grammar and no random effect: a VP is never a draw of a Gaussian random effect.

use crate::compile::{compile, Compiled};
use crate::equilibrium::EquilibriumCertificate;
use crate::protocol::QspProtocol;
use crate::trajectories::{
    output_measurements, output_subjects, output_values, OutputSubjects, OutputValue, Trajectories,
};
use crate::QspMeasurements;
use mantra_model::{GenericOdeSolverPolicy, ModelPackage, ParameterDomain};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// One protocol output a VP was simulated at: an endpoint of an experiment at its declared times.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VpOutput {
    pub experiment: String,
    pub endpoint: String,
    pub times: Vec<f64>,
    pub values: Vec<f64>,
}

impl VpOutput {
    /// The value at `time`, which must be one of the declared output times.
    pub fn at(&self, time: f64) -> Option<f64> {
        self.times
            .iter()
            .position(|t| t.to_bits() == time.to_bits())
            .map(|k| self.values[k])
    }
}

/// What simulating one VP gave.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum VpSimulation {
    /// Every experiment simulated, every declared output finite and every equilibrated start
    /// certified.
    Simulated { outputs: Vec<VpOutput> },
    /// An experiment could not be simulated (the solver, a root search, the plan).
    SolverFailed { experiment: String, reason: String },
    /// An experiment simulated, and one of its declared outputs is not a finite number.
    OutputFailed {
        experiment: String,
        endpoint: String,
        time: f64,
    },
    /// An equilibrated experiment's start did not pass its residual test.
    EquilibriumFailed { experiment: String, reason: String },
}

/// The protocol compiled once, and the axes' place among the plan's fixed coordinates.
pub struct VpEvaluator {
    compiled: Compiled,
    protocol: QspProtocol,
    outputs: QspMeasurements,
    subjects: OutputSubjects,
    base: Vec<f64>,
    slots: Vec<(usize, ParameterDomain)>,
    solver: GenericOdeSolverPolicy,
}

impl VpEvaluator {
    /// The evaluator of `axes` (population parameter ids) over `protocol`'s declared outputs. An
    /// axis must be a structural parameter the plan estimates as a fixed coordinate.
    pub fn new(
        package: &ModelPackage,
        protocol: &QspProtocol,
        axes: &[String],
        solver: GenericOdeSolverPolicy,
    ) -> Result<Self> {
        let outputs = output_measurements(protocol, None)?;
        let compiled = compile(package, protocol, Some(&outputs), None)?;
        let ids = &compiled.plan.fixed_parameter_ids;
        let mut slots = Vec::with_capacity(axes.len());
        for axis in axes {
            let Some(index) = ids.iter().position(|id| id.0 == *axis) else {
                return Err(MantraError::Validation(format!(
                    "axis `{axis}` is not a population parameter of the model's fixed \
                     coordinates (a residual parameter or an unknown id is refused)"
                )));
            };
            let parameter = compiled
                .plan
                .model
                .parameters
                .iter()
                .find(|p| p.id.0 == *axis)
                .expect("a fixed coordinate is a parameter");
            slots.push((index, parameter.domain));
        }
        let base = compiled.plan.fixed_coordinates();
        Ok(Self {
            subjects: output_subjects(&compiled),
            compiled,
            protocol: protocol.clone(),
            outputs,
            base,
            slots,
            solver,
        })
    }

    /// The package's value of each axis.
    pub fn package_values(&self) -> Vec<f64> {
        self.slots
            .iter()
            .map(|(index, domain)| {
                domain
                    .from_coordinate(self.base[*index])
                    .expect("the package's own coordinate")
            })
            .collect()
    }

    /// The declared unit of each axis's parameter, if any.
    pub fn units(&self) -> Vec<Option<String>> {
        self.slots
            .iter()
            .map(|(index, _)| {
                let id = &self.compiled.plan.fixed_parameter_ids[*index];
                self.compiled
                    .plan
                    .model
                    .parameters
                    .iter()
                    .find(|p| p.id == *id)
                    .map(|p| p.unit.symbol.clone())
            })
            .collect()
    }

    pub fn model_semantic_hash(&self) -> &str {
        &self.compiled.report.digests.model_semantic_hash
    }

    pub fn protocol_digest(&self) -> &str {
        &self.compiled.report.digests.protocol
    }

    /// Every declared output of the protocol, as `(experiment, endpoint, time)`.
    pub fn declared_outputs(&self) -> Vec<(String, String, f64)> {
        self.protocol
            .experiments
            .iter()
            .flat_map(|e| {
                e.outputs.iter().flat_map(move |o| {
                    o.times
                        .iter()
                        .map(move |t| (e.id.clone(), o.endpoint.clone(), *t))
                })
            })
            .collect()
    }

    /// The plan with the axes at `values` (natural units), or why it cannot be built.
    fn plan_at(&self, values: &[f64]) -> Result<mantra_model::ExecutableModelPlan> {
        let mut coordinates = self.base.clone();
        for ((index, domain), value) in self.slots.iter().zip(values) {
            coordinates[*index] = domain.to_coordinate(*value)?;
        }
        self.compiled.plan.with_free_fixed_coordinates(&coordinates)
    }

    /// Simulates the protocol's declared outputs with the axes at `values`, experiments on the
    /// enclosing pool. A failure is the VP's outcome, never an error of the caller.
    pub fn simulate(&self, values: &[f64]) -> VpSimulation {
        self.simulate_plan(self.plan_at(values))
    }

    /// [`Self::simulate`] at each of `points`, every experiment of every point one item of a
    /// batch at the installed back end (`mantra_engine::ode_batch`), and `finish` of each point's
    /// place and outcome on the enclosing pool. An error is the back end's refusal of the model; a
    /// point's failure is its outcome.
    pub fn simulate_batch<R: Send>(
        &self,
        points: &[Vec<f64>],
        finish: impl Fn(usize, VpSimulation) -> R + Sync + Send,
    ) -> Result<Vec<R>> {
        use mantra_exec::Axis;
        let subjects = &self.compiled.population.subjects;
        let plans = mantra_exec::map(Axis::Candidate, points, |point| {
            self.plan_at(point).map(|plan| {
                let bound: Vec<_> = subjects
                    .iter()
                    .map(|s| mantra_engine::covariates::bind_subject_covariates(&plan, s))
                    .collect();
                (plan, bound)
            })
        });
        let mut items = Vec::new();
        for (plan, bound) in plans.iter().flatten() {
            for (bound, subject) in bound.iter().zip(subjects) {
                if let Ok(bound) = bound {
                    items.push((bound.as_ref().unwrap_or(plan), subject));
                }
            }
        }
        let indices: Vec<usize> = (0..items.len()).collect();
        let predictions = mantra_engine::ode_batch::batched(
            Axis::Subject,
            &self.solver,
            &items,
            &indices,
            |at| {
                mantra_engine::simulate_subject(items[at].0, items[at].1, &[], self.solver)
                    .map(output_values)
            },
        )?;
        drop(items);
        let mut predictions = predictions.into_iter();
        // Each point with its bound subjects' predictions, taken by the one task that reads it.
        let simulated: Vec<_> = plans
            .into_iter()
            .map(|plan| {
                let bound = plan.iter().flat_map(|(_, bound)| bound);
                let bound = bound.filter(|bound| bound.is_ok()).count();
                let of_point: Vec<_> = predictions.by_ref().take(bound).collect();
                std::sync::Mutex::new(Some((plan, of_point)))
            })
            .collect();
        Ok(mantra_exec::map_indexed(
            Axis::Candidate,
            simulated.len(),
            |at| {
                let point = simulated[at].lock().expect("one reader").take();
                let (plan, of_point) = point.expect("one reader");
                let outcome = match plan {
                    Ok((plan, bound)) => {
                        let mut of_point = of_point.into_iter();
                        let of_subjects = bound
                            .into_iter()
                            .map(|bound| {
                                bound.and_then(|_| of_point.next().expect("one per bound subject"))
                            })
                            .collect();
                        self.outcome(plan, Some(of_subjects))
                    }
                    Err(error) => self.simulate_plan(Err(error)),
                };
                finish(at, outcome)
            },
        ))
    }

    /// How many items [`Self::simulate_batch`] makes of a point.
    pub fn experiments_simulated(&self) -> usize {
        self.compiled.population.subjects.len()
    }

    /// The plan's every fixed chart coordinate, in its order, and their labels.
    pub fn coordinates(&self) -> (&[f64], Vec<String>) {
        (&self.base, self.compiled.plan.fixed_coordinate_labels())
    }

    pub fn plan(&self) -> &mantra_model::ExecutableModelPlan {
        &self.compiled.plan
    }

    /// [`Self::simulate`] at every fixed chart coordinate.
    pub fn simulate_at_coordinates(&self, coordinates: &[f64]) -> VpSimulation {
        self.simulate_plan(self.compiled.plan.with_free_fixed_coordinates(coordinates))
    }

    fn simulate_plan(&self, plan: Result<mantra_model::ExecutableModelPlan>) -> VpSimulation {
        let plan = match plan {
            Ok(plan) => plan,
            Err(error) => {
                return VpSimulation::SolverFailed {
                    experiment: String::new(),
                    reason: format!("the plan at this point: {error}"),
                }
            }
        };
        self.outcome(plan, None)
    }

    /// The outcome at `plan`, from its subjects' predictions where they are given.
    fn outcome(
        &self,
        plan: mantra_model::ExecutableModelPlan,
        simulated: Option<Vec<Result<Vec<OutputValue>>>>,
    ) -> VpSimulation {
        let (compiled, protocol, outputs) = (&self.compiled, &self.protocol, &self.outputs);
        let subjects = &self.subjects;
        let found = match simulated {
            Some(simulated) => crate::trajectories::trajectories_from(
                &plan, compiled, subjects, protocol, outputs, None, simulated,
            ),
            None => crate::trajectories::trajectories_of(
                &plan,
                compiled,
                subjects,
                protocol,
                outputs,
                None,
                self.solver,
            ),
        };
        let trajectories: Trajectories = match found {
            Ok(t) => t,
            Err(error) => {
                return VpSimulation::SolverFailed {
                    experiment: String::new(),
                    reason: error.to_string(),
                }
            }
        };
        let mut outputs = Vec::new();
        for experiment in trajectories.experiments {
            if let Some(reason) = experiment.failure {
                return VpSimulation::SolverFailed {
                    experiment: experiment.id,
                    reason,
                };
            }
            for endpoint in experiment.endpoints {
                if let Some(k) = endpoint.values.iter().position(|v| !v.is_finite()) {
                    return VpSimulation::OutputFailed {
                        experiment: experiment.id,
                        endpoint: endpoint.endpoint,
                        time: endpoint.times[k],
                    };
                }
                outputs.push(VpOutput {
                    experiment: experiment.id.clone(),
                    endpoint: endpoint.endpoint,
                    times: endpoint.times,
                    values: endpoint.values,
                });
            }
        }
        // The certificates read a compilation at the plan's own values.
        if !crate::equilibrium::any_equilibrated(protocol) {
            return VpSimulation::Simulated { outputs };
        }
        let compiled = Compiled {
            plan,
            events: compiled.events.clone(),
            population: compiled.population.clone(),
            report: compiled.report.clone(),
        };
        match crate::equilibrium::certificates(&compiled, protocol, self.solver, 1) {
            Err(error) => {
                return VpSimulation::EquilibriumFailed {
                    experiment: String::new(),
                    reason: error.to_string(),
                }
            }
            Ok(certificates) => {
                if let Some(failed) = certificates.iter().find(|c| !c.passed) {
                    return VpSimulation::EquilibriumFailed {
                        experiment: failed.experiment.clone(),
                        reason: certificate_reason(failed),
                    };
                }
            }
        }
        VpSimulation::Simulated { outputs }
    }
}

/// One experiment's derived metrics for a VP, or why they could not be read.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExperimentMetrics {
    pub experiment: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub results: Vec<mantra_engine::derived_metrics::MetricResult>,
}

impl VpEvaluator {
    /// Every metric of `request` on each experiment's scenario with the axes at `values`: the
    /// engine's per-realisation reducer (`evaluate_subject_metrics`) at the VP's plan, with no
    /// latent effect (a VP is not a random-effect draw). A failure is the experiment's, kept.
    pub fn metrics(
        &self,
        values: &[f64],
        request: &mantra_engine::derived_metrics::DerivedMetricRequest,
        policy: &mantra_model::RuntimePolicy,
    ) -> Vec<ExperimentMetrics> {
        self.metrics_of(self.plan_at(values), request, policy)
    }

    /// [`Self::metrics`] at every fixed chart coordinate.
    pub fn metrics_at_coordinates(
        &self,
        coordinates: &[f64],
        request: &mantra_engine::derived_metrics::DerivedMetricRequest,
        policy: &mantra_model::RuntimePolicy,
    ) -> Vec<ExperimentMetrics> {
        self.metrics_of(
            self.compiled.plan.with_free_fixed_coordinates(coordinates),
            request,
            policy,
        )
    }

    fn metrics_of(
        &self,
        plan: Result<mantra_model::ExecutableModelPlan>,
        request: &mantra_engine::derived_metrics::DerivedMetricRequest,
        policy: &mantra_model::RuntimePolicy,
    ) -> Vec<ExperimentMetrics> {
        self.protocol
            .experiments
            .iter()
            .map(|experiment| {
                let subject = self.compiled.population.subjects.iter().find(|s| {
                    self.compiled
                        .experiment_of(&s.subject.0)
                        .is_some_and(|(e, _)| e.id == experiment.id)
                });
                let outcome = match (&plan, subject) {
                    (Err(error), _) => Err(format!("the plan at this point: {error}")),
                    (_, None) => Err("the experiment compiled to no subject".into()),
                    (Ok(plan), Some(subject)) => {
                        mantra_engine::derived_metrics::evaluate_subject_metrics(
                            plan,
                            subject,
                            &mantra_engine::derived_metrics::SubjectLatent {
                                eta: Vec::new(),
                                occasion: Vec::new(),
                                period: Vec::new(),
                            },
                            request,
                            policy,
                        )
                        .map_err(|e| e.to_string())
                    }
                };
                match outcome {
                    Ok(results) => ExperimentMetrics {
                        experiment: experiment.id.clone(),
                        failure: None,
                        results,
                    },
                    Err(failure) => ExperimentMetrics {
                        experiment: experiment.id.clone(),
                        failure: Some(failure),
                        results: Vec::new(),
                    },
                }
            })
            .collect()
    }
}

fn certificate_reason(certificate: &EquilibriumCertificate) -> String {
    match (&certificate.failure, certificate.residual) {
        (Some(failure), _) => failure.clone(),
        (None, Some(residual)) => format!(
            "scaled residual {residual:e} above the declared {:e}",
            certificate.residual_tolerance
        ),
        (None, None) => "the residual test could not be read".into(),
    }
}

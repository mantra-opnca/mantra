//! The contracted adjoint of many items at once (issue #480), at any number of random effects.
//!
//! A back end takes the value solves that choose the steps, those steps on the random effects'
//! second-order jets, and the contracted sweep back through them. The host does what stands between
//! the two halves, with the engine's own code: the records' likelihoods, the random effects'
//! Hessian, the directions; and at the end the declared starts' transpose. The contract is
//! [`ContractedAdjoint::pass`]'s bits, or an item the back end does not finish, which the engine
//! evaluates and which is counted. A reset's amounts are the host's jets too; where the plan
//! declares them, their transpose belongs in the sweep's order, so the back end stops a lane at
//! each reset for the host to add it to what the lane's leaves have by then.

use super::*;
use mantra_model::{WideContracted, WideEta};

/// The host's jets are sized as the batch starts (`mantra-model`'s `AnyWidth`), which gives a
/// compiled width its bits; every thread that makes one declares the width first.
type Width = AnyWidth;
type Eta = WideEta<f64>;
type Contracted = WideContracted<f64>;

/// The numbers of `effects` random effects' second-order jet and of a contracted one.
pub fn eta_entries(effects: usize) -> usize {
    1 + effects + effects * (effects + 1) / 2
}
pub fn contracted_entries(effects: usize) -> usize {
    effects + CONTRACTED_DIRECTIONS
}

/// The lanes of a batch, with each one's state at its start as jets.
#[derive(Debug, Clone, Default)]
pub struct EffectsLanes {
    /// The random effects of every lane.
    pub effects: usize,
    pub lanes: SweepLanes,
    /// Per lane, each compartment's jet in turn.
    pub start: Vec<Vec<f64>>,
    /// The random leaves, as jets.
    pub random: Vec<Vec<f64>>,
    /// Per lane, the jet each `Reset` restores, in the schedule's order.
    pub restored: Vec<Vec<f64>>,
    /// Whether a lane stops at a reset for [`EffectsScore::close`].
    pub closes: bool,
}

/// What a lane is swept back with.
#[derive(Debug, Clone)]
pub struct EffectsGiven {
    /// Per target, the prediction's cotangent where its record is scored.
    pub given: Vec<Option<Vec<f64>>>,
    /// `d[effect][direction]` and `sum_j d[a][j] d[b][j]`, by rows.
    pub directions: Vec<f64>,
    pub square: Vec<f64>,
    /// The random leaves, contracted, each jet in turn.
    pub random: Vec<f64>,
}

/// What a lane returns: the cotangents of its leaves and of its state at the start, each jet in
/// turn.
#[derive(Debug, Clone, Default)]
pub struct EffectsSwept {
    pub leaves: Vec<f64>,
    pub start: Vec<f64>,
}

/// [`EffectsScore::close`].
pub type EffectsClose<'a> = dyn Fn(usize, &[f64], &mut [f64]) -> Option<usize> + Sync + 'a;

/// The host's part of a lane.
pub struct EffectsScore<'a> {
    /// `(lane, predictions by target, each jet in turn)` to what the lane is swept back with.
    pub score: &'a (dyn Fn(usize, &[f64]) -> Option<EffectsGiven> + Sync + 'a),
    /// The transpose of the amounts a lane's reset restored, met going back, the last first:
    /// `(lane, the state's cotangents there, the leaves' so far)`. The leaves' are added to, and
    /// the answer is the `Reset`s it closed, which the back end passes clearing their cotangents.
    pub close: &'a EffectsClose<'a>,
}

/// What runs the two halves. An unfinished lane says why.
pub trait EffectsBackend {
    #[allow(clippy::type_complexity)]
    fn sweep(
        &self,
        problem: &SweepProblem,
        lanes: &EffectsLanes,
        score: &EffectsScore<'_>,
    ) -> std::result::Result<Vec<std::result::Result<EffectsSwept, String>>, String>;
}

struct Item<'a> {
    base: SweepItem<'a>,
    /// The contracted pass's own solve.
    solve: Solve<'a, f64>,
    start: Vec<Eta>,
    random: BTreeMap<SemanticId, Eta>,
    /// The jet each `Reset` of the schedule restores, in its order.
    restored: Vec<Eta>,
    /// The resets closed going back, and what they gave leaves the back end holds no cotangent of.
    closed: usize,
    beside: LeafCotangents<Width, f64>,
}

struct Between {
    observation_nll: f64,
    residual: Vec<Contracted>,
    contraction: Contraction<Width, f64>,
}

/// The latent directions of an item from the random effects' Hessian of its observation term.
pub type ItemDirections<'a> = dyn Fn(usize, &[Vec<f64>]) -> Result<Vec<Vec<f64>>> + Sync + 'a;

/// What a batch did: the items the back end finished, the others by reason, and the seconds of the
/// lay-out, of the back end and of the closing.
#[derive(Debug, Clone, Default)]
pub struct EffectsReport {
    pub solved: usize,
    pub engine: BTreeMap<String, usize>,
    pub seconds: [f64; 3],
}

/// A plan's contracted adjoint as a batch sweeps it.
pub struct EffectsAdjoint {
    base: BatchedAdjoint,
    engine: ContractedAdjoint,
    solver: GenericOdeSolverPolicy,
    problem: Mutex<Arc<SweepProblem>>,
}

impl<'a> Item<'a> {
    fn new(
        adjoint: &'a EffectsAdjoint,
        model: &'a ExecutableModelPlan,
        subject: &'a SubjectEvents,
        eta: &[f64],
    ) -> Result<Self> {
        let base = adjoint.base.item(model, subject, eta, adjoint.solver)?;
        let solve = Solve::new(
            &adjoint.engine.tapes,
            model,
            subject,
            eta.to_vec(),
            &[],
            adjoint.solver,
            Sweep::Contracted,
        )?;
        let random: BTreeMap<SemanticId, Eta> = model
            .eta_ids
            .iter()
            .zip(eta)
            .enumerate()
            .map(|(index, (id, &eta))| (id.clone(), Eta::coordinate(eta, index)))
            .collect();
        let zero = Eta::constant(0.0);
        let mut start = vec![zero.clone(); base.compartments];
        // In the schedule's order: a reset's compartments from the last, as the sweep closes them.
        let mut restored = Vec::new();
        let resets = base.timeline.spans.iter().filter_map(|span| match span {
            Span::Reset {
                indices,
                time,
                assignment,
            } => Some((indices, *time, assignment.as_deref())),
            _ => None,
        });
        if let Some(tapes) = &solve.tapes.amounts {
            let declared = solve.amounts(tapes, &solve.plan_leaves(), &random)?;
            let of = |amounts: &[Option<Eta>], index: usize| {
                let declared = amounts.get(index).cloned().flatten();
                declared.unwrap_or_else(|| zero.clone())
            };
            for (index, start) in start.iter_mut().enumerate() {
                *start = of(declared.at_start(), index);
            }
            for (indices, time, assignment) in resets {
                let amounts = declared.at_reset(time, assignment);
                restored.extend(indices.iter().rev().map(|&index| of(amounts, index)));
            }
        } else {
            // No amount is declared: the values the gradient's sweep restores, which read nothing.
            let values = &base.amounts[base.compartments..];
            restored.extend(values.iter().map(|&value| Eta::constant(value)));
        }
        Ok(Self {
            base,
            solve,
            start,
            random,
            restored,
            closed: 0,
            beside: Self::no_cotangents(),
        })
    }

    fn no_cotangents() -> LeafCotangents<Width, f64> {
        LeafCotangents {
            fixed: BTreeMap::new(),
            random: BTreeMap::new(),
        }
    }

    /// The leaves' cotangents: the back end's by the batch's lay-out, and those beside it.
    fn cotangents(&self, total: &[f64]) -> LeafCotangents<Width, f64> {
        let contracted = contracted_entries(self.solve.eta.len());
        let (fixed, random) = total.split_at(self.base.fixed_leaves.len() * contracted);
        let by_id =
            |ids: &[SemanticId], values: &[f64], beside: &BTreeMap<SemanticId, Contracted>| {
                let jets = values.chunks(contracted).map(Contracted::of_entries);
                let mut of: BTreeMap<_, _> = ids.iter().cloned().zip(jets).collect();
                of.extend(beside.iter().map(|(id, jet)| (id.clone(), jet.clone())));
                of
            };
        LeafCotangents {
            fixed: by_id(self.base.fixed_leaves, fixed, &self.beside.fixed),
            random: by_id(self.base.random_leaves, random, &self.beside.random),
        }
    }

    /// The transpose of the amounts the last reset not yet closed restored, as [`Solve::run`]'s
    /// sweep takes it where it meets the reset: added to the leaves' cotangents so far. The
    /// `Reset`s closed.
    fn close(&mut self, between: &Between, bar: &[f64], total: &mut [f64]) -> Result<usize> {
        let model = self.solve.model;
        let contracted = contracted_entries(self.solve.eta.len());
        let resets: Vec<_> = self
            .base
            .timeline
            .spans
            .iter()
            .filter_map(|span| match span {
                Span::Reset {
                    indices,
                    assignment,
                    ..
                } => Some((indices, assignment.as_deref())),
                _ => None,
            })
            .collect();
        let met = resets.len().checked_sub(self.closed + 1);
        let (Some(met), Some(tapes)) = (met, &self.solve.tapes.amounts) else {
            return Err(self.solve.failure("met a reset it has no amounts of"));
        };
        let (indices, assignment) = resets[met];
        let bar: Vec<Contracted> = bar.chunks(contracted).map(Contracted::of_entries).collect();
        let random = self
            .random
            .iter()
            .map(|(id, jet)| (id.clone(), between.contraction.of_jet(jet)))
            .collect();
        let mut leaf = self.cotangents(total);
        self.solve.pull_amounts(
            tapes.at(model, assignment)?,
            indices,
            &bar,
            &self.solve.plan_leaves(),
            &random,
            &mut leaf,
        )?;
        let mut keep = |ids: &[SemanticId], of: BTreeMap<SemanticId, Contracted>, first: usize| {
            let mut beside = BTreeMap::new();
            for (id, jet) in of {
                match ids.iter().position(|known| *known == id) {
                    Some(at) => total[(first + at) * contracted..][..contracted]
                        .copy_from_slice(jet.entries()),
                    None => {
                        beside.insert(id, jet);
                    }
                }
            }
            beside
        };
        let fixed = keep(self.base.fixed_leaves, leaf.fixed, 0);
        let random = keep(
            self.base.random_leaves,
            leaf.random,
            self.base.fixed_leaves.len(),
        );
        self.beside = LeafCotangents { fixed, random };
        self.closed += 1;
        Ok(indices.len())
    }

    /// The host's work between the halves: what [`Solve::run`] does with its records before its
    /// sweep, then each record's cotangent as [`Solve::pull_record`] forms it.
    fn between(
        &mut self,
        predictions: &[f64],
        directions: impl FnOnce(&[Vec<f64>]) -> Result<Vec<Vec<f64>>>,
    ) -> Result<(EffectsGiven, Between)> {
        let sigma: Vec<f64> = self
            .solve
            .model
            .residual_parameter_values()
            .into_iter()
            .map(|(_, value)| value)
            .collect();
        let q = self.solve.eta.len();
        let contracted = contracted_entries(q);
        // A lane that runs again is swept from its end again.
        (self.closed, self.beside) = (0, Self::no_cotangents());
        let mut observation_nll = 0.0;
        let mut hessian = vec![vec![0.0; q]; q];
        let mut scored: Vec<Option<ScoredRecord<Width, f64>>> = Vec::new();
        for (record, prediction) in self
            .base
            .records
            .iter()
            .zip(predictions.chunks(eta_entries(q)))
        {
            let of = match record {
                None => None,
                Some(record) => {
                    let record = &mut self.base.timeline.records[*record];
                    self.solve.score::<Width>(
                        record,
                        Eta::of_entries(prediction),
                        Vec::new(),
                        0,
                        &sigma,
                    )?
                }
            };
            if let Some((nll, record)) = &of {
                observation_nll += nll;
                let x = record.prediction.gradient();
                record.prediction.for_each_second(|a, b, second| {
                    hessian[a][b] += record.f2 * x[a] * x[b] + record.f1 * second;
                });
            }
            scored.push(of.map(|(_, record)| record));
        }
        for a in 1..q {
            let (above, row) = hessian.split_at_mut(a);
            for (b, other) in above.iter().enumerate() {
                row[0][b] = other[a];
            }
        }
        let finite = hessian.iter().flatten().all(|h| h.is_finite());
        if !observation_nll.is_finite() || !finite {
            return Err(self
                .solve
                .failure("met a non-finite conditional objective or Hessian"));
        }
        let contraction = Contraction::<Width, f64>::of(&directions(&hessian)?)?;
        let cotangent = |record: &ScoredRecord<Width, f64>, f: [f64; 3]| {
            let x = contraction.of_jet(&record.prediction);
            let x = x.entries();
            let along = &x[CONTRACTED_DIRECTIONS..];
            let square = <f64 as SweepScalar>::sum(along.iter().map(|d| *d * *d));
            let mut out = vec![0.0; contracted];
            out[0] = f[0] + (f[1] * x[CONTRACTED_SECOND] + f[2] * square).times(0.5);
            out[CONTRACTED_SECOND] = f[0].times(0.5);
            for (out, d) in out[CONTRACTED_DIRECTIONS..].iter_mut().zip(along) {
                *out = f[1] * *d;
            }
            Contracted::of_entries(&out)
        };
        // The sweep takes the runs from the last, each run's records from its first.
        let mut residual = vec![Contracted::zero(); sigma.len()];
        let mut runs: Vec<std::ops::Range<usize>> = Vec::new();
        for operation in &self.base.schedule.operations {
            match *operation {
                SweepOperation::Read {
                    first,
                    count,
                    solved: false,
                } => runs.push(first..first + count),
                SweepOperation::Solve {
                    first,
                    count,
                    at_start,
                } => runs.push(first - at_start..first + count),
                _ => {}
            }
        }
        for run in runs.into_iter().rev() {
            for record in scored[run].iter().flatten() {
                for (parameter, f) in &record.residual {
                    residual[*parameter].add_scaled(1.0, &cotangent(record, *f));
                }
            }
        }
        let flat = |of: &[Vec<f64>]| of.concat();
        let given = EffectsGiven {
            given: scored
                .iter()
                .map(|record| {
                    let record = record.as_ref()?;
                    let given = cotangent(record, [record.f1, record.f2, record.f3]);
                    Some(given.entries().to_vec())
                })
                .collect(),
            directions: flat(&contraction.d),
            square: flat(&contraction.square),
            random: self
                .base
                .random_leaves
                .iter()
                .flat_map(|id| contraction.of_jet(&self.random[id]).entries().to_vec())
                .collect(),
        };
        let between = Between {
            observation_nll,
            residual,
            contraction,
        };
        Ok((given, between))
    }

    fn finish(&self, between: &Between, swept: &EffectsSwept) -> Result<ContractedAdjointPass> {
        let model = self.solve.model;
        let contracted = contracted_entries(self.solve.eta.len());
        let mut leaf = self.cotangents(&swept.leaves);
        if let Some(tapes) = &self.solve.tapes.amounts {
            let bar: Vec<Contracted> = swept
                .start
                .chunks(contracted)
                .map(Contracted::of_entries)
                .collect();
            let all: Vec<usize> = (0..bar.len()).collect();
            let random = self
                .random
                .iter()
                .map(|(id, jet)| (id.clone(), between.contraction.of_jet(jet)))
                .collect();
            self.solve.pull_amounts(
                tapes.at(model, None)?,
                &all,
                &bar,
                &self.solve.plan_leaves(),
                &random,
                &mut leaf,
            )?;
        }
        self.solve.gather(
            between.observation_nll,
            &leaf,
            &between.residual,
            &chart_slopes(model)?,
            ContractedWork::default(),
        )
    }
}

impl EffectsAdjoint {
    pub fn new(
        plan: &ExecutableModelPlan,
        solver: GenericOdeSolverPolicy,
    ) -> std::result::Result<Self, String> {
        // The steps are the higher-order method's.
        let of_steps = GenericOdeSolverPolicy {
            first_order: solver.higher_order,
            ..solver
        };
        let base = BatchedAdjoint::new(plan, of_steps)?;
        Ok(Self {
            problem: Mutex::new(Arc::new(base.problem.clone())),
            base,
            engine: ContractedAdjoint::new(plan, solver).map_err(|why| why.to_string())?,
            solver: of_steps,
        })
    }

    /// One item by the engine alone.
    pub fn by_engine(
        &self,
        (plan, subject, eta): (&ExecutableModelPlan, &SubjectEvents, &[f64]),
        at: usize,
        directions: &ItemDirections<'_>,
    ) -> Result<ContractedAdjointPass> {
        let mut of = |hessian: &[Vec<f64>]| directions(at, hessian);
        self.engine.pass(plan, subject, eta, self.solver, &mut of)
    }

    /// The pass of every item, as [`ContractedAdjoint::pass`] gives it but for its work counts.
    pub fn evaluate(
        &self,
        backend: &dyn EffectsBackend,
        items: &[(&ExecutableModelPlan, &SubjectEvents, &[f64])],
        directions: &ItemDirections<'_>,
    ) -> (Vec<Result<ContractedAdjointPass>>, EffectsReport) {
        let mut clock = std::time::Instant::now();
        let mut lap = || std::mem::replace(&mut clock, std::time::Instant::now()).elapsed();
        let effects = items.first().map_or(0, |item| item.2.len());
        let laid_out = mantra_exec::map(mantra_exec::Axis::Point, items, |(plan, subject, eta)| {
            let _width = AnyWidth::enter(effects);
            Item::new(self, plan, subject, eta)
                .map(|item| Mutex::new((item, None::<Between>)))
                .map_err(|error| error.to_string())
        });
        let asked: Vec<usize> = (0..items.len())
            .filter(|&at| laid_out[at].is_ok())
            .collect();
        let lane = |at: usize| {
            let item = laid_out[at].as_ref().expect("a laid out item");
            item.lock().expect("one lane an item")
        };
        let mut problem = self.problem.lock().expect("the batch's problem").clone();
        let mut lanes = EffectsLanes {
            effects,
            ..Default::default()
        };
        let entries = |jets: &mut dyn Iterator<Item = &Eta>| -> Vec<f64> {
            jets.flat_map(|jet| jet.entries().to_vec()).collect()
        };
        for &at in &asked {
            let held = lane(at);
            let item = &held.0;
            let start: Vec<f64> = item.start.iter().map(|jet| jet.value()).collect();
            if problem.solve.arms.is_empty() {
                record_arm(items[at].0, &mut problem, &item.base.leaves, &start);
            }
            let known = place(&mut lanes.lanes.schedules, &item.base.schedule);
            lanes.lanes.schedule.push(known);
            lanes.lanes.leaves.push(item.base.leaves.clone());
            let restored = item.restored.iter().map(|jet| jet.value());
            lanes
                .lanes
                .amounts
                .push(start.into_iter().chain(restored).collect());
            lanes.start.push(entries(&mut item.start.iter()));
            lanes.restored.push(entries(&mut item.restored.iter()));
            lanes.closes |= item.solve.tapes.amounts.is_some() && !item.restored.is_empty();
            let mut random = item.base.random_leaves.iter().map(|id| &item.random[id]);
            lanes.random.push(entries(&mut random));
        }
        *self.problem.lock().expect("the batch's problem") = Arc::clone(&problem);
        let mut report = EffectsReport::default();
        report.seconds[0] = lap().as_secs_f64();
        let score = |of: usize, predictions: &[f64]| {
            let _width = AnyWidth::enter(effects);
            let at = asked[of];
            let mut held = lane(at);
            let between = held
                .0
                .between(predictions, |hessian| directions(at, hessian));
            let (given, between) = between.ok()?;
            held.1 = Some(between);
            Some(given)
        };
        let close = |of: usize, bar: &[f64], total: &mut [f64]| {
            let _width = AnyWidth::enter(effects);
            let mut held = lane(asked[of]);
            let (item, between) = &mut *held;
            item.close(between.as_ref()?, bar, total).ok()
        };
        let host = EffectsScore {
            score: &score,
            close: &close,
        };
        let swept = backend.sweep(&problem, &lanes, &host);
        report.seconds[1] = lap().as_secs_f64();
        let mut outcomes: Vec<std::result::Result<EffectsSwept, String>> = laid_out
            .iter()
            .map(|item| Err(item.as_ref().err().cloned().unwrap_or_default()))
            .collect();
        match swept {
            Ok(swept) => {
                for (&at, swept) in asked.iter().zip(swept) {
                    outcomes[at] = swept;
                }
            }
            Err(why) => {
                for &at in &asked {
                    outcomes[at] = Err(why.clone());
                }
            }
        }
        let indices: Vec<usize> = (0..items.len()).collect();
        let finished = mantra_exec::map(mantra_exec::Axis::Point, &indices, |&at| match &outcomes
            [at]
        {
            Ok(swept) => {
                let _width = AnyWidth::enter(effects);
                let held = lane(at);
                let between = held.1.as_ref().expect("a finished lane was scored");
                held.0.finish(between, swept)
            }
            Err(_) => self.by_engine(items[at], at, directions),
        });
        for outcome in outcomes {
            match outcome {
                Ok(_) => report.solved += 1,
                Err(why) => *report.engine.entry(why).or_default() += 1,
            }
        }
        report.seconds[2] = lap().as_secs_f64();
        (finished, report)
    }
}

/// An installed back end as what runs the two halves.
struct Through(Arc<dyn OdeBatchBackend>);

impl EffectsBackend for Through {
    fn sweep(
        &self,
        problem: &SweepProblem,
        lanes: &EffectsLanes,
        score: &EffectsScore<'_>,
    ) -> std::result::Result<Vec<std::result::Result<EffectsSwept, String>>, String> {
        self.0.sweep_effects(problem, lanes, score)
    }
}

fn installed_effects(
    installed: &Installed,
    plan: &ExecutableModelPlan,
    solver: GenericOdeSolverPolicy,
) -> Result<EffectsAdjoint> {
    EffectsAdjoint::new(plan, solver).map_err(|why| {
        MantraError::Unsupported(format!(
            "{} does not run this model's contracted adjoint: {why}",
            installed.name()
        ))
    })
}

/// [`ContractedAdjoint::pass`] of every item, to the bit but for its work counts, at the back end
/// installed for the running work, or `None` where none is. `plan` is the items' own before their
/// covariates are bound; one the back end has no form of is refused by name. An item the back end
/// does not finish is the engine's, counted by its reason.
pub fn passes(
    plan: &ExecutableModelPlan,
    solver: GenericOdeSolverPolicy,
    items: &[(&ExecutableModelPlan, &SubjectEvents, &[f64])],
    directions: &ItemDirections<'_>,
) -> Option<Result<Vec<Result<ContractedAdjointPass>>>> {
    let installed = mantra_exec::context::<Installed>()?;
    let adjoint = match installed_effects(&installed, plan, solver) {
        Ok(adjoint) => adjoint,
        Err(refusal) => return Some(Err(refusal)),
    };
    // The plan is another at every point of a fit, and its equations are the same.
    let bare = &adjoint.base.problem;
    let known = |sweeps: &[(SweepProblem, Arc<SweepProblem>)]| {
        sweeps.iter().position(|(problem, _)| problem == bare)
    };
    {
        let sweeps = installed.sweeps.lock().expect("the sweeps");
        if let Some(at) = known(&sweeps) {
            *adjoint.problem.lock().expect("the batch's problem") = Arc::clone(&sweeps[at].1);
        }
    }
    let backend = Through(installed.backend());
    let mut results = Vec::with_capacity(items.len());
    for (turn, chunk) in items.chunks(ITEMS_AT_ONCE).enumerate() {
        let first = turn * ITEMS_AT_ONCE;
        let of = |at: usize, hessian: &[Vec<f64>]| directions(first + at, hessian);
        let (found, report) = adjoint.evaluate(&backend, chunk, &of);
        installed.count(&OdeBatchReport {
            solved: report.solved,
            engine: report.engine,
            seconds: report.seconds,
            ..Default::default()
        });
        results.extend(found);
    }
    let met = adjoint.problem.lock().expect("the batch's problem").clone();
    let mut sweeps = installed.sweeps.lock().expect("the sweeps");
    match known(&sweeps) {
        Some(at) => sweeps[at].1 = met,
        None => sweeps.push((bare.clone(), met)),
    }
    Some(Ok(results))
}

/// Refuses by name, before any work, a plan or solver the installed back end has no pass over the
/// random effects for. Nothing is refused where none is installed.
pub fn check(plan: &ExecutableModelPlan, solver: GenericOdeSolverPolicy) -> Result<()> {
    match mantra_exec::context::<Installed>() {
        Some(installed) => installed_effects(&installed, plan, solver).map(|_| ()),
        None => Ok(()),
    }
}

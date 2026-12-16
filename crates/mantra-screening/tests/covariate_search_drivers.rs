//! Issue #318: the search drivers of `covariate_search` (stepwise, SCM+, COSSAC-like and
//! SAMBA-like selection) and their statistics, over a backend whose objective and conditional
//! samples each test declares. The dictionary is a real one, built from a small population whose
//! covariates are orthogonal columns, so every test statistic and criterion has a closed form.

mod covariate_search_common;

use std::sync::Mutex;

use covariate_search_common::{all, model, numeric, population, subjects};
use mantra_screening::covariate_search::dictionary::{
    dictionary, CandidatesRequest, Dictionary, LocationAxis, Structure,
};
use mantra_screening::covariate_search::fitter::{
    ConditionalSamples, SampleKey, StructureFit, StructureFitter,
};
use mantra_screening::covariate_search::scm_plus::ReduceAfter;
use mantra_screening::covariate_search::search::{search, SearchRequest};
use mantra_screening::covariate_search::statistics::{added_columns_test, f_tail, least_squares};
use mantra_screening::covariate_search::stepwise::{stepwise, StepwiseRequest};
use mantra_types::math;
use serde_json::{json, Value};

const N: usize = 8;
/// Three mutually orthogonal columns of mean zero; `X3` is twice `X1`.
const A: [f64; N] = [-3.0, -1.0, 1.0, 3.0, -3.0, -1.0, 1.0, 3.0];
const B: [f64; N] = [1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0];
const C: [f64; N] = [1.0, 1.0, -1.0, -1.0, -1.0, -1.0, 1.0, 1.0];
const CHI_95: f64 = 3.841458820694124;
const CHI_99: f64 = 6.634896601021214;

/// Groups `CL_i~<covariate>` with one linear form whose column is the covariate itself.
fn dictionary_of(covariates: &[&str], forced: &[&str]) -> Dictionary {
    let pairs: Vec<(&str, &str)> = covariates.iter().map(|c| ("CL_i", *c)).collect();
    dictionary_over(&pairs, forced)
}

/// Groups `<parameter>~<covariate>` over the clearance and volume axes.
fn dictionary_over(pairs: &[(&str, &str)], forced: &[&str]) -> Dictionary {
    let doubled: Vec<f64> = A.iter().map(|a| 2.0 * a).collect();
    let events = population(
        N,
        &[
            numeric("X1", None, &all(&A)),
            numeric("X2", None, &all(&B)),
            numeric("X3", None, &all(&doubled)),
        ],
        &[],
    );
    let groups: Vec<Value> = pairs
        .iter()
        .map(|(parameter, covariate)| {
            json!({"individual_parameter": parameter, "covariate": covariate,
                   "entry": "multiplicative",
                   "forms": [{"kind": "linear", "reference": 0.0}]})
        })
        .collect();
    let request: CandidatesRequest =
        serde_json::from_value(json!({"groups": groups, "forced": forced})).unwrap();
    let axes = [
        LocationAxis {
            individual_parameter: "CL_i".into(),
            coordinate: "log_CL".into(),
            chart: "log".into(),
        },
        LocationAxis {
            individual_parameter: "V_i".into(),
            coordinate: "log_V".into(),
            chart: "log".into(),
        },
    ];
    let built = dictionary(&axes, &subjects(N), &model(), &events, &request).unwrap();
    assert!(built.refused.is_empty(), "{:#?}", built.refused);
    built
}

type Objective = Box<dyn Fn(&[usize]) -> Result<f64, String> + Sync>;
/// `(location, parameter)` on the first axis per subject, by iteration.
type Sampler = Box<dyn Fn(usize) -> (Vec<f64>, Vec<f64>) + Sync>;

/// One fit the backend was asked for: the structure, the structure it was started from and the
/// iteration budget.
type Call = (Structure, Option<Structure>, usize);

/// A backend with a declared objective per structure and no conditional samples.
struct Backend {
    dictionary: Dictionary,
    objective: Objective,
    calls: Mutex<Vec<Call>>,
    /// What an exact backend reports beside its fits (issue #365).
    observations: Option<usize>,
    standard_error: Option<f64>,
}

impl Backend {
    fn new(
        dictionary: Dictionary,
        objective: impl Fn(&[usize]) -> Result<f64, String> + Sync + 'static,
    ) -> Self {
        Self {
            dictionary,
            objective: Box::new(objective),
            calls: Mutex::new(Vec::new()),
            observations: None,
            standard_error: None,
        }
    }

    fn calls(&self) -> Vec<Call> {
        self.calls.lock().unwrap().clone()
    }
}

impl StructureFitter for Backend {
    fn objective_name(&self) -> &str {
        "DeclaredObjective"
    }

    fn dictionary(&self) -> &Dictionary {
        &self.dictionary
    }

    fn fit(
        &self,
        structure: &[usize],
        from: Option<(&[usize], &StructureFit)>,
        max_iterations: usize,
    ) -> Result<StructureFit, String> {
        self.calls.lock().unwrap().push((
            structure.to_vec(),
            from.map(|(from, _)| from.to_vec()),
            max_iterations,
        ));
        let value = (self.objective)(structure)?;
        Ok(StructureFit {
            coefficients: vec![0.0; self.dictionary.columns(structure).len()],
            value,
            shared: Vec::new(),
            stop: "converged".into(),
            pareto: None,
            value_standard_error: self.standard_error,
            notes: Vec::new(),
        })
    }

    fn observations(&self) -> Option<usize> {
        self.observations
    }
}

/// The same backend with declared conditional samples.
struct Sampling {
    backend: Backend,
    sampler: Sampler,
    keys: Mutex<Vec<(SampleKey, usize, Structure)>>,
    /// Per axis, whether its parameter has no random effect.
    fixed: Vec<bool>,
}

impl Sampling {
    fn new(
        backend: Backend,
        sampler: impl Fn(usize) -> (Vec<f64>, Vec<f64>) + Sync + 'static,
    ) -> Self {
        Self {
            backend,
            sampler: Box::new(sampler),
            keys: Mutex::new(Vec::new()),
            fixed: Vec::new(),
        }
    }
}

impl StructureFitter for Sampling {
    fn objective_name(&self) -> &str {
        self.backend.objective_name()
    }

    fn dictionary(&self) -> &Dictionary {
        self.backend.dictionary()
    }

    fn fit(
        &self,
        structure: &[usize],
        from: Option<(&[usize], &StructureFit)>,
        max_iterations: usize,
    ) -> Result<StructureFit, String> {
        self.backend.fit(structure, from, max_iterations)
    }

    fn conditional_samples(
        &self,
        structure: &[usize],
        _fit: &StructureFit,
        replicates: usize,
        key: SampleKey,
    ) -> Result<ConditionalSamples, String> {
        self.keys
            .lock()
            .unwrap()
            .push((key, replicates, structure.to_vec()));
        let (location, parameter) = (self.sampler)(key.iteration);
        Ok(ConditionalSamples {
            location: location.iter().map(|l| vec![*l, 0.0]).collect(),
            samples: parameter
                .iter()
                .map(|p| vec![vec![*p, 0.0]; replicates])
                .collect(),
            fixed_axes: self.fixed.clone(),
            ..Default::default()
        })
    }

    fn observations(&self) -> Option<usize> {
        self.backend.observations
    }
}

fn combine(parts: &[(f64, &[f64; N])]) -> Vec<f64> {
    (0..N)
        .map(|i| parts.iter().map(|(scale, column)| scale * column[i]).sum())
        .collect()
}

fn zeros() -> Vec<f64> {
    vec![0.0; N]
}

fn values(
    table: &'static [(&'static [usize], Result<f64, &'static str>)],
) -> impl Fn(&[usize]) -> Result<f64, String> + Sync {
    move |structure: &[usize]| {
        table
            .iter()
            .find(|(s, _)| *s == structure)
            .map(|(_, value)| value.map_err(String::from))
            .unwrap_or_else(|| panic!("the search fitted {structure:?}, which no test declares"))
    }
}

/// A stepwise step as the tests read it: phase, the structures tried, the choice, the stash.
type StepRead<'a> = (&'a str, Vec<&'a str>, Option<&'a str>, Vec<&'a str>);

fn stepwise_request(value: Value) -> StepwiseRequest {
    serde_json::from_value(value).unwrap()
}

fn search_request(value: Value) -> SearchRequest {
    serde_json::from_value(value).unwrap()
}

fn close(a: f64, b: f64, tolerance: f64) {
    assert!(
        (a - b).abs() <= tolerance * (1.0 + b.abs()),
        "{a} against {b}"
    );
}

/// The regressions the sample-based searches run have closed forms on orthogonal columns; the
/// edges are decided by name: no fit without a residual degree of freedom or with a column of
/// another length, no test of no column, an infinite statistic for an exact fit and zero where
/// nothing is explained.
#[test]
fn the_regression_tests_have_their_closed_forms_and_their_edges() {
    // y = 2 + A + B/8: slopes one and an eighth, residual zero.
    let y = combine(&[(1.0, &A), (0.125, &B)])
        .iter()
        .map(|v| v + 2.0)
        .collect::<Vec<_>>();
    let fit = least_squares(&y, &[&A, &B]).unwrap();
    for (found, expected) in fit.coefficients.iter().zip([2.0, 1.0, 0.125]) {
        close(*found, expected, 1e-13);
    }
    assert_eq!(fit.coefficients.len(), 3);
    assert!(fit.residual_sum_of_squares < 1e-12);
    assert_eq!(fit.residual_df, 5);
    // On A alone the residual is B/8: 8 / 64.
    let alone = least_squares(&y, &[&A]).unwrap();
    close(alone.residual_sum_of_squares, 0.125, 1e-12);
    assert_eq!(alone.residual_df, 6);
    // With no column the fit is the mean and the residual the total sum of squares.
    let mean = least_squares(&y, &[]).unwrap();
    assert_eq!(mean.coefficients, [2.0]);
    assert_eq!(
        (mean.residual_sum_of_squares, mean.residual_df),
        (40.125, 7)
    );
    // No residual degree of freedom: as many coefficients as observations.
    assert!(least_squares(&[1.0, 2.0], &[&[0.0, 1.0]]).is_none());
    assert!(least_squares(&[1.0], &[]).is_none());
    // A column of another length is no regression.
    assert!(least_squares(&y, &[&A[..7]]).is_none());
    // Collinear columns have no fit.
    let doubled: Vec<f64> = A.iter().map(|a| 2.0 * a).collect();
    assert!(least_squares(&y, &[&A, &doubled]).is_none());

    // F(2, 2)'s upper tail is 1 / (1 + f).
    close(f_tail(1.0, 2, 2), 0.5, 1e-12);
    close(f_tail(3.0, 2, 2), 0.25, 1e-12);
    assert_eq!(f_tail(f64::INFINITY, 1, 6), 0.0);
    assert_eq!(f_tail(0.0, 1, 6), 1.0);
    assert_eq!(f_tail(f64::NAN, 1, 6), 1.0);

    // An exact fit (a column whose sum of squares, 16, has an exact root, so the residual is
    // zero to the bit): everything gained over nothing left, an infinite statistic.
    let column = [2.0, -2.0, 2.0, -2.0, 0.0, 0.0, 0.0, 0.0];
    let line: Vec<f64> = column.iter().map(|x| 3.0 + 0.5 * x).collect();
    let exact = added_columns_test(&line, &[], &[&column]).unwrap();
    assert_eq!(exact.statistic, f64::INFINITY);
    assert_eq!((exact.df, exact.p_value), ((1, 6), 0.0));
    // A constant response: nothing to explain, nothing gained.
    let flat = added_columns_test(&[4.0; N], &[], &[&A]).unwrap();
    assert_eq!((flat.statistic, flat.p_value), (0.0, 1.0));
    assert_eq!(flat.df, (1, 6));
    // A + C/8 on A: Pearson's test, F = r^2 (n - 2) / (1 - r^2) = 40 * 6 / (1/8).
    let noisy = combine(&[(1.0, &A), (0.125, &C)]);
    let pearson = added_columns_test(&noisy, &[], &[&A]).unwrap();
    close(pearson.statistic, 1920.0, 1e-12);
    assert!(pearson.p_value < 1e-7 && pearson.p_value > 0.0);
    // No added column is no test; neither is one with no fit of its own.
    assert!(added_columns_test(&y, &[&A], &[]).is_none());
    assert!(added_columns_test(&y, &[&A], &[&doubled]).is_none());
}

/// A stepwise request is refused before any fit: an iteration budget of zero, an SCM+ cutoff
/// outside (0, 1).
#[test]
fn a_stepwise_request_is_validated_before_any_fit() {
    let backend = Backend::new(dictionary_of(&["X1", "X2"], &[]), |_| Ok(0.0));
    let error = stepwise(
        &backend,
        &stepwise_request(json!({"max_iterations": 0})),
        None,
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("a stepwise fit needs at least one iteration"),
        "{error}"
    );
    for cutoff in [0.0, 1.0, 1.5] {
        let request = stepwise_request(json!({"scm_plus": {"p_cutoff": cutoff}}));
        let error = stepwise(&backend, &request, None).unwrap_err().to_string();
        assert!(
            error.contains(&format!("SCM+'s p_cutoff lies in (0, 1), not {cutoff}")),
            "{error}"
        );
    }
    assert!(backend.calls().is_empty());
    // A cutoff inside is a request.
    stepwise_request(json!({"scm_plus": {"p_cutoff": 0.2}}))
        .validate()
        .unwrap();
}

/// A starting structure with no fit ends the search there: no step, no selection, the failure
/// named with the backend's reason and counted.
#[test]
fn a_stepwise_search_whose_start_has_no_fit_selects_nothing() {
    let backend = Backend::new(dictionary_of(&["X1", "X2"], &[]), |_| {
        Err("the surface has no minimum".into())
    });
    let outcome = stepwise(&backend, &stepwise_request(json!({})), Some(1)).unwrap();
    assert_eq!(
        outcome.failure.as_deref(),
        Some("the starting structure has no fit: the surface has no minimum")
    );
    assert!(outcome.steps.is_empty());
    assert!(outcome.fit().is_none());
    assert_eq!(outcome.current, vec![0, 0]);
    assert_eq!((outcome.fits.len(), outcome.failed_fits()), (1, 1));
    assert_eq!(backend.calls(), [(vec![0, 0], None, 200)]);
}

/// A structure whose fit failed in the forward phase is not fitted again: the backward step
/// that would return to it shows the same failure and never chooses it, and the group whose
/// removal costs more than the threshold stays.
#[test]
fn a_failed_structure_is_a_named_backward_candidate_and_is_never_chosen() {
    let backend = Backend::new(
        dictionary_of(&["X1", "X2"], &[]),
        values(&[
            (&[0, 0], Ok(100.0)),
            (&[1, 0], Ok(90.0)),
            (&[0, 1], Err("no optimum")),
            (&[1, 1], Ok(80.0)),
        ]),
    );
    let outcome = stepwise(
        &backend,
        &stepwise_request(json!({"max_iterations": 17})),
        Some(1),
    )
    .unwrap();
    let phases: Vec<&str> = outcome.steps.iter().map(|s| s.phase.as_str()).collect();
    assert_eq!(phases, ["forward", "forward", "backward"]);
    let first = &outcome.steps[0];
    assert_eq!(first.chosen.as_deref(), Some("CL_i~X1:linear"));
    assert_eq!(first.candidates[1].failure.as_deref(), Some("no optimum"));
    assert!(first.candidates[1].delta_ofv.is_none() && first.candidates[1].fit.is_none());
    let backward = &outcome.steps[2];
    assert_eq!(backward.from, "CL_i~X1:linear + CL_i~X2:linear");
    assert_eq!(backward.chosen, None);
    // Removing X1 returns to the failed structure.
    let failed = &backward.candidates[0];
    assert_eq!(failed.change, "CL_i~X1:linear");
    assert_eq!(failed.structure, "CL_i~X2:linear");
    assert_eq!(failed.failure.as_deref(), Some("no optimum"));
    assert!(failed.delta_ofv.is_none() && failed.fit.is_none());
    // Removing X2 raises twice the objective by 20, above the 1% quantile.
    let kept = &backward.candidates[1];
    assert_eq!(kept.change, "CL_i~X2:linear");
    assert_eq!((kept.delta_ofv, kept.df), (Some(20.0), 1));
    close(kept.threshold, CHI_99, 1e-9);
    assert_eq!(kept.fit.as_ref().unwrap().value, 90.0);
    assert_eq!(outcome.current, vec![1, 1]);
    assert_eq!(outcome.fit().unwrap().value, 80.0);
    assert_eq!((outcome.fits.len(), outcome.failed_fits()), (4, 1));
    // Four fits, each once, each later one started from the structure the step stood at, under
    // the request's budget.
    assert_eq!(
        backend.calls(),
        [
            (vec![0, 0], None, 17),
            (vec![1, 0], Some(vec![0, 0]), 17),
            (vec![0, 1], Some(vec![0, 0]), 17),
            (vec![1, 1], Some(vec![1, 0]), 17),
        ]
    );
}

/// Groups added at the forward threshold (a decrease above 3.84) and not worth the stricter
/// backward one (an increase below 6.63) are removed, the smallest increase first, one a step.
#[test]
fn the_backward_phase_removes_the_smallest_increase_below_its_threshold_first() {
    let backend = Backend::new(
        dictionary_of(&["X1", "X2"], &[]),
        values(&[
            (&[0, 0], Ok(100.0)),
            (&[1, 0], Ok(97.5)),
            (&[0, 1], Ok(97.75)),
            (&[1, 1], Ok(95.0)),
        ]),
    );
    let outcome = stepwise(&backend, &stepwise_request(json!({})), Some(1)).unwrap();
    let read: Vec<(&str, &str, Option<&str>)> = outcome
        .steps
        .iter()
        .map(|s| (s.phase.as_str(), s.from.as_str(), s.chosen.as_deref()))
        .collect();
    assert_eq!(
        read,
        [
            ("forward", "base", Some("CL_i~X1:linear")),
            ("forward", "CL_i~X1:linear", Some("CL_i~X2:linear")),
            (
                "backward",
                "CL_i~X1:linear + CL_i~X2:linear",
                Some("CL_i~X2:linear")
            ),
            ("backward", "CL_i~X1:linear", Some("CL_i~X1:linear")),
        ]
    );
    // Forward: both decreases are above 3.84 (5 and 4.5); the larger is taken.
    let forward = &outcome.steps[0].candidates;
    assert_eq!(
        [forward[0].delta_ofv, forward[1].delta_ofv],
        [Some(5.0), Some(4.5)]
    );
    close(forward[0].threshold, CHI_95, 1e-9);
    // Backward: removing X1 costs 5.5, removing X2 costs 5; both below 6.63, the smaller goes.
    let backward = &outcome.steps[2].candidates;
    assert_eq!(
        [backward[0].delta_ofv, backward[1].delta_ofv],
        [Some(5.5), Some(5.0)]
    );
    close(backward[1].threshold, CHI_99, 1e-9);
    assert_eq!(outcome.steps[3].candidates[0].delta_ofv, Some(5.0));
    assert_eq!(outcome.current, vec![0, 0]);
    assert!(outcome.failure.is_none());
    assert_eq!(outcome.fit().unwrap().value, 100.0);
    assert_eq!(backend.calls().len(), 4);
}

/// SCM+'s stages are searched in order: the second stage's group is tested only once the first
/// adds nothing more. Reducing the scope after every step stashes the group that showed no
/// promise there and retests it when the forward search ends; reducing after the first step
/// only does neither.
#[test]
fn scm_plus_searches_stages_in_order_and_reduces_the_scope_where_declared() {
    let objective = || {
        values(&[
            (&[0, 0], Ok(100.0)),
            (&[1, 0], Ok(90.0)),
            (&[1, 1], Ok(89.9)),
            (&[0, 1], Ok(99.9)),
        ])
    };
    let stages = json!([["CL_i~X1"], ["CL_i~X2"]]);
    let run = |reduce_after: Value| {
        let backend = Backend::new(dictionary_of(&["X1", "X2"], &[]), objective());
        let request =
            stepwise_request(json!({"scm_plus": {"reduce_after": reduce_after, "stages": stages}}));
        let outcome = stepwise(&backend, &request, Some(1)).unwrap();
        (outcome, backend.calls())
    };
    let (every, calls) = run(json!("all"));
    let read: Vec<StepRead<'_>> = every
        .steps
        .iter()
        .map(|s| {
            (
                s.phase.as_str(),
                s.candidates.iter().map(|c| c.structure.as_str()).collect(),
                s.chosen.as_deref(),
                s.stashed.iter().map(String::as_str).collect(),
            )
        })
        .collect();
    let both = "CL_i~X1:linear + CL_i~X2:linear";
    assert_eq!(
        read,
        [
            // Stage one holds X1 alone: X2 is not tested from the base.
            (
                "forward",
                vec!["CL_i~X1:linear"],
                Some("CL_i~X1:linear"),
                vec![]
            ),
            // Stage two: X2 beside X1 gains 0.2 and is stashed.
            ("forward", vec![both], None, vec!["CL_i~X2"]),
            ("forward_retest", vec![both], None, vec![]),
            ("backward", vec!["base"], None, vec![]),
        ]
    );
    close(every.steps[1].candidates[0].delta_ofv.unwrap(), 0.2, 1e-9);
    assert_eq!(every.current, vec![1, 0]);
    // X2 alone was never in scope: three fits.
    assert_eq!(
        calls.iter().map(|c| c.0.clone()).collect::<Vec<_>>(),
        [vec![0, 0], vec![1, 0], vec![1, 1]]
    );
    // Reduction after the first step only: X2 was not in that step, so nothing is stashed and
    // there is no retest.
    let (first, _) = run(json!("first"));
    let phases: Vec<&str> = first.steps.iter().map(|s| s.phase.as_str()).collect();
    assert_eq!(phases, ["forward", "forward", "backward"]);
    assert!(first.steps.iter().all(|s| s.stashed.is_empty()));
    assert_eq!(first.current, vec![1, 0]);
    // The steps a reduction is declared after, counted from one.
    assert!(ReduceAfter::All.at(1) && ReduceAfter::All.at(9));
    assert!(ReduceAfter::First.at(1) && !ReduceAfter::First.at(2));
    let steps = ReduceAfter::Steps(vec![2, 4]);
    assert!(!steps.at(1) && steps.at(2) && !steps.at(3) && steps.at(4));
}

/// A sample-based request is refused before any fit where a probability is not inside (0, 1),
/// a SAMBA-like search may fit no model, or there is no replicate or fit iteration; what a
/// request leaves out takes the documented defaults.
#[test]
fn a_search_request_is_validated_and_defaulted() {
    let backend = Backend::new(dictionary_of(&["X1", "X2"], &[]), |_| Ok(0.0));
    let refused = |request: Value| {
        search(&backend, &search_request(request), None)
            .unwrap_err()
            .to_string()
    };
    for name in ["forward_p", "backward_p", "forward_alpha", "backward_alpha"] {
        for value in [0.0, 1.0] {
            let error = refused(json!({"method": "cossac_like", "seed": 1, name: value}));
            assert!(
                error.contains(&format!("a search's {name} lies in (0, 1), not {value}")),
                "{error}"
            );
        }
    }
    let error = refused(json!({"method": "samba_like", "seed": 1, "max_models": 0}));
    assert!(
        error.contains("a SAMBA-like search fits at least one model"),
        "{error}"
    );
    for request in [
        json!({"method": "samba_like", "seed": 1, "replicates": 0}),
        json!({"method": "samba_like", "seed": 1, "max_iterations": 0}),
        json!({"method": "cossac_like", "seed": 1, "replicates": 0}),
        json!({"method": "cossac_like", "seed": 1, "max_iterations": 0}),
    ] {
        let error = refused(request);
        assert!(
            error.contains("a search needs at least one replicate and one fit iteration"),
            "{error}"
        );
    }
    assert!(backend.calls().is_empty());
    let samba = search_request(json!({"method": "samba_like", "seed": 4}));
    assert_eq!(samba.method(), "samba_like");
    assert_eq!(
        serde_json::to_value(&samba).unwrap(),
        json!({"method": "samba_like", "seed": 4, "criterion": "bic", "replicates": 1,
               "exhaustive_below": 11, "max_models": 20, "max_iterations": 200})
    );
    let cossac = search_request(json!({"method": "cossac_like", "seed": 4}));
    assert_eq!(cossac.method(), "cossac_like");
    assert_eq!(
        serde_json::to_value(&cossac).unwrap(),
        json!({"method": "cossac_like", "seed": 4, "forward_p": 0.3, "backward_p": 0.01,
               "forward_alpha": 0.05, "backward_alpha": 0.01, "replicates": 10,
               "max_iterations": 200})
    );
}

/// A search whose starting structure has no fit reports that and selects nothing; a backend
/// that draws no conditional samples refuses a sample-based search by its objective's name.
#[test]
fn a_search_needs_a_start_and_a_backend_that_draws_samples() {
    for method in ["cossac_like", "samba_like"] {
        let backend = Backend::new(dictionary_of(&["X1", "X2"], &[]), |_| {
            Err("the bank is empty".into())
        });
        let request = search_request(json!({"method": method, "seed": 1, "max_iterations": 9}));
        let report = search(&backend, &request, Some(1)).unwrap();
        assert_eq!(report.method, method);
        assert_eq!(report.objective, "DeclaredObjective");
        assert_eq!(report.stop, "no start");
        assert_eq!(
            report.failure.as_deref(),
            Some("the starting structure has no fit: the bank is empty")
        );
        assert!(report.steps.is_empty());
        assert!(report.selected.is_none() && report.selected_structure.is_none());
        assert!(report.selected_groups.is_empty() && report.fit.is_none());
        assert_eq!((report.fits, report.failed_fits), (1, 1));
        assert_eq!(backend.calls(), [(vec![0, 0], None, 9)]);

        let backend = Backend::new(dictionary_of(&["X1", "X2"], &[]), |_| Ok(1.0));
        let error = search(&backend, &request, Some(1)).unwrap_err().to_string();
        assert!(
            error.contains("the DeclaredObjective backend draws no conditional samples"),
            "{method}: {error}"
        );
    }
}

/// The COSSAC-like alternation, step by step. Forward tests read the mean random effect (the
/// sample less the location), backward tests the mean individual parameter beside the other
/// included groups of its axis. A group whose partial test no longer supports it is removed
/// where the increase is below the backward threshold; a model the search already stood at is
/// never fitted or entered again.
#[test]
fn cossac_like_alternates_and_removes_a_group_its_backward_test_queues() {
    let run = |without_first: f64| {
        let backend = Backend::new(
            dictionary_of(&["X1", "X2"], &[]),
            move |structure: &[usize]| match structure {
                [0, 0] => Ok(100.0),
                [1, 0] => Ok(90.0),
                [1, 1] => Ok(80.0),
                [0, 1] => Ok(without_first),
                other => panic!("{other:?} was fitted"),
            },
        );
        let sampling = Sampling::new(backend, |iteration| match iteration {
            // The effect carries X1; the location carries X2 and must not enter the test.
            2 => (
                combine(&[(7.0, &B)]),
                combine(&[(7.0, &B), (1.0, &A), (0.125, &C)]),
            ),
            // The effect carries X2.
            4 => (
                combine(&[(7.0, &A)]),
                combine(&[(7.0, &A), (1.0, &B), (0.125, &C)]),
            ),
            // The parameter carries X2 and nothing of X1.
            5 => (zeros(), combine(&[(1.0, &B), (0.125, &C)])),
            _ => (zeros(), combine(&[(1.0, &C)])),
        });
        let request = search_request(json!({"method": "cossac_like", "seed": 77, "replicates": 3}));
        let report = search(&sampling, &request, Some(1)).unwrap();
        let keys = sampling.keys.lock().unwrap().clone();
        (report, sampling.backend.calls(), keys)
    };
    let (report, calls, keys) = run(80.5);
    assert!(report.failure.is_none());
    let phases: Vec<(usize, &str, &str, Option<&str>)> = report
        .steps
        .iter()
        .map(|s| {
            (
                s.iteration,
                s.phase.as_str(),
                s.from.as_str(),
                s.chosen.as_deref(),
            )
        })
        .collect();
    let both = "CL_i~X1:linear + CL_i~X2:linear";
    assert_eq!(
        phases,
        [
            (1, "backward", "base", None),
            (2, "forward", "base", Some("CL_i~X1:linear")),
            (3, "backward", "CL_i~X1:linear", None),
            (4, "forward", "CL_i~X1:linear", Some("CL_i~X2:linear")),
            (5, "backward", both, Some("CL_i~X1:linear")),
            (6, "forward", "CL_i~X2:linear", None),
            (7, "backward", "CL_i~X2:linear", None),
        ]
    );
    // Iteration 2: Pearson's test of the effect on X1 is 40 * 6 / (1/8); X2 explains nothing of
    // the effect (it would explain most of the parameter) and is not queued.
    let forward = &report.steps[1];
    assert_eq!(forward.tests[0].group, "CL_i~X1");
    close(forward.tests[0].statistic.unwrap(), 1920.0, 1e-9);
    assert_eq!(forward.tests[0].df, Some((1, 6)));
    assert!(forward.tests[0].queued && forward.tests[0].p_value.unwrap() < 1e-6);
    assert!(forward.tests[1].statistic.unwrap().abs() < 1e-9);
    assert!(!forward.tests[1].queued && forward.tests[1].p_value.unwrap() > 0.99);
    assert_eq!(forward.candidates.len(), 1);
    assert_eq!(forward.candidates[0].delta_ofv, Some(20.0));
    close(forward.candidates[0].threshold, CHI_95, 1e-9);
    // Iteration 3: X1's backward test queues it, but removing it is the base, already left.
    let returned = &report.steps[2];
    assert!(returned.tests[0].queued);
    assert_eq!(returned.candidates[0].structure, "base");
    assert_eq!(
        returned.candidates[0].failure.as_deref(),
        Some("not tested: the search already left this model")
    );
    assert!(returned.candidates[0].delta_ofv.is_none());
    assert!(returned.candidates[0].threshold.is_nan());
    // Iteration 4: X2's test on the effect, 8 * 6 / (1/8).
    close(report.steps[3].tests[0].statistic.unwrap(), 384.0, 1e-9);
    // Iteration 5: beside X2, X1 explains nothing of the parameter (queued, p above 0.01); beside
    // X1, X2 explains nearly all of it (not queued). Removing X1 raises twice the objective by
    // one, below the 1% quantile: it goes.
    let backward = &report.steps[4];
    let tests: Vec<(&str, bool)> = backward
        .tests
        .iter()
        .map(|t| (t.group.as_str(), t.queued))
        .collect();
    assert_eq!(tests, [("CL_i~X1", true), ("CL_i~X2", false)]);
    assert_eq!(backward.tests[0].df, Some((1, 5)));
    assert!(backward.tests[0].p_value.unwrap() > 0.99);
    // 8 gained over a residual of 1/8 on 5 degrees of freedom.
    close(backward.tests[1].statistic.unwrap(), 320.0, 1e-9);
    assert_eq!(backward.candidates.len(), 1);
    let removal = &backward.candidates[0];
    assert_eq!(removal.change, "CL_i~X1:linear");
    assert_eq!(removal.structure, "CL_i~X2:linear");
    assert_eq!((removal.delta_ofv, removal.df), (Some(1.0), 1));
    close(removal.threshold, CHI_99, 1e-9);
    // Iteration 6: X1 is not queued (the samples carry nothing of it). Iteration 7: removing X2
    // is the base again.
    assert!(report.steps[5].candidates.is_empty());
    assert!(!report.steps[5].tests[0].queued);
    assert_eq!(
        report.steps[6].candidates[0].failure.as_deref(),
        Some("not tested: the search already left this model")
    );
    assert_eq!(
        report.stop,
        "a forward and a backward pass accepted nothing"
    );
    assert_eq!(report.selected.as_deref(), Some("CL_i~X2:linear"));
    assert_eq!(report.selected_structure, Some(vec![0, 1]));
    assert_eq!(report.selected_groups, ["CL_i~X2"]);
    assert_eq!(report.coefficient_labels, ["CL_i~X2:SCR2_1"]);
    assert_eq!(report.fit.as_ref().unwrap().value, 80.5);
    assert_eq!((report.fits, report.failed_fits), (4, 0));
    // Four structures, each fitted once from the model the step stood at.
    assert_eq!(
        calls,
        [
            (vec![0, 0], None, 200),
            (vec![1, 0], Some(vec![0, 0]), 200),
            (vec![1, 1], Some(vec![1, 0]), 200),
            (vec![0, 1], Some(vec![1, 1]), 200),
        ]
    );
    // One draw of samples per iteration, at the model it stood at, on the request's seed.
    assert_eq!(keys.len(), 7);
    for (k, (key, replicates, _)) in keys.iter().enumerate() {
        assert_eq!((key.seed, key.iteration, *replicates), (77, k + 1, 3));
    }
    assert_eq!(keys[4].2, vec![1, 1]);
    assert_eq!(keys[5].2, vec![0, 1]);

    // The same search where removing X1 costs 10, above the quantile: it stays, and the next
    // forward pass has nothing to add.
    let (kept, _, keys) = run(85.0);
    let removal = &kept.steps[4].candidates[0];
    assert_eq!(removal.delta_ofv, Some(10.0));
    assert_eq!(kept.steps[4].chosen, None);
    assert_eq!(kept.steps.len(), 6);
    assert!(kept.steps[5].tests.is_empty());
    assert_eq!(kept.selected.as_deref(), Some(both));
    assert_eq!(kept.fit.as_ref().unwrap().value, 80.0);
    assert_eq!(keys.len(), 6);
}

/// The SAMBA-like iteration under AIC: each parameter's groups minimize `N ln(RSS / N) + 2 k`
/// over every subset. A selection that returns to a model fitted before ends there without a
/// second fit of it, and the budget of models ends an iteration that has not settled.
#[test]
fn samba_like_stops_at_an_earlier_model_or_at_its_budget_of_models() {
    let run = |max_models: usize| {
        let backend = Backend::new(
            dictionary_of(&["X1", "X2"], &[]),
            values(&[(&[0, 0], Ok(100.0)), (&[1, 0], Ok(90.0))]),
        );
        // First the parameter carries X1; then nothing of either covariate.
        let sampling = Sampling::new(backend, |iteration| match iteration {
            1 => (zeros(), combine(&[(1.0, &A), (0.125, &C)])),
            _ => (zeros(), combine(&[(1.0, &C)])),
        });
        let request = search_request(json!({"method": "samba_like", "seed": 5,
                                            "criterion": "aic", "max_models": max_models}));
        let report = search(&sampling, &request, Some(1)).unwrap();
        (report, sampling.backend.calls())
    };
    let (report, calls) = run(20);
    assert!(report.failure.is_none());
    assert_eq!(report.steps.len(), 2);
    let first = &report.steps[0];
    assert_eq!(
        (first.phase.as_str(), first.from.as_str()),
        ("selection", "base")
    );
    let choice = &first.choices[0];
    assert_eq!(choice.individual_parameter, "CL_i");
    assert_eq!(choice.groups, ["CL_i~X1"]);
    assert_eq!((choice.models, choice.exhaustive), (4, true));
    // RSS of the chosen model is 8 / 64; one slope at AIC's penalty.
    close(choice.criterion, 8.0 * math::ln(0.125 / 8.0) + 2.0, 1e-12);
    assert_eq!(first.chosen.as_deref(), Some("CL_i~X1:linear"));
    assert_eq!(first.candidates[0].delta_ofv, Some(20.0));
    // The second selection chooses nothing: the base, an earlier model.
    let second = &report.steps[1];
    assert_eq!(second.from, "CL_i~X1:linear");
    assert!(second.choices[0].groups.is_empty());
    close(second.choices[0].criterion, 0.0, 1e-12);
    assert_eq!(second.candidates[0].structure, "base");
    assert_eq!(second.candidates[0].delta_ofv, Some(-20.0));
    assert_eq!(second.chosen.as_deref(), Some("base"));
    assert_eq!(report.stop, "the selection returned an earlier model");
    assert_eq!(report.selected.as_deref(), Some("base"));
    assert_eq!(report.selected_structure, Some(vec![0, 0]));
    assert!(report.selected_groups.is_empty() && report.coefficient_labels.is_empty());
    assert_eq!(report.fit.as_ref().unwrap().value, 100.0);
    assert_eq!((report.fits, report.failed_fits), (2, 0));
    // The base was fitted once.
    assert_eq!(
        calls,
        [(vec![0, 0], None, 200), (vec![1, 0], Some(vec![0, 0]), 200)]
    );

    // One model allowed: the first selection's model is fitted and the iteration is stopped.
    let (stopped, calls) = run(1);
    assert_eq!(stopped.steps.len(), 1);
    assert_eq!(stopped.stop, "not settled after 1 models");
    assert!(stopped.failure.is_none());
    assert_eq!(stopped.selected.as_deref(), Some("CL_i~X1:linear"));
    assert_eq!(stopped.fit.as_ref().unwrap().value, 90.0);
    assert_eq!(calls.len(), 2);
}

/// A subset of collinear groups has no linear model and is passed over, whether every subset is
/// scored or one group is moved at a time; of two groups with the same criterion the first is
/// kept. Under BIC the penalty is `ln N` per slope.
#[test]
fn samba_like_passes_over_subsets_with_no_linear_model() {
    let run = |exhaustive_below: usize| {
        let backend = Backend::new(
            dictionary_of(&["X1", "X2", "X3"], &[]),
            values(&[(&[0, 0, 0], Ok(100.0)), (&[1, 0, 0], Ok(90.0))]),
        );
        let sampling = Sampling::new(backend, |_| (zeros(), combine(&[(1.0, &A), (0.125, &C)])));
        let request = search_request(json!({"method": "samba_like", "seed": 5,
                                            "exhaustive_below": exhaustive_below}));
        search(&sampling, &request, Some(1)).unwrap()
    };
    let criterion = 8.0 * math::ln(0.125 / 8.0) + math::ln(8.0);
    // Every subset of three groups: eight models, those holding X1 and X3 together with no fit.
    let exhaustive = run(11);
    assert_eq!(exhaustive.steps.len(), 2);
    let choice = &exhaustive.steps[0].choices[0];
    assert_eq!(choice.groups, ["CL_i~X1"]);
    assert_eq!((choice.models, choice.exhaustive), (8, true));
    close(choice.criterion, criterion, 1e-12);
    assert_eq!(
        exhaustive.stop,
        "the selection returned the model it started from"
    );
    assert_eq!(exhaustive.selected.as_deref(), Some("CL_i~X1:linear"));
    assert!(exhaustive.steps[1].candidates.is_empty());
    assert_eq!(exhaustive.steps[1].chosen, None);
    // One group at a time from the empty model: the start, three additions (X1 kept over the
    // equal X3), then a removal, an addition and the collinear pair, none better.
    let greedy = run(3);
    let choice = &greedy.steps[0].choices[0];
    assert_eq!(choice.groups, ["CL_i~X1"]);
    assert_eq!((choice.models, choice.exhaustive), (7, false));
    close(choice.criterion, criterion, 1e-12);
    // From the model holding X1: its own score and three changes.
    let again = &greedy.steps[1].choices[0];
    assert_eq!(again.groups, ["CL_i~X1"]);
    assert_eq!((again.models, again.exhaustive), (4, false));
    assert_eq!(greedy.selected.as_deref(), Some("CL_i~X1:linear"));
    assert_eq!(greedy.fit.as_ref().unwrap().value, 90.0);
}

/// Forced groups are in every linear model of their parameter; where they are collinear no
/// model has a fit, and the search fails naming the parameter.
#[test]
fn samba_like_fails_by_name_where_no_linear_model_of_a_parameter_has_a_fit() {
    let backend = Backend::new(
        dictionary_of(&["X1", "X2", "X3"], &["CL_i~X1", "CL_i~X3"]),
        |_| Ok(50.0),
    );
    let sampling = Sampling::new(backend, |_| (zeros(), combine(&[(1.0, &A), (0.125, &C)])));
    let request = search_request(json!({"method": "samba_like", "seed": 5}));
    let error = search(&sampling, &request, Some(1))
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("no linear model of `CL_i` has a fit"),
        "{error}"
    );
    // The start was the forced-only structure.
    assert_eq!(sampling.backend.calls(), [(vec![1, 0, 1], None, 200)]);
}

/// Issue #365: the conventional COSSAC reads Monolix's replicate rule from the backend's
/// observation count, starts every fit from the base fit's values, fits at most its declared
/// number of candidates per pass, and reads one set of samples per model.
#[test]
fn the_conventional_cossac_reads_the_published_settings() {
    let effect_on_first = |_: usize| (zeros(), combine(&[(1.0, &A), (2.0, &B), (0.125, &C)]));
    let objective = |structure: &[usize]| match structure {
        [0, 0] => Ok(100.0),
        [1, 0] => Ok(99.0),
        [0, 1] => Ok(99.5),
        other => panic!("{other:?} was fitted"),
    };
    // The rule needs the observation count.
    let request = search_request(json!({"method": "cossac", "seed": 5}));
    let sampling = Sampling::new(
        Backend::new(dictionary_of(&["X1", "X2"], &[]), objective),
        effect_on_first,
    );
    let error = search(&sampling, &request, Some(1))
        .unwrap_err()
        .to_string();
    assert!(error.contains("`monolix` replicate rule"), "{error}");

    let run = |request: Value| {
        let mut backend = Backend::new(dictionary_of(&["X1", "X2"], &[]), objective);
        backend.observations = Some(2500);
        let sampling = Sampling::new(backend, effect_on_first);
        let report = search(&sampling, &search_request(request), Some(1)).unwrap();
        let keys = sampling.keys.lock().unwrap().clone();
        (report, sampling.backend.calls(), keys)
    };
    let (report, calls, keys) = run(json!({"method": "cossac", "seed": 5}));
    assert_eq!(report.method, "cossac");
    assert!(report.note.contains("no agreement with Monolix is claimed"));
    // Eight subjects, 2500 observations: max(62.5, 2) capped at ten; the reference rule agrees.
    assert_eq!(
        mantra_reference::covariate_search::monolix_replicates(N, 2500),
        10
    );
    assert!(keys.iter().all(|(_, replicates, _)| *replicates == 10));
    // Nothing is accepted, so the base model is sampled once for both passes.
    assert_eq!(keys.len(), 1);
    assert_eq!(report.steps.len(), 2);
    // Both groups are queued forward and fitted, each from the base values.
    assert_eq!(report.steps[1].candidates.len(), 2);
    assert!(calls.iter().all(|(_, from, _)| from.is_none()));
    assert!(report.selected_groups.is_empty());

    let (capped, calls, _) = run(
        json!({"method": "cossac", "seed": 5, "candidates_per_pass": 1,
                                        "start": "carried", "replicates": 3}),
    );
    assert_eq!(capped.steps[1].candidates.len(), 1);
    assert_eq!(capped.steps[1].tests.iter().filter(|t| t.queued).count(), 2);
    assert_eq!(calls.last().unwrap().1, Some(vec![0, 0]));

    for (bad, word) in [
        (
            json!({"method": "cossac", "seed": 5, "candidates_per_pass": 0}),
            "at least one candidate",
        ),
        (
            json!({"method": "cossac", "seed": 5, "replicates": 0}),
            "at least one replicate",
        ),
        (
            json!({"method": "cossac", "seed": 5, "forward_p": 1.5}),
            "forward_p",
        ),
        (
            json!({"method": "samba", "seed": 5, "max_models": 0}),
            "at least one model",
        ),
        (
            json!({"method": "covsamba", "seed": 5, "replicates": 0}),
            "at least one replicate",
        ),
    ] {
        let error = search_request(bad).validate().unwrap_err().to_string();
        assert!(error.contains(word), "{error}");
    }
}

/// A parameter without a random effect has no test: its groups are passed over by the
/// sample-based passes and selected stepwise afterwards, unless the request says to skip them.
/// SAMBA chooses nothing for such a parameter and keeps what it has.
#[test]
fn groups_of_a_parameter_without_a_random_effect_are_selected_stepwise() {
    let pairs = [("CL_i", "X1"), ("V_i", "X1"), ("V_i", "X2")];
    let run = |request: Value, forced: &[&str]| {
        let mut backend = Backend::new(dictionary_over(&pairs, forced), |structure: &[usize]| {
            // Volume's first group lowers the objective by 5 (10 on twice it), its second by
            // 0.5; clearance's by nothing.
            Ok(100.0 - 5.0 * structure[1] as f64 - 0.5 * structure[2] as f64)
        });
        backend.observations = Some(80);
        let mut sampling = Sampling::new(backend, |_| (zeros(), combine(&[(1.0, &C)])));
        sampling.fixed = vec![false, true];
        let report = search(&sampling, &search_request(request), Some(1)).unwrap();
        (report, sampling.backend.calls())
    };
    let (report, _) = run(json!({"method": "cossac", "seed": 9}), &[]);
    assert!(report.failure.is_none());
    // The forward pass tests clearance's group and names volume's two without a statistic.
    let forward = &report.steps[1];
    assert_eq!(forward.tests.len(), 3);
    assert!(forward.tests[0].p_value.is_some());
    assert!(forward.tests[1..]
        .iter()
        .all(|t| t.p_value.is_none() && !t.queued));
    let phases: Vec<&str> = report.steps.iter().map(|s| s.phase.as_str()).collect();
    assert_eq!(
        phases,
        [
            "backward",
            "forward",
            "forward_without_variability",
            "forward_without_variability",
            "backward_without_variability"
        ]
    );
    // The first stepwise pass fits both of volume's groups and adds the one that lowers the
    // objective most; the second finds the other below the threshold; the backward pass keeps
    // the one added (removing it raises twice the objective by 10, above 6.63).
    assert_eq!(report.steps[2].candidates.len(), 2);
    assert_eq!(report.steps[2].chosen.as_deref(), Some("V_i~X1:linear"));
    assert_eq!(report.steps[2].candidates[0].delta_ofv, Some(10.0));
    assert!(report.steps[3].chosen.is_none());
    assert!(report.steps[4].chosen.is_none());
    assert_eq!(report.steps[4].candidates[0].delta_ofv, Some(10.0));
    close(report.steps[4].candidates[0].threshold, CHI_99, 1e-9);
    assert_eq!(report.selected_groups, ["V_i~X1"]);
    assert!(report.stop.contains("selected stepwise"));

    let (skipped, calls) = run(
        json!({"method": "cossac", "seed": 9, "without_variability": "skip"}),
        &[],
    );
    assert!(skipped.selected_groups.is_empty());
    assert!(calls
        .iter()
        .all(|(structure, _, _)| structure[1..] == [0, 0]));
    assert_eq!(skipped.steps.len(), 2);

    // A loose forward threshold lets volume's weak group in (twice 0.5 against 0.455), and the
    // backward pass at 0.01 takes it out again as the smallest increase below its threshold.
    let (loose, _) = run(
        json!({"method": "cossac", "seed": 9, "forward_alpha": 0.5}),
        &[],
    );
    assert!(loose.failure.is_none(), "{:?}", loose.failure);
    let removed: Vec<_> = loose
        .steps
        .iter()
        .filter(|step| step.phase == "backward_without_variability")
        .filter_map(|step| step.chosen.clone())
        .collect();
    assert_eq!(removed, ["V_i~X2:linear"], "{:#?}", loose.steps);
    assert_eq!(loose.selected_groups, ["V_i~X1"]);

    // SAMBA: a forced volume group stays, nothing else is chosen for volume.
    let (samba, _) = run(json!({"method": "samba", "seed": 9}), &["V_i~X2"]);
    assert!(samba.failure.is_none());
    assert_eq!(samba.selected_groups, ["V_i~X2"]);
    assert!(samba.steps[0]
        .choices
        .iter()
        .all(|choice| choice.individual_parameter == "CL_i"));
}

/// SAMBA and covSAMBA are one procedure whose default replicates differ; each choice is the
/// subset an independent enumeration picks, and each test's p-value the reference's.
#[test]
fn samba_choices_and_the_tests_agree_with_the_independent_reference() {
    use mantra_reference::covariate_search as reference;
    // Clearance's samples carry X1 strongly, X2 weakly, and noise on C.
    let parameter = combine(&[(1.0, &A), (0.05, &B), (0.5, &C)]);
    let sampled = parameter.clone();
    let run = |method: &str| {
        let mut backend = Backend::new(dictionary_of(&["X1", "X2"], &[]), |_| Ok(1.0));
        backend.observations = Some(80);
        let sampled = sampled.clone();
        let sampling = Sampling::new(backend, move |_| (zeros(), sampled.clone()));
        let request = search_request(json!({"method": method, "seed": 3}));
        let report = search(&sampling, &request, Some(1)).unwrap();
        let keys = sampling.keys.lock().unwrap().clone();
        (report, keys)
    };
    let (samba, samba_keys) = run("samba");
    let (covsamba, covsamba_keys) = run("covsamba");
    assert_eq!(samba_keys[0].1, 1);
    assert_eq!(covsamba_keys[0].1, 10);
    assert_eq!(samba.steps, covsamba.steps);
    assert!(covsamba.note.contains("no published description"));
    assert!(!samba.note.contains("no published description"));
    let (chosen, criterion) = reference::best_subset(&parameter, &[&A, &B], math::ln(N as f64));
    assert_eq!(chosen, [0]);
    let choice = &samba.steps[0].choices[0];
    assert_eq!(choice.groups, ["CL_i~X1"]);
    close(choice.criterion, criterion, 1e-10);

    // The tests, on columns that are not orthogonal to each other.
    let x: Vec<f64> = (0..12).map(|i| ((i * 7 + 3) % 11) as f64 - 4.0).collect();
    let z: Vec<f64> = (0..12)
        .map(|i| ((i * 5 + 1) % 7) as f64 + 0.25 * x[i])
        .collect();
    let y: Vec<f64> = (0..12)
        .map(|i| 0.4 * x[i] - 0.3 * z[i] + ((i * 3 + 2) % 5) as f64)
        .collect();
    let pearson = added_columns_test(&y, &[], &[&x]).unwrap();
    close(pearson.p_value, reference::pearson_p_value(&x, &y), 1e-8);
    let partial = added_columns_test(&y, &[&x], &[&z]).unwrap();
    close(
        partial.p_value,
        reference::added_columns_p_value(&y, &[&x], &[&z]).unwrap(),
        1e-8,
    );
    // A three-level covariate's contrasts are the one-way analysis of variance.
    let labels: Vec<usize> = (0..12).map(|i| i % 3).collect();
    let contrast = |level: usize| -> Vec<f64> {
        labels
            .iter()
            .map(|l| f64::from(u8::from(*l == level)))
            .collect()
    };
    let (first, second) = (contrast(1), contrast(2));
    let anova = added_columns_test(&y, &[], &[&first, &second]).unwrap();
    close(
        anova.p_value,
        reference::one_way_anova_p_value(&y, &labels),
        1e-8,
    );
}

/// A backend whose objective is a sampled estimate gives each candidate the standard error of
/// its change, which the decision does not read.
#[test]
fn a_sampled_objective_carries_the_error_of_each_change() {
    let mut backend = Backend::new(dictionary_of(&["X1"], &[]), |structure: &[usize]| {
        Ok(100.0 - 3.0 * structure[0] as f64)
    });
    backend.observations = Some(80);
    backend.standard_error = Some(0.75);
    let sampling = Sampling::new(backend, |_| (zeros(), combine(&[(1.0, &A), (0.125, &C)])));
    let request = search_request(json!({"method": "cossac", "seed": 2}));
    let report = search(&sampling, &request, Some(1)).unwrap();
    let candidate = &report.steps[1].candidates[0];
    assert_eq!(candidate.delta_ofv, Some(6.0));
    close(
        candidate.delta_standard_error.unwrap(),
        2.0 * (2.0_f64 * 0.75 * 0.75).sqrt(),
        1e-12,
    );
    assert_eq!(report.selected_groups, ["CL_i~X1"]);
    assert!(report.note.contains("Monte Carlo estimate"));
}

/// Each stepwise alpha lies in (0, 1), and an SCM+ stage names only groups of the dictionary:
/// either is refused by name before anything is fitted.
#[test]
fn a_stepwise_alpha_outside_the_unit_interval_or_an_unknown_stage_group_is_refused() {
    let backend = Backend::new(dictionary_of(&["X1", "X2"], &[]), |_| Ok(0.0));
    for (name, value) in [
        ("forward_alpha", 0.0),
        ("forward_alpha", 1.0),
        ("backward_alpha", 0.0),
        ("backward_alpha", 2.0),
    ] {
        let error = stepwise(&backend, &stepwise_request(json!({name: value})), None)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains(&format!("a stepwise {name} lies in (0, 1), not {value}")),
            "{error}"
        );
    }
    assert!(backend.calls().is_empty());
    let request = stepwise_request(json!({"scm_plus": {"stages": [["CL_i~X1"], ["CL_i~X9"]]}}));
    let error = stepwise(&backend, &request, Some(1))
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("SCM+ stage group `CL_i~X9` is not in the dictionary"),
        "{error}"
    );
}

/// With every group either added or stashed, the forward scope is empty: SCM+ releases the
/// stash for its retest at once, which tests the stashed group from the model reached.
#[test]
fn scm_plus_retests_the_stash_when_the_reduced_scope_is_exhausted() {
    let backend = Backend::new(
        dictionary_of(&["X1", "X2"], &[]),
        values(&[
            (&[0, 0], Ok(100.0)),
            (&[1, 0], Ok(90.0)),
            (&[0, 1], Ok(99.9)),
            (&[1, 1], Ok(89.9)),
        ]),
    );
    let request = stepwise_request(json!({"scm_plus": {"reduce_after": "all"}}));
    let outcome = stepwise(&backend, &request, Some(1)).unwrap();
    let read: Vec<StepRead<'_>> = outcome
        .steps
        .iter()
        .map(|s| {
            (
                s.phase.as_str(),
                s.candidates.iter().map(|c| c.structure.as_str()).collect(),
                s.chosen.as_deref(),
                s.stashed.iter().map(String::as_str).collect(),
            )
        })
        .collect();
    let both = "CL_i~X1:linear + CL_i~X2:linear";
    assert_eq!(
        read,
        [
            // X2 gains 0.2 beside X1's 20: X1 is taken, X2 stashed.
            (
                "forward",
                vec!["CL_i~X1:linear", "CL_i~X2:linear"],
                Some("CL_i~X1:linear"),
                vec!["CL_i~X2"]
            ),
            // Nothing is left in scope; the retest tries X2 beside X1 and keeps nothing.
            ("forward_retest", vec![both], None, vec![]),
            ("backward", vec!["base"], None, vec![]),
        ]
    );
    assert_eq!(outcome.current, vec![1, 0]);
    assert_eq!(outcome.fit().unwrap().value, 90.0);
}

/// A forward step that chooses nothing in an SCM+ stage before the last moves to the next stage,
/// where the earlier stage's groups stay in scope beside the new ones.
#[test]
fn scm_plus_moves_to_the_next_stage_when_a_step_chooses_nothing() {
    let backend = Backend::new(
        dictionary_of(&["X1", "X2"], &[]),
        values(&[
            (&[0, 0], Ok(100.0)),
            (&[1, 0], Ok(99.5)),
            (&[0, 1], Ok(90.0)),
            (&[1, 1], Ok(89.5)),
        ]),
    );
    // A cutoff above X1's p-value (0.32) stashes nothing.
    let request = stepwise_request(json!({"scm_plus": {
        "stages": [["CL_i~X1"], ["CL_i~X2"]], "reduce_after": "all", "p_cutoff": 0.9}}));
    let outcome = stepwise(&backend, &request, Some(1)).unwrap();
    let read: Vec<(&str, Vec<&str>, Option<&str>)> = outcome
        .steps
        .iter()
        .map(|s| {
            (
                s.phase.as_str(),
                s.candidates.iter().map(|c| c.structure.as_str()).collect(),
                s.chosen.as_deref(),
            )
        })
        .collect();
    assert_eq!(
        read,
        [
            ("forward", vec!["CL_i~X1:linear"], None),
            (
                "forward",
                vec!["CL_i~X1:linear", "CL_i~X2:linear"],
                Some("CL_i~X2:linear")
            ),
            ("forward", vec!["CL_i~X1:linear + CL_i~X2:linear"], None),
            ("backward", vec!["base"], None),
        ]
    );
    assert!(outcome.steps.iter().all(|s| s.stashed.is_empty()));
    assert_eq!(outcome.current, vec![0, 1]);
}

/// A SAMBA-like selection whose model has no fit ends the search there, naming the model and
/// the backend's reason; a search that ends in a failure selects nothing.
#[test]
fn samba_like_stops_where_the_selected_model_has_no_fit() {
    let backend = Backend::new(
        dictionary_of(&["X1", "X2"], &[]),
        values(&[(&[0, 0], Ok(100.0)), (&[1, 0], Err("no optimum"))]),
    );
    let sampling = Sampling::new(backend, |_| (zeros(), combine(&[(1.0, &A), (0.125, &C)])));
    let request = search_request(json!({"method": "samba_like", "seed": 5, "criterion": "aic"}));
    let report = search(&sampling, &request, Some(1)).unwrap();
    assert_eq!(report.stop, "the selected model has no fit");
    assert_eq!(
        report.failure.as_deref(),
        Some("`CL_i~X1:linear` has no fit: no optimum")
    );
    assert_eq!(report.steps.len(), 1);
    let step = &report.steps[0];
    assert_eq!(step.choices[0].groups, ["CL_i~X1"]);
    assert_eq!(step.chosen, None);
    assert_eq!(step.candidates[0].failure.as_deref(), Some("no optimum"));
    assert!(report.selected.is_none() && report.selected_structure.is_none());
    assert!(report.selected_groups.is_empty() && report.fit.is_none());
    assert_eq!((report.fits, report.failed_fits), (2, 1));
}

/// Under `start: carried` the conventional COSSAC's stepwise pass over a parameter without a
/// random effect starts each fit from the model it stands at; under the default `base` from none.
#[test]
fn the_stepwise_pass_of_a_conventional_cossac_carries_its_start_where_declared() {
    let pairs = [("CL_i", "X1"), ("V_i", "X1"), ("V_i", "X2")];
    let run = |request: Value| {
        let mut backend = Backend::new(dictionary_over(&pairs, &[]), |structure: &[usize]| {
            Ok(100.0 - 5.0 * structure[1] as f64 - 0.5 * structure[2] as f64)
        });
        backend.observations = Some(80);
        let mut sampling = Sampling::new(backend, |_| (zeros(), combine(&[(1.0, &C)])));
        sampling.fixed = vec![false, true];
        let report = search(&sampling, &search_request(request), Some(1)).unwrap();
        (report, sampling.backend.calls())
    };
    let volume_fits = |calls: &[Call]| -> Vec<(Vec<usize>, Option<Vec<usize>>)> {
        calls
            .iter()
            .filter(|(structure, _, _)| structure[1..] != [0, 0])
            .map(|(structure, from, _)| (structure.clone(), from.clone()))
            .collect()
    };
    let (carried, calls) = run(json!({"method": "cossac", "seed": 9, "start": "carried"}));
    assert_eq!(carried.selected_groups, ["V_i~X1"]);
    assert_eq!(
        volume_fits(&calls),
        [
            (vec![0, 1, 0], Some(vec![0, 0, 0])),
            (vec![0, 0, 1], Some(vec![0, 0, 0])),
            (vec![0, 1, 1], Some(vec![0, 1, 0])),
        ]
    );
    let (base, calls) = run(json!({"method": "cossac", "seed": 9}));
    assert_eq!(base.selected_groups, carried.selected_groups);
    assert!(volume_fits(&calls).iter().all(|(_, from)| from.is_none()));
}

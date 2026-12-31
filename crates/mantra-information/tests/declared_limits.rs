//! Issue #51: the expected information of the reported records under declared lower limits, against
//! the exact marginal's by quadrature (`mantra_reference::reported_information`).

use mantra_data::{compile_events, load_event_document, EventKind, SegmentedPopulation};
use mantra_information::{
    expected_below_limit, laplace_expected_information_under_limits, largest_score_shift,
    monte_carlo_information_under_limits, resolve_limits, with_declared_limits, FlaggedDraws,
    LaplaceDraws, LaplaceInformationForm, LaplaceInformationUnderLimits, ObservationLimit,
    QUADRATURE_EXPECTED_UNDER_LIMITS,
};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_reference::frem_geometry::Jet2;
use mantra_reference::marginal_information::jet_left_censored_normal_loglik;
use mantra_reference::reported_information::{
    reference_reported_information, ReferenceReportedInformation, ReportedRecord,
};
use mantra_types::math;
use serde_json::{json, Value};

const TIMES: [f64; 2] = [1.0, 6.0];

/// `y_j = A + B t_j + eta + e_j`, `eta ~ N(0, omega^2)`: one subject, records at `times`.
#[derive(Clone, Copy)]
struct Line {
    a: f64,
    b: f64,
    /// The additive SD, or with `proportional` the coefficient of the prediction.
    sigma: f64,
    omega: f64,
    proportional: bool,
}

const LINE: Line = Line {
    a: 10.0,
    b: 0.5,
    sigma: 0.5,
    omega: 1.0,
    proportional: false,
};

fn events(times: &[f64]) -> SegmentedPopulation {
    let records: Vec<Value> = times
        .iter()
        .enumerate()
        .map(|(row, time)| {
            json!({"subject": "s", "time": time, "order": null, "source_row": row,
                   "kind": "observation", "value": 1000.0})
        })
        .collect();
    let document = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": records,
    });
    let loaded = load_event_document(&serde_json::to_vec(&document).unwrap()).unwrap();
    compile_events(&loaded.document.records).unwrap()
}

impl Line {
    fn plan(&self) -> ExecutableModelPlan {
        let mut package: Value = serde_json::from_slice(include_bytes!(
            "../../../validation/design_information/fixtures/lmm.model.json"
        ))
        .unwrap();
        let model = &mut package["scientific_model"];
        model["parameters"][0]["value"] = json!(self.a);
        model["parameters"][1]["value"] = json!(self.b);
        model["parameters"][2]["value"] = json!(self.sigma);
        model["random_effects"][0] = json!({
            "id": "IIV", "effects": ["ETA_A"], "covariance": [[self.omega * self.omega]]
        });
        model["individual_parameters"][1]["expression"] = json!({"op": "fixed", "id": "B"});
        if self.proportional {
            model["parameters"][2]["unit"]["symbol"] = json!("1");
            model["endpoints"][0]["likelihood"] =
                json!({"kind": "proportional_normal", "sigma_prop": "SIGMA_ADD"});
        }
        load_model_package(&serde_json::to_vec(&package).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap()
    }

    /// The exact marginal's, over production's coordinates `[A; B; ln sigma; ln omega]`.
    fn exact(&self, times: &[f64], limit: Option<f64>) -> ReferenceReportedInformation {
        let line = *self;
        let half_log_two_pi = 0.5 * math::ln(2.0 * std::f64::consts::PI);
        let density = |x: &[f64], reported: &[Option<f64>]| {
            let eta = Jet2::variable(4, 3, math::ln(line.omega)).exp().scale(x[0]);
            let level = Jet2::variable(4, 0, line.a).add(&eta);
            let log_sigma = Jet2::variable(4, 2, math::ln(line.sigma));
            let mut total = Jet2::constant(4, -0.5 * x[0] * x[0] - half_log_two_pi);
            for (time, value) in times.iter().zip(reported) {
                let mean = level.add(&Jet2::variable(4, 1, line.b).scale(*time));
                let log_sd = if line.proportional {
                    log_sigma.add(&mean.ln())
                } else {
                    log_sigma.clone()
                };
                let sd = log_sd.exp();
                total = total.add(&match value {
                    Some(y) => {
                        let z = mean.neg().add_constant(*y).div(&sd);
                        z.mul(&z)
                            .scale(-0.5)
                            .sub(&log_sd)
                            .add_constant(-half_log_two_pi)
                    }
                    None => jet_left_censored_normal_loglik(limit.unwrap(), &mean, &sd),
                });
            }
            total
        };
        let records: Vec<ReportedRecord> = times
            .iter()
            .map(|time| {
                let mean = self.a + self.b * time;
                let sigma = self.sigma * if self.proportional { mean } else { 1.0 };
                let spread = 7.0 * (self.omega * self.omega + sigma * sigma).sqrt();
                ReportedRecord {
                    limit,
                    support: (mean - spread, mean + spread),
                }
            })
            .collect();
        let exact = reference_reported_information(&density, 1, &records, 8, 24).unwrap();
        assert!((exact.probability - 1.0).abs() < 1e-5, "{exact:?}");
        assert!(exact.mean_score.iter().all(|s| s.abs() < 1e-3), "{exact:?}");
        exact
    }

    fn production(&self, times: &[f64], lloq: f64, draws: usize) -> LaplaceInformationUnderLimits {
        self.by_rule(times, lloq, draws, None)
    }

    fn by_rule(
        &self,
        times: &[f64],
        lloq: f64,
        draws: usize,
        nodes: Option<usize>,
    ) -> LaplaceInformationUnderLimits {
        let plan = self.plan();
        laplace_expected_information_under_limits(
            &plan,
            &slots(&plan, &events(times), lloq),
            &LaplaceDraws {
                virtual_subjects: draws,
                seed: 51,
                run_id: None,
            },
            0.0,
            FlaggedDraws::Fail,
            &RuntimePolicy::default(),
            LaplaceInformationForm::ScoreOuterProduct,
            nodes,
        )
        .unwrap()
    }
}

fn slots(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    lloq: f64,
) -> SegmentedPopulation {
    with_declared_limits(
        plan,
        population,
        &resolve_limits(plan, &[limit(lloq)], None).unwrap(),
    )
    .unwrap()
}

fn limit(lloq: f64) -> ObservationLimit {
    ObservationLimit {
        endpoint: None,
        lloq,
        unit: "mg".into(),
    }
}

/// `reported` is the exact information within its Monte Carlo error and `bias` of its scale.
fn assert_is(found: &LaplaceInformationUnderLimits, exact: &[Vec<f64>], bias: f64, what: &str) {
    let of = &found.reported;
    assert!(of.failures.is_empty(), "{what}: {:?}", of.failures);
    let (values, error) = (
        of.score.as_ref().unwrap(),
        of.score_standard_error.as_ref().unwrap(),
    );
    for (a, row) in values.iter().enumerate() {
        for (b, value) in row.iter().enumerate() {
            let scale = (exact[a][a] * exact[b][b]).sqrt();
            assert!(
                (value - exact[a][b]).abs() <= 4.5 * error[a][b] + bias * scale,
                "{what} [{}, {}]: {value} vs {} (MC SE {})",
                of.parameters[a],
                of.parameters[b],
                exact[a][b],
                error[a][b]
            );
        }
    }
    let (mean, error) = (
        of.mean_score.as_ref().unwrap(),
        of.mean_score_standard_error.as_ref().unwrap(),
    );
    for (a, (mean, error)) in mean.iter().zip(error).enumerate() {
        assert!(
            mean.abs() <= 4.5 * error + bias * exact[a][a].sqrt(),
            "{what}: mean score {mean} (MC SE {error})"
        );
    }
    mantra_model::cholesky(&[
        vec![values[0][0], values[0][2]],
        vec![values[2][0], values[2][2]],
    ])
    .unwrap_or_else(|e| panic!("{what}: {e}"));
}

/// One record with a random effect small beside the error, where the Laplace term is exact to
/// rounding: a scalar Gaussian, with a constant and with a parameter-dependent variance, at about
/// 0, 16, 50 and 84 percent below the limit.
#[test]
fn a_scalar_gaussian_has_the_exact_information_of_what_is_reported() {
    for proportional in [false, true] {
        let line = Line {
            sigma: if proportional { 0.05 } else { 0.5 },
            omega: 0.02,
            proportional,
            ..LINE
        };
        let mean = line.a + line.b;
        let sd = line.sigma * if proportional { mean } else { 1.0 };
        let mut last = f64::INFINITY;
        for z in [-6.0, -1.0, 0.0, 1.0] {
            let exact = line.exact(&TIMES[..1], Some(mean + z * sd));
            let found = line.production(&TIMES[..1], mean + z * sd, 4000);
            let what = format!("proportional {proportional}, z {z}");
            assert_is(&found, &exact.information, 0.005, &what);
            let below = &found.below_limit[0];
            assert!(
                (below.expected_fraction - exact.below[0]).abs()
                    <= 4.5 * below.standard_error + 1e-6,
                "{what}: {below:?}"
            );
            let reported = found.reported.score.as_ref().unwrap()[0][0];
            let every = found.every_value_reported.score.as_ref().unwrap()[0][0];
            if z == -6.0 {
                assert_eq!(
                    found.reported.score, found.every_value_reported.score,
                    "no draw is below a limit six SDs down"
                );
            } else {
                assert!(reported < every, "{what}: {reported} {every}");
            }
            assert!(reported <= last, "{what}: less is reported");
            last = reported;
        }
    }
}

/// Two records that share a random effect twice the error's size. The information of the subject's
/// joint reported history is not the sum of its records' own, which is what a censored weight in a
/// per-record formula would give.
#[test]
fn correlated_records_are_scored_as_one_history() {
    let limit = 11.5;
    let joint = LINE.exact(&TIMES, Some(limit)).information;
    let naive = TIMES
        .iter()
        .map(|time| LINE.exact(&[*time], Some(limit)).information[0][0])
        .sum::<f64>();
    let found = LINE.production(&TIMES, limit, 4000);
    // The Laplace term is an approximation where an effect meets a censored record; the exact
    // marginal's information is held to a tenth, as `validation/laplace_information` found it.
    assert_is(&found, &joint, 0.1, "two records");
    let (value, error) = (
        found.reported.score.as_ref().unwrap()[0][0],
        found.reported.score_standard_error.as_ref().unwrap()[0][0],
    );
    assert!(
        naive - value > 0.3 * joint[0][0] + 4.5 * error,
        "the records' own sum to {naive}, the history has {value}"
    );
    // Both estimators read one template: the score outer product of independent replicates.
    let plan = LINE.plan();
    let template = slots(&plan, &events(&TIMES), limit);
    let policy = RuntimePolicy::default();
    for uneven in [0, 7] {
        let error = monte_carlo_information_under_limits(&plan, &template, &policy, uneven, 7);
        let error = error.unwrap_err().to_string();
        assert!(
            error.contains("samples must be a positive multiple of 8"),
            "{error}"
        );
    }
    let batched = monte_carlo_information_under_limits(&plan, &template, &policy, 4000, 7).unwrap();
    let other = batched.information.values[0][0];
    assert_eq!(batched.information.failed_subject_draws, 0);
    assert!(
        (other - value).abs() < 6.5 * error,
        "{other} vs {value} (MC SE {error})"
    );
}

/// Every estimate is the same bits at one, two and eight threads.
#[test]
fn estimates_do_not_depend_on_the_thread_count() {
    let plan = LINE.plan();
    let template = slots(&plan, &events(&TIMES), 11.5);
    let draws = LaplaceDraws {
        virtual_subjects: 40,
        seed: 3,
        run_id: None,
    };
    let at = |threads, nodes| {
        let policy = RuntimePolicy {
            num_threads: Some(threads),
            ..RuntimePolicy::default()
        };
        let laplace = laplace_expected_information_under_limits(
            &plan,
            &template,
            &draws,
            0.3,
            FlaggedDraws::Fail,
            &policy,
            LaplaceInformationForm::ExpectedObservedHessian,
            nodes,
        )
        .unwrap();
        (
            laplace.reported.hessian,
            laplace.below_limit,
            monte_carlo_information_under_limits(&plan, &template, &policy, 40, 3)
                .unwrap()
                .batches,
        )
    };
    for nodes in [None, Some(5)] {
        let one = at(1, nodes);
        assert_eq!(one, at(2, nodes));
        assert_eq!(one, at(8, nodes));
    }
}

/// A limit is a declaration that the records are held to, never one read off them.
#[test]
fn a_limit_that_is_not_the_records_rule_is_refused_by_name() {
    let plan = LINE.plan();
    let resolve = |limits: &[ObservationLimit]| resolve_limits(&plan, limits, None);
    for (limits, why) in [
        (vec![], "at least one"),
        (vec![limit(5.0), limit(6.0)], "more than one"),
        (
            vec![ObservationLimit {
                unit: String::new(),
                ..limit(5.0)
            }],
            "no unit",
        ),
        (vec![limit(-1.0)], "limit"),
        (
            vec![ObservationLimit {
                endpoint: Some("OTHER".into()),
                ..limit(5.0)
            }],
            "OTHER",
        ),
    ] {
        let error = resolve(&limits).unwrap_err().to_string();
        assert!(error.contains(why), "{error}");
    }
    let error = resolve_limits(&plan, &[limit(5.0)], Some("ng/mL"))
        .unwrap_err()
        .to_string();
    assert!(error.contains("never converted"), "{error}");

    let population = events(&TIMES);
    let limits = resolve(&[limit(5.0)]).unwrap();
    let censored_at = |lloq| {
        let mut population = population.clone();
        population.subjects[0].events[0].event = EventKind::left_censored(lloq);
        population
    };
    assert!(with_declared_limits(&plan, &censored_at(5.0), &limits).is_ok());
    let error = with_declared_limits(&plan, &censored_at(4.0), &limits)
        .unwrap_err()
        .to_string();
    assert!(error.contains("source row 0"), "{error}");
    let mut below = population.clone();
    below.subjects[0].events[1].event = EventKind::Observation { value: 2.0 };
    let error = with_declared_limits(&plan, &below, &limits)
        .unwrap_err()
        .to_string();
    assert!(error.contains("below the declared limit"), "{error}");
    // Missing records stay missing.
    let mut missing = population.clone();
    missing.subjects[0].events[1].event = EventKind::MissingObservation;
    let template = with_declared_limits(&plan, &missing, &limits).unwrap();
    assert!(matches!(
        template.subjects[0].events[1].event,
        EventKind::MissingObservation
    ));
    let draws = LaplaceDraws {
        virtual_subjects: 4,
        seed: 1,
        run_id: None,
    };
    let below = expected_below_limit(&plan, &template, &draws, &RuntimePolicy::default()).unwrap();
    assert!(below.iter().all(|row| row.records == 1), "{below:?}");
}

/// One precise record, half of them below the limit: what is known of a censored subject's effect is
/// one-sided, and the Laplace scores have a mean. Their outer product overstates the information
/// about the level by a quarter; quadrature gives it.
#[test]
fn quadrature_gives_the_information_a_one_sided_history_has() {
    let line = Line { sigma: 0.2, ..LINE };
    let (times, limit) = (&TIMES[..1], line.a + line.b);
    let exact = line.exact(times, Some(limit)).information[0][0];
    let at = |nodes| {
        let found = line.by_rule(times, limit, 20_000, nodes);
        let mean = &found.reported.mean_score.as_ref().unwrap()[0];
        let error = &found.reported.mean_score_standard_error.as_ref().unwrap()[0];
        let information = found.reported.score.as_ref().unwrap()[0][0];
        (information / exact, mean / error, found.operator)
    };
    let (laplace, z, operator) = at(None);
    assert!(laplace > 1.15 && z.abs() > 8.0, "{laplace}, {z}");
    assert_eq!(
        operator,
        "laplace_expected_information_under_declared_limits"
    );
    let (quadrature, z, operator) = at(Some(15));
    assert!(
        (quadrature - 1.0).abs() < 0.03 && z.abs() < 4.0,
        "{quadrature}, {z}"
    );
    assert_eq!(operator, QUADRATURE_EXPECTED_UNDER_LIMITS);
    let error = laplace_expected_information_under_limits(
        &line.plan(),
        &slots(&line.plan(), &events(times), limit),
        &LaplaceDraws {
            virtual_subjects: 4,
            seed: 1,
            run_id: None,
        },
        0.3,
        FlaggedDraws::Fail,
        &RuntimePolicy::default(),
        LaplaceInformationForm::ScoreOuterProduct,
        Some(1),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("at least 2"), "{error}");
}

/// The shift is `M^-1 E[s]` in standard errors, with the sign of the estimate's own move.
#[test]
fn a_score_shift_is_in_the_estimates_own_standard_errors() {
    let names = ["a".to_string(), "b".to_string()];
    let information = [vec![4.0, 0.0], vec![0.0, 25.0]];
    let covariance = [vec![0.04, 0.0], vec![0.0, 0.25]];
    let shift = largest_score_shift(&names, &information, &[-1.0, 0.5], &covariance).unwrap();
    assert_eq!(shift.coordinate, "a");
    assert!((shift.standard_errors - 0.5).abs() < 1e-14, "{shift:?}");
    assert!((shift.monte_carlo_error - 0.1).abs() < 1e-14, "{shift:?}");
    assert!(shift.is_material());
    let noisy = [vec![0.25, 0.0], vec![0.0, 0.25]];
    let shift = largest_score_shift(&names, &information, &[-1.0, 0.5], &noisy).unwrap();
    assert!(
        !shift.is_material(),
        "not resolved from its error: {shift:?}"
    );
    let singular = [vec![1.0, 1.0], vec![1.0, 1.0]];
    assert!(largest_score_shift(&names, &singular, &[0.0, 0.0], &noisy).is_err());
}

/// A population of subjects the Laplace term fails on is named by what a fit's report reads, and one
/// whose records are nearly all above the limit is not.
#[test]
fn a_biased_score_is_found_in_a_population() {
    let line = Line { sigma: 0.2, ..LINE };
    let plan = line.plan();
    let shift = |limit: f64| {
        let one = events(&TIMES).subjects.remove(0);
        let subjects: Vec<_> = (0..60)
            .map(|i| {
                let mut subject = one.clone();
                subject.subject = mantra_types::SubjectId(format!("s{i:02}"));
                for event in &mut subject.events {
                    event.subject = subject.subject.clone();
                }
                subject
            })
            .collect();
        let population = SegmentedPopulation {
            total_records: 120,
            subjects,
            declarations: Default::default(),
        };
        let template = slots(&plan, &population, limit);
        monte_carlo_information_under_limits(&plan, &template, &RuntimePolicy::default(), 64, 11)
            .unwrap()
            .largest_score_shift()
            .unwrap()
    };
    let (rare, common) = (shift(8.5), shift(13.0));
    assert!(!rare.is_material(), "{rare:?}");
    assert!(common.is_material(), "{common:?}");
}

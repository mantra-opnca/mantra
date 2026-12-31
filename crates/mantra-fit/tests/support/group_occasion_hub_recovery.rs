//! Shared support for issue #81 axis 1 item C, phase C-xii: the exact closed-form cross-check for
//! the group+occasion combination — the direct group+occasion sibling of
//! `support/group_hub_recovery.rs`'s own `group_linear_ramp_plan`/`exact_group_reference`, one
//! random-effect tier deeper: a `generic_ode` ramp linear in `[eta; kappa_occasion; kappa_group]`
//! with additive-normal residual, so the marginal likelihood stays exactly Gaussian, cross-checked
//! against `mantra_reference::marginal_likelihood::reference_gaussian_marginal_loglik` with a
//! block-diagonal `G = diag(sigma_group^2, omega^2, pi^2, ..., pi^2, omega^2, pi^2, ..., pi^2, ...)`
//! (one `sigma_group^2` hub, then per member one `omega^2` and `K` copies of `pi^2`).
//!
//! Unlike `group_hub_recovery.rs`'s own `group_linear_design` (which hand-derives and cross-checks
//! `d(prediction)/d(kappa_group)` and `d(prediction)/d(eta)` against a closed-form `mean`),
//! `group_occasion_linear_design` reads `d(prediction)/d(kappa_occasion_k)` directly off the
//! kernel's own unit-perturbation response rather than hand-deriving its own closed form: a
//! per-occasion kappa's contribution to state carries forward at a fixed offset past its own
//! occasion boundary (frozen, not growing), which is straightforward to state but not worth
//! re-deriving by hand when a unit probe against the (deterministic, occasion-aware) kernel is
//! exact for a genuinely linear model regardless — the same reasoning `eta`/`kappa_group`'s own
//! columns already rely on implicitly (a probe at `1.0`, not a finite-difference epsilon, is exact
//! for an affine function). The `eta`/`kappa_group` columns keep their hand-derived cross-check
//! unchanged, so the *new* per-occasion-kappa machinery is the only piece not independently
//! validated against a hand-written closed form — a legitimate, disclosed difference in method,
//! not a shortcut: the guarantee (probing an affine function at a unit step recovers its exact
//! partial derivative) is already what the eta/kappa_group cross-check itself is built on.

#![allow(dead_code)]
use mantra_types::math;

use std::collections::BTreeMap;

use mantra_data::{DoseAdministration, EventKind, EventRecord, SegmentedPopulation, SubjectEvents};
use mantra_engine::group_membership::resolve_group_membership;
use mantra_engine::occasion_execution::simulate_subject_occasion_aware_with_period_and_group;
use mantra_engine::occasions::{build_subject_schedule, build_subject_schedules_with_period};
use mantra_information::population_group_occasion_laplace_nll_closure;
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, RuntimePolicy,
};
use mantra_types::SubjectId;
use serde_json::json;

/// A `generic_ode` ramp linear in `[eta; kappa_occasion; kappa_group]` with additive-normal
/// residual, a single `Occasion` block (`trigger: dose`, one occasion per dose — mirroring
/// `group_occasion_recovery.rs`'s own truth model), and a single, unparented `Group` block on a
/// declared `SITE` categorical covariate: `dA/dt = RATE_i = RATE + ETA_RATE + KAPPA_OCC +
/// KAPPA_GROUP`, so `A(t)` is exactly linear in every one of those three random effects.
pub fn group_occasion_linear_ramp_plan(
    omega: f64,
    pi: f64,
    sigma_group: f64,
    sigma_add: f64,
) -> ExecutableModelPlan {
    let package = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "group-occasion-hub-exact-linear-ramp",
            "parameters": [
                {"id": "RATE", "value": 0.5, "unit": {"symbol": "mg/h"}, "domain": "real", "role": "structural"},
                {"id": "SIGMA", "value": sigma_add, "unit": {"symbol": "mg"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_RATE"], "covariance": [[omega * omega]]},
                {"id": "IOV", "effects": ["KAPPA_OCC"], "covariance": [[pi * pi]],
                 "level": {"occasion": {"trigger": {"kind": "dose"}, "sharing": {"mode": "independent"},
                           "before_first_boundary": "join_first"}}},
                {"id": "IOG", "effects": ["KAPPA_GROUP"], "covariance": [[sigma_group * sigma_group]],
                 "level": {"group": {"covariate": "SITE"}}}
            ],
            "individual_parameters": [
                {"id": "RATE_i", "unit": {"symbol": "mg/h"}, "expression": {"op": "add", "args": [
                    {"op": "fixed", "id": "RATE"},
                    {"op": "random_effect", "id": "ETA_RATE"},
                    {"op": "random_effect", "id": "KAPPA_OCC"},
                    {"op": "random_effect", "id": "KAPPA_GROUP"}
                ]}}
            ],
            "components": [
                {"kind": "generic_ode", "id": "PK", "compartments": ["Central"],
                 "derivatives": [{"op": "individual", "id": "RATE_i"}],
                 "dosing": {"mode": "direct", "dose_compartment": "Central"}}
            ],
            "endpoints": [
                {"id": "DV", "component": "PK", "prediction": {"compartment": {"id": "Central"}},
                 "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA"}}
            ]
        },
        "data_bindings": [],
        "capability_requirements": [],
        "extensions": {}
    });
    load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// One member's own events: a `SITE` covariate declaration and `doses` IV doses of 5 mg, 24h
/// apart, each followed by observations at +6h/+20h — bit-for-bit
/// `support::group_hub_recovery::group_linear_subject`'s own construction (an occasion block on
/// top only changes how the *model* interprets these same dose events, not the events themselves:
/// `trigger: dose` starts one new occasion per dose automatically).
fn group_occasion_linear_subject(name: &str, site: &str, doses: usize) -> SubjectEvents {
    let mut events = Vec::new();
    events.push(EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId(name.into()),
        time: 0.0,
        order: Some(-1),
        source_row: 0,
        event: EventKind::CovariateValue {
            covariate: "SITE".into(),
            value: Some(mantra_data::SeriesValue::Level(site.into())),
            missing: None,
        },
    });
    for d in 0..doses {
        let time = 24.0 * d as f64;
        events.push(EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId(name.into()),
            time,
            order: None,
            source_row: events.len(),
            event: EventKind::Dose {
                administration: DoseAdministration::Iv,
                amount: Some(5.0),
                rate: None,
                duration: None,
                lag: None,
                bioavailability: None,
                tags: Default::default(),
            },
        });
        for offset in [6.0, 20.0] {
            let row = events.len();
            events.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId(name.into()),
                time: time + offset,
                order: None,
                source_row: row,
                event: EventKind::Observation { value: 0.0 },
            });
        }
    }
    SubjectEvents {
        subject: SubjectId(name.into()),
        events,
    }
}

pub struct GroupOccasionExactOracleResult {
    pub reference_nll: f64,
    pub laplace_nll: f64,
    pub design_matrix_max_abs_kernel_mismatch: f64,
    /// The linear plan and the data the two values are of.
    pub plan: ExecutableModelPlan,
    pub population: SegmentedPopulation,
}

struct Rng(u64);
impl Rng {
    fn normal(&mut self) -> f64 {
        let mut next = || {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            (x >> 11) as f64 / (1_u64 << 53) as f64
        };
        let (u1, u2) = (next().max(1e-12), next());
        (-2.0 * math::ln(u1)).sqrt() * math::cos(2.0 * std::f64::consts::PI * u2)
    }
}

struct GroupOccasionLinearDesign {
    y: Vec<f64>,
    mean: Vec<f64>,
    z: Vec<Vec<f64>>,
}

/// One group's exact-linear design over `[kappa_group; (eta_0, kappa_occ_0,0..0,K-1); (eta_1,
/// kappa_occ_1,0..1,K-1); ...]` (width `1 + m*(1 + k)`) — see the module doc for why the
/// `kappa_occ` columns are read directly off the kernel's own unit-perturbation response rather
/// than a hand-derived closed form, while `eta`/`kappa_group` keep their hand-derived cross-check.
#[allow(clippy::needless_range_loop)]
fn group_occasion_linear_design(
    plan: &ExecutableModelPlan,
    members: &[&SubjectEvents],
    doses: usize,
    max_design_check: &mut f64,
) -> GroupOccasionLinearDesign {
    let k = doses;
    let m = members.len();
    let rule = &plan
        .occasion_block
        .as_ref()
        .unwrap()
        .observed_rule("test")
        .unwrap();
    let solver = GenericOdeSolverPolicy::default();
    let (mut y, mut mean, mut z) = (Vec::new(), Vec::new(), Vec::new());
    for (member_index, subject) in members.iter().enumerate() {
        let schedule = build_subject_schedule(rule, subject).unwrap();
        assert_eq!(schedule.group_count(), k);
        let at = |latent: &[f64], group: &[f64]| -> Vec<f64> {
            simulate_subject_occasion_aware_with_period_and_group(
                plan, subject, &schedule, None, latent, group, solver,
            )
            .unwrap()
            .into_iter()
            .map(|p| p.prediction)
            .collect()
        };
        let zero_latent = vec![0.0; 1 + k];
        let zero_group = [0.0];
        let base = at(&zero_latent, &zero_group);
        let with_group = at(&zero_latent, &[1.0]);
        let mut with_eta_latent = zero_latent.clone();
        with_eta_latent[0] = 1.0;
        let with_eta = at(&with_eta_latent, &zero_group);
        let with_kappa: Vec<Vec<f64>> = (0..k)
            .map(|occasion| {
                let mut latent = zero_latent.clone();
                latent[1 + occasion] = 1.0;
                at(&latent, &zero_group)
            })
            .collect();

        let mut row_index = 0;
        for event in &subject.events {
            if let EventKind::Observation { value } = event.event {
                let t = event.time;
                let doses_so_far = (0..k).filter(|d| 24.0 * *d as f64 <= t).count() as f64;
                y.push(value);
                mean.push(5.0 * doses_so_far + 0.5 * t);
                *max_design_check =
                    max_design_check.max((base[row_index] - mean.last().unwrap()).abs());
                *max_design_check =
                    max_design_check.max((with_group[row_index] - base[row_index] - t).abs());
                *max_design_check =
                    max_design_check.max((with_eta[row_index] - base[row_index] - t).abs());
                let mut row = vec![t];
                for i in 0..m {
                    row.push(if i == member_index { t } else { 0.0 });
                    for occasion in 0..k {
                        let contribution = if i == member_index {
                            with_kappa[occasion][row_index] - base[row_index]
                        } else {
                            0.0
                        };
                        row.push(contribution);
                    }
                }
                z.push(row);
                row_index += 1;
            }
        }
    }
    GroupOccasionLinearDesign { y, mean, z }
}

/// The exact control: builds every group's own `Z`/`G`, compares the sum over groups against the
/// production `joint_laplace` value from `population_group_occasion_laplace_nll_closure` — exact
/// here because the model is linear, mirroring `group_hub_recovery::exact_group_reference` one
/// random-effect tier deeper.
pub fn exact_group_occasion_reference(
    omega: f64,
    pi: f64,
    sigma_group: f64,
    sigma_add: f64,
    groups: usize,
    members_per_group: usize,
) -> GroupOccasionExactOracleResult {
    const DOSES: usize = 3;
    let plan = group_occasion_linear_ramp_plan(omega, pi, sigma_group, sigma_add);
    let mut subjects = Vec::new();
    for g in 0..groups {
        let site = format!("S{g}");
        for member in 0..members_per_group {
            subjects.push(group_occasion_linear_subject(
                &format!("g{g}m{member}"),
                &site,
                DOSES,
            ));
        }
    }
    let total_records = subjects.iter().map(|s| s.events.len()).sum();
    let mut population = SegmentedPopulation {
        subjects,
        total_records,
        declarations: mantra_data::EventDeclarations {
            covariates: vec![mantra_data::CovariateDeclaration {
                id: "SITE".into(),
                value: mantra_data::DeclaredValueType::Categorical {
                    levels: (0..groups).map(|g| format!("S{g}")).collect(),
                },
                missingness: mantra_data::MissingnessDeclaration::Forbidden,
            }],
            ..mantra_data::EventDeclarations::default()
        },
    };

    // Simulate a fixed, reproducible latent draw per group/member/occasion (not a stochastic
    // replicate — this checks agreement at declared variance components, not recovery).
    let mut rng = Rng(0xC0FF_EE00_ABCD_EF01_u64);
    let membership =
        resolve_group_membership(&plan, &population).expect("group membership resolves");
    let mut groups_by_label: BTreeMap<String, Vec<SubjectId>> = BTreeMap::new();
    for (subject, path) in &membership.subject_group_path {
        groups_by_label
            .entry(path[0].clone())
            .or_default()
            .push(subject.clone());
    }
    let mut latent: BTreeMap<SubjectId, (f64, f64, Vec<f64>)> = BTreeMap::new();
    for member_ids in groups_by_label.values() {
        let kappa_g = sigma_group * rng.normal();
        for id in member_ids {
            let eta_i = omega * rng.normal();
            let kappa_occ: Vec<f64> = (0..DOSES).map(|_| pi * rng.normal()).collect();
            latent.insert(id.clone(), (kappa_g, eta_i, kappa_occ));
        }
    }
    let rule = &plan
        .occasion_block
        .as_ref()
        .unwrap()
        .observed_rule("test")
        .unwrap();
    for subject in &mut population.subjects {
        let (kappa_g, eta_i, kappa_occ) = latent[&subject.subject].clone();
        let schedule = build_subject_schedule(rule, subject).unwrap();
        let mut latent_vec = vec![eta_i];
        latent_vec.extend(kappa_occ.iter().copied());
        let predictions = simulate_subject_occasion_aware_with_period_and_group(
            &plan,
            subject,
            &schedule,
            None,
            &latent_vec,
            &[kappa_g],
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let mut predicted = predictions.into_iter();
        for event in &mut subject.events {
            if let EventKind::Observation { value } = &mut event.event {
                *value = predicted.next().unwrap().prediction + sigma_add * rng.normal();
            }
        }
    }

    let mut max_design_check = 0.0_f64;
    let mut reference_nll = 0.0;
    for member_ids in groups_by_label.values() {
        let members: Vec<&SubjectEvents> = member_ids
            .iter()
            .map(|id| {
                population
                    .subjects
                    .iter()
                    .find(|s| &s.subject == id)
                    .expect(
                        "resolve_group_membership only names subjects present in the population",
                    )
            })
            .collect();
        let design = group_occasion_linear_design(&plan, &members, DOSES, &mut max_design_check);
        let m = members.len();
        let width = 1 + m * (1 + DOSES);
        let mut g = vec![vec![0.0; width]; width];
        g[0][0] = sigma_group * sigma_group;
        let mut idx = 1;
        for _ in 0..m {
            g[idx][idx] = omega * omega;
            idx += 1;
            for _ in 0..DOSES {
                g[idx][idx] = pi * pi;
                idx += 1;
            }
        }
        reference_nll += -mantra_reference::marginal_likelihood::reference_gaussian_marginal_loglik(
            &design.y,
            &design.mean,
            &vec![sigma_add * sigma_add; design.y.len()],
            &design.z,
            &g,
        );
    }

    let closure = population_group_occasion_laplace_nll_closure(
        &plan,
        &population,
        &RuntimePolicy::default(),
        1e-4,
        None,
    )
    .expect("the production group+occasion closure evaluates on the exact-linear scenario");

    GroupOccasionExactOracleResult {
        reference_nll,
        laplace_nll: closure.objective,
        design_matrix_max_abs_kernel_mismatch: max_design_check,
        plan,
        population,
    }
}

/// A `generic_ode` ramp linear in `[eta; kappa_occasion; kappa_period; kappa_group]` with
/// additive-normal residual (issue #81 axis 1 item C, phase C-xiv): the group+occasion+period
/// *triple* sibling of [`group_occasion_linear_ramp_plan`], one random-effect tier deeper still. A
/// `Period` block (`trigger: dose`) is nested inside the `Occasion` block (`trigger: dose,
/// every_nth: 2`), exactly `nested_period_recovery.rs`'s own convention, so occasion and period
/// boundaries genuinely differ: `dA/dt = RATE_i = RATE + ETA_RATE + KAPPA_OCC + KAPPA_PERIOD +
/// KAPPA_GROUP`.
pub fn group_occasion_period_linear_ramp_plan(
    omega: f64,
    pi: f64,
    rho: f64,
    sigma_group: f64,
    sigma_add: f64,
) -> ExecutableModelPlan {
    let package = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "group-occasion-period-hub-exact-linear-ramp",
            "parameters": [
                {"id": "RATE", "value": 0.5, "unit": {"symbol": "mg/h"}, "domain": "real", "role": "structural"},
                {"id": "SIGMA", "value": sigma_add, "unit": {"symbol": "mg"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_RATE"], "covariance": [[omega * omega]]},
                {"id": "IOV", "effects": ["KAPPA_OCC"], "covariance": [[pi * pi]],
                 "level": {"occasion": {"trigger": {"kind": "dose", "every_nth": 2}, "sharing": {"mode": "independent"},
                           "before_first_boundary": "own_occasion"}}},
                {"id": "IOP", "effects": ["KAPPA_PERIOD"], "covariance": [[rho * rho]],
                 "level": {"period": {"trigger": {"kind": "dose"}, "sharing": {"mode": "independent"},
                           "before_first_boundary": "own_occasion"}}},
                {"id": "IOG", "effects": ["KAPPA_GROUP"], "covariance": [[sigma_group * sigma_group]],
                 "level": {"group": {"covariate": "SITE"}}}
            ],
            "individual_parameters": [
                {"id": "RATE_i", "unit": {"symbol": "mg/h"}, "expression": {"op": "add", "args": [
                    {"op": "fixed", "id": "RATE"},
                    {"op": "random_effect", "id": "ETA_RATE"},
                    {"op": "random_effect", "id": "KAPPA_OCC"},
                    {"op": "random_effect", "id": "KAPPA_PERIOD"},
                    {"op": "random_effect", "id": "KAPPA_GROUP"}
                ]}}
            ],
            "components": [
                {"kind": "generic_ode", "id": "PK", "compartments": ["Central"],
                 "derivatives": [{"op": "individual", "id": "RATE_i"}],
                 "dosing": {"mode": "direct", "dose_compartment": "Central"}}
            ],
            "endpoints": [
                {"id": "DV", "component": "PK", "prediction": {"compartment": {"id": "Central"}},
                 "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA"}}
            ]
        },
        "data_bindings": [],
        "capability_requirements": [],
        "extensions": {}
    });
    load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

pub struct GroupOccasionPeriodExactOracleResult {
    pub reference_nll: f64,
    pub laplace_nll: f64,
    pub design_matrix_max_abs_kernel_mismatch: f64,
    pub plan: ExecutableModelPlan,
    pub population: SegmentedPopulation,
}

struct GroupOccasionPeriodLinearDesign {
    y: Vec<f64>,
    mean: Vec<f64>,
    z: Vec<Vec<f64>>,
}

/// One group's exact-linear design over `[kappa_group; (eta_0, kappa_occ_0..K-1,
/// kappa_period_0..M-1); (eta_1, ...); ...]` — [`group_occasion_linear_design`]'s own sibling, one
/// random-effect tier deeper: each member's own period columns are appended after its occasion
/// columns, in exactly the order `simulate_subject_occasion_aware_with_period_and_group`'s own
/// `latent = [eta; kappa_occasion_0..K-1; kappa_period_0..M-1]` layout expects
/// (`group_occasion_execution::member_latent_width`'s own formula). `K`/`M` are read directly off
/// the first member's own resolved schedule rather than computed analytically from `doses` and
/// `every_nth` (every member shares an identical dosing schedule in this fixture, asserted below,
/// so one member's counts apply to all). Reuses the same "probe the kernel at a unit step" method
/// the occasion columns already use (see the module doc): a period kappa's own contribution to
/// state is frozen-not-growing past its own boundary exactly like an occasion kappa's, so no new
/// closed-form derivation is needed for the new columns.
#[allow(clippy::needless_range_loop)]
fn group_occasion_period_linear_design(
    plan: &ExecutableModelPlan,
    members: &[&SubjectEvents],
    doses: usize,
    max_design_check: &mut f64,
) -> (GroupOccasionPeriodLinearDesign, usize, usize) {
    let m = members.len();
    let solver = GenericOdeSolverPolicy::default();

    // Resolve every member's own schedule up front (needed to size every row identically before
    // any row is built) and confirm every member shares the identical occasion/period counts —
    // true by construction (every member follows `group_occasion_linear_subject`'s identical dose
    // schedule), asserted rather than assumed.
    let schedules: Vec<_> = members
        .iter()
        .map(|subject| {
            let (schedule, period_schedule) = build_subject_schedules_with_period(plan, subject)
                .expect("occasion+period schedule resolves");
            let period_schedule = period_schedule.expect("plan declares a period-level block");
            (schedule, period_schedule)
        })
        .collect();
    let k = schedules[0].0.group_count();
    let m_periods = schedules[0].1.group_count();
    for (schedule, period_schedule) in &schedules {
        assert_eq!(
            schedule.group_count(),
            k,
            "every member shares one occasion count"
        );
        assert_eq!(
            period_schedule.group_count(),
            m_periods,
            "every member shares one period count"
        );
    }

    let (mut y, mut mean, mut z) = (Vec::new(), Vec::new(), Vec::new());
    for (member_index, subject) in members.iter().enumerate() {
        let (schedule, period_schedule) = &schedules[member_index];
        let at = |latent: &[f64], group: &[f64]| -> Vec<f64> {
            simulate_subject_occasion_aware_with_period_and_group(
                plan,
                subject,
                schedule,
                Some(period_schedule),
                latent,
                group,
                solver,
            )
            .unwrap()
            .into_iter()
            .map(|p| p.prediction)
            .collect()
        };
        let latent_width = 1 + k + m_periods;
        let zero_latent = vec![0.0; latent_width];
        let zero_group = [0.0];
        let base = at(&zero_latent, &zero_group);
        let with_group = at(&zero_latent, &[1.0]);
        let mut with_eta_latent = zero_latent.clone();
        with_eta_latent[0] = 1.0;
        let with_eta = at(&with_eta_latent, &zero_group);
        let with_kappa: Vec<Vec<f64>> = (0..k)
            .map(|occasion| {
                let mut latent = zero_latent.clone();
                latent[1 + occasion] = 1.0;
                at(&latent, &zero_group)
            })
            .collect();
        let with_rho: Vec<Vec<f64>> = (0..m_periods)
            .map(|period| {
                let mut latent = zero_latent.clone();
                latent[1 + k + period] = 1.0;
                at(&latent, &zero_group)
            })
            .collect();

        let mut row_index = 0;
        for event in &subject.events {
            if let EventKind::Observation { value } = event.event {
                let t = event.time;
                let doses_so_far = (0..doses).filter(|d| 24.0 * *d as f64 <= t).count() as f64;
                y.push(value);
                mean.push(5.0 * doses_so_far + 0.5 * t);
                *max_design_check =
                    max_design_check.max((base[row_index] - mean.last().unwrap()).abs());
                *max_design_check =
                    max_design_check.max((with_group[row_index] - base[row_index] - t).abs());
                *max_design_check =
                    max_design_check.max((with_eta[row_index] - base[row_index] - t).abs());
                let mut row = vec![t];
                for i in 0..m {
                    row.push(if i == member_index { t } else { 0.0 });
                    for occasion in 0..k {
                        let contribution = if i == member_index {
                            with_kappa[occasion][row_index] - base[row_index]
                        } else {
                            0.0
                        };
                        row.push(contribution);
                    }
                    for period in 0..m_periods {
                        let contribution = if i == member_index {
                            with_rho[period][row_index] - base[row_index]
                        } else {
                            0.0
                        };
                        row.push(contribution);
                    }
                }
                z.push(row);
                row_index += 1;
            }
        }
    }
    (GroupOccasionPeriodLinearDesign { y, mean, z }, k, m_periods)
}

/// The exact control for the group+occasion+period triple: builds every group's own `Z`/`G`,
/// compares the sum over groups against the production `joint_laplace` value from
/// `population_group_occasion_laplace_nll_closure` — exact here because the model is linear,
/// mirroring [`exact_group_occasion_reference`] one random-effect tier deeper. This is the "genuine
/// group+occasion+period triple recovery/oracle check" `group_occasion_information.rs`'s own
/// module doc names as a known gap (its `Rho` sandwich was previously exercised by dimension only)
/// — this oracle exercises it for real, at declared variance components.
pub fn exact_group_occasion_period_reference(
    omega: f64,
    pi: f64,
    rho: f64,
    sigma_group: f64,
    sigma_add: f64,
    groups: usize,
    members_per_group: usize,
) -> GroupOccasionPeriodExactOracleResult {
    const DOSES: usize = 4; // occasion every_nth:2 -> 2 occasions; period trigger:dose -> 4 periods
    let plan = group_occasion_period_linear_ramp_plan(omega, pi, rho, sigma_group, sigma_add);
    let mut subjects = Vec::new();
    for g in 0..groups {
        let site = format!("S{g}");
        for member in 0..members_per_group {
            subjects.push(group_occasion_linear_subject(
                &format!("g{g}m{member}"),
                &site,
                DOSES,
            ));
        }
    }
    let total_records = subjects.iter().map(|s| s.events.len()).sum();
    let mut population = SegmentedPopulation {
        subjects,
        total_records,
        declarations: mantra_data::EventDeclarations {
            covariates: vec![mantra_data::CovariateDeclaration {
                id: "SITE".into(),
                value: mantra_data::DeclaredValueType::Categorical {
                    levels: (0..groups).map(|g| format!("S{g}")).collect(),
                },
                missingness: mantra_data::MissingnessDeclaration::Forbidden,
            }],
            ..mantra_data::EventDeclarations::default()
        },
    };

    // Simulate a fixed, reproducible latent draw per group/member/occasion/period (not a
    // stochastic replicate — this checks agreement at declared variance components, not recovery).
    let mut rng = Rng(0xC0FF_EE00_ABCD_EF02_u64);
    let membership =
        resolve_group_membership(&plan, &population).expect("group membership resolves");
    let mut groups_by_label: BTreeMap<String, Vec<SubjectId>> = BTreeMap::new();
    for (subject, path) in &membership.subject_group_path {
        groups_by_label
            .entry(path[0].clone())
            .or_default()
            .push(subject.clone());
    }
    let mut latent: BTreeMap<SubjectId, (f64, f64, Vec<f64>, Vec<f64>)> = BTreeMap::new();
    // Occasion/period counts are read from the first subject's own schedule once, since every
    // subject shares an identical dosing schedule in this fixture.
    let (probe_schedule, probe_period_schedule) =
        build_subject_schedules_with_period(&plan, &population.subjects[0])
            .expect("occasion+period schedule resolves");
    let k = probe_schedule.group_count();
    let m_periods = probe_period_schedule
        .expect("plan declares a period-level block")
        .group_count();
    for member_ids in groups_by_label.values() {
        let kappa_g = sigma_group * rng.normal();
        for id in member_ids {
            let eta_i = omega * rng.normal();
            let kappa_occ: Vec<f64> = (0..k).map(|_| pi * rng.normal()).collect();
            let kappa_period: Vec<f64> = (0..m_periods).map(|_| rho * rng.normal()).collect();
            latent.insert(id.clone(), (kappa_g, eta_i, kappa_occ, kappa_period));
        }
    }
    for subject in &mut population.subjects {
        let (kappa_g, eta_i, kappa_occ, kappa_period) = latent[&subject.subject].clone();
        let (schedule, period_schedule) = build_subject_schedules_with_period(&plan, subject)
            .expect("occasion+period schedule resolves");
        let period_schedule = period_schedule.expect("plan declares a period-level block");
        let mut latent_vec = vec![eta_i];
        latent_vec.extend(kappa_occ.iter().copied());
        latent_vec.extend(kappa_period.iter().copied());
        let predictions = simulate_subject_occasion_aware_with_period_and_group(
            &plan,
            subject,
            &schedule,
            Some(&period_schedule),
            &latent_vec,
            &[kappa_g],
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let mut predicted = predictions.into_iter();
        for event in &mut subject.events {
            if let EventKind::Observation { value } = &mut event.event {
                *value = predicted.next().unwrap().prediction + sigma_add * rng.normal();
            }
        }
    }

    let mut max_design_check = 0.0_f64;
    let mut reference_nll = 0.0;
    for member_ids in groups_by_label.values() {
        let members: Vec<&SubjectEvents> = member_ids
            .iter()
            .map(|id| {
                population
                    .subjects
                    .iter()
                    .find(|s| &s.subject == id)
                    .expect(
                        "resolve_group_membership only names subjects present in the population",
                    )
            })
            .collect();
        let (design, k, m_periods) =
            group_occasion_period_linear_design(&plan, &members, DOSES, &mut max_design_check);
        let m = members.len();
        let width = 1 + m * (1 + k + m_periods);
        let mut g = vec![vec![0.0; width]; width];
        g[0][0] = sigma_group * sigma_group;
        let mut idx = 1;
        for _ in 0..m {
            g[idx][idx] = omega * omega;
            idx += 1;
            for _ in 0..k {
                g[idx][idx] = pi * pi;
                idx += 1;
            }
            for _ in 0..m_periods {
                g[idx][idx] = rho * rho;
                idx += 1;
            }
        }
        reference_nll += -mantra_reference::marginal_likelihood::reference_gaussian_marginal_loglik(
            &design.y,
            &design.mean,
            &vec![sigma_add * sigma_add; design.y.len()],
            &design.z,
            &g,
        );
    }

    let closure = population_group_occasion_laplace_nll_closure(
        &plan,
        &population,
        &RuntimePolicy::default(),
        1e-4,
        None,
    )
    .expect("the production group+occasion closure evaluates on the exact-linear scenario");

    GroupOccasionPeriodExactOracleResult {
        reference_nll,
        laplace_nll: closure.objective,
        design_matrix_max_abs_kernel_mismatch: max_design_check,
        plan,
        population,
    }
}

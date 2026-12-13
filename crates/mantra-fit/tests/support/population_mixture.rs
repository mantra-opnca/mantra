//! Shared `population_mixture` generator and model builders for `validation/population_mixture/`
//! (issue #175).
//!
//! This is a **separate, from-scratch copy** of the fixture `crates/mantra-fit/src/rtr.rs`'s own
//! inline `#[cfg(test)]` module builds (`mixture_recovery_fixture`/
//! `mixture_truth_population_with_slow_count`), not a promotion of it: `tests/*.rs` integration
//! tests are a different compilation unit from `src/`, so nothing in that module — `pub(crate)` or
//! not — is reachable from here. The two copies share the same truth constants (`CL_SLOW=2.0`,
//! `CL_FAST=8.0`, `TRUE_V=20.0`, `TRUE_KA=1.2`) by convention; a change to one's generative model
//! should be checked against the other's inline tests in `rtr.rs`.

#![allow(dead_code)]
use mantra_types::math;

use mantra_data::{
    compile_events, DoseAdministration, EventKind, EventRecord, SegmentedPopulation,
};
use mantra_fit::{
    fit_with_optimizer, FitConfig, FitResult, IterationRejectionReason, OptimizerKind,
};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_types::SubjectId;
use serde_json::{json, Value};

/// True typical clearance for the "slow" class.
pub const CL_SLOW: f64 = 2.0;
/// True typical clearance for the "fast" class.
pub const CL_FAST: f64 = 8.0;
pub const TRUE_V: f64 = 20.0;
pub const TRUE_KA: f64 = 1.2;

/// A 2-class oral one-compartment `population_mixture` model: `CL_i` picks between the two real,
/// independently fittable fixed parameters `CL_SLOW`/`CL_FAST` by mixture class (via
/// `mixture_condition`); `V`, `Ka`, both residual scales and the 3x3 Omega are shared between the
/// classes and start at (or near) their generative values, but nothing is held: every one of them
/// is estimated along with the two class-typical clearances. `cl_slow_initial`/`cl_fast_initial`
/// are the fitter's own starting iterate.
pub fn two_class_mixture_model(
    cl_slow_initial: f64,
    cl_fast_initial: f64,
    weights: Value,
) -> ExecutableModelPlan {
    let mut document: Value = serde_json::from_slice(include_bytes!(
        "../../../../validation/population_mixture/fixtures/two_class_recovery.model.json"
    ))
    .unwrap();
    document["scientific_model"]["parameters"][0]["value"] = json!(cl_slow_initial);
    document["scientific_model"]["parameters"][1]["value"] = json!(cl_fast_initial);
    document["scientific_model"]["population_mixture"]["weights"] = weights;
    load_model_package(serde_json::to_vec(&document).unwrap().as_slice())
        .unwrap()
        .package
        .scientific_model
        .compile()
        .unwrap()
}

/// The **naive control**: the same oral one-compartment structure, but a single shared `CL` with
/// no `population_mixture` at all — what an analyst who missed the two-class structure would fit.
/// Every parameter is estimated here too. With one log-normal clearance for two classes at
/// `CL_SLOW`/`CL_FAST`, its optimum is the classes' geometric mean with the class gap absorbed
/// into the `ETA_CL` variance ([`NAIVE_EXPECTED_CL`], [`NAIVE_EXPECTED_OMEGA_CL`]); the other two
/// variances have almost nothing to explain on this data, so that optimum sits where Omega is
/// nearly singular (issue #272).
pub fn naive_one_class_model(cl_initial: f64) -> ExecutableModelPlan {
    let mut document: Value = serde_json::from_slice(include_bytes!(
        "../../../../validation/population_mixture/fixtures/two_class_recovery_naive.model.json"
    ))
    .unwrap();
    document["scientific_model"]["parameters"][0]["value"] = json!(cl_initial);
    load_model_package(serde_json::to_vec(&document).unwrap().as_slice())
        .unwrap()
        .package
        .scientific_model
        .compile()
        .unwrap()
}

fn dose(subject: &str, row: usize, amount: f64) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId(subject.to_owned()),
        time: 0.0,
        order: Some(0),
        source_row: row,
        event: EventKind::Dose {
            administration: DoseAdministration::Extravascular,
            amount: Some(amount),
            rate: None,
            duration: None,
            lag: None,
            bioavailability: None,
            tags: Default::default(),
        },
    }
}

fn observation(subject: &str, row: usize, time: f64, value: f64) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId(subject.to_owned()),
        time,
        order: None,
        source_row: row,
        event: EventKind::Observation { value },
    }
}

/// Deterministic closed-form one-compartment-oral data for 10 subjects: the first `slow_count` (of
/// 10) are generated under `CL_SLOW`, the rest under `CL_FAST`, at small fixed per-subject etas and
/// a small fixed additive perturbation (noiseless observations would drive the residual scale to a
/// degenerate near-zero optimum). Mirrors `rtr.rs`'s own `mixture_truth_population_with_slow_count`
/// generative model exactly (same truth constants, same etas/noise table) so the two suites'
/// numbers are directly comparable, even though the code is not shared.
pub fn truth_population(slow_count: usize) -> SegmentedPopulation {
    let dose_amount = 100.0;
    let times = [1.0, 2.0, 4.0, 8.0, 12.0];
    let etas: [(f64, f64, f64); 10] = [
        (-0.10, 0.05, -0.05),
        (0.05, -0.05, 0.05),
        (-0.05, 0.10, 0.00),
        (0.10, -0.05, -0.05),
        (0.00, 0.05, 0.05),
        (-0.05, -0.05, 0.05),
        (0.05, 0.10, -0.05),
        (-0.10, 0.00, 0.05),
        (0.10, 0.05, 0.00),
        (0.00, -0.05, -0.05),
    ];
    let noise_units = [-0.6, 0.3, 0.5, -0.3, 0.2];
    let mut records = Vec::new();
    let mut source_row = 0;
    for (subject_index, (eta_cl, eta_v, eta_ka)) in etas.iter().enumerate() {
        let subject = format!("subject-{subject_index:02}");
        let cl_typical = if subject_index < slow_count {
            CL_SLOW
        } else {
            CL_FAST
        };
        let cl_i = cl_typical * math::exp(*eta_cl);
        let v_i = TRUE_V * math::exp(*eta_v);
        let ka_i = TRUE_KA * math::exp(*eta_ka);
        let k = cl_i / v_i;
        records.push(dose(&subject, source_row, dose_amount));
        source_row += 1;
        for (time_index, time) in times.iter().enumerate() {
            let prediction = (dose_amount * ka_i) / (v_i * (ka_i - k))
                * (math::exp(-k * time) - math::exp(-ka_i * time));
            let noise = noise_units[(subject_index * times.len() + time_index) % noise_units.len()];
            records.push(observation(
                &subject,
                source_row,
                *time,
                (prediction + 0.05 * prediction.abs() * noise).max(0.01),
            ));
            source_row += 1;
        }
    }
    compile_events(&records).unwrap()
}

/// The 50/50-split truth population (5 slow, 5 fast) used for class-typical-value recovery.
pub fn balanced_truth_population() -> SegmentedPopulation {
    truth_population(5)
}

pub fn fit(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    optimizer: OptimizerKind,
    max_iterations: usize,
) -> FitResult {
    let config = FitConfig {
        max_iterations,
        ..FitConfig::default()
    };
    fit_with_optimizer(
        optimizer,
        plan,
        population,
        &RuntimePolicy::default(),
        &config,
    )
    .expect("the fit runs")
}

/// Where a single log-normal clearance lands on a balanced two-class population: the geometric
/// mean of the class-typical values, since `ln CL_i` is then symmetric about its logarithm.
pub const NAIVE_EXPECTED_CL: f64 = 4.0;
/// The `ETA_CL` variance that single clearance needs: each class sits `ln 2` from the geometric
/// mean on the log scale, so the between-class part alone is `(ln 2)^2`.
pub const NAIVE_EXPECTED_OMEGA_CL: f64 = std::f64::consts::LN_2 * std::f64::consts::LN_2;
/// The control's declared tolerances (issue #272), shared by the heavy test and stated again in
/// `validation/scripts/plot_population_mixture.py`: the fitted clearance within 0.1 of the
/// geometric mean (the start, 5.0, and the two points the control stalled at before the fix,
/// 4.47 and 4.87, are all outside it) and the fitted `ETA_CL` variance within 10% of `(ln 2)^2`.
pub const NAIVE_CL_TOLERANCE: f64 = 0.1;
pub const NAIVE_OMEGA_CL_RELATIVE_TOLERANCE: f64 = 0.1;

/// How a fit ended, read off its result and its trace, for the evidence tables: nothing here is
/// recomputed by the fitter. `termination` is the fitter's own `converged` split by the test that
/// set it (the metric gradient norm under the default tolerance, else the objective plateau), or,
/// for a fit that did not converge, the reason its last trace entry gives, else the budget.
pub fn fit_summary(result: &FitResult, max_iterations: usize) -> Value {
    let last = result.iterations.last();
    let rejected = result
        .iterations
        .iter()
        .filter(|entry| entry.rejection_reason.is_some())
        .count();
    let termination = if result.converged {
        if last.is_some_and(|e| e.gradient_norm < FitConfig::default().gradient_tolerance) {
            "gradient_tolerance"
        } else {
            "objective_plateau"
        }
    } else if result.stopped_at_noise_floor {
        "objective_resolution"
    } else if last.and_then(|e| e.rejection_reason)
        == Some(IterationRejectionReason::TrustRegionCollapsed)
    {
        "trust_region_collapsed"
    } else if result.iterations.len() >= max_iterations {
        "iteration_budget"
    } else {
        "stopped"
    };
    let omega = &result.model.random_effects[0].covariance;
    let mut eigenvalues = mantra_manifolds::symmetric_eigenvalues(omega).unwrap();
    eigenvalues.sort_by(|a, b| a.partial_cmp(b).unwrap());
    json!({
        "converged": result.converged,
        "termination": termination,
        "objective": result.objective,
        "iterations": result.iterations.len(),
        "max_iterations": max_iterations,
        "rejected_steps": rejected,
        "final_gradient_norm": last.map(|e| e.gradient_norm),
        "final_trust_region_radius": last.and_then(|e| e.trust_region_radius),
        "omega_cl": omega[0][0],
        "omega_min_eigenvalue": eigenvalues[0],
        "omega_eigenvalue_ratio": eigenvalues[eigenvalues.len() - 1] / eigenvalues[0],
        "boundary_diagnostics": result.boundary_diagnostics,
    })
}

pub fn fixed_value(result: &FitResult, id: &str) -> f64 {
    result
        .model
        .parameters
        .iter()
        .find(|p| p.id.0 == id)
        .unwrap_or_else(|| panic!("fitted model has no parameter {id}"))
        .value
}

// ---- Study I (Krzyzanski 2026, `refs/Krzyzanski-2026-Mixture.pdf`) ---------------------------
//
// MANTRA has no NONMEM and does not reproduce FOCE/IMP/SAEM as named. This reproduces the paper's
// *qualitative* comparison — N-cohort mixture discretization vs. continuous-Omega estimation,
// dense vs. sparse data — substituting MANTRA's own default continuous-Omega `Rtr` population fit
// for the paper's NONMEM reference methods. See `validation/population_mixture/README.md` for the
// full disclaimer; do not describe this as NONMEM/FOCEI-compatible anywhere.

/// True typical clearance (paper's `theta_CL`, Table 1).
pub const STUDY1_TRUE_CL: f64 = 0.3;
/// True typical volume (paper's `theta_V`).
pub const STUDY1_TRUE_V: f64 = 3.0;
/// True log-scale IIV SD for CL (paper's `omega_CL`, `omega_CL^2 = 0.04`).
pub const STUDY1_TRUE_OMEGA_CL: f64 = 0.2;
/// True log-scale IIV SD for V (paper's `omega_V`, `omega_V^2 = 0.09`).
pub const STUDY1_TRUE_OMEGA_V: f64 = 0.3;
/// True proportional residual coefficient of variation (paper's `CV`).
pub const STUDY1_TRUE_CV: f64 = 0.1;
pub const STUDY1_DOSE: f64 = 100.0;
pub const STUDY1_TIMES: [f64; 5] = [1.0, 2.0, 4.0, 8.0, 16.0];
pub const STUDY1_SUBJECTS: usize = 20;

/// A plain xorshift + Box-Muller RNG, so the generated data owe nothing to production code (same
/// rationale as `tests/support/mbma.rs`'s own `Rng`, duplicated here rather than shared since the
/// two support modules are independent).
pub struct Rng(pub u64);

impl Rng {
    pub fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
    }

    pub fn normal(&mut self) -> f64 {
        let (u1, u2) = (self.uniform(), self.uniform());
        (-2.0 * math::ln(u1)).sqrt() * math::cos(2.0 * std::f64::consts::PI * u2)
    }
}

fn iv_dose(subject: &str, row: usize, amount: f64) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId(subject.to_owned()),
        time: 0.0,
        order: Some(0),
        source_row: row,
        event: EventKind::Dose {
            administration: DoseAdministration::Iv,
            amount: Some(amount),
            rate: None,
            duration: None,
            lag: None,
            bioavailability: None,
            tags: Default::default(),
        },
    }
}

/// One replicate's dense and sparse datasets — the sparse one is literally the subset of the dense
/// one's own draws that survives at each subject's single assigned timepoint, matching the paper's
/// own construction ("sparse dataset consisted of one observation per subject... selected from the
/// dense dataset") rather than an independently redrawn sample.
pub struct Study1Replicate {
    pub dense: SegmentedPopulation,
    pub sparse: SegmentedPopulation,
    /// A single population mixing both sampling densities within one dataset (issue #175): the
    /// first half of `STUDY1_SUBJECTS` (by the same seeded per-subject `cl_i`/`v_i` draw as
    /// `dense`/`sparse`) at the full dense grid, the second half at exactly 1 observation each —
    /// between `dense`'s 100 total observations and `sparse`'s 20, at 60. Complements the existing
    /// all-dense-vs-all-sparse comparison with a single, realistically heterogeneous design, rather
    /// than two separately-sampled populations run side by side.
    pub mixed: SegmentedPopulation,
}

/// Draws one replicate: `STUDY1_SUBJECTS` subjects, `CL_i`/`V_i` lognormal around the true typical
/// values with the true `omega`s, IV bolus of `STUDY1_DOSE`, observed at `STUDY1_TIMES` with
/// proportional `STUDY1_TRUE_CV` noise. The sparse dataset keeps exactly one observation per
/// subject, with each of the 5 times shared by 4 of the 20 subjects (`subject_index / 4` selects
/// the kept time index) — the paper's exact sparse design. `mixed` is a third filtered view of the
/// identical per-subject draws (no separate RNG pull): subjects `0..STUDY1_SUBJECTS/2` keep every
/// dense observation, subjects `STUDY1_SUBJECTS/2..STUDY1_SUBJECTS` keep exactly one each, round-
/// robin across the 5 times (`(subject_index - STUDY1_SUBJECTS/2) / 2` selects the kept time
/// index — 2 subjects per time among the 10 sparse-side subjects, the same round-robin
/// construction as the all-sparse design's own `subject_index / 4` among its 20).
pub fn generate_study1_replicate(seed: u64) -> Study1Replicate {
    let mut rng = Rng(seed);
    let mut dense_records = Vec::new();
    let mut sparse_records = Vec::new();
    let mut mixed_records = Vec::new();
    let mut row = 0;
    let mixed_dense_cutoff = STUDY1_SUBJECTS / 2;
    for subject_index in 0..STUDY1_SUBJECTS {
        let subject = format!("study1-{subject_index:02}");
        let cl_i = STUDY1_TRUE_CL * math::exp(STUDY1_TRUE_OMEGA_CL * rng.normal());
        let v_i = STUDY1_TRUE_V * math::exp(STUDY1_TRUE_OMEGA_V * rng.normal());
        dense_records.push(iv_dose(&subject, row, STUDY1_DOSE));
        sparse_records.push(iv_dose(&subject, row, STUDY1_DOSE));
        mixed_records.push(iv_dose(&subject, row, STUDY1_DOSE));
        row += 1;
        let sparse_time_index = subject_index / 4;
        let mixed_is_dense = subject_index < mixed_dense_cutoff;
        // Only meaningful (and only evaluated below) when `!mixed_is_dense`; `checked_sub` avoids
        // an underflow panic from computing it unconditionally for a dense-side subject.
        let mixed_time_index = subject_index
            .checked_sub(mixed_dense_cutoff)
            .map(|offset| offset / 2);
        for (time_index, &time) in STUDY1_TIMES.iter().enumerate() {
            let prediction = (STUDY1_DOSE / v_i) * math::exp(-cl_i / v_i * time);
            let observed = (prediction * (1.0 + STUDY1_TRUE_CV * rng.normal())).max(1e-4);
            dense_records.push(observation(&subject, row, time, observed));
            if time_index == sparse_time_index {
                sparse_records.push(observation(&subject, row, time, observed));
            }
            if mixed_is_dense || mixed_time_index == Some(time_index) {
                mixed_records.push(observation(&subject, row, time, observed));
            }
            row += 1;
        }
    }
    Study1Replicate {
        dense: compile_events(&dense_records).unwrap(),
        sparse: compile_events(&sparse_records).unwrap(),
        mixed: compile_events(&mixed_records).unwrap(),
    }
}

/// The paper's own "1-cohort" baseline: naive pooled data, no between-subject variability at all
/// (every subject shares one `CL`/`V`, with only the proportional residual explaining the spread).
/// **Not** built via `gauss_hermite_cohort` at `n = 1`: jointly discretizing *two* parameters
/// (`LOG_CL`, `LOG_V`) at order 1 each would produce exactly `1 x 1 = 1` class, and
/// `population_mixture` requires at least 2 (`check_structure`) — the paper's own 1-cohort model is
/// genuinely a different (simpler, non-mixture) structure, not a degenerate case of the N-cohort
/// mechanism, despite `nodes_and_weights(1)` collapsing to a single trivial node in isolation.
pub fn study1_naive_pooled_model() -> ExecutableModelPlan {
    // Static: `cl_start = STUDY1_TRUE_CL * 1.5 = 0.45`, `v_start = STUDY1_TRUE_V * 0.8 = 2.4`,
    // baked into the checked-in fixture — no runtime mutation needed (this builder takes no args).
    let document: Value = serde_json::from_slice(include_bytes!(
        "../../../../validation/population_mixture/fixtures/study1_naive_pooled.model.json"
    ))
    .unwrap();
    load_model_package(serde_json::to_vec(&document).unwrap().as_slice())
        .unwrap()
        .package
        .scientific_model
        .compile()
        .unwrap()
}

/// The `N x N`-cohort mixture model (`n >= 2`): `gauss_hermite_cohort` applied jointly to
/// `LOG_CL`/`LOG_V` (both at quadrature order `n`), desugaring into a `population_mixture` with
/// `n^2` classes and Gauss-Hermite product weights (`crates/mantra-model/src/gauss_hermite.rs`).
/// Starting values are perturbed away from truth so this is a genuine fit, not a no-op.
pub fn study1_cohort_model(n: usize) -> ExecutableModelPlan {
    // Fixture bakes `log_cl_start = STUDY1_TRUE_CL.ln() + 0.4`, `log_v_start = STUDY1_TRUE_V.ln()
    // - 0.3` directly (this builder's only variable input is `n`, the quadrature order). See the
    // fixture's own comment on the dummy `UNUSED` random-effect block: MANTRA's executable subset
    // always requires exactly one subject-level random-effect block, unreferenced by CL_i/V_i so
    // it can't compete with or absorb the between-subject spread the N-cohort discretization
    // itself is meant to carry; held at a fixed, tiny, never-fit covariance.
    let mut document: Value = serde_json::from_slice(include_bytes!(
        "../../../../validation/population_mixture/fixtures/study1_cohort.model.json"
    ))
    .unwrap();
    document["scientific_model"]["gauss_hermite_cohort"]["parameters"][0]["order"] = json!(n);
    document["scientific_model"]["gauss_hermite_cohort"]["parameters"][1]["order"] = json!(n);
    load_model_package(serde_json::to_vec(&document).unwrap().as_slice())
        .unwrap()
        .package
        .scientific_model
        .compile()
        .unwrap()
}

/// MANTRA's own default continuous-Omega reference: ordinary lognormal IIV on `CL`/`V`, no mixture
/// at all — the "standard estimation" side of the comparison (substituting for the paper's
/// FOCE/IMP/SAEM, which MANTRA does not implement; see the module doc comment above).
pub fn study1_continuous_model() -> ExecutableModelPlan {
    // Static: `cl_start = STUDY1_TRUE_CL * 1.5 = 0.45`, `v_start = STUDY1_TRUE_V * 0.8 = 2.4`,
    // baked into the checked-in fixture — no runtime mutation needed (this builder takes no args).
    let document: Value = serde_json::from_slice(include_bytes!(
        "../../../../validation/population_mixture/fixtures/study1_continuous.model.json"
    ))
    .unwrap();
    load_model_package(serde_json::to_vec(&document).unwrap().as_slice())
        .unwrap()
        .package
        .scientific_model
        .compile()
        .unwrap()
}

/// What one (config, design, replicate) cell reports: the paper's own quantities (Tables 1-2).
pub struct Study1Estimate {
    pub cl: f64,
    pub v: f64,
    pub omega_cl: f64,
    pub omega_v: f64,
    pub cv: f64,
    pub converged: bool,
}

pub fn study1_cohort_estimate(result: &FitResult) -> Study1Estimate {
    let log_cl = fixed_value(result, "LOG_CL");
    let log_v = fixed_value(result, "LOG_V");
    Study1Estimate {
        cl: math::exp(log_cl),
        v: math::exp(log_v),
        omega_cl: fixed_value(result, "OMEGA_CL"),
        omega_v: fixed_value(result, "OMEGA_V"),
        cv: result
            .model
            .parameters
            .iter()
            .find(|p| p.id.0 == "SIGMA_PROP")
            .unwrap()
            .value,
        converged: result.converged,
    }
}

/// `omega_cl`/`omega_v` are reported as `0.0` (there is no IIV concept at all in the naive-pooled
/// model, matching the paper's own Table 1/2 "NA" for the 1-cohort omega columns).
pub fn study1_naive_pooled_estimate(result: &FitResult) -> Study1Estimate {
    Study1Estimate {
        cl: fixed_value(result, "CL"),
        v: fixed_value(result, "V"),
        omega_cl: 0.0,
        omega_v: 0.0,
        cv: result
            .model
            .parameters
            .iter()
            .find(|p| p.id.0 == "SIGMA_PROP")
            .unwrap()
            .value,
        converged: result.converged,
    }
}

pub fn study1_continuous_estimate(result: &FitResult) -> Study1Estimate {
    let omega = result
        .model
        .random_effects
        .iter()
        .find(|b| b.id.0 == "IIV")
        .expect("continuous reference model keeps its IIV block");
    Study1Estimate {
        cl: fixed_value(result, "CL"),
        v: fixed_value(result, "V"),
        omega_cl: omega.covariance[0][0].sqrt(),
        omega_v: omega.covariance[1][1].sqrt(),
        cv: result
            .model
            .parameters
            .iter()
            .find(|p| p.id.0 == "SIGMA_PROP")
            .unwrap()
            .value,
        converged: result.converged,
    }
}

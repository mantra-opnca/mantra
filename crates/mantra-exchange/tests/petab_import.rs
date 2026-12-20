//! PEtab v2 import (issue #329, slice 3): a problem written here around a reversible reaction in
//! concentration, imported, compiled and evaluated through the QSP calibration, against its closed
//! form and PEtab's own density formulas; each refusal by name.

use std::path::{Path, PathBuf};

use mantra_exchange::{import_petab, PetabImportRequest};
use mantra_interop::TranslationClass;
use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use mantra_types::math::{exp, ln};

const L3V2: &str = "http://www.sbml.org/sbml/level3/version2/core";
const MATHML: &str = "http://www.w3.org/1998/Math/MathML";

const KF: f64 = 0.7;
const KR: f64 = 0.3;
const A0: f64 = 5.0;
const V: f64 = 2.0;

/// `A <-> B` in a compartment of size 2, read in concentration: `da/dt = -(kf a - kr b)`.
fn sbml() -> String {
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="{L3V2}" level="3" version="2">
  <model id="reversible" timeUnits="hour">
    <listOfUnitDefinitions>
      <unitDefinition id="hour"><listOfUnits>
        <unit kind="second" exponent="1" scale="0" multiplier="3600"/>
      </listOfUnits></unitDefinition>
    </listOfUnitDefinitions>
    <listOfCompartments>
      <compartment id="V" size="{V}" constant="true"/>
    </listOfCompartments>
    <listOfSpecies>
      <species id="A" compartment="V" initialConcentration="{A0}" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
      <species id="B" compartment="V" initialConcentration="0" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfParameters>
      <parameter id="kf" value="{KF}" constant="true"/>
      <parameter id="kr" value="{KR}" constant="true"/>
    </listOfParameters>
    <listOfReactions>
      <reaction id="conversion" reversible="true">
        <listOfReactants><speciesReference species="A" stoichiometry="1" constant="true"/></listOfReactants>
        <listOfProducts><speciesReference species="B" stoichiometry="1" constant="true"/></listOfProducts>
        <kineticLaw><math xmlns="{MATHML}"><apply><times/><ci>V</ci><apply><minus/><apply><times/><ci>kf</ci><ci>A</ci></apply><apply><times/><ci>kr</ci><ci>B</ci></apply></apply></apply></math></kineticLaw>
      </reaction>
    </listOfReactions>
  </model>
</sbml>"#
    )
}

const YAML: &str = "format_version: 2.0.0
parameter_files: [parameters.tsv]
model_files:
  reversible:
    location: model.xml
    language: sbml
observable_files: [observables.tsv]
measurement_files: [measurements.tsv]
condition_files: [conditions.tsv]
experiment_files: [experiments.tsv]
";

const PARAMETERS: &str = "parameterId\tlowerBound\tupperBound\tnominalValue\testimate
kf\t0.001\t1000\t0.7\ttrue
offset\t-10\t10\t0.1\ttrue
sigma_B\t0.001\t1000\t0.2\ttrue
";

/// `obs_B` reads B with a measurement-specific scale and an estimated offset under normal noise;
/// `obs_A` reads A under log-normal noise whose SD each measurement gives.
const OBSERVABLES: &str = "observableId\tobservableFormula\tnoiseFormula\tnoiseDistribution\tobservablePlaceholders\tnoisePlaceholders
obs_B\tscaling_B * B + offset\tsigma_B\tnormal\tscaling_B\t
obs_A\tA\tnoise_A\tlog-normal\t\tnoise_A
";

/// `high` sets A's concentration; `drug` and `pre` set the rate `kr`.
const CONDITIONS: &str = "conditionId\ttargetId\ttargetValue
high\tA\t8
drug\tkr\t0.6
pre\tkr\t0.1
";

/// `e1` starts at `high`; `e2` equilibrates under `pre` and runs under `drug`; `e3` runs from the
/// model's state and sets A at 5.
const EXPERIMENTS: &str = "experimentId\ttime\tconditionId
e1\t0\thigh
e2\t-inf\tpre
e2\t0\tdrug
e3\t0\t
e3\t5\thigh
";

/// `(experiment, observable, time, value, observable parameters, noise parameters)`.
const ROWS: [(&str, &str, f64, f64, &str, &str); 9] = [
    ("e1", "obs_B", 1.0, 4.9, "2", ""),
    ("e1", "obs_B", 2.0, 6.1, "2", ""),
    ("e1", "obs_A", 1.0, 5.1, "", "0.1"),
    ("e2", "obs_B", 0.0, 8.6, "2", ""),
    ("e2", "obs_B", 1.5, 5.3, "2", ""),
    ("e3", "obs_B", 1.0, 3.4, "3", ""),
    ("e3", "obs_B", 5.0, 4.8, "3", ""),
    ("e3", "obs_A", 5.0, 7.7, "", "0.2"),
    ("e3", "obs_A", 6.0, 6.0, "", "0.2"),
];

fn measurements_tsv() -> String {
    let mut out =
        "observableId\texperimentId\ttime\tmeasurement\tobservableParameters\tnoiseParameters\n"
            .to_string();
    for (e, o, t, y, op, np) in ROWS {
        out.push_str(&format!("{o}\t{e}\t{t}\t{y}\t{op}\t{np}\n"));
    }
    out
}

fn write_problem(name: &str, files: &[(&str, String)]) -> PathBuf {
    let directory = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("petab-{name}"));
    let _ = std::fs::remove_dir_all(&directory);
    std::fs::create_dir_all(&directory).unwrap();
    let defaults: [(&str, String); 7] = [
        ("problem.yaml", YAML.to_string()),
        ("model.xml", sbml()),
        ("parameters.tsv", PARAMETERS.to_string()),
        ("observables.tsv", OBSERVABLES.to_string()),
        ("conditions.tsv", CONDITIONS.to_string()),
        ("experiments.tsv", EXPERIMENTS.to_string()),
        ("measurements.tsv", measurements_tsv()),
    ];
    for (file, text) in defaults {
        std::fs::write(directory.join(file), text).unwrap();
    }
    for (file, text) in files {
        std::fs::write(directory.join(file), text).unwrap();
    }
    directory.join("problem.yaml")
}

/// The concentrations of A and B at `t` after a start at `(a0, b0)` under `kr`.
fn closed_form(a0: f64, b0: f64, kr: f64, t: f64) -> (f64, f64) {
    let total = a0 + b0;
    let a_eq = kr * total / (KF + kr);
    let a = a_eq + (a0 - a_eq) * exp(-(KF + kr) * t);
    (a, total - a)
}

/// Each row's prediction under the problem's semantics, computed from the closed form; `b_pre`
/// is B's concentration where `e2`'s equilibration starts.
fn expected_prediction(
    experiment: &str,
    observable: &str,
    t: f64,
    scale: f64,
    offset: f64,
    b_pre: f64,
) -> f64 {
    let (a, b) = match experiment {
        "e1" => closed_form(8.0, 0.0, KR, t),
        "e2" => {
            let total = A0 + b_pre;
            let a_pre = 0.1 * total / (KF + 0.1);
            closed_form(a_pre, total - a_pre, 0.6, t)
        }
        "e3" if t < 5.0 => closed_form(A0, 0.0, KR, t),
        "e3" => {
            let (_, b5) = closed_form(A0, 0.0, KR, 5.0);
            closed_form(8.0, b5, KR, t - 5.0)
        }
        other => panic!("{other}"),
    };
    match observable {
        "obs_B" => scale * b + offset,
        _ => a,
    }
}

/// PEtab's negative log-likelihood of the rows at the nominal values, from its density formulas.
fn expected_nll(b_pre: f64) -> f64 {
    let half_ln_2pi = 0.5 * ln(2.0 * std::f64::consts::PI);
    ROWS.iter()
        .map(|&(e, o, t, y, op, np)| {
            let scale: f64 = op.parse().unwrap_or(0.0);
            let m = expected_prediction(e, o, t, scale, 0.1, b_pre);
            if o == "obs_B" {
                let sigma = 0.2;
                half_ln_2pi + ln(sigma) + 0.5 * ((y - m) / sigma).powi(2)
            } else {
                let sigma: f64 = np.parse().unwrap();
                half_ln_2pi + ln(sigma) + ln(y) + 0.5 * ((ln(y) - ln(m)) / sigma).powi(2)
            }
        })
        .sum()
}

fn package_of(value: &serde_json::Value) -> ModelPackage {
    load_model_package(&serde_json::to_vec(value).unwrap())
        .unwrap_or_else(|e| panic!("{e}\n{value:#}"))
        .package
}

fn import(problem: &Path) -> mantra_exchange::PetabImport {
    import_petab(
        problem,
        &PetabImportRequest {
            // PEtab's tables carry no unit, so the model's units cannot be checked.
            allow_lossy: true,
            ..PetabImportRequest::default()
        },
    )
    .unwrap_or_else(|e| panic!("{e}"))
}

#[test]
fn an_imported_problem_reproduces_the_closed_form_and_petabs_likelihood() {
    let imported = import(&write_problem("closed-form", &[]));
    holds_the_closed_form(&imported, 0.0);

    // What the import wrote.
    let model = &imported.package["scientific_model"];
    let ids: Vec<&str> = model["parameters"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p["id"].as_str().unwrap())
        .collect();
    assert!(!ids.contains(&"kr"), "kr is a covariate: {ids:?}");
    assert!(ids.contains(&"offset") && ids.contains(&"sigma_B"));
    let held: Vec<String> = serde_json::to_value(&imported.request.held).unwrap()["held"]
        .as_array()
        .unwrap()
        .iter()
        .map(|h| h["id"].as_str().unwrap().to_string())
        .collect();
    assert!(!held
        .iter()
        .any(|h| h == "kf" || h == "offset" || h == "sigma_B"));
    assert!(held.iter().any(|h| h == "V"));
    let e2 = imported
        .protocol
        .experiments
        .iter()
        .find(|e| e.id == "e2")
        .unwrap();
    let initial = serde_json::to_value(&e2.initial_state).unwrap();
    assert_eq!(initial["method"], "auto");
    assert_eq!(initial["pre_condition"], "pre");
    assert!(initial.get("assignment").is_none());
    assert!(imported.certificate.accepted());
    assert!(imported
        .certificate
        .entries
        .iter()
        .any(|e| e.construct == "observable obs_B"
            && matches!(e.class, TranslationClass::EquivalentRewrite)));
}

/// A condition that sets a parameter to an estimated one, and a pre-equilibration period that
/// sets a species: `drug` sets kr to `kr_drug` (nominal 0.6, so the closed form is unchanged), and
/// `pre` also sets B to 1, so `e2`'s equilibrium holds the total `A0 + 1`.
#[test]
fn condition_specific_parameters_and_a_pre_equilibration_species_hold_the_closed_form() {
    let imported = import(&write_problem(
        "condition-specific",
        &[
            (
                "conditions.tsv",
                CONDITIONS.replace("drug\tkr\t0.6", "drug\tkr\tkr_drug") + "pre\tB\t1\n",
            ),
            (
                "parameters.tsv",
                format!("{PARAMETERS}kr_drug\t0.01\t10\t0.6\ttrue\n"),
            ),
        ],
    ));
    holds_the_closed_form(&imported, 1.0);
    let held = serde_json::to_value(&imported.request.held).unwrap();
    assert!(
        !held.to_string().contains("kr_drug"),
        "kr_drug is estimated: {held}"
    );
    let covariates: Vec<&str> = imported
        .protocol
        .covariates
        .iter()
        .map(|c| c.id.as_str())
        .collect();
    assert_eq!(
        covariates,
        [
            "petab_select_kr__0",
            "petab_select_kr__1",
            "petab_select_kr__2"
        ]
    );
    let e2 = imported
        .protocol
        .experiments
        .iter()
        .find(|e| e.id == "e2")
        .unwrap();
    let initial = serde_json::to_value(&e2.initial_state).unwrap();
    assert_eq!(initial["pre_condition"], "pre");
    assert_eq!(initial["assignment"], "pre");
    assert!(imported
        .certificate
        .entries
        .iter()
        .any(|e| e.construct == "condition-specific values of kr"
            && matches!(e.class, TranslationClass::EquivalentRewrite)));
}

/// Every row's prediction against the closed form, and the objective at the nominal values
/// against PEtab's negative log-likelihood.
fn holds_the_closed_form(imported: &mantra_exchange::PetabImport, b_pre: f64) {
    let package = package_of(&imported.package);

    // Every row's prediction against the closed form.
    let trajectories = mantra_qsp::trajectories::simulate(
        &package,
        &imported.protocol,
        None,
        &RuntimePolicy::default(),
    )
    .unwrap();
    let mut checked = 0;
    for &(e, o, t, _, op, _) in &ROWS {
        // A protocol's output at a reset's time is read before the reset; the measured row there
        // is ordered after it, as PEtab reads it, and is held by the objective below.
        if e == "e3" && t == 5.0 {
            continue;
        }
        let experiment = trajectories
            .experiments
            .iter()
            .find(|x| x.id == e)
            .unwrap_or_else(|| panic!("no experiment {e}"));
        assert!(
            experiment.failure.is_none(),
            "{e}: {:?}",
            experiment.failure
        );
        let endpoint_id = match (o, op) {
            ("obs_B", "2") => "obs_B__1",
            ("obs_B", _) => "obs_B__2",
            _ => "obs_A",
        };
        let endpoint = experiment
            .endpoints
            .iter()
            .find(|x| x.endpoint == endpoint_id)
            .unwrap_or_else(|| panic!("{e} has no {endpoint_id}"));
        let at = endpoint.times.iter().position(|x| *x == t).unwrap();
        let scale: f64 = op.parse().unwrap_or(0.0);
        let expected = expected_prediction(e, o, t, scale, 0.1, b_pre);
        let got = endpoint.values[at];
        assert!(
            (got - expected).abs() <= 1e-6 * expected.abs().max(1.0),
            "{e} {endpoint_id} at {t}: {got} against {expected}"
        );
        checked += 1;
    }
    assert_eq!(checked, ROWS.len() - 2);

    // The objective at the nominal values is PEtab's L_ML.
    let mut request = imported.request.clone();
    request.max_iterations = Some(0);
    let result = mantra_qsp::fit::fit(
        &package,
        &imported.protocol,
        &imported.measurements,
        &request,
        &RuntimePolicy::default(),
    )
    .unwrap();
    let total = result.total.expect("every experiment evaluated");
    let expected = expected_nll(b_pre);
    assert!(
        (total - expected).abs() <= 1e-6 * expected.abs(),
        "objective {total} against PEtab's {expected}"
    );
}

#[test]
fn an_import_is_byte_deterministic() {
    let problem = write_problem("deterministic", &[]);
    let first = import(&problem);
    let second = import(&problem);
    assert_eq!(
        serde_json::to_vec(&first.package).unwrap(),
        serde_json::to_vec(&second.package).unwrap()
    );
    assert_eq!(first.protocol, second.protocol);
    assert_eq!(first.measurements, second.measurements);
    assert_eq!(first.certificate, second.certificate);
}

#[test]
fn every_unread_construct_is_refused_by_name() {
    let refused = |name: &str, files: &[(&str, String)], needle: &str| {
        let problem = write_problem(name, files);
        let error = import_petab(&problem, &PetabImportRequest::default())
            .err()
            .unwrap_or_else(|| panic!("{name} was imported"));
        assert!(error.contains(needle), "{name}: {error}");
    };
    refused(
        "v1",
        &[("problem.yaml", YAML.replace("2.0.0", "1.0.0"))],
        "version 1",
    );
    refused(
        "extension",
        &[(
            "problem.yaml",
            format!("{YAML}extensions:\n  sciml:\n    version: 1.0.0\n    required: true\n"),
        )],
        "requires the PEtab extension `sciml`",
    );
    refused(
        "language",
        &[(
            "problem.yaml",
            YAML.replace("language: sbml", "language: cellml"),
        )],
        "only `sbml` is read",
    );
    refused(
        "url",
        &[(
            "problem.yaml",
            YAML.replace("[observables.tsv]", "[https://example.org/o.tsv]"),
        )],
        "given by URL",
    );
    refused(
        "later-parameter",
        &[("experiments.tsv", format!("{EXPERIMENTS}e1\t3\tdrug\n"))],
        "a later change of a parameter is not read",
    );
    refused(
        "unread-parameter",
        &[
            (
                "model.xml",
                sbml().replace(
                    "</listOfParameters>",
                    "<parameter id=\"unused\" value=\"1\" constant=\"true\"/></listOfParameters>",
                ),
            ),
            (
                "parameters.tsv",
                format!("{PARAMETERS}unused\t0.1\t10\t1\ttrue\n"),
            ),
        ],
        "estimated and read by nothing",
    );
    refused(
        "selected-reads-state",
        &[(
            "conditions.tsv",
            CONDITIONS.replace("drug\tkr\t0.6", "drug\tkr\tkf * A"),
        )],
        "reads the species A",
    );
    refused(
        "steady-state-measurement",
        &[(
            "measurements.tsv",
            format!("{}obs_A\te1\tinf\t3.0\t\t0.1\n", measurements_tsv()),
        )],
        "steady-state measurement",
    );
    refused(
        "target-in-table",
        &[(
            "parameters.tsv",
            format!("{PARAMETERS}kr\t\t\t0.3\tfalse\n"),
        )],
        "listed in the parameter table",
    );
    refused(
        "state-reading-target",
        &[(
            "conditions.tsv",
            CONDITIONS.replace("high\tA\t8", "high\tA\tB * 2"),
        )],
        "reads the species B",
    );
    refused(
        "noise-reads-model",
        &[(
            "observables.tsv",
            OBSERVABLES.replace("\tsigma_B\tnormal", "\tsigma_B * kf\tnormal"),
        )],
        "is a model symbol",
    );
    refused(
        "unknown-symbol",
        &[(
            "observables.tsv",
            OBSERVABLES.replace("+ offset", "+ shift"),
        )],
        "`shift`",
    );
    refused(
        "placeholder-count",
        &[(
            "measurements.tsv",
            measurements_tsv().replacen("\t2\t\n", "\t2;3\t\n", 1),
        )],
        "2 value(s) for 1 placeholder(s)",
    );
    refused(
        "estimate-flag",
        &[(
            "parameters.tsv",
            PARAMETERS.replace("0.7\ttrue", "0.7\tTRUE"),
        )],
        "neither `true` nor `false`",
    );
    refused(
        "alias",
        &[
            (
                "problem.yaml",
                format!("{YAML}mapping_files: [mapping.tsv]\n"),
            ),
            (
                "mapping.tsv",
                "petabEntityId\tmodelEntityId\nk_local\tconversion.k\n".to_string(),
            ),
        ],
        "aliases",
    );
}

#[test]
fn losses_are_refused_until_accepted() {
    let with_prior = format!(
        "{}\tpriorDistribution\tpriorParameters\n",
        PARAMETERS.lines().next().unwrap()
    ) + &PARAMETERS
        .lines()
        .skip(1)
        .map(|l| {
            if l.starts_with("kf") {
                format!("{l}\tnormal\t0.7;0.1\n")
            } else {
                format!("{l}\t\t\n")
            }
        })
        .collect::<String>();
    let problem = write_problem("prior", &[("parameters.tsv", with_prior)]);
    let error = import_petab(&problem, &PetabImportRequest::default()).expect_err("lossy");
    assert!(error.contains("parameter table priors"), "{error}");
    let accepted = import_petab(
        &problem,
        &PetabImportRequest {
            allow_lossy: true,
            ..PetabImportRequest::default()
        },
    )
    .unwrap();
    assert!(accepted.certificate.lossy_approved);
    assert!(accepted
        .certificate
        .entries
        .iter()
        .any(|e| e.construct == "parameter table priors"
            && matches!(e.class, TranslationClass::Lossy)));
}

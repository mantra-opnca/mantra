//! PEtab v2 import (issue #329, slice 3): a problem written here around a reversible reaction in
//! concentration, imported, compiled and evaluated through the QSP calibration, against its closed
//! form and PEtab's own density formulas; each refusal by name.

use std::path::{Path, PathBuf};

use mantra_exchange::{import_petab, PetabImportRequest};
use mantra_interop::TranslationClass;
use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use mantra_types::math::{exp, ln};
use serde_json::{json, Value};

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
    // `e2` starts from an equilibration, which no event runs beside.
    refused(
        "later-parameter",
        &[("experiments.tsv", format!("{EXPERIMENTS}e1\t3\tdrug\n"))],
        "an event beside an equilibration is not read",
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
        "the import is lossy (parameter unused",
    );
    refused(
        "selected-reads-state",
        &[(
            "conditions.tsv",
            CONDITIONS.replace("drug\tkr\t0.6", "drug\tkr\tkf * A"),
        )],
        "an event beside an equilibration is not read",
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
        "an event beside an equilibration is not read",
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

// ---------------------------------------------------------------------------------------------
// The rest of the problem's grammar: each refusal by name, each accepted construct by what the
// import wrote for it.

/// A refusal case: its name, the files it replaces and what its message names.
type Case = (&'static str, Vec<(&'static str, String)>, &'static str);

fn refusal(name: &str, files: &[(&str, String)], request: &PetabImportRequest) -> String {
    let problem = write_problem(name, files);
    import_petab(&problem, request)
        .err()
        .unwrap_or_else(|| panic!("{name} was imported"))
}

fn lossy_request() -> PetabImportRequest {
    PetabImportRequest {
        allow_lossy: true,
        ..PetabImportRequest::default()
    }
}

/// An initial assignment of `symbol`.
fn assignment(symbol: &str, content: &str) -> String {
    format!(
        "<listOfInitialAssignments><initialAssignment symbol=\"{symbol}\"><math \
         xmlns=\"{MATHML}\">{content}</math></initialAssignment></listOfInitialAssignments>"
    )
}

/// A condition overrides a parameter the model computes by an initial assignment, `kr = 0.15 V`,
/// and one declared `constant="false"` that nothing changes (issue #479): the experiments that do
/// not set it keep the assignment's value.
#[test]
fn a_condition_overrides_an_initial_assignment_only_where_it_sets_the_parameter() {
    let model = sbml_with(&assignment(
        "kr",
        "<apply><times/><cn>0.15</cn><ci>V</ci></apply>",
    ))
    .replace(
        &format!("<parameter id=\"kr\" value=\"{KR}\" constant=\"true\"/>"),
        "<parameter id=\"kr\" constant=\"false\"/>",
    );
    let imported = import(&write_problem(
        "overridden-assignment",
        &[("model.xml", model)],
    ));
    holds_the_closed_form(&imported, 0.0);
    assert!(has_entry(&imported, "initial assignment of kr"));
    let unchanged = sbml().replace(
        &format!("value=\"{KR}\" constant=\"true\""),
        &format!("value=\"{KR}\" constant=\"false\""),
    );
    holds_the_closed_form(
        &import(&write_problem(
            "unchanged-parameter",
            &[("model.xml", unchanged)],
        )),
        0.0,
    );
}

/// The period after a pre-equilibration keeps what the equilibration set and it does not change
/// (PEtab v2, "Reinitialization semantics"): `e2` stays at the equilibrium under `pre`'s kr. Read
/// back to the model's kr, B would fall from there.
#[test]
fn a_period_keeps_the_values_the_equilibration_set() {
    let imported = import(&write_problem(
        "kept-values",
        &[(
            "experiments.tsv",
            EXPERIMENTS.replace("e2\t0\tdrug", "e2\t0\t"),
        )],
    ));
    let trajectories = mantra_qsp::trajectories::simulate(
        &package_of(&imported.package),
        &imported.protocol,
        None,
        &RuntimePolicy::default(),
    )
    .unwrap();
    let e2 = trajectories
        .experiments
        .iter()
        .find(|x| x.id == "e2")
        .unwrap();
    assert!(e2.failure.is_none(), "{:?}", e2.failure);
    let b = e2
        .endpoints
        .iter()
        .find(|x| x.endpoint == "obs_B__1")
        .unwrap();
    let expected = 2.0 * (A0 * KF / (KF + 0.1)) + 0.1;
    assert_eq!(b.times.len(), 2);
    for (t, value) in b.times.iter().zip(&b.values) {
        assert!(
            (value - expected).abs() < 1e-5,
            "{t}: {value} against {expected}"
        );
    }
}

/// The base SBML model with `extra` inserted before its reactions.
fn sbml_with(extra: &str) -> String {
    sbml().replace("<listOfReactions>", &format!("{extra}<listOfReactions>"))
}

fn has_entry(imported: &mantra_exchange::PetabImport, construct: &str) -> bool {
    imported
        .certificate
        .entries
        .iter()
        .any(|e| e.construct == construct)
}

#[test]
fn every_malformed_table_is_refused_where_it_goes_wrong() {
    let cases: Vec<Case> = vec![
        (
            "format-list",
            vec![(
                "problem.yaml",
                YAML.replace("format_version: 2.0.0", "format_version: [2]"),
            )],
            "neither a string nor a number",
        ),
        (
            "format-missing",
            vec![("problem.yaml", YAML.replace("format_version: 2.0.0\n", ""))],
            "has no format_version",
        ),
        (
            "format-v3",
            vec![("problem.yaml", YAML.replace("2.0.0", "3.0.0"))],
            "format_version 3.0.0 is not read: only version 2",
        ),
        (
            "two-models",
            vec![(
                "problem.yaml",
                YAML.replace(
                    "    language: sbml\n",
                    "    language: sbml\n  other:\n    location: model.xml\n    language: sbml\n",
                ),
            )],
            "declares 2 models",
        ),
        (
            "required-column",
            vec![(
                "parameters.tsv",
                "parameterId\tnominalValue\nkf\t0.7\n".to_string(),
            )],
            "has no `estimate` column, which PEtab v2 requires",
        ),
        (
            "ragged-row",
            vec![("parameters.tsv", format!("{PARAMETERS}kx\t1\n"))],
            "the parameter table parameters.tsv",
        ),
        (
            "missing-file",
            vec![(
                "problem.yaml",
                YAML.replace("[conditions.tsv]", "[absent.tsv]"),
            )],
            "absent.tsv",
        ),
        (
            "bad-id",
            vec![(
                "parameters.tsv",
                format!("{PARAMETERS}1bad\t0\t1\t0.5\ttrue\n"),
            )],
            "`1bad` is not a PEtab identifier",
        ),
        (
            "no-lower-bound",
            vec![("parameters.tsv", format!("{PARAMETERS}kx\t\t10\t1\ttrue\n"))],
            "parameter kx is estimated and has no lowerBound",
        ),
        (
            "crossed-bounds",
            vec![(
                "parameters.tsv",
                format!("{PARAMETERS}kx\t10\t1\t5\ttrue\n"),
            )],
            "lowerBound 10 is not below upperBound 1",
        ),
        (
            "held-without-value",
            vec![("parameters.tsv", format!("{PARAMETERS}kx\t\t\t\tfalse\n"))],
            "parameter kx is not estimated and has no nominalValue",
        ),
        (
            "nominal-infinite",
            vec![(
                "parameters.tsv",
                format!("{PARAMETERS}kx\t1\t10\tinf\ttrue\n"),
            )],
            "`inf` must be finite",
        ),
        (
            "not-a-number",
            vec![(
                "parameters.tsv",
                format!("{PARAMETERS}kx\t1\tten\t5\ttrue\n"),
            )],
            "`ten` is not a finite number",
        ),
        (
            "listed-twice",
            vec![(
                "parameters.tsv",
                format!("{PARAMETERS}kf\t0.001\t1000\t0.7\ttrue\n"),
            )],
            "parameter kf is listed twice in the parameter table",
        ),
        (
            "distribution",
            vec![(
                "observables.tsv",
                OBSERVABLES.replace("\tnormal\t", "\tcauchy\t"),
            )],
            "noiseDistribution `cauchy` is not one of",
        ),
        (
            "observable-twice",
            vec![(
                "observables.tsv",
                format!("{OBSERVABLES}obs_A\tA\t1\tnormal\t\t\n"),
            )],
            "observable obs_A is listed twice",
        ),
        (
            "observable-formula",
            vec![(
                "observables.tsv",
                OBSERVABLES.replace("\tscaling_B * B", "\tscaling_B * (B"),
            )],
            "observable obs_B's observableFormula",
        ),
        (
            "noise-formula",
            vec![(
                "observables.tsv",
                OBSERVABLES.replace("\tsigma_B\t", "\tsigma_B +\t"),
            )],
            "observable obs_B's noiseFormula",
        ),
        (
            "observable-placeholder-id",
            vec![(
                "observables.tsv",
                OBSERVABLES.replace("normal\tscaling_B\t", "normal\t2x\t"),
            )],
            "observable obs_B's observablePlaceholders: `2x` is not a PEtab identifier",
        ),
        (
            "noise-placeholder-id",
            vec![(
                "observables.tsv",
                OBSERVABLES.replace("\t\tnoise_A\n", "\t\t9n\n"),
            )],
            "observable obs_A's noisePlaceholders: `9n` is not a PEtab identifier",
        ),
        (
            "formula-reads-observable",
            vec![(
                "observables.tsv",
                OBSERVABLES.replace("\tA\tnoise_A", "\tA + obs_B\tnoise_A"),
            )],
            "reads the observable obs_B, which PEtab v2 forbids",
        ),
        (
            "noise-reads-observable",
            vec![(
                "observables.tsv",
                OBSERVABLES.replace("\tsigma_B\tnormal", "\tsigma_B + obs_A\tnormal"),
            )],
            "noise formula reads another observable, obs_A",
        ),
        (
            "override-unknown",
            vec![(
                "measurements.tsv",
                measurements_tsv().replacen("\t2\t\n", "\ttwo\t\n", 1),
            )],
            "`two` is neither a number nor a parameter of the parameter table",
        ),
        (
            "undeclared-observable",
            vec![(
                "measurements.tsv",
                format!("{}obs_Z\te1\t1\t5\t\t\n", measurements_tsv()),
            )],
            "the observable `obs_Z` is not declared",
        ),
        (
            "measurement-experiment-id",
            vec![(
                "measurements.tsv",
                format!("{}obs_A\t9e\t1\t5\t\t0.1\n", measurements_tsv()),
            )],
            "`9e` is not a PEtab identifier",
        ),
        (
            "measurement-time",
            vec![(
                "measurements.tsv",
                format!("{}obs_A\te1\tsoon\t5\t\t0.1\n", measurements_tsv()),
            )],
            "measurement row 10's time: `soon` is not a finite number",
        ),
        (
            "nonpositive-log-normal",
            vec![(
                "measurements.tsv",
                format!("{}obs_A\te1\t2\t0\t\t0.1\n", measurements_tsv()),
            )],
            "the measurement 0 of obs_A is not positive, which its log-normal noise requires",
        ),
        (
            "nonpositive-log-laplace",
            vec![
                (
                    "observables.tsv",
                    OBSERVABLES.replace("log-normal", "log-laplace"),
                ),
                (
                    "measurements.tsv",
                    format!("{}obs_A\te1\t2\t-1\t\t0.1\n", measurements_tsv()),
                ),
            ],
            "which its log-laplace noise requires",
        ),
        (
            "noise-override-count",
            vec![(
                "measurements.tsv",
                measurements_tsv().replacen("\t\t0.1\n", "\t\t0.1;0.2\n", 1),
            )],
            "noiseParameters: 2 value(s) for 1 placeholder(s)",
        ),
        (
            "condition-target-id",
            vec![("conditions.tsv", format!("{CONDITIONS}high\t2x\t1\n"))],
            "condition high's targetId: `2x` is not a PEtab identifier",
        ),
        (
            "condition-value",
            vec![("conditions.tsv", format!("{CONDITIONS}high\tB\t(1\n"))],
            "condition high's value for B: a `(` is not closed",
        ),
        (
            "condition-twice",
            vec![("conditions.tsv", format!("{CONDITIONS}high\tA\t9\n"))],
            "condition high sets A twice",
        ),
        (
            "experiment-id",
            vec![("experiments.tsv", format!("{EXPERIMENTS}7e\t0\thigh\n"))],
            "experiment table: `7e` is not a PEtab identifier",
        ),
        (
            "period-at-inf",
            vec![("experiments.tsv", format!("{EXPERIMENTS}e1\tinf\thigh\n"))],
            "experiment e1: a period cannot start at inf",
        ),
        (
            "undeclared-condition",
            vec![("experiments.tsv", format!("{EXPERIMENTS}e1\t3\tnone\n"))],
            "experiment e1: the condition `none` is not declared",
        ),
        (
            "two-conditions-one-target",
            vec![
                ("conditions.tsv", format!("{CONDITIONS}also\tA\t3\n")),
                ("experiments.tsv", format!("{EXPERIMENTS}e1\t0\talso\n")),
            ],
            "experiment e1: two conditions applied at 0 both set A",
        ),
        (
            "namespace-prefix",
            vec![(
                "model.xml",
                sbml()
                    .replace("<model ", &format!("<sbml:model xmlns:sbml=\"{L3V2}\" "))
                    .replace("</model>", "</sbml:model>"),
            )],
            "a namespace-prefixed SBML document is not edited",
        ),
        (
            "unparsed-model",
            vec![("model.xml", "<sbml".to_string())],
            "the SBML model does not parse",
        ),
        (
            "no-model-element",
            vec![(
                "model.xml",
                format!("<sbml xmlns=\"{L3V2}\" level=\"3\" version=\"2\"/>"),
            )],
            "the SBML document has no <model>",
        ),
        (
            "undeclared-experiment",
            vec![(
                "measurements.tsv",
                format!("{}obs_A\te9\t1\t5\t\t0.1\n", measurements_tsv()),
            )],
            "names the experiment `e9`, which is not declared",
        ),
        (
            "model-as-is-clash",
            vec![
                (
                    "experiments.tsv",
                    format!("{EXPERIMENTS}petab_model\t0\t\n"),
                ),
                (
                    "measurements.tsv",
                    format!("{}obs_A\t\t1\t5\t\t0.1\n", measurements_tsv()),
                ),
            ],
            "the experiment id `petab_model` is the import's name",
        ),
    ];
    for (name, files, needle) in cases {
        let error = refusal(name, &files, &PetabImportRequest::default());
        assert!(error.contains(needle), "{name}: {error}");
    }
}

#[test]
fn every_target_and_symbol_the_import_cannot_read_is_refused_by_name() {
    let kr_element = format!("<parameter id=\"kr\" value=\"{KR}\" constant=\"true\"/>");
    let cases: Vec<Case> = vec![
        (
            "rate-rule-compartment",
            vec![
                (
                    "model.xml",
                    sbml_with("<listOfRules><rateRule variable=\"V\"><math xmlns=\"http://www.w3.org/1998/Math/MathML\"><cn>0</cn></math></rateRule></listOfRules>")
                        .replace("size=\"2\" constant=\"true\"", "size=\"2\" constant=\"false\""),
                ),
                ("conditions.tsv", format!("{CONDITIONS}high\tV\t3\n")),
            ],
            "is a compartment a rate rule changes",
        ),
        (
            "rule-target",
            vec![
                (
                    "model.xml",
                    sbml_with("<listOfRules><assignmentRule variable=\"q\"><math xmlns=\"http://www.w3.org/1998/Math/MathML\"><apply><times/><cn>2</cn><ci>kf</ci></apply></math></assignmentRule></listOfRules>")
                        .replace("</listOfParameters>", "<parameter id=\"q\" constant=\"false\"/></listOfParameters>"),
                ),
                ("conditions.tsv", format!("{CONDITIONS}high\tq\t3\n")),
            ],
            "is set by a rule of the model: an algebraic entity cannot be changed",
        ),
        (
            "target-reads-time",
            vec![("conditions.tsv", CONDITIONS.replace("high\tA\t8", "high\tA\t8 * time"))],
            "high's target A's value reads `time`",
        ),
        (
            "assigned-compartment",
            vec![
                ("model.xml", sbml_with(&assignment("V", "<cn>2</cn>"))),
                ("conditions.tsv", format!("{CONDITIONS}high\tV\t3\n")),
                ("experiments.tsv", EXPERIMENTS.replace("e3\t5\thigh\n", "")),
            ],
            "sets the compartment V, which has an initial assignment",
        ),
        (
            // `q` is computed once from the first period's kr, which `drug` then changes.
            "kept-initial-assignment",
            vec![(
                "model.xml",
                sbml_with(&assignment("q", "<ci>kr</ci>"))
                    .replace("</listOfParameters>", "<parameter id=\"q\" constant=\"true\"/></listOfParameters>"),
            )],
            "the model computes q from kr by an initial assignment, evaluated once",
        ),
        (
            "reset-reads-a-changed-value",
            vec![("conditions.tsv", format!("{CONDITIONS}drug\tA\tkr\n"))],
            "the value of A at 0 reads kr, which the same period changes",
        ),
        (
            "unknown-target",
            vec![("conditions.tsv", format!("{CONDITIONS}high\tnothing\t3\n"))],
            "is neither a species nor a constant parameter or compartment",
        ),
        (
            "selected-compartment",
            vec![("conditions.tsv", format!("{CONDITIONS}drug\tV\tkf\n"))],
            "sets the compartment V to a value that reads an estimated parameter",
        ),
        (
            "selected-without-model-value",
            vec![
                ("model.xml", sbml().replace(&kr_element, "<parameter id=\"kr\" constant=\"true\"/>")),
                ("conditions.tsv", CONDITIONS.replace("drug\tkr\t0.6", "drug\tkr\tkf")),
            ],
            "the model gives kr no value",
        ),
        (
            "covariate-without-model-value",
            vec![("model.xml", sbml().replace(&kr_element, "<parameter id=\"kr\" constant=\"true\"/>"))],
            "the model gives kr no value",
        ),
        (
            "selected-reads-covariate",
            vec![
                (
                    "model.xml",
                    sbml().replace("</listOfParameters>", "<parameter id=\"s\" value=\"1\" constant=\"true\"/></listOfParameters>"),
                ),
                (
                    "conditions.tsv",
                    CONDITIONS.replace("drug\tkr\t0.6", "drug\tkr\tkf * s") + "high\ts\t2\n",
                ),
                // Without e3, whose later period would be an event.
                ("experiments.tsv", EXPERIMENTS.replace("e3\t5\thigh\n", "")),
            ],
            "the value of kr reads s, which a condition also sets",
        ),
        (
            "selected-reads-undeclared",
            vec![("conditions.tsv", CONDITIONS.replace("drug\tkr\t0.6", "drug\tkr\tkf * zz"))],
            "the value of kr reads `zz`, which neither the model nor the parameter table declares",
        ),
        (
            "covariate-reads-state",
            vec![("conditions.tsv", CONDITIONS.replace("drug\tkr\t0.6", "drug\tkr\tA * 2"))],
            "an event beside an equilibration is not read",
        ),
        (
            "state-target-reads-undeclared",
            vec![("conditions.tsv", CONDITIONS.replace("high\tA\t8", "high\tA\tzz"))],
            "the target value of A reads `zz`",
        ),
        (
            "formula-reads-undeclared",
            vec![("observables.tsv", OBSERVABLES.replace("\tA\tnoise_A", "\tA * qq\tnoise_A"))],
            "observable obs_A's formula reads `qq`, which neither the model nor the parameter table declares",
        ),
        (
            "noise-undeclared",
            vec![("observables.tsv", OBSERVABLES.replace("\tsigma_B\tnormal", "\tsigma_B * qq\tnormal"))],
            "`qq` is declared by no table",
        ),
        (
            "unread-table-entry",
            vec![("parameters.tsv", format!("{PARAMETERS}extra\t0.1\t10\t1\ttrue\n"))],
            "parameter extra is neither a model parameter nor read by the problem's tables",
        ),
        (
            "species-in-table",
            vec![("parameters.tsv", format!("{PARAMETERS}B\t0.1\t10\t1\ttrue\n"))],
            "parameter B is a species or set by a rule",
        ),
        (
            "before-start",
            vec![
                ("experiments.tsv", format!("{EXPERIMENTS}e6\t1\thigh\n")),
                ("measurements.tsv", format!("{}obs_A\te6\t0.5\t5\t\t0.1\n", measurements_tsv())),
            ],
            "experiment e6: a measurement at 0.5 precedes the experiment's start at 1",
        ),
        (
            "two-endpoints-one-id",
            vec![("observables.tsv", format!("{OBSERVABLES}obs_B__1\tB\t1\tnormal\t\t\n"))],
            "two endpoints share an id",
        ),
        (
            "claimed-id",
            vec![(
                "model.xml",
                sbml().replace("</listOfParameters>", "<parameter id=\"petab_obs_obs_A\" value=\"1\" constant=\"true\"/></listOfParameters>"),
            )],
            "the import's id `petab_obs_obs_A` is already used in the model",
        ),
        (
            "infinite-formula",
            vec![("observables.tsv", OBSERVABLES.replace("\tA\tnoise_A", "\tA * inf\tnoise_A"))],
            "observable obs_A's formula: an infinite number",
        ),
        (
            "no-time-unit",
            vec![("model.xml", sbml().replace(" timeUnits=\"hour\"", ""))],
            "the model's time has no unit",
        ),
        (
            "unbounded-without-start",
            vec![("parameters.tsv", PARAMETERS.replace("offset\t-10\t10\t0.1", "offset\t-inf\tinf\t"))],
            "parameter offset is estimated and has neither a nominalValue nor a model value",
        ),
        (
            "start-on-a-log-bound",
            vec![("parameters.tsv", PARAMETERS.replace("sigma_B\t0.001\t1000\t0.2", "sigma_B\t0\tinf\t0"))],
            "parameter sigma_B's start 0 is not strictly inside its bounds [0, inf]",
        ),
    ];
    let mut wrong = Vec::new();
    for (name, files, needle) in cases {
        let error = refusal(name, &files, &lossy_request());
        if !error.contains(needle) {
            wrong.push(format!("{name}: {error}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn optional_columns_extensions_and_annotations_are_lossy_and_named() {
    let problem = write_problem(
        "annotations",
        &[
            (
                "problem.yaml",
                format!(
                    "{}extensions:\n  sciml:\n    version: 1.0.0\n    required: false\nmapping_files: [mapping.tsv]\n",
                    YAML.replace("format_version: 2.0.0", "format_version: 2")
                ),
            ),
            (
                "mapping.tsv",
                "petabEntityId\tmodelEntityId\nkf\tkf\nkr\t\n".to_string(),
            ),
            (
                "parameters.tsv",
                format!(
                    "parameterId\tparameterName\tunitNote\tlowerBound\tupperBound\tnominalValue\testimate\n{}\n\t\t\t\t\t\t\n",
                    PARAMETERS
                        .lines()
                        .skip(1)
                        .map(|l| {
                            let (id, rest) = l.split_once('\t').unwrap();
                            format!("{id}\tthe {id}\tnone\t{rest}")
                        })
                        .collect::<Vec<_>>()
                        .join("\n")
                ),
            ),
        ],
    );
    let refused = import_petab(&problem, &PetabImportRequest::default()).unwrap_err();
    assert!(refused.contains("accept it with allow_lossy"), "{refused}");
    let imported = import_petab(&problem, &lossy_request()).unwrap();
    assert_eq!(imported.format_version, "2");
    for construct in [
        "extension sciml",
        "mapping table",
        "parameter table column `parameterName`",
        "parameter table column `unitNote`",
    ] {
        assert!(has_entry(&imported, construct), "no entry {construct}");
    }
    // The blank row is skipped: the same three parameters are estimated as without it.
    holds_the_closed_form(&imported, 0.0);
}

#[test]
fn laplace_noise_shared_noise_and_a_noise_reading_its_observable_are_written_as_densities() {
    let imported = import(&write_problem(
        "laplace",
        &[
            (
                "observables.tsv",
                OBSERVABLES
                    .replace("\tsigma_B\tnormal", "\tsigma_B + 0.01 * obs_B\tlaplace")
                    .replace("log-normal", "log-laplace")
                    + "obs_C\tB\tsd_C\tnormal\t\t\nobs_D\tA\tnoise_A\tnormal\t\tnoise_A\n",
            ),
            (
                "parameters.tsv",
                format!("{PARAMETERS}sd_C\t\t\t0.5\tfalse\n"),
            ),
            (
                "measurements.tsv",
                format!(
                    "{}obs_C\te1\t1\t2.5\t\t\nobs_D\te1\t1\t5\t\t0.3\n",
                    measurements_tsv()
                ),
            ),
        ],
    ));
    let endpoints = imported.package["scientific_model"]["endpoints"]
        .as_array()
        .unwrap();
    let likelihood_of = |id: &str| {
        endpoints
            .iter()
            .find(|e| e["id"] == id)
            .unwrap_or_else(|| panic!("no endpoint {id}"))["likelihood"]
            .clone()
    };
    // Laplace: ln 2 + ln sigma + |r|, the noise reading the prediction so no Fisher weight.
    let b = likelihood_of("obs_B__1");
    let text = b.to_string();
    assert!(text.contains("\"abs\""), "{text}");
    assert!(
        text.contains(&format!("{}", std::f64::consts::LN_2)),
        "{text}"
    );
    assert!(b.get("fisher_weight").is_none(), "{text}");
    // Log-Laplace on the log scale with the record's own SD.
    let a = likelihood_of("obs_A").to_string();
    assert!(a.contains("\"abs\"") && a.contains("record_value"), "{a}");
    // sigma_B is read by both of obs_B's endpoints: a structural parameter read through `fixed`;
    // sd_C by obs_C alone: a residual parameter, held positive.
    assert!(has_entry(&imported, "shared noise parameters"));
    let parameter = |id: &str| {
        imported.package["scientific_model"]["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["id"] == id)
            .unwrap_or_else(|| panic!("no parameter {id}"))
            .clone()
    };
    assert_eq!(parameter("sigma_B")["role"], "structural");
    assert_eq!(parameter("sd_C")["role"], "residual");
    assert_eq!(parameter("sd_C")["domain"], "positive");
    let held = serde_json::to_value(&imported.request.held)
        .unwrap()
        .to_string();
    assert!(held.contains("\"sd_C\""), "{held}");
    // One record value serves both endpoints that read the placeholder noise_A.
    let declarations =
        serde_json::to_value(&imported.measurements).unwrap()["record_values"].clone();
    let noise_a = declarations
        .as_array()
        .unwrap()
        .iter()
        .find(|d| d["id"] == "petab_noise_noise_A")
        .unwrap()
        .clone();
    assert_eq!(noise_a["endpoints"], json!(["obs_A", "obs_D"]));
}

#[test]
fn each_bound_shape_gets_its_domain_box_or_scale_and_a_declared_start() {
    let parameters = "parameterId\tlowerBound\tupperBound\tnominalValue\testimate
kf\t0.001\tinf\t\ttrue
offset\t-10\tinf\t0.1\ttrue
sigma_B\t0.001\t1000\t\ttrue
";
    let imported = import(&write_problem(
        "bound-shapes",
        &[("parameters.tsv", parameters.to_string())],
    ));
    let domain = |id: &str| {
        imported.package["scientific_model"]["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["id"] == id)
            .unwrap_or_else(|| panic!("no parameter {id}"))["domain"]
            .clone()
    };
    // kf starts at its model value on a shifted log chart, offset on one above -10; sigma_B,
    // with no start of its own, at the geometric middle of its box.
    assert_eq!(domain("kf"), json!({"greater_than": {"lower": 0.001}}));
    assert_eq!(domain("offset"), json!({"greater_than": {"lower": -10.0}}));
    assert!(imported
        .declared
        .iter()
        .any(|d| d.starts_with("start of sigma_B: 1 ")));

    // An upper bound alone, an unbounded real coordinate with its declared unit, a held
    // residual parameter, and a start on its box's side.
    let parameters = "parameterId\tlowerBound\tupperBound\tnominalValue\testimate
kf\t0.001\t1000\t0.001\ttrue
offset\t-inf\tinf\t0.1\ttrue
sigma_B\t\t\t0.2\tfalse
kr_cap\t-inf\t10\t0.6\ttrue
";
    let imported = import(&write_problem(
        "bound-shapes-2",
        &[
            ("parameters.tsv", parameters.to_string()),
            (
                "conditions.tsv",
                CONDITIONS.replace("drug\tkr\t0.6", "drug\tkr\tkr_cap"),
            ),
        ],
    ));
    let parameter = |id: &str| {
        imported.package["scientific_model"]["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["id"] == id)
            .unwrap_or_else(|| panic!("no parameter {id}"))
            .clone()
    };
    assert_eq!(
        parameter("kr_cap")["domain"],
        json!({"less_than": {"upper": 10.0}})
    );
    assert_eq!(parameter("offset")["domain"], "real");
    assert!(imported
        .declared
        .iter()
        .any(|d| d.contains("the start of kf, 0.001, lies on its bound")));
    assert!(imported
        .declared
        .iter()
        .any(|d| d.contains("the unit of the real coordinate offset")));
    let request = serde_json::to_value(&imported.request).unwrap();
    assert_eq!(
        request["trust_region_step"]["scales"],
        json!([{"target": {"kind": "parameter", "id": "offset"}, "scale": 1.0}])
    );

    // Bounds [0, inf) on a log chart and a finite box on a real coordinate, a midpoint start.
    let parameters = "parameterId\tlowerBound\tupperBound\tnominalValue\testimate
kf\t0\tinf\t0.7\ttrue
offset\t-10\t10\t\ttrue
sigma_B\t0.001\t1000\t0.2\ttrue
";
    let imported = import(&write_problem(
        "bound-shapes-3",
        &[("parameters.tsv", parameters.to_string())],
    ));
    let kf = imported.package["scientific_model"]["parameters"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["id"] == "kf")
        .unwrap()
        .clone();
    assert_eq!(kf["domain"], "positive");
    assert!(imported
        .declared
        .iter()
        .any(|d| d.starts_with("start of offset: 0 ")));
}

#[test]
fn periods_without_measurements_or_with_only_an_equilibrium_are_read_as_written() {
    let imported = import(&write_problem(
        "periods",
        &[
            (
                "experiments.tsv",
                format!("{EXPERIMENTS}e4\t0\thigh\ne5\t-inf\tpre\ne6\t1\thigh\n"),
            ),
            (
                "measurements.tsv",
                format!(
                    "{}obs_A\te5\tinf\t2\t\t0.1\nobs_A\te6\t2\t5\t\t0.1\n",
                    measurements_tsv()
                ),
            ),
        ],
    ));
    // e4 is named by no measurement: kept out, by name.
    assert!(imported
        .certificate
        .entries
        .iter()
        .any(|e| e.construct == "experiment e4" && matches!(e.class, TranslationClass::Exact)));
    assert!(imported.protocol.experiments.iter().all(|e| e.id != "e4"));
    let protocol = serde_json::to_value(&imported.protocol).unwrap();
    let experiment = |id: &str| {
        protocol["experiments"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["id"] == id)
            .unwrap()
            .clone()
    };
    // e5: an equilibrium alone, its steady-state row read at the start.
    assert_eq!(experiment("e5")["initial_state"]["policy"], "equilibrated");
    let rows = serde_json::to_value(&imported.measurements).unwrap()["rows"].clone();
    let e5_row = rows
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["experiment"] == "e5")
        .unwrap()
        .clone();
    assert_eq!(e5_row["time"], 0.0);
    // e6 starts at 1: a state start there.
    assert_eq!(
        experiment("e6")["interventions"][0],
        json!({"time": 1.0, "action": {"kind": "state_start"}})
    );
}

#[test]
fn a_problem_with_no_condition_or_experiment_table_and_no_state_is_read() {
    let model = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="{L3V2}" level="3" version="2">
  <model id="constant" timeUnits="second">
    <listOfParameters>
      <parameter id="level" value="2" constant="true"/>
      <parameter id="shown" constant="false"/>
    </listOfParameters>
    <listOfRules>
      <assignmentRule variable="shown"><math xmlns="http://www.w3.org/1998/Math/MathML"><ci>level</ci></math></assignmentRule>
    </listOfRules>
  </model>
</sbml>"#
    );
    let yaml = "format_version: 2.0.0
parameter_files: [parameters.tsv]
model_files:
  constant:
    location: model.xml
    language: sbml
observable_files: [observables.tsv]
measurement_files: [measurements.tsv]
";
    let problem = write_problem(
        "stateless",
        &[
            ("problem.yaml", yaml.to_string()),
            ("model.xml", model),
            (
                "parameters.tsv",
                "parameterId\tlowerBound\tupperBound\tnominalValue\testimate\nlevel\t0.1\t10\t2\ttrue\nsd\t0.01\t1\t0.5\ttrue\n"
                    .to_string(),
            ),
            (
                "observables.tsv",
                "observableId\tobservableFormula\tnoiseFormula\nobs\tshown\tsd\n".to_string(),
            ),
            (
                "measurements.tsv",
                "observableId\texperimentId\ttime\tmeasurement\nobs\t\t1\t2.1\nobs\t\t2\t1.9\n"
                    .to_string(),
            ),
        ],
    );
    let imported = import(&problem);
    assert!(imported
        .declared
        .iter()
        .any(|d| d.contains("petab_constant_state")));
    assert_eq!(imported.protocol.experiments.len(), 1);
    assert_eq!(imported.protocol.experiments[0].id, "petab_model");
    // The objective at the nominal values is the normal density of the two rows about 2.
    let package = package_of(&imported.package);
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
    let half_ln_2pi = 0.5 * ln(2.0 * std::f64::consts::PI);
    let expected: f64 = [2.1_f64, 1.9]
        .iter()
        .map(|y| half_ln_2pi + ln(0.5) + 0.5 * ((y - 2.0) / 0.5).powi(2))
        .sum();
    let total = result.total.unwrap();
    assert!(
        (total - expected).abs() <= 1e-9,
        "{total} against {expected}"
    );
}

#[test]
fn condition_values_read_held_parameters_constants_and_placeholders_name_parameters() {
    // drug sets kr to the held kh (0.6), pre to V * 0.05 (0.1): the base problem's values, so the
    // closed form holds. e3's scale is the estimated scale_e3 (nominal 3).
    let imported = import(&write_problem(
        "held-values",
        &[
            (
                "model.xml",
                sbml().replace(
                    "</listOfParameters>",
                    "<parameter id=\"kh\" value=\"0.6\" constant=\"true\"/></listOfParameters>",
                ),
            ),
            (
                "parameters.tsv",
                format!("{PARAMETERS}kh\t\t\t0.6\tfalse\nscale_e3\t0.1\t10\t3\ttrue\n"),
            ),
            (
                "conditions.tsv",
                CONDITIONS
                    .replace("drug\tkr\t0.6", "drug\tkr\tkh")
                    .replace("pre\tkr\t0.1", "pre\tkr\tV * 0.05"),
            ),
            (
                "measurements.tsv",
                measurements_tsv().replace("\t3\t\n", "\tscale_e3\t\n"),
            ),
        ],
    ));
    let held = serde_json::to_value(&imported.request.held)
        .unwrap()
        .to_string();
    assert!(held.contains("\"kh\""), "{held}");
    assert!(!held.contains("scale_e3"), "{held}");
    holds_the_closed_form(&imported, 0.0);
}

#[test]
fn a_selected_value_with_a_zero_model_value_needs_one_selector_and_a_state_target_reads_a_parameter(
) {
    let kr_element = format!("<parameter id=\"kr\" value=\"{KR}\" constant=\"true\"/>");
    let imported = import(&write_problem(
        "one-selector",
        &[
            ("model.xml", sbml().replace(&kr_element, "<parameter id=\"kr\" value=\"0\" constant=\"true\"/>")),
            ("parameters.tsv", format!("{PARAMETERS}kr_drug\t0.01\t10\t0.6\ttrue\na_high\t1\t20\t8\ttrue\n")),
            (
                "conditions.tsv",
                "conditionId\ttargetId\ttargetValue\nhigh\tA\ta_high\ndrug\tkr\tkr_drug\npre\tB\t1\n"
                    .to_string(),
            ),
        ],
    ));
    let entry = imported
        .certificate
        .entries
        .iter()
        .find(|e| e.construct == "condition-specific values of kr")
        .unwrap();
    assert!(
        entry.explanation.ends_with("(petab_select_kr__1)"),
        "{}",
        entry.explanation
    );
    // The state target's value reads the estimated a_high: a model parameter of the package.
    let ids: Vec<&str> = imported.package["scientific_model"]["parameters"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p["id"].as_str().unwrap())
        .collect();
    assert!(ids.contains(&"a_high"), "{ids:?}");
}

#[test]
fn an_initial_assignment_the_problem_replaces_is_removed_with_its_value_written() {
    let kf_element = format!("<parameter id=\"kf\" value=\"{KF}\" constant=\"true\"/>");
    let imported = import(&write_problem(
        "replaced-assignment",
        &[(
            "model.xml",
            sbml()
                .replace(&kf_element, "<parameter id=\"kf\" constant=\"true\"/>")
                .replace(
                    "<listOfReactions>",
                    "<listOfInitialAssignments/><listOfRules/><listOfReactions>",
                )
                .replace(
                    "<listOfInitialAssignments/>",
                    "<listOfInitialAssignments><initialAssignment symbol=\"kf\"><math xmlns=\"http://www.w3.org/1998/Math/MathML\"><cn>5</cn></math></initialAssignment></listOfInitialAssignments>",
                ),
        )],
    ));
    assert!(has_entry(&imported, "initial assignment of kf"));
    // kf starts at the table's nominal 0.7, not the assignment's 5: the closed form holds.
    holds_the_closed_form(&imported, 0.0);
}

#[test]
fn a_parameter_condition_on_a_compartment_is_read_as_its_covariate() {
    // A condition sets V; the model reads V wherever it read the compartment's size.
    let imported = import(&write_problem(
        "compartment-covariate",
        &[("conditions.tsv", format!("{CONDITIONS}high\tV\t2\n"))],
    ));
    let covariates: Vec<&str> = imported
        .protocol
        .covariates
        .iter()
        .map(|c| c.id.as_str())
        .collect();
    assert!(covariates.contains(&"V"), "{covariates:?}");
    fn reads(value: &Value, op: &str, id: &str) -> bool {
        match value {
            Value::Object(map) => {
                (map.get("op") == Some(&json!(op)) && map.get("id") == Some(&json!(id)))
                    || map.values().any(|v| reads(v, op, id))
            }
            Value::Array(items) => items.iter().any(|v| reads(v, op, id)),
            _ => false,
        }
    }
    let model = &imported.package["scientific_model"];
    assert!(reads(model, "covariate", "V"));
    assert!(!reads(model, "fixed", "V"));
}

/// An estimated SBML parameter that only an observable formula reads is read: `gain` scales
/// `obs_A`, the model's own value 3 is replaced by the table's start 1, and with gain = 1 every
/// prediction and the objective are the closed form's.
#[test]
fn a_parameter_only_an_observable_formula_reads_is_estimated_and_reaches_the_likelihood() {
    let imported = import(&write_problem(
        "observable-only-parameter",
        &[
            (
                "model.xml",
                sbml().replace(
                    "</listOfParameters>",
                    "<parameter id=\"gain\" value=\"3\" constant=\"true\"/></listOfParameters>",
                ),
            ),
            (
                "parameters.tsv",
                format!("{PARAMETERS}gain\t0.1\t10\t1\ttrue\n"),
            ),
            (
                "observables.tsv",
                OBSERVABLES.replace("\tA\tnoise_A", "\tgain * A\tnoise_A"),
            ),
        ],
    ));
    let held = serde_json::to_value(&imported.request.held)
        .unwrap()
        .to_string();
    assert!(!held.contains("\"gain\""), "gain is estimated: {held}");
    let gain = imported.package["scientific_model"]["parameters"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["id"] == "gain")
        .expect("gain is a model parameter")
        .clone();
    assert_eq!(gain["value"], 1.0);
    holds_the_closed_form(&imported, 0.0);
}

/// Periods a protocol cannot state (issue #479): `drug` changes the rate `kr` at 3 in `e1` alone,
/// and `bump` adds to A and sets B from A at 4 in `e3`, both read before either changes. Each is an
/// event of the model, held here to the closed form pieced at the period's time.
#[test]
fn later_periods_that_change_a_parameter_or_read_the_state_hold_the_closed_form() {
    let rows: [(&str, &str, f64); 9] = [
        ("e1", "obs_A", 1.0),
        ("e1", "obs_A", 3.0),
        ("e1", "obs_A", 4.5),
        ("e1", "obs_B", 6.0),
        ("e3", "obs_A", 3.0),
        ("e3", "obs_A", 4.0),
        ("e3", "obs_B", 4.0),
        ("e3", "obs_A", 5.0),
        ("e3", "obs_B", 7.0),
    ];
    let mut measurements =
        "observableId\texperimentId\ttime\tmeasurement\tobservableParameters\tnoiseParameters\n"
            .to_string();
    for (e, o, t) in rows {
        let (scale, noise) = if o == "obs_B" { ("2", "") } else { ("", "0.1") };
        measurements.push_str(&format!("{o}\t{e}\t{t}\t2.5\t{scale}\t{noise}\n"));
    }
    let imported = import(&write_problem(
        "period-events",
        &[
            (
                "conditions.tsv",
                format!("{CONDITIONS}bump\tA\tA + 1\nbump\tB\t2 * A\n"),
            ),
            (
                "experiments.tsv",
                "experimentId\ttime\tconditionId\ne1\t0\thigh\ne1\t3\tdrug\ne3\t0\t\ne3\t4\tbump\n"
                    .to_string(),
            ),
            ("measurements.tsv", measurements),
        ],
    ));
    assert!(has_entry(&imported, "later periods"));
    let expected = |experiment: &str, observable: &str, t: f64| -> f64 {
        let (a, b) = if experiment == "e1" {
            if t < 3.0 {
                closed_form(8.0, 0.0, KR, t)
            } else {
                let (a, b) = closed_form(8.0, 0.0, KR, 3.0);
                closed_form(a, b, 0.6, t - 3.0)
            }
        } else if t < 4.0 {
            closed_form(A0, 0.0, KR, t)
        } else {
            let (a, _) = closed_form(A0, 0.0, KR, 4.0);
            closed_form(a + 1.0, 2.0 * a, KR, t - 4.0)
        };
        if observable == "obs_B" {
            2.0 * b + 0.1
        } else {
            a
        }
    };
    let package = package_of(&imported.package);
    let mut request = imported.request.clone();
    request.max_iterations = Some(0);
    let policy = RuntimePolicy::default();
    let result = mantra_qsp::fit::fit(
        &package,
        &imported.protocol,
        &imported.measurements,
        &request,
        &policy,
    )
    .unwrap();
    let half_ln_2pi = 0.5 * ln(2.0 * std::f64::consts::PI);
    let nll: f64 = rows
        .iter()
        .map(|&(e, o, t)| {
            let m = expected(e, o, t);
            if o == "obs_B" {
                half_ln_2pi + ln(0.2) + 0.5 * ((2.5 - m) / 0.2).powi(2)
            } else {
                half_ln_2pi + ln(0.1) + ln(2.5) + 0.5 * ((ln(2.5) - ln(m)) / 0.1).powi(2)
            }
        })
        .sum();
    let total = result.total.expect("every experiment evaluated");
    assert!(
        (total - nll).abs() <= 1e-5 * nll.abs(),
        "objective {total} against PEtab's {nll}"
    );
    let trajectories =
        mantra_qsp::trajectories::simulate(&package, &imported.protocol, None, &policy).unwrap();
    for (e, o, t) in rows {
        let experiment = trajectories.experiments.iter().find(|x| x.id == e).unwrap();
        let endpoint = experiment
            .endpoints
            .iter()
            .find(|x| x.endpoint == o)
            .unwrap();
        let at = endpoint.times.iter().position(|x| *x == t).unwrap();
        let (got, wanted) = (endpoint.values[at], expected(e, o, t));
        assert!(
            (got - wanted).abs() <= 1e-6 * wanted.abs().max(1.0),
            "{e} {o} at {t}: {got} against {wanted}"
        );
    }
}

/// A start outside its bounds is the point the problem states: it imports, is said so, and a fit
/// refuses it; a parameter only a prior reads is left out by name.
#[test]
fn a_start_outside_its_bounds_and_an_unread_parameter_are_read_and_named() {
    let imported = import(&write_problem(
        "start-outside",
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
                format!(
                    "{}unused\t0.1\t10\t1\ttrue\n",
                    PARAMETERS.replace("kf\t0.001\t1000\t0.7", "kf\t1\t1000\t0.7")
                ),
            ),
        ],
    ));
    assert!(imported
        .declared
        .iter()
        .any(|line| line.contains("the start of kf, 0.7, lies outside its bounds [1, 1000]")));
    assert!(has_entry(&imported, "parameter unused"));
    let ids = imported.package["scientific_model"]["parameters"].to_string();
    assert!(!ids.contains("unused"));
    let package = package_of(&imported.package);
    let fit = |iterations: Option<u32>| {
        let mut request = imported.request.clone();
        request.max_iterations = iterations.map(|n| n as _);
        mantra_qsp::fit::fit(
            &package,
            &imported.protocol,
            &imported.measurements,
            &request,
            &RuntimePolicy::default(),
        )
    };
    assert!(fit(None).is_err(), "a fit started outside its box");
}

/// The measurement table of `rows`: `(observable, time as written)` in `e1`, each of value 2.5.
fn rows_of_e1(rows: &[(&str, &str)]) -> String {
    let mut out =
        "observableId\texperimentId\ttime\tmeasurement\tobservableParameters\tnoiseParameters\n"
            .to_string();
    for (observable, time) in rows {
        let (scale, noise) = match *observable {
            "obs_B" => ("2", ""),
            _ => ("", "0.1"),
        };
        out.push_str(&format!(
            "{observable}\te1\t{time}\t2.5\t{scale}\t{noise}\n"
        ));
    }
    out
}

/// The problem's objective at its nominal values.
fn total(imported: &mantra_exchange::PetabImport) -> f64 {
    let mut request = imported.request.clone();
    request.max_iterations = Some(0);
    mantra_qsp::fit::fit(
        &package_of(&imported.package),
        &imported.protocol,
        &imported.measurements,
        &request,
        &RuntimePolicy::default(),
    )
    .unwrap()
    .total
    .expect("every experiment evaluated")
}

/// `0.5 ln(2 pi) + ln s + r^2 / 2` of the record 2.5 against `m`, on the log scale where `log`.
fn nll_of(m: f64, sigma: f64, log: bool) -> f64 {
    let y: f64 = 2.5;
    let (residual, jacobian) = if log {
        (ln(y) - ln(m), ln(y))
    } else {
        (y - m, 0.0)
    };
    0.5 * ln(2.0 * std::f64::consts::PI) + ln(sigma) + jacobian + 0.5 * (residual / sigma).powi(2)
}

/// A period that changes a compartment's size keeps the concentrations in it, reads one it gives in
/// the new size, and goes before the model's own event at its instant (PEtab v2, "Reinitialization
/// semantics"). An event of SBML keeps the amounts: read as one, the period would halve B at 3, and
/// after the event would undo what that did.
#[test]
fn a_period_that_resizes_a_compartment_keeps_concentrations_and_goes_before_the_events() {
    let time = "<csymbol encoding=\"text\" \
                definitionURL=\"http://www.sbml.org/sbml/symbols/time\">t</csymbol>";
    let event = format!(
        "</listOfReactions><listOfEvents><event id=\"double\" useValuesFromTriggerTime=\"true\">\
         <trigger initialValue=\"true\" persistent=\"true\"><math xmlns=\"{MATHML}\"><apply><geq/>\
         {time}<cn>3</cn></apply></math></trigger><listOfEventAssignments>\
         <eventAssignment variable=\"V\"><math xmlns=\"{MATHML}\"><apply><times/><cn>2</cn>\
         <ci>V</ci></apply></math></eventAssignment></listOfEventAssignments></event></listOfEvents>"
    );
    let rows = [
        ("obs_A", "2"),
        ("obs_B", "2"),
        ("obs_A", "4"),
        ("obs_B", "4"),
    ];
    let problem = |name: &str, model: String| {
        import(&write_problem(
            name,
            &[
                ("model.xml", model),
                (
                    "conditions.tsv",
                    format!("{CONDITIONS}grow\tV\t2 * V\ngrow\tA\t5\n"),
                ),
                (
                    "experiments.tsv",
                    "experimentId\ttime\tconditionId\ne1\t0\thigh\ne1\t3\tgrow\n".to_string(),
                ),
                ("measurements.tsv", rows_of_e1(&rows)),
            ],
        ))
    };
    let (a2, b2) = closed_form(8.0, 0.0, KR, 2.0);
    let (_, b3) = closed_form(8.0, 0.0, KR, 3.0);
    let expected = |after: (f64, f64)| {
        nll_of(a2, 0.1, true)
            + nll_of(2.0 * b2 + 0.1, 0.2, false)
            + nll_of(after.0, 0.1, true)
            + nll_of(2.0 * after.1 + 0.1, 0.2, false)
    };
    for (name, model, wanted) in [
        ("resized", sbml(), expected(closed_form(5.0, b3, KR, 1.0))),
        (
            "resized-before-an-event",
            sbml().replace("</listOfReactions>", &event),
            expected(closed_form(2.5, 0.5 * b3, KR, 1.0)),
        ),
    ] {
        let got = total(&problem(name, model));
        assert!(
            (got - wanted).abs() <= 1e-5 * wanted.abs(),
            "{name}: {got} against {wanted}"
        );
    }
}

/// An event that a period may change under is read as PEtab reads it or refused: with a delay, or
/// with another event that changes what it reads, reading its values later would be another event.
#[test]
fn an_event_that_would_read_the_state_before_a_period_is_refused() {
    let event = |id: &str, at: &str, delay: &str, target: &str, reads: &str| {
        format!(
            "<event id=\"{id}\" useValuesFromTriggerTime=\"true\"><trigger initialValue=\"true\" \
             persistent=\"true\"><math xmlns=\"{MATHML}\"><apply><geq/><csymbol encoding=\"text\" \
             definitionURL=\"http://www.sbml.org/sbml/symbols/time\">t</csymbol>{at}</apply></math>\
             </trigger>{delay}<listOfEventAssignments><eventAssignment variable=\"{target}\">\
             <math xmlns=\"{MATHML}\"><ci>{reads}</ci></math></eventAssignment>\
             </listOfEventAssignments></event>"
        )
    };
    let delay = format!("<delay><math xmlns=\"{MATHML}\"><cn>1</cn></math></delay>");
    let result = |name: &str, events: String| {
        let problem = write_problem(
            name,
            &[
                (
                    "model.xml",
                    sbml().replace(
                        "</listOfReactions>",
                        &format!("</listOfReactions><listOfEvents>{events}</listOfEvents>"),
                    ),
                ),
                ("conditions.tsv", format!("{CONDITIONS}bump\tA\tA + 1\n")),
                (
                    "experiments.tsv",
                    "experimentId\ttime\tconditionId\ne1\t0\thigh\ne1\t3\tbump\n".to_string(),
                ),
                (
                    "measurements.tsv",
                    rows_of_e1(&[("obs_A", "2"), ("obs_B", "2")]),
                ),
            ],
        );
        import_petab(&problem, &lossy_request()).map_err(|e| e.to_string())
    };
    let needle = "reads A, which the period changes, as it was before";
    let late = event("late", "<cn>3</cn>", &delay, "B", "A");
    let error = result("event-late", late.clone()).unwrap_err();
    assert!(error.contains(needle), "{error}");
    let two = event("one", "<cn>3</cn>", "", "B", "A") + &event("two", "<cn>3</cn>", "", "A", "B");
    let error = result("event-two", two).unwrap_err();
    assert!(error.contains(needle), "{error}");
    let moving = event("moving", "<ci>kf</ci>", &delay, "B", "A");
    let error = result("event-moving", moving).unwrap_err();
    assert!(error.contains(needle), "{error}");
    // At another instant the period has been applied, or not yet, whichever way it is read.
    result("event-apart", late.replace("<cn>3</cn>", "<cn>4</cn>")).unwrap();
}

/// A noise formula reads the model as its expressions do: a parameter by its value, a species as
/// its concentration (as its amount, `A` would be twice this).
#[test]
fn a_noise_formula_reads_the_models_parameters_and_species() {
    let rows = [("obs_B", "1"), ("obs_B", "2")];
    let imported = import(&write_problem(
        "noise-reads-model",
        &[
            (
                "observables.tsv",
                OBSERVABLES.replace("\tsigma_B\tnormal", "\tsigma_B * kf + 0.1 * A\tnormal"),
            ),
            ("measurements.tsv", rows_of_e1(&rows)),
        ],
    ));
    let wanted: f64 = [1.0, 2.0]
        .iter()
        .map(|&t| {
            let (a, b) = closed_form(8.0, 0.0, KR, t);
            nll_of(2.0 * b + 0.1, 0.2 * KF + 0.1 * a, false)
        })
        .sum();
    let got = total(&imported);
    assert!(
        (got - wanted).abs() <= 1e-5 * wanted.abs(),
        "{got} against {wanted}"
    );
}

/// One period and measurements at `inf` alone are that period's steady state; `ln` is `log`; a
/// condition's target nothing reads and a held parameter's bounds change nothing.
#[test]
fn a_steady_state_after_one_period_and_what_has_no_effect_are_read() {
    let imported = import(&write_problem(
        "steady-after-start",
        &[
            (
                "model.xml",
                sbml().replace(
                    "</listOfParameters>",
                    "<parameter id=\"flag\" value=\"0\" constant=\"true\"/></listOfParameters>",
                ),
            ),
            (
                "conditions.tsv",
                "conditionId\ttargetId\ttargetValue\nhigh\tA\t8\nhigh\tflag\t1\n".to_string(),
            ),
            (
                "experiments.tsv",
                "experimentId\ttime\tconditionId\ne1\t0\thigh\n".to_string(),
            ),
            (
                "observables.tsv",
                OBSERVABLES.replace("obs_A\tA\t", "obs_A\texp(ln(A))\t"),
            ),
            (
                "parameters.tsv",
                format!("{PARAMETERS}kr\t0\t0\t0.3\tfalse\n"),
            ),
            (
                "measurements.tsv",
                rows_of_e1(&[("obs_A", "inf"), ("obs_B", "inf")]),
            ),
        ],
    ));
    assert!(has_entry(&imported, "steady-state measurements"));
    assert!(has_entry(&imported, "condition targets without effect"));
    let (a, b) = (8.0 * KR / (KF + KR), 8.0 * KF / (KF + KR));
    let wanted = nll_of(a, 0.1, true) + nll_of(2.0 * b + 0.1, 0.2, false);
    let got = total(&imported);
    assert!(
        (got - wanted).abs() <= 1e-5 * wanted.abs(),
        "{got} against {wanted}"
    );
}

/// An initial value that reads the time holds for a simulation that starts at 0 and no other; a held
/// entry nothing reads changes nothing, and one estimated is refused.
#[test]
fn an_initial_value_that_reads_the_time_needs_a_start_at_zero_and_held_unread_entries_are_left_out()
{
    let time = "<csymbol encoding=\"text\" \
                definitionURL=\"http://www.sbml.org/sbml/symbols/time\">t</csymbol>";
    let model = sbml_with(&assignment(
        "q",
        &format!("<apply><plus/><cn>1</cn>{time}</apply>"),
    ))
    .replace(
        "</listOfParameters>",
        "<parameter id=\"q\" constant=\"true\"/></listOfParameters>",
    );
    let problem = |name: &str, start: &str| {
        import(&write_problem(
            name,
            &[
                ("model.xml", model.clone()),
                (
                    "parameters.tsv",
                    format!("{PARAMETERS}extra\t0.1\t10\t1\tfalse\n"),
                ),
                (
                    "experiments.tsv",
                    format!("experimentId\ttime\tconditionId\ne1\t{start}\thigh\n"),
                ),
                (
                    "measurements.tsv",
                    rows_of_e1(&[("obs_A", "2"), ("obs_B", "2")]),
                ),
            ],
        ))
    };
    let _ = problem("time-at-zero", "0");
    let error = refusal(
        "time-at-one",
        &[
            ("model.xml", model.clone()),
            (
                "experiments.tsv",
                "experimentId\ttime\tconditionId\ne1\t1\thigh\n".to_string(),
            ),
            (
                "measurements.tsv",
                rows_of_e1(&[("obs_A", "2"), ("obs_B", "2")]),
            ),
        ],
        &lossy_request(),
    );
    assert!(
        error.contains("reads the time, and experiment e1 starts at 1 and not at 0"),
        "{error}"
    );
}

/// A pre-equilibration runs on through every switch in time, so it settles under the rate after
/// the last one, and the experiment itself starts at 0 with the switch at 3 still to come.
#[test]
fn a_pre_equilibration_settles_after_the_last_switch_in_time() {
    let time = "<csymbol encoding=\"text\" \
                definitionURL=\"http://www.sbml.org/sbml/symbols/time\">t</csymbol>";
    let rate = format!(
        "<piecewise><piece><cn>0</cn><apply><lt/>{time}<cn>3</cn></apply></piece>\
         <otherwise><ci>kf</ci></otherwise></piecewise>"
    );
    let imported = import(&write_problem(
        "settles-late",
        &[
            (
                "model.xml",
                sbml().replace("<ci>kf</ci><ci>A</ci>", &format!("{rate}<ci>A</ci>")),
            ),
            (
                "experiments.tsv",
                "experimentId\ttime\tconditionId\ne1\t-inf\t\ne1\t0\t\n".to_string(),
            ),
            ("conditions.tsv", CONDITIONS.replace("pre\tkr\t0.1\n", "")),
            (
                "measurements.tsv",
                rows_of_e1(&[("obs_A", "0"), ("obs_B", "2")]),
            ),
        ],
    ));
    assert!(has_entry(&imported, "time in a pre-equilibration"));
    let settled = A0 * KF / (KF + KR);
    // Until 3 nothing makes B, and it goes back to A.
    let later = settled * mantra_types::math::exp(-KR * 2.0);
    let wanted = nll_of(A0 - settled, 0.1, true) + nll_of(2.0 * later + 0.1, 0.2, false);
    let got = total(&imported);
    assert!(
        (got - wanted).abs() <= 1e-5 * wanted.abs(),
        "{got} against {wanted}"
    );
}

fn lines(text: &str, keep: &[usize]) -> String {
    let all: Vec<&str> = text.lines().collect();
    keep.iter().map(|&i| format!("{}\n", all[i])).collect()
}

/// `e1` starts under a condition that sets `kr` and a later period changes it; `e3` does not set it
/// and starts at the model's own value. A first value lost to the later one, or given to both
/// experiments, misses one of the two.
#[test]
fn a_parameter_set_at_the_start_and_changed_later_holds_each_experiments_first_value() {
    let mut measurements = rows_of_e1(&[("obs_A", "1"), ("obs_A", "4")]);
    measurements.push_str("obs_A\te3\t1\t2.5\t\t0.1\nobs_A\te3\t4\t2.5\t\t0.1\n");
    let imported = import(&write_problem(
        "first-value",
        &[
            (
                "experiments.tsv",
                "experimentId\ttime\tconditionId\ne1\t0\tpre\ne1\t3\tdrug\ne3\t0\t\ne3\t3\tdrug\n"
                    .to_string(),
            ),
            ("measurements.tsv", measurements),
            // Only `obs_A` is measured, so only its line and `kf` stay in the tables.
            ("parameters.tsv", lines(PARAMETERS, &[0, 1])),
            ("observables.tsv", lines(OBSERVABLES, &[0, 2])),
        ],
    ));
    let at = |first: f64, t: f64| {
        if t < 3.0 {
            closed_form(A0, 0.0, first, t).0
        } else {
            let (a, b) = closed_form(A0, 0.0, first, 3.0);
            closed_form(a, b, 0.6, t - 3.0).0
        }
    };
    let nll: f64 = [(0.1, 1.0), (0.1, 4.0), (KR, 1.0), (KR, 4.0)]
        .into_iter()
        .map(|(first, t)| nll_of(at(first, t), 0.1, true))
        .sum();
    let total = total(&imported);
    assert!(
        (total - nll).abs() <= 1e-5 * nll.abs(),
        "{total} against {nll}"
    );
}

/// A later period's value may read an entry of the parameter table (`A + offset`, 0.1), and a
/// period that names no condition changes nothing.
#[test]
fn a_later_period_reads_the_parameter_table_and_an_empty_one_changes_nothing() {
    let imported = import(&write_problem(
        "period-reads-table",
        &[
            (
                "conditions.tsv",
                format!("{CONDITIONS}bump\tA\tA + offset\n"),
            ),
            (
                "experiments.tsv",
                "experimentId\ttime\tconditionId\ne1\t0\thigh\ne1\t2\t\ne1\t3\tbump\n".to_string(),
            ),
            (
                "measurements.tsv",
                rows_of_e1(&[("obs_A", "2.5"), ("obs_A", "4"), ("obs_B", "4")]),
            ),
        ],
    ));
    let (a, b) = closed_form(8.0, 0.0, KR, 3.0);
    let (after, produced) = closed_form(a + 0.1, b, KR, 1.0);
    let nll = nll_of(closed_form(8.0, 0.0, KR, 2.5).0, 0.1, true)
        + nll_of(after, 0.1, true)
        + nll_of(2.0 * produced + 0.1, 0.2, false);
    let total = total(&imported);
    assert!(
        (total - nll).abs() <= 1e-5 * nll.abs(),
        "{total} against {nll}"
    );
}

/// What a later period, an event of the model, cannot be: each refused by name.
#[test]
fn what_a_later_period_cannot_change_is_refused_by_name() {
    const TWO: &str = "experimentId\ttime\tconditionId\ne1\t0\thigh\ne1\t3\tbump\n";
    let problem = |bump: &str| {
        vec![
            ("conditions.tsv", format!("{CONDITIONS}{bump}\n")),
            ("experiments.tsv", TWO.to_string()),
            ("measurements.tsv", rows_of_e1(&[("obs_A", "2")])),
        ]
    };
    let with = |bump: &str, more: Vec<(&'static str, String)>| {
        let mut files = problem(bump);
        files.extend(more);
        files
    };
    let trigger = |condition: &str| {
        sbml().replace(
            "</listOfReactions>",
            &format!(
                "</listOfReactions><listOfEvents><event id=\"own\" useValuesFromTriggerTime=\"true\">\
                 <trigger initialValue=\"true\" persistent=\"true\"><math xmlns=\"{MATHML}\">{condition}\
                 </math></trigger><listOfEventAssignments><eventAssignment variable=\"B\"><math \
                 xmlns=\"{MATHML}\"><cn>1</cn></math></eventAssignment></listOfEventAssignments>\
                 </event></listOfEvents>"
            ),
        )
    };
    let time =
        "<csymbol encoding=\"text\" definitionURL=\"http://www.sbml.org/sbml/symbols/time\">\
                t</csymbol>";
    let cases: Vec<Case> = vec![
        (
            "later-table-entry",
            problem("bump\tA\tA + 1\nbump\tkf\t2"),
            "sets kf, which is listed in the parameter table",
        ),
        (
            "later-unknown",
            problem("bump\tA\tA + 1\nbump\tnothing\t2"),
            "target nothing is neither a species nor a constant parameter or compartment",
        ),
        (
            "later-time",
            problem("bump\tA\tA + time"),
            "gives A a value that reads `time`",
        ),
        (
            "later-undeclared",
            problem("bump\tA\tA + zz"),
            "gives A a value that reads `zz`, which neither the model nor the parameter table",
        ),
        (
            "later-claimed",
            with(
                "bump\tA\tA + 1",
                vec![(
                    "model.xml",
                    sbml().replace(
                        "</listOfParameters>",
                        "<parameter id=\"petab_e1_period_2\" value=\"1\" constant=\"true\"/></listOfParameters>",
                    ),
                )],
            ),
            "the import's id `petab_e1_period_2` is already used in the model",
        ),
        (
            "first-reads-moved",
            with(
                "bump\tkr\t0.6\nstart\tA\t10 * kr",
                vec![(
                    "experiments.tsv",
                    TWO.replace("\thigh", "\tstart"),
                )],
            ),
            "condition start's value for A reads kr, which a later period changes",
        ),
        (
            "first-assigned",
            with(
                "bump\tkr\t0.6",
                vec![
                    ("model.xml", sbml_with(&assignment("kr", "<cn>0.3</cn>"))),
                    ("experiments.tsv", TWO.replace("\thigh", "\tpre")),
                ],
            ),
            "condition pre sets kr, which has an initial assignment in the model",
        ),
        (
            "gate-condition",
            vec![
                (
                    "conditions.tsv",
                    format!("{CONDITIONS}bump\tA\tA + 1\npetab_in_e1\tA\t2\n"),
                ),
                (
                    "experiments.tsv",
                    format!("{TWO}e3\t0\tpetab_in_e1\n"),
                ),
                (
                    "measurements.tsv",
                    format!("{}obs_A\te3\t1\t2.5\t\t0.1\n", rows_of_e1(&[("obs_A", "2")])),
                ),
            ],
            "the import's condition id `petab_in_e1` is already used",
        ),
        (
            "trigger-reads-changed",
            with(
                "bump\tA\tA + 1",
                vec![(
                    "model.xml",
                    trigger(&format!(
                        "<apply><and/><apply><geq/>{time}<cn>3</cn></apply><apply><gt/><ci>A</ci>\
                         <cn>1</cn></apply></apply>"
                    )),
                )],
            ),
            "event `own` may be triggered where a later period starts, and reads A",
        ),
        (
            "events-beside-equilibration",
            vec![(
                "model.xml",
                trigger(&format!("<apply><geq/>{time}<cn>1</cn></apply>")),
            ), ("experiments.tsv", EXPERIMENTS.replace("e3\t5\thigh\n", ""))],
            "the model has events and experiment e2 starts from an equilibration",
        ),
        (
            "start-not-positive",
            vec![(
                "parameters.tsv",
                PARAMETERS.replace("kf\t0.001\t1000\t0.7", "kf\t0.001\t1000\t-1"),
            )],
            "parameter kf's start -1 is not positive",
        ),
    ];
    let mut wrong = Vec::new();
    for (name, files, needle) in cases {
        let error = refusal(name, &files, &lossy_request());
        if !error.contains(needle) {
            wrong.push(format!("{name}: {error}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

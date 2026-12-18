<div align="center">

# MANTRA

### Manifold Analysis and NLME Transport Runtime Architecture

**Portable population PK models · explicit information operators · manifold-aware fitting**

Research-grade Rust core with native R bindings and machine-readable validation evidence.

</div>

## What works today

MANTRA's first vertical slice runs one scientific model through simulation,
population objective evaluation, information analysis, and fitting without rebuilding
the model for each task.

```mermaid
flowchart LR
    M[Portable model package<br/>CL · V · Ka · Ω · residual error]
    D[Canonical event data<br/>dose · observed · BLQ · missing · excluded]
    C[Validated subject streams<br/>explicit tied-event order]
    S[Analytical PK + forward sensitivities<br/>IV · infusion · extravascular]
    L[Conditional eta modes<br/>damped Newton]
    P[LaplaceContinuous<br/>population objective]
    I[Expected information<br/>named chart and expectation]
    F[Natural-gradient fit<br/>Euclidean comparator]
    B[JSON run evidence<br/>status · diagnostics · hashes]

    M --> C
    D --> C
    C --> S --> L --> P --> B
    S --> I --> F --> B
    P --> F
```

| Capability | Implemented contract |
|---|---|
| Structural model | One-compartment and mammillary linear PK (0-3 peripherals analytical, more on an inferred matrix-exponential backend); unified IV/extravascular doses; first-order, zero-order, parallel, K0KA, and K0KA* absorption; generic and specialized nonlinear kernels |
| Sensitivities | Exact forward derivatives in compiled fixed-log and eta coordinate orders |
| Population model | Expression-defined IIV on structural and dose-input parameters with dense SPD `Omega`; dose-input IOV remains a separate follow-up |
| Data ingestion | Versioned long-form CSV bindings, explicit code maps, unit conversions, lineage and semantic fingerprints |
| Observations | Additive, proportional, combined-normal, lognormal, left-censored, missing, excluded |
| Objective | Explicit normalized conditional density and `LaplaceContinuous` marginal approximation, or the opt-in `AdaptiveGaussHermiteContinuous` ([`docs/agq.md`](docs/agq.md)) |
| Geometry | Log-positive charts, log-Cholesky SPD chart, expected-information natural direction |
| Parameter uncertainty | Default geometric inverse-metric/delta covariance and SE/RSE; optional affine or connection-aware draws and optional dOFV qualification |
| Diagnostics | Declared expected-information eigenspectrum, effective rank, additive contributions, weak-direction probes |
| Interfaces | Rust API, `mantra` CLI, native `extendr` R package, and certified bounded PharmPy model-object adapter |
| Evidence | Analytical/property tests plus checked-in JSON reports under `validation/` |

## Goal and scope

MANTRA is a transportable scientific runtime for NLME analysis: one portable model
definition should support simulation, likelihood evaluation, information analysis,
fitting, and language bindings while keeping numerical policy and dataset bindings
explicit. The current milestone is a narrow, auditable PK vertical slice—not broad
compatibility with established modeling languages.

Validation results live with their methods and machine-readable evidence under
[`validation/`](validation/). The built-in model's profiles, DV/IPRED/PRED plots,
parameter recovery, and RSE are documented in
[`validation/basic/`](validation/basic/).

## Try it

```sh
cargo run -p mantra-cli -- inspect-model fixtures/one_compartment_oral.model.json
cargo run -p mantra-cli -- simulate fixtures/one_compartment_oral.model.json fixtures/one_compartment_oral.events.json
cargo run -p mantra-cli -- evaluate-population fixtures/one_compartment_oral.model.json fixtures/one_compartment_oral.events.json
cargo run -p mantra-cli -- information fixtures/one_compartment_oral.model.json fixtures/one_compartment_oral.events.json
cargo run -p mantra-cli -- geometry fixtures/one_compartment_oral.model.json fixtures/one_compartment_oral.events.json
cargo run -p mantra-cli -- uncertainty validation/geometric_uncertainty/fixtures/positive_initial.model.json validation/geometric_uncertainty/fixtures/population.events.json --fit-result validation/geometric_uncertainty/reports/positive_fit.json
# Optional draws default to 1,000 when the flag is present; dOFV evaluation remains separate.
cargo run -p mantra-cli -- uncertainty validation/geometric_uncertainty/fixtures/positive_initial.model.json validation/geometric_uncertainty/fixtures/population.events.json --fit-result validation/geometric_uncertainty/reports/positive_fit.json --draws --d-ofv
cargo run -p mantra-cli -- bind-data fixtures/one_compartment_oral.csv --binding fixtures/one_compartment_oral.binding.json --output bound.events.json --report-output binding-report.json
just check
```

On Windows (issue #294), clone with Git for Windows: the repository's `.gitattributes` keeps text LF
whatever `core.autocrlf` says, which the hashed fixtures need. Run `just` from Git Bash, so that
`bash` is Git's and not WSL's `System32\bash.exe`. `python3` is the repository's uv environment,
as on every platform: the justfile syncs `.venv` from `uv.lock`, puts `.venv\Scripts` first on
`PATH` and gives it a `python3.exe` copied from its `python.exe`, so neither a machine interpreter
nor pyenv-win's batch shim is read. The profiling examples need pprof, which samples only on unix.
`cargo test --workspace` is meant to pass on Windows (issue #369); the tests that stand in for a
remote site, its manager or a workspace agent with a shell script, or need a POSIX staging root,
are compiled for unix only, each saying why. `just check` on Windows is best effort, not a gate:
macOS (and unix generally) is where the gates are run.

The scientific model hash is invariant to rebinding. Dataset bindings, analysis
requests, and runtime policy remain detachable and independently versioned.

## Repository map

```text
crates/                  Rust scientific kernels, API, CLI, reference path
fixtures/                Small canonical model and event inputs
examples/                Curated model example library, regression-checked by `just examples-check`
validation/              Analytical, event, objective, geometry, and interop evidence
adapters/pharmpy/        Bounded certificate-producing PharmPy adapter
bindings/r/              Private mantra-r submodule / native R frontend
publication/             Private mantra-pub submodule / manuscript scaffold
```

See the [model example library](examples/README.md), the [architecture note](docs/architecture.md), [validation index](validation/README.md),
and full [scientific development specification](docs/fim_riemannian_nlme_engine_scientific_development_spec.md).

> MANTRA is research software. It is not validated for clinical, regulatory, or
> production decision-making, and it does not claim NONMEM or FOCEI compatibility.

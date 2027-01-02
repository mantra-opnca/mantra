# MANTRA

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25882837.svg)](https://doi.org/10.5281/zenodo.25882837)

Manifold Analysis and NLME Transport Runtime Architecture: population pharmacokinetic and
nonlinear mixed-effects analysis from one portable model file.

[Website](https://mantra.tools) · [Book](https://book.mantra.tools) ·
[Examples](examples/README.md) · [Releases](https://github.com/mantra-opnca/mantra/releases)

## Intended use

MANTRA is research software. It has not been validated for clinical, diagnostic, regulatory or
production decisions. The checked-in validation studies cover the cases they describe and do not
establish that a result is accurate for another dataset or design. Verify any result you rely on
independently. MANTRA does not claim NONMEM or FOCEI compatibility. The default population
objective is named `LaplaceContinuous`, and it is its own approximation.

## Install

Each [release](https://github.com/mantra-opnca/mantra/releases) has one executable per platform,
`mantra-linux-x64`, `mantra-linux-arm64`, `mantra-darwin-x64`, `mantra-darwin-arm64`,
`mantra-win32-x64.exe` and `mantra-win32-arm64.exe`, with `SHA256SUMS`. The
[installation page](https://mantra.tools/installation.html) gives the steps for each system.
From the release after 0.1.0, the Linux executables run on glibc 2.28 or later (Enterprise Linux 8,
Debian 10, Ubuntu 20.04); those of 0.1.0 need glibc 2.35.
`mantra ui` opens a terminal workspace, a second executable named `mantra-ui-*` in the same
release. Rename it to `mantra-ui` and put it beside `mantra`.
The executables are not signed by Apple or Microsoft, so the operating system warns about them.

To build from source, install [rustup](https://rustup.rs) and run

```sh
git clone https://github.com/mantra-opnca/mantra.git
cd mantra
cargo build --release --locked -p mantra-cli
```

The executable is `target/release/mantra`.

## A first analysis

[`examples/models/one-compartment-oral`](examples/models/one-compartment-oral/README.md) holds a
one-compartment model with first-order absorption and synthetic concentrations from 24 subjects,
each given 100 mg. Fourteen values fall below the quantification limit and enter the likelihood
as censored records. From the repository root:

```sh
D=examples/models/one-compartment-oral
mantra model check $D/model.json
mantra fit $D/model.json $D/events.json --output fit.json
```

The fit reports population clearance, volume and absorption rate constant, the covariance of the
random effects, the residual error, the objective value, and standard errors with the name of the
objective and the matrix they came from. The model file states the structure, the random effects and the error
model. The event file states what was dosed and observed. Neither names an optimizer, so the same
pair of files can also be simulated, evaluated at fixed values or analyzed for information.

```sh
mantra simulate $D/model.json $D/events.json --seed 11 --replicates 2
mantra evaluate-population $D/model.json $D/events.json
mantra information $D/model.json $D/events.json
```

`mantra commands` lists every command and `mantra references <name>` gives the published sources
of a method.

## What is established and what is experimental

The closed-form and mammillary kernels, the ODE path, censored and dose records, and the Laplace
objective have checks against analytical results or independent implementations under
[`validation/`](validation/README.md). Research capabilities are labelled as such where they are
documented and include the variational bound, Gaussian-process flow corrections, sparse-library
effect proposals, aggregate contributions, calibrated model discrimination, compiled kernels and
`--device cuda`.

Known limits:

- One structural component per model, with one or more endpoints.
- Arbitrary user code is not accepted in a model.
- Gating has been done on macOS. Continuous integration runs quick checks on Linux, and the tests
  on other platforms weekly, as [`docs/ci.md`](docs/ci.md) describes.

`mantra update-check` asks whether a newer release is published. Nothing else contacts the
network for it.

## Related tools

- [mantra-r](https://github.com/mantra-opnca/mantra-r), the R package.
- [mantra-actions](https://github.com/mantra-opnca/mantra-actions), GitHub Actions for MANTRA.
- [mantra-pharmpy](https://github.com/mantra-opnca/mantra-pharmpy), the PharmPy adapter.
- [mantra-agents](https://github.com/mantra-opnca/mantra-agents), workspace agents and an MCP server.
- [mantralite](https://github.com/mantra-opnca/mantralite), a smaller R interface.

## Repository

```text
crates/       Rust kernels, command line, reference implementations
fixtures/     small model and event inputs
examples/     model example library, checked by `just examples-check`
validation/   machine-readable validation studies
docs/         contracts and design notes
```

Development uses [`just`](https://github.com/casey/just) and [uv](https://docs.astral.sh/uv/);
`just check` is the per-change gate. A clone with `--recurse-submodules` also fetches the R
package, the PharmPy adapter and the agents. On Windows run `just` from Git Bash, so that `bash`
is Git's; `just check` there is best effort. See the [architecture note](docs/architecture.md) and
the [development specification](docs/fim_riemannian_nlme_engine_scientific_development_spec.md).

## Citing and licence

Citation metadata is in [`CITATION.cff`](CITATION.cff). Licensed under
[Apache-2.0](LICENSE), with [third-party notices](THIRD_PARTY_NOTICES.md).

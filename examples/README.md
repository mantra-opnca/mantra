# MANTRA model example library

A curated set of small, runnable model packages that show what MANTRA's executable model contract
(`mantra.model-package/v1alpha5`, [`docs/model-ir.md`](../docs/model-ir.md)) can express. The
library spans pharmacometric literature from textbook compartmental PK to target-mediated
disposition, pharmacodynamic turnover, tumour growth, item response and hidden Markov models,
joint exposure and survival, and the variability structures around them. Each example is a
package you can read, run and copy (issue #236).

The library is not the same as the repository's other model collections:

- [`fixtures/`](../fixtures) holds compact contract and test inputs.
- [`validation/`](../validation) holds scientific evidence: independent oracles, recovery studies and
  comparisons with other software.
- Each crate's Rust `examples/` exercises an API or generates evidence.

**An example that runs is a regression check, not scientific validation.** An example's README links
the `validation/` evidence for the capability it uses where that evidence exists; the example itself
claims only that its commands run and still give the results recorded in `expected/`.

## Using an example

Every example directory holds:

| File | What it is |
|---|---|
| `README.md` | The question, equations, parameterization and units, design, likelihood, random effects, objective, commands and limitations |
| `example.toml` | Machine-readable metadata: references, provenance, data terms, maturity and the declared workflows |
| `model.json` | The model package (`mantra.model-package/v1alpha5`) |
| `events.json` | The data (`mantra.events/v1alpha5`), synthetic unless the example says otherwise |
| `build.sh` | Where present: the `mantra model` commands that author `model.json`, replayed by the check |
| `expected/` | The stable results of each workflow that the check compares against |

Build the CLI once, then run an example's commands from the repository root, for example:

```sh
cargo build --release -p mantra-cli
target/release/mantra model show examples/models/one-compartment-oral/model.json
target/release/mantra simulate examples/models/one-compartment-oral/model.json \
    examples/models/one-compartment-oral/events.json --seed 11 --replicates 2
target/release/mantra evaluate-population examples/models/one-compartment-oral/model.json \
    examples/models/one-compartment-oral/events.json
target/release/mantra fit examples/models/one-compartment-oral/model.json \
    examples/models/one-compartment-oral/events.json
```

The exact commands each example supports are its `[[workflows]]` in `example.toml`, and its README
explains them. The population objective is `LaplaceContinuous` unless an example names another one.
Nothing here claims compatibility with NONMEM, FOCEI or any other modeling language.

### Maturity and provenance

- `runnable`: the check runs every declared workflow.
- `planned`: intended breadth that has not been built yet, with the reason.
- `blocked`: the model needs a capability MANTRA does not have; the entry names the capability
  issue and keeps the intended estimand rather than substituting a different one.

Provenance says how an example relates to its literature source:

- `reproduced`: the published equations, parameterization, covariates and data are reproduced.
- `adapted`: the published model structure is kept, with documented changes to parameters, units,
  covariates or design.
- `inspired`: the example follows the source's idea, not its exact model.

Every data set in the library is synthetic, simulated from the example's own model unless its README
says otherwise. No patient-level clinical data is redistributed.

## Checking the library

```sh
just examples-check     # quick tier: metadata, schemas, compilation, data, quick workflows
just examples-full      # every workflow, the slower fits included
just examples-refresh   # rewrite expected/ after a reviewed change (then read the diff)
```

`just examples-check` builds the CLI, then runs `python3 examples/tools/examples.py check`, which
works offline and:

1. reads `models/catalog.toml` and every `example.toml`. It refuses duplicate slugs, a directory the
   catalog does not list (and the reverse), unknown keys, a missing file, an invalid maturity or
   provenance, and a blocked or planned entry without a reason. A blocked entry must also name its
   issue;
2. validates `model.json` and `events.json` against `schemas/`, compiles the model (`mantra model
   check`), validates the events (`mantra validate-data`) and replays `build.sh` where present;
3. regenerates the data with its declared generator and seed, and refuses an `events.json` that
   differs from what the generator writes;
4. runs every workflow of the tier in a temporary directory with the example's declared seeds, then
   compares a stable summary of each output with `expected/<workflow>.json` within the workflow's
   declared `rtol` and `atol`. Wall times, thread counts, host details, paths and timestamps are left
   out of the summaries;
5. reports every failing example and exits non-zero.

It never writes a checked-in file. `refresh` and `generate-data` are the commands that do. The
recipes are local: until issue #13 lands, a check ran only where someone ran it.

To add an example, follow [`CONTRIBUTING.md`](CONTRIBUTING.md). The catalog below is rendered from the
metadata by `python3 examples/tools/examples.py render`.

## Catalog

<!-- catalog:begin -->
<!-- catalog:end -->

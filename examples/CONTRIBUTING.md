# Adding an example to the library

An example is a directory under `examples/models/<slug>/` plus one line in
`examples/models/catalog.toml`. The harness finds it from there. You never edit the runner or a
second list of commands: the commands live in the example's own `example.toml`.

## The checklist

Every new runnable example must answer these, mostly in its README:

- What scientific question and model family does it illustrate?
- Which source does it reproduce, adapt or draw inspiration from (`provenance`)?
- Are the data synthetic or redistributable, and under what terms (`[data]`)?
- What are the units, parameter domains, covariates, random effects, endpoints, likelihoods,
  censoring and missingness rules, and the order of simultaneous events?
- Which commands should a user run, and which stable outputs show that they worked
  (`[[workflows]]`, `expected/`)?
- Which information quantity, objective or approximation does it report? Name it
  (`LaplaceContinuous`; `full_observed_laplace_hessian`, ...). Never call an undeclared quantity
  "the FIM".
- Which unsupported features were considered, and was any lossy translation explicitly opted into?
  An example must not approximate unsupported semantics silently to look runnable. If the model
  cannot be expressed without loss, the entry is `blocked`, names the capability issue, and keeps the
  intended estimand.
- Does `python3 examples/tools/examples.py check <slug>` discover and run it?
- Is scientific validation linked (`validation_evidence`) rather than implied by the regression check?

## Step by step

1. **Choose a slug and a section.** A slug is lower-case words joined by `-`. Add it to its
   section's `examples` list in `catalog.toml`, in reading order.
2. **Write the model.** Prefer authoring it with `mantra model` commands
   ([`docs/model-authoring.md`](../docs/model-authoring.md)) in a `build.sh`, so a reader sees how the
   package is built. The check replays `build.sh` and requires a package with the committed model's
   semantic hash. The script reads `$MANTRA` (the binary) and `$MODEL` (the path to write):

   ```sh
   MANTRA=target/release/mantra MODEL=examples/models/<slug>/model.json sh examples/models/<slug>/build.sh
   ```

   A promoted fixture or a hand-written package needs no `build.sh`. Either way the model goes
   through the compiled `ExecutableModelPlan` like any other: no example-only scientific code path.
   Declare `[authoring] script = "build.sh"` when there is one.
3. **Write the design.** Write `events.json` as a design with [`tools/design.py`](tools/design.py):
   doses, sampling times, endpoints and covariates, with placeholder observation values. Keep
   populations small: up to about 30 subjects and a few hundred records, so the file stays under
   about 100 KB and a fit takes seconds.
4. **Declare the data.** With `generator = "simulate"`, `python3 examples/tools/examples.py
   generate-data <slug>` simulates the design from the example's own model with the declared `seed`.
   It writes each observation to six significant digits, and every value below `[data.lloq]` (per
   endpoint, or `"*"` for all) as a left-censored record, and every value above `[data.uloq]` as a
   right-censored one (an administrative end of follow-up for an event time, say). Use `generator = "script"` with `script =
   "generate.py"` only when `mantra simulate` cannot generate the data: an event time driven by a
   trajectory, for example. The script takes `--output PATH`, must be deterministic, and must not
   import MANTRA's production code. `generator = "none"` keeps a hand-written or promoted data set as
   it is.
5. **Declare the workflows.** Each `[[workflows]]` entry has:
   - `name`: also the name of its expected file;
   - `tier`: `quick` (runs in `just examples-check`) or `full`;
   - `description`;
   - `args`: the `mantra` arguments. Placeholders are `{model}`, `{events}`, `{dir}` (the example
     directory), `{out}` (this workflow's output file), `{tmp}`, and `{<earlier-workflow>.out}` to
     chain outputs, for example `simulate --fit {fit.out}`;
   - `rtol` and `atol`.

   Optional keys:
   - `start = { PARAM = value }`: copies the model and sets those population parameters with `mantra
     model set-parameter` before the command runs, so a fit starts away from the values that
     generated the data;
   - `summary = ["path", ...]`: for a command without a built-in summary. Built-in summaries exist
     for `model check`, `simulate`, `evaluate-population`, `fit`, `information`, `inspect-model`,
     `vpc`, `nca-check` and every `plot <kind>` builder.
     A path is dotted, with `[i]`, `[*]` or `[key=value]` selectors;
   - `expect_exit` and `expect_stderr`: for a command the example shows being refused by name;
   - `timeout`: the seconds the command may take, a positive whole number (default 1800). Declare
     one only for a command that needs more, with headroom for a busy machine;
   - `figure = "figures/<name>.svg"`: the workflow draws an image (`{out}` is the image, so the
     command is `mantra plot render ... --format svg --output {out}`). `refresh` writes it to that
     path and `check` compares it byte for byte; it has no summary and no tolerance.

   Keep each example's quick tier to a few seconds. Fits that take longer go in `full`.

   **A predictive-check figure.** Where the fit allows one, add four workflows after it, in the fit's
   tier: `vpc-simulation` (`simulate {model} {events} --fit {fit.out} --replicates 200 --seed S`),
   `vpc` (`vpc {model} {events} --fit {fit.out} --simulation {vpc-simulation.out} --request
   {dir}/vpc-request.json`), `vpc-plot` (`plot vpc {vpc.out} --unit U`) and `vpc-figure` (`plot render
   {vpc-plot.out} --format svg`, `figure = "figures/vpc.svg"`). The request is in the example
   directory, listed in `extra_files`. Choose it from the design:
   - a continuous endpoint: `mantra.vpc-request/v1alpha1`, nominal times as bins (`distinct_x`), and
     `simulated_lloq` where the data carry a limit. Add `correction: prediction` where subjects' typical
     profiles differ (doses, covariates), but not where it divides by a tiny typical prediction, as
     near an LLOQ under saturable elimination;
   - a binary, ordinal or count endpoint: `mantra.categorical-vpc-request/v1alpha1`, with `statistic:
     at_least` for ordered categories, so no panel is the complement of another;
   - an event time: `mantra.survival-vpc-request/v1alpha1`, stratified by arm;
   - one figure per endpoint where there are several (`endpoint` in each request).

   Read the figure before committing it, and say in the README what it shows, including any
   observed statistic outside its interval. A corrected check of an occasion-level, group-level,
   population-mixture, model-events or hidden-Markov plan declares its `reference_prediction`
   (`docs/vpc.md` "Reference predictions", issue #405; a model with `model_events` rules is checked
   against `x: time`, issue #393). A discrete `mixed_likelihood` or a chain of discrete emissions takes
   a categorical check (issue #394, #405); a mixture with a continuous component reports its atom
   fractions. A hidden-Markov example also draws its decoded states
   (`mantra.state-occupancy-vpc-request/v1alpha1`, `decoded_replicates`), and a FREM example checks
   its `mantra frem simulate` report. Draw a concentration on a log axis (`plot vpc --y-scale log10`, issue #395) when the
   linear one flattens its terminal phase or a secondary peak. Where a replicate
   subject cannot be drawn, add `--capture-failures` to the simulation: the check keeps its records
   as absent values and marks its intervals unqualified.
6. **Record the expectations.** Run `python3 examples/tools/examples.py refresh <slug>`, then read
   `expected/*.json`: a fit that did not converge, or an estimate far from the generating value,
   needs a reason in the README, not a silent snapshot. Then `python3 examples/tools/examples.py
   check --tier full <slug>`.
7. **Write the README** (template below), then run `python3 examples/tools/examples.py render` to
   update the catalog table in `examples/README.md`.

### Tolerances

The same binary on the same machine reproduces every number exactly. The tolerances allow for other
platforms and for deliberate numerical changes:
- `model check`: `rtol = atol = 0` (the semantic hash is exact).
- `simulate` and `evaluate-population`: about `1e-7` relative for closed-form models, looser for an
  ODE.
- `fit`: about `1e-4` relative.

Do not loosen a tolerance to make a failure go away. Find out what moved.

### Practical notes

These are lessons from writing the first examples:
- **One subject-level block.** A package has one subject-level random-effect block. To fix the covariances
  at zero, declare its `structure` as `block_diagonal` with singleton groups (`mantra model set-block-structure`). A
  dense Omega estimated from a few dozen subjects often runs into a correlation of one.
- **`generic_ode` dosing.** A `generic_ode` declares `dosing` even when the events carry no dose, as in a
  disease model. Declare a direct route and say in the README that no dose is given.
- **`--threads`.** `simulate`, `fit` and `information` take `--threads 1`, but `evaluate-population` and
  `diagnostics` do not accept the flag.
- **Fit time.** Keep a quick-tier fit to a few seconds. Fewer subjects, fewer random effects, or a
  held request (`--held-request`) for what the design cannot inform are all acceptable; say in the
  README what was held or dropped, and why. A slow fit belongs in the full tier.
- **Truth against estimate.** When an estimate is far from its generating value, compare the objective
  at both points. If it is lower at the estimate, the data set itself supports the estimate. Report the
  random effects the simulation realized (their mean and variance) next to Omega.

### References

Cite every source with a DOI, PMID or URL that you have checked resolves to that work. Keep the DOI
without `https://doi.org/`. If you cannot confirm an identifier, give the citation without one rather
than guess. Do not call an adapted example a reproduction.

## README template

```markdown
# <Title>

<One paragraph: the scientific question and the model family.>

**Provenance:** adapted from <source>. <What was changed and why.>
**Status:** runnable. This example is a regression check, not validation; see <validation link>.

## Model
<Equations (plain text or LaTeX-free math), states and their units, parameter table with units,
domains and values, random effects and their covariance, individual-parameter expressions.>

## Data
<Design: subjects, arms, doses and routes, sampling times, endpoints, covariates, censoring,
simultaneous-event order. How it was generated (seed).>

## Likelihood and objective
<Each endpoint's likelihood; the population objective (LaplaceContinuous unless stated); the
information quantity any workflow reports, named; optimizer and its expected-information support.>

## Running it
<The workflows' commands, copied from example.toml with real paths, and what each shows.>

## Limitations
<What the example does not show; unsupported features considered; differences from the source.>

## References
<Full citations with DOI links.>
```

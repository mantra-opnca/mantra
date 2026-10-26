# Global-start mechanistic fixtures

Issue #306, stage C8. The headline mechanistic fixtures of the population-search comparison and the
inputs of their identifiability gate. Every file here is written by
[`../generate_fixtures.py`](../generate_fixtures.py); none is edited by hand.

| fixture | model | events | what it is |
|---|---|---|---|
| `full_tmdd` | `full_tmdd.model.json` | `full_tmdd.events.json` | full TMDD (Mager & Jusko 2001), free drug and total target observed, 30 subjects in three IV dose arms |
| `tcl_viral` | `tcl_viral.model.json` | `tcl_viral.events.json` | target-cell-limited viral dynamics (Baccam et al. 2006), log10 viral load, 30 subjects, no quantification limit |
| `tcl_viral_censored` | `tcl_viral_censored.model.json` | `tcl_viral_censored.events.json` | the same simulated data with every value below the LLOQ (0.5 log10) written as a censored record |
| `emax_turnover` | `emax_turnover.model.json` | `emax_turnover.events.json` | oral one-compartment PK driving an indirect response with Emax-stimulated loss, concentration and response observed, 30 subjects in three dose arms |

`fixtures.json` is the manifest: truths (every package's own values are the simulation truth, so a fit
or an identifiability request anchored at the package starts at the truth), seeds, designs, record
counts, censoring counts and the SHA-256 of every file. The observations are simulated by MANTRA's own
seeded simulator (`mantra simulate --seed S --threads 1`, random effects and residual noise drawn).
Why each fixture is built the way it is, and what each gate found, is in
[`../IDENTIFIABILITY.md`](../IDENTIFIABILITY.md); the gate's verdict, with the hashes the comparison
harness checks, is [`../reports/identifiability_gate.json`](../reports/identifiability_gate.json).

## Regenerating

From the repository root:

```sh
cargo build --release -p mantra-cli
uv run python3 validation/global_start/generate_fixtures.py fixtures     # fixtures/*.json and fixtures.json
uv run python3 validation/global_start/generate_fixtures.py structural   # reports/identifiability_structural.json (SymPy)
uv run python3 validation/global_start/generate_fixtures.py gate         # reports/identifiability_<fixture>.json,
                                                                         # reports/recovery_<fixture>.json,
                                                                         # reports/identifiability_gate.json
```

`all` runs the three stages in that order. `--scratch DIR` keeps the intermediate requests, reports and
fits (a temporary directory otherwise); `MANTRA_BIN` points at another binary. `fixtures` is
deterministic: the same binary rewrites the same bytes. The gate takes about seven minutes on a
14-core machine, most of it the Monte Carlo information of the censored fixture.

A fixture whose model or events no longer hash to what `identifiability_gate.json` records has no
gate: rerun `gate` after any change to a fixture.

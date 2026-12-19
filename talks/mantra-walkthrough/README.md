# MANTRA walkthrough talk

A Quarto reveal.js deck for the same audience as `talks/mantra-overview`: MANTRA at work rather than MANTRA
described.

- **Part 1** takes one oral study from a NONMEM-style CSV to a prediction-corrected VPC.
- **Part 2** takes a study with weight and sex through:
  - a score screen, a COSSAC search, PostRe and FREM;
  - a refit;
  - a recorded comparison and decision;
  - a dose for each weight band, chosen at the estimates and again over parameter draws.
- A pipeline slide at the end of Part 1 runs the same base model as chained ITS → IMPMAP → Laplace stages
  (`mantra fit-pipeline`). It uses Part 2's study, because ITS stops on Part 1's censored records (#440).

Everything shown comes from `run.sh`. It runs every command on the slides into `run/` (not committed) and
then calls `tools/summarize.py`, which writes the tables in `outputs/` and copies the figures into
`figures/`. The deck reads only those two folders, so no number on a slide is typed by hand.

```sh
cd talks/mantra-walkthrough
cargo build --release -p mantra-cli     # the binary run.sh uses (or MANTRA=/path/to/mantra)
./run.sh                                # about seven minutes; most of it is the dose choice over 50 parameter draws
quarto render index.qmd                 # index.html, one self-contained file
```

`mantra-walkthrough.pdf` is the deck printed for passing around. Regenerate it after `quarto render`
(needs Node 22 or later and Google Chrome):

```sh
node tools/print_pdf.mjs index.html mantra-walkthrough.pdf
```

The script drives headless Chrome over its DevTools protocol and prints only once reveal.js has laid out
every page. Chrome's own `--print-to-pdf` races that layout and sometimes writes a blank single page.

## Inputs

| file | what it is | from |
|:---|:---|:---|
| `inputs/study.csv`, `inputs/study.binding.json` | Part 1's study of 45 individuals as a CSV, and its binding profile | written by `tools/make_inputs.py` from `validation/vpc/fixtures/observed.events.json` |
| `inputs/individual.trace.json`, `inputs/typical.trace.json` | residual-free curves on a 0.1 h grid for the profile plot | `validation/observation_profiles/fixtures/sparse_*.request.json`, grid end 24 h |
| `inputs/vpc.request.json` | the prediction-corrected VPC request | `validation/vpc/fixtures/requests/pcvpc.json` |
| `inputs/p2/population.events.json`, `base.model.json` and the covariate requests | Part 2's study of 80 individuals and its analyses | `validation/covariate_plotset/fixtures/`, `validation/frem/fixtures/base.model.json` |
| `inputs/p2/screen-request.json` | the score screen over the same four candidates | the search request's candidates, with the screen's information gate |
| `inputs/pipeline.request.json` | the ITS → IMPMAP → Laplace pipeline, each stage allowed to hand over a finite estimate | written for the deck from `docs/fit-pipeline.md` and `docs/importance-em.md` |
| `inputs/p2/virtual-population.events.json`, `dosing*.request.json` | 120 virtual adults and the weight-band decision | written by `tools/make_dosing_inputs.py` |

Part 2's data are simulated with known effects: CL ∝ (WT/70)^0.75 × 1.3 for men, V ∝ WT/70. The deck compares
each estimate with them. The dose grid is 20 mg wide and the virtual population has 120 individuals. That keeps the
choice under parameter uncertainty, which enumerates every combination of band doses in each of 50 parameter
draws, to a few minutes.

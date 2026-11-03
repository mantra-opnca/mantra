# Plotsets and figures (issue #87)

A plotset is a project's list of named plots, each a `mantra plot` builder whose inputs are the
project's runs; rendering one records a figure for each plot: the specification, the resolved theme
and every export as objects, and a manifest naming them with the runs it read, its lifecycle state and
the figure it supersedes (`docs/plotting.md` section 6, `docs/project-contract.md` section 19). This
page holds that to what the documents say.

`validation/scripts/plotsets_evidence.py` builds a project from the committed fit bundle
(`validation/plotting/fixtures/golden_bundle`, the oral one-compartment fit) and two simulations of its
fitted model with the same seed, one at 1 thread and one at 4. It records a theme (`light` with the
`compact` patch, named `house`) and the committed plotset `validation/plotsets/fixtures/plotset.json`,
whose plots read the fit by ref and by the `latest` rule, draw a VPC from each simulation through
`mantra vpc`, override the page, the formats and the footer, and alias the fit's run id on the
caption. It renders the plotset twice, moves one figure through its lifecycle, traces detached
copies, tampers with copies of the project, moves and archives it, renders the fit's starter plotset,
and runs requests that must be refused. It takes a few seconds and runs in `just validation`
(`just plotsets-evidence` alone).

Its report holds counts and outcomes, never an id or a time: a figure's id covers the time it was
recorded. The samples of each new document under `reports/samples/` (validated against their schemas
by `just schemas-check`) have their ids, times and sizes masked for the same reason.

<!-- summary:start -->
|  |  |
|---|---|
| Fit | `validation/plotting/fixtures/golden_bundle`, simulated 100 times (seed 87) at 1 and at 4 threads |
| Plotset | `validation/plotsets/fixtures/plotset.json`: 6 plots |
| First rendering | 6 figures written, 0 failed |
| Second rendering, nothing changed | 6 unchanged, 0 written |
| Exports drawn again to the same bytes | 17 / 17 (9 figures) |
| Tamperings found | 4 / 4 |
| Requests refused by name | 9 / 9 |
| MANTRA revision | a working tree based at `70614f5f7e` with uncommitted changes to the code |
<!-- summary:end -->

## The plotset and its figures

Each plot, as the first rendering recorded it. A source rule is `run` or `attempt` (pinned when the
plotset is recorded), or `ref` or `latest` (resolved when it is rendered, the run recorded in the
figure). The plotset's theme patch, a plot's own patches and a rendering's `--theme-patch` apply over
the theme record in that order.

<!-- rendering:start -->
| Plot | Builder | Source rules | Check | Documents | Formats | Page | Theme patches over the record |
|---|---|---|---|---|---|---|---:|
| `observations` | `observations` | ref |  |  | svg, png | 720 x 480 at 144 dpi | 1 |
| `cwres` | `residuals` | latest |  |  | svg, png | 720 x 480 at 144 dpi | 1 |
| `forest` | `forest` | ref |  |  | svg, png | 720 x 360 at 144 dpi | 1 |
| `trace` | `trace` | ref |  |  | svg | 720 x 480 at 144 dpi | 2 |
| `vpc` | `vpc` | ref (2 runs) | `vpc` | `vpc_request` | svg, png | 720 x 480 at 144 dpi | 1 |
| `vpc-threads4` | `vpc` | ref (2 runs) | `vpc` | `vpc_request` | svg, png | 720 x 480 at 144 dpi | 1 |

The plotset's theme names the record `house` by ref; it was pinned to the record's id when the plotset was recorded: yes. The `latest` rule resolved to the fit's attempt: yes.
<!-- rendering:end -->

A second rendering with nothing changed records nothing: each plot's current figure already shows the
same specification under the same theme, page, formats and sources. A rendering whose theme patch
changes a plot records a new draft superseding that plot's figure (the footer table below).

## Thread counts

The two VPCs differ only in the simulation they read, one made at 1 thread and one at 4. A thread
count never changes a result, so what each figure shows is the same; the summaries and figures name
their own simulation, which is the difference that remains.

<!-- threads:start -->
| Compared (1 thread against 4) | Expected | Holds |
|---|---|---|
| The simulation reports, but the threads each records | identical | yes |
| The checks' summaries, but the simulation each names | identical | yes |
| The checks' summaries' sources | differ | yes |
| The figures, but their provenance | identical | yes |

The simulation reports record the threads they were given (1 and 4).
<!-- threads:end -->

## Lifecycle

A figure moves forward only, draft to reviewed to final, and each move draws it again under the new
state and records the drawing as a figure superseding the one before; the earlier figure stays. A move
backward, or a move of a figure already superseded, is refused by name.

<!-- lifecycle:start -->
| Move | Outcome | Detail |
|---|---|---|
| draft to reviewed | recorded | supersedes the figure it moved |
| the superseded draft to final | refused | figure fig:000000000000 is superseded by fig:0000000000000000000000000000000000000000000000000000000000000000; move the current figure |
| reviewed to final | recorded | supersedes the figure it moved |
| final to reviewed | refused | a final figure does not move to reviewed: a figure moves forward only (draft, reviewed, final); render the plot again for a new draft |

| State | Watermark | Footer prints the state |
|---|---|---|
| draft | DRAFT | yes |
| reviewed | REVIEWED | yes |
| final | none | yes |
<!-- lifecycle:end -->

The VPC in each state, as exported (`mantra project export-figure`):

| Draft | Reviewed | Final |
|---|---|---|
| ![draft](assets/vpc-draft.png) | ![reviewed](assets/vpc-reviewed.png) | ![final](assets/vpc-final.png) |

## Footer and watermark

Read from the exports of the observations plot (defaults, the alias), the trace (whose plot hides the
footer) and the observations drawn again under a rendering patch that changes the draft mark.

<!-- footer:start -->
| Default or override | Holds |
|---|---|
| The footer prints the lifecycle state | yes |
| The footer prints the short figure id | yes |
| The metadata names the whole figure id | yes |
| A draft carries the DRAFT watermark | yes |
| A display alias replaces a run id on the caption | yes |
| The metadata keeps the exact run id | yes |
| A hidden footer is not drawn | yes |
| A hidden footer keeps the provenance metadata | yes |
| A rendering patch replaces the draft mark | yes |
| That rendering is a new figure superseding the last | yes |
<!-- footer:end -->

![The observations, a draft](assets/observations-draft.png)

## Tracing a detached figure

A copy of an export, detached from the project, is traced back by its bytes; an altered copy, by the
figure id it carries (in the SVG's metadata, in a PNG's `mantra:figure` text), and named as altered. A
person reading a printed footer types the short id (`fig:` and twelve hex characters); any prefix of at
least six is resolved where it names one figure.

<!-- resolution:start -->
| Given | Resolved by | To the figure |
|---|---|---|
| The final PNG, by its bytes | `bytes` | yes |
| The short id its footer prints | `prefix` | yes |
| A six-character prefix | `prefix` | yes |
| An altered SVG, by the id it carries | `embedded id` | yes |
| The altered SVG held to the figure | `verify-figure --file` | yes |
<!-- resolution:end -->

## Tampering

Each on its own copy of the project, against the final VPC figure. `verify-figure` holds the manifest
to its id, every object to its digest, the specification and theme to the digests recorded, each export
to the figure id it carries, and each export to the bytes the specification, theme and settings draw
again.

<!-- tampering:start -->
| Tampered | Checks that fail (`verify-figure`) | Figure refused | Project refused (`project verify`) |
|---|---|---|---|
| an SVG export's text edited | `objects`, `svg: carries the figure's id` | yes | yes |
| the specification's title edited | `objects`, `specification`, `svg: drawn again to the same bytes`, `png: drawn again to the same bytes` | yes | yes |
| the manifest's note edited | `manifest` | yes | yes |
| the resolved theme removed | `objects`, `theme`, `svg: drawn again to the same bytes`, `png: drawn again to the same bytes` | yes | yes |
<!-- tampering:end -->

## Moving, archiving and collecting

<!-- relocation:start -->
| Project | Figures verified | All verify |
|---|---:|---|
| Moved to another directory | 9 | yes |
| Exported and imported as an archive | 9 | yes |

Garbage collection (a dry run) over the same project:

|  |  |
|---|---:|
| Runs kept because a figure read them | 3 |
| Runs no root reaches | 0 |
| Objects the figures name | 29 |
| Of those, listed for removal | 0 |
<!-- relocation:end -->

## The starter plotset

`mantra project starter-plotset --fit fit --simulation sim --vpc-request ...` writes the diagnostic
figures the fit's run holds the artifacts for, and the VPC; recorded and rendered whole in the moved
project:

<!-- starter:start -->
Plots: `observations`, `cwres-time`, `cwres-pred`, `cwres-qq`, `shrinkage`, `trace`, `forest`, `correlation`, `spectrum`, `vpc`. Rendered: 10 written, 0 unchanged, 0 failed.
<!-- starter:end -->

## Refusals

A plotset is checked before it is recorded (`mantra project validate-plotset`): the document itself,
each plot's command lines against the binary's own parser, and its theme and pinned sources against the
project.

<!-- refusals:start -->
| Request | Refused | Problems named |
|---|---|---|
| a plot naming `render` | yes | plots[0] (observations).builder: `render` draws or checks a figure; a plot names a builder |
| an argument the builder does not take | yes | plots[0] (observations): unexpected argument '--colour' found |
| `--output` among the arguments | yes | plots[0] (observations): `--output` is the rendering's to give, not an argument |
| an input naming no declared source | yes | plots[0].arguments[3]: no source `elsewhere` is declared<br>plots[0] (observations): unexpected argument '<source:elsewhere>' found |
| a summary read without a check | yes | plots[0].arguments[3]: a summary is what the plot's check writes; only the plot's own arguments read it, after a check<br>plots[0] (observations): unexpected argument '<summary>' found |
| a pinned run not in the project | yes | sources.fit: run run-not-here is not in the project |
| a theme that is neither built in nor recorded | yes | theme.base `sepia` is neither a built-in (light, dark, print) nor a theme record of the project |
| a destination outside the project | yes | destination: `../exports` is not a relative path inside the project |
| a figure id prefix of three characters | yes | `abc` is neither a figure ref nor a figure id or prefix of at least 6 lowercase hex characters |
<!-- refusals:end -->

<!-- evidence-tier: full -->

# Grouping figures (issue #441)

`mantra plot` draws a record-level figure coloured or panelled by named variables with one set of
flags shared by every record-level builder: `--color-by VAR`, `--facet-by VAR[,VAR]`,
`--max-levels N`, `--cuts VAR=A,B,...`, `--continuous-color`, and `--grouping-events` /
`--grouping-model` for the event document and model the records are joined to. A variable is
the subject, endpoint, record state, replicate, occasion (the model's own rule), a dose group
(each subject's distinct dose amounts), a declared covariate or series of the event document read
at each record's time, or a column the figure already holds. The resolver is
`crates/mantra-plot/src/grouping.rs`; the rules are in `docs/plotting.md` ("Grouping").

A figure whose marks are a statistic of its records (a histogram, a QQ plot, an envelope, the random
effects' distributions) is built once per group from that group's records only and its parts
joined: grouping never redraws a statistic of all the records in colours. A VPC's groups are its
request's strata and a shrinkage is one statistic over the subjects: both refuse the flags and say
where the grouping belongs. With nothing requested a figure is the builder's own, byte for byte.

This page records what the builders draw on the two-arm fixture
(`validation/plotting/fixtures/grouping/two_arm.events.json`, built by
`validation/scripts/build_grouping_fixture.py`: two studies by two arms at 100 and 200 mg, a weight,
records censored at 0.3 mg/L and one missing), at the package's own values, not a fit. It is not a
test of the resolver. That is held by tests that run on every commit:

- `cargo test -p mantra-plot --lib grouping`: the declared level order, a series read at each
  record's time, numeric levels, bins, a colour bar and a declared cap, panels joined to a figure's
  own, the counts of records not drawn, a statistic formed per group, and every refusal.
- `crates/mantra-cli/tests/plot_grouping_cli.rs`: each record's level held to the fixture's own
  covariates through the binary, the builders end to end, and the refusals by name.

## How to run

`just on-demand grouping-figures` (about a minute, on a clean committed tree). It runs
`validation/scripts/grouping_figures.py`, which writes `reports/grouping_figures.json` (each
figure's spec and PNG digests, its notes and panel notes) and `assets/*.png`, renders the block
below, and checks that a second render of every figure is byte-identical to the first.
`python3 validation/scripts/grouping_figures.py . --check` (run by `just check-renders`) holds this
page to the report.

## Result

<!-- generated:grouping-figures:begin -->
Recorded at `de174fbf9b`. Every second render was byte-identical to the first.

| figure | command | colour | panels | themes | each group's records (notes and strips) |
|---|---|---|---|---|---|
| `gof_color_arm` | `goodness-of-fit` | ARM | - | light, dark, print | ARM = A: 8 censored, 48 observed drawn; ARM = B: 8 censored, 47 observed drawn; 1 missing not drawn |
| `gof_facet_study_arm` | `goodness-of-fit` | - | STUDY by ARM | light, dark, print | 4 censored, 24 observed drawn; 4 censored, 24 observed drawn; 4 censored, 24 observed drawn; 4 censored, 23 observed drawn; 1 missing not drawn |
| `gof_color_weight` | `goodness-of-fit` | WT | - | light | - |
| `residuals_facet_dose_group` | `residuals` | - | dose_group | light | 48 observed drawn; 8 censored not drawn; 47 observed drawn; 8 censored, 1 missing not drawn |
| `histogram_facet_arm` | `residual-histogram` | - | ARM | light | 56 records in the group; 56 records in the group |
| `qq_color_arm` | `residual-qq` | ARM | - | light | ARM = A: 56 records in the group; ARM = B: 56 records in the group |
| `observations_color_study` | `observations` | STUDY | - | light | STUDY = S1: 8 censored, 48 observed drawn; STUDY = S2: 8 censored, 47 observed drawn |
| `random_effects_facet_arm` | `random-effects` | - | effect by ARM | light | ARM = A: 24 estimates in the group; ARM = B: 24 estimates in the group; n = 8; n = 8; n = 8; n = 8; n = 8; n = 8 |
| `random_effects_weight_by_arm` | `random-effects` | ARM | effect | light | ARM = A: 24 observed drawn; ARM = B: 24 observed drawn; n = 16; SD shrinkage 0%; SHASH score p = 0.219; n = 16; SD shrinkage 28%; SHASH score p = 0.600; n = 16; SD shrinkage 37%; SHASH score p = 0.929 |
| `simulation_color_arm` | `simulation` | ARM | - | light | ARM = A: 301 censored, 2499 observed drawn; ARM = B: 319 censored, 2431 observed drawn |
| `trajectories_color_dose_group` | `trajectories` | dose_group | - | light | dose_group = 100 mg: 56 simulated drawn; dose_group = 200 mg: 56 simulated drawn |
| `envelope_color_arm` | `envelope` | ARM | - | light, dark, print | ARM = A: 2800 records in the group; ARM = B: 2800 records in the group |

**`gof_color_arm`** (`mantra plot goodness-of-fit --against ipred --log --color-by ARM`)

![gof_color_arm, light theme](assets/gof_color_arm-light.png) ![gof_color_arm, dark theme](assets/gof_color_arm-dark.png) ![gof_color_arm, print theme](assets/gof_color_arm-print.png)

**`gof_facet_study_arm`** (`mantra plot goodness-of-fit --against ipred --log --facet-by STUDY,ARM`)

![gof_facet_study_arm, light theme](assets/gof_facet_study_arm-light.png) ![gof_facet_study_arm, dark theme](assets/gof_facet_study_arm-dark.png) ![gof_facet_study_arm, print theme](assets/gof_facet_study_arm-print.png)

**`gof_color_weight`** (`mantra plot goodness-of-fit --against ipred --log --color-by WT --continuous-color`)

![gof_color_weight, light theme](assets/gof_color_weight-light.png)

**`residuals_facet_dose_group`** (`mantra plot residuals --kind iwres --facet-by dose_group`)

![residuals_facet_dose_group, light theme](assets/residuals_facet_dose_group-light.png)

**`histogram_facet_arm`** (`mantra plot residual-histogram --kind iwres --facet-by ARM`)

![histogram_facet_arm, light theme](assets/histogram_facet_arm-light.png)

**`qq_color_arm`** (`mantra plot residual-qq --kind iwres --color-by ARM`)

![qq_color_arm, light theme](assets/qq_color_arm-light.png)

**`observations_color_study`** (`mantra plot observations --color-by STUDY`)

![observations_color_study, light theme](assets/observations_color_study-light.png)

**`random_effects_facet_arm`** (`mantra plot random-effects --facet-by ARM`)

![random_effects_facet_arm, light theme](assets/random_effects_facet_arm-light.png)

**`random_effects_weight_by_arm`** (`mantra plot random-effects --view covariate --covariate WT --events validation/plotting/fixtures/grouping/two_arm.events.json --color-by ARM`)

![random_effects_weight_by_arm, light theme](assets/random_effects_weight_by_arm-light.png)

**`simulation_color_arm`** (`mantra plot simulation --color-by ARM`)

![simulation_color_arm, light theme](assets/simulation_color_arm-light.png)

**`trajectories_color_dose_group`** (`mantra plot trajectories --color-by dose_group --limit 16`)

![trajectories_color_dose_group, light theme](assets/trajectories_color_dose_group-light.png)

**`envelope_color_arm`** (`mantra plot envelope --color-by ARM`)

![envelope_color_arm, light theme](assets/envelope_color_arm-light.png) ![envelope_color_arm, dark theme](assets/envelope_color_arm-dark.png) ![envelope_color_arm, print theme](assets/envelope_color_arm-print.png)
<!-- generated:grouping-figures:end -->

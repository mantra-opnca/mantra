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
<!-- generated:grouping-figures:end -->

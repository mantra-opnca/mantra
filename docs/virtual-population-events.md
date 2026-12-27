# The events of a virtual population

`mantra generate-events REQUEST` (issue #470) writes the event document of a population that no
dataset drives: subjects in arms, their doses and samples, and a value of each covariate per
subject. The request is a `mantra.virtual-population-request/v1alpha1`
([`schemas/virtual-population-request.schema.json`](../schemas/virtual-population-request.schema.json)).
The result is an ordinary event document, so `simulate`, `design`, `design-sampling` and every
other command read it as they read a bound dataset. It is not a VPop: a QSP cohort weighted
against data is [`qsp-vpop.md`](qsp-vpop.md).

```sh
cd crates/mantra-cli/tests/fixtures
mantra generate-events virtual_population.request.json \
    --model ../../../../fixtures/neural_covariate.model.json \
    --output events.json --report-output report.json
mantra simulate ../../../../fixtures/neural_covariate.model.json events.json --output simulation.json
```

| Option | Meaning |
|---|---|
| `--model MODEL` | holds the request to the model: every covariate it reads is supplied with a compatible type and unit, its dose routes accept each dose, and it declares each endpoint sampled |
| `--resample-from EVENTS` | the event document whose subjects the `resampled` covariates are drawn from; required where there is one, refused where there is none |
| `--output EVENTS` | the events; stdout without it |
| `--report-output REPORT` | the report |

`mantra document check --file REQUEST [--context model=MODEL]` runs the same rules and draws nothing. A
model states a covariate's unit in an input port; the report and the check name each covariate read
without one, whose unit could not be compared.

## The request

- `seed` and `units`. Every time, amount, rate and duration is in the declared units.
- `arms`: each has an `id`, a number of `subjects` (named `<id>-1`, `<id>-2`, ...), its `dosing` and
  its optional `sampling`.
  - A dosing entry has an `administration`, an `amount` (with a `rate` or a `duration` for an
    infusion), a `start`, a number of `doses` and, with more than one, an `interval`. Doses at one
    time act in the order they are listed. An arm given nothing has an empty list.
  - A sampling entry has an `endpoint` (optional for a model with one), and its times, `listed` or a
    `grid` with both ends. Each sample is a missing observation: a time to simulate at, never a
    value. `design-sampling` moves ordinary observations and reads no value of theirs: for it, give
    a `placeholder_value`, which each sample is then written with and the report counts. Never fit
    such a document: nobody measured the value. A simulation needs no placeholder: `simulate`
    predicts at each sample and gives it no observation, so `plot trajectories` draws it as it is
    and `plot envelope` and `plot simulation` draw it under `--values predictions`, which carry no
    residual noise and are labelled so. A predictive check compares observed records, and a
    generated population has none, with a placeholder or without. A sample at the time of a dose has to say whether it is taken `before` or `after`
    it (`at_dose_time`).
- `covariates`: each is the declaration the events carry (id, type, unit, bounds or levels,
  missingness) and a `source`.
- `correlation`: optional, over normal and log-normal covariates.

| `source.kind` | A subject's value |
|---|---|
| `normal`, `log_normal` | a draw of the law (`mean` and `sd`; `median` and `log_sd`), drawn again until it is within the declared bounds |
| `uniform` | a draw between `lower` and `upper`, which lie within the declared bounds |
| `categorical` | a level, by `probabilities` that name every declared level and sum to one |
| `fixed` | the same value for everybody |
| `even_spread` | no draw: the `n` subjects of each `arm`, or of the `population`, take the midpoints of `n` equal parts of the range |
| `arm` | the subject's arm, as a level |
| `by_level` | the source given for the subject's level of a categorical covariate listed earlier (weight by sex, or by an `arm` covariate) |
| `resampled` | the value of a subject drawn with replacement from the `--resample-from` events |

**The laws are truncated.** The declared mean, standard deviation and correlation are those before
truncation; the report has the realised ones, and how many draws were out of bounds. A law that
10,000 draws in a row do not bring within the bounds is refused.

**The correlation** is that of the normal scores (for a log-normal covariate, of its logarithm). A
subject's correlated values are drawn together, and drawn again together until all are within
bounds. For a `by_level` covariate it is the correlation within each level.

**Resampling takes whole subjects.** Every `resampled` covariate of a subject comes from one source
subject, so their joint distribution is the observed one, missing states included. Correlating a
resampled covariate with a drawn one is not offered. Each is declared exactly as the source
declares it.

**Outside the contract**: covariates that change over time, event series, dose tags, resets,
model-dependent designs and record values. Add them to the generated document, or bind a dataset.

Nothing is defaulted. What the request leaves open is refused by name.

## A designed population

120 adults, 60 of each sex, whose weights cover 45 to 110 kg evenly within each sex, each given one
oral dose. Nothing is random, so the seed moves nothing:

```json
"arms": [
  {"id": "F", "subjects": 60, "dosing": [{"administration": "extravascular", "amount": 100, "start": 0, "doses": 1}]},
  {"id": "M", "subjects": 60, "dosing": [{"administration": "extravascular", "amount": 100, "start": 0, "doses": 1}]}
],
"covariates": [
  {"declaration": {"id": "SEX", "value": {"type": "categorical", "levels": ["F", "M"]}, "missingness": {"policy": "forbidden"}},
   "source": {"kind": "arm"}},
  {"declaration": {"id": "WT", "value": {"type": "numeric", "unit": "kg", "lower": 20, "upper": 200}, "missingness": {"policy": "forbidden"}},
   "source": {"kind": "even_spread", "lower": 45, "upper": 110, "over": "arm"}}
]
```

## Reproducibility

Each value is drawn from a stream of its own, keyed by the seed, the subject and the covariate
(ChaCha8, the simulator's keyed generator). So adding a covariate, a subject or an arm, or
reordering them, changes no other subject's or covariate's draw, and the result depends on no
thread count, platform or front end. Correlated covariates move together: a change to one's bounds
or to the matrix can change the others' values.

The report (`mantra.virtual-population-report/v1alpha1`) has the request's hash, the seed, the
generator, the events' fingerprint, the model it was checked against, each arm's counts, each
covariate's realised summary over all subjects and by arm, the declared and realised correlation,
and each subject's source subject where covariates were resampled.

## In a project

```sh
mantra project add-data --project trial events.json --request virtual_population.request.json \
    --report report.json --name virtual
```

The data artifact records both in `generated_from`. A report of another request, or of other
events, is refused. The report can name source subjects, so an export that withholds data
withholds it too.

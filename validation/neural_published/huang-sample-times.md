# Which side of a dose is a sample on?

**Three later samples were plotted just before the third dose but were taken after it.**
Scoring them after the dose lowers the repeat-dose error of every model except the joint CLI
network. The order of the models does not change. The [constant-rate PK baseline](huang-pk.md)
still has the lowest mean error, and the separate CLI network still has the lowest ADC errors.

**This is post hoc and exploratory.** We had already seen doses 2 and 3, the scores at the
digitized times, and which observations carried the error before writing the rule below.
Nothing was refitted. The [earlier pages](huang-pk.md) and their reports are unchanged.

![Digitized and scored times of the samples around the third dose](assets/huang_sample_times.png)

Open circles are the markers of [Takahashi et al. (2020), Fig. 1](https://doi.org/10.1007/s10637-019-00844-x)
at their digitized times. The [digitization](data/huang_takahashi2020_fig1.json) is adapted under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Small dots are the times at which the same
value is scored below. Pink marks the three samples that change side. The lines are the two
PK fits, shown only for scale. No model decides a side.

## The sampling schedule

The article's Assessments paragraph states the schedule:

> Pharmacokinetic samples were collected on Cycle 1 Day 1 predose, end of infusion (EOI), 30 min
> post-EOI, and 2, 4, 24 (Day 2), 48 (Day 3), and 72 (Day 4) hours postdose. On Cycle 1 Day 8, PK
> samples were collected predose and at the EOI. On Cycle 1 Day 15, PK samples were collected
> predose, EOI, 30 min post-EOI, and 2, 4, 24 (Day 16), 48 (Day 17), 72 (Day 18), and 168 (Day 22)
> hours postdose.

The infusion lasted 30 minutes. With no marker for the day 1 predose sample, which precedes any
drug and has no place on a logarithmic axis, the schedule gives 7, 2 and 9 samples for the
three doses. TAb and free MMAE have exactly these 18 markers in each arm. ADC has 16 in arm A
and 17 in arm B: one same-day marker is absent after dose 1 in both arms and after dose 3 in arm A.

The article does not say whether 2 and 4 hours count from the start or the end of the infusion.
It also does not say how the figure places a sample on its time axis. The markers are not at
the nominal times, and we could not establish why.

## The rule

A cluster is the markers within 0.25 days of a dose. The schedule gives each cluster of days 7
and 14 exactly one predose sample and the cluster of day 0 none.

- **ADC and TAb.** The predose sample is the marker with the lowest concentration in its cluster.
  The rule refuses a cluster whose lowest value exceeds half of the next lowest. Here the
  ratio was at most 0.19.
- **Free MMAE.** Released payload does not jump at a dose, so concentration cannot identify the
  trough. The predose sample is the earliest marker, and the rule refuses a cluster unless it
  is the only marker before the dose.
- **Every other marker of a cluster is post-dose.** With all scheduled markers present, order in
  time names them. With one absent, the earliest post-dose marker is taken as the end of
  infusion and flagged.

A predose sample is scored at the left limit of the dose. End of infusion and 30 minutes later
are scored at 0.0208 and 0.0417 days after the bolus that stands for the infusion. The 2 and 4
hour samples keep their digitized times. Only samples within 0.1 day of a dose are moved.

<!-- counts:start -->
| Dose day | Samples within 0.1 day | Before the dose | After the dose | Moved across |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 12 | 0 | 12 | 5 |
| 7 | 12 | 6 | 6 | 0 |
| 14 | 19 | 6 | 13 | 3 |
<!-- counts:end -->

These are the samples whose assigned side differs from the side of their digitized time:

<!-- moved:start -->
| Curve | Digitized day | nM | Assigned side | Scheduled sample | Scored at day | Reason |
| --- | ---: | ---: | --- | --- | ---: | --- |
| TAb/A | -0.0002 | 156.02 | post-dose | EOI | 0, as fitted | day 1 has no predose marker: every marker is after the first dose |
| TAb/B | -0.0002 | 194.42 | post-dose | EOI | 0, as fitted | day 1 has no predose marker: every marker is after the first dose |
| TAb/B | 13.9938 | 181.22 | post-dose | EOI | 14.0208 | the schedule has one predose sample here: the 29.04 nM marker at day 13.9895 |
| ADC/A | 13.9721 | 121.70 | post-dose | EOI (taken; one marker missing) | 14.0208 | the schedule has one predose sample here: the 7.75 nM marker at day 13.9806 |
| ADC/B | -0.0002 | 153.71 | post-dose | EOI (taken; one marker missing) | 0, as fitted | day 1 has no predose marker: every marker is after the first dose |
| ADC/B | 13.9982 | 137.38 | post-dose | EOI | 14.0208 | the schedule has one predose sample here: the 4.91 nM marker at day 13.9779 |
| fMMAE/A | -0.0002 | 0.10 | post-dose | EOI | 0, as fitted | day 1 has no predose marker: every marker is after the first dose |
| fMMAE/B | -0.0002 | 0.12 | post-dose | EOI | 0, as fitted | day 1 has no predose marker: every marker is after the first dose |
<!-- moved:end -->

The five markers before day 0 are in the fitting window. Every fit already read them at day 0
after the first bolus, so no training point changed side and no model was refitted. No sample
between days 0 and 7 changes side. The six predose samples of day 7 were fitted before the
second dose and stay there.

Arm A's reassigned ADC sample is the one with an absent neighbour, so its place in the schedule
is not established.

<!-- alternative:start -->
Scoring it at 30 minutes after the end of infusion instead changes the ADC/A error by -1.0 to +1.1 points in every model except the joint CLI network (+17.7).
<!-- alternative:end -->

## Repeat-dose performance

The metric is the [baseline page's](huang-pk.md): $100\sum_i |p_i-y_i|/\sum_i y_i$ over the
59 means of doses 2 and 3 for each curve, and the mean over the six curves. "Three moved" changes
only the three reassigned samples. "Assigned" also moves the other near-dose samples to the left
limit or the nominal time on the side they already had.

<!-- summary:start -->
| Model | Mean, digitized times | Mean, three moved | Mean, assigned | Nonpositive, digitized | Nonpositive, assigned |
| --- | ---: | ---: | ---: | ---: | ---: |
| PK, fixed | 25.6 | 19.5 | 19.5 | 0 of 59 | 0 of 59 |
| PK, combined | 27.4 | 22.5 | 22.4 | 0 of 59 | 0 of 59 |
| Central only, fixed | 25.6 | 19.5 | 19.5 | 0 of 59 | 0 of 59 |
| Central only, combined | 27.4 | 22.5 | 22.4 | 0 of 59 | 0 of 59 |
| Joint neural, CLI | 926.1 | 928.4 | 928.7 | 33 of 59 | 32 of 59 |
| Joint neural, Rust Eq. 7 | 56.8 | 49.0 | 49.1 | 25 of 59 | 22 of 59 |
| Joint neural, NumPy | 60.3 | 50.8 | 50.9 | 17 of 59 | 14 of 59 |
| Separate neural, CLI | 68.4 | 62.2 | 62.2 | 17 of 59 | 17 of 59 |
| Separate neural, Rust Eq. 7 | 111.7 | 106.0 | 106.3 | 0 of 59 | 0 of 59 |
| Separate neural, NumPy | 117.4 | 111.7 | 111.9 | 0 of 59 | 0 of 59 |
<!-- summary:end -->

Each cell below gives a curve's error at the digitized times, then with the assigned sides.

<!-- curves:start -->
| Model | TAb/A | TAb/B | ADC/A | ADC/B | fMMAE/A | fMMAE/B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PK, fixed | 10.4 → 10.6 | 22.8 → 13.7 | 36.2 → 20.4 | 40.8 → 29.0 | 19.1 → 19.2 | 24.2 → 24.1 |
| PK, combined | 7.2 → 7.2 | 27.6 → 20.9 | 36.6 → 23.1 | 43.5 → 33.8 | 28.0 → 28.0 | 21.7 → 21.5 |
| Central only, fixed | 10.4 → 10.6 | 22.8 → 13.7 | 36.2 → 20.4 | 40.8 → 29.0 | 19.1 → 19.2 | 24.2 → 24.1 |
| Central only, combined | 7.2 → 7.2 | 27.6 → 20.9 | 36.6 → 23.1 | 43.5 → 33.8 | 28.0 → 28.0 | 21.7 → 21.5 |
| Joint neural, CLI | 873.3 → 882.5 | 831.3 → 864.2 | 753.3 → 749.9 | 614.0 → 598.7 | 1596.9 → 1594.8 | 887.9 → 882.1 |
| Joint neural, Rust Eq. 7 | 43.7 → 43.6 | 44.5 → 30.4 | 49.1 → 31.4 | 47.9 → 32.9 | 110.6 → 111.0 | 45.1 → 45.1 |
| Joint neural, NumPy | 40.4 → 40.4 | 55.7 → 41.3 | 72.6 → 49.7 | 61.7 → 41.5 | 63.7 → 64.0 | 67.7 → 68.2 |
| Separate neural, CLI | 11.1 → 11.0 | 23.9 → 13.4 | 31.7 → 16.8 | 35.0 → 23.7 | 162.2 → 162.0 | 146.2 → 146.1 |
| Separate neural, Rust Eq. 7 | 10.4 → 10.5 | 22.9 → 13.6 | 34.4 → 20.1 | 42.1 → 31.9 | 347.4 → 348.0 | 212.7 → 213.6 |
| Separate neural, NumPy | 10.6 → 10.7 | 22.7 → 13.1 | 34.6 → 20.2 | 42.5 → 32.1 | 364.2 → 364.8 | 229.8 → 230.7 |
<!-- curves:end -->

<!-- share:start -->
The 5 ADC observations within 0.05 days of day 14 carried 55% of the fixed-SD PK model's absolute ADC error at the digitized times and 31% with the assigned sides.
<!-- share:end -->

## What changed and what did not

- ADC in both arms improved for every model. TAb in arm B improved for every model but the
  joint CLI network. Each of these curves holds one reassigned sample, and outside the joint CLI
  network the gain comes almost entirely from those three samples.
- TAb in arm A and free MMAE moved by less than one point outside the joint CLI network. None of
  their samples changed side.
- The joint networks' nonpositive predictions fell by one to three. They remain.
- The PK baseline still leads on the mean. The separate networks' free MMAE errors moved by
  less than one point. Removing peripheral release still changes nothing at this precision.
- The fits are the earlier ones. The neural fits were not refitted, and neither were the PK fits.

## Method and checks

The [driver](../scripts/huang_sample_times.py) reads the [PK](reports/huang_pk.json) and
[neural](reports/huang_training.json) reports and writes its own [report](reports/huang_sample_times.json).
It first reproduces every recorded error and nonpositive count at the digitized times. PK
predictions come from the baseline driver's independent DOP853 solve at the reported parameters.
Neural predictions come from the stored curves. These hold each left limit as a point, and the
driver interpolates linearly between stored post-dose times.

<!-- check:start -->
Against `mantra simulate` on the saved packages, the interpolated values moved a curve's error by at most 0.45 points (Joint neural, CLI) and by at most 0.15 points for the other CLI and Rust fits. The widest interpolation interval was 0.089 days.
<!-- check:end -->

The NumPy curves have no saved weights and were not checked this way. The schedule was read
from the article's [open-access text](https://pmc-oa-opendata.s3.amazonaws.com/PMC7340645.1/PMC7340645.1.txt),
which is not committed. The report records its SHA-256.

## Reproduction

```sh
python3 validation/scripts/huang_sample_times.py --mode full --work target/huang
python3 validation/scripts/huang_sample_times.py --mode full --check
```

`--work` is the neural driver's work directory and enables the check against `mantra simulate`.
The [smoke report](reports/huang_sample_times_smoke.json) and [smoke plot](assets/huang_sample_times-smoke.png)
apply the same assignment to the two smoke reports.

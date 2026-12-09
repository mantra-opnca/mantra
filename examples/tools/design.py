"""Helpers for writing an example's study design as a `mantra.events/v1alpha5` document.

Data authoring only: nothing here computes a model quantity. A design's observation values are
placeholders that `examples.py generate-data` replaces with values the declared generator writes.

    import sys; sys.path.insert(0, "examples/tools")
    from design import Subject, events_document, write_events

    subjects = [Subject(f"s{i:02d}", covariates={"WT": 70.0})
                .dose(0.0, 100.0, "extravascular")
                .samples([0.5, 1, 2, 4, 8, 24]) for i in range(1, 13)]
    write_events("examples/models/<slug>/events.json",
                 events_document(subjects, units={"time": "h", "amount": "mg", "concentration": "mg/L"},
                                 covariates=[numeric_covariate("WT", "kg", 30, 150)]))

Within a subject, records at one time run in this order: covariate values, observations scheduled
`before_dose=True` (troughs), state actions (doses, resets, series events, in the order they were
added), then the remaining observations. An explicit `order` is written wherever it decides
something; a record given its own `order` keeps it.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from examples import dump_events  # noqa: E402

PLACEHOLDER_VALUE = 1.0
# records that change the state or the inputs, whose order at one time must be explicit
STATE_ACTIONS = ("dose", "reset", "series_event")


class Subject:
    def __init__(self, subject_id, covariates=None):
        self.id = subject_id
        self.covariates = dict(covariates or {})
        self.items = []  # (time, rank, record without subject/time/order/source_row)

    def dose(self, time, amount, administration="iv", rate=None, duration=None, **extra):
        record = {"kind": "dose", "administration": administration, "amount": float(amount)}
        if rate is not None:
            record["rate"] = float(rate)
        if duration is not None:
            record["duration"] = float(duration)
        record.update(extra)
        self.items.append((float(time), 2, record))
        return self

    def doses(self, times, amount, administration="iv", **extra):
        for time in times:
            self.dose(time, amount, administration, **extra)
        return self

    def sample(self, time, endpoint=None, before_dose=False, value=PLACEHOLDER_VALUE, **extra):
        record = {"kind": "observation", "value": float(value)}
        if endpoint is not None:
            record["endpoint"] = endpoint
        record.update(extra)
        self.items.append((float(time), 1 if before_dose else 3, record))
        return self

    def samples(self, times, endpoint=None, before_dose=False):
        for time in times:
            self.sample(time, endpoint, before_dose)
        return self

    def record(self, time, record, rank=3):
        """Any other record kind (series_event, censored_observation, reset, ...), as given."""
        self.items.append((float(time), rank, dict(record)))
        return self


def numeric_covariate(covariate_id, unit, lower, upper):
    return {"id": covariate_id, "value": {"type": "numeric", "unit": unit, "lower": float(lower),
                                          "upper": float(upper)}, "missingness": {"policy": "forbidden"}}


def categorical_covariate(covariate_id, levels):
    return {"id": covariate_id, "value": {"type": "categorical", "levels": list(levels)},
            "missingness": {"policy": "forbidden"}}


def events_document(subjects, units, covariates=None, series=None, **header):
    records, row = [], 0
    for subject in subjects:
        items = [(0.0, 0, {"kind": "covariate_value", "covariate": k, "value": v})
                 for k, v in subject.covariates.items()]
        items += subject.items
        items.sort(key=lambda item: (item[0], item[1]))
        trough_times = {time for time, rank, _ in items if rank == 1}
        actions = {}
        for time, rank, body in items:
            if body["kind"] in STATE_ACTIONS:
                actions[time] = actions.get(time, 0) + 1
        next_order = {}
        for time, rank, body in items:
            # explicit orders only where they decide something: troughs, then state actions, at a
            # time with a trough or with more than one state action
            order = body.pop("order", None)
            if order is None:
                if (time in trough_times or actions.get(time, 0) > 1) and (rank == 1 or body["kind"] in STATE_ACTIONS):
                    order = next_order.get(time, 0)
                    next_order[time] = order + 1
                elif body["kind"] in ("dose", "reset"):
                    order = 0
            record = {"subject": subject.id, "time": time, "order": order, "source_row": row, **body}
            records.append(record)
            row += 1
    document = {"schema_version": "mantra.events/v1alpha5", "units": dict(units)}
    if covariates:
        document["covariates"] = covariates
    if series:
        document["series"] = series
    document.update(header)
    document["records"] = records
    return document


def write_events(path, document):
    Path(path).write_text(dump_events(document))

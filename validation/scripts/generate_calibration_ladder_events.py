#!/usr/bin/env python3
"""Deterministically generates the events (dosing + observation-time schedule) fixtures for the
G1 calibration ladder (issue #10, Tiers 0/1/2/6).

Only the dosing/sampling *schedule* is authored here — the observed `value` fields are dummy
placeholders. The Rust Monte Carlo harness (`crates/mantra-fit/examples/calibration_ladder.rs`)
substitutes real, seeded, keyed-ChaCha8 simulated observation values at each replicate before
fitting, so no observation values from this script are ever fit against; they exist only to
satisfy the events schema and to give the compiler/plan a `record_state` shape to compile against.
"""
import json
import pathlib
import random
import sys

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
FIXTURES_DIR = ROOT / "validation" / "calibration_ladder" / "fixtures"
SEED = 20260910


def write_events(name: str, subjects: list[dict]) -> None:
    records = []
    row = 0
    for subject in subjects:
        for event in subject["events"]:
            record = {"subject": subject["id"], "time": event["time"], "order": event.get("order"), "source_row": row}
            record.update(event["fields"])
            records.append(record)
            row += 1
    document = {
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": records,
    }
    path = FIXTURES_DIR / f"{name}.events.json"
    path.write_bytes((json.dumps(document, indent=2) + "\n").encode())
    print(f"wrote {path} ({len(records)} records, {len(subjects)} subjects)")


def dose_event(time: float, administration: str, amount: float) -> dict:
    return {"time": time, "order": 0, "fields": {"kind": "dose", "administration": administration, "amount": amount}}


def observation_event(time: float, value: float = 0.0) -> dict:
    return {"time": time, "order": None, "fields": {"kind": "observation", "value": value}}


def tier0_normal_intercept() -> list[dict]:
    # 40 subjects; a single washout dose to satisfy generic_ode's dose_compartment requirement,
    # then 4 observations at times chosen so k*t (k=1e6) is far past f64 exp() underflow —
    # see tier0's model.json doc for the fast-relaxation-to-underflow construction.
    subjects = []
    for i in range(40):
        events = [dose_event(0.0, "iv", 1.0)] + [observation_event(t) for t in (1.0, 2.0, 3.0, 4.0)]
        subjects.append({"id": f"tier0-subject-{i + 1:02d}", "events": events})
    return subjects


def tier1_1cmt_iv_rich() -> list[dict]:
    # 24 subjects; single IV bolus, dense/rich sampling grid shared across subjects (a "rich"
    # design does not need per-subject staggering to be identifiable).
    times = [0.25, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 36.0, 48.0]
    subjects = []
    for i in range(24):
        events = [dose_event(0.0, "iv", 100.0)] + [observation_event(t) for t in times]
        subjects.append({"id": f"tier1-subject-{i + 1:02d}", "events": events})
    return subjects


def staggered_sparse_times(rng: random.Random, windows: list[tuple[float, float]]) -> list[float]:
    return [round(rng.uniform(lo, hi), 3) for lo, hi in windows]


def tier2_1cmt_oral_sparse() -> list[dict]:
    # 40 subjects (raised from 32 — see validation/calibration_ladder/README.md's design-adequacy
    # table: 3 free Omega terms means 32 subjects gave only 10.7 subjects/term, right at this
    # repo's own >=10 qualification rule from validation/geometric_uncertainty/; 40 gives 13.3,
    # a comfortable margin); 3 sparse samples/subject, one drawn from each of 3 non-overlapping
    # windows, staggered per subject (a common sparse population-PK design) rather than shared
    # exact times.
    rng = random.Random(SEED + 2)
    windows = [(0.5, 1.5), (3.0, 6.0), (10.0, 20.0)]
    subjects = []
    for i in range(40):
        times = sorted(staggered_sparse_times(rng, windows))
        events = [dose_event(0.0, "extravascular", 100.0)] + [observation_event(t) for t in times]
        subjects.append({"id": f"tier2-subject-{i + 1:02d}", "events": events})
    return subjects


def tier6_mm_oral_sparse() -> list[dict]:
    # 8 subjects (smaller than the other tiers' 24-40: the eta-mode conditional-mode search for
    # this `generic_ode` Michaelis-Menten component is measurably more expensive per subject than
    # the closed-form analytical kernels the other tiers use — see
    # `validation/calibration_ladder/README.md`'s cost note and the corresponding side-discovery
    # issue). Only `ETA_VMAX` carries IIV (`KA` is a plain fixed effect, no `ETA_KA`) — see issue
    # #113: 3 free Omega terms over 8 subjects (2.7/term) produced a genuine KA-vs-KM/VMAX
    # likelihood ridge; dropping to 1 free term raises this to 8/term.
    #
    # 3 sparse samples/subject, staggered per subject, with windows anchored to the truth model's
    # actual deterministic concentration-time profile (probed while diagnosing #113; dose 100mg
    # bolus into `Depot`, Ka=1.0, V=5, Vmax=5.0, Km=2.0) rather than "rough plausibility":
    #   - (0.75, 1.5): near-peak. At the truth's typical Vmax_i=5.0 this is ~4-6x Km (clearly
    #     saturated); even at the fastest plausible eliminator in this population
    #     (Vmax_i~11, +2 SD) the peak is still ~2-2.75x Km, so this window stays saturated-leaning
    #     for essentially the whole population, not just the typical subject.
    #   - (2.5, 4.0): transition/shape window, informing Ka/V/curvature jointly (same role as the
    #     original middle window).
    #   - (5.5, 9.0): sub-saturated tail, pushed later than the original (5.0, 8.0) so the
    #     *typical* subject is reliably sub-Km (C << Km) for this whole window, not just its tail.
    #     A slow eliminator (Vmax_i~2, -2 SD) can still be *above* Km at t=9 — no fixed window
    #     guarantees sub-Km for every possible per-subject draw this population could produce, since
    #     time-to-sub-Km varies roughly 5x across the plausible Vmax_i range. This is an accepted,
    #     documented limitation of sparse sampling under unknown individual PK, not a design defect.
    # `generic_ode` has no builtin "extravascular" route (there is no implicit absorption model to
    # dispatch to), so the dose event must be an instantaneous bolus directly into the Depot
    # compartment (Ka_i * Depot handles first-order absorption structurally), not the built-in
    # "extravascular" event kind.
    rng = random.Random(SEED + 6)
    windows = [(0.75, 1.5), (2.5, 4.0), (5.5, 9.0)]
    subjects = []
    for i in range(8):
        times = sorted(staggered_sparse_times(rng, windows))
        events = [dose_event(0.0, "iv", 100.0)] + [observation_event(t) for t in times]
        subjects.append({"id": f"tier6-subject-{i + 1:02d}", "events": events})
    return subjects


def main() -> None:
    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
    write_events("tier0_normal_intercept", tier0_normal_intercept())
    write_events("tier1_1cmt_iv_rich", tier1_1cmt_iv_rich())
    write_events("tier2_1cmt_oral_sparse", tier2_1cmt_oral_sparse())
    write_events("tier6_mm_oral_sparse", tier6_mm_oral_sparse())


if __name__ == "__main__":
    main()

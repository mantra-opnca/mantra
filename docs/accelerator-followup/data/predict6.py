"""Whole friberg Laplace fits on a card, from the prototype's passes timed on a card (#480).

    python3 predict6.py

Reads `effects-4070.jsonl` (the `effects` program of branch `laplace-prototype-480` on the PC: an
RTX 4070 SUPER against 20 threads of an i9-10850K, the same bits in every row), the whole fits'
processor rows (`rows-pc.jsonl`, `rows-pod.jsonl`) and the launch times `predict5.py` holds.

A fit by `lbfgs`, `bfgs` or `rbfgs` is evaluations, each a search of every subject's random effects
from the last mode, and gradients, each one pass. The program times both whole, on the card and on
the processor: its `near` search and its gradient pass. So for the PC:

    card fit = evaluations x near search on the card + gradients x pass on the card + the rest

where the rest is what the processor's own fit took beyond evaluations x near search + gradients x
pass on the processor (the optimizer, the metric, the reports). It is counted in full (worst) or
not at all (best). M measured, C counted, I inferred.

For the A100 no pass was timed. Its passes are the PC card's launches (C: 12 a solve, 12 and 22 a
gradient pass) at the A100's launch times (M, `predict5.py`), and its processor times are the
server's own (M to 1,000 subjects, scaled by the PC's growth beyond).
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SIZES = (300, 1000, 3000)
OPTIMIZERS = ("lbfgs", "bfgs", "rbfgs")


def least(values):
    return min(values)


def passes(name="effects-4070.jsonl"):
    """Seconds of each pass at each size: (processor, card)."""
    out = {}
    rows = [json.loads(line) for line in (HERE / name).read_text().splitlines()]
    for row in rows:
        if row.get("different", row.get("different_runs")) != 0:
            raise SystemExit("a row's bits differ")
        size = row.get("lanes", row.get("subjects"))
        name = row.get("pass") or row.get("search") or "gradient"
        out[(name, size)] = (least(row["engine_seconds"]), least(row["warm_seconds"]))
        if "search" in row:
            split = row["split"]
            out[(name + " launches", size)] = (split["device: kernel, scored"]["times"],
                                                split["device: kernel, derivatives"]["times"])
    return out


def fits(name):
    out = {}
    for line in (HERE / name).read_text().splitlines():
        row = json.loads(line)
        if not row["error"] and not row["counted"]:
            out[(row["optimizer"], row["subjects"])] = row
    return out


def pc(measured, rows):
    """The PC's fits: processor measured, card from the measured passes."""
    out = {}
    for optimizer in OPTIMIZERS:
        for size in SIZES:
            row = rows[(optimizer, size)]
            e, g = row["evaluations"]["objective"], row["evaluations"]["gradient"]
            (search_cpu, search_card), (pass_cpu, pass_card) = measured[("near", size)], measured[("gradient", size)]
            modelled = e * search_cpu + g * pass_cpu
            rest = max(0.0, row["seconds"] - modelled)
            card = e * search_card + g * pass_card
            out[(optimizer, size)] = {
                "evaluations": e, "gradients": g, "processor_seconds": row["seconds"],
                "processor_seconds_from_passes": modelled, "rest_seconds": rest,
                "card_seconds": (card, card + rest),
                "gain": (row["seconds"] / (card + rest), row["seconds"] / card)}
    return out


# predict5.py's launch times, milliseconds (M): a value launch, a gradient sweep's launch at one
# number, and a further number a state, each (best, worst).
VALUE = {"4070": (1.95, 2.3), "A100": (1.34, 1.34)}
SWEEP = {"4070": 2.51, "A100": 1.63}
NUMBER = {"4070": (2.01, 2.26), "A100": (1.91, 2.15)}


def a100(measured, pc_rows, pod_rows, pc_fits):
    """The A100's fits. A card pass is the PC card's at 300 subjects, where a launch does not yet
    grow with its lanes, times the ratio of the two cards' launch times, times the growth measured
    on the A100 (flat to 3,000 lanes for values, 1 + 0.37 (lanes - 1570) / 4734 for wide launches)."""
    out = {}
    value = [VALUE["A100"][i] / VALUE["4070"][1 - i] for i in (0, 1)]       # best: against the PC's slowest
    wide = [(VALUE["A100"][0] + 5 * NUMBER["A100"][i]) / (VALUE["4070"][1 - i] + 5 * NUMBER["4070"][1 - i])
            for i in (0, 1)]
    sweep = SWEEP["A100"] / SWEEP["4070"]
    for optimizer in OPTIMIZERS:
        for size in SIZES:
            grow = max(1.0, 1 + 0.37 * (size - 1570) / 4734)
            scored, derivative = measured[("near launches", 300)]
            # The near search's launches at 300 subjects, split by kind, at the time of each kind there.
            value_pass, second_pass = measured[("value", 300)][1], measured[("second", 300)][1]
            search = [(scored / 12 * value_pass * value[i] + derivative / 12 * second_pass * wide[i] * grow)
                      * measured[("near", 300)][1]
                      / (scored / 12 * value_pass + derivative / 12 * second_pass) for i in (0, 1)]
            gradient = [measured[("gradient", 300)][1] * (sweep if i == 0 else wide[1]) * grow for i in (0, 1)]
            row = pc_rows[(optimizer, size)]
            e, g = row["evaluations"]["objective"], row["evaluations"]["gradient"]
            if (optimizer, size) in pod_rows:
                cpu, scaled = pod_rows[(optimizer, size)]["seconds"], False
            else:
                cpu = pod_rows[(optimizer, 1000)]["seconds"] * row["seconds"] / pc_rows[(optimizer, 1000)]["seconds"]
                scaled = True
            rest = pc_fits[(optimizer, size)]["rest_seconds"] * cpu / row["seconds"]
            card = [e * search[i] + g * gradient[i] for i in (0, 1)]
            out[(optimizer, size)] = {
                "processor_seconds": cpu, "processor_scaled": scaled,
                "search_seconds": search, "gradient_seconds": gradient,
                "card_seconds": (card[0], card[1] + rest),
                "gain": (cpu / (card[1] + rest), cpu / card[0])}
    return out


def a100_measured(on_card, pc_rows, pod_rows, pc_fits):
    """The A100's fits from its own measured passes (`effects-a100.jsonl`, 2026-12-29: one rented
    A100-SXM4-80GB, whose pod had 13 threads of an EPYC 7742). The processor side is the earlier
    server's fit at 27 threads of an EPYC 7763 (`rows-pod.jsonl`), scaled from 1,000 subjects where
    it was not run; `own` is the gain of the passes alone against the pod's own 13 threads."""
    out = {}
    for optimizer in OPTIMIZERS:
        for size in SIZES:
            row = pc_rows[(optimizer, size)]
            e, g = row["evaluations"]["objective"], row["evaluations"]["gradient"]
            (search_cpu, search_card), (pass_cpu, pass_card) = on_card[("near", size)], on_card[("gradient", size)]
            if (optimizer, size) in pod_rows:
                cpu, scaled = pod_rows[(optimizer, size)]["seconds"], False
            else:
                cpu = pod_rows[(optimizer, 1000)]["seconds"] * row["seconds"] / pc_rows[(optimizer, 1000)]["seconds"]
                scaled = True
            rest = pc_fits[(optimizer, size)]["rest_seconds"] * cpu / row["seconds"]
            card = e * search_card + g * pass_card
            out[(optimizer, size)] = {
                "processor_seconds": cpu, "processor_scaled": scaled,
                "card_seconds": (card, card + rest), "gain": (cpu / (card + rest), cpu / card),
                "own": (e * search_cpu + g * pass_cpu) / card}
    return out


def main():
    measured = passes()
    pc_rows, pod_rows = fits("rows-pc.jsonl"), fits("rows-pod.jsonl")
    on_pc = pc(measured, pc_rows)
    on_a100 = a100(measured, pc_rows, pod_rows, on_pc)
    print("passes on the PC, seconds (20 threads / RTX 4070 SUPER), and the card's gain")
    for name in ("value", "second", "gradient", "near", "cold"):
        print(f"  {name:9}" + "".join(
            f" | {size:5}: {measured[(name, size)][0]:6.3f} / {measured[(name, size)][1]:6.3f}  "
            f"{measured[(name, size)][0] / measured[(name, size)][1]:5.2f}x" for size in SIZES))
    for label, table in (("RTX 4070 SUPER against its 20 threads, card from measured passes", on_pc),
                         ("A100 against its server's 27 threads, card inferred from launch times", on_a100)):
        print(label)
        for optimizer in OPTIMIZERS:
            line = f"  {optimizer:6}"
            for size in SIZES:
                r = table[(optimizer, size)]
                star = "*" if r.get("processor_scaled") else " "
                line += (f" | {size:5}: CPU {r['processor_seconds']:5.0f}{star} card "
                         f"{r['card_seconds'][0]:4.0f}-{r['card_seconds'][1]:4.0f}  "
                         f"{r['gain'][0]:.2f}-{r['gain'][1]:.2f}x")
            print(line)
    on_card = passes("effects-a100.jsonl")
    measured_a100 = a100_measured(on_card, pc_rows, pod_rows, on_pc)
    print("passes on the rented A100, seconds (13 threads of its pod / A100-SXM4-80GB), and the card's gain")
    for name in ("value", "second", "gradient", "near", "cold"):
        print(f"  {name:9}" + "".join(
            f" | {size:5}: {on_card[(name, size)][0]:6.3f} / {on_card[(name, size)][1]:6.3f}  "
            f"{on_card[(name, size)][0] / on_card[(name, size)][1]:5.2f}x" for size in SIZES))
    print("A100 from its measured passes, against the server's 27 threads; then its passes against the pod's own 13")
    for optimizer in OPTIMIZERS:
        line = f"  {optimizer:6}"
        for size in SIZES:
            r = measured_a100[(optimizer, size)]
            star = "*" if r["processor_scaled"] else " "
            line += (f" | {size:5}: CPU {r['processor_seconds']:5.0f}{star} card {r['card_seconds'][0]:4.0f}-"
                     f"{r['card_seconds'][1]:4.0f}  {r['gain'][0]:.2f}-{r['gain'][1]:.2f}x  own {r['own']:.2f}x")
        print(line)
    print("how much of the PC's processor fit its passes account for:")
    for optimizer in OPTIMIZERS:
        print(f"  {optimizer:6}" + "".join(
            f" | {size:5}: {on_pc[(optimizer, size)]['processor_seconds_from_passes'] / on_pc[(optimizer, size)]['processor_seconds']:.2f}"
            for size in SIZES))
    (HERE / "predict6.json").write_text(json.dumps({
        "passes": {f"{name} {size}": value for (name, size), value in measured.items()},
        "pc": {f"{o} {n}": v for (o, n), v in on_pc.items()},
        "a100": {f"{o} {n}": v for (o, n), v in on_a100.items()},
        "a100_passes": {f"{name} {size}": value for (name, size), value in on_card.items()},
        "a100_measured": {f"{o} {n}": v for (o, n), v in measured_a100.items()}}, indent=1) + "\n")


if __name__ == "__main__":
    main()

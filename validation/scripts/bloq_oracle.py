#!/usr/bin/env python3
"""Independent oracle for the censored (BLQ) cases (issue #23, Tier 6). Usage: bloq_oracle.py REPO_ROOT

Q_i(eta) for the warfarin censored cases is recomputed with 60-digit mpmath: quantified rows contribute
ln(2 pi v)/2 + (y - f)^2/(2 v), left-censored rows contribute -ln Phi((LLOQ - f)/sqrt(v)), v = (PROP_ERR f)^2, plus the
Gaussian prior. Both tools' q_at_eta are scored against it. A second table replicates MANTRA's production
`normal_cdf` (Abramowitz & Stegun 7.1.26 as written in crates/mantra-engine/src/lib.rs) against mpmath as a function of z.
Writes reports/bloq_oracle.json.
"""
import csv
import json
import math
import sys
from pathlib import Path

import mpmath as mp

mp.mp.dps = 60
root = Path(sys.argv[1])
ferx = root / "validation/ferx"
CASES = ["warfarin_bloq", "warfarin_bloq_f25", "warfarin_bloq_f40"]


def q_oracle(events, sid, th, sig, om, eta):
    dose = next(r for r in events if r["subject"] == sid and r["kind"] == "dose")
    cl, v, ka = (mp.mpf(th[0]) * mp.e ** eta[0], mp.mpf(th[1]) * mp.e ** eta[1], mp.mpf(th[2]) * mp.e ** eta[2])
    k = cl / v
    tot = mp.mpf(0)
    for r in events:
        if r["subject"] != sid or r["kind"] not in ("observation", "censored_observation"):
            continue
        t = r["time"] - dose["time"]
        f = mp.mpf(dose["amount"]) * ka / (v * (ka - k)) * (mp.e ** (-k * t) - mp.e ** (-ka * t))
        sd = sig * f
        if r["kind"] == "observation":
            tot += mp.log(2 * mp.pi * sd**2) / 2 + (r["value"] - f) ** 2 / (2 * sd**2)
        else:
            tot += -mp.log(mp.ncdf((r["lloq"] - f) / sd))
    return tot + sum(mp.log(o) for o in om) / 2 + sum(e**2 / o for e, o in zip(eta, om)) / 2 + mp.mpf(3) / 2 * mp.log(2 * mp.pi)


def as_7126(z):
    """MANTRA's production normal_cdf (A&S 7.1.26), transcribed from crates/mantra-engine/src/lib.rs."""
    x = abs(z)
    t = 1.0 / (1.0 + 0.2316419 * x)
    poly = t * (0.319381530 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))))
    upper = math.exp(-0.5 * x * x) * poly / math.sqrt(2 * math.pi)
    return 1.0 - upper if z >= 0 else upper


out = {"q_error_vs_oracle": [], "normal_cdf_replica": []}
for case in CASES:
    events = json.loads((ferx / f"cases/{case}/mantra/events.json").read_text())["records"]
    points = {p["id"]: p for p in json.loads((ferx / f"cases/{case}/points.json").read_text())}
    rows = [json.loads(line) for line in (ferx / f"reports/{case}.rows.jsonl").read_text().splitlines()]
    n_cens = sum(r["kind"] == "censored_observation" for r in events)
    n_obs = n_cens + sum(r["kind"] == "observation" for r in events)
    for pid, p in points.items():
        th, sig = p["ferx"]["theta"], p["ferx"]["sigma"][0]
        om = [p["ferx"]["omega"][i][i] for i in range(3)]
        worst = {"mantra": 0.0, "ferx": 0.0}
        for sid in sorted({r["subject"] for r in rows if r["point"] == pid and r["quantity"] == "q_at_eta"}, key=int):
            eta = [0.0] * 3 if p["eta"] == "zero" else [next(r["value"] for r in rows if r["point"] == pid and r["subject"] == sid and r["quantity"] == "mode_eta"
                                                              and r["tool"] == "mantra" and r["index"] == i) for i in range(3)]
            o = float(q_oracle(events, sid, th, sig, om, [mp.mpf(e) for e in eta]))
            for tool in worst:
                q = next(r["value"] for r in rows if r["point"] == pid and r["subject"] == sid and r["quantity"] == "q_at_eta" and r["tool"] == tool)
                worst[tool] = max(worst[tool], abs(q - o) / max(1.0, abs(o)))
        out["q_error_vs_oracle"].append({"case": case, "point": pid, "censored_fraction": n_cens / n_obs, "mantra": worst["mantra"], "ferx": worst["ferx"]})
for z in (-0.5, -1, -2, -3, -5, -8, -12, -20, -37, -40):
    exact = mp.ncdf(z)
    approx = as_7126(z)
    out["normal_cdf_replica"].append({"z": z, "phi_exact": float(exact), "phi_as7126": approx,
                                      "relative_error_phi": float(abs(mp.mpf(approx) - exact) / exact),
                                      "nll_error_nats": float(abs(-mp.log(max(mp.mpf(approx), mp.mpf("1e-300"))) + mp.log(exact)))})
(ferx / "reports/bloq_oracle.json").write_text(json.dumps(out, indent=1) + "\n")
for r in out["q_error_vs_oracle"]:
    print(r)
for r in out["normal_cdf_replica"]:
    print(r["z"], f"{r['relative_error_phi']:.1e}", f"{r['nll_error_nats']:.1e}")

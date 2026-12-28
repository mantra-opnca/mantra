#!/usr/bin/env python3
"""The PBPK compiler and virtual trials against an independent reference (issue #342, slices 0-2).

Every case runs `mantra pbpk compile`, `pbpk audit`, `pbpk trial` or `pbpk population` on the
documents under `fixtures/pbpk/` (or a variant of them written here) and compares the result with a
reference written in this script from the same documents: the organ table, flows, compositions and
compound properties are read from the JSON, the right-hand side is assembled here in NumPy (the
flow-limited organs, the two-space organs, the well-stirred liver, the kidney's filtration and
saturable secretion, the depot and compartmental-transit absorption, the metabolite's formation by
the molar-mass ratio, the enzyme turnover under a perpetrator) and solved by scipy's Radau at rtol
1e-11; the partition coefficients are computed here from the published equations (Poulin and Theil
2002; Rodgers and Rowland 2005). No reference reads MANTRA's code or output, except the
step-series check, which takes the perpetrator series MANTRA handed to the victim as its input.

The cases:

1.  iv bolus and iv infusion: every sampled prediction of the intravenous demonstrator (venous and
    arterial plasma, liver, the lumped tissue, the urine), AUC, Cmax, tmax and the urine amount;
2.  steady state: a long constant infusion against the closed form `R / (CL_H + CL_R)` with each
    organ's well-stirred clearance `Q fu_b CL / (Q + fu_b CL)`;
3.  mass ledger: `pbpk audit --protocol` on the IV and the whole-body oral demonstrators;
4.  dose linearity: the IV demonstrator at 100 and 300 mg;
5.  permeability limit: the lumped tissue as a two-space organ at PS 20 L/h against the two-space
    reference, at PS 1e7 L/h against the perfusion-limited organ with `Kp' = BP f + Kp (1 - f)`,
    and the control that PS 20 L/h differs from that limit;
6.  no dose: an arm with no regimens gives every prediction and the AUC zero;
7.  oral: the whole-body oral demonstrator (Poulin-Theil partitions, a two-space muscle, a
    metabolite, filtration and secretion, compartmental transit) against the reference, and the
    feces at 48 h against the transit model's closed-form unabsorbed fraction;
8.  partitions: Poulin-Theil and Rodgers-Rowland coefficients against the equations written here;
9.  ivive: the scaled intrinsic clearance against its arithmetic;
10. ddi: the victim alone against the reference; with the perpetrator, MANTRA's samples against the
    reference driven by the same step series, and the exposure ratios against a reference that
    couples perpetrator and victim continuously (the declared step's effect is the tolerance);
11. threads: the population ledger and the trial report at 1 and 4 threads.

Tolerances, stated before the first run (`TOLERANCES`): relative deviation, floored at `FLOOR`.
MANTRA runs under `FLAGS`.

    pbpk_evidence.py [ROOT]            run the study and write the report and figures
    pbpk_evidence.py [ROOT] --check    check the README against the report only
"""

import argparse
import copy
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_provenance import describe, stamp  # noqa: E402
from render_parallel_readmes import replace_block, table  # noqa: E402

LAYER = Path("validation/pbpk")
REPORT = LAYER / "reports" / "pbpk_evidence.json"
ASSETS = LAYER / "assets"
FIXTURES = Path("fixtures/pbpk")
FLAGS = ["--generic-ode-rtol", "1e-10", "--generic-ode-atol", "1e-13"]
THREADS = [1, 4]  # every other run is capped at 4 threads

# Stated before the first run.
TOLERANCES = {
    # Sampled predictions against the reference solve (relative, floored).
    "values": 1e-6,
    # AUC (an integral state of the reference) and amounts at the window's end.
    "auc": 1e-6,
    # Cmax: the reference maximum of the dense solution, polished by a bounded search.
    "cmax": 1e-5,
    # tmax, in hours (absolute): the time of that maximum.
    "tmax": 2e-2,
    # The steady-state arterial blood concentration against the closed form.
    "steady_state": 1e-6,
    # The mass ledger's largest relative residual (the audit's own tolerance).
    "mass_ledger": 1e-6,
    # Dose linearity: the ratio of the two doses' predictions against the dose ratio.
    "dose_linearity": 1e-9,
    # PS 1e7 L/h against the perfusion-limited reduction (the finite PS leaves O(Q/PS)).
    "permeability_limit": 1e-4,
    # The control: PS 20 L/h must differ from the perfusion-limited reduction by at least this.
    "permeability_control": 1e-2,
    # No dose: every prediction (absolute).
    "zero_dose": 1e-12,
    # The feces at 48 h against the closed-form unabsorbed fraction.
    "cat_fraction": 1e-6,
    # Partition coefficients against the equations written here.
    "partitions": 1e-10,
    # The scaled intrinsic clearance.
    "ivive": 1e-12,
    # The victim under the perpetrator's step series against the reference on the same series.
    "ddi_series": 1e-5,
    # The exposure ratios against the continuously coupled reference: the declared 0.25 h step.
    "ddi_ratio": 2e-2,
}
FLOOR = 1e-12
PH_PLASMA, PH_INTRACELLULAR, PH_BLOOD_CELLS = 7.4, 7.0, 7.22

# ---- units ---------------------------------------------------------------------------------------

UNITS = {
    "L": ("volume", 1.0),
    "L/h": ("flow", 1.0),
    "mL/min": ("flow", 60.0 / 1000.0),
    "g": ("mass", 1.0),
    "kg": ("mass", 1000.0),
    "mg/g": ("mass_fraction", 1.0),
    "1/h": ("rate", 1.0),
    "mg/L": ("concentration", 1.0),
    "mg/h": ("amount_rate", 1.0),
    "g/mol": ("molar_mass", 1.0),
    "uL/min/mg": ("assay", 1.0),
    "10*6/g": ("cells", 1.0),
}


def q(quantity, dimension):
    """A document quantity in the reference's unit of `dimension` (L, L/h, g, 1/h, mg/L, mg/h)."""
    if quantity is None:
        return None
    kind, factor = UNITS[quantity["unit"]]
    if kind != dimension:
        raise SystemExit(f"{quantity} is not a {dimension}")
    return quantity["value"] * factor


# ---- partitions from the published equations -----------------------------------------------------


def lipid_term(p, composition):
    return p * composition["neutral_lipids"] + (0.3 * p + 0.7) * composition["neutral_phospholipids"]


def poulin_theil(system, compound, organs):
    """Poulin and Theil (2002): Kp from tissue and plasma composition."""
    p = 10 ** compound["lipophilicity"]["log_p"]
    fu = compound["fraction_unbound_plasma"]
    fu_t = 1.0 / (1.0 + 0.5 * (1.0 - fu) / fu)
    plasma = system["plasma"]

    def term(x, c):
        return x * (c["neutral_lipids"] + 0.3 * c["neutral_phospholipids"]) + (c["water"] + 0.7 * c["neutral_phospholipids"])

    out = {}
    for organ in organs:
        c = organ["composition"]
        if organ["kind"] == "adipose":
            x = 10 ** compound["lipophilicity"]["log_d_74"]
            out[organ["id"]] = term(x, c) / term(x, plasma)
        else:
            out[organ["id"]] = term(p, c) / term(p, plasma) * fu / fu_t
    return out


def rodgers_rowland_base(system, compound, organs):
    """Rodgers and Rowland (2005): Kpu of a moderate-to-strong base, times fu_p."""
    p = 10 ** compound["lipophilicity"]["log_p"]
    pka = compound["ionization"]["pka"]
    fu, bp, hct = compound["fraction_unbound_plasma"], compound["blood_to_plasma_ratio"], system["hematocrit"]
    cells = system["blood_cells"]
    x_p = 1 + 10 ** (pka - PH_PLASMA)
    x_bc = 1 + 10 ** (pka - PH_BLOOD_CELLS)
    x_iw = 1 + 10 ** (pka - PH_INTRACELLULAR)
    kpu_bc = (hct - 1 + bp) / (hct * fu)
    ap_bc = q(cells["acidic_phospholipids"], "mass_fraction")
    ka = (kpu_bc - x_bc / x_p * cells["intracellular_water"] - lipid_term(p, cells) / x_p) * x_p / (ap_bc * 10 ** (pka - PH_BLOOD_CELLS))
    out = {}
    for organ in organs:
        c = organ["composition"]
        kpu = (x_iw / x_p * c["intracellular_water"] + c["extracellular_water"]
               + ka * q(c["acidic_phospholipids"], "mass_fraction") * 10 ** (pka - PH_INTRACELLULAR) / x_p
               + lipid_term(p, c) / x_p)
        out[organ["id"]] = kpu * fu
    return out


def supplied(compound, organs):
    spec = compound["partition"]
    scale = compound["blood_to_plasma_ratio"] if spec["basis"] == "tissue_to_blood" else 1.0
    return {o["id"]: spec["coefficients"][o["id"]] * scale for o in organs}


def partitions(system, compound, organs):
    kind = compound["partition"]["kind"]
    if kind == "supplied":
        return supplied(compound, organs)
    if kind == "poulin_theil":
        return poulin_theil(system, compound, organs)
    if kind == "rodgers_rowland":
        if compound["ionization"]["class"] != "strong_base":
            raise SystemExit("the reference writes Rodgers-Rowland for strong bases only")
        return rodgers_rowland_base(system, compound, organs)
    raise SystemExit(f"unknown partition method {kind}")


# ---- the reference model, assembled from the documents -------------------------------------------


def model_organs(system, model):
    template = model.get("template", {"kind": "whole_body"})
    organs = system["organs"]
    if template.get("kind") == "organs":
        keep = set(template["include"])
        organs = [o for o in organs if o["id"] in keep or o["kind"] in ("arterial_blood", "venous_blood", "lung")]
    return organs


def intrinsic_clearance(system, compound):
    """The hepatic intrinsic clearance in L/h, declared or scaled from the assay."""
    hepatic = compound.get("hepatic_clearance")
    if hepatic is None:
        return None
    if hepatic["kind"] == "intrinsic_unbound":
        return q(hepatic["clearance"], "flow")
    assay = hepatic["assay"]
    liver_mass = q(system["liver_mass"], "mass")
    if assay["kind"] == "microsomes":
        per_gram = q(system["microsomal_protein_per_gram_liver"], "mass_fraction")
    else:
        per_gram = q(system["hepatocellularity"], "cells")
    return assay["clearance"]["value"] * per_gram * liver_mass * 60.0 / 1e6 / hepatic["fraction_unbound_incubation"]


class Body:
    """One compound's states in the reference: the pools, each organ, the sinks and an AUC state."""

    def __init__(self, ref, cid, compound, kp, tissues):
        self.id, self.compound, self.kp = cid, compound, kp
        self.fu, self.bp = compound["fraction_unbound_plasma"], compound["blood_to_plasma_ratio"]
        self.clint = intrinsic_clearance(ref.system, compound)
        self.art, self.ven, self.lung = ref.state(f"{cid}:art"), ref.state(f"{cid}:ven"), ref.state(f"{cid}:lung")
        self.organs = {}
        for organ in ref.organs:
            if organ["kind"] in ("arterial_blood", "venous_blood", "lung"):
                continue
            if tissues.get(organ["id"]) == "permeability_limited":
                ps = q(compound["permeability"][organ["id"]], "flow")
                self.organs[organ["id"]] = ("two_space", ref.state(f"{cid}:{organ['id']}:vas"), ref.state(f"{cid}:{organ['id']}:tis"), ps)
            else:
                self.organs[organ["id"]] = ("perfusion", ref.state(f"{cid}:{organ['id']}"))
        renal = compound.get("renal_clearance")
        self.urine = ref.state(f"{cid}:urine") if renal else None
        self.gfr = ref.gfr if renal and renal.get("glomerular_filtration") else 0.0
        self.secretion = renal.get("secretion") if renal else None
        self.auc = ref.state(f"{cid}:auc")
        self.metabolized = None

    def organ_volume(self, ref, oid):
        return q(ref.organ(oid)["volume"], "volume")

    def out_blood(self, y, ref, oid):
        """The blood concentration leaving a perfusion-limited organ."""
        return y[self.organs[oid][1]] * self.bp / (self.organ_volume(ref, oid) * self.kp[oid])

    def liver_unbound(self, y, ref):
        liver = ref.of_kind("liver")
        return self.fu * y[self.organs[liver][1]] / (self.organ_volume(ref, liver) * self.kp[liver])


class Reference:
    """The reference right-hand side of a model over a system and compounds (and a perpetrator)."""

    def __init__(self, system, model, compounds, perpetrator=None, series=None, kp_override=None):
        self.system, self.model = system, model
        self.organs = model_organs(system, model)
        self.by_id = {o["id"]: o for o in self.organs}
        self.co = q(system["cardiac_output"], "flow")
        self.gfr = q(system.get("glomerular_filtration_rate"), "flow") or 0.0
        self.n = 0
        self.names = []
        tissues = model.get("tissues", {})
        perfused = [o for o in self.organs if o["kind"] not in ("arterial_blood", "venous_blood")]
        parent = next(c for c in compounds if c["id"] == model["compound"])
        kp = (kp_override or {}).get(parent["id"]) or partitions(system, parent, perfused)
        self.parent = Body(self, parent["id"], parent, kp, tissues)
        self.metabolites = []
        for met in parent.get("metabolites", []):
            mkp = (kp_override or {}).get(met["id"]) or partitions(system, met, perfused)
            body = Body(self, met["id"], met, mkp, tissues)
            body.ratio = q(met["molar_mass"], "molar_mass") / q(parent["molar_mass"], "molar_mass")
            body.fm = met["fraction_formed"]
            self.metabolites.append(body)
        for body in [self.parent] + self.metabolites:
            if body.clint is not None:
                body.metabolized = self.state(f"{body.id}:metabolized")
        # Absorption.
        self.absorption = None
        if model["dosing"].get("extravascular") and parent.get("absorption"):
            absorption = parent["absorption"]
            self.ka = q(absorption["rate"], "rate")
            self.feces = self.state("feces")
            if absorption.get("transit"):
                transit = absorption["transit"]
                self.kt, self.kge = q(transit["transit_rate"], "rate"), q(transit["gastric_emptying"], "rate")
                self.stomach = self.state("stomach")
                self.cat = [self.state(f"cat{k}") for k in range(transit["segments"])]
                self.absorption = "transit"
                self.depot = self.stomach
            else:
                self.fa = absorption["fraction_absorbed"]
                self.lumen = self.state("lumen")
                self.absorption = "depot"
                self.depot = self.lumen
        # Interaction.
        self.interaction = model.get("interaction")
        self.perpetrator = None
        self.series = series
        if self.interaction:
            enzyme = parent["enzyme"]
            self.kdeg = q(enzyme["kdeg"], "rate")
            self.enzyme = self.state("E")
            pid = self.interaction["perpetrator"]
            pc = next(c for c in compounds if c["id"] == pid)
            self.mechanisms = pc["perpetrator"]
            if perpetrator is not None:
                # The perpetrator's own body on the same organs, perfusion-limited, with its depot.
                pkp = partitions(system, pc, perfused)
                self.perpetrator = Body(self, pid, pc, pkp, {})
                if self.perpetrator.clint is not None:
                    self.perpetrator.metabolized = self.state(f"{pid}:metabolized")
                self.p_ka = q(pc["absorption"]["rate"], "rate")
                self.p_fa = pc["absorption"]["fraction_absorbed"]
                self.p_lumen = self.state(f"{pid}:lumen")
                self.p_feces = self.state(f"{pid}:feces")

    def state(self, name):
        self.names.append(name)
        self.n += 1
        return self.n - 1

    def organ(self, oid):
        return self.by_id[oid]

    def of_kind(self, kind):
        return next(o["id"] for o in self.organs if o["kind"] == kind)

    def inhibitor(self, t, y):
        if self.perpetrator is not None:
            return self.perpetrator.liver_unbound(y, self)
        if self.series is not None:
            times, values = self.series
            k = np.searchsorted(times, t, side="right") - 1
            return values[max(k, 0)] if k >= 0 else 0.0
        return 0.0

    def body_rhs(self, body, y, dy, hepatic_scale=1.0, hepatic_out=None):
        art, ven, lung = body.art, body.ven, body.lung
        v = lambda oid: q(self.organ(oid)["volume"], "volume")  # noqa: E731
        flow = lambda oid: q(self.organ(oid)["blood_flow"], "flow")  # noqa: E731
        c_art = y[art] / v(self.of_kind("arterial_blood"))
        c_ven = y[ven] / v(self.of_kind("venous_blood"))
        lung_id = self.of_kind("lung")
        lung_out = y[lung] * body.bp / (v(lung_id) * body.kp[lung_id])
        dy[ven] -= self.co * c_ven
        dy[lung] += self.co * c_ven - self.co * lung_out
        dy[art] += self.co * lung_out
        liver = self.of_kind("liver") if any(o["kind"] == "liver" for o in self.organs) else None
        liver_in = 0.0
        liver_flow = 0.0
        for oid, states in body.organs.items():
            organ = self.organ(oid)
            qf = flow(oid)
            if states[0] == "two_space":
                _, vas, tis, ps = states
                f = organ["vascular_fraction"]
                v_vas, v_tis = v(oid) * f, v(oid) * (1 - f)
                c_vas = y[vas] / v_vas
                exchange = ps * (c_vas - y[tis] * body.bp / (v_tis * body.kp[oid]))
                dy[art] -= qf * c_art
                dy[vas] += qf * c_art - qf * c_vas - exchange
                dy[tis] += exchange
                dy[ven] += qf * c_vas
                continue
            idx = states[1]
            dy[art] -= qf * c_art
            dy[idx] += qf * c_art
            out = body.out_blood(y, self, oid)
            if organ["kind"] == "liver":
                liver_flow += qf
            elif organ["kind"] in ("gut", "spleen"):
                dy[idx] -= qf * out
                liver_in += qf * out
                liver_flow += qf
            else:
                dy[idx] -= qf * out
                dy[ven] += qf * out
        if liver is not None:
            lidx = body.organs[liver][1]
            dy[lidx] += liver_in - liver_flow * body.out_blood(y, self, liver)
            dy[ven] += liver_flow * body.out_blood(y, self, liver)
            if body.clint is not None:
                flux = body.clint * hepatic_scale * body.liver_unbound(y, self)
                dy[lidx] -= flux
                if hepatic_out is not None:
                    hepatic_out(flux)
                else:
                    dy[body.metabolized] += flux
        if body.urine is not None:
            kidney = self.of_kind("kidney")
            kidx = body.organs[kidney][1]
            unbound = body.fu * y[kidx] / (v(kidney) * body.kp[kidney])
            rate = body.gfr * unbound
            if body.secretion:
                vmax, km = q(body.secretion["vmax"], "amount_rate"), q(body.secretion["km"], "concentration")
                rate += vmax * unbound / (km + unbound)
            dy[kidx] -= rate
            dy[body.urine] += rate
        dy[body.auc] += c_ven / body.bp

    def rhs(self, t, y, infusion):
        dy = np.zeros_like(y)
        i = self.inhibitor(t, y)
        scale = 1.0
        if self.interaction:
            e = y[self.enzyme]
            scale = e
            if "reversible_inhibition" in self.mechanisms:
                scale /= 1 + i / q(self.mechanisms["reversible_inhibition"]["ki"], "concentration")
            synthesis = self.kdeg
            if "induction" in self.mechanisms:
                ind = self.mechanisms["induction"]
                synthesis *= 1 + ind["emax"] * i / (q(ind["ec50"], "concentration") + i)
            dy[self.enzyme] += synthesis - self.kdeg * e
            if "mechanism_based_inactivation" in self.mechanisms:
                mbi = self.mechanisms["mechanism_based_inactivation"]
                dy[self.enzyme] -= q(mbi["kinact"], "rate") * i / (q(mbi["ki_app"], "concentration") + i) * e

        def split(flux):
            formed = 0.0
            for met in self.metabolites:
                dy[met.organs[self.of_kind("liver")][1]] += met.fm * flux * met.ratio
                formed += met.fm
            if formed < 1 - 1e-12:
                dy[self.parent.metabolized] += (1 - formed) * flux

        self.body_rhs(self.parent, y, dy, scale, split)
        for met in self.metabolites:
            self.body_rhs(met, y, dy)
        if self.absorption == "depot":
            gut = self.parent.organs[self.of_kind("gut")][1]
            dy[self.lumen] -= self.ka * y[self.lumen]
            dy[gut] += self.ka * self.fa * y[self.lumen]
            dy[self.feces] += self.ka * (1 - self.fa) * y[self.lumen]
        elif self.absorption == "transit":
            gut = self.parent.organs[self.of_kind("gut")][1]
            dy[self.stomach] -= self.kge * y[self.stomach]
            dy[self.cat[0]] += self.kge * y[self.stomach]
            for k, idx in enumerate(self.cat):
                dy[idx] -= (self.ka + self.kt) * y[idx]
                dy[gut] += self.ka * y[idx]
                nxt = self.cat[k + 1] if k + 1 < len(self.cat) else self.feces
                dy[nxt] += self.kt * y[idx]
        if self.perpetrator is not None:
            self.body_rhs(self.perpetrator, y, dy)
            gut = self.perpetrator.organs[self.of_kind("gut")][1]
            dy[self.p_lumen] -= self.p_ka * y[self.p_lumen]
            dy[gut] += self.p_ka * self.p_fa * y[self.p_lumen]
            dy[self.p_feces] += self.p_ka * (1 - self.p_fa) * y[self.p_lumen]
        dy[self.parent.ven] += infusion
        return dy

    def initial(self):
        y = np.zeros(self.n)
        if self.interaction:
            y[self.enzyme] = 1.0
        return y

    def observe(self, obs, y):
        """An observation's value from a state vector (as the model's matrix defines it)."""
        analyte = obs["analyte"]
        body = self.parent if analyte["kind"] == "parent" else next(m for m in self.metabolites if m.id == analyte["id"])
        matrix = obs["matrix"]
        v = lambda oid: q(self.organ(oid)["volume"], "volume")  # noqa: E731
        kind = matrix["kind"]
        if kind == "venous_plasma":
            return y[body.ven] / v(self.of_kind("venous_blood")) / body.bp
        if kind == "venous_blood":
            return y[body.ven] / v(self.of_kind("venous_blood"))
        if kind == "arterial_plasma":
            return y[body.art] / v(self.of_kind("arterial_blood")) / body.bp
        if kind == "arterial_blood":
            return y[body.art] / v(self.of_kind("arterial_blood"))
        if kind == "tissue":
            states = body.organs[matrix["organ"]]
            if states[0] == "two_space":
                return (y[states[1]] + y[states[2]]) / v(matrix["organ"])
            return y[states[1]] / v(matrix["organ"])
        if kind == "urine":
            return y[body.urine]
        if kind == "feces":
            return y[self.feces]
        raise SystemExit(f"the reference does not observe {kind}")


def regimen_events(regimens, administration_depot):
    """Dose events: (time, amount, duration, target) from a protocol's regimens."""
    events = []
    for regimen in regimens:
        doses = regimen.get("doses", 1)
        interval = regimen.get("interval", 0.0)
        for k in range(doses):
            t = regimen["start"] + k * interval
            target = "iv" if regimen["administration"] == "iv" else administration_depot
            events.append((t, regimen["amount"], regimen.get("duration", 0.0), target))
    return sorted(events)


def solve(ref, events, start, end, times, breakpoints=(), rtol=1e-11, atol=1e-14):
    """The reference solution at `times`, integrated piecewise over every dose and series break.

    `events` are the model compound's; `extra_events` for a perpetrator are in the same list with
    their target `"perpetrator"`. Returns a function of time (dense) over [start, end].
    """
    y = ref.initial()
    edges = sorted({start, end, *[e[0] for e in events], *[e[0] + e[2] for e in events if e[2] > 0], *breakpoints})
    edges = [e for e in edges if start <= e <= end]
    pieces = []
    t = start
    for edge in edges:
        if edge > t:
            infusion = sum(e[1] / e[2] for e in events if e[2] > 0 and e[0] <= t < e[0] + e[2] and e[3] == "iv")
            sol = solve_ivp(lambda tt, yy: ref.rhs(tt, yy, infusion), (t, edge), y, method="Radau",
                            rtol=rtol, atol=atol, dense_output=True)
            if not sol.success:
                raise SystemExit(f"the reference solve failed: {sol.message}")
            pieces.append((t, edge, sol.sol))
            y = sol.y[:, -1].copy()
            t = edge
        for e in events:
            if e[0] == t and e[2] == 0:
                if e[3] == "iv":
                    y[ref.parent.ven] += e[1]
                elif e[3] == "perpetrator":
                    y[ref.p_lumen] += e[1]
                else:
                    y[ref.depot] += e[1]

    def at(tt):
        for a, b, f in pieces:
            if a <= tt <= b:
                return f(tt)
        if tt == start:
            return ref.initial()
        raise SystemExit(f"{tt} is outside the reference solve")

    return at


def reference_metric(ref, at, obs, kind, window, dense_times):
    if kind == "auc":
        body = ref.parent if obs["analyte"]["kind"] == "parent" else next(m for m in ref.metabolites if m.id == obs["analyte"]["id"])
        return at(window["end"])[body.auc] - at(window["start"])[body.auc]
    if kind == "value_at_end":
        return ref.observe(obs, at(window["end"]))
    values = np.array([ref.observe(obs, at(t)) for t in dense_times])
    k = int(np.argmax(values))
    lo, hi = dense_times[max(k - 1, 0)], dense_times[min(k + 1, len(dense_times) - 1)]
    if hi > lo:
        res = minimize_scalar(lambda t: -ref.observe(obs, at(t)), bounds=(lo, hi), method="bounded",
                              options={"xatol": 1e-9})
        t_max, c_max = res.x, -res.fun
        if values[k] > c_max:
            t_max, c_max = dense_times[k], values[k]
    else:
        t_max, c_max = dense_times[k], values[k]
    return c_max if kind == "cmax" else t_max


# ---- running MANTRA ------------------------------------------------------------------------------


def run(args, what):
    done = subprocess.run(args, capture_output=True, text=True)
    if done.returncode != 0:
        raise SystemExit(f"{what} failed:\n{done.stderr}")
    return done


def write(path, document):
    path.write_bytes(json.dumps(document).encode())


def compile_package(mantra, work, name, system, model, compounds):
    case = work / name
    case.mkdir(exist_ok=True)
    write(case / "system.json", system)
    write(case / "model.json", model)
    args = [mantra, "pbpk", "compile", str(case / "system.json"), str(case / "model.json")]
    for compound in compounds:
        write(case / f"{compound['id']}.compound.json", compound)
        args += ["--compound", str(case / f"{compound['id']}.compound.json")]
    run(args + ["--output", str(case / "package.json")], f"{name}'s compile")
    return json.loads((case / "package.json").read_text())


def trial(mantra, work, name, system, model, compounds, protocol, threads=4, ledger=None):
    case = work / name
    case.mkdir(exist_ok=True)
    write(case / "system.json", system)
    write(case / "model.json", model)
    write(case / "protocol.json", protocol)
    args = [mantra, "pbpk", "trial", str(case / "system.json"), str(case / "model.json"), str(case / "protocol.json")]
    for compound in compounds:
        write(case / f"{compound['id']}.compound.json", compound)
        args += ["--compound", str(case / f"{compound['id']}.compound.json")]
    if ledger:
        args += ["--ledger", str(ledger)]
    run(args + [*FLAGS, "--threads", str(threads), "--output", str(case / "trial.json")], f"{name}'s trial")
    return json.loads((case / "trial.json").read_text())


def audit(mantra, work, name, system, model, compounds, protocol, step):
    case = work / name
    case.mkdir(exist_ok=True)
    write(case / "system.json", system)
    write(case / "model.json", model)
    write(case / "protocol.json", protocol)
    args = [mantra, "pbpk", "audit", str(case / "system.json"), str(case / "model.json")]
    for compound in compounds:
        write(case / f"{compound['id']}.compound.json", compound)
        args += ["--compound", str(case / f"{compound['id']}.compound.json")]
    run(args + ["--protocol", str(case / "protocol.json"), "--step", str(step), *FLAGS, "--threads", "4", "--output", str(case / "audit.json")],
        f"{name}'s audit")
    return json.loads((case / "audit.json").read_text())


def population(mantra, work, name, system, model, compounds, protocol, pop, threads):
    case = work / f"{name}_{threads}"
    case.mkdir(exist_ok=True)
    write(case / "system.json", system)
    write(case / "model.json", model)
    write(case / "protocol.json", protocol)
    write(case / "population.json", pop)
    args = [mantra, "pbpk", "population", str(case / "system.json"), str(case / "model.json"),
            str(case / "protocol.json"), str(case / "population.json")]
    for compound in compounds:
        write(case / f"{compound['id']}.compound.json", compound)
        args += ["--compound", str(case / f"{compound['id']}.compound.json")]
    run(args + ["--ledger", str(case / "ledger.ndjson"), *FLAGS, "--threads", str(threads),
                "--output", str(case / "population_report.json")], f"{name}'s population at {threads} threads")
    return (case / "ledger.ndjson").read_bytes(), json.loads((case / "population_report.json").read_text()), case / "ledger.ndjson"


# ---- comparisons ---------------------------------------------------------------------------------


def plain(value):
    """NumPy scalars and arrays as the JSON types the report holds."""
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"{type(value).__name__} is not JSON")


def deviation(mine, reference, floor=FLOOR):
    mine, reference = np.asarray(mine, dtype=float), np.asarray(reference, dtype=float)
    return float(np.max(np.abs(mine - reference) / np.maximum(np.abs(reference), floor))) if mine.size else 0.0


def samples_of(report, arm):
    rows = [r for r in report["samples"] if r["arm"] == arm and r["subject"] == "typical"]
    out = {}
    for r in rows:
        out.setdefault(r["observation"], []).append((r["time"], r["value"]))
    return {k: sorted(v) for k, v in out.items()}


def metric_of(report, arm, metric):
    row = next(r for r in report["metrics"] if r["arm"] == arm and r["metric"] == metric and r["subject"] == "typical")
    if row["status"] != "ok":
        raise SystemExit(f"metric {metric} of {arm}: {row['status']}")
    return row["value"]


def ratio_of(report, ratio):
    return next(r for r in report["ratio_summaries"] if r["ratio"] == ratio)["geometric_mean"]


def compare_arm(ref, at, report, protocol, arm_id, model):
    """Every sampled prediction and every metric of an arm against the reference."""
    arm = next(a for a in protocol["arms"] if a["id"] == arm_id)
    observations = {o["id"]: o for o in model["observations"]}
    samples = samples_of(report, arm_id)
    mine, theirs = [], []
    curves = {}
    for sampling in arm["sampling"]:
        obs = observations[sampling["observation"]]
        pairs = samples[sampling["observation"]]
        values = [v for _, v in pairs]
        refs = [ref.observe(obs, at(t)) for t, _ in pairs]
        mine += values
        theirs += refs
        curves[sampling["observation"]] = {"times": [t for t, _ in pairs], "mantra": values, "reference": refs}
    out = {"prediction": deviation(mine, theirs), "curves": curves}
    end = max(max(s["times"]) for s in arm["sampling"])
    dense = np.linspace(0.0, end, 4001)
    sampled = {s["observation"] for s in arm["sampling"]}
    for metric in protocol.get("exposure_metrics", []):
        if metric["observation"] not in sampled:
            # The trial computes a metric only where the arm samples its observation; no row is right.
            if any(r["arm"] == arm_id and r["metric"] == metric["id"] for r in report["metrics"]):
                raise SystemExit(f"{arm_id}: metric {metric['id']} reported for an observation the arm does not sample")
            continue
        obs = observations[metric["observation"]]
        value = metric_of(report, arm_id, metric["id"])
        reference = reference_metric(ref, at, obs, metric["kind"], metric["window"], dense)
        if metric["kind"] == "tmax":
            out.setdefault("tmax_rows", []).append(abs(value - reference))
        elif metric["kind"] == "cmax":
            out.setdefault("cmax_rows", []).append(deviation([value], [reference]))
        else:
            out.setdefault("auc_rows", []).append(deviation([value], [reference]))
        out.setdefault("metrics", {})[metric["id"]] = {"mantra": value, "reference": reference}
    for key, field in (("auc_rows", "auc"), ("cmax_rows", "cmax"), ("tmax_rows", "tmax")):
        if key in out:
            out[field] = max(out.pop(key))
    return out


# ---- the study -----------------------------------------------------------------------------------


def load(root_dir, name):
    return json.loads((root_dir / FIXTURES / name).read_text())


def run_study(root_dir, mantra):
    reduced = load(root_dir, "adult_reduced.system.json")
    whole = load(root_dir, "adult_whole_body.system.json")
    iv_compound = load(root_dir, "demo_iv.compound.json")
    oral_compound = load(root_dir, "demo_oral.compound.json")
    inhibitor = load(root_dir, "demo_inhibitor.compound.json")
    iv_model = load(root_dir, "demo_iv.model.json")
    oral_model = load(root_dir, "demo_oral.model.json")
    ddi_model = load(root_dir, "demo_ddi.model.json")
    iv_protocol = load(root_dir, "demo_iv.protocol.json")
    oral_protocol = load(root_dir, "demo_oral.protocol.json")
    ddi_protocol = load(root_dir, "demo_ddi.protocol.json")
    pop = load(root_dir, "demo.population.json")
    cases = []
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)

        # 1. The IV demonstrator: bolus and infusion.
        report = trial(mantra, work, "iv", reduced, iv_model, [iv_compound], iv_protocol)
        ref = Reference(reduced, iv_model, [iv_compound])
        for arm in iv_protocol["arms"]:
            at = solve(ref, regimen_events(arm["regimens"], None), 0.0, 24.0, None)
            cases.append({"case": f"iv {arm['id']}", **compare_arm(ref, at, report, iv_protocol, arm["id"], iv_model)})

        # 2. Steady state against the closed form.
        ss_protocol = {
            "schema_version": iv_protocol["schema_version"], "id": "steady_state",
            "context_of_use": {"question": "the steady-state arterial concentration under a constant infusion", "intended_outputs": ["arterial plasma at 400 h"]},
            "arms": [{"id": "infusion", "regimens": [{"administration": "iv", "amount": 40000.0, "duration": 400.0, "start": 0.0, "doses": 1}],
                      "sampling": [{"observation": "c_arterial", "times": [400.0]}, {"observation": "cp", "times": [400.0]}]}],
            "exposure_metrics": [], "exposure_ratios": []}
        report = trial(mantra, work, "steady_state", reduced, iv_model, [iv_compound], ss_protocol)
        organs = {o["id"]: o for o in reduced["organs"]}
        fu_b = iv_compound["fraction_unbound_plasma"] / iv_compound["blood_to_plasma_ratio"]
        q_h = q(organs["liver"]["blood_flow"], "flow") + q(organs["gut"]["blood_flow"], "flow")
        clint = q(iv_compound["hepatic_clearance"]["clearance"], "flow")
        cl_h = q_h * fu_b * clint / (q_h + fu_b * clint)
        q_k = q(organs["kidney"]["blood_flow"], "flow")
        gfr = q(reduced["glomerular_filtration_rate"], "flow")
        cl_r = q_k * fu_b * gfr / (q_k + fu_b * gfr)
        rate = 40000.0 / 400.0
        c_art_blood = rate / (cl_h + cl_r)
        mine = samples_of(report, "infusion")
        c_art_plasma = c_art_blood / iv_compound["blood_to_plasma_ratio"]
        cases.append({"case": "steady state", "steady_state": deviation([mine["c_arterial"][0][1], mine["cp"][0][1]], [c_art_plasma, c_art_plasma]),
                      "closed_form": {"rate": rate, "hepatic_blood_clearance": cl_h, "renal_blood_clearance": cl_r,
                                      "arterial_plasma": c_art_plasma, "mantra_arterial": mine["c_arterial"][0][1], "mantra_venous": mine["cp"][0][1]}})

        # 3. Mass ledgers.
        for name, system, model, compounds, protocol in (("iv", reduced, iv_model, [iv_compound], iv_protocol),
                                                        ("oral", whole, oral_model, [oral_compound], oral_protocol)):
            report = audit(mantra, work, f"audit_{name}", system, model, compounds, protocol, 0.5)
            worst = max(l["max_relative_residual"] for l in report["mass_ledgers"])
            failed = sum(l["failed_rows"] for l in report["mass_ledgers"])
            cases.append({"case": f"mass ledger {name}", "mass_ledger": worst, "failed_rows": failed,
                          "ledgers": [{"subject": l["subject"], "compound": l["compound"],
                                       "times": [r["time"] for r in l["rows"]],
                                       "residual": [abs(r["residual"]) / max(r["dosed"], FLOOR) for r in l["rows"]]} for l in report["mass_ledgers"]],
                          "flow_balanced": report["flows"]["balanced"], "units_verified": report["units"]["verified"] if "verified" in report["units"] else None})

        # 4. Dose linearity.
        tripled = copy.deepcopy(iv_protocol)
        for arm in tripled["arms"]:
            for regimen in arm["regimens"]:
                regimen["amount"] *= 3.0
        one = trial(mantra, work, "dose_1", reduced, iv_model, [iv_compound], iv_protocol)
        three = trial(mantra, work, "dose_3", reduced, iv_model, [iv_compound], tripled)
        a = [r["value"] for r in one["samples"]]
        b = [r["value"] for r in three["samples"]]
        cases.append({"case": "dose linearity", "dose_linearity": deviation(b, [3.0 * x for x in a])})

        # 5. The permeability limit.
        perm_model = copy.deepcopy(iv_model)
        perm_model["tissues"] = {"rest": "permeability_limited"}
        perm_compound = copy.deepcopy(iv_compound)
        perm_compound["partition"]["coefficients"]["rest"] = 3.0
        f = organs["rest"]["vascular_fraction"]
        kp_eff = iv_compound["blood_to_plasma_ratio"] * f + 3.0 * (1 - f)
        limit_compound = copy.deepcopy(iv_compound)
        limit_compound["partition"]["coefficients"]["rest"] = kp_eff
        limit_report = trial(mantra, work, "perm_limit", reduced, iv_model, [limit_compound], iv_protocol)
        limit_cp = [v for _, v in samples_of(limit_report, "bolus")["cp"]]
        perm = {}
        for ps in (20.0, 1e3, 1e7):
            c = copy.deepcopy(perm_compound)
            c["permeability"] = {"rest": {"value": ps, "unit": "L/h"}}
            r = trial(mantra, work, f"perm_{ps:g}", reduced, perm_model, [c], iv_protocol)
            perm[ps] = (r, [v for _, v in samples_of(r, "bolus")["cp"]])
        c20 = copy.deepcopy(perm_compound)
        c20["permeability"] = {"rest": {"value": 20.0, "unit": "L/h"}}
        ref = Reference(reduced, perm_model, [c20])
        at = solve(ref, regimen_events(iv_protocol["arms"][0]["regimens"], None), 0.0, 24.0, None)
        two_space = compare_arm(ref, at, perm[20.0][0], {**iv_protocol, "exposure_metrics": []}, "bolus", perm_model)
        times = [t for t, _ in samples_of(limit_report, "bolus")["cp"]]
        cases.append({"case": "permeability limit",
                      "prediction": two_space["prediction"],
                      "permeability_limit": deviation(perm[1e7][1], limit_cp),
                      "permeability_control": deviation(perm[20.0][1], limit_cp),
                      "kp_effective": kp_eff,
                      "curves": {"times": times, "limit": limit_cp, **{f"ps_{ps:g}": perm[ps][1] for ps in perm}}})

        # 6. No dose: an arm with no regimens (a zero amount is refused by name, as the event layer refuses it).
        zero = copy.deepcopy(iv_protocol)
        for arm in zero["arms"]:
            arm["regimens"] = []
        zero["exposure_metrics"] = [m for m in zero["exposure_metrics"] if m["kind"] in ("auc", "value_at_end")]
        zero["exposure_ratios"] = []
        report = trial(mantra, work, "zero", reduced, iv_model, [iv_compound], zero)
        if not report["samples"] or len(report["metrics"]) != 2 * len(zero["arms"]):
            raise SystemExit(f"no dose: the undosed arms gave {len(report['samples'])} samples and {len(report['metrics'])} metrics: {report['arms']}")
        values = [abs(r["value"]) for r in report["samples"]] + [abs(r["value"]) for r in report["metrics"] if r["status"] == "ok"]
        cases.append({"case": "no dose", "samples": len(report["samples"]), "zero_dose": max(values), "metric_statuses": sorted({r["status"] for r in report["metrics"]})})

        # 7. The whole-body oral demonstrator.
        report = trial(mantra, work, "oral", whole, oral_model, [oral_compound], oral_protocol)
        ref = Reference(whole, oral_model, [oral_compound])
        for arm in oral_protocol["arms"]:
            at = solve(ref, regimen_events(arm["regimens"], "depot"), 0.0, 48.0, None)
            cases.append({"case": f"oral {arm['id']}", **compare_arm(ref, at, report, oral_protocol, arm["id"], oral_model)})
        transit = oral_compound["absorption"]["transit"]
        ka, kt = q(oral_compound["absorption"]["rate"], "rate"), q(transit["transit_rate"], "rate")
        unabsorbed = (kt / (ka + kt)) ** transit["segments"]
        feces = metric_of(report, "oral", "feces_48")
        cases.append({"case": "transit fraction absorbed", "cat_fraction": deviation([feces], [50.0 * unabsorbed]),
                      "closed_form": {"fraction_absorbed": 1 - unabsorbed, "feces_48": 50.0 * unabsorbed, "mantra": feces}})

        # 8. Partitions and 9. IVIVE, from the compiled packages.
        package = compile_package(mantra, work, "compile_oral", whole, oral_model, [oral_compound])
        params = {p["id"]: p["value"] for p in package["scientific_model"]["parameters"]}
        perfused = [o for o in whole["organs"] if o["kind"] not in ("arterial_blood", "venous_blood")]
        pt = poulin_theil(whole, oral_compound, perfused)
        pt_dev = deviation([params[f"demo_oral_KP_{o}"] for o in pt], list(pt.values()))
        ddi_package = compile_package(mantra, work, "compile_ddi", reduced, ddi_model, [oral_compound, inhibitor])
        # The perpetrator's package is internal to the trial; its partitions are checked through a
        # model of the perpetrator written here.
        perp_model = {"schema_version": ddi_model["schema_version"], "id": "perpetrator_check", "system": reduced["id"],
                      "compound": inhibitor["id"], "units": ddi_model["units"], "dosing": {"extravascular": True},
                      "observations": [{"id": "cp", "analyte": {"kind": "parent"}, "matrix": {"kind": "venous_plasma"},
                                        "error": {"kind": "proportional", "sigma_prop": 0.1}}]}
        perp_package = compile_package(mantra, work, "compile_perp", reduced, perp_model, [inhibitor])
        pparams = {p["id"]: p["value"] for p in perp_package["scientific_model"]["parameters"]}
        reduced_perfused = [o for o in reduced["organs"] if o["kind"] not in ("arterial_blood", "venous_blood")]
        rr = rodgers_rowland_base(reduced, inhibitor, reduced_perfused)
        rr_dev = deviation([pparams[f"demo_inhibitor_KP_{o}"] for o in rr], list(rr.values()))
        cases.append({"case": "partitions", "partitions": max(pt_dev, rr_dev),
                      "poulin_theil": {o: {"mantra": params[f"demo_oral_KP_{o}"], "reference": pt[o]} for o in pt},
                      "rodgers_rowland": {o: {"mantra": pparams[f"demo_inhibitor_KP_{o}"], "reference": rr[o]} for o in rr}})
        ivive = intrinsic_clearance(whole, oral_compound)
        dparams = {p["id"]: p["value"] for p in ddi_package["scientific_model"]["parameters"]}
        cases.append({"case": "ivive", "ivive": deviation([params["demo_oral_CLINT_REF"], dparams["demo_oral_CLINT"]], [ivive, ivive]),
                      "scaled_intrinsic_clearance": ivive})

        # 10. The DDI.
        report = trial(mantra, work, "ddi", reduced, ddi_model, [oral_compound, inhibitor], ddi_protocol)
        ref = Reference(reduced, ddi_model, [oral_compound, inhibitor])
        at = solve(ref, regimen_events(ddi_protocol["arms"][0]["regimens"], "depot"), 0.0, 48.0, None)
        alone = compare_arm(ref, at, report, ddi_protocol, "alone", ddi_model)
        cases.append({"case": "ddi alone", **alone})
        arm = next(a for a in ddi_protocol["arms"] if a["id"] == "with_inhibitor")
        perpetrator = next(a["perpetrator"] for a in report["arms"] if a["id"] == "with_inhibitor")
        series_t = np.array([t for t, _ in perpetrator["typical_series"]])
        series_v = np.array([v for _, v in perpetrator["typical_series"]])
        ref_series = Reference(reduced, ddi_model, [oral_compound, inhibitor], series=(series_t, series_v))
        events = regimen_events(arm["regimens"], "depot")
        at_series = solve(ref_series, events, float(series_t[0]), 48.0, None, breakpoints=series_t.tolist())
        with_series = compare_arm(ref_series, at_series, report, {**ddi_protocol, "exposure_metrics": []}, "with_inhibitor", ddi_model)
        ref_coupled = Reference(reduced, ddi_model, [oral_compound, inhibitor], perpetrator=True)
        p_events = [(t, a, d, "perpetrator") for t, a, d, _ in regimen_events(arm["perpetrator"]["regimens"], "depot")]
        at_coupled = solve(ref_coupled, events + p_events, -48.0, 48.0, None)
        at_alone = solve(ref_coupled, events, -48.0, 48.0, None)
        observations = {o["id"]: o for o in ddi_model["observations"]}
        dense = np.linspace(0.0, 48.0, 4801)
        ratios = {}
        for ratio in ddi_protocol["exposure_ratios"]:
            metric = next(m for m in ddi_protocol["exposure_metrics"] if m["id"] == ratio["metric"])
            obs = observations[metric["observation"]]
            with_value = reference_metric(ref_coupled, at_coupled, obs, metric["kind"], metric["window"], dense)
            alone_value = reference_metric(ref_coupled, at_alone, obs, metric["kind"], metric["window"], dense)
            ratios[ratio["id"]] = {"mantra": ratio_of(report, ratio["id"]), "reference_continuous": with_value / alone_value}
        enzyme = [float(at_coupled(t)[ref_coupled.enzyme]) for t in np.linspace(-48.0, 48.0, 385)]
        inhibitor_curve = [float(ref_coupled.inhibitor(t, at_coupled(t))) for t in np.linspace(-48.0, 48.0, 385)]
        cases.append({"case": "ddi with inhibitor", "ddi_series": with_series["prediction"],
                      "ddi_ratio": deviation([r["mantra"] for r in ratios.values()], [r["reference_continuous"] for r in ratios.values()]),
                      "ratios": ratios, "curves": with_series["curves"], "series_step": perpetrator["series_step"],
                      "series": {"times": series_t.tolist(), "mantra": series_v.tolist(),
                                 "reference_times": np.linspace(-48.0, 48.0, 385).tolist(), "reference": inhibitor_curve, "enzyme": enzyme}})

        # 11. Threads: the population ledger and the trial over it.
        ledgers, reports = [], []
        for threads in THREADS:
            ledger, pop_report, path = population(mantra, work, "population", whole, oral_model, [oral_compound], oral_protocol, pop, threads)
            ledgers.append(ledger)
            t_report = trial(mantra, work, f"population_trial_{threads}", whole, oral_model, [oral_compound], oral_protocol, threads, path)
            t_report["threads"] = None
            reports.append(json.dumps(t_report, sort_keys=True))
        cases.append({"case": "threads", "ledger_identical": all(l == ledgers[0] for l in ledgers),
                      "trial_identical": all(r == reports[0] for r in reports),
                      "population": {k: pop_report[k] for k in ("requested", "accepted", "rejected", "failed")},
                      "threads": THREADS})

    report = {
        "schema_version": "mantra.validation-pbpk-evidence/v1alpha1",
        "tolerances": TOLERANCES,
        "floor": FLOOR,
        "flags": FLAGS,
        "reference": "right-hand sides assembled here from the documents, scipy Radau at rtol 1e-11 and atol 1e-14, "
                     "an AUC state integrated with the system, Cmax by a bounded search on the dense solution, "
                     "partitions from the published equations",
        "cases": cases,
    }
    report["holds"] = verdicts(report)
    stamp(report, root_dir)
    (root_dir / REPORT).parent.mkdir(parents=True, exist_ok=True)
    (root_dir / REPORT).write_bytes((json.dumps(report, indent=1, default=plain) + "\n").encode())
    figures(root_dir, report)


CHECKS = [
    ("prediction", "values"), ("auc", "auc"), ("cmax", "cmax"), ("tmax", "tmax"), ("steady_state", "steady_state"),
    ("mass_ledger", "mass_ledger"), ("dose_linearity", "dose_linearity"), ("permeability_limit", "permeability_limit"),
    ("zero_dose", "zero_dose"), ("cat_fraction", "cat_fraction"), ("partitions", "partitions"), ("ivive", "ivive"),
    ("ddi_series", "ddi_series"), ("ddi_ratio", "ddi_ratio"),
]


def verdicts(report):
    t = report["tolerances"]
    out = {}
    for case in report["cases"]:
        for field, tolerance in CHECKS:
            if field in case:
                out[f"{case['case']}: {field}"] = case[field] <= t[tolerance]
        if "permeability_control" in case:
            out[f"{case['case']}: permeability_control"] = case["permeability_control"] >= t["permeability_control"]
        if "failed_rows" in case:
            out[f"{case['case']}: failed_rows"] = case["failed_rows"] == 0
        if "ledger_identical" in case:
            out[f"{case['case']}: ledger"] = bool(case["ledger_identical"])
            out[f"{case['case']}: trial"] = bool(case["trial_identical"])
    return out


# ---- figures and README --------------------------------------------------------------------------


def figures(root_dir, report):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import dashboard_style as style

    style.use()
    assets = root_dir / ASSETS
    assets.mkdir(parents=True, exist_ok=True)
    cases = {c["case"]: c for c in report["cases"]}

    # The IV demonstrator: MANTRA's samples (markers) on the reference (lines).
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, arm in zip(axes, ("iv bolus", "iv infusion")):
        curves = cases[arm]["curves"]
        for colour, (obs, c) in zip(style.SERIES, (kv for kv in curves.items() if kv[0] != "urine")):
            ax.plot(c["times"], c["reference"], "-", color=colour, lw=1.2, label=f"{obs}: reference")
            ax.plot(c["times"], c["mantra"], "o", color=colour, ms=4, mfc="none", label=f"{obs}: mantra")
        ax.set_yscale("log")
        ax.set_xlabel("time (h)")
        ax.set_ylabel("concentration (mg/L)")
        ax.set_title(f"{arm}: 100 mg")
        ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(assets / "iv.svg")
    plt.close(fig)

    # Mass ledgers.
    fig, ax = plt.subplots(figsize=(8, 4))
    k = 0
    for name in ("mass ledger iv", "mass ledger oral"):
        for ledger in cases[name]["ledgers"]:
            colour = style.SERIES[k % len(style.SERIES)]
            ax.plot(ledger["times"], np.array(ledger["residual"]) + 1e-18, "o-", color=colour, ms=3, lw=1,
                    label=f"{name.split()[-1]} {ledger['subject']} ({ledger['compound']})")
            k += 1
    ax.axhline(report["tolerances"]["mass_ledger"], color=style.TEXT_MUTED, ls="--", lw=1, label="tolerance")
    ax.set_yscale("log")
    ax.set_xlabel("time (h)")
    ax.set_ylabel("|dosed - body - sinks - metabolites| / dosed (+1e-18)")
    ax.set_title("Mass ledgers along the arms")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(assets / "mass_ledger.svg")
    plt.close(fig)

    # The permeability limit.
    perm = cases["permeability limit"]
    fig, ax = plt.subplots(figsize=(7, 4))
    c = perm["curves"]
    ax.plot(c["times"], c["limit"], "-", color=style.TEXT_LIGHT, lw=2, label=f"perfusion-limited, Kp' = {perm['kp_effective']:.3f}")
    for colour, key in zip(style.SERIES, ("ps_20", "ps_1000", "ps_1e+07")):
        if key in c:
            ax.plot(c["times"], c[key], "o--", color=colour, ms=4, lw=1, label=f"two-space, PS = {key[3:]} L/h")
    ax.set_yscale("log")
    ax.set_xlabel("time (h)")
    ax.set_ylabel("venous plasma (mg/L)")
    ax.set_title("The two-space tissue tends to the perfusion-limited organ")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(assets / "permeability_limit.svg")
    plt.close(fig)

    # The DDI.
    ddi = cases["ddi with inhibitor"]
    alone = cases["ddi alone"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    s = ddi["series"]
    left.plot(s["reference_times"], s["reference"], "-", color=style.TEAL, lw=1.2, label="perpetrator unbound liver: reference (continuous)")
    left.step(s["times"], s["mantra"], where="post", color=style.ORANGE, lw=1, label=f"series handed to the victim (step {ddi['series_step']} h)")
    left.set_xlabel("time (h)")
    left.set_ylabel("concentration (mg/L)")
    left.set_title("The perpetrator")
    left.legend(fontsize=7)
    twin = left.twinx()
    twin.plot(s["reference_times"], s["enzyme"], ":", color=style.PURPLE, lw=1.2, label="enzyme activity E (reference)")
    twin.set_ylabel("relative enzyme activity")
    twin.legend(fontsize=7, loc="lower right")
    for colour, (label, curves) in zip((style.BLUE, style.PINK), (("alone", alone["curves"]), ("with inhibitor", ddi["curves"]))):
        c = curves["cp"]
        right.plot(c["times"], c["reference"], "-", color=colour, lw=1.2, label=f"{label}: reference")
        right.plot(c["times"], c["mantra"], "o", color=colour, ms=4, mfc="none", label=f"{label}: mantra")
    right.set_yscale("log")
    right.set_xlabel("time (h)")
    right.set_ylabel("victim venous plasma (mg/L)")
    ratios = ", ".join(f"{k} {v['mantra']:.2f}" for k, v in ddi["ratios"].items())
    right.set_title(f"The victim ({ratios})", fontsize=9)
    right.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(assets / "ddi.svg")
    plt.close(fig)


def block(report):
    t = report["tolerances"]
    rows = []
    for case in report["cases"]:
        for field, tolerance in CHECKS:
            if field in case:
                unit = " h" if field == "tmax" else ""
                rows.append([case["case"], field.replace("_", " "), f"{case[field]:.1e}{unit}", f"<= {t[tolerance]:.0e}{unit}",
                             "yes" if case[field] <= t[tolerance] else "no"])
        if "permeability_control" in case:
            rows.append([case["case"], "control: PS 20 L/h against the limit", f"{case['permeability_control']:.1e}",
                         f">= {t['permeability_control']:.0e}", "yes" if case["permeability_control"] >= t["permeability_control"] else "no"])
        if "failed_rows" in case:
            rows.append([case["case"], "failed ledger rows", str(case["failed_rows"]), "0", "yes" if case["failed_rows"] == 0 else "no"])
        if "ledger_identical" in case:
            rows.append([case["case"], f"population ledger at {case['threads']} threads", "identical" if case["ledger_identical"] else "differs", "identical",
                         "yes" if case["ledger_identical"] else "no"])
            rows.append([case["case"], f"trial report at {case['threads']} threads", "identical" if case["trial_identical"] else "differs", "identical",
                         "yes" if case["trial_identical"] else "no"])
    ddi = next(c for c in report["cases"] if c["case"] == "ddi with inhibitor")
    ratio_rows = [[k, f"{v['mantra']:.4f}", f"{v['reference_continuous']:.4f}"] for k, v in ddi["ratios"].items()]
    threads = next(c for c in report["cases"] if c["case"] == "threads")
    lines = [
        f"Recorded at {describe(report)}, MANTRA under `{' '.join(report['flags'])}`; the reference: {report['reference']}.",
        "",
        table(["case", "quantity", "largest deviation", "tolerance", "holds"], ["---", "---", "---:", "---:", "---"], rows),
        "",
        f"The exposure ratios of the DDI arm (MANTRA on the {ddi['series_step']} h step series; the reference coupled continuously):",
        "",
        table(["ratio", "mantra", "reference"], ["---", "---:", "---:"], ratio_rows),
        "",
        f"The population: {threads['population']['requested']} candidates requested, {threads['population']['accepted']} accepted, "
        f"rejected {json.dumps(threads['population']['rejected'])}, failed {json.dumps(threads['population']['failed'])}.",
        "",
        "![The intravenous demonstrator](assets/iv.svg)",
        "",
        "![Mass ledgers](assets/mass_ledger.svg)",
        "",
        "![The permeability limit](assets/permeability_limit.svg)",
        "",
        "![The drug-drug interaction](assets/ddi.svg)",
    ]
    return "\n".join(lines)


def render(root_dir, check):
    report_path = root_dir / REPORT
    readme = root_dir / LAYER / "README.md"
    text = readme.read_text()
    if not report_path.exists():
        if check and "pbpk-evidence:begin" in text:
            raise SystemExit(f"{REPORT} is missing; run `just on-demand pbpk-evidence`")
        return
    report = json.loads(report_path.read_text())
    assert report["holds"] == verdicts(report), "the verdicts are not the report's numbers"
    rendered = replace_block(text, "pbpk-evidence", block(report), readme)
    if check:
        if rendered != text:
            raise SystemExit(f"{readme} is not what {REPORT} renders to")
        return
    readme.write_bytes(rendered.encode())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--mantra", default="target/release/mantra", help="the binary to run")
    args = parser.parse_args()
    root_dir = Path(args.root).resolve()
    if not args.check:
        run_study(root_dir, str((root_dir / args.mantra).resolve()))
    render(root_dir, args.check)


if __name__ == "__main__":
    main()

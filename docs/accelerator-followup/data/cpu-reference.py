"""Whole friberg fits by the contracted adjoint on every CPU thread: the reference of a device's Laplace fit (#480).
python3 run.py MANTRA [sizes] [optimizers]   One run each, smallest size first; rows.jsonl and cpu.json (for predict3.py) beside this file.
The machine must be quiet. A second, untimed run at 300 subjects takes the solver counts (--solver-telemetry costs time)."""
import json,os,subprocess,sys,time
from pathlib import Path
H=Path(__file__).resolve().parent; LIMIT=590; mantra=sys.argv[1]
sizes=(sys.argv[2] if len(sys.argv)>2 else "300,1000,3000").split(","); every=(sys.argv[3] if len(sys.argv)>3 else "conventional,rbfgs,rtr,bfgs,lbfgs").split(",")
JET=[f for o in ("value-only","first-order","second-order","higher-order") for f in (f"--generic-ode-solver-{o}","tsit45_jet")]
threads=int(os.environ.get("THREADS",os.cpu_count())); C=H/"cpu.json"; table=json.loads(C.read_text()) if C.exists() else {}
def fit(o,n,extra=()):
    out=H/f"{o}-{n}.json"; f=H/"cases"/f"ode-{n}"
    cmd=[mantra,"fit",str(f/"model.json"),str(f/"events.json"),*JET,"--ode-gradient","contracted_adjoint","--no-uncertainty","--output",str(out),"--max-iterations","100","--threads",str(threads),"--optimizer","rtr" if o=="conventional" else o,*(["--trust-region-step","conventional"] if o=="conventional" else []),*extra]
    s=time.monotonic()
    try: p=subprocess.run(cmd,capture_output=True,text=True,timeout=LIMIT); error=p.stderr[-400:] if p.returncode else None
    except subprocess.TimeoutExpired: error=f"past {LIMIT} s"
    row=dict(optimizer=o,subjects=int(n),threads=threads,seconds=round(time.monotonic()-s,2),counted=bool(extra),error=error)
    if not error:
        r=json.loads(out.read_text()); it=r["iterations"]
        counts={k:sum(i["evaluations"][k] for i in it) for k in ("objective","gradient","metric")}
        row.update(converged=r["converged"],objective=r["objective"],iterations=len(it),evaluations=counts)
    with (H/"rows.jsonl").open("a") as h: h.write(json.dumps(row)+"\n")
    print(json.dumps(row),flush=True); return row
def add(row):
    if not row["error"]: table.setdefault(row["optimizer"],{})[str(row["subjects"])]=row["seconds"]; C.write_text(json.dumps(table))
def note(text): print(text,flush=True)
begin=time.monotonic(); first=sizes[0]; TOTAL=float(os.environ.get("TOTAL",3600))
for o in every: add(fit(o,first))
for o in every: fit(o,first,("--solver-telemetry",str(H/f"telemetry-{o}.json")))   # the counts, and a second time
spent=time.monotonic()-begin; whole=spent+sum(min(LIMIT,table.get(o,{}).get(first,LIMIT)*int(n)/int(first)) for o in every for n in sizes[1:])
note(f"{spent:.0f} s so far, the whole set predicted at {whole:.0f} s, limit {TOTAL:.0f} s")
for n in sizes[1:]:
    chosen=[o for o in every if n!="3000" or whole<=TOTAL or o in ("lbfgs","rbfgs","rtr")]
    if chosen!=every: note(f"{n}: only {chosen}, the whole set would pass the limit")
    for o in chosen:
        known=table.get(o,{}); last=max(known,key=int,default=None); guess=known[last]*int(n)/int(last) if last else 0
        if guess>1.3*LIMIT: note(f"{o} {n} NOT RUN: predicted {guess:.0f} s, past the {LIMIT} s limit"); continue
        add(fit(o,n))

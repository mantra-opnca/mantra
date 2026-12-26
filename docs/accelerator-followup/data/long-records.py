"""Long dosing records (100 doses, 40 observations a subject) on the card against the processor: equal bytes, single exploratory runs (#480).
python3 long.py MANTRA SOURCE OUT [--subjects 100] [--stand-in off]     SOURCE: a checkout of g3-rerun-480 (requests, model, comparison)
SAME only where both arms ended, wrote outputs of equal bytes and the card solved items. A failure or refusal in either arm, or in both, is NOT COMPARED."""
import argparse,json,os,sys,time
from pathlib import Path
H=Path(__file__).resolve().parent; LIMIT,TOTAL=420,1800
a=argparse.ArgumentParser(); a.add_argument("mantra"); a.add_argument("source"); a.add_argument("out"); a.add_argument("--subjects",type=int,default=100); a.add_argument("--stand-in",choices=("off",)); a=a.parse_args()
sys.path.insert(0,str(Path(a.source)/"validation/accelerator_g3")); import crossover as x
work=Path(a.out); work.mkdir(parents=True,exist_ok=True); model=str(Path(a.source).resolve()/"examples/models/friberg-myelosuppression/model.json"); events=str(H/f"events-{a.subjects}.json")
louis=work/"louis.json"; louis.write_text(json.dumps({"seed":1,"chains":4,"burn_in_sweeps":2,"draws":4}))
jobs={"saem":x.command("saem",model,events,2,work),"metropolis-gibbs":x.command("metropolis-gibbs",model,events,4,work),"variational":x.command("variational",model,events,4,work),
 "louis":["information",model,events,"--kind","complete_data_louis","--louis-request",str(louis),*x.solver("value-only","first-order","second-order","higher-order")]}
begin=time.monotonic(); rows=work/"rows.jsonl"; bad=0
for name,command in jobs.items():
    if time.monotonic()-begin>TOTAL: print(f"{name}: NOT REACHED, past {TOTAL} s in all",flush=True); bad+=1; continue
    runs,outputs={},{}
    for arm in ("off","cuda"):
        out=work/f"{name}-{arm}.json"; out.unlink(missing_ok=True); limit=max(30,min(LIMIT,TOTAL-(time.monotonic()-begin)))
        runs[arm]=x.run(a.mantra,command,a.stand_in or arm,out,limit)
        if "failure" not in runs[arm] and out.exists(): outputs[arm]=json.dumps(x.without_run_fields(json.loads(out.read_text())))
    why=[f"{arm}: {runs[arm].get('failure','no output')[-300:]}" for arm in runs if arm not in outputs]
    if not why and not runs["cuda"].get("solved"): why=["the card solved nothing"]
    verdict="NOT COMPARED" if why else "SAME" if outputs["off"]==outputs["cuda"] else "DIFFERENT"; bad+=verdict!="SAME"
    row=dict(job=name,records="100 doses, 40 observations a subject",subjects=a.subjects,verdict=verdict,why=why,stand_in=a.stand_in,note="single exploratory run an arm",**runs)
    with rows.open("a") as f: f.write(json.dumps(row)+"\n")
    c=runs["cuda"]; print(f"{verdict} {name} {a.subjects} subjects: processor {runs['off']['seconds']:.1f} s, card {c['seconds']:.1f} s (start {c.get('start_seconds')} s), solved {c.get('solved')} of {c.get('items')} {c.get('engine','')} {' | '.join(why)}",flush=True)
sys.exit(bad>0)

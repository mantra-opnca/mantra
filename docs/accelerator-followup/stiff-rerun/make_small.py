"""Two small stiff PK/PD systems for the probe: full TMDD with a peripheral compartment (the example
package's equations and values) and a two-target binder with a ternary complex."""
import json,os,sys
c=lambda v:{"op":"constant","value":v}
f=lambda i:{"op":"fixed","id":i}
s=lambda i:{"op":"state","id":i}
mul=lambda *a:{"op":"multiply","args":list(a)}
neg=lambda a:{"op":"negate","arg":a}
def package(name,values,start,reactions,sources,out):
    # reactions: (rate constant, reactant states, {state: change})
    states=list(start)
    par=[{"id":k,"domain":"real","role":"structural","unit":{"symbol":"1"},"value":v} for k,v in values.items()]
    par+=[{"id":"init"+k,"domain":"real","role":"structural","unit":{"symbol":"1"},"value":v} for k,v in start.items() if v]
    par.append({"id":"SD","domain":"nonnegative","role":"residual","unit":{"symbol":"1"},"value":1.0})
    d={x:[] for x in states}
    for x,k in sources: d[x].append(f(k))
    for k,of,change in reactions:
        rate=mul(f(k),*[s(x) for x in of])
        for x,by in change.items(): d[x].append(rate if by==1 else neg(rate))
    init={x:{"source":"individual","id":"start"+x} for x,v in start.items() if v}
    ind=[{"id":"start"+x,"unit":{"symbol":"1"},"expression":f("init"+x)} for x,v in start.items() if v]
    return {"schema_version":"mantra.model-package/v1alpha5","capability_requirements":["pk.generic_ode"],"data_bindings":[],"extensions":{},
     "scientific_model":{"id":name,"parameters":par,"random_effects":[],"individual_parameters":ind,
      "components":[{"id":"system","kind":"generic_ode","compartments":states,"derivatives":[{"op":"add","args":d[x]} if len(d[x])>1 else d[x][0] for x in states],
        "dosing":{"mode":"direct","dose_compartment":states[0]},"initial_state":init}],
      "interface":{"outputs":[{"id":"OUT","expression":s(out)}]},
      "endpoints":[{"id":"OUT","component":"system","prediction":{"output":{"id":"OUT"}},"likelihood":{"kind":"additive_normal","sigma_add":"SD"}}]}}
def events(times):
    return {"schema_version":"mantra.events/v1alpha5","units":{"time":"d","amount":"nmol","concentration":"nmol/L"},
     "records":[{"subject":"s","time":t,"order":None,"source_row":i,"kind":"observation","value":1.0} for i,t in enumerate(times)]}
times=[0.04,0.25,0.5,1,2,3,4,5,7,9,11,14,17,21,24,28,32,35,38,42]
# Concentrations, nmol/L; the volume divides nothing.
tmdd=package("tmdd-4",{"KEL":.1,"K12":.2,"K21":.15,"KON":80.,"KOFF":8.,"KINT":.5,"KDEG":1.5,"KSYN":1.5},
 {"A":10.,"AP":0,"R":1.,"RC":0},
 [("KEL",["A"],{"A":-1}),("K12",["A"],{"A":-1,"AP":1}),("K21",["AP"],{"AP":-1,"A":1}),
  ("KON",["A","R"],{"A":-1,"R":-1,"RC":1}),("KOFF",["RC"],{"RC":-1,"A":1,"R":1}),("KINT",["RC"],{"RC":-1}),("KDEG",["R"],{"R":-1})],
 [("R","KSYN")],"A")
two=package("bispecific-9",{"KA":.4,"KEL":.12,"K12":.3,"K21":.25,"KON1":90.,"KOFF1":20.,"KON2":60.,"KOFF2":6.,"KON1T":300.,"KOFF1T":20.,"KON2T":200.,"KOFF2T":6.,
   "KINT1":.6,"KINT2":.3,"KINTT":1.2,"KSYN1":2.,"KDEG1":2.,"KSYN2":.8,"KDEG2":.4,"KIN":5.,"KOUT":5.},
 {"SC":40.,"D":0,"P":0,"R1":1.,"R2":2.,"C1":0,"C2":0,"T":0,"E":0},
 [("KA",["SC"],{"SC":-1,"D":1}),("KEL",["D"],{"D":-1}),("K12",["D"],{"D":-1,"P":1}),("K21",["P"],{"P":-1,"D":1}),
  ("KON1",["D","R1"],{"D":-1,"R1":-1,"C1":1}),("KOFF1",["C1"],{"C1":-1,"D":1,"R1":1}),
  ("KON2",["D","R2"],{"D":-1,"R2":-1,"C2":1}),("KOFF2",["C2"],{"C2":-1,"D":1,"R2":1}),
  ("KON2T",["C1","R2"],{"C1":-1,"R2":-1,"T":1}),("KOFF2T",["T"],{"T":-1,"C1":1,"R2":1}),
  ("KON1T",["C2","R1"],{"C2":-1,"R1":-1,"T":1}),("KOFF1T",["T"],{"T":-1,"C2":1,"R1":1}),
  ("KINT1",["C1"],{"C1":-1}),("KINT2",["C2"],{"C2":-1}),("KINTT",["T"],{"T":-1}),("KDEG1",["R1"],{"R1":-1}),("KDEG2",["R2"],{"R2":-1}),
  ("KIN",["T"],{"E":1}),("KOUT",["E"],{"E":-1})],
 [("R1","KSYN1"),("R2","KSYN2")],"E")
for name,m in (("tmdd-4",tmdd),("bispecific-9",two)):
    os.makedirs(f"{sys.argv[1]}/{name}",exist_ok=True)
    json.dump(m,open(f"{sys.argv[1]}/{name}/model.json","w"),indent=1); json.dump(events(times),open(f"{sys.argv[1]}/{name}/events.json","w"),indent=1)
import numpy as np
from scipy.integrate import solve_ivp
for m in (tmdd,two):
    sm=m["scientific_model"];v={p["id"]:p["value"] for p in sm["parameters"]};co=sm["components"][0];st=co["compartments"]
    def e(o,y):
        k=o["op"]
        if k=="fixed":return v[o["id"]]
        if k=="state":return y[st.index(o["id"])]
        if k=="negate":return -e(o["arg"],y)
        a=[e(x,y) for x in o["args"]]
        return sum(a) if k=="add" else np.prod(a)
    rhs=lambda t,y:[e(d,y) for d in co["derivatives"]]
    y0=[v.get("init"+x,0) for x in st]
    r=solve_ivp(rhs,(0,42),y0,method="BDF",rtol=1e-8,atol=1e-10,t_eval=times); x=solve_ivp(rhs,(0,42),y0,method="RK45",rtol=1e-6,atol=1e-9)
    J=lambda y:np.array([(np.array(rhs(0,y+1e-6*np.eye(len(y))[i]))-rhs(0,y))/1e-6 for i in range(len(y))]).T
    print(sm["id"],len(st),"bdf steps",r.njev,r.nfev,"rk45 evals",x.nfev,"end",np.round(r.y[:,-1],4),"eig",np.round(sorted(np.linalg.eigvals(J(r.y[:,4])).real)[:3],1))

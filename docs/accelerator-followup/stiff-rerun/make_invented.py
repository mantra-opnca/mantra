"""Three made-up stiff systems of the sizes measured before: invented topology, invented numbers.
exchange-15: linear exchange over 22 two-way edges, 15 losses, one inflow; rates over six decades.
cascade-25: a signalling cascade with saturation, feedback and two squared rates.
binding-22: binding, turnover and phosphorylation with six squared rates."""
import json, math, random, sys
from pathlib import Path
F=lambda i:{"op":"fixed","id":i}
S=lambda i:{"op":"state","id":i}
C=lambda v:{"op":"constant","value":float(v)}
mul=lambda *a:{"op":"multiply","args":list(a)}
add=lambda *a:{"op":"add","args":list(a)}
sub=lambda a,b:{"op":"subtract","left":a,"right":b}
div=lambda a,b:{"op":"divide","numerator":a,"denominator":b}
sq=lambda a:{"op":"pow","base":a,"exponent":C(2)}  # its base: nought at the start, positive after
neg=lambda a:{"op":"negate","arg":a}
class Net:
    def __init__(s,n,seed): s.n=n; s.r=random.Random(seed); s.p={}; s.rx=[]
    def par(s,name,v): s.p[name]=v; return F(name)
    def rate(s,name,lo,hi): return s.par(name,float(f"{10**s.r.uniform(lo,hi):.6g}"))
    def react(s,rate,change): s.rx.append((rate,change))
    def write(s,root,name,start,end,observed):
        x=[f"X{i:02d}" for i in range(s.n)]
        ders=[]
        for i in range(s.n):
            t=[]
            for rate,change in s.rx:
                c=change.get(i)
                if c: r=rate if abs(c)==1 else mul(C(abs(c)),rate); t.append(r if c>0 else neg(r))
            ders.append(add(*t) if len(t)>1 else t[0])
        for i,v in enumerate(start): s.par(f"init{i:02d}",v)
        params=[{"id":k,"domain":"positive" if k=="scale" else "real","role":"structural","unit":{"symbol":"1"},"value":v} for k,v in s.p.items()]
        params.append({"id":"SD","domain":"positive","role":"residual","unit":{"symbol":"1"},"value":1.0})
        m={"schema_version":"mantra.model-package/v1alpha5","capability_requirements":["pk.generic_ode"],"data_bindings":[],"extensions":{},
         "scientific_model":{"id":name,"parameters":params,"random_effects":[],
          "individual_parameters":[{"id":f"start{i:02d}","unit":{"symbol":"1"},"expression":F(f"init{i:02d}")} for i in range(s.n)],
          "components":[{"id":"system","kind":"generic_ode","compartments":x,"derivatives":ders,
            "dosing":{"mode":"direct","dose_compartment":x[0]},
            "initial_state":{x[i]:{"source":"individual","id":f"start{i:02d}"} for i in range(s.n)}}],
          "interface":{"outputs":[{"id":"OUT","expression":S(x[observed])}]},
          "endpoints":[{"id":"OUT","component":"system","prediction":{"output":{"id":"OUT"}},"likelihood":{"kind":"additive_normal","sigma_add":"SD"}}]}}
        e={"schema_version":"mantra.events/v1alpha5","units":{"time":"min","amount":"mg","concentration":"mg/L"},
           "records":[{"subject":"s","time":end*(k+1)/20,"order":None,"source_row":k,"kind":"observation","value":1.0} for k in range(20)]}
        d=Path(root)/name; d.mkdir(parents=True,exist_ok=True)
        (d/"model.json").write_text(json.dumps(m)); (d/"events.json").write_text(json.dumps(e))
        print(name,"states",s.n,"reactions",len(s.rx),"parameters",len(params))
X=lambda i:S(f"X{i:02d}")
def exchange(root):
    n=Net(15,1501); edges=[(i,(i+1)%15) for i in range(15)]+[(0,5),(2,8),(3,11),(4,12),(6,13),(7,14),(1,9)]
    for k,(a,b) in enumerate(edges):
        n.react(mul(n.rate(f"f{k:02d}",-1.5,3),X(a)),{a:-1,b:1}); n.react(mul(n.rate(f"b{k:02d}",-2,2),X(b)),{a:1,b:-1})
    for i in range(15): n.react(mul(n.rate(f"d{i:02d}",-2,-1),X(i)),{i:-1})
    n.react(mul(n.par("inflow",0.03),n.par("scale",1.0)),{0:1})
    n.write(root,"exchange-15",[round(n.r.uniform(.005,.2),4) for _ in range(15)],25.0,14)
def cascade(root):
    n=Net(25,2502)
    sat=lambda k,s,a:div(mul(k,s),add(a,s))
    # Six stages of three forms, each driven by the stage before; then seven slow products with feedback.
    drive=n.par("stimulus",5.0)
    for g in range(6):
        a,b,c=3*g,3*g+1,3*g+2; up=drive if g==0 else X(3*g-1)
        inhib=div(up,add(C(1),mul(n.rate(f"fb{g}",-1,0.5),X(18+g))))
        n.react(mul(n.rate(f"on{g}",0,1.5),X(a),inhib),{a:-1,b:1})
        n.react(sat(n.rate(f"vb{g}",0,2),X(b),n.rate(f"kb{g}",-1.5,0)),{b:-1,c:1})
        n.react(sat(n.rate(f"vc{g}",-0.5,1),X(c),n.rate(f"kc{g}",-1.5,0)),{c:-1,a:1})
    for g in range(6):
        i=18+g
        src=sq(X(3*g+2)) if g==0 else X(3*g+2)
        n.react(sat(n.rate(f"s{g}",-2,-0.5),src,n.rate(f"ks{g}",-1,0)),{i:1})
        n.react(mul(n.rate(f"d{g}",-2,-1),X(i)),{i:-1})
        if g: n.react(mul(n.rate(f"t{g}",-2,0),X(i-1)),{i-1:-1,i:1})
    n.react(mul(n.par("gain",0.2),sq(add(C(0.01),X(17)))),{24:1})
    n.react(mul(n.par("clear",0.05),X(24)),{24:-1})
    st=[1.0 if i%3==0 and i<18 else 0.0 for i in range(25)]
    n.write(root,"cascade-25",st,180.0,24)
def switched(root):
    n=Net(22,2203)
    # Ligands 0-2, receptors 3-6, complexes 7-14, internal 15-18, signals 19-21.
    pairs=[(0,3,7),(0,4,8),(1,3,9),(1,5,10),(2,4,11),(2,5,12),(0,6,13),(1,6,14)]
    for k,(l,r,c) in enumerate(pairs):
        n.react(mul(n.rate(f"on{k}",-1,1),X(l),X(r)),{l:-1,r:-1,c:1})
        n.react(mul(n.rate(f"off{k}",-2,1),X(c)),{l:1,r:1,c:-1})
        n.react(mul(n.rate(f"int{k}",-3,-1),X(c)),{c:-1,15+k%4:1})
    for i in range(3,7):
        n.react(n.rate(f"syn{i}",-3,-2),{i:1}); n.react(mul(n.rate(f"deg{i}",-3,-2),X(i)),{i:-1})
        n.react(mul(n.rate(f"rec{i}",-3,-1.5),X(i+12)),{i+12:-1,i:1}); n.react(mul(n.rate(f"lys{i}",-3,-2),X(i+12)),{i+12:-1})
    for i in range(3): n.react(mul(n.rate(f"cl{i}",-4,-3),X(i)),{i:-1})
    for j in range(3):
        i=19+j; drive=add(X(7+j),X(10+j)) if j<2 else X(19)
        n.react(mul(n.rate(f"act{j}",-1,1),sq(drive if j==2 else add(C(0.01),drive))),{i:1})
        n.react(mul(n.rate(f"dea{j}",-1,1),X(i)),{i:-1})
        n.react(div(mul(n.rate(f"v{j}",-2,-1),X(i)),add(n.rate(f"km{j}",-2,0),X(i))),{i:-1})
    # Two of the complexes pair up: a squared rate each way of use.
    for k,(c,i) in enumerate([(7,15),(10,16),(13,17)]):
        n.react(mul(n.rate(f"dim{k}",-2,0),sq(add(C(0.01),X(c)))),{c:-2,i:1})
    n.write(root,"binding-22",[3.0,1.0,0.5]+[1.0]*4+[0.0]*15,1440.0,21)
root=sys.argv[1]; exchange(root); cascade(root); switched(root)

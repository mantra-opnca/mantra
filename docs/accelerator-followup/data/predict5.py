"""Whole friberg Laplace fits on a card against the contracted adjoint on its own machine's processor. python3 predict5.py PC.json POD.json
M measured, C counted, I inferred, A assumed; every range is (best, worst)."""
import json,sys
P={"lbfgs":(96,80,491.8,348.9),"bfgs":(84,79,443.3,308.4),"rbfgs":(21,20,167.4,148.4),"rtr":(14,14,162.1,86.8),"conventional":(9,8,134.7,75.2)}
# C at 300 subjects: evaluations, gradients, value and second-order solves a subject (every one of the fit)
SLOWEST=(1,1.5)          # A: rounds a search over the mean a subject; 1 is the lower bound
METRIC={"lbfgs":0,"bfgs":0,"rbfgs":.13,"rtr":.02,"conventional":.02}   # M (Mac profile): stays on the processor
L=(12,17)                # launches a pass: 11 are the mean subject's (C); 17 is what SAEM's and the encoder's passes took (340/20, 3482/2/100; I)
# milliseconds a launch. value: M both. gradient at 1 number: M both (at about 1,170 lanes). a further number a state: M from 21 and 73 numbers
VALUE={"4070":(1.95,2.3),"A100":(1.34,1.34)}; SWEEP={"4070":2.51,"A100":1.63}
NUMBER={"4070":(2.01,2.26),"A100":(1.91,2.15)}   # A100 at 21 numbers M (44.4 ms at 1,570 lanes), best scaled by the 4070's 73-number row (I)
def grow(card,i,lanes,wide):                      # how a launch grows with lanes
    if card=="A100": return max(1,1+(lanes-1570)*.37/4734) if wide else max(1,lanes/12000) if i else 1   # wide M at 1,570 and 6,304 lanes; values M flat to 3,000
    return max(1,lanes/(1570 if i else 3600))     # M flat to 1,570; the rest A
def launch(card,i,numbers,lanes): return (VALUE[card][i]+(numbers-1)*NUMBER[card][i])*grow(card,i,lanes,numbers>1)/1000
def sweep(card,i,numbers,lanes): return SWEEP[card]*(1,1)[i]*(1+(numbers-1)*(1/3,1)[i])*grow(card,i,lanes,numbers>1)/1000   # 4 numbers cost 2 to 4 times 1: A
T={"4070":json.load(open(sys.argv[1])),"A100":json.load(open(sys.argv[2]))}
def curve(points,n):      # M points joined by straight lines, in step with subjects outside them
    k=sorted((int(a),b) for a,b in points.items())
    if n<=k[0][0]: return k[0][1]*n/k[0][0]
    for (a,x),(b,y) in zip(k,k[1:]):
        if n<=b: return x+(y-x)*(n-a)/(b-a)
    return k[-1][1]*n/k[-1][0]
def cpu(o,n,card):        # beyond a machine's largest size: the PC's measured growth
    k=T[card][o]; top=max(map(int,k))
    return curve(k,n) if n<=top else k[str(top)]*curve(T["4070"][o],n)/curve(T["4070"][o],top)
STEPS={}                  # C: gradients at 300, 1,000 and 3,000 subjects, equal on both machines where both ran
for l in open("rows-pc.jsonl"):
    r=json.loads(l)
    if not r["error"]: STEPS.setdefault(r["optimizer"],{})[r["subjects"]]=(r["evaluations"]["gradient"],r["evaluations"]["objective"])
def steps(o,n,j):         # the count at the nearest size that ran, over the count at 300
    k=STEPS[o]; near=min(k,key=lambda m:abs(m-n)); return k[near][j]/k[300][j]
def device(o,n,card,i):
    e,g,v,s=P[o]; g*=steps(o,n,0); v*=steps(o,n,1); s*=steps(o,n,1)
    search=L[i]*SLOWEST[i]*(v*launch(card,i,1,n)+s*launch(card,i,6,n))
    der=g*L[i]*((0 if i==0 else launch(card,i,6,n))+sweep(card,i,4,n))
    if o in("rtr","conventional"): der+=g*L[i]*(launch(card,i,54,2*n)+(18,36)[i]/(2,4)[i]*sweep(card,i,4,2*n))
    host=n*((v+s)*(4,10)[i]+g*(20,40)[i])*1e-6+METRIC[o]*cpu(o,n,card)
    return search+der+host,search,der,host
def size(o,card,i,gain): return next((n for n in range(50,60001,50) if cpu(o,n,card)>=gain*device(o,n,card,i)[0]),None)
if __name__=="__main__":
    for o in P:
        for n in (300,1000,3000,10000):
            s=f"{o:12} {n:5}"
            for card in T:
                a,b=device(o,n,card,0),device(o,n,card,1); c=cpu(o,n,card); s+=f" | {card} CPU {c:5.0f}{' ' if str(n) in T[card][o] else '*'} card {a[0]:4.0f}-{b[0]:4.0f} {c/b[0]:.2f}-{c/a[0]:.2f}x (search {a[1]:.0f}-{b[1]:.0f} der {a[2]:.0f}-{b[2]:.0f} host {a[3]:.0f}-{b[3]:.0f})"
            print(s)
        print("   "+" | ".join(f"{card}: wins from {size(o,card,0,1)} to {size(o,card,1,1)}, 2x from {size(o,card,0,2)} to {size(o,card,1,2)}" for card in T))

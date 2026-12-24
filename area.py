"""Independent zero-delay checks. H. Hamam. Python 3 + NumPy only."""
import csv
from pathlib import Path
import numpy as np

def primitive(q):
    return np.arcsin(np.sqrt(q))+np.sqrt(q*(1-q))

def sample(p,rate,n,rng):
    # q = mass opposite R. Integrate each deterministic arc analytically.
    # Draw actual switches from the integrated hazard rate*q*(1-exp(-t)).
    q=np.where(rng.random(n)<p,1-p,p)
    active=np.arange(n)
    out=np.zeros(n)
    while active.size:
        out[active]+=primitive(q)
        if rate==0: break
        remaining=q-rng.exponential(size=q.size)/rate
        mask=remaining>0
        active=active[mask]
        out[active]-=primitive(remaining[mask])
        q=1-remaining[mask]
    return out

def area(p,rate):
    return (1-rate)*np.sqrt(p*(1-p))+(rate+1)*(np.pi/4+(p-.5)*np.arcsin(1-2*p))

def fixed(r,t):
    p=(1-np.sqrt(1-r*r))/2
    a=np.exp(-t)
    return np.sqrt(a)*(np.sqrt(p*(1-a+a*p))+np.sqrt((1-p)*(1-a*p)))

def study(n=200000):
    rng=np.random.default_rng(24122026)
    path=Path('results');path.mkdir(exist_ok=True)
    rows=[]
    r=.36
    x=(1-np.sqrt(1-r*r))/2
    c=np.pi/4-.5; factor=(np.sqrt(1-r*r)*np.arccos(r)/2-(1-r)*np.pi/4)/(1+r)
    for rate in (0,.25,1,1.5,4,8,16):
        a=sample(.5,rate,n,rng)
        b=sample(x,rate,n,rng)
        ratio=(r-b.mean()/a.mean())/(1+r)
        se=np.hypot(b.std(ddof=1),a.std(ddof=1)*b.mean()/a.mean())/(np.sqrt(n)*(1+r)*a.mean())
        exact=factor*(rate+1)/(1+c*(rate+1))
        assert abs(exact-(r-area(x,rate)/area(.5,rate))/(1+r))<1e-13
        assert abs(ratio-exact)<5*se
        for p,v in ((.5,a),(x,b)):
            assert abs(v.mean()-area(p,rate))<5*v.std(ddof=1)/np.sqrt(n)+1e-12
        rows.append([rate,n,r,exact,ratio,se,(ratio-exact)/se,ratio/(factor-c*ratio)-1])
        print(rate,*(round(z,6) for z in rows[-1][3:]))
    with (path/'area.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow('rate n_per_population radius theory estimate se z inferred_rate'.split());w.writerows(rows)
    with (path/'short_time.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow('radius tau scaled_witness limit'.split())
        for r in (.2,.36,.6,.8):
            for t in (1e-2,1e-3,1e-4,1e-5):
                val=r*(fixed(1,t)-fixed(r,t))/(1+r)/t**2
                w.writerow([r,t,val,(1-r)/(2*r)])
            assert abs(val-(1-r)/(2*r))<.002
if __name__=='__main__': study()

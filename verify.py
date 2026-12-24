"""Cross-check archived peak rows without path simulation. H. Hamam."""
from model import *
from pathlib import Path
import csv

def verify():
    data=np.loadtxt('results/peaks.csv',delimiter=',',skiprows=1)
    rows=[]
    for rate,target,t,s,r,m in data:
        if np.isfinite(rate):
            th,G=coherence(rate,np.array([0.,t]),1200)
            d=diameter(th,G[-1])[0]
        else:
            th=np.linspace(0,np.pi,1201)
            arr=wf_series(np.sin(th/2)**2,s)
            d=diameter(th,arr)[0]
            err=max(abs(arr-Diffusion(1.).G(s)))
            print('Wright-Fisher max profile error',err)
            assert err<1e-5
        rows.append([rate,target,d,abs(target-d)])
        print(rows[-1],flush=True)
    with open('results/replay.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow('rate archived_peak replay_at_peak_time abs_diff'.split());w.writerows(rows)
    assert max(x[-1] for x in rows)<1e-5
if __name__=='__main__':verify()

"""Independent forward-clock validation at lambda=1 and p=1/2. H. Hamam."""
import os, math, random, collections, statistics, csv
def switches(delay, rng):
    # Sparse history at actual changes. If unchanged for delay + 30,
    # probability of any later change <= exp(-30) by integrated hazard.
    t=0.; r=rng.randrange(2)
    history=collections.deque([(0.,0.5,r)])
    count=0
    while True:
        t+=rng.expovariate(1.)
        u,p,r=history[-1]
        if t-u>=delay+30: return count
        s=max(0.,t-delay)
        while len(history)>1 and history[1][0]<=s: history.popleft()
        v,q,k=history[0]
        new=int(rng.random()<k+(q-k)*math.exp(v-s))
        if new!=r:
            count+=1
            history.append((t,r+(p-r)*math.exp(u-t),new))
def validate():
    os.makedirs('results',exist_ok=True); rng=random.Random(3127)
    with open('results/validation.csv','w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['delay','n','mean','se','theory'])
        for delay in (0,.5,2):
            n=30000
            values=[switches(delay,rng) for _ in range(n)]
            mu=statistics.mean(values); se=statistics.stdev(values)/math.sqrt(n)
            exact=((2+delay)**2-1)/4
            print(delay,n,mu,se,exact)
            writer.writerow([delay,n,mu,se,exact])
            assert abs(mu-exact)<5*se
if __name__=='__main__': validate()

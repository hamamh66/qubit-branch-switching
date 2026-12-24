"""Integrated coherence ratio against radius, with and without delay. H. Hamam.
Event-driven; every arc is integrated in closed form. Writes results/delay_profile.csv."""
import csv, os
import numpy as np
from numba import njit, prange

@njit
def F(q): return np.arcsin(np.sqrt(q)) + np.sqrt(q*(1 - q))
@njit
def path(p, lam, delay):
    size = 1 << 14
    buf = np.zeros((size, 3)); R = 1. if np.random.random() < p else 0.
    buf[0] = np.array((0., p, R)); n = 1; tail = 0; t = 0.; P = p; area = 0.; low = 0.
    while True:
        dt = np.random.exponential(1/lam); q = 1 - P if R == 1 else P; q2 = q*np.exp(-dt)
        area += F(q) - F(q2); P = 1 - q2 if R == 1 else q2; t += dt
        if q2 < 1e-12:                       # stay localized for a full memory time, then stop
            if t - low > delay + 40/lam or delay == 0: return area
        else: low = t
        s = t - delay; prob = P
        if delay > 0:
            if s <= 0: prob = p
            else:
                while tail + 1 < n and buf[(tail + 1) % size, 0] <= s: tail += 1
                h = buf[tail % size]; prob = h[2] + (h[1] - h[2])*np.exp(h[0] - s)
        R = 1. if np.random.random() < prob else 0.
        buf[n % size, 0] = t; buf[n % size, 1] = P; buf[n % size, 2] = R; n += 1
@njit(parallel=True)
def mean_area(p, lam, delay, n, seed):
    B = 200; a = np.zeros(B); s = np.zeros(B)
    for b in prange(B):
        np.random.seed(seed + b)
        for _ in range(n//B):
            x = path(p, lam, delay); a[b] += x; s[b] += x*x
    k = (n//B)*B; m = a.sum()/k
    return m, np.sqrt((s.sum()/k - m*m)/k)

C = np.pi/4 - .5
def K(r): return (2*np.sqrt(1 - r*r)*np.arccos(r) - np.pi*(1 - r))/(4*(1 + r))
def theory(r, lam): return (1 + lam)*K(r)/(1 + C*(1 + lam))
def study(n=1000000, radii=(.1, .2, .36, .5, .65, .8), cases=((1, 0), (4, 0), (16, 0), (4, .5), (4, 2), (4, 6))):
    os.makedirs('results', exist_ok=True); rows = []; seed = 500000
    for lam, d in cases:
        seed += 1000; A, ea = mean_area(.5, float(lam), float(d), n, seed)
        for r in radii:
            seed += 1000; T, et = mean_area((1 - np.sqrt(1 - r*r))/2, float(lam), float(d), n, seed)
            q = (r - T/A)/(1 + r); se = np.hypot(et, ea*T/A)/(A*(1 + r))
            rows.append([lam, d, r, q, se, theory(r, lam) if d == 0 else '', A])
        print(lam, d, 'A', round(A, 4), 'Q', [round(x[3], 5) for x in rows[-len(radii):]], 'Q/K', [round(x[3]/K(x[2]), 3) for x in rows[-len(radii):]], 'se/K', round(rows[-4][4]/K(.36), 3), flush=True)
    with open('results/delay_profile.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow('rate delay radius ratio se theory reference_area'.split()); w.writerows(rows)
if __name__ == '__main__': study()

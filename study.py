"""Produce every numerical table of the paper. H. Hamam."""
import csv, os
import numpy as np
from model import *

OUT = 'results'
def save(name, head, rows):
    os.makedirs(OUT, exist_ok=True)
    with open(f'{OUT}/{name}.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(head); w.writerows(rows)

def fixed_pair():
    from scipy.optimize import minimize
    z = minimize(lambda v: -gap_fixed(v[0], v[1]), (.375, .316), method='Nelder-Mead',
                 options=dict(xatol=1e-10, fatol=1e-16)).x
    r, a = z; row = [r, a, (1 - np.sqrt(1 - r*r))/2, -np.log(a), gap_fixed(r, a)]
    save('fixed_optimum', 'r a x tau D'.split(), [row]); print('fixed branch', row, flush=True)
    return r, -np.log(a)

def peaks():
    rows = []
    for lam in [0, .125, .25, .5, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128]:
        guess = 1.17 + .85*np.log1p(lam) + .165*lam
        t = np.linspace(0, 1.6*guess, 121); th, G = coherence(lam, t)
        D, tau, r, M, _ = peak(t, th, G); rows.append([lam, D, tau, lam*tau/(1 + lam)**2, r, M])
        print('peak', ' '.join(f'{v:.5f}' for v in rows[-1]), flush=True)
    d = Diffusion(1.); s = np.linspace(0, .5, 251); G = np.array([d.G(v) for v in s])
    D, sm, r, M, _ = peak(s, d.th, G); rows.append(['inf', D, 'inf', sm, r, M]); print('limit', rows[-1])
    save('peaks', 'rate D_max tau_max s_max r_opt balanced_coherence'.split(), rows)

def diameter_map():
    lam = np.r_[0, np.geomspace(.125, 64, 28)]; t = np.linspace(0, 30, 151); rows = []
    for l in lam:
        th, G = coherence(l, t)
        rows += [[l, ti, diameter(th, g)[0], g[len(th)//2]] for ti, g in zip(t, G)]
    save('diameter_map', 'rate tau D balanced_coherence'.split(), rows); print('map done', flush=True)

def late_time():
    N = 600; rows = []
    for lam in np.r_[0, np.arange(.125, 4.01, .125)]:
        h = 2.**-6; th, p, q, T = step_matrix(N, lambda x: lam + 0*x, h)
        A = T.toarray(); A[:, 0] = 0.; A[:, -1] = 0.   # observables vanish at the two absorbing states
        b = np.sin(th)/2; b[0] = b[-1] = 0; tau = h; logs = 0.; old = None
        for k in range(20):
            y = A @ np.r_[b, b]; G = 2*(q*y[:N+1] + p*y[N+1:]); M = G[N//2]
            cur = np.log(M) + logs
            if k >= 11:
                rows.append([lam, tau, diameter(th, G)[0]/M, -(cur - old)/(tau/2)])
            old = cur; A = A @ A; c = np.abs(A).max(); A /= c; logs = 2*logs + np.log(c); tau *= 2
        print('late', lam, rows[-1][1:], min(.5, slow_rate(lam)) if lam else .5, flush=True)
    save('late_time', 'rate tau ratio local_exponent'.split(), rows)

def collapse():
    d = Diffusion(1.); th = d.th; s = np.linspace(.02, 1., 25); rows = []; r = .3584
    x = (1 - np.sqrt(1 - r*r))/2; seed = 1000
    for lam, delay in [(4, 0), (16, 0), (64, 0), (4, 1), (16, 1), (64, 1), (16, 3), (32, 3)]:
        t = s*(1 + lam*(1 + delay))**2/lam; seed += 1000
        a, ea = sample_coherence(.5, float(lam), float(delay), t, 100000, seed)
        c, ec = sample_coherence(x, float(lam), float(delay), t, 100000, seed + 500)
        for i in range(len(s)):
            rows.append([lam, delay, s[i], a[i], ea[i], (r*a[i] - c[i])/(1 + r),
                         np.hypot(r*ea[i], ec[i])/(1 + r)])
        print('collapse', lam, delay, max(v[5] for v in rows[-25:]), flush=True)
    save('collapse', 'rate delay s balanced_coherence se separation se_separation'.split(), rows)

def table():
    r, tau = fixed_pair(); x = (1 - np.sqrt(1 - r*r))/2; t = np.array([0, tau]); rows = []; seed = 77000
    for delay in (0., .5, 2.):
        for lam in (.25, 1., 4., 16.):
            seed += 1000
            a, ea = sample_coherence(.5, lam, delay, t[1:], 400000, seed)
            c, ec = sample_coherence(x, lam, delay, t[1:], 400000, seed + 500)
            ex = full = ''
            if delay == 0:
                th, G = coherence(lam, t, 2400); g = np.interp(2*np.arcsin(np.sqrt(x)), th, G[1])
                ex = (r*G[1][1200] - g)/(1 + r); full = diameter(th, G[1])[0]
            rows.append([delay, lam, (r*a[0] - c[0])/(1 + r), np.hypot(r*ea[0], ec[0])/(1 + r), ex, full])
            print('table', rows[-1], flush=True)
    save('fixed_time', 'delay rate separation se deterministic optimized_diameter'.split(), rows)

def linearity():
    rows = []
    for nu in np.arange(1, 3.01, .125):
        d = Diffusion(nu); s = np.r_[0, np.geomspace(.02, 400, 240)]
        v = [diameter(d.th, d.G(z))[0] for z in s]; i = int(np.argmax(v)); rows.append([nu, v[i], s[i], d.G(s[i])[len(d.th)//2]])
    save('noise_exponent', 'nu D_max s_max balanced_coherence'.split(), rows); print(np.array(rows))

def state_clock():
    rows = []
    for L in (.5, 1, 2, 4, 8, 16, 32, 64):
        up, down = martingale_rates(lambda p, q: p*q/L, lambda p, q: (q - p)/L)
        t = np.r_[0, np.geomspace(.02, 60*L, 240)]; v = []
        for n in (1600, 3200):
            r, M = multiplier(up, down, t, n=n); d = [diameter_from_multiplier(r, m)[0] for m in M]; v.append(max(d))
        rows.append([L, v[1], v[0], t[int(np.argmax(d))]]); print('state clock', rows[-1], flush=True)
    save('state_clock', 'Lambda D_max D_max_coarse tau_max'.split(), rows)

if __name__ == '__main__':
    table(); peaks(); late_time(); collapse(); linearity(); state_clock(); diameter_map()

"""Preparation dependence in two-state collapse: solvers. H. Hamam."""
import numpy as np
from scipy import sparse
from scipy.linalg import eigh_tridiagonal
from scipy.special import eval_gegenbauer
try:
    from numba import njit, prange
except ImportError:
    # Deterministic solvers do not need JIT compilation.
    prange=range
    def njit(f=None,**opts):
        return f if f is not None else lambda g:g

# ---------- fixed branch (closed form) ----------
def m_fixed(r, a):
    x = (1 - np.sqrt(np.maximum(0., 1 - r*r)))/2
    return np.sqrt(a)*(np.sqrt(x*(1 - a + a*x)) + np.sqrt((1 - x)*(1 - a*x)))
def gap_fixed(r, a):
    return r/(1 + r)*(m_fixed(1., a) - m_fixed(r, a))

# ---------- refreshed branch, zero delay: backward equation ----------
def slow_rate(lam):
    return 4/((3 + lam) + np.sqrt((3 + lam)**2 - 8))
def moment(t, lam):
    u = slow_rate(lam); v = 2/u
    return (v*np.exp(-u*t) - u*np.exp(-v*t))/(v - u)
def step_matrix(N, rate, h):
    """One Strang step for (E[b|R=0], E[b|R=1]) on p=sin^2(theta/2)."""
    th = np.pi*np.arange(N + 1)/N; p = np.sin(th/2)**2; q = np.cos(th/2)**2
    p[0] = q[-1] = 0.; p[-1] = q[0] = 1.
    k = np.zeros(N + 1) if rate is None else np.exp(-rate(p)*h/2)
    e = np.exp(-h); w0 = sparse.diags
    S = sparse.bmat([[w0(q + p*k), w0(p*(1 - k))], [w0(q*(1 - k)), w0(p + q*k)]])
    F = []
    for foot in (2*np.arctan2(np.sqrt(e*p), np.sqrt(q + (1 - e)*p)),
                 2*np.arctan2(np.sqrt(p + (1 - e)*q), np.sqrt(e*q))):
        x = foot*N/np.pi; j = np.clip(np.floor(x).astype(int) - 1, 0, N - 3); y = x - j
        W = np.c_[-(y-1)*(y-2)*(y-3)/6, y*(y-2)*(y-3)/2, -y*(y-1)*(y-3)/2, y*(y-1)*(y-2)/6]
        F.append(sparse.csr_matrix((W.ravel(), ((np.repeat(np.arange(N+1), 4)),
                 (j[:, None] + np.arange(4)).ravel())), shape=(N+1, N+1)))
    return th, p, q, (S @ sparse.block_diag(F) @ S).tocsr()
def coherence(lam, times, N=1200, h=None):
    """rM(r) = 2 E b(P) on the theta grid at uniformly spaced times (times[0]=0)."""
    dt = times[1] - times[0]; h = h or .02/(1 + lam)
    n = int(np.ceil(dt/h)); h = dt/n
    th, p, q, T = step_matrix(N, lambda p: lam + 0*p, h)
    b = np.sin(th)/2; b[0] = b[-1] = 0.; y = np.r_[b, b]; out = [2*b]
    for _ in times[1:]:
        for _ in range(n): y = T @ y
        out.append(2*(q*y[:N+1] + p*y[N+1:]))
    return th, np.array(out)
def diameter(th, G):
    """Exact two-radius formula. G is rM(r) on [0, pi]; returns D, r, s."""
    keep = (th > 0) & (th <= np.pi/2 + 1e-12); r = np.sin(th[keep]); g = G[keep]
    st = max(1, len(r)//400); r = r[::-1][::st]; g = g[::-1][::st]
    d = np.abs(np.outer(r, g) - np.outer(g, r))/(r[:, None] + r)
    i, j = np.unravel_index(d.argmax(), d.shape)
    return d[i, j], min(r[i], r[j]), max(r[i], r[j])
def peak(times, th, G):
    d = np.array([diameter(th, g)[0] for g in G]); i = int(np.clip(d.argmax(), 1, len(d) - 2))
    c = np.polyfit(times[i-1:i+2] - times[i], d[i-1:i+2], 2); z = -c[1]/(2*c[0])
    return np.polyval(c, z), times[i] + z, diameter(th, G[i])[1], np.interp(times[i] + z, times, G[:, len(th)//2]), d

# ---------- general switching rates, log-odds coordinate y = ln(p/(1-p)) ----------
def martingale_rates(eps, deps):
    """Rates 0->1 and 1->0 that make P + (R-P) eps(P) a martingale."""
    return (lambda p, q: p*(1 - eps(p, q) - p*deps(p, q))/eps(p, q),
            lambda p, q: q*(1 - eps(p, q) + q*deps(p, q))/eps(p, q))
def multiplier(up, down, times, L=16., n=1600):
    """M = E b(P)/b(p), Born-initialised, by second-order upwind differences and BDF."""
    from scipy.integrate import solve_ivp
    y = np.linspace(-L, L, n + 1); d = y[1] - y[0]; p = 1/(1 + np.exp(-y)); q = 1/(1 + np.exp(y)); I = sparse.identity(n + 1)
    B = sparse.diags([1.5, -2., .5], [0, -1, -2], shape=(n + 1, n + 1)).tolil(); B[0] = 0; B[1] = 0; B[1, 1] = 1; B[1, 0] = -1
    B = B.tocsr()/d; F = -B[::-1, ::-1]; D = sparse.diags; a, b = up(p, q), down(p, q)
    J = sparse.bmat([[-D(1/q) @ (B + D((q - p)/2)) - D(a), D(a)], [D(b), D(1/p) @ (F + D((q - p)/2)) - D(b)]]).tocsc()
    z = solve_ivp(lambda t, f: J @ f, (0, times[-1]), np.ones(2*n + 2), method='BDF', t_eval=times, jac=J, rtol=1e-7, atol=1e-10)
    keep = y <= 1e-12
    return 2*np.sqrt(p*q)[keep], (q*z.y[:n+1].T + p*z.y[n+1:].T)[:, keep]
def diameter_from_multiplier(r, M):
    d = np.abs(M[:, None] - M[None])*np.outer(r, r)/(r[:, None] + r)
    i, j = np.unravel_index(d.argmax(), d.shape); return d[i, j], min(r[i], r[j]), max(r[i], r[j])

# ---------- diffusions dP = sqrt(2 g(P)) dW, g = [p(1-p)]^nu ----------
class Diffusion:
    def __init__(self, nu, N=1200):
        self.th = np.pi*np.arange(N + 1)/N; p = np.sin(self.th/2)**2; d = np.diff(p)
        g = (p[1:-1]*(1 - p[1:-1]))**nu; w = (d[:-1] + d[1:])/2/g
        dg = -(1/d[:-1] + 1/d[1:]); of = 1/d[1:-1]; q = np.sqrt(w)
        self.ev, V = eigh_tridiagonal(dg/w, of/(q[:-1]*q[1:]))
        self.L = V/q[:, None]; self.c = np.einsum('ij,i->j',V,q*np.sin(self.th[1:-1])/2)
    def G(self, s):
        return np.r_[0, 2*np.einsum('ij,j->i',self.L,np.exp(self.ev*s)*self.c), 0]
def wf_series(p, s, n=80):
    """2 E b(X_s) for the diffusion with generator p(1-p) d^2/dp^2."""
    t, w = np.polynomial.legendre.leggauss(400); t = np.pi*(t + 1)/2; w = w*np.pi/2
    out = 0*p
    for k in range(1, n, 2):
        f = eval_gegenbauer(k - 1, 1.5, np.cos(t))
        c = np.sum(w*np.sin(t)**2*f)/np.sum(w*np.sin(t)**3*f*f)
        out = out + 4*c*np.exp(-k*(k + 1)*s)*p*(1 - p)*eval_gegenbauer(k - 1, 1.5, 1 - 2*p)
    return out

# ---------- event-driven sampling with delay ----------
@njit
def _path(p, lam, delay, times, buf):
    m = 0; buf[0, 0] = 0.; buf[0, 1] = p; buf[0, 2] = 1. if np.random.random() < p else 0.
    n = 1; tail = 0; t = 0.; P = p; R = buf[0, 2]; K = len(times); out = np.empty(K); size = len(buf)
    while m < K:
        new = t + np.random.exponential(1/lam)
        while m < K and times[m] <= new:
            out[m] = R + (P - R)*np.exp(t - times[m]); m += 1
        P = R + (P - R)*np.exp(t - new); t = new; prob = P
        if delay > 0:
            s = t - delay
            if s <= 0: prob = p
            else:
                while tail + 1 < n and buf[(tail + 1) % size, 0] <= s: tail += 1
                h = buf[tail % size]; prob = h[2] + (h[1] - h[2])*np.exp(h[0] - s)
        R = 1. if np.random.random() < prob else 0.
        buf[n % size, 0] = t; buf[n % size, 1] = P; buf[n % size, 2] = R; n += 1
    return out
@njit(parallel=True)
def sample_coherence(p, lam, delay, times, n, seed):
    """Mean and standard error of 2 b(P) at the given times, n independent paths."""
    B = 200; A = np.zeros((B, len(times))); Q = np.zeros((B, len(times)))
    for b in prange(B):
        np.random.seed(seed + b); buf = np.zeros((4096, 3))
        for _ in range(n//B):
            P = _path(p, lam, delay, times, buf); y = P*(1 - P)
            A[b] += 2*np.sqrt(np.maximum(y, 0.)); Q[b] += 4*y
    k = (n//B)*B; mu = np.zeros(len(times)); sq = np.zeros(len(times))
    for b in range(B): mu += A[b]/k; sq += Q[b]/k
    return mu, np.sqrt(np.maximum(sq - mu*mu, 0)/k)

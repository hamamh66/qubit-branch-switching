"""Draw every figure of the paper from results/. H. Hamam."""
import csv, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import model
from model import *

FIG = os.environ.get('FIGURES', '../Figures'); os.makedirs(FIG, exist_ok=True)
INK, GREY = '#191919', '#666666'
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
RAMP = ['#84b9f3', '#519ced', '#257de0', '#1757ac', '#0e3d7e']
SEQ = LinearSegmentedColormap.from_list('seq', ['#ffffff', '#cce3fd', '#84b9f3', '#257de0', '#0e3d7e'])
plt.rcParams.update({'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'font.size': 10,
    'axes.titlesize': 10, 'axes.titlelocation': 'left', 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.edgecolor': GREY, 'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': GREY, 'ytick.color': GREY,
    'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': .6, 'axes.axisbelow': True,
    'lines.linewidth': 1.8, 'legend.frameon': False, 'legend.fontsize': 8.5, 'pdf.fonttype': 42})
def load(name):
    with open(f'results/{name}.csv') as f:
        r = list(csv.reader(f))[1:]
    return np.array([[float(v) if v else np.nan for v in row] for row in r])
def new(n, h=2.9, **k): return plt.subplots(1, n, figsize=(7.3, h), layout='constrained', **k)
def out(fig, name):
    fig.savefig(f'{FIG}/{name}.pdf', metadata={'Author': 'H. Hamam', 'Creator': None, 'Producer': None, 'CreationDate': None}); plt.close(fig)
TRIALS = .5*(1.959964 + 1.281552)**2
RATIO = 3 - 2*np.sqrt(2)

def trajectories():
    fig, ax = new(3, 2.5, sharey=True)
    for a, lam, T, seed, tag in zip(ax, (1e-12, 4., 64.), (6, 12, 60), (3, 5, 9), ('0', '4', '64')):
        t = np.linspace(0, T, 1500)
        for j in range(12):
            P = one_path(.3, lam, t, seed*100 + j)
            a.plot(t, P, color=BLUE if P[-1] > .5 else ORANGE, lw=.9, alpha=.8)
        a.axhline(.3, color=GREY, lw=.8, ls=':')
        a.set(xlabel=r'Scaled time $\tau$', title=rf'({"abc"[list(ax).index(a)]}) $\lambda={tag}$', ylim=(-.03, 1.03), xlim=(0, T))
    ax[0].set_ylabel(r'Population $P$')
    ax[0].legend([Line2D([], [], color=BLUE), Line2D([], [], color=ORANGE)], ['above 1/2 at the end', 'below 1/2 at the end'],
                 loc='center right', bbox_to_anchor=(1, .55), fontsize=7.5)
    out(fig, 'trajectories')
from model import njit
@njit
def one_path(p, lam, t, seed):
    np.random.seed(seed); return model._path(p, lam, 0., t, np.zeros((64, 3)))

def bloch():
    fig, ax = new(3, 2.75); d = Diffusion(1.); th = d.th; z = np.cos(th)
    ax[0].plot(np.sin(th), z, color=GREY, lw=1); ax[0].plot(-np.sin(th), z, color=GREY, lw=1)
    r = .375148; zz = np.sqrt(1 - r*r)
    w1, w2 = 1/(1 + r), r/(1 + r)
    for sgn, c, mk, lab in ((1, BLUE, 'o', 'Source A'), (-1, ORANGE, 's', 'Source B')):
        ax[0].scatter([sgn*r, sgn*r, -sgn], [zz, -zz, 0], s=[170*w1/2, 170*w1/2, 170*w2], color=c, marker=mk, label=lab, zorder=3, edgecolor='white')
        ax[0].plot([sgn*r, sgn*r], [zz, -zz], color=c, lw=.8); ax[0].plot([sgn*r, -sgn], [0, 0], color=c, lw=.8)
    ax[0].scatter(0, 0, marker='+', color=INK, s=45, zorder=4); ax[0].set_title('(a) Two sources, one input state')
    ax[0].legend(loc='lower center', bbox_to_anchor=(.5, -.03), fontsize=7, ncol=2, handletextpad=.1, columnspacing=.5, frameon=True, facecolor='white', edgecolor='none')
    M = .6
    a = 1 - np.sqrt(1 - M*M); g0 = np.sin(th)*m_fixed(np.sin(th), a)
    lo, hi = 0, 3
    for _ in range(60):
        s = (lo + hi)/2; lo, hi = (s, hi) if d.G(s)[len(th)//2] > M else (lo, s)
    for k, (G, lab, c) in enumerate(((g0, r'(b) Fixed branch', BLUE), (d.G(s), r'(c) Rapid switching', BLUE))):
        q = ax[k+1]
        q.fill_betweenx(z, -M*np.sin(th), M*np.sin(th), color='#ececec', lw=0)
        for u in (1, -1):
            q.plot(u*G, z, color=c); q.plot(u*M*np.sin(th), z, color=GREY, lw=1, ls='--')
        q.set_title(lab)
    ax[1].legend([Line2D([], [], color=BLUE), Line2D([], [], color=GREY, ls='--', lw=1)], ['feedback', 'dephasing channel'], loc='lower center', bbox_to_anchor=(.5, -.05), ncol=2, fontsize=7, handlelength=1.4, columnspacing=.8)
    for q in ax: q.set(xlim=(-1.12, 1.12), ylim=(-1.25, 1.12), xlabel=r'$\langle\sigma_x\rangle$', aspect='equal', xticks=(-1, 0, 1), yticks=(-1, 0, 1)); q.grid(False)
    ax[0].set_ylabel(r'$\langle\sigma_z\rangle$'); out(fig, 'bloch')

def fixed():
    r, a, x, t, D = load('fixed_optimum')[0]; u = np.linspace(0, 1, 501); s = np.linspace(0, 6, 401); A = np.exp(-s)
    fig, ax = new(2)
    ax[0].plot(u, gap_fixed(u, a), color=BLUE, label='Opposite phases'); ax[0].plot(u, gap_fixed(u, a)*(1 + u)/2, color=ORANGE, label='Common phase')
    ax[0].plot(r, D, 'o', color=BLUE, ms=7, mec='white'); ax[0].set(xlabel=r'Transverse radius $r$', ylabel='Trace distance', title='(a) Phase choice at fixed time'); ax[0].legend()
    ax[1].plot(s, gap_fixed(u[:, None], A).max(axis=0), color=BLUE, lw=3, label='Optimized at each time')
    ax[1].plot(s, gap_fixed(r, A), '--', color=ORANGE, lw=1.4, label='Pair fixed at the peak')
    ax[1].plot(s, (m_fixed(1., A) - m_fixed(.8, A))/4, color=AQUA, label='Three-state benchmark')
    ax[1].set(xlabel=r'Scaled time $\tau=2\kappa t$', title='(b) Transient separation'); ax[1].legend(); out(fig, 'diameter')

def peak_map():
    m = load('diameter_map'); p = load('peaks'); lam = np.unique(m[:, 0]); lam = lam[lam > 0]; t = np.unique(m[:, 1])
    Z = np.array([m[m[:, 0] == l][:, 2] for l in lam]); fig, ax = new(2, 3.0, width_ratios=[1.15, 1])
    tt = np.geomspace(.2, 30, 300); Z = np.array([np.interp(tt, t, z) for z in Z])
    c = ax[0].contourf(tt, lam, Z, levels=np.arange(0, .121, .01), cmap=SEQ)
    ax[0].contour(tt, lam, Z, levels=[.02, .04, .06, .08, .1], colors='white', linewidths=.6)
    q = p[(p[:, 0] > 0) & (p[:, 0] <= 64)]; ax[0].plot(q[:, 2], q[:, 0], color=ORANGE, lw=1.8); ax[0].text(2.75, .7, 'time of\nmaximum', color=INK, fontsize=8.5)
    ax[0].set(xscale='log', yscale='log', xlabel=r'Scaled time $\tau$', ylabel=r'Refresh rate $\lambda$', title=r'(a) Preparation diameter $\mathcal{D}(\tau)$'); ax[0].grid(False)
    ax[0].set_xticks([.3, 1, 3, 10, 30], ['0.3', '1', '3', '10', '30']); ax[0].set_yticks([.25, 1, 4, 16, 64], ['0.25', '1', '4', '16', '64']); ax[0].minorticks_off()
    b = fig.colorbar(c, ax=ax[0], ticks=[0, .04, .08, .12]); b.outline.set_visible(False)
    q = p[np.isfinite(p[:, 0])]; lim = p[-1, 1]
    ax[1].axhline(lim, color=ORANGE, lw=1.4, ls='--'); ax[1].axhline(q[0, 1], color=GREY, lw=1, ls=':')
    ax[1].plot(q[1:, 0], q[1:, 1], '-o', color=BLUE, ms=5, mec='white', mew=.8)
    ax[1].text(.13, lim - .0025, f'rapid-switching limit {lim:.4f}', va='top', fontsize=8.5); ax[1].text(150, q[0, 1] - .002, f'fixed branch {q[0,1]:.4f}', va='top', ha='right', fontsize=8.5)
    ax[1].set(xscale='log', ylim=(0, .135), xlabel=r'Refresh rate $\lambda$', ylabel=r'$\max_\tau\,\mathcal{D}$', title='(b) Largest separation'); ax[1].set_xticks([.25, 1, 4, 16, 64], ['0.25', '1', '4', '16', '64']); ax[1].minorticks_off(); out(fig, 'peak_map')

def late():
    m = load('late_time'); T = np.unique(m[:, 1]); fig, ax = new(2); g = np.linspace(0, 4, 400); u = np.array([slow_rate(v) for v in g])
    e = m[m[:, 1] == T[-1]]
    ax[0].plot(g, u, '--', color=GREY, lw=1.2); ax[0].plot(g, np.minimum(u, .5), color=BLUE, lw=2.2); ax[0].plot(e[::2, 0], e[::2, 3], 'o', color=ORANGE, ms=5, mec='white', mew=.8)
    ax[0].legend([Line2D([], [], color=BLUE), Line2D([], [], color=GREY, ls='--', lw=1.2), Line2D([], [], color=ORANGE, marker='o', ls='', ms=5)], [r'$\min\{u(\lambda),1/2\}$', r'polynomial mode $u(\lambda)$', 'numerical exponent'])
    ax[0].axvline(1.5, color=GREY, lw=.8, ls=':'); ax[0].set(xlabel=r'Refresh rate $\lambda$', ylabel='Coherence decay exponent', title='(a) Late-time decay', ylim=(.2, 1.03))
    first = [2.**k*2**-6 for k in (11, 12)] 
    for tau, c in zip((T[0], T[1], T[-1]), (RAMP[0], RAMP[2], RAMP[4])):
        z = m[m[:, 1] == tau]; ax[1].plot(z[:, 0], z[:, 2], color=c, label=rf'$\tau={tau:g}$')
    ax[1].axhline(RATIO, color=ORANGE, ls='--', lw=1.2); ax[1].text(3.95, RATIO + .003, r'$3-2\sqrt{2}$', ha='right', fontsize=9)
    ax[1].axvline(1.5, color=GREY, lw=.8, ls=':'); ax[1].set(xlabel=r'Refresh rate $\lambda$', ylabel=r'$\mathcal{D}/M(1)$', title='(b) Distance relative to surviving coherence', ylim=(.03, .19)); ax[1].legend(loc='lower right'); out(fig, 'late_time')

def universal():
    m = load('collapse'); d = Diffusion(1.); r = .3584; s = np.linspace(0, 1.03, 300); G = np.array([d.G(v) for v in s]); x = np.arcsin(r); mid = len(d.th)//2
    A = G[:, mid]; C = np.array([np.interp(x, d.th, g) for g in G]); fig, ax = new(2, 3.1)
    marks = {0: 'o', 1: 's', 3: '^'}; col = {4: RAMP[0], 16: RAMP[2], 32: RAMP[3], 64: RAMP[4]}; hd = []
    for lam, dl in dict.fromkeys(map(tuple, m[:, :2])):
        q = m[(m[:, 0] == lam) & (m[:, 1] == dl)]
        for a, k in zip(ax, (3, 5)): a.errorbar(q[:, 2], q[:, k], yerr=1.96*q[:, k+1], fmt=marks[int(dl)], color=col[int(lam)], ms=4, mec='white', mew=.4, elinewidth=.8)
        hd.append(Line2D([], [], color=col[int(lam)], marker=marks[int(dl)], ls='', ms=4.5, label=rf'$\lambda={lam:g},\ \delta={dl:g}$'))
    ax[0].plot(s, A, color=ORANGE); ax[1].plot(s, (r*A - C)/(1 + r), color=ORANGE)
    ax[0].legend(handles=[Line2D([], [], color=ORANGE, label='limit diffusion')] + hd, fontsize=7.8, loc='upper right')
    for a in ax: a.set_xlabel(r'Rescaled time $s=\lambda\tau/[1+\lambda(1+\delta)]^2$')
    ax[0].set(ylabel=r'$M(1)$', title='(a) Balanced-input coherence', ylim=(0, 1.05)); ax[1].set(ylabel='Trace distance of one pair', title=r'(b) Separation at $r=0.3584$', ylim=(0, .135)); out(fig, 'universal')

def linearity():
    n = load('noise_exponent'); q = load('state_clock'); p = load('peaks'); p = p[np.isfinite(p[:, 0]) & (p[:, 0] > 0)]; fig, ax = new(2)
    ax[0].plot(n[:, 0], n[:, 1], '-o', color=BLUE, ms=5, mec='white', mew=.8); ax[0].annotate('linear dephasing', (2, .001), (2.0, .085), ha='center', fontsize=8.5, arrowprops=dict(arrowstyle='-', color=GREY, lw=.8))
    ax[0].text(1.12, .121, 'rapid-switching limit', fontsize=8.5, va='center'); ax[0].set(xlabel=r'Noise exponent $\nu$', ylabel=r'$\max_s\,\mathcal{D}$', title=r'(a) Diffusions with $g=[p(1-p)]^\nu$', ylim=(-.004, .135))
    ax[1].loglog(p[:, 0], p[:, 1], '-o', color=BLUE, ms=5, mec='white', mew=.8, label=r'constant rate $\lambda$'); ax[1].loglog(q[:, 0], q[:, 1], '-s', color=ORANGE, ms=5, mec='white', mew=.8, label='matched state-dependent rates')
    k = q[-1]; ax[1].loglog([8, 64], [2.5*k[1]*64, 2.5*k[1]], color=GREY, lw=1, ls='--'); ax[1].text(26, 2.5*k[1]*9, 'slope $-2$', fontsize=8.5)
    ax[1].set(xlabel=r'$\lambda$ or $\Lambda$', ylabel=r'$\max_\tau\,\mathcal{D}$', title='(b) Two ways of switching rapidly'); ax[1].legend(loc='lower left'); out(fig, 'linearity')

def readout():
    fig, ax = new(3, 2.9)
    for lam, c in zip((0, 1, 4, 16, 64), RAMP):
        T = {0: 9, 1: 12, 4: 18, 16: 32, 64: 95}[lam]; t = np.linspace(0, T, 161); th, G = coherence(lam, t, 800)
        ax[0].plot(G[:, 400], [diameter(th, g)[0] for g in G], color=c, label=rf'$\lambda={lam}$')
    d = Diffusion(1.); s = np.r_[0, np.geomspace(1e-5, 2.5, 160)]; ax[0].plot([d.G(v)[600] for v in s], [diameter(d.th, d.G(v))[0] for v in s], color=ORANGE, ls='--', label='limit')
    ax[0].axhline(0, color=GREY, lw=1); ax[0].set(xlabel='Balanced coherence $M(1)$', ylabel=r'$\mathcal{D}$', title='(a) Clock-free signature', xlim=(1.02, 0), ylim=(-.003, .185)); ax[0].legend(ncol=2, loc='upper right', fontsize=7.5, columnspacing=1)
    p = load('peaks'); eta = np.geomspace(.1, 1, 60)
    for v, c, ls, lab in ((p[0, 1], RAMP[0], '-', r'$\lambda=0$'), (p[p[:, 0] == 4][0, 1], RAMP[2], '-', r'$\lambda=4$'), (p[p[:, 0] == 64][0, 1], RAMP[4], '-', r'$\lambda=64$'), (p[-1, 1], ORANGE, '--', 'limit')):
        ax[1].loglog(eta, TRIALS/(eta*v)**2, color=c, ls=ls, label=lab)
    ax[1].set(xlabel=r'Contrast $\eta$', ylabel='Trials per source', title=r'(b) Cost at 90% power'); ax[1].set_xticks([.1, .2, .5, 1], ['0.1', '0.2', '0.5', '1']); ax[1].minorticks_off(); ax[1].legend(fontsize=7.5)
    m = load('diameter_map'); lam = np.unique(m[:, 0])[1:]
    for g, c in zip((.02, .1, .3), RAMP[::-2]):
        v = np.array([(m[m[:, 0] == l][:, 2]*np.exp(-g*m[m[:, 0] == l][:, 1])).max() for l in lam]); i = v.argmax(); T = m[m[:, 0] == lam[i]]
        print('environment', g, 'best rate', lam[i], 'separation', v[i], 'tau', T[(T[:, 2]*np.exp(-g*T[:, 1])).argmax(), 1], 'at 64:', v[-1])
        ax[2].plot(lam, v, color=c, label=rf'$\gamma_{{\rm e}}={g:g}$'); ax[2].plot(lam[i], v[i], 'o', color=ORANGE, ms=6, mec='white')
    ax[2].set(xscale='log', xlabel=r'Refresh rate $\lambda$', ylabel='Usable separation', title='(c) With phase noise', ylim=(0, .11)); ax[2].set_xticks([.25, 1, 4, 16, 64], ['0.25', '1', '4', '16', '64']); ax[2].minorticks_off(); ax[2].legend(fontsize=7.5, loc='upper left'); out(fig, 'readout')

def graphical_abstract():
    p = load('peaks'); q = p[np.isfinite(p[:, 0])]; lim = p[-1, 1]
    fig = plt.figure(figsize=(11.5, 4.6)); fig.text(.045, .87, 'Faster branch switching makes collapse more preparation dependent', fontsize=20, weight='bold')
    ax = fig.add_axes([.09, .17, .47, .58]); ax.axhline(lim, color=ORANGE, ls='--', lw=1.6); ax.plot(q[1:, 0], q[1:, 1], '-o', color=BLUE, ms=6, mec='white')
    ax.set(xscale='log', ylim=(0, .135)); ax.set_xlabel('Branch refresh rate', fontsize=13); ax.set_ylabel('Largest trace distance', fontsize=13)
    ax.set_xticks([.25, 1, 4, 16, 64], ['0.25', '1', '4', '16', '64'], fontsize=11); ax.minorticks_off(); ax.tick_params(axis='y', labelsize=11)
    ax.text(.13, lim - .003, 'Wright\u2013Fisher limit 0.1227', va='top', fontsize=12)
    fig.text(.62, .62, 'Two sources, one density matrix', fontsize=15, weight='bold')
    fig.text(.62, .42, 'Both inputs are maximally mixed and obey\nthe Born rule, yet they separate during\nbranch selection.', fontsize=13, linespacing=1.35)
    fig.text(.62, .19, 'Noise scaling as P(1\u2212P) removes the effect.\nNoise scaling as its square root does not.', fontsize=13, linespacing=1.35)
    out(fig, 'Graphical_Abstract')

if __name__ == '__main__':
    for f in (graphical_abstract, trajectories, bloch, fixed, peak_map, late, universal, linearity, readout): f(); print(f.__name__, flush=True)

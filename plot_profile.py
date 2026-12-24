"""Integrated-coherence figure. H. Hamam. Needs results/area.csv and results/delay_profile.csv."""
from figures import *
C = np.pi/4 - .5
def K(r): return (2*np.sqrt(1 - r*r)*np.arccos(r) - np.pi*(1 - r))/(4*(1 + r))
def gain(l): return (1 + l)/(1 + C*(1 + l))
def truncated(lam, T, r=.36, n=800):
    t = np.linspace(0, T, 401); th, G = coherence(lam, t, n); M = G[:, n//2]
    g = np.array([np.interp(np.arcsin(r), th, x) for x in G]); W = (r*M - g)/(1 + r)
    cum = lambda y: np.cumsum((y[1:] + y[:-1])/2)
    q = cum(W)/cum(M); return t[1:], (q/(K(r) - C*q) - 1)/lam
def profile():
    a = load('area'); d = load('delay_profile'); fig, ax = new(3, 2.9); x = np.linspace(0, 17, 300)
    ax[0].plot(x, K(.36)*gain(x), color=BLUE, label='exact'); ax[0].errorbar(a[:, 0], a[:, 4], yerr=1.96*a[:, 5], fmt='o', color=ORANGE, ms=5, mec='white', mew=.6, elinewidth=1, label='simulated')
    ax[0].set(xlabel=r'Refresh rate $\lambda$', ylabel=r'Integrated ratio $Q_r$', title='(a) Rate from two integrals', xticks=[0, 4, 8, 12, 16]); ax[0].legend(loc='lower right')
    hd = []
    for (lam, dl), c, m in zip(dict.fromkeys(map(tuple, d[:, :2])), (RAMP[0], RAMP[2], RAMP[4], ORANGE, ORANGE, ORANGE), 'ooos^D'):
        z = d[(d[:, 0] == lam) & (d[:, 1] == dl)]
        if dl == 0: ax[1].axhline(gain(lam), color=c, lw=1.2)
        else: ax[1].plot(z[:, 2], z[:, 3]/K(z[:, 2]), color=c, lw=.8, alpha=.6)
        ax[1].errorbar(z[:, 2], z[:, 3]/K(z[:, 2]), yerr=1.96*z[:, 4]/K(z[:, 2]), fmt=m, color=c, ms=4.5, mec='white', mew=.5, elinewidth=1)
        hd.append(Line2D([], [], color=c, marker=m, ls='', ms=4.5, label=rf'$\lambda={lam:g},\ \delta={dl:g}$'))
    ax[1].axhline(1/C, color=GREY, lw=1, ls=':'); ax[1].set(xlabel=r'Transverse radius $r$', ylabel=r'$Q_r/K(r)$', title='(b) Memory tilts the profile', ylim=(1, 5.4)); ax[1].legend(handles=hd, fontsize=7, ncol=2, loc='upper center', columnspacing=.6, handletextpad=.1)
    for lam, T, c in ((1, 40, RAMP[0]), (4, 40, RAMP[2]), (16, 40, RAMP[4])):
        t, v = truncated(float(lam), T); ax[2].plot(t[30:], v[30:], color=c, label=rf'$\lambda={lam}$')
    ax[2].axhline(1, color=GREY, lw=1, ls=':'); ax[2].set(xlabel=r'Cutoff $L$', ylabel='Inferred rate / true rate', title='(c) Finite observation window', ylim=(0, 1.08), xlim=(0, 40)); ax[2].legend(loc='lower right'); out(fig, 'area')
if __name__ == '__main__': profile()

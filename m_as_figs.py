"""
Simulated against analytical distributions of NEW MUTATIONS: P(s), m(a_1, s), P(a_1 | s).

This script only reads saved data; it does not simulate.

Theory ('gauss' effects, a_t ~ N(0, A/T) iid, every trait under selection, T >= 2)

    s         = ||a||^2 / (2 V_s),     theta = A / (T V_s)
    P(s)      = Gamma(shape T/2, scale theta)
    P(a_1|s)  = Simons et al. (2018) Eq. (9) with n = T and ||a||^2 = 2 V_s s.  In terms of
                x = a_1 / sqrt(2 V_s s) it no longer depends on s:
                f(x) = Gamma(T/2) / (sqrt(pi) Gamma((T-1)/2)) (1 - x^2)^((T-3)/2)
    m(a_1, s) = P(s) P(a_1|s)
              = (s - a_1^2/2V_s)^((T-3)/2) e^(-s/theta)
                / [ sqrt(2 pi V_s) Gamma((T-1)/2) theta^(T/2) ],     s >= a_1^2 / (2 V_s)

(this theta is the Gamma scale, not the `theta` of the simulation, which pulls the optimum)

Data: results_Nov_2_L_1000, 'gauss'.  The later Nov 16 runs have a neutral trait 1, to
which the formula does not apply.  In 'pm' runs every mutation has s = A/(2 V_s), so P(s)
is a single spike and there is nothing to compare.

Which alleles are used.  m(a_1, s) describes mutations as they ARISE.  Alleles present in
the population are a biased sample of it, because selection removes large-s alleles sooner.
Only alleles that arose at most MAX_AGE generations before a recording are kept.  The
recordings are 100 generations apart, so each allele is counted once.  An allele stays in
the saved arrays after it is lost, until a new mutation takes its locus, so alleles lost
within MAX_AGE generations are mostly still included.

The six covariance cases differ only in how the optimum moves; mutations are drawn the same
way in all of them, so they are pooled.

The simulation draws effects from the distribution the theory assumes.  Agreement therefore
checks the algebra (and the reading of the data); it does not test the model.

Output (folder `results Dec 20`):
  P_s_sim_vs_theory_gauss_L1000.pdf           P(s), one panel per T
  m_as_sim_vs_theory_gauss_L1000.pdf          m(a_1, s), one panel per T
  P_a1_given_s_sim_vs_theory_gauss_L1000.pdf  P(a_1 | s), one panel per T
  <each name>_unified.pdf                     the same figure with the same x and y range
                                              (and colour scale) in every panel

Run:  python3 m_as_figs.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from scipy.special import gammaln
from scipy.stats import beta, gamma

HERE       = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(HERE, '..', 'results_Nov_2_L_1000')
OUTDIR     = os.path.join(HERE, '..', 'results Dec 20')
os.makedirs(OUTDIR, exist_ok=True)

DIR_NAME = 'gauss'
A2_TAG   = '0.03'
T_LIST   = [2, 5, 20, 100]
CASES    = 'ABCDEF'
MAX_AGE  = 5                      # generations since the mutation arose
S_SHARED = 12e-3                  # end of the s axis of P(s) in the unified version
MASSES   = (0.50, 0.80, 0.95)     # probability enclosed by the contours of m(a_1, s)

BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
INK, INK2 = '#191919', '#666666'
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
                     'legend.frameon': False, 'font.size': 10})


# ── data ──────────────────────────────────────────────────────────────────────
def load_new_mutations(T):
    """Effects (n, T) of the new mutations of all cases, and the parameters V_s, A."""
    effects, params = [], None
    for case in CASES:
        name = f'cross_term_data_{DIR_NAME}_T{T}_case{case}_a2_{A2_TAG}.npz'
        with np.load(os.path.join(DATA_DIR, name)) as z:
            assert int(z['T']) == T and str(z['dir_name']) == DIR_NAME, name
            if 'neutral_traits' in z.files:
                assert z['neutral_traits'].size == 0, f'{name}: a trait is neutral'
            this = (float(z['V_s']), float(z['a2']))
            assert params in (None, this), f'{name}: V_s or a2 differs between cases'
            params = this

            gen, tgen = z['gen'], z['tgen']
            assert np.diff(tgen).min() > MAX_AGE, 'an allele could be counted twice'
            idx = np.searchsorted(gen, tgen)
            assert np.array_equal(gen[idx], tgen), 'tgen is not on the grid of gen'

            birth = z['aid'][idx]                             # (n_tr, L), -1 = no allele yet
            age   = tgen[:, None] - birth
            k, l  = np.nonzero((birth >= 0) & (age <= MAX_AGE))
            delta = z['delta'][idx][k]                        # (n, T)
            assert np.all(delta != 0), f'{name}: delta = 0, effects cannot be recovered'
            effects.append(z['ad'][k, l].astype(float) / delta)   # a = (a delta) / delta
    return np.concatenate(effects), *params


# ── theory ────────────────────────────────────────────────────────────────────
def log_m(a1, s, T, V_s, A):
    """log m(a_1, s); -inf outside the support s > a_1^2 / (2 V_s)."""
    theta = A / (T * V_s)
    gap = np.asarray(s - a1**2 / (2 * V_s), dtype=float)
    ok  = gap > 0
    val = (0.5 * (T - 3) * np.log(np.where(ok, gap, 1.0)) - s / theta
           - 0.5 * np.log(2 * np.pi * V_s) - gammaln((T - 1) / 2) - 0.5 * T * np.log(theta))
    return np.where(ok, val, -np.inf)


def pdf_x(x, T):
    """Density of x = a_1 / sqrt(2 V_s s) given s: Simons et al. Eq. (9)."""
    logc = gammaln(T / 2) - gammaln((T - 1) / 2) - 0.5 * np.log(np.pi)
    return np.exp(logc + 0.5 * (T - 3) * np.log1p(-x**2))


def contour_levels(T, V_s, A, n=1000):
    """log-density levels whose regions {m >= level} hold the probabilities MASSES.

    (s, x^2) are independent, Gamma and Beta(1/2, (T-1)/2), so a grid that is uniform in
    their quantiles gives points of equal probability; a level is then a plain quantile."""
    q  = (np.arange(n) + 0.5) / n
    s  = gamma.ppf(q, T / 2, scale=A / (T * V_s))[:, None]
    x2 = beta.ppf(q, 0.5, (T - 1) / 2)[None, :]
    lm = log_m(np.sqrt(2 * V_s * s * x2), s, T, V_s, A)
    return [np.quantile(lm, 1 - mass) for mass in MASSES]


def density_hist(x, edges):
    """Histogram density normalised by ALL points, including those outside the edges."""
    return np.histogram(x, edges)[0] / (len(x) * np.diff(edges))


# ── figures ───────────────────────────────────────────────────────────────────
def new_figure(title):
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), constrained_layout=True)
    fig.suptitle(title, color=INK)
    return fig, axes.ravel()


def save(fig, name, unified):
    if unified:
        name = name.replace('.pdf', '_unified.pdf')
    path = os.path.join(OUTDIR, name)
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {os.path.normpath(path)}')


def figure_P_s(data, hdr, unified=False):
    fig, axes = new_figure('Selection coefficient of new mutations, $P(s)$\n' + hdr)
    for ax, (T, d) in zip(axes, data.items()):
        dist  = gamma(T / 2, scale=d['A'] / (T * d['V_s']))
        lo    = 0.0 if T <= 5 else dist.ppf(1e-4)
        edges = np.linspace(lo, dist.ppf(0.999), 61)
        ax.stairs(density_hist(d['s'], edges) / 1e3, edges * 1e3, fill=True,
                  color=BLUE, alpha=0.45, label='simulation')
        s = np.linspace(edges[0], edges[-1], 600)
        ax.plot(s * 1e3, dist.pdf(s) / 1e3, color=INK, lw=2, label='theory')
        ax.set_title(f'T = {T}   ({len(d["s"]):,} mutations)', color=INK, fontsize=10)
        ax.set_xlabel(r'$s \times 10^3$')
        ax.set_ylabel(r'density of $s \times 10^3$')
        ax.set_ylim(bottom=0)
    if unified:
        top = max(ax.get_ylim()[1] for ax in axes)
        for ax, (T, d) in zip(axes, data.items()):
            ax.set_xlim(0, S_SHARED * 1e3)
            ax.set_ylim(0, top)
            cut = (d['s'] > S_SHARED).mean()
            if cut >= 0.001:
                ax.set_title(ax.get_title() + f'\n{cut:.1%} lie beyond the axis',
                             color=INK, fontsize=10)
    axes[0].legend()
    save(fig, f'P_s_sim_vs_theory_{DIR_NAME}_L1000.pdf', unified)


def figure_m(data, hdr, unified=False):
    fig, axes = new_figure('Joint distribution of new mutations, $m(a_1, s)$\n' + hdr)
    styles = ('-', '--', ':')
    meshes = []
    for ax, (T, d) in zip(axes, data.items()):
        V_s, A = d['V_s'], d['A']
        a_max = 3.5 * np.sqrt(A / T)
        s_max = gamma.ppf(0.999, T / 2, scale=A / (T * V_s))
        a_edges, s_edges = np.linspace(-a_max, a_max, 71), np.linspace(0, s_max, 71)
        H = np.histogram2d(d['a1'], d['s'], [a_edges, s_edges])[0]
        H /= len(d['s']) * (a_edges[1] - a_edges[0]) * (s_edges[1] - s_edges[0]) * 1e3
        pcm = ax.pcolormesh(a_edges, s_edges * 1e3, np.ma.masked_equal(H.T, 0),
                            norm=LogNorm(), cmap='Blues', rasterized=True)
        meshes.append(pcm)
        fig.colorbar(pcm, ax=ax, label=r'simulated density of $(a_1,\ s \times 10^3)$')

        # theory: contours of m, drawn from its log
        a, s = np.linspace(-a_max, a_max, 801), np.linspace(0, s_max, 801)
        lm = np.ma.masked_invalid(log_m(a[None, :], s[:, None], T, V_s, A))
        for level, ls in zip(d['levels'], styles):
            ax.contour(a, s * 1e3, lm, levels=[level], colors=[INK], linestyles=[ls],
                       linewidths=1.6)
        wide = np.linspace(-1, 1, 2001) * max(3.5 * np.sqrt(e['A'] / t)
                                              for t, e in data.items())
        ax.plot(wide, wide**2 / (2 * V_s) * 1e3, color=ORANGE, lw=1.6)
        ax.set_xlim(-a_max, a_max)
        ax.set_ylim(0, s_max * 1e3)
        ax.set_title(f'T = {T}   ({len(d["s"]):,} mutations)', color=INK, fontsize=10)
        ax.set_xlabel(r'$a_1$')
        ax.set_ylabel(r'$s \times 10^3$')
    if unified:
        # every panel keeps its own bins, so the small clouds at large T stay resolved
        x_top = max(ax.get_xlim()[1] for ax in axes)
        y_top = max(ax.get_ylim()[1] for ax in axes)
        c_lo  = min(m.norm.vmin for m in meshes)
        c_hi  = max(m.norm.vmax for m in meshes)
        for ax, m in zip(axes, meshes):
            ax.set_xlim(-x_top, x_top)
            ax.set_ylim(0, y_top)
            m.set_clim(c_lo, c_hi)
    handles = [Line2D([], [], color=INK, ls=ls, lw=1.6,
                      label=f'theory: region holding {mass:.0%}')
               for mass, ls in zip(MASSES, styles)]
    handles.append(Line2D([], [], color=ORANGE, lw=1.6, label=r'limit $s = a_1^2 / 2V_s$'))
    fig.legend(handles=handles, loc='outside lower center', ncol=4, fontsize=9)
    save(fig, f'm_as_sim_vs_theory_{DIR_NAME}_L1000.pdf', unified)


def figure_a1_given_s(data, hdr, unified=False):
    fig, axes = new_figure(r'Effect on trait 1 given $s$, $P(a_1 \mid s)$' + '\n' + hdr)
    names = ('smallest third of $s$', 'middle third of $s$', 'largest third of $s$')
    for ax, (T, d) in zip(axes, data.items()):
        # |x| <= 1 exactly; clip only removes float32 rounding
        x = np.clip(d['a1'] / np.sqrt(2 * d['V_s'] * d['s']), -1, 1)
        x_max = 1.0 if T <= 5 else np.sqrt(beta.ppf(0.9995, 0.5, (T - 1) / 2))
        edges = np.linspace(-x_max, x_max, 41)
        third = np.digitize(d['s'], np.quantile(d['s'], [1 / 3, 2 / 3]))
        for i, (name, color) in enumerate(zip(names, (BLUE, ORANGE, AQUA))):
            ax.stairs(density_hist(x[third == i], edges), edges, color=color, lw=1.5,
                      label=f'simulation, {name}')
        grid = np.linspace(-x_max, x_max, 1001)[1:-1]
        ax.plot(grid, pdf_x(grid, T), color=INK, lw=2, label='theory, Eq. (9)')
        if T == 2:
            ax.set_ylim(0, 2.5)          # the density diverges at x = -1 and x = 1
        else:
            ax.set_ylim(0, 1.45 * pdf_x(0.0, T))
        if unified:
            ax.set_xlim(-1.05, 1.05)
            ax.set_ylim(0, 1.1 * max(pdf_x(0.0, t) for t in data))
        ax.set_title(f'T = {T}', color=INK, fontsize=10)
        ax.set_xlabel(r'$a_1 / \sqrt{2 V_s s}$')
        ax.set_ylabel('density')
    axes[0].legend(fontsize=8, loc='upper center')
    save(fig, f'P_a1_given_s_sim_vs_theory_{DIR_NAME}_L1000.pdf', unified)


# ── main ──────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    data = {}
    for T in T_LIST:
        eff, V_s, A = load_new_mutations(T)
        a1, s = eff[:, 0], (eff**2).sum(axis=1) / (2 * V_s)
        levels = contour_levels(T, V_s, A)
        data[T] = dict(a1=a1, s=s, V_s=V_s, A=A, levels=levels)

        # numbers behind the figures
        n = len(s)
        cdf  = gamma.cdf(np.sort(s), T / 2, scale=A / (T * V_s))
        ks   = max((np.arange(1, n + 1) / n - cdf).max(), (cdf - np.arange(n) / n).max())
        lm   = log_m(a1, s, T, V_s, A)
        held = ', '.join(f'{(lm >= lev).mean():.3f} (theory {mass:.2f})'
                         for lev, mass in zip(levels, MASSES))
        print(f'T = {T}: {n:,} new mutations')
        print(f'  mean s: simulation {s.mean():.6f}, theory {A / (2 * V_s):.6f}')
        print(f'  P(s): largest CDF difference {ks:.4f} (5% critical value {1.36 / n**0.5:.4f})')
        print(f'  m(a_1, s): fraction inside the contours {held}')

    hdr = (rf"{DIR_NAME}, $A$ = {A:g}, $V_s$ = {V_s:g}, L = 1000, cases A–F pooled, "
           rf"alleles at most {MAX_AGE} generations old")
    for unified in (False, True):
        figure_P_s(data, hdr, unified)
        figure_m(data, hdr, unified)
        figure_a1_given_s(data, hdr, unified)

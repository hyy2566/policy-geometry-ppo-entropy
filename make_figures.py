#!/usr/bin/env python3
"""
make_figures.py
===============
Build Figures 2–6 from the frozen records in original/.

    Figure 2  phenomenon and decomposition        MyoLeg
    Figure 3  mechanism                           MyoLeg, the central figure
    Figure 4  external replication                Dog-Stand
    Figure 5  mean-dispersion operating plane     Dog-Stand
    Figure 6  temporal execution, SECONDARY       Dog-Stand

Figure 1 is the conceptual schematic drawn in LaTeX and is not produced here.

Inputs under --datadir (default original/):

    fig_traces.json                     from collect_action_traces.py
    clipdecomp_filter_seed{0,1,2}.json
    tanh_eval_{Hu,noent,Ha}_145M*.json
    mugrad_{Hu145,Ha145,noent145}_s*.json
    train_tanhenv_seed*.log, train_tanh_noent_seed0*.log, train_tanhHa_seed0*.log
    dogeval_{latent,none,executed}_s{0,1,2}[_at{step}].json

Each figure is skipped with a message if its inputs are absent, so a partial run
still produces whatever is available.

Usage
-----
    python make_figures.py
    python make_figures.py --only 3 --format pdf,png --outdir figures
"""

import argparse
import glob
import json
import os
import re

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# ── style ───────────────────────────────────────────────────────────────────
# Okabe-Ito, colour-blind safe. Fixed roles so the same condition is the same
# colour in every figure.
C_HU = '#D55E00'      # latent entropy H(u), vermillion
C_NONE = '#0072B2'    # no entropy, blue
C_HA = '#009E73'      # executed entropy H(a), green
C_MOTOR = '#56B4E9'   # motor reference, sky blue
C_FILTER = '#CC79A7'  # clipped-Gaussian muscle, reddish purple
C_GREY = '#666666'
COND = {'latent': (C_HU, r'$H(u)$ latent'), 'none': (C_NONE, 'No bonus'),
        'executed': (C_HA, r'$H(a)$ executed')}

plt.rcParams.update({
    'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8.5,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': 0.7, 'xtick.major.width': 0.7, 'ytick.major.width': 0.7,
    'lines.linewidth': 1.2, 'legend.frameon': False,
    'figure.dpi': 150, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
    'pdf.fonttype': 42, 'ps.fonttype': 42,   # editable text in the PDF
})
MM = 1 / 25.4


def panel_label(ax, s, dx=-0.13, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=9.5, fontweight='normal', fontstyle='italic',
            va='bottom', ha='left')


def save(fig, name, args):
    os.makedirs(args.outdir, exist_ok=True)
    for ext in args.format.split(','):
        p = os.path.join(args.outdir, f'{name}.{ext.strip()}')
        fig.savefig(p, dpi=360 if ext.strip() == 'png' else 300)
        print(f'    wrote {p}')
    plt.close(fig)


def have(*paths):
    return all(glob.glob(p) for p in paths)


def jload(p):
    with open(p) as f:
        return json.load(f)


def bar_with_points(ax, x, per_seed, colour, width=0.62, label=None):
    """Bar at the seed mean with the individual seeds overplotted.

    With three training seeds the individual values carry more information than
    an error bar does, and showing them prevents a reader from reading an SD at
    n = 3 as a confidence statement.
    """
    v = np.asarray(per_seed, dtype=float)
    ax.bar(x, v.mean(), width=width, color=colour, alpha=0.75,
           edgecolor=colour, linewidth=0.8, label=label, zorder=2)
    jit = np.linspace(-0.14, 0.14, len(v)) if len(v) > 1 else [0.0]
    ax.plot(x + np.asarray(jit), v, 'o', ms=3.0, mfc='white', mec='black',
            mew=0.7, zorder=3, linestyle='none')
    return v.mean()


# ── Figure 2 ────────────────────────────────────────────────────────────────
def figure2(args):
    tr = os.path.join(args.datadir, 'fig_traces.json')
    dec = [os.path.join(args.datadir, f'clipdecomp_filter_seed{s}.json') for s in (0, 1, 2)]
    if not (os.path.exists(tr) and all(os.path.exists(d) for d in dec)):
        print('  [skip] Figure 2: need fig_traces.json (run collect_action_traces.py) '
              'and clipdecomp_filter_seed*.json')
        return
    T = jload(tr)
    D = [jload(d) for d in dec]

    fig = plt.figure(figsize=(184 * MM, 115 * MM))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1.0], height_ratios=[1, 1],
                          wspace=0.50, hspace=0.86)

    # -- A: executed actions as a raster over all dimensions ------------------
    # A line plot of a few dimensions is unreadable here: at ~89% saturation the
    # Filter traces overlap into a solid block. A raster shows every actuator at
    # once and makes the difference between the two regimes immediate.
    cmap = plt.get_cmap('RdBu_r')
    for row, key, title in ((0, 'motor', 'Motor, 14 actuators'),
                            (1, 'filter', 'Filter, 80 muscles (clipped Gaussian)')):
        ax = fig.add_subplot(gs[row, 0])
        A = np.asarray(T[key]['actions'])
        n = min(args.trace_steps, A.shape[0])
        A = A[:n]
        im = ax.imshow(A.T, aspect='auto', cmap=cmap, vmin=-1, vmax=1,
                       interpolation='nearest', origin='lower',
                       extent=[0, n, 0, A.shape[1]])
        sat = (np.abs(A) >= 0.9).mean() * 100
        ax.set_ylabel('actuator')
        ax.set_yticks([0, 2, 4, 6, 8, 10, 12, 14] if row == 0 else [0, 20, 40, 60, 80])
        ax.set_title(title + '\n' + rf'$|y|\geq 0.9$ for {sat:.0f}% of components',
                     loc='left', fontsize=7.6)
        if row == 1:
            ax.set_xlabel('control step')
        else:
            ax.set_xticklabels([])
            panel_label(ax, 'A', dx=-0.10)
        cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.04,
                          ticks=[-1, 0, 1])
        cb.ax.set_yticklabels(['−1', '0', '1'], fontsize=7)
        cb.ax.yaxis.set_ticks([-0.9, 0.9], minor=True)
        cb.outline.set_linewidth(0.5)
        cb.ax.set_title(r'$y$', fontsize=8, pad=3)

    # -- B: four-cell decomposition ------------------------------------------
    ax = fig.add_subplot(gs[0, 1])
    cells = [(r'$P_{11}$', 'P11_actual_mu_actual_sigma', '#4C4C4C'),
             (r'$P_{10}$', 'P10_actual_mu_zero_sigma', '#8C6BB1'),
             (r'$P_{01}$', 'P01_center_mu_actual_sigma', '#41AB5D')]
    for i, (lab, key, col) in enumerate(cells):
        bar_with_points(ax, i, [d['decomp_near'][key] for d in D], col)
        # Exact clipping-atom mass overlaid as a black diamond. Near-boundary
        # occupancy at a 0.05 margin and exact atom mass at the bounds are
        # different statistics; only hard clipping produces atoms at all, and
        # they nearly coincide here only because sigma is about 2.2.
        atom = np.mean([d['decomp_atom'][key] for d in D])
        ax.plot(i, atom, 'D', ms=4.2, mfc='black', mec='white', mew=0.5, zorder=4)
    inter = np.mean([d['decomp_near']['P11_actual_mu_actual_sigma']
                     - d['decomp_near']['P10_actual_mu_zero_sigma']
                     - d['decomp_near']['P01_center_mu_actual_sigma'] for d in D])
    ax.set_xticks(range(3))
    ax.set_xticklabels(['$P_{11}$\nactual', '$P_{10}$\nmean only',
                        '$P_{01}$\nvar. only'])
    ax.set_ylim(0, 108)
    ax.set_ylabel('occupancy (%)', fontsize=7.6)
    ax.axhline(100, color=C_GREY, ls=':', lw=0.7)
    ax.text(2.45, 101, 'ceiling', fontsize=6.5, color=C_GREY, va='bottom', ha='right')
    ax.set_title(f'Filter at 145M steps, 3 seeds\n'
                 f'Interaction $I$ = {inter:+.0f} pp', loc='left', fontsize=7.6)
    ax.plot([], [], 'D', ms=4.2, mfc='black', mec='white', mew=0.5,
            label='exact atom mass')
    ax.legend(loc='lower center', fontsize=6.7, handletextpad=0.3, borderpad=0.3,
              frameon=True, edgecolor='none', framealpha=.94, fancybox=False)
    panel_label(ax, 'B', dx=-0.25)

    # -- C: where the policy mean sits ---------------------------------------
    ax = fig.add_subplot(gs[1, 1])
    lo = np.mean([d['mu_stats']['frac_mu_le_0'] for d in D]) * 100
    mid = np.mean([d['mu_stats']['frac_mu_interior'] for d in D]) * 100
    hi = np.mean([d['mu_stats']['frac_mu_ge_1'] for d in D]) * 100
    left = 0.0
    for v, col, lab in ((lo, '#2166AC', r'$\mu \leq 0$'),
                        (mid, '#F0F0F0', 'interior'),
                        (hi, '#B2182B', r'$\mu \geq 1$')):
        ax.barh(0, v, left=left, height=0.42, color=col,
                edgecolor='black', linewidth=0.6)
        ax.text(left + v / 2, 0, f'{lab}\n{v:.0f}%', ha='center', va='center',
                fontsize=6.2 if col == '#F0F0F0' else 7, color='black' if col == '#F0F0F0' else 'white')
        left += v
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.55, 0.55)
    ax.set_yticks([])
    ax.set_xlabel('latent mean components (%)')
    p10 = np.mean([d['decomp_near']['P10_actual_mu_zero_sigma'] for d in D])
    # "saturated" would conflate the 0.05-margin statistic with exact atom mass;
    # the fraction of means that actually leave [0,1], and so produce exact
    # clipping, is the lo+hi figure.
    ax.set_title(f'{lo + hi:.1f}% outside $[0,1]$' + '\n' +
                 rf'Mean-only occupancy: {p10:.1f}%', loc='left', fontsize=7.6)
    ax.spines['left'].set_visible(False)
    panel_label(ax, 'C', dx=-0.25)

    save(fig, 'figure2_phenomenon_decomposition', args)


# ── Figure 3 ────────────────────────────────────────────────────────────────
_LOGPAT = re.compile(
    r'\]\s+([\d,]+) \| R=\s*-?[\d.]+ L=\d+ \| log_std(?: mean)?=([+-][\d.]+)')


def _read_one_run(paths):
    """One training run: its log, plus any continuation log of the SAME run.

    Only files belonging to a single seed may be passed here. Pooling several
    seeds and sorting by step produces three points at every step, which a line
    plot then joins s0 -> s1 -> s2 -> s0, manufacturing a zig-zag band that
    looks like seed spread but is an artefact of the ordering. An earlier
    version of this script did exactly that.
    """
    xs, ys = [], []
    for p in paths:
        if not os.path.exists(p):
            continue
        for ln in open(p, errors='ignore'):
            m = _LOGPAT.search(ln)
            if m:
                xs.append(float(m.group(1).replace(',', '')))
                ys.append(float(m.group(2)))
    if not xs:
        return None, None
    o = np.argsort(xs)
    return np.asarray(xs)[o], np.asarray(ys)[o]


def _seed_runs(datadir, cond):
    """Per-seed [(steps, log_sigma)], continuation logs merged within a seed."""
    base = {'latent': 'train_tanhenv_seed{}', 'none': 'train_tanh_noent_seed{}',
            'executed': 'train_tanhHa_seed{}'}[cond]
    runs = []
    for sd in (0, 1, 2):
        stem = base.format(sd)
        paths = [os.path.join(datadir, f'{stem}.log'),
                 os.path.join(datadir, f'{stem}_cont.log')]
        x, y = _read_one_run(paths)
        if x is not None:
            runs.append((x, y))
    return runs


def _mean_band(runs, n=600):
    """Mean and min-max envelope ONLY where every raw log covers the range.

    An aggregate drawn where some seeds are missing is not an n-seed mean, and
    labelling it as one in the legend would misstate the sample. With the released logs, all three seeds cover the full horizon in every condition. The terminal canonical values
    at 145M are plotted separately and are unaffected.
    """
    if not runs:
        return None
    lo = max(r[0].min() for r in runs)
    hi = min(r[0].max() for r in runs)          # common coverage only
    if hi <= lo:
        return None
    g = np.linspace(lo, hi, n)
    Y = np.vstack([np.interp(g, x, y) for x, y in runs])
    return g, Y.mean(axis=0), Y.min(axis=0), Y.max(axis=0), hi


def figure3(args):
    d = args.datadir
    ev = {k: sorted(glob.glob(os.path.join(d, p)))
          for k, p in (('latent', 'tanh_eval_Hu_145M*.json'),
                       ('none', 'tanh_eval_noent_145M*.json'),
                       ('executed', 'tanh_eval_Ha_145M*.json'))}
    gr = {k: sorted(glob.glob(os.path.join(d, p)))
          for k, p in (('latent', 'mugrad_Hu145_s*.json'),
                       ('none', 'mugrad_noent145_s*.json'),
                       ('executed', 'mugrad_Ha145_s*.json'))}
    if not all(ev.values()):
        print('  [skip] Figure 3: need tanh_eval_*_145M*.json')
        return

    fig = plt.figure(figsize=(184 * MM, 128 * MM))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.0], width_ratios=[1.28, 1.0, 1.22],
                          wspace=0.64, hspace=0.53, bottom=0.13, top=0.95)

    # -- A1: full trajectory, aggregate only where all logs cover -------------
    ax = fig.add_subplot(gs[0, :2])
    drew, cover = False, {}
    for k, (col, lab) in COND.items():
        runs = _seed_runs(d, k)
        if not runs:
            continue
        drew = True
        for x, y in runs:
            ax.plot(x / 1e6, y, color=col, lw=0.5, alpha=0.40, zorder=2)
        mb = _mean_band(runs)
        if mb is not None:
            g, m, lo, hi, cov = mb
            cover[k] = cov
            ax.fill_between(g / 1e6, lo, hi, color=col, alpha=0.16, lw=0, zorder=1)
            ax.plot(g / 1e6, m, color=col, lw=1.4, zorder=3, label=lab)
    for k in COND:
        term = [jload(f)['log_std']['log_std_mean'] for f in ev[k]]
        ax.plot([145.0] * len(term), term, 'o', ms=3.5, mfc='white',
                mec=COND[k][0], mew=1.0, zorder=4)
    # mark where an aggregate stops for lack of log coverage
    for k, cov in cover.items():
        if cov < 144e6:
            ax.axvline(cov / 1e6, color=COND[k][0], ls=(0, (2, 2)), lw=0.6, alpha=0.55)
            y0, y1 = ax.get_ylim()
            ax.text(cov / 1e6 - 1.5, y0 + 0.06 * (y1 - y0),
                    f'{COND[k][1]} raw logs end', fontsize=5.8,
                    color=COND[k][0], va='bottom', ha='right', rotation=90)
    ax.axhline(0, color=C_GREY, ls=':', lw=0.7)
    ax.set_xlabel('environment steps (millions)')
    ax.set_ylabel(r'$\overline{\log\sigma}$')
    ax.set_title('MyoLeg training trajectories', loc='left', fontsize=8)
    ax.legend(loc='upper left', ncol=3, handlelength=1.7, columnspacing=1.3)
    panel_label(ax, 'A', dx=-0.075)

    # -- A2: late divergence, a separate axis rather than an overlay ----------
    # An inset over the main axes covered the H(u) curve, so the zoom is its own
    # panel.
    ax = fig.add_subplot(gs[0, 2])
    for k in ('none', 'executed'):
        runs = _seed_runs(d, k)
        for x, y in runs:
            m = x >= 90e6
            ax.plot(x[m] / 1e6, y[m], color=COND[k][0], lw=0.5, alpha=0.40)
        mb = _mean_band(runs)
        if mb is not None:
            g, mm, lo, hi, cov = mb
            sel = g >= 90e6
            ax.fill_between(g[sel] / 1e6, lo[sel], hi[sel], color=COND[k][0],
                            alpha=0.16, lw=0)
            ax.plot(g[sel] / 1e6, mm[sel], color=COND[k][0], lw=1.3)
    ax.set_xlim(90, 146)
    ax.set_xlabel('steps (millions)')
    ax.set_ylabel(r'$\overline{\log\sigma}$')
    ax.set_title('Late training\n' + r'No bonus vs. $H(a)$', loc='left', fontsize=8)
    panel_label(ax, 'A2', dx=-0.29)

    # -- B: the four-cell decomposition, the counter-intuitive part ----------
    ax = fig.add_subplot(gs[1, :2])
    us = float(np.arctanh(0.9))
    from math import erf, sqrt
    Phi = lambda z: 0.5 * (1 + np.vectorize(erf)(np.asarray(z) / sqrt(2)))

    def cell(k, key):
        out = []
        for f in ev[k]:
            j = jload(f)
            if key is not None:
                out.append(j['stochastic']['same_state'][key])
            else:
                sd = np.exp(np.asarray(j['log_std']['log_std_per_dim']))
                out.append(float((Phi(-us / sd) + 1 - Phi(us / sd)).mean() * 100))
        return np.asarray(out)

    W = 0.26
    for gi, (key, hatch) in enumerate((('sat_expected_prob', None),
                                       ('sat_mean_action', '//'), (None, 'xx'))):
        for ci, k in enumerate(('latent', 'none', 'executed')):
            v = cell(k, key)
            x = gi + (ci - 1) * W
            ax.bar(x, v.mean(), width=W * 0.92, color=COND[k][0], alpha=0.78,
                   hatch=hatch, edgecolor=COND[k][0], linewidth=0.8, zorder=2)
            ax.plot([x] * len(v), v, 'o', ms=2.6, mfc='white', mec='black',
                    mew=0.6, zorder=3, linestyle='none')
    ax.set_xticks(range(3))
    ax.set_xticklabels([r'$P_{11}$' + '\ntotal', r'$P_{10}$' + '\nmean only',
                        r'$P_{01}$' + '\nvariance only'])
    ax.set_ylabel('near-boundary occupancy (%)')
    ax.set_ylim(0, 80)
    ax.set_title('Mean-only, variance-only and total occupancy\n'
                 r'No bonus has lower $P_{01}$ but higher $P_{11}$ than $H(a)$',
                 loc='left', fontsize=7.9)
    axi = ax.inset_axes([0.508, 0.51, 0.174, 0.36])
    for ci, k in enumerate(('none', 'executed')):
        v = cell(k, None)
        axi.bar(ci, v.mean(), width=0.55, color=COND[k][0], alpha=0.78,
                edgecolor=COND[k][0], linewidth=0.7)
        axi.plot([ci] * len(v), v, 'o', ms=2.2, mfc='white', mec='black',
                 mew=0.5, linestyle='none')
    axi.set_xticks([0, 1])
    axi.set_xticklabels(['No bonus', r'$H(a)$'], fontsize=6)
    axi.tick_params(labelsize=6, length=2)
    axi.set_title(r'$P_{01}$ enlarged', fontsize=6.5, pad=2)
    for sp in axi.spines.values():
        sp.set_linewidth(0.5)
    panel_label(ax, 'B', dx=-0.075)

    # -- C: gradient decomposition, seed 0, ten buffers ----------------------
    ax = fig.add_subplot(gs[1, 2])
    if not all(gr.values()):
        ax.text(0.5, 0.5, 'mugrad_*.json not found', transform=ax.transAxes,
                ha='center', color=C_GREY)
    else:
        tcrit = {9: 2.262, 29: 2.045}
        cos_ent = {}
        nbuf = len(gr['latent'])
        for ci, k in enumerate(('latent', 'none', 'executed')):
            R = [jload(f) for f in gr[k]]
            cos_ent[k] = np.asarray([r['cos_ent']['mean'] for r in R])
            for ti, (fld, mk) in enumerate((('g_ls_ent', 's'), ('g_ls_surr', '^'),
                                            ('g_ls_net', 'o'))):
                v = np.asarray([(r['g_logsigma_net'] if fld == 'g_ls_net'
                                 else r[fld]['mean']) for r in R], dtype=float)
                x = ci + (ti - 1) * 0.24
                if v.size > 1 and v.std(ddof=1) > 0:
                    tc = tcrit.get(v.size - 1, 2.0)
                    h = tc * v.std(ddof=1) / np.sqrt(v.size)
                    ax.plot([x, x], [v.mean() - h, v.mean() + h], color=COND[k][0],
                            lw=1.1, solid_capstyle='round', alpha=0.6, zorder=2)
                ax.plot(x, v.mean(), mk, ms=4.5, mfc=COND[k][0], mec='black',
                        mew=0.6, zorder=3)
        ax.axhline(0, color='black', lw=0.8)
        ax.set_xticks(range(3))
        ax.set_xticklabels([r'$H(u)$', 'No bonus', r'$H(a)$'])
        ax.set_ylabel(r'$\partial L_{\mathrm{actor}}/\partial\log\sigma$',
                      fontsize=8)
        ax.ticklabel_format(axis='y',style='sci',scilimits=(-3,-3),useMathText=True)
        ax.yaxis.get_offset_text().set_fontsize(6.5)
        ax.set_title(f'Gradients at 145M steps\nSeed 0, {nbuf} buffers', loc='left',
                     fontsize=7.8)
        ax.legend(handles=[
            plt.Line2D([], [], marker='s', ls='none', mfc=C_GREY, mec='black',
                       ms=4.0, label='entropy'),
            plt.Line2D([], [], marker='^', ls='none', mfc=C_GREY, mec='black',
                       ms=4.0, label='surrogate'),
            plt.Line2D([], [], marker='o', ls='none', mfc=C_GREY, mec='black',
                       ms=4.0, label='net')], loc='upper center', fontsize=6.4,
            bbox_to_anchor=(0.46,-0.12), ncol=3, handlelength=0.9, columnspacing=0.7,
            handletextpad=0.2, borderpad=0.15)
    panel_label(ax, 'C', dx=-0.29)

    save(fig, 'figure3_mechanism_myoleg', args)


# ── Figure 4 ────────────────────────────────────────────────────────────────
def _dog(datadir):
    F, H = {}, {}
    for f in glob.glob(os.path.join(datadir, 'dogeval_*.json')):
        j = jload(f)
        lab = j['run_metadata']['label']
        if '_at' in lab:
            m, s, t = lab.split('_')
            H[(m, int(s[1]), int(t[2:]))] = j
        else:
            m, s = lab.split('_')
            F[(m, int(s[1]))] = j
    return F, H


def figure4(args):
    F, H = _dog(args.datadir)
    if not F:
        print('  [skip] Figure 4: need dogeval_*.json')
        return
    fig = plt.figure(figsize=(191 * MM, 73 * MM))
    gs = fig.add_gridspec(1, 3, wspace=0.47)

    # -- A: canonical geometry ----------------------------------------------
    ax = fig.add_subplot(gs[0, 0])
    W = 0.26
    for gi, key in enumerate(('P11', 'P10', 'P01')):
        for ci, k in enumerate(('latent', 'none', 'executed')):
            v = np.asarray([F[(k, s)]['stochastic']['same_state'][key]
                            for s in (0, 1, 2) if (k, s) in F])
            x = gi + (ci - 1) * W
            ax.bar(x, v.mean(), width=W * 0.92, color=COND[k][0], alpha=0.78,
                   edgecolor=COND[k][0], linewidth=0.8, zorder=2,
                   label=COND[k][1] if gi == 0 else None)
            ax.plot([x] * len(v), v, 'o', ms=2.6, mfc='white', mec='black',
                    mew=0.6, zorder=3, linestyle='none')
    ax.set_xticks(range(3))
    ax.set_xticklabels([r'$P_{11}$', r'$P_{10}$', r'$P_{01}$'])
    ax.set_ylabel('near-boundary occupancy (%)')
    ax.legend(loc='upper right')
    # the decisive P01 comparison is 0.05% against 0.29%: too small to enlarge
    # honestly, since its weight comes from 9/9 direction agreement rather than
    # effect size, so it is annotated instead
    pn = np.mean([F[('none', s)]['stochastic']['same_state']['P01']
                  for s in (0, 1, 2) if ('none', s) in F])
    pe = np.mean([F[('executed', s)]['stochastic']['same_state']['P01']
                  for s in (0, 1, 2) if ('executed', s) in F])
    ax.set_ylim(0, 56)
    ax.annotate(f'No bonus: {pn:.3f}%\n' + rf'$H(a)$: {pe:.3f}%', xy=(2.13, 0.6),
                xytext=(2.66, 29), fontsize=6.5, ha='right', va='center', color='#323232',
                arrowprops=dict(arrowstyle='->', lw=0.55, color=C_GREY,
                                shrinkA=1, shrinkB=2, connectionstyle='arc3,rad=-0.21'))
    ax.set_title('On-policy occupancy\n3 training seeds', loc='left', fontsize=7.8)
    panel_label(ax, 'A', dx=-0.26, dy=1.02)

    # -- B: late-training stability -----------------------------------------
    ax = fig.add_subplot(gs[0, 1])
    steps = sorted(set(t for (_, _, t) in H))
    if steps:
        for k in ('latent', 'none', 'executed'):
            m = [np.mean([H[(k, s, t)]['stochastic']['same_state']['P11']
                          for s in (0, 1, 2) if (k, s, t) in H]) for t in steps]
            ax.plot([t / 1e6 for t in steps], m, 'o-', color=COND[k][0], ms=4,
                    mfc='white', mew=1.0, label=COND[k][1])
            for s in (0, 1, 2):
                if all((k, s, t) in H for t in steps):
                    ax.plot([t / 1e6 for t in steps],
                            [H[(k, s, t)]['stochastic']['same_state']['P11'] for t in steps],
                            color=COND[k][0], lw=0.5, alpha=0.35)
        ax.set_xlabel('steps (millions)')
        ax.set_ylabel(r'$P_{11}$ (%)')
        ax.set_title('Late-training stability\n' + r'$P_{11}$ order held 9/9',
                     loc='left', fontsize=8)
    else:
        ax.text(0.5, 0.5, 'no _at*.json checkpoints', transform=ax.transAxes,
                ha='center', color=C_GREY)
    panel_label(ax, 'B', dx=-0.26, dy=1.02)

    # -- C: inward mean gradient --------------------------------------------
    ax = fig.add_subplot(gs[0, 2])
    G = {}
    for f in glob.glob(os.path.join(args.datadir, 'doggrad_*.json')):
        j = jload(f)
        m, s = j['run_metadata']['label'].split('_')
        G[(m, int(s[1]))] = j
    if G:
        for ci, k in enumerate(('latent', 'none', 'executed')):
            v = np.asarray([G[(k, s)]['cos_ent']['mean'] for s in (0, 1, 2)
                            if (k, s) in G])
            gdot = np.asarray([G[(k, s)]['g_mu_ent_dot']['mean'] for s in (0, 1, 2)
                               if (k, s) in G])
            zero_force = bool(np.all(np.abs(gdot) < 1e-12))
            if zero_force:
                # The entropy mean gradient is the zero vector, so cos(g, mu) is
                # 0/0 and UNDEFINED. The diagnostic JSON reports 0 only because
                # the norm is clamped before dividing. Drawing a zero bar would
                # assert orthogonality; the real statement is that there is no
                # direct entropy force on the mean at all, which is stronger.
                ax.plot(ci, 0.0, 'x', ms=8, mew=1.6, color=COND[k][0], zorder=4)
                if ci == 0:
                    ax.text(0.55, 0.11, r'$g_{\mu,\mathrm{ent}}=0$' + '\ncosine N/A',
                            ha='center', va='bottom', fontsize=6.5, color='#323232')
            else:
                ax.bar(ci, v.mean(), width=0.6, color=COND[k][0], alpha=0.78,
                       edgecolor=COND[k][0], linewidth=0.8, zorder=2)
                ax.plot([ci] * len(v), v, 'o', ms=3.0, mfc='white', mec='black',
                        mew=0.7, zorder=3, linestyle='none')
        ax.axhline(0, color='black', lw=0.8)
        ax.set_ylim(-0.08, 1.15)
        ax.set_xticks(range(3))
        ax.set_xticklabels([r'$H(u)$', 'No bonus', r'$H(a)$'])
        ax.set_ylabel(r'$\cos(\,g_{\mu,\mathrm{ent}},\ \mu\,)$')
        ax.set_title('Entropy-loss alignment\n' + r'Inward descent under $H(a)$',
                     loc='left', fontsize=7.5)
    else:
        ax.text(0.5, 0.5, 'doggrad_*.json not found', transform=ax.transAxes,
                ha='center', color=C_GREY)
    panel_label(ax, 'C', dx=-0.26, dy=1.02)

    save(fig, 'figure4_dog_external_replication', args)


# ── Figure 5 ────────────────────────────────────────────────────────────────
C_TANH2 = '#CC79A7'     # reddish purple, post-primary control
C_L2 = '#E69F00'        # orange, post-primary control

# label, colour, marker, filled, display name. The first three are the
# pre-registered primary conditions and are drawn filled; the two direct mean
# regularizers were added after the primary experiment and are drawn hollow.
# The figure carries no text about how they came to be run.
OPPLANE = [
    ('latent',   C_HU,    'o', True,  r'$H(u)$'),
    ('none',     C_NONE,  'o', True,  'No bonus'),
    ('executed', C_HA,    'o', True,  r'$H(a)$'),
    ('tanh2',    C_TANH2, 's', False, r'tanh$^2$ penalty'),
    ('l2',       C_L2,    'D', False, r'pre-tanh $\ell_2$'),
]


def figure5(args):
    """Mean geometry against dispersion, five Dog conditions.

    Axes are the canonical on-policy 5%-margin `P10` and the action-dimension
    mean `log sigma`, both from the same final policy evaluation that supplies
    the return labels. The common-state pooled values are deliberately NOT used
    here: that analysis answers a different question, whether the ordering is an
    artefact of state visitation, and mixing the two would put three quantities
    from two different evaluation contexts on one plot.
    """
    F, _ = _dog(args.datadir)
    if not F:
        print('  [skip] Figure 5: need dogeval_*.json')
        return

    def grab(key):
        out = []
        for f in glob.glob(os.path.join(args.datadir, 'dogeval_*.json')):
            j = jload(f)
            m = j['run_metadata']
            if '_at' in m['label']:
                continue
            pen = m.get('mean_penalty', 'none')
            if (pen if pen != 'none' else m['entropy_mode']) != key:
                continue
            out.append((j['stochastic']['same_state']['P10'],
                        j['log_std']['mean'], j['stochastic']['R_mean']))
        return np.asarray(out) if out else None

    data = {k: grab(k) for k, *_ in OPPLANE}
    data = {k: v for k, v in data.items() if v is not None and len(v)}
    if not data:
        print('  [skip] Figure 5: no matching conditions')
        return

    fig, ax = plt.subplots(figsize=(155 * MM, 94 * MM))

    def draw(a, keys, small=False):
        for key, col, mk, filled, name in OPPLANE:
            if key not in keys or key not in data:
                continue
            v = data[key]
            x, y = v[:, 0], v[:, 1]
            # individual training seeds, so a five-point plot cannot hide n = 3
            a.plot(x, y, mk, ms=2.4 if small else 2.8, mfc='white', mec=col,
                   mew=0.6, alpha=0.85, linestyle='none', zorder=3)
            xe = x.std(ddof=1) if len(x) > 1 else 0.0
            ye = y.std(ddof=1) if len(y) > 1 else 0.0
            a.errorbar(x.mean(), y.mean(), xerr=xe, yerr=ye, fmt='none',
                       ecolor=col, elinewidth=0.9, capsize=2, capthick=0.9,
                       alpha=0.75, zorder=4)
            a.plot(x.mean(), y.mean(), mk, ms=8 if not small else 6,
                   mfc=col if filled else 'white', mec=col, mew=1.4, zorder=5)

    draw(ax, set(data))

    for key, col, mk, filled, name in OPPLANE:
        if key not in data:
            continue
        v = data[key]
        x, y, r = v[:, 0].mean(), v[:, 1].mean(), v[:, 2].mean()
        dx, dy, ha, va = {
            'latent': (-2.5, -0.04, 'right', 'top'),
            'none': (-2.4, -0.02, 'right', 'center'),
            'executed': (1.7, 0.055, 'left', 'bottom'),
            'tanh2': (2.6, 0.03, 'left', 'bottom'),
            'l2': (2.1, -0.04, 'left', 'top'),
        }[key]
        txt_color={'latent':'#A94500','none':'#005C91','executed':'#00714D',
                   'tanh2':'#923E73','l2':'#935800'}[key]
        extra = ' (highest in all three seeds)' if key=='executed' else ''
        ax.text(x + dx, y + dy, f'{name}\n' + rf'$R_{{\mathrm{{stoch}}}}={r:.1f}$' + extra,
                color=txt_color, fontsize=7.3, ha=ha, va=va, linespacing=1.25)

    # The one connector worth drawing: L2 is a mean-matched control for H(a).
    # No line is drawn to tanh2, whose mean geometry is not matched to anything.
    if 'l2' in data and 'executed' in data:
        a, b = data['l2'], data['executed']
        x1, y1 = a[:, 0].mean(), a[:, 1].mean()
        x2, y2 = b[:, 0].mean(), b[:, 1].mean()
        ax.plot([x1, x2], [y1, y2], ls=(0, (2, 2)), lw=0.9, color=C_GREY,
                zorder=2)
        ax.annotate(r'Similar $P_{10}$' + '\n' +
                    rf'$\Delta\overline{{\log\sigma}}={abs(y2 - y1):.2f}$',
                    xy=((x1+x2)/2,(y1+y2)/2), xytext=(10.3,-1.08),
                    fontsize=7.1, color='#323232', ha='left',va='center',
                    arrowprops=dict(arrowstyle='-',lw=0.65,color='#606060',
                                    connectionstyle='arc3,rad=0.05'))

    ax.set_xlim(-2.2, 42)
    ax.set_ylim(-1.80, 0.10)
    ax.set_xlabel(r'Mean-only near-boundary occupancy $P_{10}$ (%)')
    ax.set_ylabel(r'$\overline{\log\sigma}$')

    # tanh2, L2 and H(a) are within 2 pp of each other on the main axis
    axi = ax.inset_axes([0.66, 0.08, 0.32, 0.34])
    draw(axi, {'tanh2', 'l2', 'executed'}, small=True)
    if 'l2' in data and 'executed' in data:
        axi.plot([data['l2'][:, 0].mean(), data['executed'][:, 0].mean()],
                 [data['l2'][:, 1].mean(), data['executed'][:, 1].mean()],
                 ls=(0, (2, 2)), lw=0.8, color=C_GREY, zorder=2)
    axi.set_xlim(-0.35, 3.0)
    axi.set_ylim(-1.63, -0.78)
    axi.tick_params(labelsize=6, length=2)
    axi.set_title(r'$P_{10} < 3\%$ enlarged', fontsize=6.5, pad=2)
    for sp in axi.spines.values():
        sp.set_linewidth(0.5)

    from matplotlib.legend_handler import HandlerTuple
    c, = ax.plot([], [], 'o', ms=6, mfc=C_GREY, mec=C_GREY)
    d, = ax.plot([], [], 'D', ms=6, mfc='white', mec=C_GREY, mew=1.2)
    sq=plt.Line2D([], [], marker='s', ls='none', ms=6, mfc='white',mec=C_GREY,mew=1.2)
    ax.legend([c,(sq,d)],['entropy conditions','direct mean penalties'],
              handler_map={tuple:HandlerTuple(ndivide=None,pad=0.45)},
              loc='upper left', fontsize=6.8,handlelength=2.6,handletextpad=.55)

    save(fig, 'figure5_dog_operating_plane', args)


# ── Figure 6 ────────────────────────────────────────────────────────────────
def figure6(args):
    F, _ = _dog(args.datadir)
    if not F:
        print('  [skip] Figure 5: need dogeval_*.json')
        return
    fig = plt.figure(figsize=(190 * MM, 66 * MM))
    gs = fig.add_gridspec(1, 3, wspace=0.52)

    def grab(k, exe, field):
        return np.asarray([F[(k, s)][exe]['temporal_secondary'][field]
                           for s in (0, 1, 2) if (k, s) in F])

    # -- A: boundary-to-boundary flip rate ----------------------------------
    ax = fig.add_subplot(gs[0, 0])
    W = 0.34
    # alpha alone does not survive greyscale printing, so the deterministic bar
    # also carries a hatch
    for ei, (exe, alpha, hat) in enumerate((('stochastic', 0.80, None),
                                            ('deterministic', 0.35, '///'))):
        for ci, k in enumerate(('latent', 'none', 'executed')):
            v = grab(k, exe, 'flip_rate_hz')
            x = ci + (ei - 0.5) * W
            ax.bar(x, v.mean(), width=W * 0.9, color=COND[k][0], alpha=alpha,
                   edgecolor=COND[k][0], linewidth=0.8, zorder=2, hatch=hat)
            ax.plot([x] * len(v), v, 'o', ms=2.4, mfc='white', mec='black',
                    mew=0.55, zorder=3, linestyle='none')
    ax.set_yscale('log')
    ax.set_xticks(range(3))
    ax.set_xticklabels([r'$H(u)$', 'No bonus', r'$H(a)$'])
    ax.set_ylabel('opposite-boundary\nflips (Hz)')
    ax.legend(handles=[Patch(facecolor=C_GREY, alpha=0.80, label='stochastic'),
                       Patch(facecolor=C_GREY, alpha=0.35, hatch='///',
                             label='deterministic')], loc='upper center',
              bbox_to_anchor=(.49,-.11),ncol=2,fontsize=6.8,columnspacing=.8,
              handlelength=1.3,handletextpad=.4,borderpad=.15)
    ax.set_title('Opposite-boundary\nflip rate', loc='left', fontsize=8)
    panel_label(ax, 'A', dx=-0.32, dy=1.02)

    # -- B: dwell -------------------------------------------------------------
    ax = fig.add_subplot(gs[0, 1])
    for ci, k in enumerate(('latent', 'none', 'executed')):
        v = grab(k, 'stochastic', 'dwell_mean_steps')
        ax.bar(ci, v.mean(), width=0.6, color=COND[k][0], alpha=0.78,
               edgecolor=COND[k][0], linewidth=0.8, zorder=2)
        ax.plot([ci] * len(v), v, 'o', ms=3.0, mfc='white', mec='black',
                mew=0.7, zorder=3, linestyle='none')
    ax.set_xticks(range(3))
    ax.set_xticklabels([r'$H(u)$', 'No bonus', r'$H(a)$'])
    ax.set_ylabel('mean dwell in the\nnear-boundary set (steps)')
    ax.set_title('Near-boundary dwell\n(stochastic rollout)', loc='left', fontsize=8)
    panel_label(ax, 'B', dx=-0.32, dy=1.02)

    # -- C: deterministic total variation ------------------------------------
    ax = fig.add_subplot(gs[0, 2])
    for ci, k in enumerate(('latent', 'none', 'executed')):
        v = grab(k, 'deterministic', 'total_variation')
        ax.bar(ci, v.mean(), width=0.6, color=COND[k][0], alpha=0.78,
               edgecolor=COND[k][0], linewidth=0.8, zorder=2)
        ax.plot([ci] * len(v), v, 'o', ms=3.0, mfc='white', mec='black',
                mew=0.7, zorder=3, linestyle='none')
    ax.set_xticks(range(3))
    ax.set_xticklabels([r'$H(u)$', 'No bonus', r'$H(a)$'])
    ax.set_ylabel(r'deterministic $\langle |y_{t+1}-y_t| \rangle$')
    ax.set_title('Deterministic action\nvariation', loc='left', fontsize=8)
    panel_label(ax, 'C', dx=-0.32, dy=1.02)

    save(fig, 'figure6_dog_temporal_execution', args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datadir', default='original')
    ap.add_argument('--outdir', default='figures')
    ap.add_argument('--format', default='pdf,png')
    ap.add_argument('--only', default='', help='e.g. 3 or 2,4')
    ap.add_argument('--trace-steps', type=int, default=300)
    args = ap.parse_args()

    want = {int(x) for x in args.only.split(',') if x.strip()} or {2, 3, 4, 5, 6}
    for n, fn in ((2, figure2), (3, figure3), (4, figure4), (5, figure5),
                  (6, figure6)):
        if n in want:
            print(f'  Figure {n}')
            fn(args)


if __name__ == '__main__':
    main()

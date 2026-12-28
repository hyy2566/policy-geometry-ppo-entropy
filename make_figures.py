#!/usr/bin/env python3
"""Recreate Figures 2–6 from the archived MyoLeg and Dog-Stand records.

Figure 1 uses TikZ in paper/main.tex. Run make_figure7.py for Figure 7.
The default paths are relative to these scripts. Explicit paths are relative
to the current working directory.

    python make_figures.py
    python make_figures.py --only 2,3 --format pdf --outdir figures
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent
SEEDS = (0, 1, 2)
LATE_STEPS = (2015232, 2519040, 3000320)

# Use one color for each entropy condition throughout the paper.
C_HU = '#D55E00'      # latent entropy H(u), vermillion
C_NONE = '#0072B2'    # no entropy, blue
C_HA = '#009E73'      # executed entropy H(a), green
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
    args.outdir.mkdir(parents=True, exist_ok=True)
    for ext in args.formats:
        path = args.outdir / f'{name}.{ext}'
        fig.savefig(path, dpi=360 if ext == 'png' else 300)
        print(f'    wrote {path}')
    plt.close(fig)


def jload(path):
    return json.loads(path.read_text(encoding='utf-8'))


def record(folder, prefix, label):
    data = jload(folder / f'{prefix}_{label}.json')
    if data['run_metadata']['label'] != label:
        raise ValueError(f'Unexpected record label for {prefix}_{label}')
    return data


def bar_with_points(ax, x, per_seed, colour, width=0.62, label=None):
    """Plot the seed mean and the individual seed values."""
    v = np.asarray(per_seed, dtype=float)
    ax.bar(x, v.mean(), width=width, color=colour, alpha=0.75,
           edgecolor=colour, linewidth=0.8, label=label, zorder=2)
    jit = np.linspace(-0.14, 0.14, len(v)) if len(v) > 1 else [0.0]
    ax.plot(x + np.asarray(jit), v, 'o', ms=3.0, mfc='white', mec='black',
            mew=0.7, zorder=3, linestyle='none')
    return v.mean()


# ── Figure 2 ────────────────────────────────────────────────────────────────
def figure2(args):
    T = jload(args.datadir / 'fig_traces.json')
    D = [record(args.datadir, 'clipdecomp', f'filter_seed{s}') for s in SEEDS]

    fig = plt.figure(figsize=(184 * MM, 115 * MM))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1.0], height_ratios=[1, 1],
                          wspace=0.50, hspace=0.86)

    # A: one row per actuator, with both displays normalized to [-1,1].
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

    # B: the centered, noise-free baseline has zero occupancy.
    ax = fig.add_subplot(gs[0, 1])
    cells = [(r'$P_{11}$', 'P11_actual_mu_actual_sigma', '#4C4C4C'),
             (r'$P_{10}$', 'P10_actual_mu_zero_sigma', '#8C6BB1'),
             (r'$P_{01}$', 'P01_center_mu_actual_sigma', '#41AB5D')]
    for i, (lab, key, col) in enumerate(cells):
        bar_with_points(ax, i, [d['decomp_near'][key] for d in D], col)
        # Offset the clipping-atom marker horizontally to keep seed markers visible.
        atom = np.mean([d['decomp_atom'][key] for d in D])
        ax.plot(i + .255, atom, 'D', ms=4.2, mfc='black', mec='white', mew=0.5, zorder=4)
    inter = np.mean([d['decomp_near']['P11_actual_mu_actual_sigma']
                     - d['decomp_near']['P10_actual_mu_zero_sigma']
                     - d['decomp_near']['P01_center_mu_actual_sigma'] for d in D])
    ax.set_xticks(range(3))
    ax.set_xticklabels(['$P_{11}$\ntotal', '$P_{10}$\nmean-only',
                        '$P_{01}$\ndispersion-only'], fontsize=6.6)
    ax.set_ylim(0, 108)
    ax.set_ylabel('near-boundary\noccupancy (%)', fontsize=7.6)
    ax.axhline(100, color=C_GREY, ls=':', lw=0.7)
    ax.text(2.45, 101, 'ceiling', fontsize=6.5, color=C_GREY, va='bottom', ha='right')
    ax.set_title(f'Filter at 145M steps, 3 seeds\n'
                 rf'Interaction contrast $I\approx {inter:+.0f}$ pp', loc='left', fontsize=7.6)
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
    # The closed-interval endpoints contribute to exact clipping mass.
    ax.set_title(f'{lo + hi:.1f}% at or beyond the bounds' + '\n' +
                 rf'Mean-only occupancy: {p10:.1f}%', loc='left', fontsize=7.6)
    ax.spines['left'].set_visible(False)
    panel_label(ax, 'C', dx=-0.25)

    save(fig, 'figure2_phenomenon_decomposition', args)


# ── Figure 3 ────────────────────────────────────────────────────────────────
_LOGPAT = re.compile(
    r'\]\s+([\d,]+) \| R=\s*-?[\d.]+ L=\d+ \| log_std(?: mean)?=([+-][\d.]+)')


def _read_one_run(paths):
    """Read a single training seed, including its continuation if applicable."""
    xs, ys = [], []
    for path in paths:
        with path.open(encoding='utf-8', errors='replace') as lines:
            for line in lines:
                match = _LOGPAT.search(line)
                if match:
                    xs.append(float(match.group(1).replace(',', '')))
                    ys.append(float(match.group(2)))
    if len(xs) < 2 or max(xs) < 145_000_000:
        raise ValueError(f'Incomplete training trajectory for {paths[0]}')
    o = np.argsort(xs)
    return np.asarray(xs)[o], np.asarray(ys)[o]


def _seed_runs(datadir, cond):
    """Per-seed [(steps, log_sigma)], continuation logs merged within a seed."""
    base = {'latent': 'train_tanhenv_seed{}', 'none': 'train_tanh_noent_seed{}',
            'executed': 'train_tanhHa_seed{}'}[cond]
    runs = []
    for sd in (0, 1, 2):
        stem = base.format(sd)
        paths = [datadir / f'{stem}.log']
        if sd == 0 and cond in ('none', 'executed'):
            paths.append(datadir / f'{stem}_cont.log')
        runs.append(_read_one_run(paths))
    return runs


def _mean_band(runs, n=600):
    """Interpolate the three seeds over their common range of training steps."""
    lo = max(r[0].min() for r in runs)
    hi = min(r[0].max() for r in runs)          # common coverage only
    g = np.linspace(lo, hi, n)
    Y = np.vstack([np.interp(g, x, y) for x, y in runs])
    return g, Y.mean(axis=0), Y.min(axis=0), Y.max(axis=0)


def figure3(args):
    d = args.datadir
    ev, gr = {}, {}
    for mode, tag in [('latent', 'Hu'), ('none', 'noent'), ('executed', 'Ha')]:
        ev[mode] = [record(d, 'tanh_eval', f'{tag}_145M{suffix}')
                    for suffix in ('', '_s1', '_s2')]
        # The suffix of a gradient file identifies the buffer seed.
        labels = sorted(f'{tag}145_s{777 + 1009 * i}' for i in range(10))
        gr[mode] = [record(d, 'mugrad', label) for label in labels]
        checks = [row['run_metadata'] for row in gr[mode]]
        seed0 = ev[mode][0]['run_metadata']['checkpoint_sha256_12']
        if any(m['checkpoint_sha256_12'] != seed0 for m in checks):
            raise ValueError(f'Gradient buffers for {mode} require the seed-0 checkpoint')
        if len({m['buffer_sha256_12'] for m in checks}) != 10:
            raise ValueError(f'Expected ten distinct gradient buffers for {mode}')

    fig = plt.figure(figsize=(184 * MM, 128 * MM))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.0], width_ratios=[1.28, 1.0, 1.22],
                          wspace=0.64, hspace=0.53, bottom=0.13, top=0.95)

    # A: per-seed curves, aggregate over shared steps, and final evaluations.
    ax = fig.add_subplot(gs[0, :2])
    trajectories = {k: _seed_runs(d, k) for k in COND}
    for k, (col, lab) in COND.items():
        runs = trajectories[k]
        for x, y in runs:
            ax.plot(x / 1e6, y, color=col, lw=0.5, alpha=0.40, zorder=2)
        g, m, lo, hi = _mean_band(runs)
        ax.fill_between(g / 1e6, lo, hi, color=col, alpha=0.16, lw=0, zorder=1)
        ax.plot(g / 1e6, m, color=col, lw=1.4, zorder=3, label=lab)
    for k in COND:
        term = [row['log_std']['log_std_mean'] for row in ev[k]]
        ax.plot([145.0] * len(term), term, 'o', ms=3.5, mfc='white',
                mec=COND[k][0], mew=1.0, zorder=4)
    ax.axhline(0, color=C_GREY, ls=':', lw=0.7)
    ax.set_xlabel('environment steps (millions)')
    ax.set_ylabel(r'$\overline{\log\sigma}$')
    ax.set_title('MyoLeg training trajectories', loc='left', fontsize=8)
    ax.legend(loc='upper left', ncol=3, handlelength=1.7, columnspacing=1.3)
    panel_label(ax, 'A', dx=-0.075)

    # A2: late training for the two lower-dispersion conditions.
    ax = fig.add_subplot(gs[0, 2])
    for k in ('none', 'executed'):
        runs = trajectories[k]
        for x, y in runs:
            m = x >= 90e6
            ax.plot(x[m] / 1e6, y[m], color=COND[k][0], lw=0.5, alpha=0.40)
        g, mm, lo, hi = _mean_band(runs)
        sel = g >= 90e6
        ax.fill_between(g[sel] / 1e6, lo[sel], hi[sel], color=COND[k][0],
                        alpha=0.16, lw=0)
        ax.plot(g[sel] / 1e6, mm[sel], color=COND[k][0], lw=1.3)
    ax.set_xlim(90, 146)
    ax.set_xlabel('steps (millions)')
    ax.set_ylabel(r'$\overline{\log\sigma}$')
    ax.set_title('Late training\n' + r'No bonus vs. $H(a)$', loc='left', fontsize=8)
    panel_label(ax, 'A2', dx=-0.29)

    # B: total, mean-only and dispersion-only occupancy.
    ax = fig.add_subplot(gs[1, :2])
    us = float(np.arctanh(0.9))
    from math import erf, sqrt
    Phi = lambda z: 0.5 * (1 + np.vectorize(erf)(np.asarray(z) / sqrt(2)))

    def cell(k, key):
        out = []
        for j in ev[k]:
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
    ax.set_xticklabels([r'$P_{11}$' + '\ntotal', r'$P_{10}$' + '\nmean-only',
                        r'$P_{01}$' + '\ndispersion-only'])
    ax.set_ylabel('near-boundary occupancy (%)')
    ax.set_ylim(0, 80)
    ax.set_title('Total, mean-only and dispersion-only occupancy\n'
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
    nbuf = len(gr['latent'])
    tcrit = 2.262  # 95% two-sided t interval, 9 degrees of freedom.
    for ci, k in enumerate(('latent', 'none', 'executed')):
        R = gr[k]
        for ti, (fld, mk) in enumerate((('g_ls_ent', 's'), ('g_ls_surr', '^'),
                                        ('g_ls_net', 'o'))):
            v = np.asarray([(r['g_logsigma_net'] if fld == 'g_ls_net'
                             else r[fld]['mean']) for r in R], dtype=float)
            x = ci + (ti - 1) * 0.24
            if v.size > 1 and v.std(ddof=1) > 0:
                h = tcrit * v.std(ddof=1) / np.sqrt(v.size)
                ax.plot([x, x], [v.mean() - h, v.mean() + h], color=COND[k][0],
                        lw=1.1, solid_capstyle='round', alpha=0.6, zorder=2)
            ax.plot(x, v.mean(), mk, ms=4.5, mfc=COND[k][0], mec='black',
                    mew=0.6, zorder=3)
    ax.axhline(0, color='black', lw=0.8)
    ax.set_xticks(range(3))
    ax.set_xticklabels([r'$H(u)$', 'No bonus', r'$H(a)$'])
    ax.set_ylabel(r'Mean loss gradient w.r.t. $\log\sigma$',
                  fontsize=8)
    ax.ticklabel_format(axis='y',style='sci',scilimits=(-3,-3),useMathText=True)
    ax.yaxis.get_offset_text().set_fontsize(6.5)
    ax.set_title(f'Gradients at 145M steps\nSeed 0, {nbuf} buffers', loc='left',
                 fontsize=7.8)
    ax.legend(handles=[
        plt.Line2D([], [], marker='s', ls='none', mfc=C_GREY, mec='black',
                   ms=4.0, label='Entropy loss'),
        plt.Line2D([], [], marker='^', ls='none', mfc=C_GREY, mec='black',
                   ms=4.0, label='PPO surrogate'),
        plt.Line2D([], [], marker='o', ls='none', mfc=C_GREY, mec='black',
                   ms=4.0, label='Net')], loc='upper center', fontsize=6.4,
        bbox_to_anchor=(0.39,-0.12), ncol=3, handlelength=0.9, columnspacing=0.85,
        handletextpad=0.2, borderpad=0.15)
    panel_label(ax, 'C', dx=-0.29)

    save(fig, 'figure3_mechanism_myoleg', args)


# ── Figure 4 ────────────────────────────────────────────────────────────────
def _dog(folder, modes=COND, steps=None):
    """Read all matched seeds for an evaluation step, with optional mean penalties."""
    records = {}
    for mode in modes:
        for seed in SEEDS:
            label = f'{mode}_s{seed}'
            if steps is not None:
                label += f'_at{steps}'
            row = record(folder, 'dogeval', label)
            meta = row['run_metadata']
            if meta['train_seed'] != seed or meta['checkpoint_steps'] != (steps or LATE_STEPS[-1]):
                raise ValueError(f'Unexpected seed or checkpoint for {label}')
            records[mode, seed] = row
    return records


def figure4(args):
    F = _dog(args.datadir)
    fig = plt.figure(figsize=(191 * MM, 73 * MM))
    gs = fig.add_gridspec(1, 3, wspace=0.47)

    # -- A: canonical geometry ----------------------------------------------
    ax = fig.add_subplot(gs[0, 0])
    W = 0.26
    for gi, key in enumerate(('P11', 'P10', 'P01')):
        for ci, k in enumerate(('latent', 'none', 'executed')):
            v = np.asarray([F[(k, s)]['stochastic']['same_state'][key]
                            for s in SEEDS])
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
    # Annotate the two small dispersion-only percentages at full scale.
    pn = np.mean([F['none', s]['stochastic']['same_state']['P01'] for s in SEEDS])
    pe = np.mean([F['executed', s]['stochastic']['same_state']['P01'] for s in SEEDS])
    ax.set_ylim(0, 56)
    ax.annotate(f'No bonus: {pn:.3f}%\n' + rf'$H(a)$: {pe:.3f}%', xy=(2.13, 0.6),
                xytext=(2.66, 29), fontsize=6.5, ha='right', va='center', color='#323232',
                arrowprops=dict(arrowstyle='->', lw=0.55, color=C_GREY,
                                shrinkA=1, shrinkB=2, connectionstyle='arc3,rad=-0.21'))
    ax.set_title('On-policy occupancy\n3 training seeds', loc='left', fontsize=7.8)
    panel_label(ax, 'A', dx=-0.26, dy=1.02)

    # -- B: late-training stability -----------------------------------------
    ax = fig.add_subplot(gs[0, 1])
    steps = np.asarray(LATE_STEPS) / 1e6
    late = [_dog(args.datadir, steps=t) for t in LATE_STEPS]
    p11 = {}
    for k in COND:
        values = np.asarray([[row[k, s]['stochastic']['same_state']['P11']
                              for row in late] for s in SEEDS])
        p11[k] = values
        ax.plot(steps, values.mean(axis=0), 'o-', color=COND[k][0], ms=4,
                mfc='white', mew=1.0, label=COND[k][1])
        for series in values:
            ax.plot(steps, series, color=COND[k][0], lw=0.5, alpha=0.35)
    order = (p11['latent'] > p11['none']) & (p11['none'] > p11['executed'])
    ax.set_xlabel('steps (millions)')
    ax.set_ylabel(r'$P_{11}$ (%)')
    ax.set_title('Late-training stability\n' +
                 r'$P_{11}$ order held ' + f'{order.sum()}/{order.size}',
                 loc='left', fontsize=8)
    panel_label(ax, 'B', dx=-0.26, dy=1.02)

    # -- C: inward mean gradient --------------------------------------------
    ax = fig.add_subplot(gs[0, 2])
    for ci, k in enumerate(COND):
        rows = [record(args.datadir, 'doggrad', f'{k}_s{s}') for s in SEEDS]
        for seed, row in zip(SEEDS, rows):
            md = row['run_metadata']
            if md['n_buffers'] != 30 or md['checkpoint_sha256_12'] != F[k, seed]['run_metadata']['checkpoint_sha256_12']:
                raise ValueError(f'Unexpected gradient sample for {k}, seed {seed}')
        v = np.asarray([r['cos_ent']['mean'] for r in rows])
        # The cosine is undefined when the direct gradient on the mean is zero.
        if all(r['identity_audit']['g_mu_ent_elem_absmax'] == 0 for r in rows):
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
    ax.set_ylabel('Mean cosine similarity')
    ax.set_title('Entropy-loss alignment\n' + r'Inward descent under $H(a)$',
                 loc='left', fontsize=7.5)
    panel_label(ax, 'C', dx=-0.26, dy=1.02)

    save(fig, 'figure4_dog_external_replication', args)


# ── Figure 5 ────────────────────────────────────────────────────────────────
C_TANH2 = '#CC79A7'     # reddish purple, post-primary control
C_L2 = '#E69F00'        # orange, post-primary control

# Filled markers indicate entropy conditions. Hollow markers indicate mean penalties.
OPPLANE = [
    ('latent',   C_HU,    'o', True,  r'$H(u)$'),
    ('none',     C_NONE,  'o', True,  'No bonus'),
    ('executed', C_HA,    'o', True,  r'$H(a)$'),
    ('tanh2',    C_TANH2, 's', False, r'$\tanh^2$ mean penalty'),
    ('l2',       C_L2,    'D', False, r'Pre-tanh $\ell_2$'),
]


def figure5(args):
    """Compare five Dog-Stand policies on their own stochastic rollout states."""
    F = _dog(args.datadir, modes=[row[0] for row in OPPLANE])
    data = {}
    for key, *_ in OPPLANE:
        rows = [F[key, seed] for seed in SEEDS]
        data[key] = np.asarray([
            (r['stochastic']['same_state']['P10'], r['log_std']['mean'],
             r['stochastic']['R_mean']) for r in rows
        ])

    fig, ax = plt.subplots(figsize=(155 * MM, 94 * MM))

    def draw(a, keys, small=False):
        for key, col, mk, filled, name in OPPLANE:
            if key not in keys:
                continue
            v = data[key]
            x, y = v[:, 0], v[:, 1]
            # Small markers represent individual seeds.
            a.plot(x, y, mk, ms=2.4 if small else 2.8, mfc='white', mec=col,
                   mew=0.6, alpha=0.85, linestyle='none', zorder=3)
            xe, ye = x.std(ddof=1), y.std(ddof=1)
            a.errorbar(x.mean(), y.mean(), xerr=xe, yerr=ye, fmt='none',
                       ecolor=col, elinewidth=0.9, capsize=2, capthick=0.9,
                       alpha=0.75, zorder=4)
            a.plot(x.mean(), y.mean(), mk, ms=8 if not small else 6,
                   mfc=col if filled else 'white', mec=col, mew=1.4, zorder=5)

    draw(ax, set(data))

    for key, col, mk, filled, name in OPPLANE:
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
        highest = all(np.all(v[:, 2] > series[:, 2])
                      for other, series in data.items() if other != key)
        extra = ' (highest in all three seeds)' if highest else ''
        ax.text(x + dx, y + dy, f'{name}\n' + rf'$R_{{\mathrm{{stoch}}}}={r:.1f}$' + extra,
                color=txt_color, fontsize=7.3, ha=ha, va=va, linespacing=1.25)

    # The dashed line connects two policies with similar aggregate P10.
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

    # Enlarge the region with small mean-only occupancy.
    axi = ax.inset_axes([0.66, 0.08, 0.32, 0.34])
    draw(axi, {'tanh2', 'l2', 'executed'}, small=True)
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
    F = _dog(args.datadir)
    fig = plt.figure(figsize=(190 * MM, 66 * MM))
    gs = fig.add_gridspec(1, 3, wspace=0.52)

    def grab(k, exe, field):
        return np.asarray([F[(k, s)][exe]['temporal_secondary'][field]
                           for s in SEEDS])

    # -- A: boundary-to-boundary flip rate ----------------------------------
    ax = fig.add_subplot(gs[0, 0])
    W = 0.34
    # Distinguish deterministic bars by hatching in monochrome prints.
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
    ax.set_ylabel('Flips per component\n(Hz)')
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
    ax.set_title('Mean absolute\naction change', loc='left', fontsize=8)
    panel_label(ax, 'C', dx=-0.32, dy=1.02)

    save(fig, 'figure6_dog_temporal_execution', args)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--datadir', type=Path, default=ROOT / 'original',
                    help='Directory with the frozen records (default: original/)')
    ap.add_argument('--outdir', type=Path, default=ROOT / 'figures',
                    help='Output directory (default: figures/)')
    ap.add_argument('--format', default='pdf,png', help='Comma-separated output formats')
    ap.add_argument('--only', default='2,3,4,5,6', help='Figure numbers, e.g. 2,4')
    ap.add_argument('--trace-steps', type=int, default=300, help='Steps shown in Figure 2A')
    args = ap.parse_args()
    args.formats = [x.strip().lower() for x in args.format.split(',')]
    if not set(args.formats).issubset({'pdf', 'png', 'svg'}):
        ap.error('Use pdf, png or svg (or a comma-separated combination)')
    numbers = [x.strip() for x in args.only.split(',')]
    if not set(numbers).issubset(set('23456')):
        ap.error('--only accepts figure numbers 2 through 6')
    if args.trace_steps < 1:
        ap.error('--trace-steps must be positive')
    if args.outdir.resolve() == (ROOT / 'paper' / 'figures').resolve():
        ap.error('Use a different output directory to preserve the published figures')
    want = set(map(int, numbers))
    for n, fn in ((2, figure2), (3, figure3), (4, figure4), (5, figure5),
                  (6, figure6)):
        if n in want:
            print(f'  Figure {n}')
            fn(args)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""
eval_beta_execution.py
======================
Beta policy: three execution modes on an existing checkpoint. NO RETRAINING.

Why this exists
---------------
The paper currently reports Beta's deterministic return using mode(a|s):

    a_mode = (alpha - 1) / (alpha + beta - 2)

Under the Chou floor (alpha, beta >= 1) most dimensions converge to
alpha ~ beta ~ 1.00, where the mode is degenerate (0/0) and the clamp sends it
to a bound. That is why deterministic saturation (30.9%) EXCEEDS stochastic
saturation (15.3%). Reporting only the mode therefore overstates Beta's
deployment failure, and the paper cannot use it to claim a
"parameterization-general deployment collapse".

The correct analogue of the Gaussian correction is the DISTRIBUTION MEAN:

    Gaussian:  R_B = E[clip(mu + sigma*eps)]        (Eq. 2, closed form, biased
                                                     per-step substitution)
    Beta:      R_B = E[a] = alpha / (alpha + beta)  (closed form, EXACT --
                                                     no truncation, no clipping)

So this script evaluates all three and reports the same Recovery statistic as
Table 2, letting Beta join the Gaussian rows in a single table:

    A: mode    (alpha-1)/(alpha+beta-2)   <- what the paper calls R_det today
    B: mean    alpha/(alpha+beta)         <- MISSING; the honest deterministic policy
    C: sample  a ~ Beta(alpha, beta)      <- R_stoch

    Recovery = (R_B - R_A) / (R_C - R_A)

All three modes are run on IDENTICAL reset seeds (paired evaluation), so
differences are attributable to the action rule and not to RSI phase luck.

Reported protocol (paper): 100 episodes per seed, the SAME 100 reset seeds for
all three execution modes, per-episode returns kept, 95% CIs by bootstrapping
over episode indices jointly across modes so the pairing is preserved.
--legacy additionally replays the original eval path
(model.predict(deterministic=True) + unseeded resets) so the new mode-execution
number can be reconciled against the R_det already printed in the paper.

Usage
-----
    # one seed (~10-15 min on GPU for 30 episodes x 3 modes)
    python eval_beta_execution.py --ckpt checkpoints_muscle_beta_seed0/muscle_beta_seed0_final.zip --seed 0

    # all three seeds
    python eval_beta_execution.py --ckpt checkpoints_muscle_beta_seed0/muscle_beta_seed0_final.zip --seed 0
    python eval_beta_execution.py --ckpt checkpoints_muscle_beta_seed1/muscle_beta_seed1_final.zip --seed 1
    python eval_beta_execution.py --ckpt checkpoints_muscle_beta_seed2/muscle_beta_seed2_final.zip --seed 2

    # paper protocol: 100 episodes + legacy reconciliation
    python eval_beta_execution.py --ckpt ... --seed 0 --episodes 100 --legacy

    # cross-seed table + LaTeX row
    python eval_beta_execution.py --aggregate

Output: beta_execution_seed{N}.json
"""
import argparse
import json
import os
import warnings

import numpy as np
import torch as th

warnings.filterwarnings('ignore')

CONTROL_HZ = 250.0          # 1000 Hz sim / frame_skip 4, matches Appendix A
SAT_EPS = 0.05              # paper's 5% saturation threshold
MODES = ('mode', 'mean', 'sample')
MAX_STEPS = 1000            # env truncates at 1000 control steps (4 s @ 250 Hz)

# Paper reference values (Table 1 / Table 2, Filter n=3) for the printed summary
REF = {'R_stoch': 12116.0, 'R_det': 674.0, 'ratio': 0.056, 'sat': 89.0}


# ────────────────────────────────────────────────────────────────────────────
# Policy forward pass
# ────────────────────────────────────────────────────────────────────────────
def get_alpha_beta(model, obs):
    """Forward one observation through the Beta policy -> (alpha, beta) as (D,) tensors."""
    obs_t = th.as_tensor(np.asarray(obs)[None], dtype=th.float32, device=model.device)
    with th.no_grad():
        features = model.policy.extract_features(obs_t)
        if model.policy.share_features_extractor:
            latent_pi, _ = model.policy.mlp_extractor(features)
        else:
            pi_features, _ = features
            latent_pi = model.policy.mlp_extractor.forward_actor(pi_features)
        params = model.policy.action_net(latent_pi)
        model.policy.action_dist.proba_distribution(params)
        alpha = model.policy.action_dist._alpha[0]
        beta = model.policy.action_dist._beta[0]
    return alpha, beta


def select_action(alpha, beta, mode, generator=None):
    """Action rule. 'mode' replicates BetaDistribution.mode() EXACTLY so that
    R_A reproduces the number already in the paper."""
    if mode == 'mode':
        # Boundary rule, replicated EXACTLY from BetaDistribution.mode():
        #   alpha = 1, beta > 1  -> 0            (a genuine boundary mode)
        #   alpha > 1, beta = 1  -> 1            (a genuine boundary mode)
        #   alpha = beta = 1     -> 0/0, and the 1e-3 denom clamp resolves it
        #                           to 0. Beta(1,1) is UNIFORM, so every point
        #                           is a mode; sending it to 0 is an arbitrary
        #                           convention, not the deterministic policy.
        denom = (alpha + beta - 2.0).clamp(min=1e-3)
        a = ((alpha - 1.0) / denom).clamp(0.0, 1.0)
    elif mode == 'mean':
        a = alpha / (alpha + beta)                    # exact E[a], always interior
    elif mode == 'sample':
        d = th.distributions.Beta(alpha, beta)
        a = d.sample()
    else:
        raise ValueError(f'unknown mode: {mode}')
    return a.cpu().numpy().astype(np.float64)


# ────────────────────────────────────────────────────────────────────────────
# Rollouts
# ────────────────────────────────────────────────────────────────────────────
def run_episodes(model, env, n_eps, mode, seed_base, max_steps=MAX_STEPS, verbose=True):
    """Paired evaluation: episode i always resets with seed_base + i."""
    returns, lengths, trajectories = [], [], []
    for i in range(n_eps):
        th.manual_seed(seed_base + i)                 # reproducible Beta sampling
        obs, _ = env.reset(seed=seed_base + i)
        ep_ret, n = 0.0, 0
        ep_actions = []
        done = False
        while not done and n < max_steps:
            alpha, beta = get_alpha_beta(model, obs)
            action = select_action(alpha, beta, mode)
            ep_actions.append(action)
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            ep_ret += float(reward)
            n += 1
        returns.append(ep_ret)
        lengths.append(n)
        trajectories.append(np.asarray(ep_actions))
        if verbose and (i + 1) % 10 == 0:
            print(f'    [{mode}] {i + 1}/{n_eps} episodes, running mean R = {np.mean(returns):.0f}')
    return np.array(returns), np.array(lengths), trajectories


# ────────────────────────────────────────────────────────────────────────────
# Metrics
# ────────────────────────────────────────────────────────────────────────────
def saturation(trajectories, eps=SAT_EPS):
    flat = np.concatenate([t.ravel() for t in trajectories])
    return float(np.mean((flat < eps) | (flat > 1.0 - eps)))


# ────────────────────────────────────────────────────────────────────────────
# Paired statistics (requires identical reset seeds across modes)
# ────────────────────────────────────────────────────────────────────────────
def bootstrap_ci(fn, arrays, n_boot=10000, alpha=0.05, seed=0):
    """Bootstrap over EPISODE INDICES, resampled jointly across modes so the
    pairing is preserved. `arrays` is a list of equal-length per-episode
    vectors; fn maps the resampled tuple to a scalar."""
    arrays = [np.asarray(a) for a in arrays]
    n = len(arrays[0])
    rng = np.random.RandomState(seed)
    stats = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.randint(0, n, size=n)
        stats[i] = fn(*[a[idx] for a in arrays])
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def paired_stats(execution, n_boot=10000):
    """Episode-level paired comparisons. Only valid because all modes were run
    on the same reset seeds."""
    need = [m for m in MODES if m in execution]
    if len(need) < 2:
        return None
    R = {m: np.asarray(execution[m]['rewards']) for m in need}
    L = {m: np.asarray(execution[m]['lengths']) for m in need}
    n = len(R[need[0]])
    if any(len(R[m]) != n for m in need):
        return None

    out = {'n_episodes': int(n), 'n_boot': int(n_boot), 'pairs': {}}
    for a, b in [('mode', 'mean'), ('mode', 'sample'), ('mean', 'sample')]:
        if a not in R or b not in R:
            continue
        d = R[b] - R[a]
        lo, hi = bootstrap_ci(lambda x, y: float(np.mean(y - x)), [R[a], R[b]],
                              n_boot=n_boot)
        out['pairs'][f'{b}_minus_{a}'] = {
            'mean_diff': float(d.mean()),
            'ci95': [lo, hi],
            'n_episodes_better': int(np.sum(d > 0)),
            'frac_episodes_better': float(np.mean(d > 0)),
            'pearson_r': float(np.corrcoef(R[a], R[b])[0, 1]) if n > 2 else None,
        }

    if all(m in R for m in MODES):
        def rec(a, b, c):
            return float((b.mean() - a.mean()) / max(c.mean() - a.mean(), 1e-9))
        lo, hi = bootstrap_ci(rec, [R['mode'], R['mean'], R['sample']], n_boot=n_boot)
        out['recovery'] = {'point': rec(R['mode'], R['mean'], R['sample']),
                           'ci95': [lo, hi]}
        for name, (num, den) in [('ratio_mode_sample', ('mode', 'sample')),
                                 ('ratio_mean_sample', ('mean', 'sample'))]:
            lo, hi = bootstrap_ci(lambda x, y: float(x.mean() / max(y.mean(), 1e-9)),
                                  [R[num], R[den]], n_boot=n_boot)
            out[name] = {'point': float(R[num].mean() / max(R[den].mean(), 1e-9)),
                         'ci95': [lo, hi]}

    out['fall_rate'] = {m: float(np.mean(L[m] < MAX_STEPS)) for m in need}
    out['ep_len_mean'] = {m: float(L[m].mean()) for m in need}
    return out


def run_episodes_legacy(model, env, n_eps, max_steps=MAX_STEPS):
    """Replicates the ORIGINAL eval path (eval_muscle_beta.py): SB3's
    model.predict(deterministic=True) -- which is Beta mode -- and UNSEEDED
    resets. Used only to reconcile the new numbers against the ones already in
    the paper; not part of the reported protocol."""
    returns, lengths, trajectories = [], [], []
    for _ in range(n_eps):
        obs, _ = env.reset()
        ep_ret, n, ep_actions, done = 0.0, 0, [], False
        while not done and n < max_steps:
            with th.no_grad():
                action, _ = model.predict(obs, deterministic=True)
            ep_actions.append(np.asarray(action, dtype=np.float64))
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            ep_ret += float(reward)
            n += 1
        returns.append(ep_ret)
        lengths.append(n)
        trajectories.append(np.asarray(ep_actions))
    return np.array(returns), np.array(lengths), trajectories


def switching_metrics(trajectories, dt=1.0 / CONTROL_HZ, eps=SAT_EPS):
    """Same definitions as measure_switching_freq.py:
       switch      = crossings of the 0.5 midline per second
       sat_to_sat  = transitions between {a<eps} and {a>1-eps} per second
    """
    sw, s2s = [], []
    for traj in trajectories:
        if traj.ndim != 2 or traj.shape[0] < 4:
            continue
        T, D = traj.shape
        for d in range(D):
            x = traj[:, d]
            signs = (x > 0.5).astype(int)
            sw.append(np.sum(np.abs(np.diff(signs))) / (T * dt))
            state = np.where(x < eps, -1, np.where(x > 1.0 - eps, 1, 0))
            nz = state[state != 0]
            n_trans = int(np.sum(np.diff(nz) != 0)) if nz.size > 1 else 0
            s2s.append(n_trans / (T * dt))
    return float(np.mean(sw)) if sw else 0.0, float(np.mean(s2s)) if s2s else 0.0


def floor_diagnostics(model, env, seed, n_states=500):
    """How many dimensions sit at the Chou floor (alpha,beta -> 1)?
    Those are exactly the dimensions whose MODE is degenerate."""
    obs, _ = env.reset(seed=seed)
    A, B = [], []
    rng = np.random.RandomState(seed)
    for _ in range(n_states):
        alpha, beta = get_alpha_beta(model, obs)
        A.append(alpha.cpu().numpy())
        B.append(beta.cpu().numpy())
        act = rng.uniform(0.0, 1.0, size=env.action_space.shape[0])
        obs, _, term, trunc, _ = env.step(act)
        if term or trunc:
            obs, _ = env.reset(seed=seed)
    A, B = np.array(A), np.array(B)
    a_dim, b_dim = A.mean(axis=0), B.mean(axis=0)

    # mode = (a-1)/(a+b-2) degenerates to a BOUND whenever EITHER parameter is at
    # the Chou floor:  a->1 gives mode->0,  b->1 gives mode->1,  both->1 gives 0/0.
    # Requiring both to be floored would badly undercount (typical run: abar~3, bbar~7).
    a_floor = a_dim < 1.05
    b_floor = b_dim < 1.05
    floored = a_floor | b_floor

    denom = np.clip(a_dim + b_dim - 2.0, 1e-3, None)
    mode_dim = np.clip((a_dim - 1.0) / denom, 0.0, 1.0)
    mean_dim = a_dim / (a_dim + b_dim)
    eff_sigma = np.sqrt(a_dim * b_dim / ((a_dim + b_dim) ** 2 * (a_dim + b_dim + 1)))

    def sat(v):
        return (v < SAT_EPS) | (v > 1.0 - SAT_EPS)

    return {
        'n_dims': int(a_dim.size),
        'n_alpha_floored': int(a_floor.sum()),          # mode -> 0
        'n_beta_floored': int(b_floor.sum()),           # mode -> 1
        'n_both_floored': int((a_floor & b_floor).sum()),  # mode -> 0/0, clamped
        'n_floored_dims': int(floored.sum()),
        'frac_floored': float(floored.mean()),
        'alpha_mean': float(a_dim.mean()), 'alpha_max': float(a_dim.max()),
        'beta_mean': float(b_dim.mean()), 'beta_max': float(b_dim.max()),
        'mode_sat_frac': float(np.mean(sat(mode_dim))),
        'mean_sat_frac': float(np.mean(sat(mean_dim))),
        'mode_sat_frac_floored_only': float(np.mean(sat(mode_dim[floored]))) if floored.any() else None,
        'mode_sat_frac_unfloored_only': float(np.mean(sat(mode_dim[~floored]))) if (~floored).any() else None,
        'log_sigma_eff_mean': float(np.log(eff_sigma).mean()),
        'alpha_per_dim': a_dim.tolist(),
        'beta_per_dim': b_dim.tolist(),
        'mode_per_dim': mode_dim.tolist(),
        'mean_per_dim': mean_dim.tolist(),
    }


# ────────────────────────────────────────────────────────────────────────────
# Aggregate across seeds
# ────────────────────────────────────────────────────────────────────────────
def aggregate(seeds=(0, 1, 2), pattern='beta_execution_seed{}.json'):
    runs = []
    for s in seeds:
        p = pattern.format(s)
        if not os.path.exists(p):
            print(f'  [skip] {p} not found')
            continue
        with open(p) as f:
            runs.append(json.load(f))
    if not runs:
        print('No per-seed JSONs found. Run the per-seed evaluation first.')
        return

    def col(key, sub='R_mean'):
        return np.array([r['execution'][key][sub] for r in runs])

    print(f'\n{"=" * 74}')
    print(f'  Beta execution modes, cross-seed aggregate (n={len(runs)})')
    print(f'{"=" * 74}')
    print(f'  {"Metric":<34}{"mean":>13}{"pop std":>13}{"per-seed":>14}')
    print(f'  {"-" * 72}')
    rows = [
        ('R_A  mode  (alpha-1)/(a+b-2)', col('mode')),
        ('R_B  mean  alpha/(alpha+beta)', col('mean')),
        ('R_C  sample', col('sample')),
    ]
    for name, v in rows:
        per = ' '.join(f'{x:.0f}' for x in v)
        print(f'  {name:<34}{v.mean():>13.0f}{v.std(ddof=0):>13.0f}   {per}')

    rec = (col('mean') - col('mode')) / np.maximum(col('sample') - col('mode'), 1e-9)
    ratio_mode = col('mode') / np.maximum(col('sample'), 1e-9)
    ratio_mean = col('mean') / np.maximum(col('sample'), 1e-9)
    for name, v, fmt in [('Recovery (R_B-R_A)/(R_C-R_A)', rec * 100, '.1f'),
                         ('R_mode / R_sample', ratio_mode, '.3f'),
                         ('R_mean / R_sample', ratio_mean, '.3f')]:
        per = ' '.join(f'{x:{fmt}}' for x in v)
        print(f'  {name:<34}{v.mean():>13{fmt}}{v.std(ddof=0):>13{fmt}}   {per}')

    for m in MODES:
        sat = np.array([r['execution'][m]['saturation'] for r in runs]) * 100
        print(f'  {"Saturation @5% (" + m + ")":<34}{sat.mean():>12.1f}%{sat.std(ddof=0):>12.1f}%')
    for m in MODES:
        s2s = np.array([r['execution'][m]['sat_to_sat_Hz'] for r in runs])
        print(f'  {"Sat-to-sat Hz (" + m + ")":<34}{s2s.mean():>13.1f}{s2s.std(ddof=0):>13.1f}')

    fl = np.array([r['floor_diagnostics']['frac_floored'] for r in runs]) * 100
    print(f'  {"Dims at Chou floor":<34}{fl.mean():>12.1f}%{fl.std(ddof=0):>12.1f}%')

    # per-seed episode-level CIs, when the per-seed runs computed them
    ps = [r.get('paired_stats') for r in runs]
    if any(ps):
        print(f'\n  Per-seed episode-level 95% CIs (bootstrap over episodes):')
        for r, p in zip(runs, ps):
            if not p:
                continue
            bits = []
            if 'recovery' in p:
                lo, hi = p['recovery']['ci95']
                bits.append(f'recovery {p["recovery"]["point"] * 100:.1f}% [{lo * 100:.1f}, {hi * 100:.1f}]')
            if 'ratio_mean_sample' in p:
                lo, hi = p['ratio_mean_sample']['ci95']
                bits.append(f'R_mean/R_sample {p["ratio_mean_sample"]["point"]:.3f} [{lo:.3f}, {hi:.3f}]')
            print(f'    seed {r["seed"]} (n={p["n_episodes"]}): ' + '   '.join(bits))
        for m in MODES:
            fr = [p['fall_rate'].get(m) for p in ps if p and 'fall_rate' in p]
            fr = [x for x in fr if x is not None]
            if fr:
                print(f'    fall rate ({m}): ' + '  '.join(f'{x * 100:.0f}%' for x in fr))

    lg = [r.get('legacy_replication') for r in runs]
    if any(lg):
        print(f'\n  Legacy replication (old eval path) vs new mode execution:')
        for r, l in zip(runs, lg):
            if not l:
                continue
            print(f'    seed {r["seed"]}: legacy {l["R_mean"]:.0f}  '
                  f'new-mode {r["execution"]["mode"]["R_mean"]:.0f}')
        vals = np.array([l['R_mean'] for l in lg if l])
        print(f'    legacy mean = {vals.mean():.0f} +- {vals.std(ddof=0):.0f}   '
              f'(paper Table 1 reports 1071 +- 60)')

    print(f'\n  LaTeX row for the execution table:')
    print(f'  Beta & {col("mode").mean():,.0f} $\\pm$ {col("mode").std(ddof=0):,.0f}'
          f' & {col("mean").mean():,.0f} $\\pm$ {col("mean").std(ddof=0):,.0f}'
          f' & {col("sample").mean():,.0f} $\\pm$ {col("sample").std(ddof=0):,.0f}'
          f' & {rec.mean() * 100:.1f}\\% $\\pm$ {rec.std(ddof=0) * 100:.1f}\\% \\\\')

    print(f'\n  Interpretation:')
    if ratio_mean.mean() > 0.5:
        print(f'    R_mean/R_sample = {ratio_mean.mean():.2f} >> R_mode/R_sample = {ratio_mode.mean():.2f}')
        print(f'    -> Beta\'s "deterministic collapse" is an artifact of using the MODE.')
        print(f'    -> The paper CANNOT claim a parameterization-general deployment failure;')
        print(f'       it must be restated as: the collapse depends on which deterministic')
        print(f'       action you deploy, and the distribution mean recovers it.')
    else:
        print(f'    R_mean/R_sample = {ratio_mean.mean():.2f} is still low.')
        print(f'    -> The collapse survives the mode->mean fix, so the')
        print(f'       parameterization-general claim STRENGTHENS (now with the fair estimator).')


# ────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', type=str, default=None)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--episodes', type=int, default=30)
    ap.add_argument('--c3d', type=str, default=None)
    ap.add_argument('--device', type=str, default='cuda')
    ap.add_argument('--eval_seed_base', type=int, default=10000)
    ap.add_argument('--modes', type=str, default='mode,mean,sample')
    ap.add_argument('--skip_floor', action='store_true')
    ap.add_argument('--n_boot', type=int, default=10000,
                    help='Bootstrap resamples for episode-level CIs (0 to skip)')
    ap.add_argument('--legacy', action='store_true',
                    help='Also replicate the ORIGINAL eval path (model.predict'
                         '(deterministic=True), unseeded resets) to reconcile '
                         'against the R_det already in the paper')
    ap.add_argument('--out', type=str, default=None)
    ap.add_argument('--agg_pattern', type=str, default='beta_execution_seed{}.json',
                    help='Filename pattern used by --aggregate; {} is the seed')
    ap.add_argument('--aggregate', action='store_true',
                    help='Skip evaluation; build the cross-seed table from existing JSONs')
    args = ap.parse_args()

    if args.aggregate:
        aggregate(pattern=args.agg_pattern)
        return
    if args.ckpt is None:
        ap.error('--ckpt is required (or use --aggregate)')

    if args.c3d is None:
        for f in ['02_01.c3d', 'data/02_01.c3d']:
            if os.path.exists(f):
                args.c3d = f
                break

    # Import AFTER arg parsing so --aggregate needs no mujoco/torch env
    from stable_baselines3 import PPO
    from step2_train_muscle_beta import MyoLegMuscleEnvFilter, BetaPolicy, BetaDistribution  # noqa: F401

    print(f'Env: MyoLegMuscleEnvFilter (c3d={args.c3d})')
    env = MyoLegMuscleEnvFilter(c3d_path=args.c3d)
    env.reset(seed=args.seed)

    print(f'Loading {args.ckpt} ...')
    model = PPO.load(args.ckpt, env=env, device=args.device)
    model.policy.set_training_mode(False)

    modes = [m.strip() for m in args.modes.split(',') if m.strip()]
    execution = {}
    for m in modes:
        print(f'\n=== Execution mode: {m} ({args.episodes} episodes, paired seeds) ===')
        R, L, trajs = run_episodes(model, env, args.episodes, m, args.eval_seed_base)
        sw, s2s = switching_metrics(trajs)
        execution[m] = {
            'R_mean': float(R.mean()),
            'R_std': float(R.std(ddof=0)),
            'R_sem': float(R.std(ddof=1) / np.sqrt(len(R))),
            'R_ci95': float(1.96 * R.std(ddof=1) / np.sqrt(len(R))),
            'saturation': saturation(trajs),
            'saturation_1pct': saturation(trajs, eps=0.01),
            'switch_Hz': sw,
            'sat_to_sat_Hz': s2s,
            'ep_len_mean': float(L.mean()),
            'fall_rate': float(np.mean(L < MAX_STEPS)),
            'rewards': R.tolist(),
            'lengths': L.tolist(),
        }

    legacy = None
    if args.legacy:
        print(f'\n=== Legacy replication (old eval path, {args.episodes} episodes) ===')
        print('    model.predict(deterministic=True) + UNSEEDED resets')
        Rl, Ll, tl = run_episodes_legacy(model, env, args.episodes)
        legacy = {
            'R_mean': float(Rl.mean()), 'R_std': float(Rl.std(ddof=0)),
            'saturation': saturation(tl), 'ep_len_mean': float(Ll.mean()),
            'fall_rate': float(np.mean(Ll < MAX_STEPS)), 'rewards': Rl.tolist(),
        }
        print(f'    legacy R_det = {Rl.mean():.0f} +- {Rl.std(ddof=0):.0f}   '
              f'(paper Table 1: 1071 +- 60; verify_table1_output.json: 1020 +- 62)')

    floor = None
    if not args.skip_floor:
        print('\n=== Chou-floor diagnostics (500 states) ===')
        floor = floor_diagnostics(model, env, args.seed)

    paired = paired_stats(execution, n_boot=args.n_boot) if args.n_boot > 0 else None

    out = {
        'label': f'beta_execution_seed{args.seed}',
        'ckpt': args.ckpt,
        'seed': args.seed,
        'n_episodes': args.episodes,
        'eval_seed_base': args.eval_seed_base,
        'paired_seeds': True,
        'control_hz': CONTROL_HZ,
        'sat_threshold': SAT_EPS,
        'max_steps': MAX_STEPS,
        'execution': execution,
        'paired_stats': paired,
        'legacy_replication': legacy,
        'floor_diagnostics': floor,
    }
    if all(m in execution for m in MODES):
        rA = execution['mode']['R_mean']
        rB = execution['mean']['R_mean']
        rC = execution['sample']['R_mean']
        out['recovery'] = float((rB - rA) / max(rC - rA, 1e-9))
        out['ratio_mode_sample'] = float(rA / max(rC, 1e-9))
        out['ratio_mean_sample'] = float(rB / max(rC, 1e-9))

    out_path = args.out or f'beta_execution_seed{args.seed}.json'
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2)

    # ── summary ──
    print(f'\n{"=" * 74}')
    print(f'  Beta seed {args.seed}: three execution modes  |  Filter reference in the last column')
    print(f'{"=" * 74}')
    print(f'  {"":<16}{"A: mode":>13}{"B: mean":>13}{"C: sample":>13}{"Filter (n=3)":>17}')
    print(f'  {"-" * 72}')

    def g(m, k, d=float("nan")):
        return execution[m][k] if m in execution else d

    print(f'  {"Return":<16}{g("mode", "R_mean"):>13.0f}{g("mean", "R_mean"):>13.0f}'
          f'{g("sample", "R_mean"):>13.0f}{REF["R_stoch"]:>17.0f}')
    print(f'  {"Sat @5%":<16}{g("mode", "saturation") * 100:>12.1f}%{g("mean", "saturation") * 100:>12.1f}%'
          f'{g("sample", "saturation") * 100:>12.1f}%{REF["sat"]:>16.1f}%')
    print(f'  {"Sat-to-sat Hz":<16}{g("mode", "sat_to_sat_Hz"):>13.1f}{g("mean", "sat_to_sat_Hz"):>13.1f}'
          f'{g("sample", "sat_to_sat_Hz"):>13.1f}{65.6:>17.1f}')
    print(f'  {"Switch Hz":<16}{g("mode", "switch_Hz"):>13.1f}{g("mean", "switch_Hz"):>13.1f}'
          f'{g("sample", "switch_Hz"):>13.1f}{80.0:>17.1f}')
    if 'recovery' in out:
        print(f'\n  R_mode / R_sample  = {out["ratio_mode_sample"]:.3f}   '
              f'(this is the 0.079 currently in Table 1)')
        print(f'  R_mean / R_sample  = {out["ratio_mean_sample"]:.3f}   '
              f'(the honest deterministic policy)')
        print(f'  Recovery           = {out["recovery"] * 100:.1f}%   '
              f'(same definition as Table 2; Filter 72.8%, Override 120.2%)')

    if paired:
        print(f'\n  Episode-level paired statistics '
              f'(n={paired["n_episodes"]}, {paired["n_boot"]:,} bootstrap resamples)')
        for k, v in paired['pairs'].items():
            lo, hi = v['ci95']
            print(f'    {k:<20} delta = {v["mean_diff"]:+8.0f}  '
                  f'95% CI [{lo:+.0f}, {hi:+.0f}]  '
                  f'better on {v["n_episodes_better"]}/{paired["n_episodes"]} episodes'
                  + (f'  r={v["pearson_r"]:+.2f}' if v['pearson_r'] is not None else ''))
        if 'recovery' in paired:
            lo, hi = paired['recovery']['ci95']
            print(f'    {"recovery":<20} {paired["recovery"]["point"] * 100:8.1f}%  '
                  f'95% CI [{lo * 100:.1f}%, {hi * 100:.1f}%]')
        for k in ('ratio_mode_sample', 'ratio_mean_sample'):
            if k in paired:
                lo, hi = paired[k]['ci95']
                print(f'    {k:<20} {paired[k]["point"]:8.3f}   '
                      f'95% CI [{lo:.3f}, {hi:.3f}]')
        fr = paired['fall_rate']
        print(f'    {"fall rate":<20} '
              + '  '.join(f'{m}={fr[m] * 100:.0f}%' for m in fr))
        el = paired['ep_len_mean']
        print(f'    {"mean ep length":<20} '
              + '  '.join(f'{m}={el[m]:.0f}' for m in el))

    if legacy:
        print(f'\n  Legacy vs new mode execution (both are Beta mode):')
        print(f'    legacy  (unseeded, model.predict) = {legacy["R_mean"]:.0f} '
              f'+- {legacy["R_std"]:.0f},  sat {legacy["saturation"] * 100:.1f}%')
        print(f'    new     (paired seeds, explicit)  = {execution["mode"]["R_mean"]:.0f} '
              f'+- {execution["mode"]["R_std"]:.0f},  '
              f'sat {execution["mode"]["saturation"] * 100:.1f}%')
        print(f'    -> if these agree, the gap to the paper\'s 1071 is the eval')
        print(f'       protocol (episodes / seeds), not the action rule.')

    if floor:
        print(f'\n  Chou floor ({floor["n_floored_dims"]}/{floor["n_dims"]} dims within 1.05 of the floor):')
        print(f'    alpha at floor: {floor["n_alpha_floored"]:>3}  -> mode pinned to 0')
        print(f'    beta  at floor: {floor["n_beta_floored"]:>3}  -> mode pinned to 1')
        print(f'    both  at floor: {floor["n_both_floored"]:>3}  -> mode is 0/0, clamped')
        print(f'    mean alpha={floor["alpha_mean"]:.2f} (max {floor["alpha_max"]:.1f}), '
              f'mean beta={floor["beta_mean"]:.2f} (max {floor["beta_max"]:.1f})')
        print(f'    per-dim mode saturates on {floor["mode_sat_frac"] * 100:.1f}% of dims, '
              f'mean on {floor["mean_sat_frac"] * 100:.1f}%')
        if floor['mode_sat_frac_floored_only'] is not None:
            print(f'    floored dims alone: mode saturates {floor["mode_sat_frac_floored_only"] * 100:.1f}%'
                  f'  |  unfloored dims: '
                  f'{(floor["mode_sat_frac_unfloored_only"] or 0) * 100:.1f}%')
            print(f'    -> this is the mechanism behind det-sat 30.1% > stoch-sat 15.2%')

    print(f'\nSaved: {out_path}')
    env.close()


if __name__ == '__main__':
    main()

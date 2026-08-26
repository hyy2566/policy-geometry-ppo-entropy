#!/usr/bin/env python3
"""
margin_sensitivity.py
=====================
Recomputes the four-cell boundary decomposition at four near-boundary margins,
for both tasks, to show that the reported geometry ordering does not depend on
the 5% analysis threshold used throughout the paper.

    margin m (fraction of the action range)   |y| >= 1 - 2m   u_m = atanh(1 - 2m)
    ------------------------------------------------------------------------
    1.0%                                      0.98            2.2975599251
    2.5%                                      0.95            1.8317808231
    5.0%   (the value used in the paper)      0.90            1.4722194896
    10.0%                                     0.80            1.0986122887

Design decisions
----------------
**The state distribution is held fixed at the canonical on-policy states.** Only
the threshold changes. Scoring at a different state distribution would confound
the threshold question with a distribution question, and would also make the 5%
column disagree with the published tables.

**All three cells are analytic given (mu, sigma); no actions are resampled.**

    P10(m) = E_{s,i} 1( |mu_i(s)| >= u_m )
    P11(m) = E_{s,i} [ Phi((-u_m - mu_i)/sigma_i) + 1 - Phi((u_m - mu_i)/sigma_i) ]
    P01(m) = E_i [ 2 (1 - Phi(u_m / sigma_i)) ]

Resampling would inject Monte-Carlo noise that varies with the threshold and
would make small differences between margins uninterpretable. `log_std` is
state-independent in both tasks, so `P01` does not depend on the donor states at
all and is a per-dimension average.

**One collection pass, four thresholds.** The environment is stepped once per
condition and seed; every threshold is accumulated from the same forward passes.

**Regression test at m = 5%.** The recomputed 5% column is asserted against the
frozen canonical JSONs. A wrong state timing, a wrong normaliser, a swapped
P10/P11, or a sign error in the threshold formula would all break this
immediately. The same idea caught two real defects in the common-state audit.

Primary criterion
-----------------
Only the three primary conditions carry the robustness claim:

    P10: H(u) > no entropy > H(a)      at each margin, per training seed
    P11: H(u) > no entropy > H(a)      at each margin, per training seed

The two mean-penalty controls are reported for context. **No criterion is
attached to the Dog P01 ordering between no entropy and H(a)**: that gap is
0.24 pp and its weight in the paper comes from direction agreement across nine
checkpoints, not from effect size (§41C, §41B).

Usage
-----
    python margin_sensitivity.py --task dog    --dir dog_runs_final3m
    python margin_sensitivity.py --task myoleg --dir .
    python margin_sensitivity.py --report margin_dog.json
"""

import argparse
import glob
import hashlib
import json
import os
from math import erf, sqrt

import numpy as np

PROTOCOL = {'dog': 'dog-margin-sensitivity-v1',
            'myoleg': 'myoleg-margin-sensitivity-v1'}
MARGINS = [0.01, 0.025, 0.05, 0.10]
U_M = {m: float(np.arctanh(1.0 - 2.0 * m)) for m in MARGINS}
REF_MARGIN = 0.05
N_EPISODES = 30
MAX_STEPS = 1000

DOG_CONDITIONS = [
    ('latent',   'latent',   1e-3, 'none',  0.0,          True),
    ('none',     'none',     0.0,  'none',  0.0,          True),
    ('executed', 'executed', 1e-3, 'none',  0.0,          True),
    ('tanh2',    'none',     0.0,  'tanh2', 0.0105263158, False),
    ('l2',       'none',     0.0,  'l2',    0.0012226438, False),
]
MYO_CONDITIONS = [('latent', True), ('none', True), ('executed', True)]
NAME = {'latent': 'H(u)', 'none': 'no entropy', 'executed': 'H(a)',
        'tanh2': 'tanh^2 pen', 'l2': 'pre-tanh L2'}


def sha12(path):
    try:
        with open(path, 'rb') as f:
            return hashlib.sha256(f.read()).hexdigest()[:12]
    except Exception:
        return None


def Phi(x):
    return 0.5 * (1.0 + np.vectorize(erf)(np.asarray(x, dtype=np.float64) / sqrt(2.0)))


def cells(mu, sd):
    """Four-cell decomposition at every margin, from mu (N, A) and sigma (A,)."""
    mu = np.asarray(mu, dtype=np.float64)
    sd = np.asarray(sd, dtype=np.float64)
    out = {}
    for m in MARGINS:
        u = U_M[m]
        p11 = (Phi((-u - mu) / sd) + 1.0 - Phi((u - mu) / sd)).mean() * 100
        p10 = (np.abs(mu) >= u).mean() * 100
        p01 = float((2.0 * (1.0 - Phi(u / sd))).mean() * 100)
        out[f'{m}'] = {'u_m': u, 'P11': float(p11), 'P10': float(p10),
                       'P01': p01, 'interaction': float(p11 - p10 - p01)}
    return out


# ── Dog ─────────────────────────────────────────────────────────────────────
def dog_run(args):
    import torch as th
    import gymnasium as gym
    import ppo_dog_entropy_space as P
    import common_state_dog as CS

    res = {'run_metadata': {
        'protocol': PROTOCOL['dog'], 'margins': MARGINS, 'u_m': U_M,
        'n_episodes': N_EPISODES, 'max_steps': MAX_STEPS,
        'state_distribution': 'canonical on-policy, reset seeds 0..29, one '
                              'pre-action state per action',
        'estimator': 'analytic in (mu, sigma); no action resampling',
        'script_sha256_12': sha12(os.path.abspath(__file__)),
    }, 'provenance': {}, 'cells': {}}

    want = ([x.strip() for x in args.conditions.split(',')] if args.conditions
            else [c[0] for c in DOG_CONDITIONS])
    for label, mode, coef, pen, lam, _ in DOG_CONDITIONS:
        if label not in want:
            continue
        for seed in (0, 1, 2):
            path = CS.ckpt_path(args.dir, label, seed)
            if not os.path.exists(path):
                print(f'  [skip] {os.path.basename(path)}')
                continue
            agent, envs, rec, stats, prov = CS.load_policy(path, th, P, gym,
                                                           label, seed)
            res['provenance'][f'{seed}|{label}'] = prov
            ls = agent.actor_logstd.detach().cpu().numpy().ravel().astype(np.float64)
            sd = np.exp(ls)
            mus = []
            for ep in range(N_EPISODES):
                th.manual_seed(ep)
                rng = np.random.RandomState(ep)
                obs, _ = envs.reset(seed=ep)
                for _ in range(MAX_STEPS):
                    with th.no_grad():
                        mu = agent.actor_mean(
                            th.as_tensor(obs, dtype=th.float32)
                        ).numpy().ravel().astype(np.float64)
                    mus.append(mu)
                    u = mu + sd * rng.randn(mu.size)
                    obs, _, te, tr, _ = envs.step(u[None].astype(np.float32))
                    if bool(np.asarray(te).ravel()[0]) or bool(np.asarray(tr).ravel()[0]):
                        break
            envs.close()
            M = np.asarray(mus)
            if M.shape[0] != N_EPISODES * MAX_STEPS:
                raise SystemExit(f'  {label} seed {seed}: {M.shape[0]} states, '
                                 f'expected {N_EPISODES * MAX_STEPS}')
            res['cells'][f'{seed}|{label}'] = cells(M, sd)
            c5 = res['cells'][f'{seed}|{label}'][f'{REF_MARGIN}']
            print(f'  {NAME[label]:<12} seed {seed}  states {M.shape}  '
                  f'5%: P11 {c5["P11"]:.2f} P10 {c5["P10"]:.2f} '
                  f'P01 {c5["P01"]:.2f}', flush=True)
    return res


# ── MyoLeg ──────────────────────────────────────────────────────────────────
MYO_CKPT = {
    'latent': [r'checkpoints_muscle_tanhenv_seed0\muscle_tanhenv_seed0_final.zip',
               r'checkpoints_muscle_tanhenv_seed1\muscle_tanhenv_seed1_final.zip',
               r'checkpoints_muscle_tanhenv_seed2\muscle_tanhenv_seed2_final.zip'],
    'none': [r'checkpoints_tanh_noent_seed0_cont\muscle_tanhenv_seed0_final.zip',
             r'checkpoints_tanh_noent_seed1\muscle_tanhenv_seed1_final.zip',
             r'checkpoints_tanh_noent_seed2\muscle_tanhenv_seed2_final.zip'],
    'executed': [r'checkpoints_muscle_tanhHa_seed0_cont\muscle_tanhHa_seed0_final.zip',
                 r'checkpoints_muscle_tanhHa_seed1\muscle_tanhHa_seed1_final.zip',
                 r'checkpoints_muscle_tanhHa_seed2\muscle_tanhHa_seed2_final.zip'],
}


def myoleg_run(args):
    import torch as th
    from stable_baselines3 import PPO
    from step2_train_muscle_tanh_env import MyoLegMuscleEnvTanh
    try:
        import step2_train_muscle_tanh_Ha            # registers the H(a) class
    except Exception:
        pass

    res = {'run_metadata': {
        'protocol': PROTOCOL['myoleg'], 'margins': MARGINS, 'u_m': U_M,
        'n_episodes': N_EPISODES, 'max_steps': MAX_STEPS,
        'state_distribution': 'canonical on-policy, reset seeds 0..29',
        'estimator': 'analytic in (mu, sigma); no action resampling',
        'note': 'MyoLeg uses no observation normalisation',
        'script_sha256_12': sha12(os.path.abspath(__file__)),
    }, 'provenance': {}, 'cells': {}}

    want = ([x.strip() for x in args.conditions.split(',')] if args.conditions
            else [c[0] for c in MYO_CONDITIONS])
    for label, _ in MYO_CONDITIONS:
        if label not in want:
            continue
        for seed, rel in enumerate(MYO_CKPT[label]):
            path = os.path.join(args.dir, rel)
            if not os.path.exists(path):
                print(f'  [skip] {rel}')
                continue
            env = MyoLegMuscleEnvTanh(c3d_path=args.c3d)
            model = PPO.load(path, env=env, device='cpu')
            ec = float(model.ent_coef)
            want_ec = {'latent': 1e-3, 'none': 0.0, 'executed': 1e-3}[label]
            if abs(ec - want_ec) > 1e-12:
                raise SystemExit(f'  {rel}: ent_coef {ec} != {want_ec} for {label}')
            res['provenance'][f'{seed}|{label}'] = {
                'checkpoint': rel, 'checkpoint_sha256_12': sha12(path),
                'num_timesteps': int(model.num_timesteps), 'ent_coef': ec,
                'entropy_class': type(model.policy.action_dist).__name__}
            ls = model.policy.log_std.detach().cpu().numpy().ravel().astype(np.float64)
            sd = np.exp(ls)
            mus = []
            for ep in range(N_EPISODES):
                th.manual_seed(ep)
                rng = np.random.RandomState(ep)
                out = env.reset(seed=ep)
                obs = out[0] if isinstance(out, tuple) else out
                for _ in range(MAX_STEPS):
                    ot, _ = model.policy.obs_to_tensor(obs)
                    with th.no_grad():
                        mu = model.policy.get_distribution(
                            ot).distribution.mean.cpu().numpy().ravel().astype(np.float64)
                    mus.append(mu)
                    u = mu + sd * rng.randn(mu.size)
                    step = env.step(u.astype(np.float32))
                    obs = step[0]
                    if bool(step[2]) or bool(step[3]):
                        break
            env.close()
            M = np.asarray(mus)
            res['cells'][f'{seed}|{label}'] = cells(M, sd)
            res['cells'][f'{seed}|{label}']['n_states'] = int(M.shape[0])
            c5 = res['cells'][f'{seed}|{label}'][f'{REF_MARGIN}']
            print(f'  {NAME[label]:<12} seed {seed}  states {M.shape}  '
                  f'5%: P11 {c5["P11"]:.2f} P10 {c5["P10"]:.2f} '
                  f'P01 {c5["P01"]:.2f}', flush=True)
    return res


# ── regression test and report ──────────────────────────────────────────────
def regression_check(res, task, datadir, tol):
    """Assert the recomputed 5% column against the frozen canonical JSONs."""
    ref = {}
    if task == 'dog':
        for f in glob.glob(os.path.join(datadir, 'dogeval_*.json')):
            d = json.load(open(f))
            lab = d['run_metadata']['label']
            if '_at' in lab:
                continue
            pen = d['run_metadata'].get('mean_penalty', 'none')
            key = pen if pen != 'none' else d['run_metadata']['entropy_mode']
            ss = d['stochastic']['same_state']
            ref[f'{d["run_metadata"]["train_seed"]}|{key}'] = (ss['P11'], ss['P10'])
    else:
        for f in glob.glob(os.path.join(datadir, 'tanh_eval_*_145M*.json')):
            d = json.load(open(f))
            lab = d['run_metadata']['label']
            key = {'Hu': 'latent', 'noent': 'none', 'Ha': 'executed'}.get(
                lab.split('_')[0])
            seed = 0 if not lab.endswith(('s1', 's2')) else int(lab[-1])
            ss = d['stochastic']['same_state']
            if key:
                ref[f'{seed}|{key}'] = (ss['sat_expected_prob'], ss['sat_mean_action'])

    print(f'\n  regression check at m = {REF_MARGIN:.0%} against the frozen canonical '
          f'values (tolerance {tol} pp)')
    bad = []
    for k, c in res['cells'].items():
        if k not in ref:
            continue
        got = c[f'{REF_MARGIN}']
        for i, nm in ((0, 'P11'), (1, 'P10')):
            d = got[nm] - ref[k][i]
            flag = 'OK ' if abs(d) <= tol else 'FAIL'
            if abs(d) > tol:
                bad.append((k, nm, got[nm], ref[k][i]))
            print(f'    {flag} {k:<14}{nm}  recomputed {got[nm]:>7.3f}  '
                  f'canonical {ref[k][i]:>7.3f}  {d:+.4f} pp')
    if bad:
        raise SystemExit('\n  Regression check FAILED. The margin results must not '
                         'be used until the 5% column reproduces the frozen values.')
    if not ref:
        print('    (no reference JSONs found; check skipped)')


def report(res):
    cells_ = res['cells']
    labels = [l for l in ('latent', 'none', 'executed', 'tanh2', 'l2')
              if any(k.endswith('|' + l) for k in cells_)]
    seeds = sorted({k.split('|')[0] for k in cells_})

    print(f'\n  four-cell decomposition by near-boundary margin, '
          f'mean ± sample SD over {len(seeds)} training seeds')
    print(f'  {"margin":<9}{"u_m":>8}{"condition":<14}{"P11":>16}{"P10":>16}{"P01":>16}')
    for m in MARGINS:
        for l in labels:
            v = [cells_[f'{s}|{l}'][f'{m}'] for s in seeds if f'{s}|{l}' in cells_]
            if not v:
                continue
            g = lambda k: np.array([x[k] for x in v])
            row = f'  {m:<9.1%}{U_M[m]:>8.4f}{NAME[l]:<14}'
            for k in ('P11', 'P10', 'P01'):
                a = g(k)
                row += (f'{a.mean():>11.2f} ±{a.std(ddof=1):<4.2f}' if len(a) > 1
                        else f'{a.mean():>11.2f} {"":<5}')
            print(row)
        print()

    tri = [l for l in ('latent', 'none', 'executed') if l in labels]
    if len(tri) == 3:
        print('  primary ordering, H(u) > no entropy > H(a), per margin and seed')
        for metric in ('P10', 'P11'):
            print(f'    {metric}')
            for m in MARGINS:
                h = []
                for s in seeds:
                    ks = [f'{s}|{l}' for l in tri]
                    if not all(k in cells_ for k in ks):
                        continue
                    v = [cells_[k][f'{m}'][metric] for k in ks]
                    h.append(v[0] > v[1] > v[2])
                print(f'      {m:<8.1%}{sum(h)}/{len(h)}')
        print('    No criterion is attached to the P01 ordering: its Dog gap is '
              '0.24 pp and\n    its weight comes from direction agreement, not '
              'effect size.')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', choices=['dog', 'myoleg'], default='dog')
    ap.add_argument('--dir', default='.')
    ap.add_argument('--c3d', default='02_01.c3d')
    ap.add_argument('--conditions', default=None)
    ap.add_argument('--tol', type=float, default=0.05, help='pp, regression check')
    ap.add_argument('--out', default=None)
    ap.add_argument('--report', default=None)
    args = ap.parse_args()

    if args.report:
        report(json.load(open(args.report)))
        return

    res = dog_run(args) if args.task == 'dog' else myoleg_run(args)
    out = args.out or f'margin_{args.task}.json'
    with open(out, 'w') as f:
        json.dump(res, f, indent=2)
    print(f'\n  saved {out}')
    regression_check(res, args.task, args.dir if args.task == 'dog' else '.', args.tol)
    report(res)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""
decompose_clip_boundary.py
==========================
Factorial same-state decomposition of boundary occupancy for the clipped
Gaussian muscle policies (Override / Filter / Symmetric tau).

Why this exists
---------------
The paper attributes the regime to "clipped-Gaussian boundary mass" and
Figure 2A illustrates it with sigma ~ 2.5 at a mean placed at the midpoint of
[0, 1]. On the tanh-H(u) policy at 145M the same-state decomposition showed the
learned mean is NOT at the midpoint: mean |u| = 2.07 against a near-boundary
latent threshold of 1.47, and the mean alone already accounts for 59.1 of the
70.6 percentage points of occupancy. Whether the clipped runs behave the same
way decides how section 4.4 can be written, and nothing in the stored results
answers it.

Attribution order matters
-------------------------
Reporting "the mean explains 84%" would be an artefact of inserting the mean
first and the variance second. With the mean centred, the observed dispersion
alone still produces 51.7% occupancy on the tanh policy; the marginal 11.5 pp
is small only because the mean had already pushed 59.1% past the threshold.
So four cells are reported, not one ratio:

    P11  actual mu, actual sigma      what the policy really does
    P10  actual mu, sigma = 0         mean-only
    P01  centred mu, actual sigma     variance-only
    P00  centred mu, sigma = 0        baseline

plus both marginals and a Shapley split, which is symmetric in the two factors:

    C_mu    = 1/2 [ (P10 - P00) + (P11 - P01) ]
    C_sigma = 1/2 [ (P01 - P00) + (P11 - P10) ]

Two different boundary quantities
---------------------------------
For a = clip(u, 0, 1) these are NOT the same thing and the paper currently
uses one word for both:

    near-boundary occupancy   a <= 0.05 or a >= 0.95, i.e. u <= 0.05 or u >= 0.95
        P = Phi((0.05-mu)/sigma) + 1 - Phi((0.95-mu)/sigma)

    exact atom mass           a == 0 or a == 1, i.e. u <= 0 or u >= 1
        P = Phi((0-mu)/sigma) + 1 - Phi((1-mu)/sigma)

"Clipped-Gaussian boundary mass" should mean the atom mass. Only hard clipping
creates atoms; tanh and Beta never do, however close to a bound they get. Both
are reported separately.

Usage
-----
    python decompose_clip_boundary.py --env_type filter --label filter_seed1 ^
        --ckpt checkpoints_muscle_actdyn_seed1\\muscle_actdyn_seed1_145001160_steps.zip
    python decompose_clip_boundary.py --compare clipdecomp_*.json
"""

import argparse
import glob
import hashlib
import json
import os
import zipfile
from math import erf, sqrt

import numpy as np

PROTOCOL = 'clip-decomp-v1'
SAT_MARGIN = 0.05
LOW, HIGH = 0.0, 1.0
CENTER = 0.5 * (LOW + HIGH)
MAX_STEPS = 1000

ENV_CHOICES = ('filter', 'override', 'symtau')


def sha12(p):
    try:
        with open(p, 'rb') as f:
            return hashlib.sha256(f.read()).hexdigest()[:12]
    except Exception:
        return None


def ckpt_steps(p):
    try:
        with zipfile.ZipFile(p) as z:
            return json.loads(z.read('data').decode('utf-8')).get('num_timesteps')
    except Exception:
        return None


_erf = np.vectorize(erf)


def Phi(x):
    return 0.5 * (1.0 + _erf(np.asarray(x, dtype=np.float64) / sqrt(2.0)))


def p_near(mu, sd):
    """P(a <= 0.05 or a >= 0.95) under u ~ N(mu, sd^2), a = clip(u,0,1)."""
    sd = np.maximum(np.asarray(sd, dtype=np.float64), 1e-12)
    return Phi((LOW + SAT_MARGIN - mu) / sd) + 1.0 - Phi((HIGH - SAT_MARGIN - mu) / sd)


def p_atom(mu, sd):
    """P(a == 0 or a == 1), the probability mass hard clipping turns into
    exact boundary atoms. tanh and Beta produce none of this."""
    sd = np.maximum(np.asarray(sd, dtype=np.float64), 1e-12)
    return Phi((LOW - mu) / sd) + 1.0 - Phi((HIGH - mu) / sd)


def deterministic_hit(mu, kind):
    """sigma -> 0: the action is clip(mu), so occupancy becomes an indicator."""
    a = np.clip(mu, LOW, HIGH)
    if kind == 'near':
        return ((a <= LOW + SAT_MARGIN) | (a >= HIGH - SAT_MARGIN)).astype(np.float64)
    return ((mu <= LOW) | (mu >= HIGH)).astype(np.float64)


def build_env(env_type, c3d):
    if env_type == 'filter':
        from step2_train_muscle_actdyn_seeds import MyoLegMuscleEnvActDyn as E
    elif env_type == 'override':
        from step2_train_muscle_ppo import MyoLegMuscleEnv as E
    elif env_type == 'symtau':
        from step2_train_muscle_symmetric_tau import MyoLegMuscleEnvSymTau as E
    else:
        raise ValueError(env_type)
    return E(c3d_path=c3d)


def collect(model, env, n_episodes, seed_base, th):
    """On-policy stochastic rollout, recording mu and sigma at every visited
    state. Both counterfactuals are then evaluated on those same states."""
    acc = {k: [] for k in ('P11n', 'P10n', 'P01n', 'P11a', 'P10a', 'P01a')}
    mus, R, L = [], [], []
    sd = np.exp(model.policy.log_std.data.cpu().numpy().ravel()).astype(np.float64)

    for ep in range(n_episodes):
        th.manual_seed(seed_base + ep)
        rng = np.random.RandomState(seed_base + ep)
        out = env.reset(seed=seed_base + ep)
        obs = out[0] if isinstance(out, tuple) else out
        ep_r, steps = 0.0, 0
        for _ in range(MAX_STEPS):
            obs_t = th.as_tensor(np.asarray(obs)[None], dtype=th.float32,
                                 device=model.device)
            with th.no_grad():
                dist = model.policy.get_distribution(obs_t)
                d = dist.distribution
                base = getattr(d, 'base_dist', d)
                mu = base.mean.cpu().numpy().ravel().astype(np.float64)
            mus.append(mu)

            acc['P11n'].append(p_near(mu, sd).mean())
            acc['P10n'].append(deterministic_hit(mu, 'near').mean())
            acc['P01n'].append(p_near(np.full_like(mu, CENTER), sd).mean())
            acc['P11a'].append(p_atom(mu, sd).mean())
            acc['P10a'].append(deterministic_hit(mu, 'atom').mean())
            acc['P01a'].append(p_atom(np.full_like(mu, CENTER), sd).mean())

            u = mu + sd * rng.randn(mu.size)
            step = env.step(np.clip(u, LOW, HIGH))
            obs, r = step[0], step[1]
            ep_r += float(r)
            steps += 1
            if bool(step[2]) or bool(step[3]):
                break
        R.append(ep_r)
        L.append(steps)

    M = np.asarray(mus)
    res = {k: float(100.0 * np.mean(v)) for k, v in acc.items()}
    res['P00n'] = res['P00a'] = 0.0
    res['R_mean'] = float(np.mean(R))
    res['length_mean'] = float(np.mean(L))
    res['fall_rate'] = float(np.mean(np.asarray(L) < MAX_STEPS))
    res['n_states'] = int(M.shape[0])
    res['mu_stats'] = {
        'mean': float(M.mean()), 'median': float(np.median(M)),
        'frac_mu_le_0': float((M <= LOW).mean()),
        'frac_mu_interior': float(((M > LOW) & (M < HIGH)).mean()),
        'frac_mu_ge_1': float((M >= HIGH).mean()),
        'frac_mu_le_0p05': float((M <= LOW + SAT_MARGIN).mean()),
        'frac_mu_ge_0p95': float((M >= HIGH - SAT_MARGIN).mean()),
    }
    res['log_std'] = {
        'mean': float(np.log(sd).mean()), 'median': float(np.median(np.log(sd))),
        'q10': float(np.percentile(np.log(sd), 10)),
        'q90': float(np.percentile(np.log(sd), 90)),
        'sigma_geomean': float(np.exp(np.log(sd).mean())),
    }
    for tag, suf in (('near', 'n'), ('atom', 'a')):
        p11, p10, p01 = res[f'P11{suf}'], res[f'P10{suf}'], res[f'P01{suf}']
        cmu = 0.5 * ((p10 - 0.0) + (p11 - p01))
        csd = 0.5 * ((p01 - 0.0) + (p11 - p10))
        tot = cmu + csd
        res[f'decomp_{tag}'] = {
            'P11_actual_mu_actual_sigma': p11,
            'P10_actual_mu_zero_sigma': p10,
            'P01_center_mu_actual_sigma': p01,
            'P00_center_mu_zero_sigma': 0.0,
            'marginal_sigma_given_actual_mu': p11 - p10,
            'marginal_mu_given_actual_sigma': p11 - p01,
            'shapley_mu': cmu, 'shapley_sigma': csd,
            'shapley_mu_share': float(cmu / tot) if tot else None,
            'shapley_sigma_share': float(csd / tot) if tot else None,
        }
    return res


def cmd_compare(paths):
    runs = []
    for p in sorted(set(sum([glob.glob(x) for x in paths], []))):
        with open(p) as f:
            runs.append(json.load(f))
    if not runs:
        print('  nothing matched')
        return
    for tag in ('near', 'atom'):
        title = ('near-boundary occupancy  a<=0.05 or a>=0.95' if tag == 'near'
                 else 'EXACT atom mass  a==0 or a==1  (only hard clipping makes these)')
        print(f'\n  {title}')
        print(f'  {"label":<16}{"P11":>9}{"P10 mean":>10}{"P01 var":>9}'
              f'{"sig|mu":>9}{"mu|sig":>9}{"Shap mu":>9}{"Shap sig":>10}')
        for r in runs:
            d = r[f'decomp_{tag}']
            print(f'  {r["run_metadata"]["label"][:16]:<16}'
                  f'{d["P11_actual_mu_actual_sigma"]:>8.2f}%'
                  f'{d["P10_actual_mu_zero_sigma"]:>9.2f}%'
                  f'{d["P01_center_mu_actual_sigma"]:>8.2f}%'
                  f'{d["marginal_sigma_given_actual_mu"]:>+8.2f}'
                  f'{d["marginal_mu_given_actual_sigma"]:>+9.2f}'
                  f'{d["shapley_mu_share"] * 100:>8.0f}%'
                  f'{d["shapley_sigma_share"] * 100:>9.0f}%')
    print(f'\n  where the policy mean sits')
    print(f'  {"label":<16}{"mu<=0":>9}{"interior":>10}{"mu>=1":>8}'
          f'{"mu<=0.05":>10}{"mu>=0.95":>10}{"sigma":>8}')
    for r in runs:
        m = r['mu_stats']
        print(f'  {r["run_metadata"]["label"][:16]:<16}{m["frac_mu_le_0"] * 100:>8.1f}%'
              f'{m["frac_mu_interior"] * 100:>9.1f}%{m["frac_mu_ge_1"] * 100:>7.1f}%'
              f'{m["frac_mu_le_0p05"] * 100:>9.1f}%{m["frac_mu_ge_0p95"] * 100:>9.1f}%'
              f'{r["log_std"]["sigma_geomean"]:>8.2f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', type=str, default=None)
    ap.add_argument('--env_type', choices=ENV_CHOICES, default='filter')
    ap.add_argument('--label', type=str, default=None)
    ap.add_argument('--n_episodes', type=int, default=30)
    ap.add_argument('--seed_base', type=int, default=0)
    ap.add_argument('--c3d', type=str, default=None)
    ap.add_argument('--device', type=str, default='cuda')
    ap.add_argument('--out', type=str, default=None)
    ap.add_argument('--compare', nargs='+', default=None)
    args = ap.parse_args()

    if args.compare:
        cmd_compare(args.compare)
        return
    if not args.ckpt:
        ap.error('--ckpt required (or --compare)')
    if args.c3d is None:
        for f in ['02_01.c3d', 'data/02_01.c3d']:
            if os.path.exists(f):
                args.c3d = f
                break

    import torch as th
    from stable_baselines3 import PPO
    env = build_env(args.env_type, args.c3d)
    model = PPO.load(args.ckpt, env=env, device=args.device)
    model.policy.set_training_mode(False)

    label = args.label or os.path.basename(args.ckpt)
    print(f'  {label}  ({args.env_type})  {args.ckpt}')
    res = collect(model, env, args.n_episodes, args.seed_base, th)
    res['run_metadata'] = {
        'protocol': PROTOCOL, 'label': label, 'env_type': args.env_type,
        'checkpoint': args.ckpt, 'checkpoint_sha256_12': sha12(args.ckpt),
        'checkpoint_steps': ckpt_steps(args.ckpt),
        'script_sha256_12': sha12(os.path.abspath(__file__)),
        'action_low': LOW, 'action_high': HIGH, 'center_mu': CENTER,
        'saturation_margin_abs': SAT_MARGIN,
        'n_episodes': args.n_episodes, 'reset_seed_base': args.seed_base,
        'max_steps': MAX_STEPS, 'c3d': args.c3d,
    }
    out = args.out or f'clipdecomp_{label}.json'
    with open(out, 'w') as f:
        json.dump(res, f, indent=2)

    for tag, name in (('near', 'near-boundary (<=0.05 or >=0.95)'),
                      ('atom', 'EXACT atoms (a==0 or a==1)')):
        d = res[f'decomp_{tag}']
        print(f'\n  {name}')
        print(f'    P11 actual mu, actual sigma  {d["P11_actual_mu_actual_sigma"]:6.2f}%')
        print(f'    P10 actual mu, sigma=0       {d["P10_actual_mu_zero_sigma"]:6.2f}%')
        print(f'    P01 mu=0.5,   actual sigma   {d["P01_center_mu_actual_sigma"]:6.2f}%')
        print(f'    marginal sigma | actual mu   {d["marginal_sigma_given_actual_mu"]:+6.2f} pp')
        print(f'    marginal mu | actual sigma   {d["marginal_mu_given_actual_sigma"]:+6.2f} pp')
        print(f'    Shapley  mu {d["shapley_mu_share"] * 100:.0f}%   '
              f'sigma {d["shapley_sigma_share"] * 100:.0f}%')
    m = res['mu_stats']
    print(f'\n  policy mean placement: {m["frac_mu_le_0"] * 100:.1f}% at or below 0, '
          f'{m["frac_mu_interior"] * 100:.1f}% interior, {m["frac_mu_ge_1"] * 100:.1f}% at or above 1')
    print(f'  sigma (geometric mean over dims) = {res["log_std"]["sigma_geomean"]:.3f}')
    print(f'  R {res["R_mean"]:.0f}  len {res["length_mean"]:.0f}  '
          f'fall {res["fall_rate"] * 100:.0f}%  states {res["n_states"]:,}')
    print(f'\nSaved: {out}')
    env.close()


if __name__ == '__main__':
    main()

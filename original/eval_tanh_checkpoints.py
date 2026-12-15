#!/usr/bin/env python3
"""
eval_tanh_checkpoints.py
========================
Evaluation for the tanh-squashed runs, which the generic evaluator cannot
handle: the policy acts in a pre-squash latent u in [-10, 10] and the
environment applies a = (tanh(u)+1)/2 inside step(). Measuring saturation on
the raw policy output would use the latent bounds and be meaningless.

The question this is built to answer
------------------------------------
In the H(a) pilot mean log sigma fell from 0 to -0.303 while near-boundary
occupancy ROSE from 13.7% to 19.2%, and mean |u| rose from 0.79 to 0.90. Lower
variance with higher boundary occupancy can only mean the policy MEAN moved
toward the bounds. Those are two different phenomena and a single saturation
number conflates them:

    variance-driven occupancy    sampling noise pushes u into the tails
    mean-driven occupancy        mu itself sits near the bounds

So every state is scored three ways, on the SAME states:

    sat_realized_sample   the action actually taken, a = squash(mu + sigma*eps)
    sat_expected_prob     the analytic probability that a sample lands near a
                          bound, Phi((-u*-mu)/sigma) + 1 - Phi((u*-mu)/sigma)
    sat_mean_action       a = squash(mu), i.e. what the mean alone would do

with u* = atanh(0.9) = 1.472219, the latent threshold corresponding to the
0.05 absolute margin on the executed action.

delta_sat_realized_minus_mean isolates the sampling contribution. It can be
negative: once mu is deep in a tail, noise sometimes pulls actions back toward
the interior.

Closed-loop returns are measured separately for stochastic and deterministic
execution, which visit different states, so those two numbers cannot be used
for the boundary decomposition -- hence the same-state pass.

Double squash
-------------
env.step() squashes internally. The latent u is what gets passed to it. The
executed action is recomputed here only for statistics.

Usage
-----
    python eval_tanh_checkpoints.py --ckpt checkpoints_muscle_tanhenv_seed0\\muscle_tanhenv_seed0_final.zip --label Hu_30M
    python eval_tanh_checkpoints.py --ckpt <...> --label Ha_30M --n_episodes 30
    python eval_tanh_checkpoints.py --compare tanh_eval_*.json
"""

import argparse
import glob
import hashlib
import json
import os
import zipfile

import numpy as np

PROTOCOL = 'tanh-eval-v1'
SAT_MARGIN = 0.05
U_STAR = float(np.arctanh(1.0 - 2.0 * SAT_MARGIN))     # 1.4722194895832204
MAX_STEPS = 1000


def sha12(path):
    try:
        with open(path, 'rb') as f:
            return hashlib.sha256(f.read()).hexdigest()[:12]
    except Exception:
        return None


def ckpt_steps(path):
    try:
        with zipfile.ZipFile(path) as z:
            return json.loads(z.read('data').decode('utf-8')).get('num_timesteps')
    except Exception:
        return None


def norm_cdf(x):
    from math import erf, sqrt
    v = np.asarray(x, dtype=np.float64)
    return 0.5 * (1.0 + np.vectorize(erf)(v / sqrt(2.0)))


def squash(u):
    return 0.5 * (np.tanh(np.clip(np.asarray(u, dtype=np.float64), -10.0, 10.0)) + 1.0)


def near_bound(a, margin=SAT_MARGIN):
    return (a <= margin) | (a >= 1.0 - margin)


def mu_sigma(model, obs, th):
    """Latent mean and per-dim std for one observation."""
    obs_t = th.as_tensor(np.asarray(obs)[None], dtype=th.float32, device=model.device)
    with th.no_grad():
        dist = model.policy.get_distribution(obs_t)
        d = dist.distribution
        base = getattr(d, 'base_dist', d)
        mu = base.mean.cpu().numpy().ravel()
        sd = base.stddev.cpu().numpy().ravel()
    return mu.astype(np.float64), sd.astype(np.float64)


def rollout(model, env, execution, n_episodes, seed_base, th, same_state=False):
    """Closed loop. `execution` is 'stochastic' (u = mu + sigma*eps) or
    'deterministic' (u = mu). The latent u is handed to env.step()."""
    R, L = [], []
    hits = n = 0
    ss = {'realized': [0, 0], 'expected': [0.0, 0], 'mean': [0, 0]}
    abs_u, abs_mu = [], []

    for ep in range(n_episodes):
        th.manual_seed(seed_base + ep)
        rng = np.random.RandomState(seed_base + ep)
        out = env.reset(seed=seed_base + ep)
        obs = out[0] if isinstance(out, tuple) else out
        ep_r, steps = 0.0, 0
        for _ in range(MAX_STEPS):
            mu, sd = mu_sigma(model, obs, th)
            eps = rng.randn(mu.size)
            u = mu + sd * eps if execution == 'stochastic' else mu.copy()
            u = np.clip(u, -10.0, 10.0)
            a = squash(u)
            hits += int(near_bound(a).sum())
            n += int(a.size)
            abs_u.append(float(np.abs(u).mean()))
            abs_mu.append(float(np.abs(mu).mean()))

            if same_state:
                # three scores on the SAME state, so the comparison is not
                # contaminated by the two execution rules visiting different states
                ss['realized'][0] += int(near_bound(squash(mu + sd * eps)).sum())
                ss['realized'][1] += int(mu.size)
                p = norm_cdf((-U_STAR - mu) / sd) + 1.0 - norm_cdf((U_STAR - mu) / sd)
                ss['expected'][0] += float(p.sum())
                ss['expected'][1] += int(mu.size)
                ss['mean'][0] += int(near_bound(squash(mu)).sum())
                ss['mean'][1] += int(mu.size)

            step = env.step(u)
            obs, r = step[0], step[1]
            ep_r += float(r)
            steps += 1
            if bool(step[2]) or bool(step[3]):
                break
        R.append(ep_r)
        L.append(steps)

    R, L = np.asarray(R), np.asarray(L)
    out = {
        'execution': execution, 'n_episodes': int(n_episodes),
        'R_mean': float(R.mean()), 'R_std': float(R.std(ddof=0)),
        'R_sem': float(R.std(ddof=1) / np.sqrt(len(R))) if len(R) > 1 else 0.0,
        'length_mean': float(L.mean()),
        'fall_rate': float(np.mean(L < MAX_STEPS)),
        'sat_closed_loop': float(100.0 * hits / max(n, 1)),
        'mean_abs_u': float(np.mean(abs_u)), 'mean_abs_mu': float(np.mean(abs_mu)),
        'returns': R.tolist(), 'lengths': L.tolist(),
    }
    if same_state:
        r_ = 100.0 * ss['realized'][0] / max(ss['realized'][1], 1)
        e_ = 100.0 * ss['expected'][0] / max(ss['expected'][1], 1)
        m_ = 100.0 * ss['mean'][0] / max(ss['mean'][1], 1)
        out['same_state'] = {
            'sat_realized_sample': r_,
            'sat_expected_prob': e_,
            'sat_mean_action': m_,
            'delta_sat_realized_minus_mean': r_ - m_,
            'delta_sat_expected_minus_mean': e_ - m_,
            'note': 'delta may be negative: with mu deep in a tail, noise can '
                    'pull actions back toward the interior',
        }
    return out


def logstd_stats(model):
    ls = model.policy.log_std.data.cpu().numpy().ravel()
    q10, q50, q90 = np.percentile(ls, [10, 50, 90])
    return {
        'log_std_mean': float(ls.mean()), 'log_std_median': float(q50),
        'log_std_std': float(ls.std()), 'log_std_q10': float(q10),
        'log_std_q90': float(q90), 'log_std_min': float(ls.min()),
        'log_std_max': float(ls.max()),
        'top10_log_std_mean': float(np.sort(ls)[-10:].mean()),
        'log_std_per_dim': ls.tolist(),
    }


def cmd_compare(paths):
    runs = []
    for p in sorted(set(sum([glob.glob(x) for x in paths], []))):
        with open(p) as f:
            runs.append((os.path.basename(p), json.load(f)))
    if not runs:
        print('  nothing matched')
        return
    print(f'\n  {"label":<14}{"steps":>12}{"log_sig":>9}{"med":>8}{"R_stoch":>10}'
          f'{"R_det":>9}{"ratio":>8}{"sat_st":>8}{"sat_det":>9}{"fall_st":>9}')
    for name, r in runs:
        m, s, d = r['run_metadata'], r['stochastic'], r['deterministic']
        v = r['log_std']
        ratio = d['R_mean'] / s['R_mean'] if s['R_mean'] else float('nan')
        print(f'  {m.get("label", name)[:14]:<14}{m.get("checkpoint_steps") or 0:>12,}'
              f'{v["log_std_mean"]:>+9.3f}{v["log_std_median"]:>+8.3f}'
              f'{s["R_mean"]:>10.0f}{d["R_mean"]:>9.0f}{ratio:>8.3f}'
              f'{s["sat_closed_loop"]:>8.2f}{d["sat_closed_loop"]:>9.2f}'
              f'{s["fall_rate"] * 100:>8.0f}%')
    print(f'\n  Same-state boundary decomposition (all three scored on the same '
          f'stochastic-rollout states)')
    print(f'  {"label":<14}{"realized":>11}{"expected":>11}{"mean-only":>12}'
          f'{"realized-mean":>15}')
    for name, r in runs:
        ss = r['stochastic'].get('same_state')
        if not ss:
            continue
        print(f'  {r["run_metadata"].get("label", name)[:14]:<14}'
              f'{ss["sat_realized_sample"]:>10.2f}%{ss["sat_expected_prob"]:>10.2f}%'
              f'{ss["sat_mean_action"]:>11.2f}%'
              f'{ss["delta_sat_realized_minus_mean"]:>+14.2f}pp')
    print(f'\n  mean-only large  -> the policy MEAN sits near the bounds')
    print(f'  realized-mean large -> sampling variance drives the occupancy')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', type=str, default=None)
    ap.add_argument('--label', type=str, default=None)
    ap.add_argument('--condition', type=str, default=None,
                    help='H(u) | H(a) | none  -- recorded in the metadata')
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
    from step2_train_muscle_tanh_env import MyoLegMuscleEnvTanh
    try:                      # registers the custom H(a) policy if present
        import step2_train_muscle_tanh_Ha  # noqa: F401
    except Exception:
        pass

    env = MyoLegMuscleEnvTanh(c3d_path=args.c3d)
    model = PPO.load(args.ckpt, env=env, device=args.device)
    model.policy.set_training_mode(False)

    label = args.label or os.path.basename(args.ckpt)
    print(f'  {label}: {args.ckpt}')
    print(f'  latent threshold u* = atanh(0.9) = {U_STAR:.6f}  '
          f'(executed margin {SAT_MARGIN})')

    res = {
        'run_metadata': {
            'protocol': PROTOCOL, 'label': label,
            'condition': args.condition,
            'checkpoint': args.ckpt, 'checkpoint_sha256_12': sha12(args.ckpt),
            'checkpoint_steps': ckpt_steps(args.ckpt),
            'eval_script_sha256_12': sha12(os.path.abspath(__file__)),
            'action_map': '(tanh(u)+1)/2',
            'latent_action_low': -10.0, 'latent_action_high': 10.0,
            'executed_action_low': 0.0, 'executed_action_high': 1.0,
            'saturation_margin_abs': SAT_MARGIN,
            'latent_boundary_threshold': U_STAR,
            'n_episodes': args.n_episodes, 'reset_seed_base': args.seed_base,
            'torch_seed_per_episode': True, 'max_steps': MAX_STEPS,
            'c3d': args.c3d,
        },
        'log_std': logstd_stats(model),
    }
    print('  stochastic (u = mu + sigma*eps) ...')
    res['stochastic'] = rollout(model, env, 'stochastic', args.n_episodes,
                                args.seed_base, th, same_state=True)
    print('  deterministic (u = mu) ...')
    res['deterministic'] = rollout(model, env, 'deterministic', args.n_episodes,
                                   args.seed_base, th)
    s, d = res['stochastic'], res['deterministic']
    res['ratio_det_over_stoch'] = float(d['R_mean'] / s['R_mean']) if s['R_mean'] else None

    out = args.out or f'tanh_eval_{label}.json'
    with open(out, 'w') as f:
        json.dump(res, f, indent=2)

    v = res['log_std']
    print(f'\n  log_std  mean {v["log_std_mean"]:+.4f}  med {v["log_std_median"]:+.4f}'
          f'  q10/q90 {v["log_std_q10"]:+.3f}/{v["log_std_q90"]:+.3f}'
          f'  top10 {v["top10_log_std_mean"]:+.3f}')
    for k in ('stochastic', 'deterministic'):
        r = res[k]
        print(f'  {k:<14} R {r["R_mean"]:>8.0f} ± {r["R_std"]:<7.0f} '
              f'len {r["length_mean"]:>6.0f}  fall {r["fall_rate"] * 100:>5.0f}%  '
              f'sat {r["sat_closed_loop"]:>6.2f}%  |u| {r["mean_abs_u"]:.2f}  '
              f'|mu| {r["mean_abs_mu"]:.2f}')
    print(f'  ratio det/stoch {res["ratio_det_over_stoch"]:.4f}')
    ss = s['same_state']
    print(f'\n  Same-state decomposition:')
    print(f'    realized sample  {ss["sat_realized_sample"]:>7.2f}%')
    print(f'    expected prob    {ss["sat_expected_prob"]:>7.2f}%   (analytic, '
          f'less noisy than a single draw)')
    print(f'    mean action only {ss["sat_mean_action"]:>7.2f}%')
    print(f'    realized - mean  {ss["delta_sat_realized_minus_mean"]:>+7.2f} pp  '
          f'<- sampling contribution')
    print(f'\nSaved: {out}')
    env.close()


if __name__ == '__main__':
    main()

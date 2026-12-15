#!/usr/bin/env python3
"""
diagnose_mu_sigma_gradients.py
==============================
Splits the PPO gradient on BOTH policy-mean and log-sigma into its surrogate
and entropy parts, on a frozen on-policy buffer, with no optimizer step.

What it is for
--------------
Two claims in the mechanism story are currently inferences, not measurements:

1. "The task surrogate pushes mu(s) out of the action box."
   This was inferred from the no-entropy run: without any entropy term the
   policy mean still ended up at |mu| = 0.861 with 17.05% mean-only boundary
   occupancy. That shows the outcome, not the gradient.

2. "At 145M the executed-action entropy and the task dynamics have reached a
   balance." The training log shows g_logsigma_ent ~ -5.5e-4 (entropy pushing
   variance UP) while mean log sigma stopped falling at -0.573. If that is a
   balance, the surrogate must supply ~ +5.5e-4 in the opposite direction. That
   number has never been measured.

Both become direct measurements here.

Sign convention (same as everywhere else in this project)
---------------------------------------------------------
Gradients are of the LOSS, and the update is theta <- theta - g.

    g_logsigma < 0   ->  the update RAISES sigma
    g_logsigma > 0   ->  the update LOWERS sigma

For the mean, direction only makes sense relative to mu itself, so report

    D_mu = <g_mu, mu>          summed per state over action dims

    D_mu > 0  ->  the update -g_mu opposes mu, i.e. pulls the mean INWARD
    D_mu < 0  ->  the update grows |mu|, i.e. pushes the mean OUTWARD

Analytic expectations, which double as correctness checks
---------------------------------------------------------
    H(u):  dH/dmu = 0 exactly           -> g_mu_ent must be 0 to float precision
           dH/dlog sigma = 1 exactly    -> g_logsigma_ent = -ent_coef
    H(a):  dH/dmu = -2 E[tanh u]        -> g_mu_ent = 2*ent_coef*E[tanh u],
                                            which opposes mu, i.e. inward
    no-entropy: both are identically 0

Why a frozen buffer
-------------------
The surrogate gradient needs observations, the sampled latent actions, the old
log-probabilities and the advantages, with the same normalisation training
used. Recomputing it from mu and sigma alone is not the same object. Nothing is
stepped, so Adam momentum and multi-epoch drift stay out of the measurement.

Usage
-----
    python diagnose_mu_sigma_gradients.py --label Ha_145M --condition "H(a)" ^
        --ckpt checkpoints_muscle_tanhHa_seed0_cont\\muscle_tanhHa_seed0_final.zip
    python diagnose_mu_sigma_gradients.py --compare mugrad_*.json
"""

import argparse
import glob
import hashlib
import json
import os
import zipfile

import numpy as np

PROTOCOL = 'mu-sigma-grad-v1'
TARGET_BUFFER = 2048 * 12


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


def boot_ci(v, n=20000, seed=0):
    v = np.asarray(v, dtype=np.float64)
    if v.size < 2:
        return [float('nan')] * 2
    rng = np.random.RandomState(seed)
    b = np.array([rng.choice(v, v.size, replace=True).mean() for _ in range(n)])
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def run(args):
    import torch as th
    import torch.nn.functional as F
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import SubprocVecEnv
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.buffers import RolloutBuffer
    from stable_baselines3.common.callbacks import ConvertCallback
    from step2_train_muscle_tanh_env import MyoLegMuscleEnvTanh
    try:                       # registers the H(a) policy class if present
        import step2_train_muscle_tanh_Ha  # noqa: F401
    except Exception:
        pass

    def mk(rank):
        # No reset(seed=...) here on purpose. PPO.load -> _setup_model ->
        # set_random_seed(self.seed) re-seeds torch, numpy, the action space AND
        # the VecEnv using the seed stored in the checkpoint, which silently
        # overwrites any seed set at construction time. Two seeding entry points
        # cannot be audited; vec.seed() after load is the single one.
        def _init():
            return Monitor(MyoLegMuscleEnvTanh(c3d_path=args.c3d))
        return _init

    print(f'  building {args.n_envs} envs...')
    vec = SubprocVecEnv([mk(i) for i in range(args.n_envs)])
    model = PPO.load(args.ckpt, env=vec, device=args.device)

    # Override the seed restored from the checkpoint, then seed every RNG that
    # can influence the rollout. Without this every invocation replays the same
    # trajectory: the Gaussian action noise u = mu + sigma*eps is drawn from the
    # global torch generator, which PPO.load has just reset to the training seed.
    import random as _random
    ckpt_seed = getattr(model, 'seed', None)
    model.seed = args.seed_base
    model.set_random_seed(args.seed_base)
    _random.seed(args.seed_base)
    np.random.seed(args.seed_base)
    th.manual_seed(args.seed_base)
    if th.cuda.is_available():
        th.cuda.manual_seed_all(args.seed_base)
    vec.seed(args.seed_base)
    print(f'  seed: checkpoint had {ckpt_seed}, overridden to {args.seed_base}')

    ent_coef = float(model.ent_coef)
    clip_range = model.clip_range(1.0) if callable(model.clip_range) else float(model.clip_range)

    n_steps = args.n_steps or TARGET_BUFFER // args.n_envs
    model.n_steps = n_steps
    model.rollout_buffer = RolloutBuffer(n_steps, model.observation_space,
                                         model.action_space, device=model.device,
                                         gamma=model.gamma, gae_lambda=model.gae_lambda,
                                         n_envs=args.n_envs)
    _, cb = model._setup_learn(total_timesteps=1, callback=None,
                               reset_num_timesteps=False)
    try:
        cb.on_training_start({}, {})
    except Exception:
        cb = ConvertCallback(lambda *a, **k: True)
        cb.init_callback(model)
    # _setup_learn resets the envs; re-seed defensively so the sampling stream
    # that follows is a function of seed_base only
    _random.seed(args.seed_base + 1)
    np.random.seed(args.seed_base + 1)
    th.manual_seed(args.seed_base + 1)
    if th.cuda.is_available():
        th.cuda.manual_seed_all(args.seed_base + 1)

    if args.warmup_steps:
        wb = RolloutBuffer(args.warmup_steps, model.observation_space,
                           model.action_space, device=model.device,
                           gamma=model.gamma, gae_lambda=model.gae_lambda,
                           n_envs=args.n_envs)
        print(f'  warmup {args.warmup_steps} x {args.n_envs} (discarded)...')
        model.collect_rollouts(model.env, cb, wb, n_rollout_steps=args.warmup_steps)
    print(f'  collecting {n_steps} x {args.n_envs} = {n_steps * args.n_envs:,} steps...')
    model.collect_rollouts(model.env, cb, model.rollout_buffer, n_rollout_steps=n_steps)

    # Fingerprint the collected buffer. Ten runs that silently share one rollout
    # look like an extremely stable result rather than a bug, and a t-CI built on
    # them is meaningless.
    _h = hashlib.sha256()
    for arr in (model.rollout_buffer.observations, model.rollout_buffer.actions,
                model.rollout_buffer.advantages, model.rollout_buffer.log_probs):
        _h.update(np.ascontiguousarray(np.asarray(arr)).tobytes())
    buffer_sha = _h.hexdigest()[:12]
    print(f'  buffer_sha256_12 = {buffer_sha}')

    policy = model.policy
    log_std = policy.log_std
    policy.set_training_mode(True)

    acc = {k: [] for k in ('g_ls_surr', 'g_ls_ent', 'g_mu_surr_dot', 'g_mu_ent_dot',
                           'g_mu_surr_norm', 'g_mu_ent_norm', 'cos_ent', 'cos_surr',
                           'inward_ent', 'inward_surr', 'outward_ent', 'outward_surr',
                           'neutral_ent', 'neutral_surr',
                           'pull_ent', 'pull_surr', 'mu_absmean',
                           'dot_ent_outside', 'dot_surr_outside',
                           'dot_ent_inside', 'dot_surr_inside', 'frac_mu_outside')}
    U_STAR = float(np.arctanh(0.9))     # latent threshold for the 0.05 executed margin
    n_mb = 0
    for data in model.rollout_buffer.get(model.batch_size):
        obs = data.observations
        feats = policy.extract_features(obs)
        if policy.share_features_extractor:
            latent_pi, latent_vf = policy.mlp_extractor(feats)
        else:
            pf, vf = feats
            latent_pi = policy.mlp_extractor.forward_actor(pf)
            latent_vf = policy.mlp_extractor.forward_critic(vf)
        mean_actions = policy.action_net(latent_pi)      # this IS mu, differentiable
        dist = policy.action_dist.proba_distribution(mean_actions, log_std)
        log_prob = dist.log_prob(data.actions)
        entropy = dist.entropy()
        values = policy.value_net(latent_vf).flatten()

        adv = data.advantages
        if model.normalize_advantage and len(adv) > 1:
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        ratio = th.exp(log_prob - data.old_log_prob)
        s1, s2 = adv * ratio, adv * th.clamp(ratio, 1 - clip_range, 1 + clip_range)
        L_surr = -th.min(s1, s2).mean()
        L_ent = ent_coef * (-th.mean(-log_prob) if entropy is None else -th.mean(entropy))

        gs = th.autograd.grad(L_surr, [mean_actions, log_std], retain_graph=True,
                              allow_unused=True)
        ge = th.autograd.grad(L_ent, [mean_actions, log_std], retain_graph=False,
                              allow_unused=True)
        z = th.zeros_like(mean_actions)
        gm_s = gs[0] if gs[0] is not None else z
        gm_e = ge[0] if ge[0] is not None else z
        gl_s = gs[1] if gs[1] is not None else th.zeros_like(log_std)
        gl_e = ge[1] if ge[1] is not None else th.zeros_like(log_std)

        with th.no_grad():
            mu = mean_actions.detach()
            # per-state alignment of the gradient with mu; >0 means -g pulls inward
            dot_s = (gm_s * mu).sum(dim=-1)
            dot_e = (gm_e * mu).sum(dim=-1)
            nrm = mu.norm(dim=-1).clamp(min=1e-12)
            acc['g_ls_surr'].append(float(gl_s.mean()))
            acc['g_ls_ent'].append(float(gl_e.mean()))
            acc['g_mu_surr_dot'].append(float(dot_s.mean()))
            acc['g_mu_ent_dot'].append(float(dot_e.mean()))
            acc['g_mu_surr_norm'].append(float(gm_s.norm(dim=-1).mean()))
            acc['g_mu_ent_norm'].append(float(gm_e.norm(dim=-1).mean()))
            acc['cos_surr'].append(float((dot_s / (gm_s.norm(dim=-1).clamp(min=1e-12) * nrm)).mean()))
            acc['cos_ent'].append(float((dot_e / (gm_e.norm(dim=-1).clamp(min=1e-12) * nrm)).mean()))
            # three-way, per element. A zero gradient is NEUTRAL, not outward:
            # reporting only (g*mu > 0) makes an exactly zero entropy force on mu
            # print as '0% inward', which reads like an outward force.
            for tag, gg in (('ent', gm_e), ('surr', gm_s)):
                prod = gg * mu
                acc[f'inward_{tag}'].append(float((prod > 0).float().mean()))
                acc[f'outward_{tag}'].append(float((prod < 0).float().mean()))
                acc[f'neutral_{tag}'].append(float((prod == 0).float().mean()))
                # scale-free pull rate: <g,mu>/|mu|^2 has units of 1/step and is
                # comparable across conditions with very different |mu|
                acc[f'pull_{tag}'].append(float(((gg * mu).sum(dim=-1) /
                                                 (mu.pow(2).sum(dim=-1) + 1e-12)).mean()))
                # does the force differ where the mean is already past the bound?
                out_m = (mu.abs() > U_STAR).float()
                in_m = 1.0 - out_m
                acc[f'dot_{tag}_outside'].append(float((prod * out_m).sum() /
                                                       out_m.sum().clamp(min=1.0)))
                acc[f'dot_{tag}_inside'].append(float((prod * in_m).sum() /
                                                      in_m.sum().clamp(min=1.0)))
            acc['frac_mu_outside'].append(float((mu.abs() > U_STAR).float().mean()))
            acc['mu_absmean'].append(float(mu.abs().mean()))
        n_mb += 1
        if args.max_minibatches and n_mb >= args.max_minibatches:
            break

    policy.set_training_mode(False)
    out = {k: {'mean': float(np.mean(v)), 'sd': float(np.std(v, ddof=1)),
               'ci95': boot_ci(v)} for k, v in acc.items()}
    out['n_minibatches'] = n_mb
    out['ent_coef'] = ent_coef
    out['analytic_g_logsigma_ent_if_Hu'] = -ent_coef
    ls = log_std.data.cpu().numpy().ravel()
    out['log_std'] = {'mean': float(ls.mean()), 'median': float(np.median(ls)),
                      'max': float(ls.max()), 'min': float(ls.min()),
                      'dims_gt_0': int((ls > 0).sum())}
    net_ls = out['g_ls_surr']['mean'] + out['g_ls_ent']['mean']
    out['g_logsigma_net'] = net_ls
    out['run_metadata'] = {
        'protocol': PROTOCOL, 'label': args.label, 'condition': args.condition,
        'checkpoint': args.ckpt, 'checkpoint_sha256_12': sha12(args.ckpt),
        'checkpoint_steps': ckpt_steps(args.ckpt),
        'script_sha256_12': sha12(os.path.abspath(__file__)),
        'n_envs': args.n_envs, 'n_steps': n_steps,
        'buffer': n_steps * args.n_envs, 'warmup_steps': args.warmup_steps,
        'batch_size': int(model.batch_size), 'seed_base': args.seed_base,
        'optimizer_stepped': False, 'c3d': args.c3d,
        'buffer_sha256_12': buffer_sha,
        'checkpoint_seed_overridden_to': args.seed_base,
    }
    o = args.out or f'mugrad_{args.label}.json'
    with open(o, 'w') as f:
        json.dump(out, f, indent=2)

    print(f'\n  {args.label}   ent_coef = {ent_coef}   log_std mean {ls.mean():+.4f}'
          f'   dims>0 {int((ls > 0).sum())}/80')
    print(f'\n  gradient on log sigma   (negative RAISES sigma)')
    print(f'    entropy    {out["g_ls_ent"]["mean"]:+.4e}   '
          f'CI [{out["g_ls_ent"]["ci95"][0]:+.2e}, {out["g_ls_ent"]["ci95"][1]:+.2e}]'
          f'   analytic if H(u): {-ent_coef:+.4e}')
    print(f'    surrogate  {out["g_ls_surr"]["mean"]:+.4e}   '
          f'CI [{out["g_ls_surr"]["ci95"][0]:+.2e}, {out["g_ls_surr"]["ci95"][1]:+.2e}]')
    print(f'    net        {net_ls:+.4e}   '
          f'{"-> sigma pushed UP" if net_ls < 0 else "-> sigma pushed DOWN"}')
    print(f'\n  gradient on mu   (<g, mu> > 0 means the update pulls the mean INWARD)')
    print(f'    {"":<11}{"<g,mu>":>12}{"pull rate":>12}{"cos":>8}'
          f'{"in":>7}{"out":>7}{"zero":>7}')
    for tag, key in (('entropy', 'ent'), ('surrogate', 'surr')):
        print(f'    {tag:<11}{out[f"g_mu_{key}_dot"]["mean"]:>+12.3e}'
              f'{out[f"pull_{key}"]["mean"]:>+12.3e}'
              f'{out[f"cos_{key}"]["mean"]:>+8.3f}'
              f'{out[f"inward_{key}"]["mean"] * 100:>6.1f}%'
              f'{out[f"outward_{key}"]["mean"] * 100:>6.1f}%'
              f'{out[f"neutral_{key}"]["mean"] * 100:>6.1f}%')
    print(f'    mean |mu| = {out["mu_absmean"]["mean"]:.4f}   '
          f'{out["frac_mu_outside"]["mean"] * 100:.1f}% of dims have |mu| > {U_STAR:.3f}')
    print(f'    {"":<11}{"<g,mu> where |mu|>u*":>24}{"where |mu|<=u*":>18}')
    for tag, key in (('entropy', 'ent'), ('surrogate', 'surr')):
        print(f'    {tag:<11}{out[f"dot_{key}_outside"]["mean"]:>+24.3e}'
              f'{out[f"dot_{key}_inside"]["mean"]:>+18.3e}')
    print(f'    a zero entropy force reads as 100% "zero", not as outward')
    print(f'\nSaved: {o}')
    vec.close()


def cmd_compare(paths):
    runs = []
    for p in sorted(set(sum([glob.glob(x) for x in paths], []))):
        with open(p) as f:
            runs.append(json.load(f))
    if not runs:
        print('  nothing matched')
        return
    print(f'\n  gradient on log sigma  (negative raises sigma)')
    print(f'  {"label":<14}{"ent_coef":>10}{"log_std":>9}{"g_ent":>13}{"g_surr":>13}'
          f'{"net":>13}')
    for r in runs:
        m = r['run_metadata']
        print(f'  {m["label"][:14]:<14}{r["ent_coef"]:>10.4f}'
              f'{r["log_std"]["mean"]:>+9.3f}{r["g_ls_ent"]["mean"]:>+13.3e}'
              f'{r["g_ls_surr"]["mean"]:>+13.3e}{r["g_logsigma_net"]:>+13.3e}')
    print(f'\n  gradient on mu  (<g,mu> > 0 = update pulls inward; pull rate is'
          f' <g,mu>/|mu|^2, scale-free)')
    print(f'  {"label":<13}{"pull_ent":>12}{"in/out/0":>17}{"pull_surr":>12}'
          f'{"in/out/0":>17}{"|mu|":>8}')
    for r in runs:
        f = lambda t: (f'{r[f"inward_{t}"]["mean"] * 100:.0f}/'
                       f'{r[f"outward_{t}"]["mean"] * 100:.0f}/'
                       f'{r[f"neutral_{t}"]["mean"] * 100:.0f}')
        print(f'  {r["run_metadata"]["label"][:13]:<13}{r["pull_ent"]["mean"]:>+12.3e}'
              f'{f("ent"):>17}{r["pull_surr"]["mean"]:>+12.3e}{f("surr"):>17}'
              f'{r["mu_absmean"]["mean"]:>8.3f}')
    US = float(np.arctanh(0.9))
    print(f'\n  <g,mu> split by whether the mean is already past u* = {US:.4f}')
    print(f'  {"label":<13}{"ent |mu|>u*":>14}{"ent |mu|<=u*":>15}'
          f'{"surr |mu|>u*":>15}{"surr |mu|<=u*":>16}{"frac out":>10}')
    for r in runs:
        print(f'  {r["run_metadata"]["label"][:13]:<13}'
              f'{r["dot_ent_outside"]["mean"]:>+14.3e}{r["dot_ent_inside"]["mean"]:>+15.3e}'
              f'{r["dot_surr_outside"]["mean"]:>+15.3e}{r["dot_surr_inside"]["mean"]:>+16.3e}'
              f'{r["frac_mu_outside"]["mean"] * 100:>9.1f}%')
    hashes = [r['run_metadata'].get('buffer_sha256_12') for r in runs]
    known = [h for h in hashes if h]
    if len(known) != len(set(known)):
        from collections import Counter
        dup = {h: c for h, c in Counter(known).items() if c > 1}
        print(f'\n  DUPLICATE ROLLOUT BUFFERS')
        for h, c in dup.items():
            labels = [r['run_metadata']['label'] for r in runs
                      if r['run_metadata'].get('buffer_sha256_12') == h]
            print(f'    {h} appears {c}x: {labels}')
        raise RuntimeError(
            'Duplicate rollout buffers: cross-buffer statistics are invalid. '
            'Each run must collect an independent rollout.')
    if known and len(known) < len(runs):
        print(f'\n  {len(runs) - len(known)} run(s) predate buffer fingerprinting; '
              f'independence cannot be verified. Skipping cross-buffer statistics.')
    elif len(runs) > 2:
        print(f'\n  across-buffer summary (buffer is the statistical unit)')
        print(f'  {"quantity":<22}{"mean":>13}{"sd":>12}{"95% CI (t)":>26}')
        tc = {2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 9: 2.262, 10: 2.228,
              14: 2.145, 19: 2.093, 29: 2.045}
        n = len(runs)
        t = tc.get(n - 1, 2.0)
        for key, path in (('g_logsigma_surrogate', ('g_ls_surr', 'mean')),
                          ('g_logsigma_net', ('g_logsigma_net',)),
                          ('pull_surrogate', ('pull_surr', 'mean')),
                          ('pull_entropy', ('pull_ent', 'mean'))):
            v = []
            for r in runs:
                x = r
                for p in path:
                    x = x[p]
                v.append(x)
            v = np.asarray(v, dtype=float)
            sem = v.std(ddof=1) / np.sqrt(n)
            lo, hi = v.mean() - t * sem, v.mean() + t * sem
            flag = '  excludes 0' if (lo > 0 or hi < 0) else '  includes 0'
            print(f'  {key:<22}{v.mean():>+13.3e}{v.std(ddof=1):>12.3e}'
                  f'   [{lo:>+10.3e},{hi:>+10.3e}]{flag}')

    print(f'\n  H(u) should show g_mu_ent = 0 exactly (dH(u)/dmu = 0); that is the')
    print(f'  negative control. A negative <g_surr, mu> means the task gradient is')
    print(f'  pushing the mean OUTWARD.')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', type=str, default=None)
    ap.add_argument('--label', type=str, default=None)
    ap.add_argument('--condition', type=str, default=None)
    ap.add_argument('--c3d', type=str, default=None)
    ap.add_argument('--device', type=str, default='cuda')
    ap.add_argument('--n_envs', type=int, default=3)
    ap.add_argument('--n_steps', type=int, default=0)
    ap.add_argument('--warmup_steps', type=int, default=2048)
    ap.add_argument('--seed_base', type=int, default=777)
    ap.add_argument('--max_minibatches', type=int, default=0)
    ap.add_argument('--out', type=str, default=None)
    ap.add_argument('--compare', nargs='+', default=None)
    args = ap.parse_args()
    if args.compare:
        cmd_compare(args.compare)
        return
    if not args.ckpt:
        ap.error('--ckpt required (or --compare)')
    if args.label is None:
        args.label = os.path.basename(args.ckpt)
    if args.c3d is None:
        for f in ['02_01.c3d', 'data/02_01.c3d']:
            if os.path.exists(f):
                args.c3d = f
                break
    run(args)


if __name__ == '__main__':
    main()

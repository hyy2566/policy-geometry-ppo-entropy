#!/usr/bin/env python3
"""
diagnose_dog_mu_sigma_gradients.py
==================================
Frozen-buffer decomposition of the PPO gradient on log sigma and on the policy
mean, for the mature DMC dog-stand checkpoints produced by
`ppo_dog_entropy_space.py`.

The question this answers
-------------------------
The same latent-entropy objective produced opposite absolute variance trends in
the two tasks:

    MyoLeg 145M  log sigma  +0.884 +- 0.050   rising
    Dog    3M    log sigma  -0.164 +- 0.113   falling, but 1.148 nat above
                                              no entropy (a 3.15x ratio in sigma)

The measured MyoLeg decomposition was `g_surr ~ +6.1e-4` against a constant
`g_ent = -1.0e-3`, giving `g_net ~ -3.9e-4` and hence a rising sigma. If the
mature Dog policy gives `g_surr > 1e-3`, then `g_net > 0` and sigma falls, and
the two apparently contradictory trends collapse into one equation:

    g_logsigma_total = g_surrogate + g_entropy-space

That attribution is currently an inference. This script measures it.

Design
------
**Every buffer is an independent replicate of the same frozen policy.** For each
buffer the script reloads the checkpoint from disk, restores the saved
observation and reward normaliser statistics, seeds a fresh environment and a
fresh policy-sampling RNG, collects one complete on-policy rollout, computes GAE
exactly as CleanRL does, and then evaluates gradients **without stepping the
optimizer**. Normaliser state is never carried from one buffer to the next: ten
buffers must be ten draws from the same mature policy, not a chain.

At the checkpoint parameters the mathematical PPO ratio is identically 1.
The frozen local gradient therefore uses an exact local ratio
`exp(new_logprob - new_logprob.detach())`: the denominator is the same policy
held constant, so the value is exactly one while the numerator retains its
gradient. The log-probability stored during rollout is still checked separately.
Because rollout inference uses batch size 1 while gradient replay uses minibatches,
float32 GEMV/GEMM roundoff can make the stored/recomputed ratio differ from one
by a few 1e-4 when some sigma dimensions are very small; that replay mismatch is
audited but is not injected into the local gradient.

Three gradients are taken separately, all as LOSS gradients with the update
`theta <- theta - g`:

    surrogate   L_surr = PPO clipped objective            -> g_logsigma_surr
    entropy     L_ent  = -ent_coef * H                    -> g_logsigma_ent
    net actor   L_surr + L_ent                            -> g_logsigma_net

The value loss is excluded. It cannot reach `actor_logstd` in this architecture,
but excluding it explicitly keeps the decomposition semantically clean.

Sign convention, identical to the MyoLeg tooling
------------------------------------------------
    g_logsigma < 0   the update RAISES sigma
    g_logsigma > 0   the update LOWERS sigma
    D_mu = <g_mu, mu> > 0   the update -g opposes mu, i.e. pulls the mean INWARD

Built-in correctness checks
---------------------------
    latent    dH(u)/dlog sigma = 1 exactly  ->  g_logsigma_ent = -ent_coef on
              every dimension, zero variance across dims and across buffers
              dH(u)/dmu = 0 exactly         ->  g_mu_ent identically zero
    none      both entropy gradients identically zero
These are asserted, not merely printed. If they fail the decomposition is wrong
and the surrogate numbers must not be used.

Statistical unit
----------------
**The rollout buffer.** Each buffer contains 32 minibatches x 10 epochs = 320
gradient evaluations, but those are not 320 independent samples. Aggregation is
over buffers: mean, sample SD, t-CI, bootstrap. **The sample size was fixed at
30 buffers per checkpoint before any full-sweep statistic was inspected**;
choosing n after seeing whether an interval spans zero is a sequential design
under which the nominal 95% coverage of an ordinary t-interval no longer holds,
and extending every condition equally removes selective topping-up but not
optional stopping itself. The training seed is the higher,
method-level unit; per-seed buffer means are reported separately and only then
summarised descriptively across the three seeds.

Level C criterion
-----------------
Do not declare the attribution from a point estimate. Compute

    g_net_H(u) = g_surr_H(u) - ent_coef

over the 30 pre-specified independent buffers and inspect its 95% interval:

    CI entirely above 0   the variance-reducing surrogate exceeded the constant
                          latent-entropy pressure at the mature Dog policy
    mean > 0, CI spans 0  consistent with the observed decline, not established
    CI centred on 0       a balance point

Usage
-----
    # one checkpoint
    python diagnose_dog_mu_sigma_gradients.py \\
        --checkpoint dog_runs_final3m/dog_latent_c0.001_s0_3000320_final.pt \\
        --entropy-mode latent --ent-coef 0.001 --n-buffers 30

    # all nine, then the cross-condition table
    python diagnose_dog_mu_sigma_gradients.py --sweep dog_runs_final3m
    python diagnose_dog_mu_sigma_gradients.py --compare doggrad_*.json
"""

import argparse
import glob
import hashlib
import json
import os
import random
import time

import numpy as np

PROTOCOL = 'dog-grad-v1'
EXPECTED_TRAIN_PROTOCOL = 'dog-entropy-space-v1'
U_STAR = float(np.arctanh(0.9))

_T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
         8: 2.306, 9: 2.262, 10: 2.228, 12: 2.179, 15: 2.131, 20: 2.086,
         25: 2.060, 29: 2.045, 30: 2.042, 40: 2.021, 60: 2.000}


def t975(df):
    """Two-sided 95% t critical value. At n=10 buffers df=9 gives 2.262; using
    1.96 there would overstate the evidence."""
    if df <= 0:
        return float('nan')
    ks = sorted(_T975)
    if df >= ks[-1]:
        return 1.960
    for a, b in zip(ks, ks[1:]):
        if a <= df <= b:
            if df == a:
                return _T975[a]
            w = (df - a) / (b - a)
            return _T975[a] * (1 - w) + _T975[b] * w
    return _T975[ks[0]]


def buffer_stats(v, n_boot=20000, seed=0):
    """Statistics with the rollout buffer as the unit."""
    v = np.asarray(v, dtype=np.float64)
    n = v.size
    out = {'n': int(n), 'mean': float(v.mean()), 'values': v.tolist()}
    if n < 2:
        return out
    sd = v.std(ddof=1)
    sem = sd / np.sqrt(n)
    tc = t975(n - 1)
    lo, hi = v.mean() - tc * sem, v.mean() + tc * sem
    rng = np.random.RandomState(seed)
    bs = np.array([rng.choice(v, n, replace=True).mean() for _ in range(n_boot)])
    out.update({'sd': float(sd), 'sem': float(sem), 't_crit': float(tc),
                'ci95': [float(lo), float(hi)],
                'bootstrap_ci95': [float(np.percentile(bs, 2.5)),
                                   float(np.percentile(bs, 97.5))],
                'excludes_zero': bool(lo > 0 or hi < 0),
                'frac_positive': float(np.mean(v > 0))})
    return out


def sha12(p):
    try:
        with open(p, 'rb') as f:
            return hashlib.sha256(f.read()).hexdigest()[:12]
    except Exception:
        return None


# ────────────────────────────────────────────────────────────────────────────
def collect_one_buffer(ckpt_path, args, buf_seed, th):
    """Reload the checkpoint, restore normalisers, collect one rollout, and
    evaluate gradients at the frozen parameters."""
    import torch.nn.functional as F
    import gymnasium as gym
    import ppo_dog_entropy_space as P

    blob = th.load(ckpt_path, map_location='cpu', weights_only=False)
    ck_args = blob.get('args', {})

    # ---- provenance checks: never infer the condition from the filename ----
    if blob.get('protocol') != EXPECTED_TRAIN_PROTOCOL:
        raise SystemExit(f'checkpoint protocol {blob.get("protocol")!r} != '
                         f'{EXPECTED_TRAIN_PROTOCOL!r}')
    if ck_args.get('entropy_mode') != args.entropy_mode:
        raise SystemExit(f'--entropy-mode {args.entropy_mode} but the checkpoint '
                         f'was trained with {ck_args.get("entropy_mode")}')
    if abs(float(ck_args.get('ent_coef', -1)) - args.ent_coef) > 1e-12:
        raise SystemExit(f'--ent-coef {args.ent_coef} but the checkpoint was '
                         f'trained with {ck_args.get("ent_coef")}')
    if args.expect_steps and int(blob.get('global_step', -1)) != args.expect_steps:
        raise SystemExit(f'checkpoint global_step {blob.get("global_step")} != '
                         f'--expect-steps {args.expect_steps}')

    # ---- fresh env and fresh RNG for this buffer ----
    random.seed(buf_seed)
    np.random.seed(buf_seed)
    th.manual_seed(buf_seed)
    if th.cuda.is_available():
        th.cuda.manual_seed_all(buf_seed)

    envs = gym.vector.SyncVectorEnv(
        [P.make_env(ck_args.get('env_id', 'dm_control/dog-stand-v0'), 0, False,
                    'grad', ck_args.get('gamma', 0.99))])
    # Restore the training-time normaliser statistics. Without this the policy
    # is fed observations normalised by statistics that restart from zero.
    if blob.get('normalizer'):
        P.restore_normalizer_state(envs, blob['normalizer'],
                                   freeze=args.freeze_obs_norm)

    def _rms_counts():
        """Running-statistic counts, to verify that freezing actually took
        effect on this Gymnasium version rather than merely being requested."""
        o = P._find_wrapper(envs.envs[0], 'NormalizeObservation')
        r = P._find_wrapper(envs.envs[0], 'NormalizeReward')
        return (float(o.obs_rms.count) if o is not None and hasattr(o, 'obs_rms') else None,
                float(r.return_rms.count) if r is not None and hasattr(r, 'return_rms') else None)

    obs_count_before, rew_count_before = _rms_counts()

    device = th.device('cuda' if th.cuda.is_available() and args.device == 'cuda' else 'cpu')
    Agent = P.build_agent_class()
    agent = Agent(envs, entropy_mode=args.entropy_mode,
                  entropy_samples=int(ck_args.get('entropy_samples', 4))).to(device)
    agent.load_state_dict(blob['agent'])
    for p_ in agent.parameters():
        p_.requires_grad_(True)

    n_steps = args.buffer_steps
    obs_b = th.zeros((n_steps, 1) + envs.single_observation_space.shape).to(device)
    act_b = th.zeros((n_steps, 1) + envs.single_action_space.shape).to(device)
    lp_b = th.zeros((n_steps, 1)).to(device)
    rew_b = th.zeros((n_steps, 1)).to(device)
    done_b = th.zeros((n_steps, 1)).to(device)
    val_b = th.zeros((n_steps, 1)).to(device)

    next_obs, _ = envs.reset(seed=buf_seed)
    next_obs = th.Tensor(next_obs).to(device)
    next_done = th.zeros(1).to(device)

    for t in range(n_steps):
        obs_b[t] = next_obs
        done_b[t] = next_done
        with th.no_grad():
            a, lp, _, v = agent.get_action_and_value(next_obs)
            val_b[t] = v.flatten()
        act_b[t] = a
        lp_b[t] = lp
        nobs, r, term, trunc, _ = envs.step(a.cpu().numpy())
        rew_b[t] = th.tensor(r).to(device).view(-1)
        next_obs = th.Tensor(nobs).to(device)
        next_done = th.Tensor(np.logical_or(term, trunc)).to(device)

    gamma = float(ck_args.get('gamma', 0.99))
    lam = float(ck_args.get('gae_lambda', 0.95))
    with th.no_grad():
        next_value = agent.get_value(next_obs).reshape(1, -1)
        adv = th.zeros_like(rew_b).to(device)
        lastgae = 0
        for t in reversed(range(n_steps)):
            if t == n_steps - 1:
                nnt, nv = 1.0 - next_done, next_value
            else:
                nnt, nv = 1.0 - done_b[t + 1], val_b[t + 1]
            delta = rew_b[t] + gamma * nv * nnt - val_b[t]
            adv[t] = lastgae = delta + gamma * lam * nnt * lastgae

    b_obs = obs_b.reshape((-1,) + envs.single_observation_space.shape)
    b_act = act_b.reshape((-1,) + envs.single_action_space.shape)
    b_lp = lp_b.reshape(-1)
    b_adv = adv.reshape(-1)

    fp = hashlib.sha256()
    for arr in (b_obs, b_act, b_adv, b_lp):
        fp.update(np.ascontiguousarray(arr.detach().cpu().numpy()).tobytes())
    buffer_sha = fp.hexdigest()[:12]

    clip_coef = float(ck_args.get('clip_coef', 0.2))
    norm_adv = bool(ck_args.get('norm_adv', True))
    mb = args.minibatch_size
    logstd = agent.actor_logstd

    acc = {k: [] for k in ('g_ls_surr', 'g_ls_ent', 'g_mu_surr_dot', 'g_mu_ent_dot',
                           'cos_ent', 'cos_surr', 'inward_ent', 'outward_ent',
                           'neutral_ent', 'inward_surr', 'outward_surr',
                           'neutral_surr', 'pull_ent', 'pull_surr', 'mu_absmean',
                           'frac_mu_outside', 'ratio_local_mean',
                           'ratio_replay_mean')}
    # Elementwise audits, accumulated as MAXIMA over every minibatch.
    #
    # Two ratios are deliberately distinguished:
    #   ratio_local  = exp(newlp - newlp.detach()) is the exact mathematical
    #                  ratio at theta == theta_old and is USED in L_surr.
    #   ratio_replay = exp(newlp - lp_old_stored) checks numerical consistency
    #                  with rollout-time log probabilities. It is NOT used in
    #                  L_surr because batch-size-1 rollout vs minibatch replay
    #                  can produce small float32 differences, especially when
    #                  sigma is tiny.
    audit = {'g_ls_ent_perdim_maxdev': 0.0,   # max_i |g_logsigma_i,ent + c_ent|
             'g_mu_ent_elem_absmax': 0.0,     # max_{s,i} |g_mu,ent|
             'g_ls_ent_perdim_absmax': 0.0,   # for the none condition
             'ratio_local_maxdev': 0.0,       # should be bit-exact zero
             'ratio_replay_maxdev': 0.0,      # numerical rollout/replay check
             'actor_identity_maxdev': 0.0}    # |g_actor_direct - (g_surr + g_ent)|
    idx = np.arange(b_obs.shape[0])
    n_mb = 0
    for _ in range(args.epochs):
        np.random.shuffle(idx)
        for s0 in range(0, b_obs.shape[0], mb):
            sel = idx[s0:s0 + mb]
            o, a_, lp_old, ad = b_obs[sel], b_act[sel], b_lp[sel], b_adv[sel]
            mean = agent.actor_mean(o)
            ls = agent.actor_logstd.expand_as(mean)
            dist = th.distributions.Normal(mean, th.exp(ls))
            newlp = dist.log_prob(a_).sum(1)
            ent = agent.entropy_term(dist, mean, ls)

            if norm_adv and len(ad) > 1:
                ad = (ad - ad.mean()) / (ad.std() + 1e-8)
            # Exact local PPO ratio at the frozen checkpoint.  The denominator
            # is the same current policy, detached so it is constant for the
            # derivative.  This makes r(theta_old) == 1 exactly without letting
            # batch-shape float32 roundoff from rollout-time lp_old perturb the
            # local gradient.
            ratio_local = (newlp - newlp.detach()).exp()
            # Separate audit against the log probability actually stored during
            # rollout.  This should remain very close to one but need not be
            # bit-exact because rollout uses batch size 1 and replay uses a
            # minibatch.
            ratio_replay = (newlp.detach() - lp_old).exp()

            L_surr = th.max(
                -ad * ratio_local,
                -ad * th.clamp(ratio_local, 1 - clip_coef, 1 + clip_coef)
            ).mean()
            L_ent = -args.ent_coef * ent.mean()

            gs = th.autograd.grad(L_surr, [mean, logstd], retain_graph=True,
                                  allow_unused=True)
            ge = th.autograd.grad(L_ent, [mean, logstd], retain_graph=True,
                                  allow_unused=True)
            # Third, independent backward of the combined actor objective. The
            # sum identity is linear and therefore trivially true in exact
            # arithmetic, but this script is a mechanism audit: verifying it by
            # a separate autograd pass catches a wrong graph or a stale buffer.
            ga = th.autograd.grad(L_surr + L_ent, [mean, logstd],
                                  retain_graph=False, allow_unused=True)
            z = th.zeros_like(mean)
            gm_s = gs[0] if gs[0] is not None else z
            gm_e = ge[0] if ge[0] is not None else z
            gl_s = gs[1] if gs[1] is not None else th.zeros_like(logstd)
            gl_e = ge[1] if ge[1] is not None else th.zeros_like(logstd)

            gl_a = ga[1] if ga[1] is not None else th.zeros_like(logstd)
            gm_a = ga[0] if ga[0] is not None else z

            with th.no_grad():
                mu = mean.detach()
                nrm = mu.norm(dim=-1).clamp(min=1e-12)
                acc['g_ls_surr'].append(float(gl_s.mean()))
                acc['g_ls_ent'].append(float(gl_e.mean()))
                acc['ratio_local_mean'].append(float(ratio_local.mean()))
                acc['ratio_replay_mean'].append(float(ratio_replay.mean()))

                # ---- elementwise audits ----
                audit['ratio_local_maxdev'] = max(
                    audit['ratio_local_maxdev'],
                    float((ratio_local - 1.0).abs().max()))
                audit['ratio_replay_maxdev'] = max(
                    audit['ratio_replay_maxdev'],
                    float((ratio_replay - 1.0).abs().max()))
                audit['actor_identity_maxdev'] = max(
                    audit['actor_identity_maxdev'],
                    float((gl_a - (gl_s + gl_e)).abs().max()),
                    float((gm_a - (gm_s + gm_e)).abs().max()))
                audit['g_mu_ent_elem_absmax'] = max(
                    audit['g_mu_ent_elem_absmax'], float(gm_e.abs().max()))
                if args.entropy_mode == 'latent':
                    audit['g_ls_ent_perdim_maxdev'] = max(
                        audit['g_ls_ent_perdim_maxdev'],
                        float((gl_e + args.ent_coef).abs().max()))
                audit['g_ls_ent_perdim_absmax'] = max(
                    audit['g_ls_ent_perdim_absmax'], float(gl_e.abs().max()))
                acc['mu_absmean'].append(float(mu.abs().mean()))
                acc['frac_mu_outside'].append(float((mu.abs() > U_STAR).float().mean()))
                for tag, gg in (('ent', gm_e), ('surr', gm_s)):
                    dot = (gg * mu).sum(dim=-1)
                    acc[f'g_mu_{tag}_dot'].append(float(dot.mean()))
                    acc[f'cos_{tag}'].append(
                        float((dot / (gg.norm(dim=-1).clamp(min=1e-12) * nrm)).mean()))
                    acc[f'pull_{tag}'].append(
                        float((dot / (mu.pow(2).sum(dim=-1) + 1e-12)).mean()))
                    prod = gg * mu
                    # Three-way with a neutral tolerance. For H(u) the entropy
                    # mean gradient is analytically exact zero, so `== 0` would
                    # suffice; for H(a) it is a K=4 Monte-Carlo estimate and
                    # near mu = 0 it produces values like 1e-14 that `> 0`
                    # would count as a genuine inward contribution.
                    acc[f'inward_{tag}'].append(
                        float((prod > args.tol_neutral).float().mean()))
                    acc[f'outward_{tag}'].append(
                        float((prod < -args.tol_neutral).float().mean()))
                    acc[f'neutral_{tag}'].append(
                        float((prod.abs() <= args.tol_neutral).float().mean()))
            n_mb += 1

    obs_count_after, rew_count_after = _rms_counts()
    norm_audit = {
        'obs_rms_count_before': obs_count_before,
        'obs_rms_count_after': obs_count_after,
        'reward_rms_count_before': rew_count_before,
        'reward_rms_count_after': rew_count_after,
        'freeze_requested': bool(args.freeze_obs_norm),
    }
    # Setting update_running_mean = False is a request; whether it takes effect
    # depends on the installed Gymnasium version. Verify it, and refuse to emit
    # a gradient JSON that could later be misread as measured on the frozen
    # checkpoint policy.
    if args.freeze_obs_norm and obs_count_before is not None:
        if abs(obs_count_after - obs_count_before) > 1e-9:
            envs.close()
            raise SystemExit(
                f'\n  NormalizeObservation statistics changed although '
                f'--freeze-obs-norm=true\n'
                f'  obs_rms.count {obs_count_before} -> {obs_count_after}\n'
                f'  The freeze helper in ppo_dog_entropy_space.restore_normalizer_state\n'
                f'  does not match this Gymnasium version. Fix it before running the\n'
                f'  full sweep; the gradients would otherwise be measured against a\n'
                f'  drifting observation normalisation.')
    if rew_count_before is not None and rew_count_after is not None:
        if rew_count_after <= rew_count_before:
            envs.close()
            raise SystemExit(
                f'\n  NormalizeReward statistics did not advance during the buffer\n'
                f'  ({rew_count_before} -> {rew_count_after}). The protocol restores the\n'
                f'  saved reward RMS per buffer and lets it update within the buffer\n'
                f'  under training semantics; this suggests the wrapper is inactive.')

    envs.close()
    out = {k: float(np.mean(v)) for k, v in acc.items()}
    out['g_ls_net'] = out['g_ls_surr'] + out['g_ls_ent']
    out['n_minibatches'] = n_mb
    out['buffer_sha256_12'] = buffer_sha
    out['buffer_seed'] = buf_seed
    ls_np = agent.actor_logstd.detach().cpu().numpy().ravel()
    out['log_std_mean'] = float(ls_np.mean())
    out['dims_logstd_gt0'] = int((ls_np > 0).sum())
    out['audit'] = audit
    out['norm_audit'] = norm_audit
    return out, blob


def run(args, th):
    label = args.label or os.path.splitext(os.path.basename(args.checkpoint))[0]
    print(f'\n  {label}   mode={args.entropy_mode}  ent_coef={args.ent_coef}')
    print(f'  {args.checkpoint}  sha {sha12(args.checkpoint)}')
    buffers = []
    for i in range(args.n_buffers):
        seed = args.base_seed + i * 1009
        t0 = time.time()
        b, blob = collect_one_buffer(args.checkpoint, args, seed, th)
        buffers.append(b)
        print(f'    buffer {i + 1:>2}/{args.n_buffers}  seed={seed:<6} '
              f'sha={b["buffer_sha256_12"]}  '
              f'ratio={b["ratio_local_mean"]:.6f}  '
              f'replay={b["ratio_replay_mean"]:.6f}  '
              f'g_ls_surr={b["g_ls_surr"]:+.4e}  g_ls_ent={b["g_ls_ent"]:+.4e}  '
              f'net={b["g_ls_net"]:+.4e}   {time.time() - t0:.0f}s', flush=True)

    shas = [b['buffer_sha256_12'] for b in buffers]
    if len(set(shas)) != len(shas):
        raise SystemExit('DUPLICATE rollout buffers: cross-buffer statistics '
                         'would be invalid.')

    # ---- elementwise correctness assertions ----
    # Every check below is a MAXIMUM over dimensions, states and minibatches.
    # Checking a 38-dimension mean would pass even if individual dimensions were
    # wrong and cancelled.
    A = {k: max(b['audit'][k] for b in buffers) for k in buffers[0]['audit']}
    ok = True

    def _chk(name, val, tol):
        nonlocal ok
        good = val <= tol
        ok = ok and good
        print(f'    {"PASS" if good else "FAIL"}  {name:<44}{val:.3e}  (tol {tol:.0e})')
        return good

    print('    elementwise identity audit, maxima over dims x states x minibatches')
    _chk('max_t |local ratio - 1|', A['ratio_local_maxdev'],
         args.tol_ratio_local)
    _chk('max_t |stored/replayed ratio - 1|', A['ratio_replay_maxdev'],
         args.tol_ratio_replay)
    _chk('|g_actor_direct - (g_surr + g_ent)|', A['actor_identity_maxdev'],
         args.tol_identity)
    if args.entropy_mode == 'latent':
        _chk('max_i |g_logsigma_i,ent + ent_coef|', A['g_ls_ent_perdim_maxdev'],
             args.tol_entropy)
        _chk('max_{s,i} |g_mu,ent|  (dH(u)/dmu = 0)', A['g_mu_ent_elem_absmax'],
             args.tol_zero)
    elif args.entropy_mode == 'none':
        _chk('max_i |g_logsigma_i,ent|  (ent_coef = 0)',
             A['g_ls_ent_perdim_absmax'], args.tol_zero)
        _chk('max_{s,i} |g_mu,ent|', A['g_mu_ent_elem_absmax'], args.tol_zero)
    else:
        print(f'    ----  executed: no analytic zero to assert; '
              f'max_i |g_logsigma_i,ent| = {A["g_ls_ent_perdim_absmax"]:.3e}')
    if not ok:
        raise SystemExit('\n  Identity audit FAILED. The decomposition is wrong and '
                         'the surrogate numbers must not be used.')

    n0, n1 = buffers[0]['norm_audit'], buffers[-1]['norm_audit']
    print(f'    normaliser: obs count {n0["obs_rms_count_before"]} -> '
          f'{n0["obs_rms_count_after"]} (frozen={args.freeze_obs_norm}); '
          f'reward {n0["reward_rms_count_before"]} -> {n0["reward_rms_count_after"]}; '
          f'restored per buffer (last buffer starts at '
          f'{n1["obs_rms_count_before"]})')

    res = {'identity_audit': A, 'run_metadata': {
        'protocol': PROTOCOL, 'label': label, 'entropy_mode': args.entropy_mode,
        'ent_coef': args.ent_coef, 'checkpoint': args.checkpoint,
        'checkpoint_sha256_12': sha12(args.checkpoint),
        'checkpoint_global_step': int(blob.get('global_step', -1)),
        'train_seed': blob.get('args', {}).get('seed'),
        'script_sha256_12': sha12(os.path.abspath(__file__)),
        'n_buffers': args.n_buffers, 'buffer_steps': args.buffer_steps,
        'minibatch_size': args.minibatch_size, 'epochs': args.epochs,
        'base_seed': args.base_seed, 'optimizer_stepped': False,
        'freeze_obs_norm': args.freeze_obs_norm,
        'normalizer_restored_per_buffer': True,
        'tolerances': {'ratio_local': args.tol_ratio_local,
                       'ratio_replay': args.tol_ratio_replay,
                       'identity': args.tol_identity,
                       'entropy': args.tol_entropy, 'zero': args.tol_zero},
    }, 'buffers': buffers}
    for k in ('g_ls_surr', 'g_ls_ent', 'g_ls_net', 'g_mu_ent_dot', 'g_mu_surr_dot',
              'cos_ent', 'cos_surr', 'inward_ent', 'inward_surr', 'pull_ent',
              'pull_surr', 'mu_absmean', 'frac_mu_outside',
              'outward_ent', 'neutral_ent', 'outward_surr', 'neutral_surr'):
        res[k] = buffer_stats([b[k] for b in buffers])

    out = args.output or f'doggrad_{label}.json'
    with open(out, 'w') as f:
        json.dump(res, f, indent=2)

    print(f'\n  log-sigma gradient   (negative RAISES sigma)')
    for k, n in (('g_ls_ent', 'entropy'), ('g_ls_surr', 'surrogate'), ('g_ls_net', 'NET')):
        st = res[k]
        ci = st.get('ci95', [float('nan')] * 2)
        print(f'    {n:<10}{st["mean"]:>+12.4e}  CI [{ci[0]:>+11.4e},{ci[1]:>+11.4e}]'
              f'  {"excludes 0" if st.get("excludes_zero") else "includes 0"}'
              f'  {st.get("frac_positive", 0) * 100:>3.0f}% positive')
    print(f'  mean gradient   (<g,mu> > 0 pulls the mean INWARD; an exactly zero'
          f' force is NEUTRAL, not outward)')
    for tag, n in (('ent', 'entropy'), ('surr', 'surrogate')):
        d, c = res[f'g_mu_{tag}_dot'], res[f'cos_{tag}']
        ci = d.get('ci95', [float('nan')] * 2)
        print(f'    {n:<10}<g,mu> {d["mean"]:>+11.3e}  CI [{ci[0]:>+10.2e},{ci[1]:>+10.2e}]'
              f'   cos {c["mean"]:>+7.4f}   in/out/zero '
              f'{res[f"inward_{tag}"]["mean"] * 100:.1f}/'
              f'{res[f"outward_{tag}"]["mean"] * 100:.1f}/'
              f'{res[f"neutral_{tag}"]["mean"] * 100:.1f}%')
    print(f'  |mu| {res["mu_absmean"]["mean"]:.4f}   '
          f'frac |mu|>u* {res["frac_mu_outside"]["mean"] * 100:.2f}%   '
          f'log_std {buffers[0]["log_std_mean"]:+.4f}  '
          f'dims>0 {buffers[0]["dims_logstd_gt0"]}/38')
    print(f'\n  saved {out}')
    return res


def cmd_sweep(args, th):
    """All nine checkpoints, condition and coefficient taken from each file."""
    pats = [('latent', 0.001), ('none', 0.0), ('executed', 0.001)]
    for mode, coef in pats:
        for seed in (0, 1, 2):
            c = os.path.join(args.sweep,
                             f'dog_{mode}_c{coef:g}_s{seed}_3000320_final.pt')
            if not os.path.exists(c):
                print(f'  [skip] {c} not found')
                continue
            a = argparse.Namespace(**vars(args))
            a.checkpoint, a.entropy_mode, a.ent_coef = c, mode, coef
            a.label = f'{mode}_s{seed}'
            a.output = None
            run(a, th)


def cmd_compare(paths):
    runs = []
    for p in sorted(set(sum([glob.glob(x) for x in paths], []))):
        with open(p) as f:
            runs.append(json.load(f))
    if not runs:
        print('  nothing matched')
        return
    shas = [b['buffer_sha256_12'] for r in runs for b in r['buffers']]
    if len(set(shas)) != len(shas):
        raise SystemExit('DUPLICATE rollout buffers across the compared runs.')

    print(f'\n  log-sigma decomposition, per checkpoint (buffer is the unit)')
    print(f'  {"label":<14}{"log sigma":>11}{"g_ent":>13}{"g_surr":>13}'
          f'{"NET":>13}{"NET CI":>28}{"":>6}')
    for r in sorted(runs, key=lambda x: x['run_metadata']['label']):
        m = r['run_metadata']
        ci = r['g_ls_net'].get('ci95', [float('nan')] * 2)
        print(f'  {m["label"][:14]:<14}{r["buffers"][0]["log_std_mean"]:>+11.3f}'
              f'{r["g_ls_ent"]["mean"]:>+13.3e}{r["g_ls_surr"]["mean"]:>+13.3e}'
              f'{r["g_ls_net"]["mean"]:>+13.3e}'
              f'   [{ci[0]:>+10.3e},{ci[1]:>+10.3e}]'
              f'{"  *" if r["g_ls_net"].get("excludes_zero") else "   "}')
    print('    * = 95% CI excludes zero.  NET > 0 lowers sigma, NET < 0 raises it.')

    print(f'\n  mean-radial geometry')
    print(f'  {"label":<14}{"<g_ent,mu>":>13}{"cos_ent":>10}{"inward":>9}'
          f'{"<g_surr,mu>":>14}{"cos_surr":>11}{"|mu|":>9}{"frac>u*":>10}')
    for r in sorted(runs, key=lambda x: x['run_metadata']['label']):
        print(f'  {r["run_metadata"]["label"][:14]:<14}'
              f'{r["g_mu_ent_dot"]["mean"]:>+13.3e}{r["cos_ent"]["mean"]:>+10.4f}'
              f'{r["inward_ent"]["mean"] * 100:>7.1f}/{r["neutral_ent"]["mean"] * 100:.0f}%'
              f'{r["g_mu_surr_dot"]["mean"]:>+14.3e}{r["cos_surr"]["mean"]:>+11.4f}'
              f'{r["mu_absmean"]["mean"]:>9.4f}{r["frac_mu_outside"]["mean"] * 100:>9.2f}%')

    by_mode = {}
    for r in runs:
        by_mode.setdefault(r['run_metadata']['entropy_mode'], []).append(r)
    if all(len(v) >= 2 for v in by_mode.values()):
        print(f'\n  across training seeds, descriptive only (the seed is the '
              f'method-level unit)')
        print(f'  {"mode":<12}{"g_surr":>24}{"NET":>24}')
        for mode, rs in by_mode.items():
            gs = np.array([r['g_ls_surr']['mean'] for r in rs])
            gn = np.array([r['g_ls_net']['mean'] for r in rs])
            print(f'  {mode:<12}{gs.mean():>+13.3e} ±{gs.std(ddof=1):<9.2e}'
                  f'{gn.mean():>+13.3e} ±{gn.std(ddof=1):<9.2e}')

    lat = by_mode.get('latent', [])
    if lat:
        print(f'\n  Level C criterion for H(u): is g_net resolvably above zero?')
        for r in lat:
            st = r['g_ls_net']
            ci = st.get('ci95', [float('nan')] * 2)
            eq = 5e-4      # half the latent-entropy gradient, as in MyoLeg TOST
            if ci[0] > 0:
                verdict = ('the variance-reducing surrogate exceeded the constant '
                           'latent-entropy pressure')
            elif ci[1] < 0:
                verdict = 'the net gradient raises sigma'
            elif abs(st['mean']) <= eq and ci[0] > -eq and ci[1] < eq:
                verdict = f'consistent with a balance point (|net| <= {eq:.0e})'
            elif st['mean'] > 0:
                verdict = 'positive point estimate but not established'
            else:
                verdict = 'negative point estimate but CI spans zero'
            print(f'    {r["run_metadata"]["label"]:<14}{st["mean"]:>+11.3e}  '
                  f'CI [{ci[0]:+.3e},{ci[1]:+.3e}]  -> {verdict}')
        print('    Do not declare the attribution from a point estimate alone.')
        print('    "Balance point" requires BOTH a CI spanning zero AND a mean within')
        print('    the equivalence bound; a wide interval around a large mean is not')
        print('    equilibrium, it is an unresolved measurement.')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', type=str, default=None)
    ap.add_argument('--entropy-mode', type=str, default=None,
                    choices=['latent', 'none', 'executed'])
    ap.add_argument('--ent-coef', type=float, default=None)
    ap.add_argument('--n-buffers', type=int, default=30,
                    help='PRE-REGISTERED at 30. Fixed before inspecting the '
                         'full-sweep statistics. Deciding the sample size after '
                         'seeing whether an interval spans zero is a sequential '
                         'design, and the nominal 95% coverage of an ordinary '
                         't-interval no longer holds under it — extending every '
                         'condition equally removes selective topping-up but not '
                         'optional stopping itself. At roughly 3 s per buffer '
                         'the full 9 x 30 sweep costs about 14 minutes, so there '
                         'is no reason to accept that ambiguity.')
    ap.add_argument('--buffer-steps', type=int, default=2048)
    ap.add_argument('--minibatch-size', type=int, default=64)
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--base-seed', type=int, default=777)
    ap.add_argument('--expect-steps', type=int, default=3000320)
    ap.add_argument('--freeze-obs-norm', type=lambda x: x.lower() == 'true', default=True)
    # The local ratio is constructed exactly at theta_old and should be bit-exact.
    # The stored/replayed ratio is only a numerical replay audit; batch-size-1
    # rollout and minibatch replay use different float32 kernels, so a ~1e-4 to
    # 1e-3 discrepancy is possible for very small sigma dimensions without any
    # policy mismatch.
    ap.add_argument('--tol-ratio-local', type=float, default=1e-7)
    ap.add_argument('--tol-ratio-replay', type=float, default=1e-3)
    # Separate autograd passes differ at a few 1e-7 in float32 due to summation
    # order.  1e-6 is still orders of magnitude below the gradients of interest.
    ap.add_argument('--tol-identity', type=float, default=1e-6)
    ap.add_argument('--tol-entropy', type=float, default=1e-7)
    ap.add_argument('--tol-zero', type=float, default=1e-9)
    ap.add_argument('--tol-neutral', type=float, default=1e-12,
                    help='|g_mu_i * mu_i| at or below this counts as NEUTRAL '
                         'rather than inward or outward. H(u) is analytically '
                         'exact zero; H(a) is a K=4 MC estimate whose 1e-14 '
                         'noise near mu = 0 must not be read as an inward '
                         'contribution.')
    ap.add_argument('--device', type=str, default='cpu')
    ap.add_argument('--label', type=str, default=None)
    ap.add_argument('--output', type=str, default=None)
    ap.add_argument('--sweep', type=str, default=None,
                    help='directory of the nine final checkpoints')
    ap.add_argument('--compare', nargs='+', default=None)
    args = ap.parse_args()

    if args.compare:
        cmd_compare(args.compare)
        return
    import torch as th
    if args.sweep:
        cmd_sweep(args, th)
        return
    if not (args.checkpoint and args.entropy_mode and args.ent_coef is not None):
        ap.error('--checkpoint, --entropy-mode and --ent-coef are all required '
                 '(the condition is never inferred from the filename)')
    run(args, th)


if __name__ == '__main__':
    main()

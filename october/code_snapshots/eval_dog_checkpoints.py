#!/usr/bin/env python3
"""
eval_dog_checkpoints.py
=======================
Canonical evaluation of the mature DMC dog-stand checkpoints, using the same
protocol shape as `eval_tanh_checkpoints.py` does for MyoLeg, so the two tasks
can be reported side by side without protocol caveats.

Why this is needed
------------------
Every Dog endpoint number reported so far came from **training diagnostics**:
`obs_batch` was the rollout buffer collected before an update while mu and sigma
were read after it, and returns were last-20 rolling raw returns. Those are
adequate for go/no-go decisions and for watching a trajectory, but they are not
what MyoLeg's table reports, and mixing the two would make the cross-task
comparison rest on different evaluation semantics.

Protocol
--------
    horizon            1000 control steps, the dm_control dog episode length
    episodes           30 stochastic + 30 deterministic
    reset seeds        eval_seed_base + episode index, identical across every
                       condition, seed and execution rule, so all comparisons
                       are paired
    action-noise RNG   numpy.random.RandomState, reseeded per episode. Identical
                       standard-normal draws are used across every condition,
                       seed and execution rule: a common-random-number design
    torch RNG          also reseeded per episode, but it does NOT drive action
                       sampling here, so the design must not be described by it
    obs normalisation  restored from the checkpoint and FROZEN
    reward             raw environment reward; NormalizeReward is not applied,
                       because the policy never sees rewards at evaluation time
                       and normalised returns are not comparable across runs
    saturation         |y| >= 0.9 on the executed normalised action, identical
                       to the MyoLeg 5% margin: y = 2a-1 maps a <= 0.05 or
                       a >= 0.95 exactly onto |y| >= 0.9
    latent threshold   u* = atanh(0.9) = 1.4722194895832204

Note on fall rate. dm_control dog-stand runs a fixed 15 s episode with no early
termination, so every episode is 1000 steps and there is no fall-rate analogue
to MyoLeg's. `length_mean` is reported anyway, as a check that this holds.

Same-state decomposition
------------------------
Three quantities on the same visited states, exactly as in the MyoLeg tooling:

    sat_realized       from the actions actually taken
    P11                analytic P(|tanh U| >= 0.9) under the current mu, sigma
    P10                mean-only: indicator |mu| >= u*
    P01                variance-only: centred mu, actual sigma

Unlike the training diagnostics, here mu and sigma come from the SAME frozen
policy that generated the states, so the realised rate and its analytic
counterpart really are two measurements of one policy.

**The analytic counterpart depends on the execution rule.** Under stochastic
execution `u ~ N(mu, sigma^2)` and the realised rate matches `P11`. Under
deterministic execution `u = mu`, so it matches `P10 = 1(|mu| >= u*)` as an
exact identity. Comparing deterministic realised saturation against `P11` is
meaningless and differs by up to 10 pp purely by construction.

Temporal measurements (SECONDARY, exploratory)
----------------------------------------------
Boundary occupancy is not the same thing as bang-bang switching: a policy can
sit at a bound continuously without ever flipping. Since the trajectories are
collected anyway, the following are recorded so that the question can be
answered later without new runs:

    flip_rate_hz       transitions between {y <= -0.9} and {y >= +0.9}
    sat_to_sat_hz      the same quantity under the MyoLeg naming
    dwell_mean_steps   mean run length within the saturated set
    total_variation    mean |y_{t+1} - y_t| per dimension per step
    sign_switch_hz     sign changes of y

These are marked secondary. The paper's central claim concerns bounded policy
geometry; bang-bang is the symptom that motivated the study, not the claim.

Usage
-----
    python eval_dog_checkpoints.py --sweep dog_runs_final3m
    python eval_dog_checkpoints.py --compare dogeval_*.json

    # single checkpoint
    python eval_dog_checkpoints.py \\
        --checkpoint dog_runs_final3m/dog_latent_c0.001_s0_3000320_final.pt \\
        --entropy-mode latent --ent-coef 0.001
"""

import argparse
import glob
import hashlib
import json
import os
import random

import numpy as np

PROTOCOL = 'dog-eval-v1'

# Five conditions. The first three are the pre-registered primary experiment;
# the two direct mean regularizers are post-primary mechanistic controls added
# in response to review, and are reported in a separate table so they do not
# dilute the primary comparison.
#   label, entropy_mode, ent_coef, mean_penalty, penalty_lambda, is_primary
CONDITIONS = [
    ('latent',   'latent',   1e-3, 'none',  0.0,          True),
    ('none',     'none',     0.0,  'none',  0.0,          True),
    ('executed', 'executed', 1e-3, 'none',  0.0,          True),
    ('tanh2',    'none',     0.0,  'tanh2', 0.0105263158, False),
    ('l2',       'none',     0.0,  'l2',    0.0012226438, False),
]
COND_BY_LABEL = {c[0]: c for c in CONDITIONS}
PRIMARY = [c[0] for c in CONDITIONS if c[5]]
CONTROLS = [c[0] for c in CONDITIONS if not c[5]]
EXPECTED_TRAIN_PROTOCOL = 'dog-entropy-space-v1'
U_STAR = float(np.arctanh(0.9))
SAT_Y = 0.9
MAX_STEPS = 1000
CONTROL_HZ = 1.0 / 0.015          # dm_control dog control timestep is 0.015 s


def sha12(p):
    try:
        with open(p, 'rb') as f:
            return hashlib.sha256(f.read()).hexdigest()[:12]
    except Exception:
        return None


def normal_cdf(x):
    from math import erf, sqrt
    return 0.5 * (1.0 + np.vectorize(erf)(np.asarray(x, dtype=np.float64) / sqrt(2.0)))


def boundary_cells(mu, sigma):
    """P11 / P10 / P01 for y = tanh(u), u ~ N(mu, sigma^2)."""
    mu = np.asarray(mu, dtype=np.float64)
    sd = np.broadcast_to(np.asarray(sigma, dtype=np.float64), mu.shape)
    p11 = normal_cdf((-U_STAR - mu) / sd) + 1.0 - normal_cdf((U_STAR - mu) / sd)
    p10 = (np.abs(mu) >= U_STAR).astype(np.float64)
    p01 = 2.0 * normal_cdf(-U_STAR / sd)
    return (float(p11.mean() * 100), float(p10.mean() * 100), float(p01.mean() * 100))


def temporal_metrics(Y, hz=CONTROL_HZ):
    """Switching statistics on a (T, A) array of normalised executed actions.

    Boundary occupancy and bang-bang switching are different quantities; a
    policy pinned to one bound has high occupancy and zero flip rate.
    """
    Y = np.asarray(Y, dtype=np.float64)
    if Y.shape[0] < 2:
        return {}
    hi, lo = Y >= SAT_Y, Y <= -SAT_Y
    sat = hi | lo
    flips = int(((hi[:-1] & lo[1:]) | (lo[:-1] & hi[1:])).sum())
    n_pairs = (Y.shape[0] - 1) * Y.shape[1]
    sign_sw = int((np.sign(Y[:-1]) * np.sign(Y[1:]) < 0).sum())
    # mean dwell length inside the saturated set, per dimension
    dwell = []
    for j in range(Y.shape[1]):
        c, run = [], 0
        for v in sat[:, j]:
            if v:
                run += 1
            elif run:
                c.append(run)
                run = 0
        if run:
            c.append(run)
        if c:
            dwell.append(np.mean(c))
    return {
        'flip_rate_hz': float(flips / n_pairs * hz),
        'sat_to_sat_hz': float(flips / n_pairs * hz),
        'sign_switch_hz': float(sign_sw / n_pairs * hz),
        'total_variation': float(np.abs(np.diff(Y, axis=0)).mean()),
        'dwell_mean_steps': float(np.mean(dwell)) if dwell else None,
        'sat_frac': float(sat.mean() * 100),
    }


def make_eval_env(gym, env_id, P):
    """Evaluation env: raw reward, restored+frozen observation normalisation.

    NormalizeReward is deliberately absent. The policy never sees rewards at
    evaluation time, and a normalised return is not comparable across runs
    whose reward statistics differ.
    """
    env = gym.make(env_id)
    env = gym.wrappers.FlattenObservation(env)
    env = gym.wrappers.RecordEpisodeStatistics(env)     # raw returns
    LatentTanhAction = P.make_latent_tanh_wrapper(gym)
    env = LatentTanhAction(env)
    env = gym.wrappers.NormalizeObservation(env)
    env = P._transform_obs(gym, env, lambda o: np.clip(o, -10, 10))
    return env


def evaluate(args, th):
    import gymnasium as gym
    import ppo_dog_entropy_space as P

    blob = th.load(args.checkpoint, map_location='cpu', weights_only=False)
    ck = blob.get('args', {})
    if blob.get('protocol') != EXPECTED_TRAIN_PROTOCOL:
        raise SystemExit(f'checkpoint protocol {blob.get("protocol")!r}')
    if ck.get('entropy_mode') != args.entropy_mode:
        raise SystemExit(f'--entropy-mode {args.entropy_mode} but checkpoint has '
                         f'{ck.get("entropy_mode")}')
    if abs(float(ck.get('ent_coef', -1)) - args.ent_coef) > 1e-12:
        raise SystemExit(f'--ent-coef mismatch: {ck.get("ent_coef")}')
    # The regularizer condition is never inferred from the filename. A
    # mean-penalty checkpoint must declare both the mode and the calibrated
    # lambda, and both must match what the caller asked for.
    want_pen = getattr(args, 'mean_penalty', 'none')
    got_pen = ck.get('mean_penalty', 'none')
    if got_pen != want_pen:
        raise SystemExit(f'--mean-penalty {want_pen} but the checkpoint was '
                         f'trained with {got_pen}')
    if want_pen != 'none':
        got_lam = float(ck.get('penalty_lambda', float('nan')))
        want_lam = float(getattr(args, 'penalty_lambda', float('nan')))
        if not (abs(got_lam - want_lam) <= 1e-9):
            raise SystemExit(f'penalty lambda mismatch: checkpoint {got_lam!r} '
                             f'vs requested {want_lam!r}')
    # Periodic checkpoints of a 3M run all carry the same annealing schedule, so
    # a mid-training checkpoint is a valid policy to evaluate; it is simply not
    # the end of a shorter schedule.
    if int(ck.get('total_timesteps', 0)) not in (0, 3000320):
        print(f'    note: checkpoint came from a run with total_timesteps='
              f'{ck.get("total_timesteps")}, not 3,000,320')

    device = th.device('cuda' if th.cuda.is_available() and args.device == 'cuda' else 'cpu')
    envs = gym.vector.SyncVectorEnv(
        [lambda: make_eval_env(gym, ck.get('env_id', 'dm_control/dog-stand-v0'), P)])
    if blob.get('normalizer'):
        P.restore_normalizer_state(envs, blob['normalizer'], freeze=True)
    ocount0 = P._find_wrapper(envs.envs[0], 'NormalizeObservation').obs_rms.count

    Agent = P.build_agent_class()
    agent = Agent(envs, entropy_mode=args.entropy_mode,
                  entropy_samples=int(ck.get('entropy_samples', 4))).to(device)
    agent.load_state_dict(blob['agent'])
    agent.eval()

    ls = agent.actor_logstd.detach().cpu().numpy().ravel().astype(np.float64)
    sd = np.exp(ls)

    def run(execution, collect_same_state):
        R, L, hits, n = [], [], 0, 0
        abs_u, abs_mu, traj = [], [], []
        mu_pool = []            # every |mu| component, for the region audit
        ss = {'real': [0, 0], 'p11': [], 'p10': [], 'p01': []}
        temps = []
        for ep in range(args.n_episodes):
            th.manual_seed(args.seed_base + ep)
            rng = np.random.RandomState(args.seed_base + ep)
            obs, _ = envs.reset(seed=args.seed_base + ep)
            ep_r, steps, Y = 0.0, 0, []
            mus = []
            for _ in range(MAX_STEPS):
                with th.no_grad():
                    mu = agent.actor_mean(
                        th.as_tensor(obs, dtype=th.float32, device=device)
                    ).cpu().numpy().ravel().astype(np.float64)
                u = mu + sd * rng.randn(mu.size) if execution == 'stochastic' else mu.copy()
                y = np.tanh(u)
                Y.append(y)
                mus.append(mu)
                hits += int((np.abs(y) >= SAT_Y).sum())
                n += int(y.size)
                abs_u.append(float(np.abs(u).mean()))
                abs_mu.append(float(np.abs(mu).mean()))
                if collect_same_state:
                    mu_pool.append(np.abs(mu))
                obs, r, term, trunc, _ = envs.step(u[None].astype(np.float32))
                ep_r += float(np.asarray(r).ravel()[0])
                steps += 1
                if bool(np.asarray(term).ravel()[0]) or bool(np.asarray(trunc).ravel()[0]):
                    break
            R.append(ep_r)
            L.append(steps)
            temps.append(temporal_metrics(np.asarray(Y)))
            if collect_same_state:
                M = np.asarray(mus)
                p11, p10, p01 = boundary_cells(M, sd)
                ss['p11'].append(p11)
                ss['p10'].append(p10)
                ss['p01'].append(p01)
                ss['real'][0] += int((np.abs(np.asarray(Y)) >= SAT_Y).sum())
                ss['real'][1] += int(np.asarray(Y).size)

        R, L = np.asarray(R), np.asarray(L)
        # Region audit over the |mu| COMPONENTS, not over the per-step average.
        # An average absolute mean says nothing about how much mass reaches the
        # region where a tanh^2 restoring gradient decays, and reading a mean as
        # a maximum is an easy and consequential slip.
        region = {}
        if mu_pool:
            A = np.concatenate(mu_pool)
            region = {
                'n_components': int(A.size),
                'abs_mu_mean': float(A.mean()),
                'abs_mu_q50': float(np.percentile(A, 50)),
                'abs_mu_q90': float(np.percentile(A, 90)),
                'abs_mu_q95': float(np.percentile(A, 95)),
                'abs_mu_q99': float(np.percentile(A, 99)),
                'abs_mu_max': float(A.max()),
                'frac_gt_peak': float((A > 0.6584789484).mean() * 100),
                'frac_gt_ustar': float((A > U_STAR).mean() * 100),
                'frac_gt_2': float((A > 2.0).mean() * 100),
                'frac_gt_3': float((A > 3.0).mean() * 100),
                'note': 'thresholds: 0.6585 is the peak of the tanh^2 penalty '
                        'gradient, u* = atanh(0.9) is the near-boundary latent '
                        'threshold, 2 and 3 mark where that gradient has decayed '
                        'to 15.5% and 2.6% of its peak',
            }
        out = {
            'mu_region_audit': region,
            'execution': execution, 'n_episodes': int(args.n_episodes),
            'R_mean': float(R.mean()), 'R_std': float(R.std(ddof=0)),
            'R_sem': float(R.std(ddof=1) / np.sqrt(len(R))) if len(R) > 1 else 0.0,
            'length_mean': float(L.mean()),
            'sat_closed_loop': float(100.0 * hits / max(n, 1)),
            'mean_abs_u': float(np.mean(abs_u)), 'mean_abs_mu': float(np.mean(abs_mu)),
            'returns': R.tolist(), 'lengths': L.tolist(),
            'temporal_secondary': {k: float(np.mean([t[k] for t in temps if t.get(k) is not None]))
                                   for k in temps[0]} if temps and temps[0] else {},
        }
        if collect_same_state:
            r_ = 100.0 * ss['real'][0] / max(ss['real'][1], 1)
            p11, p10, p01 = (float(np.mean(ss['p11'])), float(np.mean(ss['p10'])),
                             float(np.mean(ss['p01'])))
            # The analytic reference depends on the execution rule. Under
            # stochastic execution u ~ N(mu, sigma^2), so the realised boundary
            # rate should match P11. Under deterministic execution u = mu, so it
            # matches P10 = 1(|mu| >= u*) as an exact identity, not P11.
            # Comparing deterministic realised saturation against P11 was a
            # semantic error: it differs by up to 10 pp purely by construction.
            ref_name = 'P11' if execution == 'stochastic' else 'P10'
            ref = p11 if execution == 'stochastic' else p10
            out['same_state'] = {
                'sat_realized': r_, 'P11': p11, 'P10': p10, 'P01': p01,
                'interaction': p11 - p10 - p01,
                'analytic_reference': ref_name,
                'analytic_minus_realized': ref - r_,
                'note': (f'mu, sigma and the states all come from the same frozen '
                         f'policy. Under {execution} execution the matching '
                         f'analytic quantity is {ref_name}; comparing against the '
                         f'other cell is meaningless.'),
            }
        return out

    print(f'  {args.label}: {args.checkpoint}')
    print(f'    stochastic ...', flush=True)
    stoch = run('stochastic', True)
    print(f'    deterministic ...', flush=True)
    det = run('deterministic', True)

    ocount1 = P._find_wrapper(envs.envs[0], 'NormalizeObservation').obs_rms.count
    if abs(ocount1 - ocount0) > 1e-9:
        envs.close()
        raise SystemExit(f'observation normaliser drifted during evaluation: '
                         f'{ocount0} -> {ocount1}')
    envs.close()

    res = {
        'run_metadata': {
            'protocol': PROTOCOL, 'label': args.label,
            'entropy_mode': args.entropy_mode, 'ent_coef': args.ent_coef,
            'mean_penalty': getattr(args, 'mean_penalty', 'none'),
            'penalty_lambda': float(getattr(args, 'penalty_lambda', 0.0)),
            'train_seed': ck.get('seed'),
            'checkpoint': args.checkpoint,
            'checkpoint_sha256_12': sha12(args.checkpoint),
            'checkpoint_steps': int(blob.get('global_step', -1)),
            'script_sha256_12': sha12(os.path.abspath(__file__)),
            'n_episodes': args.n_episodes, 'reset_seed_base': args.seed_base,
            # The Gaussian action noise is drawn from numpy.random.RandomState,
            # not from the torch generator. Torch is seeded per episode too, but
            # it does not drive action sampling here, so labelling the design by
            # the torch seed would misdescribe it. Identical standard-normal
            # draws are reused across every condition and execution rule: a
            # common-random-number design.
            'action_noise_rng': 'numpy.random.RandomState',
            'action_noise_seed_per_episode': True,
            'torch_seed_per_episode': True,
            'max_steps': MAX_STEPS,
            'obs_norm_restored_and_frozen': True,
            'reward_normalisation_applied': False,
            'saturation_rule': '|tanh(u)| >= 0.9', 'u_star': U_STAR,
            'control_hz': CONTROL_HZ,
            'env_id': ck.get('env_id'),
        },
        'log_std': {
            'mean': float(ls.mean()), 'median': float(np.median(ls)),
            'std': float(ls.std()), 'min': float(ls.min()), 'max': float(ls.max()),
            'q10': float(np.percentile(ls, 10)), 'q90': float(np.percentile(ls, 90)),
            'dims_gt0': int((ls > 0).sum()), 'per_dim': ls.tolist(),
        },
        'stochastic': stoch, 'deterministic': det,
        'ratio_det_over_stoch': (float(det['R_mean'] / stoch['R_mean'])
                                 if stoch['R_mean'] else None),
    }
    out = args.output or f'dogeval_{args.label}.json'
    with open(out, 'w') as f:
        json.dump(res, f, indent=2)

    s_, d_ = stoch['same_state'], det['same_state']
    print(f'    log_std {ls.mean():+.4f}  dims>0 {int((ls > 0).sum())}/38')
    print(f'    stoch  R {stoch["R_mean"]:>8.1f} ± {stoch["R_std"]:<6.1f} len '
          f'{stoch["length_mean"]:.0f}  sat {stoch["sat_closed_loop"]:.2f}%  '
          f'|mu| {stoch["mean_abs_mu"]:.4f}')
    print(f'    det    R {det["R_mean"]:>8.1f} ± {det["R_std"]:<6.1f} len '
          f'{det["length_mean"]:.0f}  sat {det["sat_closed_loop"]:.2f}%   '
          f'ratio {res["ratio_det_over_stoch"]:.4f}')
    print(f'    same-state  realized {s_["sat_realized"]:.2f}%  P11 {s_["P11"]:.2f}%  '
          f'P10 {s_["P10"]:.2f}%  P01 {s_["P01"]:.2f}%  '
          f'(analytic - realized {s_["analytic_minus_realized"]:+.2f} pp)')
    t = stoch.get('temporal_secondary', {})
    if t:
        print(f'    temporal (secondary)  flip {t.get("flip_rate_hz", 0):.2f} Hz  '
              f'dwell {t.get("dwell_mean_steps", 0):.1f} steps  '
              f'TV {t.get("total_variation", 0):.4f}  '
              f'sign-switch {t.get("sign_switch_hz", 0):.1f} Hz')
    print(f'    saved {out}\n')
    return res


def cmd_horizon(args, th):
    """Canonical evaluation at several periodic checkpoints of the same runs.

    Answers "was 3M long enough?" without retraining. The learning rate anneals
    linearly to zero over whatever horizon `--total-timesteps` specified, so the
    final iteration runs at about 2.05e-7 against an initial 3e-4 — a factor of
    1465 smaller. Late-training flattening therefore has two causes, the policy
    settling and the schedule ending, and they cannot be separated from the
    trajectory alone.

    What this audit can establish is the weaker and sufficient claim: that the
    geometry metrics were stable over the final portion of training and that the
    between-condition separation greatly exceeds within-policy late drift. It
    cannot establish an asymptotic fixed point, and the paper should not claim
    one. A fresh 6M run is NOT the same as continuing this 3M run, because its
    schedule endpoint differs.
    """
    steps = [int(x) for x in args.horizon_steps.split(',')]
    for mode, coef in (('latent', 0.001), ('none', 0.0), ('executed', 0.001)):
        for seed in (0, 1, 2):
            base = os.path.join(args.sweep_horizon, f'dog_{mode}_c{coef:g}_s{seed}')
            for st in steps:
                # The terminal checkpoint is named `..._{steps}_final.pt`, whose
                # last underscore token is "final", not a number. An earlier
                # version only accepted a numeric last token and therefore
                # silently skipped every 3M endpoint, producing 18 audits where
                # 27 were intended.
                pat = None
                for cand in (f'{base}_{st}_final.pt', f'{base}_{st}.pt'):
                    if os.path.exists(cand):
                        pat = cand
                        break
                if pat is None:
                    num = []
                    for c in glob.glob(f'{base}_*.pt'):
                        # The run name itself ends in the training horizon, so a
                        # periodic checkpoint is `..._{horizon}_{step}.pt` and the
                        # terminal one is `..._{horizon}_final.pt`. Taking the
                        # remainder after the base prefix yields "3000320_2015232"
                        # for the former, which is not a digit string; taking the
                        # last token yields "final" for the latter. Strip a
                        # trailing `_final`, then read the LAST numeric token, so
                        # that both forms parse.
                        stem = os.path.basename(c)[:-3]
                        if stem.endswith('_final'):
                            stem = stem[:-len('_final')]
                        tok = stem.rsplit('_', 1)[-1]
                        if tok.isdigit():
                            num.append((abs(int(tok) - st), c))
                    if not num:
                        print(f'  [skip] no checkpoint near {st:,} for {mode} s{seed}')
                        continue
                    d, pat = min(num)
                    if d > 100_000:
                        print(f'  [skip] nearest to {st:,} is {d:,} away '
                              f'for {mode} s{seed}')
                        continue
                # Take the step count from the checkpoint itself, never from the
                # filename: the label then survives any future naming change.
                real = int(th.load(pat, map_location='cpu',
                                   weights_only=False)['global_step'])
                a = argparse.Namespace(**vars(args))
                a.checkpoint, a.entropy_mode, a.ent_coef = pat, mode, coef
                a.label, a.output = f'{mode}_s{seed}_at{real}', None
                evaluate(a, th)


def _ckpt_name(mode, coef, pen, lam, seed, steps=3000320):
    tag = '' if pen == 'none' else f'_{pen}L{lam:g}'
    return f'dog_{mode}_c{coef:g}{tag}_s{seed}_{steps}_final.pt'


def cmd_sweep(args, th):
    want = ([l.strip() for l in args.conditions.split(',')]
            if args.conditions else [c[0] for c in CONDITIONS])
    for label in want:
        if label not in COND_BY_LABEL:
            print(f'  [skip] unknown condition {label!r}')
            continue
        _, mode, coef, pen, lam, _ = COND_BY_LABEL[label]
        for seed in (0, 1, 2):
            c = os.path.join(args.sweep, _ckpt_name(mode, coef, pen, lam, seed))
            if not os.path.exists(c):
                print(f'  [skip] {os.path.basename(c)}')
                continue
            a = argparse.Namespace(**vars(args))
            a.checkpoint, a.entropy_mode, a.ent_coef = c, mode, coef
            a.mean_penalty, a.penalty_lambda = pen, lam
            a.label, a.output = f'{label}_s{seed}', None
            evaluate(a, th)


def cmd_compare(paths):
    runs = []
    for p in sorted(set(sum([glob.glob(x) for x in paths], []))):
        with open(p) as f:
            runs.append(json.load(f))
    if not runs:
        print('  nothing matched')
        return

    def label_of(r):
        m = r['run_metadata']
        pen = m.get('mean_penalty', 'none')
        if pen != 'none':
            return pen
        return {'latent': 'latent', 'none': 'none',
                'executed': 'executed'}[m['entropy_mode']]

    by = {}
    for r in runs:
        by.setdefault(label_of(r), []).append(r)
    NAME = {'latent': 'H(u)', 'none': 'no entropy', 'executed': 'H(a)',
            'tanh2': 'tanh^2 penalty', 'l2': 'pre-tanh L2'}

    def block(title, labels):
        present = [l for l in labels if l in by]
        if not present:
            return
        print(f'\n  {title}')
        print(f'  {"condition":<16}{"log sigma":>17}{"R_stoch":>16}{"P11":>15}'
              f'{"P10":>15}{"P01":>14}{"|mu|":>15}')
        for l in present:
            rs = by[l]
            g = lambda f: np.array([f(r) for r in rs])
            cols = [(g(lambda r: r['log_std']['mean']), '.4f'),
                    (g(lambda r: r['stochastic']['R_mean']), '.1f'),
                    (g(lambda r: r['stochastic']['same_state']['P11']), '.2f'),
                    (g(lambda r: r['stochastic']['same_state']['P10']), '.2f'),
                    (g(lambda r: r['stochastic']['same_state']['P01']), '.2f'),
                    (g(lambda r: r['stochastic']['mean_abs_mu']), '.4f')]
            row = f'  {NAME.get(l, l):<16}'
            for v, f in cols:
                row += (f'{v.mean():>11{f}} ±{v.std(ddof=1):<4{f}}'
                        if len(v) > 1 else f'{v.mean():>11{f}} {"":<5}')
            print(row)

    block('PRIMARY comparison, pre-registered three conditions', PRIMARY)
    block('CONTROLS, direct mean regularizers (post-primary, added in review)',
          ['none'] + CONTROLS + ['executed'])

    print(f'\n  |mu| component region audit, stochastic rollouts')
    print(f'  {"condition":<16}{"mean":>8}{"q90":>8}{"q95":>8}{"q99":>8}{"max":>8}'
          f'{">0.66":>9}{">u*":>9}{">2":>8}{">3":>8}')
    for l in PRIMARY + CONTROLS:
        if l not in by:
            continue
        rs = [r for r in by[l] if r['stochastic'].get('mu_region_audit')]
        if not rs:
            continue
        g = lambda k: np.mean([r['stochastic']['mu_region_audit'][k] for r in rs])
        print(f'  {NAME.get(l, l):<16}{g("abs_mu_mean"):>8.3f}{g("abs_mu_q90"):>8.3f}'
              f'{g("abs_mu_q95"):>8.3f}{g("abs_mu_q99"):>8.3f}{g("abs_mu_max"):>8.3f}'
              f'{g("frac_gt_peak"):>8.2f}%{g("frac_gt_ustar"):>8.2f}%'
              f'{g("frac_gt_2"):>7.2f}%{g("frac_gt_3"):>7.2f}%')
    print('    Thresholds: 0.6585 is the peak of the tanh^2 penalty gradient;')
    print('    u* = 1.4722; at |mu| = 2 and 3 that gradient is 15.5% and 2.6% of')
    print('    its peak. These are component fractions, not the per-step average.')

    print(f'\n  analytic vs realised saturation, same frozen policy')
    print(f'    stochastic execution -> P11;  deterministic execution -> P10')
    for r in sorted(runs, key=lambda x: x['run_metadata']['label']):
        a = r['stochastic']['same_state']
        b = r['deterministic']['same_state']
        bn = b.get('analytic_reference', 'P11')
        print(f'    {r["run_metadata"]["label"]:<16}'
              f'stoch {a["sat_realized"]:>6.2f}% vs P11 {a["P11"]:>6.2f}% '
              f'({a["analytic_minus_realized"]:+.3f} pp)   '
              f'det {b["sat_realized"]:>6.2f}% vs {bn} '
              f'{b[bn]:>6.2f}% ({b.get("analytic_minus_realized", float("nan")):+.3f} pp)')

    print(f'\n  deterministic execution and temporal metrics (SECONDARY)')
    print(f'  {"condition":<16}{"R_det":>10}{"ratio":>9}{"det sat":>10}'
          f'{"flip Hz":>10}{"TV det":>9}')
    for l in PRIMARY + CONTROLS:
        if l not in by:
            continue
        rs = by[l]
        g = lambda f: np.mean([f(r) for r in rs])
        t = lambda k, e='deterministic': np.mean(
            [r[e]['temporal_secondary'].get(k, np.nan) for r in rs])
        print(f'  {NAME.get(l, l):<16}{g(lambda r: r["deterministic"]["R_mean"]):>10.1f}'
              f'{g(lambda r: r["ratio_det_over_stoch"]):>9.4f}'
              f'{g(lambda r: r["deterministic"]["sat_closed_loop"]):>9.2f}%'
              f'{t("flip_rate_hz", "stochastic"):>10.3f}{t("total_variation"):>9.4f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', type=str, default=None)
    ap.add_argument('--entropy-mode', type=str, default=None,
                    choices=['latent', 'none', 'executed'])
    ap.add_argument('--ent-coef', type=float, default=None)
    ap.add_argument('--n-episodes', type=int, default=30)
    ap.add_argument('--seed-base', type=int, default=0)
    ap.add_argument('--device', type=str, default='cpu')
    ap.add_argument('--label', type=str, default=None)
    ap.add_argument('--output', type=str, default=None)
    ap.add_argument('--sweep', type=str, default=None)
    ap.add_argument('--conditions', type=str, default=None,
                    help='comma-separated subset, e.g. tanh2,l2')
    ap.add_argument('--mean-penalty', type=str, default='none',
                    choices=['none', 'tanh2', 'l2'])
    ap.add_argument('--penalty-lambda', type=float, default=0.0)
    ap.add_argument('--sweep-horizon', type=str, default=None,
                    help='Directory of periodic checkpoints, for the '
                         'late-training stability audit.')
    ap.add_argument('--horizon-steps', type=str, default='2000000,2500000,3000320')
    ap.add_argument('--compare', nargs='+', default=None)
    args = ap.parse_args()

    if args.compare:
        cmd_compare(args.compare)
        return
    import torch as th
    if args.sweep_horizon:
        cmd_horizon(args, th)
        return
    if args.sweep:
        cmd_sweep(args, th)
        return
    if not (args.checkpoint and args.entropy_mode and args.ent_coef is not None):
        ap.error('--checkpoint, --entropy-mode and --ent-coef are all required')
    if args.label is None:
        args.label = os.path.splitext(os.path.basename(args.checkpoint))[0]
    evaluate(args, th)


if __name__ == '__main__':
    main()

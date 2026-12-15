#!/usr/bin/env python3
"""
common_state_dog.py
===================
Donor-state matrix for the Dog-Stand policies: every trained policy is evaluated
on the states visited by every other trained policy, and on an equal-mixture
pool of all of them.

The question
------------
All mean-geometry statistics reported so far are computed on each policy's own
on-policy states. A referee can reasonably ask whether the ordering

    P10( H(u) )  >  P10( no entropy )  >  P10( H(a) )

reflects a property of the trained policy functions, or merely the fact that the
three policies visit different regions of the state space. If the ordering
survives when all policies are scored on the SAME states, the second explanation
is ruled out.

Design
------
Choosing one condition's buffer as "the" common state set would immediately
raise the question of why that condition. Instead every condition donates a
state set, and the full matrix is reported:

    donors x evaluated policies, plus an equal-mixture pool

Only the diagonal reproduces the on-policy numbers already published.

Observation normalisation
-------------------------
This is the detail that decides whether the analysis means anything. Each Dog
policy was trained with its own running observation statistics, so a shared
state set must be stored as **raw, pre-normalisation** observations and then
normalised separately for each evaluated policy using that policy's own frozen
statistics. Sharing one normaliser, or comparing already-normalised vectors,
would introduce exactly the confound the analysis is meant to remove.

Raw observations are captured by a recorder wrapper inserted below
NormalizeObservation, so the acting policy still sees correctly normalised
inputs while the raw vector is stored. Reconstructing the raw observation by
inverting the normaliser would be lossy, because the pipeline clips at +-10.

Usage
-----
    python common_state_dog.py --dir dog_runs_final3m
    python common_state_dog.py --dir dog_runs_final3m --conditions latent,none,executed
    python common_state_dog.py --report common_state_dog.json
"""

import argparse
import glob
import hashlib
import json
import os

import numpy as np


def sha12(path):
    try:
        with open(path, 'rb') as f:
            return hashlib.sha256(f.read()).hexdigest()[:12]
    except Exception:
        return None

PROTOCOL = 'dog-common-state-v1'
U_STAR = float(np.arctanh(0.9))
TANH2_PEAK = float(np.arctanh(1.0 / np.sqrt(3.0)))     # 0.6584789484

CONDITIONS = [
    ('latent',   'latent',   1e-3, 'none',  0.0),
    ('none',     'none',     0.0,  'none',  0.0),
    ('executed', 'executed', 1e-3, 'none',  0.0),
    ('tanh2',    'none',     0.0,  'tanh2', 0.0105263158),
    ('l2',       'none',     0.0,  'l2',    0.0012226438),
]
BY_LABEL = {c[0]: c for c in CONDITIONS}
NAME = {'latent': 'H(u)', 'none': 'no entropy', 'executed': 'H(a)',
        'tanh2': 'tanh^2 pen', 'l2': 'pre-tanh L2'}


def ckpt_path(d, label, seed, steps=3000320):
    _, mode, coef, pen, lam = BY_LABEL[label]
    tag = '' if pen == 'none' else f'_{pen}L{lam:g}'
    return os.path.join(d, f'dog_{mode}_c{coef:g}{tag}_s{seed}_{steps}_final.pt')


def make_recorder(gym):
    class RawObsRecorder(gym.ObservationWrapper):
        """Exposes the most recent pre-normalisation observation.

        Placed below NormalizeObservation so the policy still receives
        normalised inputs. Inverting the normaliser afterwards would be lossy
        because the pipeline clips at +-10.

        It deliberately holds only the LATEST observation rather than appending
        every one that passes. Appending indiscriminately also captures the
        reset observation and the observation produced by the vector
        environment's autoreset after truncation, which are never used to
        choose an action: ten 1000-step episodes then yield 10,020 states
        instead of 10,000. The donor set must contain exactly the states at
        which an action was computed, so the collection loop records
        `latest` explicitly, immediately before each actor forward pass.
        """

        def __init__(self, env):
            super().__init__(env)
            self.latest = None

        def observation(self, obs):
            self.latest = np.asarray(obs, dtype=np.float64).copy()
            return obs

    return RawObsRecorder


def build_env(gym, env_id, P):
    env = gym.make(env_id)
    env = gym.wrappers.FlattenObservation(env)
    env = gym.wrappers.RecordEpisodeStatistics(env)
    LatentTanh = P.make_latent_tanh_wrapper(gym)
    env = LatentTanh(env)
    rec = make_recorder(gym)(env)            # raw observations captured here
    env = gym.wrappers.NormalizeObservation(rec)
    env = P._transform_obs(gym, env, lambda o: np.clip(o, -10, 10))
    return env, rec


def load_policy(path, th, P, gym, label, seed):
    """Load a checkpoint and verify every field of its provenance.

    The condition is never taken from the filename. This matches the audit
    standard already applied by the canonical evaluator and the frozen-gradient
    diagnostic.
    """
    blob = th.load(path, map_location='cpu', weights_only=False)
    ck = blob.get('args', {})
    _, mode, coef, pen, lam = BY_LABEL[label]
    checks = [
        ('protocol', blob.get('protocol'), 'dog-entropy-space-v1'),
        ('seed', int(ck.get('seed', -1)), seed),
        ('entropy_mode', ck.get('entropy_mode'), mode),
        ('mean_penalty', ck.get('mean_penalty', 'none'), pen),
        ('global_step', int(blob.get('global_step', -1)), 3000320),
    ]
    for name, got, want in checks:
        if got != want:
            raise SystemExit(f'  {os.path.basename(path)}: {name} is {got!r}, '
                             f'expected {want!r}')
    if abs(float(ck.get('ent_coef', -1)) - coef) > 1e-12:
        raise SystemExit(f'  {os.path.basename(path)}: ent_coef '
                         f'{ck.get("ent_coef")} != {coef}')
    if pen != 'none' and abs(float(ck.get('penalty_lambda', -1)) - lam) > 1e-9:
        raise SystemExit(f'  {os.path.basename(path)}: penalty_lambda '
                         f'{ck.get("penalty_lambda")} != {lam}')
    env, rec = build_env(gym, ck.get('env_id', 'dm_control/dog-stand-v0'), P)
    envs = gym.vector.SyncVectorEnv([lambda: env])
    if blob.get('normalizer'):
        P.restore_normalizer_state(envs, blob['normalizer'], freeze=True)
    Agent = P.build_agent_class()
    agent = Agent(envs, entropy_mode=ck.get('entropy_mode', 'none'),
                  entropy_samples=int(ck.get('entropy_samples', 4)))
    agent.load_state_dict(blob['agent'])
    agent.eval()
    rms = blob['normalizer'].get('obs_rms_0', {})
    stats = (np.asarray(rms['mean'], dtype=np.float64),
             np.asarray(rms['var'], dtype=np.float64))
    prov = {'checkpoint': path, 'checkpoint_sha256_12': sha12(path),
            'checkpoint_steps': int(blob.get('global_step', -1)),
            'train_seed': int(ck.get('seed', -1)),
            'entropy_mode': ck.get('entropy_mode'),
            'ent_coef': float(ck.get('ent_coef', float('nan'))),
            'mean_penalty': ck.get('mean_penalty', 'none'),
            'penalty_lambda': float(ck.get('penalty_lambda', 0.0)),
            'obs_rms_count': float(rms.get('count', float('nan')))}
    return agent, envs, rec, stats, prov


def collect_raw(agent, envs, rec, n_episodes, max_steps, seed_base, th):
    """Raw PRE-ACTION states from stochastic execution, canonical seeding.

    Exactly one state is recorded per action taken, so the donor set matches
    the states at which the policy actually made a decision.
    """
    ls = agent.actor_logstd.detach().cpu().numpy().ravel().astype(np.float64)
    sd = np.exp(ls)
    raw = []
    for ep in range(n_episodes):
        th.manual_seed(seed_base + ep)
        rng = np.random.RandomState(seed_base + ep)
        obs, _ = envs.reset(seed=seed_base + ep)
        for _ in range(max_steps):
            raw.append(rec.latest.copy())      # the state this action is based on
            with th.no_grad():
                mu = agent.actor_mean(
                    th.as_tensor(obs, dtype=th.float32)).numpy().ravel().astype(np.float64)
            u = mu + sd * rng.randn(mu.size)
            obs, _, term, trunc, _ = envs.step(u[None].astype(np.float32))
            if bool(np.asarray(term).ravel()[0]) or bool(np.asarray(trunc).ravel()[0]):
                break
    A = np.asarray(raw)
    if A.shape[0] != n_episodes * max_steps:
        raise SystemExit(
            f'  donor set has {A.shape[0]} states, expected '
            f'{n_episodes * max_steps} = {n_episodes} x {max_steps}. '
            f'The pre-action recording is wrong.')
    return A


def geometry_on(agent, raw, stats, th, batch=4096):
    """Score a policy on raw donor states using ITS OWN frozen normaliser."""
    mean, var = stats
    out = []
    for i in range(0, raw.shape[0], batch):
        x = np.clip((raw[i:i + batch] - mean) / np.sqrt(var + 1e-8), -10, 10)
        with th.no_grad():
            mu = agent.actor_mean(th.as_tensor(x, dtype=th.float32)).numpy()
        out.append(np.abs(mu.astype(np.float64)))
    A = np.concatenate(out)
    flat = A.ravel()
    return {
        'n_states': int(A.shape[0]), 'n_components': int(flat.size),
        'abs_mu_mean': float(flat.mean()),
        'abs_mu_q90': float(np.percentile(flat, 90)),
        'abs_mu_q95': float(np.percentile(flat, 95)),
        'abs_mu_q99': float(np.percentile(flat, 99)),
        'abs_mu_max': float(flat.max()),
        'P10': float((flat >= U_STAR).mean() * 100),
        'frac_gt_peak': float((flat > TANH2_PEAK).mean() * 100),
        'frac_gt_2': float((flat > 2.0).mean() * 100),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='dog_runs_final3m')
    ap.add_argument('--conditions', default='latent,none,executed,tanh2,l2')
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--n-episodes', type=int, default=10)
    ap.add_argument('--max-steps', type=int, default=1000)
    ap.add_argument('--seed-base', type=int, default=0)
    ap.add_argument('--pool-per-donor', type=int, default=3000)
    ap.add_argument('--out', default='common_state_dog.json')
    ap.add_argument('--report', default=None)
    args = ap.parse_args()

    if args.report:
        report(json.load(open(args.report)))
        return

    import torch as th
    import gymnasium as gym
    import ppo_dog_entropy_space as P

    labels = [x.strip() for x in args.conditions.split(',')]
    seeds = [int(x) for x in args.seeds.split(',')]
    res = {'run_metadata': {
        'protocol': PROTOCOL, 'conditions': labels, 'seeds': seeds,
        'n_episodes_per_donor': args.n_episodes, 'max_steps': args.max_steps,
        'seed_base': args.seed_base, 'u_star': U_STAR,
        'tanh2_gradient_peak': TANH2_PEAK,
        'normalisation': 'raw observations are stored; each evaluated policy '
                         'applies its own frozen obs_rms before the forward pass',
        'note': 'the diagonal reproduces the published on-policy numbers',
        'state_semantics': 'exactly one pre-action state per action taken; '
                           'reset and post-truncation autoreset observations '
                           'are excluded',
        'script_sha256_12': sha12(os.path.abspath(__file__)),
    }, 'provenance': {}, 'cells': {}}

    for seed in seeds:
        print(f'\n  === training seed {seed} ===', flush=True)
        pol, donors = {}, {}
        for lab in labels:
            p = ckpt_path(args.dir, lab, seed)
            if not os.path.exists(p):
                print(f'    [skip] {os.path.basename(p)}')
                continue
            agent, envs, rec, stats, prov = load_policy(p, th, P, gym, lab, seed)
            res['provenance'][f'{seed}|{lab}'] = prov
            raw = collect_raw(agent, envs, rec, args.n_episodes, args.max_steps,
                              args.seed_base, th)
            envs.close()
            pol[lab] = (agent, stats)
            donors[lab] = raw
            print(f'    {NAME[lab]:<12} donor states {raw.shape}  '
                  f'sha {prov["checkpoint_sha256_12"]}  '
                  f'obs_rms n={prov["obs_rms_count"]:.0f}', flush=True)

        if not donors:
            continue
        rng = np.random.RandomState(12345)
        pool = np.concatenate([
            d[rng.choice(d.shape[0], min(args.pool_per_donor, d.shape[0]),
                         replace=False)] for d in donors.values()])
        donors['pooled'] = pool
        print(f'    {"pooled":<12} donor states {pool.shape}', flush=True)

        for dlab, raw in donors.items():
            for plab, (agent, stats) in pol.items():
                g = geometry_on(agent, raw, stats, th)
                res['cells'][f'{seed}|{dlab}|{plab}'] = g
        print(f'    scored {len(donors)} donors x {len(pol)} policies', flush=True)

    with open(args.out, 'w') as f:
        json.dump(res, f, indent=2)
    print(f'\n  saved {args.out}')
    report(res)


def report(res):
    cells = res['cells']
    seeds = sorted({k.split('|')[0] for k in cells})
    pols = [l for l in ('latent', 'none', 'executed', 'tanh2', 'l2')
            if any(k.endswith('|' + l) for k in cells)]
    donors = [l for l in pols + ['pooled']
              if any(k.split('|')[1] == l for k in cells)]

    for metric, fmt, unit in (('P10', '.2f', '%'), ('abs_mu_mean', '.3f', '')):
        print(f'\n  {metric} by donor state set (rows) x evaluated policy (columns), '
              f'mean over {len(seeds)} seeds')
        print(f'  {"donor":<13}' + ''.join(f'{NAME[p]:>14}' for p in pols))
        for d in donors:
            row = f'  {NAME.get(d, d):<13}'
            for p in pols:
                v = [cells[f'{s}|{d}|{p}'][metric] for s in seeds
                     if f'{s}|{d}|{p}' in cells]
                row += f'{np.mean(v):>13{fmt}}{unit}' if v else f'{"--":>14}'
            print(row)

    print(f'\n  ordering check, per donor set and per seed')
    tri = [p for p in ('latent', 'none', 'executed') if p in pols]
    if len(tri) == 3:
        for d in donors:
            ok = 0, 0
            hits = []
            for s in seeds:
                ks = [f'{s}|{d}|{p}' for p in tri]
                if not all(k in cells for k in ks):
                    continue
                v = [cells[k]['P10'] for k in ks]
                hits.append(v[0] > v[1] > v[2])
            if hits:
                print(f'    {NAME.get(d, d):<13} P10 H(u) > no entropy > H(a) in '
                      f'{sum(hits)}/{len(hits)} seeds')
    print('    The diagonal reproduces the on-policy numbers; the off-diagonal')
    print('    entries test whether the ordering survives a shared state set.')

    # Self-donor tendency, reported at BOTH levels. The seed-averaged statement
    # and the policy-seed statement are not the same, and quoting only the
    # former as exceptionless would overstate it.
    print(f'\n  self-donor tendency')
    n_ok, exc = 0, []
    for p in pols:
        for s in seeds:
            own = cells.get(f'{s}|{p}|{p}', {}).get('P10')
            oth = {d: cells[f'{s}|{d}|{p}']['P10'] for d in donors
                   if d != p and f'{s}|{d}|{p}' in cells}
            if own is None or not oth:
                continue
            lo = min(oth.values())
            if own <= lo:
                n_ok += 1
            else:
                exc.append((p, s, own, min(oth, key=oth.get), lo))
    tot = n_ok + len(exc)
    print(f'    lowest P10 on its own donor set in {n_ok}/{tot} policy-seed cases')
    for p, s, own, who, lo in exc:
        print(f'      exception: {NAME[p]} seed {s}: own {own:.4f}% vs '
              f'{NAME.get(who, who)} donor {lo:.4f}%  ({own - lo:+.4f} pp)')
    print('    Consistent with policy-state-distribution co-adaptation; the')
    print('    matrix does not establish why it occurs.')

    # effect-scale comparison, not a test
    spans = []
    for p in pols:
        v = [np.mean([cells[f'{s}|{d}|{p}']['P10'] for s in seeds
                      if f'{s}|{d}|{p}' in cells]) for d in donors]
        v = [x for x in v if np.isfinite(x)]
        if v:
            spans.append(max(v) - min(v))
    if spans and 'latent' in pols and 'executed' in pols and 'pooled' in donors:
        g = (np.mean([cells[f'{s}|pooled|latent']['P10'] for s in seeds])
             - np.mean([cells[f'{s}|pooled|executed']['P10'] for s in seeds]))
        print(f'\n    largest donor-induced span in seed-averaged P10 for any one '
              f'policy: {max(spans):.2f} pp')
        print(f'    pooled H(u) - H(a) separation: {g:.2f} pp  '
              f'({g / max(spans):.2f}x)   effect-scale comparison, not a test')


if __name__ == '__main__':
    main()

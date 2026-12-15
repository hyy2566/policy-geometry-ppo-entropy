#!/usr/bin/env python3
"""
myoleg_eval_core.py
===================
One evaluation function for every table in the paper, with the protocol
recorded in the output so any number can be traced back to how it was produced.

Why this exists
---------------
Two independent evaluation implementations were in use and they disagree by
about 10% on R_stoch:

    run_full_battery.py  (fed supp_results -> dump_full_metrics -> Table 1)
        horizon 1000, env.reset(seed=seed_base+ep), torch RNG unseeded
    verify_table1.py     (the later verification)
        horizon 1500, env.reset() unseeded, torch RNG unseeded

The 1500 cap never binds because the envs truncate at 1000, so the operative
difference is the reset seeding. Reference-state initialisation draws the start
phase from env.np_random, so seeded resets pin 30 specific gait phases while
unseeded resets draw 30 others.

That this is an evaluation difference and not a checkpoint difference is
directly measurable: on Symmetric-tau the mean log sigma read out of the
checkpoint reproduces the paper to 0.0001, while R_stoch from the same
checkpoint differs by +10.8%. log sigma is a parameter read; R_stoch needs
rollouts.

Canonical protocol (v1)
-----------------------
    horizon               1000 control steps (4 s at 250 Hz)
    episodes              30 per seed
    reset seeds           eval_seed_base + episode index, identical across
                          every execution rule so the comparison is paired
    torch RNG             reseeded per episode, so stochastic execution is
                          reproducible and paired with the deterministic run
    saturation            fraction of |a| within 0.05 of either bound,
                          measured on the action the ENVIRONMENT receives
    execution rules       'sample', 'deterministic' (clip(mu) for Gaussian,
                          mode for Beta), and any extra rule passed in

Use --protocol legacy_battery / legacy_verify to reproduce either old pipeline
exactly; run both and the difference is quantified rather than argued about.
"""

import hashlib
import os
import platform
import sys
import time

import numpy as np

PROTOCOL_VERSION = 'myoleg-eval-v1'

PROTOCOLS = {
    'canonical': dict(
        max_steps=1000, n_episodes=30, seed_resets=True, eval_seed_base=0,
        torch_seed_per_episode=True,
        note='paired reset seeds and paired torch RNG across execution rules'),
    'legacy_battery': dict(
        max_steps=1000, n_episodes=30, seed_resets=True, eval_seed_base=0,
        torch_seed_per_episode=False,
        note='run_full_battery.py: seeded resets, torch RNG free-running'),
    'legacy_verify': dict(
        max_steps=1500, n_episodes=30, seed_resets=False, eval_seed_base=None,
        torch_seed_per_episode=False,
        note='verify_table1.py: unseeded resets, torch RNG free-running'),
}

SAT_MARGIN = 0.05      # ABSOLUTE distance from a bound, not a fraction of the range


def saturation_mask(action, low, high, margin=SAT_MARGIN):
    """Within `margin` of either action bound, measured on the EXECUTED action.

    The margin is absolute, not a fraction of the range: on the muscle box
    [0, 1] that is a <= 0.05 or a >= 0.95, and on the motor box [-1, 1] it is
    |a| >= 0.95. Using a range fraction instead would make the motor threshold
    |a| >= 0.90, which is a different statistic.

    Hard-coding the muscle box was the bug that reported motor saturation as
    61.6% instead of ~10%: every motor action below +0.05 counted as saturated.
    """
    a = np.asarray(action, dtype=np.float64)
    low = np.asarray(low, dtype=np.float64)
    high = np.asarray(high, dtype=np.float64)
    if a.shape[-1] != low.shape[-1]:
        raise ValueError(f'action dim {a.shape[-1]} != action space dim {low.shape[-1]}')
    executed = np.clip(a, low, high)          # out-of-box samples count as saturated
    return (executed <= low + margin) | (executed >= high - margin)


def file_hash(path=None):
    p = path or os.path.abspath(__file__)
    try:
        with open(p, 'rb') as f:
            return hashlib.sha256(f.read()).hexdigest()[:12]
    except Exception:
        return None


def protocol_metadata(protocol, env, ckpt_path=None, ckpt_steps=None, extra=None):
    """Everything needed to reproduce a number, stored next to the number."""
    p = dict(PROTOCOLS[protocol])
    md = {
        'protocol_version': PROTOCOL_VERSION,
        'protocol_name': protocol,
        'eval_core_sha256_12': file_hash(),
        'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S'),
        'python': sys.version.split()[0],
        'platform': platform.platform(),
        'checkpoint': ckpt_path,
        'checkpoint_num_timesteps': ckpt_steps,
        'environment_class': type(getattr(env, 'env', env)).__name__ if env is not None else None,
        'wrapper_class': type(env).__name__ if env is not None else None,
        'saturation_definition': 'absolute distance <= margin from either bound '
                                 'of the environment action space',
        'saturation_margin_abs': SAT_MARGIN,
    }
    sp = getattr(env, 'action_space', None)
    if sp is not None and hasattr(sp, 'low'):
        md['action_dim'] = int(np.asarray(sp.low).size)
        md['action_low'] = float(np.asarray(sp.low).min())
        md['action_high'] = float(np.asarray(sp.high).max())
        md['actuator_type'] = ('motor' if md['action_low'] < 0 else 'muscle')
    md.update(p)
    for k in ('c3d_path', 'n_muscles'):
        v = getattr(env, k, None) or getattr(getattr(env, 'env', None), k, None)
        if v is not None:
            md[k] = v
    # the hybrid model always carries 80 muscles; recording that next to a
    # 14-dim motor action space reads as if the policy drove 80 actuators
    if md.get('actuator_type') == 'motor':
        md['n_muscles_in_model'] = md.pop('n_muscles', None)
        md['n_muscles'] = None
    if extra:
        md.update(extra)
    return md


def _select_action(model, obs, execution, th):
    """Execution rules. 'deterministic' means whatever SB3 calls deterministic
    for that distribution: clip(mu) for a Gaussian, the mode for Beta. Those
    are NOT the same statistic, which is why the Beta deployment number needs
    its own table rather than sharing an R_det column."""
    if execution == 'sample':
        a, _ = model.predict(obs, deterministic=False)
    elif execution == 'deterministic':
        a, _ = model.predict(obs, deterministic=True)
    else:
        raise ValueError(f'unknown execution rule: {execution}')
    return a


def run_episodes(model, env, execution, protocol='canonical', n_episodes=None,
                 collect_actions=False, verbose=False):
    """Returns per-episode returns and lengths plus pooled saturation.

    Saturation is measured on the action handed to env.step(). For policies
    whose action space is not the activation box (the tanh runs act in a
    pre-squash u space) the caller must transform first, or the number is
    meaningless."""
    import torch as th
    cfg = PROTOCOLS[protocol]
    sp = env.action_space
    a_low, a_high = np.asarray(sp.low, dtype=np.float64), np.asarray(sp.high, dtype=np.float64)
    n_eps = n_episodes or cfg['n_episodes']
    base = cfg['eval_seed_base']
    returns, lengths, sat_hits, sat_n = [], [], 0, 0
    trajs = []

    for ep in range(n_eps):
        if cfg['torch_seed_per_episode'] and base is not None:
            th.manual_seed(base + ep)
        if cfg['seed_resets'] and base is not None:
            out = env.reset(seed=base + ep)
        else:
            out = env.reset()
        obs = out[0] if isinstance(out, tuple) else out

        ep_r, n, acts = 0.0, 0, []
        for _ in range(cfg['max_steps']):
            a = _select_action(model, obs, execution, th)
            arr = np.asarray(a, dtype=np.float64)
            sat_hits += int(np.sum(saturation_mask(arr, a_low, a_high)))
            sat_n += int(arr.size)
            if collect_actions:
                acts.append(arr)
            step = env.step(a)
            obs, r = step[0], step[1]
            done = bool(step[2]) or bool(step[3])
            ep_r += float(r)
            n += 1
            if done:
                break
        returns.append(ep_r)
        lengths.append(n)
        if collect_actions:
            trajs.append(np.asarray(acts))
        if verbose and (ep + 1) % 10 == 0:
            print(f'      [{execution}] {ep + 1}/{n_eps}  running mean R = {np.mean(returns):.0f}')

    R, L = np.asarray(returns), np.asarray(lengths)
    out = {
        'execution': execution,
        'n_episodes': int(n_eps),
        'R_mean': float(R.mean()), 'R_std': float(R.std(ddof=0)),
        'R_sem': float(R.std(ddof=1) / np.sqrt(len(R))) if len(R) > 1 else 0.0,
        'saturation_pct': float(100.0 * sat_hits / max(1, sat_n)),
        'length_mean': float(L.mean()),
        'fall_rate': float(np.mean(L < cfg['max_steps'])),
        'returns': R.tolist(), 'lengths': L.tolist(),
    }
    if collect_actions:
        out['_trajectories'] = trajs
    return out


def evaluate_checkpoint(model, env, protocol='canonical', n_episodes=None,
                        executions=('sample', 'deterministic'),
                        ckpt_path=None, ckpt_steps=None, verbose=False):
    """Full evaluation of one checkpoint under one protocol."""
    res = {'metadata': protocol_metadata(protocol, env, ckpt_path, ckpt_steps)}
    for ex in executions:
        res[ex] = run_episodes(model, env, ex, protocol=protocol,
                               n_episodes=n_episodes, verbose=verbose)
    if 'sample' in res and 'deterministic' in res:
        rs = res['sample']['R_mean']
        res['ratio_det_over_stoch'] = float(res['deterministic']['R_mean'] / rs) if rs else float('nan')
    # names matching the historical keys, so downstream code needs no changes
    if 'sample' in res:
        res['R_stoch_mean'] = res['sample']['R_mean']
        res['R_stoch_std'] = res['sample']['R_std']
        res['sat_stoch'] = res['sample']['saturation_pct']
    if 'deterministic' in res:
        res['R_det_mean'] = res['deterministic']['R_mean']
        res['R_det_std'] = res['deterministic']['R_std']
        res['sat_det'] = res['deterministic']['saturation_pct']
        res['ratio'] = res.get('ratio_det_over_stoch', float('nan'))
    return res


def compare_protocols(model, env, protocols=('canonical', 'legacy_battery', 'legacy_verify'),
                      n_episodes=None, ckpt_path=None, ckpt_steps=None):
    """Run the same checkpoint under several protocols. This is what settles
    which pipeline produced a given published number."""
    out = {}
    for p in protocols:
        print(f'    protocol {p}: {PROTOCOLS[p]["note"]}')
        out[p] = evaluate_checkpoint(model, env, protocol=p, n_episodes=n_episodes,
                                     ckpt_path=ckpt_path, ckpt_steps=ckpt_steps)
    ref = out[protocols[0]]
    print(f'\n    {"protocol":<18}{"R_stoch":>10}{"R_det":>10}{"ratio":>9}'
          f'{"sat%":>8}{"vs " + protocols[0]:>14}')
    for p in protocols:
        r = out[p]
        d = (r['R_stoch_mean'] - ref['R_stoch_mean']) / max(ref['R_stoch_mean'], 1e-9) * 100
        print(f'    {p:<18}{r["R_stoch_mean"]:>10.0f}{r["R_det_mean"]:>10.0f}'
              f'{r["ratio"]:>9.4f}{r["sat_stoch"]:>8.2f}{d:>13.1f}%')
    return out


def _selftest():
    ok = True

    def chk(name, got, want):
        nonlocal ok
        good = np.array_equal(np.asarray(got), np.asarray(want))
        ok = ok and good
        print(f'    {"PASS" if good else "FAIL"}  {name}: {np.asarray(got).astype(int)} '
              f'(expected {np.asarray(want).astype(int)})')

    print('\n  saturation_mask regression tests')
    chk('muscle [0,1]',
        saturation_mask(np.array([0.04, 0.50, 0.96]), np.zeros(3), np.ones(3)),
        [True, False, True])
    chk('motor [-1,1]',
        saturation_mask(np.array([-0.96, -0.90, 0.90, 0.96]), -np.ones(4), np.ones(4)),
        [True, False, False, True])
    chk('out of box clipped in',
        saturation_mask(np.array([-1.4, 1.3]), -np.ones(2), np.ones(2)),
        [True, True])
    chk('motor mid-range is NOT saturated (the old bug)',
        saturation_mask(np.array([0.0, 0.03, -0.04]), -np.ones(3), np.ones(3)),
        [False, False, False])
    chk('muscle near-zero IS saturated',
        saturation_mask(np.array([0.0, 0.03, 0.5]), np.zeros(3), np.ones(3)),
        [True, True, False])
    print(f'\n  {"all passed" if ok else "FAILURES PRESENT"}')
    return ok


if __name__ == '__main__':
    print(f'  {PROTOCOL_VERSION}   sha256[:12] = {file_hash()}')
    _selftest()
    for k, v in PROTOCOLS.items():
        print(f'\n  {k}')
        for kk, vv in v.items():
            print(f'    {kk:<24}{vv}')

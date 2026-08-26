#!/usr/bin/env python3
"""
collect_action_traces.py
========================
Collects short executed-action traces for Figure 2 Panel A: a Motor policy and a
Filter (clipped-Gaussian muscle) policy, so a reader can see boundary-dominated
control directly rather than inferring it from a summary statistic.

This is the only figure input that cannot be produced from existing result
files; everything else in `make_figures.py` reads the frozen JSONs and logs.

Both traces are put on a common normalised axis so the panels are comparable:

    Motor   a in [-1, 1]      y = a
    Filter  a in [ 0, 1]      y = 2a - 1

Under that normalisation the project's saturation rule `a <= 0.05 or a >= 0.95`
becomes `|y| >= 0.9` for both, the same threshold used throughout.

Protocol matches the canonical evaluation: fixed reset seed, torch reseeded, and
the executed action recorded, not the pre-clip latent.

Usage
-----
    python collect_action_traces.py
    python collect_action_traces.py --steps 500 --episode-seed 0 --out fig_traces.json
"""

import argparse
import json

import numpy as np


def collect(model, env, n_steps, seed, th, transform):
    th.manual_seed(seed)
    out = env.reset(seed=seed)
    obs = out[0] if isinstance(out, tuple) else out
    A = []
    for _ in range(n_steps):
        a, _ = model.predict(obs, deterministic=False)
        arr = np.asarray(a, dtype=np.float64)
        A.append(transform(arr))
        step = env.step(a)
        obs = step[0]
        if bool(step[2]) or bool(step[3]):
            out = env.reset(seed=seed)
            obs = out[0] if isinstance(out, tuple) else out
    return np.asarray(A)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=500)
    ap.add_argument('--episode-seed', type=int, default=0)
    ap.add_argument('--c3d', type=str, default='02_01.c3d')
    ap.add_argument('--motor-ckpt', type=str,
                    default=r'checkpoints_ppo\ppo_78000000_steps.zip')
    ap.add_argument('--filter-ckpt', type=str,
                    default=r'checkpoints_muscle_actdyn_seed1\muscle_actdyn_seed1_145001160_steps.zip')
    ap.add_argument('--out', type=str, default='fig_traces.json')
    args = ap.parse_args()

    import torch as th
    from stable_baselines3 import PPO

    res = {}

    # ---- Motor: 14 actuators, action box [-1, 1], already normalised ----
    from myoleg_hybrid_env import MyoLegHybridEnv
    env = MyoLegHybridEnv(mode='motor', c3d_path=args.c3d)
    m = PPO.load(args.motor_ckpt, env=env, device='cpu')
    A = collect(m, env, args.steps, args.episode_seed, th, lambda x: x)
    res['motor'] = {'actions': A.tolist(), 'action_dim': int(A.shape[1]),
                    'checkpoint': args.motor_ckpt, 'native_low': -1.0,
                    'native_high': 1.0, 'note': 'already in [-1,1]'}
    print(f'  motor   {A.shape}  |y|>=0.9 in {(np.abs(A) >= 0.9).mean() * 100:.2f}% of entries')
    env.close()

    # ---- Filter: 80 muscles, action box [0, 1], mapped to [-1, 1] ----
    from step2_train_muscle_actdyn_seeds import MyoLegMuscleEnvActDyn
    env = MyoLegMuscleEnvActDyn(c3d_path=args.c3d)
    m = PPO.load(args.filter_ckpt, env=env, device='cpu')
    A = collect(m, env, args.steps, args.episode_seed, th, lambda x: 2.0 * x - 1.0)
    # The Filter policy acts in [0,1]; the figure axis is the normalised [-1,1].
    # Assert the mapping actually happened, so a future edit cannot silently
    # plot raw activations on an axis labelled y = 2a - 1.
    assert A.min() < -0.05, ('the [0,1] -> [-1,1] mapping did not take effect: '
                             f'min={A.min():.4f}, expected negative values')
    assert -1.0001 <= A.min() and A.max() <= 1.0001, 'y out of [-1,1]'
    res['filter'] = {'actions': A.tolist(), 'action_dim': int(A.shape[1]),
                     'checkpoint': args.filter_ckpt, 'native_low': 0.0,
                     'native_high': 1.0, 'note': 'mapped y = 2a - 1'}
    print(f'  filter  {A.shape}  |y|>=0.9 in {(np.abs(A) >= 0.9).mean() * 100:.2f}% of entries')
    env.close()

    # Deterministic selection rule, stated so the panel cannot be read as a
    # hand-picked segment: the first N control steps of the episode with the
    # given reset seed, stochastic execution, no segment search.
    res['meta'] = {'selection_rule': 'first N control steps of the episode at the '
                                     'given reset seed; no segment was searched for',
                   'n_steps': args.steps, 'episode_seed': args.episode_seed,
                   'normalisation': 'y in [-1,1]; saturation |y| >= 0.9',
                   'execution': 'stochastic'}
    with open(args.out, 'w') as f:
        json.dump(res, f)
    print(f'\n  saved {args.out}')


if __name__ == '__main__':
    main()

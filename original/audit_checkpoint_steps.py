#!/usr/bin/env python3
"""
audit_checkpoint_steps.py
=========================
Reads the true num_timesteps stored INSIDE each SB3 checkpoint and prints it
next to the filename, so every number in Table 1 can be traced to a known
amount of compute.

Why this is needed
------------------
Table 1 states "n=3 each, 145M" for Override, Filter, Symmetric tau and Beta,
but the checkpoints those numbers came from are *_best.zip, which is saved
whenever the running-mean reward improves. That is a reward-selected file at an
unknown step, and it differs per seed. Separately, the Filter seed 0 run
(step2_train_muscle_ppo_actdyn.py) continued to 150,501,216 steps while seeds 1
and 2 stopped at 145,001,160, so "matched compute" cannot be assumed.

No torch or stable-baselines3 needed: an SB3 .zip contains a "data" member that
is plain JSON with num_timesteps in it, so this reads in milliseconds and can
run while training occupies the GPU.

Usage
-----
    python audit_checkpoint_steps.py
    python audit_checkpoint_steps.py --pattern "checkpoints_muscle_*/*_best.zip"
"""

import argparse
import glob
import json
import os
import re
import zipfile


def steps_in(path):
    """num_timesteps as stored by SB3, plus anything else worth seeing."""
    try:
        with zipfile.ZipFile(path) as z:
            if 'data' not in z.namelist():
                return None, 'no "data" member'
            d = json.loads(z.read('data').decode('utf-8'))
    except Exception as e:
        return None, f'{type(e).__name__}: {e}'
    n = d.get('num_timesteps')
    extra = []
    for k in ('ent_coef', 'learning_rate', 'n_steps', 'batch_size', 'n_epochs'):
        v = d.get(k)
        if isinstance(v, (int, float)):
            extra.append(f'{k}={v}')
    return n, ' '.join(extra)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pattern', nargs='+', default=[
        'checkpoints_muscle_ppo/*_best.zip',
        'checkpoints_muscle_ppo/*_final.zip',
        'checkpoints_muscle_ppo_seed*/*_best.zip',
        'checkpoints_muscle_ppo_actdyn/*_best.zip',
        'checkpoints_muscle_ppo_actdyn/*_final.zip',
        'checkpoints_muscle_actdyn_seed*/*_best.zip',
        'checkpoints_muscle_actdyn_seed*/*_final.zip',
        'checkpoints_muscle_symtau25_seed*/*_best.zip',
        'checkpoints_muscle_beta_seed*/*_best.zip',
        'checkpoints_muscle_beta_seed*/*_final.zip',
        'checkpoints_motor_seed*/*_best.zip',
        'checkpoints_ppo_extended/*_best.zip',
    ])
    ap.add_argument('--target', type=int, default=145_000_000)
    args = ap.parse_args()

    paths = []
    for p in args.pattern:
        paths += sorted(glob.glob(p))
    if not paths:
        print('  nothing matched -- run from .')
        return

    print(f'\n  {"num_timesteps":>15}{"vs 145M":>12}   file')
    print(f'  {"-" * 78}')
    rows = []
    for p in paths:
        n, note = steps_in(p)
        rows.append((p, n, note))
        if n is None:
            print(f'  {"?":>15}{"":>12}   {p}   ({note})')
        else:
            d = n - args.target
            print(f'  {n:>15,}{d:>+12,}   {p}')

    good = [(p, n) for p, n, _ in rows if n]
    if good:
        ns = [n for _, n in good]
        print(f'\n  {len(good)} checkpoints, span {min(ns):,} to {max(ns):,} '
              f'(range {max(ns) - min(ns):,})')
        far = [(p, n) for p, n in good if abs(n - args.target) > 1_000_000]
        if far:
            print(f'\n  More than 1M steps from {args.target:,}:')
            for p, n in far:
                print(f'    {n:>15,}   {p}')
            print('\n  Any of these that feed a "145M" cell in Table 1 needs either')
            print('  a corrected step count in the caption or re-evaluation at the')
            print('  matched checkpoint.')
        else:
            print(f'\n  All within 1M of {args.target:,}.')

    print('\n  Note: *_best.zip is selected on running-mean reward, so its step')
    print('  count is whatever step happened to be best for that seed. For a')
    print('  matched-compute table, evaluate *_<steps>_steps.zip instead.')


if __name__ == '__main__':
    main()

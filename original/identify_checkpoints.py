#!/usr/bin/env python3
"""
identify_checkpoints.py
=======================
Answers "what actually is this checkpoint" for any set of SB3 archives:
step count, action/observation dims, mean log_std, and a fingerprint of the
policy weights so two files can be proved identical or different.

The fingerprint matters here because checkpoints_ppo/ppo_78000000_steps.zip and
checkpoints_ppo_extended/ppo_motor_extended_78000016_steps.zip report the same
observation shape and the same mean log_std to three decimals, 16 steps apart.
Either they are the same policy saved twice, or they are 16 steps of training
apart; only the weights distinguish those.

Fast mode reads num_timesteps straight out of the archive's JSON 'data' member
and needs no torch. --deep additionally loads the policy tensors.

Usage
-----
    python identify_checkpoints.py "checkpoints_motor_seed*/*.zip"
    python identify_checkpoints.py --deep ^
        "checkpoints_ppo/ppo_78000000_steps.zip" ^
        "checkpoints_ppo_extended/*.zip" ^
        "checkpoints_motor_seed1/*.zip"
"""

import argparse
import glob
import hashlib
import io
import json
import os
import zipfile


def shallow(path):
    try:
        with zipfile.ZipFile(path) as z:
            if 'data' not in z.namelist():
                return {'error': 'no data member'}
            d = json.loads(z.read('data').decode('utf-8'))
    except Exception as e:
        return {'error': f'{type(e).__name__}: {e}'}
    return {'num_timesteps': d.get('num_timesteps'),
            'ent_coef': d.get('ent_coef'),
            'n_steps': d.get('n_steps'),
            'n_epochs': d.get('n_epochs'),
            'batch_size': d.get('batch_size')}


def deep(path):
    """Policy tensors: dims, log_std, and a sha256 over every parameter."""
    import torch as th
    out = {}
    try:
        with zipfile.ZipFile(path) as z:
            name = 'policy.pth' if 'policy.pth' in z.namelist() else None
            if name is None:
                return {'deep_error': 'no policy.pth'}
            sd = th.load(io.BytesIO(z.read(name)), map_location='cpu',
                         weights_only=False)
    except Exception as e:
        return {'deep_error': f'{type(e).__name__}: {e}'}

    h = hashlib.sha256()
    for k in sorted(sd.keys()):
        v = sd[k]
        if hasattr(v, 'detach'):
            arr = v.detach().cpu().contiguous().numpy()
            h.update(k.encode())
            h.update(arr.tobytes())
    out['weight_sha256_12'] = h.hexdigest()[:12]

    for k, v in sd.items():
        if k.endswith('log_std'):
            a = v.detach().cpu().numpy().ravel()
            out['action_dim'] = int(a.size)
            out['log_std_mean'] = float(a.mean())
            out['log_std_std'] = float(a.std())
        if k.endswith('action_net.weight'):
            out['action_net_out'] = int(v.shape[0])
        if 'features_extractor' not in k and k.endswith('.weight') and v.dim() == 2:
            out.setdefault('first_layer_in', int(v.shape[1]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('patterns', nargs='+')
    ap.add_argument('--deep', action='store_true',
                    help='Load policy tensors for dims, log_std and a weight hash')
    args = ap.parse_args()

    paths = []
    for p in args.patterns:
        paths += sorted(glob.glob(p))
    if not paths:
        print('  nothing matched')
        return

    rows = []
    for p in paths:
        r = {'path': p}
        r.update(shallow(p))
        if args.deep:
            r.update(deep(p))
        rows.append(r)

    if args.deep:
        print(f'\n  {"steps":>13}{"aDim":>6}{"log_std":>10}{"sd":>8}'
              f'{"weight sha256":>16}   file')
        print(f'  {"-" * 92}')
        for r in rows:
            n = r.get('num_timesteps')
            print(f'  {n:>13,}' if n else f'  {"?":>13}', end='')
            print(f'{r.get("action_dim", "?"):>6}'
                  f'{r.get("log_std_mean", float("nan")):>+10.4f}'
                  f'{r.get("log_std_std", float("nan")):>8.4f}'
                  f'{str(r.get("weight_sha256_12", r.get("deep_error", "?"))):>16}'
                  f'   {r["path"]}')
        by_hash = {}
        for r in rows:
            by_hash.setdefault(r.get('weight_sha256_12'), []).append(r['path'])
        dup = {k: v for k, v in by_hash.items() if k and len(v) > 1}
        if dup:
            print('\n  Byte-identical policies:')
            for k, v in dup.items():
                print(f'    {k}')
                for p in v:
                    print(f'      {p}')
            print('    -> same weights, so any step-count difference is only in')
            print('       when the archive was written, not in training.')
        else:
            print('\n  All policies have distinct weights.')
    else:
        print(f'\n  {"steps":>13}   file')
        for r in rows:
            n = r.get('num_timesteps')
            print(f'  {n:>13,}   {r["path"]}' if n
                  else f'  {"?":>13}   {r["path"]}  ({r.get("error")})')


if __name__ == '__main__':
    main()

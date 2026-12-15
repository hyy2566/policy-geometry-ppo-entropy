#!/usr/bin/env python3
"""motor_5pct_threshold.py  (v2: calls the frozen myoleg_eval_core canonical protocol)

Motor aggregate at the 5%-of-range threshold |a|>=0.90.
Run:
    python motor_5pct_threshold.py --seed 0   (then 1, 2)
Checkpoints resolve by the verify_table1 rule (the *_steps.zip closest to
78,000,000; seed 0 lives in checkpoints_ppo). --ckpt overrides.

Implementation: core.run_episodes(..., 'sample', protocol='canonical',
collect_actions=True) -- the exact action batch behind Table 1's 9.49%; both
|a|>=0.90 and |a|>=0.95 are counted on it, and the latter must equal the run's
saturation_pct bit-for-bit (built-in self-check).
"""
import argparse, glob, hashlib, json, os, re, zipfile
import numpy as np

TARGET = 78_000_000
SEED_DIRS = {0: r'.\checkpoints_ppo',
             1: r'.\checkpoints_motor_seed1',
             2: r'.\checkpoints_motor_seed2'}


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


def resolve(seed):
    d = SEED_DIRS[seed]
    best, bn = None, None
    for f in glob.glob(os.path.join(d, '*_steps.zip')):
        m = re.search(r'_(\d+)_steps\.zip$', os.path.basename(f))
        if not m:
            continue
        n = int(m.group(1))
        if bn is None or abs(n - TARGET) < abs(bn - TARGET):
            best, bn = f, n
    return best, bn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=None, choices=[0, 1, 2])
    ap.add_argument('--ckpt', default=None)
    ap.add_argument('--c3d', default=None)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()

    if a.ckpt is None:
        if a.seed is None:
            ap.error('provide --seed or --ckpt')
        a.ckpt, n = resolve(a.seed)
        if a.ckpt is None:
            raise SystemExit(f'seed {a.seed}: no *_steps.zip in {SEED_DIRS[a.seed]}')
        print(f'  resolved seed {a.seed}: {a.ckpt}  (steps={n:,}, target {TARGET:,})')
    if a.c3d is None:
        for f in ['02_01.c3d', 'data/02_01.c3d']:
            if os.path.exists(f):
                a.c3d = f
                break

    from stable_baselines3 import PPO
    from myoleg_hybrid_env import MyoLegHybridEnv
    import myoleg_eval_core as core

    env = MyoLegHybridEnv(mode='motor', c3d_path=a.c3d)
    model = PPO.load(a.ckpt, env=env, device=a.device)
    model.policy.set_training_mode(False)

    r = core.run_episodes(model, env, 'sample', protocol='canonical',
                          collect_actions=True, verbose=True)
    acts = np.concatenate([t.reshape(-1, t.shape[-1]) for t in r['_trajectories']], axis=0)
    ax = np.clip(acts, -1.0, 1.0)
    pct90 = 100.0 * np.mean(np.abs(ax) >= 0.90)
    pct95 = 100.0 * np.mean(np.abs(ax) >= 0.95)

    res = dict(
        seed=a.seed, checkpoint=a.ckpt,
        checkpoint_sha256_12=sha12(a.ckpt), checkpoint_steps=ckpt_steps(a.ckpt),
        protocol='canonical (myoleg_eval_core)',
        eval_core_sha256_12=core.file_hash(),
        n_actions=int(ax.size), R_stoch_mean=r['R_mean'],
        pct_ge_090=float(pct90), pct_ge_095=float(pct95),
        core_saturation_pct=r['saturation_pct'],
        selfcheck_pct95_equals_core=bool(abs(pct95 - r['saturation_pct']) < 1e-9),
    )
    print(json.dumps(res, indent=1, default=str))
    lbl = f's{a.seed}' if a.seed is not None else os.path.basename(a.ckpt)
    json.dump(res, open(a.out or f'motor_margin_{lbl}.json', 'w'), indent=1, default=str)
    print('saved ->', a.out or f'motor_margin_{lbl}.json')
    env.close()


if __name__ == '__main__':
    main()

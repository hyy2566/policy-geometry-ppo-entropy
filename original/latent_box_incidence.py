#!/usr/bin/env python3
"""latent_box_incidence.py  (v2, protocol-identical to eval_tanh_checkpoints.py)

Measures the MyoLeg [-10,10] latent interface-box incidence.
Run once per tanh-condition final checkpoint (9 total):
    python latent_box_incidence.py --ckpt <path> --label Hu_s0

Output (latent_box_<label>.json):
  component_rate_analytic   E_{s,i}[ P(|u_i|>10) ]     analytic from mu_i(s), sigma_i
  step_any_rate_analytic    E_s[ 1 - prod_i (1-p_i) ]  at least one component per step
  step_any_rate_empirical   empirical step-level count from sampled (pre-clip) u
  component_rate_empirical  empirical component-level count
  sat_closed_loop_check     5% occupancy of this run (should match tanh_eval JSONs)
  sb3_clip_lines            clip-related source lines of installed SB3 collect_rollouts
Protocol: canonical tanh-eval-v1 -- per-episode th.manual_seed and
np.random.RandomState(seed_base+ep), env.reset(seed=...), horizon 1000,
u = mu + sigma*eps clipped to [-10,10] before env.step (env squashes internally).
"""
import argparse, glob, hashlib, inspect, json, os, zipfile
import numpy as np

MAX_STEPS = 1000
SAT_MARGIN = 0.05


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


def norm_cdf(x):
    from math import erf, sqrt
    v = np.asarray(x, dtype=np.float64)
    return 0.5 * (1.0 + np.vectorize(erf)(v / sqrt(2.0)))


def squash(u):
    return 0.5 * (np.tanh(np.clip(np.asarray(u, np.float64), -10.0, 10.0)) + 1.0)


def mu_sigma(model, obs, th):
    obs_t = th.as_tensor(np.asarray(obs)[None], dtype=th.float32, device=model.device)
    with th.no_grad():
        d = model.policy.get_distribution(obs_t).distribution
        base = getattr(d, 'base_dist', d)
        return (base.mean.cpu().numpy().ravel().astype(np.float64),
                base.stddev.cpu().numpy().ravel().astype(np.float64))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--label', required=True)
    ap.add_argument('--n_episodes', type=int, default=30)
    ap.add_argument('--seed_base', type=int, default=0)
    ap.add_argument('--c3d', default=None)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()

    if a.c3d is None:
        for f in ['02_01.c3d', 'data/02_01.c3d']:
            if os.path.exists(f):
                a.c3d = f
                break

    import torch as th
    from stable_baselines3 import PPO
    from step2_train_muscle_tanh_env import MyoLegMuscleEnvTanh
    try:
        import step2_train_muscle_tanh_Ha  # (see module docstring)
    except Exception:
        pass

    from stable_baselines3.common.on_policy_algorithm import OnPolicyAlgorithm
    src = inspect.getsource(OnPolicyAlgorithm.collect_rollouts)
    clip_lines = [l.strip() for l in src.splitlines() if 'clip' in l.lower()]
    print('clip-related lines in SB3 collect_rollouts:')
    for l in clip_lines:
        print('   ', l)

    env = MyoLegMuscleEnvTanh(c3d_path=a.c3d)
    model = PPO.load(a.ckpt, env=env, device=a.device)
    model.policy.set_training_mode(False)

    comp_p, step_p = [], []
    emp_step = emp_comp = n_steps = n_comp = sat_hits = 0
    for ep in range(a.n_episodes):
        th.manual_seed(a.seed_base + ep)
        rng = np.random.RandomState(a.seed_base + ep)
        out = env.reset(seed=a.seed_base + ep)
        obs = out[0] if isinstance(out, tuple) else out
        for _ in range(MAX_STEPS):
            mu, sd = mu_sigma(model, obs, th)
            p = norm_cdf((-10.0 - mu) / sd) + 1.0 - norm_cdf((10.0 - mu) / sd)
            comp_p.append(float(p.mean()))
            step_p.append(float(1.0 - np.prod(1.0 - p)))
            eps = rng.randn(mu.size)
            u_raw = mu + sd * eps
            emp_step += int(np.abs(u_raw).max() > 10.0)
            emp_comp += int(np.sum(np.abs(u_raw) > 10.0))
            n_steps += 1
            n_comp += int(u_raw.size)
            u = np.clip(u_raw, -10.0, 10.0)
            sat_hits += int(np.sum((squash(u) <= SAT_MARGIN) | (squash(u) >= 1 - SAT_MARGIN)))
            step = env.step(u)
            obs = step[0]
            if bool(step[2]) or bool(step[3]):
                break

    res = dict(
        label=a.label, checkpoint=a.ckpt,
        checkpoint_sha256_12=sha12(a.ckpt), checkpoint_steps=ckpt_steps(a.ckpt),
        n_episodes=a.n_episodes, seed_base=a.seed_base, n_steps=n_steps,
        component_rate_analytic=float(np.mean(comp_p)),
        step_any_rate_analytic=float(np.mean(step_p)),
        component_rate_empirical=emp_comp / max(1, n_comp),
        step_any_rate_empirical=emp_step / max(1, n_steps),
        sat_closed_loop_check=100.0 * sat_hits / max(1, n_comp),
        sb3_clip_lines=clip_lines,
    )
    print(json.dumps({k: v for k, v in res.items() if k != 'sb3_clip_lines'}, indent=1))
    out = a.out or f'latent_box_{a.label}.json'
    json.dump(res, open(out, 'w'), indent=1)
    print('saved ->', out)
    env.close()


if __name__ == '__main__':
    main()

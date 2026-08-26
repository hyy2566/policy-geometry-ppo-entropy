#!/usr/bin/env python3
"""
Evaluate Beta-policy muscle PPO checkpoint with diagnostics directly
comparable to dump_full_metrics.py schema.

Output:
    supp_results/muscle_beta_seed{N}/results.json
        Same keys as existing results (stochastic, deterministic, det_stoch_ratio,
        permutation, ...) plus a 'beta_stats' block (analogous to log_std_stats
        for Gaussian policy).

Usage:
    python eval_muscle_beta.py --ckpt checkpoints_muscle_beta_seed0/muscle_beta_seed0_final.zip --seed 0
"""
import argparse
import json
import os
import warnings
import numpy as np
import torch as th
warnings.filterwarnings('ignore')

# Import env + Beta policy from train script (so PPO.load can find BetaPolicy)
from step2_train_muscle_beta import (
    MyoLegMuscleEnvFilter,
    BetaPolicy,
    BetaDistribution,
)


def run_episodes(model, env, n_eps, deterministic=False):
    returns, all_actions, ep_lens = [], [], []
    for _ in range(n_eps):
        obs, _ = env.reset()
        ep_ret, n_steps = 0.0, 0
        done = False
        ep_actions = []
        while not done:
            with th.no_grad():
                action, _ = model.predict(obs, deterministic=deterministic)
            ep_actions.append(action.copy())
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            ep_ret += float(reward)
            n_steps += 1
        returns.append(ep_ret)
        ep_lens.append(n_steps)
        all_actions.append(np.array(ep_actions))
    return np.array(returns), all_actions, np.array(ep_lens)


def run_permutation(model, env, n_perms=10, n_eps_per_perm=15):
    """Permutation drop: shuffle alpha,beta across action dims at policy level,
    then run episodes. For Beta policy, we permute the action_net output channels
    corresponding to alpha,beta blocks."""
    R_stoch_base, _, _ = run_episodes(model, env, 10, deterministic=False)
    R_base = float(R_stoch_base.mean())

    R_perms = []
    # Save original weights/biases
    W = model.policy.action_net.weight.data.clone()
    B = model.policy.action_net.bias.data.clone()
    D = W.shape[0] // 2  # action_dim

    rng = np.random.RandomState(42)
    for _ in range(n_perms):
        perm = rng.permutation(D)
        # action_net output layout: [alpha_1..D, beta_1..D]
        new_W = W.clone()
        new_B = B.clone()
        new_W[:D] = W[perm]
        new_W[D:] = W[D + perm]
        new_B[:D] = B[perm]
        new_B[D:] = B[D + perm]
        model.policy.action_net.weight.data = new_W
        model.policy.action_net.bias.data = new_B
        R_p, _, _ = run_episodes(model, env, n_eps_per_perm, deterministic=False)
        R_perms.append(float(R_p.mean()))
    # Restore
    model.policy.action_net.weight.data = W
    model.policy.action_net.bias.data = B

    R_perm_mean = float(np.mean(R_perms))
    drop_pct = (R_base - R_perm_mean) / max(abs(R_base), 1e-6) * 100.0
    return {
        'individual': R_perms,
        'R_mean': R_perm_mean,
        'R_base': R_base,
        'drop_pct': drop_pct,
    }


def sample_beta_params(model, env, n_samples=500):
    obs, _ = env.reset()
    alphas, betas = [], []
    for _ in range(n_samples):
        obs_t = th.as_tensor(obs[None], dtype=th.float32, device=model.device)
        with th.no_grad():
            features = model.policy.extract_features(obs_t)
            latent_pi, _ = model.policy.mlp_extractor(features)
            params = model.policy.action_net(latent_pi)
            model.policy.action_dist.proba_distribution(params)
            alphas.append(model.policy.action_dist._alpha[0].cpu().numpy())
            betas.append(model.policy.action_dist._beta[0].cpu().numpy())
        a = env.action_space.sample()
        obs, _, term, trunc, _ = env.step(a)
        if term or trunc:
            obs, _ = env.reset()
    return np.array(alphas), np.array(betas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--episodes', type=int, default=30)
    ap.add_argument('--c3d', type=str, default=None)
    ap.add_argument('--device', type=str, default='cuda')
    ap.add_argument('--out', default=None)
    ap.add_argument('--skip_permutation', action='store_true',
                    help='Skip permutation drop (faster, useful for quick checks)')
    args = ap.parse_args()

    if args.c3d is None:
        for f in ['02_01.c3d', 'data/02_01.c3d']:
            if os.path.exists(f):
                args.c3d = f
                break

    from stable_baselines3 import PPO
    print(f'Loading env (Filter config, c3d={args.c3d})...')
    env = MyoLegMuscleEnvFilter(c3d_path=args.c3d)
    env.reset(seed=args.seed)

    print(f'Loading model {args.ckpt}...')
    model = PPO.load(args.ckpt, env=env, device=args.device)

    print(f'Stochastic eval ({args.episodes} episodes)...')
    R_stoch, acts_stoch, len_stoch = run_episodes(model, env, args.episodes, deterministic=False)

    print(f'Deterministic eval ({args.episodes} episodes, Beta mode)...')
    R_det, acts_det, len_det = run_episodes(model, env, args.episodes, deterministic=True)

    flat_stoch = np.concatenate([a.flatten() for a in acts_stoch])
    flat_det = np.concatenate([a.flatten() for a in acts_det])
    sat_stoch = float(np.mean((flat_stoch < 0.05) | (flat_stoch > 0.95)))
    sat_det = float(np.mean((flat_det < 0.05) | (flat_det > 0.95)))

    print('Sampling α/β over states (500 samples)...')
    alphas, betas = sample_beta_params(model, env, n_samples=500)
    eff_sigma = np.sqrt(alphas * betas / ((alphas + betas)**2 * (alphas + betas + 1)))

    if not args.skip_permutation:
        print('Permutation drop (10 perms × 15 episodes)...')
        perm = run_permutation(model, env, n_perms=10, n_eps_per_perm=15)
    else:
        perm = None

    out = {
        'label': f'muscle_beta_seed{args.seed}',
        'ckpt': args.ckpt,
        'env_cls': 'MyoLegMuscleEnvFilter',
        'env_type': 'muscle_filter_beta',
        'policy_type': 'beta_chou2017',
        'action_dim': int(env.action_space.shape[0]),
        'action_range': [0.0, 1.0],
        'stochastic': {
            'R_mean': float(R_stoch.mean()),
            'R_std': float(R_stoch.std(ddof=0)),
            'R_ci95': float(1.96 * R_stoch.std(ddof=1) / np.sqrt(len(R_stoch))),
            'R_sem': float(R_stoch.std(ddof=1) / np.sqrt(len(R_stoch))),
            'saturation': sat_stoch,
            'n_episodes': args.episodes,
            'rewards': R_stoch.tolist(),
            'lengths': len_stoch.tolist(),
        },
        'deterministic': {
            'R_mean': float(R_det.mean()),
            'R_std': float(R_det.std(ddof=0)),
            'R_ci95': float(1.96 * R_det.std(ddof=1) / np.sqrt(len(R_det))),
            'R_sem': float(R_det.std(ddof=1) / np.sqrt(len(R_det))),
            'saturation': sat_det,
            'n_episodes': args.episodes,
            'rewards': R_det.tolist(),
            'lengths': len_det.tolist(),
        },
        'det_stoch_ratio': float(R_det.mean() / max(R_stoch.mean(), 1e-6)),
        'beta_stats': {
            'alpha_mean': float(alphas.mean()),
            'alpha_std': float(alphas.std(ddof=0)),
            'alpha_min': float(alphas.min()),
            'alpha_max': float(alphas.max()),
            'alpha_median': float(np.median(alphas)),
            'alpha_per_dim_mean': alphas.mean(axis=0).tolist(),
            'beta_mean': float(betas.mean()),
            'beta_std': float(betas.std(ddof=0)),
            'beta_min': float(betas.min()),
            'beta_max': float(betas.max()),
            'beta_median': float(np.median(betas)),
            'beta_per_dim_mean': betas.mean(axis=0).tolist(),
            'eff_sigma_mean': float(eff_sigma.mean()),
            'eff_sigma_std': float(eff_sigma.std(ddof=0)),
            'eff_sigma_min': float(eff_sigma.min()),
            'eff_sigma_max': float(eff_sigma.max()),
            'eff_sigma_per_dim_mean': eff_sigma.mean(axis=0).tolist(),
        },
    }
    if perm is not None:
        out['permutation'] = perm

    out_path = args.out or f'supp_results/muscle_beta_seed{args.seed}/results.json'
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2)

    # ============= Summary table =============
    print(f'\n{"="*70}')
    print(f'=== Beta-PPO seed {args.seed}  |  comparison vs Filter (paper Table 1) ===')
    print(f'{"="*70}')
    print(f'  {"Metric":<28} {"Beta":>16} {"Filter (ref)":>14}')
    print(f'  {"-"*60}')
    print(f'  {"R_stoch":<28} {R_stoch.mean():>16.1f} {12116.0:>14.1f}')
    print(f'  {"R_det":<28} {R_det.mean():>16.1f} {674.0:>14.1f}')
    print(f'  {"R_det/R_stoch":<28} {R_det.mean()/max(R_stoch.mean(),1e-6):>16.4f} {0.056:>14.4f}')
    print(f'  {"Sat @ 5% (stoch)":<28} {sat_stoch*100:>15.1f}% {89.0:>13.1f}%')
    print(f'  {"Sat @ 5% (det)":<28} {sat_det*100:>15.1f}% {"-":>14}')
    print(f'  {"α mean":<28} {alphas.mean():>16.2f} {"-":>14}')
    print(f'  {"α range":<28} {f"{alphas.min():.2f}-{alphas.max():.1f}":>16} {"-":>14}')
    print(f'  {"β mean":<28} {betas.mean():>16.2f} {"-":>14}')
    print(f'  {"β range":<28} {f"{betas.min():.2f}-{betas.max():.1f}":>16} {"-":>14}')
    print(f'  {"σ_eff mean":<28} {eff_sigma.mean():>16.3f} {"≈ 0.12":>14}')
    if perm is not None:
        print(f'  {"Permutation drop":<28} {perm["drop_pct"]:>15.1f}% {95.8:>13.1f}%')

    print(f'\n>>> Interpretation:')
    if alphas.mean() < 2.0 and sat_stoch > 0.7:
        print(f'    α,β near 1 + high saturation -> BANG-BANG PERSISTS without clipping')
        print(f'    -> H3 GENERALIZED: bang-bang is intrinsic to PPO on bounded space')
    elif alphas.mean() > 5.0 and sat_stoch < 0.3:
        print(f'    α,β > 5 + low saturation -> PRECISE CONTROL')
        print(f'    -> H3 REFINED: bang-bang IS the clipped-Gaussian artifact')
    else:
        print(f'    Intermediate regime -> partial bang-bang, mixed mechanism')

    print(f'\nSaved to: {out_path}')
    env.close()


if __name__ == '__main__':
    main()

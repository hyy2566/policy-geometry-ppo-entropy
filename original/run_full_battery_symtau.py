"""
Full battery analysis for symmetric-τ trained models.

CRITICAL: When evaluating a symmetric-τ trained policy, the env MUST also
have symmetric τ. Otherwise the policy is evaluated under different dynamics
than it was trained on, and results are uninterpretable.

This script wraps run_full_battery.py logic but:
  1. Loads env with default (asymmetric) τ
  2. PATCHES model.actuator_dynprm to symmetric τ (matches training)
  3. Then runs the full battery: log_std stats, R_stoch, R_det,
     saturation, permutation, per-muscle ablation

Usage:
    python run_full_battery_symtau.py --tau 0.025 --label symtau25_seed0 \\
        --ckpt checkpoints_muscle_symtau25_seed0/muscle_symtau25_seed0_best.zip
"""

import os
import sys
import argparse
import json
import numpy as np
import mujoco
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, r'.')


def patch_dynprm(env, tau_value, n_muscles=80):
    """In-place patch: set τ_act = τ_deact = tau_value for all muscles."""
    for i in range(n_muscles):
        env.model.actuator_dynprm[i, 0] = tau_value
        env.model.actuator_dynprm[i, 1] = tau_value
    # Verify
    assert abs(env.model.actuator_dynprm[0, 0] - tau_value) < 1e-6
    assert abs(env.model.actuator_dynprm[0, 1] - tau_value) < 1e-6


# ─────────────────────────────────────────────────────────────────────
# Custom env class with symmetric τ patched in-place
# ─────────────────────────────────────────────────────────────────────

import gymnasium as gym
from gymnasium import spaces


class MyoLegMuscleEnvSymTauEval(gym.Env):
    """Pure muscle env with symmetric τ patched. Filter preserved (no override).
    Used ONLY for evaluation of policies trained with symmetric τ."""

    metadata = {'render_modes': []}

    def __init__(self, c3d_path=None, tau_value=0.025):
        super().__init__()
        from myoleg_hybrid_env import MyoLegHybridEnv

        if c3d_path is None:
            for f in ['02_01.c3d', 'data/02_01.c3d']:
                if os.path.exists(f):
                    c3d_path = f
                    break

        self.env = MyoLegHybridEnv(mode='motor', c3d_path=c3d_path)
        self.n_muscles = self.env.n_muscles
        self.tau_value = tau_value

        # Patch τ to symmetric
        patch_dynprm(self.env, tau_value, self.n_muscles)

        self.action_space = spaces.Box(
            low=0.0, high=1.0,
            shape=(self.n_muscles,),
            dtype=np.float32,
        )
        self.observation_space = self.env.observation_space

        self.model = self.env.model
        self.data = self.env.data
        self.dt = self.env.dt
        self.frame_skip = self.env.frame_skip

    def reset(self, seed=None, **kwargs):
        return self.env.reset(seed=seed, **kwargs)

    def step(self, muscle_action):
        muscle_action = np.clip(muscle_action, 0.0, 1.0)
        env = self.env

        env.data.ctrl[env.muscle_idx] = muscle_action
        env.data.ctrl[env.motor_idx] = 0.0

        # No data.act override; symmetric filter integrates
        for _ in range(env.frame_skip):
            mujoco.mj_step(env.model, env.data)

        env.steps += 1
        env._advance_phase()

        obs = env._get_obs()
        if not np.all(np.isfinite(obs)):
            obs = np.nan_to_num(obs, nan=0.0)

        dummy_motor_action = np.zeros(14, dtype=np.float32)
        reward, terminated, info = env._compute_reward(dummy_motor_action)
        truncated = env.steps >= 1000

        info['mean_activation'] = float(np.mean(muscle_action))
        info['max_activation'] = float(np.max(muscle_action))

        return obs, float(reward), terminated, truncated, info

    def close(self):
        self.env.close()


# ─────────────────────────────────────────────────────────────────────
# Battery analysis (mirrors run_full_battery.py logic)
# ─────────────────────────────────────────────────────────────────────

def make_env_factory(tau_value, c3d_path):
    def make():
        return MyoLegMuscleEnvSymTauEval(c3d_path=c3d_path, tau_value=tau_value)
    return make


def run_episodes(env, model, n_eps, deterministic, override_log_std=None, seed_offset=0):
    """Run n_eps episodes. If override_log_std given, replace policy log_std."""
    import torch

    rewards = []
    lengths = []
    saturations = []
    successes = 0

    # Optionally swap log_std
    saved_log_std = None
    if override_log_std is not None:
        saved_log_std = model.policy.log_std.data.clone()
        model.policy.log_std.data = torch.tensor(
            override_log_std, dtype=saved_log_std.dtype, device=saved_log_std.device
        )

    try:
        for ep in range(n_eps):
            obs, info = env.reset(seed=seed_offset + ep)
            ep_reward = 0.0
            ep_length = 0
            ep_actions = []
            done = False
            while not done:
                action, _ = model.predict(obs, deterministic=deterministic)
                ep_actions.append(action.copy())
                obs, reward, terminated, truncated, info = env.step(action)
                ep_reward += reward
                ep_length += 1
                done = terminated or truncated
            rewards.append(ep_reward)
            lengths.append(ep_length)
            ep_actions = np.array(ep_actions)
            sat = ((ep_actions < 0.05) | (ep_actions > 0.95)).mean()
            saturations.append(sat)
            if ep_length >= 1000:
                successes += 1
    finally:
        if saved_log_std is not None:
            model.policy.log_std.data = saved_log_std

    rewards = np.array(rewards)
    return {
        'rewards': rewards.tolist(),
        'lengths': lengths,
        'R_mean': float(rewards.mean()),
        'R_std': float(rewards.std()),
        'R_ci': [float(np.percentile(rewards, 2.5)), float(np.percentile(rewards, 97.5))],
        'success_rate': successes / n_eps,
        'saturation': float(np.mean(saturations)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tau', type=float, default=0.025)
    parser.add_argument('--label', type=str, required=True)
    parser.add_argument('--ckpt', type=str, required=True)
    parser.add_argument('--c3d', type=str, default='02_01.c3d')
    parser.add_argument('--n_eps_stoch', type=int, default=30)
    parser.add_argument('--n_eps_det', type=int, default=30)
    parser.add_argument('--n_perms', type=int, default=10)
    parser.add_argument('--n_eps_perm', type=int, default=15)
    parser.add_argument('--n_eps_per_muscle', type=int, default=10)
    parser.add_argument('--no_per_muscle', action='store_true')
    parser.add_argument('--output_dir', type=str, default='supp_results')
    args = parser.parse_args()

    print("=" * 75)
    print(f"  Symmetric-τ Full Battery: {args.label}")
    print("=" * 75)
    print(f"  Checkpoint: {args.ckpt}")
    print(f"  τ:          {args.tau} s ({args.tau*1000:.1f} ms)")
    print(f"  Output:     {args.output_dir}/{args.label}/")
    print("=" * 75)

    from stable_baselines3 import PPO

    # Load model
    print("\n[Setup] Loading model and env...")
    model = PPO.load(args.ckpt, device='cpu')
    log_std_param = model.policy.log_std.data.cpu().numpy()
    print(f"  log_std: mean={log_std_param.mean():+.3f} "
          f"std={log_std_param.std():.3f} "
          f"range=[{log_std_param.min():+.3f},{log_std_param.max():+.3f}]")
    sigma = np.exp(log_std_param)
    print(f"  sigma:   mean={sigma.mean():.3f} "
          f"range=[{sigma.min():.4f},{sigma.max():.3f}]")

    env = MyoLegMuscleEnvSymTauEval(c3d_path=args.c3d, tau_value=args.tau)

    # Verify τ patch
    print(f"\n  Env actuator_dynprm[0]: {env.model.actuator_dynprm[0, :4]}")

    # 1. Stochastic
    print(f"\n[1/4] Stochastic R + saturation ({args.n_eps_stoch} eps)...")
    stoch = run_episodes(env, model, args.n_eps_stoch, deterministic=False, seed_offset=0)
    print(f"  → R={stoch['R_mean']:.0f} CI=[{stoch['R_ci'][0]:.0f},{stoch['R_ci'][1]:.0f}]  "
          f"success={stoch['success_rate']*100:.0f}%  sat={stoch['saturation']*100:.0f}%")

    # 2. Deterministic
    print(f"\n[2/4] Deterministic R ({args.n_eps_det} eps)...")
    det = run_episodes(env, model, args.n_eps_det, deterministic=True, seed_offset=10000)
    print(f"  → R={det['R_mean']:.0f} CI=[{det['R_ci'][0]:.0f},{det['R_ci'][1]:.0f}]  "
          f"success={det['success_rate']*100:.0f}%  sat={det['saturation']*100:.0f}%")

    # 3. Permutation
    print(f"\n[3/4] Permutation test ({args.n_perms} perms × {args.n_eps_perm} eps)...")
    perm_rewards = []
    perm_results = []
    for p in range(args.n_perms):
        rng = np.random.RandomState(p + 100)
        perm_log_std = log_std_param[rng.permutation(80)]
        result = run_episodes(env, model, args.n_eps_perm, deterministic=False,
                              override_log_std=perm_log_std, seed_offset=20000 + p * 1000)
        r_mean = result['R_mean']
        r_std = result['R_std']
        perm_rewards.extend(result['rewards'])
        perm_results.append({'perm_id': p, 'R_mean': r_mean, 'R_std': r_std})
        print(f"  perm {p+1}/{args.n_perms}: R={r_mean:.0f} ± {r_std:.0f}")

    perm_rewards = np.array(perm_rewards)
    perm_R = perm_rewards.mean()
    perm_drop = (stoch['R_mean'] - perm_R) / stoch['R_mean'] * 100
    print(f"  → perm R={perm_R:.0f} CI=[{np.percentile(perm_rewards, 2.5):.0f},"
          f"{np.percentile(perm_rewards, 97.5):.0f}]  drop={perm_drop:.1f}%")

    # 4. Per-muscle (optional)
    per_muscle = []
    if not args.no_per_muscle:
        print(f"\n[4/4] Per-muscle sensitivity (80 muscles × {args.n_eps_per_muscle} eps)...")
        pop_mean = log_std_param.mean()
        for muscle_idx in range(80):
            modified_log_std = log_std_param.copy()
            modified_log_std[muscle_idx] = pop_mean
            result = run_episodes(env, model, args.n_eps_per_muscle, deterministic=False,
                                  override_log_std=modified_log_std,
                                  seed_offset=30000 + muscle_idx * 100)
            r = result['R_mean']
            dR = stoch['R_mean'] - r
            per_muscle.append({
                'muscle_idx': muscle_idx,
                'original_log_std': float(log_std_param[muscle_idx]),
                'R_mean': r,
                'delta_R': float(dR),
            })
            if (muscle_idx + 1) % 10 == 0:
                eta_min = (80 - muscle_idx - 1) * 30 / 60  # ~30s per muscle
                print(f"  m{muscle_idx+1:2d}/80: orig_ls={log_std_param[muscle_idx]:+.3f} "
                      f"R={r:.0f} ΔR={dR:+.0f} (ETA {eta_min:.1f}min)")

        per_muscle.sort(key=lambda x: x['delta_R'], reverse=True)
        print("\n  Top 5 most critical:")
        for pm in per_muscle[:5]:
            print(f"    m{pm['muscle_idx']:2d}: ls={pm['original_log_std']:+.3f} ΔR={pm['delta_R']:+.0f}")
    else:
        print(f"\n[4/4] Skipping per-muscle.")

    # Save
    out_dir = os.path.join(args.output_dir, args.label)
    os.makedirs(out_dir, exist_ok=True)

    results = {
        'label': args.label,
        'ckpt': args.ckpt,
        'env_type': 'muscle_symtau',
        'tau_value': args.tau,
        'action_dim': 80,
        'action_range': [0.0, 1.0],
        'log_std': log_std_param.tolist(),
        'log_std_stats': {
            'mean': float(log_std_param.mean()),
            'std': float(log_std_param.std()),
            'min': float(log_std_param.min()),
            'max': float(log_std_param.max()),
            'sigma_mean': float(sigma.mean()),
            'sigma_min': float(sigma.min()),
            'sigma_max': float(sigma.max()),
        },
        'stochastic': stoch,
        'deterministic': det,
        'det_stoch_ratio': det['R_mean'] / stoch['R_mean'] if stoch['R_mean'] != 0 else 0,
        'permutation': {
            'individual': perm_results,
            'R_mean': float(perm_R),
            'R_ci': [float(np.percentile(perm_rewards, 2.5)),
                     float(np.percentile(perm_rewards, 97.5))],
            'drop_pct': float(perm_drop),
        },
        'per_muscle': per_muscle,
    }

    out_path = os.path.join(out_dir, 'results.json')
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n  ★ Results saved: {out_path}")

    # Summary
    print("\n" + "=" * 75)
    print(f"  SUMMARY for {args.label}")
    print("=" * 75)
    print(f"  R_stoch    = {stoch['R_mean']:6.0f} CI=[{stoch['R_ci'][0]:.0f},{stoch['R_ci'][1]:.0f}]")
    print(f"  R_det      = {det['R_mean']:6.0f} CI=[{det['R_ci'][0]:.0f},{det['R_ci'][1]:.0f}]")
    print(f"  det/stoch  = {det['R_mean']/stoch['R_mean']:.3f}")
    print(f"  saturation = {stoch['saturation']*100:.0f}%")
    print(f"  perm drop  = {perm_drop:.1f}%")
    print(f"  log_std mean={log_std_param.mean():+.3f} std={log_std_param.std():.3f}")
    print("=" * 75)

    env.close()


if __name__ == '__main__':
    main()

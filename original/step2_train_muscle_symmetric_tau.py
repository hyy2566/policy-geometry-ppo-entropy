#!/usr/bin/env python3
"""
Symmetric-τ Muscle PPO Training (ABLATION)
=======================================================

Tests the theoretical prediction from van den Bogert et al. (2025):
    asymmetric activation dynamics (τ_act < τ_deact) => bang-bang optimum
    symmetric activation dynamics (τ_act = τ_deact) => NO pumping effect

If the bang-bang regime is driven by asymmetric dynamics (filter case
of paper), making τ symmetric should *eliminate* it. If bang-bang
remains (because PPO's clipped Gaussian + bounded actions creates it
regardless of dynamics), this shows bang-bang is not pumping-driven.

Either result is informative for paper.1.

Key implementation:
  - Loads the hybrid model normally
  - In-place patch: model.actuator_dynprm[i, 0] = model.actuator_dynprm[i, 1] = tau
    for all 80 muscles (verified working in sanity_check_symmetric_tau.py)
  - NO data.act override (filter preserved, like Exp A / actdyn config)
  - Default tau = 0.025 (geometric mean of biological 10/40)

Usage:
    # Default τ = 25 ms (symmetric, matches geometric mean of 10/40)
    python step2_train_muscle_symmetric_tau.py --seed 0 --c3d 02_01.c3d --device cuda

    # Other τ values
    python step2_train_muscle_symmetric_tau.py --seed 0 --tau 0.010 --c3d 02_01.c3d --device cuda
    python step2_train_muscle_symmetric_tau.py --seed 0 --tau 0.040 --c3d 02_01.c3d --device cuda

    # Resume
    python step2_train_muscle_symmetric_tau.py --seed 0 --c3d 02_01.c3d --device cuda \\
        --resume checkpoints_muscle_symtau25_seed0/muscle_symtau25_seed0_5500044_steps.zip

Output:
    checkpoints_muscle_symtau{XX}_seed{N}/   (XX = tau in ms, N = seed)
        muscle_symtau{XX}_seed{N}_best.zip
        muscle_symtau{XX}_seed{N}_final.zip
        muscle_symtau{XX}_seed{N}_500004_steps.zip ...
        tensorboard/

Recommended runtime:
  - First experiment: 100M steps (~12-14 hours on RTX 5090)
  - If clear result by 50M, can stop early.

Expected outcome predictions:
  IF bang-bang is dynamics-driven (theory):
    log_std mean → ~0 (precise control regime)
    saturation → ~10-30%
  IF bang-bang is Gaussian-clip artifact (alternative):
    log_std mean → still positive
    saturation → still 80%+
"""

import os, sys, argparse, time
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco
import torch.nn as nn
import warnings
warnings.filterwarnings('ignore')


# ═══════════════════════════════════════════════════════════════════
# Pure Muscle Environment with SYMMETRIC τ patched in-place
# ═══════════════════════════════════════════════════════════════════

class MyoLegMuscleEnvSymTau(gym.Env):
    """
    Pure muscle-driven env with symmetric activation dynamics.
    
    Difference from MyoLegMuscleEnvActDyn:
      - After model load, patches model.actuator_dynprm so all 80 muscles
        have τ_act = τ_deact = self.tau_value
      - No data.act override (filter preserved, integrator runs)
    """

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
        self.n_muscles = self.env.n_muscles  # 80
        self.tau_value = tau_value

        # ─── KEY MODIFICATION: patch dynprm to symmetric tau ───
        for i in range(self.n_muscles):
            self.env.model.actuator_dynprm[i, 0] = tau_value  # τ_act
            self.env.model.actuator_dynprm[i, 1] = tau_value  # τ_deact

        # Sanity verification
        actual_tau_act = self.env.model.actuator_dynprm[0, 0]
        actual_tau_deact = self.env.model.actuator_dynprm[0, 1]
        assert abs(actual_tau_act - tau_value) < 1e-6, \
            f"Failed to patch τ_act: got {actual_tau_act}, expected {tau_value}"
        assert abs(actual_tau_deact - tau_value) < 1e-6, \
            f"Failed to patch τ_deact: got {actual_tau_deact}, expected {tau_value}"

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
        """Step WITHOUT data.act override. Filter integrates with symmetric τ."""
        muscle_action = np.clip(muscle_action, 0.0, 1.0)
        env = self.env

        env.data.ctrl[env.muscle_idx] = muscle_action
        env.data.ctrl[env.motor_idx] = 0.0

        # Step physics — filter preserved with symmetric τ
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
        info['mean_actual_act'] = float(np.mean(env.data.act[0:self.n_muscles]))
        info['tau_value'] = self.tau_value

        return obs, float(reward), terminated, truncated, info

    def close(self):
        self.env.close()


# ═══════════════════════════════════════════════════════════════════
# Training
# ═══════════════════════════════════════════════════════════════════

def train(args):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import SubprocVecEnv
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.callbacks import BaseCallback

    tau_ms = int(round(args.tau * 1000))

    print("\n" + "=" * 75)
    print(f"  Symmetric-τ Muscle PPO  --  τ = {args.tau*1000:.1f} ms  --  SEED {args.seed}")
    print("=" * 75)
    print(f"  Theory test: van den Bogert 2025 predicts bang-bang requires asymmetric τ")
    print(f"  This run sets τ_act = τ_deact = {args.tau*1000:.1f} ms (NO asymmetry)")
    print(f"  Expected: if theory is correct, log_std mean → ~0, sat → low")
    print("─" * 75)
    print(f"  C3D:    {args.c3d}")
    print(f"  Steps:  {args.steps:,}")
    print(f"  Envs:   {args.n_envs}")
    print(f"  Device: {args.device}")
    print(f"  Seed:   {args.seed}")
    print(f"  τ:      {args.tau} s ({args.tau*1000:.1f} ms)")
    if args.resume:
        print(f"  Resume: {args.resume}")
    print(f"  Save:   {args.save_dir}")
    print(f"  KEY:    Filter preserved + symmetric τ (no override, no asymmetry)")
    print("=" * 75)

    save_dir = args.save_dir
    os.makedirs(save_dir, exist_ok=True)

    def make_env(rank):
        def _init():
            env = MyoLegMuscleEnvSymTau(c3d_path=args.c3d, tau_value=args.tau)
            env = Monitor(env)
            env.reset(seed=args.seed * 10000 + rank)
            return env
        return _init

    print(f"\n[1/3] Creating {args.n_envs} environments...")
    vec_env = SubprocVecEnv([make_env(i) for i in range(args.n_envs)])

    print(f"\n[2/3] Initializing PPO...")
    if args.resume:
        print(f"  Resuming from {args.resume}...")
        model = PPO.load(args.resume, env=vec_env, device=args.device,
                         tensorboard_log=os.path.join(save_dir, 'tensorboard'))
    else:
        model = PPO(
            "MlpPolicy",
            vec_env,
            seed=args.seed,
            policy_kwargs=dict(
                net_arch=dict(pi=[512, 512], vf=[512, 512]),
                activation_fn=nn.ReLU,
            ),
            learning_rate=1e-4,
            n_steps=2048,
            batch_size=128,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.99,
            clip_range=0.2,
            ent_coef=0.001,
            max_grad_norm=0.5,
            device=args.device,
            tensorboard_log=os.path.join(save_dir, 'tensorboard'),
            verbose=0,
        )

    n_params = sum(p.numel() for p in model.policy.parameters())
    print(f"  Action dim: {vec_env.action_space.shape[0]} (muscle activations)")
    print(f"  Obs dim:    {vec_env.observation_space.shape[0]}")
    print(f"  Parameters: {n_params:,}")
    print(f"  Net arch:   [512, 512] (pi & vf), ReLU")
    print(f"  PPO seed:   {args.seed}")
    print(f"  data.act override: OFF (filter preserved)")
    print(f"  Activation dynamics: τ_act = τ_deact = {args.tau*1000:.1f} ms (SYMMETRIC)")

    # ── Callback ──
    save_dir_local = save_dir
    label = f"symtau{tau_ms}_seed{args.seed}"

    class SymTauCallback(BaseCallback):
        def __init__(cb_self):
            super().__init__()
            cb_self.best_reward = -np.inf
            cb_self.ep_rewards = []
            cb_self.ep_lengths = []
            cb_self.last_log = 0
            cb_self.last_save = 0
            cb_self.save_freq = 500_000
            cb_self.log_freq = 10_000

        def _on_step(cb_self):
            infos = cb_self.locals.get('infos', [])
            for info in infos:
                if 'episode' in info:
                    cb_self.ep_rewards.append(info['episode']['r'])
                    cb_self.ep_lengths.append(info['episode']['l'])

            if (cb_self.num_timesteps - cb_self.last_log >= cb_self.log_freq
                    and len(cb_self.ep_rewards) > 0):
                mean_r = np.mean(cb_self.ep_rewards[-50:])
                mean_l = np.mean(cb_self.ep_lengths[-50:])
                ls = cb_self.model.policy.log_std.data.cpu().numpy()
                pct = cb_self.num_timesteps / cb_self.locals.get('total_timesteps', 1) * 100
                print(f"  [{pct:5.1f}%] {cb_self.num_timesteps:>12,} | "
                      f"R={mean_r:6.0f} L={mean_l:.0f} | "
                      f"log_std mean={ls.mean():+.3f} std={ls.std():.3f} "
                      f"range=[{ls.min():+.2f},{ls.max():+.2f}]")
                cb_self.last_log = cb_self.num_timesteps

                if mean_r > cb_self.best_reward and len(cb_self.ep_rewards) >= 10:
                    cb_self.best_reward = mean_r
                    cb_self.model.save(os.path.join(save_dir_local, f"muscle_{label}_best"))

            if cb_self.num_timesteps - cb_self.last_save >= cb_self.save_freq:
                path = os.path.join(save_dir_local,
                                    f"muscle_{label}_{cb_self.num_timesteps}_steps")
                cb_self.model.save(path)
                cb_self.last_save = cb_self.num_timesteps

            return True

    print(f"\n[3/3] Training...")
    model.learn(
        total_timesteps=args.steps,
        callback=SymTauCallback(),
        progress_bar=False,
        reset_num_timesteps=(args.resume is None),
    )

    model.save(os.path.join(save_dir, f"muscle_{label}_final"))
    print(f"\n  Training complete.")
    print(f"  Best:  {save_dir}/muscle_{label}_best.zip")
    print(f"  Final: {save_dir}/muscle_{label}_final.zip")

    vec_env.close()


def main():
    parser = argparse.ArgumentParser(
        description='Muscle PPO training with symmetric τ_act = τ_deact'
    )
    parser.add_argument('--seed', type=int, default=0,
                        help='Random seed')
    parser.add_argument('--tau', type=float, default=0.025,
                        help='Symmetric activation time constant in seconds (default 0.025 = 25ms)')
    parser.add_argument('--c3d', type=str, default=None)
    parser.add_argument('--steps', type=int, default=100_000_000,
                        help='Default 100M (vs 145M for main experiments — saves time, '
                             'while still enough to see if regime emerges)')
    parser.add_argument('--n_envs', type=int, default=12)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--save_dir', type=str, default=None,
                        help='Defaults to checkpoints_muscle_symtau{tau_ms}_seed{seed}')
    args = parser.parse_args()

    if args.save_dir is None:
        tau_ms = int(round(args.tau * 1000))
        args.save_dir = f'checkpoints_muscle_symtau{tau_ms}_seed{args.seed}'

    if args.c3d is None:
        for f in ['02_01.c3d', 'data/02_01.c3d']:
            if os.path.exists(f):
                args.c3d = f
                break

    # Reasonableness check on tau
    if args.tau < 0.005 or args.tau > 0.200:
        print(f"WARNING: τ = {args.tau} s ({args.tau*1000:.1f} ms) is outside the typical "
              f"physiological range [5, 200] ms. Continuing anyway.")

    train(args)


if __name__ == '__main__':
    main()

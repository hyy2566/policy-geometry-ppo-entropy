#!/usr/bin/env python3
"""
Step 2: Train Motor Policy with PPO (MASS-consistent hyperparameters)
=====================================================================
Uses exact PPO settings from lsw9021/MASS/python/main.py:
  - gamma=0.99, gae_lambda=0.99
  - n_steps=2048 (buffer_size per env)
  - batch_size=128, n_epochs=10
  - lr=1e-4, clip_range=0.2
  - ent_coef=0.001
  - max_grad_norm=0.5

Usage:
  python step2_train_ppo.py --mode motor --c3d 02_01.c3d --device cuda --steps 200000000 --n_envs 16
  python step2_train_ppo.py --mode motor --c3d 02_01.c3d --device cuda --steps 200000000 --n_envs 16 --resume checkpoints_ppo/ppo_motor_final.zip
"""

import os, sys, time, argparse
import numpy as np
import torch
import warnings
warnings.filterwarnings('ignore')

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback


class PrintCallback(BaseCallback):
    """Print training stats every eval_freq steps."""
    def __init__(self, eval_freq=10000, save_freq=500000, save_dir='checkpoints_ppo', verbose=0):
        super().__init__(verbose)
        self.eval_freq = eval_freq
        self.save_freq = save_freq
        self.save_dir = save_dir
        self.best_reward = -np.inf
        os.makedirs(save_dir, exist_ok=True)

    def _on_step(self):
        if self.num_timesteps % self.eval_freq < self.training_env.num_envs:
            infos = self.locals.get('infos', [{}])
            ep_rewards = [ep['r'] for ep in self.model.ep_info_buffer] if self.model.ep_info_buffer else [0]
            ep_lengths = [ep['l'] for ep in self.model.ep_info_buffer] if self.model.ep_info_buffer else [0]
            mean_r = np.mean(ep_rewards) if ep_rewards else 0
            mean_l = np.mean(ep_lengths) if ep_lengths else 0

            # Get latest info for forward speed
            fwd = 0
            for info in reversed(infos):
                if 'forward_speed' in info:
                    fwd = info['forward_speed']
                    break

            pct = 100 * self.num_timesteps / self.model._total_timesteps
            print(f"[{pct:5.1f}%] {self.num_timesteps:>12,} | "
                  f"R={mean_r:.1f} L={mean_l:.0f} fwd={fwd:.3f}")

        # Save checkpoint
        if self.num_timesteps % self.save_freq < self.training_env.num_envs:
            path = os.path.join(self.save_dir, f'ppo_{self.num_timesteps}_steps.zip')
            self.model.save(path)

        return True


def make_env(mode, c3d_path, rank):
    def _init():
        from myoleg_hybrid_env import MyoLegHybridEnv
        env = MyoLegHybridEnv(mode=mode, c3d_path=c3d_path)
        env = Monitor(env)
        return env
    return _init


def main():
    parser = argparse.ArgumentParser(description='Train hybrid motor policy with PPO (MASS hyperparams)')
    parser.add_argument('--mode', type=str, default='motor', choices=['motor', 'muscle'])
    parser.add_argument('--c3d', type=str, default=None)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--steps', type=int, default=200_000_000)
    parser.add_argument('--n_envs', type=int, default=16)
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--save_dir', type=str, default='checkpoints_ppo')
    args = parser.parse_args()

    # Find C3D file
    if args.c3d is None:
        for f in ['02_01.c3d', 'data/02_01.c3d']:
            if os.path.exists(f):
                args.c3d = f
                break

    print("=" * 65)
    print("Step 2 (PPO): Train Motor Policy — MASS Hyperparameters")
    print("=" * 65)
    print(f"  Mode:     {args.mode}")
    print(f"  C3D:      {args.c3d}")
    print(f"  Steps:    {args.steps:,}")
    print(f"  Envs:     {args.n_envs}")
    print(f"  Device:   {args.device}")
    print(f"  Algorithm: PPO (MASS-consistent)")
    print("=" * 65)

    # ── Create environments ──
    print(f"\n[1/3] Creating {args.n_envs} environments...")
    env = SubprocVecEnv([make_env(args.mode, args.c3d, i) for i in range(args.n_envs)])

    # ── MASS PPO hyperparameters (from lsw9021/MASS/python/main.py) ──
    ppo_kwargs = dict(
        policy='MlpPolicy',
        env=env,
        learning_rate=1e-4,           # default_learning_rate = 1E-4
        n_steps=2048,                 # buffer_size = 2048
        batch_size=128,               # batch_size = 128
        n_epochs=10,                  # num_epochs = 10
        gamma=0.99,                   # gamma = 0.99
        gae_lambda=0.99,              # lb = 0.99
        clip_range=0.2,               # clip_ratio = 0.2
        ent_coef=0.001,               # w_entropy = -0.001 (entropy bonus)
        max_grad_norm=0.5,            # grad_clip = 0.5
        vf_coef=1.0,                  # MASS uses equal weight for critic
        policy_kwargs=dict(
            net_arch=dict(pi=[512, 512], vf=[512, 512]),  # Larger network for complex task
            activation_fn=torch.nn.ReLU,
        ),
        tensorboard_log=os.path.join(args.save_dir, 'tensorboard'),
        device=args.device,
        verbose=0,
    )

    # ── Initialize or resume ──
    print(f"\n[2/3] Initializing PPO...")
    if args.resume:
        print(f"  Resuming: {args.resume}")
        model = PPO.load(args.resume, env=env, device=args.device)
        # Restore MASS hyperparameters (in case checkpoint had different settings)
        model.learning_rate = 1e-4
        model.n_steps = 2048
        model.batch_size = 128
        model.n_epochs = 10
        model.gamma = 0.99
        model.gae_lambda = 0.99
        model.clip_range = lambda _: 0.2
        model.ent_coef = 0.001
        model.max_grad_norm = 0.5
    else:
        model = PPO(**ppo_kwargs)

    n_params = sum(p.numel() for p in model.policy.parameters())
    print(f"  Action dim: {env.action_space.shape[0]}")
    print(f"  Obs dim:    {env.observation_space.shape[0]}")
    print(f"  Parameters: {n_params:,}")
    print(f"  Net arch:   [512, 512] (pi & vf)")

    # ── Print MASS hyperparameter summary ──
    print(f"\n  MASS PPO Hyperparameters:")
    print(f"    lr={model.learning_rate}, n_steps={model.n_steps}")
    print(f"    batch_size={model.batch_size}, n_epochs={model.n_epochs}")
    print(f"    gamma={model.gamma}, gae_lambda={model.gae_lambda}")
    print(f"    clip_range=0.2, ent_coef={model.ent_coef}")
    print(f"    max_grad_norm={model.max_grad_norm}")

    # ── Train ──
    print(f"\n[3/3] Training...")
    callback = PrintCallback(
        eval_freq=10_000,
        save_freq=500_000,
        save_dir=args.save_dir,
    )

    t0 = time.time()
    model._total_timesteps = args.steps
    model.learn(
        total_timesteps=args.steps,
        callback=callback,
        log_interval=4,
        progress_bar=False,
    )
    elapsed = time.time() - t0

    # Save final
    prefix = 'motor' if args.mode == 'motor' else 'muscle'
    final_path = os.path.join(args.save_dir, f'ppo_{prefix}_final.zip')
    model.save(final_path)
    print(f"\n  Done in {elapsed:.0f}s")
    print(f"  Saved: {final_path}")

    env.close()


if __name__ == '__main__':
    main()

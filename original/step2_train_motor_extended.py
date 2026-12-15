#!/usr/bin/env python3
"""
Supplementary Experiment C: Motor PPO Extended Training
========================================================

CONTROL EXPERIMENT for "training duration parity".

Original motor PPO was trained for 78M steps (achieved R=13000+).
This script resumes from ppo_78000000_steps.zip and continues to
145M steps (matching muscle PPO duration).

KEY QUESTION: Does the motor policy's log_std drift toward bang-bang
regime if given more training, or does it stay in the precise regime?

Snapshots every 10M steps with detailed log_std logging.

Usage:
    python step2_train_motor_extended.py --c3d 02_01.c3d --device cuda
"""

import os, sys, argparse, time
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback


class MotorExtendedCallback(BaseCallback):
    """Track log_std evolution as motor PPO continues past 78M steps."""

    def __init__(cb_self, eval_freq=10_000, save_freq=2_000_000,
                 save_dir='checkpoints_ppo_extended', verbose=0):
        super().__init__(verbose)
        cb_self.eval_freq = eval_freq
        cb_self.save_freq = save_freq
        cb_self.save_dir = save_dir
        cb_self.best_reward = -np.inf
        cb_self.last_log = 0
        cb_self.last_save = 0
        cb_self.log_history = []
        os.makedirs(save_dir, exist_ok=True)

    def _on_step(cb_self):
        n_envs = cb_self.training_env.num_envs

        if cb_self.num_timesteps - cb_self.last_log >= cb_self.eval_freq:
            cb_self.last_log = cb_self.num_timesteps

            ep_rewards = [ep['r'] for ep in cb_self.model.ep_info_buffer] if cb_self.model.ep_info_buffer else [0]
            ep_lengths = [ep['l'] for ep in cb_self.model.ep_info_buffer] if cb_self.model.ep_info_buffer else [0]
            mean_r = np.mean(ep_rewards) if ep_rewards else 0
            mean_l = np.mean(ep_lengths) if ep_lengths else 0

            ls = cb_self.model.policy.log_std.data.cpu().numpy()

            # Append history
            cb_self.log_history.append({
                'step': cb_self.num_timesteps,
                'R_mean': float(mean_r),
                'L_mean': float(mean_l),
                'log_std_mean': float(ls.mean()),
                'log_std_std': float(ls.std()),
                'log_std_min': float(ls.min()),
                'log_std_max': float(ls.max()),
            })

            pct = 100 * cb_self.num_timesteps / cb_self.model._total_timesteps
            print(f"[{pct:5.1f}%] {cb_self.num_timesteps:>12,} | "
                  f"R={mean_r:6.0f} L={mean_l:3.0f} | "
                  f"log_std: mean={ls.mean():+.3f} std={ls.std():.3f} "
                  f"range=[{ls.min():+.2f},{ls.max():+.2f}]")

            # Save log history each log iteration
            import json
            with open(os.path.join(cb_self.save_dir, 'log_history.json'), 'w') as f:
                json.dump(cb_self.log_history, f, indent=2)

        if cb_self.num_timesteps - cb_self.last_save >= cb_self.save_freq:
            path = os.path.join(cb_self.save_dir,
                                f'ppo_motor_extended_{cb_self.num_timesteps}_steps.zip')
            cb_self.model.save(path)
            cb_self.last_save = cb_self.num_timesteps

        return True


def make_env(c3d_path, rank, seed=0):
    def _init():
        from myoleg_hybrid_env import MyoLegHybridEnv
        env = MyoLegHybridEnv(mode='motor', c3d_path=c3d_path)
        env = Monitor(env)
        env.reset(seed=seed * 1000 + rank)
        return env
    return _init


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', type=str,
                        default='checkpoints_ppo/ppo_78000000_steps.zip',
                        help='Motor PPO checkpoint to resume from')
    parser.add_argument('--c3d', type=str, default=None)
    parser.add_argument('--target_steps', type=int, default=145_000_000,
                        help='Target total step count (incl already-trained)')
    parser.add_argument('--n_envs', type=int, default=16)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--save_dir', type=str, default='checkpoints_ppo_extended')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    if args.c3d is None:
        for f in ['02_01.c3d', 'data/02_01.c3d']:
            if os.path.exists(f):
                args.c3d = f
                break

    if not os.path.exists(args.resume):
        print(f"ERROR: Resume checkpoint not found: {args.resume}")
        return

    print("=" * 70)
    print("  SUPPLEMENTARY EXPERIMENT C: Motor PPO Extended Training")
    print("=" * 70)
    print(f"  Resume from: {args.resume}")
    print(f"  Target:      {args.target_steps:,} steps total")
    print(f"  C3D:         {args.c3d}")
    print(f"  Envs:        {args.n_envs}")
    print(f"  Save dir:    {args.save_dir}")
    print("=" * 70)

    # Create envs
    print(f"\n[1/3] Creating {args.n_envs} environments...")
    env = SubprocVecEnv([make_env(args.c3d, i, args.seed) for i in range(args.n_envs)])

    # Resume model
    print(f"\n[2/3] Loading model from {args.resume}...")
    model = PPO.load(args.resume, env=env, device=args.device,
                     tensorboard_log=os.path.join(args.save_dir, 'tensorboard'))

    # Restore MASS hyperparameters (in case resume changed them)
    model.learning_rate = 1e-4
    model.n_steps = 2048
    model.batch_size = 128
    model.n_epochs = 10
    model.gamma = 0.99
    model.gae_lambda = 0.99
    model.clip_range = lambda _: 0.2
    model.ent_coef = 0.001
    model.max_grad_norm = 0.5

    print(f"  num_timesteps already: {model.num_timesteps:,}")
    print(f"  will train to:          {args.target_steps:,}")
    print(f"  additional steps:       {args.target_steps - model.num_timesteps:,}")

    # Print initial log_std
    ls = model.policy.log_std.data.cpu().numpy()
    print(f"\n  INITIAL log_std at resume:")
    print(f"    mean={ls.mean():+.3f} std={ls.std():.3f}")
    print(f"    range=[{ls.min():+.3f},{ls.max():+.3f}]")
    print(f"    All negative? {all(ls < 0)}")

    # Train (with reset_num_timesteps=False to continue from current count)
    print(f"\n[3/3] Continuing training...")
    callback = MotorExtendedCallback(
        eval_freq=10_000,
        save_freq=2_000_000,
        save_dir=args.save_dir,
    )

    t0 = time.time()
    model._total_timesteps = args.target_steps
    model.learn(
        total_timesteps=args.target_steps,
        callback=callback,
        log_interval=4,
        progress_bar=False,
        reset_num_timesteps=False,  # CRITICAL: continue from existing count
    )
    elapsed = time.time() - t0

    final_path = os.path.join(args.save_dir, 'ppo_motor_extended_final.zip')
    model.save(final_path)

    # Print FINAL log_std
    ls = model.policy.log_std.data.cpu().numpy()
    print(f"\n" + "=" * 70)
    print(f"  Training complete in {elapsed/3600:.1f}h")
    print(f"  Final saved: {final_path}")
    print()
    print(f"  FINAL log_std after extended training:")
    print(f"    mean={ls.mean():+.3f} std={ls.std():.3f}")
    print(f"    range=[{ls.min():+.3f},{ls.max():+.3f}]")
    print(f"    All negative? {all(ls < 0)}")
    print()
    if ls.mean() > 0:
        print("  ⚠ WARNING: log_std drifted POSITIVE — motor entered bang-bang regime!")
        print("    Original 'two regimes' framing weakened.")
    elif ls.mean() < -1.0:
        print("  ✓ log_std stayed strongly negative — motor regime is STABLE.")
        print("    Supports 'two regimes' framing.")
    else:
        print("  ◯ log_std drifted but stayed below 0 — partial drift.")
    print("=" * 70)

    env.close()


if __name__ == '__main__':
    main()

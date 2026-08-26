#!/usr/bin/env python3
"""
Supplementary Experiment A: Preserve First-Order Activation Dynamics
======================================================================

CONTROL EXPERIMENT for the paper's data.act override.

The original step2_train_muscle_ppo.py uses:
    env.data.act[0:self.n_muscles] = muscle_action  # bypass activation filter
each substep, making muscle force respond INSTANTANEOUSLY to commanded activation.

This script REMOVES that override, letting MuJoCo's first-order activation
dynamics filter the commanded ctrl through the activation time constant
(default τ_act ~ 10ms for MyoSuite). This means muscle force has natural
low-pass dynamics like real biology.

KEY QUESTION: Does the bang-bang regime + log_std hierarchy still emerge
under default activation dynamics? If YES, the regime is robust. If NO,
the original finding is an artifact of the bypass.

Output: checkpoints_muscle_ppo_actdyn/

Usage:
    python step2_train_muscle_ppo_actdyn.py --c3d 02_01.c3d --device cuda --steps 145000000 --n_envs 12

    # Resume:
    python step2_train_muscle_ppo_actdyn.py --c3d 02_01.c3d --device cuda --steps 145000000 --n_envs 12 \\
        --resume checkpoints_muscle_ppo_actdyn/muscle_actdyn_XXX_steps.zip
"""

import os, sys, argparse, time
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco
import torch.nn as nn
import warnings
warnings.filterwarnings('ignore')


# ═══════════════════════════════════════════════════════════════
# Pure Muscle Environment WITH activation dynamics preserved
# ═══════════════════════════════════════════════════════════════

class MyoLegMuscleEnvActDyn(gym.Env):
    """
    Pure muscle-driven env, but MuJoCo's first-order activation dynamics
    are NOT bypassed. This is the control for the data.act override.

    Difference from MyoLegMuscleEnv:
      - DOES NOT set self.data.act each substep
      - Lets MuJoCo integrate the activation dynamics from data.ctrl
    """

    metadata = {'render_modes': []}

    def __init__(self, c3d_path=None):
        super().__init__()
        from myoleg_hybrid_env import MyoLegHybridEnv

        if c3d_path is None:
            for f in ['02_01.c3d', 'data/02_01.c3d']:
                if os.path.exists(f):
                    c3d_path = f
                    break

        self.env = MyoLegHybridEnv(mode='motor', c3d_path=c3d_path)
        self.n_muscles = self.env.n_muscles  # 80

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
        """Step with muscle activations. Motors OFF.

        CRITICAL DIFFERENCE FROM ORIGINAL:
            We DO NOT set env.data.act each substep.
            MuJoCo will integrate activation dynamics:
              da/dt = (ctrl - a) / tau_act
            so muscle activation lags command by tau_act ~ 10ms.
        """
        muscle_action = np.clip(muscle_action, 0.0, 1.0)
        env = self.env

        # Motors OFF, muscles ON via ctrl (activation dynamics will filter)
        env.data.ctrl[env.muscle_idx] = muscle_action
        env.data.ctrl[env.motor_idx] = 0.0

        # Step physics WITHOUT data.act override
        for _ in range(env.frame_skip):
            # NOTE: NO env.data.act override here -- this is the control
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
        # Track actual activation level (post-filter) for diagnostics
        info['mean_actual_act'] = float(np.mean(env.data.act[0:self.n_muscles]))

        return obs, float(reward), terminated, truncated, info

    def close(self):
        self.env.close()


# ═══════════════════════════════════════════════════════════════
# Training (same hyperparameters as original muscle PPO)
# ═══════════════════════════════════════════════════════════════

def train(args):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import SubprocVecEnv
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.callbacks import BaseCallback

    print("\n" + "=" * 65)
    print("  SUPPLEMENTARY EXPERIMENT A: Activation Dynamics Preserved")
    print("=" * 65)
    print(f"  C3D:    {args.c3d}")
    print(f"  Steps:  {args.steps:,}")
    print(f"  Envs:   {args.n_envs}")
    print(f"  Device: {args.device}")
    print(f"  Seed:   {args.seed}")
    if args.resume:
        print(f"  Resume: {args.resume}")
    print(f"  KEY:    NO data.act override -> MuJoCo activation dynamics ON")
    print("=" * 65)

    save_dir = args.save_dir
    os.makedirs(save_dir, exist_ok=True)

    def make_env(rank):
        def _init():
            env = MyoLegMuscleEnvActDyn(c3d_path=args.c3d)
            env = Monitor(env)
            env.reset(seed=args.seed * 1000 + rank)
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

    # ── Callback ──
    save_dir_local = save_dir
    class ActDynCallback(BaseCallback):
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

            if cb_self.num_timesteps - cb_self.last_log >= cb_self.log_freq and len(cb_self.ep_rewards) > 0:
                mean_r = np.mean(cb_self.ep_rewards[-50:])
                mean_l = np.mean(cb_self.ep_lengths[-50:])
                # Log current log_std stats
                ls = cb_self.model.policy.log_std.data.cpu().numpy()
                pct = cb_self.num_timesteps / cb_self.locals.get('total_timesteps', 1) * 100
                print(f"  [{pct:5.1f}%] {cb_self.num_timesteps:>12,} | "
                      f"R={mean_r:6.0f} L={mean_l:.0f} | "
                      f"log_std mean={ls.mean():+.3f} std={ls.std():.3f} "
                      f"range=[{ls.min():+.2f},{ls.max():+.2f}]")
                cb_self.last_log = cb_self.num_timesteps

                if mean_r > cb_self.best_reward and len(cb_self.ep_rewards) >= 10:
                    cb_self.best_reward = mean_r
                    cb_self.model.save(os.path.join(save_dir_local, "muscle_actdyn_best"))

            if cb_self.num_timesteps - cb_self.last_save >= cb_self.save_freq:
                path = os.path.join(save_dir_local,
                                    f"muscle_actdyn_{cb_self.num_timesteps}_steps")
                cb_self.model.save(path)
                cb_self.last_save = cb_self.num_timesteps

            return True

    print(f"\n[3/3] Training...")
    model.learn(
        total_timesteps=args.steps,
        callback=ActDynCallback(),
        progress_bar=False,
        reset_num_timesteps=(args.resume is None),
    )

    model.save(os.path.join(save_dir, "muscle_actdyn_final"))
    print(f"\n  Training complete.")
    print(f"  Best:  {save_dir}/muscle_actdyn_best.zip")
    print(f"  Final: {save_dir}/muscle_actdyn_final.zip")

    vec_env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--c3d', type=str, default=None)
    parser.add_argument('--steps', type=int, default=145_000_000)
    parser.add_argument('--n_envs', type=int, default=12)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--save_dir', type=str, default='checkpoints_muscle_ppo_actdyn')
    args = parser.parse_args()

    if args.c3d is None:
        for f in ['02_01.c3d', 'data/02_01.c3d']:
            if os.path.exists(f):
                args.c3d = f
                break

    train(args)


if __name__ == '__main__':
    main()

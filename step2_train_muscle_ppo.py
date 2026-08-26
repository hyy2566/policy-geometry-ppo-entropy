#!/usr/bin/env python3
"""
Stage 2 (Muscle): Direct PPO Training of Pure Muscle Controller
================================================================

Same architecture as stage 2 motor training, but:
  - Action space: 80-dim muscle activations [0, 1] (instead of 14-dim motor)
  - No motors: ctrl[80:94] = 0 at all times
  - data.act set each substep to bypass activation dynamics
  - Same MASS reward, same RSI, same obs (101-dim), same hyperparameters

Usage:
  # Train from scratch
  python step2_train_muscle_ppo.py --c3d 02_01.c3d --device cuda --steps 500000000 --n_envs 12

  # Resume
  python step2_train_muscle_ppo.py --c3d 02_01.c3d --device cuda --steps 500000000 --n_envs 12 \
    --resume checkpoints_muscle_ppo/muscle_ppo_XXX_steps.zip

  # Visualize
  python step2_train_muscle_ppo.py --c3d 02_01.c3d --model checkpoints_muscle_ppo/muscle_ppo_XXX_steps.zip --visualize

  # Validate
  python step2_train_muscle_ppo.py --c3d 02_01.c3d --model checkpoints_muscle_ppo/muscle_ppo_XXX_steps.zip --validate
"""

import os, sys, argparse, time
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco
import torch.nn as nn


# ═══════════════════════════════════════════════════════════════
# Pure Muscle Environment
# ═══════════════════════════════════════════════════════════════

class MyoLegMuscleEnv(gym.Env):
    """
    Pure muscle-driven MyoLeg environment.
    
    Wraps MyoLegHybridEnv but replaces motor actions with muscle activations.
    - Action: 80-dim [0, 1] muscle activations
    - Observation: 101-dim (same as motor env)
    - Motors: always OFF (ctrl[80:94] = 0)
    - Muscles: data.act set each substep (bypass activation dynamics)
    - Reward: same MASS reward
    - RSI: same DeepMimic-style random phase initialization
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

        # Action: 80-dim muscle activations [0, 1]
        self.action_space = spaces.Box(
            low=0.0, high=1.0,
            shape=(self.n_muscles,),
            dtype=np.float32,
        )

        # Observation: same as motor env (101-dim)
        self.observation_space = self.env.observation_space

        # Expose for compatibility
        self.model = self.env.model
        self.data = self.env.data
        self.dt = self.env.dt
        self.frame_skip = self.env.frame_skip

    def reset(self, seed=None, **kwargs):
        return self.env.reset(seed=seed, **kwargs)

    def step(self, muscle_action):
        """Step with muscle activations only. Motors OFF."""
        muscle_action = np.clip(muscle_action, 0.0, 1.0)
        env = self.env

        # Motors OFF, muscles ON
        env.data.ctrl[env.muscle_idx] = muscle_action
        env.data.ctrl[env.motor_idx] = 0.0

        # Step physics — set data.act each substep to bypass activation dynamics
        for _ in range(env.frame_skip):
            env.data.act[0:self.n_muscles] = muscle_action
            mujoco.mj_step(env.model, env.data)

        env.steps += 1
        env._advance_phase()

        obs = env._get_obs()
        if not np.all(np.isfinite(obs)):
            obs = np.nan_to_num(obs, nan=0.0)

        # Use zero motor action for reward computation
        # (reward function uses motor_action for info dict only)
        dummy_motor_action = np.zeros(14, dtype=np.float32)
        reward, terminated, info = env._compute_reward(dummy_motor_action)
        truncated = env.steps >= 1000

        # Add muscle-specific info
        info['mean_activation'] = float(np.mean(muscle_action))
        info['max_activation'] = float(np.max(muscle_action))

        return obs, float(reward), terminated, truncated, info

    def close(self):
        self.env.close()


# ═══════════════════════════════════════════════════════════════
# Training
# ═══════════════════════════════════════════════════════════════

def train(args):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import SubprocVecEnv
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.callbacks import BaseCallback

    print("\n" + "=" * 65)
    print("  Stage 2 (Muscle): Direct PPO — MASS Hyperparameters")
    print("=" * 65)
    print(f"  C3D:    {args.c3d}")
    print(f"  Steps:  {args.steps:,}")
    print(f"  Envs:   {args.n_envs}")
    print(f"  Device: {args.device}")
    if args.resume:
        print(f"  Resume: {args.resume}")
    print("=" * 65)

    os.makedirs("checkpoints_muscle_ppo", exist_ok=True)

    # ── Create environments ──
    def make_env(rank):
        def _init():
            env = MyoLegMuscleEnv(c3d_path=args.c3d)
            env = Monitor(env)
            return env
        return _init

    print(f"\n[1/3] Creating {args.n_envs} environments...")
    vec_env = SubprocVecEnv([make_env(i) for i in range(args.n_envs)])

    # ── Create or load PPO ──
    print(f"\n[2/3] Initializing PPO...")

    if args.resume:
        print(f"  Resuming from {args.resume}...")
        model = PPO.load(args.resume, env=vec_env, device=args.device,
                         tensorboard_log="checkpoints_muscle_ppo/tensorboard")
    else:
        # Same hyperparameters as stage 2 motor training (MASS main.py)
        model = PPO(
            "MlpPolicy",
            vec_env,
            policy_kwargs=dict(
                net_arch=dict(pi=[512, 512], vf=[512, 512]),
                activation_fn=nn.ReLU,
            ),
            learning_rate=1e-4,       # MASS: default_learning_rate
            n_steps=2048,             # MASS: buffer_size
            batch_size=128,           # MASS: batch_size
            n_epochs=10,              # MASS: num_epochs
            gamma=0.99,               # MASS: gamma
            gae_lambda=0.99,          # MASS: lb
            clip_range=0.2,           # MASS: clip_ratio
            ent_coef=0.001,           # MASS: w_entropy
            max_grad_norm=0.5,        # MASS: grad_clip
            device=args.device,
            tensorboard_log="checkpoints_muscle_ppo/tensorboard",
            verbose=0,
        )

    n_params = sum(p.numel() for p in model.policy.parameters())
    print(f"  Action dim: {vec_env.action_space.shape[0]} (muscle activations)")
    print(f"  Obs dim:    {vec_env.observation_space.shape[0]}")
    print(f"  Parameters: {n_params:,}")
    print(f"  Net arch:   [512, 512] (pi & vf)")
    print(f"\n  MASS PPO Hyperparameters:")
    print(f"    lr=0.0001, n_steps=2048")
    print(f"    batch_size=128, n_epochs=10")
    print(f"    gamma=0.99, gae_lambda=0.99")
    print(f"    clip_range=0.2, ent_coef=0.001")
    print(f"    max_grad_norm=0.5")

    # ── Callback ──
    class MusclePPOCallback(BaseCallback):
        def __init__(self):
            super().__init__()
            self.best_reward = -np.inf
            self.ep_rewards = []
            self.ep_lengths = []
            self.last_log = 0
            self.save_freq = 500_000

        def _on_step(self):
            # Collect episode info from Monitor
            infos = self.locals.get('infos', [])
            for info in infos:
                if 'episode' in info:
                    self.ep_rewards.append(info['episode']['r'])
                    self.ep_lengths.append(info['episode']['l'])

            # Log every 10K steps
            if self.num_timesteps - self.last_log >= 10_000 and len(self.ep_rewards) > 0:
                mean_r = np.mean(self.ep_rewards[-50:])
                mean_l = np.mean(self.ep_lengths[-50:])
                pct = self.num_timesteps / self.locals.get('total_timesteps', 1) * 100
                print(f"  [{pct:5.1f}%] {self.num_timesteps:>12,} | "
                      f"R={mean_r:.1f} L={mean_l:.0f}")
                self.last_log = self.num_timesteps

                # Save best
                if mean_r > self.best_reward and len(self.ep_rewards) >= 10:
                    self.best_reward = mean_r
                    self.model.save("checkpoints_muscle_ppo/muscle_ppo_best")

            # Periodic save
            if self.num_timesteps % self.save_freq == 0:
                path = f"checkpoints_muscle_ppo/muscle_ppo_{self.num_timesteps}_steps"
                self.model.save(path)

            return True

    # ── Train ──
    print(f"\n[3/3] Training...")
    model.learn(
        total_timesteps=args.steps,
        callback=MusclePPOCallback(),
        progress_bar=False,
    )

    model.save("checkpoints_muscle_ppo/muscle_ppo_final")
    print(f"\n  Training complete!")
    print(f"  Best: checkpoints_muscle_ppo/muscle_ppo_best.zip")
    print(f"  Final: checkpoints_muscle_ppo/muscle_ppo_final.zip")

    vec_env.close()


# ═══════════════════════════════════════════════════════════════
# Validation
# ═══════════════════════════════════════════════════════════════

def validate_model(args):
    from stable_baselines3 import PPO

    print("\n" + "=" * 65)
    print("  Validating Pure Muscle Controller")
    print("=" * 65)

    # Muscle model
    env = MyoLegMuscleEnv(c3d_path=args.c3d)
    model = PPO.load(args.model, device='cpu')
    print(f"  Model: {args.model}")

    # Also test motor baseline for comparison
    from myoleg_hybrid_env import MyoLegHybridEnv
    motor_env = MyoLegHybridEnv(mode='motor', c3d_path=args.c3d)
    try:
        from stable_baselines3 import PPO as PPO2
        motor_model = PPO2.load(args.motor_baseline, device='cpu')
        has_motor = True
        print(f"  Motor baseline: {args.motor_baseline}")
    except:
        has_motor = False
        print(f"  Motor baseline: not available")

    n_episodes = args.val_episodes
    results = {}

    # Motor baseline
    if has_motor:
        print(f"\n  --- MOTOR mode ---")
        results['motor'] = []
        for ep in range(n_episodes):
            obs, _ = motor_env.reset()
            ep_reward = 0
            for step in range(1000):
                action, _ = motor_model.predict(obs, deterministic=True)
                obs, reward, term, trunc, info = motor_env.step(action)
                ep_reward += reward
                if term:
                    break
            results['motor'].append({'reward': ep_reward, 'steps': step + 1})
            if (ep + 1) % 5 == 0:
                avg_r = np.mean([r['reward'] for r in results['motor']])
                avg_l = np.mean([r['steps'] for r in results['motor']])
                print(f"    Ep {ep+1}/{n_episodes}  avg_R={avg_r:.1f}  avg_L={avg_l:.0f}")
        motor_env.close()

    # Muscle
    print(f"\n  --- MUSCLE mode ---")
    results['muscle'] = []
    for ep in range(n_episodes):
        obs, _ = env.reset()
        ep_reward = 0
        for step in range(1000):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, term, trunc, info = env.step(action)
            ep_reward += reward
            if term:
                break
        results['muscle'].append({'reward': ep_reward, 'steps': step + 1})
        if (ep + 1) % 5 == 0:
            avg_r = np.mean([r['reward'] for r in results['muscle']])
            avg_l = np.mean([r['steps'] for r in results['muscle']])
            print(f"    Ep {ep+1}/{n_episodes}  avg_R={avg_r:.1f}  avg_L={avg_l:.0f}")
    env.close()

    # Summary
    print(f"\n{'='*65}")
    print(f"  {'Mode':<15s} {'Reward':>10s} {'Length':>10s}")
    print(f"  {'-'*35}")
    muscle_r = np.mean([r['reward'] for r in results['muscle']])
    muscle_l = np.mean([r['steps'] for r in results['muscle']])
    if has_motor:
        motor_r = np.mean([r['reward'] for r in results['motor']])
        motor_l = np.mean([r['steps'] for r in results['motor']])
        print(f"  {'motor':<15s} {motor_r:10.1f} {motor_l:10.0f}")
    print(f"  {'muscle':<15s} {muscle_r:10.1f} {muscle_l:10.0f}")

    if has_motor:
        ratio = muscle_r / max(motor_r, 1e-6)
        label = "✅" if ratio > 0.8 else "⚠️" if ratio > 0.5 else "❌"
        print(f"\n  Muscle/Motor ratio: {ratio:.1%} {label}")


# ═══════════════════════════════════════════════════════════════
# Visualize
# ═══════════════════════════════════════════════════════════════

def visualize_model(args):
    from stable_baselines3 import PPO
    import mujoco.viewer

    print("\n" + "=" * 65)
    print("  Visualizing Pure Muscle Controller")
    print("=" * 65)

    env = MyoLegMuscleEnv(c3d_path=args.c3d)
    model = PPO.load(args.model, device='cpu')

    viewer = mujoco.viewer.launch_passive(env.model, env.data)
    viewer.cam.distance = 4.0
    viewer.cam.elevation = -20
    viewer.cam.azimuth = 135

    obs, _ = env.reset()
    for step_i in range(5000):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, term, trunc, info = env.step(action)

        viewer.cam.lookat[0] = env.data.qpos[0]
        viewer.cam.lookat[1] = env.data.qpos[1]
        viewer.sync()
        time.sleep(env.dt * args.slow)

        if step_i % 100 == 0:
            fwd = info.get('forward_speed', 0)
            h = info.get('com_height', env.env._get_height())
            act_mean = info.get('mean_activation', 0)
            print(f"  step={step_i:4d}  h={h:.3f}  fwd={fwd:.2f}  "
                  f"act_mean={act_mean:.3f}  R/step={reward:.1f}")

        if term:
            print(f"  FELL at step {step_i}")
            obs, _ = env.reset()

    viewer.close()
    env.close()


# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description='Stage 2 (Muscle): Direct PPO Training')
    parser.add_argument('--c3d', type=str, default=None)
    parser.add_argument('--steps', type=int, default=500000000)
    parser.add_argument('--n_envs', type=int, default=12)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--resume', type=str, default=None)

    parser.add_argument('--model', type=str, default=None)
    parser.add_argument('--motor_baseline', type=str,
                        default='checkpoints_ppo/ppo_78000000_steps.zip')
    parser.add_argument('--validate', action='store_true')
    parser.add_argument('--visualize', action='store_true')
    parser.add_argument('--val_episodes', type=int, default=20)
    parser.add_argument('--slow', type=float, default=1.0)

    args = parser.parse_args()

    if args.c3d is None:
        for f in ['02_01.c3d', 'data/02_01.c3d']:
            if os.path.exists(f):
                args.c3d = f
                break

    if args.validate:
        validate_model(args)
    elif args.visualize:
        visualize_model(args)
    else:
        train(args)


if __name__ == '__main__':
    main()

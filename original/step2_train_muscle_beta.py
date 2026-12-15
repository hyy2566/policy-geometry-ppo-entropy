#!/usr/bin/env python3
"""
Beta(α,β≥1) Muscle PPO Training (ABLATION — alternative distribution)
=================================================================================

Tests whether the bang-bang regime observed in muscle PPO is specific to
clipped-Gaussian sampling, or generic to PPO on bounded high-dim action
spaces. Uses Chou et al. 2017 (ICML) parameterization which restricts
alpha, beta to [1, +inf), so the Beta distribution is unimodal interior
with NO boundary mass possible — direct stress test of H3.

Matches the Filter config (asymmetric biological τ = 10/40 ms) in every
respect EXCEPT the action distribution. Identical hyperparams, identical
145M compute.

Usage:
    python step2_train_muscle_beta.py --seed 0 --c3d 02_01.c3d --device cuda
    python step2_train_muscle_beta.py --seed 0 --c3d 02_01.c3d --device cuda --steps 1000000   # smoke
    python step2_train_muscle_beta.py --seed 0 --c3d 02_01.c3d --device cuda \
        --resume checkpoints_muscle_beta_seed0/muscle_beta_seed0_5500044_steps.zip

Output:
    checkpoints_muscle_beta_seed{N}/
        muscle_beta_seed{N}_best.zip
        muscle_beta_seed{N}_final.zip
        muscle_beta_seed{N}_500004_steps.zip ...
        alpha_beta_log.csv
        tensorboard/
"""
import os
import sys
import argparse
import csv
import warnings
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco
import torch as th
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Beta, Independent

warnings.filterwarnings('ignore')


# ═══════════════════════════════════════════════════════════════════
# Beta(α≥1, β≥1) distribution for SB3 PPO
# ═══════════════════════════════════════════════════════════════════
from stable_baselines3.common.distributions import Distribution
from stable_baselines3.common.policies import ActorCriticPolicy


class BetaDistribution(Distribution):
    """Independent Beta(α, β) per action dim, Chou et al. 2017 parameterization:
       α = softplus(α_raw) + 1, β = softplus(β_raw) + 1, so α, β ∈ [1, ∞).
    """
    def __init__(self, action_dim: int):
        super().__init__()
        self.action_dim = action_dim
        self.distribution = None
        self._alpha = None
        self._beta = None

    def proba_distribution_net(self, latent_dim: int, log_std_init: float = 0.0):
        action_net = nn.Linear(latent_dim, 2 * self.action_dim)
        log_std = nn.Parameter(th.zeros(self.action_dim), requires_grad=False)
        return action_net, log_std

    def proba_distribution(self, action_params, log_std=None):
        alpha_raw, beta_raw = action_params.chunk(2, dim=-1)
        alpha = (F.softplus(alpha_raw) + 1.0).clamp(max=1e3)
        beta = (F.softplus(beta_raw) + 1.0).clamp(max=1e3)
        self._alpha = alpha
        self._beta = beta
        self.distribution = Independent(Beta(alpha, beta), 1)
        return self

    def log_prob(self, actions):
        a = actions.clamp(min=1e-6, max=1.0 - 1e-6)
        return self.distribution.log_prob(a)

    def entropy(self):
        return self.distribution.entropy()

    def sample(self):
        return self.distribution.rsample()

    def mode(self):
        a, b = self._alpha, self._beta
        denom = (a + b - 2.0).clamp(min=1e-3)
        return ((a - 1.0) / denom).clamp(0.0, 1.0)

    def actions_from_params(self, action_params, deterministic=False, log_std=None):
        self.proba_distribution(action_params)
        return self.mode() if deterministic else self.sample()

    def log_prob_from_params(self, action_params, log_std=None):
        actions = self.actions_from_params(action_params)
        return actions, self.log_prob(actions)


class BetaPolicy(ActorCriticPolicy):
    """SB3 ActorCriticPolicy with BetaDistribution. Action space must be Box [0,1]^d."""

    def _build(self, lr_schedule):
        self._build_mlp_extractor()
        action_dim = int(np.prod(self.action_space.shape))
        self.action_dist = BetaDistribution(action_dim)
        latent_dim_pi = self.mlp_extractor.latent_dim_pi
        self.action_net, self.log_std = self.action_dist.proba_distribution_net(
            latent_dim=latent_dim_pi, log_std_init=0.0
        )
        self.value_net = nn.Linear(self.mlp_extractor.latent_dim_vf, 1)

        if self.ortho_init:
            module_gains = {
                self.features_extractor: np.sqrt(2),
                self.mlp_extractor: np.sqrt(2),
                self.action_net: 0.01,  # small init -> alpha,beta near 1.69 (near-uniform)
                self.value_net: 1.0,
            }
            if not self.share_features_extractor:
                module_gains[self.pi_features_extractor] = np.sqrt(2)
                module_gains[self.vf_features_extractor] = np.sqrt(2)
                del module_gains[self.features_extractor]
            for module, gain in module_gains.items():
                module.apply(lambda m: self.init_weights(m, gain))

        self.optimizer = self.optimizer_class(
            self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs
        )

    def _get_action_dist_from_latent(self, latent_pi):
        return self.action_dist.proba_distribution(self.action_net(latent_pi))

    def _predict(self, observation, deterministic=False):
        features = self.extract_features(observation)
        if self.share_features_extractor:
            latent_pi, _ = self.mlp_extractor(features)
        else:
            pi_features, _ = features
            latent_pi = self.mlp_extractor.forward_actor(pi_features)
        dist = self._get_action_dist_from_latent(latent_pi)
        return dist.get_actions(deterministic=deterministic)


# ═══════════════════════════════════════════════════════════════════
# Pure Muscle Environment with FILTER (asymmetric biological τ = 10/40 ms)
# Identical pattern to MyoLegMuscleEnvSymTau but WITHOUT dynprm patch.
# ═══════════════════════════════════════════════════════════════════
class MyoLegMuscleEnvFilter(gym.Env):
    """
    Pure muscle-driven env with biological asymmetric τ (10/40 ms, MuJoCo defaults).

    Identical to MyoLegMuscleEnvSymTau except:
      - No dynprm patch (asymmetric τ_act < τ_deact retained)

    This is the Filter config from the paper (matches expA_actdyn_*).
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
        # NO dynprm patch — keep biological 10/40 ms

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

    print("\n" + "=" * 75)
    print(f"  Beta(α≥1, β≥1) Muscle PPO  --  Filter config  --  SEED {args.seed}")
    print("=" * 75)
    print(f"  Test: whether bang-bang requires clipped-Gaussian boundary mechanism")
    print(f"  Beta with Chou 2017 param: α=softplus(α_raw)+1, β=softplus(β_raw)+1")
    print(f"  -> No boundary mass possible. If still bang-bang -> H3 generalized.")
    print(f"  -> If precise control -> bang-bang IS the clip artifact.")
    print("─" * 75)
    print(f"  C3D:    {args.c3d}")
    print(f"  Steps:  {args.steps:,}")
    print(f"  Envs:   {args.n_envs}")
    print(f"  Device: {args.device}")
    print(f"  Seed:   {args.seed}")
    print(f"  τ:      asymmetric biological 10/40 ms (Filter config)")
    if args.resume:
        print(f"  Resume: {args.resume}")
    print(f"  Save:   {args.save_dir}")
    print("=" * 75)

    save_dir = args.save_dir
    os.makedirs(save_dir, exist_ok=True)

    def make_env(rank):
        def _init():
            env = MyoLegMuscleEnvFilter(c3d_path=args.c3d)
            env = Monitor(env)
            env.reset(seed=args.seed * 10000 + rank)
            return env
        return _init

    print(f"\n[1/3] Creating {args.n_envs} environments...")
    vec_env = SubprocVecEnv([make_env(i) for i in range(args.n_envs)])

    print(f"\n[2/3] Initializing PPO with BetaPolicy...")
    if args.resume:
        print(f"  Resuming from {args.resume}...")
        model = PPO.load(args.resume, env=vec_env, device=args.device,
                         tensorboard_log=os.path.join(save_dir, 'tensorboard'))
    else:
        model = PPO(
            BetaPolicy,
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
    print(f"  Net arch:   pi=[512,512], vf=[512,512], ReLU")
    print(f"  Action dist: Beta(α, β), α,β ∈ [1, ∞)")
    print(f"  data.act override: OFF (filter preserved, biological asymmetric τ)")

    # Verify initial alpha, beta
    obs = vec_env.reset()
    with th.no_grad():
        obs_t = th.as_tensor(obs, dtype=th.float32, device=model.device)
        features = model.policy.extract_features(obs_t)
        latent_pi, _ = model.policy.mlp_extractor(features)
        params = model.policy.action_net(latent_pi)
        model.policy.action_dist.proba_distribution(params)
        a0 = model.policy.action_dist._alpha.cpu().numpy()
        b0 = model.policy.action_dist._beta.cpu().numpy()
    print(f"  Initial α: range {a0.min():.3f}-{a0.max():.3f}, mean {a0.mean():.3f}")
    print(f"  Initial β: range {b0.min():.3f}-{b0.max():.3f}, mean {b0.mean():.3f}")
    print(f"  (Expected ~1.69 = softplus(0)+1 from gain=0.01 ortho-init)")

    # ── Diagnostic CSV ──
    csv_path = os.path.join(save_dir, 'alpha_beta_log.csv')
    with open(csv_path, 'w', newline='') as f:
        csv.writer(f).writerow([
            'step', 'mean_R_last50', 'mean_L_last50',
            'alpha_mean', 'alpha_min', 'alpha_max',
            'beta_mean', 'beta_min', 'beta_max',
            'eff_sigma_mean', 'eff_sigma_max',
        ])

    # ── Callback ──
    label = f"beta_seed{args.seed}"
    save_dir_local = save_dir

    class BetaCallback(BaseCallback):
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
                # Pull current alpha, beta from policy
                a = cb_self.model.policy.action_dist._alpha
                b = cb_self.model.policy.action_dist._beta
                if a is not None and b is not None:
                    a_np = a.detach().cpu().numpy()
                    b_np = b.detach().cpu().numpy()
                    eff = np.sqrt(a_np * b_np / ((a_np + b_np)**2 * (a_np + b_np + 1)))
                    pct = cb_self.num_timesteps / cb_self.locals.get('total_timesteps', 1) * 100
                    print(f"  [{pct:5.1f}%] {cb_self.num_timesteps:>12,} | "
                          f"R={mean_r:6.0f} L={mean_l:.0f} | "
                          f"α={a_np.mean():.2f}({a_np.min():.1f}-{a_np.max():.1f}) "
                          f"β={b_np.mean():.2f}({b_np.min():.1f}-{b_np.max():.1f}) "
                          f"σ_eff={eff.mean():.3f}")
                    # CSV
                    with open(csv_path, 'a', newline='') as f:
                        csv.writer(f).writerow([
                            cb_self.num_timesteps, mean_r, mean_l,
                            float(a_np.mean()), float(a_np.min()), float(a_np.max()),
                            float(b_np.mean()), float(b_np.min()), float(b_np.max()),
                            float(eff.mean()), float(eff.max()),
                        ])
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
        callback=BetaCallback(),
        progress_bar=False,
        reset_num_timesteps=(args.resume is None),
    )

    model.save(os.path.join(save_dir, f"muscle_{label}_final"))
    print(f"\n  Training complete.")
    print(f"  Best:  {save_dir}/muscle_{label}_best.zip")
    print(f"  Final: {save_dir}/muscle_{label}_final.zip")
    print(f"  Logs:  {csv_path}")

    vec_env.close()


def main():
    parser = argparse.ArgumentParser(description='Muscle PPO with Beta(α,β≥1) policy')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--c3d', type=str, default=None)
    parser.add_argument('--steps', type=int, default=145_000_000,
                        help='Default 145M to match Filter/Sym-τ compute')
    parser.add_argument('--n_envs', type=int, default=12)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--save_dir', type=str, default=None)
    args = parser.parse_args()

    if args.save_dir is None:
        args.save_dir = f'checkpoints_muscle_beta_seed{args.seed}'

    if args.c3d is None:
        for f in ['02_01.c3d', 'data/02_01.c3d']:
            if os.path.exists(f):
                args.c3d = f
                break

    train(args)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""
step2_train_muscle_tanh_env.py
===============================
Tanh-squashed muscle PPO -- squash applied in the ENVIRONMENT, not the policy.

Why this exists
---------------
step2_train_muscle_tanh_v2_seed0.py implements the squash inside a custom SB3
distribution. Its log_prob() has to recover u from a via atanh, which blows up
as a -> 1 (u ~ 7) and produced NaN gradients: seed 1 crashed at 67.6M, and the
"stabilised" variant crashed at 2.7M because the clamps blocked the
reparameterisation gradient. Only seed 0 survived, by luck of the sample
sequence, which is why Appendix H is n=1 and non-confirmatory.

The fix is to notice where the Filter config actually applies its nonlinearity.
In step2_train_muscle_actdyn_seeds.py, line 94:

    muscle_action = np.clip(muscle_action, 0.0, 1.0)     # <- inside env.step()

The POLICY is a plain SB3 DiagGaussian over an unbounded variable; the ENV does
the bounding. So the exactly-matched tanh comparison changes that one line:

    Filter:  a = clip(u, 0, 1)              u ~ N(mu, sigma)
    Tanh:    a = (tanh(u) + 1) / 2          u ~ N(mu, sigma)     <- this script

Consequences:
  * No custom distribution, no atanh, no Jacobian correction, no clamps.
    log_prob is a plain Gaussian over u. NaN is structurally impossible.
  * The policy class, entropy definition (H over u), optimiser, network,
    reward, observation, termination and hyperparameters are byte-identical
    to Filter. The ONLY difference in the whole pipeline is hard clip ->
    smooth squash, which is precisely the ablation requested follow-up:.
  * Checkpoints load with plain PPO.load() -- no custom classes to import.

Action space
------------
Widened to [-U_RANGE, +U_RANGE] so that SB3's own
    clipped_actions = np.clip(actions, action_space.low, action_space.high)
in collect_rollouts() does not re-introduce a hard clip before the env sees u.
With U_RANGE = 10, tanh(10) = 1 - 8.2e-9, so that outer clip is a numerical
no-op on the resulting activation. It only guards against inf/NaN.

What this tests
---------------
Tanh removes the ATOM of probability mass at the bounds that a clipped Gaussian
has, but it does NOT by itself prevent boundary CONCENTRATION: if sigma grows
large, tanh(u) still piles up near +-1. So this is a real test, not a
foregone conclusion. The n=1 observation in Appendix H had log sigma = -0.62
(sigma < 1, opposite in sign to Filter's +0.79), i.e. under tanh the policy
chose to SHRINK sigma rather than inflate it. Three seeds will show whether
that is reproducible.

Usage
-----
    # wiring check, no training (30 seconds)
    python step2_train_muscle_tanh_env.py --check

    # short smoke test (2 envs, 20k steps, ~2 minutes)
    python step2_train_muscle_tanh_env.py --seed 0 --smoke

    # real runs, 145M steps each to match Filter compute
    python step2_train_muscle_tanh_env.py --seed 0 --c3d 02_01.c3d --device cuda
    python step2_train_muscle_tanh_env.py --seed 1 --c3d 02_01.c3d --device cuda
    python step2_train_muscle_tanh_env.py --seed 2 --c3d 02_01.c3d --device cuda

    # resume
    python step2_train_muscle_tanh_env.py --seed 1 --resume \
        checkpoints_muscle_tanhenv_seed1/muscle_tanhenv_seed1_5500044_steps.zip

Output:
    checkpoints_muscle_tanhenv_seed{N}/
        muscle_tanhenv_seed{N}_best.zip
        muscle_tanhenv_seed{N}_final.zip
        muscle_tanhenv_seed{N}_{steps}_steps.zip
        tensorboard/

Expected runtime: ~16-18h on RTX 5090 with n_envs=12, same as Filter.
"""

import os, sys, argparse
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco
import torch.nn as nn
import warnings
warnings.filterwarnings('ignore')

U_RANGE = 10.0      # tanh(10) = 1 - 8.2e-9, so SB3's box clip is a no-op
SAT_EPS = 0.05      # paper's 5% saturation threshold, for live monitoring


# ═══════════════════════════════════════════════════════════════════
# Environment: identical to Filter except clip -> tanh squash
# ═══════════════════════════════════════════════════════════════════

class MyoLegMuscleEnvTanh(gym.Env):
    """
    Filter-preserved muscle env (MuJoCo integrates da/dt = (ctrl - a)/tau with
    tau_act = 10 ms, tau_deact = 40 ms), with the action mapping changed from

        a = clip(u, 0, 1)        (MyoLegMuscleEnvActDyn)
    to
        a = (tanh(u) + 1) / 2    (here)

    Everything downstream of that line -- ctrl assignment, frame_skip, physics,
    reward, termination, observation -- is copied unchanged from
    step2_train_muscle_actdyn_seeds.MyoLegMuscleEnvActDyn.
    """

    metadata = {'render_modes': []}

    @staticmethod
    def squash(u):
        """u (pre-squash, unbounded) -> a (muscle activation in (0,1)).
        Import this in eval scripts; raw buffer actions are in u-space."""
        u = np.clip(np.asarray(u, dtype=np.float64), -U_RANGE, U_RANGE)
        return 0.5 * (np.tanh(u) + 1.0)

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

        # Pre-squash action space. NOT [0,1]: that would make SB3 clip u.
        self.action_space = spaces.Box(
            low=-U_RANGE, high=U_RANGE,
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

    def step(self, u):
        """u is the raw Gaussian sample; the env squashes it. No clipping to
        the activation bounds anywhere -- tanh guarantees a in (0, 1)."""
        u = np.asarray(u, dtype=np.float64)
        muscle_action = self.squash(u)
        env = self.env

        env.data.ctrl[env.muscle_idx] = muscle_action
        env.data.ctrl[env.motor_idx] = 0.0

        # Filter preserved: no data.act override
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
        # live diagnostics (scalars only -- keeps VecEnv pickling cheap)
        info['sat_frac'] = float(np.mean(
            (muscle_action < SAT_EPS) | (muscle_action > 1.0 - SAT_EPS)))
        info['mean_abs_u'] = float(np.mean(np.abs(u)))

        return obs, float(reward), terminated, truncated, info

    def close(self):
        self.env.close()


# ═══════════════════════════════════════════════════════════════════
# Wiring check (no training)
# ═══════════════════════════════════════════════════════════════════

def check(args):
    print("\n" + "=" * 68)
    print("  Wiring check: env-side tanh squash")
    print("=" * 68)

    for u in [-10.0, -3.0, -1.0, 0.0, 1.0, 3.0, 10.0]:
        a = float(MyoLegMuscleEnvTanh.squash(np.array([u]))[0])
        flag = ' <- saturated at 5%' if (a < SAT_EPS or a > 1 - SAT_EPS) else ''
        print(f"    u = {u:+6.1f}  ->  a = {a:.8f}{flag}")
    print(f"\n    tanh({U_RANGE}) = {np.tanh(U_RANGE):.12f}"
          f"  -> the SB3 box clip at +-{U_RANGE} is a numerical no-op")

    print("\n  Building env...")
    env = MyoLegMuscleEnvTanh(c3d_path=args.c3d)
    print(f"    action_space  = {env.action_space}")
    print(f"    obs_space     = {env.observation_space}")
    assert env.action_space.low.min() < 0, "action space must be pre-squash"

    obs, _ = env.reset(seed=0)
    print(f"    reset obs shape = {obs.shape}")

    # sigma = 1 at init: what does the initial action distribution look like?
    rng = np.random.RandomState(0)
    for sigma in [1.0, 2.5, 0.5]:
        u = rng.normal(0.0, sigma, size=(20000,))
        a = MyoLegMuscleEnvTanh.squash(u)
        sat = np.mean((a < SAT_EPS) | (a > 1 - SAT_EPS))
        print(f"    u ~ N(0, {sigma:>3}) -> activation sat@5% = {sat * 100:5.1f}%"
              f"   (clipped Gaussian at sigma=2.5 gives ~84%)")

    r = 0.0
    for _ in range(50):
        obs, rew, term, trunc, info = env.step(rng.normal(0, 1, size=env.action_space.shape))
        r += rew
        if term or trunc:
            break
    print(f"\n    50 random steps ran, cumulative reward = {r:.1f}, "
          f"last sat_frac = {info['sat_frac']:.3f}")
    env.close()
    print("\n  OK. Nothing to load, nothing custom to pickle.\n")


# ═══════════════════════════════════════════════════════════════════
# Training
# ═══════════════════════════════════════════════════════════════════

def train(args):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import SubprocVecEnv
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.callbacks import BaseCallback

    print("\n" + "=" * 68)
    print(f"  Muscle PPO, ENV-SIDE TANH SQUASH  --  SEED {args.seed}")
    print("=" * 68)
    print(f"  C3D:    {args.c3d}")
    print(f"  Steps:  {args.steps:,}")
    print(f"  Envs:   {args.n_envs}")
    print(f"  Device: {args.device}")
    print(f"  Seed:   {args.seed}")
    if args.resume:
        print(f"  Resume: {args.resume}")
    print(f"  Save:   {args.save_dir}")
    print(f"  KEY:    a = (tanh(u)+1)/2 in env.step(); policy is stock DiagGaussian")
    print(f"          filter preserved (no data.act override), tau = 10/40 ms")
    print("=" * 68)

    save_dir = args.save_dir
    os.makedirs(save_dir, exist_ok=True)

    def make_env(rank):
        def _init():
            env = MyoLegMuscleEnvTanh(c3d_path=args.c3d)
            env = Monitor(env, info_keywords=('sat_frac', 'mean_abs_u'))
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
            "MlpPolicy",                       # stock policy, stock DiagGaussian
            vec_env,
            seed=args.seed,
            policy_kwargs=dict(
                net_arch=dict(pi=[512, 512], vf=[512, 512]),
                activation_fn=nn.ReLU,
                log_std_init=args.log_std_init,
            ),
            learning_rate=1e-4,
            n_steps=2048,
            batch_size=128,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.99,
            clip_range=0.2,
            ent_coef=args.ent_coef,
            max_grad_norm=0.5,
            device=args.device,
            tensorboard_log=os.path.join(save_dir, 'tensorboard'),
            verbose=0,
        )

    n_params = sum(p.numel() for p in model.policy.parameters())
    print(f"  Action dim: {vec_env.action_space.shape[0]} (PRE-SQUASH u)")
    print(f"  Action box: [{-U_RANGE}, {U_RANGE}] (widened; env squashes to (0,1))")
    print(f"  Obs dim:    {vec_env.observation_space.shape[0]}")
    print(f"  Parameters: {n_params:,}")
    print(f"  Net arch:   [512, 512] (pi & vf), ReLU")
    print(f"  log_std init: {args.log_std_init:+.2f}")
    print(f"  Distribution: SB3 DiagGaussian (NOT SquashedDiagGaussian)")

    save_dir_local = save_dir
    seed_tag = f"seed{args.seed}"

    class SeedCallback(BaseCallback):
        def __init__(cb_self):
            super().__init__()
            cb_self.best_reward = -np.inf
            cb_self.ep_rewards = []
            cb_self.ep_lengths = []
            cb_self.sat_fracs = []
            cb_self.abs_us = []
            cb_self.last_log = 0
            cb_self.last_save = 0
            cb_self.save_freq = 500_000
            cb_self.log_freq = 10_000

        def _on_step(cb_self):
            for info in cb_self.locals.get('infos', []):
                if 'sat_frac' in info:
                    cb_self.sat_fracs.append(info['sat_frac'])
                    cb_self.abs_us.append(info['mean_abs_u'])
                if 'episode' in info:
                    cb_self.ep_rewards.append(info['episode']['r'])
                    cb_self.ep_lengths.append(info['episode']['l'])
            cb_self.sat_fracs = cb_self.sat_fracs[-5000:]
            cb_self.abs_us = cb_self.abs_us[-5000:]

            if (cb_self.num_timesteps - cb_self.last_log >= cb_self.log_freq
                    and len(cb_self.ep_rewards) > 0):
                mean_r = np.mean(cb_self.ep_rewards[-50:])
                mean_l = np.mean(cb_self.ep_lengths[-50:])
                ls = cb_self.model.policy.log_std.data.cpu().numpy()
                q10, q50, q90 = np.percentile(ls, [10, 50, 90])
                top10 = float(np.sort(ls)[-10:].mean())
                sat = np.mean(cb_self.sat_fracs) * 100 if cb_self.sat_fracs else float('nan')
                au = np.mean(cb_self.abs_us) if cb_self.abs_us else float('nan')
                pct = cb_self.num_timesteps / cb_self.locals.get('total_timesteps', 1) * 100
                print(f"  [{pct:5.1f}%] {cb_self.num_timesteps:>12,} | "
                      f"R={mean_r:6.0f} L={mean_l:.0f} | "
                      f"log_std mean={ls.mean():+.3f} med={q50:+.3f} q10/90={q10:+.2f}/{q90:+.2f} top10={top10:+.2f} "
                      f"range=[{ls.min():+.2f},{ls.max():+.2f}] | "
                      f"sat={sat:4.1f}% |u|={au:.2f}")

                if not np.all(np.isfinite(ls)):
                    print("  !! log_std has non-finite entries -- aborting.")
                    return False

                cb_self.last_log = cb_self.num_timesteps
                if mean_r > cb_self.best_reward and len(cb_self.ep_rewards) >= 10:
                    cb_self.best_reward = mean_r
                    cb_self.model.save(
                        os.path.join(save_dir_local, f"muscle_tanhenv_{seed_tag}_best"))

            if cb_self.num_timesteps - cb_self.last_save >= cb_self.save_freq:
                cb_self.model.save(os.path.join(
                    save_dir_local, f"muscle_tanhenv_{seed_tag}_{cb_self.num_timesteps}_steps"))
                cb_self.last_save = cb_self.num_timesteps

            return True

    print(f"\n[3/3] Training...")
    print(f"  Watch the sat column: Filter sits at ~89%. If tanh works it should")
    print(f"  settle well below that, and log_std should stay negative.\n")

    # SB3's _setup_learn does `total_timesteps += self.num_timesteps` when
    # reset_num_timesteps is False. Passing the full target on resume would
    # therefore train args.steps MORE steps. Treat --steps as the TOTAL target.
    remaining = args.steps
    if args.resume:
        already = model.num_timesteps
        remaining = max(args.steps - already, 0)
        print(f"  Resumed at {already:,} steps -> training {remaining:,} more "
              f"to reach {args.steps:,} total.\n")
        if remaining == 0:
            print("  Target already reached; nothing to do.")
            vec_env.close()
            return

    model.learn(
        total_timesteps=remaining,
        callback=SeedCallback(),
        progress_bar=False,
        reset_num_timesteps=(args.resume is None),
    )

    model.save(os.path.join(save_dir, f"muscle_tanhenv_{seed_tag}_final"))
    print(f"\n  Training complete.")
    print(f"  Best:  {save_dir}/muscle_tanhenv_{seed_tag}_best.zip")
    print(f"  Final: {save_dir}/muscle_tanhenv_{seed_tag}_final.zip")
    print(f"\n  NOTE: raw checkpoint actions are PRE-SQUASH u. Any eval script")
    print(f"        must apply MyoLegMuscleEnvTanh.squash(u) before computing")
    print(f"        saturation, switching rate or PSD.")
    vec_env.close()


def main():
    p = argparse.ArgumentParser(description='Muscle PPO with env-side tanh squash')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--c3d', type=str, default=None)
    p.add_argument('--steps', type=int, default=145_000_000)
    p.add_argument('--n_envs', type=int, default=12)
    p.add_argument('--device', type=str, default='cuda')
    p.add_argument('--resume', type=str, default=None)
    p.add_argument('--save_dir', type=str, default=None)
    p.add_argument('--ent_coef', type=float, default=1e-3,
                   help='Set 0 for the no-entropy control. Without it a\n'
                        'successful H(a) run only shows that MOVING the\n'
                        'entropy target changes the variance dynamics; it\n'
                        'cannot show that latent entropy DRIVES the drift,\n'
                        'because the surrogate and the optimizer alone are\n'
                        'never tested.')
    p.add_argument('--log_std_init', type=float, default=0.0,
                   help='Matches Filter (sigma = 1 at init). Do not change '
                        'unless you also rerun Filter.')
    p.add_argument('--check', action='store_true',
                   help='Verify the squash and env wiring, then exit')
    p.add_argument('--smoke', action='store_true',
                   help='2 envs, 20k steps, for a quick end-to-end test')
    args = p.parse_args()

    if args.c3d is None:
        for f in ['02_01.c3d', 'data/02_01.c3d']:
            if os.path.exists(f):
                args.c3d = f
                break

    if args.check:
        check(args)
        return

    if args.smoke:
        args.steps = 20_000
        args.n_envs = 2
        args.save_dir = args.save_dir or '_smoke_tanhenv'
        print("  SMOKE TEST: 2 envs, 20k steps, throwaway save dir.")

    if args.save_dir is None:
        args.save_dir = f'checkpoints_muscle_tanhenv_seed{args.seed}'

    train(args)


if __name__ == '__main__':
    main()

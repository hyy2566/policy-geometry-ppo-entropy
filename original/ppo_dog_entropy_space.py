#!/usr/bin/env python3
"""
ppo_dog_entropy_space.py
========================
External validation of the entropy-target-space mechanism on a non-MyoSuite,
non-musculoskeletal task using an independent PPO implementation.

Scope of the claim: this removes "MyoSuite-specific" and "Stable-Baselines3-specific",
not "MuJoCo-specific" — dm_control is also built on MuJoCo — and obviously not
"PPO-specific" or "Gaussian-policy-specific", since both are held fixed by design.

Why this experiment exists
--------------------------
The MyoLeg result rests on one simulator family and one PPO implementation, so
two reviewer objections remain open:

    "Is this MyoSuite-specific, or muscle-specific?"
    "Is this a property of PPO, or of Stable-Baselines3's PPO?"

This script answers both at once. The environment is DeepMind Control Suite
dog-stand (38-dimensional continuous action, non-musculoskeletal), and the
algorithm is the official single-file CleanRL `ppo_continuous_action.py`.

**Only three things are changed relative to upstream CleanRL:**

    1. ClipAction is replaced by a latent tanh action transformation
    2. the entropy objective can be latent H(u), none, or executed H(y)
    3. diagnostic logging of the policy geometry

The PPO surrogate, GAE, clipped objective, value loss, advantage normalisation,
minibatching, Adam and all default hyperparameters are untouched. State this in
the paper: *the external validation modified the official CleanRL PPO only at
the action transformation, the entropy objective, and diagnostic logging.*

Action spaces
-------------
The policy is a diagonal Gaussian over an unbounded latent `u`, exactly as in
the MyoLeg tanh experiments:

    u ~ N(mu(s), sigma^2)        sigma is state-independent and learnable
    y = tanh(u) in (-1,1)^38     normalised executed action
    a = b + s * y                physical action, b and s from the action space

`ClipAction` must NOT be used. Re-introducing a hard clip would confound the
entropy-target intervention with clipping, which is the exact confusion this
project spent months separating.

PPO ratio
---------
The ratio is computed on the LATENT `u`, with no Jacobian correction:

    pi_a(a) = pi_u(u) * |du/da|

so the Jacobian is identical under the old and new parameters at a stored
sample and cancels:

    pi_new,a(a) / pi_old,a(a) = pi_new,u(u) / pi_old,u(u)

This is exact, not an approximation. In practice CleanRL's `log_prob(action)`
is reused unchanged; only the semantics of `action` change from "environment
action" to "latent u". No `atanh` appears anywhere, which is what destroyed the
original policy-side tanh implementation in the MyoLeg study.

Entropy objectives
------------------
    latent    H(u) = sum_i (log sigma_i + 0.5 log 2 pi e)
              dH/dmu = 0 exactly, dH/dlog sigma_i = 1 exactly
    none      ent_coef = 0
    executed  H(y) = H(u) + E_u[ sum_i log(1 - tanh^2 u_i) ]
              dH/dmu = -2 E[tanh u], an inward restoring force

The physical action adds `sum_i log s_i`, a constant independent of the policy
parameters, so it does not enter the gradient and is omitted.

The Monte-Carlo estimator matches the MyoLeg implementation exactly: K=4
antithetic reparameterised samples, and the numerically stable log-Jacobian
`log(1 - tanh^2 u) = log 4 - 2u - 2 softplus(-2u)`. In float32 the direct form
is already wrong by 0.06 at |u| = 8.

Saturation is defined identically to the MyoLeg study
-----------------------------------------------------
MyoLeg executed actions live in [0,1] and saturation is `a <= 0.05 or a >= 0.95`,
i.e. within 5% of the range of either bound. Under the normalisation `y = 2a-1`
that is exactly `|y| >= 0.9`. Here `y = tanh(u)` already lives in (-1,1), so the
same rule applies with the same latent threshold:

    u* = atanh(0.9) = 1.4722194895832204

No metric needs redefining across the two tasks.

Pre-specified success criteria — fixed before running
------------------------------------------------------
Return ordering is NOT a criterion. The MyoLeg ordering
`R_noent > R_H(a) > R_H(u)` may well be task-specific. What must replicate is
the mechanism:

    1. log sigma under H(u) exceeds log sigma under no entropy, and ideally
       H(u) rises while no entropy falls
    2. P10 under H(a) is below P10 under no entropy, and ideally also below
       P10 under H(u)
    3. the strongest possible outcome: P01(no entropy) < P01(H(a)) while
       P11(no entropy) > P11(H(a)), reproducing
       "variance minimisation does not produce interior policy geometry"
       on a 38-dimensional non-muscle task with an independent PPO

`ent_coef = 1e-3` is carried over unchanged from the MyoLeg experiments. It is
NOT to be tuned after seeing results. If the mechanism fails to replicate at
1e-3, that is reported as an external null result; a coefficient sensitivity
study over {0, 1e-4, 1e-3, 3e-3} would then be a separate, explicitly secondary
experiment.

Note that CleanRL's own default is `ent_coef = 0.0`, so the condition must
always be passed explicitly on the command line — never rely on the default.

Usage
-----
    python ppo_dog_entropy_space.py --check          # math checks, no training

    # smoke test: two PPO iterations, checks wiring only
    python ppo_dog_entropy_space.py --entropy-mode latent --ent-coef 0.001 --seed 0 \
        --total-timesteps 4096 --diag-every 2048 --save-every 4096

    # go/no-go pilot, seed 0, three conditions, exactly 489 buffers
    python ppo_dog_entropy_space.py --entropy-mode latent   --ent-coef 0.001 --seed 0 --total-timesteps 1001472
    python ppo_dog_entropy_space.py --entropy-mode none     --ent-coef 0     --seed 0 --total-timesteps 1001472
    python ppo_dog_entropy_space.py --entropy-mode executed --ent-coef 0.001 --seed 0 --total-timesteps 1001472

    # final: 1465 buffers = 3,000,320 steps, seeds 0/1/2, three conditions, all fresh
    python ppo_dog_entropy_space.py --entropy-mode <mode> --ent-coef <c> --seed <s> --total-timesteps 3000320

Experiment definition
---------------------
Step counts are exact multiples of the 2048-step buffer: 489 x 2048 = 1,001,472
for the pilot and 1465 x 2048 = 3,000,320 for the final runs. Asking for a round
1,000,000 would silently execute 999,424.

**The pilot is a go/no-go check and does not enter the final statistics, and it
is not resumed into the final runs.** `anneal_lr` drives the learning rate to
zero over whatever horizon `--total-timesteps` specifies, so a 1M run continued
to 3M is not equivalent to a run trained on a 3M schedule from the start. If the
pilot passes, all nine final runs start fresh.
"""

import argparse
import json
import os
import random
import time
from dataclasses import dataclass, field

import numpy as np

U_STAR = float(np.arctanh(0.9))          # 1.4722194895832204
SAT_Y = 0.9                              # |y| >= 0.9, identical to MyoLeg's 5% margin
PROTOCOL = 'dog-entropy-space-v1'

# ── Direct mean-regularizer baselines ───────────────────────────────────────
# A reader will ask whether a plain penalty on the policy mean reproduces the
# H(a) geometry. If it does, the "entropy target space" framing is weaker; if it
# does not, the framing is much stronger. Either way the comparison has to be
# run, and its calibration has to be fixed before any result is seen.
#
# Objectives, batch mean over states and SUM over action dimensions:
#
#     L_tanh2 = (lambda/2) * E_s[ sum_i tanh^2( mu_i(s) ) ]
#     L_l2    = (lambda/2) * E_s[ sum_i mu_i(s)^2 ]
#
# so the component-wise gradients are
#
#     d L_tanh2 / d mu_i = lambda * tanh(mu_i) * sech^2(mu_i)
#     d L_l2    / d mu_i = lambda * mu_i
#
# Calibration point: the geometric threshold u* = atanh(0.9), matched against
# the ZERO-DISPERSION analytic H(a) entropy-loss mean gradient
#
#     |g_mu^H(a)| = 2 * c_ent * tanh(u*) = 1.8e-3   for c_ent = 1e-3
#
# The zero-dispersion reference is used deliberately: a finite-sigma estimate
# would depend on a trained checkpoint that has already been inspected, whereas
# this constant is fixed by the action map alone.
#
# The three regularizers differ in how the restoring force behaves as the mean
# is pushed further out, which is the whole point of the comparison:
#
#     |mu|            0.66     1.47     2.07     3.00     8.00
#     H(a)  / 2c_ent  0.577    0.900    0.969    0.995    1.000   -> saturates
#     tanh2 / peak    1.000    0.444    0.155    0.026    ~0      -> collapses
#     l2              grows without bound
#
# Note also that neither penalty touches log sigma, whereas H(a) does. Matching
# on mu therefore does not make them the same intervention.
U_STAR_REF = float(np.arctanh(0.9))
_HA_REF_GRAD = 2.0 * 1e-3 * 0.9                       # 1.8e-3
LAMBDA_TANH2 = _HA_REF_GRAD / (0.9 * (1.0 - 0.9 ** 2))   # 0.0105263158
LAMBDA_L2 = _HA_REF_GRAD / U_STAR_REF                     # 0.0012226438


# ────────────────────────────────────────────────────────────────────────────
# Math, shared with the MyoLeg implementation
# ────────────────────────────────────────────────────────────────────────────

def log_one_minus_tanh_sq(u):
    """log(1 - tanh^2 u), numerically stable.

    Equals log 4 - 2u - 2 softplus(-2u). The direct form log(1 - tanh(u)**2)
    loses all precision in float32 for |u| beyond about 6 through catastrophic
    cancellation; the H(u) runs in the MyoLeg study reached mean |u| = 3.3 with
    much larger tail samples.
    """
    import torch as th
    import torch.nn.functional as F
    return float(np.log(4.0)) - 2.0 * u - 2.0 * F.softplus(-2.0 * u)


def normal_cdf(x):
    from math import erf, sqrt
    return 0.5 * (1.0 + np.vectorize(erf)(np.asarray(x, dtype=np.float64) / sqrt(2.0)))


def boundary_cells(mu, sigma):
    """Four-cell decomposition of near-boundary occupancy, identical in form to
    the MyoLeg analysis.

        P11  actual mu, actual sigma   P(|tanh U| >= 0.9), U ~ N(mu, sigma^2)
        P10  actual mu, sigma -> 0     indicator |mu| >= u*
        P01  mu -> 0,  actual sigma    P(|N(0, sigma^2)| >= u*)
        P00  zero mu, zero sigma       0

    mu is (N, A); sigma is (A,) broadcast over states.
    """
    mu = np.asarray(mu, dtype=np.float64)
    sd = np.broadcast_to(np.asarray(sigma, dtype=np.float64), mu.shape)
    p11 = normal_cdf((-U_STAR - mu) / sd) + 1.0 - normal_cdf((U_STAR - mu) / sd)
    p10 = (np.abs(mu) >= U_STAR).astype(np.float64)
    p01 = 2.0 * normal_cdf(-U_STAR / sd)
    return (float(p11.mean() * 100), float(p10.mean() * 100),
            float(p01.mean() * 100), 0.0)


# ────────────────────────────────────────────────────────────────────────────
# Action transformation: replaces gym.wrappers.ClipAction
# ────────────────────────────────────────────────────────────────────────────

def make_latent_tanh_wrapper(gym):
    class LatentTanhAction(gym.ActionWrapper):
        """The policy acts in a genuinely unbounded latent u; the wrapper applies
        y = tanh(u) and the affine map onto the environment's action box.

        Replaces ClipAction. Using both would re-introduce hard clipping and
        confound the entropy-target intervention with the clipping mechanism.

        **There is no clip anywhere in this wrapper.** An earlier version clipped
        u to +-10 before the tanh "for safety". Numerically that is almost a
        no-op, but it is logically wrong for an experiment whose claim is that
        hard clipping is not required: a reviewer reading the code would find a
        latent clip in the supposedly unclipped condition, and if H(u) inflated
        sigma far enough the clip would create a latent-space atom. np.tanh is
        stable for any finite input, so the guard bought nothing.

        The declared latent action space is unbounded, which also documents the
        distinction: the latent space is infinite, the physical action box is
        finite and is enforced by tanh, not by clipping.
        """

        def __init__(self, env):
            super().__init__(env)
            low = np.asarray(env.action_space.low, dtype=np.float64)
            high = np.asarray(env.action_space.high, dtype=np.float64)
            assert np.all(np.isfinite(low)), 'physical action box must be finite'
            assert np.all(np.isfinite(high)), 'physical action box must be finite'
            assert np.all(high > low), 'degenerate physical action box'
            self._b = 0.5 * (high + low)      # centre
            self._s = 0.5 * (high - low)      # half-range
            self.action_space = gym.spaces.Box(
                low=-np.inf, high=np.inf,
                shape=env.action_space.shape, dtype=np.float32)

        def action(self, u):
            y = np.tanh(np.asarray(u, dtype=np.float64))
            return (self._b + self._s * y).astype(np.float32)

        @staticmethod
        def normalised(u):
            """y = tanh(u), the quantity saturation is measured on."""
            return np.tanh(np.asarray(u, dtype=np.float64))

    return LatentTanhAction


def _transform_obs(gym, env, fn):
    """gym.wrappers.TransformObservation takes (env, fn) in Gymnasium 0.29 and
    (env, fn, observation_space) in 1.0. Support both."""
    try:
        return gym.wrappers.TransformObservation(env, fn, env.observation_space)
    except TypeError:
        return gym.wrappers.TransformObservation(env, fn)


def _transform_reward(gym, env, fn):
    try:
        return gym.wrappers.TransformReward(env, fn)
    except TypeError:
        return gym.wrappers.TransformReward(env, fn, env.reward_range)


def make_env(env_id, idx, capture_video, run_name, gamma):
    import gymnasium as gym
    LatentTanhAction = make_latent_tanh_wrapper(gym)

    def thunk():
        if capture_video and idx == 0:
            env = gym.make(env_id, render_mode='rgb_array')
            env = gym.wrappers.RecordVideo(env, f'videos/{run_name}')
        else:
            env = gym.make(env_id)
        env = gym.wrappers.FlattenObservation(env)     # dm_control dict obs
        # RecordEpisodeStatistics is placed BEFORE the reward normaliser so the
        # logged episodic return is the RAW environment return, not a normalised
        # one. Upstream CleanRL places it first for the same reason.
        env = gym.wrappers.RecordEpisodeStatistics(env)
        # UPSTREAM CleanRL applies gym.wrappers.ClipAction here. It is
        # deliberately replaced, not supplemented.
        env = LatentTanhAction(env)
        env = gym.wrappers.NormalizeObservation(env)
        env = _transform_obs(gym, env, lambda o: np.clip(o, -10, 10))
        env = gym.wrappers.NormalizeReward(env, gamma=gamma)
        env = _transform_reward(gym, env, lambda r: np.clip(r, -10, 10))
        return env

    return thunk


# ────────────────────────────────────────────────────────────────────────────
# Agent — CleanRL's architecture, unchanged apart from the entropy method
# ────────────────────────────────────────────────────────────────────────────

def build_agent_class():
    import torch as th
    import torch.nn as nn
    from torch.distributions.normal import Normal

    def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
        th.nn.init.orthogonal_(layer.weight, std)
        th.nn.init.constant_(layer.bias, bias_const)
        return layer

    class Agent(nn.Module):
        def __init__(self, envs, entropy_mode='latent', entropy_samples=4):
            super().__init__()
            obs_dim = int(np.array(envs.single_observation_space.shape).prod())
            act_dim = int(np.prod(envs.single_action_space.shape))
            self.critic = nn.Sequential(
                layer_init(nn.Linear(obs_dim, 64)), nn.Tanh(),
                layer_init(nn.Linear(64, 64)), nn.Tanh(),
                layer_init(nn.Linear(64, 1), std=1.0))
            self.actor_mean = nn.Sequential(
                layer_init(nn.Linear(obs_dim, 64)), nn.Tanh(),
                layer_init(nn.Linear(64, 64)), nn.Tanh(),
                layer_init(nn.Linear(64, act_dim), std=0.01))
            # state-independent learnable log std, as in upstream CleanRL and
            # as in the SB3 MyoLeg policies
            self.actor_logstd = nn.Parameter(th.zeros(1, act_dim))
            self.entropy_mode = entropy_mode
            self.k = max(2, int(entropy_samples) // 2 * 2)   # even, antithetic

        def get_value(self, x):
            return self.critic(x)

        def _dist(self, x):
            mean = self.actor_mean(x)
            logstd = self.actor_logstd.expand_as(mean)
            return Normal(mean, th.exp(logstd)), mean, logstd

        def entropy_term(self, dist, mean, logstd):
            """Latent entropy, or executed-action entropy with the Jacobian.

            H(y) = H(u) + E_u[ sum_i log(1 - tanh^2 u_i) ]

            The affine map onto the physical action box adds sum_i log s_i,
            a constant independent of the policy parameters, so it is omitted.
            """
            h_u = dist.entropy().sum(1)
            if self.entropy_mode in ('latent', 'none'):
                return h_u
            if self.entropy_mode != 'executed':
                raise ValueError(self.entropy_mode)
            sd = th.exp(logstd)
            eps = th.randn((self.k // 2,) + mean.shape, device=mean.device,
                           dtype=mean.dtype)
            eps = th.cat([eps, -eps], dim=0)                 # antithetic
            u = mean.unsqueeze(0) + sd.unsqueeze(0) * eps    # reparameterised
            jac = log_one_minus_tanh_sq(u).mean(dim=0).sum(1)
            return h_u + jac

        def get_action_and_value(self, x, action=None, return_mean=False):
            dist, mean, logstd = self._dist(x)
            if action is None:
                action = dist.sample()          # latent u, stored in the buffer
            out = (action,
                   dist.log_prob(action).sum(1),    # latent log-prob: ratio is exact
                   self.entropy_term(dist, mean, logstd),
                   self.critic(x))
            # optional 5th element, so existing three-return call sites in the
            # evaluation and gradient-diagnostic scripts keep working unchanged
            return out + (mean,) if return_mean else out

        @staticmethod
        def mean_penalty(mean, mode, lam):
            """(lambda/2) * batch-mean over states of the SUM over dimensions.

            The dimension reduction is a SUM, not a mean. Using a mean would
            silently divide the calibrated lambda by the action dimension, 38
            here, which is exactly the kind of hidden scale error this baseline
            must not have.
            """
            if mode == 'none' or lam == 0.0:
                return mean.sum() * 0.0
            if mode == 'tanh2':
                per = th.tanh(mean).pow(2)
            elif mode == 'l2':
                per = mean.pow(2)
            else:
                raise ValueError(mode)
            return 0.5 * lam * per.sum(dim=-1).mean()

    return Agent


# ────────────────────────────────────────────────────────────────────────────
@dataclass
class Args:
    env_id: str = 'dm_control/dog-stand-v0'
    entropy_mode: str = 'latent'         # latent | none | executed
    ent_coef: float = 1e-3               # ALWAYS pass explicitly
    entropy_samples: int = 4
    mean_penalty: str = 'none'          # none | tanh2 | l2
    penalty_lambda: float = -1.0        # -1 selects the calibrated default
    seed: int = 0
    total_timesteps: int = 1_001_472    # 489 x 2048, an exact number of buffers
    learning_rate: float = 3e-4
    num_envs: int = 1
    num_steps: int = 2048
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    num_minibatches: int = 32
    update_epochs: int = 10
    norm_adv: bool = True
    clip_coef: float = 0.2
    clip_vloss: bool = True
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float = None
    torch_deterministic: bool = True
    cuda: bool = True
    capture_video: bool = False
    overwrite: bool = False
    diag_every: int = 50_000
    diag_states: int = 2048
    save_every: int = 250_000
    out_dir: str = 'dog_runs'


def check():
    import torch as th
    print('\n' + '=' * 70)
    print('  Math checks — no training')
    print('=' * 70)
    print(f'\n  u* = atanh(0.9) = {U_STAR:.16f}   tanh(u*) = {np.tanh(U_STAR):.6f}')
    print('  MyoLeg uses a in [0,1] with a<=0.05 or a>=0.95. Normalising y = 2a-1:')
    for a in (0.0, 0.05, 0.5, 0.95, 1.0):
        y = 2 * a - 1
        print(f'    a={a:.2f} -> y={y:+.2f}   |y|>=0.9: {abs(y) >= 0.9 - 1e-12}')
    print('  -> the same threshold applies to y = tanh(u) here. No metric is redefined.')

    print('\n  Stable vs direct log(1 - tanh^2 u), float32:')
    u = th.tensor([-8., -6., -3., 0., 3., 6., 8.], dtype=th.float32)
    direct = th.log(1 - th.tanh(u) ** 2)
    stable = log_one_minus_tanh_sq(u)
    for a, b, c in zip(u.tolist(), direct.tolist(), stable.tolist()):
        flag = '   <- direct fails' if (not np.isfinite(b)) or abs(b - c) > 1e-3 else ''
        print(f'    u={a:+5.1f}   direct {b:+12.6f}   stable {c:+12.6f}{flag}')

    print('\n  dH/dlog sigma per dimension at mu = 0:')
    rng = np.random.RandomState(0)
    e = rng.normal(0, 1, 400000)
    sp = lambda x: np.logaddexp(0, x)
    lf = lambda x: np.log(4.0) - 2 * x - 2 * sp(-2 * x)

    def dHy(mu, ls, h=1e-4):
        f = lambda l: l + 0.5 * np.log(2 * np.pi * np.e) + lf(mu + np.exp(l) * e).mean()
        return (f(ls + h) - f(ls - h)) / (2 * h)

    print(f'    {"log sigma":>10}{"sigma":>8}{"dH(u)":>9}{"dH(y)":>10}')
    for ls in (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0):
        print(f'    {ls:>10.2f}{np.exp(ls):>8.2f}{1.0:>9.2f}{dHy(0.0, ls):>10.3f}')
    lo, hi = -4.0, 2.0
    for _ in range(60):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if dHy(0.0, m) > 0 else (lo, m)
    print(f'    interior optimum at mu=0: log sigma* = {(lo + hi) / 2:+.3f}')
    print(f'    under H(u) the derivative is 1.00 everywhere -> no fixed point')

    print('\n  dH(y)/dmu = -2 E[tanh u], inward for either sign of mu:')
    for mu in (-0.7, 0.0, +0.7):
        g = -2 * np.tanh(mu + 0.6 * e).mean()
        print(f'    mu={mu:+.2f}   dH/dmu={g:+.4f}   loss grad={-1e-3 * g:+.3e}'
              f'   <g,mu>={-1e-3 * g * mu:+.3e}'
              f'   {"inward" if -1e-3 * g * mu > 0 else ("outward" if -1e-3 * g * mu < 0 else "neutral")}')

    print('\n  Jacobian cancellation in the PPO ratio:')
    uu = np.linspace(-4, 4, 9)
    lp = lambda m, s: -0.5 * ((uu - m) / s) ** 2 - np.log(s) - 0.5 * np.log(2 * np.pi)
    j = lf(uu)
    r_u = np.exp(lp(0.35, 1.1) - lp(0.3, 1.0))
    r_y = np.exp((lp(0.35, 1.1) - j) - (lp(0.3, 1.0) - j))
    print(f'    max |ratio_p(u) - ratio_pi(y)| = {np.abs(r_u - r_y).max():.2e}')
    print(f'    -> the ratio may be taken from the Gaussian over u. Exact, no atanh.')

    print('\n  Four-cell decomposition sanity (analytic vs Monte Carlo):')
    for mu_s, sd in ((0.0, 1.0), (1.6, 0.5), (0.3, 2.5)):
        mu = np.full((4000, 38), mu_s)
        p11, p10, p01, _ = boundary_cells(mu, np.full(38, sd))
        mc = (np.abs(np.tanh(mu + sd * rng.normal(size=mu.shape))) >= SAT_Y).mean() * 100
        print(f'    mu={mu_s:+.1f} sd={sd:.1f}   P11 {p11:6.2f}% (MC {mc:6.2f}%)'
              f'   P10 {p10:6.2f}%   P01 {p01:6.2f}%')
    print('\n  OK.\n')


def _find_wrapper(env, cls_name):
    """Walk the wrapper chain looking for a named wrapper."""
    e = env
    while e is not None:
        if type(e).__name__ == cls_name:
            return e
        e = getattr(e, 'env', None)
    return None


def normalizer_state(envs):
    """Running statistics of NormalizeObservation and NormalizeReward.

    These MUST be saved. The policy was trained against normalised
    observations; loading only the network weights and rebuilding a fresh
    NormalizeObservation restarts its running mean and variance from zero, so
    the actor sees a different input distribution than it was trained on. That
    is exactly the kind of evaluation confound this project has already had to
    diagnose once in the MyoLeg study.
    """
    out = {}
    for i, e in enumerate(getattr(envs, 'envs', [envs])):
        w = _find_wrapper(e, 'NormalizeObservation')
        if w is not None and hasattr(w, 'obs_rms'):
            out[f'obs_rms_{i}'] = {'mean': np.asarray(w.obs_rms.mean).tolist(),
                                   'var': np.asarray(w.obs_rms.var).tolist(),
                                   'count': float(w.obs_rms.count)}
        r = _find_wrapper(e, 'NormalizeReward')
        if r is not None and hasattr(r, 'return_rms'):
            out[f'return_rms_{i}'] = {'mean': float(np.asarray(r.return_rms.mean)),
                                      'var': float(np.asarray(r.return_rms.var)),
                                      'count': float(r.return_rms.count)}
    return out


class _FrozenRMS:
    """A RunningMeanStd whose update() does nothing.

    Freezing by setting `update_running_mean = False` is version-dependent:
    that attribute exists in some Gymnasium releases and not others, and
    setting a name the wrapper does not read fails silently. Replacing the
    statistics object itself works on every version, because the wrapper always
    calls `obs_rms.update(...)` and reads `obs_rms.mean` / `obs_rms.var`.
    """

    def __init__(self, mean, var, count):
        self.mean = np.asarray(mean, dtype=np.float64)
        self.var = np.asarray(var, dtype=np.float64)
        self.count = float(count)

    def update(self, x):          # deliberately a no-op
        return

    def update_from_moments(self, *a, **k):
        return


def restore_normalizer_state(envs, state, freeze=True):
    """Restore saved running statistics, and optionally stop updating them.

    For evaluation and for gradient diagnostics, freeze=True: the statistics
    must be exactly those the policy was trained against and must not drift.
    Verify afterwards that the count really did not move — requesting a freeze
    is not the same as obtaining one.
    """
    for i, e in enumerate(getattr(envs, 'envs', [envs])):
        w = _find_wrapper(e, 'NormalizeObservation')
        k = f'obs_rms_{i}'
        if w is not None and k in state:
            if freeze:
                # swap the object, not a flag: version-independent
                w.obs_rms = _FrozenRMS(state[k]['mean'], state[k]['var'],
                                       state[k]['count'])
                # set the flags too, harmless where they exist
                try:
                    w.update_running_mean = False
                except Exception:
                    pass
            else:
                w.obs_rms.mean = np.asarray(state[k]['mean'])
                w.obs_rms.var = np.asarray(state[k]['var'])
                w.obs_rms.count = state[k]['count']
        r = _find_wrapper(e, 'NormalizeReward')
        k = f'return_rms_{i}'
        if r is not None and k in state:
            # the reward normaliser is intentionally NOT frozen: each buffer
            # restarts from the saved statistics and updates within the buffer
            # under training semantics, which is what "one more rollout at this
            # checkpoint" would actually look like
            r.return_rms.mean = np.asarray(state[k]['mean'])
            r.return_rms.var = np.asarray(state[k]['var'])
            r.return_rms.count = state[k]['count']


def save_checkpoint(path, agent, optimizer, envs, global_step, args, th):
    """An **evaluation-complete** checkpoint: weights, optimizer, observation and
    reward normaliser statistics, and the Python/NumPy/Torch-CPU RNG states.

    This is sufficient to reload the policy and evaluate it against exactly the
    observation normalisation it was trained under, which is the property that
    matters here. It is **not** a bitwise-resumable state: the CUDA RNG and the
    simulator's internal state are not captured. The final runs are never
    resumed, by design, so that is acceptable — but do not describe these as
    fully resumable checkpoints.
    """
    th.save({
        'protocol': PROTOCOL,
        'agent': agent.state_dict(),
        'optimizer': optimizer.state_dict(),
        'normalizer': normalizer_state(envs),
        'global_step': int(global_step),
        'args': vars(args),
        'rng': {'python': random.getstate(),
                'numpy': np.random.get_state(),
                'torch': th.get_rng_state()},
    }, path)


def diagnostics(agent, obs_batch, th, latent_actions=None):
    """Policy geometry on a batch of recently visited states.

    **These are training-time diagnostics, not canonical evaluation metrics.**
    `obs_batch` comes from the rollout buffer collected BEFORE the update, while
    mu and sigma are read from the policy AFTER its ten epochs of updates. They
    therefore describe the current policy evaluated on recent on-policy states,
    not the final policy on states it would itself visit. A canonical evaluation
    must collect fresh on-policy rollouts from the saved checkpoint with the
    saved observation normaliser restored and frozen.

    For the same reason `sat_realized` and `P11` on one line are NOT two
    measurements of the same policy: `sat_realized` comes from actions sampled
    by the pre-update rollout policy, `P11` from the post-update parameters.
    Treat their agreement as a sanity check, never as an analytic-versus-
    realised verification of a single policy.

        sat_realized  from the latent actions actually taken in the rollout
        P11           analytic expectation under the current mu and sigma
        sat_mc        a fresh Monte-Carlo draw, a sanity check only
    """
    with th.no_grad():
        mean = agent.actor_mean(obs_batch)
        logstd = agent.actor_logstd.expand_as(mean)
    mu = mean.cpu().numpy().astype(np.float64)
    ls = agent.actor_logstd.detach().cpu().numpy().ravel().astype(np.float64)
    sd = np.exp(ls)
    p11, p10, p01, _ = boundary_cells(mu, sd)
    y_mc = np.tanh(mu + sd * np.random.RandomState(0).normal(size=mu.shape))
    sat_realized = None
    if latent_actions is not None:
        ua = np.asarray(latent_actions, dtype=np.float64)
        sat_realized = float((np.abs(np.tanh(ua)) >= SAT_Y).mean() * 100)
    return {
        'sat_realized': sat_realized,
        'log_std_mean': float(ls.mean()), 'log_std_median': float(np.median(ls)),
        'log_std_min': float(ls.min()), 'log_std_max': float(ls.max()),
        'log_std_q10': float(np.percentile(ls, 10)),
        'log_std_q90': float(np.percentile(ls, 90)),
        'dims_logstd_gt0': int((ls > 0).sum()), 'n_dims': int(ls.size),
        'abs_mu_mean': float(np.abs(mu).mean()),
        'frac_mu_outside_ustar': float((np.abs(mu) >= U_STAR).mean() * 100),
        'P11': p11, 'P10': p10, 'P01': p01,
        'interaction': p11 - p10 - p01,
        'sat_mc': float((np.abs(y_mc) >= SAT_Y).mean() * 100),
        'log_std_per_dim': ls.tolist(),
    }


def _log_diagnostics(agent, b_obs, b_actions, batch_size, args, th,
                     global_step, iteration, ep_returns, start_time, log_path):
    import numpy as _np
    sel = _np.random.choice(batch_size, min(args.diag_states, batch_size), replace=False)
    d = diagnostics(agent, b_obs[sel], th,
                    latent_actions=b_actions.detach().cpu().numpy())
    d.update({'global_step': int(global_step), 'iteration': int(iteration),
              'return_mean': float(_np.mean(ep_returns[-20:])) if ep_returns else None,
              'return_n': len(ep_returns),
              'sps': int(global_step / max(time.time() - start_time, 1e-9))})
    with open(log_path, 'a') as f:
        f.write(json.dumps({k: v for k, v in d.items() if k != 'log_std_per_dim'}) + '\n')

    def _f(v, w, p=2, dash='--'):
        return f'{dash:>{w}}' if v is None else f'{v:>{w}.{p}f}'

    print(f"  [{global_step / max(args.total_timesteps, 1) * 100:5.1f}%] "
          f"{global_step:>10,} | R={_f(d['return_mean'], 7, 0)} "
          f"(n={d['return_n']:>3}) | "
          f"log_std={d['log_std_mean']:+.3f} med={d['log_std_median']:+.3f} "
          f"[{d['log_std_min']:+.2f},{d['log_std_max']:+.2f}] "
          f">0:{d['dims_logstd_gt0']:>2}/{d['n_dims']} | "
          f"|mu|={d['abs_mu_mean']:.3f} out={d['frac_mu_outside_ustar']:5.1f}% | "
          f"P11={d['P11']:5.2f} P10={d['P10']:5.2f} P01={d['P01']:5.2f} "
          f"satR={_f(d['sat_realized'], 5)} | "
          f"{d['sps']} sps", flush=True)
    return d


def train(args):
    import torch as th
    import torch.nn as nn
    import torch.optim as optim
    import gymnasium as gym

    batch_size = int(args.num_envs * args.num_steps)
    minibatch_size = int(batch_size // args.num_minibatches)
    num_iterations = args.total_timesteps // batch_size
    actual_steps = num_iterations * batch_size

    # The run name carries the ACTUAL horizon. Without it a 1M pilot and a 3M
    # final run for the same condition and seed share every output path: the
    # diagnostics file is opened in append mode and would interleave two runs,
    # and _final.pt plus any same-numbered periodic checkpoint would be
    # silently overwritten. That would destroy the audit trail separating the
    # preregistered go/no-go pilot from the fresh final runs.
    pen_tag = ('' if args.mean_penalty == 'none'
               else f'_{args.mean_penalty}L{args.penalty_lambda:g}')
    run_name = (f'dog_{args.entropy_mode}_c{args.ent_coef:g}{pen_tag}'
                f'_s{args.seed}_{actual_steps}')
    os.makedirs(args.out_dir, exist_ok=True)
    log_path = os.path.join(args.out_dir, f'{run_name}_diag.jsonl')
    if os.path.exists(log_path) and not args.overwrite:
        raise SystemExit(
            f'\n  {log_path} already exists.\n'
            f'  Diagnostics are appended, so continuing would interleave two runs.\n'
            f'  Use --out-dir <new dir> for a separate stage, or --overwrite true\n'
            f'  if you really mean to discard the existing run.')
    if args.overwrite and os.path.exists(log_path):
        os.remove(log_path)

    random.seed(args.seed)
    np.random.seed(args.seed)
    th.manual_seed(args.seed)
    th.backends.cudnn.deterministic = args.torch_deterministic
    device = th.device('cuda' if th.cuda.is_available() and args.cuda else 'cpu')

    envs = gym.vector.SyncVectorEnv(
        [make_env(args.env_id, i, args.capture_video, run_name, args.gamma)
         for i in range(args.num_envs)])
    assert isinstance(envs.single_action_space, gym.spaces.Box)

    Agent = build_agent_class()
    agent = Agent(envs, entropy_mode=args.entropy_mode,
                  entropy_samples=args.entropy_samples).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)

    print('=' * 74)
    print(f'  {PROTOCOL}   {run_name}')
    print('=' * 74)
    print(f'  env            {args.env_id}')
    print(f'  action dim     {int(np.prod(envs.single_action_space.shape))}  (latent u)')
    print(f'  obs dim        {int(np.array(envs.single_observation_space.shape).prod())}')
    print(f'  entropy mode   {args.entropy_mode}   ent_coef {args.ent_coef}'
          + (f'   K={agent.k} antithetic' if args.entropy_mode == 'executed' else ''))
    actual = num_iterations * batch_size
    print(f'  seed           {args.seed}')
    print(f'  steps          requested {args.total_timesteps:,}  ->  actual '
          f'{actual:,} = {num_iterations} x {batch_size}'
          + ('' if actual == args.total_timesteps else '   (TRUNCATED)'))
    if args.anneal_lr:
        print(f'  lr             {args.learning_rate} annealed to 0 over THIS horizon')
        print(f'                 a run is therefore NOT resumable into a longer one:')
        print(f'                 the schedule endpoint is set by --total-timesteps')
    print(f'  batch          {batch_size}   minibatch {minibatch_size}'
          f'   epochs {args.update_epochs}   iterations {num_iterations}')
    if args.mean_penalty != 'none':
        gt = (args.penalty_lambda * 0.9 * (1.0 - 0.9 ** 2)
              if args.mean_penalty == 'tanh2' else args.penalty_lambda * U_STAR_REF)
        print(f'  mean penalty   {args.mean_penalty}   lambda {args.penalty_lambda:.10f}')
        print(f'                 L = 0.5 * lambda * mean_s[ sum_i '
              + ('tanh^2(mu_i) ]' if args.mean_penalty == 'tanh2' else 'mu_i^2 ]'))
        print(f'                 reference u*                        {U_STAR_REF:.10f}')
        print(f'                 H(a) mean-grad magnitude at u*      {_HA_REF_GRAD:.6e}')
        print(f'                 {args.mean_penalty} gradient at u*  {gt:>18.6e}')
        if abs(gt - _HA_REF_GRAD) > 1e-9:
            raise SystemExit(f'  penalty is not calibrated at u*: {gt:.6e} vs '
                             f'{_HA_REF_GRAD:.6e}')
        print(f'                 calibration OK')
    print(f'  action map     a = b + s * tanh(u)   NO ClipAction')
    print(f'  saturation     |tanh(u)| >= {SAT_Y}  <=>  |u| >= {U_STAR:.6f}')
    print(f'  diagnostics    every {args.diag_every:,} steps -> {log_path}')
    print(f'  run name       {run_name}')
    print(f'  output dir     {args.out_dir}')
    print('=' * 74, flush=True)

    with open(os.path.join(args.out_dir, f'{run_name}_meta.json'), 'w') as f:
        json.dump({'protocol': PROTOCOL, 'run_name': run_name,
                   'requested_timesteps': args.total_timesteps,
                   'actual_timesteps': actual_steps,
                   'num_iterations': num_iterations,
                   'batch_size': batch_size, 'minibatch_size': minibatch_size,
                   'optimizer_steps': num_iterations * args.num_minibatches * args.update_epochs,
                   'diag_cadence_actual': (args.diag_every // batch_size
                                           + (0 if args.diag_every % batch_size == 0 else 1)) * batch_size,
                   'u_star': U_STAR, 'sat_y': SAT_Y,
                   'mean_penalty': args.mean_penalty,
                   'penalty_lambda': args.penalty_lambda,
                   'penalty_calibration': {
                       'reference_u_star': U_STAR_REF,
                       'ha_mean_grad_at_u_star': _HA_REF_GRAD,
                       'rule': 'penalty gradient matched to the zero-dispersion '
                               'H(a) entropy-loss mean gradient at u* = atanh(0.9)',
                       'reduction': 'batch mean over states, SUM over action dims',
                       'form': '0.5 * lambda * sum_i g(mu_i)'},
                   'args': vars(args)}, f, indent=2)

    obs = th.zeros((args.num_steps, args.num_envs) + envs.single_observation_space.shape).to(device)
    actions = th.zeros((args.num_steps, args.num_envs) + envs.single_action_space.shape).to(device)
    logprobs = th.zeros((args.num_steps, args.num_envs)).to(device)
    rewards = th.zeros((args.num_steps, args.num_envs)).to(device)
    dones = th.zeros((args.num_steps, args.num_envs)).to(device)
    values = th.zeros((args.num_steps, args.num_envs)).to(device)

    global_step = 0
    start_time = time.time()
    next_obs, _ = envs.reset(seed=args.seed)
    next_obs = th.Tensor(next_obs).to(device)
    next_done = th.zeros(args.num_envs).to(device)
    ep_returns, last_diag, last_save = [], 0, 0

    for iteration in range(1, num_iterations + 1):
        if args.anneal_lr:
            frac = 1.0 - (iteration - 1.0) / num_iterations
            optimizer.param_groups[0]['lr'] = frac * args.learning_rate

        for step in range(args.num_steps):
            global_step += args.num_envs
            obs[step] = next_obs
            dones[step] = next_done
            with th.no_grad():
                action, logprob, _, value = agent.get_action_and_value(next_obs)
                values[step] = value.flatten()
            actions[step] = action
            logprobs[step] = logprob

            next_obs_np, reward, terminations, truncations, infos = envs.step(
                action.cpu().numpy())
            next_done_np = np.logical_or(terminations, truncations)
            rewards[step] = th.tensor(reward).to(device).view(-1)
            next_obs = th.Tensor(next_obs_np).to(device)
            next_done = th.Tensor(next_done_np).to(device)

            # RecordEpisodeStatistics reports finished episodes differently
            # across Gymnasium versions:
            #   >= 1.0  infos['episode']['r'] with an infos['_episode'] mask
            #   0.29    infos['final_info'], a list of per-env dicts or None
            # Handle both, so the return column is never silently empty.
            if 'episode' in infos:
                ep = infos['episode']
                mask = infos.get('_episode')
                r = np.atleast_1d(np.asarray(ep['r'], dtype=np.float64))
                idx = np.where(mask)[0] if mask is not None else range(r.size)
                for k in idx:
                    ep_returns.append(float(r[k]))
            elif 'final_info' in infos:
                for fi in infos['final_info']:
                    if fi and 'episode' in fi:
                        ep_returns.append(float(np.asarray(fi['episode']['r']).ravel()[0]))

        with th.no_grad():
            next_value = agent.get_value(next_obs).reshape(1, -1)
            advantages = th.zeros_like(rewards).to(device)
            lastgaelam = 0
            for t in reversed(range(args.num_steps)):
                if t == args.num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - dones[t + 1]
                    nextvalues = values[t + 1]
                delta = rewards[t] + args.gamma * nextvalues * nextnonterminal - values[t]
                advantages[t] = lastgaelam = (
                    delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam)
            returns = advantages + values

        b_obs = obs.reshape((-1,) + envs.single_observation_space.shape)
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape((-1,) + envs.single_action_space.shape)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values.reshape(-1)

        b_inds = np.arange(batch_size)
        clipfracs = []
        for epoch in range(args.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, batch_size, minibatch_size):
                mb_inds = b_inds[start:start + minibatch_size]
                _, newlogprob, entropy, newvalue, mb_mean = agent.get_action_and_value(
                    b_obs[mb_inds], b_actions[mb_inds], return_mean=True)
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                with th.no_grad():
                    clipfracs += [((ratio - 1.0).abs() > args.clip_coef).float().mean().item()]

                mb_advantages = b_advantages[mb_inds]
                if args.norm_adv:
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (
                        mb_advantages.std() + 1e-8)

                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * th.clamp(ratio, 1 - args.clip_coef,
                                                     1 + args.clip_coef)
                pg_loss = th.max(pg_loss1, pg_loss2).mean()

                newvalue = newvalue.view(-1)
                if args.clip_vloss:
                    v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                    v_clipped = b_values[mb_inds] + th.clamp(
                        newvalue - b_values[mb_inds], -args.clip_coef, args.clip_coef)
                    v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                    v_loss = 0.5 * th.max(v_loss_unclipped, v_loss_clipped).mean()
                else:
                    v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

                entropy_loss = entropy.mean()
                pen_loss = agent.mean_penalty(mb_mean, args.mean_penalty,
                                              args.penalty_lambda)
                loss = (pg_loss - args.ent_coef * entropy_loss
                        + v_loss * args.vf_coef + pen_loss)

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()

            if args.target_kl is not None:
                with th.no_grad():
                    approx_kl = ((ratio - 1) - logratio).mean()
                if approx_kl > args.target_kl:
                    break

        if global_step - last_diag >= args.diag_every:
            _log_diagnostics(agent, b_obs, b_actions, batch_size, args, th,
                             global_step, iteration, ep_returns, start_time, log_path)
            last_diag = global_step

        if global_step - last_save >= args.save_every:
            save_checkpoint(os.path.join(args.out_dir, f'{run_name}_{global_step}.pt'),
                            agent, optimizer, envs, global_step, args, th)
            last_save = global_step

    # A final diagnostic at the exact terminal step. Without this the last
    # logged row sits at the previous --diag-every multiple: the 1M pilot's last
    # row was at 972,800, not 1,001,472, so the reported values did not
    # correspond to the checkpoint being saved.
    if global_step != last_diag:
        print('  final diagnostic at the terminal step:')
        _log_diagnostics(agent, b_obs, b_actions, batch_size, args, th,
                         global_step, num_iterations, ep_returns, start_time, log_path)

    save_checkpoint(os.path.join(args.out_dir, f'{run_name}_final.pt'),
                    agent, optimizer, envs, global_step, args, th)
    envs.close()
    print(f'\n  done. diagnostics: {log_path}')


def main():
    p = argparse.ArgumentParser()
    d = Args()
    for f, v in vars(d).items():
        if isinstance(v, bool):
            p.add_argument(f'--{f.replace("_", "-")}', type=lambda x: x.lower() == 'true',
                           default=v)
        elif v is None:
            p.add_argument(f'--{f.replace("_", "-")}', type=float, default=None)
        else:
            p.add_argument(f'--{f.replace("_", "-")}', type=type(v), default=v)
    p.add_argument('--check', action='store_true')
    a = p.parse_args()
    if a.check:
        check()
        return
    args = Args(**{k: v for k, v in vars(a).items() if k != 'check'})
    if args.entropy_mode not in ('latent', 'none', 'executed'):
        raise SystemExit('--entropy-mode must be latent, none or executed')
    if args.entropy_mode == 'none' and args.ent_coef != 0:
        raise SystemExit('--entropy-mode none requires --ent-coef 0')
    if args.mean_penalty not in ('none', 'tanh2', 'l2'):
        raise SystemExit('--mean-penalty must be none, tanh2 or l2')
    if args.mean_penalty != 'none':
        # The baseline asks whether a direct mean penalty alone reproduces the
        # H(a) geometry, so it must not be combined with an entropy bonus.
        if args.entropy_mode != 'none' or args.ent_coef != 0:
            raise SystemExit('a mean-penalty baseline must run with '
                             '--entropy-mode none --ent-coef 0')
        if args.penalty_lambda < 0:
            args.penalty_lambda = (LAMBDA_TANH2 if args.mean_penalty == 'tanh2'
                                   else LAMBDA_L2)
    elif args.penalty_lambda > 0:
        raise SystemExit('--penalty-lambda given without --mean-penalty')
    if args.entropy_mode != 'none' and args.ent_coef == 0:
        raise SystemExit(f'--entropy-mode {args.entropy_mode} with --ent-coef 0 is the '
                         'no-entropy condition; pass --entropy-mode none instead')
    train(args)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""
step2_train_muscle_tanh_Ha.py
=============================
The decisive comparison: same tanh action map, same Gaussian policy, same PPO
ratio, same environment, same hyperparameters. The ONLY change is which
distribution's entropy is regularised.

    step2_train_muscle_tanh_env.py :  entropy = H(u)   (latent Gaussian)
    this script                    :  entropy = H(a)   (executed action)

Why this is the experiment that settles the mechanism
-----------------------------------------------------
Everything measured so far says the latent-entropy term is the only force on
log sigma with a stable direction:

  * dH(u)/dlog sigma_i = 1 exactly, so the entropy gradient is -ent_coef =
    -1e-3 on every dimension, every minibatch, every checkpoint. Measured to
    4 decimal places at 1M / 20M / 65M / 145M.
  * The PPO surrogate has no resolved mean direction: across 30 independent
    rollout buffers at 145M its mean was +1.67e-4 with 95% CI
    [-2.82e-4, +6.15e-4], i.e. between -28% and +61% of the entropy gradient,
    while its buffer-level sd (1.20e-3) exceeds the entropy gradient itself.
  * Hard clipping is not required: replacing clip with a smooth tanh while
    keeping H(u) left the late-stage drift rate within ~5% of the clipped run.

What has NOT been done is to change the entropy target while holding the action
map fixed. That is this script.

For an invertible a = f(u),

    H(a) = H(u) + E_u[ log |f'(u)| ],    f(u) = (tanh u + 1)/2,
    f'(u) = (1 - tanh^2 u)/2.

H(u) grows without bound in log sigma. H(a) does not: as sigma grows, u spends
more time in the tanh tails where log|f'| -> -infinity, so H(a) has an interior
optimum and therefore a restoring force.

Pre-specified predictions (computed before running, mu = 0 per dimension)
--------------------------------------------------------------------------
    log sigma      dH(u)/dlog sigma      dH(a)/dlog sigma
      -1.00              1.000                 +0.759
      -0.62              1.000                 +0.534      <- Appendix H landed here
      -0.13              1.000                  0.000      <- interior optimum
       0.00              1.000                 -0.209
      +0.79              1.000                 -2.256      <- where Filter/H(u) sits

So at the operating point the H(u) runs reach, the H(a) entropy gradient is not
merely smaller: it has REVERSED and is 2.3x larger in magnitude than the H(u)
gradient. Concretely:

  P1  log sigma must stop rising. If it still drifts at ~0.0056 nat/M steps the
      entropy-target explanation fails and the drift must come from somewhere
      we have not measured.
  P2  Starting from log_std_init = 0 (sigma = 1, dH(a)/dlog sigma = -0.21),
      log sigma should FALL early, not rise.
  P3  The settling point moves right as |mu| grows (log sigma* = -0.13 at mu=0,
      +0.06 at |mu|=1, +0.38 at |mu|=2), so do not expect exactly -0.62; the
      falsifiable claim is "bounded interior optimum", not a specific value.
  P4  Near-boundary saturation should stay well below the ~64% the H(u) tanh run
      reaches at 112M, but it need not approach zero, since mu can still drift.

Implementation notes
--------------------
* The PPO ratio is computed from the Gaussian log-density of the PRE-SQUASH u.
  This is exact, not an approximation: pi(a) = p(u)/|f'(u)| and f' does not
  depend on theta, so the Jacobian cancels in pi_new(a)/pi_old(a). No atanh
  anywhere, which is what destroyed the original tanh implementation.
* Only entropy() is overridden. It adds a reparameterised Monte-Carlo estimate
  of E[log|f'(u)|] with antithetic pairs, differentiable in both mu and sigma.
* log|f'(u)| uses  log 2 - 2u - 2*softplus(-2u), which is exact and stable in
  the tails, unlike log(1 - tanh(u)**2).
* The environment is imported from step2_train_muscle_tanh_env so the two
  conditions cannot silently diverge.

Usage
-----
    python step2_train_muscle_tanh_Ha.py --check           # verify the math, no training
    python step2_train_muscle_tanh_Ha.py --seed 0 --smoke  # 2 envs, 20k steps
    python step2_train_muscle_tanh_Ha.py --seed 0 --steps 30000000   # pilot
    python step2_train_muscle_tanh_Ha.py --seed 0                    # full 145M

A 30M pilot is enough for P1/P2: the H(u) runs show a clear slope by 20M.
"""

import os
import argparse
import warnings

import numpy as np
import torch as th
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings('ignore')

LOG2 = float(np.log(2.0))
SAT_EPS = 0.05


def log_abs_fprime(u):
    """log|f'(u)| for f(u) = (tanh u + 1)/2, stable for large |u|.
    Equals log(0.5 * (1 - tanh(u)^2)) but does not underflow in the tails."""
    return LOG2 - 2.0 * u - 2.0 * F.softplus(-2.0 * u)


# ═══════════════════════════════════════════════════════════════════
# Distribution: Gaussian over u, entropy of the EXECUTED action a
# ═══════════════════════════════════════════════════════════════════

def _make_dist_class():
    from stable_baselines3.common.distributions import (
        DiagGaussianDistribution, sum_independent_dims)

    class ExecutedEntropyDiagGaussian(DiagGaussianDistribution):
        """Identical to SB3's DiagGaussianDistribution except that entropy()
        returns H(a) = H(u) + E[log|f'(u)|] instead of H(u).

        log_prob, sampling, mode and the PPO ratio are untouched, so the only
        difference from the H(u) condition is the entropy regulariser."""

        def __init__(self, action_dim, k=4):
            super().__init__(action_dim)
            self.k = max(2, int(k) // 2 * 2)      # even, for antithetic pairs

        def entropy(self):
            h_u = sum_independent_dims(self.distribution.entropy())
            mu = self.distribution.mean
            sd = self.distribution.stddev
            eps = th.randn((self.k // 2,) + mu.shape, device=mu.device, dtype=mu.dtype)
            eps = th.cat([eps, -eps], dim=0)               # antithetic
            u = mu.unsqueeze(0) + sd.unsqueeze(0) * eps    # reparameterised
            jac = sum_independent_dims(log_abs_fprime(u).mean(dim=0))
            return h_u + jac

        def latent_entropy(self):
            return sum_independent_dims(self.distribution.entropy())

    return ExecutedEntropyDiagGaussian


def _make_policy_class(k):
    from stable_baselines3.common.policies import ActorCriticPolicy
    from stable_baselines3.common.preprocessing import get_action_dim
    dist_cls = _make_dist_class()

    class ExecEntropyPolicy(ActorCriticPolicy):
        def __init__(self, *args, **kwargs):
            kk = kwargs.pop('entropy_samples', k)
            super().__init__(*args, **kwargs)
            # swap the distribution AFTER _build; action_net and log_std are
            # already registered and are not owned by the distribution object
            self.action_dist = dist_cls(get_action_dim(self.action_space), k=kk)

    return ExecEntropyPolicy


# ═══════════════════════════════════════════════════════════════════
def check(args):
    print('\n' + '=' * 68)
    print('  H(a) tanh: math check')
    print('=' * 68)

    u = th.tensor([-8., -3., -1., 0., 1., 3., 8.])
    direct = th.log(0.5 * (1 - th.tanh(u) ** 2))
    stable = log_abs_fprime(u)
    print('  log|f\'(u)| stable vs direct:')
    for a, b, c in zip(u.tolist(), direct.tolist(), stable.tolist()):
        flag = '  <- direct underflows' if not np.isfinite(b) else ''
        print(f'    u={a:+6.1f}   direct {b:+12.6f}   stable {c:+12.6f}{flag}')

    print('\n  dH/dlog sigma per dimension (mu = 0):')
    rng = np.random.RandomState(0)
    e = rng.normal(0, 1, 400000)
    sp = lambda x: np.logaddexp(0, x)
    lf = lambda x: LOG2 - 2 * x - 2 * sp(-2 * x)

    def dHa(mu, ls, h=1e-4):
        f = lambda l: l + 0.5 * np.log(2 * np.pi * np.e) + lf(mu + np.exp(l) * e).mean()
        return (f(ls + h) - f(ls - h)) / (2 * h)

    print(f'    {"log sigma":>10}{"sigma":>8}{"dH(u)":>9}{"dH(a)":>10}')
    for ls in [-2.0, -1.0, -0.62, -0.13, 0.0, 0.5, 0.79]:
        print(f'    {ls:>10.2f}{np.exp(ls):>8.2f}{1.0:>9.2f}{dHa(0.0, ls):>10.3f}')

    lo, hi = -4.0, 2.0
    for _ in range(60):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if dHa(0.0, m) > 0 else (lo, m)
    print(f'\n    interior optimum at mu=0: log sigma* = {(lo + hi) / 2:+.3f}')
    print(f'    under H(u) the derivative is 1.00 at every sigma -> no fixed point')

    print('\n  Jacobian cancellation in the PPO ratio:')
    mu0, s0, mu1, s1 = 0.3, 1.0, 0.35, 1.1
    uu = th.linspace(-4, 4, 9)
    lp = lambda m, s: -0.5 * ((uu - m) / s) ** 2 - np.log(s) - 0.5 * np.log(2 * np.pi)
    r_u = th.exp(lp(mu1, s1) - lp(mu0, s0))
    j = log_abs_fprime(uu)
    r_a = th.exp((lp(mu1, s1) - j) - (lp(mu0, s0) - j))
    print(f'    max |ratio_from_p(u) - ratio_from_pi(a)| = {float((r_u - r_a).abs().max()):.2e}')
    print(f'    -> the ratio can be taken from the Gaussian over u. Exact, no atanh.')

    print('\n  MC entropy estimator: does K=4 bias or destabilise g_ent?')
    print('    A reviewer can otherwise argue that any H(a) effect comes from the')
    print('    extra gradient noise of the Monte-Carlo estimator rather than from')
    print('    the entropy geometry. H(u) is analytic and has none.')
    th_mod = th
    for ls_val in (0.0, -0.13, 0.5):
        mu = th_mod.zeros(1, 80)
        log_std = th_mod.full((80,), float(ls_val), requires_grad=True)
        print(f'    log_std = {ls_val:+.2f}')
        print(f'      {"K":>4}{"mean g_ent":>14}{"sd over 200 draws":>20}')
        for K in (1, 2, 4, 8, 16, 32):
            vals = []
            for _ in range(200):
                sd = log_std.exp()
                eps = th_mod.randn((max(1, K // 2),) + mu.shape)
                if K > 1:
                    eps = th_mod.cat([eps, -eps], dim=0)
                u = mu.unsqueeze(0) + sd.unsqueeze(0) * eps
                h = (log_std + 0.5 * float(np.log(2 * np.pi * np.e))).sum()
                h = h + log_abs_fprime(u).mean(dim=0).sum()
                g = th_mod.autograd.grad(1e-3 * (-h), log_std)[0]
                vals.append(float(g.mean()))
            v = np.asarray(vals)
            print(f'      {K:>4}{v.mean():>+14.3e}{v.std():>20.3e}')
    print('    K=4 should already sit on the analytic value with noise well below')
    print('    the 1e-3 entropy scale; if not, raise --entropy_samples.\n')

    if not args.skip_env:
        from step2_train_muscle_tanh_env import MyoLegMuscleEnvTanh
        print('\n  Building env (shared with the H(u) condition)...')
        env = MyoLegMuscleEnvTanh(c3d_path=args.c3d)
        print(f'    action_space {env.action_space}')
        env.close()
    print('\n  OK.\n')


# ═══════════════════════════════════════════════════════════════════
def train(args):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import SubprocVecEnv
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.callbacks import BaseCallback
    from step2_train_muscle_tanh_env import MyoLegMuscleEnvTanh

    policy_cls = _make_policy_class(args.entropy_samples)

    print('\n' + '=' * 68)
    print(f'  Muscle PPO, tanh action map, ENTROPY = H(a)  --  SEED {args.seed}')
    print('=' * 68)
    print(f'  C3D:    {args.c3d}')
    print(f'  Steps:  {args.steps:,}')
    print(f'  Envs:   {args.n_envs}   Device: {args.device}')
    print(f'  Save:   {args.save_dir}')
    print(f'  KEY:    a = (tanh(u)+1)/2 in env.step()  (same env as the H(u) run)')
    print(f'          ratio from the Gaussian over u   (exact, Jacobian cancels)')
    print(f'          entropy = H(u) + E[log|f\'(u)|]   ({args.entropy_samples} antithetic MC samples)')
    print('=' * 68)

    os.makedirs(args.save_dir, exist_ok=True)

    def make_env(rank):
        def _init():
            e = MyoLegMuscleEnvTanh(c3d_path=args.c3d)
            e = Monitor(e, info_keywords=('sat_frac', 'mean_abs_u'))
            e.reset(seed=args.seed * 10000 + rank)
            return e
        return _init

    print(f'\n[1/3] Creating {args.n_envs} environments...')
    vec_env = SubprocVecEnv([make_env(i) for i in range(args.n_envs)])

    print(f'\n[2/3] Initializing PPO...')
    if args.resume:
        model = PPO.load(args.resume, env=vec_env, device=args.device,
                         tensorboard_log=os.path.join(args.save_dir, 'tensorboard'))
    else:
        model = PPO(
            policy_cls, vec_env, seed=args.seed,
            policy_kwargs=dict(net_arch=dict(pi=[512, 512], vf=[512, 512]),
                               activation_fn=nn.ReLU,
                               log_std_init=args.log_std_init,
                               entropy_samples=args.entropy_samples),
            learning_rate=1e-4, n_steps=2048, batch_size=128, n_epochs=10,
            gamma=0.99, gae_lambda=0.99, clip_range=0.2, ent_coef=args.ent_coef,
            max_grad_norm=0.5, device=args.device,
            tensorboard_log=os.path.join(args.save_dir, 'tensorboard'), verbose=0)

    print(f'  Action dim: {vec_env.action_space.shape[0]} (PRE-SQUASH u)')
    print(f'  Parameters: {sum(p.numel() for p in model.policy.parameters()):,}')
    print(f'  Distribution: {type(model.policy.action_dist).__name__}')

    save_dir, tag = args.save_dir, f'seed{args.seed}'

    class Cb(BaseCallback):
        def __init__(cb):
            super().__init__()
            cb.best = -np.inf
            cb.R, cb.L, cb.sat, cb.au = [], [], [], []
            cb.g_ent = float('nan')
            cb.h_u = cb.h_a = float('nan')
            cb.last_log = cb.last_save = 0

        def _on_rollout_end(cb):
            # measured entropy gradient on log_std: under H(u) this is exactly
            # -ent_coef; under H(a) it should shrink and then change sign
            try:
                data = next(cb.model.rollout_buffer.get(cb.model.batch_size))
                dist = cb.model.policy.get_distribution(data.observations)
                ent = dist.entropy()
                term = cb.model.ent_coef * (-th.mean(ent))
                g = th.autograd.grad(term, cb.model.policy.log_std,
                                     retain_graph=False, allow_unused=True)[0]
                cb.g_ent = float(g.mean()) if g is not None else float('nan')
                with th.no_grad():
                    cb.h_a = float(ent.mean())
                    cb.h_u = float(dist.latent_entropy().mean())
            except Exception:
                pass
            return True

        def _on_step(cb):
            for info in cb.locals.get('infos', []):
                if 'sat_frac' in info:
                    cb.sat.append(info['sat_frac']); cb.au.append(info['mean_abs_u'])
                if 'episode' in info:
                    cb.R.append(info['episode']['r']); cb.L.append(info['episode']['l'])
            cb.sat, cb.au = cb.sat[-5000:], cb.au[-5000:]

            if cb.num_timesteps - cb.last_log >= 10000 and cb.R:
                ls = cb.model.policy.log_std.data.cpu().numpy()
                q10, q50, q90 = np.percentile(ls, [10, 50, 90])
                top10 = float(np.sort(ls)[-10:].mean())
                pct = cb.num_timesteps / cb.locals.get('total_timesteps', 1) * 100
                print(f"  [{pct:5.1f}%] {cb.num_timesteps:>12,} | "
                      f"R={np.mean(cb.R[-50:]):6.0f} L={np.mean(cb.L[-50:]):.0f} | "
                      f"log_std={ls.mean():+.3f} med={q50:+.3f} "
                      f"q10/90={q10:+.2f}/{q90:+.2f} top10={top10:+.2f} "
                      f"[{ls.min():+.2f},{ls.max():+.2f}] | "
                      f"sat={np.mean(cb.sat) * 100 if cb.sat else float('nan'):4.1f}% "
                      f"|u|={np.mean(cb.au) if cb.au else float('nan'):.2f} | "
                      f"g_ent={cb.g_ent:+.2e} H(u)={cb.h_u:+.1f} H(a)={cb.h_a:+.1f}",
                      flush=True)
                if not np.all(np.isfinite(ls)):
                    print('  !! log_std non-finite -- aborting.')
                    return False
                cb.last_log = cb.num_timesteps
                m = np.mean(cb.R[-50:])
                if m > cb.best and len(cb.R) >= 10:
                    cb.best = m
                    cb.model.save(os.path.join(save_dir, f'muscle_tanhHa_{tag}_best'))
            if cb.num_timesteps - cb.last_save >= 500_000:
                cb.model.save(os.path.join(save_dir, f'muscle_tanhHa_{tag}_{cb.num_timesteps}_steps'))
                cb.last_save = cb.num_timesteps
            return True

    print(f'\n[3/3] Training...')
    print(f'  g_ent is the measured entropy gradient on log_std.')
    print(f'  Under H(u) it is pinned at -1.00e-03. Here it should shrink toward 0')
    print(f'  and turn POSITIVE once log_std passes the interior optimum.\n')

    remaining = args.steps
    if args.resume:
        already = model.num_timesteps
        remaining = max(args.steps - already, 0)
        print(f'  Resumed at {already:,} -> {remaining:,} more to reach {args.steps:,}\n')
        if remaining == 0:
            vec_env.close(); return

    model.learn(total_timesteps=remaining, callback=Cb(), progress_bar=False,
                reset_num_timesteps=(args.resume is None))
    model.save(os.path.join(save_dir, f'muscle_tanhHa_{tag}_final'))
    print(f'\n  Done. {save_dir}/muscle_tanhHa_{tag}_final.zip')
    print(f'  NOTE: eval scripts must import this module for PPO.load to')
    print(f'        reconstruct the policy, and must apply')
    print(f'        MyoLegMuscleEnvTanh.squash(u) before computing saturation.')
    vec_env.close()


def main():
    p = argparse.ArgumentParser()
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
    p.add_argument('--log_std_init', type=float, default=0.0)
    p.add_argument('--entropy_samples', type=int, default=4)
    p.add_argument('--check', action='store_true')
    p.add_argument('--skip_env', action='store_true')
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args()

    if a.c3d is None:
        for f in ['02_01.c3d', 'data/02_01.c3d']:
            if os.path.exists(f):
                a.c3d = f
                break
    if a.check:
        check(a); return
    if a.smoke:
        a.steps, a.n_envs = 20_000, 2
        a.save_dir = a.save_dir or '_smoke_tanhHa'
    if a.save_dir is None:
        a.save_dir = f'checkpoints_muscle_tanhHa_seed{a.seed}'
    train(a)


if __name__ == '__main__':
    main()

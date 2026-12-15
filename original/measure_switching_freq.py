"""
Measure switching frequency and PSD of policy action trajectories to
substantiate (or refute) the term "bang-bang" used throughout the paper.

WHY:
Saturation rate ~88% only tells us actions are NEAR bounds. It does
NOT tell us whether they OSCILLATE rapidly between bounds (true bang-bang)
or sit at ONE bound (saturation, not bang-bang).
This script measures three orthogonal metrics in the time domain:
  1. Switching rate (Hz)       — crossings of mid-line per second
  2. High-freq PSD fraction     — power above 50 Hz / total power
  3. Median dwell time (ms)     — median time spent in one saturation bin

Expected outcomes:
  | Config            | Switch rate | HF PSD frac | Median dwell |
  |-------------------|-------------|-------------|--------------|
  | True bang-bang    | ≈ 50-100 Hz | > 30%       | < 10 ms      |
  | Sat-only (stuck)  | < 10 Hz     | < 10%       | > 50 ms      |
  | Precise control   | < 5 Hz      | < 5%        | N/A (no sat) |

USAGE (run from .\\):
    python measure_switching_freq.py --config override --seed 0
    python measure_switching_freq.py --config filter   --seed 0
    python measure_switching_freq.py --config symtau   --seed 0
    python measure_switching_freq.py --config motor    --seed 0
    python measure_switching_freq.py --config beta     --seed 0

Repeat across seeds {0,1,2} for n=3 stats. Each run takes ~30 sec.
Output JSON in switching_freq_<config>_seed<N>.json.
"""

import argparse, json, os, sys, inspect
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
from stable_baselines3 import PPO


# ============================================================
# Env constructors per config (mirroring training scripts)
# ============================================================
def make_env(config, c3d_path):
    sys.path.insert(0, r'.')

    if config == 'override':
        from step2_train_muscle_ppo import MyoLegMuscleEnv
        env = MyoLegMuscleEnv(c3d_path=c3d_path)
        print("  Env: MyoLegMuscleEnv (override, data.act direct write)")

    elif config == 'symtau':
        from run_full_battery_symtau import MyoLegMuscleEnvSymTauEval
        env = MyoLegMuscleEnvSymTauEval(c3d_path=c3d_path, tau_value=0.025)
        print("  Env: MyoLegMuscleEnvSymTauEval @ τ=0.025s")

    elif config == 'filter':
        # Filter (asymmetric biological τ): same wrapper as symtau but
        # patch τ back to 10/40 ms
        from run_full_battery_symtau import MyoLegMuscleEnvSymTauEval
        env = MyoLegMuscleEnvSymTauEval(c3d_path=c3d_path, tau_value=1e-6)
        for i in range(env.n_muscles):
            env.model.actuator_dynprm[i, 0] = 0.010
            env.model.actuator_dynprm[i, 1] = 0.040
        print("  Env: MyoLegMuscleEnv (filter, asymmetric τ=10/40ms)")

    elif config == 'beta':
        from step2_train_muscle_beta import MyoLegMuscleEnvFilter
        env = MyoLegMuscleEnvFilter(c3d_path=c3d_path)
        print("  Env: MyoLegMuscleEnvFilter (Beta config, filter, asymmetric τ)")

    elif config == 'motor':
        # Motor uses MyoLegHybridEnv in motor mode
        from myoleg_hybrid_env import MyoLegHybridEnv
        env = MyoLegHybridEnv(c3d_path=c3d_path, mode='motor')
        print("  Env: MyoLegHybridEnv (motor mode, 14-D torques)")

    else:
        raise ValueError(f"Unknown config: {config}")

    return env


# ============================================================
# Resolve checkpoint paths per config / seed
# ============================================================
CKPT_PATHS = {
    ('override', 0): r'checkpoints_muscle_ppo\muscle_ppo_best.zip',
    ('override', 1): r'checkpoints_muscle_ppo_seed1\muscle_ppo_seed1_best.zip',
    ('override', 2): r'checkpoints_muscle_ppo_seed2\muscle_ppo_seed2_best.zip',
    ('filter', 0):   r'checkpoints_muscle_actdyn_seed1\muscle_actdyn_seed1_best.zip',  # NOTE: filter seed 0 path may differ — adjust
    ('filter', 1):   r'checkpoints_muscle_actdyn_seed1\muscle_actdyn_seed1_best.zip',
    ('filter', 2):   r'checkpoints_muscle_actdyn_seed2\muscle_actdyn_seed2_best.zip',
    ('symtau', 0):   r'checkpoints_muscle_symtau25_seed0\muscle_symtau25_seed0_best.zip',
    ('symtau', 1):   r'checkpoints_muscle_symtau25_seed1\muscle_symtau25_seed1_best.zip',
    ('symtau', 2):   r'checkpoints_muscle_symtau25_seed2\muscle_symtau25_seed2_best.zip',
    ('beta', 0):     r'checkpoints_muscle_beta_seed0\muscle_beta_seed0_best.zip',
    ('beta', 1):     r'checkpoints_muscle_beta_seed1\muscle_beta_seed1_best.zip',
    ('beta', 2):     r'checkpoints_muscle_beta_seed2\muscle_beta_seed2_best.zip',
    ('motor', 0):    r'checkpoints_ppo_extended\motor_best.zip',   # adjust if name differs
    ('motor', 1):    r'checkpoints_motor_seed1\motor_seed1_best.zip',
    ('motor', 2):    r'checkpoints_motor_seed2\motor_seed2_best.zip',
}


# ============================================================
# Rollout: collect (T, action_dim) trajectory
# ============================================================
def rollout_actions(model, env, n_steps=1500, n_episodes=3, seed=42,
                    stochastic=False):
    """
    Roll out n_episodes, each up to n_steps. Collect action trajectories.

    stochastic=False: actions = clip(mu), measures the LEARNED POLICY MEAN
                      trajectory (smooth, gait-locked). Corresponds to
                      R_det path.
    stochastic=True:  actions = clip(mu + sigma*epsilon), measures the
                      TRAINING-TIME action distribution. Corresponds to
                      R_stoch path. For Beta policy, samples directly.

    Returns: list of (T_i, action_dim) arrays.
    """
    np.random.seed(seed); torch.manual_seed(seed)
    trajectories = []
    for ep in range(n_episodes):
        obs, _ = env.reset()
        traj = []
        for _ in range(n_steps):
            with torch.no_grad():
                obs_t = torch.as_tensor(obs, dtype=torch.float32,
                                        device=model.device).unsqueeze(0)
                if stochastic:
                    # Sample from the policy distribution directly (works
                    # for both Gaussian and Beta).
                    action_t, _ = model.predict(obs, deterministic=False)
                    action = np.asarray(action_t).reshape(-1)
                else:
                    dist = model.policy.get_distribution(obs_t)
                    mu = dist.distribution.mean.cpu().numpy().squeeze(0)
                    action = np.clip(mu,
                                     env.action_space.low,
                                     env.action_space.high)
            traj.append(action.copy())
            obs, _, terminated, truncated, _ = env.step(
                action.astype(np.float32))
            if terminated or truncated:
                break
        trajectories.append(np.array(traj))
        print(f"    ep {ep}: T={len(traj)} steps")
    return trajectories


# ============================================================
# Metrics computed on a (T, action_dim) trajectory
# ============================================================
def compute_switching_metrics(traj, dt, action_range=(0.0, 1.0)):
    """
    traj: (T, D) array; dt: timestep in seconds (e.g. 1/250 = 0.004s).
    Returns per-dim metrics + summary.
    """
    T, D = traj.shape
    low, high = action_range
    mid = (low + high) / 2.0
    sat_low_thr  = low  + 0.05 * (high - low)
    sat_high_thr = high - 0.05 * (high - low)

    per_dim = {
        'switch_rate_Hz':       np.zeros(D),   # crossings of mid per second
        'sat_switch_rate_Hz':   np.zeros(D),   # transitions LOW-sat <-> HIGH-sat per sec
        'hf_psd_fraction':      np.zeros(D),   # power at f > 50Hz / total
        'median_dwell_ms':      np.zeros(D),   # median time spent on one side of mid
        'sat_fraction':         np.zeros(D),   # fraction of timesteps in saturation
        'peak_freq_Hz':         np.zeros(D),   # PSD peak frequency
    }

    fs = 1.0 / dt  # sampling freq (Hz)
    nyq = fs / 2

    for d in range(D):
        x = traj[:, d]
        # 1. Mid-line crossing rate (switching rate)
        signs = (x > mid).astype(int)
        crossings = np.sum(np.abs(np.diff(signs)))
        per_dim['switch_rate_Hz'][d] = crossings / (T * dt)

        # 2. Saturation transition rate (LOW-sat <-> HIGH-sat directly)
        sat_state = np.where(x < sat_low_thr, -1,
                     np.where(x > sat_high_thr, 1, 0))
        sat_transitions = 0
        last_sat = 0
        for s in sat_state:
            if s != 0 and s != last_sat and last_sat != 0:
                sat_transitions += 1
            if s != 0:
                last_sat = s
        per_dim['sat_switch_rate_Hz'][d] = sat_transitions / (T * dt)

        # 3. PSD
        if T >= 8:
            try:
                xc = x - x.mean()
                fft = np.fft.rfft(xc)
                psd = np.abs(fft)**2
                freqs = np.fft.rfftfreq(T, dt)
                total_power = psd.sum() + 1e-12
                hf_mask = freqs > 50.0
                per_dim['hf_psd_fraction'][d] = psd[hf_mask].sum() / total_power
                if len(psd) > 1:
                    per_dim['peak_freq_Hz'][d] = freqs[1 + np.argmax(psd[1:])]
            except Exception:
                pass

        # 4. Dwell time (median run length of consecutive same-side values)
        run_lengths = []
        cur_run = 1
        for i in range(1, T):
            if signs[i] == signs[i-1]:
                cur_run += 1
            else:
                run_lengths.append(cur_run)
                cur_run = 1
        run_lengths.append(cur_run)
        per_dim['median_dwell_ms'][d] = np.median(run_lengths) * dt * 1000

        # 5. Saturation fraction
        per_dim['sat_fraction'][d] = np.mean(
            (x < sat_low_thr) | (x > sat_high_thr))

    # Summary across dims
    summary = {}
    for k, v in per_dim.items():
        summary[k] = {
            'mean':   float(np.mean(v)),
            'std':    float(np.std(v)),
            'median': float(np.median(v)),
            'min':    float(np.min(v)),
            'max':    float(np.max(v)),
        }
    return per_dim, summary


# ============================================================
# Main
# ============================================================
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True,
                   choices=['override', 'filter', 'symtau', 'beta', 'motor'])
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--c3d', default='02_01.c3d')
    p.add_argument('--n_episodes', type=int, default=3)
    p.add_argument('--n_steps', type=int, default=1500)
    p.add_argument('--ckpt', default=None,
                   help='Override CKPT_PATHS default')
    p.add_argument('--no_plot', action='store_true')
    p.add_argument('--stochastic', action='store_true',
                   help='Sample stochastic actions (clip(mu+sigma*eps)). '
                        'Default is deterministic (clip(mu)). For the '
                        '"bang-bang" claim, stochastic is the relevant mode.')
    args = p.parse_args()

    ckpt = args.ckpt or CKPT_PATHS.get((args.config, args.seed))
    if not ckpt:
        print(f"ERROR: no default ckpt for ({args.config}, {args.seed})")
        sys.exit(1)
    if not os.path.exists(ckpt):
        print(f"ERROR: ckpt not found: {ckpt}")
        print(f"  Edit CKPT_PATHS in this script or pass --ckpt")
        sys.exit(1)

    label = f"{args.config}_seed{args.seed}" + ("_stoch" if args.stochastic else "_det")
    print(f"=== Switching freq / PSD analysis: {label} ===")
    print(f"  Ckpt: {ckpt}")
    print(f"  Mode: {'STOCHASTIC clip(mu+sigma*eps)' if args.stochastic else 'DETERMINISTIC clip(mu)'}")

    # Action range per config
    if args.config == 'motor':
        action_range = (-1.0, 1.0)
    else:
        action_range = (0.0, 1.0)
    print(f"  Action range: {action_range}")

    print("[1/3] Building env...")
    env = make_env(args.config, args.c3d)

    print("[2/3] Loading model + rollout...")
    model = PPO.load(ckpt, env=None, device='cuda')
    trajectories = rollout_actions(model, env,
                                    n_steps=args.n_steps,
                                    n_episodes=args.n_episodes,
                                    stochastic=args.stochastic)
    # Concatenate or analyze per-episode
    print("[3/3] Computing metrics...")
    # Control dt: simulation 1000Hz / frame_skip 4 = 250 Hz control
    dt = 1.0 / 250.0

    # Aggregate across episodes (concat)
    all_traj = np.concatenate(trajectories, axis=0)
    per_dim, summary = compute_switching_metrics(all_traj, dt,
                                                  action_range=action_range)

    print()
    print("="*68)
    print(f"  {'metric':<30s}  {'mean':>10s}  {'median':>10s}  {'max':>10s}")
    print("-"*68)
    for k in ['switch_rate_Hz', 'sat_switch_rate_Hz',
              'hf_psd_fraction', 'median_dwell_ms',
              'sat_fraction', 'peak_freq_Hz']:
        s = summary[k]
        print(f"  {k:<30s}  {s['mean']:>10.3f}  {s['median']:>10.3f}  {s['max']:>10.3f}")
    print("="*68)

    # Interpretation
    sw = summary['switch_rate_Hz']['mean']
    hf = summary['hf_psd_fraction']['mean']
    dw = summary['median_dwell_ms']['median']
    print()
    print("Interpretation:")
    if sw > 30 and hf > 0.25:
        print(f"  TRUE BANG-BANG: high-freq switching ({sw:.0f} Hz mean, "
              f"{hf*100:.0f}% HF energy, median dwell {dw:.1f}ms)")
    elif summary['sat_fraction']['mean'] > 0.5 and sw < 10:
        print(f"  SATURATION-DOMINATED (not bang-bang): high sat "
              f"({summary['sat_fraction']['mean']*100:.0f}%) but low "
              f"switching ({sw:.1f} Hz)")
    elif summary['sat_fraction']['mean'] < 0.2:
        print(f"  PRECISE CONTROL: low sat "
              f"({summary['sat_fraction']['mean']*100:.0f}%), low switching "
              f"({sw:.1f} Hz)")
    else:
        print(f"  MIXED / INTERMEDIATE: sat "
              f"{summary['sat_fraction']['mean']*100:.0f}%, switch {sw:.1f} Hz")
    print()

    # Save JSON
    out = {
        'label': label,
        'config': args.config,
        'seed': args.seed,
        'ckpt': ckpt,
        'n_episodes': args.n_episodes,
        'control_freq_Hz': 1.0 / dt,
        'action_range': list(action_range),
        'summary': summary,
        'per_dim': {k: v.tolist() for k, v in per_dim.items()},
    }
    out_path = f"switching_freq_{label}.json"
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"Saved: {out_path}")

    # Optional plot
    if not args.no_plot:
        action_dim = all_traj.shape[1]
        plot_dims = min(6, action_dim)  # plot 6 example dims
        fig, axes = plt.subplots(2, 3, figsize=(14, 6))
        for i, ax in enumerate(axes.flat):
            if i >= plot_dims:
                ax.axis('off'); continue
            d = i * (action_dim // plot_dims)
            x = all_traj[:200, d]  # first 200 timesteps = ~0.8s
            ax.plot(np.arange(len(x)) * dt * 1000, x, lw=0.8)
            ax.set_xlabel('Time (ms)')
            ax.set_ylabel(f'action dim {d}')
            ax.set_ylim(action_range[0] - 0.05, action_range[1] + 0.05)
            ax.axhline(action_range[0], color='gray', ls=':', alpha=0.5)
            ax.axhline(action_range[1], color='gray', ls=':', alpha=0.5)
            ax.set_title(f'dim {d}: switch {per_dim["switch_rate_Hz"][d]:.0f}Hz, '
                         f'HF {per_dim["hf_psd_fraction"][d]*100:.0f}%')
            ax.grid(True, alpha=0.3)
        plt.suptitle(f'{label}: action traces (first 200 steps = 800 ms)')
        plt.tight_layout()
        fig_path = f"switching_freq_{label}.png"
        plt.savefig(fig_path, dpi=120, bbox_inches='tight')
        print(f"Saved: {fig_path}")
        plt.close()


if __name__ == '__main__':
    main()

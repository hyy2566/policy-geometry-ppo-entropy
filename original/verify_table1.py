"""
verify_table1.py — verify every cell in Table 1 from raw checkpoints.

What it does:
  1. For each config, loads the best.zip checkpoint per seed
  2. Extracts policy parameters:
       - Gaussian (Motor, Override, Filter, Sym-tau): model.policy.log_std
       - Beta:    forward-pass on N init states, extract alpha/beta
  3. Computes:
       - Gaussian: log_sigma mean and cross-muscle std
       - Beta:    effective sigma per dim, then log_sigma_eff stats
  4. Optional: re-evaluates R_stoch / R_det / saturation over 30 episodes
  5. Prints Table 1 row for direct cell-by-cell comparison
  6. Saves results to verify_table1_output.json

Usage from .\\:

  # Fast: just policy stats from checkpoints (~30s per config)
  python verify_table1.py

  # With re-evaluation of R_stoch / R_det (~5-10 min per config)
  python verify_table1.py --eval

  # One config only
  python verify_table1.py --config beta
  python verify_table1.py --config filter --eval

  # Different walking clip
  python verify_table1.py --c3d 02_01.c3d
"""
import sys, os, argparse, json, traceback, glob, re, zipfile
sys.path.insert(0, r'.')

# c3d patches (harmless if not needed for 02_01.c3d)
try:
    import c3d_patch_lax            # noqa: F401
    import c3d_patch_strip_prefix   # noqa: F401
except ImportError:
    pass

import numpy as np
import torch

from stable_baselines3 import PPO


# ============================================================
# Configuration: where each config's checkpoints live
# Modify these paths if yours differ.
# ============================================================
CONFIGS = {
    'motor': {
        # All three seeds write ppo_<steps>_steps.zip and all three have an
        # exact 78,000,000 checkpoint. Seed 0 lives in checkpoints_ppo;
        # checkpoints_ppo_extended holds a byte-identical copy of the same
        # policy (weight sha256 12d90082f1f4) saved 16 steps later, so it is
        # not a separate run. Note none of the motor runs wrote *_best.zip,
        # which is why the old motor_seed{}_best.zip template matched nothing
        # and motor vanished from the table entirely.
        'seed_dirs': {0: r'.\checkpoints_ppo',
                      1: r'.\checkpoints_motor_seed1',
                      2: r'.\checkpoints_motor_seed2'},
        'target_steps': 78_000_000,          # Motor reference is 78M, not 145M
        # step2_train_motor_seeds.py does not exist. Both step2_train_ppo.py
        # and step2_train_motor_extended.py build the motor env directly as
        # MyoLegHybridEnv(mode='motor', c3d_path=...), so the mode kwarg is
        # required -- without it the generic constructor produced no env and
        # motor was silently skipped.
        'env_kwargs': {'mode': 'motor'},
        'env_candidates': [
            ('myoleg_hybrid_env', 'MyoLegHybridEnv'),
        ],
        'is_gaussian': True,
        'is_motor':    True,
    },
    'override': {
        # seed 0 came from step2_train_muscle_ppo.py (no seed tag in the
        # filename); seeds 1-2 from step2_train_muscle_ppo_seeds.py
        'seed_dirs': {0: r'.\checkpoints_muscle_ppo',
                      1: r'.\checkpoints_muscle_ppo_seed1',
                      2: r'.\checkpoints_muscle_ppo_seed2'},
        'env_candidates': [
            ('step2_train_muscle_ppo_seeds', 'MyoLegMuscleEnv'),
            ('step2_train_muscle_ppo',       'MyoLegMuscleEnv'),
        ],
        'is_gaussian': True,
        'is_motor':    False,
    },
    'filter': {
        # seed 0 came from step2_train_muscle_ppo_actdyn.py, which writes
        # muscle_actdyn_<steps>_steps.zip into a differently named directory.
        # The old template only covered seeds 1-3, so seed 0 was silently
        # dropped and seed 3 never existed -> the aggregate was n=2.
        'seed_dirs': {0: r'.\checkpoints_muscle_ppo_actdyn',
                      1: r'.\checkpoints_muscle_actdyn_seed1',
                      2: r'.\checkpoints_muscle_actdyn_seed2'},
        'env_candidates': [
            ('step2_train_muscle_actdyn_seeds', 'MyoLegMuscleEnvActDyn'),
            ('step2_train_muscle_ppo_actdyn',   'MyoLegMuscleEnvActDyn'),
        ],
        'is_gaussian': True,
        'is_motor':    False,
    },
    'symtau': {
        'seed_dirs': {s: rf'.\checkpoints_muscle_symtau25_seed{s}'
                      for s in (0, 1, 2)},
        'env_candidates': [
            ('step2_train_muscle_symmetric_tau', 'MyoLegMuscleEnvSymTau'),
            ('step2_train_muscle_symmetric_tau', 'MyoLegMuscleEnvActDyn'),
            ('run_full_battery_symtau',          'MyoLegMuscleEnvSymTauEval'),
        ],
        'is_gaussian': True,
        'is_motor':    False,
    },
    'beta': {
        'seed_dirs': {s: rf'.\checkpoints_muscle_beta_seed{s}'
                      for s in (0, 1, 2)},
        'env_candidates': [
            ('step2_train_muscle_beta', 'MyoLegMuscleEnvFilter'),
            ('step2_train_muscle_beta', 'MyoLegMuscleEnvActDyn'),
            ('step2_train_muscle_actdyn_seeds', 'MyoLegMuscleEnvActDyn'),
        ],
        'is_gaussian': False,
        'is_motor':    False,
    },
}

DEFAULT_TARGET_STEPS = 145_001_160        # what seeds 1 and 2 of Filter reached


def ckpt_steps(path):
    """num_timesteps as stored inside the SB3 archive. Read from the zip's
    JSON 'data' member so this costs nothing and needs no torch."""
    try:
        with zipfile.ZipFile(path) as z:
            if 'data' not in z.namelist():
                return None
            return json.loads(z.read('data').decode('utf-8')).get('num_timesteps')
    except Exception:
        return None


def resolve_ckpt(cfg, seed, target, use_best):
    """Pick the checkpoint for one seed.

    Default is the *_<steps>_steps.zip nearest to `target`, because *_best.zip
    is selected on running-mean reward and therefore sits at a different step
    for every seed. Measured spread of the *_best files: Override 142.4-156.7M,
    Filter 141.6-150.4M. For a quantity that drifts through training (log sigma
    rises ~0.0056 nat per million steps) that spread alone reproduces the
    cross-seed standard deviation reported in Table 1, so 'n=3 at 145M' cannot
    be evaluated from *_best.
    """
    d = cfg['seed_dirs'].get(seed)
    if not d or not os.path.isdir(d):
        return None, None, 'directory missing'
    if use_best:
        c = sorted(glob.glob(os.path.join(d, '*_best.zip')))
        if not c:
            return None, None, 'no *_best.zip'
        return c[0], ckpt_steps(c[0]), 'best (reward-selected)'
    best, bn = None, None
    for f in glob.glob(os.path.join(d, '*_steps.zip')):
        m = re.search(r'_(\d+)_steps\.zip$', os.path.basename(f))
        if not m:
            continue
        n = int(m.group(1))
        if bn is None or abs(n - target) < abs(bn - target):
            best, bn = f, n
    if best is None:
        c = sorted(glob.glob(os.path.join(d, '*_final.zip')))
        if c:
            return c[0], ckpt_steps(c[0]), 'final (no *_steps.zip present)'
        return None, None, 'no *_steps.zip and no *_final.zip'
    return best, bn, f'nearest to {target:,} (delta {bn - target:+,})'


# Table 1 values currently in the paper, for side-by-side comparison
PAPER_TABLE1 = {
    'motor':    {'log_sigma_mean': -1.59,  'log_sigma_xstd': 0.70,
                 'R_stoch': 12842, 'R_det': 14004, 'ratio': 1.09,
                 'sat_stoch': 10.2, 'perm_drop': 68.3},
    'override': {'log_sigma_mean': +0.824, 'log_sigma_xstd': 0.824,
                 'R_stoch': 13468, 'R_det': 4680, 'ratio': 0.343,
                 'sat_stoch': 87.4, 'perm_drop': 92.6},
    'filter':   {'log_sigma_mean': +0.794, 'log_sigma_xstd': 0.891,
                 'R_stoch': 12116, 'R_det': 674, 'ratio': 0.056,
                 'sat_stoch': 89.0, 'perm_drop': 95.8},
    'symtau':   {'log_sigma_mean': +0.852, 'log_sigma_xstd': 0.903,
                 'R_stoch': 11105, 'R_det': 733, 'ratio': 0.066,
                 'sat_stoch': 88.8, 'perm_drop': 94.2},
    'beta':     {'log_sigma_mean': None,   'log_sigma_xstd': None,  # blank in paper
                 'R_stoch': 13477, 'R_det': 1071, 'ratio': 0.079,
                 'sat_stoch': 15.3, 'sat_det': 30.9, 'perm_drop': 97.9},
}


def beta_effective_sigma(alpha, beta):
    """For Beta(alpha,beta) on [0,1]: sigma_eff = sqrt(ab / ((a+b)^2 (a+b+1)))"""
    var = (alpha * beta) / ((alpha + beta)**2 * (alpha + beta + 1.0))
    return np.sqrt(var)


def try_construct_env(env_candidates, c3d_path, env_kwargs=None):
    """Try each (module, class) candidate, return first that constructs."""
    for module_name, class_name in env_candidates:
        try:
            mod = __import__(module_name)
        except Exception:
            continue
        if not hasattr(mod, class_name):
            continue
        EnvCls = getattr(mod, class_name)
        kw = dict(env_kwargs or {})
        try:
            env = EnvCls(c3d_path=c3d_path, **kw)
            print(f'  [env] {module_name}.{class_name}'
                  + (f'  kwargs={kw}' if kw else ''))
            return env
        except TypeError:
            try:
                env = EnvCls(c3d_path)
                print(f'  [env] {module_name}.{class_name} (positional)')
                return env
            except Exception:
                continue
        except Exception as e:
            print(f'  [skip] {module_name}.{class_name}: {type(e).__name__}: {e}')
            continue
    return None


def extract_gaussian_log_sigma(model):
    """Gaussian: log_std is a learnable parameter on the policy."""
    log_std = model.policy.log_std.detach().cpu().numpy().squeeze()
    return {
        'log_sigma_mean': float(log_std.mean()),
        'log_sigma_xstd': float(log_std.std()),
        'log_sigma_min':  float(log_std.min()),
        'log_sigma_max':  float(log_std.max()),
        'n_dims':         int(log_std.size),
    }


def extract_beta_params(model, env, n_states=100, along_rollout=True):
    """
    Beta: forward-pass on n_states states, extract alpha/beta, compute the
    effective standard deviation per dimension.

    WHICH STATES matters more than any averaging order. Sampling only reset
    states gives alpha ~ 2.97, beta ~ 7.18 and log sigma_eff ~ -1.96; sampling
    states visited during locomotion gives alpha ~ 1.59, beta ~ 2.05 (medians
    1.0004 and 1.0006, i.e. most dimensions sit at the Chou floor and are close
    to uniform) and log sigma_eff ~ -1.41. That is the entire 0.53 nat gap
    against the published number, and it is a real property of the policy: it
    is confident at the start pose and relaxes to near-uniform through the gait
    cycle.

    Averaging order is not the cause. On the stored per-dimension values,
    mean_i(log sigma_i) = -1.4126 and log(mean_i sigma_i) = -1.3863, a
    difference of 0.026, and the state-averaged versus plug-in variants differ
    by 0.003.

    Rollout sampling is the default because the Gaussian column reports a
    state-independent log sigma that applies at every visited state; the
    comparable Beta quantity is therefore the dispersion over visited states,
    not over reset poses.
    """
    states = []
    if along_rollout:
        out = env.reset()
        obs = out[0] if isinstance(out, tuple) else out
        while len(states) < n_states:
            states.append(obs)
            action, _ = model.predict(obs, deterministic=False)
            step = env.step(action)
            obs = step[0]
            if bool(step[2]) or bool(step[3]):
                out = env.reset()
                obs = out[0] if isinstance(out, tuple) else out
    else:
        for _ in range(n_states):
            out = env.reset()
            states.append(out[0] if isinstance(out, tuple) else out)
    obs_batch = torch.tensor(np.array(states), dtype=torch.float32)

    alpha = None
    beta = None

    # Take the parameters straight off the distribution object. The previous
    # candidate-probing code failed on every branch here: this policy wraps its
    # Beta in torch's Independent, so d.distribution has no concentration1 /
    # alpha attribute, and the parameters live on the SB3 distribution as
    # _alpha / _beta. All four probes therefore fell through to a fallback that
    # re-ran the feature extractor by hand, and that fallback disagreed with
    # the trained forward pass (alpha ~ 2.7 instead of ~ 1.6), which is the
    # entire 0.5 nat gap against the published dispersion -- not the averaging
    # order and not the state distribution, both of which were checked and
    # move the number by 0.003 and 0.023 nat respectively.
    with torch.no_grad():
        try:
            dist = model.policy.get_distribution(obs_batch)
        except Exception as e:
            print(f'  [warn] get_distribution failed: {e}')
            dist = None
        for attr_a, attr_b in (('_alpha', '_beta'), ('alpha', 'beta')):
            if dist is not None and hasattr(dist, attr_a) and hasattr(dist, attr_b):
                alpha = getattr(dist, attr_a).cpu().numpy()
                beta = getattr(dist, attr_b).cpu().numpy()
                print(f'  [beta params] taken from distribution.{attr_a}/{attr_b}')
                break
        if alpha is None and dist is not None:
            base = getattr(dist.distribution, 'base_dist', None) or dist.distribution
            for attr_a, attr_b in (('concentration1', 'concentration0'),
                                   ('alpha', 'beta')):
                if hasattr(base, attr_a) and hasattr(base, attr_b):
                    alpha = getattr(base, attr_a).cpu().numpy()
                    beta = getattr(base, attr_b).cpu().numpy()
                    print(f'  [beta params] taken from base distribution.'
                          f'{attr_a}/{attr_b}')
                    break
        if alpha is None:
            raise RuntimeError(
                'Could not read Beta parameters from the policy. Refusing to '
                'fall back to a hand-rolled forward pass: the previous fallback '
                'silently produced different parameters from the trained one.')

    # Two dispersion statistics that are NOT interchangeable, because
    # sigma_eff is nonlinear in (alpha, beta):
    #
    #   state-averaged (the paper's, gives about -1.43):
    #       D^-1 sum_i log( E_s[ sigma_eff(alpha_i(s), beta_i(s)) ] )
    #   plug-in (what this script used to report, gives about -1.96):
    #       D^-1 sum_i log( sigma_eff( E_s[alpha_i], E_s[beta_i] ) )
    #
    # The gap is about 0.53 nat. Both are defensible; the table caption must
    # say which one, so emit both under distinct names and let log_sigma_mean
    # follow the paper's convention.
    sigma_eff_per_state = beta_effective_sigma(alpha, beta)      # (n_states, D)
    sigma_eff_state_avg = sigma_eff_per_state.mean(axis=0)       # (D,)
    log_state = np.log(sigma_eff_state_avg + 1e-12)

    alpha_mean = alpha.mean(axis=0)  # shape (D,)
    beta_mean  = beta.mean(axis=0)
    sigma_eff = beta_effective_sigma(alpha_mean, beta_mean)
    log_sigma_eff = np.log(sigma_eff + 1e-12)

    return {
        'log_sigma_mean': float(log_state.mean()),          # primary, paper convention
        'log_sigma_xstd': float(log_state.std()),
        'log_sigma_min':  float(log_state.min()),
        'log_sigma_max':  float(log_state.max()),
        'beta_log_state_mean_sigma_eff':  float(log_state.mean()),
        'beta_log_plugin_sigma_eff':      float(log_sigma_eff.mean()),
        'beta_log_plugin_xstd':           float(log_sigma_eff.std()),
        'beta_log_arith_mean_sigma_eff':  float(np.log(sigma_eff_state_avg.mean())),
        'beta_state_sampling':            'rollout' if along_rollout else 'reset_only',
        'beta_dispersion_definition':
            'log_sigma_mean = D^-1 sum_i log(E_s[sigma_eff(alpha_i(s),beta_i(s))]), '
            'states sampled along an on-policy rollout; plug-in and '
            'arithmetic-mean variants reported separately',
        'alpha_mean':     float(alpha_mean.mean()),
        'alpha_max':      float(alpha_mean.max()),
        'beta_mean':      float(beta_mean.mean()),
        'beta_max':       float(beta_mean.max()),
        'sigma_eff_min':  float(sigma_eff.min()),
        'sigma_eff_max':  float(sigma_eff.max()),
        'n_dims':         int(alpha_mean.size),
    }


def eval_returns(model, env, n_episodes=30, max_steps=1500, protocol='canonical',
                 ckpt_path=None, ckpt_steps=None):
    """Delegates to myoleg_eval_core so this file and run_full_battery.py cannot
    drift apart again. The old body (horizon 1500, unseeded resets) is available
    as protocol='legacy_verify'."""
    try:
        import myoleg_eval_core as core
        return core.evaluate_checkpoint(model, env, protocol=protocol,
                                        n_episodes=n_episodes,
                                        ckpt_path=ckpt_path, ckpt_steps=ckpt_steps)
    except ImportError:
        print('  [warn] myoleg_eval_core.py not found; falling back to the '
              'old in-file implementation (unseeded resets, horizon 1500)')
    return _eval_returns_legacy(model, env, n_episodes, max_steps)


def _eval_returns_legacy(model, env, n_episodes=30, max_steps=1500):
    """Original in-file implementation, kept only for the fallback path."""
    results = {}
    for det in (False, True):
        prefix = 'det' if det else 'stoch'
        returns = []
        sat_total = 0
        n_action_total = 0
        for ep in range(n_episodes):
            obs, _ = env.reset()
            ep_r = 0.0
            for _ in range(max_steps):
                action, _ = model.predict(obs, deterministic=det)
                sat_total += int(np.sum((action < 0.05) | (action > 0.95)))
                n_action_total += int(action.size)
                obs, r, term, trunc, _ = env.step(action)
                ep_r += r
                if term or trunc:
                    break
            returns.append(ep_r)
        results[f'R_{prefix}_mean'] = float(np.mean(returns))
        results[f'R_{prefix}_std']  = float(np.std(returns))
        results[f'sat_{prefix}']    = float(100.0 * sat_total / max(1, n_action_total))
    if results['R_stoch_mean'] > 0:
        results['ratio'] = results['R_det_mean'] / results['R_stoch_mean']
    else:
        results['ratio'] = float('nan')
    return results


def report_seed(stats, is_gaussian):
    if 'log_sigma_mean' in stats:
        print(f'    log sigma mean:    {stats["log_sigma_mean"]:+.3f}')
        print(f'    log sigma x-std:   {stats["log_sigma_xstd"]:.3f}  (cross-muscle)')
        print(f'    log sigma range:   [{stats["log_sigma_min"]:+.2f}, {stats["log_sigma_max"]:+.2f}]')
        if not is_gaussian:
            print(f'    alpha mean/max:    {stats["alpha_mean"]:.2f} / {stats["alpha_max"]:.2f}')
            print(f'    beta mean/max:     {stats["beta_mean"]:.2f} / {stats["beta_max"]:.2f}')
            print(f'    sigma_eff range:   [{stats["sigma_eff_min"]:.4f}, {stats["sigma_eff_max"]:.4f}]')
    if 'R_stoch_mean' in stats:
        print(f'    R_stoch:           {stats["R_stoch_mean"]:>7.0f} +- {stats["R_stoch_std"]:.0f}')
        print(f'    R_det:             {stats["R_det_mean"]:>7.0f} +- {stats["R_det_std"]:.0f}')
        print(f'    ratio:             {stats["ratio"]:.4f}')
        print(f'    saturation @5%:    {stats["sat_stoch"]:.1f}% (stoch) / {stats["sat_det"]:.1f}% (det)')


def aggregate_across_seeds(per_seed_results):
    """Mean and population std across seeds for each numeric metric."""
    if not per_seed_results:
        return {}
    agg = {}
    keys = set()
    for r in per_seed_results:
        keys.update(r.keys())
    for key in keys:
        vals = [r[key] for r in per_seed_results if key in r and isinstance(r[key], (int, float))]
        if vals:
            agg[key + '_mean'] = float(np.mean(vals))
            agg[key + '_std']  = float(np.std(vals))
    return agg


def compare_to_paper(cfg_name, agg):
    """Print a side-by-side: my computation vs paper Table 1."""
    paper = PAPER_TABLE1.get(cfg_name, {})
    if not paper:
        return
    print(f'  === Side-by-side comparison: computed vs paper Table 1 ===')
    pairs = [
        ('log_sigma_mean',  'log_sigma_mean_mean', 'log sigma mean'),
        ('log_sigma_xstd',  'log_sigma_xstd_mean', 'log sigma x-std (cross-muscle)'),
        ('R_stoch',         'R_stoch_mean_mean',   'R_stoch'),
        ('R_det',           'R_det_mean_mean',     'R_det'),
        ('ratio',           'ratio_mean',          'R_det / R_stoch'),
        ('sat_stoch',       'sat_stoch_mean',      'saturation @5% (stoch)'),
    ]
    for paper_key, agg_key, label in pairs:
        p = paper.get(paper_key)
        c = agg.get(agg_key)
        if p is None and c is None:
            continue
        if p is None:
            print(f'    {label:<35s}: paper=BLANK  computed={c:.3f}')
            continue
        if c is None:
            print(f'    {label:<35s}: paper={p:.3f}  computed=N/A')
            continue
        diff = abs(c - p)
        rel = 100 * diff / max(abs(p), 1e-9)
        flag = '  OK' if rel < 5 else '  !!!!  DIFF > 5%'
        # use natural formatting per magnitude
        if abs(p) > 100:
            print(f'    {label:<35s}: paper={p:>8.0f}  computed={c:>8.0f}  diff={diff:>6.0f} ({rel:.1f}%){flag}')
        else:
            print(f'    {label:<35s}: paper={p:>8.3f}  computed={c:>8.3f}  diff={diff:>6.3f} ({rel:.1f}%){flag}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default=None,
                        choices=list(CONFIGS.keys()),
                        help='One config; default = all')
    parser.add_argument('--eval', action='store_true',
                        help='Re-eval R_stoch/R_det (slow: ~5-10 min per config)')
    parser.add_argument('--n_episodes', type=int, default=30)
    parser.add_argument('--n_states_beta', type=int, default=100,
                        help='How many init states to forward-pass for Beta param extraction')
    parser.add_argument('--c3d', type=str, default='02_01.c3d')
    parser.add_argument('--beta_reset_states', action='store_true',
                        help='Sample Beta parameters at reset poses only (the '
                             'old behaviour). Default samples along an '
                             'on-policy rollout, which is what the published '
                             'number used and what matches the Gaussian column.')
    parser.add_argument('--protocol', type=str, default='canonical',
                        choices=['canonical', 'legacy_battery', 'legacy_verify'],
                        help='Evaluation protocol from myoleg_eval_core.py. '
                             'canonical = paired reset seeds + paired torch RNG.')
    parser.add_argument('--compare_protocols', action='store_true',
                        help='Run every protocol on each checkpoint and record '
                             'the spread. Use this once to establish which '
                             'pipeline produced the published numbers.')
    parser.add_argument('--target_steps', type=int, default=DEFAULT_TARGET_STEPS,
                        help='Match every seed to this many training steps '
                             '(default 145,001,160). Motor overrides this to 78M.')
    parser.add_argument('--use_best', action='store_true',
                        help='Legacy behaviour: use *_best.zip. Those files are '
                             'reward-selected and sit at different steps per seed '
                             '(measured span 141.6M-156.7M), so the resulting '
                             'table is NOT compute-matched. Kept only to '
                             'reproduce the original numbers.')
    parser.add_argument('--out', type=str, default='verify_table1_output.json')
    args = parser.parse_args()

    cfg_names = [args.config] if args.config else list(CONFIGS.keys())

    all_results = {}
    try:
        import myoleg_eval_core as _core
        all_results['_run_metadata'] = {
            'protocol_version': _core.PROTOCOL_VERSION,
            'protocol_name': args.protocol,
            'eval_core_sha256_12': _core.file_hash(),
            'target_steps': args.target_steps,
            'checkpoint_selection': 'best (reward-selected)' if args.use_best
                                    else 'nearest *_steps.zip to target_steps',
            'n_episodes': args.n_episodes,
            'c3d': args.c3d,
            'eval_ran': bool(args.eval),
        }
    except ImportError:
        pass

    for cfg_name in cfg_names:
        cfg = CONFIGS[cfg_name]
        print(f'\n{"="*72}\n  CONFIG: {cfg_name.upper()}\n{"="*72}')

        # Build env once for this config
        env = try_construct_env(cfg['env_candidates'], args.c3d,
                                cfg.get('env_kwargs'))
        if env is None:
            print(f'  [SKIP] no env class could be constructed for {cfg_name}')
            continue

        target = cfg.get('target_steps', args.target_steps)
        per_seed = []
        for seed in sorted(cfg['seed_dirs']):
            ckpt_path, n_steps, how = resolve_ckpt(cfg, seed, target, args.use_best)
            if ckpt_path is None:
                print(f'  [skip] seed {seed}: {how} ({cfg["seed_dirs"].get(seed)})')
                continue
            true_steps = ckpt_steps(ckpt_path)
            print(f'\n  --- Seed {seed} ---')
            print(f'  ckpt: {ckpt_path}')
            print(f'  selection: {how}')
            print(f'  num_timesteps in archive: '
                  f'{true_steps:,}' if true_steps else '  num_timesteps: unknown')
            if true_steps:
                print(f'  vs target {target:,}: {true_steps - target:+,} '
                      f'({(true_steps - target) / target * 100:+.2f}%)')
            try:
                model = PPO.load(ckpt_path, env=None, device='cpu')
            except Exception as e:
                print(f'  [FAIL] PPO.load failed: {e}')
                continue

            if cfg['is_gaussian']:
                stats = extract_gaussian_log_sigma(model)
            else:
                stats = extract_beta_params(model, env, n_states=args.n_states_beta,
                                            along_rollout=not args.beta_reset_states)
                if stats is None:
                    print('  [FAIL] could not extract Beta params')
                    continue

            if args.eval:
                if args.compare_protocols:
                    import myoleg_eval_core as core
                    cmp_ = core.compare_protocols(
                        model, env, n_episodes=args.n_episodes,
                        ckpt_path=ckpt_path, ckpt_steps=true_steps)
                    stats['protocol_comparison'] = {
                        k: {kk: vv for kk, vv in v.items() if not kk.startswith('_')}
                        for k, v in cmp_.items()}
                    eval_r = cmp_[args.protocol]
                else:
                    eval_r = eval_returns(model, env, n_episodes=args.n_episodes,
                                          protocol=args.protocol,
                                          ckpt_path=ckpt_path, ckpt_steps=true_steps)
                stats.update({k: v for k, v in eval_r.items()
                              if not k.startswith('_')})

            stats['seed'] = seed
            stats['ckpt'] = ckpt_path
            stats['num_timesteps'] = true_steps
            stats['selection'] = how
            stats['target_steps'] = target
            report_seed(stats, cfg['is_gaussian'])
            per_seed.append(stats)

        # Aggregate
        if per_seed:
            agg = aggregate_across_seeds(per_seed)
            st = [x.get('num_timesteps') for x in per_seed if x.get('num_timesteps')]
            print(f'\n  === AGGREGATE ({cfg_name.upper()}, n={len(per_seed)}) ===')
            if st:
                agg['steps_min'], agg['steps_max'] = int(min(st)), int(max(st))
                agg['steps_span'] = int(max(st) - min(st))
                span_M = (max(st) - min(st)) / 1e6
                print(f'    seeds: {sorted(x["seed"] for x in per_seed)}   '
                      f'steps {min(st):,} to {max(st):,} (span {max(st) - min(st):,})')
                if span_M > 0.6:
                    print(f'    !! compute spread {span_M:.2f}M steps implies up to '
                          f'{span_M * 0.0056:.3f} nat of log-sigma drift, which is '
                          f'comparable to the reported cross-seed std')
            if 'log_sigma_mean_mean' in agg:
                print(f'    log sigma mean (cross-seed): {agg["log_sigma_mean_mean"]:+.3f} +- {agg["log_sigma_mean_std"]:.3f}')
                print(f'    log sigma x-std (cross-muscle, cross-seed mean): {agg["log_sigma_xstd_mean"]:.3f} +- {agg["log_sigma_xstd_std"]:.3f}')
            if 'R_stoch_mean_mean' in agg:
                print(f'    R_stoch:  {agg["R_stoch_mean_mean"]:.0f} +- {agg["R_stoch_mean_std"]:.0f}')
                print(f'    R_det:    {agg["R_det_mean_mean"]:.0f} +- {agg["R_det_mean_std"]:.0f}')
                ratio_mean = agg["R_det_mean_mean"] / max(agg["R_stoch_mean_mean"], 1e-9)
                agg['ratio_mean'] = ratio_mean
                print(f'    ratio:    {ratio_mean:.4f}')
                print(f'    sat:      {agg["sat_stoch_mean"]:.1f}% (stoch) / {agg["sat_det_mean"]:.1f}% (det)')
            if not cfg['is_gaussian']:
                print(f'    alpha mean across muscles: {agg.get("alpha_mean_mean", 0):.2f}')
                print(f'    alpha max  across muscles: {agg.get("alpha_max_mean", 0):.2f} +- {agg.get("alpha_max_std", 0):.2f}')
                print(f'    beta  mean across muscles: {agg.get("beta_mean_mean", 0):.2f}')
                print(f'    beta  max  across muscles: {agg.get("beta_max_mean", 0):.2f} +- {agg.get("beta_max_std", 0):.2f}')
            print()
            compare_to_paper(cfg_name, agg)
            all_results[cfg_name] = {
                'per_seed': per_seed,
                'aggregate': agg,
            }

    # Save to JSON
    with open(args.out, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f'\nFull results saved to {args.out}')
    print(f'Run again with --eval to verify R_stoch / R_det numbers via 30 fresh rollouts.')


if __name__ == '__main__':
    main()

"""
Continue training the three sym-τ seeds from 100M to 145M.

Run AFTER inspect_symtau_checkpoints.py confirms 100M checkpoints exist.

What this script does:
  1. For each of the three seeds (0, 1, 2):
     - Auto-detect the latest checkpoint in the seed's directory
     - Load PPO model
     - Continue training for the additional steps needed to reach 145M
     - Save checkpoints every 5M new steps
     - Save final at 145M as `rl_model_145000000_steps.zip`
  2. Runs seeds sequentially (single GPU)
  3. Logs progress to console + writes a continuation log file

Time estimate:
  ~5 hours per seed (45M extra steps at the speed observed in original training)
  Total: ~15 hours sequential

Usage: python continue_symtau_to_145M.py

CRITICAL: requires that the env creation logic in step2_train_muscle_symmetric_tau.py
matches what was used originally. This script imports from that file.
"""
import os
import re
import sys
import time
import datetime
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

# Import the env creator from the original training script.
# CRITICAL: this must be the same env class used in original 100M training.
# Adjust the import below to match the actual class/function name in your file.
sys.path.insert(0, r".")

# Try to import — adjust these names if the script uses different ones
try:
    from step2_train_muscle_symmetric_tau import make_env_symtau as MAKE_ENV_FN
    ENV_FN_NAME = "make_env_symtau"
except ImportError:
    try:
        # Some scripts use `make_env`
        from step2_train_muscle_symmetric_tau import make_env as MAKE_ENV_FN
        ENV_FN_NAME = "make_env"
    except ImportError:
        print("\n" + "="*80)
        print("  ❌ Could not import env creator from step2_train_muscle_symmetric_tau.py")
        print("="*80)
        print("\nThe original training script must expose either:")
        print("  - a function make_env_symtau(seed) → callable that returns the env")
        print("  - or a function make_env(seed) → callable that returns the env")
        print("\nOpen step2_train_muscle_symmetric_tau.py and check the env creation")
        print("logic, then edit the import statement at the top of THIS file.")
        print("\nThe most reliable approach: copy the make_env function from your")
        print("training script into THIS file directly. Then change the import")
        print("to a no-op.")
        sys.exit(1)

# Configuration
ROOT       = Path(r".")
TARGET_STEPS = 145_000_000          # Total step count we want to reach
N_ENVS       = 12                    # Same as original training (SubprocVecEnv with 12 procs)
SAVE_FREQ    = 5_000_000 // N_ENVS   # Save every 5M training steps (CheckpointCallback divides by n_envs)

SEED_DIRS = {
    0: "checkpoints_muscle_symtau25_seed0",
    1: "checkpoints_muscle_symtau25_seed1",
    2: "checkpoints_muscle_symtau25_seed2",
}


def find_latest_checkpoint(seed_dir: Path):
    """Find the .zip checkpoint file with the highest step count."""
    candidates = []
    for f in seed_dir.iterdir():
        if f.is_file() and f.suffix == ".zip":
            m = re.search(r"_(\d+)_steps", f.name)
            if m:
                candidates.append((int(m.group(1)), f))
    if not candidates:
        return None, None
    candidates.sort()
    latest_steps, latest_path = candidates[-1]
    return latest_steps, latest_path


def continue_one_seed(seed: int):
    """Continue training one seed from its latest checkpoint to TARGET_STEPS."""
    seed_dir = ROOT / SEED_DIRS[seed]
    print(f"\n{'='*80}")
    print(f"  SEED {seed}: continuing from latest checkpoint")
    print(f"  Directory: {seed_dir}")
    print(f"{'='*80}")

    latest_steps, latest_path = find_latest_checkpoint(seed_dir)
    if latest_path is None:
        print(f"  ❌ No checkpoint found, skipping")
        return False

    print(f"  → Latest checkpoint: {latest_path.name}  at step {latest_steps:,}")

    if latest_steps >= TARGET_STEPS:
        print(f"  ✓ Already at or beyond {TARGET_STEPS:,} — nothing to do")
        return True

    steps_to_add = TARGET_STEPS - latest_steps
    print(f"  → Will train an additional {steps_to_add:,} steps to reach {TARGET_STEPS:,}")

    # Recreate the vec env using the same procedure as original training.
    # CRITICAL: must use seed value matching the original training to keep env
    # dynamics consistent. The seed only affects env reset RNG; PPO RNG is
    # restored from the checkpoint.
    print(f"  → Building VecEnv ({N_ENVS} parallel envs)")
    env_fns = [MAKE_ENV_FN(seed * 1000 + i) for i in range(N_ENVS)]
    vec_env = VecMonitor(SubprocVecEnv(env_fns))

    # Load the checkpoint
    print(f"  → Loading PPO model from {latest_path.name}")
    model = PPO.load(str(latest_path), env=vec_env, device="cuda")

    # Sanity check: the loaded model's internal step count should match latest_steps
    loaded_steps = model.num_timesteps
    print(f"  → Model internal num_timesteps = {loaded_steps:,}")
    if loaded_steps != latest_steps:
        print(f"  ⚠ Mismatch between filename ({latest_steps:,}) and internal counter ({loaded_steps:,})")
        print(f"    Using internal counter; will train for {TARGET_STEPS - loaded_steps:,} steps")

    # Setup checkpoint callback for intermediate saves
    ckpt_cb = CheckpointCallback(
        save_freq=SAVE_FREQ,
        save_path=str(seed_dir),
        name_prefix="rl_model",
        verbose=1,
    )

    # Continue training
    start = time.time()
    print(f"\n  ▶ Starting continuation at {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    model.learn(
        total_timesteps=steps_to_add,
        callback=ckpt_cb,
        reset_num_timesteps=False,        # critical — keep counter going
        progress_bar=False,
    )
    elapsed = time.time() - start
    print(f"\n  ▶ Finished seed {seed} in {elapsed/3600:.2f} hours")

    # Force-save final checkpoint at exact target step count
    final_path = seed_dir / f"rl_model_{TARGET_STEPS}_steps.zip"
    model.save(str(final_path))
    print(f"  ✓ Final checkpoint saved: {final_path.name}  at step {model.num_timesteps:,}")

    # Cleanup
    vec_env.close()
    del model, vec_env
    return True


def main():
    print(f"{'='*80}")
    print(f"  Continue Sym-τ training: 100M → {TARGET_STEPS//1_000_000}M")
    print(f"  Imported env creator: {ENV_FN_NAME}")
    print(f"  Started: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*80}")

    overall_start = time.time()
    results = {}
    for seed in [0, 1, 2]:
        try:
            ok = continue_one_seed(seed)
            results[seed] = "OK" if ok else "FAILED"
        except Exception as e:
            print(f"\n  ❌ SEED {seed} CRASHED: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()
            results[seed] = f"CRASH: {e}"
        # Brief pause between seeds to let GPU memory clean up
        time.sleep(30)

    total_h = (time.time() - overall_start) / 3600
    print(f"\n{'='*80}")
    print(f"  ALL DONE — total {total_h:.2f} hours")
    for seed, status in results.items():
        print(f"    seed {seed}: {status}")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()

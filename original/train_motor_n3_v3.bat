@echo off
REM ============================================================
REM Train 2 additional motor PPO seeds (seed 1, 2) from scratch to 78M
REM
REM Uses step2_train_ppo.py (the original from-scratch motor training),
REM NOT step2_train_motor_extended.py (which is resume-only).
REM
REM IMPORTANT:
REM   - DO NOT run this in parallel with ood_batch_6ckpts.bat
REM     (both need mujoco env subprocesses; combined 16+12+OOD will OOM)
REM   - n_envs reduced from default 16 to 12 (matches sym-τ training,
REM     known to work on RTX 5090 without OOM)
REM   - Script does not expose --seed flag; each invocation produces
REM     an independent policy by virtue of default RNG state.
REM     For paper, both seeds are treated as "independent training runs".
REM ============================================================

set START_TIME=%DATE% %TIME%
echo Started: %START_TIME%
echo.
echo ⚠ Verify NO other heavy Python processes are running.
echo ⚠ ood_batch_6ckpts.bat should be COMPLETE before starting this.
pause

REM --- SEED 1 (independent training run) ---
echo ============================================================
echo MOTOR SEED 1: training from scratch to 78M total steps
echo ============================================================
python step2_train_ppo.py ^
    --mode motor ^
    --c3d 02_01.c3d ^
    --device cuda ^
    --steps 78000000 ^
    --n_envs 12 ^
    --save_dir checkpoints_motor_seed1
if errorlevel 1 (
    echo MOTOR SEED 1 FAILED
    pause
    exit /b 1
)
echo SEED 1 done: %DATE% %TIME%
echo.

REM --- SEED 2 (another independent training run) ---
echo ============================================================
echo MOTOR SEED 2: training from scratch to 78M total steps
echo ============================================================
python step2_train_ppo.py ^
    --mode motor ^
    --c3d 02_01.c3d ^
    --device cuda ^
    --steps 78000000 ^
    --n_envs 12 ^
    --save_dir checkpoints_motor_seed2
if errorlevel 1 (
    echo MOTOR SEED 2 FAILED
    pause
    exit /b 1
)
echo SEED 2 done: %DATE% %TIME%

echo.
echo ============================================================
echo BOTH MOTOR SEEDS COMPLETE
echo Started: %START_TIME%
echo End:     %DATE% %TIME%
echo ============================================================
echo.
echo Output:
echo   checkpoints_motor_seed1\ppo_motor_final.zip  (~78M steps)
echo   checkpoints_motor_seed2\ppo_motor_final.zip  (~78M steps)
echo.
echo Together with the existing baseline_motor (78M, seed 0),
echo this gives n=3 motor PPO baseline for the paper.
echo.
echo Next: evaluate each new ckpt with run_full_battery (motor variant)
pause

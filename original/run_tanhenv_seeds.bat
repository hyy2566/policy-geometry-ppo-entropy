@echo off
setlocal enabledelayedexpansion
REM ===================================================================
REM  Muscle PPO with ENV-SIDE TANH SQUASH -- seeds 0, 1, 2
REM  ------------------------------------------------------------------
REM  145M steps each to match Filter compute. ~16-18 h per seed on a
REM  5090 with n_envs=12, so ~50 h wall clock for all three, serial.
REM
REM  Behaviour:
REM    * skips any seed whose *_final.zip already exists
REM    * auto-resumes from the newest *_steps.zip if a seed was
REM      interrupted (--steps is the TOTAL target, remaining is computed)
REM    * stops the whole batch if a seed exits non-zero
REM    * one log file per seed
REM
REM  Monitor live from another terminal:
REM    powershell -command "Get-Content train_tanhenv_seed0.log -Wait -Tail 20"
REM
REM  What to look for in the log: the sat= column. Filter sits at ~89%%.
REM  If tanh is doing its job this should settle well below that, and
REM  log_std mean should stay negative (Appendix H seed 0 gave -0.62).
REM ===================================================================
cd /d .
call conda activate myoleg_rl

set STEPS=145000000
set NENVS=12
set DEV=cuda
set C3D=02_01.c3d

echo.
echo ===========================================================================
echo   ENV-SIDE TANH SQUASH -- 3 seeds x %STEPS% steps
echo   Batch started %date% %time%
echo ===========================================================================

for %%S in (0 1 2) do (
    call :run_seed %%S
    if errorlevel 1 goto :failed
)

echo.
echo ===========================================================================
echo   ALL SEEDS DONE %date% %time%
echo.
echo   Next: evaluate. Raw checkpoint actions are PRE-SQUASH u, so any
echo   eval must apply MyoLegMuscleEnvTanh.squash(u) before computing
echo   saturation, switching rate or PSD.
echo ===========================================================================
goto :end


:run_seed
REM ---- %1 = seed ----
set S=%1
set CKDIR=checkpoints_muscle_tanhenv_seed%S%
set PREFIX=muscle_tanhenv_seed%S%
set LOG=train_tanhenv_seed%S%.log

if exist "%CKDIR%\%PREFIX%_final.zip" (
    echo.
    echo   [seed %S%] %PREFIX%_final.zip already exists -- skipping.
    exit /b 0
)

REM ---- find newest intermediate checkpoint to resume from ----
set RESUME=
if exist "%CKDIR%" (
    for /f "delims=" %%F in ('dir /b /a-d /o-d "%CKDIR%\%PREFIX%_*_steps.zip" 2^>nul') do (
        if not defined RESUME set RESUME=%CKDIR%\%%F
    )
)

echo.
echo ===========================================================================
if defined RESUME (
    echo   [seed %S%] RESUMING from !RESUME!
    echo   started %date% %time%   log: %LOG%
    echo ===========================================================================
    python -u step2_train_muscle_tanh_env.py --seed %S% --c3d %C3D% ^
        --device %DEV% --n_envs %NENVS% --steps %STEPS% ^
        --resume "!RESUME!" >> %LOG% 2>&1
) else (
    echo   [seed %S%] starting fresh
    echo   started %date% %time%   log: %LOG%
    echo ===========================================================================
    python -u step2_train_muscle_tanh_env.py --seed %S% --c3d %C3D% ^
        --device %DEV% --n_envs %NENVS% --steps %STEPS% > %LOG% 2>&1
)

if errorlevel 1 (
    echo   [seed %S%] FAILED at %date% %time% -- see %LOG%
    exit /b 1
)

echo   [seed %S%] done %date% %time%
REM tail of the log so the console shows the final regime numbers
powershell -command "Get-Content '%LOG%' -Tail 6" 2>nul
exit /b 0


:failed
echo.
echo ===========================================================================
echo   BATCH STOPPED %date% %time%
echo   Fix the failing seed, then re-run this file: finished seeds are
echo   skipped and the interrupted one resumes automatically.
echo ===========================================================================

:end
echo.
pause
endlocal

@echo off
setlocal
REM ===================================================================
REM  Beta execution modes -- PAPER PROTOCOL re-evaluation
REM  ------------------------------------------------------------------
REM   * 100 episodes per seed (was 30)
REM   * identical 100 reset seeds across mode / mean / sample
REM   * per-episode returns kept; 95% CI by bootstrap over episodes
REM   * --legacy replays the ORIGINAL eval path so the new mode number
REM     can be reconciled against the R_det printed in the paper
REM
REM  No training. Inference only. Roughly 1 h per seed on GPU
REM  (100 eps x 4 passes x up to 1000 steps), ~3 h total.
REM  Set DEV=cpu below to leave the GPU free for the tanh runs.
REM ===================================================================
cd /d .

set DEV=cuda
set EPS=100

echo.
echo   Protocol: %EPS% episodes/seed, paired reset seeds, legacy reconciliation
echo   Device:   %DEV%
echo.

for %%S in (0 1 2) do (
    echo.
    echo ============================================================
    echo   Beta seed %%S
    echo ============================================================
    python eval_beta_execution.py ^
        --ckpt checkpoints_muscle_beta_seed%%S\muscle_beta_seed%%S_best.zip ^
        --seed %%S ^
        --episodes %EPS% ^
        --c3d 02_01.c3d ^
        --device %DEV% ^
        --legacy ^
        --n_boot 10000 ^
        --out beta_execution_n%EPS%_seed%%S.json
    if errorlevel 1 (
        echo   !! seed %%S failed -- stopping.
        goto :end
    )
)

echo.
echo ============================================================
echo   Cross-seed aggregate
echo ============================================================
REM Point --aggregate at the n=100 files; the earlier n=30 JSONs are left intact
python eval_beta_execution.py --aggregate --agg_pattern beta_execution_n%EPS%_seed{}.json

:end
echo.
pause
endlocal

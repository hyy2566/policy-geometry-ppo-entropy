@echo off
REM Run symmetric-tau seed 1 then seed 2 sequentially.
REM Total wall time: ~24h on RTX 5090 (12h per 100M-step seed).
REM
REM Notes:
REM   --tau is omitted (default 0.025 s = 25ms, matches seed 0 protocol)
REM   --save_dir is omitted (auto-derived as checkpoints_muscle_symtau25_seed{N})
REM   --steps 100000000 = 100M, matches seed 0 protocol for matched-compute
REM   --n_envs 12 = same as seed 0 and other multi-seed runs
REM
REM Output dirs (auto):
REM   seed 1 -> checkpoints_muscle_symtau25_seed1\
REM   seed 2 -> checkpoints_muscle_symtau25_seed2\

setlocal
set START_TIME=%date% %time%

echo ===========================================================================
echo  Starting symtau seed 1 at %START_TIME%
echo ===========================================================================
python step2_train_muscle_symmetric_tau.py --seed 1 --c3d 02_01.c3d --device cuda --n_envs 12 --steps 100000000
if errorlevel 1 (
    echo.
    echo ===========================================================================
    echo  SEED 1 FAILED at %date% %time%
    echo  Check the log above. To resume from latest checkpoint:
    echo    python step2_train_muscle_symmetric_tau.py --seed 1 --c3d 02_01.c3d ^
    echo        --device cuda --n_envs 12 --steps 100000000 ^
    echo        --resume checkpoints_muscle_symtau25_seed1\<latest>.zip
    echo ===========================================================================
    pause
    exit /b 1
)

echo.
echo ===========================================================================
echo  Seed 1 done at %date% %time%. Starting seed 2.
echo ===========================================================================
python step2_train_muscle_symmetric_tau.py --seed 2 --c3d 02_01.c3d --device cuda --n_envs 12 --steps 100000000
if errorlevel 1 (
    echo.
    echo ===========================================================================
    echo  SEED 2 FAILED at %date% %time%
    echo  Seed 1 results are safe in checkpoints_muscle_symtau25_seed1\
    echo  To resume seed 2:
    echo    python step2_train_muscle_symmetric_tau.py --seed 2 --c3d 02_01.c3d ^
    echo        --device cuda --n_envs 12 --steps 100000000 ^
    echo        --resume checkpoints_muscle_symtau25_seed2\<latest>.zip
    echo ===========================================================================
    pause
    exit /b 1
)

echo.
echo ===========================================================================
echo  ALL DONE
echo  Started:  %START_TIME%
echo  Finished: %date% %time%
echo ===========================================================================
echo.
echo  Next steps (run analysis pipeline on each):
echo.
echo  python run_full_battery_symtau.py --label symtau25_seed1 ^
echo      --ckpt checkpoints_muscle_symtau25_seed1\^<best_or_final^>.zip ^
echo      --env muscle --tau 0.025
echo.
echo  python run_full_battery_symtau.py --label symtau25_seed2 ^
echo      --ckpt checkpoints_muscle_symtau25_seed2\^<best_or_final^>.zip ^
echo      --env muscle --tau 0.025
echo.
echo  Then send supp_results\symtau25_seed1\results.json and
echo  supp_results\symtau25_seed2\results.json for paper update.
echo ===========================================================================
pause
endlocal

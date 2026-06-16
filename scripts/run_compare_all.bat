@echo off
REM ============================================================
REM  Full head-to-head: ours vs Haugland vs IHT vs de Sousa,
REM  on the SAME instance sets used for the strengthened model
REM  (rgg, hard, interconnect) -- every instance, no size cap.
REM  Requires Gurobi.
REM
REM  Usage:
REM    scripts\run_compare_all.bat            (30-min per-solve limit)
REM    scripts\run_compare_all.bat 3600       (60-min per-solve limit)
REM
REM  NOTE: the de Sousa / IHT time-indexed models are huge on the
REM  large dense instances (e.g. RGG with n=1500-2000). They will
REM  time out -- or run out of memory -- on those; the harness
REM  catches each method's failure independently, so our model's
REM  result is always recorded. That divergence IS the result:
REM  our model solves instances the compact baselines cannot.
REM ============================================================
setlocal
cd /d "%~dp0\.."
set PYTHONPATH=%CD%
rd /s /q mbt\__pycache__ 2>nul
rd /s /q scripts\__pycache__ 2>nul

set TLIMIT=%1
if "%TLIMIT%"=="" set TLIMIT=1800

REM make sure the instance sets exist
python instances\generate.py --set rgg
python instances\generate.py --set hard
python instances\generate.py --set interconnect

for %%S in (rgg hard interconnect) do (
    echo.
    echo ===== formulation comparison on instances\%%S - all instances =====
    python scripts\compare_formulations.py --bench-dir instances\%%S --time-limit %TLIMIT% --out results_strengthened\formulations_%%S.csv
)

echo.
echo === DONE ===
echo   CSVs: results_strengthened\formulations_rgg.csv, formulations_hard.csv, formulations_interconnect.csv
echo   Check 'agree'=True (correctness), then compare t_ours vs t_haug / t_iht / t_desousa.
echo   ERROR / timelimit entries for the baselines on large instances are expected.
endlocal

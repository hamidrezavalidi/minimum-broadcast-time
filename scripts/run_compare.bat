@echo off
REM ============================================================
REM  Head-to-head formulation comparison (requires Gurobi):
REM  ours vs Haugland vs IHT vs de Sousa, each with its own
REM  enhancements. Asserts all models agree on tau.
REM
REM  Usage:
REM    scripts\run_compare.bat            (30-min per-solve limit)
REM    scripts\run_compare.bat 3600       (60-min per-solve limit)
REM ============================================================
setlocal
cd /d "%~dp0\.."
set PYTHONPATH=%CD%
rd /s /q mbt\__pycache__ 2>nul

set TLIMIT=%1
if "%TLIMIT%"=="" set TLIMIT=1800

REM The time-indexed de Sousa / IHT models blow up on dense/large graphs, so we
REM cap n for the head-to-head (the strengthened solver scales further on its own).
echo === comparison on instances\hard  (n ^<= 400) ===
python scripts\compare_formulations.py --bench-dir instances\hard --max-n 400 --time-limit %TLIMIT% --out results_strengthened\formulations_hard.csv

echo === comparison on instances\interconnect  (n ^<= 200) ===
python scripts\compare_formulations.py --bench-dir instances\interconnect --max-n 200 --time-limit %TLIMIT% --out results_strengthened\formulations_interconnect.csv

echo === comparison on instances\rgg  (n ^<= 600) ===
python scripts\compare_formulations.py --bench-dir instances\rgg --max-n 600 --time-limit %TLIMIT% --out results_strengthened\formulations_rgg.csv

echo.
echo === DONE. CSVs: results_strengthened\formulations_*.csv ===
echo   Compare t_ours / t_haug / t_iht / t_desousa; check the 'agree' column is True.
endlocal

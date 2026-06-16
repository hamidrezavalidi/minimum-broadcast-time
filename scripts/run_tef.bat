@echo off
REM ============================================================
REM  Time-Expanded Flow (TEF) lower bound -- experiment driver
REM  Requires: Gurobi + gurobipy on PATH, run from the repo root.
REM  Usage:  scripts\run_tef.bat
REM ============================================================
setlocal
cd /d "%~dp0\.."
set PYTHONPATH=%CD%

echo.
echo === [1/3] Sanity: broom theorem (TEF == JDD == tau == p+m) ===
python -c "from mbt.graphs import broom; from mbt.tef import compute_tef, compute_tef_exact; from mbt.jdd import compute_jdd; ok=all(compute_tef(*broom(p,m),0)==compute_jdd(*broom(p,m),0)==compute_tef_exact(*broom(p,m),0)==p+m for p in (2,3,4) for m in (3,4,5)); print('  broom check:', 'PASS' if ok else 'FAIL')"
if errorlevel 1 goto :err

echo.
echo === [2/3] Full 426-instance comparison (TEF vs JDD/JDD+/d+/IHTV_LP) ===
python scripts\run_tef_experiment.py --out results_tef\tef_compare.csv --time-limit 60
if errorlevel 1 goto :err

echo.
echo === [3/3] Dominance/validity stress test on 150 random graphs ===
python scripts\stress_tef.py
if errorlevel 1 goto :err

echo.
echo === DONE.  Results in results_tef\tef_compare.csv ===
goto :eof

:err
echo.
echo *** A step failed. Check that gurobipy imports and PYTHONPATH=%CD% ***
exit /b 1

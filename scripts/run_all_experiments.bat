@echo off
REM ============================================================
REM  Strengthened MBT solver -- full experiment driver (Windows).
REM  Requires: Gurobi + gurobipy on PATH.
REM
REM  Runs the correctness suite, (re)generates the instance sets,
REM  then benchmarks each set with the strengthened solver.
REM  Per-instance Gurobi logs go to results_strengthened\logs\.
REM
REM  Usage:
REM    scripts\run_all_experiments.bat            (30-min IP limit)
REM    scripts\run_all_experiments.bat 3600       (60-min IP limit)
REM ============================================================
setlocal
cd /d "%~dp0\.."
set PYTHONPATH=%CD%

REM ---- arg 1: IP time limit in seconds (default 1800 = 30 min) ----
set TLIMIT=%1
if "%TLIMIT%"=="" set TLIMIT=1800

REM ---- clear stale bytecode so the latest code is loaded ----
rd /s /q mbt\__pycache__ 2>nul
rd /s /q scripts\__pycache__ 2>nul
rd /s /q instances\__pycache__ 2>nul

echo.
echo === [1/3] Correctness suite (must end with 13/13 passed) ===
python scripts\run_strengthened.py --test
if errorlevel 1 goto :failtest

echo.
echo === [2/3] (Re)generating instance sets ===
python instances\generate.py --set rgg
python instances\generate.py --set hard
python instances\generate.py --set interconnect

echo.
echo === [3/3] Benchmarks (per-IP time limit = %TLIMIT% s) ===
for %%S in (rgg hard interconnect) do (
    echo.
    echo ----- benchmark set: %%S -----
    python scripts\run_strengthened.py --benchmark --bench-dir instances\%%S --time-limit %TLIMIT% --out results_strengthened\%%S.csv
)

echo.
echo === DONE ===
echo   CSVs:  results_strengthened\rgg.csv, hard.csv, interconnect.csv
echo   Logs:  results_strengthened\logs\  (one Gurobi B^&B log per IP-solved instance)
echo   Columns: time_bounds / time_disjunctive (screening) / time_ip break down the wall-clock.
goto :eof

:failtest
echo.
echo *** CORRECTNESS SUITE FAILED -- do not trust results. ***
echo *** Check that gurobipy imports and PYTHONPATH=%CD% ***
exit /b 1

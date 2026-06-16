@echo off
REM ============================================================
REM  Strengthened MBT solver -- experiment driver (Windows).
REM  Requires: Gurobi + gurobipy on PATH. Run from anywhere.
REM
REM  Usage:
REM    scripts\run_strengthened.bat              (test, then 30-min benchmark)
REM    scripts\run_strengthened.bat 3600         (test, then 60-min benchmark)
REM    scripts\run_strengthened.bat 1800 testonly (correctness suite only)
REM ============================================================
setlocal
cd /d "%~dp0\.."
set PYTHONPATH=%CD%

REM ---- arg 1: IP time limit in seconds (default 1800 = 30 min) ----
set TLIMIT=%1
if "%TLIMIT%"=="" set TLIMIT=1800

echo.
echo === [1/2] Correctness suite (strengthened tau must equal ground truth and baseline) ===
python scripts\run_strengthened.py --test
if errorlevel 1 goto :failtest

if /I "%2"=="testonly" goto :done

echo.
echo === [2/2] Benchmark with IP time limit = %TLIMIT% s ===
python scripts\run_strengthened.py --benchmark --time-limit %TLIMIT% --out results_strengthened\bench_%TLIMIT%.csv
if errorlevel 1 goto :failbench

echo.
echo === DONE. Results in results_strengthened\bench_%TLIMIT%.csv ===
echo Inspect the time_ip column to decide between a 30- and 60-minute limit.
goto :done

:failtest
echo.
echo *** CORRECTNESS SUITE FAILED -- do not trust the solver until this passes. ***
echo *** Check that gurobipy imports and PYTHONPATH=%CD% ***
exit /b 1

:failbench
echo.
echo *** Benchmark run failed. Check Gurobi license / instance files. ***
exit /b 1

:done
endlocal

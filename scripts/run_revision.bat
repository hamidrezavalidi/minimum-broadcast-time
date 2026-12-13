@echo off
REM ============================================================
REM  Revision experiments (all resumable; rerun to continue).
REM
REM  Usage:
REM    scripts\run_revision.bat                       3600 s, 8 threads
REM    scripts\run_revision.bat 300 8 results_pilot   short pilot run
REM
REM  Arguments: [time limit per run, s] [threads] [output folder]
REM
REM  Steps
REM    bounds     lower/upper bounds and LP thresholds (no integer solves)
REM    reference  the reference configuration, all non-tree instances
REM    baselines  Haugland (clique cuts), IHT, de Sousa
REM    ablation   one switch at a time, on instances the reference
REM               needs at least 1 s for (or does not solve)
REM    cpsat      the reference with the CP-SAT finder
REM    summary    tables written to <output>\summary.txt
REM
REM  Every run uses the same Gurobi build, thread count, seed and
REM  total wall-clock limit; each CSV row records them.
REM ============================================================
setlocal
cd /d "%~dp0\.."
set PYTHONPATH=%CD%

set TL=%1
if "%TL%"=="" set TL=3600
set TH=%2
if "%TH%"=="" set TH=8
set OUT=%3
if "%OUT%"=="" set OUT=results_revision

python -c "import gurobipy as gp; print('Gurobi', '.'.join(map(str, gp.gurobi.version())))"
if errorlevel 1 exit /b 1

for %%X in (bounds reference baselines ablation cpsat) do (
    echo.
    echo ########## %%X ##########
    python scripts\run_revision.py %%X --time-limit %TL% --threads %TH% --out %OUT%
)

echo.
echo ########## summary ##########
python scripts\run_revision.py summary --time-limit %TL% --out %OUT%

echo.
echo === DONE ===  results in %OUT%\

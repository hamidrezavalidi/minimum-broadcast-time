@echo off
REM ============================================================
REM  Final experiments. Every step is resumable: if the machine
REM  stops, run this file again and it continues where it was.
REM
REM  Usage:   scripts\run_final.bat
REM
REM  Settings: Gurobi 14, 8 threads, results in results_final\
REM    reference  our solver, one-hour limit, seeds 0 1 2
REM    baselines  Haugland (clique cuts), IHT, de Sousa, one-hour
REM               limit, seed 0 (a run with no answer after twice
REM               the limit plus two minutes is killed)
REM    ablation   one switch at a time, on the instances the
REM               reference solves in 5 s or more, 600 s limit,
REM               seeds 0 1 2
REM    bounds     lower and upper bounds, LP thresholds
REM    tba        upper bounds of the tree-based algorithm
REM
REM  Instance sets: interconnect, hard, rgg, additional, literature
REM  (258 graphs that are not trees). The 10,000-node graphs are
REM  not part of the timed comparison.
REM ============================================================
setlocal
cd /d "%~dp0\.."
set PYTHONPATH=%CD%
set OUT=results_final

python -c "import gurobipy as gp; print('Gurobi', '.'.join(map(str, gp.gurobi.version())))"
if errorlevel 1 exit /b 1

echo.
echo ########## reference (3 seeds, 3600 s) ##########
python scripts\run_experiments.py reference --time-limit 3600 --threads 8 --seeds 0 1 2 --out %OUT%

echo.
echo ########## baselines (3600 s) ##########
python scripts\run_experiments.py baselines --time-limit 3600 --threads 8 --out %OUT%

echo.
echo ########## ablation (3 seeds, 600 s) ##########
python scripts\run_experiments.py ablation --min-time 5 --skip-unsolved --time-limit 600 --threads 8 --seeds 0 1 2 --out %OUT%

echo.
echo ########## bounds ##########
python scripts\run_experiments.py bounds --time-limit 3600 --threads 8 --out %OUT%

echo.
echo ########## tree-based algorithm ##########
python scripts\run_tba.py --out %OUT%\tba.csv

echo.
echo === DONE ===  results in %OUT%\

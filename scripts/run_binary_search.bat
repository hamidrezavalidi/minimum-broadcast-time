@echo off
REM ============================================================
REM  BINARY-SEARCH (bisection) exact solver -- the top-down
REM  counterpart of the bottom-up solver. Reuses the same LP
REM  infeasibility oracle and the warm-started feasibility finder,
REM  and exploits the tight multistart graph-greedy upper bound:
REM  its work scales as O(log(ub - lb)) decision solves, so a tight
REM  UB directly reduces the search depth.
REM
REM  Output files are named  binary_search_*  so they do NOT collide
REM  with the bottom-up CSVs (bottomup_hybrid_*).
REM
REM  Usage:
REM    scripts\run_binary_search.bat            (60s per probe)
REM    scripts\run_binary_search.bat 300        (300s per probe)
REM
REM  Requires Gurobi (LP + feasibility finder).
REM ============================================================
setlocal
cd /d "%~dp0\.."
set PYTHONPATH=%CD%

set TPR=%1
if "%TPR%"=="" set TPR=60

REM make sure the instance sets exist
python instances\generate.py --set rgg
python instances\generate.py --set hard
python instances\generate.py --set interconnect

for %%S in (interconnect hard rgg) do (
    echo.
    echo ########## BINARY-SEARCH : instances\%%S ##########
    python scripts\run_bottomup.py --engine binarysearch --bench-dir instances\%%S --time-per-round %TPR% --out results_strengthened\binary_search_%%S.csv
)

echo.
echo === DONE ===
echo   CSVs: results_strengthened\binary_search_interconnect.csv,
echo         results_strengthened\binary_search_hard.csv,
echo         results_strengthened\binary_search_rgg.csv
echo   Columns: lb, lp_threshold, tau, status, proven, n_lp, n_feas, tries, time.
echo   Compare against the bottom-up CSVs (bottomup_hybrid_*) to see where
echo   bisection + tight UB wins (large tau-lb gaps) vs bottom-up (r*=tau).
endlocal

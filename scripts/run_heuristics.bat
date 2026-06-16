@echo off
REM ============================================================
REM  Upper-bound HEURISTIC comparison (pure Python, no solver needed).
REM
REM  For every instance, runs four constructive heuristics and writes the
REM  makespan each one achieves -- but ONLY after the schedule it produced is
REM  checked by the telephone-model verifier (verify_broadcast_schedule). A
REM  bound that fails verification is blanked and flagged, so every number in
REM  the CSV corresponds to a provably feasible broadcast schedule.
REM
REM    SPT        shortest-path (BFS) tree + Slater (1981) optimal tree schedule
REM    MM         maximum-cardinality matching per round (Ivanova 2025, kappa=1)
REM    TreeBlock  biconnected-block routing (de Sousa et al. 2018)
REM    Ours       graph-greedy multistart
REM
REM  Usage:  scripts\run_heuristics.bat
REM ============================================================
setlocal
cd /d "%~dp0\.."
set PYTHONPATH=%CD%

REM make sure the instance sets exist
python instances\generate.py --set rgg
python instances\generate.py --set hard
python instances\generate.py --set interconnect

for %%S in (interconnect hard rgg) do (
    echo.
    echo ########## UPPER-BOUND HEURISTICS : instances\%%S ##########
    python scripts\run_heuristics.py --bench-dir instances\%%S --out results_strengthened\heuristics_%%S.csv
)

echo.
echo === DONE ===
echo   CSVs: results_strengthened\heuristics_*.csv
echo   Columns per heuristic: value, _feasible (True / disconnected / INFEASIBLE:reason), _t (seconds).
echo   Every reported value is a VERIFIED-feasible broadcast schedule.
endlocal

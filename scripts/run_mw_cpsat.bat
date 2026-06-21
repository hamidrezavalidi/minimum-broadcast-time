@echo off
REM ============================================================
REM  M_w bottom-up with the BEST-PRACTICE CP-SAT Phase-2 finder.
REM
REM  Phase-1 LP infeasibility oracle is Gurobi (sound, and the basis of the
REM  tree-exactness result). Phase-2 finder is CP-SAT on the FULL arc set with:
REM    * native AddExactlyOne / AddAtMostOne, informed-by-round channeling
REM    * redundant doubling cardinality cut
REM    * feasibility-preserving neighbor-ordering symmetry-breaking
REM    * greedy solution hint
REM    * portfolio + LNS search (NOT a fixed branching order)
REM    * linearization_level = 2 (CP-SAT builds an LP relaxation)
REM
REM  CP-SAT scales with cores: set --workers to your physical core count for the
REM  best results (default 8). Example: scripts\run_mw_cpsat.bat 600 16
REM
REM  Usage:
REM    scripts\run_mw_cpsat.bat            (60s per horizon, 8 workers)
REM    scripts\run_mw_cpsat.bat 600        (600s per horizon, 8 workers)
REM    scripts\run_mw_cpsat.bat 600 16     (600s per horizon, 16 workers)
REM ============================================================
setlocal
cd /d "%~dp0\.."
set PYTHONPATH=%CD%

set TPR=%1
if "%TPR%"=="" set TPR=60
set WK=%2
if "%WK%"=="" set WK=8

python instances\generate.py --set rgg
python instances\generate.py --set hard
python instances\generate.py --set interconnect

for %%S in (interconnect hard rgg) do (
    echo.
    echo ########## M_w + CP-SAT finder [best-practice]  : instances\%%S ##########
    python scripts\run_bottomup.py --engine mw --finder cpsat --workers %WK% --verbose --bench-dir instances\%%S --time-per-round %TPR% --out results_strengthened\bottomup_mw_cpsat_%%S.csv
)

echo.
echo === DONE ===
echo   CSVs: results_strengthened\bottomup_mw_cpsat_*.csv
echo   Compare time/n_feas vs bottomup_mw_gurobi_*.csv (Gurobi finder) and
echo   vs the original Haugland times (formulations_*.csv, t_haug).

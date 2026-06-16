@echo off
REM ============================================================
REM  Final HYBRID bottom-up solver (Gurobi feasibility finder).
REM
REM  Phase 1 -- LP infeasibility sweep (Gurobi coverage LP) finds the
REM  threshold r* (smallest horizon the LP cannot rule out; a valid,
REM  often-tight lower bound, cut-strengthened on non-dense graphs).
REM  Phase 2 -- GUROBI MIP feasibility finder from r* upward; stops at
REM  the first feasible horizon = optimal tau. Never solves at ub (a
REM  real schedule), so r*=ub certifies tau=ub with no integer solve.
REM
REM  The LP sweep disproves low horizons in one solve each, removing the
REM  dense / complete-bipartite stalls (e.g. Kbip_10_30: ~1.6s vs a 180s
REM  pure-search timeout). CP-SAT finder dropped: it stalls on dense.
REM
REM  Usage:
REM    scripts\run_bottomup.bat            (60s per horizon)
REM    scripts\run_bottomup.bat 120        (120s per horizon)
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
    echo ########## HYBRID  [LP sweep + Gurobi MIP finder]  : instances\%%S ##########
    python scripts\run_bottomup.py --engine hybrid --bench-dir instances\%%S --time-per-round %TPR% --out results_strengthened\bottomup_hybrid_gurobi_%%S.csv
)

echo.
echo === DONE ===
echo   CSVs: results_strengthened\bottomup_hybrid_gurobi_*.csv   (LP sweep + Gurobi MIP finder)
echo   Columns: lb, lp_threshold (r*), tau, status, proven, n_lp, n_feas, tries, time.
echo   'status=optimal' = certified tau; 'timelimit' = undecided horizon, [lb-ub] bracket.
endlocal

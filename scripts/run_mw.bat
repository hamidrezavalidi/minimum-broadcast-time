@echo off
REM ============================================================
REM  Bottom-up solver on the NEW windowed feasibility model M_w
REM  (objective-free; subtree-deadline windows on trees).
REM
REM  Phase 1 -- M_w LP infeasibility sweep finds r*. On TREES the LP
REM  is threshold-exact (r* = tau), so they are certified with ZERO
REM  integer solves. Phase 2 -- M_w INTEGER feasibility from r* upward
REM  (general graphs only).
REM
REM  --verbose prints, per bottom-up iteration, the M_w variable count
REM  next to Haugland's full coverage-model count at the same horizon.
REM
REM  Usage:
REM    scripts\run_mw.bat            (60s per horizon)
REM    scripts\run_mw.bat 120        (120s per horizon)
REM ============================================================
setlocal
cd /d "%~dp0\.."
set PYTHONPATH=%CD%

set TPR=%1
if "%TPR%"=="" set TPR=60

python instances\generate.py --set rgg
python instances\generate.py --set hard
python instances\generate.py --set interconnect

REM  M_w with the GUROBI finder (Phase-1 LP oracle + Phase-2 integer feasibility).
REM  Static symmetry-breaking is added to the integer model on non-tree graphs.
REM  --cap-indegree 8: in-degree-capped arc preprocessing (sound, full-arc fallback);
REM  it is vacuous on sparse/structured graphs and ~2x faster on dense RGG.
for %%S in (interconnect hard rgg) do (
    echo.
    echo ########## M_w + GUROBI finder  : instances\%%S ##########
    python scripts\run_bottomup.py --engine mw --finder gurobi --cap-indegree 8 --verbose --bench-dir instances\%%S --time-per-round %TPR% --out results_strengthened\bottomup_mw_gurobi_%%S.csv
)

echo.
echo === DONE ===
echo   CSVs: results_strengthened\bottomup_mw_gurobi_*.csv
echo   Each row records: lb, lp_threshold, tau, n_lp, n_feas, time, is_tree,
echo   mw_var_peak, haug_var_peak, mw_var_total, haug_var_total, and per-iteration
echo   var_detail (M_w vs full-Haugland variable counts at every probed horizon).
echo   Compare time/n_feas vs bottomup_hybrid_gurobi_*.csv (old Haugland-coverage).

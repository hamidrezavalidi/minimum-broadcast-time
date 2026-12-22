@echo off
REM ============================================================
REM  Extended runs with 24 threads (resumable).
REM
REM  Usage:   scripts\run_large.bat
REM
REM    results_large\  graphs with 10,000 vertices: ten minutes on each,
REM                    then one hour without the LP phase on those with
REM                    a remaining gap of one
REM    results_long\   one hour on the hardest graphs with up to 1,000
REM                    vertices
REM ============================================================
setlocal
cd /d "%~dp0\.."
set PYTHONPATH=%CD%

python scripts\run_experiments.py reference --sets literature_large --time-limit 600 --threads 24 --out results_large
python scripts\run_experiments.py ablation --sets literature_large --only SW-10000-4-0d1-trial2 SW-10000-4-0d1-trial3 SW-10000-4-0d3-trial1 SW-10000-5-0d1-trial1 SW-10000-5-0d1-trial3 SW-10000-5-0d3-trial1 SW-10000-6-0d2-trial1 SW-10000-6-0d2-trial2 SW-10000-6-0d2-trial3 SW-10000-6-0d3-trial1 SW-10000-6-0d3-trial2 SW-10000-6-0d3-trial3 --configs no_lp_phase --time-limit 3600 --threads 24 --out results_large
python scripts\run_experiments.py reference --only RR_800_5_s2 SW-1000-4-0d2-trial2 SW-1000-4-0d3-trial1 SW-1000-4-0d3-trial3 SW-1000-5-0d3-trial2 SW-1000-6-0d1-trial2 SW-1000-6-0d1-trial3 SW-1000-6-0d2-trial2 WS_1000_4_b30_s1 --time-limit 3600 --threads 24 --out results_long

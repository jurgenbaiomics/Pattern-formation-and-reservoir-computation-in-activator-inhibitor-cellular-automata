@echo off
setlocal
cd /d "%~dp0"
echo Running both original CA models for 60 iterations from NEW seeded initialisations.
echo Output: "%~dp0fresh_60step_runs"
python plan_fresh_60.py --out-dir "%~dp0fresh_60step_runs" --execute
if errorlevel 1 (
    echo ERROR: one or more simulations failed. Review the console output.
    exit /b 1
)
python analyze_fresh_60.py --run-dir "%~dp0fresh_60step_runs"
if errorlevel 1 (
    echo ERROR: analysis failed. Review the console output.
    exit /b 1
)
echo Done. See fresh_60step_runs\supplementary_figures
endlocal

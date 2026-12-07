@echo off
rem v17 daily upload, every morning (after 08:01, after downloading this morning's zip) -- README_v17.md section 8
rem   1. download this morning's zip from the course server (data*.zip) into your Downloads folder or ..\downloads
rem   2. run this file; the upload file is out\submission_v17_deep_MMDD.csv (report: out\report_v17_deep_MMDD.txt)
rem Model: LGB_DEEP alone (default, since 2026-12-06). "g" switches back to ext G (LR + LGB): out\submission_v17_g_MMDD.csv
rem Options (from a cmd window, up to two, e.g.  daily_v17.bat nofetch g):
rem   accept    update_data.py reported CHECK THESE and you checked they are false alarms
rem   nofetch   race_daily.bat already ran this morning: skip the data update, only predict
rem   force     write the upload file although a FATAL check fired (after checking it is a false alarm; skips the update)
rem   retrain   retrain the models now (normally automatic every 20 trading days)
rem   g         use ext G instead of LGB_DEEP
rem FinMind token: set FINMIND_TOKEN=... once in Windows (the same one race ver uses).
cd /d "%~dp0"
set V17_VARIANT=
set PYTHONIOENCODING=utf-8
set UDARG=
set PARG=
set SKIP=
set MODEL=deep
set "A1=%~1"
set "A2=%~2"
if /i "%A1%"=="accept" set UDARG=--accept
if /i "%A2%"=="accept" set UDARG=--accept
if /i "%A1%"=="nofetch" set SKIP=1
if /i "%A2%"=="nofetch" set SKIP=1
if /i "%A1%"=="force" set SKIP=1
if /i "%A2%"=="force" set SKIP=1
if /i "%A1%"=="force" set PARG=--force
if /i "%A2%"=="force" set PARG=--force
if /i "%A1%"=="retrain" set PARG=--retrain now
if /i "%A2%"=="retrain" set PARG=--retrain now
if /i "%A1%"=="g" set MODEL=g
if /i "%A2%"=="g" set MODEL=g
echo model: %MODEL%
python -c "import lightgbm, pyarrow, sklearn, scipy" 2>nul || python -m pip install lightgbm pyarrow scikit-learn scipy
if defined SKIP goto :predict
python ..\transformer\update_data.py %UDARG% || goto :fail
python ..\v5\fetch_exdiv.py
python ..\v7\fetch\fetch_night_session.py
pushd "..\race ver\race_live"
python fetch_live.py --yahoo
python fetch_live.py --finmind --stale
popd
:predict
python daily_v17.py predict --model %MODEL% %PARG% || goto :fail
echo.
echo  done: upload out\submission_v17_%MODEL%_MMDD.csv  (read the WARN lines above, if any)
pause
exit /b 0
:fail
echo.
echo  STOPPED. What to do:
echo  - update_data.py printed CHECK THESE: read them; if they are false alarms run  daily_v17.bat accept  from a cmd window
echo  - FATAL no -1 placeholder day: this morning's zip is not merged yet (download it, run again)
echo  - other FATAL: read it; after checking it is a false alarm run  daily_v17.bat force
pause
exit /b 1

@echo off
rem v17: feature selection from zero (Random Forest + permutation test), simple models, linear boosting / stacking.
rem Research only: no daily file of v9, v11, W0 is changed. See README_v17.md.
rem   double-click            = steps 1-4, about 6-10 minutes on the laptop
rem   run_v17.bat 2           = start from step 2 (cache\panel17.parquet must exist), same for 3 and 4
rem   run_v17.bat z           = only step 4 with z-score normalised features (steps 1-3 must have run)
rem   run_v17.bat more        = only step 5, more base models + stacking with negative weights (step 4 must have run)
rem   run_v17.bat combo       = combination features (step 6), then steps 2-4 on them, results in results\combo
rem   run_v17.bat ext         = race C features incl. crawled data + combinations (steps 6, 8, 2-4, 7), results in results\ext
rem   run_v17.bat extmore     = ext + MLP, kNN, deep LightGBM base models and NNLS stacking, race standard (ext must have run)
rem   run_v17.bat rules       = 29 decision rules on the ext scores, pick on D, confirm on V (ext must have run)
rem   run_v17.bat race        = evaluate every v17 run with the race_std standard (Top25, D / V), about 1 minute
rem   run_v17.bat recent      = validation 2026-07 .. latest (training up to 2026-06), steps 2-4, results in results\recent
rem Each step writes its own log in results. This file uses goto only and stays ASCII.
cd /d "%~dp0"
if not exist results mkdir results
if not exist cache mkdir cache
set PYTHONIOENCODING=utf-8
set V17_VARIANT=
set "FROM=%~1"
if "%FROM%"=="2" goto :s2
if "%FROM%"=="3" goto :s3
if "%FROM%"=="4" goto :s4
if /i "%FROM%"=="z" goto :sz
if /i "%FROM%"=="more" goto :smore
if /i "%FROM%"=="combo" goto :scombo
if /i "%FROM%"=="recent" goto :srecent
if /i "%FROM%"=="race" goto :srace
if /i "%FROM%"=="ext" goto :sext
if /i "%FROM%"=="rules" goto :sextmore
echo step 10: ext + MLP, kNN, deep LightGBM, NNLS stacking, race standard, about 2-4 minutes ...
python step10_ext_more_models.py > results\ext\step10.log 2>&1
if errorlevel 1 goto :failextmore
type results\ext\ext_more_eval.txt
goto :done
:failextmore
type results\ext\step10.log
echo STEP 10 FAILED
goto :done
:srules
if /i "%FROM%"=="extmore" goto :sextmore
echo [1/4] build the feature table (all features of earlier versions), about 30 seconds ...
python step1_build_features.py > results\step1.log 2>&1
if errorlevel 1 goto :fail1
type results\step1.log
:s2
echo.
echo [2/4] stage 1: Random Forest importance vs shadow features, about 2-4 minutes ...
python step2_rf_screen.py > results\step2.log 2>&1
if errorlevel 1 goto :fail2
type results\step2.log
:s3
echo.
echo [3/4] stage 2: permutation importance on 2024, single and grouped, about 3-5 minutes ...
python step3_permutation.py > results\step3.log 2>&1
if errorlevel 1 goto :fail3
type results\step3.log
:s4
echo.
echo [4/4] walk-forward 2022-2026: LR, RF, LightGBM, L2-Boosting, stacking, about 3-5 minutes ...
python step4_walkforward.py > results\step4.log 2>&1
if errorlevel 1 goto :fail4
type results\v17_summary.txt
goto :done
:sz
echo step 4 with z-score features, about 2-4 minutes ...
python step4_walkforward.py --norm z > results\step4_z.log 2>&1
if errorlevel 1 goto :failz
type results\v17_summary_z.txt
goto :done
:smore
echo step 5: more base models and stacking with negative weights, about 3-6 minutes ...
python step5_more_models.py > results\step5.log 2>&1
if errorlevel 1 goto :failmore
type results\v17_more_summary.txt
goto :done
:scombo
echo step 6: combination features, then stage 1, stage 2 and walk-forward on them, about 8-12 minutes ...
python step6_combo_features.py > results\step6.log 2>&1
if errorlevel 1 goto :failcombo
set V17_VARIANT=combo
if not exist results\combo mkdir results\combo
python step2_rf_screen.py > results\combo\step2.log 2>&1
if errorlevel 1 goto :failcombo
python step3_permutation.py > results\combo\step3.log 2>&1
if errorlevel 1 goto :failcombo
python step4_walkforward.py > results\combo\step4.log 2>&1
if errorlevel 1 goto :failcombo
set V17_VARIANT=
type results\combo\v17_summary.txt
goto :done
:sext
echo step 6 and 8: combination features and the race C features with crawled data ...
python step6_combo_features.py > results\step6.log 2>&1
if errorlevel 1 goto :failext
python step8_ext_features.py > results\step8.log 2>&1
if errorlevel 1 goto :failext
set V17_VARIANT=ext
if not exist results\ext mkdir results\ext
echo stage 1, stage 2 and walk-forward on 581 candidates, about 10-15 minutes ...
python step2_rf_screen.py > results\ext\step2.log 2>&1
if errorlevel 1 goto :failext
python step3_permutation.py > results\ext\step3.log 2>&1
if errorlevel 1 goto :failext
python step4_walkforward.py > results\ext\step4.log 2>&1
if errorlevel 1 goto :failext
set V17_VARIANT=
type results\ext\v17_summary.txt
goto :srace
:failext
set V17_VARIANT=
echo EXT FAILED: see results\step6.log, results\step8.log and results\ext\step*.log
goto :done
:srules
python step9_decision_rules.py > results\step9.log 2>&1
if errorlevel 1 goto :failrules
type results\decision_rules.txt
goto :done
:failrules
type results\step9.log
echo STEP 9 FAILED
goto :done
:srace
python step7_race_std_eval.py > results\step7.log 2>&1
if errorlevel 1 goto :failrace
type results\race_std_eval.txt
goto :done
:failrace
type results\step7.log
echo STEP 7 FAILED
goto :done
:srecent
echo steps 2-4 with validation 2026-07 .. latest, about 8-12 minutes ...
set V17_VARIANT=recent
if not exist results\recent mkdir results\recent
python step2_rf_screen.py > results\recent\step2.log 2>&1
if errorlevel 1 goto :failrecent
python step3_permutation.py > results\recent\step3.log 2>&1
if errorlevel 1 goto :failrecent
python step4_walkforward.py > results\recent\step4.log 2>&1
if errorlevel 1 goto :failrecent
set V17_VARIANT=
type results\recent\v17_summary.txt
goto :done
:failrecent
set V17_VARIANT=
echo RECENT FAILED: see results\recent\step*.log
goto :done
:fail1
type results\step1.log
echo STEP 1 FAILED
goto :done
:fail2
type results\step2.log
echo STEP 2 FAILED
goto :done
:fail3
type results\step3.log
echo STEP 3 FAILED
goto :done
:fail4
type results\step4.log
echo STEP 4 FAILED
goto :done
:failz
type results\step4_z.log
echo STEP 4 Z FAILED
goto :done
:failmore
type results\step5.log
echo STEP 5 FAILED
goto :done
:failcombo
set V17_VARIANT=
echo COMBO FAILED: see results\step6.log and results\combo\step*.log
:done
pause

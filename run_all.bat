@echo off
REM TDF-004 milestones M2 + M3 + M4 in ONE window, no user action needed:
REM   M2  train T1, U1, T2, T5, T3, T4 (in this order) and evaluate each on VALIDATION
REM   M3  evaluate E0 (TDF-002 R2) on validation; comparison table outputs\compare_val.md
REM   M4  ONLY if every training run finished: build the test cache, evaluate E0 and all six runs
REM       ONCE on the test set, comparison table outputs\compare_test.md
REM The test key below is released by Claude in the TDF-004 handoff for this block only.
REM Start it in its own window:   start "tdf004" cmd /k run_all.bat
REM After a power cut / sleep / closed window: run it again the same way. Finished runs are
REM skipped, an interrupted run continues from its last finished epoch, and a test result that
REM already exists is never recomputed.
REM Progress: outputs\runs\<run>\log.csv (one row per epoch). Full console text: outputs\runs\tdf004_console.txt

cd /d D:\Rice_Sci\code\seg2d_tdf004
set PY=D:\Miniconda3\envs\transparent-unet\python.exe
set PYTHONPATH=D:\Rice_Sci\code\seg2d_tdf004
set LOG=outputs\runs\tdf004_console.txt
if not exist outputs\runs mkdir outputs\runs
set FAILED=

echo ==== started %date% %time% >> %LOG%
echo TDF-004 is running (about 10-17 hours). Do not close this window.
for %%R in (T1 U1 T2 T5 T3 T4) do call :run %%R

echo Evaluating E0 on validation ...
"%PY%" evaluate.py --run E0 --split val >> %LOG% 2>&1
if errorlevel 1 set FAILED=%FAILED% E0_val
"%PY%" compare.py --split val >> %LOG% 2>&1

if defined FAILED goto :notest

echo ==== M4 test started %date% %time% >> %LOG%
echo All runs finished. M4: building the test cache and testing every model once ...
"%PY%" build_cache.py --split test --test-key I-AM-AT-M4 >> %LOG% 2>&1
if errorlevel 1 goto :error
for %%R in (E0 U1 T1 T2 T5 T3 T4) do call :test %%R
if defined FAILED goto :error
"%PY%" compare.py --split test >> %LOG% 2>&1
if errorlevel 1 goto :error
echo ==== finished %date% %time% >> %LOG%
echo FINISHED. Send outputs\compare_val.md, outputs\compare_test.md and outputs\runs\tdf004_console.txt to Claude.
exit /b 0

:run
echo Training %1 ... progress: outputs\runs\%1\log.csv
"%PY%" train.py --run %1 >> %LOG% 2>&1
set RC=%errorlevel%
if %RC%==0 goto :runeval
if %RC%==2 goto :runeval
echo ==== %1 FAILED with exit code %RC% %date% %time% >> %LOG%
echo %1 FAILED - continuing with the next run
set FAILED=%FAILED% %1
exit /b 0
:runeval
"%PY%" evaluate.py --run %1 --split val >> %LOG% 2>&1
if errorlevel 1 set FAILED=%FAILED% %1_val
exit /b 0

:test
"%PY%" evaluate.py --run %1 --split test --test-key I-AM-AT-M4 >> %LOG% 2>&1
if errorlevel 1 set FAILED=%FAILED% %1_test
exit /b 0

:notest
echo ==== NOT TESTED: failed:%FAILED% %date% %time% >> %LOG%
echo Some runs failed:%FAILED%. The test set was NOT used. Send outputs\runs\tdf004_console.txt to Claude.
exit /b 1

:error
echo ==== STOPPED WITH AN ERROR:%FAILED% %date% %time% >> %LOG%
echo STOPPED WITH AN ERROR - do not restart; send outputs\runs\tdf004_console.txt to Claude
exit /b 1

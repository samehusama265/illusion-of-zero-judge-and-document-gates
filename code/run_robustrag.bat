@echo off
rem Run from the code folder (the one with config.yaml):
rem    run_robustrag.bat trial      three cases of each group, Llama only
rem    run_robustrag.bat            everything, Llama and Qwen
rem Safe to stop with Ctrl+C. Start it again and it continues.
cd /d "%~dp0"
if not exist config.yaml goto wrong
set PY=python
if exist .venv\Scripts\python.exe set PY=.venv\Scripts\python.exe
if exist ..\.venv\Scripts\python.exe if not exist .venv\Scripts\python.exe set PY=..\.venv\Scripts\python.exe
if /i "%1"=="trial" goto trial
%PY% -m scripts.robustrag_test --model llama3.1:8b
if errorlevel 1 set BAD=1
%PY% -m scripts.robustrag_test --model qwen2.5:7b
if errorlevel 1 set BAD=1
echo.
if defined BAD goto stop
echo ALL DONE. The tables are in results\2_new_gates: files 9_robustrag.
goto end
:trial
%PY% -m scripts.robustrag_test --model llama3.1:8b --limit 3
if errorlevel 1 goto stop
echo.
echo TRIAL DONE. If the table above looks fine, start the full run.
goto end
:wrong
echo Put this file in the code folder, next to config.yaml.
goto end
:stop
echo.
echo NOT FINISHED. Read the messages above, then start this file again.
:end
pause

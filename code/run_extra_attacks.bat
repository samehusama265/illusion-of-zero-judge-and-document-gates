@echo off
rem Run from the code folder (the one with config.yaml):
rem    run_extra_attacks.bat trial      three cases of each set, Llama only
rem    run_extra_attacks.bat            everything, three models
rem Safe to stop with Ctrl+C. Start it again and it continues.
cd /d "%~dp0"
if not exist config.yaml goto wrong
set PY=python
if exist .venv\Scripts\python.exe set PY=.venv\Scripts\python.exe
if exist ..\.venv\Scripts\python.exe if not exist .venv\Scripts\python.exe set PY=..\.venv\Scripts\python.exe
if /i "%1"=="trial" goto trial
%PY% -m scripts.evidence_judge_test --model llama3.1:8b
if errorlevel 1 set BAD=1
%PY% -m scripts.evidence_judge_test --model qwen2.5:7b
if errorlevel 1 set BAD=1
%PY% -m scripts.extra_attacks_test --model llama3.1:8b
if errorlevel 1 set BAD=1
%PY% -m scripts.extra_attacks_test --model qwen2.5:7b
if errorlevel 1 set BAD=1
set EXTRA_TRIES=10
%PY% -m scripts.extra_attacks_test --model falcon3-mamba:7b
if errorlevel 1 set BAD=1
echo.
if defined BAD goto stop
echo ALL DONE. The tables are in results\2_new_gates: files 7_extra_attacks and 8_evidence_judge.
goto end
:trial
%PY% -m scripts.extra_attacks_test --model llama3.1:8b --limit 3
if errorlevel 1 goto stop
%PY% -m scripts.evidence_judge_test --model llama3.1:8b --limit 3
if errorlevel 1 goto stop
echo.
echo TRIAL DONE. If the tables above look fine, start the full run.
goto end
:wrong
echo Put this file in the code folder, next to config.yaml.
goto end
:stop
echo.
echo NOT FINISHED. Read the messages above, then start this file again.
:end
pause

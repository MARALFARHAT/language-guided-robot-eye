@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "ROBOT_EYE_PYTHON=%USERPROFILE%\anaconda3\python.exe"
if not exist "%ROBOT_EYE_PYTHON%" set "ROBOT_EYE_PYTHON=python"
"%ROBOT_EYE_PYTHON%" -u robot_eye.py --desk-search --dry-run --no-llm --camera 1 --intent "Is there a pencil?" --log desk_search_trials.csv
set "ROBOT_EYE_RESULT=%ERRORLEVEL%"
if not "%ROBOT_EYE_RESULT%"=="0" pause
popd
exit /b %ROBOT_EYE_RESULT%

@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "ROBOT_EYE_PYTHON=%USERPROFILE%\anaconda3\python.exe"
if not exist "%ROBOT_EYE_PYTHON%" set "ROBOT_EYE_PYTHON=python"
"%ROBOT_EYE_PYTHON%" -u robot_eye.py --detector yoloe --dry-run --camera 1 --log open_vision_trials.csv
set "ROBOT_EYE_RESULT=%ERRORLEVEL%"
if not "%ROBOT_EYE_RESULT%"=="0" pause
popd
exit /b %ROBOT_EYE_RESULT%

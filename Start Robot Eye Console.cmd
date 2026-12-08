@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not defined ROBOT_EYE_PYTHON (
    if exist "%USERPROFILE%\anaconda3\python.exe" (
        set "ROBOT_EYE_PYTHON=%USERPROFILE%\anaconda3\python.exe"
    ) else if exist ".venv\Scripts\python.exe" (
        set "ROBOT_EYE_PYTHON=.venv\Scripts\python.exe"
    ) else (
        set "ROBOT_EYE_PYTHON=python"
    )
)
"%ROBOT_EYE_PYTHON%" -u operator_app.py --port COM6 --camera 1 --prepare-demo %*
set "ROBOT_EYE_RESULT=%ERRORLEVEL%"
if not "%ROBOT_EYE_RESULT%"=="0" (
    "%ROBOT_EYE_PYTHON%" -c "import PySide6" >nul 2>nul
    if errorlevel 1 echo Install the console dependencies with: "%ROBOT_EYE_PYTHON%" -m pip install -r requirements-operator.txt
    pause
)
popd
exit /b %ROBOT_EYE_RESULT%

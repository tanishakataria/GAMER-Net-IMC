@echo off
setlocal EnableExtensions
title CampusVision Demo
set "CV_ROOT=%~dp0"
set "CV_CACHE=%CV_ROOT%.campusvision-demo"
set "PYTHONPATH=%CV_ROOT%src;%CV_CACHE%\deps"
set "CV_IMAGES=%CV_CACHE%\rehearsal-data\images"
if not "%~1"=="" if /i not "%~1"=="--no-open" set "CV_IMAGES=%~f1"

python -c "import sys; sys.exit(sys.version_info[:2] != (3, 11))" >nul 2>&1
if errorlevel 1 (
    echo Install Python 3.11 and make it available as python, then rerun this file.
    goto :failed
)
python -c "import imc.campusvision; import PIL; import pycolmap" >nul 2>&1
if errorlevel 1 (
    echo Installing CampusVision dependencies. Internet is required for setup.
    python -m pip install --upgrade --target "%CV_CACHE%\deps" -r "%CV_ROOT%requirements-campusvision.txt"
    if errorlevel 1 goto :failed
)
if /i "%CV_IMAGES%"=="%CV_CACHE%\rehearsal-data\images" if not exist "%CV_CACHE%\rehearsal-data\dataset_manifest.csv" (
    echo Preparing public practice photos. Internet is required for setup.
    python "%CV_ROOT%scripts\prepare_campusvision_public.py" "%CV_CACHE%\public-downloads" "%CV_CACHE%\rehearsal-data" --pilot --download
    if errorlevel 1 goto :failed
)
if not exist "%CV_IMAGES%\." (
    echo Photo folder is missing: "%CV_IMAGES%"
    goto :failed
)
set "CV_RUN_ID="
for /f %%I in ('python -c "from datetime import datetime; print(datetime.now().strftime('%%Y%%m%%d-%%H%%M%%S-%%f'))"') do set "CV_RUN_ID=%%I"
if not defined CV_RUN_ID goto :failed
set "CV_OUTPUT=%CV_CACHE%\runs\%CV_RUN_ID%"

echo Matching photos in "%CV_IMAGES%". Please keep this window open.
python -m imc.campusvision "%CV_IMAGES%" "%CV_OUTPUT%" --method SIFT --mutual
if errorlevel 1 goto :failed
set "CV_CSV=%CV_OUTPUT%\inference\predictions.csv"
if not exist "%CV_CSV%" goto :failed
echo Predictions: "%CV_CSV%"
if /i "%~1"=="--no-open" exit /b 0
start "" "%CV_CSV%"
if errorlevel 1 explorer.exe /select,"%CV_CSV%"
exit /b 0

:failed
echo CampusVision could not finish. Check the message above.
if /i not "%~1"=="--no-open" pause
exit /b 1

@echo off
setlocal EnableExtensions
title forza-painter GPU geometrize
cd /d "%~dp0"

echo forza-painter GPU geometrize
echo Drag one or more image files onto this .bat to create GPU-generated JSON.
echo Optional: set GPU_GEOMETRIZE_ARGS to pass extra options to gpu_geometrize.py.
echo.

if "%~1"=="" goto ManualMode
goto DraggedMode

:ManualMode
set /p ARG1="[MANUAL MODE] Paste the image path: "
if "%ARG1%"=="" goto Done
python gpu_geometrize.py "%ARG1%" %GPU_GEOMETRIZE_ARGS%
goto Done

:DraggedMode
for %%F in (%*) do (
    echo.
    echo === Generating JSON for: %%~fF
    python gpu_geometrize.py "%%~fF" %GPU_GEOMETRIZE_ARGS%
    if errorlevel 1 (
        echo.
        echo ERROR: GPU geometrize failed for %%~fF
        goto Done
    )
)

:Done
echo.
echo FINISHED!
if defined GPU_GEOMETRIZE_NO_PAUSE exit /b
pause

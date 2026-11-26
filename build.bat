@echo off
REM Build script for MTiny-LLM on Windows

set PROJECT_DIR=%~dp0
set BUILD_DIR=%PROJECT_DIR%build
set PRESET=default

echo Building MTiny-LLM...
echo Project: %PROJECT_DIR%
echo Build: %BUILD_DIR%

REM Configure
cmake --preset=%PRESET% -S "%PROJECT_DIR%" -B "%BUILD_DIR%"
if errorlevel 1 (
    echo Configure failed!
    exit /b 1
)

REM Build
cmake --build "%BUILD_DIR%" --preset=release --parallel
if errorlevel 1 (
    echo Build failed!
    exit /b 1
)

echo Build successful!
echo Executables in: %BUILD_DIR%\release
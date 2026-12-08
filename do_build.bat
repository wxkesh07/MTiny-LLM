@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvarsall.bat" x64
echo [VCVARS DONE]
cd C:\Users\kumar\MTiny-LLM
rmdir /s /q build\default 2>nul
cmake --preset=default -S . -B build\default
echo [CMAKE CONFIG DONE - ERRORLEVEL: %ERRORLEVEL%]
if errorlevel 1 (
    echo CMAKE CONFIG FAILED
    exit /b 1
)
cmake --build build\default --preset=release --parallel
echo [CMAKE BUILD DONE - ERRORLEVEL: %ERRORLEVEL%]
if errorlevel 1 (
    echo CMAKE BUILD FAILED
    exit /b 1
)
echo BUILD SUCCESS
dir build\default\examples\Release\mtiny-simple.exe 2>&1
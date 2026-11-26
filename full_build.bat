@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvarsall.bat" x64
cd /d C:\Users\kumar\MTiny-LLM
rmdir /s /q build
mkdir build
cd build
cmake -G "Visual Studio 17 2022" -A x64 .. 2>&1
if errorlevel 1 (
    echo CMake configure failed
    exit /b 1
)
cmake --build . --config Release 2>&1
if errorlevel 1 (
    echo Build failed
    exit /b 1
)
echo Build successful!
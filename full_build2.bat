@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvarsall.bat" x64
cd /d C:\Users\kumar\MTiny-LLM
rmdir /s /q build
mkdir build
cd build
cmake -G "Visual Studio 17 2022" -A x64 .. > cmake_output.txt 2>&1
echo CMake exit code: %errorlevel%
type cmake_output.txt
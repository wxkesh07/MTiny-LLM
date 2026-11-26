@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvarsall.bat" x64
cd /d C:\Users\kumar\MTiny-LLM
echo Building MTiny-LLM...
build.bat > build_output.txt 2>&1
echo Build exit code: %errorlevel%
type build_output.txt
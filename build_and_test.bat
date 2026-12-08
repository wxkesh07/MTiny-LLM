@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvarsall.bat" x64
echo [VCVARS DONE]
cmake --preset=default -S "C:\Users\kumar\MTiny-LLM" -B "C:\Users\kumar\MTiny-LLM\build\default" 2>&1
echo [CMAKE CONFIG DONE - ERRORLEVEL: %ERRORLEVEL%]
if errorlevel 1 (
    echo CMAKE CONFIG FAILED
    exit /b 1
)
cmake --build "C:\Users\kumar\MTiny-LLM\build\default" --preset=release --parallel 2>&1
echo [CMAKE BUILD DONE - ERRORLEVEL: %ERRORLEVEL%]
if errorlevel 1 (
    echo CMAKE BUILD FAILED
    exit /b 1
)
echo BUILD SUCCESS
dir "C:\Users\kumar\MTiny-LLM\build\default\examples\Release\mtiny-simple.exe" 2>&1
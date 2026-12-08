$vcvars = "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvarsall.bat"
$env:Path += ";C:\Program Files\CMake\bin;C:\Users\kumar\AppData\Local\Microsoft\WinGet\Packages\Ninja-build.Ninja_Microsoft.Winget.Source_8wekyb3d8bbwe"

cd "C:\Users\kumar\MTiny-LLM"
Remove-Item -Recurse -Force "build\default" -ErrorAction SilentlyContinue

# Run vcvarsall and cmake in same cmd session
cmd.exe /c "`"$vcvars`" x64 && cmake --preset=default -S . -B build\default" 2>&1

if ($LASTEXITCODE -ne 0) {
    Write-Error "CMake configure failed with exit code $LASTEXITCODE"
    exit 1
}

cmd.exe /c "`"$vcvars`" x64 && cmake --build build\default --preset=release --parallel" 2>&1

if ($LASTEXITCODE -ne 0) {
    Write-Error "CMake build failed with exit code $LASTEXITCODE"
    exit 1
}

Write-Host "BUILD SUCCESS"
dir "build\default\examples\Release\mtiny-simple.exe"
# Compilation script for QWERTY C++ core on Windows using MSYS2 / UCRT64 GCC
param(
    [string]$CompilerPath = "C:\msys64\ucrt64\bin"
)

$ErrorActionPreference = "Stop"

Write-Host ">>> Configuring environment for QWERTY C++ build..." -ForegroundColor Cyan
if (Test-Path $CompilerPath) {
    $env:PATH = "$CompilerPath;$env:PATH"
}

$buildDir = "build"
if (!(Test-Path $buildDir)) {
    New-Item -ItemType Directory -Path $buildDir | Out-Null
}

Write-Host ">>> Compiling qwerty_core.dll (Self-Contained Shared Library for Python C-Types bridge)..." -ForegroundColor Yellow
& g++.exe -O3 -shared -std=c++17 -Wall -Wextra -static `
    -I src `
    src/historical_iou_tracker.cpp `
    src/anomaly_detector.cpp `
    src/c_api.cpp `
    -o build/qwerty_core.dll `
    "-Wl,--out-implib,build/libqwerty_core.a"

if ($LASTEXITCODE -ne 0) {
    Write-Error "Failed to compile build/qwerty_core.dll"
}
Write-Host ">>> Successfully built build/qwerty_core.dll" -ForegroundColor Green

Write-Host ">>> Compiling qwerty_benchmark.exe (Standalone Benchmark Executable)..." -ForegroundColor Yellow
& g++.exe -O3 -std=c++17 -Wall -Wextra -static `
    -I src `
    src/historical_iou_tracker.cpp `
    src/anomaly_detector.cpp `
    src/main_benchmark.cpp `
    -o build/qwerty_benchmark.exe

if ($LASTEXITCODE -ne 0) {
    Write-Error "Failed to compile qwerty_benchmark.exe"
}
Write-Host ">>> Successfully built build/qwerty_benchmark.exe" -ForegroundColor Green

# Copy DLL to qwerty package directory for easy loading
Copy-Item "build/qwerty_core.dll" -Destination "qwerty/qwerty_core.dll" -Force
Write-Host ">>> Copied qwerty_core.dll to qwerty/ directory." -ForegroundColor Green

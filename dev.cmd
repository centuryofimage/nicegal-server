@echo off
if not defined VCToolsInstallDir (
    set "NICEGAL_VS_DIR="
    for /f "usebackq delims=" %%I in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "NICEGAL_VS_DIR=%%I"
    call "%%NICEGAL_VS_DIR%%\VC\Auxiliary\Build\vcvarsall.bat" x64
    if errorlevel 1 exit /b 1
)
call "%~dp0dev.bat"
if errorlevel 1 exit /b %errorlevel%
if not defined CARGO_BUILD_WARNINGS set "CARGO_BUILD_WARNINGS=deny"
cargo %*

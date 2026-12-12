@echo off
REM CUDA 12.4 build of a patched llama.cpp tree. Architectures are the
REM laptop RTX 3060 (86) and the 4080 Super (89). CCCL v3.4.3 matches
REM ggml-org's b13104 Windows CUDA 12.4 recipe.
REM Do not localize the environment at the top of this script. That restores
REM the errorlevel from entry, so "exit /b 1" after a failed cmake still
REM looks like success to the PowerShell step that checks $LASTEXITCODE.
if "%LLAMA_SRC%"=="" set "LLAMA_SRC=llama.cpp"
if "%VCVARS%"=="" (
    echo VCVARS is not set. Point it at vcvarsall.bat. 1>&2
    exit /b 1
)
call "%VCVARS%" x64
if errorlevel 1 (
    echo vcvarsall.bat failed 1>&2
    exit /b 1
)
if /I "%~1"=="build" goto build
cmake -S "%LLAMA_SRC%" -B "%LLAMA_SRC%\build" -G "Ninja Multi-Config" ^
  -DGGML_BACKEND_DL=ON ^
  -DGGML_NATIVE=OFF ^
  -DGGML_CCACHE=OFF ^
  -DGGML_CUDA=ON ^
  -DCMAKE_CUDA_ARCHITECTURES="86-real;89-real" ^
  -DGGML_CUDA_CCCL_VERSION=v3.4.3 ^
  -DLLAMA_OPENSSL=OFF ^
  -DLLAMA_BUILD_UI=OFF ^
  -DLLAMA_USE_PREBUILT_UI=OFF
if errorlevel 1 (
    echo cmake configure failed 1>&2
    exit /b 1
)
if /I "%~1"=="configure" exit /b 0
:build
cmake --build "%LLAMA_SRC%\build" --config Release -j %NUMBER_OF_PROCESSORS% --target llama-cli llama-server llama-completion llama-perplexity
if errorlevel 1 (
    echo cmake --build failed 1>&2
    exit /b 1
)
exit /b 0

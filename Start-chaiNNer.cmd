@echo off
setlocal
cd /d "%~dp0"
set "TEMP=%~dp0runtime-temp"
set "TMP=%~dp0runtime-temp"
set "PIP_CACHE_DIR=%~dp0cache\pip"
set "TORCH_HOME=%~dp0cache\torch"
set "CUDA_CACHE_PATH=%~dp0cache\cuda"
set "PYTHONNOUSERSITE=1"
if not exist "%TEMP%" mkdir "%TEMP%"
if not exist "%PIP_CACHE_DIR%" mkdir "%PIP_CACHE_DIR%"
if not exist "%TORCH_HOME%" mkdir "%TORCH_HOME%"
if not exist "%CUDA_CACHE_PATH%" mkdir "%CUDA_CACHE_PATH%"
if /I "%~1"=="--check-env" (
    "%~dp0python\python\python.exe" -I -c "import os,sys,sysconfig,tempfile; print('Python:',sys.executable); print('Packages:',sysconfig.get_path('purelib')); print('Temp:',tempfile.gettempdir()); print('Pip cache:',os.environ.get('PIP_CACHE_DIR')); print('Torch cache:',os.environ.get('TORCH_HOME')); print('CUDA cache:',os.environ.get('CUDA_CACHE_PATH'))"
    exit /b
)
start "" "%~dp0chaiNNer.exe" %*

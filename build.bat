@echo off
setlocal enabledelayedexpansion

echo ============================================================
echo   AeroGA Optimization Hub - Build Executavel - Equipe Albatroz
echo ============================================================
echo.

cd /d "%~dp0"

set "SKIP_TESTS=0"
set "AEROGA_ONEFILE=0"

:parse_args
if "%~1"=="" goto after_args
if /i "%~1"=="--skip-tests" set "SKIP_TESTS=1"
if /i "%~1"=="--onefile" set "AEROGA_ONEFILE=1"
shift
goto parse_args
:after_args

:: Localiza o Python do ambiente virtual (env ou .venv) ou do sistema
if exist "env\Scripts\python.exe" (
    set "PYTHON_EXE=env\Scripts\python.exe"
) else if exist ".venv\Scripts\python.exe" (
    set "PYTHON_EXE=.venv\Scripts\python.exe"
) else (
    set "PYTHON_EXE=python"
)

echo [1/4] Usando Python: %PYTHON_EXE%
"%PYTHON_EXE%" --version
if errorlevel 1 (
    echo ERRO: Python nao encontrado! Ative seu ambiente virtual ou instale Python 3.10+.
    exit /b 1
)

:: Verifica PyInstaller
"%PYTHON_EXE%" -m PyInstaller --version >nul 2>&1
if errorlevel 1 (
    echo [1b] Instalando PyInstaller e dependencias...
    "%PYTHON_EXE%" -m pip install -e ".[dev]"
    if errorlevel 1 (
        echo ERRO: Falha ao instalar dependencias.
        exit /b 1
    )
)

:: Etapa 2: Roda suite de testes pytest (a menos que --skip-tests seja passado)
echo.
if "%SKIP_TESTS%"=="0" goto run_tests
echo [2/4] Testes ignorados via --skip-tests.
goto clean_dirs

:run_tests
echo [2/4] Executando testes automatizados com pytest...
set "QT_QPA_PLATFORM=offscreen"
"%PYTHON_EXE%" -m pytest -q
if errorlevel 1 (
    echo ERRO: Os testes falharam! Corrija antes de empacotar ou use --skip-tests.
    exit /b 1
)

:clean_dirs
:: Etapa 3: Limpa builds anteriores
echo.
echo [3/4] Limpando diretorios build/ e dist/...
if exist "build" rmdir /s /q "build"
if exist "dist" rmdir /s /q "dist"

:: Etapa 4: Empacota com PyInstaller
echo.
if "%AEROGA_ONEFILE%"=="1" (
    echo [4/4] Compilando executavel unico --onefile via PyInstaller...
) else (
    echo [4/4] Compilando executavel --onedir via PyInstaller...
)
"%PYTHON_EXE%" -m PyInstaller --clean --noconfirm AeroGA.spec
if errorlevel 1 (
    echo ERRO: Falha durante o build com PyInstaller!
    exit /b 1
)

echo.
echo ============================================================
echo   BUILD CONCLUIDO COM SUCESSO!
if "%AEROGA_ONEFILE%"=="1" (
    echo   Executavel: dist\AeroGA_Hub.exe
) else (
    echo   Executavel: dist\AeroGA_Hub\AeroGA_Hub.exe
)
echo   Dica: use "build.bat --onefile" para gerar arquivo unico.
echo ============================================================
exit /b 0

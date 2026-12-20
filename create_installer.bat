@echo off
setlocal enabledelayedexpansion

echo ============================================================
echo   AeroGA Optimization Hub - Criador de Instalador Windows
echo   Equipe Albatroz AeroDesign (Sem permissao de Admin)
echo ============================================================
echo.

cd /d "%~dp0"

set "FORCE_REBUILD=0"
set "SKIP_TESTS_FLAG="

:parse_args
if "%~1"=="" goto after_args
if /i "%~1"=="--rebuild" set "FORCE_REBUILD=1"
if /i "%~1"=="--skip-tests" set "SKIP_TESTS_FLAG=--skip-tests"
shift
goto parse_args
:after_args

:: Etapa 1: Garante que o build --onedir (dist\AeroGA_Hub\AeroGA_Hub.exe) existe
if "%FORCE_REBUILD%"=="1" goto build_onedir
if exist "dist\AeroGA_Hub\AeroGA_Hub.exe" goto check_inno

:build_onedir
echo [1/3] Gerando build --onedir com PyInstaller...
call "%~dp0build.bat" %SKIP_TESTS_FLAG%
if errorlevel 1 (
    echo ERRO: Falha ao gerar dist\AeroGA_Hub\AeroGA_Hub.exe via build.bat.
    exit /b 1
)
goto check_inno

:check_inno
echo.
echo [2/3] Verificando Inno Setup 6 ^(ISCC.exe^)...
set "ISCC_EXE="

where iscc >nul 2>&1
if not errorlevel 1 (
    for /f "delims=" %%I in ('where iscc') do set "ISCC_EXE=%%I"
)

if "%ISCC_EXE%"=="" if exist "%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe" set "ISCC_EXE=%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe"
if "%ISCC_EXE%"=="" if exist "%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe" set "ISCC_EXE=%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe"
if "%ISCC_EXE%"=="" if exist "%ProgramFiles%\Inno Setup 6\ISCC.exe" set "ISCC_EXE=%ProgramFiles%\Inno Setup 6\ISCC.exe"

if not "%ISCC_EXE%"=="" goto compile_installer

echo Inno Setup 6 nao encontrado. Tentando instalar para o usuario atual via winget...
where winget >nul 2>&1
if errorlevel 1 goto inno_missing

winget install --id JRSoftware.InnoSetup --exact --scope user --silent --accept-package-agreements --accept-source-agreements
if exist "%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe" set "ISCC_EXE=%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe"
if exist "%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe" set "ISCC_EXE=%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe"
if exist "%ProgramFiles%\Inno Setup 6\ISCC.exe" set "ISCC_EXE=%ProgramFiles%\Inno Setup 6\ISCC.exe"

if not "%ISCC_EXE%"=="" goto compile_installer

:inno_missing
echo.
echo ERRO: Inno Setup 6 ^(ISCC.exe^) nao foi encontrado!
echo Instale gratuitamente em: https://jrsoftware.org/isdl.php
echo Ou execute no terminal: winget install JRSoftware.InnoSetup --scope user
exit /b 1

:compile_installer
echo Usando compilador: %ISCC_EXE%
echo.
echo [3/3] Compilando instalador comercial Windows ^(pacote --onedir^)...
"%ISCC_EXE%" "installer\AeroGA_Setup.iss"
if errorlevel 1 (
    echo ERRO: Falha ao compilar o instalador com Inno Setup!
    exit /b 1
)

echo.
echo ============================================================
echo   INSTALADOR CRIADO COM SUCESSO!
echo   Arquivo: installer\AeroGA_Hub_Setup_3.0.0.exe
echo.
echo   - Empacota build --onedir ^(abertura rapida^)
echo   - Instala em: %%LOCALAPPDATA%%\Programs\AeroGA Hub
echo   - Nao exige permissao de Administrador
echo   - Cria atalho na Area de Trabalho e no Menu Iniciar
echo   - Inclui desinstalador padrao do Windows
echo ============================================================
exit /b 0

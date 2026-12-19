@echo off
setlocal
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0Creer_raccourci_Bureau.ps1"
if errorlevel 1 (
  echo Impossible de creer le raccourci.
  pause
  exit /b 1
)
echo Raccourci Bureau cree. Double-cliquez sur "Aave Liquidation Predictor".
pause

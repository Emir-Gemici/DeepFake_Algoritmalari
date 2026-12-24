@echo off
chcp 65001 >nul
title PAD Engine - Deepfake & PAD Demosu
cd /d "%~dp0\.."

echo.
echo   PAD Engine - Modelsiz Deepfake Suzgeci ve PAD Servisi
echo   ------------------------------------------------------
echo.
echo   Tek komutla baslatma:
echo     API  : http://127.0.0.1:8010
echo     Demo : http://127.0.0.1:8010/demo/
echo.

set PY_CMD=py -3
if exist ".venv\Scripts\python.exe" (
  set PY_CMD=".venv\Scripts\python.exe"
)

start "" cmd /c "timeout /t 3 >nul & start http://127.0.0.1:8010/demo/"
%PY_CMD% -m pad.cli sunucu --host 127.0.0.1 --port 8010 --demo
if errorlevel 1 (
  echo.
  echo   HATA: servis baslatilamadi. Sanal ortam (.venv) veya bagimliliklar kurulu mu?
  pause
)

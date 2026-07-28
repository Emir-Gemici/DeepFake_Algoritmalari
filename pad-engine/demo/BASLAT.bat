@echo off
chcp 65001 >nul
title PAD Engine - Deepfake Demosu
cd /d "%~dp0\.."

echo.
echo   PAD Engine - Deepfake Matematiksel Suzgeci
echo   ------------------------------------------
echo.
echo   Demo, analizi TARAYICIDA YAPMAZ; Python motoruna sorar.
echo   Bu yuzden iki sey birlikte calisir:
echo     1) analiz motoru  : http://127.0.0.1:8010
echo     2) demo sayfasi   : http://127.0.0.1:8770/index.html
echo.

set MOTOR_PORT=8010
set DEMO_PORT=8770

REM --- 1) Analiz motoru (FastAPI) ayri pencerede ---
echo   [1/2] Analiz motoru baslatiliyor...
start "PAD Engine - motor" cmd /k "cd /d "%~dp0\.." && py -3 -m uvicorn service.app:app --host 127.0.0.1 --port %MOTOR_PORT%"

REM --- 2) Statik sunucu: kamera izni file:// adresinde engellenir ---
echo   [2/2] Demo sunucusu baslatiliyor...
start "" cmd /c "timeout /t 4 >nul & start http://127.0.0.1:%DEMO_PORT%/index.html"

echo.
echo   Tarayici birazdan acilacak. Ust seritte "motor bagli" yazmasini bekleyin.
echo   Motor hazir olana kadar (ilk acilis birkac saniye surer) skor gosterilmez.
echo.
echo   Kapatmak icin: bu pencerede Ctrl+C, ve motor penceresini kapatin.
echo.

cd /d "%~dp0\web"
py -3 -m http.server %DEMO_PORT% --bind 127.0.0.1
if errorlevel 1 (
  echo.
  echo   HATA: "py -3" bulunamadi. Python kurulu mu?
  pause
)

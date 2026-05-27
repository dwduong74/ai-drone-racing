@echo off
REM ── Tail training log (Windows) ────────────────────────────────────────────
set LOG=C:\AI_drone\drone_context\gym-pybullet-drones\training_v3_iros21.log

if not exist "%LOG%" (
    echo Log file not found: %LOG%
    echo Run train.bat bg  to start background training first.
    exit /b
)

powershell -NoProfile -Command "Get-Content '%LOG%' -Wait -Tail 30"

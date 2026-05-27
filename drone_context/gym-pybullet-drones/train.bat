@echo off
REM AIGP Drone Training Launcher (Windows)
REM Uses conda env 'drone' python directly (avoids "MC HOME" space issues)

REM Force UTF-8 for Python output (fixes Vietnamese print() crashes on cp1252)
chcp 65001 >NUL 2>&1
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1

set PY=C:\Users\MC HOME\.conda\envs\drone\python.exe
set PROJECT=C:\AI_drone\drone_context\gym-pybullet-drones

cd /d "%PROJECT%"

if "%1"=="bg" (
    echo Starting training in BACKGROUND, log -^> training_v3_iros21.log
    start /B "" "%PY%" train_aigp.py > training_v3_iros21.log 2>&1
    echo Started. To monitor: tail.bat
    exit /b
)

if "%1"=="test" (
    echo Running smoke test...
    "%PY%" -c "import numpy as np; np.maximum_sctype = lambda x: np.finfo(x).max; from gym_pybullet_drones.envs.AIGPRaceAviary import AIGPRaceAviary; from gym_pybullet_drones.utils.enums import ObservationType, ActionType; env = AIGPRaceAviary(gui=False, obs=ObservationType.KIN, act=ActionType.VEL, complexity=0.0); print('OK, obs:', env.observation_space.shape); env.close()"
    exit /b
)

REM Default: foreground training
echo Starting training in FOREGROUND (Ctrl+C to stop)...
"%PY%" train_aigp.py

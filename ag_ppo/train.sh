#!/usr/bin/env bash
# Train isaac_drone_racer — sources IsaacSim env, activates venv, then runs train.py

ISAACSIM_BUILD=/home/gofa/isaacsim/_build/linux-x86_64/release

# Source IsaacSim environment (sets LD_LIBRARY_PATH and PYTHONPATH)
source "$ISAACSIM_BUILD/setup_python_env.sh"

# Set env vars that isaacsim bootstrap normally provides (skipped for source builds)
export ISAAC_PATH="$ISAACSIM_BUILD"
export EXP_PATH="$ISAACSIM_BUILD/apps"
export CARB_APP_PATH="$ISAACSIM_BUILD/kit"

export CUDA_VISIBLE_DEVICES=0

source /home/gofa/isaac_lab_venv/bin/activate

cd /home/gofa/ag_ppo/isaac_drone_racer

python3 scripts/rl/train.py "$@"

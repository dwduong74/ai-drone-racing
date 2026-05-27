#!/usr/bin/env bash
# Play/evaluate a trained isaac_drone_racer checkpoint

ISAACSIM_BUILD=/home/gofa/isaacsim/_build/linux-x86_64/release

source "$ISAACSIM_BUILD/setup_python_env.sh"

export ISAAC_PATH="$ISAACSIM_BUILD"
export EXP_PATH="$ISAACSIM_BUILD/apps"
export CARB_APP_PATH="$ISAACSIM_BUILD/kit"
export CUDA_VISIBLE_DEVICES=0

source /home/gofa/isaac_lab_venv/bin/activate

cd /home/gofa/ag_ppo/isaac_drone_racer

python3 scripts/rl/play.py "$@"

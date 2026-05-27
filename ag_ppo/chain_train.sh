#!/usr/bin/env bash
# Wait for current training (PID $1) to finish, then start a new run from best checkpoint

TRAIN_PID=${1:-742998}
RUN_DIR="logs/skrl/drone_racer/2026-05-26_22-36-25_ppo_torch"

echo "[chain] Waiting for training PID $TRAIN_PID to finish..."
while kill -0 "$TRAIN_PID" 2>/dev/null; do
    sleep 60
done

echo "[chain] Previous run finished. Starting next round at $(date)"

# Find best checkpoint from the finished run
CKPT="/home/gofa/ag_ppo/isaac_drone_racer/${RUN_DIR}/checkpoints/best_agent.pt"
if [ ! -f "$CKPT" ]; then
    # fallback to latest numbered checkpoint
    CKPT=$(ls -t "/home/gofa/ag_ppo/isaac_drone_racer/${RUN_DIR}/checkpoints/agent_*.pt" 2>/dev/null | head -1)
fi

echo "[chain] Resuming from checkpoint: $CKPT"
cd /home/gofa/ag_ppo
./train.sh --task Isaac-Drone-Racer-v0 --headless --num_envs 4096 --checkpoint "$CKPT"
echo "[chain] Second run finished at $(date)"

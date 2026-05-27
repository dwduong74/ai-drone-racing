import numpy as np
import pybullet as p
import time
import os

# Fix for NumPy 2.0 compatibility with transforms3d
if not hasattr(np, 'maximum_sctype'):
    np.maximum_sctype = lambda x: np.finfo(x).max

from gym_pybullet_drones.envs.AIGPRaceAviary import AIGPRaceAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics, ObservationType, ActionType

def run_designer():
    env = AIGPRaceAviary(gui=True, obs=ObservationType.KIN, act=ActionType.VEL)
    
    num_gates = len(env.GATE_POSITIONS)
    gate_ids = [i for i in range(2, 2 + num_gates)]
    
    # Khoi tao danh sach toa do tam thoi cho tat ca cac cong
    gate_data = []
    for g_id in gate_ids:
        pos, orn = p.getBasePositionAndOrientation(g_id)
        yaw = p.getEulerFromQuaternion(orn)[2]
        gate_data.append([pos[0], pos[1], pos[2], yaw])

    # Debug sliders
    gate_selector = p.addUserDebugParameter("Select Gate (Index)", 0, num_gates-1, 0)
    slider_x = p.addUserDebugParameter("Gate X", -10, 10, 0)
    slider_y = p.addUserDebugParameter("Gate Y", -10, 10, 0)
    slider_z = p.addUserDebugParameter("Gate Z", 0, 5, 1)
    slider_yaw = p.addUserDebugParameter("Gate Yaw", -3.14, 3.14, 0)
    
    print("\n" + "="*40)
    print("      DRONE RACE GATE DESIGNER (FIXED)")
    print("="*40)
    print("1. Chọn Gate Index trước.")
    print("2. Di chuyển các thanh trượt X, Y, Z, Yaw.")
    print("3. Bấm 'P' để in tọa độ.")
    print("="*40 + "\n")

    last_idx = -1

    try:
        while True:
            idx = int(p.readUserDebugParameter(gate_selector))
            
            # Neu vua doi sang cong moi, cap nhat data tu sliders vao gate_data
            # Hoac tot nhat la cu de sliders dieu khien cong dang chon
            target_gate_id = gate_ids[idx]
            
            # Đọc giá trị từ sliders
            x = p.readUserDebugParameter(slider_x)
            y = p.readUserDebugParameter(slider_y)
            z = p.readUserDebugParameter(slider_z)
            yaw = p.readUserDebugParameter(slider_yaw)
            
            # Cập nhật vị trí cổng đang chọn
            p.resetBasePositionAndOrientation(
                target_gate_id,
                [x, y, z],
                p.getQuaternionFromEuler([0, 0, yaw])
            )
            
            # Kiểm tra phím bấm
            keys = p.getKeyboardEvents()
            if ord('p') in keys and keys[ord('p')] & p.KEY_WAS_RELEASED:
                print("\n--- CURRENT TRACK COORDINATES ---")
                print("self.GATE_POSITIONS = np.array([")
                for g_id in gate_ids:
                    pos, orn = p.getBasePositionAndOrientation(g_id)
                    euler = p.getEulerFromQuaternion(orn)
                    print(f"    [{pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}, {euler[2]:.2f}],")
                print("])")
            
            p.stepSimulation()
            time.sleep(1/60)
            
    except KeyboardInterrupt:
        print("\nClosed.")
    finally:
        env.close()

if __name__ == "__main__":
    run_designer()

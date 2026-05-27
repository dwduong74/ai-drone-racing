import numpy as np
# Fix for NumPy 2.0 compatibility with transforms3d
if not hasattr(np, 'maximum_sctype'):
    np.maximum_sctype = lambda x: np.finfo(x).max

import os
import time
from stable_baselines3 import PPO
from gym_pybullet_drones.envs.AIGPRaceAviary import AIGPRaceAviary
from gym_pybullet_drones.utils.enums import ObservationType, ActionType

def play():
    # 1. Xác định đường dẫn model
    # Ưu tiên load best_model từ logs, nếu không có thì load model cuối cùng
    model_path = "./logs/best_model/best_model.zip"
    if not os.path.exists(model_path):
        model_path = "aigp_drone_model.zip"
    
    if not os.path.exists(model_path):
        print(f"[ERROR] Không tìm thấy model tại {model_path}")
        return

    print(f"--- Đang nạp model: {model_path} ---")
    
    # 2. Khởi tạo môi trường có GUI
    env = AIGPRaceAviary(
        gui=True,
        obs=ObservationType.KIN,
        act=ActionType.VEL,
        record=False
    )

    # 3. Nạp model PPO
    model = PPO.load(model_path, env=env)

    # 4. Vòng lặp mô phỏng
    obs, info = env.reset()
    start_time = time.time()
    
    print("\nBắt đầu bay! Nhấn Ctrl+C trong terminal để dừng.")
    
    try:
        for i in range(10000): # Chạy khoảng 2-3 phút
            # Sử dụng model để dự đoán hành động
            # deterministic=True giúp drone bay ổn định nhất theo những gì đã học
            action, _states = model.predict(obs, deterministic=True)
            
            obs, reward, terminated, truncated, info = env.step(action)
            
            # Hiển thị thông tin ra terminal
            if i % 60 == 0: # Cập nhật mỗi giây
                print(f"Step: {i} | Gate: {info['current_gate']} | Reward: {reward:.2f}")

            # Đảm bảo tốc độ hiển thị khớp với thời gian thực
            time.sleep(1/60) 
            
            if terminated or truncated:
                print("--- Resetting Environment ---")
                obs, info = env.reset()
                
    except KeyboardInterrupt:
        print("\nĐã dừng mô phỏng.")
    finally:
        env.close()

if __name__ == "__main__":
    play()

"""
view_approach.py

This script demonstrates how to run the environment completely independently 
from the training loop, using ONLY the extracted standalone DeterministicGrasper model.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import paths  # noqa: E402  (makes common/, approach/ and grasp/ importable)

import time
import numpy as np
from base_config import SACConfig
from base_env import PyBulletSpongeEnv
from export_approach import DeterministicGrasper

def run_simulation(model_path=paths.APPROACH_MODEL, episodes=1):
    print("Loading Standalone Model...")
    # 1. Load the standalone extracted model
    # (It internally handles all the network math and observation normalization)
    try:
        model = DeterministicGrasper(model_path)
    except FileNotFoundError:
        print(f"Model not found! Run 'export_approach.py' first to generate '{model_path}'.")
        return

    # 2. Setup the environment
    config = SACConfig()
    print("Starting PyBullet Simulation...")
    
    # Note: Setting render_mode="human" so you can visually watch the robot!
    # If it crashes your terminal, change it to render_mode=None
    env = PyBulletSpongeEnv(config, render_mode="human")
    
    print("\n" + "="*50)
    print(" RUNNING INDEPENDENT DETERMINISTIC POLICY ")
    print("="*50)

    for ep in range(episodes):
        # Reset the environment to get the starting observation
        obs, info = env.reset()
        total_reward = 0

        # Run the simulation loop
        for step in range(1000): # Maximum steps per episode

            # 3. Ask the standalone model for the action based on the observation
            # (it normalises the input and returns one delta per joint)
            action = model.predict(obs)

            # 4. Step the environment using the chosen action
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward

            # Add a small delay so you can watch it move in real-time
            time.sleep(1./240.)

            dist = info.get('dist_palm', 0.0)
            pid_locked = getattr(env, '_is_pid_locked', False)

            # Print progress every 10 steps to keep the terminal clean
            if step % 10 == 0:
                print(f"Step {step:>3} | Dist to sponge: {dist:.4f}m | Reward: {reward:7.2f} | "
                      f"settle: {getattr(env, '_settle', 0.0):.2f} | PID: {pid_locked}")

            if terminated or truncated:
                print("-" * 50)
                print(f"Episode {ep + 1} finished at step {step} ({info.get('fail_reason') or ('success' if info.get('success') else 'timeout')}). "
                      f"Total Reward: {total_reward:.2f}")
                if info.get('success'):      # same final elbow bend the grasp stage starts from
                    for _ in range(30):
                        env._current_q[1] += config.handoff_elbow / 30
                        env._apply_action(np.zeros(config.action_dim))
                        time.sleep(1. / 30)
                    time.sleep(2.0)
                break

if __name__ == "__main__":
    # usage: python view_approach.py [model.pt] [episodes]
    import sys
    run_simulation(sys.argv[1] if len(sys.argv) > 1 else paths.APPROACH_MODEL,
                   int(sys.argv[2]) if len(sys.argv) > 2 else 1)

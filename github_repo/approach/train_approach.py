import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import paths  # noqa: E402  (makes common/, approach/ and grasp/ importable)
import numpy as np
import torch
from base_config import SACConfig
from sac_agent import SACAgent
from base_env import PyBulletSpongeEnv

def main():
    # 1. Load configuration
    config = SACConfig()
    
    # 2. Initialize the environment
    # Using the concrete PyBullet implementation that loads the URDF models.
    # Set render_mode='human' to see the PyBullet GUI, or None for headless.
    env = PyBulletSpongeEnv(config , render_mode='human') 
    
    # 3. Initialize the SAC Agent
    agent = SACAgent(config)
    
    # 4. Resume: Load the BEST brain, but the LATEST memory (buffer)
    resumed = agent.load_checkpoint(tag='best', load_buffer=False)
    if resumed:
        print(f"[SAC] Resuming Brain from Episode {agent.episode_count}, Step {agent.total_steps:,} (Best Checkpoint)...")
        # --- Dual-Stream Memory Merge ---
        import os
        # 1. Load Latest Experiences (Context)
        latest_path = os.path.join(config.checkpoint_dir, 'buffer_latest.pkl')
        if os.path.exists(latest_path):
            print(f"  [+] Merging 'Latest' memory stream...")
            agent.buffer.load(latest_path)
            
        # 2. Layer on Best Experiences (Mastery)
        best_path = os.path.join(config.checkpoint_dir, 'buffer_best.pkl')
        if os.path.exists(best_path):
            print(f"  [BEST] Layering in 'Best' memory stream...")
            # We load this second so it takes priority in the buffer if space is tight
            agent.buffer.load(best_path)
            print("[SAC] Loaded latest Replay Buffer successfully.")
    else:
        print("[SAC] No 'best' checkpoint found. Starting training from scratch.")
    
    print("Starting training loop with PyBulletSpongeEnv...")
    from episode_log import EpisodeLog
    log = EpisodeLog(config.checkpoint_dir)
    
    # Training Loop
    obs, _ = env.reset()
    episode_reward = 0
    
    # Initialize the "Record" tracker from the loaded brain's memory
    max_reward = agent.best_return if resumed else -float('inf')
    # Track consecutive successes for curriculum advancement
    main.success_count = 0
    
    # Temporary storage for the current episode's transitions
    temp_episode_transitions = []
    
    for step in range(config.max_training_steps):
        # Select action
        if agent.total_steps < config.learning_starts:
            # Random action for warm-up
            action = env.action_space.sample()
        else:
            action = agent.select_action(obs)
            
        # Step environment
        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        episode_reward += reward
        
        # Store transition in TEMPORARY buffer
        temp_episode_transitions.append((obs, action, reward, next_obs, done))
        obs = next_obs
        
        # Update agent
        if agent.total_steps >= config.learning_starts:
            for _ in range(config.updates_per_step):
                metrics = agent.update()
                
        agent.total_steps += 1
                
        if done:
            # ONLY add to the main replay buffer if the episode was meaningful (>= 100 steps)
            if len(temp_episode_transitions) >= 100:
                for t in temp_episode_transitions:
                    agent.buffer.add(*t)
                
                # Attentive Learning: If the episode was GREAT, study it immediately
                if episode_reward > 300:
                    print(f"  [STAR] High Quality Episode! Running 20 extra study updates...")
                    for _ in range(20):
                        agent.update()
            else:
                print(f"  [!] Skipping short episode ({len(temp_episode_transitions)} steps) - Data discarded.")
            
            temp_episode_transitions = [] # Clear for next episode
            
            agent.episode_count += 1
            # Episode Summary
            fail_reason = info.get('fail_reason', 'success' if info.get('success') else 'timeout')
            print(f"[-] Episode {agent.episode_count} | Steps: {env._step_count} | Reward: {episode_reward:.2f} | Result: {fail_reason}")
            
            log.write(episode=agent.episode_count, env_steps=agent.total_steps, length=env._step_count,
                      **{'return': round(float(episode_reward), 2)},
                      success=int(bool(info.get('success'))), result=fail_reason or 'success')

            # ── Curriculum Advancement ──────────────────────────────────
            # Sync the environment's phase with the agent's memory
            env.curriculum_phase = agent.curriculum_phase
            
            # Simple Advancement Rule: If reward is high enough for 5 episodes in a row, advance.
            # (We'll use a success counter for this)
            if not hasattr(main, 'success_count'): main.success_count = 0
            
            if episode_reward > 800 and not info.get('fail'): # High reward + no failure
                main.success_count += 1
                if main.success_count >= 5:
                    agent.curriculum_phase += 1
                    main.success_count = 0
                    print(f"[ADVANCED] CURRICULUM ADVANCED! Moving to Phase {agent.curriculum_phase}")
            else:
                main.success_count = 0

            # Save "Best" model if this is the highest reward yet
            if episode_reward > max_reward:
                max_reward = episode_reward
                # Save the full checkpoint and the separate Golden Buffer
                agent.save_checkpoint(tag="best", save_buffer=True)
                
                import os
                best_buf_path = os.path.join(config.checkpoint_dir, 'buffer_best.pkl')
                agent.buffer.save(best_buf_path)
                
                failed_status = info.get('fail', False)
                print(f"  [*] New personal best! Reward: {episode_reward:.2f} (Brain & Memory saved as 'best')")

            # Save periodic checkpoint
            if agent.episode_count % config.save_freq_episodes == 0:
                agent.save_checkpoint(tag="latest")
                
            obs, _ = env.reset()
            episode_reward = 0

if __name__ == '__main__':
    main()

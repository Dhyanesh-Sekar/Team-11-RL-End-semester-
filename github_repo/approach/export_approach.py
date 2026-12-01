"""
export_approach.py

Run this script AFTER you have trained your Phase 2 agent and it has saved a 'best' checkpoint.
It extracts ONLY the learned policy (the Actor) and the Observation Normaliser from the checkpoint,
and packages them into a lightweight, standalone 'GraspingModel' that always runs deterministically.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import paths  # noqa: E402  (makes common/, approach/ and grasp/ importable)

import os
import torch
import numpy as np
from base_config import SACConfig
from networks import GaussianActor, check_checkpoint_dims
from replay_buffer import RunningNormalizer

class DeterministicGrasper:
    """
    A standalone wrapper for the trained grasping model.
    It takes raw observations, normalises them exactly as during training,
    and returns the EXACT 'mean' action (no exploration/deviation).
    This is perfect for combining with other models or Phase 3.
    """
    def __init__(self, model_path=paths.APPROACH_MODEL):
        self.config = SACConfig()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 1. Initialize the Actor Network
        self.actor = GaussianActor(
            self.config.obs_dim, self.config.action_dim,
            self.config.hidden_dims, self.config.action_scale
        ).to(self.device)
        self.actor.eval() # Set to evaluation mode (no dropouts etc.)
        
        # 2. Initialize Normalizer
        self.normalizer = RunningNormalizer(self.config.obs_dim, clip=self.config.norm_clip)
        
        # 3. Load the packaged weights
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Cannot find extracted model at {model_path}. Did you run extract_best_checkpoint() first?")
            
        payload = torch.load(model_path, map_location=self.device, weights_only=False)
        check_checkpoint_dims(payload['actor_state'], self.config.obs_dim,
                              self.config.action_dim, source=f"policy file '{model_path}'")
        self.actor.load_state_dict(payload['actor_state'])
        self.normalizer.mean = payload['norm_mean']
        self.normalizer.var = payload['norm_var']
        self.normalizer.count = payload['norm_count']
        
        print(f"Success! Successfully loaded Deterministic Grasper from {model_path}!")

    def predict(self, raw_obs: np.ndarray) -> np.ndarray:
        """
        Takes raw observation from environment, normalises it, and returns the deterministic action.
        """
        # Normalise
        obs_norm = self.normalizer.normalise(raw_obs)
        
        # Convert to tensor
        obs_t = torch.FloatTensor(obs_norm).unsqueeze(0).to(self.device)
        
        # Get Deterministic Action (Mean of the Gaussian distribution, NO NOISE)
        with torch.no_grad():
            action = self.actor.act(obs_t, deterministic=True)
            
        return action.cpu().numpy().squeeze(0)


def extract_best_checkpoint(checkpoint_dir=SACConfig().checkpoint_dir, output_path=paths.APPROACH_MODEL):
    """
    Extracts the Actor weights and Normaliser stats from the 'best' SAC checkpoint.
    This strips out the replay buffer, optimisers, and critics to create a lightweight file.
    """
    ckpt_path = os.path.join(checkpoint_dir, "checkpoint_best.pt")
    norm_path = os.path.join(checkpoint_dir, "normaliser_best.npz")
    
    if not os.path.exists(ckpt_path):
        print(f"Error: Could not find {ckpt_path}.")
        print("   You need to run train_approach.py until it saves a 'best' checkpoint first!")
        return
        
    print(f"Found best checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    actor_state = ckpt['actor']
    
    if os.path.exists(norm_path):
        print(f"Found normaliser: {norm_path}")
        norm_data = np.load(norm_path)
        norm_mean = norm_data['mean']
        norm_var = norm_data['var']
        norm_count = int(norm_data['count'][0])
    else:
        print("⚠ Normaliser not found. Creating default un-normalised stats.")
        config = SACConfig()
        norm_mean = np.zeros(config.obs_dim, dtype=np.float64)
        norm_var = np.ones(config.obs_dim, dtype=np.float64)
        norm_count = 0
        
    # Package into a single lightweight file
    payload = {
        'actor_state': actor_state,
        'norm_mean': norm_mean,
        'norm_var': norm_var,
        'norm_count': norm_count
    }
    
    torch.save(payload, output_path)
    print(f"Success! Extracted pure deterministic policy and saved to '{output_path}'")
    print("You can now import and use 'DeterministicGrasper' in your other scripts!")

if __name__ == "__main__":
    # When you run this script directly, it will extract the model
    print("Extracting best model...")
    extract_best_checkpoint()

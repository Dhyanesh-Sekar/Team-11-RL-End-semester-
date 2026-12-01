"""
ppo_approach_policy.py — the trained PPO approach policy, with the same predict(obs) interface as
export_approach.DeterministicGrasper (returns the joint deltas the approach environment expects).
"""
import numpy as np

from ppo_agent import PPOAgent
from ppo_config import active_mask, approach_setup


class PPOApproachPolicy:
    def __init__(self, tag: str = "best", folder: str = None):
        cfg, ppo = approach_setup()
        if folder:
            cfg.checkpoint_dir = folder
        self.cfg = cfg
        self.agent = PPOAgent(cfg, ppo, active_mask(cfg))
        if not self.agent.load_checkpoint(tag):
            raise SystemExit("No PPO approach model: run ppo/approach/train_approach_ppo.py first.")

    def predict(self, obs: np.ndarray) -> np.ndarray:
        return self.agent.select_action(obs, deterministic=True) * self.cfg.action_scale

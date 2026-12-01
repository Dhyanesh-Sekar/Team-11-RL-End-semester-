"""
ppo_config.py — PPO settings, and the stage configs.

The stage configs are the SAC stages' own configs (same robot, sponge, rewards, limits,
observations, action scaling, network sizes); only where results are saved changes.
"""
import os
from dataclasses import dataclass

import numpy as np

import paths
import robot_spec
from base_config import SACConfig
from segmented_config import SegmentedGraspConfig


@dataclass
class PPOSettings:
    num_envs:      int   = 6       # parallel simulators
    n_steps:       int   = 512     # steps per simulator between updates
    epochs:        int   = 10
    minibatch:     int   = 256
    lr:            float = 3e-4
    gae_lambda:    float = 0.95
    clip:          float = 0.2
    entropy_coef:  float = 0.002
    value_coef:    float = 0.5
    max_grad_norm: float = 0.5
    target_kl:     float = 0.03
    log_std_init:  float = -0.7    # exploration noise: std 0.5 of the action range
    reward_scale:  float = 0.1     # learner only; logged returns are the raw rewards
    max_steps:     int   = 300_000


def approach_setup():
    cfg = SACConfig()
    cfg.checkpoint_dir = os.path.join(paths.PPO_CHECKPOINTS, "approach")
    return cfg, PPOSettings(reward_scale=0.01, max_steps=500_000)


def grasp_setup(new_elbow: bool = False, own_poses: bool = False):
    """new_elbow=False matches the rules the kept SAC grasp model was trained under (no elbow
    anti-wind-up, no elbow-raise reward).  own_poses: start from the PPO approach's end poses."""
    cfg = SegmentedGraspConfig()
    cfg.checkpoint_dir = os.path.join(paths.PPO_CHECKPOINTS, "grasp_segmented")
    if not new_elbow:
        cfg.seg_elbow_lead, cfg.w_elbow_raise = 10.0, 0.0
    if own_poses:
        cfg.approach_poses_file = paths.PPO_APPROACH_POSES
    return cfg, PPOSettings(reward_scale=cfg.reward_scale)


def active_mask(cfg) -> np.ndarray:
    return np.array([n in cfg.active_joints for n in robot_spec.JOINT_NAMES])

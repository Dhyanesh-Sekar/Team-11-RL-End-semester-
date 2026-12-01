"""
record_end_poses_ppo.py — end poses of the PPO approach policy (-> models/ppo/approach_end_poses.npz),
for training the PPO grasp with --own-poses.

    python ppo/approach/record_end_poses_ppo.py [episodes]
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))
import paths  # noqa: E402
import sys

import record_end_poses
from ppo_approach_policy import PPOApproachPolicy

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    _os.makedirs(paths.PPO_MODELS, exist_ok=True)
    record_end_poses.main(PPOApproachPolicy("best"), paths.PPO_APPROACH_POSES, n)
